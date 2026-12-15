"""Arbitrary text dataset, pure-CPU tokenizer, rollout/GRPO manager, and analytical RL timing."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import random
import re
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.request import Request, urlopen

import torch

from .models import ModelConfig, estimate_logical_bytes

_LOG = logging.getLogger(__name__)

_DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {
        "prompt": "Compute 24 * 17 + 19 step by step and wrap the final answer in \\boxed{}.",
        "label": "427",
    },
    {
        "prompt": "If a training run saves 56.3 GB every 10 minutes across 4 ranks, how much total volume is written in 1 hour?",
        "label": "337.8 GB",
    },
    {
        "prompt": "Explain why meta-device tensors reduce host memory pressure during distributed checkpoint stress testing.",
        "label": None,
    },
    {
        "prompt": "Write a short SQL query that finds the top 5 largest files by byte count.",
        "label": None,
    },
]

_WORD_RE = re.compile(r"\w+|\S")


def _extract_prompt_value(item: Any, input_key: str) -> str | list[dict[str, Any]]:
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        for k in (
            input_key,
            "prompt",
            "messages",
            "text",
            "question",
            "instruction",
            "input",
        ):
            if k in item and item[k] is not None:
                return item[k]
    return json.dumps(item, ensure_ascii=False)


def _extract_label_value(item: Any, label_key: str | None) -> Any:
    if not isinstance(item, dict) or not label_key:
        return None
    if label_key in item:
        return item[label_key]
    for k in ("answer", "ground_truth", "solution", "target"):
        if k in item:
            return item[k]
    rm = item.get("reward_model")
    if isinstance(rm, dict) and "ground_truth" in rm:
        return rm["ground_truth"]
    return None


def load_prompts(
    prompt_data: Path | str | None = None,
    *,
    inline_prompts: list[str] | None = None,
    input_key: str = "prompt",
    label_key: str | None = "label",
    shuffle: bool = False,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Load prompts from JSONL/JSON/TXT files or inline strings."""
    records: list[dict[str, Any]] = []
    for text in inline_prompts or ():
        s = text.strip()
        if s:
            records.append({"prompt": s, "label": None})

    if prompt_data is not None:
        p = Path(prompt_data)
        if not p.is_file():
            raise FileNotFoundError(f"Prompt dataset not found: {p}")
        suffix = p.suffix.lower()
        raw_text = p.read_text(encoding="utf-8")
        if suffix == ".jsonl":
            for line in raw_text.splitlines():
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                records.append(
                    {
                        "prompt": _extract_prompt_value(obj, input_key),
                        "label": _extract_label_value(obj, label_key),
                    }
                )
        elif suffix == ".json":
            parsed = json.loads(raw_text)
            if isinstance(parsed, dict):
                for k in ("data", "rows", "prompts", "examples"):
                    if isinstance(parsed.get(k), list):
                        parsed = parsed[k]
                        break
            if not isinstance(parsed, list):
                parsed = [parsed]
            for obj in parsed:
                records.append(
                    {
                        "prompt": _extract_prompt_value(obj, input_key),
                        "label": _extract_label_value(obj, label_key),
                    }
                )
        else:
            for line in raw_text.splitlines():
                line = line.strip()
                if line:
                    records.append({"prompt": line, "label": None})

    if not records:
        records = [dict(x) for x in _DEFAULT_PROMPTS]

    if shuffle and len(records) > 1:
        rng = random.Random(seed)
        rng.shuffle(records)
    return records


def _format_chatml(prompt: str | list[dict[str, Any]]) -> str:
    if isinstance(prompt, list):
        parts = []
        for msg in prompt:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", ""))
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        parts.append("<|im_start|>assistant\n")
        return "".join(parts)
    return f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"


class CpuTokenizer:
    """Unified CPU tokenizer supporting HF AutoTokenizer, tokenizers JSON, or built-in fallback."""

    def __init__(
        self,
        *,
        vocab_size: int,
        backend: str,
        hf_tok: Any = None,
        json_vocab: dict[str, int] | None = None,
        id_to_tok: dict[int, str] | None = None,
    ) -> None:
        self.vocab_size = max(32, int(vocab_size))
        self.backend = backend
        self._hf_tok = hf_tok
        self._vocab = json_vocab or {}
        self._id_to_tok = id_to_tok or {}
        self._max_tok_len = max((len(k) for k in self._vocab), default=1)
        self._max_tok_len = min(self._max_tok_len, 24)
        self.eos_token_id = self._resolve_special(
            ("<|endoftext|>", "<|im_end|>", "</s>"), default=2
        )
        self.pad_token_id = self._resolve_special(
            ("<|endoftext|>", "<pad>", "<|im_end|>"), default=0
        )

    def _resolve_special(self, candidates: tuple[str, ...], *, default: int) -> int:
        if self._hf_tok is not None:
            for attr in ("eos_token_id", "pad_token_id"):
                val = getattr(self._hf_tok, attr, None)
                if val is not None and attr.startswith(
                    "eos" if default == 2 else "pad"
                ):
                    return int(val) % self.vocab_size
        for c in candidates:
            if c in self._vocab:
                return int(self._vocab[c]) % self.vocab_size
        return default % self.vocab_size

    def format_prompt(
        self, prompt: str | list[dict[str, Any]], *, apply_chat_template: bool = True
    ) -> str:
        if not apply_chat_template:
            if isinstance(prompt, list):
                return "\n".join(str(m.get("content", "")) for m in prompt)
            return str(prompt)
        if self._hf_tok is not None and hasattr(self._hf_tok, "apply_chat_template"):
            msgs = (
                prompt
                if isinstance(prompt, list)
                else [{"role": "user", "content": str(prompt)}]
            )
            try:
                return str(
                    self._hf_tok.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                )
            except (TypeError, ValueError, AttributeError, KeyError) as exc:
                _LOG.debug("Chat template fallback to ChatML: %s", exc)
        return _format_chatml(prompt)

    def encode(self, text: str, *, max_length: int | None = None) -> list[int]:
        if self._hf_tok is not None:
            if hasattr(self._hf_tok, "encode"):
                res = self._hf_tok.encode(text)
                ids = list(res.ids if hasattr(res, "ids") else res)
            else:
                ids = list(self._hf_tok(text)["input_ids"])
        elif self._vocab:
            ids = self._encode_vocab_greedy(text)
        else:
            ids = self._encode_deterministic(text)
        if max_length is not None and len(ids) > max_length:
            ids = ids[:max_length]
        return [int(i) % self.vocab_size for i in ids]

    def decode(self, ids: list[int]) -> str:
        if self._hf_tok is not None and hasattr(self._hf_tok, "decode"):
            try:
                return str(self._hf_tok.decode(ids, skip_special_tokens=True))
            except (TypeError, ValueError, AttributeError) as exc:
                _LOG.debug("Tokenizer decode fallback: %s", exc)
        if self._id_to_tok:
            return "".join(self._id_to_tok.get(i, "") for i in ids).replace("Ġ", " ")
        return f"<tokens len={len(ids)}>"

    def _encode_vocab_greedy(self, text: str) -> list[int]:
        ids: list[int] = []
        norm = text.replace(" ", "Ġ")
        i = 0
        n = len(norm)
        while i < n:
            matched = None
            end_limit = min(n, i + self._max_tok_len)
            for j in range(end_limit, i, -1):
                piece = norm[i:j]
                if piece in self._vocab:
                    matched = self._vocab[piece]
                    i = j
                    break
            if matched is not None:
                ids.append(int(matched))
            else:
                for b in norm[i].encode():
                    ids.append(32 + (b % max(1, self.vocab_size - 64)))
                i += 1
        return ids

    def _encode_deterministic(self, text: str) -> list[int]:
        ids: list[int] = []
        reserve = min(32, self.vocab_size // 4)
        usable = max(16, self.vocab_size - reserve)
        for piece in _WORD_RE.findall(text):
            digest = hashlib.blake2b(piece.encode(), digest_size=4).digest()
            ids.append(reserve + (int.from_bytes(digest, "little") % usable))
        return ids or [self.pad_token_id]


def load_cpu_tokenizer(source: Path | str | None, *, vocab_size: int) -> CpuTokenizer:
    """Resolve real HF tokenizer / tokenizer.json if available, else deterministic CPU fallback."""
    if source is not None:
        p = Path(source)
        tok_dir = p.parent if p.is_file() else p
        try:
            from transformers import AutoTokenizer

            if tok_dir.is_dir():
                tok = AutoTokenizer.from_pretrained(
                    str(tok_dir), trust_remote_code=True
                )
                return CpuTokenizer(
                    vocab_size=vocab_size, backend="transformers", hf_tok=tok
                )
        except (ImportError, OSError, ValueError, RuntimeError) as exc:
            _LOG.debug("AutoTokenizer unavailable for %s: %s", tok_dir, exc)

        tok_json = (
            p
            if (p.is_file() and p.name == "tokenizer.json")
            else tok_dir / "tokenizer.json"
        )
        if tok_json.is_file():
            try:
                from tokenizers import Tokenizer

                tok = Tokenizer.from_file(str(tok_json))
                return CpuTokenizer(
                    vocab_size=vocab_size, backend="hf-tokenizers", hf_tok=tok
                )
            except (ImportError, OSError, ValueError) as exc:
                _LOG.debug("tokenizers loader unavailable for %s: %s", tok_json, exc)
            try:
                raw = json.loads(tok_json.read_text(encoding="utf-8"))
                vocab = raw.get("model", {}).get("vocab") or {}
                added = {
                    str(item["content"]): int(item["id"])
                    for item in raw.get("added_tokens", [])
                    if "content" in item and "id" in item
                }
                merged = {**{str(k): int(v) for k, v in vocab.items()}, **added}
                rev = {v: k for k, v in merged.items()}
                return CpuTokenizer(
                    vocab_size=vocab_size,
                    backend="tokenizer-json-pure",
                    json_vocab=merged,
                    id_to_tok=rev,
                )
            except (OSError, ValueError, TypeError, KeyError) as exc:
                _LOG.debug("pure tokenizer.json parse failed for %s: %s", tok_json, exc)

    return CpuTokenizer(vocab_size=vocab_size, backend="deterministic-cpu")


def _extract_boxed_number(text: str) -> str | None:
    m = re.findall(r"\\boxed\{([^}]*)\}", text)
    if m:
        return m[-1].strip()
    nums = re.findall(r"-?\d+(?:\.\d+)?", text)
    return nums[-1] if nums else None


def _compute_reward(
    *,
    rm_type: str,
    prompt_text: str,
    response_text: str,
    response_ids: list[int],
    label: Any,
    sample_idx: int,
    seed: int,
) -> float:
    h = int.from_bytes(
        hashlib.blake2b(
            f"{seed}:{sample_idx}:{prompt_text}:{len(response_ids)}".encode(),
            digest_size=8,
        ).digest(),
        "little",
    )
    if rm_type == "math" and label is not None:
        pred = _extract_boxed_number(response_text)
        target = str(label).strip()
        if pred == target:
            return 1.0
        return 0.1 * ((h % 5) / 4.0)
    if rm_type == "length":
        # Continuous normalized length reward so GRPO group variance stays realistic.
        target_len = 96
        diff = abs(len(response_ids) - target_len)
        return round(max(0.0, 1.0 - diff / max(1, target_len)), 4)
    if rm_type == "echo":
        overlap = len(
            set(prompt_text.lower().split()) & set(response_text.lower().split())
        )
        return round(min(1.0, 0.25 + 0.15 * overlap + (h % 7) * 0.05), 4)
    return round(0.2 + 0.6 * ((h % 100) / 99.0), 4)


@contextmanager
def _local_mock_sglang_server(*, vocab_size: int, eos_token_id: int) -> Iterator[str]:
    """Lightweight HTTP /generate stub mirroring Miles SGLang worker HTTP loop."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length) or b"{}")
            input_ids = req.get("input_ids", [1])
            max_new = max(4, int(req.get("max_new_tokens", 32)))
            sample_idx = int(req.get("sample_idx", 0))
            seed_base = sum(input_ids[:16]) + sample_idx * 97
            out_len = max(8, min(max_new, (seed_base % max_new) + max(4, max_new // 4)))
            gen_ids = [
                ((seed_base + k * 131 + k * k) % max(32, vocab_size - 8)) + 4
                for k in range(out_len - 1)
            ] + [eos_token_id]
            logprobs = [[-round(0.15 + ((g % 19) * 0.05), 4), g, None] for g in gen_ids]
            body = json.dumps(
                {
                    "output_ids": gen_ids,
                    "meta_info": {
                        "output_token_logprobs": logprobs,
                        "finish_reason": {"type": "stop"},
                    },
                }
            ).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: Any) -> None:
            return

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{port}/generate"
    finally:
        server.shutdown()
        server.server_close()


@dataclass
class CpuRolloutManager:
    """CPU implementation of Miles' DataSource + Rollout + GRPO Advantage + Microbatch Packer."""

    tokenizer: CpuTokenizer
    prompts: list[dict[str, Any]]
    rollout_batch_size: int = 4
    n_samples_per_prompt: int = 4
    max_prompt_len: int = 1024
    max_response_len: int = 256
    micro_batch_size: int = 1
    apply_chat_template: bool = True
    rm_type: str = "math"
    advantage_estimator: str = "grpo"
    rollout_mode: str = "inproc"
    seed: int = 42

    def __post_init__(self) -> None:
        self._cursor = 0

    def _generate_single(
        self,
        *,
        prompt_ids: list[int],
        label: Any,
        sample_idx: int,
        rollout_id: int,
        http_url: str | None = None,
    ) -> tuple[list[int], list[float], str]:
        budget = max(8, self.max_response_len)
        seed_val = (
            sum(prompt_ids[:32]) * 17 + rollout_id * 1009 + sample_idx * 313 + self.seed
        )
        # Generate variable response lengths across samples like real SGLang decoding.
        target_len = max(
            8, min(budget, (budget // 3) + (seed_val % max(1, (2 * budget) // 3)))
        )
        if http_url is not None:
            payload = json.dumps(
                {
                    "input_ids": prompt_ids,
                    "max_new_tokens": target_len,
                    "sample_idx": rollout_id * 16 + sample_idx,
                }
            ).encode("utf-8")
            req = Request(
                http_url,
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out_ids = [int(x) for x in data["output_ids"]]
            lps = [float(x[0]) for x in data["meta_info"]["output_token_logprobs"]]
        else:
            usable = max(32, self.tokenizer.vocab_size - 8)
            out_ids = [
                ((seed_val + k * 131 + k * k) % usable) + 4
                for k in range(target_len - 1)
            ] + [self.tokenizer.eos_token_id]
            lps = [-round(0.15 + ((gid % 19) * 0.05), 4) for gid in out_ids]

        # When label exists for math mode, deterministically emit matching answer on some samples
        # so GRPO sees realistic mixed positive/negative intra-group rewards.
        if (
            self.rm_type == "math"
            and label is not None
            and (sample_idx + rollout_id) % 2 == 0
        ):
            resp_text = f"Step 1: evaluate expression. Therefore \\boxed{{{label}}}."
        else:
            decoded = self.tokenizer.decode(out_ids[: min(24, len(out_ids))])
            resp_text = f"Simulated token rollout ({len(out_ids)} tok): {decoded}"
        return out_ids, lps, resp_text

    def generate_step(self, rollout_id: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        batch_items: list[dict[str, Any]] = []
        for _ in range(self.rollout_batch_size):
            batch_items.append(self.prompts[self._cursor % len(self.prompts)])
            self._cursor += 1

        prompt_lens: list[int] = []
        response_lens: list[int] = []
        raw_rewards: list[float] = []
        token_seqs: list[torch.Tensor] = []
        logprob_seqs: list[torch.Tensor] = []
        loss_masks: list[torch.Tensor] = []
        preview: dict[str, Any] = {}

        server_ctx: Any = (
            _local_mock_sglang_server(
                vocab_size=self.tokenizer.vocab_size,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            if self.rollout_mode == "http"
            else nullcontext(None)
        )

        with server_ctx as http_url:
            for p_idx, item in enumerate(batch_items):
                formatted = self.tokenizer.format_prompt(
                    item["prompt"], apply_chat_template=self.apply_chat_template
                )
                p_ids = self.tokenizer.encode(formatted, max_length=self.max_prompt_len)
                for s_idx in range(self.n_samples_per_prompt):
                    r_ids, lps, r_text = self._generate_single(
                        prompt_ids=p_ids,
                        label=item.get("label"),
                        sample_idx=s_idx,
                        rollout_id=rollout_id,
                        http_url=http_url,
                    )
                    rew = _compute_reward(
                        rm_type=self.rm_type,
                        prompt_text=formatted,
                        response_text=r_text,
                        response_ids=r_ids,
                        label=item.get("label"),
                        sample_idx=s_idx,
                        seed=self.seed + rollout_id * 17 + p_idx,
                    )
                    full_ids = torch.tensor(p_ids + r_ids, dtype=torch.int64)
                    mask = torch.cat(
                        [
                            torch.zeros(len(p_ids), dtype=torch.float32),
                            torch.ones(len(r_ids), dtype=torch.float32),
                        ]
                    )
                    token_seqs.append(full_ids)
                    logprob_seqs.append(torch.tensor(lps, dtype=torch.float32))
                    loss_masks.append(mask)
                    prompt_lens.append(len(p_ids))
                    response_lens.append(len(r_ids))
                    raw_rewards.append(rew)
                    if not preview:
                        preview = {
                            "prompt_chars": len(formatted),
                            "prompt_preview": formatted[:140],
                            "response_preview": r_text[:140],
                            "reward": rew,
                        }

        rew_t = torch.tensor(raw_rewards, dtype=torch.float32)
        grouped = rew_t.view(self.rollout_batch_size, self.n_samples_per_prompt)
        mean = grouped.mean(dim=1, keepdim=True)
        std = grouped.std(dim=1, keepdim=True, unbiased=False)
        adv = ((grouped - mean) / (std + 1e-6)).reshape(-1)
        if self.advantage_estimator == "reinforce_plus_plus":
            adv = (rew_t - rew_t.mean()) / (rew_t.std(unbiased=False) + 1e-6)

        mbs = max(1, self.micro_batch_size)
        micro_batches = []
        for start in range(0, len(token_seqs), mbs):
            chunk_tokens = token_seqs[start : start + mbs]
            chunk_masks = loss_masks[start : start + mbs]
            chunk_lps = logprob_seqs[start : start + mbs]
            chunk_adv = adv[start : start + mbs]
            seq_len = max(int(t.numel()) for t in chunk_tokens)
            mb_lps = torch.cat(chunk_lps)
            micro_batches.append(
                {
                    "batch_size": len(chunk_tokens),
                    "padded_seq_len": seq_len,
                    "response_tokens": int(
                        sum(int(m.sum().item()) for m in chunk_masks)
                    ),
                    "mean_rollout_logprob": round(float(mb_lps.mean().item()), 5),
                    "mean_advantage": round(float(chunk_adv.mean().item()), 5),
                }
            )

        p_total = int(sum(prompt_lens))
        r_total = int(sum(response_lens))
        return {
            "rollout_id": rollout_id,
            "tokenizer_backend": self.tokenizer.backend,
            "rollout_mode": self.rollout_mode,
            "num_prompts": len(batch_items),
            "num_samples": len(token_seqs),
            "prompt_tokens_total": p_total,
            "response_tokens_total": r_total,
            "total_tokens": p_total + r_total,
            "avg_prompt_len": round(p_total / max(1, len(prompt_lens)), 2),
            "avg_response_len": round(r_total / max(1, len(response_lens)), 2),
            "reward_mean": round(float(rew_t.mean().item()), 4),
            "reward_std": round(float(rew_t.std(unbiased=False).item()), 4),
            "advantage_abs_mean": round(float(adv.abs().mean().item()), 4),
            "num_microbatches": len(micro_batches),
            "micro_batches": micro_batches,
            "sample_preview": preview,
            "data_rollout_cpu_s": round(time.perf_counter() - t0, 4),
        }


def estimate_rl_step_timing(
    model_cfg: ModelConfig,
    *,
    world_size: int,
    tp: int,
    dp: int,
    pp: int,
    total_tokens: int,
    response_tokens: int,
    num_samples: int,
    gpu_tflops: float = 148.0,
    link_gbps: float = 12.0,
    rollout_s_override: float | None = None,
    train_s_override: float | None = None,
    update_weights_s_override: float | None = None,
) -> dict[str, float]:
    """Estimate GPU-equivalent compute/rollout/weight-sync step seconds from model & text tokens."""
    del pp
    est = estimate_logical_bytes(model_cfg, "model")
    total_params = est["parameter_count"]
    active_ratio = (
        max(0.05, min(1.0, 8.0 / model_cfg.num_experts))
        if model_cfg.num_experts > 0
        else 1.0
    )
    active_params = int(total_params * active_ratio)
    model_bytes = est["model_bytes"]
    flops_per_sec = max(1e12, float(gpu_tflops) * 1e12)

    if rollout_s_override is not None:
        rollout_s = max(0.0, float(rollout_s_override))
    else:
        # Prefill+decode effective utilization + fixed router/SGLang scheduling latency (~0.35s).
        decode_flops = 2.0 * active_params * max(1, total_tokens)
        rollout_s = round(
            0.35
            + decode_flops / (0.18 * max(1, world_size) * flops_per_sec)
            + 0.004 * (response_tokens / max(1, num_samples)),
            4,
        )

    if train_s_override is not None:
        train_s = max(0.0, float(train_s_override))
    else:
        # log_probs forward (2*N*T) + actor fwd/bwd with activation recompute (8*N*T)
        train_flops = 10.0 * active_params * max(1, total_tokens)
        # TP/DP sync floor
        comm_overhead = 0.08 * math.log2(max(2, tp * dp))
        train_s = round(
            comm_overhead + train_flops / (0.28 * max(1, world_size) * flops_per_sec), 4
        )

    if update_weights_s_override is not None:
        update_weights_s = max(0.0, float(update_weights_s_override))
    else:
        bw = max(1e9, float(link_gbps) * 1e9)
        update_weights_s = round(0.05 + model_bytes / bw, 4)

    return {
        "rollout_s": rollout_s,
        "train_s": train_s,
        "update_weights_s": update_weights_s,
    }
