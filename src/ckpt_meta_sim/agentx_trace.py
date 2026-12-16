"""AgentX coding-agent trace parser, disk-indexed loader, and synthetic trace generator."""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class AgentXTurn:
    turn_idx: int
    t: float
    model: str
    in_len: int
    out_len: int
    hash_ids: tuple[int, ...]
    api_time: float = 0.0
    ttft: float = 0.0
    messages: list[dict[str, Any]] | None = None
    prompt_text: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "turn_idx": self.turn_idx,
            "t": self.t,
            "model": self.model,
            "in": self.in_len,
            "out": self.out_len,
            "hash_ids": list(self.hash_ids),
            "api_time": self.api_time,
            "ttft": self.ttft,
        }
        if self.prompt_text is not None:
            out["prompt_text"] = self.prompt_text
        if self.messages is not None:
            out["messages"] = self.messages
        return out

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, default_idx: int = 0) -> AgentXTurn:
        return cls(
            turn_idx=int(raw.get("turn_idx", default_idx)),
            t=float(raw.get("t", 0.0)),
            model=str(raw.get("model", "agentx-sim")),
            in_len=int(raw.get("in", raw.get("in_len", 64))),
            out_len=int(raw.get("out", raw.get("out_len", 32))),
            hash_ids=tuple(int(x) for x in (raw.get("hash_ids") or ())),
            api_time=float(raw.get("api_time", 0.0)),
            ttft=float(raw.get("ttft", 0.0)),
            messages=raw.get("messages"),
            prompt_text=raw.get("prompt_text"),
        )


@dataclass(frozen=True)
class AgentXTrace:
    trace_id: str
    block_size: int = 64
    hash_id_scope: str = "local"
    models: tuple[str, ...] = ("agentx-sim",)
    turns: tuple[AgentXTurn, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.trace_id,
            "block_size": self.block_size,
            "hash_id_scope": self.hash_id_scope,
            "models": list(self.models),
            "requests": [t.to_dict() for t in self.turns],
        }


def parse_agentx_trace_obj(
    obj: dict[str, Any],
    *,
    fallback_id: str = "trace_0",
    default_block_size: int = 64,
    max_turns_per_trace: int | None = None,
) -> AgentXTrace:
    """Parse one `cc-traces-weka-062126` or synthetic AgentX JSON object."""
    if "requests" in obj and isinstance(obj["requests"], list):
        reqs = obj["requests"]
        if max_turns_per_trace is not None and max_turns_per_trace > 0:
            reqs = reqs[:max_turns_per_trace]
        bs = max(1, int(obj.get("block_size") or default_block_size))
        turns = tuple(
            AgentXTurn.from_dict(r, default_idx=i)
            for i, r in enumerate(reqs)
            if isinstance(r, dict)
        )
        return AgentXTrace(
            trace_id=str(obj.get("id") or fallback_id),
            block_size=bs,
            hash_id_scope=str(obj.get("hash_id_scope") or "local"),
            models=tuple(str(m) for m in (obj.get("models") or ("agentx-sim",))),
            turns=turns,
        )

    # Fallback: treat a single prompt/messages JSONL row as a 1-turn trace.
    prompt_val = obj.get("prompt") or obj.get("messages") or obj.get("text") or json.dumps(obj)
    if isinstance(prompt_val, list):
        char_len = sum(len(str(m.get("content", ""))) for m in prompt_val)
        messages = prompt_val
        prompt_text = None
    else:
        prompt_text = str(prompt_val)
        char_len = len(prompt_text)
        messages = None
    in_len = max(default_block_size, ((char_len + 3) // 4 + default_block_size - 1) // default_block_size * default_block_size)
    n_blk = max(1, (in_len + default_block_size - 1) // default_block_size)
    tid = str(
        obj.get("id")
        or hashlib.sha256(str(prompt_val).encode("utf-8")).hexdigest()[:16]
    )
    return AgentXTrace(
        trace_id=tid,
        block_size=default_block_size,
        hash_id_scope="local",
        models=("agentx-sim",),
        turns=(
            AgentXTurn(
                turn_idx=0,
                t=0.0,
                model="agentx-sim",
                in_len=in_len,
                out_len=min(256, max(32, default_block_size)),
                hash_ids=tuple(range(n_blk)),
                messages=messages,
                prompt_text=prompt_text,
            ),
        ),
    )


def _trace_from_history(
    traj_id: str,
    messages: list[dict[str, Any]],
    *,
    block_size: int = 64,
    max_turns: int | None = None,
) -> AgentXTrace:
    """Convert SWE-smith multi-turn message list into cumulative AgentX turns."""
    turns: list[AgentXTurn] = []
    cum_tokens = 0
    next_hid = 0
    assistant_indices = [
        i for i, m in enumerate(messages) if str(m.get("role", "")).lower() == "assistant"
    ]
    if not assistant_indices:
        assistant_indices = [len(messages)]
    if max_turns is not None and max_turns > 0:
        assistant_indices = assistant_indices[:max_turns]

    prev_idx = 0
    prev_hids: list[int] = []
    for t_idx, asst_i in enumerate(assistant_indices):
        delta_msgs = messages[prev_idx:asst_i]
        delta_chars = sum(len(str(m.get("content", ""))) for m in delta_msgs)
        delta_toks = max(block_size, ((delta_chars + 3) // 4))
        cum_tokens += delta_toks
        need_blocks = max(1, (cum_tokens + block_size - 1) // block_size)
        if need_blocks > len(prev_hids):
            add = need_blocks - len(prev_hids)
            prev_hids.extend(range(next_hid, next_hid + add))
            next_hid += add
        out_chars = (
            len(str(messages[asst_i].get("content", "")))
            if asst_i < len(messages)
            else 128
        )
        out_toks = max(16, min(1024, (out_chars + 3) // 4))
        turns.append(
            AgentXTurn(
                turn_idx=t_idx,
                t=round(t_idx * 1.25, 3),
                model="swe-agent-sim",
                in_len=cum_tokens,
                out_len=out_toks,
                hash_ids=tuple(prev_hids),
                messages=messages[:asst_i],
            )
        )
        # Next turn retains previous prompt + assistant response + tool output.
        cum_tokens += out_toks
        prev_idx = asst_i + 1
    return AgentXTrace(
        trace_id=traj_id,
        block_size=block_size,
        hash_id_scope="local",
        models=("swe-agent-sim",),
        turns=tuple(turns),
    )


@dataclass
class TraceLineOffset:
    offset: int
    length: int
    trace_id: str


class IndexedTraceFile:
    """Disk-backed line-offset index for huge JSONL trace files (e.g. 1.85 GB cc-traces)."""

    def __init__(
        self,
        path: Path | str,
        *,
        block_size: int = 64,
        max_traces: int | None = None,
        max_turns_per_trace: int | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"AgentX trace file not found: {self.path}")
        self.block_size = int(block_size)
        self.max_turns_per_trace = max_turns_per_trace
        self.index_read_bytes = 0
        self.data_read_bytes = 0
        self.data_read_ops = 0

        self._histories: list[AgentXTrace] | None = None
        self.offsets: list[TraceLineOffset] = []
        if self.path.name.endswith(".json.gz") or self.path.suffix == ".gz":
            raw_bytes = self.path.read_bytes()
            self.index_read_bytes = len(raw_bytes)
            decoded = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
            if isinstance(decoded, dict):
                traces = []
                for k, v in decoded.items():
                    if isinstance(v, list):
                        traces.append(
                            _trace_from_history(
                                str(k), v, block_size=self.block_size, max_turns=max_turns_per_trace
                            )
                        )
                    if max_traces is not None and len(traces) >= max_traces:
                        break
                self._histories = traces
            elif isinstance(decoded, list):
                self._histories = [
                    parse_agentx_trace_obj(
                        x,
                        fallback_id=f"row_{i}",
                        default_block_size=self.block_size,
                        max_turns_per_trace=max_turns_per_trace,
                    )
                    for i, x in enumerate(decoded[:max_traces] if max_traces else decoded)
                ]
            return

        # Scan newline byte offsets with raw os.read to avoid caching 1.85 GB objects in Python RAM.
        fd = os.open(self.path, os.O_RDONLY)
        try:
            pos = 0
            line_idx = 0
            while True:
                buf = os.read(fd, 8 << 20)
                if not buf:
                    break
                self.index_read_bytes += len(buf)
                start = 0
                while True:
                    nl = buf.find(b"\n", start)
                    if nl < 0:
                        break
                    # Walk back to start of line if it spanned chunks using lseek? Easier with readline on binary file!
                    break
                break
        finally:
            os.close(fd)

        # Clean binary readline scan measuring exact byte offsets & bytes read.
        self.offsets.clear()
        self.index_read_bytes = 0
        with self.path.open("rb") as f:
            off = 0
            idx = 0
            while True:
                line = f.readline()
                if not line:
                    break
                self.index_read_bytes += len(line)
                stripped = line.strip()
                if stripped:
                    # Peek id prefix quickly when possible to avoid full multi-MB JSON parse during indexing.
                    tid = f"line_{idx}"
                    head = stripped[:160].decode("utf-8", errors="ignore")
                    if '"id":' in head:
                        after = head.split('"id":', 1)[1].lstrip()
                        if after.startswith('"'):
                            end_q = after.find('"', 1)
                            if end_q > 1:
                                tid = after[1:end_q]
                    self.offsets.append(TraceLineOffset(offset=off, length=len(line), trace_id=tid))
                    idx += 1
                    if max_traces is not None and len(self.offsets) >= max_traces:
                        break
                off += len(line)

    def __len__(self) -> int:
        if self._histories is not None:
            return len(self._histories)
        return len(self.offsets)

    def read_trace(self, index: int) -> AgentXTrace:
        if self._histories is not None:
            return self._histories[index % len(self._histories)]
        rec = self.offsets[index % len(self.offsets)]
        fd = os.open(self.path, os.O_RDONLY)
        try:
            chunks: list[bytes] = []
            rem = rec.length
            off = rec.offset
            while rem > 0:
                piece = os.pread(fd, rem, off)
                self.data_read_ops += 1
                if not piece:
                    break
                chunks.append(piece)
                self.data_read_bytes += len(piece)
                off += len(piece)
                rem -= len(piece)
        finally:
            os.close(fd)
        raw = b"".join(chunks).strip()
        obj = json.loads(raw.decode("utf-8"))
        return parse_agentx_trace_obj(
            obj,
            fallback_id=rec.trace_id,
            default_block_size=self.block_size,
            max_turns_per_trace=self.max_turns_per_trace,
        )


def generate_synthetic_agentx_jsonl(
    out_path: Path | str,
    *,
    num_traces: int = 8,
    turns_per_trace: int = 6,
    block_size: int = 64,
    system_blocks: int = 8,
    delta_blocks_per_turn: int = 4,
    out_tokens_per_turn: int = 96,
    shared_root_blocks: int = 4,
) -> Path:
    """Create a realistic cc-traces-weka-compatible AgentX JSONL workload with shared/growing prefixes."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for ti in range(num_traces):
            # First `shared_root_blocks` are identical across all traces in a shared root bucket;
            # remaining blocks branch per trace and append across turns just like coding-agent sessions.
            base_seed = ti // 2
            hash_ids: list[int] = [
                (base_seed * 10000 + b) if b < shared_root_blocks else (ti * 100000 + b)
                for b in range(system_blocks)
            ]
            next_block = ti * 100000 + system_blocks
            reqs: list[dict[str, Any]] = []
            for turn in range(turns_per_trace):
                if turn > 0:
                    for _ in range(delta_blocks_per_turn):
                        hash_ids.append(next_block)
                        next_block += 1
                reqs.append(
                    {
                        "t": round(turn * 0.75, 3),
                        "model": "claude-opus-4-8",
                        "in": len(hash_ids) * block_size,
                        "out": out_tokens_per_turn,
                        "hash_ids": list(hash_ids),
                        "api_time": 0.45,
                        "type": "s",
                        "ttft": 0.12,
                    }
                )
            trace_obj = {
                "id": f"synth_agentx_{ti:05d}",
                "models": ["claude-opus-4-8"],
                "block_size": block_size,
                "hash_id_scope": "local",
                "requests": reqs,
            }
            f.write(json.dumps(trace_obj, separators=(",", ":")) + "\n")
    return path


def deterministic_tokens_for_blocks(
    trace_id: str,
    hash_ids: Sequence[int],
    *,
    block_size: int = 64,
    vocab_size: int = 32000,
    max_tokens: int = 4096,
) -> list[int]:
    """Synthesize bounded token_ids representing an AgentX request for Miles sample tensors."""
    cap_blocks = max(1, max_tokens // max(1, block_size))
    chosen = hash_ids[:cap_blocks]
    toks: list[int] = []
    for hid in chosen:
        digest = hashlib.blake2b(f"{trace_id}:{hid}".encode("utf-8"), digest_size=8).digest()
        base = int.from_bytes(digest, "little") % max(256, vocab_size - 64)
        for j in range(block_size):
            toks.append(10 + ((base + j * 131) % max(256, vocab_size - 16)))
            if len(toks) >= max_tokens:
                return toks
    return toks
