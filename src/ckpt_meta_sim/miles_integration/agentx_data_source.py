"""Miles DataSource reading AgentX traces and standard JSONL/Parquet directly from disk."""

from __future__ import annotations

import copy
import json
import os
import time
from pathlib import Path
from typing import Any

from miles.rollout.data_source import DataSource, _load_prompt_tokenizer_and_processor
from miles.utils.simple_checkpointer import load_simple_checkpoint, save_simple_checkpoint
from miles.utils.types import Sample

from ..agentx_trace import (
    AgentXTrace,
    IndexedTraceFile,
    deterministic_tokens_for_blocks,
    generate_synthetic_agentx_jsonl,
)


def _atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


class AgentXRolloutDataSource(DataSource):
    """Disk-streaming Miles DataSource driving real DataLoader I/O on AgentX or prompt files."""

    def __init__(self, args) -> None:
        self.args = args
        self.epoch_id = 0
        self.sample_group_index = 0
        self.sample_index = 0
        self.sample_offset = 0
        self.metadata: dict[str, Any] = {}

        self.batches_served = 0
        self.samples_served = 0
        self.tokenize_ops = 0
        self.tokenize_s = 0.0
        self.checkpoint_saves = 0
        self.checkpoint_save_bytes = 0

        sim_cfg_path = os.environ.get("CKPT_META_SIM_CONFIG_JSON")
        sim_cfg = json.loads(Path(sim_cfg_path).read_text()) if sim_cfg_path else {}
        self.max_turns = sim_cfg.get("agentx_max_turns")
        self.max_traces = sim_cfg.get("agentx_max_traces")
        self.block_size = int(sim_cfg.get("kv_block_size", 64))
        self.telemetry_dir = Path(sim_cfg["telemetry_dir"]) if sim_cfg.get("telemetry_dir") else None
        self.max_prompt_tokens = int(getattr(args, "rollout_max_prompt_len", None) or 4096)

        self.tokenizer = None
        if getattr(args, "hf_checkpoint", None):
            try:
                self.tokenizer, _ = _load_prompt_tokenizer_and_processor(args)
            except Exception:
                self.tokenizer = None

        prompt_path = getattr(args, "prompt_data", None)
        if not prompt_path:
            fallback = Path(sim_cfg.get("work_dir", "./tmp-miles-full")) / "synth_agentx.jsonl"
            generate_synthetic_agentx_jsonl(fallback, num_traces=16, turns_per_trace=4, block_size=self.block_size)
            prompt_path = str(fallback)
        self.indexed = IndexedTraceFile(
            prompt_path,
            block_size=self.block_size,
            max_traces=self.max_traces,
            max_turns_per_trace=self.max_turns,
        )
        self._flush_stats()

    def _trace_to_sample(self, trace: AgentXTrace, raw_idx: int) -> Sample:
        first = trace.turns[0] if trace.turns else None
        vocab_sz = int(getattr(self.tokenizer, "vocab_size", 32000) or 32000)
        if first and first.prompt_text is not None and self.tokenizer is not None:
            t0 = time.perf_counter()
            toks = list(self.tokenizer.encode(first.prompt_text))[: self.max_prompt_tokens]
            self.tokenize_ops += 1
            self.tokenize_s += time.perf_counter() - t0
            prompt_val: str | list[dict[str, Any]] = first.prompt_text
        elif first and first.messages is not None and self.tokenizer is not None:
            t0 = time.perf_counter()
            rendered = json.dumps(first.messages, ensure_ascii=False)
            toks = list(self.tokenizer.encode(rendered))[: self.max_prompt_tokens]
            self.tokenize_ops += 1
            self.tokenize_s += time.perf_counter() - t0
            prompt_val = first.messages
        elif first is not None:
            # Also exercise real tokenizer on a representative prompt turn header while keeping block lengths exact.
            if self.tokenizer is not None:
                t0 = time.perf_counter()
                _ = self.tokenizer.encode(f"trace={trace.trace_id} blocks={len(first.hash_ids)}")
                self.tokenize_ops += 1
                self.tokenize_s += time.perf_counter() - t0
            toks = deterministic_tokens_for_blocks(
                trace.trace_id,
                first.hash_ids,
                block_size=trace.block_size,
                vocab_size=vocab_sz,
                max_tokens=min(self.max_prompt_tokens, max(64, len(first.hash_ids) * trace.block_size)),
            )
            prompt_val = f"[agentx trace={trace.trace_id} turns={len(trace.turns)}]"
        else:
            toks = [10, 11, 12]
            prompt_val = f"[agentx empty trace={trace.trace_id}]"

        s = Sample(prompt=prompt_val, tokens=toks, label=None)
        s.metadata["agentx"] = {
            "trace_id": trace.trace_id,
            "block_size": trace.block_size,
            "turns": [
                {
                    "turn_idx": t.turn_idx,
                    "t": t.t,
                    "model": t.model,
                    "in_len": t.in_len,
                    "out_len": t.out_len,
                    "hash_ids": list(t.hash_ids),
                    "api_time": t.api_time,
                    "ttft": t.ttft,
                }
                for t in trace.turns
            ],
            "source_row": raw_idx,
        }
        return s

    def get_samples(self, num_samples: int) -> list[list[Sample]]:
        n_traces = len(self.indexed)
        groups: list[list[Sample]] = []
        for _ in range(num_samples):
            idx = self.sample_offset % n_traces
            trace = self.indexed.read_trace(idx)
            self.sample_offset += 1
            if self.sample_offset >= n_traces:
                self.sample_offset = 0
                self.epoch_id += 1
            base_sample = self._trace_to_sample(trace, idx)
            group: list[Sample] = []
            for rep_idx in range(self.args.n_samples_per_prompt):
                sample = copy.deepcopy(base_sample)
                sample.group_index = self.sample_group_index
                sample.index = self.sample_index
                sample.metadata["replica_in_group"] = rep_idx
                self.sample_index += 1
                self.samples_served += 1
                group.append(sample)
            self.sample_group_index += 1
            groups.append(group)
        self.batches_served += 1
        self._flush_stats()
        return groups

    def save(self, directory: Path) -> None:
        state_dict = {
            "sample_offset": self.sample_offset,
            "epoch_id": self.epoch_id,
            "sample_group_index": self.sample_group_index,
            "sample_index": self.sample_index,
            "metadata": self.metadata,
        }
        save_simple_checkpoint(directory=directory, data=state_dict)
        self.checkpoint_saves += 1
        for p in Path(directory).glob("*"):
            if p.is_file():
                self.checkpoint_save_bytes += p.stat().st_size
        self._flush_stats()

    def load(self, directory: Path) -> None:
        state_dict = load_simple_checkpoint(directory=directory)
        self.sample_offset = state_dict.get("sample_offset", 0)
        self.epoch_id = state_dict.get("epoch_id", 0)
        self.sample_group_index = state_dict.get("sample_group_index", 0)
        self.sample_index = state_dict.get("sample_index", 0)
        self.metadata = state_dict.get("metadata", {})
        self._flush_stats()

    def _flush_stats(self) -> None:
        if self.telemetry_dir is None:
            return
        _atomic_write_json(
            self.telemetry_dir / "dataloader_stats.json",
            {
                "path": str(self.indexed.path),
                "trace_count": len(self.indexed),
                "index_read_bytes": self.indexed.index_read_bytes,
                "data_read_ops": self.indexed.data_read_ops,
                "data_read_bytes": self.indexed.data_read_bytes,
                "batches_served": self.batches_served,
                "samples_served": self.samples_served,
                "tokenize_ops": self.tokenize_ops,
                "tokenize_s": round(self.tokenize_s, 6),
                "checkpoint_saves": self.checkpoint_saves,
                "checkpoint_save_bytes": self.checkpoint_save_bytes,
                "epoch_id": self.epoch_id,
                "sample_offset": self.sample_offset,
            },
        )
