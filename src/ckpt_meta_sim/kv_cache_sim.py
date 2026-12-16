"""Prefix-tree / hierarchical KV cache simulator driving KVStorageAdapter in bounded host RAM."""

from __future__ import annotations

import hashlib
import threading
import time
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from .kv_storage import KVStorageAdapter, fill_kv_page
from .models import ModelConfig
from .patterns import deterministic_bytes

_DTYPE_BYTES = {
    "bf16": 2,
    "bfloat16": 2,
    "fp16": 2,
    "float16": 2,
    "fp32": 4,
    "float32": 4,
    "fp8": 1,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
}


def compute_kv_page_bytes(
    cfg: ModelConfig,
    *,
    block_size: int = 64,
    kv_dtype: str = "bf16",
    tp_size: int = 1,
    kv_lora_rank: int | None = None,
    qk_rope_head_dim: int | None = None,
    override_page_bytes: int | None = None,
) -> int:
    """Compute exact KV cache bytes per block per engine rank from HF ModelConfig."""
    if override_page_bytes is not None and override_page_bytes > 0:
        return int(override_page_bytes)
    b_elem = _DTYPE_BYTES.get(kv_dtype.lower(), 2)
    tp = max(1, int(tp_size))
    if kv_lora_rank and kv_lora_rank > 0:
        # DeepSeek MLA compressed KV: one latent + rope vector per layer, replicated per TP rank.
        per_token = cfg.num_layers * (int(kv_lora_rank) + int(qk_rope_head_dim or 64)) * b_elem
    else:
        local_kv_heads = max(1, cfg.num_query_groups // tp)
        per_token = 2 * cfg.num_layers * local_kv_heads * cfg.kv_channels * b_elem
    return max(64, int(block_size) * per_token)


def token_ids_to_block_keys(
    token_ids: Sequence[int],
    *,
    block_size: int = 64,
    namespace: str = "",
) -> list[str]:
    """Build chained SGLang-style prefix block keys for a token sequence."""
    keys: list[str] = []
    parent_hex = hashlib.blake2b(namespace.encode("utf-8"), digest_size=16).hexdigest()
    n = len(token_ids)
    for start in range(0, n, block_size):
        chunk = token_ids[start : start + block_size]
        if len(chunk) < block_size and keys:
            # Partial tail chunk hashed with distinct tail tag so full-page reuse matches prefix.
            tag = b"tail:"
        else:
            tag = b"page:"
        h = hashlib.blake2b(parent_hex.encode("ascii"), digest_size=16)
        h.update(tag)
        for tok in chunk:
            h.update(int(tok).to_bytes(4, "little", signed=True))
        parent_hex = h.hexdigest()
        keys.append(parent_hex)
    return keys


def trace_hashes_to_block_keys(
    trace_id: str,
    hash_ids: Sequence[int],
    *,
    block_size: int = 64,
    namespace: str = "",
    weight_version: str = "0",
    invalidation_mode: str = "namespace",
) -> list[str]:
    """Map AgentX local/global block hash_ids into globally unique distributed KV keys."""
    scope = f"ns={namespace}"
    if invalidation_mode == "namespace":
        scope = f"{scope}|wv={weight_version}"
    return [f"{scope}|bs={block_size}|tr={trace_id}|blk={int(hid)}" for hid in hash_ids]


@dataclass
class KVTurnOutcome:
    prompt_blocks: int
    output_blocks: int
    l1_hit_blocks: int
    l2_hit_blocks: int
    l3_hit_blocks: int
    miss_blocks: int
    l3_read_bytes: int
    l3_write_bytes: int
    cached_tokens: int
    verified_blocks: int
    elapsed_s: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "prompt_blocks": self.prompt_blocks,
            "output_blocks": self.output_blocks,
            "l1_hit_blocks": self.l1_hit_blocks,
            "l2_hit_blocks": self.l2_hit_blocks,
            "l3_hit_blocks": self.l3_hit_blocks,
            "miss_blocks": self.miss_blocks,
            "l3_read_bytes": self.l3_read_bytes,
            "l3_write_bytes": self.l3_write_bytes,
            "cached_tokens": self.cached_tokens,
            "verified_blocks": self.verified_blocks,
            "elapsed_s": round(self.elapsed_s, 6),
        }


class SimulatedKVCacheManager:
    """Three-tier (HBM L1 -> Host L2 -> Distributed KV L3) simulator in bounded host RAM."""

    def __init__(
        self,
        adapter: KVStorageAdapter,
        *,
        page_bytes: int,
        block_size: int = 64,
        l1_max_pages: int = 512,
        l2_max_pages: int = 2048,
        batch_pages: int = 32,
        write_through: bool = True,
        verify_bytes: bool = False,
        invalidation_mode: str = "namespace",
        kv_namespace: str = "kv_cache",
    ) -> None:
        if invalidation_mode not in ("namespace", "flush", "keep"):
            raise ValueError(f"Unsupported invalidation_mode: {invalidation_mode!r}")
        self.adapter = adapter
        self.page_bytes = int(page_bytes)
        self.block_size = int(block_size)
        self.l1_max_pages = max(1, int(l1_max_pages))
        self.l2_max_pages = max(0, int(l2_max_pages))
        self.batch_pages = max(1, int(batch_pages))
        self.write_through = bool(write_through)
        self.verify_bytes = bool(verify_bytes)
        self.invalidation_mode = invalidation_mode
        self.kv_namespace = kv_namespace

        self._lock = threading.Lock()
        self._ring_lock = threading.Lock()
        self._l1: OrderedDict[str, bool] = OrderedDict()
        self._l2: OrderedDict[str, bool] = OrderedDict()  # key -> dirty flag
        self._known_l3_keys: set[str] = set()
        self._weight_version = "0"
        # Fixed bounded staging ring: reuses at most batch_pages * page_bytes regardless of context size.
        self._ring: list[bytearray] = [bytearray(self.page_bytes) for _ in range(self.batch_pages)]

        # Telemetry totals
        self.turns = 0
        self.total_prompt_blocks = 0
        self.total_output_blocks = 0
        self.l1_hits = 0
        self.l2_hits = 0
        self.l3_hits = 0
        self.misses = 0
        self.evictions_l1 = 0
        self.evictions_l2 = 0
        self.verified_blocks = 0
        self.weight_sync_flushes = 0

    def _insert_l1_unlocked(self, key: str, *, dirty: bool) -> list[str]:
        """Insert key into L1, spilling evicted L1->L2 and returning L2-evicted dirty keys."""
        if key in self._l1:
            self._l1[key] = self._l1[key] or dirty
            self._l1.move_to_end(key)
            return []
        self._l1[key] = dirty
        evict_to_l3: list[str] = []
        while len(self._l1) > self.l1_max_pages:
            ev_k, ev_dirty = self._l1.popitem(last=False)
            self.evictions_l1 += 1
            if self.l2_max_pages > 0:
                if ev_k in self._l2:
                    self._l2[ev_k] = self._l2[ev_k] or ev_dirty
                    self._l2.move_to_end(ev_k)
                else:
                    self._l2[ev_k] = ev_dirty
                while len(self._l2) > self.l2_max_pages:
                    l2_k, l2_dirty = self._l2.popitem(last=False)
                    self.evictions_l2 += 1
                    if l2_dirty:
                        evict_to_l3.append(l2_k)
            elif ev_dirty:
                evict_to_l3.append(ev_k)
        return evict_to_l3

    def _write_l3_keys(self, keys: Sequence[str]) -> int:
        if not keys:
            return 0
        written_bytes = 0
        with self._ring_lock:
            for off in range(0, len(keys), self.batch_pages):
                chunk = keys[off : off + self.batch_pages]
                bufs = self._ring[: len(chunk)]
                for k, buf in zip(chunk, bufs, strict=True):
                    fill_kv_page(k, buf, verify_pattern=self.verify_bytes)
                ok = self.adapter.batch_set(chunk, bufs, namespace=self.kv_namespace)
                for k, res in zip(chunk, ok, strict=True):
                    if res:
                        written_bytes += self.page_bytes
                        with self._lock:
                            self._known_l3_keys.add(k)
        return written_bytes

    def _read_l3_keys(self, keys: Sequence[str]) -> tuple[list[str], int, int]:
        if not keys:
            return [], 0, 0
        loaded_keys: list[str] = []
        read_bytes = 0
        verified = 0
        with self._ring_lock:
            for off in range(0, len(keys), self.batch_pages):
                chunk = keys[off : off + self.batch_pages]
                bufs = self._ring[: len(chunk)]
                ok = self.adapter.batch_get(chunk, bufs, namespace=self.kv_namespace)
                for k, res, buf in zip(chunk, ok, bufs, strict=True):
                    if not res:
                        continue
                    if self.verify_bytes:
                        expected = deterministic_bytes(k, 0, self.page_bytes)
                        if bytes(buf) != memoryview(expected).cast("B").tobytes():
                            raise AssertionError(f"KV page byte verification mismatch for key={k!r}")
                        verified += 1
                    loaded_keys.append(k)
                    read_bytes += self.page_bytes
        return loaded_keys, read_bytes, verified

    def process_turn(
        self,
        *,
        prompt_keys: Sequence[str],
        output_tokens: int,
        turn_tag: str = "",
    ) -> KVTurnOutcome:
        t0 = time.perf_counter()
        l1_hit_n = 0
        l2_hit_n = 0
        miss_for_l3: list[str] = []

        with self._lock:
            for k in prompt_keys:
                if k in self._l1:
                    self._l1.move_to_end(k)
                    l1_hit_n += 1
                elif k in self._l2:
                    dirty = self._l2.pop(k)
                    self._insert_l1_unlocked(k, dirty=dirty)
                    l2_hit_n += 1
                else:
                    miss_for_l3.append(k)

        l3_hit_keys: list[str] = []
        true_miss_keys: list[str] = []
        if miss_for_l3:
            for off in range(0, len(miss_for_l3), self.batch_pages):
                chunk = miss_for_l3[off : off + self.batch_pages]
                exists_flags = self.adapter.batch_exists(chunk, namespace=self.kv_namespace)
                for k, ok in zip(chunk, exists_flags, strict=True):
                    if ok:
                        l3_hit_keys.append(k)
                    else:
                        true_miss_keys.append(k)

        loaded_l3, l3_read_bytes, verified = self._read_l3_keys(l3_hit_keys)
        loaded_set = set(loaded_l3)
        if len(loaded_l3) < len(l3_hit_keys):
            for k in l3_hit_keys:
                if k not in loaded_set:
                    true_miss_keys.append(k)

        out_blocks = max(0, (int(output_tokens) + self.block_size - 1) // self.block_size)
        last_key = prompt_keys[-1] if prompt_keys else f"empty:{turn_tag}"
        out_keys = [
            f"{last_key}|out={turn_tag}:{idx}" for idx in range(out_blocks)
        ]

        new_pages = [*true_miss_keys, *out_keys]
        to_write_l3: list[str] = list(new_pages) if self.write_through else []

        with self._lock:
            for k in loaded_l3:
                to_write_l3.extend(self._insert_l1_unlocked(k, dirty=False))
            for k in new_pages:
                ev = self._insert_l1_unlocked(k, dirty=not self.write_through)
                if not self.write_through:
                    to_write_l3.extend(ev)

        l3_write_bytes = self._write_l3_keys(to_write_l3)

        cached_tokens = min(
            len(prompt_keys) * self.block_size,
            (l1_hit_n + l2_hit_n + len(loaded_l3)) * self.block_size,
        )
        elapsed_s = time.perf_counter() - t0
        with self._lock:
            self.turns += 1
            self.total_prompt_blocks += len(prompt_keys)
            self.total_output_blocks += out_blocks
            self.l1_hits += l1_hit_n
            self.l2_hits += l2_hit_n
            self.l3_hits += len(loaded_l3)
            self.misses += len(true_miss_keys)
            self.verified_blocks += verified
        return KVTurnOutcome(
            prompt_blocks=len(prompt_keys),
            output_blocks=out_blocks,
            l1_hit_blocks=l1_hit_n,
            l2_hit_blocks=l2_hit_n,
            l3_hit_blocks=len(loaded_l3),
            miss_blocks=len(true_miss_keys),
            l3_read_bytes=l3_read_bytes,
            l3_write_bytes=l3_write_bytes,
            cached_tokens=cached_tokens,
            verified_blocks=verified,
            elapsed_s=elapsed_s,
        )

    def flush_cache(self, *, clear_l3: bool = False) -> None:
        with self._lock:
            self._l1.clear()
            self._l2.clear()
            keys_to_del = list(self._known_l3_keys) if clear_l3 else []
            if clear_l3:
                self._known_l3_keys.clear()
        if keys_to_del:
            for off in range(0, len(keys_to_del), self.batch_pages):
                self.adapter.batch_delete(
                    keys_to_del[off : off + self.batch_pages],
                    namespace=self.kv_namespace,
                )

    def offload_to_storage(self) -> int:
        """Flush any dirty L1/L2 pages to L3 and clear L1 (co-located RL offload_kv)."""
        with self._lock:
            dirty_keys = [k for k, d in self._l1.items() if d] + [
                k for k, d in self._l2.items() if d
            ]
            for k in list(self._l1.keys()):
                self._insert_l1_unlocked(k, dirty=False)
            self._l1.clear()
            for k in list(self._l2.keys()):
                self._l2[k] = False
        return self._write_l3_keys(dirty_keys)

    def on_weight_update(self, weight_version: str) -> None:
        with self._lock:
            self._weight_version = str(weight_version)
            self.weight_sync_flushes += 1
        if self.invalidation_mode == "flush":
            self.flush_cache(clear_l3=False)

    @property
    def weight_version(self) -> str:
        with self._lock:
            return self._weight_version

    def stats(self) -> dict[str, Any]:
        with self._lock:
            total_prompt = self.total_prompt_blocks
            total_hits = self.l1_hits + self.l2_hits + self.l3_hits
            return {
                "page_bytes": self.page_bytes,
                "block_size": self.block_size,
                "l1_max_pages": self.l1_max_pages,
                "l2_max_pages": self.l2_max_pages,
                "l1_resident_pages": len(self._l1),
                "l2_resident_pages": len(self._l2),
                "write_through": self.write_through,
                "verify_bytes": self.verify_bytes,
                "invalidation_mode": self.invalidation_mode,
                "weight_version": self._weight_version,
                "turns": self.turns,
                "total_prompt_blocks": total_prompt,
                "total_output_blocks": self.total_output_blocks,
                "l1_hits": self.l1_hits,
                "l2_hits": self.l2_hits,
                "l3_hits": self.l3_hits,
                "misses": self.misses,
                "prefix_hit_rate": round(total_hits / total_prompt, 4) if total_prompt else 0.0,
                "l3_hit_rate_after_l1l2": round(
                    self.l3_hits / max(1, self.l3_hits + self.misses), 4
                ),
                "evictions_l1": self.evictions_l1,
                "evictions_l2": self.evictions_l2,
                "verified_blocks": self.verified_blocks,
                "weight_sync_flushes": self.weight_sync_flushes,
            }
