"""Comprehensive tests for AgentX, KVStorageAdapter, QueryCache, MetaSGLang, and Full Miles pipeline."""

from __future__ import annotations

import ctypes
import gzip
import json
import os
import sys
import types
from pathlib import Path

import pytest

from ckpt_meta_sim.agentx_trace import (
    IndexedTraceFile,
    generate_synthetic_agentx_jsonl,
    parse_agentx_trace_obj,
)
from ckpt_meta_sim.kv_cache_sim import (
    SimulatedKVCacheManager,
    compute_kv_page_bytes,
    token_ids_to_block_keys,
    trace_hashes_to_block_keys,
)
from ckpt_meta_sim.kv_storage import (
    EICKVAdapter,
    HiCacheKVAdapter,
    MemoryKVAdapter,
    MooncakeKVAdapter,
    PosixFileKVAdapter,
    QueryCacheStore,
)
from ckpt_meta_sim.miles_integration.miles_full_runner import _find_miles_root, run_miles_full_simulation
from ckpt_meta_sim.miles_meta_server import MetaSGLangConfig, create_meta_sglang_app
from ckpt_meta_sim.models import resolve_model_config


@pytest.mark.parametrize("kind", ["memory", "posix"])
def test_kv_adapters_and_query_cache_roundtrip(tmp_path: Path, kind: str) -> None:
    if kind == "memory":
        adapter = MemoryKVAdapter()
    else:
        adapter = PosixFileKVAdapter(tmp_path / "kv", fsync=False)

    payload_a = b"alpha-" * 64
    payload_b = b"bravo-" * 64
    assert adapter.batch_exists(["k1", "k2"], namespace="kv_cache") == [False, False]
    assert adapter.batch_set(["k1", "k2"], [payload_a, payload_b], namespace="kv_cache") == [True, True]
    assert adapter.batch_exists(["k1", "k2", "k3"], namespace="kv_cache") == [True, True, False]

    buf1 = bytearray(len(payload_a))
    buf2 = bytearray(len(payload_b))
    buf3 = bytearray(len(payload_a))
    assert adapter.batch_get(["k1", "k2", "k3"], [buf1, buf2, buf3], namespace="kv_cache") == [True, True, False]
    assert bytes(buf1) == payload_a
    assert bytes(buf2) == payload_b

    assert adapter.batch_delete(["k1", "k3"], namespace="kv_cache") == [True, False]
    assert adapter.batch_exists(["k1", "k2"], namespace="kv_cache") == [False, True]

    qcache = QueryCacheStore(adapter, namespace="query_cache", enabled=True)
    qkey = QueryCacheStore.build_key(
        model_name="tiny",
        weight_version="0",
        kv_namespace="ns0",
        prompt_sig="sig_0",
    )
    assert qcache.lookup(qkey) is None
    assert qcache.store(qkey, {"text": "ok", "output_ids": [11, 12, 13]}) is True
    got = qcache.lookup(qkey)
    assert got == {"text": "ok", "output_ids": [11, 12, 13]}

    qstats = qcache.stats()
    assert qstats["queries"] == 2
    assert qstats["hits"] == 1
    assert qstats["misses"] == 1
    assert qstats["writes"] == 1
    assert qstats["hit_bytes"] == qstats["write_bytes"] > 0

    astats = adapter.stats()
    assert astats["by_namespace"]["query_cache"]["get_bytes"] == qstats["hit_bytes"]
    if isinstance(adapter, PosixFileKVAdapter):
        assert astats["posix_io"]["pread_ops"] >= 3
        assert astats["posix_io"]["pwrite_ops"] >= 3
    adapter.close()


def _install_fake_eic_module() -> types.ModuleType:
    mod = types.ModuleType("eic")

    class StatusCode:
        SUCCESS = 0
        PARTIAL_FAILED = 1
        NOT_FOUND = 2

    class LogLevel:
        def __init__(self, level: int = 2) -> None:
            self.level = level

    class TransportType:
        def __init__(self, t: int = 3) -> None:
            self.t = t

    class InitOption:
        log_dir = ""
        log_level = None
        transport_type = None
        flag_file = ""

    class ExistOption:
        ns = ""

    class SetOption:
        ns = ""
        ttl_second = -1

    class GetOption:
        ns = ""

    class DelOption:
        ns = ""

    class StringVector(list):
        pass

    class IOBuffers:
        def __init__(self) -> None:
            self.entries: list[tuple[int, int]] = []

        def append(self, ptr: int, size: int, _is_dev: bool = False) -> None:
            self.entries.append((int(ptr), int(size)))

    class Outcome:
        def __init__(self, status_codes: list[int]) -> None:
            self.status_codes = status_codes

    class Client:
        def __init__(self) -> None:
            self._store: dict[tuple[str, str], bytes] = {}

        def init(self, instance_id: str, endpoint: str, opt: InitOption) -> int:
            return 0

        def deinit(self) -> None:
            self._store.clear()

        def mexist(self, keys: StringVector, opt: ExistOption):
            codes = [StatusCode.SUCCESS if (opt.ns, k) in self._store else StatusCode.NOT_FOUND for k in keys]
            return StatusCode.SUCCESS, Outcome(codes)

        def mset(self, keys: StringVector, bufs: IOBuffers, opt: SetOption):
            codes = []
            for k, (ptr, sz) in zip(keys, bufs.entries, strict=True):
                self._store[(opt.ns, k)] = ctypes.string_at(ptr, sz)
                codes.append(StatusCode.SUCCESS)
            return StatusCode.SUCCESS, Outcome(codes)

        def mget(self, keys: StringVector, opt: GetOption, bufs: IOBuffers):
            codes = []
            for k, (ptr, sz) in zip(keys, bufs.entries, strict=True):
                raw = self._store.get((opt.ns, k))
                if raw is None or len(raw) > sz:
                    codes.append(StatusCode.NOT_FOUND)
                else:
                    ctypes.memmove(ptr, raw, len(raw))
                    codes.append(StatusCode.SUCCESS)
            return StatusCode.SUCCESS, None, Outcome(codes)

        def mdel(self, keys: StringVector, opt: DelOption):
            codes = [
                StatusCode.SUCCESS if self._store.pop((opt.ns, k), None) is not None else StatusCode.NOT_FOUND
                for k in keys
            ]
            return StatusCode.SUCCESS, Outcome(codes)

    mod.StatusCode = StatusCode
    mod.LogLevel = LogLevel
    mod.TransportType = TransportType
    mod.InitOption = InitOption
    mod.ExistOption = ExistOption
    mod.SetOption = SetOption
    mod.GetOption = GetOption
    mod.DelOption = DelOption
    mod.StringVector = StringVector
    mod.IOBuffers = IOBuffers
    mod.Client = Client
    return mod


def test_eic_adapter_inproc_and_shm_bridge(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mod = _install_fake_eic_module()
    monkeypatch.setitem(sys.modules, "eic", fake_mod)

    inproc = EICKVAdapter(
        instance_id="test",
        endpoint="127.0.0.1:8080",
        namespace="eic_ns",
        log_dir=str(tmp_path / "eic_logs"),
    )
    assert inproc.batch_set(["p0", "p1"], [b"hello-eic-0000", b"hello-eic-1111"], namespace="kv_cache") == [True, True]
    assert inproc.batch_exists(["p0", "p2"], namespace="kv_cache") == [True, False]
    out0 = bytearray(14)
    out2 = bytearray(14)
    assert inproc.batch_get(["p0", "p2"], [out0, out2], namespace="kv_cache") == [True, False]
    assert bytes(out0) == b"hello-eic-0000"
    assert inproc.batch_delete(["p0"], namespace="kv_cache") == [True]
    inproc.close()

    # Force ImportError in-process so EICKVAdapter exercises the POSIX shared_memory subprocess IPC bridge.
    eic_pkg_dir = tmp_path / "fake_eic_pkg"
    eic_pkg_dir.mkdir()
    (eic_pkg_dir / "eic.py").write_text(
        """import ctypes
_STORE = {}
class StatusCode:
    SUCCESS = 0
    PARTIAL_FAILED = 1
    NOT_FOUND = 2
class LogLevel:
    def __init__(self, v=2): self.v = v
class TransportType:
    def __init__(self, v=3): self.v = v
class InitOption:
    log_dir = ""; log_level = None; transport_type = None; flag_file = ""
class ExistOption: ns = ""
class SetOption: ns = ""; ttl_second = -1
class GetOption: ns = ""
class DelOption: ns = ""
class StringVector(list): pass
class IOBuffers:
    def __init__(self): self.entries = []
    def append(self, p, s, _d=False): self.entries.append((int(p), int(s)))
class Outcome:
    def __init__(self, codes): self.status_codes = codes
class Client:
    def init(self, *a): return 0
    def deinit(self): _STORE.clear()
    def mexist(self, ks, opt):
        return 0, Outcome([0 if (opt.ns, k) in _STORE else 2 for k in ks])
    def mset(self, ks, bufs, opt):
        for k, (p, s) in zip(ks, bufs.entries):
            _STORE[(opt.ns, k)] = ctypes.string_at(p, s)
        return 0, Outcome([0] * len(ks))
    def mget(self, ks, opt, bufs):
        codes = []
        for k, (p, s) in zip(ks, bufs.entries):
            raw = _STORE.get((opt.ns, k))
            if raw is None or len(raw) > s: codes.append(2)
            else: ctypes.memmove(p, raw, len(raw)); codes.append(0)
        return 0, None, Outcome(codes)
    def mdel(self, ks, opt):
        return 0, Outcome([0 if _STORE.pop((opt.ns, k), None) is not None else 2 for k in ks])
""",
        encoding="utf-8",
    )
    monkeypatch.setitem(sys.modules, "eic", None)
    bridge = EICKVAdapter(
        instance_id="shm_test",
        endpoint="127.0.0.1:8080",
        namespace="shm_ns",
        log_dir=str(tmp_path / "eic_bridge_logs"),
        python_bin=sys.executable,
        eic_pythonpath=str(eic_pkg_dir),
        shm_bytes=1 << 20,
    )
    try:
        assert bridge.batch_set(["s0", "s1"], [b"shm-data-0", b"shm-data-1"], namespace="kv_cache") == [True, True]
        assert bridge.batch_exists(["s0", "s1", "s2"], namespace="kv_cache") == [True, True, False]
        g0, g1 = bytearray(10), bytearray(10)
        assert bridge.batch_get(["s0", "s1"], [g0, g1], namespace="kv_cache") == [True, True]
        assert bytes(g0) == b"shm-data-0"
        assert bytes(g1) == b"shm-data-1"
        assert bridge.batch_delete(["s0"], namespace="kv_cache") == [True]
        assert bridge.batch_exists(["s0"], namespace="kv_cache") == [False]
    finally:
        bridge.close()


def test_hicache_and_mooncake_adapters(monkeypatch: pytest.MonkeyPatch) -> None:
    import enum
    from dataclasses import dataclass

    # Stub SGLang HiCache contracts.
    class PoolName(enum.Enum):
        KV = "kv"

    @dataclass
    class PoolTransfer:
        name: PoolName
        host_indices: object
        keys: list[str]

    @dataclass
    class HiCacheStorageConfig:
        tp_rank: int
        tp_size: int
        pp_rank: int
        pp_size: int
        attn_cp_rank: int
        attn_cp_size: int
        is_mla_model: bool
        enable_storage_metrics: bool
        is_page_first_layout: bool
        model_name: str
        extra_config: dict

    class _FakeHiBackend:
        def __init__(self, _cfg, host_pool) -> None:
            self.host_pool = host_pool
            self.data: dict[str, bytes] = {}

        def batch_exists_v2(self, keys: list[str]):
            hits = 0
            for k in keys:
                if k in self.data:
                    hits += 1
                else:
                    break
            return types.SimpleNamespace(kv_hit_pages=hits)

        def batch_set_v2(self, txs: list[PoolTransfer]):
            res = []
            for tx in txs:
                for i, k in enumerate(tx.keys):
                    idx = int(tx.host_indices[i].item())
                    self.data[k] = self.host_pool.buffer[idx].numpy().tobytes()
                    res.append(True)
            return {"kv": res}

        def batch_get_v2(self, txs: list[PoolTransfer]):
            res = []
            for tx in txs:
                for i, k in enumerate(tx.keys):
                    raw = self.data.get(k)
                    if raw is None:
                        res.append(False)
                    else:
                        idx = int(tx.host_indices[i].item())
                        self.host_pool.buffer[idx].numpy()[:] = memoryview(raw)
                        res.append(True)
            return {"kv": res}

    hicache_mod = types.ModuleType("sglang.srt.mem_cache.hicache_storage")
    hicache_mod.HiCacheStorageConfig = HiCacheStorageConfig
    hicache_mod.PoolName = PoolName
    hicache_mod.PoolTransfer = PoolTransfer

    factory_mod = types.ModuleType("sglang.srt.mem_cache.storage.backend_factory")
    factory_mod.StorageBackendFactory = types.SimpleNamespace(_registry={"mock": {"loader": lambda: _FakeHiBackend}})

    for name, mod in (
        ("sglang", types.ModuleType("sglang")),
        ("sglang.srt", types.ModuleType("sglang.srt")),
        ("sglang.srt.mem_cache", types.ModuleType("sglang.srt.mem_cache")),
        ("sglang.srt.mem_cache.storage", types.ModuleType("sglang.srt.mem_cache.storage")),
        ("sglang.srt.mem_cache.hicache_storage", hicache_mod),
        ("sglang.srt.mem_cache.storage.backend_factory", factory_mod),
    ):
        monkeypatch.setitem(sys.modules, name, mod)

    hi = HiCacheKVAdapter("mock", kv_page_bytes=256)
    assert hi.batch_set(["h0", "h1"], [b"A" * 256, b"B" * 256], namespace="kv") == [True, True]
    assert hi.batch_exists(["h0", "h1", "h2"], namespace="kv") == [True, True, False]
    b0, b1 = bytearray(256), bytearray(256)
    assert hi.batch_get(["h0", "h1"], [b0, b1], namespace="kv") == [True, True]
    assert bytes(b0) == b"A" * 256 and bytes(b1) == b"B" * 256

    # Stub MooncakeDistributedStore contract.
    class FakeMooncakeStore:
        def __init__(self) -> None:
            self.kv: dict[str, bytes] = {}

        def setup(self, *_args) -> int:
            return 0

        def close(self) -> None:
            self.kv.clear()

        def isExist(self, k: str) -> int:
            return 1 if k in self.kv else 0

        def put(self, k: str, v: bytes) -> int:
            self.kv[k] = bytes(v)
            return 0

        def get_buffer(self, k: str) -> bytes | None:
            return self.kv.get(k)

        def remove(self, k: str) -> int:
            return 0 if self.kv.pop(k, None) is not None else -1

    mc_store_mod = types.ModuleType("mooncake.store")
    mc_store_mod.MooncakeDistributedStore = FakeMooncakeStore
    monkeypatch.setitem(sys.modules, "mooncake", types.ModuleType("mooncake"))
    monkeypatch.setitem(sys.modules, "mooncake.store", mc_store_mod)

    mc = MooncakeKVAdapter()
    assert mc.batch_set(["m0"], [b"mooncake-payload"], namespace="kv") == [True]
    assert mc.batch_exists(["m0", "m1"], namespace="kv") == [True, False]
    mbuf = bytearray(32)
    assert mc.batch_get(["m0"], [mbuf], namespace="kv") == [True]
    assert bytes(mbuf[:16]) == b"mooncake-payload"
    assert mc.stats()["by_namespace"]["kv"]["get_bytes"] == 16
    assert mc.batch_delete(["m0"], namespace="kv") == [True]
    mc.close()


def test_kv_cache_manager_page_sizing_tiers_verify_and_invalidation(tmp_path: Path) -> None:
    tiny = resolve_model_config("tiny", dtype="bf16")
    gqa_bytes_tp1 = compute_kv_page_bytes(tiny, block_size=64, kv_dtype="bf16", tp_size=1)
    gqa_bytes_tp2 = compute_kv_page_bytes(tiny, block_size=64, kv_dtype="bf16", tp_size=2)
    assert gqa_bytes_tp1 > gqa_bytes_tp2 > 0
    mla_bytes = compute_kv_page_bytes(tiny, block_size=64, kv_dtype="bf16", kv_lora_rank=512, qk_rope_head_dim=64)
    assert mla_bytes == tiny.num_layers * 64 * (512 + 64) * 2

    adapter = PosixFileKVAdapter(tmp_path / "l3")
    mgr = SimulatedKVCacheManager(
        adapter,
        page_bytes=1024,
        block_size=64,
        l1_max_pages=2,
        l2_max_pages=2,
        batch_pages=2,
        write_through=True,
        verify_bytes=True,
        invalidation_mode="namespace",
    )
    k0 = token_ids_to_block_keys(list(range(128)), block_size=64, namespace="t|wv=0")
    out0 = mgr.process_turn(prompt_keys=k0, output_tokens=64, turn_tag="t0")
    assert out0.miss_blocks == 2

    # Push k0 out of L1(2)+L2(2) so repeating k0 forces verified L3 reads.
    k_noise = trace_hashes_to_block_keys("noise", [0, 1, 2, 3, 4], block_size=64)
    mgr.process_turn(prompt_keys=k_noise, output_tokens=64, turn_tag="noise")

    out1 = mgr.process_turn(prompt_keys=k0, output_tokens=64, turn_tag="t1")
    assert out1.l3_hit_blocks == 2
    assert out1.verified_blocks == 2
    assert mgr.stats()["prefix_hit_rate"] > 0

    mgr.on_weight_update("1")
    assert mgr.weight_version == "1"
    mgr.flush_cache(clear_l3=False)
    assert mgr.stats()["l1_resident_pages"] == 0
    assert mgr.stats()["l2_resident_pages"] == 0
    adapter.close()


def test_agentx_trace_streaming_and_histories_gz(tmp_path: Path) -> None:
    jsonl_path = tmp_path / "agentx.jsonl"
    generate_synthetic_agentx_jsonl(jsonl_path, num_traces=6, turns_per_trace=4, block_size=64)
    itf = IndexedTraceFile(jsonl_path, block_size=64)
    assert len(itf) == 6
    t2 = itf.read_trace(2)
    assert t2.trace_id == "synth_agentx_00002"
    assert len(t2.turns) == 4
    assert itf.data_read_ops >= 1
    assert itf.data_read_bytes > 0

    # Real SWE-smith histories.json.gz format parsing
    gz_path = tmp_path / "histories.json.gz"
    histories = {
        "repo__issue-1": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix bug in foo.py"},
            {"role": "assistant", "content": "Checking foo.py now."},
            {"role": "user", "content": "Tool output: def bar(): pass"},
            {"role": "assistant", "content": "Patched foo.py successfully."},
        ]
    }
    gz_path.write_bytes(gzip.compress(json.dumps(histories).encode("utf-8")))
    itf_gz = IndexedTraceFile(gz_path, block_size=64)
    assert len(itf_gz) == 1
    tr_gz = itf_gz.read_trace(0)
    assert len(tr_gz.turns) == 2
    assert len(tr_gz.turns[1].hash_ids) >= len(tr_gz.turns[0].hash_ids)

    parsed = parse_agentx_trace_obj(
        {"id": "weka_0", "block_size": 64, "requests": [{"t": 0.1, "in": 640, "out": 20, "hash_ids": list(range(10))}]}
    )
    assert parsed.turns[0].in_len == 640
    assert parsed.turns[0].hash_ids == tuple(range(10))


def test_meta_sglang_server_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    cfg = MetaSGLangConfig(
        model="tiny",
        kv_backend="posix",
        kv_root=str(tmp_path / "srv_kv"),
        kv_l1_pages=2,
        kv_l2_pages=2,
        kv_batch_pages=4,
        kv_verify_bytes=True,
        stats_out_json=str(tmp_path / "srv_stats.json"),
    )
    with TestClient(create_meta_sglang_app(cfg)) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/health_generate").status_code == 200
        sinfo = client.get("/server_info").json()
        assert sinfo["disaggregation_mode"] == "null"
        assert sinfo["internal_states"][0]["world_size"] == 1
        assert client.get("/parallelism_config").status_code == 200
        assert client.get("/model_info").status_code == 200

        req = {
            "input_ids": [10] * 128,
            "sampling_params": {"max_new_tokens": 16},
            "return_logprob": True,
            "agentx": {
                "trace_id": "tr_srv",
                "turn_idx": 0,
                "block_size": 64,
                "in_len": 128,
                "out_len": 16,
                "hash_ids": [0, 1],
            },
        }
        r1 = client.post("/generate", json=req).json()
        assert r1["meta_info"]["query_cache_hit"] is False
        assert len(r1["meta_info"]["output_token_logprobs"]) == 16

        # Same request hits QueryCache and still reconstructs matching output_token_logprobs!
        r2 = client.post("/generate", json=req).json()
        assert r2["meta_info"]["query_cache_hit"] is True
        assert len(r2["meta_info"]["output_token_logprobs"]) == 16

        c_res = client.post(
            "/v1/chat/completions",
            json={"model": "tiny", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8},
        )
        assert c_res.status_code == 200
        assert client.post("/tokenize", json={"prompt": "hello world"}).status_code == 200

        assert client.post("/begin_weight_update", json={"selector": "all"}).status_code == 200
        assert client.post("/update_weight_version", json={"new_version": "1"}).json()["weight_version"] == "1"
        assert client.post("/end_weight_update", json={}).status_code == 200
        assert client.post("/release_memory_occupation", json={"tags": ["kv_cache"]}).status_code == 200
        assert client.get("/flush_cache").status_code == 200
        stats = client.get("/sim_stats").json()
        assert stats["query_cache"]["hits"] >= 1
        assert stats["runtime"]["weight_version"] == "1"


def test_miles_full_end_to_end_pipeline(tmp_path: Path) -> None:
    miles_root = _find_miles_root()
    if miles_root is None:
        pytest.skip("Real Miles checkout not found in workspace; skipping full Miles integration test")

    rep = run_miles_full_simulation(
        target_root=tmp_path / "miles_e2e",
        model="tiny",
        miles_root=miles_root,
        engine="gdcp-megatron",
        fmt="safetensors",
        state="adamw-master",
        tp=1,
        dp=2,
        pp=1,
        sink="check",
        pattern="pos",
        rollout_batch_size=2,
        n_samples_per_prompt=2,
        micro_batch_size=1,
        num_rollout=2,
        save_interval=1,
        keep_recent_checkpoints=1,
        kv_backend="posix",
        kv_l1_pages=4,
        kv_l2_pages=8,
        kv_batch_pages=4,
        kv_verify_bytes=True,
        reshard_tp=2,
        reshard_dp=1,
        keep_artifacts=True,
        timeout_s=180.0,
    )
    assert rep["dataloader"]["data_read_ops"] > 0
    assert rep["dataloader"]["checkpoint_saves"] == 2
    assert rep["kv_and_query_cache"]["query_cache"]["hits"] > 0
    assert (
        rep["kv_and_query_cache"]["query_cache"]["hit_bytes"]
        == rep["kv_and_query_cache"]["query_cache"]["write_bytes"]
        > 0
    )
    assert rep["kv_and_query_cache"]["kv_cache"]["l3_hits"] > 0
    assert rep["kv_and_query_cache"]["kv_cache"]["verified_blocks"] > 0
    assert rep["kv_and_query_cache"]["posix_io"]["pread_ops"] > 0
    assert rep["kv_and_query_cache"]["posix_io"]["pwrite_ops"] > 0
    assert len(rep["train_steps"]) == 2
    assert len(rep["checkpoint"]["phases"]) == 2
    assert all(ph["strided_calls"] > 0 for ph in rep["checkpoint"]["phases"])
    rs = rep["checkpoint"]["reshard_verification"]
    assert rs is not None and rs["byte_verified"] is True
    assert not (tmp_path / "miles_e2e" / "checkpoints" / "iter_0000001").exists()
    assert (tmp_path / "miles_e2e" / "checkpoints" / "iter_0000002").is_dir()
