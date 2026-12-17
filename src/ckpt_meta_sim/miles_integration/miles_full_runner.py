"""Host orchestrator running full real Miles pipeline with AgentX, KV/Query Cache, DataLoader, and GDCP."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..agentx_trace import generate_synthetic_agentx_jsonl
from ..models import ModelConfig, resolve_model_config


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_hf_stub(dest: Path, cfg: ModelConfig) -> Path:
    """Create a valid minimal offline HF model dir (`config.json` + `tokenizer.json`) for Miles."""
    dest.mkdir(parents=True, exist_ok=True)
    hf_cfg = {
        "architectures": ["Qwen3ForCausalLM"],
        "model_type": "qwen3",
        "hidden_size": cfg.hidden_size,
        "intermediate_size": cfg.ffn_hidden_size,
        "num_hidden_layers": cfg.num_layers,
        "num_attention_heads": cfg.num_attention_heads,
        "num_key_value_heads": cfg.num_query_groups,
        "head_dim": cfg.kv_channels,
        "vocab_size": max(256, cfg.vocab_size),
        "tie_word_embeddings": cfg.tie_word_embeddings,
        "torch_dtype": "bfloat16" if cfg.dtype == "bf16" else "float16",
        "max_position_embeddings": 131072,
    }
    (dest / "config.json").write_text(json.dumps(hf_cfg, indent=2), encoding="utf-8")

    # Minimal ByteLevel/WordLevel tokenizer.json accepted by transformers PreTrainedTokenizerFast.
    vocab = {"<unk>": 0, "<|endoftext|>": 1, "<|im_start|>": 2, "<|im_end|>": 3}
    for idx in range(4, 256):
        vocab[f"tok_{idx}"] = idx
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": tid,
                "content": tok_str,
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
            for tid, tok_str in (
                (0, "<unk>"),
                (1, "<|endoftext|>"),
                (2, "<|im_start|>"),
                (3, "<|im_end|>"),
            )
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "Whitespace"},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "<unk>"},
    }
    (dest / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (dest / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "tokenizer_class": "PreTrainedTokenizerFast",
                "eos_token": "<|endoftext|>",
                "pad_token": "<|endoftext|>",
                "unk_token": "<unk>",
            }
        ),
        encoding="utf-8",
    )
    return dest


def _find_miles_root(explicit: Path | None = None) -> Path | None:
    if explicit is not None and (explicit / "train.py").is_file():
        return explicit
    env_p = os.environ.get("MILES_HOME")
    if env_p and (Path(env_p) / "train.py").is_file():
        return Path(env_p)
    for cand in (
        Path("/data00/home/chenkailun.c/work/miles"),
        Path("/data00/miles"),
        Path("/root/miles"),
        Path(__file__).resolve().parents[3] / "miles",
    ):
        if (cand / "train.py").is_file():
            return cand
    return None


def _http_get_json(url: str, timeout: float = 2.0) -> dict[str, Any]:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_server_ready(base_url: str, proc: subprocess.Popen[Any], timeout_s: float = 30.0) -> None:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Meta-SGLang server exited early with code {proc.returncode}")
        try:
            _http_get_json(f"{base_url}/get_server_info", timeout=1.0)
            return
        except Exception:
            time.sleep(0.15)
    raise TimeoutError(f"Meta-SGLang server {base_url} did not become ready in {timeout_s}s")


def _dir_file_stats(path: Path) -> tuple[int, int]:
    files = 0
    total = 0
    if not path.exists():
        return 0, 0
    for root, _, names in os.walk(path):
        for n in names:
            fp = Path(root) / n
            if fp.is_file():
                files += 1
                total += fp.stat().st_size
    return files, total


def _aggregate_kv_stats(engine_snaps: list[dict[str, Any]]) -> dict[str, Any]:
    if not engine_snaps:
        return {}
    kv_sum = {
        "turns": sum(s["kv_cache"]["turns"] for s in engine_snaps),
        "total_prompt_blocks": sum(s["kv_cache"]["total_prompt_blocks"] for s in engine_snaps),
        "total_output_blocks": sum(s["kv_cache"]["total_output_blocks"] for s in engine_snaps),
        "l1_hits": sum(s["kv_cache"]["l1_hits"] for s in engine_snaps),
        "l2_hits": sum(s["kv_cache"]["l2_hits"] for s in engine_snaps),
        "l3_hits": sum(s["kv_cache"]["l3_hits"] for s in engine_snaps),
        "misses": sum(s["kv_cache"]["misses"] for s in engine_snaps),
        "evictions_l1": sum(s["kv_cache"]["evictions_l1"] for s in engine_snaps),
        "evictions_l2": sum(s["kv_cache"]["evictions_l2"] for s in engine_snaps),
        "verified_blocks": sum(s["kv_cache"]["verified_blocks"] for s in engine_snaps),
        "weight_sync_flushes": sum(s["kv_cache"]["weight_sync_flushes"] for s in engine_snaps),
        "page_bytes": engine_snaps[0]["kv_cache"]["page_bytes"],
        "block_size": engine_snaps[0]["kv_cache"]["block_size"],
    }
    tp_blk = kv_sum["total_prompt_blocks"]
    hits_all = kv_sum["l1_hits"] + kv_sum["l2_hits"] + kv_sum["l3_hits"]
    kv_sum["prefix_hit_rate"] = round(hits_all / tp_blk, 4) if tp_blk else 0.0

    qc_sum = {
        "queries": sum(s["query_cache"]["queries"] for s in engine_snaps),
        "hits": sum(s["query_cache"]["hits"] for s in engine_snaps),
        "misses": sum(s["query_cache"]["misses"] for s in engine_snaps),
        "writes": sum(s["query_cache"]["writes"] for s in engine_snaps),
        "hit_bytes": sum(int(s["query_cache"].get("hit_bytes", 0)) for s in engine_snaps),
        "write_bytes": sum(int(s["query_cache"].get("write_bytes", 0)) for s in engine_snaps),
    }
    qc_sum["hit_rate"] = round(qc_sum["hits"] / qc_sum["queries"], 4) if qc_sum["queries"] else 0.0

    storage_totals: dict[str, int | float] = {}
    kv_l3_io: dict[str, int | float] = {}
    for key in (
        "exists_calls",
        "exists_keys",
        "exists_hits",
        "get_calls",
        "get_keys",
        "get_hits",
        "get_bytes",
        "set_calls",
        "set_keys",
        "set_hits",
        "set_bytes",
        "del_calls",
        "del_keys",
    ):
        storage_totals[key] = sum(int(s["kv_storage"]["totals"].get(key, 0)) for s in engine_snaps)
        kv_l3_io[key] = sum(
            int((s["kv_storage"].get("by_namespace") or {}).get("kv_cache", {}).get(key, 0))
            for s in engine_snaps
        )
    for key in ("get_s", "set_s"):
        storage_totals[key] = round(sum(float(s["kv_storage"]["totals"].get(key, 0.0)) for s in engine_snaps), 6)
        kv_l3_io[key] = round(
            sum(
                float((s["kv_storage"].get("by_namespace") or {}).get("kv_cache", {}).get(key, 0.0))
                for s in engine_snaps
            ),
            6,
        )

    posix_io: dict[str, int] = {}
    if "posix_io" in engine_snaps[0]["kv_storage"]:
        for key in ("pread_ops", "pwrite_ops", "pread_bytes", "pwrite_bytes"):
            posix_io[key] = sum(int(s["kv_storage"]["posix_io"].get(key, 0)) for s in engine_snaps)

    return {
        "engines": len(engine_snaps),
        "backend": engine_snaps[0]["kv_storage"].get("backend"),
        "kv_cache": kv_sum,
        "query_cache": qc_sum,
        "kv_l3_io": kv_l3_io,
        "storage_totals": storage_totals,
        "posix_io": posix_io,
        "per_engine": engine_snaps,
    }


def _summarize_ckpt_phases(ckpt_jsonl: Path) -> list[dict[str, Any]]:
    if not ckpt_jsonl.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in ckpt_jsonl.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        ranks = item["ranks"]
        wall_s = max(float(r.get("barrier_wall_s", r.get("wall_s", 0.0))) for r in ranks)
        moved = sum(int(r.get("bytes", 0)) for r in ranks)
        io_tot = {
            k: sum(int(r.get("io", {}).get(k, 0)) for r in ranks)
            for k in ("pread_ops", "pwrite_ops", "pread_bytes", "pwrite_bytes")
        }
        stages_max: dict[str, float] = {}
        for r in ranks:
            for sk, sv in (r.get("stages") or {}).items():
                stages_max[sk] = max(stages_max.get(sk, 0.0), float(sv))
        out.append(
            {
                "phase": item["phase"],
                "step": item["step"],
                "ckpt_dir": item["ckpt_dir"],
                "ranks": len(ranks),
                "wall_s": round(wall_s, 6),
                "moved_bytes": moved,
                "throughput_gb_s": round((moved / 1e9) / wall_s, 4) if wall_s > 0 else 0.0,
                "disk_files": max(int(r.get("disk_files", 0)) for r in ranks),
                "disk_bytes": max(int(r.get("disk_bytes", 0)) for r in ranks),
                "strided_calls": sum(int(r.get("strided_calls", 0)) for r in ranks),
                "range_calls": sum(int(r.get("range_calls", 0)) for r in ranks),
                "peak_rss_per_rank_mib": round(
                    max(float(r.get("peak_rss_bytes", 0)) for r in ranks) / (1 << 20), 2
                ),
                "byte_verified": all(bool(r.get("byte_verified", False)) for r in ranks),
                "stages_max_s": {k: round(v, 6) for k, v in sorted(stages_max.items())},
                "file_io": io_tot,
            }
        )
    return out


def run_miles_full_simulation(
    *,
    target_root: Path | str,
    model: str | ModelConfig = "tiny",
    hf_checkpoint: Path | str | None = None,
    miles_root: Path | str | None = None,
    prompt_data: Path | str | None = None,
    engine: str = "gdcp-megatron",
    fmt: str = "safetensors",
    state: str = "adamw-master",
    tp: int = 2,
    dp: int = 2,
    pp: int = 1,
    ep: int = 1,
    sink: str = "ring",
    pattern: str = "fast",
    ring_mib: int = 16,
    accessor_gbps: float = 0.0,
    num_rollout: int = 2,
    save_interval: int = 1,
    keep_recent_checkpoints: int | None = None,
    keep_checkpoint_every: int | None = None,
    rollout_batch_size: int = 2,
    n_samples_per_prompt: int = 2,
    micro_batch_size: int = 1,
    rollout_max_prompt_len: int = 1024,
    rollout_max_response_len: int = 128,
    num_rollout_engines: int = 1,
    kv_backend: str = "posix",
    kv_fsync: bool = False,
    kv_block_size: int = 64,
    kv_dtype: str = "bf16",
    kv_page_bytes: int | None = None,
    kv_l1_pages: int = 64,
    kv_l2_pages: int = 256,
    kv_batch_pages: int = 32,
    kv_write_through: bool = True,
    kv_verify_bytes: bool = False,
    kv_invalidation_mode: str = "namespace",
    query_cache_enabled: bool = True,
    agentx_max_traces: int | None = None,
    agentx_max_turns: int | None = None,
    eic_instance_id: str = "default",
    eic_endpoint: str = "127.0.0.1:8080",
    eic_namespace: str = "",
    eic_flag_file: str = "",
    mooncake_master: str = "127.0.0.1:50051",
    reshard_tp: int | None = None,
    reshard_dp: int | None = None,
    reshard_pp: int | None = None,
    cold_seed_ckpt: bool = False,
    auto_timing: bool = True,
    simulate_sleep: bool = False,
    namespaced_radix_cache: bool = True,
    keep_artifacts: bool = True,
    trainer_mode: str = "meta-sim",
    ray_cpus: int | None = None,
    timeout_s: float = 600.0,
) -> dict[str, Any]:
    """Run full real Miles RL orchestration on pure CPU + Meta tensors + AgentX + KV/QueryCache + GDCP."""
    resolved_miles = _find_miles_root(Path(miles_root) if miles_root else None)
    if resolved_miles is None:
        raise FileNotFoundError("Could not locate Miles root (set --miles-root or MILES_HOME)")

    model_cfg = (
        model
        if isinstance(model, ModelConfig)
        else resolve_model_config(
            model,
            hf_config=Path(hf_checkpoint) if hf_checkpoint else None,
        )
    )
    world_size = int(tp) * int(dp) * int(pp)
    if world_size < 1:
        raise ValueError("tp * dp * pp must be >= 1")
    global_batch_size = int(rollout_batch_size) * int(n_samples_per_prompt)
    if global_batch_size % max(1, int(dp)) != 0:
        raise ValueError(
            f"rollout_batch_size * n_samples_per_prompt ({global_batch_size}) must divide by dp ({dp})"
        )

    run_root = Path(target_root).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_root / "checkpoints"
    kv_dir = run_root / "kv_store"
    telemetry_dir = run_root / "telemetry"
    work_dir = run_root / "work"
    for d in (ckpt_dir, kv_dir, telemetry_dir, work_dir):
        d.mkdir(parents=True, exist_ok=True)

    # Ensure offline HF checkpoint directory exists.
    hf_dir: Path
    if hf_checkpoint is not None and Path(hf_checkpoint).is_dir() and (Path(hf_checkpoint) / "config.json").is_file():
        hf_dir = Path(hf_checkpoint).resolve()
    else:
        hf_dir = _write_hf_stub(work_dir / "hf_model", model_cfg)

    # Ensure AgentX trace dataset exists on disk.
    if prompt_data is not None:
        trace_path = Path(prompt_data).resolve()
        if not trace_path.is_file():
            raise FileNotFoundError(f"AgentX / prompt dataset not found: {trace_path}")
    else:
        trace_path = generate_synthetic_agentx_jsonl(
            work_dir / "agentx_traces.jsonl",
            num_traces=max(8, rollout_batch_size * max(2, num_rollout)),
            turns_per_trace=agentx_max_turns or 4,
            block_size=kv_block_size,
        )

    # Optional cold seed checkpoint before Miles starts.
    cold_dir: Path | None = None
    if cold_seed_ckpt:
        cold_dir = work_dir / "cold_ckpt"
        from ..runner import _build_base_case, _launch_phase

        cold_case = _build_base_case(
            model_cfg=model_cfg,
            engine=engine,
            fmt=fmt,
            state="model",
            device="meta",
            sink=sink,
            pattern=pattern,
            parallel={"world_size": world_size, "tp": tp, "dp": dp, "pp": pp, "ep": ep},
            ring_mib=ring_mib,
            trace_io=True,
            allow_divergent_replicas=False,
            compute_pause_ms=0.0,
            native_fsync=False,
            native_threads=1,
            instrument=True,
            accessor_gbps=accessor_gbps,
            global_steps=1,
        )
        cold_dir.mkdir(parents=True, exist_ok=True)
        _launch_phase(cold_case, mode="save", phase_label="cold_seed", ckpt_dir=cold_dir, work_dir=work_dir)

    sim_cfg = {
        "model": model_cfg.name,
        "model_dict": model_cfg.__dict__,
        "engine": engine,
        "format": fmt,
        "state": state,
        "sink": sink,
        "pattern": pattern,
        "ring_mib": ring_mib,
        "accessor_gbps": accessor_gbps,
        "tp": tp,
        "dp": dp,
        "pp": pp,
        "ep": ep,
        "keep_recent_checkpoints": keep_recent_checkpoints,
        "keep_checkpoint_every": keep_checkpoint_every,
        "kv_block_size": kv_block_size,
        "agentx_max_traces": agentx_max_traces,
        "agentx_max_turns": agentx_max_turns,
        "telemetry_dir": str(telemetry_dir),
        "work_dir": str(work_dir),
        "cold_ckpt": str(cold_dir) if cold_dir else None,
        "auto_timing": auto_timing,
        "simulate_sleep": simulate_sleep,
        "trace_io": True,
    }
    sim_cfg_path = work_dir / "sim_cfg.json"
    sim_cfg_path.write_text(json.dumps(sim_cfg, indent=2), encoding="utf-8")

    # Launch N Meta-SGLang HTTP engines.
    engine_procs: list[subprocess.Popen[Any]] = []
    engine_urls: list[str] = []
    for ei in range(max(1, num_rollout_engines)):
        port = _free_port()
        ecfg_path = work_dir / f"meta_sglang_{ei}.json"
        stats_path = telemetry_dir / f"engine_{ei}.json"
        ecfg = {
            "model": model_cfg.name,
            "hf_config": str(hf_dir),
            "kv_backend": kv_backend,
            "kv_root": str(kv_dir),
            "kv_fsync": kv_fsync,
            "kv_block_size": kv_block_size,
            "kv_dtype": kv_dtype,
            "kv_tp_size": 1,
            "kv_page_bytes": kv_page_bytes,
            "kv_l1_pages": kv_l1_pages,
            "kv_l2_pages": kv_l2_pages,
            "kv_batch_pages": kv_batch_pages,
            "kv_write_through": kv_write_through,
            "kv_verify_bytes": kv_verify_bytes,
            "kv_invalidation_mode": kv_invalidation_mode,
            "query_cache_enabled": query_cache_enabled,
            "eic_instance_id": eic_instance_id,
            "eic_endpoint": eic_endpoint,
            "eic_namespace": eic_namespace,
            "eic_flag_file": eic_flag_file,
            "mooncake_master": mooncake_master,
            "world_size": 1,
            "host": "127.0.0.1",
            "port": port,
            "stats_out_json": str(stats_path),
        }
        ecfg_path.write_text(json.dumps(ecfg, indent=2), encoding="utf-8")
        proc = subprocess.Popen(
            [sys.executable, "-m", "ckpt_meta_sim.miles_meta_server", "--config-json", str(ecfg_path)],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        url = f"http://127.0.0.1:{port}"
        engine_procs.append(proc)
        engine_urls.append(url)

    try:
        for url, proc in zip(engine_urls, engine_procs, strict=True):
            _wait_server_ready(url, proc, timeout_s=30.0)

        miles_argv = [
            "--train-backend",
            "fsdp",
            "--distributed-backend",
            "gloo",
            "--actor-num-nodes",
            "1",
            "--actor-num-gpus-per-node",
            str(world_size),
            "--hf-checkpoint",
            str(hf_dir),
            "--prompt-data",
            str(trace_path),
            "--save",
            str(ckpt_dir),
            "--save-interval",
            str(save_interval),
            "--num-rollout",
            str(num_rollout),
            "--rollout-batch-size",
            str(rollout_batch_size),
            "--n-samples-per-prompt",
            str(n_samples_per_prompt),
            "--global-batch-size",
            str(global_batch_size),
            "--micro-batch-size",
            str(micro_batch_size),
            "--rollout-max-prompt-len",
            str(rollout_max_prompt_len),
            "--rollout-max-response-len",
            str(rollout_max_response_len),
            "--advantage-estimator",
            "grpo",
            "--use-miles-router",
            "--rollout-num-gpus",
            str(len(engine_urls)),
            "--rollout-num-gpus-per-engine",
            "1",
            "--rollout-external-engine-addrs",
            *[u.removeprefix("http://") for u in engine_urls],
            "--data-source-path",
            "ckpt_meta_sim.miles_integration.agentx_data_source.AgentXRolloutDataSource",
            "--custom-generate-function-path",
            "ckpt_meta_sim.miles_integration.agentx_rollout.generate",
            "--optimizer",
            "adam",
        ]
        if namespaced_radix_cache:
            miles_argv.append("--namespaced-radix-cache")

        sitehook_dir = str(Path(__file__).resolve().parent / "sitehook")
        env = os.environ.copy()
        for proxy_key in (
            "http_proxy",
            "https_proxy",
            "all_proxy",
            "no_proxy",
            "HTTP_PROXY",
            "HTTPS_PROXY",
            "ALL_PROXY",
            "NO_PROXY",
        ):
            env.pop(proxy_key, None)
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{sitehook_dir}:{cur_pp}" if cur_pp else sitehook_dir
        env["CKPT_META_SIM_ENABLE_MILES_SHIM"] = "1"
        if trainer_mode == "native-meta-op":
            env["CKPT_META_SIM_NATIVE_META_OP"] = "1"
            env["CKPT_META_SIM_META_TRAINER"] = "0"
            env["CKPT_META_SIM_RING_MIB"] = str(ring_mib)
            env["CKPT_META_SIM_SAVE_PATTERN"] = "fast" if pattern == "fast" else "zero"
            env["TORCH_COMPILE_DISABLE"] = "1"
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            env["CKPT_META_SIM_META_TRAINER"] = "1"
            env["CKPT_META_SIM_NATIVE_META_OP"] = "0"
        env["MILES_ACCELERATOR"] = "meta"
        env["CKPT_META_SIM_CONFIG_JSON"] = str(sim_cfg_path)
        env["CKPT_META_SIM_MILES_ROOT"] = str(resolved_miles)
        env["CKPT_META_SIM_RAY_CPUS"] = str(ray_cpus or max(8, world_size * 2 + 4))
        env["CKPT_META_SIM_RAY_GPUS"] = str(world_size)
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")
        env.setdefault("HF_HUB_OFFLINE", "1")
        env.setdefault("TRANSFORMERS_OFFLINE", "1")
        env["WANDB_DISABLED"] = "true"
        env["WANDB_MODE"] = "offline"

        t0 = time.perf_counter()
        driver_res = subprocess.run(
            [sys.executable, "-m", "ckpt_meta_sim.miles_integration.driver_main", *miles_argv],
            env=env,
            cwd=str(resolved_miles),
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        driver_wall_s = time.perf_counter() - t0
        if driver_res.returncode != 0:
            raise RuntimeError(
                f"Miles driver failed (exit={driver_res.returncode}):\n"
                f"--- STDOUT ---\n{driver_res.stdout[-4000:]}\n"
                f"--- STDERR ---\n{driver_res.stderr[-4000:]}"
            )

        engine_snaps: list[dict[str, Any]] = []
        for idx, url in enumerate(engine_urls):
            try:
                engine_snaps.append(_http_get_json(f"{url}/sim_stats", timeout=5.0))
            except Exception:
                sp = telemetry_dir / f"engine_{idx}.json"
                if sp.is_file():
                    engine_snaps.append(json.loads(sp.read_text(encoding="utf-8")))

        # Optional post-run elastic reshard verification against the latest Miles GDCP checkpoint.
        reshard_summary: dict[str, Any] | None = None
        if any(x is not None for x in (reshard_tp, reshard_dp, reshard_pp)):
            tracker_file = ckpt_dir / "latest_checkpointed_iteration.txt"
            if tracker_file.is_file():
                latest_step = int(tracker_file.read_text(encoding="utf-8").strip())
                r_tp = int(reshard_tp or tp)
                r_dp = int(reshard_dp or dp)
                r_pp = int(reshard_pp or pp)
                r_world = r_tp * r_dp * r_pp
                from ..runner import _build_base_case, _launch_phase

                rcase = _build_base_case(
                    model_cfg=model_cfg,
                    engine=engine,
                    fmt=fmt,
                    state=state,
                    device="meta",
                    sink=sink,
                    pattern=pattern,
                    parallel={
                        "world_size": r_world,
                        "tp": r_tp,
                        "dp": r_dp,
                        "dp_replicate": 1,
                        "dp_shard": r_dp,
                        "pp": r_pp,
                        "ep": 1,
                    },
                    ring_mib=ring_mib,
                    trace_io=True,
                    allow_divergent_replicas=False,
                    compute_pause_ms=0.0,
                    native_fsync=False,
                    native_threads=1,
                    instrument=True,
                    accessor_gbps=accessor_gbps,
                    global_steps=latest_step,
                )
                rcase["expected_scalar_step"] = float(latest_step)
                ranks = _launch_phase(
                    rcase,
                    mode="load",
                    phase_label="miles_reshard_load",
                    ckpt_dir=ckpt_dir / f"iter_{latest_step:07d}",
                    work_dir=work_dir,
                )
                reshard_summary = {
                    "target_step": latest_step,
                    "parallel": {"world_size": r_world, "tp": r_tp, "dp": r_dp, "pp": r_pp},
                    "wall_s": round(max(float(r["barrier_wall_s"]) for r in ranks), 6),
                    "moved_bytes": sum(int(r["bytes"]) for r in ranks),
                    "verified_bytes": sum(int(r["verified_bytes"]) for r in ranks),
                    "byte_verified": all(bool(r["byte_verified"]) for r in ranks),
                }

        dl_stats_path = telemetry_dir / "dataloader_stats.json"
        dataloader_stats = (
            json.loads(dl_stats_path.read_text(encoding="utf-8")) if dl_stats_path.is_file() else {}
        )
        train_steps_path = telemetry_dir / "train_steps.jsonl"
        train_steps = (
            [json.loads(l) for l in train_steps_path.read_text(encoding="utf-8").splitlines() if l.strip()]
            if train_steps_path.is_file()
            else []
        )
        ckpt_phases = _summarize_ckpt_phases(telemetry_dir / "ckpt_phases.jsonl")
        ckpt_files, ckpt_disk_bytes = _dir_file_stats(ckpt_dir)

        report = {
            "mode": "miles-full",
            "miles_root": str(resolved_miles),
            "model": model_cfg.name,
            "engine": engine,
            "format": fmt,
            "state": state,
            "kv_backend": kv_backend,
            "parallel": {"world_size": world_size, "tp": tp, "dp": dp, "pp": pp, "ep": ep},
            "num_rollout": num_rollout,
            "driver_wall_s": round(driver_wall_s, 4),
            "dataloader": dataloader_stats,
            "kv_and_query_cache": _aggregate_kv_stats(engine_snaps),
            "train_steps": train_steps,
            "checkpoint": {
                "phases": ckpt_phases,
                "remaining_files": ckpt_files,
                "remaining_disk_bytes": ckpt_disk_bytes,
                "reshard_verification": reshard_summary,
            },
        }
        return report
    finally:
        for proc in engine_procs:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if not keep_artifacts:
            shutil.rmtree(run_root, ignore_errors=True)
