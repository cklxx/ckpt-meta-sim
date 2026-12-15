"""Host-side process orchestrator & phase/throughput aggregation."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from .miles_data import (
    CpuRolloutManager,
    estimate_rl_step_timing,
    load_cpu_tokenizer,
    load_prompts,
)
from .models import ModelConfig, estimate_logical_bytes


def _subprocess_env() -> dict[str, str]:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = "1"
    env.setdefault("MKL_NUM_THREADS", "1")
    env.setdefault("OPENBLAS_NUM_THREADS", "1")
    return env


def _torchrun_rendezvous() -> list[str]:
    if sys.platform == "darwin":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        return ["--master-addr=127.0.0.1", f"--master-port={port}"]
    return ["--standalone"]


def _merge_parallel(
    base_parallel: dict[str, Any], reshard: dict[str, Any], engine: str
) -> dict[str, Any]:
    merged = {**base_parallel, **reshard}
    if engine == "gdcp-megatron" and "world_size" not in reshard:
        merged["world_size"] = (
            int(merged.get("tp", 1))
            * int(merged.get("dp", 1))
            * int(merged.get("pp", 1))
        )
    return merged


def _build_base_case(
    *,
    model_cfg: ModelConfig,
    engine: str,
    fmt: str,
    state: str,
    device: str,
    sink: str,
    pattern: str,
    parallel: dict[str, Any],
    ring_mib: int,
    trace_io: bool,
    allow_divergent_replicas: bool,
    compute_pause_ms: float,
    native_fsync: bool,
    native_threads: int,
    instrument: bool,
    accessor_gbps: float,
    global_steps: int = 1,
    callwatch_dir: Path | None = None,
) -> dict[str, Any]:
    return {
        "model": model_cfg.__dict__,
        "engine": engine,
        "format": fmt,
        "state": state,
        "device": device,
        "sink": sink,
        "pattern": pattern,
        "parallel": dict(parallel),
        "ring_mib": ring_mib,
        "trace_io": trace_io,
        "allow_divergent_replicas": allow_divergent_replicas,
        "compute_pause_ms": compute_pause_ms,
        "native_fsync": native_fsync,
        "native_threads": native_threads,
        "instrument": instrument,
        "accessor_gbps": accessor_gbps,
        "global_steps": global_steps,
        "callwatch_dir": str(callwatch_dir) if callwatch_dir is not None else None,
    }


def _launch_phase(
    case: dict[str, Any],
    *,
    mode: str,
    phase_label: str,
    ckpt_dir: Path,
    work_dir: Path,
    callwatch_dir: Path | None = None,
    callwatch_allowed_dirs: list[str] | None = None,
) -> list[dict[str, Any]]:
    world = int(case["parallel"]["world_size"])
    cfg_path = work_dir / f"{phase_label}_cfg.json"
    out_path = work_dir / f"{phase_label}_ranks.json"
    cfg_path.write_text(json.dumps(case, indent=2))
    env = _subprocess_env()

    worker_args = [
        "-m",
        "ckpt_meta_sim.worker",
        str(cfg_path),
        mode,
        str(ckpt_dir),
        str(out_path),
    ]
    cw_prefix: list[str] = []
    if callwatch_dir is not None:
        callwatch_dir.mkdir(parents=True, exist_ok=True)
        cw_prefix = [
            "-m",
            "callwatch",
            "--max-user-code-stack-length",
            "-1",
            "-f",
            "json",
            "-q",
        ]
        if callwatch_allowed_dirs:
            cw_prefix += ["--allowed-dirs", ":".join(callwatch_allowed_dirs)]

    if world == 1:
        if cw_prefix:
            cmd = [
                sys.executable,
                *cw_prefix,
                "-o",
                str(callwatch_dir / f"{phase_label}_rank_0.json"),
                *worker_args,
                "--single",
            ]
        else:
            cmd = [sys.executable, *worker_args, "--single"]
        subprocess.run(cmd, check=True, env=env)
    else:
        rendezvous = _torchrun_rendezvous()
        if cw_prefix:
            cw_out = str(callwatch_dir)
            allowed = ":".join(callwatch_allowed_dirs or [])
            script = (
                'exec "$1" -m callwatch --max-user-code-stack-length -1 -f json -q '
                + ('--allowed-dirs "$2" ' if allowed else "")
                + '-o "$3/${4}_rank_${RANK:-0}.json" '
                '-m ckpt_meta_sim.worker "$5" "$6" "$7" "$8"'
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    *rendezvous,
                    "--no-python",
                    f"--nproc-per-node={world}",
                    "bash",
                    "-c",
                    script,
                    "_",
                    sys.executable,
                    allowed,
                    cw_out,
                    phase_label,
                    str(cfg_path),
                    mode,
                    str(ckpt_dir),
                    str(out_path),
                ],
                check=True,
                env=env,
            )
        else:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "torch.distributed.run",
                    *rendezvous,
                    f"--nproc-per-node={world}",
                    *worker_args,
                ],
                check=True,
                env=env,
            )
    return json.loads(out_path.read_text())


def _summarize_phase(name: str, ranks: list[dict[str, Any]]) -> dict[str, Any]:
    wall_s = max(r["barrier_wall_s"] for r in ranks)
    build_s = max(r["build_s"] for r in ranks)
    moved = sum(r["bytes"] for r in ranks)
    verified = sum(r["verified_bytes"] for r in ranks)
    disk_files = max(r["disk_files"] for r in ranks)
    disk_bytes = max(r["disk_bytes"] for r in ranks)
    peak_rss_mib = max(r["peak_rss_bytes"] for r in ranks) / (1024 * 1024)
    sum_rss_mib = sum(r["peak_rss_bytes"] for r in ranks) / (1024 * 1024)
    strided_calls = sum(r["strided_calls"] for r in ranks)
    range_calls = sum(r["range_calls"] for r in ranks)

    stage_keys = sorted({k for r in ranks for k in r.get("stages", {})})
    stages_max = {
        k: round(max(r["stages"].get(k, 0.0) for r in ranks), 4) for k in stage_keys
    }
    io_summary = {
        "pread_ops": sum(r["io"].get("pread_ops", 0) for r in ranks),
        "pwrite_ops": sum(r["io"].get("pwrite_ops", 0) for r in ranks),
        "pread_bytes": sum(r["io"].get("pread_bytes", 0) for r in ranks),
        "pwrite_bytes": sum(r["io"].get("pwrite_bytes", 0) for r in ranks),
    }
    return {
        "phase": name,
        "ranks": len(ranks),
        "build_s": round(build_s, 4),
        "wall_s": round(wall_s, 4),
        "moved_bytes": moved,
        "verified_bytes": verified,
        "byte_verified": all(r["byte_verified"] for r in ranks),
        "throughput_gb_s": round((moved / 1e9) / max(wall_s, 1e-9), 3),
        "throughput_gib_s": round((moved / (1 << 30)) / max(wall_s, 1e-9), 3),
        "disk_files": disk_files,
        "disk_bytes": disk_bytes,
        "strided_calls": strided_calls,
        "range_calls": range_calls,
        "peak_rss_per_rank_mib": round(peak_rss_mib, 1),
        "peak_rss_total_mib": round(sum_rss_mib, 1),
        "stages_max_s": stages_max,
        "file_io": io_summary,
        "per_rank": ranks,
    }


def run_benchmark(
    *,
    model_cfg: ModelConfig,
    engine: str,
    fmt: str,
    state: str,
    device: str,
    sink: str,
    pattern: str,
    parallel: dict[str, Any],
    target_root: Path,
    reshard: dict[str, Any] | None = None,
    ring_mib: int = 16,
    trace_io: bool = False,
    allow_divergent_replicas: bool = False,
    compute_pause_ms: float = 0.0,
    native_fsync: bool = False,
    native_threads: int = 1,
    keep_checkpoints: bool = False,
    instrument: bool = True,
    accessor_gbps: float = 0.0,
    callwatch_dir: Path | None = None,
    callwatch_allowed_dirs: list[str] | None = None,
) -> dict[str, Any]:
    """Execute Save -> Same-Topology Load -> (optional) Reshard Load."""
    target_root = target_root.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    case = _build_base_case(
        model_cfg=model_cfg,
        engine=engine,
        fmt=fmt,
        state=state,
        device=device,
        sink=sink,
        pattern=pattern,
        parallel=parallel,
        ring_mib=ring_mib,
        trace_io=trace_io,
        allow_divergent_replicas=allow_divergent_replicas,
        compute_pause_ms=compute_pause_ms,
        native_fsync=native_fsync,
        native_threads=native_threads,
        instrument=instrument,
        accessor_gbps=accessor_gbps,
    )
    estimate = estimate_logical_bytes(model_cfg, state)
    with TemporaryDirectory(prefix="ckpt-sim-work-") as tmp:
        work_dir = Path(tmp)
        ckpt_dir = target_root / f"ckpt_{engine}_{device}_{fmt}_{model_cfg.name}"
        shutil.rmtree(ckpt_dir, ignore_errors=True)
        try:
            save_ranks = _launch_phase(
                case,
                mode="save",
                phase_label="save",
                ckpt_dir=ckpt_dir,
                work_dir=work_dir,
                callwatch_dir=callwatch_dir,
                callwatch_allowed_dirs=callwatch_allowed_dirs,
            )
            load_ranks = _launch_phase(
                case,
                mode="load",
                phase_label="load",
                ckpt_dir=ckpt_dir,
                work_dir=work_dir,
                callwatch_dir=callwatch_dir,
                callwatch_allowed_dirs=callwatch_allowed_dirs,
            )
            phases = [
                _summarize_phase("save", save_ranks),
                _summarize_phase("load", load_ranks),
            ]
            if reshard is not None:
                rcase = {
                    **case,
                    "parallel": _merge_parallel(case["parallel"], reshard, engine),
                }
                reshard_ranks = _launch_phase(
                    rcase,
                    mode="load",
                    phase_label="reshard_load",
                    ckpt_dir=ckpt_dir,
                    work_dir=work_dir,
                    callwatch_dir=callwatch_dir,
                    callwatch_allowed_dirs=callwatch_allowed_dirs,
                )
                phases.append(_summarize_phase("reshard_load", reshard_ranks))
        finally:
            if not keep_checkpoints:
                shutil.rmtree(ckpt_dir, ignore_errors=True)
    return {
        "model": model_cfg.name,
        "engine": engine,
        "format": fmt,
        "state": state,
        "device": device,
        "sink": sink,
        "pattern": pattern,
        "accessor_gbps": accessor_gbps,
        "logical_estimate": estimate,
        "phases": phases,
    }


class _RlWorkerGroup:
    """Lifecycle wrapper around persistent multi-rank rl_worker processes."""

    def __init__(self, case: dict[str, Any], rpc_dir: Path) -> None:
        self.case = case
        self.rpc_dir = rpc_dir
        self._proc: subprocess.Popen[str] | None = None
        self._seq = 0
        self.build_s = 0.0

    def start(self) -> None:
        self.rpc_dir.mkdir(parents=True, exist_ok=True)
        cfg_path = self.rpc_dir / "init_cfg.json"
        cfg_path.write_text(json.dumps(self.case, indent=2), encoding="utf-8")
        world = int(self.case["parallel"]["world_size"])
        env = _subprocess_env()
        args = [
            "-m",
            "ckpt_meta_sim.rl_worker",
            str(cfg_path),
            str(self.rpc_dir),
            str(os.getpid()),
        ]
        if world == 1:
            cmd = [sys.executable, *args, "--single"]
        else:
            cmd = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                *_torchrun_rendezvous(),
                f"--nproc-per-node={world}",
                *args,
            ]
        self._proc = subprocess.Popen(cmd, env=env)
        ready_path = self.rpc_dir / "ready.json"
        while not ready_path.is_file():
            rc = self._proc.poll()
            if rc is not None:
                raise RuntimeError(f"RL worker group exited prematurely (code={rc})")
            time.sleep(0.01)
        ready = json.loads(ready_path.read_text(encoding="utf-8"))
        self.build_s = float(ready.get("build_s", 0.0))

    def call(self, cmd_obj: dict[str, Any]) -> Any:
        assert self._proc is not None
        seq = self._seq
        self._seq += 1
        cmd_path = self.rpc_dir / f"cmd_{seq:04d}.json"
        resp_path = self.rpc_dir / f"resp_{seq:04d}.json"
        tmp = cmd_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(cmd_obj, indent=2), encoding="utf-8")
        os.replace(tmp, cmd_path)
        while not resp_path.is_file():
            rc = self._proc.poll()
            if rc is not None:
                raise RuntimeError(
                    f"RL worker crashed during {cmd_obj.get('cmd')} (code={rc})"
                )
            time.sleep(0.005)
        return json.loads(resp_path.read_text(encoding="utf-8"))

    def close(self, *, failed: bool = False) -> None:
        if self._proc is None:
            return
        if self._proc.poll() is None:
            try:
                seq = self._seq
                cmd_path = self.rpc_dir / f"cmd_{seq:04d}.json"
                tmp = cmd_path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"cmd": "stop"}), encoding="utf-8")
                os.replace(tmp, cmd_path)
                self._proc.wait(timeout=15)
            except (OSError, subprocess.SubprocessError):
                self._proc.terminate()
                try:
                    self._proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self._proc.kill()
        if self._proc.returncode not in (0, None) and not failed:
            raise RuntimeError(
                f"RL worker failed on exit (code={self._proc.returncode})"
            )


@contextmanager
def _open_rl_worker_group(
    case: dict[str, Any], rpc_dir: Path
) -> Iterator[_RlWorkerGroup]:
    grp = _RlWorkerGroup(case, rpc_dir)
    grp.start()
    failed = False
    try:
        yield grp
    except BaseException:
        failed = True
        raise
    finally:
        grp.close(failed=failed)


def run_rl_simulation(
    *,
    model_cfg: ModelConfig,
    engine: str = "gdcp-megatron",
    fmt: str = "safetensors",
    state: str = "adamw-master",
    device: str = "meta",
    sink: str = "check",
    pattern: str = "pos",
    parallel: dict[str, Any],
    target_root: Path,
    cold_load_model: bool = True,
    cold_load_dir: Path | None = None,
    rl_steps: int = 2,
    save_interval: int = 1,
    rollout_s: float | None = None,
    train_s: float | None = None,
    update_weights_s: float | None = None,
    auto_timing: bool = False,
    gpu_tflops: float = 148.0,
    link_gbps: float = 12.0,
    simulate_sleep: bool = True,
    reshard: dict[str, Any] | None = None,
    post_reshard_steps: int = 1,
    global_steps: int = 1,
    prompt_data: Path | str | None = None,
    inline_prompts: list[str] | None = None,
    input_key: str = "prompt",
    label_key: str | None = "label",
    tokenizer_path: Path | str | None = None,
    apply_chat_template: bool = True,
    rollout_shuffle: bool = False,
    rollout_batch_size: int = 4,
    n_samples_per_prompt: int = 4,
    max_prompt_len: int = 1024,
    max_response_len: int = 256,
    micro_batch_size: int = 1,
    rm_type: str = "math",
    advantage_estimator: str = "grpo",
    rollout_mode: str = "inproc",
    ring_mib: int = 16,
    trace_io: bool = False,
    allow_divergent_replicas: bool = False,
    compute_pause_ms: float = 0.0,
    native_fsync: bool = False,
    native_threads: int = 1,
    keep_checkpoints: bool = False,
    instrument: bool = True,
    accessor_gbps: float = 0.0,
    callwatch_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute full Miles RL lifecycle on CPU/Meta: Cold Load -> [Rollout+Train+Save+UpdateWeights]* -> (Reshard Resume)."""
    target_root = target_root.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    estimate = estimate_logical_bytes(model_cfg, state)
    prompts = load_prompts(
        prompt_data,
        inline_prompts=inline_prompts,
        input_key=input_key,
        label_key=label_key,
        shuffle=rollout_shuffle,
    )
    tokenizer = load_cpu_tokenizer(tokenizer_path, vocab_size=model_cfg.vocab_size)
    rollout_mgr = CpuRolloutManager(
        tokenizer=tokenizer,
        prompts=prompts,
        rollout_batch_size=rollout_batch_size,
        n_samples_per_prompt=n_samples_per_prompt,
        max_prompt_len=max_prompt_len,
        max_response_len=max_response_len,
        micro_batch_size=micro_batch_size,
        apply_chat_template=apply_chat_template,
        rm_type=rm_type,
        advantage_estimator=advantage_estimator,
        rollout_mode=rollout_mode,
    )

    base_case = _build_base_case(
        model_cfg=model_cfg,
        engine=engine,
        fmt=fmt,
        state=state,
        device=device,
        sink=sink,
        pattern=pattern,
        parallel=parallel,
        ring_mib=ring_mib,
        trace_io=trace_io,
        allow_divergent_replicas=allow_divergent_replicas,
        compute_pause_ms=compute_pause_ms,
        native_fsync=native_fsync,
        native_threads=native_threads,
        instrument=instrument,
        accessor_gbps=accessor_gbps,
        global_steps=global_steps,
        callwatch_dir=callwatch_dir,
    )

    with TemporaryDirectory(prefix="ckpt-sim-rl-") as tmp:
        work_dir = Path(tmp)
        run_root = target_root / f"rl_{engine}_{device}_{fmt}_{model_cfg.name}"
        ckpt_root = run_root / "checkpoints"
        auto_cold_dir = run_root / "cold_init"
        shutil.rmtree(run_root, ignore_errors=True)
        ckpt_root.mkdir(parents=True, exist_ok=True)

        phases: list[dict[str, Any]] = []
        steps_timeline: list[dict[str, Any]] = []
        total_storage_wall_s = 0.0
        total_compute_sim_s = 0.0
        last_saved_step: int | None = None
        last_saved_dir: Path | None = None

        try:
            # Optional pre-run seed for cold model weights when user has no existing cold checkpoint.
            resolved_cold_dir = cold_load_dir
            if cold_load_model and resolved_cold_dir is None:
                seed_target = (
                    auto_cold_dir / "global_step_1"
                    if engine == "native-dcp"
                    else auto_cold_dir
                )
                seed_case = {
                    **base_case,
                    "state": "model",
                    "global_steps": 1,
                    "callwatch_dir": None,
                }
                _launch_phase(
                    seed_case,
                    mode="save",
                    phase_label="cold_seed",
                    ckpt_dir=seed_target,
                    work_dir=work_dir,
                )
                resolved_cold_dir = (
                    seed_target if engine == "native-dcp" else auto_cold_dir
                )

            t_rl0 = time.perf_counter()

            def _run_segment(
                seg_case: dict[str, Any],
                *,
                seg_name: str,
                rpc_sub: str,
                do_cold_load: bool,
                do_resume_load: bool,
                resume_step: int | None,
                resume_path: Path | None,
                start_step: int,
                num_steps: int,
                label_prefix: str,
            ) -> None:
                nonlocal \
                    total_storage_wall_s, \
                    total_compute_sim_s, \
                    last_saved_step, \
                    last_saved_dir
                seg_par = seg_case["parallel"]
                with _open_rl_worker_group(seg_case, work_dir / rpc_sub) as grp:
                    if do_cold_load and resolved_cold_dir is not None:
                        ranks = grp.call(
                            {
                                "cmd": "cold_load",
                                "phase_label": "cold_load_model",
                                "ckpt_dir": str(resolved_cold_dir),
                                "global_steps": 1,
                                "load_opt": False,
                            }
                        )
                        ph = _summarize_phase("cold_load_model", ranks)
                        phases.append(ph)
                        total_storage_wall_s += ph["wall_s"]
                        steps_timeline.append(
                            {
                                "event": "cold_load_model",
                                "stage": seg_name,
                                "storage_wall_s": ph["wall_s"],
                                "moved_bytes": ph["moved_bytes"],
                                "byte_verified": ph["byte_verified"],
                            }
                        )

                    if (
                        do_resume_load
                        and resume_path is not None
                        and resume_step is not None
                    ):
                        ranks = grp.call(
                            {
                                "cmd": "resume_load",
                                "phase_label": "reshard_resume_load",
                                "ckpt_dir": str(resume_path),
                                "global_steps": resume_step,
                                "load_opt": True,
                            }
                        )
                        ph = _summarize_phase("reshard_resume_load", ranks)
                        ph["loaded_iteration"] = max(
                            int(r.get("loaded_iteration", resume_step)) for r in ranks
                        )
                        phases.append(ph)
                        total_storage_wall_s += ph["wall_s"]
                        steps_timeline.append(
                            {
                                "event": "reshard_resume_load",
                                "stage": seg_name,
                                "resume_step": resume_step,
                                "loaded_iteration": ph["loaded_iteration"],
                                "parallel": seg_par,
                                "storage_wall_s": ph["wall_s"],
                                "moved_bytes": ph["moved_bytes"],
                                "byte_verified": ph["byte_verified"],
                            }
                        )

                    for offset in range(num_steps):
                        step = start_step + offset
                        batch = rollout_mgr.generate_step(rollout_id=step)
                        if auto_timing:
                            timing = estimate_rl_step_timing(
                                model_cfg,
                                world_size=int(seg_par["world_size"]),
                                tp=int(seg_par.get("tp", 1)),
                                dp=int(seg_par.get("dp", seg_par.get("dp_shard", 1))),
                                pp=int(seg_par.get("pp", 1)),
                                total_tokens=batch["total_tokens"],
                                response_tokens=batch["response_tokens_total"],
                                num_samples=batch["num_samples"],
                                gpu_tflops=gpu_tflops,
                                link_gbps=link_gbps,
                                rollout_s_override=rollout_s,
                                train_s_override=train_s,
                                update_weights_s_override=update_weights_s,
                            )
                        else:
                            timing = {
                                "rollout_s": float(rollout_s or 0.0),
                                "train_s": float(train_s or 0.0),
                                "update_weights_s": float(update_weights_s or 0.0),
                            }

                        if simulate_sleep and timing["rollout_s"] > 0:
                            time.sleep(timing["rollout_s"])

                        train_resp = grp.call(
                            {
                                "cmd": "train_step",
                                "step": step,
                                "train_s": timing["train_s"],
                                "simulate_sleep": simulate_sleep,
                                "micro_batches": batch["micro_batches"],
                            }
                        )

                        saved_phase: str | None = None
                        save_wall_s = 0.0
                        if save_interval > 0 and (step % save_interval == 0):
                            save_target = (
                                ckpt_root / f"global_step_{step}"
                                if engine == "native-dcp"
                                else ckpt_root
                            )
                            save_label = f"{label_prefix}save_step_{step}"
                            ranks = grp.call(
                                {
                                    "cmd": "save",
                                    "phase_label": save_label,
                                    "ckpt_dir": str(save_target),
                                    "global_steps": step,
                                }
                            )
                            ph = _summarize_phase(save_label, ranks)
                            phases.append(ph)
                            total_storage_wall_s += ph["wall_s"]
                            saved_phase = save_label
                            save_wall_s = ph["wall_s"]
                            last_saved_step = step
                            last_saved_dir = save_target

                        uw_resp = grp.call(
                            {
                                "cmd": "update_weights",
                                "step": step,
                                "update_weights_s": timing["update_weights_s"],
                                "simulate_sleep": simulate_sleep,
                            }
                        )
                        step_comp = (
                            timing["rollout_s"]
                            + timing["train_s"]
                            + timing["update_weights_s"]
                        )
                        total_compute_sim_s += step_comp
                        steps_timeline.append(
                            {
                                "event": "rl_step",
                                "stage": seg_name,
                                "step": step,
                                "parallel": seg_par,
                                "num_prompts": batch["num_prompts"],
                                "num_samples": batch["num_samples"],
                                "total_tokens": batch["total_tokens"],
                                "avg_prompt_len": batch["avg_prompt_len"],
                                "avg_response_len": batch["avg_response_len"],
                                "reward_mean": batch["reward_mean"],
                                "reward_std": batch["reward_std"],
                                "advantage_abs_mean": batch["advantage_abs_mean"],
                                "pg_loss_proxy": train_resp["pg_loss_proxy"],
                                "synced_tensors": uw_resp["synced_tensors"],
                                "rollout_sim_s": timing["rollout_s"],
                                "train_sim_s": timing["train_s"],
                                "update_weights_sim_s": timing["update_weights_s"],
                                "save_phase": saved_phase,
                                "save_wall_s": save_wall_s,
                                "sample_preview": batch["sample_preview"],
                            }
                        )

            _run_segment(
                base_case,
                seg_name="initial",
                rpc_sub="rpc_init",
                do_cold_load=cold_load_model,
                do_resume_load=False,
                resume_step=None,
                resume_path=None,
                start_step=global_steps,
                num_steps=rl_steps,
                label_prefix="",
            )

            if reshard is not None:
                if last_saved_step is None or last_saved_dir is None:
                    raise ValueError(
                        "reshard recovery requires at least one saved checkpoint; set save_interval <= rl_steps"
                    )
                rcase = {
                    **base_case,
                    "parallel": _merge_parallel(base_case["parallel"], reshard, engine),
                    "global_steps": last_saved_step,
                }
                _run_segment(
                    rcase,
                    seg_name="post_reshard",
                    rpc_sub="rpc_reshard",
                    do_cold_load=False,
                    do_resume_load=True,
                    resume_step=last_saved_step,
                    resume_path=last_saved_dir,
                    start_step=last_saved_step + 1,
                    num_steps=post_reshard_steps,
                    label_prefix="post_reshard_",
                )

            total_wall_s = round(time.perf_counter() - t_rl0, 4)
        finally:
            if not keep_checkpoints:
                shutil.rmtree(run_root, ignore_errors=True)

    return {
        "mode": "rl",
        "model": model_cfg.name,
        "engine": engine,
        "format": fmt,
        "state": state,
        "device": device,
        "sink": sink,
        "pattern": pattern,
        "accessor_gbps": accessor_gbps,
        "tokenizer_backend": tokenizer.backend,
        "prompt_count": len(prompts),
        "rollout_mode": rollout_mode,
        "rm_type": rm_type,
        "advantage_estimator": advantage_estimator,
        "logical_estimate": estimate,
        "total_wall_s": total_wall_s,
        "total_storage_wall_s": round(total_storage_wall_s, 4),
        "total_compute_sim_s": round(total_compute_sim_s, 4),
        "storage_fraction": round(total_storage_wall_s / max(total_wall_s, 1e-9), 4),
        "steps": steps_timeline,
        "phases": phases,
    }
