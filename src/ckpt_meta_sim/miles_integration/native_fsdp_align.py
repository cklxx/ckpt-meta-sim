"""Unmodified Miles FSDPTrainRayActor GPU vs CPU Meta-operator alignment worker & runner."""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import time
import types
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from typing import Any


def _rss_mib() -> float:
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return 0.0
    for line in status_path.read_text(encoding="utf-8").splitlines():
        if line.startswith("VmHWM:"):
            return round(int(line.split()[1]) / 1024.0, 2)
    return 0.0


def _dir_stats(root: Path) -> dict[str, Any]:
    files: dict[str, int] = {}
    total = 0
    if root.exists():
        for p in sorted(root.rglob("*")):
            if p.is_file():
                rel = p.relative_to(root).as_posix()
                sz = p.stat().st_size
                files[rel] = sz
                total += sz
    return {"num_files": len(files), "total_bytes": total, "files": files}


def _extract_miles_callwatch(path: Path, miles_pkg_root: str) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    all_targets: dict[str, int] = defaultdict(int)
    all_stacks: set[tuple[tuple[str, int, str], ...]] = set()
    rt_targets: dict[str, int] = defaultdict(int)
    rt_stacks: set[tuple[tuple[str, int, str], ...]] = set()

    prefix = miles_pkg_root.rstrip("/") + "/"
    for hit in raw.get("hits", []):
        frames = hit.get("frames", [])
        if not frames:
            continue
        leaf_path = str(frames[-1].get("path") or "")
        if not leaf_path.startswith(prefix):
            continue
        seq = tuple(
            (
                str(fr.get("path") or "").removeprefix(prefix),
                int(fr.get("line", 0)),
                str(fr.get("qualname") or fr.get("function") or ""),
            )
            for fr in frames
            if str(fr.get("path") or "").startswith(prefix)
        )
        if not seq:
            continue
        cnt = int(hit.get("count", 1))
        rel_leaf, _, qname = seq[-1]
        tkey = f"{rel_leaf}:{qname}"
        all_targets[tkey] += cnt
        all_stacks.add(seq)
        is_import_time = any(fn == "<module>" for _, _, fn in seq)
        if not is_import_time:
            rt_targets[tkey] += cnt
            rt_stacks.add(seq)
    return {
        "all_targets": dict(all_targets),
        "all_stacks": all_stacks,
        "rt_targets": dict(rt_targets),
        "rt_stacks": rt_stacks,
    }


def compare_miles_callwatch(
    gpu_cw_path: Path,
    meta_cw_path: Path,
    *,
    miles_pkg_root: str,
) -> dict[str, Any]:
    """Compare GPU vs CPU Meta-operator callwatch captures scoped to the Miles package."""
    g = _extract_miles_callwatch(gpu_cw_path, miles_pkg_root)
    m = _extract_miles_callwatch(meta_cw_path, miles_pkg_root)

    def _diff(
        gt: dict[str, int],
        mt: dict[str, int],
        gs: set[Any],
        ms: set[Any],
    ) -> dict[str, Any]:
        gk, mk = set(gt), set(mt)
        shared = sorted(gk & mk)
        cnt_diffs = {k: {"gpu": gt[k], "meta": mt[k]} for k in shared if gt[k] != mt[k]}
        union_s = len(gs | ms)
        shared_s = len(gs & ms)
        return {
            "gpu_targets": len(gk),
            "meta_targets": len(mk),
            "shared_targets": len(shared),
            "only_gpu_targets": sorted(gk - mk),
            "only_meta_targets": sorted(mk - gk),
            "target_count_mismatches": cnt_diffs,
            "gpu_stacks": len(gs),
            "meta_stacks": len(ms),
            "shared_stacks": shared_s,
            "stack_jaccard": round(shared_s / union_s, 4) if union_s else 1.0,
        }

    return {
        "all_stacks": _diff(g["all_targets"], m["all_targets"], g["all_stacks"], m["all_stacks"]),
        "runtime_only": _diff(g["rt_targets"], m["rt_targets"], g["rt_stacks"], m["rt_stacks"]),
    }


def compare_checkpoint_dirs(gpu_ckpt: dict[str, Any], meta_ckpt: dict[str, Any]) -> dict[str, Any]:
    g_files = gpu_ckpt.get("files") or {}
    m_files = meta_ckpt.get("files") or {}
    all_keys = sorted(set(g_files) | set(m_files))
    diffs: dict[str, dict[str, int | None]] = {}
    shard_diffs: dict[str, dict[str, int | None]] = {}
    for k in all_keys:
        gv = g_files.get(k)
        mv = m_files.get(k)
        if gv != mv:
            diffs[k] = {"gpu": gv, "meta": mv, "diff": (mv - gv) if (gv is not None and mv is not None) else None}
            if not k.endswith(".metadata") and not k.endswith("/meta.json") and k != "meta.json" and not k.startswith("events/"):
                shard_diffs[k] = diffs[k]
    return {
        "gpu_total_bytes": int(gpu_ckpt.get("total_bytes", 0)),
        "meta_total_bytes": int(meta_ckpt.get("total_bytes", 0)),
        "gpu_num_files": int(gpu_ckpt.get("num_files", 0)),
        "meta_num_files": int(meta_ckpt.get("num_files", 0)),
        "shard_bytes_exact_match": len(shard_diffs) == 0 and len(g_files) > 0,
        "shard_diffs": shard_diffs,
        "all_diffs": diffs,
    }


def run_native_miles_fsdp_alignment(
    *,
    hf_checkpoint: Path,
    target_root: Path,
    prompt_data: Path | None = None,
    world_size: int = 2,
    mode: str = "both",
    keep_fp32_master: bool = False,
    ring_mib: int = 16,
    save_pattern: str = "zero",
    with_callwatch: bool = True,
    miles_pkg_root: Path | None = None,
    timeout_s: float = 1800.0,
) -> dict[str, Any]:
    """Run unmodified Miles FSDPTrainRayActor in GPU and/or CPU Meta-operator mode and compare."""
    target_root = target_root.resolve()
    target_root.mkdir(parents=True, exist_ok=True)
    report_dir = target_root / "reports"
    report_dir.mkdir(parents=True, exist_ok=True)

    resolved_miles_pkg = miles_pkg_root
    if resolved_miles_pkg is None:
        import miles  # type: ignore[import-not-found]

        resolved_miles_pkg = Path(miles.__file__).resolve().parent

    modes_to_run = ("gpu", "meta") if mode == "both" else (mode,)
    results: dict[str, Any] = {}
    cw_files: dict[str, dict[int, Path]] = {}

    for run_mode in modes_to_run:
        work_dir = target_root / f"work_{run_mode}"
        ckpt_dir = work_dir / "checkpoints"
        if work_dir.exists():
            shutil.rmtree(work_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        if run_mode == "meta":
            env["CUDA_VISIBLE_DEVICES"] = ""
            env["TORCH_COMPILE_DISABLE"] = "1"
        env.setdefault("OMP_NUM_THREADS", "1")
        env.setdefault("MKL_NUM_THREADS", "1")

        worker_args = [
            "--sim-mode",
            run_mode,
            "--sim-work-dir",
            str(work_dir),
            "--sim-report-dir",
            str(report_dir),
            "--sim-ring-mib",
            str(ring_mib),
            "--sim-save-pattern",
            save_pattern,
            "--train-backend",
            "fsdp",
            "--distributed-backend",
            "gloo" if run_mode == "meta" else "nccl",
            "--hf-checkpoint",
            str(hf_checkpoint),
            "--save",
            str(ckpt_dir),
            "--load",
            str(ckpt_dir),
            "--global-batch-size",
            "4",
            "--micro-batch-size",
            "1",
            "--rollout-batch-size",
            "4",
            "--num-rollout",
            "1",
            "--n-samples-per-prompt",
            "1",
            "--rollout-max-response-len",
            "16",
            "--advantage-estimator",
            "grpo",
            "--optimizer",
            "adam",
            "--lr",
            "1e-6",
            "--actor-num-nodes",
            "1",
            "--actor-num-gpus-per-node",
            str(world_size),
            "--delay-split-train-data-by-dp",
            "--attn-implementation",
            "sdpa",
        ]
        if prompt_data is not None:
            worker_args.extend(["--sim-prompt-data", str(prompt_data)])
        if not keep_fp32_master:
            worker_args.append("--no-keep-fp32-master")

        cmd = [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc_per_node={world_size}",
        ]
        if with_callwatch:
            cw_out = report_dir / f"cw_{run_mode}"
            cw_out.mkdir(parents=True, exist_ok=True)
            wrapper = (
                'exec "$1" -m callwatch --max-user-code-stack-length -1 -f json -q '
                '--allowed-dirs "$2" -o "$3/rank_${RANK:-0}.json" "$4" "${@:5}"'
            )
            cmd.extend(
                [
                    "--no-python",
                    "bash",
                    "-c",
                    wrapper,
                    "_",
                    sys.executable,
                    str(resolved_miles_pkg),
                    str(cw_out),
                    str(Path(__file__).resolve()),
                    *worker_args,
                ]
            )
            cw_files[run_mode] = {r: cw_out / f"rank_{r}.json" for r in range(world_size)}
        else:
            cmd.extend(["-m", "ckpt_meta_sim.miles_integration.native_fsdp_align", *worker_args])

        proc = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Native Miles FSDP align ({run_mode}) failed (rc={proc.returncode}):\n"
                f"--- STDOUT ---\n{proc.stdout[-3000:]}\n"
                f"--- STDERR ---\n{proc.stderr[-3000:]}"
            )
        summary_file = report_dir / f"miles_fsdp_{run_mode}.json"
        results[run_mode] = json.loads(summary_file.read_text(encoding="utf-8"))

    report: dict[str, Any] = {
        "mode": mode,
        "world_size": world_size,
        "hf_checkpoint": str(hf_checkpoint),
        "keep_fp32_master": keep_fp32_master,
        "ring_mib": ring_mib,
        "runs": results,
    }
    if "gpu" in results and "meta" in results:
        report["checkpoint_comparison"] = compare_checkpoint_dirs(
            results["gpu"]["checkpoint"], results["meta"]["checkpoint"]
        )
        if with_callwatch:
            cw_cmp: dict[str, Any] = {}
            for r in range(world_size):
                gf = cw_files["gpu"][r]
                mf = cw_files["meta"][r]
                if gf.is_file() and mf.is_file():
                    cw_cmp[f"rank_{r}"] = compare_miles_callwatch(
                        gf, mf, miles_pkg_root=str(resolved_miles_pkg)
                    )
            report["callwatch_comparison"] = cw_cmp
    return report


def _worker_main() -> None:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--sim-mode", choices=("gpu", "meta"), required=True)
    pre.add_argument("--sim-work-dir", required=True)
    pre.add_argument("--sim-report-dir", required=True)
    pre.add_argument("--sim-prompt-data", default=None)
    pre.add_argument("--sim-ring-mib", type=int, default=16)
    pre.add_argument("--sim-save-pattern", default="zero", choices=("zero", "fast"))
    sim_args, rest = pre.parse_known_args()
    sys.argv = [sys.argv[0], *rest]

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if sim_args.sim_mode == "meta":
        from ckpt_meta_sim.meta_operator import install_meta_compute_hooks, meta_compute_context

        install_meta_compute_hooks(
            world_size=world_size,
            local_rank=local_rank,
            ring_mib=sim_args.sim_ring_mib,
            save_pattern=sim_args.sim_save_pattern,
        )
        ctx = meta_compute_context()
    else:
        ctx = nullcontext()

    import torch
    import torch.distributed as dist
    from transformers import AutoTokenizer

    import miles.ray.train_actor as miles_train_actor  # type: ignore[import-not-found]
    import miles.utils.arguments as miles_args_mod  # type: ignore[import-not-found]
    import miles.utils.object_store as miles_obj_store  # type: ignore[import-not-found]
    from miles.backends.fsdp_utils import checkpoint as fsdp_ckpt  # type: ignore[import-not-found]
    from miles.backends.fsdp_utils.actor import FSDPTrainRayActor  # type: ignore[import-not-found]
    from miles.backends.megatron_utils.megatron_config import MegatronTrainerConfig  # type: ignore[import-not-found]
    from miles.ray.rollout.train_data_conversion import convert_samples_to_train_data  # type: ignore[import-not-found]
    from miles.utils.args.trainer_utils import compute_trainer_config  # type: ignore[import-not-found]
    from miles.utils.ft_utils.indep_dp import IndepDPInfo  # type: ignore[import-not-found]
    from miles.utils.types import Sample  # type: ignore[import-not-found]

    class _InMemoryObjectStore(miles_obj_store.BaseObjectStore):
        def __init__(self) -> None:
            self._data: dict[int, object] = {}
            self._next = 0

        def put(self, value: Any, value_spec: Any = None) -> Any:
            key = self._next
            self._next += 1
            self._data[key] = value
            return types.SimpleNamespace(id=key)

        def get(self, ref: Any) -> Any:
            val = copy.deepcopy(self._data[ref.id])
            return miles_obj_store.ObjectStoreGetResult(value=val, release_fn=lambda _: None)

        def remove(self, ref: Any) -> None:
            self._data.pop(ref.id, None)

    work_dir = Path(sim_args.sim_work_dir)
    report_dir = Path(sim_args.sim_report_dir)
    ckpt_dir = work_dir / "checkpoints"
    if rank == 0:
        work_dir.mkdir(parents=True, exist_ok=True)
        report_dir.mkdir(parents=True, exist_ok=True)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    all_cfg = miles_args_mod.parse_args()
    trainer_spec = MegatronTrainerConfig(
        trainer_id="actor", model_id=None, role="actor", actor_index=0, overrides={}
    )
    trainer_cfg = compute_trainer_config(all_cfg, trainer_spec)
    miles_train_actor.get_local_gpu_id = lambda: local_rank

    actor = FSDPTrainRayActor(
        args=trainer_cfg,
        world_size=world_size,
        rank=rank,
        role="actor",
        cell_index=0,
    )
    store = _InMemoryObjectStore()
    miles_obj_store._INSTANCE = store

    def _build_samples() -> list[Sample]:
        tok = AutoTokenizer.from_pretrained(str(trainer_cfg.hf_checkpoint))
        rows: list[dict[str, Any]] = []
        if sim_args.sim_prompt_data and Path(sim_args.sim_prompt_data).is_file():
            with Path(sim_args.sim_prompt_data).open(encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if i >= 4:
                        break
                    rows.append(json.loads(line))
        while len(rows) < 4:
            idx = len(rows)
            rows.append({"question": f"Solve problem {idx}: what is {idx + 2} + {idx + 3}?"})
        out_samples: list[Sample] = []
        for idx, row in enumerate(rows[:4]):
            prompt_text = str(row.get("question") or row.get("prompt") or f"Solve {idx}")
            prompt_ids = tok.encode(prompt_text, add_special_tokens=False)[:24]
            resp_text = f"Let us compute step by step. Answer: \\boxed{{{idx + 5}}}"
            resp_ids = tok.encode(resp_text, add_special_tokens=False)[:16]
            out_samples.append(
                Sample(
                    index=idx,
                    rollout_id=idx,
                    prompt=prompt_text,
                    tokens=prompt_ids + resp_ids,
                    response_length=len(resp_ids),
                    reward=float(idx % 2),
                    status=Sample.Status.COMPLETED,
                    loss_mask=[1] * len(resp_ids),
                    rollout_log_probs=[-0.5] * len(resp_ids),
                )
            )
        return out_samples

    timings: dict[str, float] = {}
    with ctx:
        t0 = time.perf_counter()
        actor.init(
            trainer_cfg,
            "actor",
            ckpt_load_config=None,
            with_ref=False,
            with_opd_teacher=False,
            recv_ckpt_src_rank=None,
            indep_dp_info=IndepDPInfo.create_trivial(),
            indep_dp_store_addr=None,
        )
        timings["init_s"] = round(time.perf_counter() - t0, 4)

        samples = _build_samples()
        train_data = convert_samples_to_train_data(all_cfg, samples, {}, None, None)
        ref = store.put(train_data)

        t1 = time.perf_counter()
        out = actor.train(rollout_id=0, rollout_data_ref=ref)
        timings["train_step_s"] = round(time.perf_counter() - t1, 4)

        t2 = time.perf_counter()
        actor.save_model(rollout_id=0)
        timings["save_ckpt_s"] = round(time.perf_counter() - t2, 4)

        t3 = time.perf_counter()
        it = actor.weight_updater._hf_weight_iterator
        buckets = list(it.iter_hf_weights(None, materialize=True))
        synced_tensors = sum(len(b) for b in buckets)
        timings["weight_sync_s"] = round(time.perf_counter() - t3, 4)

        t4 = time.perf_counter()
        payload = fsdp_ckpt.load(actor)
        fsdp_ckpt.finalize_load(actor, payload)
        timings["load_ckpt_s"] = round(time.perf_counter() - t4, 4)

    ckpt_stats = _dir_stats(ckpt_dir)
    gpu_peak_mib = 0.0
    if sim_args.sim_mode == "gpu" and torch.cuda.is_available():
        gpu_peak_mib = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2)

    if rank == 0:
        summary = {
            "mode": sim_args.sim_mode,
            "world_size": world_size,
            "outcome": str(out.outcome),
            "synced_tensors": synced_tensors,
            "num_weight_buckets": len(buckets),
            "load_resumed_iteration": None if payload is None else payload.get("iteration"),
            "timings": timings,
            "peak_rss_mib": _rss_mib(),
            "gpu_peak_mib": gpu_peak_mib,
            "checkpoint": ckpt_stats,
        }
        (report_dir / f"miles_fsdp_{sim_args.sim_mode}.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(
            f"[MILES-ALIGN {sim_args.sim_mode.upper()}]",
            json.dumps({k: v for k, v in summary.items() if k != "checkpoint"}),
            flush=True,
        )

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    _worker_main()
