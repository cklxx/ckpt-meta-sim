"""Multi-rank pure-CPU Gloo worker driving save/load stress from device='meta' tensors."""

from __future__ import annotations

import json
import os
import sys
import uuid
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
from typing import Any

import torch
import torch.distributed as dist

from .engines import GdcpFSDP2Engine, GdcpMegatronEngine, NativeDcpEngine
from .fsdp2_builder import FSDP2ParallelSpec, build_fsdp2_state
from .megatron_builder import (
    MegatronParallelSpec,
    build_megatron_state,
    megatron_dcp_state_dict,
)
from .models import ModelConfig


def _dir_stats(path: Path) -> tuple[int, int]:
    files = 0
    total = 0
    if not path.exists():
        return 0, 0
    for root, _, names in os.walk(path):
        for name in names:
            fp = Path(root) / name
            if fp.is_file():
                files += 1
                total += fp.stat().st_size
    return files, total


def _step_dir(base: Path, engine_name: str, global_steps: int = 1) -> Path:
    if engine_name == "native-dcp" or (base / "gdcp_manifest.json").is_file():
        return base
    cand = base / f"global_step_{global_steps}"
    return cand if cand.exists() else base


def build_worker_state(
    cfg: dict[str, Any],
    *,
    state_mode: str,
    loading: bool,
    global_steps: int,
) -> tuple[Any, str]:
    world = dist.get_world_size()
    model_cfg = ModelConfig(**cfg["model"])
    par = cfg["parallel"]
    engine_name = cfg["engine"]
    device = cfg.get("device", "meta")
    builder_device = (
        f"cuda:{torch.cuda.current_device()}" if device == "cuda" else device
    )
    if engine_name == "gdcp-megatron":
        spec = MegatronParallelSpec(
            world_size=world,
            tp=int(par.get("tp", 1)),
            dp=int(par.get("dp", world)),
            pp=int(par.get("pp", 1)),
            ep=int(par.get("ep", 1)),
        )
        state_obj, _ = build_megatron_state(
            model_cfg,
            spec,
            device=builder_device,
            state=state_mode,
            loading=loading,
            iteration=global_steps,
        )
        return state_obj, builder_device
    if engine_name == "gdcp-fsdp2":
        dp_rep = int(par.get("dp_replicate", 1))
        tp = int(par.get("tp", 1))
        dp_shard = int(par.get("dp_shard", world // (dp_rep * tp)))
        fspec = FSDP2ParallelSpec(
            world_size=world,
            dp_replicate=dp_rep,
            dp_shard=dp_shard,
            tp=tp,
            placement_policy=par.get("placement_policy", "default"),
        )
        state_obj = build_fsdp2_state(
            model_cfg,
            fspec,
            device=builder_device,
            state=state_mode,
            loading=loading,
        )
        return state_obj, builder_device
    if engine_name == "native-dcp":
        if par.get("layout_family", "fsdp2") == "megatron":
            mspec = MegatronParallelSpec(
                world_size=world,
                tp=int(par.get("tp", 1)),
                dp=int(par.get("dp", world)),
                pp=int(par.get("pp", 1)),
            )
            state_obj = megatron_dcp_state_dict(
                model_cfg, mspec, device=builder_device, state=state_mode
            )
        else:
            dp_rep = int(par.get("dp_replicate", 1))
            tp = int(par.get("tp", 1))
            dp_shard = int(par.get("dp_shard", world // (dp_rep * tp)))
            fspec = FSDP2ParallelSpec(
                world_size=world,
                dp_replicate=dp_rep,
                dp_shard=dp_shard,
                tp=tp,
                placement_policy=par.get("placement_policy", "default"),
            )
            raw = build_fsdp2_state(
                model_cfg, fspec, device=builder_device, state=state_mode, loading=False
            )
            state_obj = {k: v.state_dict() for k, v in raw.items()}
        return state_obj, builder_device
    raise ValueError(f"Unsupported engine: {engine_name!r}")


def run_worker_transfer(
    cfg: dict[str, Any],
    *,
    mode: str,
    ckpt_dir: Path,
    state_obj: Any,
    global_steps: int,
) -> dict[str, Any]:
    rank = dist.get_rank()
    world = dist.get_world_size()
    model_cfg = ModelConfig(**cfg["model"])
    engine_name = cfg["engine"]
    device = cfg.get("device", "meta")
    instrument = bool(cfg.get("instrument", True))
    sink = cfg.get("sink", "check")
    pattern = cfg.get("pattern", "pos")
    ring_bytes = int(cfg.get("ring_mib", 16)) << 20
    fmt = cfg.get("format", "dcp" if engine_name == "native-dcp" else "safetensors")
    accessor_gbps = float(cfg.get("accessor_gbps", 0.0))

    target = (
        ckpt_dir if mode == "save" else _step_dir(ckpt_dir, engine_name, global_steps)
    )
    if rank == 0 and mode == "save":
        target.mkdir(parents=True, exist_ok=True)

    dist.barrier()
    t0 = perf_counter()
    expected_scalar_step = float(cfg.get("expected_scalar_step", 7.0))
    if engine_name == "gdcp-megatron":
        stats = GdcpMegatronEngine().transfer(
            mode=mode,
            path=target,
            state=state_obj,
            fmt=fmt,
            device=device,
            sink=sink,
            pattern=pattern,
            ring_bytes=ring_bytes,
            trace_io=bool(cfg.get("trace_io", False)),
            allow_divergent_replicas=bool(cfg.get("allow_divergent_replicas", False)),
            compute_pause_ms=float(cfg.get("compute_pause_ms", 0.0)),
            unpadded_vocab_size=model_cfg.unpadded_vocab_size,
            instrument=instrument,
            accessor_gbps=accessor_gbps,
            global_steps=global_steps,
            expected_scalar_step=expected_scalar_step,
        )
    elif engine_name == "gdcp-fsdp2":
        stats = GdcpFSDP2Engine().transfer(
            mode=mode,
            path=target,
            state=state_obj,
            fmt=fmt,
            device=device,
            sink=sink,
            pattern=pattern,
            ring_bytes=ring_bytes,
            trace_io=bool(cfg.get("trace_io", False)),
            allow_divergent_replicas=bool(cfg.get("allow_divergent_replicas", False)),
            compute_pause_ms=float(cfg.get("compute_pause_ms", 0.0)),
            instrument=instrument,
            accessor_gbps=accessor_gbps,
            global_steps=global_steps,
            expected_scalar_step=expected_scalar_step,
        )
    else:
        stats = NativeDcpEngine().transfer(
            mode=mode,
            path=target,
            state=state_obj,
            device=device,
            sink=sink,
            pattern=pattern,
            ring_bytes=ring_bytes,
            fsync=bool(cfg.get("native_fsync", False)),
            thread_count=int(cfg.get("native_threads", 1)),
            compute_pause_ms=float(cfg.get("compute_pause_ms", 0.0)),
            instrument=instrument,
            accessor_gbps=accessor_gbps,
            global_steps=global_steps,
        )
    dist.barrier()
    wall_s = perf_counter() - t0
    n_files, disk_bytes = (
        _dir_stats(_step_dir(ckpt_dir, engine_name, global_steps))
        if rank == 0
        else (0, 0)
    )
    return {
        "rank": rank,
        "world_size": world,
        "barrier_wall_s": wall_s,
        **stats,
        "disk_files": n_files,
        "disk_bytes": disk_bytes,
    }


def _run_phase(cfg: dict[str, Any], mode: str, ckpt_dir: Path, out_file: Path) -> None:
    rank = dist.get_rank()
    world = dist.get_world_size()
    state_mode = cfg.get("state", "adamw-master")
    global_steps = int(cfg.get("global_steps", 1))
    t_build0 = perf_counter()
    state_obj, _ = build_worker_state(
        cfg, state_mode=state_mode, loading=(mode == "load"), global_steps=global_steps
    )
    build_s = perf_counter() - t_build0
    record = {
        "build_s": build_s,
        **run_worker_transfer(
            cfg,
            mode=mode,
            ckpt_dir=ckpt_dir,
            state_obj=state_obj,
            global_steps=global_steps,
        ),
    }
    gathered: list[Any] = [None] * world
    dist.all_gather_object(gathered, record)
    if rank == 0:
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(json.dumps(gathered, indent=2))


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cfg_path, mode, ckpt_dir, out_file, *extra = args
    cfg = json.loads(Path(cfg_path).read_text())
    device = cfg.get("device", "meta")
    backend = "nccl" if device == "cuda" else "gloo"
    if device == "cuda":
        local_rank = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local_rank)
    if extra == ["--single"]:
        store = (
            Path(out_file).resolve().parent / f"{backend}-{uuid.uuid4().hex}"
        ).as_uri()
        dist.init_process_group(backend, init_method=store, rank=0, world_size=1)
    else:
        dist.init_process_group(backend)
    try:
        with nullcontext():
            _run_phase(cfg, mode, Path(ckpt_dir), Path(out_file))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
