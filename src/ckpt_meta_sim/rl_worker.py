"""Persistent multi-rank RL actor worker executing Miles RL stages on Meta/CPU/GPU."""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from .worker import build_worker_state, run_worker_transfer


def _atomic_write_json(path: Path, payload: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _model_only_view(state_obj: Any, engine_name: str) -> Any:
    if isinstance(state_obj, dict):
        if engine_name == "native-dcp" and "model" not in state_obj:
            return {
                k: v
                for k, v in state_obj.items()
                if k == "model" or k.startswith("model.")
            }
        if "model" in state_obj:
            return {"model": state_obj["model"]}
    return state_obj


def _iter_model_tensors(state_obj: Any, engine_name: str) -> tuple[int, int]:
    view = _model_only_view(state_obj, engine_name)
    tensors = 0
    numels = 0
    if engine_name == "native-dcp" and isinstance(view, dict):
        for v in view.values():
            if hasattr(v, "numel"):
                tensors += 1
                numels += int(v.numel())
        return tensors, numels
    chunks = view.get("model") if isinstance(view, dict) else view
    if isinstance(chunks, list):
        for mod in chunks:
            for p in mod.parameters():
                tensors += 1
                numels += int(p.numel())
    elif hasattr(chunks, "parameters"):
        for p in chunks.parameters():
            tensors += 1
            numels += int(p.numel())
    elif isinstance(chunks, dict):
        for v in chunks.values():
            if hasattr(v, "numel"):
                tensors += 1
                numels += int(v.numel())
    return tensors, numels


def _advance_step_state(state_obj: Any, step: int) -> None:
    if not isinstance(state_obj, dict):
        return
    if "extra_state" in state_obj or isinstance(state_obj.get("model"), list):
        state_obj["extra_state"] = {
            "iteration": int(step),
            "opt_param_scheduler": {"lr": 2e-6, "num_steps": int(step)},
        }
    opt = state_obj.get("optimizer")
    chained = getattr(opt, "chained_optimizers", None)
    opts = chained if chained is not None else ([opt] if opt is not None else [])
    for sub in opts:
        inner = getattr(sub, "optimizer", sub)
        state_map = getattr(inner, "state", None)
        if isinstance(state_map, dict):
            for slots in state_map.values():
                if isinstance(slots, dict) and isinstance(
                    slots.get("step"), torch.Tensor
                ):
                    slots["step"].fill_(float(step))


@contextmanager
def _maybe_callwatch_ctx(
    *, callwatch_dir: Path | None, phase_label: str, rank: int, gdcp_root: Path | None
) -> Iterator[None]:
    if callwatch_dir is None or rank != 0 or gdcp_root is None:
        yield
        return
    from callwatch.matcher import DirectoryMatcher
    from callwatch.recorder import Recorder

    callwatch_dir.mkdir(parents=True, exist_ok=True)
    out_path = callwatch_dir / f"{phase_label}_rank_0.json"
    with open(out_path, "w", encoding="utf-8") as fp:
        rec = Recorder(
            DirectoryMatcher([gdcp_root]),
            fmt="json",
            filter="c_native",
            full=False,
            stream=fp,
        )
        rec.start()
        try:
            yield
        finally:
            rec.stop()
            rec.finish()


def _detect_gdcp_dir() -> Path | None:
    try:
        import gdcp

        return Path(gdcp.__file__).resolve().parent.parent
    except ImportError:
        return None


def _run_loop(cfg: dict[str, Any], rpc_dir: Path, parent_pid: int) -> None:
    rank = dist.get_rank()
    world = dist.get_world_size()
    engine_name = cfg["engine"]
    state_mode = cfg.get("state", "adamw-master")
    init_step = int(cfg.get("global_steps", 1))
    cw_raw = cfg.get("callwatch_dir")
    cw_dir = Path(cw_raw) if cw_raw else None
    gdcp_root = _detect_gdcp_dir() if cw_dir is not None else None

    t_build0 = time.perf_counter()
    state_obj, _ = build_worker_state(
        cfg, state_mode=state_mode, loading=False, global_steps=init_step
    )
    build_s = round(time.perf_counter() - t_build0, 4)

    if rank == 0:
        _atomic_write_json(
            rpc_dir / "ready.json", {"rank": 0, "world": world, "build_s": build_s}
        )

    seq = 0
    while True:
        cmd_obj: dict[str, Any] | None = None
        if rank == 0:
            cmd_path = rpc_dir / f"cmd_{seq:04d}.json"
            while not cmd_path.is_file():
                try:
                    os.kill(parent_pid, 0)
                except OSError:
                    cmd_obj = {"cmd": "stop"}
                    break
                time.sleep(0.005)
            if cmd_obj is None:
                cmd_obj = json.loads(cmd_path.read_text(encoding="utf-8"))
        box = [cmd_obj]
        dist.broadcast_object_list(box, src=0)
        cmd = box[0]
        assert isinstance(cmd, dict)
        op = cmd["cmd"]
        if op == "stop":
            break

        resp_payload: Any = None
        if op in ("cold_load", "resume_load", "save"):
            phase_label = str(cmd["phase_label"])
            ckpt_dir = Path(cmd["ckpt_dir"])
            step = int(cmd.get("global_steps", init_step))
            load_opt = bool(cmd.get("load_opt", True))
            if op == "cold_load" or (op == "resume_load" and not load_opt):
                xfer_state = _model_only_view(state_obj, engine_name)
                mode = "load"
            elif op == "resume_load":
                if isinstance(state_obj, dict) and "extra_state" in state_obj:
                    state_obj["extra_state"] = {}
                xfer_state = state_obj
                mode = "load"
            else:
                _advance_step_state(state_obj, step)
                xfer_state = state_obj
                mode = "save"

            use_cw = bool(cmd.get("callwatch", True)) and cw_dir is not None
            ctx = (
                _maybe_callwatch_ctx(
                    callwatch_dir=cw_dir,
                    phase_label=phase_label,
                    rank=rank,
                    gdcp_root=gdcp_root,
                )
                if use_cw
                else nullcontext()
            )
            with ctx:
                rec = run_worker_transfer(
                    cfg,
                    mode=mode,
                    ckpt_dir=ckpt_dir,
                    state_obj=xfer_state,
                    global_steps=step,
                )
            loaded_iter = (
                int((state_obj.get("extra_state") or {}).get("iteration", step))
                if (op == "resume_load" and load_opt and isinstance(state_obj, dict))
                else step
            )
            rec["build_s"] = build_s
            rec["loaded_iteration"] = loaded_iter
            gathered: list[Any] = [None] * world
            dist.all_gather_object(gathered, rec)
            resp_payload = gathered
        elif op == "train_step":
            step = int(cmd["step"])
            train_s = float(cmd.get("train_s", 0.0))
            sim_sleep = bool(cmd.get("simulate_sleep", False))
            micros = cmd.get("micro_batches", [])
            t0 = time.perf_counter()
            # Mirror Megatron forward/backward scalar reduction across microbatches on CPU.
            losses = [
                abs(float(m.get("mean_advantage", 0.0)))
                * abs(float(m.get("mean_rollout_logprob", -0.5)))
                for m in micros
            ]
            if sim_sleep and train_s > 0:
                time.sleep(train_s)
            _advance_step_state(state_obj, step)
            dist.barrier()
            wall = time.perf_counter() - t0
            if rank == 0:
                resp_payload = {
                    "step": step,
                    "actor_train_wall_s": round(wall, 4),
                    "microbatches_processed": len(micros),
                    "pg_loss_proxy": round(sum(losses) / max(1, len(losses)), 5),
                }
        elif op == "update_weights":
            step = int(cmd["step"])
            uw_s = float(cmd.get("update_weights_s", 0.0))
            sim_sleep = bool(cmd.get("simulate_sleep", False))
            t0 = time.perf_counter()
            n_tensors, n_numels = _iter_model_tensors(state_obj, engine_name)
            if sim_sleep and uw_s > 0:
                time.sleep(uw_s)
            dist.barrier()
            wall = time.perf_counter() - t0
            if rank == 0:
                resp_payload = {
                    "step": step,
                    "update_weights_wall_s": round(wall, 4),
                    "synced_tensors": n_tensors,
                    "synced_numels": n_numels,
                }
        else:
            raise ValueError(f"Unknown RL worker command: {op!r}")

        if rank == 0:
            _atomic_write_json(rpc_dir / f"resp_{seq:04d}.json", resp_payload)
        seq += 1


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    cfg_path, rpc_dir_str, parent_pid_str, *extra = args
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    rpc_dir = Path(rpc_dir_str)
    parent_pid = int(parent_pid_str)
    device = cfg.get("device", "meta")
    backend = "nccl" if device == "cuda" else "gloo"
    if device == "cuda":
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    if extra == ["--single"]:
        store = (rpc_dir.resolve() / f"{backend}-{uuid.uuid4().hex}").as_uri()
        dist.init_process_group(backend, init_method=store, rank=0, world_size=1)
    else:
        dist.init_process_group(backend)
    try:
        _run_loop(cfg, rpc_dir, parent_pid)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
