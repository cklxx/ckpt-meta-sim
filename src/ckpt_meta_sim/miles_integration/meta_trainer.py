"""Real Miles TrainRayActor executing training on Meta tensors with GDCP/GDTensor checkpoint I/O."""

from __future__ import annotations

import json
import logging
import os
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh

from miles.backends.sglang_utils.sglang_api_client import SGLangApiClient
from miles.backends.training_utils.checkpoint.tracker import read_checkpoint_tracker_iteration
from miles.backends.training_utils.data.rollout import get_data_iterator, get_rollout_data
from miles.backends.training_utils.loss.hub.response_layout import response_layout_type
from miles.backends.training_utils.loss.objective import compute_advantages_and_returns
from miles.backends.training_utils.metrics import perf
from miles.backends.training_utils.parallel import ParallelState, get_parallel_state, set_parallel_state
from miles.backends.training_utils.types import TrainStepOutcome, TrainStepOutput
from miles.ray.rollout.inference_controller import UpdatableEngines
from miles.ray.train_actor import TrainRayActor, WeightUpdateOutput
from miles.utils import async_utils
from miles.utils.context_utils import with_defer
from miles.utils.distributed_utils import get_gloo_group
from miles.utils.dp_schedule import TrainParallelConfig
from miles.utils.ft_utils.indep_dp import IndepDPInfo
from miles.utils.ft_utils.process_group_utils import GroupInfo
from miles.utils.profile_utils import TrainProfiler
from miles.utils.timer import Timer, inverse_timer, timer
from miles.utils.tracking_utils.tracking import init_tracking
from miles.utils.workers.rpc.common.wire_types import Pickled

from ..miles_data import estimate_rl_step_timing
from ..models import ModelConfig, resolve_model_config
from ..rl_worker import _advance_step_state, _model_only_view
from ..worker import build_worker_state, run_worker_transfer

logger = logging.getLogger(__name__)


def _append_jsonl(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj) + "\n")


def _build_meta_parallel_state(
    *,
    world_size: int,
    rank: int,
    tp: int,
    dp: int,
    pp: int,
    ep: int,
) -> ParallelState:
    dp_size = max(1, dp)
    tp_size = max(1, tp)
    pp_size = max(1, pp)
    ep_size = max(1, ep)

    # Map global rank consistently with megatron_builder: ((pp * dp + dp_i) * tp + tp_i).
    tp_rank = rank % tp_size
    rem = rank // tp_size
    dp_rank = rem % dp_size
    pp_rank = rem // dp_size

    dp_groups = {}
    for p in range(pp_size):
        for t in range(tp_size):
            ranks = [((p * dp_size + d) * tp_size + t) for d in range(dp_size)]
            dp_groups[(p, t)] = dist.new_group(ranks)
    dp_pg = dp_groups[(pp_rank, tp_rank)]

    tp_groups = {}
    for p in range(pp_size):
        for d in range(dp_size):
            ranks = [((p * dp_size + d) * tp_size + t) for t in range(tp_size)]
            tp_groups[(p, d)] = dist.new_group(ranks)
    tp_pg = tp_groups[(pp_rank, dp_rank)]

    pp_groups = {}
    for d in range(dp_size):
        for t in range(tp_size):
            ranks = [((p * dp_size + d) * tp_size + t) for p in range(pp_size)]
            pp_groups[(d, t)] = dist.new_group(ranks)
    pp_pg = pp_groups[(dp_rank, tp_rank)]

    self_pg = dist.new_group([rank])
    mesh = init_device_mesh("cpu", mesh_shape=(dp_size, tp_size), mesh_dim_names=("dp", "tp"))

    return ParallelState(
        intra_dp=GroupInfo(rank=dp_rank, size=dp_size, group=dp_pg, gloo_group=dp_pg),
        intra_dp_cp=GroupInfo(rank=dp_rank, size=dp_size, group=dp_pg, gloo_group=dp_pg),
        cp=GroupInfo(rank=0, size=1, group=self_pg, gloo_group=self_pg),
        tp=GroupInfo(rank=tp_rank, size=tp_size, group=tp_pg, gloo_group=tp_pg),
        pp=GroupInfo(rank=pp_rank, size=pp_size, group=pp_pg, gloo_group=pp_pg),
        ep=GroupInfo(rank=0, size=ep_size, group=self_pg, gloo_group=self_pg),
        etp=GroupInfo(rank=0, size=1, group=self_pg, gloo_group=self_pg),
        indep_dp=GroupInfo(rank=0, size=1, group=self_pg, gloo_group=self_pg),
        meshes={"dp": mesh["dp"], "fsdp": mesh["dp"], "tp": mesh["tp"]},
        is_pp_last_stage=(pp_rank == pp_size - 1),
    )


class MetaTrainRayActor(TrainRayActor):
    """Real Miles TrainRayActor keeping weights/optimizer on device='meta' + GDCP checkpoint I/O."""

    backend_name = "meta"

    def _get_parallel_config(self) -> dict[str, int]:
        return {
            "dp_size": self._meta_dp,
            "tp_size": self._meta_tp,
            "pp_size": self._meta_pp,
            "ep_size": self._meta_ep,
            "cp_size": 1,
        }

    @property
    def train_parallel_config(self) -> TrainParallelConfig:
        return get_parallel_state().train_parallel_config(supports_precomputed_schedule=False)

    @with_defer(lambda: Timer().start("train_wait"))
    def init(
        self,
        args: Pickled,
        role: str,
        *,
        ckpt_load_config: Any = None,
        with_ref: bool = False,
        with_opd_teacher: bool = False,
        recv_ckpt_src_rank: int | None = None,
        indep_dp_info: IndepDPInfo,
        indep_dp_store_addr: str | None,
    ) -> int | None:
        sim_cfg_path = os.environ.get("CKPT_META_SIM_CONFIG_JSON")
        self._sim_cfg: dict[str, Any] = (
            json.loads(Path(sim_cfg_path).read_text(encoding="utf-8")) if sim_cfg_path else {}
        )
        if getattr(args.backend, "distributed_backend", None) != "gloo":
            with args.backend.force_all_mutable():
                args.backend.distributed_backend = "gloo"

        super()._init_common(args, role, with_ref, with_opd_teacher=with_opd_teacher)

        world = dist.get_world_size()
        rank = dist.get_rank()
        self._ckpt_engine = str(self._sim_cfg.get("engine", "gdcp-megatron"))
        self._ckpt_format = str(self._sim_cfg.get("format", "safetensors"))
        self._ckpt_state_mode = str(self._sim_cfg.get("state", "adamw-master"))
        self._ckpt_sink = str(self._sim_cfg.get("sink", "ring"))
        self._ckpt_pattern = str(self._sim_cfg.get("pattern", "fast"))
        self._ring_mib = int(self._sim_cfg.get("ring_mib", 16))
        self._accessor_gbps = float(self._sim_cfg.get("accessor_gbps", 0.0))
        self._trace_io = bool(self._sim_cfg.get("trace_io", True))
        self._allow_divergent = bool(self._sim_cfg.get("allow_divergent_replicas", False))
        self._simulate_sleep = bool(self._sim_cfg.get("simulate_sleep", False))
        self._auto_timing = bool(self._sim_cfg.get("auto_timing", True))
        self._gpu_tflops = float(self._sim_cfg.get("gpu_tflops", 148.0))
        self._link_gbps = float(self._sim_cfg.get("link_gbps", 12.0))
        self._telemetry_dir = (
            Path(self._sim_cfg["telemetry_dir"]) if self._sim_cfg.get("telemetry_dir") else None
        )
        krc = self._sim_cfg.get("keep_recent_checkpoints")
        kce = self._sim_cfg.get("keep_checkpoint_every")
        self._keep_recent_checkpoints = int(krc) if krc is not None else None
        self._keep_checkpoint_every = int(kce) if kce is not None else None

        self._meta_tp = int(self._sim_cfg.get("tp", 1))
        self._meta_pp = int(self._sim_cfg.get("pp", 1))
        self._meta_ep = int(self._sim_cfg.get("ep", 1))
        self._meta_dp = int(self._sim_cfg.get("dp") or max(1, world // max(1, self._meta_tp * self._meta_pp)))
        if self._ckpt_engine == "gdcp-megatron" and self._meta_tp * self._meta_dp * self._meta_pp != world:
            self._meta_tp = 1
            self._meta_pp = 1
            self._meta_dp = world

        set_parallel_state(
            _build_meta_parallel_state(
                world_size=world,
                rank=rank,
                tp=self._meta_tp,
                dp=self._meta_dp,
                pp=self._meta_pp,
                ep=self._meta_ep,
            )
        )

        if rank == 0:
            init_tracking(args, primary=False)
        if self.args.start_rollout_id is None:
            self.args.start_rollout_id = 0
        self.prof = TrainProfiler(args)
        self.load_hf_assets(with_processor=False)

        model_name = self._sim_cfg.get("model") or getattr(self.args, "hf_checkpoint", "tiny")
        self._model_cfg: ModelConfig = (
            ModelConfig(**self._sim_cfg["model_dict"])
            if "model_dict" in self._sim_cfg
            else resolve_model_config(model_name, hf_config=getattr(self.args, "hf_checkpoint", None))
        )

        self._worker_cfg: dict[str, Any] = {
            "model": self._model_cfg.__dict__,
            "engine": self._ckpt_engine,
            "format": self._ckpt_format,
            "state": self._ckpt_state_mode,
            "device": "meta",
            "sink": self._ckpt_sink,
            "pattern": self._ckpt_pattern,
            "ring_mib": self._ring_mib,
            "trace_io": self._trace_io,
            "allow_divergent_replicas": self._allow_divergent,
            "compute_pause_ms": float(self._sim_cfg.get("compute_pause_ms", 0.0)),
            "native_fsync": bool(self._sim_cfg.get("native_fsync", False)),
            "native_threads": int(self._sim_cfg.get("native_threads", 1)),
            "instrument": True,
            "accessor_gbps": self._accessor_gbps,
            "global_steps": 1,
            "parallel": {
                "world_size": world,
                "tp": self._meta_tp,
                "dp": self._meta_dp,
                "pp": self._meta_pp,
                "ep": self._meta_ep,
                "dp_replicate": int(self._sim_cfg.get("dp_replicate", 1)),
                "dp_shard": max(1, world // max(1, int(self._sim_cfg.get("dp_replicate", 1)) * self._meta_tp)),
                "placement_policy": str(self._sim_cfg.get("placement_policy", "default")),
            },
        }
        self._state_obj, _ = build_worker_state(
            self._worker_cfg,
            state_mode=self._ckpt_state_mode,
            loading=False,
            global_steps=1,
        )
        self._published_weight_version = 0
        self.global_step = 0
        self.micro_step = 0
        # Dummy lightweight module satisfying Miles's get_data_iterator signature if accessed.
        self.model_parts = [SimpleNamespace(role=role, device="meta")]

        start_rollout_id = 0
        load_root = getattr(self.args.backend, "load", None)
        if load_root is not None:
            iter_num = read_checkpoint_tracker_iteration(load_root)
            if iter_num is not None:
                ckpt_dir = Path(load_root) / f"iter_{iter_num:07d}"
                if ckpt_dir.exists():
                    self._run_ckpt_phase(
                        mode="load",
                        phase_label="resume_load",
                        ckpt_dir=ckpt_dir,
                        step=iter_num,
                        load_opt=True,
                    )
                    start_rollout_id = iter_num
        elif self._sim_cfg.get("cold_ckpt"):
            cold_dir = Path(self._sim_cfg["cold_ckpt"])
            if cold_dir.exists():
                self._run_ckpt_phase(
                    mode="load",
                    phase_label="cold_load_model",
                    ckpt_dir=cold_dir,
                    step=1,
                    load_opt=False,
                )

        dist.barrier()
        return start_rollout_id

    def _run_ckpt_phase(
        self,
        *,
        mode: str,
        phase_label: str,
        ckpt_dir: Path,
        step: int,
        load_opt: bool = True,
    ) -> dict[str, Any]:
        if mode == "save":
            _advance_step_state(self._state_obj, step)
            xfer_state = self._state_obj
        elif not load_opt:
            xfer_state = _model_only_view(self._state_obj, self._ckpt_engine)
        else:
            xfer_state = self._state_obj

        self._worker_cfg["expected_scalar_step"] = float(step)
        rec = run_worker_transfer(
            self._worker_cfg,
            mode=mode,
            ckpt_dir=ckpt_dir,
            state_obj=xfer_state,
            global_steps=step,
        )
        gathered: list[Any] = [None] * dist.get_world_size()
        dist.all_gather_object(gathered, rec)
        if dist.get_rank() == 0 and self._telemetry_dir is not None:
            _append_jsonl(
                self._telemetry_dir / "ckpt_phases.jsonl",
                {"phase": phase_label, "step": step, "ckpt_dir": str(ckpt_dir), "ranks": gathered},
            )
        return rec

    def sleep(self) -> None:
        pass

    def wake_up(self) -> None:
        pass

    def clear_memory(self) -> None:
        pass

    def offload_grad_buffer(self) -> None:
        pass

    def train(
        self,
        rollout_id: int,
        rollout_data_ref: Any,
        witness_info: Any = None,
        attempt: int = 0,
        external_data: Any = None,
    ) -> TrainStepOutput:
        self._heartbeat.bump()
        t0 = time.perf_counter()
        with inverse_timer("train_wait"), timer("train"):
            rollout_data, store_get_result = get_rollout_data(
                args=self.args,
                rollout_data_ref=rollout_data_ref,
                output_store=self.output_store,
                witness_info=witness_info,
                train_parallel_config=self.train_parallel_config,
                sample_device=torch.device("cpu"),
                token_space_processor=self.token_space_processor,
            )
            with store_get_result:
                if not self.args.debug_rollout_only:
                    data_iterators, num_microbatches = get_data_iterator(
                        self.args, self.model_parts, rollout_data
                    )
                    n_toks = len(rollout_data.get("tokens", []))
                    # Populate synthetic log_probs if missing so real Miles advantage/GRPO calculation runs cleanly.
                    if "log_probs" not in rollout_data and "rollout_log_probs" in rollout_data:
                        rollout_data["log_probs"] = [
                            t.clone() for t in rollout_data["rollout_log_probs"]
                        ]
                    if "advantages" not in rollout_data or "returns" not in rollout_data:
                        compute_advantages_and_returns(
                            self.args, rollout_data, whiten_group=get_gloo_group()
                        )
                    # Drain microbatch iterator to exercise data batch slicing on CPU.
                    if data_iterators and num_microbatches:
                        it = data_iterators[0]
                        it.reset()
                        for mb_count in num_microbatches:
                            for _ in range(mb_count):
                                _ = it.get_next(["tokens", "loss_masks"])
                    total_tokens = sum(int(x) for x in rollout_data.get("total_lengths", [0]))
                    resp_tokens = sum(int(x) for x in rollout_data.get("response_lengths", [0]))
                    if self._auto_timing and self._simulate_sleep:
                        est = estimate_rl_step_timing(
                            self._model_cfg,
                            world_size=dist.get_world_size(),
                            tp=self._meta_tp,
                            dp=self._meta_dp,
                            pp=self._meta_pp,
                            total_tokens=max(1, total_tokens),
                            response_tokens=max(1, resp_tokens),
                            num_samples=max(1, n_toks),
                            gpu_tflops=self._gpu_tflops,
                            link_gbps=self._link_gbps,
                        )
                        if est["train_s"] > 0:
                            time.sleep(est["train_s"])
                    self.global_step += 1
                    _advance_step_state(self._state_obj, self.global_step)

        dist.barrier()
        perf.log_perf_data_raw(
            rollout_id=rollout_id,
            args=self.args,
            is_primary_rank=dist.get_rank() == 0,
            compute_total_fwd_flops=self._fwd_tflops,
            compute_total_train_flops=self._train_tflops,
        )
        if dist.get_rank() == 0 and self._telemetry_dir is not None:
            _append_jsonl(
                self._telemetry_dir / "train_steps.jsonl",
                {
                    "rollout_id": rollout_id,
                    "wall_s": round(time.perf_counter() - t0, 6),
                    "samples_in_shard": len(rollout_data.get("tokens", [])),
                    "total_tokens_in_shard": sum(int(x) for x in rollout_data.get("total_lengths", [0])),
                    "response_tokens_in_shard": sum(int(x) for x in rollout_data.get("response_lengths", [0])),
                },
            )
        self._heartbeat.bump()
        return TrainStepOutput(outcome=TrainStepOutcome.NORMAL)

    def save_model(self, rollout_id: int, force_sync: bool = False) -> None:
        if self.args.debug_rollout_only or self.args.backend.save is None:
            return
        save_root = Path(self.args.backend.save)
        step = rollout_id + 1
        step_dir = save_root / f"iter_{step:07d}"
        if dist.get_rank() == 0:
            step_dir.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        self._run_ckpt_phase(
            mode="save",
            phase_label=f"save_rollout_{rollout_id}",
            ckpt_dir=step_dir,
            step=step,
            load_opt=True,
        )
        if dist.get_rank() == 0:
            # Write tracker outside async thread so immediate prune/resume sees the iteration cleanly.
            tracker = save_root / "latest_checkpointed_iteration.txt"
            tracker.write_text(str(step), encoding="utf-8")
            if self._keep_recent_checkpoints is not None and self._keep_recent_checkpoints >= 1:
                iter_dirs: list[tuple[int, Path]] = []
                for child in save_root.iterdir():
                    if child.is_dir() and child.name.startswith("iter_"):
                        suffix = child.name.removeprefix("iter_")
                        if suffix.isdigit():
                            iter_dirs.append((int(suffix), child))
                iter_dirs.sort(key=lambda kv: kv[0], reverse=True)
                keep_recent = {s for s, _ in iter_dirs[: self._keep_recent_checkpoints]}
                keep_every = self._keep_checkpoint_every
                for s, p in iter_dirs:
                    if s in keep_recent or (keep_every is not None and keep_every >= 1 and s % keep_every == 0):
                        continue
                    shutil.rmtree(p, ignore_errors=True)
        dist.barrier()

    @timer
    def update_weights(
        self, info: UpdatableEngines, debug_weight_update_id: str, rollout_id: int | None
    ) -> WeightUpdateOutput:
        if self.args.debug_train_only or self.args.debug_rollout_only:
            return WeightUpdateOutput(weight_version=None, failed_cell_ids=())
        next_version = self._published_weight_version + 1
        if dist.get_rank() == 0 and info.rollout_engines:
            async def _sync_all() -> None:
                for client in info.rollout_engines:
                    assert isinstance(client, SGLangApiClient)
                    await client.begin_weight_update(selector="all", sync_base=True)
                    await client._make_request(
                        "update_weight_version",
                        {"weight_version": str(next_version)},
                    )
                    await client.end_weight_update()

            async_utils.run(_sync_all())
        dist.barrier()
        self._published_weight_version = next_version
        return WeightUpdateOutput(weight_version=next_version, failed_cell_ids=())
