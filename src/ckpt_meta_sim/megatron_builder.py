"""Meta-device Megatron model and DistributedOptimizer builder for pure-CPU simulation."""

from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard

from .models import ModelConfig


@dataclass(frozen=True)
class MegatronParallelSpec:
    world_size: int
    tp: int = 1
    dp: int = 1
    pp: int = 1
    ep: int = 1

    def validate(self) -> None:
        if min(self.world_size, self.tp, self.dp, self.pp, self.ep) < 1:
            raise ValueError("All parallel dimensions must be positive")
        if self.tp * self.dp * self.pp != self.world_size:
            raise ValueError(
                f"tp({self.tp}) * dp({self.dp}) * pp({self.pp}) != world_size({self.world_size})"
            )
        if (self.tp * self.dp) % self.ep != 0:
            raise ValueError(f"ep({self.ep}) must divide tp({self.tp}) * dp({self.dp})")


class VocabParallelEmbedding(nn.Module):
    def __init__(self, weight: nn.Parameter):
        super().__init__()
        self.weight = weight


class SequentialMLP(nn.Module):
    def __init__(self, local_experts: nn.ModuleList):
        super().__init__()
        self.local_experts = local_experts


class SimulatedDDP(nn.Module):
    """Minimal Megatron DDP container compatible with gdcp.MegatronCheckpointer."""

    def __init__(self, module: nn.Module, pg_collection: SimpleNamespace):
        super().__init__()
        self.module = module
        self.pg_collection = pg_collection
        self.ddp_config = SimpleNamespace(num_distributed_optimizer_instances=1)

    def start_param_sync(self, *, force_sync: bool = True) -> None:
        del force_sync

    def reset_param_sync_dispatch_state(self) -> None:
        pass


class _GradScaler:
    def __init__(self, scale: float = 1.0):
        self.scale = torch.tensor([scale], dtype=torch.float32, device="cpu")

    def state_dict(self) -> dict[str, torch.Tensor]:
        return {"scale": self.scale}

    def load_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        self.scale.copy_(state["scale"])


class SimulatedDistributedOptimizer:
    """Minimal Megatron DistributedOptimizer holding meta master/momentum states."""

    def __init__(
        self,
        parameters: list[nn.Parameter],
        pg_collection: SimpleNamespace,
        *,
        dp_group: dist.ProcessGroup | None = None,
        is_expert_parallel: bool = False,
        lr: float = 1e-4,
        initialized: bool = True,
        amsgrad: bool = False,
        alias_fp32: bool = True,
    ):
        self.pg_collection = pg_collection
        dp_pg = pg_collection.dp if dp_group is None else dp_group
        self.data_parallel_group = dp_pg
        self.data_parallel_group_gloo = dp_pg
        self.ddp_config = SimpleNamespace(num_distributed_optimizer_instances=1)
        self.distributed_optimizer_instance_id = 0
        self.grad_scaler = _GradScaler(1.0)
        self.model_param_gbuf_map: dict[nn.Parameter, tuple[int, torch.dtype, int]] = {}
        self.model_param_group_index_map: dict[nn.Parameter, tuple[int, int]] = {}
        shards: dict[nn.Parameter, dict[str, Any]] = {}
        decay_masters: list[torch.Tensor] = []
        nodecay_masters: list[torch.Tensor] = []
        decay_params: list[nn.Parameter] = []
        nodecay_params: list[nn.Parameter] = []

        dp = dist.get_world_size(dp_pg)
        dp_rank = dist.get_rank(dp_pg)
        for param in parameters:
            if not param.requires_grad:
                continue
            n = param.numel()
            start = (n * dp_rank) // dp
            end = (n * (dp_rank + 1)) // dp
            self.model_param_gbuf_map[param] = (0, torch.float32, 0)
            if start == end:
                continue
            flat_slice = param.detach().reshape(-1)[start:end]
            if param.dtype == torch.float32 and alias_fp32:
                master = flat_slice
            else:
                master = flat_slice.to(dtype=torch.float32)
            shards[param] = {"param": SimpleNamespace(start=start, end=end)}
            if param.ndim >= 2:
                decay_masters.append(master)
                decay_params.append(param)
            else:
                nodecay_masters.append(master)
                nodecay_params.append(param)

        self.gbuf_ranges = (
            [{torch.float32: [{"param_map": shards}]}]
            if self.model_param_gbuf_map
            else []
        )
        pg_defs: list[dict[str, Any]] = []
        for wd, grp_masters, grp_params in (
            (0.1, decay_masters, decay_params),
            (0.0, nodecay_masters, nodecay_params),
        ):
            if not grp_masters:
                continue
            grp_idx = len(pg_defs)
            for pos, p in enumerate(grp_params):
                self.model_param_group_index_map[p] = (grp_idx, pos)
            pg_defs.append(
                {
                    "params": grp_masters,
                    "lr": lr,
                    "weight_decay": wd,
                    "amsgrad": amsgrad,
                    "is_expert_parallel": is_expert_parallel,
                    "default_config": True,
                    "wd_mult": 1.0,
                    "lr_mult": 1.0,
                    "is_decoupled_lr": False,
                    "max_lr": lr,
                    "min_lr": 0.0,
                }
            )
        if not pg_defs:
            pg_defs = [
                {
                    "params": [],
                    "lr": lr,
                    "amsgrad": amsgrad,
                    "is_expert_parallel": is_expert_parallel,
                }
            ]
        self.optimizer = torch.optim.AdamW(pg_defs, amsgrad=amsgrad)
        masters = [m for g in pg_defs for m in g["params"]]
        if initialized:
            for master in masters:
                slots = {
                    "step": torch.tensor(7.0, dtype=torch.float32, device="cpu"),
                    "exp_avg": torch.empty_like(master),
                    "exp_avg_sq": torch.empty_like(master),
                    **({"max_exp_avg_sq": torch.empty_like(master)} if amsgrad else {}),
                }
                if not master.is_meta:
                    for key, tensor in slots.items():
                        if key != "step":
                            tensor.zero_()
                self.optimizer.state[master] = slots

    def _get_main_param_and_optimizer_states(
        self, parameter: nn.Parameter
    ) -> dict[str, Any]:
        group, idx = self.model_param_group_index_map[parameter]
        master = self.optimizer.param_groups[group]["params"][idx]
        return {"param": master, **self.optimizer.state.get(master, {})}

    def _set_main_param_and_optimizer_states(
        self, parameter: nn.Parameter, tensors: dict[str, Any]
    ) -> None:
        fields = self._get_main_param_and_optimizer_states(parameter)
        fields.pop("step", None)
        for key, tensor in fields.items():
            if not tensor.is_meta:
                tensor.copy_(tensors[key])


def _rank_group(
    rows: list[list[int]],
    rank: int,
    *,
    optional: bool = False,
    backend: str = "gloo",
):
    mine = None
    for members in rows:
        group = dist.new_group(members, backend=backend)
        if rank in members:
            mine = group
    if not optional and mine is None:
        raise RuntimeError(f"rank {rank} missing from groups {rows}")
    return mine


def build_megatron_groups(
    spec: MegatronParallelSpec, rank: int, *, backend: str = "gloo"
) -> SimpleNamespace:
    """Create Megatron process groups laid out as (PP, DP, TP)."""
    spec.validate()
    cells = np.arange(spec.world_size).reshape(spec.pp, spec.dp, spec.tp)
    tp_rows = [cells[p, d, :].tolist() for p in range(spec.pp) for d in range(spec.dp)]
    dp_rows = [cells[p, :, t].tolist() for p in range(spec.pp) for t in range(spec.tp)]
    pp_rows = [cells[:, d, t].tolist() for d in range(spec.dp) for t in range(spec.tp)]
    tp = _rank_group(tp_rows, rank, backend=backend)
    dp = _rank_group(dp_rows, rank, backend=backend)
    pp = _rank_group(pp_rows, rank, backend=backend)

    etp_size = spec.tp
    edp_size = (spec.tp * spec.dp) // (spec.ep * etp_size)
    expt_cells = cells.reshape(spec.pp, edp_size, spec.ep, etp_size)
    ep_rows = [
        expt_cells[p, ed, :, et].tolist()
        for p in range(spec.pp)
        for ed in range(edp_size)
        for et in range(etp_size)
    ]
    expt_dp_rows = [
        expt_cells[p, :, e, et].tolist()
        for p in range(spec.pp)
        for e in range(spec.ep)
        for et in range(etp_size)
    ]
    etp_rows = [
        expt_cells[p, ed, e, :].tolist()
        for p in range(spec.pp)
        for ed in range(edp_size)
        for e in range(spec.ep)
    ]
    ep = _rank_group(ep_rows, rank, backend=backend)
    expt_dp = _rank_group(expt_dp_rows, rank, backend=backend)
    etp = _rank_group(etp_rows, rank, backend=backend)

    embd = None
    if spec.pp > 1:
        embd_rows = [
            [int(cells[0, d, t]), int(cells[spec.pp - 1, d, t])]
            for d in range(spec.dp)
            for t in range(spec.tp)
        ]
        embd = _rank_group(embd_rows, rank, optional=True, backend=backend)
    return SimpleNamespace(
        tp=tp,
        dp=dp,
        pp=pp,
        dp_cp=dp,
        ep=ep,
        expt_dp=expt_dp,
        etp=etp,
        embd=embd,
    )


def _make_param(
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype,
    device: str,
    dim: int | None = None,
    stride: int = 1,
    allreduce: bool = True,
) -> nn.Parameter:
    tensor = torch.empty(shape, dtype=dtype, device=device)
    if device != "meta":
        tensor.zero_()
    param = nn.Parameter(tensor, requires_grad=True)
    if dim is not None:
        param.tensor_model_parallel = True
        param.partition_dim = dim
        param.partition_stride = stride
    if not allreduce:
        param.allreduce = False
    return param


def _padded_vocab(cfg: ModelConfig, tp: int) -> int:
    step = max(1, cfg.vocab_divisible_by) * tp
    if cfg.vocab_size % step == 0:
        return cfg.vocab_size
    return ((cfg.vocab_size + step - 1) // step) * step


def _build_mlp(
    cfg: ModelConfig,
    spec: MegatronParallelSpec,
    pg: SimpleNamespace,
    device: str,
) -> nn.Module:
    h = cfg.hidden_size
    dtype = cfg.torch_dtype
    fc1_mult = 2 if cfg.gated_linear_unit else 1
    stride = 2 if cfg.gated_linear_unit else 1
    if cfg.num_experts > 0:
        ep_rank = dist.get_rank(pg.ep)
        per_rank = cfg.num_experts // spec.ep
        if cfg.num_experts % spec.ep != 0:
            raise ValueError(
                f"num_experts({cfg.num_experts}) must divide ep({spec.ep})"
            )
        moe: Any = nn.Module()
        moe.config = SimpleNamespace(gated_linear_unit=cfg.gated_linear_unit)
        moe.router = nn.Module()
        moe.router.weight = _make_param(
            (cfg.num_experts, h), dtype=dtype, device=device
        )
        start = ep_rank * per_rank
        moe.local_expert_indices = list(range(start, start + per_rank))
        experts = []
        eff_ffn = cfg.moe_ffn_hidden_size or cfg.ffn_hidden_size
        for _ in moe.local_expert_indices:
            exp: Any = nn.Module()
            exp.linear_fc1 = nn.Module()
            exp.linear_fc1.weight = _make_param(
                (eff_ffn * fc1_mult // spec.tp, h),
                dtype=dtype,
                device=device,
                dim=0,
                stride=stride,
                allreduce=False,
            )
            exp.linear_fc2 = nn.Module()
            exp.linear_fc2.weight = _make_param(
                (h, eff_ffn // spec.tp),
                dtype=dtype,
                device=device,
                dim=1,
                allreduce=False,
            )
            experts.append(exp)
        moe.experts = SequentialMLP(nn.ModuleList(experts))
        return moe

    mlp: Any = nn.Module()
    mlp.config = SimpleNamespace(gated_linear_unit=cfg.gated_linear_unit)
    mlp.linear_fc1 = nn.Module()
    mlp.linear_fc1.weight = _make_param(
        (cfg.ffn_hidden_size * fc1_mult // spec.tp, h),
        dtype=dtype,
        device=device,
        dim=0,
        stride=stride,
    )
    mlp.linear_fc2 = nn.Module()
    mlp.linear_fc2.weight = _make_param(
        (h, cfg.ffn_hidden_size // spec.tp),
        dtype=dtype,
        device=device,
        dim=1,
    )
    return mlp


def _build_layer(
    layer_number: int,
    cfg: ModelConfig,
    spec: MegatronParallelSpec,
    pg: SimpleNamespace,
    device: str,
) -> nn.Module:
    h = cfg.hidden_size
    dtype = cfg.torch_dtype
    layer: Any = nn.Module()
    layer.layer_number = layer_number
    layer.input_layernorm = nn.Module()
    layer.input_layernorm.weight = _make_param((h,), dtype=dtype, device=device)

    attn: Any = nn.Module()
    attn.config = SimpleNamespace(
        num_query_groups=cfg.num_query_groups,
        num_attention_heads=cfg.num_attention_heads,
        kv_channels=cfg.kv_channels,
        softmax_type="vanilla",
    )
    qkv_width = (cfg.num_attention_heads + 2 * cfg.num_query_groups) * cfg.kv_channels
    if qkv_width % spec.tp != 0:
        raise ValueError(f"qkv_width({qkv_width}) not divisible by tp({spec.tp})")
    attn.linear_qkv = nn.Module()
    attn.linear_qkv.weight = _make_param(
        (qkv_width // spec.tp, h), dtype=dtype, device=device, dim=0
    )
    attn_out_in = cfg.num_attention_heads * cfg.kv_channels
    if attn_out_in % spec.tp != 0:
        raise ValueError(f"attn_out_in({attn_out_in}) not divisible by tp({spec.tp})")
    attn.linear_proj = nn.Module()
    attn.linear_proj.weight = _make_param(
        (h, attn_out_in // spec.tp), dtype=dtype, device=device, dim=1
    )
    if cfg.qk_layernorm:
        attn.q_layernorm = nn.Module()
        attn.q_layernorm.weight = _make_param(
            (cfg.kv_channels,), dtype=dtype, device=device
        )
        attn.k_layernorm = nn.Module()
        attn.k_layernorm.weight = _make_param(
            (cfg.kv_channels,), dtype=dtype, device=device
        )
    layer.self_attention = attn
    layer.pre_mlp_layernorm = nn.Module()
    layer.pre_mlp_layernorm.weight = _make_param((h,), dtype=dtype, device=device)
    layer.mlp = _build_mlp(cfg, spec, pg, device)
    return layer


def build_megatron_state(
    cfg: ModelConfig,
    spec: MegatronParallelSpec,
    *,
    device: str = "meta",
    state: str = "adamw-master",
    loading: bool = False,
    iteration: int = 1,
) -> tuple[dict[str, Any], SimpleNamespace]:
    """Build [DDP] model chunk + DistributedOptimizer on ``device`` (default meta)."""
    rank = dist.get_rank()
    pg_backend = "nccl" if device.startswith("cuda") else "gloo"
    pg = build_megatron_groups(spec, rank, backend=pg_backend)
    pp_rank = dist.get_rank(pg.pp)
    h = cfg.hidden_size
    dtype = cfg.torch_dtype
    vocab_local = _padded_vocab(cfg, spec.tp) // spec.tp

    inner: Any = nn.Module()
    inner.share_embeddings_and_output_weights = cfg.tie_word_embeddings
    if pp_rank == 0:
        inner.embedding = nn.Module()
        inner.embedding.word_embeddings = VocabParallelEmbedding(
            _make_param((vocab_local, h), dtype=dtype, device=device, dim=0)
        )
    per_stage = cfg.num_layers // spec.pp
    rem = cfg.num_layers % spec.pp
    start_layer = pp_rank * per_stage + min(pp_rank, rem)
    count_layers = per_stage + (1 if pp_rank < rem else 0)
    decoder: Any = nn.Module()
    decoder.layers = nn.ModuleList(
        [
            _build_layer(start_layer + i + 1, cfg, spec, pg, device)
            for i in range(count_layers)
        ]
    )
    if pp_rank == spec.pp - 1:
        decoder.final_layernorm = nn.Module()
        decoder.final_layernorm.weight = _make_param((h,), dtype=dtype, device=device)
        if not (spec.pp == 1 and cfg.tie_word_embeddings):
            inner.output_layer = nn.Module()
            out_w = _make_param((vocab_local, h), dtype=dtype, device=device, dim=0)
            if cfg.tie_word_embeddings:
                out_w.shared_embedding = True
            inner.output_layer.weight = out_w
    inner.decoder = decoder

    ddp_chunk = SimulatedDDP(inner, pg)
    ckpt_state: dict[str, Any] = {
        "model": [ddp_chunk],
        "extra_state": (
            {
                "iteration": int(iteration),
                "opt_param_scheduler": {"lr": 2e-6, "num_steps": int(iteration)},
            }
            if not loading
            else {}
        ),
    }
    if state != "model":
        params = [p for p in ddp_chunk.module.parameters() if p.requires_grad]
        dense_params = [p for p in params if getattr(p, "allreduce", True)]
        expert_params = [p for p in params if not getattr(p, "allreduce", True)]
        chained = [
            SimulatedDistributedOptimizer(
                dense_params,
                pg,
                dp_group=pg.dp,
                is_expert_parallel=False,
                initialized=(not loading),
                alias_fp32=True,
            )
        ]
        if expert_params or cfg.num_experts > 0:
            chained.append(
                SimulatedDistributedOptimizer(
                    expert_params,
                    pg,
                    dp_group=pg.expt_dp,
                    is_expert_parallel=True,
                    initialized=(not loading),
                    alias_fp32=True,
                )
            )
        ckpt_state["optimizer"] = SimpleNamespace(chained_optimizers=chained)
    return ckpt_state, pg


def megatron_dcp_state_dict(
    cfg: ModelConfig,
    spec: MegatronParallelSpec,
    *,
    device: str = "meta",
    state: str = "adamw-master",
) -> dict[str, Any]:
    """Equivalent DTensor state dict on CPU DeviceMesh for native torch.distributed.checkpoint."""
    spec.validate()
    if spec.pp > 1:
        raise ValueError(
            "native-dcp comparison currently supports pp=1 for Megatron layout"
        )
    mesh = DeviceMesh(
        "cpu",
        torch.arange(spec.world_size).reshape(spec.dp, spec.tp),
        mesh_dim_names=("dp", "tp"),
    )
    dtype = cfg.torch_dtype
    h = cfg.hidden_size
    vocab = _padded_vocab(cfg, spec.tp)
    qkv_w = (cfg.num_attention_heads + 2 * cfg.num_query_groups) * cfg.kv_channels
    attn_out = cfg.num_attention_heads * cfg.kv_channels
    fc1_mult = 2 if cfg.gated_linear_unit else 1
    out: dict[str, Any] = {}

    def dt_param(
        global_shape: tuple[int, ...], tp_placement: Any, dt: torch.dtype = dtype
    ):
        local_shape = list(global_shape)
        if isinstance(tp_placement, Shard):
            local_shape[tp_placement.dim] //= spec.tp
        local = torch.empty(local_shape, dtype=dt, device=device)
        if device != "meta":
            local.zero_()
        return DTensor.from_local(
            local,
            mesh,
            [Replicate(), tp_placement],
            shape=torch.Size(global_shape),
            stride=torch.Size(_c_strides(global_shape)),
            run_check=False,
        )

    out["model.embedding.word_embeddings.weight"] = dt_param((vocab, h), Shard(0))
    for i in range(cfg.num_layers):
        pre = f"model.decoder.layers.{i}"
        out[f"{pre}.input_layernorm.weight"] = dt_param((h,), Replicate())
        out[f"{pre}.self_attention.linear_qkv.weight"] = dt_param((qkv_w, h), Shard(0))
        out[f"{pre}.self_attention.linear_proj.weight"] = dt_param(
            (h, attn_out), Shard(1)
        )
        if cfg.qk_layernorm:
            out[f"{pre}.self_attention.q_layernorm.weight"] = dt_param(
                (cfg.kv_channels,), Replicate()
            )
            out[f"{pre}.self_attention.k_layernorm.weight"] = dt_param(
                (cfg.kv_channels,), Replicate()
            )
        out[f"{pre}.pre_mlp_layernorm.weight"] = dt_param((h,), Replicate())
        out[f"{pre}.mlp.linear_fc1.weight"] = dt_param(
            (cfg.ffn_hidden_size * fc1_mult, h), Shard(0)
        )
        out[f"{pre}.mlp.linear_fc2.weight"] = dt_param(
            (h, cfg.ffn_hidden_size), Shard(1)
        )
    out["model.decoder.final_layernorm.weight"] = dt_param((h,), Replicate())
    if not cfg.tie_word_embeddings:
        out["model.output_layer.weight"] = dt_param((vocab, h), Shard(0))

    if state != "model":
        # Shard optimizer tensors across DP within each TP shard identically to ZeRO-1.
        opt_fields = (
            ("master_param", "exp_avg", "exp_avg_sq")
            if state in ("adamw-master", "megatron-adam")
            else ("exp_avg", "exp_avg_sq")
        )
        for name, param_dt in list(out.items()):
            gshape = tuple(param_dt.shape)
            tp_p = param_dt.placements[1]
            local_base = list(param_dt.to_local().shape)
            if gshape[0] % spec.dp == 0:
                dp_p: Any = Shard(0)
                opt_local = list(local_base)
                opt_local[0] //= spec.dp
            elif len(gshape) > 1 and gshape[1] % spec.dp == 0:
                dp_p = Shard(1)
                opt_local = list(local_base)
                opt_local[1] //= spec.dp
            else:
                dp_p = Replicate()
                opt_local = list(local_base)
            for fld in opt_fields:
                lt = torch.empty(opt_local, dtype=torch.float32, device=device)
                if device != "meta":
                    lt.zero_()
                out[f"optimizer.{name}.{fld}"] = DTensor.from_local(
                    lt,
                    mesh,
                    [dp_p, tp_p],
                    shape=torch.Size(gshape),
                    stride=torch.Size(_c_strides(gshape)),
                    run_check=False,
                )
    return out


def _c_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    out = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        out[i] = out[i + 1] * shape[i + 1]
    return tuple(out)
