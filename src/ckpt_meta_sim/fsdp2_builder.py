"""Meta-device FSDP2 / HSDP + TP model & optimizer builder for pure-CPU simulation."""

from __future__ import annotations

from dataclasses import dataclass
from inspect import signature
from typing import Any

import torch
from torch import nn
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard, distribute_tensor
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)

try:
    from torch.distributed.fsdp import fully_shard
except ImportError:  # pragma: no cover
    from torch.distributed._composable.fsdp import fully_shard

from .models import ModelConfig

_LOCAL_SOURCE = (
    {"src_data_rank": None}
    if "src_data_rank" in signature(distribute_tensor).parameters
    else {}
)


@dataclass(frozen=True)
class FSDP2ParallelSpec:
    world_size: int
    dp_replicate: int = 1
    dp_shard: int = 1
    tp: int = 1
    placement_policy: str = "default"  # default | shard1 | mixed-o-proj

    def validate(self) -> None:
        if min(self.world_size, self.dp_replicate, self.dp_shard, self.tp) < 1:
            raise ValueError("All FSDP2 parallel dims must be positive")
        if self.dp_replicate * self.dp_shard * self.tp != self.world_size:
            raise ValueError(
                f"dp_replicate({self.dp_replicate}) * dp_shard({self.dp_shard}) "
                f"* tp({self.tp}) != world_size({self.world_size})"
            )

    @property
    def mesh_shape(self) -> tuple[int, ...]:
        dims = []
        if self.dp_replicate > 1:
            dims.append(self.dp_replicate)
        dims.append(self.dp_shard)
        if self.tp > 1:
            dims.append(self.tp)
        return tuple(dims)

    @property
    def mesh_dim_names(self) -> tuple[str, ...]:
        names = []
        if self.dp_replicate > 1:
            names.append("replica")
        names.append("dp")
        if self.tp > 1:
            names.append("tp")
        return tuple(names)


class _RMSNorm(nn.Module):
    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(hidden_size))


class _Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        q_dim = cfg.num_attention_heads * cfg.kv_channels
        kv_dim = cfg.num_query_groups * cfg.kv_channels
        self.q_proj = nn.Linear(cfg.hidden_size, q_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, kv_dim, bias=False)
        self.o_proj = nn.Linear(q_dim, cfg.hidden_size, bias=False)
        if cfg.qk_layernorm:
            self.q_norm = _RMSNorm(cfg.kv_channels)
            self.k_norm = _RMSNorm(cfg.kv_channels)


class _MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.ffn_hidden_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.ffn_hidden_size, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_hidden_size, cfg.hidden_size, bias=False)


class _DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = _RMSNorm(cfg.hidden_size)
        self.self_attn = _Attention(cfg)
        self.post_attention_layernorm = _RMSNorm(cfg.hidden_size)
        self.mlp = _MLP(cfg)


class _CausalModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([_DecoderLayer(cfg) for _ in range(cfg.num_layers)])
        self.norm = _RMSNorm(cfg.hidden_size)
        if cfg.tie_word_embeddings:
            self.lm_head = None
        else:
            self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)


def _tp_plan(model: nn.Module, tp_size: int) -> dict[str, Any]:
    plan: dict[str, Any] = {}
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        leaf = name.rsplit(".", 1)[-1]
        if leaf in ("o_proj", "down_proj"):
            if module.in_features % tp_size == 0:
                plan[name] = RowwiseParallel()
        elif module.out_features % tp_size == 0:
            plan[name] = ColwiseParallel()
    return plan


def _placement_fn(model: nn.Module, policy: str, dp_shard: int):
    if policy == "default":
        return None
    if policy == "shard1":
        return lambda p: Shard(1) if p.ndim > 1 and p.shape[1] % dp_shard == 0 else None
    if policy == "mixed-o-proj":
        o_ids = {
            id(p)
            for name, p in model.named_parameters()
            if name.endswith("o_proj.weight")
        }
        return lambda p: (
            Shard(1)
            if id(p) in o_ids and p.ndim > 1 and p.shape[1] % dp_shard == 0
            else None
        )
    raise ValueError(f"Unknown placement_policy: {policy!r}")


def build_fsdp2_state(
    cfg: ModelConfig,
    spec: FSDP2ParallelSpec,
    *,
    device: str = "meta",
    state: str = "adamw",
    loading: bool = False,
) -> dict[str, Any]:
    """Build FSDP2 (+optional TP / HSDP) meta model and AdamW state on CPU mesh."""
    spec.validate()
    is_cuda = device.startswith("cuda")
    if device not in ("meta", "cpu") and not is_cuda:
        raise ValueError(f"FSDP2 builder supports meta, cpu, or cuda, got {device!r}")

    with torch.device("meta"):
        model = _CausalModel(cfg).to(dtype=cfg.torch_dtype)
    model.eval()

    mesh = DeviceMesh(
        "cuda" if is_cuda else "cpu",
        torch.arange(spec.world_size).reshape(spec.mesh_shape),
        mesh_dim_names=spec.mesh_dim_names,
    )
    if spec.tp > 1:
        plan = _tp_plan(model, spec.tp)
        if plan:
            parallelize_module(model, mesh["tp"], plan)
        dp_mesh = mesh["replica", "dp"] if spec.dp_replicate > 1 else mesh["dp"]
    else:
        dp_mesh = mesh

    placement = _placement_fn(model, spec.placement_policy, spec.dp_shard)
    opts: dict[str, Any] = {}
    if (
        placement is not None
        and "shard_placement_fn" in signature(fully_shard).parameters
    ):
        opts["shard_placement_fn"] = placement
    fully_shard(model, mesh=dp_mesh, **opts)

    if device != "meta":
        model.to_empty(device=torch.device(device))
        for p in model.parameters():
            p.detach().zero_()

    out: dict[str, Any] = {"model": model}
    if state != "model":
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        if not loading:
            for p in model.parameters():
                slots: dict[str, torch.Tensor] = {
                    "step": torch.tensor(7.0, dtype=torch.float32, device="cpu"),
                    "exp_avg": torch.empty_like(p, dtype=torch.float32),
                    "exp_avg_sq": torch.empty_like(p, dtype=torch.float32),
                }
                if (
                    state in ("adamw-master", "megatron-adam")
                    and p.dtype != torch.float32
                ):
                    slots["master_param"] = torch.empty_like(p, dtype=torch.float32)
                if state == "flat":
                    flat = torch.empty(p.numel(), dtype=p.dtype, device="meta")
                    placements = [
                        Replicate() if name == "replica" else Shard(0)
                        for name in mesh.mesh_dim_names
                    ]
                    val = distribute_tensor(flat, mesh, placements, **_LOCAL_SOURCE)
                    if device != "meta":
                        val = DTensor.from_local(
                            torch.zeros_like(val.to_local(), device=device),
                            mesh,
                            placements,
                            shape=val.shape,
                            stride=val.stride(),
                            run_check=False,
                        )
                    slots = {"momentum_buffer": val}
                if device != "meta":
                    for k, v in list(slots.items()):
                        if (
                            k != "step"
                            and not isinstance(v, DTensor)
                            and v.device.type != "meta"
                        ):
                            v.zero_()
                optimizer.state[p] = slots
        out["optimizer"] = optimizer
    return out
