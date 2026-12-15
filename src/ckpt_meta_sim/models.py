"""Model presets and exact parameter / byte-volume estimators."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

DTYPES: dict[str, torch.dtype] = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
    "fp32": torch.float32,
}

ITEMSIZE: dict[str, int] = {
    "bf16": 2,
    "fp16": 2,
    "fp32": 4,
}


@dataclass(frozen=True)
class ModelConfig:
    name: str
    num_layers: int
    hidden_size: int
    ffn_hidden_size: int
    num_attention_heads: int
    num_query_groups: int
    kv_channels: int
    vocab_size: int
    tie_word_embeddings: bool = True
    gated_linear_unit: bool = True
    num_experts: int = 0
    moe_ffn_hidden_size: int = 0
    dtype: str = "bf16"
    unpadded_vocab_size: int | None = None
    qk_layernorm: bool = False
    vocab_divisible_by: int = 1

    @property
    def torch_dtype(self) -> torch.dtype:
        if self.dtype not in DTYPES:
            raise ValueError(f"Unsupported dtype: {self.dtype!r}")
        return DTYPES[self.dtype]

    @property
    def element_size(self) -> int:
        return ITEMSIZE[self.dtype]


PRESETS: dict[str, ModelConfig] = {
    "tiny": ModelConfig(
        name="tiny",
        num_layers=2,
        hidden_size=128,
        ffn_hidden_size=384,
        num_attention_heads=4,
        num_query_groups=2,
        kv_channels=32,
        vocab_size=512,
        tie_word_embeddings=True,
    ),
    "small": ModelConfig(
        name="small",
        num_layers=8,
        hidden_size=512,
        ffn_hidden_size=1536,
        num_attention_heads=8,
        num_query_groups=4,
        kv_channels=64,
        vocab_size=4096,
        tie_word_embeddings=True,
    ),
    "1b": ModelConfig(
        name="1b",
        num_layers=16,
        hidden_size=1536,
        ffn_hidden_size=4096,
        num_attention_heads=12,
        num_query_groups=4,
        kv_channels=128,
        vocab_size=32768,
        tie_word_embeddings=True,
    ),
    "qwen3-4b": ModelConfig(
        name="qwen3-4b",
        num_layers=36,
        hidden_size=2560,
        ffn_hidden_size=9728,
        num_attention_heads=32,
        num_query_groups=8,
        kv_channels=128,
        vocab_size=151936,
        tie_word_embeddings=True,
        unpadded_vocab_size=151936,
        qk_layernorm=True,
        vocab_divisible_by=128,
    ),
    "qwen3-32b": ModelConfig(
        name="qwen3-32b",
        num_layers=64,
        hidden_size=5120,
        ffn_hidden_size=25600,
        num_attention_heads=64,
        num_query_groups=8,
        kv_channels=128,
        vocab_size=151936,
        tie_word_embeddings=False,
        unpadded_vocab_size=151936,
        qk_layernorm=True,
        vocab_divisible_by=128,
    ),
    "70b": ModelConfig(
        name="70b",
        num_layers=80,
        hidden_size=8192,
        ffn_hidden_size=28672,
        num_attention_heads=64,
        num_query_groups=8,
        kv_channels=128,
        vocab_size=128256,
        tie_word_embeddings=False,
        unpadded_vocab_size=128256,
        vocab_divisible_by=128,
    ),
    "moe-mini": ModelConfig(
        name="moe-mini",
        num_layers=4,
        hidden_size=256,
        ffn_hidden_size=512,
        num_attention_heads=8,
        num_query_groups=4,
        kv_channels=32,
        vocab_size=2048,
        tie_word_embeddings=False,
        num_experts=4,
        moe_ffn_hidden_size=512,
    ),
    "moe-30b": ModelConfig(
        name="moe-30b",
        num_layers=48,
        hidden_size=2048,
        ffn_hidden_size=6144,
        num_attention_heads=32,
        num_query_groups=4,
        kv_channels=128,
        vocab_size=151936,
        tie_word_embeddings=False,
        num_experts=128,
        moe_ffn_hidden_size=768,
        unpadded_vocab_size=151936,
        qk_layernorm=True,
        vocab_divisible_by=128,
    ),
}


def _normalize_dtype(raw_dtype: Any) -> str:
    if isinstance(raw_dtype, str):
        val = raw_dtype.strip().lower()
        mapping = {
            "bfloat16": "bf16",
            "bf16": "bf16",
            "float16": "fp16",
            "fp16": "fp16",
            "float32": "fp32",
            "fp32": "fp32",
        }
        if val in mapping:
            return mapping[val]
    return "bf16"


def model_config_from_hf(
    source: Path | str,
    *,
    dtype: str | None = None,
    name: str | None = None,
) -> ModelConfig:
    """Build a ModelConfig from any HuggingFace config.json file, model dir, or Hub ID."""
    p = Path(source)
    if p.is_dir():
        cfg_file = p / "config.json"
        if not cfg_file.is_file():
            raise FileNotFoundError(f"No config.json found in directory: {p}")
        raw = json.loads(cfg_file.read_text(encoding="utf-8"))
        default_name = p.name
    elif p.is_file():
        raw = json.loads(p.read_text(encoding="utf-8"))
        default_name = p.parent.name if p.name == "config.json" else p.stem
    else:
        try:
            from transformers import AutoConfig

            raw = AutoConfig.from_pretrained(
                str(source), trust_remote_code=True
            ).to_dict()
            default_name = str(source).rstrip("/").split("/")[-1]
        except Exception as exc:
            raise FileNotFoundError(
                f"HF config source not found locally ({source!r}) and HuggingFace load failed: {exc}"
            ) from exc

    model_type = str(raw.get("model_type") or "custom").lower()
    hidden_size = int(raw["hidden_size"])
    num_layers = int(raw["num_hidden_layers"])
    num_heads = int(raw["num_attention_heads"])
    num_kv_heads = int(raw.get("num_key_value_heads") or num_heads)
    head_dim = int(raw.get("head_dim") or (hidden_size // max(1, num_heads)))
    ffn_hidden = int(raw.get("intermediate_size") or (4 * hidden_size))
    vocab_size = int(raw["vocab_size"])
    num_experts = int(
        raw.get("num_experts")
        or raw.get("num_local_experts")
        or raw.get("n_routed_experts")
        or 0
    )
    moe_ffn = int(
        raw.get("moe_intermediate_size") or (ffn_hidden if num_experts > 0 else 0)
    )
    tie_emb = bool(raw.get("tie_word_embeddings", False))
    gated = str(raw.get("hidden_act") or "silu").lower() in (
        "silu",
        "swiglu",
        "geglu",
        "gelu_pytorch_tanh",
    )
    qk_norm = bool(
        raw.get("qk_layernorm")
        if "qk_layernorm" in raw
        else raw.get("use_qk_norm", model_type in ("qwen3", "qwen3_moe", "gemma3"))
    )
    vocab_div = int(raw.get("make_vocab_size_divisible_by") or 128)
    resolved_dtype = _normalize_dtype(
        dtype or raw.get("torch_dtype") or raw.get("dtype")
    )
    return ModelConfig(
        name=name or default_name,
        num_layers=num_layers,
        hidden_size=hidden_size,
        ffn_hidden_size=ffn_hidden,
        num_attention_heads=num_heads,
        num_query_groups=num_kv_heads,
        kv_channels=head_dim,
        vocab_size=vocab_size,
        tie_word_embeddings=tie_emb,
        gated_linear_unit=gated,
        num_experts=num_experts,
        moe_ffn_hidden_size=moe_ffn,
        dtype=resolved_dtype,
        unpadded_vocab_size=vocab_size,
        qk_layernorm=qk_norm,
        vocab_divisible_by=vocab_div,
    )


def resolve_model_config(
    name: str = "tiny",
    *,
    hf_config: Path | str | None = None,
    num_layers: int | None = None,
    hidden_size: int | None = None,
    ffn_hidden_size: int | None = None,
    num_attention_heads: int | None = None,
    num_query_groups: int | None = None,
    kv_channels: int | None = None,
    vocab_size: int | None = None,
    num_experts: int | None = None,
    moe_ffn_hidden_size: int | None = None,
    tie_word_embeddings: bool | None = None,
    dtype: str | None = None,
    qk_layernorm: bool | None = None,
    vocab_divisible_by: int | None = None,
) -> ModelConfig:
    if hf_config is not None:
        base = model_config_from_hf(hf_config, dtype=dtype)
    elif name in PRESETS:
        base = PRESETS[name]
    elif Path(name).exists():
        base = model_config_from_hf(name, dtype=dtype)
    else:
        raise ValueError(
            f"Unknown model preset {name!r}; expected one of {sorted(PRESETS)} or a valid HF model/config path"
        )
    updates = {}
    for field, val in (
        ("num_layers", num_layers),
        ("hidden_size", hidden_size),
        ("ffn_hidden_size", ffn_hidden_size),
        ("num_attention_heads", num_attention_heads),
        ("num_query_groups", num_query_groups),
        ("kv_channels", kv_channels),
        ("vocab_size", vocab_size),
        ("num_experts", num_experts),
        ("moe_ffn_hidden_size", moe_ffn_hidden_size),
        ("tie_word_embeddings", tie_word_embeddings),
        ("dtype", dtype),
        ("qk_layernorm", qk_layernorm),
        ("vocab_divisible_by", vocab_divisible_by),
    ):
        if val is not None:
            updates[field] = val
    cfg = ModelConfig(**{**base.__dict__, **updates})
    if cfg.num_experts > 0 and cfg.moe_ffn_hidden_size <= 0:
        cfg = ModelConfig(
            **{**cfg.__dict__, "moe_ffn_hidden_size": cfg.ffn_hidden_size}
        )
    return cfg


def estimate_logical_bytes(cfg: ModelConfig, state: str) -> dict[str, int]:
    """Return global parameter count, model bytes, optimizer bytes, and total bytes."""
    h = cfg.hidden_size
    qkv_out = (cfg.num_attention_heads + 2 * cfg.num_query_groups) * cfg.kv_channels
    qk_norm_params = 2 * cfg.kv_channels if cfg.qk_layernorm else 0
    attn_params = (
        h * qkv_out
        + (cfg.num_attention_heads * cfg.kv_channels) * h
        + 2 * h
        + qk_norm_params
    )
    fc1_mult = 2 if cfg.gated_linear_unit else 1
    if cfg.num_experts > 0:
        expert_params = (
            h * cfg.num_experts * cfg.moe_ffn_hidden_size * fc1_mult
            + cfg.num_experts * cfg.moe_ffn_hidden_size * h
        )
        router_params = cfg.num_experts * h
        mlp_params = router_params + expert_params
    else:
        mlp_params = h * (cfg.ffn_hidden_size * fc1_mult) + cfg.ffn_hidden_size * h
    per_layer = attn_params + mlp_params
    embed_params = cfg.vocab_size * h
    out_params = 0 if cfg.tie_word_embeddings else cfg.vocab_size * h
    total_params = embed_params + out_params + h + cfg.num_layers * per_layer
    model_bytes = total_params * cfg.element_size
    if state == "model":
        opt_bytes = 0
    elif state in ("adamw-master", "megatron-adam"):
        # master_param (FP32) + exp_avg (FP32) + exp_avg_sq (FP32)
        opt_bytes = total_params * 12 if cfg.dtype != "fp32" else total_params * 8
    elif state == "adamw":
        opt_bytes = total_params * 8
    elif state == "sgd":
        opt_bytes = total_params * cfg.element_size
    else:
        raise ValueError(f"Unsupported optimizer state mode: {state!r}")
    return {
        "parameter_count": total_params,
        "model_bytes": model_bytes,
        "optimizer_bytes": opt_bytes,
        "total_bytes": model_bytes + opt_bytes,
    }
