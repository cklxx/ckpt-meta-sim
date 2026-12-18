"""Meta-operator compute substrate adapter backed by the standalone ``torch-meta-ops`` library.

See https://github.com/cklxx/torch-meta-ops for the full Meta-operator library implementation
(nested FakeTensor/CUDA/Scalar dispatch modes, custom Meta kernels, virtual CUDA runtime,
dual-backend Gloo + FakeProcessGroup distributed proxy, and zero-memory storage hooks).
"""

from __future__ import annotations

from torch_meta_ops import (
    CudaToCpuFunctionMode,
    FakeScalarDispatchMode,
    MetaOpStats,
    MetaOperatorRuntime,
    MetaOpsConfig,
    MetaRMSNorm,
    de_fake_tree,
    get_config,
    get_installed_module_shims,
    get_registered_meta_ops,
    get_staging_tensor,
    install_builtin_custom_op_shims,
    install_meta_compute_hooks,
    is_meta_paused,
    meta_compute_context,
    meta_flash_attn_func,
    meta_flash_attn_kvpacked_func,
    meta_flash_attn_qkvpacked_func,
    meta_flash_attn_varlen_func,
    meta_flash_attn_with_kvcache,
    meta_fused_cross_entropy,
    meta_op,
    meta_rms_norm,
    meta_rotary_emb,
    meta_swiglu,
    pause_meta_modes,
    register_meta_op,
    update_config,
)

# Backward-compatible aliases kept for existing ckpt-meta-sim callers & tests.
register_meta_fake_op = register_meta_op
get_registered_meta_fake_ops = get_registered_meta_ops
_get_staging_tensor = get_staging_tensor
_de_fake_tree = de_fake_tree

__all__ = [
    "CudaToCpuFunctionMode",
    "FakeScalarDispatchMode",
    "MetaOpStats",
    "MetaOperatorRuntime",
    "MetaOpsConfig",
    "MetaRMSNorm",
    "_de_fake_tree",
    "_get_staging_tensor",
    "de_fake_tree",
    "get_config",
    "get_installed_module_shims",
    "get_registered_meta_fake_ops",
    "get_registered_meta_ops",
    "get_staging_tensor",
    "install_builtin_custom_op_shims",
    "install_meta_compute_hooks",
    "is_meta_paused",
    "meta_compute_context",
    "meta_flash_attn_func",
    "meta_flash_attn_kvpacked_func",
    "meta_flash_attn_qkvpacked_func",
    "meta_flash_attn_varlen_func",
    "meta_flash_attn_with_kvcache",
    "meta_fused_cross_entropy",
    "meta_op",
    "meta_rms_norm",
    "meta_rotary_emb",
    "meta_swiglu",
    "pause_meta_modes",
    "register_meta_fake_op",
    "register_meta_op",
    "update_config",
]
