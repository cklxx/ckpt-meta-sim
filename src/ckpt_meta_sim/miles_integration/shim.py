"""Runtime shims letting unmodified real Miles execute on pure CPU + Meta-device."""

from __future__ import annotations

import argparse
import os
import sys
import types
from dataclasses import dataclass, fields
from typing import Any

import torch

_ACTIVATED = False


def _install_sglang_stubs_if_missing() -> None:
    try:
        import sglang.srt.constants  # type: ignore[import-not-found] # noqa: F401
        has_sglang = True
    except ImportError:
        has_sglang = False

    if not has_sglang:
        sglang_pkg = sys.modules.setdefault("sglang", types.ModuleType("sglang"))
        srt_pkg = sys.modules.setdefault("sglang.srt", types.ModuleType("sglang.srt"))
        setattr(sglang_pkg, "srt", srt_pkg)

        constants_mod = types.ModuleType("sglang.srt.constants")
        constants_mod.GPU_MEMORY_TYPE_CUDA_GRAPH = "cuda_graph"
        constants_mod.GPU_MEMORY_TYPE_KV_CACHE = "kv_cache"
        constants_mod.GPU_MEMORY_TYPE_WEIGHTS = "weights"
        sys.modules["sglang.srt.constants"] = constants_mod
        srt_pkg.constants = constants_mod

        utils_mod = types.ModuleType("sglang.srt.utils")
        utils_mod.get_device = lambda: "cpu"
        utils_mod.is_hip = lambda: False
        sys.modules["sglang.srt.utils"] = utils_mod
        srt_pkg.utils = utils_mod

        class _Envs:
            def __getattr__(self, _name: str) -> Any:
                return None

        environ_mod = types.ModuleType("sglang.srt.environ")
        environ_mod.envs = _Envs()
        sys.modules["sglang.srt.environ"] = environ_mod
        srt_pkg.environ = environ_mod

        @dataclass
        class ServerArgs:
            model_path: str = ""
            config: str | None = None
            trust_remote_code: bool = True
            random_seed: int = 42
            enable_memory_saver: bool = False
            port: int = 30000
            nnodes: int = 1
            node_rank: int = 0
            dist_init_addr: str | None = None
            gpu_id_step: int = 1
            base_gpu_id: int = 0
            nccl_port: int | None = None
            gated_launch_port: int | None = None
            skip_server_warmup: bool = False
            enable_return_routed_experts: bool = False
            enable_return_indexer_topk: bool = False
            output_store_backend: str | None = None
            output_store_backend_extra_config: str | None = None
            tp_size: int = 1
            dp_size: int = 1
            pp_size: int = 1
            ep_size: int = 1
            host: str = "127.0.0.1"
            device: str = "cpu"
            dtype: str = "auto"
            kv_cache_dtype: str = "auto"
            quantization: str | None = None
            enable_fp32_lm_head: bool = False
            enable_deterministic_inference: bool = False
            enable_prefill_only_deterministic_inference: bool = False
            enable_dp_attention: bool = False
            enable_prefill_weight_versions: bool = False
            lora_paths: list[str] | None = None
            enable_lora: bool = False
            max_loras_per_batch: int = 1
            lora_target_modules: list[str] | None = None
            api_key: str | None = None
            moe_a2a_backend: str = "none"
            disaggregation_mode: str = "null"
            disaggregation_transfer_backend: str = "mooncake"
            enable_draft_weights_cpu_backup: bool = False
            speculative_algorithm: str | None = None
            speculative_num_steps: int | None = None
            speculative_eagle_topk: int | None = None
            speculative_num_draft_tokens: int | None = None
            mem_fraction_static: float = 0.88
            chunked_prefill_size: int = 8192
            attention_backend: str | None = None
            enable_hierarchical_cache: bool = False
            hicache_storage_backend: str | None = None
            radix_eviction_policy: str = "lru"

            @classmethod
            def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
                for f in fields(cls):
                    flag = "--" + f.name.replace("_", "-")
                    if f.type is bool or f.default is False or f.default is True:
                        if f.default:
                            parser.add_argument(flag, dest=f.name, action="store_false", default=True)
                        else:
                            parser.add_argument(flag, dest=f.name, action="store_true", default=False)
                    elif f.type is int or isinstance(f.default, int):
                        parser.add_argument(flag, dest=f.name, type=int, default=f.default)
                    elif f.type is float or isinstance(f.default, float):
                        parser.add_argument(flag, dest=f.name, type=float, default=f.default)
                    else:
                        parser.add_argument(flag, dest=f.name, type=str, default=f.default)

            @classmethod
            def from_cli_args(cls, args: argparse.Namespace) -> "ServerArgs":
                known = {f.name: getattr(args, f.name, f.default) for f in fields(cls)}
                return cls(**known)

        sa_mod = types.ModuleType("sglang.srt.server_args")
        sa_mod.ServerArgs = ServerArgs
        sys.modules["sglang.srt.server_args"] = sa_mod
        srt_pkg.server_args = sa_mod

        from pydantic import BaseModel

        class _DummyBase(BaseModel):
            model_config = {"extra": "allow"}

        oa_pkg = sys.modules.setdefault("sglang.srt.entrypoints.openai", types.ModuleType("sglang.srt.entrypoints.openai"))
        ep_pkg = sys.modules.setdefault("sglang.srt.entrypoints", types.ModuleType("sglang.srt.entrypoints"))
        srt_pkg.entrypoints = ep_pkg
        ep_pkg.openai = oa_pkg
        proto_mod = types.ModuleType("sglang.srt.entrypoints.openai.protocol")
        proto_mod.Tool = _DummyBase
        proto_mod.ChatCompletionResponse = _DummyBase
        proto_mod.ChatCompletionRequest = _DummyBase
        sys.modules["sglang.srt.entrypoints.openai.protocol"] = proto_mod
        oa_pkg.protocol = proto_mod

        class _DumperConfig(_DummyBase):
            @staticmethod
            def _kv_pairs_to_dict(raw: Any) -> dict[str, Any]:
                if isinstance(raw, dict):
                    return dict(raw)
                out: dict[str, Any] = {}
                if isinstance(raw, (list, tuple)):
                    for item in raw:
                        if isinstance(item, str) and "=" in item:
                            k, v = item.split("=", 1)
                            out[k.strip()] = v.strip()
                return out

        dbg_pkg = sys.modules.setdefault("sglang.srt.debug_utils", types.ModuleType("sglang.srt.debug_utils"))
        srt_pkg.debug_utils = dbg_pkg
        dumper_mod = types.ModuleType("sglang.srt.debug_utils.dumper")
        dumper_mod.DumperConfig = _DumperConfig
        dumper_mod._get_rank = lambda: 0
        dumper_mod.dumper = types.SimpleNamespace(apply_source_patches=lambda: None)
        sys.modules["sglang.srt.debug_utils.dumper"] = dumper_mod
        dbg_pkg.dumper = dumper_mod

        cfg_pkg = sys.modules.setdefault("sglang.srt.configs", types.ModuleType("sglang.srt.configs"))
        srt_pkg.configs = cfg_pkg
        for name in ("inkling", "muse_spark"):
            sub = types.ModuleType(f"sglang.srt.configs.{name}")
            sys.modules[f"sglang.srt.configs.{name}"] = sub
            setattr(cfg_pkg, name, sub)

    try:
        import sglang_router.launch_router  # type: ignore[import-not-found] # noqa: F401
    except ImportError:
        sr_pkg = sys.modules.setdefault("sglang_router", types.ModuleType("sglang_router"))
        sr_pkg.__version__ = "0.2.3"

        @dataclass
        class RouterArgs:
            host: str = "127.0.0.1"
            port: int = 8000
            prometheus_port: int = 9000
            policy: str | None = None
            prefill_policy: str | None = None
            decode_policy: str | None = None
            dp_aware: bool = False
            worker_startup_timeout_secs: int = 300
            balance_abs_threshold: int = 32
            balance_rel_threshold: float = 1.0001
            log_level: str = "warn"
            request_timeout_secs: int = 14400
            pd_disaggregation: bool = False

            @classmethod
            def add_cli_args(
                cls,
                parser: argparse.ArgumentParser,
                *,
                use_router_prefix: bool = False,
                exclude_host_port: bool = False,
            ) -> None:
                prefix = "router-" if use_router_prefix else ""
                dest_prefix = "router_" if use_router_prefix else ""
                for f in fields(cls):
                    if exclude_host_port and f.name in ("host", "port"):
                        continue
                    flag = "--" + prefix + f.name.replace("_", "-")
                    dest = dest_prefix + f.name
                    if f.type is bool or f.default is False or f.default is True:
                        parser.add_argument(flag, dest=dest, action="store_true", default=bool(f.default))
                    elif f.type is int or isinstance(f.default, int):
                        parser.add_argument(flag, dest=dest, type=int, default=f.default)
                    elif f.type is float or isinstance(f.default, float):
                        parser.add_argument(flag, dest=dest, type=float, default=f.default)
                    else:
                        parser.add_argument(flag, dest=dest, type=str, default=f.default)

            @classmethod
            def from_cli_args(cls, args: argparse.Namespace) -> "RouterArgs":
                known = {f.name: getattr(args, f.name, f.default) for f in fields(cls)}
                return cls(**known)

        lr_mod = types.ModuleType("sglang_router.launch_router")
        lr_mod.RouterArgs = RouterArgs
        lr_mod.launch_router = lambda *a, **kw: None
        sys.modules["sglang_router.launch_router"] = lr_mod
        sr_pkg.launch_router = lr_mod


def _install_meta_platform_and_trainer() -> None:
    orig_accel = os.environ.get("MILES_ACCELERATOR")
    if orig_accel == "meta":
        os.environ["MILES_ACCELERATOR"] = "cuda"
    try:
        import miles.platforms as mp
    finally:
        if orig_accel is None:
            os.environ.pop("MILES_ACCELERATOR", None)
        else:
            os.environ["MILES_ACCELERATOR"] = orig_accel

    class MetaPlatform(mp.Platform):
        device_type = "cpu"
        compile_backend = "eager"
        triton_kernels = False
        flex_attention = False
        rooted_reduce = False
        premul_sum_reduce = False
        weight_transfer_modes = frozenset({"meta"})
        prefill_weight_versions = True
        dynamic_shapes = False
        nvml_numa_affinity = False
        rollout_kv_cache_dtype = None

        def bind_device_before_process_group(self, local_rank: int) -> None:
            pass

        def bind_device_after_process_group(self) -> None:
            pass

        def current_device(self) -> torch.device:
            return torch.device("cpu")

        def device_name(self) -> str | None:
            return "Meta-CPU-Sim"

    def _meta_select() -> mp.Platform:
        accel = os.environ.get("MILES_ACCELERATOR", "cuda")
        if accel == "meta":
            return MetaPlatform()
        if accel == "cuda":
            return mp.Platform()
        if accel == "tpu":
            from miles.platforms.tpu import TpuPlatform

            return TpuPlatform()
        raise ValueError(f"MILES_ACCELERATOR={accel!r}; expected cuda, tpu, or meta")

    mp._select_platform = _meta_select
    if os.environ.get("MILES_ACCELERATOR") == "meta":
        mp.current_platform = MetaPlatform()
        mp.IS_TPU = False

    # Guard memory_utils on CPU nodes where torch.accelerator has no CUDA device.
    if not torch.cuda.is_available():
        import miles.utils.memory_utils as mmu

        mmu.clear_memory = lambda clear_host_memory=False: None
        mmu.available_memory = lambda: {"gpu": "0", "total_GB": 0.0, "free_GB": 0.0, "used_GB": 0.0, "allocated_GB": 0.0, "reserved_GB": 0.0}
        mmu.print_memory = lambda msg, clear_before_print=False: {}

    if os.environ.get("CKPT_META_SIM_NATIVE_META_OP") == "1":
        _install_native_miles_meta_op_hooks()
    elif os.environ.get("CKPT_META_SIM_META_TRAINER") == "1":
        import miles.ray.specs.train as mrt

        mrt._TRAINER_ACTOR_CLASSES["fsdp"] = "ckpt_meta_sim.miles_integration.meta_trainer.MetaTrainRayActor"
        mrt._TRAINER_ACTOR_CLASSES["meta"] = "ckpt_meta_sim.miles_integration.meta_trainer.MetaTrainRayActor"


def _install_native_miles_meta_op_hooks() -> None:
    """Wrap unmodified Miles FSDPTrainRayActor lifecycle methods under Meta-operator compute mode."""
    import functools

    from ..meta_operator import install_meta_compute_hooks, meta_compute_context

    world_size = int(os.environ.get("WORLD_SIZE") or os.environ.get("CKPT_META_SIM_RAY_GPUS") or "1")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    ring_mib = int(os.environ.get("CKPT_META_SIM_RING_MIB", "16"))
    save_pattern = os.environ.get("CKPT_META_SIM_SAVE_PATTERN", "zero")
    install_meta_compute_hooks(
        world_size=world_size,
        local_rank=local_rank,
        ring_mib=ring_mib,
        save_pattern=save_pattern,
    )

    try:
        import miles.ray.train_actor as miles_train_actor  # type: ignore[import-not-found]
        from miles.backends.fsdp_utils.actor import FSDPTrainRayActor  # type: ignore[import-not-found]
    except Exception:
        return

    miles_train_actor.get_local_gpu_id = lambda: int(os.environ.get("LOCAL_RANK", "0"))
    if getattr(FSDPTrainRayActor, "_ckpt_meta_sim_wrapped", False):
        return
    FSDPTrainRayActor._ckpt_meta_sim_wrapped = True  # type: ignore[attr-defined]

    for method_name in ("init", "train", "save_model", "update_weights", "wake_up", "sleep"):
        orig_method = getattr(FSDPTrainRayActor, method_name, None)
        if orig_method is None:
            continue

        @functools.wraps(orig_method)
        def _wrapped(self: Any, *a: Any, _orig: Any = orig_method, **kw: Any) -> Any:
            install_meta_compute_hooks(
                world_size=int(getattr(self, "world_size", world_size) or world_size),
                local_rank=int(getattr(self, "rank", local_rank) or local_rank),
                ring_mib=ring_mib,
                save_pattern=save_pattern,
            )
            with meta_compute_context():
                return _orig(self, *a, **kw)

        setattr(FSDPTrainRayActor, method_name, _wrapped)


def activate_miles_meta_shim() -> None:
    """Idempotently configure CPU/Meta shims so real Miles runs without physical GPUs."""
    global _ACTIVATED
    if _ACTIVATED:
        return
    _ACTIVATED = True
    _install_sglang_stubs_if_missing()
    _install_meta_platform_and_trainer()
