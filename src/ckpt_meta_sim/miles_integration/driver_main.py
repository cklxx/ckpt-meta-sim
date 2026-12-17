"""Child-process entrypoint launching real Miles `train.py` with CPU/Meta shims and Ray."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import ray

from .shim import activate_miles_meta_shim


def _load_miles_train_module(miles_root: str | None) -> Any:
    if miles_root:
        candidate = Path(miles_root) / "train.py"
        if candidate.is_file():
            spec = importlib.util.spec_from_file_location("miles_real_train_entry", candidate)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                return mod
    import train as miles_train  # type: ignore[import-not-found]

    return miles_train


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    for proxy_key in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ):
        os.environ.pop(proxy_key, None)
    ray_cpus = int(os.environ.pop("CKPT_META_SIM_RAY_CPUS", "16"))
    ray_gpus = int(os.environ.pop("CKPT_META_SIM_RAY_GPUS", "4"))
    miles_root = os.environ.pop("CKPT_META_SIM_MILES_ROOT", "")
    sitehook_dir = str(Path(__file__).resolve().parent / "sitehook")

    # Guarantee sitehook & Meta shims propagate into every Ray actor and subprocess.
    cur_pp = os.environ.get("PYTHONPATH", "")
    if sitehook_dir not in cur_pp.split(":"):
        os.environ["PYTHONPATH"] = f"{sitehook_dir}:{cur_pp}" if cur_pp else sitehook_dir

    activate_miles_meta_shim()

    env_vars = {
        k: v
        for k, v in os.environ.items()
        if k
        in (
            "PYTHONPATH",
            "CKPT_META_SIM_ENABLE_MILES_SHIM",
            "CKPT_META_SIM_META_TRAINER",
            "CKPT_META_SIM_NATIVE_META_OP",
            "CKPT_META_SIM_RING_MIB",
            "CKPT_META_SIM_SAVE_PATTERN",
            "CKPT_META_SIM_CONFIG_JSON",
            "MILES_ACCELERATOR",
            "TORCH_COMPILE_DISABLE",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    }
    ray.init(
        num_cpus=ray_cpus,
        num_gpus=ray_gpus,
        ignore_reinit_error=True,
        runtime_env={"env_vars": env_vars},
        logging_level="ERROR",
    )
    try:
        sys.argv = ["train.py", *args]
        miles_train = _load_miles_train_module(miles_root or None)
        asyncio.run(
            miles_train.with_disposer(
                miles_train.train,
                miles_train.parse_orchestrator_startup_info(),
            )
        )
    finally:
        if ray.is_initialized():
            ray.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
