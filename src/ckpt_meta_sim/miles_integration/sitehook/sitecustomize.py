"""Opt-in sitecustomize hook activating Miles Meta-Device shims inside Ray workers."""

from __future__ import annotations

import os


def _chain_other_sitecustomize() -> None:
    # Avoid recursion while preserving any system/venv sitecustomize if present.
    import importlib.util
    import sys
    from pathlib import Path

    this_dir = Path(__file__).resolve().parent
    for entry in list(sys.path):
        if not entry:
            continue
        p = Path(entry).resolve()
        if p == this_dir:
            continue
        cand = p / "sitecustomize.py"
        if cand.is_file():
            spec = importlib.util.spec_from_file_location("_chained_sitecustomize", cand)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            break


_chain_other_sitecustomize()

if os.environ.get("CKPT_META_SIM_ENABLE_MILES_SHIM") == "1":
    for _k in (
        "http_proxy",
        "https_proxy",
        "all_proxy",
        "no_proxy",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "ALL_PROXY",
        "NO_PROXY",
    ):
        os.environ.pop(_k, None)
    from ckpt_meta_sim.miles_integration.shim import activate_miles_meta_shim

    activate_miles_meta_shim()
