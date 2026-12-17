"""CPU-only meta-tensor checkpoint storage stress simulator."""

from __future__ import annotations

import os
import sys
from pathlib import Path

__version__ = "0.1.0"


def _ensure_gdcp_on_path() -> None:
    try:
        import gdcp
        import gdtensor

        if getattr(gdcp, "__file__", None) and getattr(gdtensor, "__file__", None):
            return
    except ModuleNotFoundError:
        pass
    for mod in ("gdcp", "gdtensor", "gdtensor_conn"):
        sys.modules.pop(mod, None)
    candidates = []
    if env_home := os.environ.get("GDCP_HOME"):
        candidates.append(Path(env_home))
    candidates.append(Path(__file__).resolve().parents[3] / "gdcp")
    for cand in candidates:
        if (cand / "gdcp" / "__init__.py").is_file() and (
            cand / "gdtensor" / "__init__.py"
        ).is_file():
            text = str(cand)
            if text not in sys.path:
                sys.path.insert(0, text)
            return


_ensure_gdcp_on_path()

from .meta_operator import (  # noqa: E402
    get_registered_meta_fake_ops,
    install_meta_compute_hooks,
    meta_compute_context,
    pause_meta_modes,
    register_meta_fake_op,
)

__all__ = [
    "__version__",
    "get_registered_meta_fake_ops",
    "install_meta_compute_hooks",
    "meta_compute_context",
    "pause_meta_modes",
    "register_meta_fake_op",
]
