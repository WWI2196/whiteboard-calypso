"""Selection of the C++ core or its Python equivalents.

    from calypso.native import BACKEND, kernels

    kernels.hysteresis(values, lo, hi)

The compiled package `calypso_core` is used when it is installed. The functions in calypso/twins.py
are used otherwise, or when CALYPSO_PURE_PYTHON=1 is set.
"""

from __future__ import annotations

import os
from types import ModuleType

from . import twins

NAMES = (
    "side_support",
    "refine_quad",
    "fit_line_huber",
    "hysteresis",
    "ink_alpha",
    "compose",
    "range_over_frames",
    "stable_update",
)


def _load() -> tuple[ModuleType, str, str]:
    """Return the kernel module, the backend name and a description of the choice."""
    if os.environ.get("CALYPSO_PURE_PYTHON", "") not in ("", "0"):
        return twins, "python", "CALYPSO_PURE_PYTHON is set"
    try:
        import calypso_core  # type: ignore[import-not-found]
    except ImportError as exc:
        return (
            twins,
            "python",
            f"C++ core not built ({exc}); run `uv run poe install` with a C++ compiler",
        )
    missing = [n for n in NAMES if not hasattr(calypso_core, n)]
    if missing:
        return (
            twins,
            "python",
            f"C++ core is out of date (missing {missing}); run `uv run poe install`",
        )
    return calypso_core, "c++", f"C++ core {calypso_core.__version__}"


kernels, BACKEND, BACKEND_INFO = _load()

__all__ = ["kernels", "twins", "BACKEND", "BACKEND_INFO"]
