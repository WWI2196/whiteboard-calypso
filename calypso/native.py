"""Chooses the C++ core or its Python twins.

    from calypso.native import kernels, BACKEND
    kernels.hysteresis(values, lo, hi)

Uses the compiled C++ core (package `calypso_core`, built by `uv sync`) when it is
installed. Falls back to calypso/twins.py when it is not, or when the environment variable
CALYPSO_PURE_PYTHON=1 is set (handy for comparing speed, or on a machine with no
compiler).
"""
from __future__ import annotations

import os
from types import ModuleType

from . import twins

NAMES = ("side_support", "refine_quad", "fit_line_huber", "hysteresis", "ink_alpha", "compose",
         "range_over_frames", "stable_update")


def _load() -> tuple[ModuleType, str, str]:
    """Use the C++ core if it is built, otherwise the Python twins. Both give the same result."""
    if os.environ.get("CALYPSO_PURE_PYTHON", "") not in ("", "0"):
        return twins, "python", "CALYPSO_PURE_PYTHON is set"
    try:
        import calypso_core  # type: ignore[import-not-found]
    except ImportError as exc:
        return twins, "python", f"C++ core not built ({exc}); run `uv run poe install` with a C++ compiler"
    missing = [n for n in NAMES if not hasattr(calypso_core, n)]
    if missing:
        return twins, "python", f"C++ core is out of date (missing {missing}); run `uv run poe install`"
    return calypso_core, "c++", f"C++ core {calypso_core.__version__}"


kernels, BACKEND, BACKEND_INFO = _load()

__all__ = ["kernels", "twins", "BACKEND", "BACKEND_INFO"]
