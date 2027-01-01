"""Calypso C++ core (compiled). Import through `calypso.native`, which falls back to the
Python twins when this package is not built."""

from ._core import *  # noqa: F401,F403
from ._core import __version__  # noqa: F401
