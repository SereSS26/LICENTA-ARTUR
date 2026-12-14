"""roadobs — single inference/eval harness for UEM D-D (baseline) and τ-LR + VoI (method).

Submodules are imported lazily so that ``import roadobs`` never pulls torch / wandb
(and never initialises CUDA) by itself:

    roadobs.tracking   CoreWeave Forge (wandb) run contract
    roadobs.profiling  synchronised GPU latency / VRAM profiling (ABAB)

Usage from the workspace root: ``PYTHONPATH=src python -m roadobs.tracking smoke``.
"""

from __future__ import annotations

import importlib
from types import ModuleType
from typing import Final

__version__: Final[str] = "0.1.0"

_LAZY_SUBMODULES: Final[frozenset[str]] = frozenset({"tracking", "profiling"})

__all__ = ["__version__", *sorted(_LAZY_SUBMODULES)]


def __getattr__(name: str) -> ModuleType:
    if name in _LAZY_SUBMODULES:
        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
