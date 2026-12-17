"""FilterBench — open-source multi-domain filter design, analysis & visualization.

Heavy lifting lives in :mod:`filterbench.core` (pure NumPy/SciPy, zero GUI
dependencies) and the synthesis submodules (:mod:`filterbench.lc`,
:mod:`filterbench.active_cascade`, :mod:`filterbench.digital`, etc.).
"""
from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("filterbench")
except PackageNotFoundError:  # pragma: no cover - editable / uninstalled tree
    __version__ = "0.1.4"

__all__ = ["__version__"]
