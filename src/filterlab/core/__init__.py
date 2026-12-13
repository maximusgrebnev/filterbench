"""Core synthesis & analysis engine (framework-agnostic, pure numpy/scipy)."""
from __future__ import annotations

from .spec import FilterSpec, FilterType, Approximation
from .prototype import Prototype, design_prototype
from .response import FrequencyResponse, analyze
from .autoorder import MaxOrderError, auto_order, meets_spec

__all__ = [
    "FilterSpec",
    "FilterType",
    "Approximation",
    "Prototype",
    "design_prototype",
    "FrequencyResponse",
    "analyze",
    "auto_order",
    "meets_spec",
    "MaxOrderError",
]