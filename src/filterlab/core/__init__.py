"""Core synthesis & analysis engine (framework-agnostic, pure numpy/scipy)."""
from __future__ import annotations

from .spec import FilterSpec, FilterType, Approximation
from .prototype import Prototype, design_prototype
from .response import FrequencyResponse, analyze
from .tf import PolynomialOverflowError, transfer_function, tf_from_sos
from .timedomain import TimeResponse, step_response, impulse_response, dc_gain
from .autoorder import MaxOrderError, auto_order, meets_spec

__all__ = [
    "FilterSpec",
    "FilterType",
    "Approximation",
    "Prototype",
    "design_prototype",
    "FrequencyResponse",
    "analyze",
    "PolynomialOverflowError",
    "transfer_function",
    "tf_from_sos",
    "TimeResponse",
    "step_response",
    "impulse_response",
    "dc_gain",
    "auto_order",
    "meets_spec",
    "MaxOrderError",
]