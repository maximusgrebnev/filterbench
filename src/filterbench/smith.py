"""Smith-chart coordinate transforms (the math behind the Smith / polar displays).

The Smith chart is a conformal (Möbius) map between the complex impedance plane
and the reflection-coefficient plane.  With a real reference impedance ``Z0``
and normalized impedance ``z = Z/Z0 = r + j·x``, the reflection coefficient is

    Γ = (z − 1) / (z + 1) = (Z − Z0) / (Z + Z0),

a lossless, one-to-one map of the right half z-plane (passive Z, Re ≥ 0) onto
the closed unit disk |Γ| ≤ 1.  The inverse is  z = (1 + Γ)/(1 − Γ).

The chart's grid is the image of the constant-r and constant-x lines:

* **constant-resistance circles** — for fixed ``r``, varying ``x`` traces the
  circle   center ``r/(1+r)`` (on the real axis),  radius ``1/(1+r)``.  Every
  such circle is internally tangent to the unit circle at the open-circuit point
  Γ = +1;  ``r = 0`` is the unit circle itself (the rim), ``r = 1`` passes
  through the centre Γ = 0 (the match point).

* **constant-reactance arcs** — for fixed ``x ≠ 0``, varying ``r ≥ 0`` traces
  the arc of the circle   center ``(1, 1/x)``,  radius ``1/|x|``   (only the part
  inside |Γ| ≤ 1 is drawn).  Inductive ``x > 0`` arcs bow into the upper half,
  capacitive ``x < 0`` into the lower half;  ``x = 0`` is the real axis.

Special points:  match ``z = 1`` → Γ = 0 (centre);  short ``z = 0`` → Γ = −1
(left);  open ``z = ∞`` → Γ = +1 (right);  the rim |Γ| = 1 is purely reactive
(r = 0, lossless).

All transforms are verified in the test suite (round-trip to ~1e-14, the circle
identities to machine precision, |Γ| ≤ 1 for passive Z).  Rendering lives in
:func:`filterbench.plotting.plot_smith_chart`; this module is pure math (no
matplotlib) so it is reusable for analysis and headless checks.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = [
    "z_to_gamma",
    "gamma_to_z",
    "constant_r_circle",
    "constant_x_circle",
]


def z_to_gamma(z, z0: float = 1.0) -> np.ndarray:
    """Reflection coefficient  Γ = (Z − Z0)/(Z + Z0).

    ``z`` is the impedance (complex; scalar or array).  Open circuit ``z = ∞``
    maps cleanly to ``Γ = +1``.  Requires finite ``z0 > 0``."""
    z_arr = np.asarray(z, dtype=complex)
    z0 = float(z0)
    if not (math.isfinite(z0) and z0 > 0.0):
        raise ValueError("reference impedance z0 must be positive and finite")
    is_inf = np.isinf(z_arr)
    with np.errstate(divide="ignore", invalid="ignore"):
        denom = z_arr + z0
        if np.any((~is_inf) & (np.abs(denom) < 1e-300)):
            raise ValueError("z = -z0 has singular reflection coefficient")
        gamma = np.where(is_inf, 1.0 + 0.0j, (z_arr - z0) / denom)
    return gamma


def gamma_to_z(gamma, z0: float = 1.0) -> np.ndarray:
    """Inverse map  Z = Z0·(1 + Γ)/(1 − Γ).

    Requires finite ``z0 > 0``.  ``gamma_to_z(z_to_gamma(Z, z0), z0) == Z``."""
    gamma = np.asarray(gamma, dtype=complex)
    z0 = float(z0)
    if not (math.isfinite(z0) and z0 > 0.0):
        raise ValueError("reference impedance z0 must be positive and finite")
    denom = 1.0 - gamma
    if np.any(np.abs(denom) < 1e-300):
        raise ValueError("Γ = 1 (open circuit) has no finite impedance")
    return z0 * (1.0 + gamma) / denom


def constant_r_circle(r: float) -> tuple[tuple[float, float], float]:
    """Constant-normalized-resistance circle: returns ``((center_re, 0), radius)``
    with center ``r/(1+r)`` and radius ``1/(1+r)``.  Requires ``r ≥ 0``."""
    r = float(r)
    if math.isnan(r) or r < 0.0:
        raise ValueError("normalized resistance r must be >= 0")
    if math.isinf(r):
        return (1.0, 0.0), 0.0
    return (r / (1.0 + r), 0.0), 1.0 / (1.0 + r)


def constant_x_circle(x: float) -> tuple[tuple[float, float], float] | None:
    """Constant-normalized-reactance circle: returns ``((1, 1/x), 1/|x|)``.

    Returns ``None`` for ``x == 0`` (the real axis — a line, not a circle)."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("normalized reactance x must be finite")
    if x == 0.0:
        return None
    inv_x = 1.0 / x
    if not math.isfinite(inv_x):
        raise OverflowError(f"reactance circle radius overflows for x={x}")
    return (1.0, inv_x), abs(inv_x)