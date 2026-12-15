"""Gaussian low-pass prototype — derivation & synthesis.

What this family is
-------------------
Per the Commercial Filter CAD manual: "the filter type that results in the most
gradual pass band roll-off and the lowest group delay ... the step response
contains no overshoot at all", with the prototype transfer function "one
over the square root of the Maclaurin series expansion [of e^{-x}] using
the same number of terms as the order of the filter and using left half
plane poles only for the square root."  FilterBench additionally scales the
prototype so the -3 dB point lands at the cutoff (the house convention for
Butterworth/Bessel); the manual's own default normalisation instead matches
the Butterworth *high-frequency* attenuation — the two differ only by the
constant sqrt(n!) (10*log10(n!) dB), the shape is identical.

Derivation
----------
Ideal Gaussian magnitude: |H_ideal(jw)|^2 = exp(-w^2).  On the jw axis
s^2 = -w^2, so with u = s^2 the target is e^{u} ... more precisely we want
a rational H with

    H(s) H(-s) = 1 / M_n(s^2),        M_n(x) = sum_{k=0}^{n} (-x)^k / k!

the (n+1)-term Maclaurin truncation of e^{-x}.  Writing the monic Hurwitz
denominator D_n(s) = prod(s - p_k), the identity D_n(s) D_n(-s) =
n! M_n(s^2) is satisfied *exactly* by choosing

    p_k^2 = x_k   (the roots of M_n),   p_k = -sqrt(x_k)  (LHP branch),

because then D_n(s)D_n(-s) = prod(p_k^2 - s^2) = (-1)^n prod(s^2 - x_k)
= n! M_n(s^2)  (M_n is monic-up-to-(-1)^n/n! in x).  "One over the square
root of the Maclaurin series, left-half-plane poles only" is exactly this:
H(s) = sqrt(n!) / sqrt(M_n(s^2)) with the square root resolved to its
Hurwitz branch, normalised to DC gain 1.

On the axis: |H(jw)|^2 = 1 / M_n(-w^2) = 1 / sum_k w^{2k}/k!.

Why this is *the* Gaussian approximation
----------------------------------------
* Maclaurin match: M_n(-x) * sum_{k<=n} x^k/k! = 1 + O(x^{n+1}) — the
  Cauchy product coefficient of x^m (m <= n) is (1/m!) sum_k C(m,k)(-1)^k
  = (1/m!)(1-1)^m = delta_{m0}.  Hence
  |H(jw)|^2 = e^{-w^2} + O(w^{2n+2}): the rational prototype reproduces
  the ideal Gaussian magnitude to the highest order possible for n poles
  (matched terms 1..n plus the DC normalisation).
* -3 dB point: M_n(-w^2) = 2 has a unique positive root (the sum is
  strictly increasing), w_3dB(n) -> sqrt(ln 2) = 0.83255... as n -> inf
  (the ideal Gaussian's own -3 dB point): verified n=1: 1.0, n=3:
  0.83599, n=5: 0.83261, n=8: 0.832555.
* High-frequency asymptote: |H|^2 w^{2n} -> n! (converging as
  n!(1 - n/w^2)): the same w^{-2n} roll-off *rate* as Butterworth, the
  manual's "attenuation matches the Butterworth filter" up to the
  normalisation constant.
* All poles strictly LHP and conjugate-closed: M_n(x) > 0 for x < 0 (every
  term |x|^k/k! is positive there), so no root sits on the branch cut and
  the principal sqrt always yields Re >= 0; -sqrt is strictly LHP.  Real
  coefficients follow from conjugate closure.
* n = 1 degenerates to Butterworth n = 1 (M_1 = 1-x, root x=1, p=-1).
* Step response: the *ideal* Gaussian has none (its impulse response is a
  Gaussian; the step is an error function).  The rational prototype has
  complex pole pairs whose Q exceeds 1/2 at low order, so a small bounded
  ring appears (n=2: ~5e-4); tests assert convergence to DC=1 and a tight
  overshoot bound, not a false "exactly zero".

LC ladders
----------
Not synthesised here: a doubly-terminated LC ladder needs the
characteristic function sqrt(M_n(-s^2))-type quantity to spectral-factor
with positive elements; that is unverified territory and Commercial Filter CAD'
own Gaussian LC synthesis options are an advanced panel feature.  Per the
iron rule this module ships the verified transfer-function prototype only.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["gaussian_M_coeffs", "gaussian_poles", "gaussian_minus3db"]


def gaussian_M_coeffs(n: int) -> np.ndarray:
    """Coefficients of M_n(x) = sum_{k=0}^{n} (-x)^k/k!, ASCENDING in x."""
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"Gaussian order must be >= 1, got {n}")
    coeffs = np.empty(n + 1, dtype=float)
    term = 1.0
    coeffs[0] = 1.0
    for k in range(1, n + 1):
        term = -term / k
        coeffs[k] = term
    return coeffs


def gaussian_poles(n: int) -> np.ndarray:
    """The n LHP poles of the *canonical* Gaussian prototype (w_3dB unscaled).

    p_k = -sqrt(x_k) with x_k the roots of M_n and the principal square root
    (Re >= 0), i.e. "left half plane poles only for the square root".  The
    -3 dB point of this canonical form sits at w_3dB(n) < 1 for n >= 3;
    :func:`filterbench.core.prototype` rescales by 1/w_3dB to honour
    FilterBench's cutoff convention.  Raises RuntimeError if a root ever
    landed on the branch cut (proven impossible — see module docstring).
    """
    M = gaussian_M_coeffs(n)
    x_roots = np.roots(M[::-1])           # np.roots wants descending order
    poles = -np.sqrt(x_roots)             # principal sqrt: Re >= 0 -> LHP
    if not (np.all(np.isfinite(poles)) and np.all(poles.real < 0.0)):
        bad = x_roots[np.where(~(poles.real < 0.0))[0]]
        raise RuntimeError(
            f"gaussian poles: M_n root on the branch cut or RHP image "
            f"(x={bad}); the derivation forbids this — internal error")
    # tripwire: conjugate-closed => real-coefficient filter (distance-based)
    for z in poles:
        if abs(z.imag) > 1e-12 * max(1.0, abs(z)):
            if np.min(np.abs(poles - np.conj(z))) > 1e-8 * max(1.0, abs(z)):
                raise RuntimeError("gaussian poles: not conjugate-closed")
    return poles


def gaussian_minus3db(n: int) -> float:
    """The canonical prototype's -3 dB frequency: M_n(-w^2) = 2.

    M_n(-w^2) = sum_k w^{2k}/k! is strictly increasing on w >= 0 (every
    term is), so the root is unique; bisection on [1e-12, 2] (f(2) >= 3 > 0,
    f(1e-12) ~ -1 < 0).  Converges to sqrt(ln 2) as n -> inf.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"Gaussian order must be >= 1, got {n}")

    def f(w: float) -> float:
        w2 = w * w
        total = 1.0
        term = 1.0
        for k in range(1, n + 1):
            term *= w2 / k
            total += term
            if term < 1e-16 * total:
                break
        return total - 2.0

    lo, hi = 1e-12, 2.0
    flo = f(lo)
    if flo * f(hi) > 0:
        raise RuntimeError("gaussian -3dB bracketing failed")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0.0:
            return mid
        if flo * fm < 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)