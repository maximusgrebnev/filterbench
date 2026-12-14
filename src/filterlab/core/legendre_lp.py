"""Legendre ("Papoulis L-optimal") low-pass prototype — derivation & synthesis.

What this family is
-------------------
Commercial Filter CAD calls these *Legendre* filters and notes they are
"sometimes referred to as Monotonic Class L filters": all-pole, monotonic
(no passband ripple, "passband curve slope varies between downward and zero
only, never upwards"), and "the steepest cutoff ... without producing any
passband ripples".  That is exactly A. Papoulis's 1959 optimum-monotonic
family (Proc. IRE 47, "On Monotonic Response Filters"; completed for even
orders in a later paper), summarised with worked examples in C. Bond,
"Notes on 'L' (Optimal) Filters" (2011).  The characteristic polynomial
L_n(w^2) is built from Legendre polynomials P_i — "a squared characteristic
polynomial derived from the Legendre polynomials", per the manual.

The construction (Bond eqs. 6/10/7, verified below to his 17-digit example)
---------------------------------------------------------------------------
For order n, with k = (n-1)//2 for odd n and k = (n-2)//2 for even n:

* odd  n = 2k+1:

      L_n(w^2) = integral from -1 to (2 w^2 - 1) of [ sum_i a_i P_i(x) ]^2 dx

* even n = 2k+2:

      L_n(w^2) = integral from -1 to (2 w^2 - 1) of (x+1) [ sum_i a_i P_i(x) ]^2 dx

with coefficients

* odd:   a_i = (2i+1) / (sqrt(2) (k+1)),                i = 0..k
* even:  a_i = (2i+1) / sqrt((k+1)(k+2)) for i of the same
         parity as k (0 <= i <= k), else a_i = 0.

Structural properties (all verified numerically in tests/test_legendre_lp.py):

* L_n(0) = 0 and L_n(1) = 1 for every n.  L_n(1) = 1 follows from
  Legendre orthogonality: integral_{-1}^{1} P_i P_j = 2/(2i+1) delta_ij
  (and integral_{-1}^{1} x P_i^2 = 0 by parity for the even-n weight),
  so L_n(1) = sum_i a_i^2 * 2/(2i+1), which the normalisations above
  make exactly 1.  Consequence: |H(j*1)|^2 = 1/(1+L_n(1)) = 1/2 — the
  -3 dB point sits *exactly* at w = 1 rad/s, so (unlike the Gaussian)
  no rescaling is needed to honour FilterLab's cutoff convention.
* dL_n/dw = 4 w [sum_i a_i P_i(2w^2-1)]^2 >= 0: L_n is monotonically
  non-decreasing in w (strictly, except at isolated zeros of the sum),
  hence |H|^2 = 1/(1+L_n) is monotonically non-increasing — the manual's
  "slope varies between downward and zero only, never upwards".
* L_n(w^2) >= 0 for w >= 0 (integrand non-negative), so |H|^2 <= 1 and the
  passband never exceeds 0 dB.
* n = 1 and n = 2 degenerate to Butterworth (L_1 = w^2, L_2 = w^4 give
  exactly 1/(1+w^{2n})); the family first differs from Butterworth at n=3,
  where it is already steeper (21.7 dB vs 18.1 dB at 2x cutoff for n=3).

Poles and transfer function
---------------------------
With omega^2 = -s^2 (Bond eq. 13),

    H(s) H(-s) = 1 / (1 + L_n(-s^2)),

so the denominator is a degree-n polynomial in u = s^2:
Q(u) = 1 + L_n(-u).  Its 2n roots in s come in +-pairs; H(s) keeps the n
left-half-plane roots (the Hurwitz factor) and is normalised to DC gain 1:

    H(s) = prod(-p_k) / prod(s - p_k).

The LHP choice is always well-defined: Q(u) has no roots on the negative
real u axis.  For u < 0 the argument -u > 0 and L_n is non-negative on
[0, inf) (monotone from L_n(0)=0), so Q(u) = 1 + L_n(-u) >= 1 there; and
Q(0) = 1.  Every root therefore avoids the principal square root's branch
cut, the principal sqrt has Re >= 0, and -sqrt(u) is *strictly* LHP.  Root
sets are conjugate-closed (Q is real), so H has real coefficients.

Verification anchors (tests/test_legendre_lp.py)
------------------------------------------------
* Bond's worked n=3 example, to ~1e-12:
  L_3(w^2) = 3 w^6 - 3 w^4 + w^2;  H(s) = 0.5773502691896 /
  (s^3 + 1.3107030551925 s^2 + 1.3589712494455 s + 0.5773502691896);
  poles -0.62033181713012371, -0.34518561903119696 +- 0.90086563551837810j.
* L_n(0)=0, L_n(1)=1, monotonicity, -3 dB at w=1, Butterworth degeneracy
  at n=1,2, steeper-than-Butterworth stopband, and group delay at the band
  edge below Chebyshev I (the manual's stated advantage).

Why there is no LC ladder here (yet)
------------------------------------
A doubly-terminated LC ladder needs the characteristic function
K(s) = sqrt(L_n(-s^2)) to be rational, i.e. L_n(-s^2) to spectral-factor
into A(s)A(-s) with *positive* extracted element values.  The spectral
factor exists (the roots pair off conjugately) for some orders, but element
positivity is not guaranteed a priori, and Commercial Filter CAD itself offers
no Legendre LC synthesis.  Per the project's iron rule this module ships
the verified transfer-function prototype only; LC synthesis for this family
stays an honest roadmap item rather than an unverified formula.
"""
from __future__ import annotations

import math

import numpy as np

__all__ = ["legendre_L_coeffs", "legendre_poles"]


def _legendre_P_coeffs(max_deg: int) -> list[np.ndarray]:
    """Legendre polynomials P_0..P_max_deg as ascending coefficient arrays.

    Bonnet's recurrence: (i+1) P_{i+1} = (2i+1) x P_i - i P_{i-1}.
    """
    polys = [np.array([1.0]), np.array([0.0, 1.0])]
    for i in range(1, max_deg + 1):
        shifted = np.concatenate(([0.0], polys[i]))          # x * P_i
        prev = np.concatenate((polys[i - 1],
                               np.zeros(len(shifted) - len(polys[i - 1]))))
        polys.append(((2 * i + 1) * shifted - i * prev) / (i + 1))
    return polys


def legendre_L_coeffs(n: int) -> np.ndarray:
    """Coefficients of the characteristic polynomial L_n(w^2), ASCENDING in w^2.

    L_n is the squared-sum-of-Legendre-polynomials integral of Papoulis; see
    the module docstring for the construction and its verification anchors.
    """
    if n < 1:
        raise ValueError(f"Legendre order must be >= 1, got {n}")
    k = (n - 1) // 2 if n % 2 else (n - 2) // 2
    polys = _legendre_P_coeffs(k)

    a = np.zeros(k + 1)
    if n % 2:
        for i in range(k + 1):
            a[i] = (2 * i + 1) / (math.sqrt(2.0) * (k + 1))
    else:
        for i in range(k + 1):
            if i % 2 == k % 2:
                a[i] = (2 * i + 1) / math.sqrt((k + 1) * (k + 2))

    # S(x) = sum_i a_i P_i(x), ascending coefficients
    S = np.zeros(k + 1)
    for i in range(k + 1):
        if a[i] != 0.0:
            S[: len(polys[i])] += a[i] * polys[i]

    # integrand: S^2 (odd n) or (x+1) S^2 (even n)
    integrand = np.polynomial.polynomial.polymul(S, S)
    if n % 2 == 0:
        integrand = np.polynomial.polynomial.polymul(
            integrand, np.array([1.0, 1.0]))

    # L_n(w^2) = F(2w^2 - 1) - F(-1), F = antiderivative of the integrand.
    # (Calling a Polynomial with another Polynomial composes them.)
    F = np.polynomial.Polynomial(
        np.polynomial.polynomial.polyint(integrand))
    Lw = np.asarray(F(np.polynomial.Polynomial([-1.0, 2.0])).coef,
                    dtype=float)
    Lw[0] -= float(F(-1.0))          # constant term only
    return Lw


def legendre_poles(n: int) -> np.ndarray:
    """The n LHP poles of the DC-normalised Legendre prototype.

    -3 dB sits exactly at w = 1 rad/s (L_n(1) = 1), matching FilterLab's
    cutoff convention with no rescaling.  Raises RuntimeError if the
    Hurwitz factorisation misbehaves (it must not — see module docstring).
    """
    L = legendre_L_coeffs(n)

    # Q(u) = 1 + L_n(-u), ascending in u = s^2:  flip signs of odd powers,
    # then add the 1 (L_n(0) = 0, but add rather than replace).
    Qu = L.copy()
    Qu[1::2] *= -1.0
    Qu[0] += 1.0

    u_roots = np.roots(Qu[::-1])          # np.roots wants descending order
    poles = np.empty(len(u_roots), dtype=complex)
    for i, u in enumerate(u_roots):
        r = np.sqrt(u)                    # principal sqrt: Re(r) >= 0
        poles[i] = -r if r.real > 0 else r
        # r.real == 0 would mean u on the negative real axis (branch cut) —
        # proven impossible above; fail loudly rather than ship a jw pole.
        if r.real == 0.0:
            raise RuntimeError(
                f"legendre poles: Q(u) root on the branch cut (u={u}); "
                "the derivation forbids this — internal error")

    # tripwires: strictly LHP + conjugate-closed (real-coefficient filter)
    if np.any(poles.real >= 0.0):
        raise RuntimeError("legendre poles: non-LHP root slipped through")
    seen = {(round(z.real, 9), round(z.imag, 9)) for z in poles}
    for z in poles:
        if abs(z.imag) > 1e-12 and (round(z.real, 9), round(-z.imag, 9)) not in seen:
            raise RuntimeError("legendre poles: not conjugate-closed")
    return poles