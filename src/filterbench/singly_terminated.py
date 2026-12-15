"""Singly-terminated Butterworth / Chebyshev-I / Bessel / Gaussian /
Legendre LC ladders
(R_S = 0, R_S = ∞, or R_L = ∞).

Commercial Filter CAD manual, "Singly and Doubly Terminated Filters": doubly
terminated filters have a finite nonzero termination at both ends; singly
terminated filters have a finite nonzero termination at one end and an open
or shorted termination at the other — "singly terminated filters are
supported for shorted voltage sources, open current sources, and open
loads".  This module synthesizes all three modes:

  side="load"    R_S = 0 (ideal voltage source — the manual's "Source Res 0
                 / Voltage source" entry, the *shorted voltage source*),
                 R_L = r0 finite.  The shorted source absorbs any shunt
                 element at the input, so the ladder must START with a
                 series element.

  side="current" R_S = ∞ (ideal current source — the manual's "Source Res
                 Inf / Current source" entry, the *open current source*),
                 R_L = r0 finite.  The open source absorbs any series
                 element at the input (it carries the full source current,
                 so it is unobservable in the transimpedance), hence the
                 ladder must START with a shunt element.

  side="source"  R_S = r0 finite, R_L = ∞ (open load — the manual's
                 "Load Res Inf" entry, "useful for designs with ... no
                 loads or with reactive loads that may be absorbed by the
                 last synthesized element").  The open load absorbs any
                 series element at the output, so the ladder must END with
                 a shunt element (odd order therefore starts with a shunt).

Transfer definition.  For singly-terminated filters S-parameters and the
transducer gain are NOT defined — there is no matched reference impedance;
the manual says exactly this ("S parameters are not available because S
parameters are not defined for singly terminated filters").  The meaningful
quantity is the voltage transfer H = V_out / V_src (voltage-driven modes)
or the transimpedance Z_t = V_out / I_src (current-driven mode), and the
Butterworth target is

    |H(jw)|^2 = 1 / (1 + (w/wc)^(2N))                 (lowpass)
    |H(jw)|^2 = (w/wc)^(2N) / (1 + (w/wc)^(2N))       (highpass, dual)
    |Z_t(jw)|^2 = r0^2 / (1 + (w/wc)^(2N))            (lowpass, current)
    |Z_t(jw)|^2 = r0^2 (w/wc)^(2N) / (1 + (w/wc)^(2N))  (highpass, current)

and the Chebyshev-I target (eps = sqrt(10^(rp/10) − 1), T_n the Chebyshev
polynomial) is

    |H(jw)|^2  = 1 / (1 + eps^2·T_N(w/wc)^2)          (lowpass)
    |H(jw)|^2  = 1 / (1 + eps^2·T_N(wc/w)^2)          (highpass, dual)
    |Z_t(jw)|^2 = r0^2 · the same, per side.

and for the all-pole families (Bessel / Gaussian / Legendre) P is the
family's spectral factor (the Butterworth and Chebyshev-I closed forms
above are the special cases prod(1 + x²/p_k²) = 1 + x^(2N) and
1 + eps²·T_N(x)²):

    |H(jw)|^2  = 1 / |P(j·w/wc)|^2                    (lowpass)
    |H(jw)|^2  = 1 / |P(j·wc/w)|^2                    (highpass, dual)
    |Z_t(jw)|^2 = r0^2 · the same, per side.

Derivation (Cauer method I).  With the element-chain ABCD = [[A, B], [C, D]]
(thevenin-source form H = 1/[(A + R_S·C) + (B + R_S·D)/R_L]):

    side="load":    H = 1 / (A + B/r0)    →   A + B = B_N(s)   (normalized)
    side="source":  H = 1 / (A + r0·C)    →   A + C = B_N(s)   (normalized)
    side="current": Z_t = 1 / (C + D/r0)  →   C + D = B_N(s)   (normalized)

where B_N(s) is the N-th order Butterworth polynomial (B_N(0) = 1).  That
the denominator polynomial *is* B_N follows from |P(jw)|^2 = 1 + w^(2N)
having the unique polynomial solution P = ±B_N (P·P⁻ spectral factorization),
the sign fixed by P(0) = 1.  Two structural facts make the synthesis exact:

  1. Parity.  Induction over the chain (series Z = s·L, shunt Y = s·C) shows
     A and D contain only even powers of s while B and C contain only odd
     powers — so the coefficient match splits cleanly into
     A = even part of B_N and B (resp. C) = odd part of B_N.

  2. Driving-point immittances.  With the source shorted, the impedance seen
     from the load port is Z_out = B/A; with the load open, the impedance
     seen from the source is Z_in = A/C.  Each is a positive-real LC
     function whose Cauer continued-fraction expansion

         Z = q₁ + 1/(q₂ + 1/(q₃ + ...)),    qₖ = gₖ·s

     reads off the element g-values directly (quotients alternate
     series-Z / shunt-Y; every quotient of an LC reactance function is a
     pure positive multiple of s).  Z_out = odd/even and Z_in = even/odd are
     exact reciprocals of one another, which is why the two solutions are
     ladder mirrors: g_source(n) == reverse(g_load(n)) for every n.

The current-driven mode is the J-dual of the load side — no new synthesis.
Dualizing every element kind in place (same g-values, same order) conjugates
the chain ABCD by J = [[0, 1], [1, 0]] (series Z ↔ shunt Y = Z in
normalized units), so M_current = J·M_load·J: the dual ladder's C + D equals
the load ladder's A + B.  The transimpedance requirement C + D = B_N is
therefore read off the *same* continued fraction, the g-table is shared
(g_current == g_load, endpoint identities included), and

    Z_t(current ladder) = r0 · H(load-side ladder)   (identical networks,
                                                      dual terminations)

holds exactly — measured to 4e-13 relative over N = 1..13, both responses,
at random complex s.  Structurally: the ideal current source absorbs input
*series* elements (mirror image of the shorted voltage source absorbing
input shunts), so the current-side ladder starts shunt.

Endpoint identities (exact, verified for N = 1..14 to 1e-12): the element
nearest the termination is g = sin(π/2N), and the input-end element is
g = N·sin(π/2N) — mirrored on the source side.  The interior g-values have
no simpler closed form; they come out of the continued fraction exactly.

Highpass ladders are the element-wise duals of the lowpass solutions
(series L ↔ series C = 1/(g·r0·wc), shunt C ↔ shunt L = r0/(g·wc)), whose
transfer is the complementary Butterworth response.

Chebyshev-I (odd order only — the DC theorem).  The synthesis above never
used what B_N *is*: any characteristic polynomial P(s) with P(0) = 1 whose
LHP spectral factor yields positive Cauer quotients works the same way —
the requirements A + B = P (load), A + C = P (source), C + D = P (current)
read off the identical continued fraction.  For Chebyshev-I, P is the LHP
spectral factor of 1 + eps²·T_N(s/j)², built from the ellipse pole locus
p_k = −sinh(β)·sin(θ_k) + j·cosh(β)·cos(θ_k), β = asinh(1/eps)/N,
θ_k = (2k−1)π/(2N) (all N roots LHP by construction: sin θ > 0 on (0, π)).
The parity that makes the split exact is the same — but only for ODD N:

  * T_N(0) = 0 for odd N, so spec(0) = 1 and P(0) = 1 — compatible with the
    ladder's forced DC limit.
  * For EVEN N, T_N(0) = ±1, so the exact spec demands
    |H(0)|² = 1/(1 + eps²) < 1 — while EVERY lossless LC ladder has
    ABCD(0) = I (series L → 0 ohm, shunt C → open at DC), hence
    |H(0)| = 1 and |Z_t(0)| = r0 exactly.  The even-N spec is therefore
    unreachable in all three ST modes; the refusal names the theorem.
    (The Cauer fraction still extracts positive g-values for even N — they
    realize the spec shifted up by rp dB with H(0) = 1, measured to
    2.8e-14 dB — a different filter, refused rather than silently shipped.)
   * Bands inherit the rule: the band transform acts element-wise on
     *normalized* immittances, so it preserves the even-N +rp shift —
     bandstop |H(0)| = 1 where the spec demands 1/sqrt(1+eps²), bandpass
     edges at 0 dB where the spec demands −rp dB (T_N(±1)² = 1 for every
     N).  Odd N is the realizable band family too.

All-pole families (Bessel / Gaussian / Legendre — measured ceilings).
The Cauer engine is family-agnostic: only P changes.  Each family's poles
come from the core builders (Bessel and Gaussian rescaled so the −3 dB
point lands at 1 rad/s — the house cutoff convention, the same rule as
scipy's besselap(norm='mag'); Legendre exact at 1 rad/s by L_n(1) = 1) —
and all three have P(0) = 1 for EVERY order, so unlike Chebyshev-I there
is no parity constraint: the DC theorem is satisfied by construction (each
family's spec is 0 dB at DC).  The spectral factor P = prod(1 − s/p_k) is
built by the same balanced factor tree, and verification uses the root
product target −10·Σ_k log10|1 + x²/p_k²| (exact for real-coefficient P:
|P(jx)|² = P(jx)P(−jx) = prod(1 + x²/p_k²); the strict generalization of
the closed forms above, never formed from coefficients, so it is exact at
every order the poles are).  Measured ceilings — full-chain fidelity over
every order / side / response; the walls are structural (the poles
themselves are exact there — cross-checked by exact-Fraction recurrences
and coefficient identities: Bessel to ~1e-28 residual, Gaussian to ~1e-15
relative), so they are Cauer expansion failures, not precision artifacts:

  * Bessel ≤ 21 — at n=23 the expansion mis-terminates (22 elements for
    order 23), at n=25 a quotient goes non-positive.  Fidelity at the
    ceiling 6.4e-12 dB.  The core Bessel pole finder is separately guarded
    at order ≤ 26 (np.roots silently loses roots from 27 up — coefficient
    dynamic range ~(2n−1)!! ~ 1e34 — named refusal there instead of a
    silently wrong filter).
  * Gaussian ≤ 19 — at n=21 mis-termination, at n=23 non-positive
    quotient.  Defining identity P(s)·P(−s) = M_n(s²) (P(0) = 1 form, no
    n! factor).  Fidelity at the ceiling 4.9e-13 dB.
  * Legendre ≤ 25 — the Cauer quotients stay positive through n=25; the
    ceiling is the core Legendre branch-cut regime (sporadic named
    refusals at n ≥ 26 — a Q(u) root landing on a forbidden branch cut).
    Fidelity at the ceiling 8.0e-8 dB.

Tolerance law per family: 1e-9·max(1, max|P coef|/1e4) under each
family's OWN characteristic polynomial (the Legendre coefficients span
~1e8 at n=25 — the polynomial scale is the limiting precision, the band
mapping does not touch it).  Measured worst margins over the full ranges:
Bessel ≥ 135x, Gaussian ≥ 2040x, Legendre ≥ 76x.

Precision ceiling (measured, not assumed): the expansion prod(1 − s/p_k)
is the limiting step, and the *order of multiplication* matters — the
ellipse poles spread over |p| ∈ [sinh β, cosh β] (a factor of ~20 at
n=29, rp=0.5), so np.poly's sequential convolution mixes tiny and huge
reciprocal-root scales and loses digits badly (relative error of the
expanded factor at jw reaches 123% at n=35 — the coefficient vector is
garbage there).  The spectral factor is therefore built by a balanced
binary tree over the linear factors (1 − s/p_k), largest |1/p| first:
like scales meet like scales.  Measured against the root-product ground
truth (accurate to 2.3e-13 at every order): 13x better than np.poly at
n=17, 213x at n=21, 338x at n=25, 1128x at n=29; n=35 drops from 123%
to 3.2e-4.  ST Chebyshev-I is therefore verified for odd N ≤ 33 —
measured re-analysis fidelity ≤ 2.2e-4 dB across rp ∈ [0.1, 3] dB
(worst at n=33, ≥ 1100x under the order-aware tolerance) — and higher
orders are refused with the measured numbers (the error grows ~30x per
+4 orders: 1.0e-2 dB at n=37 rp=0.1, 0.92 dB at n=41 — past the ripple
itself).  Root-rescaling and longdouble were tried under the old
sequential construction and did not fix the basis representation
(longdouble is also platform-dependent: 64-bit on the target Windows
builds); the tree construction is the fix.

Verification chain (every synthesis re-analyzes itself before returning):
  * the Cauer quotients reconstruct A + B (load) / A + C (source) = P
    (B_N, or the Chebyshev-I spectral factor);
  * ABCD re-analysis through the shared ladder machinery matches the
    defining Butterworth |H|² over four decades.  Measured worst |Δ|:
    ≤ 2e-12 dB for N ≤ 14, 5.5e-11 dB at N = 20, 2.6e-10 dB at N = 24,
    3.1e-8 dB at N = 30 — the growth tracks the B_N coefficient scale
    (max |coef| ≈ 5e6 at N = 30), which is inherent to representing the
    Butterworth polynomial in double precision (its coefficients are
    algebraic irrationals — no exact rational recurrence exists).  The
    default verification tolerance is therefore order-aware: a strict
    1e-9 dB up to N = 20, scaling by max|coef|/1e4 beyond; the *measured*
    error is always reported, so fidelity is never masked;
  * the endpoint identities and the mirror theorem are pinned by tests;
  * N ≤ 3 closed forms are hand-derived and pinned: N=1 g=[1]; N=2 load
    [√2, 1/√2] / source [1/√2, √2]; N=3 load [3/2, 4/3, 1/2] / source
    [1/2, 4/3, 3/2] (normalized);
  * band ladders: the grid-free algebraic identity H_band(s) = 1/B_N(Omega(s))
    at random complex s (worst 5.2e-15 relative over N = 1..13, both sides,
    both responses); hand-derived N ≤ 2 element values; every resonator at
    f0 (L·C·w0² = 1 to 1e-12); band edges at |H|² = 1/2; the band-level
    mirror H_source == H_load (1.1e-15);
  * the current-driven mode: the grid-free transimpedance identity
    Z_t(s) = r0/B_N(s/wc) (LP) / r0·(s/wc)^N/B_N(s/wc) (HP) at random
    complex s (worst 4.0e-13 relative over N = 1..13); the cross-identity
    Z_t(current) == r0·H(load-side) tying it to the voltage-driven engine;
    hand-derived N ≤ 3 element values; Z_t(0) = r0 (LP) / 0 (HP),
    Z_t(∞) = 0 (LP) / r0 (HP), |Z_t(wc)|² = r0²/2; the order-aware dB
    fidelity carries over digit-for-digit (3.1e-8 dB at N = 30, same as LP).

Band ladders.  A Butterworth *band* response is the lowpass B_N composed
with the band mapping — H(s) = 1/B_N(Omega(s)), with
Omega = (s²+w0²)/(B·s) (bandpass) or B·s/(s²+w0²) (bandstop) — so the band
ladders are the band transform (:func:`filterbench.lc_band.band_transform`)
of the ST *lowpass* prototype at (r0, wc = 1 rad/s); the highpass
prototype plays no part.  This is exactly the manual's diplexer
construction ("the band pass and band stop legs of the diplexer are
synthesized using normal low pass ... design parameters except that the
reactive elements are calculated assuming a zero ohm source resistance").
The mapping is element-wise on immittances, so the terminations carry
through unchanged and every prototype arm becomes a resonator ringing at
exactly f0 = sqrt(f1·f2) (all L·C products equal 1/w0²); the two sides
realize the *identical* H(s) — the mirror theorem at band level, the
networks being duals.  Verified against |H|² = 1/(1+|Omega|^{2N}) over
f1/100..f2·100 in the log domain, with the same order-aware tolerance as
the LP/HP engine: the limiting precision is B_N's coefficients, which the
mapping does not touch — measured band fidelity tracks the LP fidelity to
the last digit for N ≤ 40 (7.1e-5 dB at N = 40, both responses).
The current-driven mode extends to bands for free: the band transform acts
element-wise on *normalized* immittances (series Z/r0, shunt Y·r0), and for
BP both arm kinds become g·Omega(s) while for BS both become
g·B²/(w0²·Omega(s)) — so the dualized (current-side) prototype transforms
into arms whose normalized immittances are identical element-wise, and
J-duality commutes with the transform: M_band(current) = J·M_band(load)·J.
Hence Z_t_band = r0·H_band(load) = r0/B_N(Omega(s)) (measured 3.9e-15
grid-free over N = 1..13, both responses; the cross-identity against the
load-side engine holds to 1.2e-15), verified in dB-ohm with the same
order-aware tolerance.

Scope: Butterworth (all orders, all sides, all four responses),
Chebyshev-I (odd order ≤ 33), Bessel (≤ 21), Gaussian (≤ 19), Legendre
(≤ 25) — every family on all three sides and all four responses; the band
ladders are the band transform of the ST prototype, same g-tables, same
verify chain.  Chebyshev-II and elliptic remain roadmap — not stubbed with
unverified formulas.  Finite-Q / E-series / Monte-Carlo analysis rides on
the transducer gain, which is undefined here, and the CLI refuses those
tools together with --st rather than printing meaningless numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .lc import LCElement, LCLadder, _si, ladder_abcd, ladder_transfer
from .lc_band import (_butterworth_spec_db, _chebyshev_spec_db,
                      _validate_band, band_map_omega, band_transform)

__all__ = [
    "STSynthesisError",
    "STLadder",
    "STBandLadder",
    "st_lowpass",
    "st_highpass",
    "st_bandpass",
    "st_bandstop",
    "st_lowpass_g",
    "st_highpass_g",
]

_SIDES = ("load", "source", "current")
_SERIES_KINDS = ("L_series", "C_series")
_SHUNT_KINDS = ("C_shunt", "L_shunt")
_APPROX = ("butterworth", "chebyshev1", "bessel", "gaussian", "legendre")
_ST_CHEB_MAX_ORDER = 33
# The all-pole families share the Cauer machinery (P(0) = 1 for every
# order — no parity constraint) with per-family measured ceilings; the
# wall anatomy (mis-terminating / non-positive Cauer quotients, and the
# core Legendre branch-cut regime) is documented in the module docstring.
_ST_ALLPOLE_FAMILIES = ("bessel", "gaussian", "legendre")
_ST_FAMILY_MAX_ORDER = {"bessel": 26, "gaussian": 25, "legendre": 25}


class STSynthesisError(ValueError):
    """A singly-terminated ladder could not be synthesized or self-verified."""


def _check_order_side(n: int, side: str) -> None:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"order must be a positive integer (got {n!r})")
    if side not in _SIDES:
        raise ValueError(
            f"side must be 'load', 'source', or 'current' (got {side!r})")


def _check_scale(r0: float, fc: float) -> None:
    if not (r0 > 0.0 and math.isfinite(r0)):
        raise ValueError(f"r0 must be positive and finite (got {r0!r})")
    if not (fc > 0.0 and math.isfinite(fc)):
        raise ValueError(f"cutoff must be positive and finite (got {fc!r})")


def _butterworth_poly(n: int) -> np.ndarray:
    """B_N(s), ascending coefficients (B_N(0) = 1, monic in s^N), built via
    the balanced factor tree so high orders stay well-conditioned."""
    k = np.arange(1, n + 1)
    angles = np.pi * (2 * k + n - 1) / (2 * n)
    roots = np.exp(1j * angles)
    return _factor_tree_poly(roots)


def _trim(p: np.ndarray) -> np.ndarray:
    """Drop high-order coefficients that are noise relative to the scale.

    Relative (not absolute) so the same code is safe for the O(1)
    coefficients of small-N Butterworth polynomials and the large-coefficient
    polynomials of high order alike.
    """
    p = np.asarray(p, dtype=float)
    scale = float(np.max(np.abs(p))) if p.size else 0.0
    tol = 1e-12 * scale
    i = len(p) - 1
    while i > 0 and abs(p[i]) <= tol:
        i -= 1
    return p[: i + 1]


def _polydiv(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial division a/b (ascending coefficients) -> (q, r), a = q·b + r.

    Requires deg(a) >= deg(b) after trimming.  Noise-level remainders break
    the loop early so float dust from the B_N root product can never
    masquerade as an extra ladder element.
    """
    a = _trim(np.asarray(a, dtype=float))
    b = _trim(np.asarray(b, dtype=float))
    if len(a) < len(b):
        raise STSynthesisError(
            "internal: polynomial division called with deg(a) < deg(b)")
    q = np.zeros(max(len(a) - len(b) + 1, 1))
    r = a.copy()
    b_scale = abs(float(b[-1]))
    for _ in range(len(a) + 2):
        rt = _trim(r)
        if len(rt) < len(b):
            break
        if len(rt) == 1 and abs(rt[0]) <= 1e-11 * max(b_scale, 1e-300):
            break  # remainder is noise: the ladder is exhausted
        shift = len(rt) - len(b)
        c = rt[-1] / b[-1]
        q[shift] += c
        r = _trim(r - c * np.pad(b, (shift, 0)))
    else:
        raise STSynthesisError("internal: polynomial division did not "
                               "terminate")
    return q, _trim(r)


def _butterworth_coef_scale(n: int) -> float:
    """max |coefficient| of B_N — the precision-limiting scale of the
    double-precision Butterworth polynomial."""
    return float(np.max(np.abs(_butterworth_poly(n))))


def _default_tol_db(n: int, poly: np.ndarray | None = None) -> float:
    """Order-aware verification tolerance.

    Strict 1e-9 dB up to N = 20 (measured fidelity ≤ 5.5e-11 dB there);
    beyond, scaled by max|coef|/1e4 — the coefficient growth is what
    limits re-analysis fidelity, not the synthesis itself.  A genuine
    synthesis bug (wrong denormalization, wrong structure) errs by
    O(0.1..100) dB and is caught at every order with wide margin.

    ``poly`` is the family's characteristic polynomial — its own
    coefficient scale is the limiting precision (the same principle
    :func:`_chebyshev1_tol_db` applies to the Chebyshev spectral factor).
    None selects B_N: the Butterworth path is digit-for-digit unchanged.
    Measured margins under this law over the full range (every order up
    to each family's cap, all three sides, both responses): Bessel
    ≥ 135x (worst at n=20 current highpass), Gaussian ≥ 2040x, Legendre
    ≥ 76x (worst at n=24 source lowpass) — the 25x floor is the design
    rule and every measured value clears it.
    """
    scale = (float(np.max(np.abs(poly))) if poly is not None
             else _butterworth_coef_scale(n))
    return 1e-9 * max(1.0, scale / 1e4)


def _chebyshev1_eps(rp_db: float) -> float:
    """Ripple factor eps = sqrt(10^(rp/10) − 1) (the codebase-wide
    Chebyshev-I convention, same as core.prototype)."""
    return math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)


def _factor_tree_poly(roots: np.ndarray) -> np.ndarray:
    """Ascending P, P(0) = 1, from the linear factors (1 − s/p_k) via a
    balanced binary tree sorted by descending |1/p| — like scales meet
    like scales.  Sequential np.poly convolution mixes tiny and huge
    reciprocal-root scales and loses digits at high order (measured for
    the Chebyshev ellipse: 13x..1200x worse than this construction across
    n = 15..35); the tree is the fix, shared by every family whose
    spectral factor comes from a pole list.

    The roots must be LHP by construction (the callers guarantee it —
    Chebyshev's ellipse locus, or the core families' verified pole
    lists); no runtime half-selection to get wrong.  P(0) = prod(1 −
    0/p_k) = 1 exactly (every factor's constant term is 1.0); the
    division documents the invariant.  np.real drops the ~1e-16·scale
    imaginary residue of the conjugate-pair structure (the exact product
    is real).
    """
    fac = [np.array([1.0, -1.0 / r], dtype=complex) for r in roots]
    fac.sort(key=lambda f: -abs(f[1]))
    while len(fac) > 1:
        merged = [np.convolve(fac[i], fac[i + 1])
                  for i in range(0, len(fac) - 1, 2)]
        if len(fac) % 2:
            merged.append(fac[-1])
        fac = merged
    P = np.real(fac[0])
    return P / P[0]


def _chebyshev1_poly(n: int, eps: float) -> np.ndarray:
    """LHP spectral factor P of 1 + eps²·T_n(s/j)² — ascending coefficients,
    P(0) = 1 (n odd: T_n(0) = 0, so spec(0) = 1 exactly).

    Poles on the ellipse locus p_k = −sinh(β)·sin(θ_k) + j·cosh(β)·cos(θ_k),
    β = asinh(1/eps)/n, θ_k = (2k−1)π/(2n) — the same construction the core's
    doubly-terminated `_chebyshev1_lp` uses, kept local so the ST engine's
    precision story lives in one file.  θ_k ∈ (0, π) ⇒ sin θ_k > 0 ⇒ every
    root has a negative real part by construction (the LHP half needs no
    root-finding).

    Precision: the expansion prod(1 − s/p_k) is the limiting step, and the
    order of multiplication decides how many digits survive (measured in
    the module docstring — ceiling odd n ≤ 33, enforced by
    `_check_st_family`).  The Cauer fraction needs coefficients, but the
    coefficients are built factor-tree-wise, never by np.poly's sequential
    convolution (the root-product ground truth plays no part in synthesis).
    """
    if n % 2 == 0:
        raise STSynthesisError(
            f"internal: Chebyshev-I spectral factor built for even order "
            f"{n} — the DC theorem refuses it upstream (_check_st_family)")
    if not (eps > 0.0 and math.isfinite(eps)):
        raise ValueError(f"eps must be positive and finite (got {eps!r})")
    beta = math.asinh(1.0 / eps) / n
    k = np.arange(1, n + 1)
    theta = (2 * k - 1) * np.pi / (2 * n)
    roots = -np.sinh(beta) * np.sin(theta) + 1j * np.cosh(beta) * np.cos(theta)
    # The roots are LHP by construction (sin θ > 0 on (0, π)) — no runtime
    # half-selection to get wrong; the ladder's own verify() re-checks the
    # spec end to end.  The factor-tree expansion (balanced, |1/p|-sorted)
    # is the precision story measured in the module docstring.
    return _factor_tree_poly(roots)


def _chebyshev1_tol_db(n: int, eps: float) -> float:
    """Order-aware verification tolerance for ST Chebyshev-I.

    Same shape as the Butterworth law but a 1e3 divisor: the Chebyshev
    spectral factor's coefficients grow faster with n (the ellipse poles
    spread over |p| ∈ [sinh β, cosh β]).  Under the factor-tree
    construction the measured fidelity is far below the old sequential
    numbers (4.9e-10 dB at n=17 rp=0.5, 3.0e-7 at n=25, 2.2e-4 at n=33),
    so the divisor now keeps ≥ 475x margin over the measured error across
    the verified odd-n ≤ 33 ceiling for rp ∈ [0.1, 3] dB — the 25x floor
    is the design rule, not the measured value.  A genuine synthesis bug
    errs by O(rp..100) dB and is caught with wide margin at every order.
    """
    scale = float(np.max(np.abs(_chebyshev1_poly(n, eps))))
    return 1e-9 * max(1.0, scale / 1e3)


def _st_family_poles(approx: str, n: int) -> np.ndarray:
    """LHP poles of the cutoff-1 rad/s normalized prototype of an
    all-pole family (the house cutoff convention: Bessel and Gaussian
    rescaled so the −3 dB point lands at 1 rad/s — the same rule as
    :func:`scipy.signal.besselap` with ``norm='mag'``; Legendre is exact
    at 1 rad/s by L_n(1) = 1).  The core builders carry their own
    verification (Legendre's branch-cut guard, Bessel's measured root
    wall); this seam only forwards them."""
    if approx == "bessel":
        from .core.prototype import _bessel_lp
        return np.asarray(_bessel_lp(n)[1], dtype=complex)
    if approx == "gaussian":
        from .core.prototype import _gaussian_lp
        return np.asarray(_gaussian_lp(n)[1], dtype=complex)
    if approx == "legendre":
        from .core.prototype import _legendre_lp
        return np.asarray(_legendre_lp(n)[1], dtype=complex)
    raise ValueError(
        f"internal: no pole list for approximation {approx!r} — only the "
        f"all-pole families {_ST_ALLPOLE_FAMILIES} have one")


def _allpole_spec_db(poles: np.ndarray, x) -> np.ndarray:
    """−10·log10|P(j·x)|² in the log domain via the ROOT PRODUCT — never
    forms coefficients, so it is exact at every order where the poles
    are:

        |P(j·x)|² = prod_k |1 + x²/p_k²|   ⇒  target = −10·Σ_k log10|1 + x²/p_k²|

    the family-agnostic generalization of the closed-form specs (for
    Butterworth prod(1 + x²/p_k²) = 1 + x^{2N}; for Chebyshev-I
    1 + eps²·T_N(x)² — the existing closed-form paths are kept for
    those two).  ``x`` is the normalized frequency (real array; negative
    values are fine — x² makes the target even).  No singularity at
    x = 0 (every factor is 1 there); x → ∞ diverges to −inf exactly as
    the closed forms do (the band machinery masks those points)."""
    x2 = np.asarray(x, dtype=float) ** 2
    acc = np.zeros(np.shape(x2), dtype=float)
    for p in poles:
        acc += np.log10(np.abs(1.0 + x2 / (p * p)))
    return -10.0 * acc


def _family_label(approx: str, rp_db: float | None) -> str:
    """Display name for describe()/CLI output."""
    if approx == "chebyshev1":
        return f"Chebyshev-I (rp = {rp_db:g} dB)"
    if approx == "butterworth":
        return "Butterworth"
    return {"bessel": "Bessel", "gaussian": "Gaussian",
            "legendre": "Legendre"}[approx]


def _st_tol_db(approx: str, n: int, rp_db: float | None) -> float:
    """The family's order-aware default verification tolerance.

    Butterworth: :func:`_default_tol_db` (B_N coefficient scale).
    Chebyshev-I: :func:`_chebyshev1_tol_db` (1e3 divisor — the ellipse
    factor's coefficients grow fastest).  Bessel / Gaussian / Legendre:
    :func:`_default_tol_db` under the family's OWN characteristic
    polynomial scale — the limiting precision is the polynomial's
    coefficients, which the band mapping does not touch."""
    if approx == "chebyshev1":
        return _chebyshev1_tol_db(n, _chebyshev1_eps(rp_db))
    if approx == "butterworth":
        return _default_tol_db(n)
    return _default_tol_db(n, _st_char_poly(approx, n, None))


def _check_st_family(approx: str, n: int,
                     rp_db: float | None = None) -> None:
    """Family validation + the Chebyshev-I DC theorem and the measured
    realizability/conditioning ceilings (raised before any synthesis
    happens)."""
    if approx not in _APPROX:
        raise ValueError(
            f"singly-terminated approximations: butterworth, chebyshev1, "
            f"bessel, gaussian, legendre (got {approx!r}) — elliptic and "
            f"chebyshev2 are roadmap; their Cauer targets are not "
            f"derived/verified here — not stubbed with unverified formulas")
    if approx == "chebyshev1":
        if rp_db is None or not (rp_db > 0.0 and math.isfinite(rp_db)):
            raise ValueError(
                f"chebyshev1 needs rp_db > 0 (got {rp_db!r})")
        if n % 2 == 0:
            raise ValueError(
                "singly-terminated Chebyshev-I is realizable for ODD order "
                "only (the DC theorem): every lossless LC ladder has "
                "ABCD(0) = I — "
                "series L → 0 ohm, shunt C → open at DC — so |H(0)| = 1 "
                "(load/source sides) or |Z_t(0)| = r0 (current side), while "
                "the exact Chebyshev-I spec has |H(0)| = 1/sqrt(1 + "
                "eps²·T_n(0)²) = "
                "1/sqrt(1 + eps²) < 1 for even n (T_n(0) = ±1) and = 1 for "
                "odd n (T_n(0) = 0).  Use odd order (n−1 / n+1), or the "
                "doubly-terminated Chebyshev path (no --st) for even-N "
                "ripple specs.")
        if n > _ST_CHEB_MAX_ORDER:
            raise ValueError(
                f"singly-terminated Chebyshev-I is verified for odd order ≤ "
                f"{_ST_CHEB_MAX_ORDER} (measured re-analysis fidelity ≤ "
                f"2.2e-4 dB across rp ∈ [0.1, 3] dB there, ≥ 1100× under the "
                f"order-aware tolerance); beyond, the coefficient→Cauer chain "
                f"degrades ~30× per +4 orders (measured: 1.0e-2 dB at n=37 "
                f"rp=0.1, 6.7e-3 at n=37 rp=0.5, 0.92 dB at n=41 — past the "
                f"ripple itself) and the g-values inherit it — use odd order ≤ "
                f"{_ST_CHEB_MAX_ORDER}, or Butterworth ST (verified to N=30).")
        return
    if approx == "butterworth":
        return
    # ---- all-pole families: bessel / gaussian / legendre ----
    if rp_db is not None:
        raise ValueError(
            f"rp_db is the Chebyshev-I ripple — it does not apply to "
            f"{approx} (got {rp_db!r}); pass rp_db=None")
    cap = _ST_FAMILY_MAX_ORDER[approx]
    if n > cap:
        raise ValueError(_ST_FAMILY_WALL_NOTE[approx].format(n=n, cap=cap))


_ST_FAMILY_WALL_NOTE = {
    "bessel": (
        "singly-terminated Bessel is realizable for order ≤ {cap} "
        "(measured Cauer walls: at n=23 the expansion mis-terminates — 22 "
        "elements for order 23; at n=25 a quotient goes non-positive; the "
        "poles themselves are exact to ~1e-28 residual at those orders, so "
        "the walls are structural, not precision artifacts).  Got n={n}.  "
        "Measured fidelity at the ceiling: 6.4e-12 dB (157× under "
        "tolerance).  Note the core Bessel pole finder is itself guarded at "
        "order ≤ 26 (np.roots silently loses roots beyond — named refusal "
        "there instead of a silently wrong filter)."),
    "gaussian": (
        "singly-terminated Gaussian is realizable for order ≤ {cap} "
        "(measured Cauer walls: at n=21 the expansion mis-terminates; at "
        "n=23 a quotient goes non-positive — structural, the core poles are "
        "exact to ~1e-15 relative residual).  Got n={n}.  Measured fidelity "
        "at the ceiling: 4.9e-13 dB (2040× under tolerance)."),
    "legendre": (
        "singly-terminated Legendre is realizable for order ≤ {cap}: above "
        "that the core Legendre pole construction enters its branch-cut "
        "failure regime (sporadic named refusals at n ≥ 26 — a Q(u) root "
        "landing on the branch cut the derivation forbids).  Got n={n}.  "
        "Measured ST fidelity at the ceiling: 8.0e-8 dB (117× under "
        "tolerance); the Cauer quotients themselves stay positive through "
        "n=25."),
}


def _cauer_g_values(n: int, side: str,
                    poly: np.ndarray | None = None) -> tuple[list[float], list[str]]:
    """Cauer method-I continued fraction -> (g-values, kinds), input->output.

    Normalized (R = 1 ohm, wc = 1 rad/s).  ``poly`` is the characteristic
    polynomial (ascending coefficients, P(0) = 1) whose spectral split drives
    the fraction — B_N(s) by default (poly=None), the family's spectral
    factor otherwise (Chebyshev-I, Bessel, Gaussian, Legendre — supplied by
    the caller via ``_st_char_poly``).  The load side expands
    Z_out = odd(poly)/even(poly) — the impedance seen from the load port with
    the source shorted — whose quotients come out load-end first, so the
    result is reversed at the end.  The source side expands
    Z_in = even(poly)/odd(poly) — seen from the source with the load open —
    already in input->output order.  When deg(num) < deg(den) the expansion
    starts by inverting (F(∞) = 0): the ladder for that immittance then
    begins with a shunt element, which is exactly the structural rule for
    each side (load: start series; source: end shunt).

    The current side (R_S = ∞, ideal current source) is the J-dual of the
    load side: dualizing every kind in place conjugates the chain ABCD by
    J = [[0,1],[1,0]] (M_current = J·M_load·J, swapping A<->D, B<->C), so
    its transimpedance requirement C + D = poly reads off the *same*
    continued fraction — the g-table is shared and the kinds are dualized
    (the ladder starts shunt: input series elements are unobservable in
    Z_t = 1/(C + D/r0) because they carry the full source current).
    """
    if side == "current":
        # J-dual of the load side: same continued fraction, kinds dualized
        gvals, kinds = _cauer_g_values(n, "load", poly)
        return gvals, ["shunt" if k == "series" else "series" for k in kinds]
    if poly is None:
        poly = _butterworth_poly(n)
    poly = np.asarray(poly, dtype=float)
    # Exact-degree parity split: for degree-n Hurwitz P(s) = even(s) + odd(s),
    # the higher-degree part always has exact degree n and the lower-degree part
    # exact degree n - 1 (no _trim cutoff that could delete legitimate small
    # leading terms such as Bessel n=23's 1.56e-13 * max|P|!).
    even = np.zeros(n + 1, dtype=float)
    even[0::2] = poly[0::2]
    odd = np.zeros(n + 1, dtype=float)
    odd[1::2] = poly[1::2]
    deg_even = n if (n % 2 == 0) else (n - 1)
    deg_odd = n if (n % 2 == 1) else (n - 1)
    even = even[: deg_even + 1]
    odd = odd[: deg_odd + 1]
    if side == "load":
        num, den = odd, even
        reverse = True
    else:
        num, den = even, odd
        reverse = False
    a, b = num.copy(), den.copy()
    if len(a) < len(b):
        a, b = b, a          # F(∞) = 0 → invert: first element is shunt
        kind = "shunt"
    else:
        kind = "series"
    gvals: list[float] = []
    kinds: list[str] = []
    for _step in range(n):
        # Each Cauer-I step peels g*s off deg(a) = deg(b) + 1:
        #   a(s) - g * s * b(s)  cancels the top degree identically and lowers
        #   degree by 2 (parity preserved), leaving r of exact degree deg(b) - 1.
        if len(a) != len(b) + 1 or b[-1] == 0.0:
            raise STSynthesisError(
                f"Cauer expansion degree mismatch at step {_step} "
                f"(n={n}, side={side}, len(a)={len(a)}, len(b)={len(b)})")
        g = float(a[-1] / b[-1])
        if not (math.isfinite(g) and g > 0.0):
            raise STSynthesisError(
                f"Cauer quotient is not a positive reactance (n={n}, "
                f"side={side}, g={g!r}) — the characteristic-polynomial "
                f"split did not produce a positive-element ladder")
        gvals.append(g)
        kinds.append(kind)
        if len(b) == 1:
            break
        # r = a - g * s * b, exact length len(a) - 2 = len(b) - 1
        # (s*b aligns b[0..len(b)-3] with a[1..len(a)-3]; top two terms cancel by parity)
        r = a[:-2].copy()
        r[1:] -= g * b[:-2]
        a, b = b, r
        kind = "shunt" if kind == "series" else "series"
    if len(gvals) != n:
        raise STSynthesisError(
            f"Cauer expansion produced {len(gvals)} elements for order {n} "
            f"(side={side}) — internal inconsistency")
    if reverse:
        gvals.reverse()
        kinds.reverse()
    return gvals, kinds


def _lp_elements(gvals: list[float], kinds: list[str],
                 r0: float, wc: float) -> list[LCElement]:
    """Denormalize lowpass g-values: series L = g·r0/wc, shunt C = g/(r0·wc)."""
    return [LCElement("L_series" if k == "series" else "C_shunt",
                      float(g) * r0 / wc if k == "series"
                      else float(g) / (r0 * wc))
            for k, g in zip(kinds, gvals)]


def _hp_elements(gvals: list[float], kinds: list[str],
                 r0: float, wc: float) -> list[LCElement]:
    """Denormalize highpass (dual): series C = 1/(g·r0·wc), shunt L = r0/(g·wc)."""
    return [LCElement("C_series" if k == "series" else "L_shunt",
                      1.0 / (float(g) * r0 * wc) if k == "series"
                      else r0 / (float(g) * wc))
            for k, g in zip(kinds, gvals)]


@dataclass(frozen=True)
class STLadder:
    """Singly-terminated Butterworth / Chebyshev-I / Bessel / Gaussian /
    Legendre LC ladder.

    ``side`` is "load" (R_S = 0 ideal voltage source, R_L = r0), "current"
    (R_S = ∞ ideal current source, R_L = r0), or "source" (R_S = r0,
    R_L = ∞ open load).  ``order`` is the element count = realized pole
    order (LP/HP — no band doubling exists here).  ``response`` is
    "lowpass" or "highpass".  ``approx`` selects the family and its
    measured realizability ceiling (Chebyshev-I: odd-order-only — the DC
    theorem — and ≤ 33; Bessel ≤ 21; Gaussian ≤ 19; Legendre ≤ 25 — see
    the module docstring); ``rp_db`` is the Chebyshev-I passband ripple
    (None for every other family).

    Only the element-chain analysis is meaningful on this class: transducer
    gain and S-parameters are undefined for singly-terminated filters (see
    the module docstring).  :meth:`transfer` / :meth:`transfer_db` give the
    voltage transfer H = V_out / V_src (voltage-driven sides); for
    side="current" the defined metric is the transimpedance
    :meth:`transfer_zt` Z_t = V_out / I_src (= r0·H of the J-dual load-side
    ladder).  :meth:`verify` re-analyzes the network against the defining
    target in whichever metric the side defines.
    """

    elements: list[LCElement]
    side: str
    r0: float
    cutoff_hz: float
    order: int
    response: str  # "lowpass" | "highpass"
    approx: str = "butterworth"
    rp_db: float | None = None

    def __post_init__(self):
        if self.side not in _SIDES:
            raise ValueError(
                f"side must be 'load', 'source', or 'current' "
                f"(got {self.side!r})")
        if self.response not in ("lowpass", "highpass"):
            raise ValueError(
                "response must be 'lowpass' or 'highpass' — singly-terminated "
                f"band ladders are roadmap (got {self.response!r})")
        _check_st_family(self.approx, self.order, self.rp_db)
        _check_scale(self.r0, self.cutoff_hz)
        if self.order != len(self.elements) or self.order < 1:
            raise ValueError(
                f"order {self.order} must equal the element count "
                f"{len(self.elements)} (>= 1)")
        series = [el.kind in _SERIES_KINDS for el in self.elements]
        shunt = [el.kind in _SHUNT_KINDS for el in self.elements]
        if not all(s != h for s, h in zip(series, shunt)):
            raise ValueError(
                "elements must be pure series/shunt reactances (no resonant "
                "composites in singly-terminated Butterworth ladders)")
        for a, b in zip(series, series[1:]):
            if a == b:
                raise ValueError("series/shunt elements must alternate")
        if self.side == "load" and not series[0]:
            raise ValueError(
                "load-side ladder must start with a series element — an "
                "input shunt is absorbed by the shorted (ideal voltage) source")
        if self.side == "current" and not shunt[0]:
            raise ValueError(
                "current-side ladder must start with a shunt element — an "
                "input series element is absorbed by the open (ideal "
                "current) source: it carries the full source current and is "
                "unobservable in Z_t = V_out/I_src")
        if self.side == "source" and not shunt[-1]:
            raise ValueError(
                "source-side ladder must end with a shunt element — an "
                "output series element is absorbed by the open load")
        want_series = ("L_series" if self.response == "lowpass"
                       else "C_series")
        want_shunt = ("C_shunt" if self.response == "lowpass"
                      else "L_shunt")
        for el, s in zip(self.elements, series):
            want = want_series if s else want_shunt
            if el.kind != want:
                raise ValueError(
                    f"{self.response} element mismatch: {el.kind} != {want}")
            if not (el.value > 0.0 and math.isfinite(el.value)):
                raise ValueError(
                    f"element values must be positive and finite "
                    f"(got {el.value!r})")

    @property
    def cutoff_rad(self) -> float:
        return 2.0 * math.pi * self.cutoff_hz

    @property
    def r_source(self) -> float:
        """0.0 (load — ideal voltage source), ∞ (current — ideal current
        source), or r0 (source side)."""
        if self.side == "load":
            return 0.0
        return math.inf if self.side == "current" else self.r0

    @property
    def r_load(self) -> float:
        """r0 (load / current sides) or ∞ (source side — open load)."""
        return math.inf if self.side == "source" else self.r0

    def to_ladder(self) -> LCLadder:
        """Bridge to the shared ABCD machinery.

        NOTE: only the element-chain analysis (``ladder_abcd``) is
        meaningful on the result — ``ladder_transfer`` assumes a thevenin
        source (its R_S·C term diverges at R_S = ∞), and ``ladder_gt_db`` /
        ``ladder_s_params`` assume a matched reference impedance; both are
        undefined for this termination.  For side="current" use
        :meth:`transfer_zt`, which reads the ABCD directly.
        """
        return LCLadder(list(self.elements), self.r_source, self.r_load,
                        self.cutoff_hz, self.order, self.response)

    def transfer(self, s) -> np.ndarray:
        """H(s) = V_out / V_src — the voltage-driven sides' metric.

        Load side: 1/(A + B/r0);  source side: 1/(A + r0·C).  Both are the
        IEEE limits of the shared thevenin-form ``ladder_transfer``.
        Undefined for side="current" (an ideal current source has no EMF) —
        use :meth:`transfer_zt` there.
        """
        if self.side == "current":
            raise ValueError(
                "voltage transfer H = V_out/V_src is undefined for current "
                "drive (R_S = ∞ — the ideal current source has no EMF); the "
                "defined metric is the transimpedance Z_t = V_out/I_src, "
                "see transfer_zt()")
        return ladder_transfer(self.to_ladder(), s)

    def transfer_zt(self, s) -> np.ndarray:
        """Z_t(s) = V_out / I_src — the transimpedance (side="current").

        With the ideal current source at the input, I_in = I_src and
        I_out = V_out/r0, so the ABCD gives I_src = V_out·(C + D/r0) and

            Z_t = 1/(C + D/r0) = r0/B_N(s/wc)          (lowpass)
            Z_t = r0·(s/wc)^N/B_N(s/wc)                (highpass)

        Equivalently Z_t = r0·H of the J-dual load-side ladder (the dual
        ABCD swaps A<->D, B<->C, so C + D reads the same B_N).  Units: ohm.
        """
        if self.side != "current":
            raise ValueError(
                f"transimpedance is the defined metric for side='current' "
                f"(got side={self.side!r}); the 'load'/'source' sides are "
                "voltage-driven — use transfer() for H = V_out/V_src")
        total = ladder_abcd(self.to_ladder(), s)
        c, d = total[..., 1, 0], total[..., 1, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (c + d / self.r_load)

    def transfer_db(self, f_hz) -> np.ndarray:
        """20·log10 of the side's metric: |H| in dB (voltage-driven) or
        |Z_t| in dB-ohm (current-driven).  For highpass, f = 0 is the
        honest −∞ limit (element impedances diverge); keep sweeps strictly
        above 0."""
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.side == "current":
                mag = np.abs(self.transfer_zt(2j * np.pi * f))
            else:
                mag = np.abs(self.transfer(2j * np.pi * f))
            return 20.0 * np.log10(mag)

    def describe(self) -> str:
        if self.side == "load":
            term = (f"R_S = 0 (shorted — ideal voltage source), "
                    f"R_L = {self.r0:g} ohm — singly terminated at the load")
        elif self.side == "current":
            term = (f"R_S = inf (open — ideal current source), "
                    f"R_L = {self.r0:g} ohm — singly terminated at the load")
        else:
            term = (f"R_S = {self.r0:g} ohm, R_L = inf (open load) — "
                    f"singly terminated at the source")
        family = _family_label(self.approx, self.rp_db)
        head = (f"{family} {self.response} LC ladder "
                f"(singly-terminated), N={self.order}, "
                f"fc={self.cutoff_hz:g} Hz\n  {term}")
        lines = [head]
        for i, el in enumerate(self.elements, start=1):
            unit = "H" if el.kind.startswith("L") else "F"
            pos = "series" if "series" in el.kind else "shunt"
            lines.append(f"  {el.kind[0]}{i} = {_si(el.value, unit)}"
                         f"  ({pos})")
        metric = ("|Z_t| = |V_out/I_src| (dB-ohm)"
                  if self.side == "current" else "|H| = |V_out/V_src|")
        lines.append("  note: S-parameters / transducer gain are undefined "
                     f"for singly-terminated ladders; the verified metric is "
                     f"{metric}")
        return "\n".join(lines)

    def verify(self, f_hz=None, tol_db: float | None = None) -> float:
        """Re-analyze the network; compare the side's metric² to the
        defining target.

        Butterworth — voltage-driven sides: |H|² vs 1/(1+(w/wc)^2N) (LP) or
        its highpass dual; Chebyshev-I — 1/(1+eps²·T_N(w/wc)²) (LP) or
        1/(1+eps²·T_N(wc/w)²) (HP); Bessel / Gaussian / Legendre —
        1/|P(j·w/wc)|² (LP) / 1/|P(j·wc/w)|² (HP) with P the family's
        spectral factor, evaluated as a root product (log domain, never
        forms coefficients).  Current-driven: the same target offset
        by 20·log10(r0) dB-ohm.  Default grid: four decades around fc
        (2001 points).  ``tol_db`` None selects the family's order-aware
        default (:func:`_st_tol_db`); an explicit value is honored
        exactly.  Returns the max |Δ| in dB; raises
        :class:`STSynthesisError` above the tolerance — a wrong g-formula or
        denormalization fails loudly instead of printing bad coils.
        """
        if tol_db is None:
            tol_db = _st_tol_db(self.approx, self.order, self.rp_db)
        if f_hz is None:
            f_hz = np.logspace(math.log10(self.cutoff_hz / 100.0),
                               math.log10(self.cutoff_hz * 100.0), 2001)
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        if np.any(f <= 0.0) or np.any(~np.isfinite(f)):
            raise ValueError("verify frequencies must be positive and finite")
        wn = (2.0 * np.pi * f) / self.cutoff_rad
        if self.approx == "butterworth":
            if self.response == "lowpass":
                target_db = _butterworth_spec_db(self.order, wn)
            else:
                target_db = _butterworth_spec_db(self.order, 1.0 / wn)
        elif self.approx == "chebyshev1":
            eps = _chebyshev1_eps(self.rp_db)
            if self.response == "lowpass":
                target_db = _chebyshev_spec_db(self.order, eps, wn)
            else:
                target_db = _chebyshev_spec_db(self.order, eps, 1.0 / wn)
        else:
            poles = _st_family_poles(self.approx, self.order)
            if self.response == "lowpass":
                target_db = _allpole_spec_db(poles, wn)
            else:
                target_db = _allpole_spec_db(poles, 1.0 / wn)
        if self.side == "current":
            target_db = target_db + 20.0 * math.log10(self.r0)  # dB-ohm
        got_db = self.transfer_db(f)
        err = float(np.max(np.abs(got_db - target_db)))
        if not math.isfinite(err) or err > tol_db:
            raise STSynthesisError(
                f"singly-terminated ladder verification failed: max |Δ| = "
                f"{err:.3e} dB > {tol_db:.1e} dB (N={self.order}, "
                f"side={self.side}, {self.response})")
        return err


@dataclass(frozen=True)
class STBandLadder:
    """Singly-terminated Butterworth / Chebyshev-I / Bessel / Gaussian /
    Legendre bandpass / bandstop LC ladder.

    Synthesized as the band transform (:func:`filterbench.lc_band.band_transform`)
    of the singly-terminated *lowpass* prototype at (r0, wc = 1 rad/s) — the
    manual's diplexer construction.  The band mapping is element-wise on
    immittances, so the terminations carry through unchanged and every
    prototype arm becomes a resonator ringing at exactly f0 = sqrt(f1·f2)
    (B = w2 − w1, w0² = w1·w2, rad/s):

        BP series L = g·r0  ->  series L'-C':   L' = g·r0/B,
                                                C' = B/(g·r0·w0²)
        BP shunt  C = g/r0  ->  parallel L'-C': L' = B·r0/(g·w0²),
                                                C' = g/(r0·B)
        BS series L = g·r0  ->  tank Lp||Cp:    Lp = g·r0·B/w0²,
                                                Cp = 1/(g·r0·B)
        BS shunt  C = g/r0  ->  branch Ls-Cs: Ls = r0/(g·B),
                                                Cs = g·B/(r0·w0²)

    The highpass prototype plays no part: a *band* response is the
    lowpass characteristic polynomial composed with the band mapping,
    H(s) = 1/P(Omega(s)) with P = B_N (Butterworth) or the Chebyshev-I
    spectral factor (``approx="chebyshev1"``, odd prototype order ≤ 33),
    and both voltage-driven sides realize the identical H(s) (the mirror
    theorem at band level), the networks being duals.

    The DC theorem carries over to bands: the band transform acts
    element-wise on *normalized* immittances and so preserves the even-N
    Cauer g-table's +rp dB shift of the lowpass spec — an even-N band
    ladder misses the band spec everywhere (bandstop: |H(0)| = 1 where
    the spec demands 1/sqrt(1+eps²); bandpass: band edges at 0 dB where
    the spec demands −rp dB, since T_N(±1)² = 1 for every N).  Odd N
    (T_N(0) = 0, spec(0) = 1) is the realizable family, and the refusal
    names the theorem.

    ``order`` is the *prototype* order (the FilterSpec convention for band
    filters); the realized pole order is 2·``order`` (the mapping is 2-to-1).
    ``band`` = (f1, f2) Hz.  As with :class:`STLadder`, only the element-
    chain analysis is meaningful here: transducer gain / S-parameters are
    undefined for this termination; the verified metric is
    |H| = |V_out/V_src| (voltage-driven sides) or |Z_t| = |V_out/I_src|
    (side="current", dB-ohm — the J-dual of the load side) against

        |H|² = 1 / (1 + |P(Omega)|²),  Omega = (w²−w0²)/(B·w)  (bandpass)
                                       Omega = B·w/(w0²−w²)    (bandstop)

    with P = B_N (|B_N(jΩ)|² = 1 + |Omega|^{2N}) or the Chebyshev-I
    spectral factor (|P(jΩ)|² = 1 + eps²·T_N(Ω)² at the mapped frequency).
    """

    elements: list[LCElement]
    side: str
    r0: float
    band: tuple[float, float]
    order: int
    response: str  # "bandpass" | "bandstop"
    approx: str = "butterworth"
    rp_db: float | None = None

    def __post_init__(self):
        if self.side not in _SIDES:
            raise ValueError(
                f"side must be 'load', 'source', or 'current' "
                f"(got {self.side!r})")
        if self.response not in ("bandpass", "bandstop"):
            raise ValueError(
                "response must be 'bandpass' or 'bandstop' — a band ladder "
                f"is the band transform of the singly-terminated lowpass "
                f"prototype (got {self.response!r})")
        f1, f2 = self.band
        _validate_band(f1, f2)
        _check_scale(self.r0, math.sqrt(f1 * f2))
        if not isinstance(self.order, (int, np.integer)) or self.order < 1:
            raise ValueError(
                f"prototype order must be a positive integer (got "
                f"{self.order!r})")
        _check_st_family(self.approx, self.order, self.rp_db)
        # The (side, order) ST lowpass arm pattern, input->output: the load
        # side starts series; the source side ends shunt (odd N therefore
        # starts shunt, even N starts series); the current side is the J-dual
        # of the load side and always starts shunt (an input series element
        # is absorbed by the ideal current source).  The band transform
        # preserves arm position and series/shunt character, so this pattern
        # — mapped to resonator kinds — is exactly what the ladder must look
        # like.
        start_series = (self.side == "load"
                        or (self.side == "source" and self.order % 2 == 0))
        arms = [(i % 2 == 0) if start_series else (i % 2 == 1)
                for i in range(self.order)]
        if self.response == "bandpass":
            want: list[str] = []
            for s in arms:
                want += (["L_series", "C_series"] if s
                         else ["L_shunt", "C_shunt"])
            if len(self.elements) != 2 * self.order:
                raise ValueError(
                    f"bandpass ladder needs 2·N = {2 * self.order} elements "
                    f"(one L-C pair per prototype arm), got "
                    f"{len(self.elements)}")
        else:
            want = ["LpCp_series" if s else "LsCs_shunt" for s in arms]
            if len(self.elements) != self.order:
                raise ValueError(
                    f"bandstop ladder needs one composite arm per prototype "
                    f"element (N = {self.order}), got {len(self.elements)}")
        got = [el.kind for el in self.elements]
        if got != want:
            raise ValueError(
                f"singly-terminated {self.response} structure mismatch "
                f"(side={self.side}, prototype N={self.order}): expected "
                f"kinds {want}, got {got} — the ladder must be the band "
                f"transform of the {self.side}-side ST lowpass prototype")
        # positivity, and every resonator ringing at exactly f0
        w0sq = (2.0 * math.pi * f1) * (2.0 * math.pi * f2)
        for el in self.elements:
            if not (el.value > 0.0 and math.isfinite(el.value)):
                raise ValueError(
                    f"element values must be positive and finite (got "
                    f"{el.value!r})")
            if el.kind in ("LpCp_series", "LsCs_shunt") and not (
                    el.value2 > 0.0 and math.isfinite(el.value2)):
                raise ValueError(
                    f"composite element value2 must be positive and finite "
                    f"(got {el.value2!r})")
        if self.response == "bandpass":
            prods = [self.elements[i].value * self.elements[i + 1].value
                     for i in range(0, len(self.elements), 2)]
        else:
            prods = [el.value * el.value2 for el in self.elements]
        for prod in prods:
            if abs(prod * w0sq - 1.0) > 1e-9:
                raise ValueError(
                    "every band resonator must ring at f0 = sqrt(f1·f2) "
                    f"(L·C·w0² = 1; got {prod * w0sq:.12g}) — "
                    "the band transform guarantees this; a hand-edited "
                    "ladder that breaks it is not the synthesis")

    @property
    def f1(self) -> float:
        return self.band[0]

    @property
    def f2(self) -> float:
        return self.band[1]

    @property
    def f0(self) -> float:
        """Geometric band center sqrt(f1·f2) — every resonator's frequency."""
        return math.sqrt(self.band[0] * self.band[1])

    @property
    def realized_order(self) -> int:
        """Realized pole count (the band mapping is 2-to-1)."""
        return 2 * self.order

    @property
    def r_source(self) -> float:
        """0.0 (load — ideal voltage source), ∞ (current — ideal current
        source), or r0 (source side)."""
        if self.side == "load":
            return 0.0
        return math.inf if self.side == "current" else self.r0

    @property
    def r_load(self) -> float:
        """r0 (load / current sides) or ∞ (source side — open load)."""
        return math.inf if self.side == "source" else self.r0

    def to_ladder(self) -> LCLadder:
        """Bridge to the shared ABCD machinery.

        NOTE: only the element-chain analysis (``ladder_abcd`` /
        ``ladder_transfer``) is meaningful on the result — ``ladder_gt_db``
        and ``ladder_s_params`` assume a matched reference impedance and are
        undefined for this termination.
        """
        return LCLadder(list(self.elements), self.r_source, self.r_load,
                        self.f0, self.realized_order, self.response,
                        band=(self.band[0], self.band[1]))

    def transfer(self, s) -> np.ndarray:
        """H(s) = V_out / V_src = 1/P(Omega(s)) — grid-free exact
        (voltage-driven sides; P = B_N or the Chebyshev-I spectral factor).
        Undefined for side="current" (an ideal current source has no EMF) —
        use :meth:`transfer_zt` there."""
        if self.side == "current":
            raise ValueError(
                "voltage transfer H = V_out/V_src is undefined for current "
                "drive (R_S = ∞ — the ideal current source has no EMF); the "
                "defined metric is the transimpedance Z_t = V_out/I_src = "
                "r0/P(Omega(s)), see transfer_zt()")
        return ladder_transfer(self.to_ladder(), s)

    def transfer_zt(self, s) -> np.ndarray:
        """Z_t(s) = V_out / I_src = r0/P(Omega(s)) (side="current").

        The J-dual of the load-side band ladder (the band transform acts
        element-wise on normalized immittances, so dualizing the prototype
        dualizes the band ladder): I_in = I_src and I_out = V_out/r0 give
        Z_t = 1/(C + D/r0), and the dual ABCD's C + D equals the load
        ladder's A + B — which is exactly P(Omega) for the band response.
        Units: ohm.
        """
        if self.side != "current":
            raise ValueError(
                f"transimpedance is the defined metric for side='current' "
                f"(got side={self.side!r}); the 'load'/'source' sides are "
                "voltage-driven — use transfer() for H = V_out/V_src")
        total = ladder_abcd(self.to_ladder(), s)
        c, d = total[..., 1, 0], total[..., 1, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            return 1.0 / (c + d / self.r_load)

    def transfer_db(self, f_hz) -> np.ndarray:
        """20·log10 of the side's metric: |H| in dB (voltage-driven) or
        |Z_t| in dB-ohm (current-driven).  A bandstop ladder is singular
        at exactly f0 on every side (Omega → ±inf; the network's evaluation
        there is the honest −∞/nan limit — keep verification grids
        off-exact-center, verify masks the point, or read the shoulders)."""
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            if self.side == "current":
                mag = np.abs(self.transfer_zt(2j * np.pi * f))
            else:
                mag = np.abs(self.transfer(2j * np.pi * f))
            return 20.0 * np.log10(mag)

    def describe(self) -> str:
        if self.side == "load":
            term = (f"R_S = 0 (shorted — ideal voltage source), "
                    f"R_L = {self.r0:g} ohm — singly terminated at the load")
        elif self.side == "current":
            term = (f"R_S = inf (open — ideal current source), "
                    f"R_L = {self.r0:g} ohm — singly terminated at the load")
        else:
            term = (f"R_S = {self.r0:g} ohm, R_L = inf (open load) — "
                    f"singly terminated at the source")
        family = _family_label(self.approx, self.rp_db)
        head = (f"{family} {self.response} LC ladder "
                f"(singly-terminated), prototype N={self.order} "
                f"(realized order {self.realized_order}), "
                f"f1={self.band[0]:g} Hz, f2={self.band[1]:g} Hz, "
                f"f0={self.f0:g} Hz\n  {term}")
        lines = [head]
        for i, el in enumerate(self.elements, start=1):
            lines.append(f"  {i}. {el.describe()}")
        metric = ("|Z_t| = |V_out/I_src| (dB-ohm)"
                  if self.side == "current" else "|H| = |V_out/V_src|")
        lines.append("  note: S-parameters / transducer gain are undefined "
                     f"for singly-terminated ladders; the verified metric is "
                     f"{metric}")
        return "\n".join(lines)

    def verify(self, f_hz=None, tol_db: float | None = None) -> float:
        """Re-analyze the network; compare |H|² to the band spec.

        The spec is the lowpass defining response at the mapped frequency:
        Butterworth −10·log10(1 + |Omega|^{2N}); Chebyshev-I
        −10·log10(1 + eps²·T_N(Omega)²); Bessel / Gaussian / Legendre
        −10·log10|P(j·Omega)|² with P the family's spectral factor, via
        the root product Σ_k log10|1 + Omega²/p_k²| (never forms
        coefficients) — all in the log domain (never overflows).  Default
        grid: f1/100 .. f2·100 (4001 points).
        ``tol_db`` None selects the family's order-aware default
        (:func:`_st_tol_db` — the limiting precision is the characteristic
        polynomial's coefficients, which the band mapping does not touch);
        an explicit value is honored exactly.  Returns the max |Δ| in dB;
        raises :class:`STSynthesisError` above the tolerance.

        Masking (verify_band's rule): a bandstop ladder is singular at
        exactly f0 on *both* sides (Omega → ±inf, spec → −inf; the network's
        float evaluation there is singularity noise), so points within 1e-11
        relative of f0 are excluded — the shoulders carry the check.  Any
        other non-finite deviation raises: silence is not an option.
        """
        if tol_db is None:
            tol_db = _st_tol_db(self.approx, self.order, self.rp_db)
        if f_hz is None:
            f_hz = np.geomspace(self.band[0] / 100.0, self.band[1] * 100.0,
                                4001)
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        if np.any(f <= 0.0) or np.any(~np.isfinite(f)):
            raise ValueError("verify frequencies must be positive and finite")
        omega = band_map_omega(f, self.band[0], self.band[1], self.response)
        if self.approx == "butterworth":
            target_db = _butterworth_spec_db(self.order, omega)
        elif self.approx == "chebyshev1":
            target_db = _chebyshev_spec_db(
                self.order, _chebyshev1_eps(self.rp_db), omega)
        else:
            target_db = _allpole_spec_db(
                _st_family_poles(self.approx, self.order), omega)
        if self.side == "current":
            # the same target offset by 20·log10(r0) — |Z_t|² = r0²·the spec
            target_db = target_db + 20.0 * math.log10(self.r0)
        got_db = self.transfer_db(f)
        mask = ~np.isfinite(got_db) & ~np.isfinite(target_db)
        if self.response == "bandstop":
            mask |= np.abs(f - self.f0) <= 1e-11 * self.f0
        if np.all(mask):
            raise STSynthesisError(
                "singly-terminated band ladder verification sweep had zero unmasked points")
        diff = np.abs(got_db - target_db)
        diff[mask] = 0.0
        if not np.all(np.isfinite(diff)):
            raise STSynthesisError(
                f"singly-terminated band ladder verification produced a "
                f"non-finite deviation outside the masked singularities "
                f"(N={self.order}, side={self.side}, {self.response}) — the "
                f"sweep hits a resonance the network cannot represent")
        err = float(np.max(diff))
        if not math.isfinite(err) or err > tol_db:
            raise STSynthesisError(
                f"singly-terminated band ladder verification failed: max "
                f"|Δ| = {err:.3e} dB > {tol_db:.1e} dB (prototype N="
                f"{self.order}, side={self.side}, {self.response})")
        return err


def _st_char_poly(approx: str, n: int,
                  rp_db: float | None) -> np.ndarray | None:
    """The family's characteristic polynomial (ascending, P(0) = 1);
    None selects the B_N default inside `_cauer_g_values`.

    Chebyshev-I: the ellipse-locus spectral factor.  Bessel / Gaussian /
    Legendre: the same balanced factor tree over the core families' LHP
    pole lists — all three are all-pole with P(0) = 1 for EVERY order
    (no parity constraint: the DC theorem is satisfied by construction),
    and the core builders carry their own verification and guards."""
    if approx == "chebyshev1":
        return _chebyshev1_poly(n, _chebyshev1_eps(rp_db))
    if approx in _ST_ALLPOLE_FAMILIES:
        return _factor_tree_poly(_st_family_poles(approx, n))
    return None


def st_lowpass_g(n: int, side: str, approx: str = "butterworth",
                 rp_db: float | None = None) -> np.ndarray:
    """Normalized g-values of the singly-terminated lowpass.

    R = 1 ohm, wc = 1 rad/s, input->output order.  Denormalize: series
    L_k = g_k·r0/wc, shunt C_k = g_k/(r0·wc).  Butterworth endpoint
    identities (exact): the element nearest the termination has
    g = sin(π/2N), the input-end element g = N·sin(π/2N) — mirrored on the
    source side.

    side="current" shares the "load" g-table (J-dual: the transimpedance
    requirement C + D reads off the same continued fraction); its kinds are
    the load-side kinds dualized in place, so the ladder starts shunt.
    ``approx`` "chebyshev1" (odd order ≤ 33) swaps B_N for the Chebyshev-I
    spectral factor; "bessel" (≤ 21) / "gaussian" (≤ 19) / "legendre"
    (≤ 25) swap it for those families' spectral factors — same continued
    fraction, same side rules, ceilings measured (module docstring).
    """
    _check_order_side(n, side)
    _check_st_family(approx, n, rp_db)
    gvals, _ = _cauer_g_values(n, side, _st_char_poly(approx, n, rp_db))
    return np.array(gvals)


def st_highpass_g(n: int, side: str, approx: str = "butterworth",
                  rp_db: float | None = None) -> np.ndarray:
    """Normalized g-values of the singly-terminated highpass.

    Same Cauer solution as the lowpass (the dual map is applied at
    denormalization): series C_k = 1/(g_k·r0·wc), shunt L_k = r0/(g_k·wc).
    side="current" shares the "load" table as above.  ``approx`` selects
    the family exactly as for :func:`st_lowpass_g`.
    """
    _check_order_side(n, side)
    _check_st_family(approx, n, rp_db)
    gvals, _ = _cauer_g_values(n, side, _st_char_poly(approx, n, rp_db))
    return np.array(gvals)


def st_lowpass(n: int, r0: float, fc: float, side: str,
               approx: str = "butterworth",
               rp_db: float | None = None) -> STLadder:
    """Synthesize (and self-verify) a singly-terminated lowpass.

    ``side`` "load": R_S = 0 (ideal voltage source), R_L = r0.
    ``side`` "current": R_S = ∞ (ideal current source), R_L = r0 — the
    manual's "open current source" mode; the verified metric is the
    transimpedance Z_t = V_out/I_src (dB-ohm).
    ``side`` "source": R_S = r0, R_L = ∞ (open load).
    ``approx`` "butterworth": target 1/(1+(w/wc)^2N); "chebyshev1"
    (odd order ≤ 33, ``rp_db`` ripple): 1/(1+eps²·T_N(w/wc)²) — the DC
    theorem refuses even orders; "bessel" (≤ 21) / "gaussian" (≤ 19) /
    "legendre" (≤ 25): 1/|P(j·w/wc)|² with P the family's spectral
    factor — ceilings measured, see the module docstring.
    """
    _check_order_side(n, side)
    _check_scale(r0, fc)
    _check_st_family(approx, n, rp_db)
    gvals, kinds = _cauer_g_values(n, side, _st_char_poly(approx, n, rp_db))
    wc = 2.0 * math.pi * fc
    lad = STLadder(_lp_elements(gvals, kinds, r0, wc), side, float(r0),
                   float(fc), int(n), "lowpass", approx=approx, rp_db=rp_db)
    lad.verify()
    return lad


def st_highpass(n: int, r0: float, fc: float, side: str,
                approx: str = "butterworth",
                rp_db: float | None = None) -> STLadder:
    """Synthesize (and self-verify) a singly-terminated highpass
    (element-wise dual of :func:`st_lowpass`; ``side`` "current" verified
    via the transimpedance, dB-ohm).  ``approx``/``rp_db`` select the
    Butterworth / Chebyshev-I target exactly as for the lowpass — the
    highpass target is the lowpass response composed with wc/w."""
    _check_order_side(n, side)
    _check_scale(r0, fc)
    _check_st_family(approx, n, rp_db)
    gvals, kinds = _cauer_g_values(n, side, _st_char_poly(approx, n, rp_db))
    wc = 2.0 * math.pi * fc
    lad = STLadder(_hp_elements(gvals, kinds, r0, wc), side, float(r0),
                   float(fc), int(n), "highpass", approx=approx, rp_db=rp_db)
    lad.verify()
    return lad


def _st_band(n: int, r0: float, f1: float, f2: float, side: str,
             response: str, approx: str = "butterworth",
             rp_db: float | None = None) -> STBandLadder:
    """Shared engine: ST lowpass prototype at wc = 1 rad/s -> band transform.

    Verification is doubly chained: ``st_lowpass`` self-verifies the
    normalized LP prototype (family + order-aware tolerance — the Chebyshev-I
    DC theorem refusal fires here for even orders), then the band ladder
    re-verifies against the composed band spec — the prototype's defining
    response at the mapped frequency Omega (Butterworth 1/(1+|Omega|^{2N}),
    Chebyshev-I 1/(1+eps²·T_N(Omega)²), all-pole families 1/|P(j·Omega)|²
    via the root product; |Z_t|² = r0²·the same for the current-driven
    side).
    """
    _check_order_side(n, side)
    _validate_band(f1, f2)
    _check_scale(r0, math.sqrt(f1 * f2))
    _check_st_family(approx, n, rp_db)
    # normalized prototype: wc = 2π·fc = 1 rad/s  ⇒  fc = 1/(2π) Hz
    proto = st_lowpass(n, r0, 1.0 / (2.0 * math.pi), side,
                       approx=approx, rp_db=rp_db)
    band = band_transform(proto.to_ladder(), f1, f2, response)
    lad = STBandLadder(list(band.elements), side, float(r0),
                       (float(f1), float(f2)), int(n), response,
                       approx=approx, rp_db=rp_db)
    lad.verify()
    return lad


def st_bandpass(n: int, r0: float, f1: float, f2: float,
                side: str, approx: str = "butterworth",
                rp_db: float | None = None) -> STBandLadder:
    """Synthesize (and self-verify) a singly-terminated bandpass.

    The g-values are the ST *lowpass* ones (:func:`st_lowpass_g` — there is
    no separate band g-table); each arm becomes an L-C pair resonating at
    f0 = sqrt(f1·f2):

        BP series arm g  ->  series L' = g·r0/B,   C' = B/(g·r0·w0²)
        BP shunt  arm g  ->  shunt L' = B·r0/(g·w0²),  C' = g/(r0·B)

    with B = 2π(f2−f1), w0² = (2πf1)(2πf2).  ``side`` selects the
    terminations exactly as for LP/HP ("load": R_S = 0, R_L = r0;
    "source": R_S = r0, R_L = ∞; "current": R_S = ∞, R_L = r0 — verified
    via the transimpedance |Z_t|² = r0²/(1+|P(Omega)|²), dB-ohm, the
    J-dual of the load side).  Realized order = 2·n; the verified metric
    for the voltage-driven sides is |H|² = 1/(1+|P(Omega)|²),
    Omega = (w²−w0²)/(B·w).  ``approx`` "chebyshev1" (odd prototype order
    ≤ 33, ``rp_db`` ripple) swaps B_N for the Chebyshev-I spectral factor —
    the DC theorem carries over (the band transform preserves the even-N
    +rp shift; see the module docstring).
    """
    return _st_band(n, r0, f1, f2, side, "bandpass",
                    approx=approx, rp_db=rp_db)


def st_bandstop(n: int, r0: float, f1: float, f2: float,
                side: str, approx: str = "butterworth",
                rp_db: float | None = None) -> STBandLadder:
    """Synthesize (and self-verify) a singly-terminated bandstop.

    Same lowpass g-values; each arm becomes a resonant composite ringing at
    f0 = sqrt(f1·f2):

        BS series arm g  ->  tank Lp = g·r0·B/w0²,  Cp = 1/(g·r0·B)  (series)
        BS shunt  arm g  ->  branch Ls = r0/(g·B),  Cs = g·B/(r0·w0²)  (shunt)

    Realized order = 2·n; |H|² = 1/(1+|P(Omega)|²), Omega = B·w/(w0²−w²)
    (voltage-driven sides; side="current" verifies |Z_t|² =
    r0²/(1+|P(Omega)|²) in dB-ohm).  The ladder is singular (metric → 0)
    at exactly f0 — the rejection pole.  ``approx``/``rp_db`` select the
    family target exactly as for :func:`st_bandpass`.
    """
    return _st_band(n, r0, f1, f2, side, "bandstop",
                    approx=approx, rp_db=rp_db)