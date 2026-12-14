"""Elliptic / Chebyshev-II LC ladder synthesis — the realizability theorem.

Status
------
**Odd orders (n = 3, 5, 7, …) ARE realizable** as exact LC chains with tuned
resonant arms — order 3 in closed form, order 5 by a deterministic numeric
solver (engine-gated).  **Even orders are NOT realizable** — a structural
obstruction (exact, no search involved): even-n elliptic fails at DC, even-n
Chebyshev-II fails at high frequency.  Order 1 is degenerate (one element,
no zeros).  Order ≥ 7 does not converge within the solver's start budget —
recorded as an open question, never as a proof.  This module synthesizes the
shipped chains (:func:`stopband_lc_ladder`; closed forms :func:`lc_pi3_closed`
/ :func:`lc_t3_closed`, numeric solver :func:`lc_odd_n_numeric`), reports the
family structure (:func:`elliptic_lc_chain_family`), and refuses everything
else honestly (:func:`elliptic_lc_refusal`).

The pure-chain wall (why resonant arms are needed at all)
---------------------------------------------------------
A chain of *single* reactance arms (the Butterworth / Chebyshev-I topology:
every series arm one L or C, every shunt arm one L or C) has cascade matrix
entries that are Laurent polynomials in ``s`` with poles only at ``s = 0``
and ``s = ∞``.  With ``Xi = (A + R_S C) + (B + R_S D)/R_L`` and
``S21 = 2/Xi`` (matched case), the transmission can only vanish where ``Xi``
diverges — at ``w = 0`` or ``w = ∞``.  A pure chain therefore has **no finite
transmission zero**, while elliptic / Chebyshev-II prototypes carry their
whole point — the sharper transition — in finite ``jw``-axis zeros at
``w_i`` (see :func:`elliptic_transmission_zeros`).  Resonant arms fix this:
a series parallel-LC tank (``Z = sL/(1 + s²LC)``, open at resonance) or a
shunt series-LC arm (``Y = sC/(1 + s²LC)``, short at resonance) puts a finite
``jw``-axis pole into ``Xi``, hence a transmission zero into ``S21``.

Odd n: the forced family and its closed-form solution
-----------------------------------------------------
For an odd-n stopband target ``S21 = gain·N_R/D_T`` (``N_R = Π(s² + w_i²)``,
degree ``n−1``; ``D_T`` monic, degree ``n``) the coefficient identity
``P·gain·N_R ≡ 2·D_T·Q`` (``P/Q = Xi`` reduced) plus ``gcd(D_T, N_R) = 1``
forces, exactly:

1. **Tuning.**  Every zero factor ``(s² + w_i²)`` of ``N_R`` must divide the
   resonator-denominator product ``Q``: each resonator is tuned to a
   transmission zero, ``L_t·C_t = 1/w_i²``.  (Structural — survives in every
   family; the extra degree of freedom lives in the *reflection* poles of
   ``S11`` at the zeros, while ``S21``'s denominator stays degree ``n``.)
2. **Arm census.**  DC compatibility (``S21(0) = 1``: series arms L/tank,
   shunt arms C/series-LC) plus the state budget forces ``k = (n−1)/2``
   tuned resonators alternating with ``k + 1`` pure arms — ``n`` arms,
   ``3k + 1`` components, ``n`` free element values after the tuning
   substitutions, against ``n`` coefficient equations (``s¹…sⁿ`` of the
   reduced numerator ``P_red = (2/d₀)·D_T``, whose constant term ``P(0) = 2``
   is automatic ⇔ ``S21(0) = 1``).  **Square — not over-determined.**
3. **Closed form (order 3, verified).**  For the 3-arm π
   ``[C₁][tank(L,C)][C₃]`` with monic ``D_T = d₃s³ + d₂s² + d₁s + d₀``:

       S² − (2d₁/d₀)·S + 2(d₂ − gain)/d₀ = 0     (roots are {L, S}, S = C₁+C₃)
       C = S·gain / (2(d₂ − gain))
       L = 2d₁/d₀ − S
       C₁·C₃ = C·(2d₃/gain − S);   C₁, C₃ = roots of t² − S·t + C₁C₃
       tuning:  L·C = gain/d₀ = 1/w_z²   (automatic from the identity)

   The T ``[L₁][slc(L₂,C₂)][L₃]`` is the impedance dual (same quadratic for
   ``C₂``, then ``L₂ = (gain/d₀)/C₂``, ``S_L = 2d₁/d₀ − C₂``,
   ``L₁L₃ = (2/d₀ − (gain/d₀)·S_L)/C₂``).  Both were checked through the
   ABCD engine: elliptic n=3 (Rp=0.5/Rs=40) identity residual 1.3e-11,
   G_T relative error 1.8e-11; (0.1/60) 4.4e-11 / 2.0e-11; Chebyshev-II
   n=3 (Rs=40) — a *double-root* case (discriminant ≈ 0 to 1e-13, exact) —
   1.9e-10 / 1.5e-10.  ``S21(0) = 1.000000000000`` in every case.

   **Order 5** extends the same square structure (5-arm π
   ``[C₁][tank₂][C₃][tank₄][C₅]``, one tuned resonator per zero pair, 5
   unknowns vs 5 equations).  No compact closed form was found; the system
   is instead solved *deterministically* — fixed-seed multi-start
   least-squares on the coefficient identity, trying both resonator-tuning
   assignments (ascending zeros, then their mirror — which assignment's
   basin is reachable depends on the start distribution: exploration runs
   with other seeds/bounds found the Chebyshev-II n=5 π converging only
   under the mirror), and every candidate is engine-gated before shipping
   (:func:`lc_odd_n_numeric`).  Verified through the ABCD engine: elliptic
   n=5 (0.5/40) and (0.1/60), Chebyshev-II n=5 (Rs=40), both π and T —
   engine errors ~1e-7…1e-11, ``S21(0) = 1.000000000000`` everywhere.  **Order ≥ 7** does not converge
   within the start budget (best identity residual ~1e-5 across the full
   budget, both assignments) — an open question, *not* a proven
   impossibility; the correction-history lesson governs how it is reported.

Even n: structurally impossible (exact, no search)
--------------------------------------------------
* **Elliptic (any even n).**  The target's DC value is
  ``S21(0) = H(0) = 10^(−Rp/20)`` (even-n elliptic passband minimum sits at
  DC — e.g. Rp=0.5 dB → ``0.944061``).  But *any* equal-termination pure-LC
  chain — resonant arms included — has ``S21(0) ∈ {0, 1}`` exactly: at DC
  every inductor is a short and every capacitor an open, so the DC network
  is a graph of shorts/opens and ``V_out ∈ {V_th/2, 0}``.  ``0.944061 ∉
  {0, 1}`` ⇒ no chain realization, for any element values.  (Unequal
  terminations could in principle move the DC value, but then the HF value
  ``2√(R_S/R_L)·10^(−Rs/20) ≠ 1`… the pair cannot simultaneously land in
  ``{0,1}`` for ``Rs ≠ Rp``; FilterLab's ladder model is equal-termination
  anyway.)
* **Chebyshev-II (any even n).**  Even-n Chebyshev-II has all ``n`` zeros
  finite, so ``S21(∞) = gain = 10^(−Rs/20)`` exactly (Rs=40 dB → ``0.01``),
  while ``S21(0) = 1`` (DC-compatible).  A chain that is DC-transparent
  (needed for ``S21(0) = 1``) has series arms L/tank and shunt arms C/
  series-LC; at HF the series L opens and the shunt C shorts, so HF
  transparency (``S21(∞) ≠ 0``) forbids *both* — every arm must be a tank
  (HF-short in series) or a series-LC (HF-open in shunt).  Such an all-
  resonator chain is HF-transparent only if it forms an unbroken through
  path, forcing ``S21(∞) ∈ {0, 1}``.  ``0.01 ∉ {0, 1}`` ⇒ impossible.

Correction history (why this module used to say "not realizable")
-----------------------------------------------------------------
An earlier revision claimed *no* order ≥ 2 was realizable and backed it with
multi-start least-squares searches (best residuals 2.1e-1 … 4.7e-2).  Those
claims were **artifacts**, retracted here so the correction is auditable:

* the family enumeration counted components = n ("k resonators + 1 pure
  arm"), but the true Cauer π for odd n is ``k`` tuned resonators + ``k+1``
  pure shunt arms = ``3k+1`` components — the "extra" freedom lives in the
  ``S11`` reflection poles, and the system is square, not over-determined;
* the optimizers stalled ~1e-4 from exact solutions on near-degenerate
  quadratics (discriminants ~1e-14 — the Chebyshev-II n=3 case is exactly
  such a double root); a stall is not a proof of absence;
* the re-verification script carried an ``s = 2jω`` bug (target evaluated at
  double frequency), which voided every earlier engine rejection.

With the bug fixed and the closed forms derived by hand, the engine confirms
the odd-n synthesis to ~1e-10–1e-11; the even-n impossibility stands on the
structural DC/HF arguments above (exact values, not search residuals).  The
same discipline governs the order-5 solver (the engine gates every candidate)
and the order-≥7 status (non-convergence is reported as a solver-budget
limit, never as a proof).

What Commercial Filter CAD actually ships
-----------------------------------
Its manual offers elliptic / Chebyshev-II stopband filters as "Classic LC
Tank" and "Bridged T".  The **Classic LC Tank** is precisely the π/T
synthesis above (tuned tank arms in a chain) — this module now implements
it.  The **Bridged T** spans its ports with a bridge element (a T-section
plus a cross arm), outside the cascade-chain model ``LCLadder`` implements;
a 4-element bridged-T numerically failed to fit the n=3 elliptic target and
its element values are not published in extractable form, so it stays
roadmap.  The digital (ZPK / IIR) elliptic and Chebyshev-II designs are
unaffected and fully supported.

Cross-checks (tests/test_lc_elliptic.py)
----------------------------------------
* the normalized prototype's transmission zeros are real, finite, in the
  stopband, and ``|H| = 0`` to machine precision at each;
* the π/T closed forms reproduce the verified element values (both spec
  pairs, elliptic and Chebyshev-II, including the double root);
* the order-5 numeric solver is deterministic (same seed → same ladder),
  reproduces its verified element values, and its π/T solutions agree with
  the impedance-duality map (shunt C ↔ series L at equal value; tank
  (L,C) ↔ slc (C,L));
* every synthesized ladder passes the module's own engine gate: dense-grid
  ``|S21|²`` vs the target to < 1e-6 relative (achieved: ~1e-10), with
  ``S21(0) = 1`` and the tuning invariant ``L_t·C_t = 1/w_z²``;
* a same-order Butterworth chain's ``|S21|`` stays bounded away from zero at
  every finite frequency, and its HF asymptote is ``w^−2n`` (elliptic odd-n
  is ``w^−2``) — the two families cannot be the same network;
* even-n elliptic is improper (``|H(∞)| = 10^(−Rs/20)``) and DC-incompatible
  (``|H(0)| = 10^(−Rp/20) ∉ {0,1}``); even-n Chebyshev-II has
  ``S21(∞) = gain ∉ {0,1}`` — the refusal messages quote these;
* :func:`elliptic_lc_chain_family` reports the corrected census
  (``unknowns == equations`` for odd n) and raises for even n.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from scipy.optimize import least_squares

from .core.prototype import _chebyshev2_lp, _elliptic_lp
from .lc import LCElement, LCLadder, ladder_s_params

__all__ = [
    "StopbandLCError", "StopbandTarget",
    "elliptic_transmission_zeros", "stopband_target",
    "lc_pi3_closed", "lc_t3_closed", "lc_odd_n_numeric",
    "stopband_lc_ladder", "verify_stopband_lc",
    "elliptic_lc_chain_family", "elliptic_lc_refusal",
]


class StopbandLCError(ValueError):
    """A stopband-zero LC ladder cannot be synthesized for this request.

    Raised for even orders (structural impossibility — see the module
    theorem), for order 1 (degenerate), for order ≥ 7 (the deterministic
    solver does not converge within its start budget — an open question,
    not a proof), when the order-5 solver's budget is exhausted for a
    particular spec, and for band responses asked of *this* lowpass/
    highpass API (band forms ship in :mod:`filterlab.lc_band` —
    :func:`filterlab.lc_band.stopband_band_ladder` — for odd n ≤ 5).
    """


class StopbandTarget(NamedTuple):
    """Normalized (wc = 1 rad/s, R₀ = 1 Ω) stopband-zero target data.

    ``den``  monic ``D_T`` coefficients, highest power first;
    ``n_r``  ``N_R = Π(s² + w_i²)`` coefficients, highest first;
    ``gain`` the prototype's high-frequency normalization constant;
    ``wz``   distinct transmission-zero frequencies (rad/s, ascending).
    """

    den: np.ndarray
    n_r: np.ndarray
    gain: float
    wz: np.ndarray


# ---------------------------------------------------------------------------
# transmission zeros & target data
# ---------------------------------------------------------------------------

def elliptic_transmission_zeros(n: int, rp_db: float,
                                rs_db: float) -> np.ndarray:
    """Distinct real transmission-zero frequencies of the normalized elliptic
    lowpass prototype (rad/s, cutoff = 1 rad/s), ascending.

    These are the ``|H| = 0`` points that force resonant arms in the ladder
    (see the module theorem).  Order 1 has no finite zeros -> empty array.
    Conjugate ``+-j w_i`` pairs collapse to one entry each.
    """
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    z, _p, _k = _elliptic_lp(n, rp_db, rs_db)
    z = np.asarray(z, dtype=complex)
    if z.size == 0:
        return np.array([], dtype=float)
    w = np.abs(z.imag)
    w = w[np.isfinite(w)]
    if w.size == 0:                      # all-zero (degenerate) -> nothing
        return np.array([], dtype=float)
    w.sort()
    out: list[float] = []
    for wk in w:                         # merge +-pairs / numerical duplicates
        if not out or abs(wk - out[-1]) > 1e-9 * max(1.0, abs(wk)):
            out.append(float(wk))
    return np.array(out, dtype=float)


def stopband_target(n: int, approx: str, rp_db: float = 0.5,
                    rs_db: float = 40.0) -> StopbandTarget:
    """Normalized target data for an order-``n`` elliptic / Chebyshev-II
    lowpass prototype (cutoff = 1 rad/s).

    ``approx``: anything containing "cheb" selects Chebyshev-II (parameter
    ``rs_db``); otherwise elliptic (parameters ``rp_db``, ``rs_db``).
    Raises ``ValueError`` for even ``n`` — the structural impossibility of
    the module theorem (the target exists mathematically, but no LC chain
    realizes it).
    """
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    fam = approx.lower().replace(" ", "").replace("-", "").replace("_", "")
    cheb2 = "cheb" in fam
    if n % 2 == 0:
        raise ValueError(_even_n_reason(n, approx, rp_db, rs_db, cheb2))
    if cheb2:
        z, p, gain = _chebyshev2_lp(n, rs_db)
    else:
        z, p, gain = _elliptic_lp(n, rp_db, rs_db)
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    w = np.abs(z.imag)
    wz = np.unique(np.round(w[w > 0], 12))
    den = np.poly(p)                                   # monic, high-first
    n_r = np.real(np.poly(np.concatenate([1j * wz, -1j * wz]))) if wz.size \
        else np.array([1.0])
    return StopbandTarget(np.asarray(den, float), np.asarray(n_r, float),
                          float(gain), np.asarray(wz, float))


def _even_n_reason(n: int, approx: str, rp_db: float, rs_db: float,
                   cheb2: bool) -> str:
    """The structural even-n impossibility, with the exact numbers."""
    n = int(n)
    if cheb2:
        gain = 10.0 ** (-rs_db / 20.0)
        return (
            f"even-n {approx} order-{n} has no LC-chain realization: its "
            f"high-frequency value S21(inf) = gain = 10^(-{rs_db:g}/20) = "
            f"{gain:.6g} is not in {{0, 1}}, but any equal-termination LC "
            "chain that is DC-transparent (S21(0) = 1, forced by the "
            "target) has all-resonator HF behavior forcing S21(inf) in "
            "{0, 1} — see the module theorem."
        )
    h0 = 10.0 ** (-rp_db / 20.0)
    return (
        f"even-n {approx} order-{n} has no equal-termination LC-chain "
        f"realization: its DC value S21(0) = H(0) = 10^(-{rp_db:g}/20) = "
        f"{h0:.6f} is not in {{0, 1}}, but every equal-termination LC chain "
        "has S21(0) in {0, 1} exactly (DC: inductors short, capacitors "
        "open) — see the module theorem."
    )


# ---------------------------------------------------------------------------
# closed-form synthesis (order 3)
# ---------------------------------------------------------------------------

def _quad_pair(sum_: float, prod: float, rel_tol: float = 1e-9) -> list[float]:
    """Real roots of ``t² − sum_·t + prod = 0``, as an ascending list.

    Three regimes, decided by the discriminant ``disc = sum_² − 4·prod``:

    * ``disc < −rel_tol·sum_²`` — genuinely complex: return ``[]``.
    * ``−rel_tol·sum_² ≤ disc ≤ 0`` — an *exact* double root at ``sum_/2``
      whose float evaluation landed a hair below zero (the Chebyshev-II n=3
      case: the exact discriminant vanishes, its float value is ~−1e-13;
      ``sum_/2 = d₁/d₀`` is the exact solution).  Every candidate is
      engine-gated before shipping, so a misread here cannot pass silently.
    * ``disc > 0`` — two distinct real roots via the numerically stable
      formula (``q = (sum_ + √disc)/2``, other root ``prod/q``), however
      small ``disc`` is: the elliptic n=3 C₁C₃ quadratics have
      ``disc ≈ +1e-14`` with genuinely distinct roots ~5e-8 apart, and the
      stable formula reproduces them exactly.
    """
    disc = sum_ * sum_ - 4.0 * prod
    scale = max(1.0, sum_ * sum_)
    if disc < -rel_tol * scale:
        return []
    if disc <= 0.0:
        t = sum_ / 2.0
        return [t] if t > 0 else []
    sq = math.sqrt(disc)
    q = 0.5 * (sum_ + sq)                    # stable: larger-magnitude root
    r = sorted((q, prod / q if q != 0.0 else 0.0))
    return [x for x in r if x > 0.0] or r


def lc_pi3_closed(den: np.ndarray, gain: float,
                  wz: np.ndarray) -> list[dict]:
    """All valid closed-form solutions of the 3-arm π ``[C₁][tank][C₃]``.

    ``den``: monic ``D_T`` (cubic, highest power first); ``gain``: prototype
    normalization; ``wz``: the single transmission-zero frequency (odd n=3
    has exactly one zero pair).  Each solution dict carries ``C1``, ``L``,
    ``C``, ``C3`` (normalized, R₀ = wc = 1) plus diagnostics ``disc``
    (C₁C₃-quadratic discriminant) and ``tune_err`` (|L·C·wz² − 1|).
    Invalid / complex candidates are filtered out; survivors satisfy the
    coefficient identity by construction and are engine-gated by
    :func:`stopband_lc_ladder`.
    """
    d = np.poly(np.roots(np.asarray(den, float)))
    if len(d) != 4:
        raise ValueError("π closed form needs a cubic D_T (order 3)")
    d3, d2, d1, d0 = (float(x) for x in d)
    wz = np.asarray(wz, float)
    if wz.size != 1:
        raise ValueError("π closed form needs exactly one zero pair (order 3)")
    wz2 = float(wz[0]) ** 2
    g0 = gain / d0                            # = 1/wz² (DC condition)
    out: list[dict] = []
    for S in _quad_pair(2.0 * d1 / d0, 2.0 * (d2 - gain) / d0):
        if d2 - gain <= 0.0:
            continue
        C = S * gain / (2.0 * (d2 - gain))
        L = 2.0 * d1 / d0 - S
        if L <= 0.0 or C <= 0.0:
            continue
        if abs(L * C - g0) > 1e-9 * g0:       # tuning invariant
            continue
        P = C * (2.0 * d3 / gain - S)
        roots = _quad_pair(S, P)
        if not roots:
            continue                          # C₁C₃ quadratic: no real roots
        C1, C3 = (roots[0], roots[-1]) if len(roots) == 2 else (roots[0],) * 2
        if min(C1, C3) <= 0.0:
            continue
        out.append(dict(C1=float(C1), L=float(L), C=float(C), C3=float(C3),
                        disc=float(S * S - 4.0 * P),
                        tune_err=float(abs(L * C * wz2 - 1.0))))
    return out


def lc_t3_closed(den: np.ndarray, gain: float,
                 wz: np.ndarray) -> list[dict]:
    """All valid closed-form solutions of the 3-arm T ``[L₁][slc][L₃]``.

    Impedance dual of :func:`lc_pi3_closed` (same quadratic for ``C2``;
    then ``L2 = (gain/d₀)/C2``, ``S_L = 2d₁/d₀ − C2``,
    ``L₁L₃ = (2/d₀ − (gain/d₀)·S_L)/C2``).  Solution dicts carry ``L1``,
    ``L2``, ``C2``, ``L3`` plus diagnostics.
    """
    d = np.poly(np.roots(np.asarray(den, float)))
    if len(d) != 4:
        raise ValueError("T closed form needs a cubic D_T (order 3)")
    _d3, d2, d1, d0 = (float(x) for x in d)
    wz = np.asarray(wz, float)
    if wz.size != 1:
        raise ValueError("T closed form needs exactly one zero pair (order 3)")
    wz2 = float(wz[0]) ** 2
    g0 = gain / d0
    out: list[dict] = []
    for C2 in _quad_pair(2.0 * d1 / d0, 2.0 * (d2 - gain) / d0):
        L2 = g0 / C2
        if L2 <= 0.0:
            continue
        S_L = 2.0 * d1 / d0 - C2
        L1L3 = (2.0 / d0 - g0 * S_L) / C2
        roots = _quad_pair(S_L, L1L3)
        if not roots:
            continue                          # L₁L₃ quadratic: no real roots
        L1, L3 = (roots[0], roots[-1]) if len(roots) == 2 else (roots[0],) * 2
        if min(L1, L3) <= 0.0 or S_L <= 0.0:
            continue
        out.append(dict(L1=float(L1), L2=float(L2), C2=float(C2),
                        L3=float(L3), disc=float(S_L * S_L - 4.0 * L1L3),
                        tune_err=float(abs(L2 * C2 * wz2 - 1.0))))
    return out


# ---------------------------------------------------------------------------
# numeric synthesis (odd n >= 5): deterministic multi-start + engine gate
# ---------------------------------------------------------------------------
# The order-5 (and general odd-n) square system has no compact closed form,
# but it is *exactly determined*: k tuned resonators (tuning automatic,
# L_t·C_t = 1/w_i²) + k+1 pure arms = n free values against the n
# coefficient equations of  P·gain·N_R ≡ 2·D_T·Q.  The solver below is
# deterministic (fixed seed), pre-filters candidates on the coefficient
# identity, and — the part that matters — lets the ABCD **engine** be the
# final arbiter: a candidate whose identity residual is small but whose
# ladder does not reproduce the target (exploration runs found
# Chebyshev-II n=5 candidates with identity ~5e-8 yet engine ~1e-5) is
# rejected, never shipped.  This is the discipline the correction history
# demands: optimizer behavior is evidence, only the engine is proof.

def _pmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Polynomial product, highest power first."""
    return np.polynomial.polynomial.polymul(a[::-1], b[::-1])[::-1]


def _padd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Polynomial sum, highest power first."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    m = max(len(a), len(b))
    A = np.zeros(m); A[m - len(a):] = a
    B = np.zeros(m); B[m - len(b):] = b
    return A + B


def _pdiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Polynomial quotient (truncating), highest power first."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    da, db = len(a) - 1, len(b) - 1
    if da < db:
        return np.array([0.0])
    q = np.zeros(da - db + 1)
    r = a.copy()
    for i in range(da - db + 1):
        c = r[i] / b[0]
        q[i] = c
        r[i:i + len(b)] -= c * b
    return q


def _rat_add(x: tuple, y: tuple) -> tuple:
    """Sum of two (num, den) rational pairs (unreduced)."""
    (xn, xd), (yn, yd) = x, y
    return (_padd(_pmul(xn, yd), _pmul(yn, xd)), _pmul(xd, yd))


def _arm_im(kind: str, vals: tuple) -> tuple[np.ndarray, np.ndarray]:
    """(num, den) of the arm's Z (series kinds) or Y (shunt kinds),
    highest power first — the exact immittances the ABCD engine uses."""
    if kind == "L_se":                                # series L: sL
        return np.array([vals[0], 0.0]), np.array([1.0])
    if kind == "C_sh":                                # shunt C: sC
        return np.array([vals[0], 0.0]), np.array([1.0])
    if kind == "tank_se":                             # L||C series: sL/(1+s²LC)
        L, C = vals
        return np.array([L, 0.0]), np.array([L * C, 0.0, 1.0])
    if kind == "slc_sh":                              # series-LC shunt: sC/(1+s²LC)
        L, C = vals
        return np.array([C, 0.0]), np.array([L * C, 0.0, 1.0])
    raise ValueError(f"unknown arm kind {kind!r}")


def _ladder_xi(kinds: tuple[str, ...],
               vals_per_arm: list[tuple]) -> tuple[np.ndarray, np.ndarray]:
    """Xi = A + B + C + D of the source→load cascade as an unreduced
    (P, Q) rational pair — the same cascade algebra the ABCD engine
    performs, in exact polynomial coefficients."""
    A = (np.array([1.0]), np.array([1.0]))
    B = (np.array([0.0]), np.array([1.0]))
    C = (np.array([0.0]), np.array([1.0]))
    D = (np.array([1.0]), np.array([1.0]))
    for kind, vals in zip(kinds, vals_per_arm):
        inum, iden = _arm_im(kind, vals)
        if kind.endswith("_se"):
            Az = (_pmul(A[0], inum), _pmul(A[1], iden))
            B = _rat_add(Az, B)
            Cz = (_pmul(C[0], inum), _pmul(C[1], iden))
            D = _rat_add(Cz, D)
        else:
            By = (_pmul(B[0], inum), _pmul(B[1], iden))
            A = _rat_add(A, By)
            Dy = (_pmul(D[0], inum), _pmul(D[1], iden))
            C = _rat_add(C, Dy)
    Q = np.array([1.0])
    for (_n, q) in (A, B, C, D):
        Q = _pmul(Q, q)
    P = np.array([0.0])
    for (num, q) in (A, B, C, D):
        P = _padd(P, _pmul(num, _pdiv(Q, q)))
    return P, Q


def _odd_n_kinds(n: int, topology: str) -> tuple[str, ...]:
    """The forced arm sequence for odd n ≥ 5: k tuned resonators
    alternating with k+1 pure arms (π: C / tank;  T dual: L / slc)."""
    k = (n - 1) // 2
    pure, reson = (("C_sh", "tank_se") if topology == "pi"
                   else ("L_se", "slc_sh"))
    kinds: list[str] = []
    for _ in range(k):
        kinds += [pure, reson]
    kinds.append(pure)
    return tuple(kinds)


def _odd_n_tuning(n: int, descending: bool) -> dict[int, int]:
    """Resonator arm index → transmission-zero index.  Ascending maps the
    j-th resonator to the j-th zero (the canonical Cauer ordering);
    descending is its mirror (the port-exchange solution).  Both are
    tried: which assignment's basin is reachable depends on the start
    distribution (exploration with other seeds/bounds found the
    Chebyshev-II n=5 π converging only under the mirror), and the engine
    gate validates whichever candidate is found."""
    k = (n - 1) // 2
    arms = list(range(1, 2 * k + 1, 2))
    if descending:
        return {a: k - 1 - j for j, a in enumerate(arms)}
    return {a: j for j, a in enumerate(arms)}


def _n_free(kinds: tuple[str, ...], tune: dict[int, int]) -> int:
    return sum(1 if k in ("L_se", "C_sh") else (1 if a in tune else 2)
               for a, k in enumerate(kinds))


def _unpack(x: np.ndarray, kinds: tuple[str, ...], tune: dict[int, int],
            wz: np.ndarray) -> list[tuple]:
    """Free parameters → per-arm values (tuned resonators carry one L;
    their C follows from L·C = 1/w_i² exactly)."""
    vals: list[tuple] = []
    i = 0
    for a, kind in enumerate(kinds):
        if kind in ("L_se", "C_sh"):
            vals.append((float(x[i]),))
            i += 1
        else:
            L = float(x[i]); i += 1
            if a in tune:
                C = 1.0 / (float(wz[tune[a]]) ** 2 * L)
            else:
                C = float(x[i]); i += 1
            vals.append((L, C))
    return vals


def _identity_resid(kinds, tune, den, n_r, gain, wz):
    """Residual of the coefficient identity  P·gain·N_R ≡ 2·D_T·Q
    (padded to equal length, normalized by max(1, max|right|))."""
    den = np.asarray(den, float)
    n_r = np.asarray(n_r, float)

    def resid(x):
        vals = _unpack(x, kinds, tune, wz)
        with np.errstate(all="ignore"):
            P, Q = _ladder_xi(kinds, vals)
            a = np.polymul(np.asarray(P, float) * gain, n_r)
            b = 2.0 * np.polymul(den, np.asarray(Q, float))
        m = max(len(a), len(b))
        a = np.pad(a, (m - len(a), 0))
        b = np.pad(b, (m - len(b), 0))
        scale = max(1.0, float(np.max(np.abs(b))))
        return (a - b) / scale
    return resid


def _structured_start(kinds, tune, wz) -> np.ndarray:
    """Physics-based start: pure arms = 1, tuned resonators' L = 1/w_i
    (so their tuned C lands near 1/w_i²)."""
    x = []
    for a, kind in enumerate(kinds):
        if kind in ("L_se", "C_sh"):
            x.append(1.0)
        else:
            x.append(1.0 / float(wz[tune[a]]) if a in tune else 1.0)
    return np.array(x)


def _sol_dict(vals, kinds, tune, wz) -> dict:
    """Per-arm values → named solution dict: pure arms ``p0…pk``,
    resonators ``(L0, C0)…``; plus the tuning each resonator carries."""
    sol: dict[str, float] = {}
    pj = rj = 0
    for kind, v in zip(kinds, vals):
        if kind in ("L_se", "C_sh"):
            sol[f"p{pj}"] = float(v[0])
            pj += 1
        else:
            sol[f"L{rj}"] = float(v[0])
            sol[f"C{rj}"] = float(v[1])
            rj += 1
    sol["tuning"] = tuple(float(wz[tune[a]]) for a in sorted(tune))
    return sol


def _normalized_ladder(kinds, vals, n: int) -> LCLadder:
    """Normalized (R₀ = wc = 1) LP ladder from per-arm values."""
    els: list[LCElement] = []
    for kind, v in zip(kinds, vals):
        if kind == "C_sh":
            els.append(LCElement("C_shunt", v[0]))
        elif kind == "L_se":
            els.append(LCElement("L_series", v[0]))
        elif kind == "tank_se":
            els.append(LCElement("LpCp_series", v[0], 0.0, v[1]))
        elif kind == "slc_sh":
            els.append(LCElement("LsCs_shunt", v[0], 0.0, v[1]))
        else:
            raise ValueError(f"unknown arm kind {kind!r}")
    return LCLadder(els, 1.0, 1.0, 1.0, n, "lowpass")


def _odd_n_arms(n: int, topology: str) -> list[tuple[str, object]]:
    """Arm spec (denormalization kind, solution key) for odd n ≥ 5:
    π = [C][tank][C][tank][C];  T = [L][slc][L][slc][L]."""
    k = (n - 1) // 2
    pure, comp = ("C", "tank") if topology == "pi" else ("L", "slc")
    arms: list[tuple[str, object]] = []
    for j in range(k + 1):
        arms.append((pure, f"p{j}"))
        if j < k:
            arms.append((comp, (f"L{j}", f"C{j}")))
    return arms


def _vals_from_sol(sol: dict, kinds: tuple[str, ...]) -> list[tuple]:
    """Inverse of :func:`_sol_dict`: named keys → per-arm values."""
    vals: list[tuple] = []
    pj = rj = 0
    for kind in kinds:
        if kind in ("L_se", "C_sh"):
            vals.append((sol[f"p{pj}"],))
            pj += 1
        else:
            vals.append((sol[f"L{rj}"], sol[f"C{rj}"]))
            rj += 1
    return vals


def _dual_solution(sol: dict, n: int) -> dict:
    """Impedance dual of a π solution, in normalized units (R₀ = wc = 1):
    shunt C ↔ series L at *equal value*; tank (L, C) ↔ series-LC (C, L).

    Exact at n=3 (the two closed forms share the same quadratic — the T
    values are the π values under this swap), confirmed numerically at n=5
    (independent π and T solves agree to ~1e-6).  The engine gate remains
    the arbiter: a dual that does not reproduce the target is discarded."""
    k = (n - 1) // 2
    out: dict[str, float] = {f"p{j}": sol[f"p{j}"] for j in range(k + 1)}
    for j in range(k):
        out[f"L{j}"] = sol[f"C{j}"]
        out[f"C{j}"] = sol[f"L{j}"]
    out["tuning"] = sol["tuning"]
    return out


def _solve_family(n: int, den: np.ndarray, n_r: np.ndarray, gain: float,
                  wz: np.ndarray, topology: str, seed: int, max_starts: int,
                  ident_tol: float, bounded: bool) -> list[dict]:
    """Deterministic multi-start solve of one arm family (π or T).

    For each resonator-tuning assignment (ascending zeros, then the mirror)
    run ``least_squares`` from a physics-structured start plus
    ``max_starts`` log-uniform draws on the coefficient identity
    ``P·gain·N_R ≡ 2·D_T·Q``; candidates with identity residual below
    ``ident_tol`` get a tighter-tolerance polish (the family's
    near-degenerate quadratics stall TRF at ~1e-7 without it), are rebuilt
    as normalized ladders and **engine-gated** — the first candidate the
    engine accepts ships.  (A quality scan — keep looking for engine < 1e-8
    after a marginal pass — was measured and dropped: it costs minutes on
    the ill-conditioned Chebyshev-II targets and buys 1e-7 → 1e-9, both
    far below any physical component tolerance.  The engine gate at 1e-6
    is the correctness boundary; first-pass keeps synthesis fast and the
    suite deterministic.)  Returns zero or one solution dict.
    """
    kinds = _odd_n_kinds(n, topology)
    rng = np.random.default_rng(seed)
    tgt = StopbandTarget(den, n_r, float(gain), wz)
    f_grid = np.logspace(-2.0, 3.0, 20001) / (2.0 * math.pi)
    box = dict(bounds=(1e-12, np.inf)) if bounded else {}
    for descending in (False, True):
        tune = _odd_n_tuning(n, descending)
        nf = _n_free(kinds, tune)
        resid = _identity_resid(kinds, tune, den, n_r, gain, wz)
        starts = [_structured_start(kinds, tune, wz)]
        starts.extend(10.0 ** rng.uniform(-2.0, 2.0, nf)
                      for _ in range(max_starts))
        for si, x0 in enumerate(starts):
            try:
                r = least_squares(resid, x0, xtol=1e-15, ftol=1e-15,
                                  gtol=1e-15, max_nfev=4000 * nf, **box)
            except Exception:
                continue
            ident = float(np.max(np.abs(r.fun)))
            x = r.x
            if ident < ident_tol:
                # polish: near-degenerate quadratics (discriminants ~1e-14)
                # stall TRF at ~1e-7..1e-9 without a tighter second pass —
                # the extraction runs showed the polish recovers the exact
                # solution (identity ~1e-11..1e-13)
                try:
                    r2 = least_squares(resid, x, xtol=3e-16, ftol=3e-16,
                                       gtol=3e-16, max_nfev=8000 * nf,
                                       **box)
                    ident2 = float(np.max(np.abs(r2.fun)))
                    if ident2 < ident:
                        ident, x = ident2, r2.x
                except Exception:
                    pass
            if not ident < ident_tol:
                continue
            vals = _unpack(x, kinds, tune, wz)
            if min(min(v) for v in vals) <= 0.0:
                continue
            try:
                lad = _normalized_ladder(kinds, vals, n)
                err, s21dc = verify_stopband_lc(lad, f_grid, tgt, 1.0,
                                                "lowpass")
            except ValueError:
                continue
            if err < 1e-6 and abs(s21dc - 1.0) <= 1e-9:
                sol = _sol_dict(vals, kinds, tune, wz)
                sol.update(identity=ident, engine=err,
                           assignment=("descending" if descending
                                       else "ascending"),
                           start=si, topology=topology)
                return [sol]
    return []


def lc_odd_n_numeric(n: int, den: np.ndarray, n_r: np.ndarray, gain: float,
                     wz: np.ndarray, topology: str = "pi", seed: int = 3,
                     max_starts: int = 40,
                     ident_tol: float = 1e-7) -> list[dict]:
    """Deterministic numeric synthesis of the odd-n ≥ 5 tuned-resonator
    π / T ladder.

    ``den``/``n_r``/``gain``/``wz``: the normalized target from
    :func:`stopband_target` (monic ``D_T``, ``N_R = Π(s² + w_i²)``,
    high-frequency gain, ascending distinct zeros — ``wz.size`` must be
    ``k = (n−1)/2``).  ``topology``: ``"pi"`` (default) or its dual
    ``"t"``.  ``seed`` / ``max_starts``: the deterministic start budget
    (fixed seed → same input always yields the same ladder; defaults
    verified across the shipped spec set).

    Strategy (evidence-based, deterministic): the **π** family is solved
    first, unbounded (:func:`_solve_family`) — it converges within a few
    starts for every verified spec.  For ``topology="t"`` the T ladder is
    then the **impedance dual** of the π solution (exact at n=3, verified
    numerically at n=5), engine-gated; if the dual fails the gate, an
    independent bounded T solve is tried as fallback.  Every candidate —
    dual or direct — must pass :func:`verify_stopband_lc` (< 1e-6 relative
    + ``S21(0) = 1``) before it is returned: the engine, not the optimizer,
    is the arbiter.  Returns zero or one solution dict (keys ``p0…pk``,
    ``L0,C0…`` plus ``identity`` / ``engine`` / ``assignment`` / ``start``
    / ``tuning`` / ``via_dual``); empty means the budgets were exhausted —
    a solver limit, *not* a proof of non-existence (the correction-history
    lesson).

    Verified (engine, normalized): elliptic n=5 (0.5/40) and (0.1/60),
    Chebyshev-II n=5 (Rs=40), both π and T — errors ~1e-7…1e-11,
    ``S21(0) = 1.000000000000``.  Order ≥ 7 does not converge within the
    budget (best ~1e-5) and is deliberately *not* offered here.
    """
    n = int(n)
    if n < 5 or n % 2 == 0:
        raise ValueError("lc_odd_n_numeric is for odd orders >= 5 (order 3 "
                         "has exact closed forms; even orders are "
                         "structurally impossible)")
    if topology not in ("pi", "t"):
        raise ValueError("topology must be 'pi' or 't'")
    den = np.asarray(den, float)
    n_r = np.asarray(n_r, float)
    wz = np.asarray(wz, float)
    k = (n - 1) // 2
    if wz.size != k:
        raise ValueError(f"order {n} needs {k} distinct zero pairs, "
                         f"got {wz.size}")
    if len(den) != n + 1:
        raise ValueError("den must be the monic degree-n D_T")

    pi_sols = _solve_family(n, den, n_r, gain, wz, "pi", seed, max_starts,
                            ident_tol, bounded=False)
    if topology == "pi":
        return pi_sols
    if pi_sols:
        # T = impedance dual of π (normalized units): shunt C ↔ series L at
        # equal value, tank (L,C) ↔ slc (C,L).  Engine-gated below.
        sol = _dual_solution(pi_sols[0], n)
        kinds_t = _odd_n_kinds(n, "t")
        vals = _vals_from_sol(sol, kinds_t)
        tgt = StopbandTarget(den, n_r, float(gain), wz)
        f_grid = np.logspace(-2.0, 3.0, 20001) / (2.0 * math.pi)
        try:
            lad = _normalized_ladder(kinds_t, vals, n)
            err, s21dc = verify_stopband_lc(lad, f_grid, tgt, 1.0, "lowpass")
        except ValueError:
            err, s21dc = math.inf, 0.0
        if err < 1e-6 and abs(s21dc - 1.0) <= 1e-9:
            sol = dict(sol)
            sol.update(identity=pi_sols[0]["identity"], engine=err,
                       assignment=pi_sols[0]["assignment"] + " (dual)",
                       start=pi_sols[0]["start"], topology="t",
                       via_dual=True)
            return [sol]
    # fallback: independent bounded T solve (the evidence-backed variant —
    # unbounded T exhausts its budget on the Chebyshev-II targets)
    return _solve_family(n, den, n_r, gain, wz, "t", seed, max_starts,
                         ident_tol, bounded=True)


# ---------------------------------------------------------------------------
# denormalization, ladder build, engine gate
# ---------------------------------------------------------------------------

def _denormalize_lp(value: float, r0: float, wc: float,
                    kind: str) -> tuple[str, float, float]:
    """One normalized π/T element → (LCElement kind, value, value2) at
    (r0, wc).  LP scaling: series L → L·R₀/wc; shunt C → C/(R₀·wc); tank /
    slc composites scale both values the same way."""
    if kind == "L":                          # series inductor
        return "L_series", value * r0 / wc, 0.0
    if kind == "C":                          # shunt capacitor
        return "C_shunt", value / (r0 * wc), 0.0
    if kind == "tank":                       # series parallel-LC (L, C)
        return "LpCp_series", value[0] * r0 / wc, value[1] / (r0 * wc)
    if kind == "slc":                        # shunt series-LC (L, C)
        return "LsCs_shunt", value[0] * r0 / wc, value[1] / (r0 * wc)
    raise ValueError(f"unknown LP arm kind {kind!r}")


def _denormalize_hp(value, r0: float, wc: float,
                    kind: str) -> tuple[str, float, float]:
    """HP dual of :func:`_denormalize_lp` (frequency inversion s → wc/s +
    impedance scaling): series L → series C = 1/(L·R₀·wc); shunt C → shunt
    L = R₀/(C·wc); composites swap L↔C with the same reciprocals."""
    if kind == "L":
        return "C_series", 1.0 / (value * r0 * wc), 0.0
    if kind == "C":
        return "L_shunt", r0 / (value * wc), 0.0
    if kind == "tank":
        L, C = value
        return "LpCp_series", r0 / (C * wc), 1.0 / (L * r0 * wc)
    if kind == "slc":
        L, C = value
        return "LsCs_shunt", r0 / (C * wc), 1.0 / (L * r0 * wc)
    raise ValueError(f"unknown HP arm kind {kind!r}")


_PI3_ARMS = (("C", "C1"), ("tank", ("L", "C")), ("C", "C3"))
_T3_ARMS = (("L", "L1"), ("slc", ("L2", "C2")), ("L", "L3"))


def _arm_value(sol: dict, name) -> float | tuple[float, float]:
    """Element value(s) for one arm: a plain key, or an (L, C) pair."""
    return sol[name] if isinstance(name, str) else tuple(sol[x] for x in name)


def _refusal_text(n: int, response: str, approx: str, rp_db: float,
                  rs_db: float) -> str:
    """The honest reason a stopband-zero LC ladder cannot be synthesized
    (no leading whitespace; callers add their own prefix).  Single source
    for both :func:`stopband_lc_ladder`'s exception and
    :func:`elliptic_lc_refusal` — the two can never diverge."""
    n = int(n)
    fam = approx.lower().replace(" ", "").replace("-", "").replace("_", "")
    cheb2 = "cheb" in fam
    if n == 1:
        return (
            f"{approx} order-1 is a degenerate single-pole case (no "
            "transmission zeros) — it collapses to one reactive element.  "
            "Use a Butterworth order-1 LC ladder, or design "
            f"{approx} digitally (ZPK/IIR), which is fully supported.")
    if n % 2 == 0:
        return (_even_n_reason(n, approx, rp_db, rs_db, cheb2) +
                f"  Use an odd order for the LC ladder, or design {approx} "
                "digitally (fully supported).")
    if response in ("bandpass", "bandstop"):
        return (
            f"{approx} order-{n} {response}: band forms are shipped for odd "
            "n ≤ 5 — filterlab.lc_band.stopband_band_ladder applies the "
            "LP→BP/BS transformation to the verified π/T ladder (each "
            "resonator arm becomes a Foster pair of band resonators ringing "
            "at the images w± of the transmission zeros; the pole order "
            "doubles).  This function (:func:`stopband_lc_ladder`) is the "
            "lowpass/highpass API — call stopband_band_ladder (or the CLI "
            "with --type bandpass/bandstop --lc) for band responses.")
    if n == 5:
        return (
            f"{approx} order-{n}: shipped — the 5-arm tuned-resonator π / T "
            "ladder is synthesized by the deterministic numeric solver "
            "(fixed seed, both resonator-tuning assignments, engine-gated; "
            "see :func:`lc_odd_n_numeric`).  (This is the shared refusal "
            "text; order-5 LP/HP requests only reach it if the solver's "
            "start budget is exhausted, which raises its own budget-limit "
            "message instead.)")
    return (
        f"{approx} order-{n}: the tuned-resonator π / T synthesis "
        "(Commercial Filter CAD' \"Classic LC Tank\") is shipped and "
        "engine-verified for order 3 (exact closed form) and order 5 "
        "(deterministic numeric solver).  Order ≥ 7 does not converge "
        "within the solver's deterministic start budget (best "
        "coefficient-identity residual ~1e-5 across 41 structured + "
        "log-uniform starts, both tuning assignments) — whether order ≥ 7 "
        "is realizable in this family is an open question, *not* a proven "
        "impossibility (the correction-history lesson applies); it stays "
        "roadmap.  Use order 3 / 5 --lc, Butterworth / Chebyshev-I for "
        f"other LC ladders, or design {approx} digitally (fully supported).")


def stopband_lc_ladder(n: int, approx: str, ftype: str, r0: float,
                       fc: float, rp_db: float = 0.5, rs_db: float = 40.0,
                       topology: str = "pi") -> LCLadder:
    """Synthesize the order-``n`` stopband-zero LC ladder, engine-verified.

    Supported: odd ``n`` — order 3 (exact closed forms) and order 5
    (deterministic numeric solver :func:`lc_odd_n_numeric`, fixed seed +
    engine gate; synthesis takes up to about a minute for the
    ill-conditioned Chebyshev-II targets), ``ftype`` lowpass/highpass,
    ``approx`` elliptic / Chebyshev-II, ``topology`` "pi" (default — the
    Commercial Filter CAD "Classic LC Tank" form) or "t" (its impedance dual).
    Band responses are *not* this API's: odd-n ≤ 5 band ladders ship
    through :func:`filterlab.lc_band.stopband_band_ladder` (the LP→BP/BS
    transform of exactly this ladder).  Everything else raises
    :class:`StopbandLCError` with the structural / budget reason (even n,
    order 1, order ≥ 7, band requests).

    The returned ladder passes this module's own engine gate
    (:func:`verify_stopband_lc`, dense grid, < 1e-6 relative) before it is
    returned — a synthesis that does not reproduce its target is an error,
    never a silent clip.
    """
    n = int(n)
    if n < 1:
        raise StopbandLCError("order must be >= 1")
    if (n % 2 == 0 or n == 1 or n > 5
            or ftype not in ("lowpass", "highpass")):
        raise StopbandLCError(_refusal_text(n, ftype, approx, rp_db, rs_db))
    if r0 <= 0 or fc <= 0:
        raise ValueError("r0 and fc must be positive")
    if topology not in ("pi", "t"):
        raise ValueError("topology must be 'pi' or 't'")

    tgt = stopband_target(n, approx, rp_db, rs_db)
    if n == 3:
        if topology == "pi":
            sols = lc_pi3_closed(tgt.den, tgt.gain, tgt.wz)
            if not sols:
                raise StopbandLCError(
                    f"{approx} order-{n}: no valid π closed-form solution "
                    "(the quadratic's roots are not all real positive) — this "
                    "should not happen for the verified families; refusing "
                    "rather than shipping an unverified ladder.")
            sol = sols[0]
            arms = [(k, _arm_value(sol, name)) for k, name in _PI3_ARMS]
        else:
            sols = lc_t3_closed(tgt.den, tgt.gain, tgt.wz)
            if not sols:
                raise StopbandLCError(
                    f"{approx} order-{n}: no valid T closed-form solution — "
                    "refusing rather than shipping an unverified ladder.")
            sol = sols[0]
            arms = [(k, _arm_value(sol, name)) for k, name in _T3_ARMS]
    else:                                   # n == 5 — deterministic solver
        sols = lc_odd_n_numeric(n, tgt.den, tgt.n_r, tgt.gain, tgt.wz,
                                topology=topology)
        if not sols:
            raise StopbandLCError(
                f"{approx} order-{n} {topology}: the deterministic numeric "
                "synthesis (fixed-seed multi-start on the coefficient "
                "identity, both resonator-tuning assignments, engine-gated) "
                "found no passing solution within its start budget — "
                "refusing rather than shipping an unverified ladder.  This "
                "is a solver-budget limit, not a proof of non-existence.")
        sol = sols[0]
        arms = [(kd, _arm_value(sol, name))
                for kd, name in _odd_n_arms(n, topology)]

    wc = 2.0 * math.pi * fc
    xf = _denormalize_lp if ftype == "lowpass" else _denormalize_hp
    els: list[LCElement] = []
    for kind, value in arms:
        k2, v, v2 = xf(value, r0, wc, kind)
        els.append(LCElement(k2, float(v), 0.0, float(v2)))
    lad = LCLadder(els, float(r0), float(r0), float(fc), n, ftype)

    # engine gate: the shipped ladder must reproduce its target
    f = np.logspace(np.log10(fc / 100.0), np.log10(fc * 100.0), 4001)
    err, s21dc = verify_stopband_lc(lad, f, tgt, wc, ftype)
    dc_want = 1.0 if ftype == "lowpass" else 0.0
    if err > 1e-6 or not (abs(s21dc - dc_want) <= 1e-9):
        raise StopbandLCError(
            f"{approx} order-{n} {topology}: internal engine gate failed "
            f"(max |S21|² relative error {err:.3e} > 1e-6, or S21(0) = "
            f"{s21dc:.6f} != {dc_want:g}) — refusing to ship an unverified "
            "ladder.")
    return lad


def verify_stopband_lc(ladder: LCLadder, freqs_hz: np.ndarray,
                       tgt: StopbandTarget, wc: float,
                       ftype: str = "lowpass") -> tuple[float, float]:
    """Re-analyze ``ladder`` with the ABCD engine and compare ``|S21|²``
    against the normalized prototype target.

    The target is the normalized lowpass ``|gain·N_R(jΩ)/D_T(jΩ)|²``; for a
    **highpass** ladder the comparison uses the frequency inversion
    ``Ω = wc/ω`` (the HP response at ω *is* the LP response at wc/ω), for a
    lowpass ladder ``Ω = ω/wc``.

    Returns ``(max_rel_err, s21_dc)``: the maximum relative error over grid
    points whose target exceeds 1e-6, excluding a small neighborhood of each
    transmission zero (where the target vanishes and float cancellation
    dominates), plus the DC ``S21`` (1 for lowpass, 0 for highpass — the
    engine's ``1/(sL) → inf`` at DC is structural and resolves to the exact
    limit ``h = 1/inf = 0``).
    """
    f = np.asarray(freqs_hz, float)
    omega = 2.0 * math.pi * f / wc
    if ftype == "highpass":
        omega = 1.0 / np.maximum(omega, 1e-300)     # Ω → wc/ω inversion
    s = 1j * omega
    num = np.polyval(tgt.n_r * tgt.gain, s)
    den = np.polyval(tgt.den, s)
    target = np.abs(num / den) ** 2
    got = np.abs(ladder_s_params(ladder, f)[1]) ** 2
    mask = np.ones(len(omega), bool)
    for w0 in tgt.wz:
        mask &= np.abs(omega - w0) > 1e-4 * w0
    rel = np.abs(got - target) / np.maximum(target, 1e-300)
    err = float(np.max(rel[mask & (target > 1e-6)])) if np.any(
        mask & (target > 1e-6)) else 0.0
    # DC limit at ω = wc·1e-13 (not exactly 0: a shunt inductor's Y = 1/(sL)
    # is a complex 1/(0j) = nan at exactly s = 0; the tiny-frequency limit is
    # finite, structural, and what the gate checks: S21(0) → 1 (LP) / 0 (HP).
    f_dc = wc / (2.0 * math.pi) * 1e-13
    with np.errstate(divide="ignore", invalid="ignore"):
        s21dc = float(np.real(ladder_s_params(ladder, np.array([f_dc]))[1][0]))
    return err, s21dc


# ---------------------------------------------------------------------------
# family census & refusal messages
# ---------------------------------------------------------------------------

def elliptic_lc_chain_family(n: int,
                             approx: str = "elliptic") -> tuple[int, int, int, int]:
    """The forced equal-termination resonant-arm family for an odd-n
    stopband-zero prototype, as ``(resonators, pure_arms, unknowns,
    equations)``.

    Forcing (module theorem): the coefficient identity
    ``P·gain·N_R ≡ 2·D_T·Q`` plus ``gcd(D_T, N_R) = 1`` forces every
    resonator to be tuned *exactly* to a transmission zero
    (``L_t·C_t = 1/w_i²``), and DC compatibility plus the state budget
    forces the arm census: ``k = (n−1)/2`` tuned resonators alternating
    with ``k + 1`` pure arms (``n`` arms, ``3k + 1`` components).  After
    the ``k`` tuning substitutions there are ``n`` free element values
    against ``n`` coefficient equations (``s¹…sⁿ`` of
    ``P_red = (2/d₀)·D_T``) — **square**, which is why order 3 has exact
    closed forms (:func:`lc_pi3_closed` / :func:`lc_t3_closed`) and order 5
    has a deterministic numeric solver (:func:`lc_odd_n_numeric`).

    Even ``n`` raises ``ValueError`` with the structural impossibility
    (elliptic: DC value ``10^(−Rp/20) ∉ {0,1}``; Chebyshev-II: HF value
    ``10^(−Rs/20) ∉ {0,1}``) — no family exists at all.
    """
    n = int(n)
    if n < 2:
        raise ValueError("the chain family is only defined for order >= 2 "
                         "(order 1 is a degenerate single element)")
    fam = approx.lower().replace(" ", "").replace("-", "").replace("_", "")
    cheb2 = "cheb" in fam
    if n % 2 == 0:
        raise ValueError(_even_n_reason(n, approx, 0.5, 40.0, cheb2))
    k = (n - 1) // 2
    pure = k + 1
    return k, pure, n, n


def elliptic_lc_refusal(n: int, response: str,
                        approx: str = "Elliptic", rp_db: float = 0.5,
                        rs_db: float = 40.0) -> str:
    """The honest refusal message for a stopband-zero LC ladder request that
    :func:`stopband_lc_ladder` cannot synthesize (even orders, order 1,
    order ≥ 7 — and band responses, which point at the shipped
    :func:`filterlab.lc_band.stopband_band_ladder`).

    *response* is the FilterType value (``"lowpass"`` / ``"highpass"`` /
    ``"bandpass"`` / ``"bandstop"``); the reason text adapts to it.  Odd-n
    lowpass/highpass orders 3 and 5 are *not* refused — order 3 by exact
    closed form, order 5 by the deterministic numeric solver (see
    :func:`stopband_lc_ladder`); odd-n band orders 3 and 5 ship through
    :mod:`filterlab.lc_band` (the refusal text for a band request names
    that entry point).  The text is shared with the exception
    (:func:`_refusal_text`), so message and behavior cannot diverge.
    """
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    return "  LC ladder: " + _refusal_text(n, response, approx, rp_db, rs_db)
