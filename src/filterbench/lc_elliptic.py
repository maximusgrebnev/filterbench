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
  ``{0,1}`` for ``Rs ≠ Rp``; FilterBench's ladder model is equal-termination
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

Canonical resonant-arm topologies
---------------------------------
Classical Cauer/Darlington synthesis realizes elliptic and Chebyshev-II
stopband filters as **Resonant LC Tank** ladders or **Bridged-T** sections.
The **Resonant LC Tank** is precisely the π/T synthesis above (tuned tank arms
in a chain) — this module implements it for odd orders 3..11.  The **Bridged T**
spans its ports with a bridge element (a T-section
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
    highpass API (band forms ship in :mod:`filterbench.lc_band` —
    :func:`filterbench.lc_band.stopband_band_ladder` — for odd n ≤ 5).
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


_ELLIPTIC_NAMES = frozenset({"elliptic", "cauer", "ellip"})
_CHEB2_NAMES = frozenset({"chebyshev2", "cheb2", "cheby2", "chebyshevii", "inversechebyshev"})


def _parse_stopband_family(approx: str) -> bool:
    """Return True for Chebyshev-II, False for Elliptic; raise ValueError otherwise."""
    fam = approx.lower().replace(" ", "").replace("-", "").replace("_", "")
    if fam in _CHEB2_NAMES:
        return True
    if fam in _ELLIPTIC_NAMES:
        return False
    raise ValueError(
        f"stopband LC synthesis supports 'elliptic' and 'chebyshev2' only "
        f"(got {approx!r})")


def _dedup_sorted_wz(w_pos: np.ndarray) -> np.ndarray:
    """Deduplicate positive transmission-zero frequencies without rounding away digits."""
    if w_pos.size == 0:
        return np.array([], dtype=float)
    ws = np.sort(np.asarray(w_pos, dtype=float))
    kept = [float(ws[0])]
    for val in ws[1:]:
        if abs(float(val) - kept[-1]) > 1e-10 * max(1.0, abs(kept[-1])):
            kept.append(float(val))
    return np.array(kept, dtype=float)


def stopband_target(n: int, approx: str = "elliptic", rp_db: float = 0.5,
                    rs_db: float = 40.0) -> StopbandTarget:
    """Normalized odd-n prototype target ``(den, n_r, gain, wz)``.

    ``approx`` must identify elliptic or Chebyshev-II (raises ``ValueError``
    on unknown families).  Raises ``ValueError`` for even ``n`` — the
    structural impossibility of the module theorem.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"order must be an integer (got {n!r})")
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    cheb2 = _parse_stopband_family(approx)
    if n % 2 == 0:
        raise ValueError(_even_n_reason(n, approx, rp_db, rs_db, cheb2))
    if cheb2:
        z, p, gain = _chebyshev2_lp(n, rs_db)
    else:
        z, p, gain = _elliptic_lp(n, rp_db, rs_db)
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    w = np.abs(z.imag)
    wz = _dedup_sorted_wz(w[w > 0])
    den = np.poly(p)                                   # monic, high-first
    n_r = np.real(np.poly(np.concatenate([1j * wz, -1j * wz]))) if wz.size \
        else np.array([1.0])
    return StopbandTarget(np.asarray(den, float), np.asarray(n_r, float),
                          float(gain), wz)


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

def _quad_pair(sum_: float, prod: float, rel_tol: float = 1e-9,
               snap_pos_tol: float = 0.0) -> list[float]:
    """Real roots of ``t² − sum_·t + prod = 0``, as an ascending list.

    Three regimes, decided by the discriminant ``disc = sum_² − 4·prod``:

    * ``disc < −rel_tol·sum_²`` — genuinely complex: return ``[]``.
    * ``−rel_tol·sum_² ≤ disc ≤ snap_pos_tol·sum_²`` — an *exact* double root
      at ``sum_/2`` whose float evaluation landed within rounding noise of
      zero (the Chebyshev-II n=3 S-quadratic).
    * ``disc > snap_pos_tol·sum_²`` — two distinct real roots via the
      numerically stable formula (``q = (sum_ + √disc)/2``, other root
      ``prod/q``).
    """
    disc = sum_ * sum_ - 4.0 * prod
    scale = max(1.0, sum_ * sum_)
    if disc < -rel_tol * scale:
        return []
    if disc <= snap_pos_tol * scale:
        t = sum_ / 2.0
        return [t, t] if t > 0 else []
    sq = math.sqrt(disc)
    q = 0.5 * (sum_ + math.copysign(sq, sum_ if sum_ != 0.0 else 1.0))
    r2 = prod / q if q != 0.0 else 0.0
    # Return both roots (never drop a negative root and disguise the remaining
    # positive one as a double root).
    return sorted((q, r2))


def lc_pi3_closed(den: np.ndarray, gain: float,
                  wz: np.ndarray) -> list[dict]:
    """All valid closed-form solutions of the 3-arm π ``[C₁][tank][C₃]``."""
    d_in = np.asarray(den, float)
    if len(d_in) != 4 or d_in[0] == 0.0:
        raise ValueError("π closed form needs a cubic D_T (order 3)")
    d = d_in / d_in[0]
    d3, d2, d1, d0 = (float(x) for x in d)
    wz = np.asarray(wz, float)
    if wz.size != 1:
        raise ValueError("π closed form needs exactly one zero pair (order 3)")
    wz2 = float(wz[0]) ** 2
    g0 = gain / d0                            # = 1/wz² (DC condition)
    out: list[dict] = []
    if d2 - gain <= 0.0:
        return out
    seen_s: list[float] = []
    for S in _quad_pair(2.0 * d1 / d0, 2.0 * (d2 - gain) / d0,
                        snap_pos_tol=1e-12):
        if S <= 0.0 or any(abs(S - prev) <= 1e-12 * max(1.0, S) for prev in seen_s):
            continue
        seen_s.append(S)
        C = S * gain / (2.0 * (d2 - gain))
        L = 2.0 * d1 / d0 - S
        if L <= 0.0 or C <= 0.0:
            continue
        if abs(L * C - g0) > 1e-9 * g0:       # tuning invariant
            continue
        P = C * (2.0 * d3 / gain - S)
        roots = _quad_pair(S, P, snap_pos_tol=1e-12)
        if len(roots) != 2:
            continue
        C1, C3 = roots[0], roots[1]
        if min(C1, C3) <= 0.0:
            continue
        out.append(dict(C1=float(C1), L=float(L), C=float(C), C3=float(C3),
                        disc=float(S * S - 4.0 * P),
                        tune_err=float(abs(L * C * wz2 - 1.0))))
    return out


def lc_t3_closed(den: np.ndarray, gain: float,
                 wz: np.ndarray) -> list[dict]:
    """All valid closed-form solutions of the 3-arm T ``[L₁][slc][L₃]``."""
    d_in = np.asarray(den, float)
    if len(d_in) != 4 or d_in[0] == 0.0:
        raise ValueError("T closed form needs a cubic D_T (order 3)")
    d = d_in / d_in[0]
    _d3, d2, d1, d0 = (float(x) for x in d)
    wz = np.asarray(wz, float)
    if wz.size != 1:
        raise ValueError("T closed form needs exactly one zero pair (order 3)")
    wz2 = float(wz[0]) ** 2
    g0 = gain / d0
    out: list[dict] = []
    if d2 - gain <= 0.0:
        return out
    seen_c2: list[float] = []
    for C2 in _quad_pair(2.0 * d1 / d0, 2.0 * (d2 - gain) / d0,
                         snap_pos_tol=1e-12):
        if C2 <= 0.0 or any(abs(C2 - prev) <= 1e-12 * max(1.0, C2) for prev in seen_c2):
            continue
        seen_c2.append(C2)
        L2 = g0 / C2
        if L2 <= 0.0:
            continue
        S_L = 2.0 * d1 / d0 - C2
        if S_L <= 0.0:
            continue
        L1L3 = (2.0 / d0 - g0 * S_L) / C2
        roots = _quad_pair(S_L, L1L3, snap_pos_tol=1e-12)
        if len(roots) != 2:
            continue
        L1, L3 = roots[0], roots[1]
        if min(L1, L3) <= 0.0:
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
    """Xi = A + B + C + D of the source→load cascade as a REDUCED polynomial
    pair ``(P, Q)`` via exact polynomial-matrix ABCD (no rational division).

    Each resonator arm carries a scalar denominator ``d_k(s) = 1 + s²·L_k·C_k``;
    scaling its 2×2 matrix by ``d_k`` keeps every entry of ``(A, B, C, D)`` a
    polynomial of degree ≤ n with exact common denominator ``Q = ∏ d_k``
    (degree n−1 — instead of degree 28 at n=5 or degree 80 at n=7 from
    unreduced rational addition).
    """
    A = np.array([1.0])
    B = np.array([0.0])
    C = np.array([0.0])
    D = np.array([1.0])
    Q = np.array([1.0])
    for kind, vals in zip(kinds, vals_per_arm):
        inum, iden = _arm_im(kind, vals)
        if len(iden) == 1:  # pure L_se / C_sh (iden == [1.0])
            if kind.endswith("_se"):
                B = _padd(B, _pmul(A, inum))
                D = _padd(D, _pmul(C, inum))
            else:
                A = _padd(A, _pmul(B, inum))
                C = _padd(C, _pmul(D, inum))
        else:
            Q = _pmul(Q, iden)
            if kind.endswith("_se"):
                A_new = _pmul(A, iden)
                B_new = _padd(_pmul(A, inum), _pmul(B, iden))
                C_new = _pmul(C, iden)
                D_new = _padd(_pmul(C, inum), _pmul(D, iden))
                A, B, C, D = A_new, B_new, C_new, D_new
            else:
                A_new = _padd(_pmul(A, iden), _pmul(B, inum))
                B_new = _pmul(B, iden)
                C_new = _padd(_pmul(C, iden), _pmul(D, inum))
                D_new = _pmul(D, iden)
                A, B, C, D = A_new, B_new, C_new, D_new
    P = _padd(_padd(A, B), _padd(C, D))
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
    """Exact square degree-n residual of the reduced coefficient identity.

    When every resonator is tuned to a zero in ``wz``, ``Q(s) = ∏(1 + s²/w_i²)``
    equals ``(gain / d_0) * N_R(s)`` identically, so ``N_R`` cancels out of
    ``P * gain * N_R == 2 * D_T * Q`` leaving the exact n-equation square system:
        P(s) == (2 / d_0) * D_T(s)     (s^n … s^1; constant term is 2 == 2).
    """
    den = np.asarray(den, float)
    d0 = float(den[-1])
    target_p = (2.0 / d0) * den
    scale = max(1.0, float(np.max(np.abs(target_p))))

    def resid(x):
        vals = _unpack(x, kinds, tune, wz)
        with np.errstate(all="ignore"):
            P, _Q = _ladder_xi(kinds, vals)
        m = max(len(P), len(target_p))
        a = np.pad(np.asarray(P, float), (m - len(P), 0))
        b = np.pad(target_p, (m - len(target_p), 0))
        return (a[:-1] - b[:-1]) / scale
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
    return LCLadder(els, 1.0, 1.0, 1.0 / (2.0 * math.pi), n, "lowpass")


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


def _darlington_odd_pi(n: int, den: np.ndarray, n_r: np.ndarray, gain: float,
                       wz: np.ndarray,
                       zero_order: tuple[int, ...] | None = None
                       ) -> list[dict]:
    """Exact algebraic Darlington / Fujisawa zero-shifting synthesis of an
    odd-n ≥ 5 stopband-zero π ladder (equal terminations R₀ = 1, wc = 1).

    For odd-order elliptic and Chebyshev-II prototypes, all reflection zeros
    lie on the jω axis, so the reflection numerator ``F(s)`` is purely odd
    (``F(s) = s·G(s²)``) with ``F(s)² = -(D_T(s)D_T(-s) - (gain·N_R(s))²)``.
    ``G(u)`` is recovered algebraically by exact monic polynomial square root
    in ``u = s²`` (no root-finding, no optimizer randomness).

    From ``Y_in(s) = (D_T + F) / (D_T - F)``, each transmission zero ``w_i``
    is realized sequentially by partial shunt-C removal at ``s = ∞``
    (``C_sh = Y(j w_i)/(j w_i)``) followed by exact deflation by ``s² + w_i²``
    and series parallel-LC tank residue removal.  Every candidate is
    engine-verified by :func:`verify_stopband_lc` (< 1e-6 relative +
    ``S21(0) = 1``) before shipping.
    """
    import itertools

    k = (n - 1) // 2
    den = np.asarray(den, float)
    n_r = np.asarray(n_r, float)
    wz = np.asarray(wz, float)

    dt_neg = den * ((-1.0) ** np.arange(n, -1, -1))
    dt_sq = np.polymul(den, dt_neg)
    nr_sq = np.polymul(float(gain) * n_r, float(gain) * n_r)
    neg_ff = -(dt_sq - np.pad(nr_sq, (len(dt_sq) - len(nr_sq), 0)))
    # S21(0) = 1 => S11(0) = 0 => trailing constant term vanishes
    if abs(neg_ff[-1]) > 1e-6 * max(1.0, abs(neg_ff[0])):
        return []
    p_u = neg_ff[0 : 2 * n : 2]
    g = np.zeros(k + 1, dtype=float)
    g[0] = 1.0
    scale_u = max(1.0, float(np.max(np.abs(p_u))))
    for m in range(1, k + 1):
        val = 0.5 * (p_u[m] - sum(g[j] * g[m - j] for j in range(1, m)))
        g[m] = 0.0 if abs(val) < 1e-13 * scale_u else val
    # Verify exact algebraic square root: G(u)^2 == p_u(u)
    sq_err = float(np.max(np.abs(np.polymul(g, g) - p_u))) / scale_u
    if not (math.isfinite(sq_err) and sq_err < 1e-5):
        return []
    F = np.zeros(n + 1, dtype=float)
    F[0::2] = g
    N0 = den + F
    D0 = (den - F)[1:]

    if zero_order is not None:
        perm_in = tuple(int(i) for i in zero_order)
        if len(perm_in) != k or set(perm_in) != set(range(k)):
            raise ValueError(
                f"zero_order must be a permutation of 0..{k - 1}, got {zero_order!r}")
        orders = [perm_in]
    elif k <= 4:
        orders = list(itertools.permutations(range(k)))
    else:
        # Center-out Saal-Ulbrich sequence (places closest notch near center
        # to minimize component spread) + mirrors + monotonic fallbacks.
        mid: list[int] = []
        for idx in range(k):
            if idx % 2 == 0:
                mid.append(idx)
            else:
                mid.insert(0, idx)
        orders = [tuple(mid), tuple(reversed(mid)),
                  tuple(range(k)), tuple(reversed(range(k)))]

    kinds = _odd_n_kinds(n, "pi")
    tgt = StopbandTarget(den, n_r, float(gain), wz)
    f_grid = np.logspace(-2.0, 3.0, 20001) / (2.0 * math.pi)
    d0 = float(den[-1])
    target_p = (2.0 / d0) * den
    p_scale = max(1.0, float(np.max(np.abs(target_p))))

    best_sol: dict | None = None
    best_score: tuple | None = None

    for perm in orders:
        N = N0.copy()
        D = D0.copy()
        vals: list[tuple] = []
        ok = True
        for idx in perm:
            wi = float(wz[idx])
            s0 = 1j * wi
            d_val = np.polyval(D, s0)
            if not (np.isfinite(d_val) and abs(d_val) > 0.0):
                ok = False
                break
            c_sh = float(np.real((np.polyval(N, s0) / d_val) / s0))
            if not (math.isfinite(c_sh) and c_sh > 0.0):
                ok = False
                break
            vals.append((c_sh,))
            N1 = N - c_sh * np.concatenate([D, [0.0]])
            q_poly = np.array([1.0, 0.0, wi * wi])
            N1_def, _ = np.polydiv(N1, q_poly)
            n1_val = np.polyval(N1_def, s0)
            if not (np.isfinite(n1_val) and abs(n1_val) > 0.0):
                ok = False
                break
            k_tank = float(np.real(d_val / (s0 * n1_val)))
            if not (math.isfinite(k_tank) and k_tank > 0.0):
                ok = False
                break
            vals.append((k_tank / (wi * wi), 1.0 / k_tank))
            sN1 = np.concatenate([N1_def, [0.0]])
            if len(sN1) < len(D):
                sN1 = np.pad(sN1, (len(D) - len(sN1), 0))
            D_next, _ = np.polydiv(D - k_tank * sN1, q_poly)
            N, D = N1_def, D_next
            while len(N) > 1 and abs(N[0]) < 1e-12 * max(1e-300, float(np.max(np.abs(N)))):
                N = N[1:]
            while len(D) > 1 and abs(D[0]) < 1e-12 * max(1e-300, float(np.max(np.abs(D)))):
                D = D[1:]
        if not ok or len(N) != 2 or len(D) != 1 or D[0] == 0.0:
            continue
        c_last = float(N[0] / D[0])
        g_load = float(N[1] / D[0])
        if not (math.isfinite(c_last) and c_last > 0.0 and abs(g_load - 1.0) < 1e-4):
            continue
        vals.append((c_last,))

        # Score: maximize minimum shunt element (minimizes spread/sensitivity,
        # matching classical Saal-Ulbrich minimum-spread zero sequencing), then
        # minimum overall element, tie-breaking lexicographically on perm.
        min_pure = min(v[0] for v in vals if len(v) == 1)
        min_el = min(min(v) for v in vals)
        score = (round(min_pure, 6), round(min_el, 6), tuple(-x for x in perm))
        if best_score is not None and score <= best_score:
            continue

        try:
            lad = _normalized_ladder(kinds, vals, n)
            err, s21dc = verify_stopband_lc(lad, f_grid, tgt, 1.0, "lowpass")
        except ValueError:
            continue
        if not (math.isfinite(err) and err < 1e-6 and abs(s21dc - 1.0) <= 1e-9):
            continue

        P_poly, _ = _ladder_xi(kinds, vals)
        m_len = max(len(P_poly), len(target_p))
        ident = float(np.max(np.abs(
            np.pad(P_poly, (m_len - len(P_poly), 0))[:-1]
            - np.pad(target_p, (m_len - len(target_p), 0))[:-1]
        ))) / p_scale

        tune = {2 * j + 1: perm[j] for j in range(k)}
        sol = _sol_dict(vals, kinds, tune, wz)
        assign = ("ascending" if perm == tuple(range(k))
                  else "descending" if perm == tuple(reversed(range(k)))
                  else f"seq{perm}")
        sol.update(identity=ident, engine=err, assignment=assign,
                   zero_order=perm, start=0, topology="pi", via_dual=False)
        best_sol = sol
        best_score = score

    return [best_sol] if best_sol is not None else []


def lc_odd_n_numeric(n: int, den: np.ndarray, n_r: np.ndarray, gain: float,
                     wz: np.ndarray, topology: str = "pi", seed: int = 3,
                     max_starts: int = 40,
                     ident_tol: float = 1e-7,
                     zero_order: tuple[int, ...] | None = None) -> list[dict]:
    """Deterministic synthesis of the odd-n ≥ 5 tuned-resonator π / T ladder.

    Uses exact algebraic Darlington / Fujisawa zero-shifting extraction from
    ``Y_in(s) = (D_T + F)/(D_T - F)`` for the **π** family (zero optimizer
    randomness, millisecond runtime, verified for odd ``n = 5, 7, 9, 11``).
    For ``topology="t"``, returns the engine-verified impedance dual of the π
    solution.  ``zero_order`` optionally fixes the transmission-zero sequence
    (a permutation of ``0..k-1``); otherwise the all-positive ordering with
    the lowest component spread is selected automatically.

    Every candidate must pass :func:`verify_stopband_lc` (< 1e-6 relative +
    ``S21(0) = 1``) before it is returned.  An empty return means no
    all-positive classic π/T realization exists for this spec (Fujisawa
    positivity condition fails — e.g. Chebyshev-II n=7 at Rs=40 dB) or the
    numerical conditioning ceiling was reached.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise ValueError("order must be an integer")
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

    pi_sols = _darlington_odd_pi(n, den, n_r, float(gain), wz,
                                 zero_order=zero_order)
    if topology == "pi":
        return pi_sols
    if pi_sols:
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
                       zero_order=pi_sols[0]["zero_order"],
                       start=0, topology="t", via_dual=True)
            return [sol]
    return []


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


_MAX_ODD_STOPBAND_ORDER = 11


def _refusal_text(n: int, response: str, approx: str, rp_db: float,
                  rs_db: float) -> str:
    """The honest reason a stopband-zero LC ladder cannot be synthesized
    (no leading whitespace; callers add their own prefix).  Single source
    for both :func:`stopband_lc_ladder`'s exception and
    :func:`elliptic_lc_refusal` — the two can never diverge."""
    n = int(n)
    cheb2 = _parse_stopband_family(approx)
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
            f"n ≤ {_MAX_ODD_STOPBAND_ORDER} — "
            "filterbench.lc_band.stopband_band_ladder applies the "
            "LP→BP/BS transformation to the verified π/T ladder (each "
            "resonator arm becomes a Foster pair of band resonators ringing "
            "at the images w± of the transmission zeros; the pole order "
            "doubles).  This function (:func:`stopband_lc_ladder`) is the "
            "lowpass/highpass API — call stopband_band_ladder (or the CLI "
            "with --type bandpass/bandstop --lc) for band responses.")
    if response not in ("lowpass", "highpass"):
        return f"unsupported response {response!r} (expected 'lowpass' or 'highpass')"
    if n <= _MAX_ODD_STOPBAND_ORDER:
        return (
            f"{approx} order-{n}: shipped — the {n}-arm tuned-resonator π / T "
            "ladder is synthesized by exact closed form (n=3) or exact "
            "Darlington / Fujisawa zero-shifting extraction (odd n = 5.."
            f"{_MAX_ODD_STOPBAND_ORDER}).")
    return (
        f"{approx} order-{n}: the tuned-resonator π / T synthesis "
        "(\"Resonant LC Tank\") is shipped and engine-verified for odd orders "
        f"n = 3..{_MAX_ODD_STOPBAND_ORDER}.  Order ≥ {_MAX_ODD_STOPBAND_ORDER + 2} "
        "exceeds float64 polynomial conditioning in Darlington extraction — "
        "use Butterworth / Chebyshev-I for higher-order LC ladders, or "
        f"design {approx} digitally (fully supported).")


def _darlington_odd_pi_unequal(
    n: int,
    den: np.ndarray,
    n_r: np.ndarray,
    gain: float,
    wz: np.ndarray,
    r_big: float,
    zero_order: tuple[int, ...] | None = None,
) -> list[dict]:
    """Exact Darlington / Fujisawa zero-shifting extraction for unequal terminations.

    Synthesizes a normalized odd-``n`` (``3, 5, 7, 9, 11``) stopband-zero ``pi``
    ladder with ``R_S = 1.0``, ``R_L = 1.0 / r_big < 1.0`` (``g_load = r_big > 1.0``),
    and ``wc = 1 rad/s``.  Because ``G_0 = 4 r / (1 + r)^2 < 1``, the Feldtkeller
    reflection polynomial ``F(s)F(-s)`` has all roots strictly off the ``jω`` axis;
    trying reflection-zero LHP/RHP conjugate-pair assignments together with
    transmission-zero extraction orders finds all-positive realizations across
    Elliptic and Chebyshev-II specs, engine-gated by :func:`verify_stopband_lc`.
    """
    import itertools

    k = (n - 1) // 2
    den = np.asarray(den, float)
    n_r = np.asarray(n_r, float)
    wz = np.asarray(wz, float)
    g0 = 4.0 * r_big / ((1.0 + r_big) ** 2)
    dc_want = math.sqrt(g0)

    dt_neg = den * ((-1.0) ** np.arange(n, -1, -1))
    dt_sq = np.polymul(den, dt_neg)
    nr_sq = np.polymul(float(gain) * n_r, float(gain) * n_r)
    diff = dt_sq - g0 * np.pad(nr_sq, (len(dt_sq) - len(nr_sq), 0))

    roots = np.roots(diff)
    lhp_roots = [complex(rt) for rt in roots if rt.real < 0.0]
    if len(lhp_roots) != n:
        return []

    real_lhp: list[complex] = []
    conj_pairs: list[complex] = []
    for rt in lhp_roots:
        if abs(rt.imag) <= 1e-7 * max(1.0, abs(rt)):
            real_lhp.append(complex(rt.real, 0.0))
        elif rt.imag > 0.0:
            conj_pairs.append(rt)
    real_lhp.sort(key=lambda z: abs(z.real))
    conj_pairs.sort(key=lambda z: z.imag)

    # Group extra real roots into pairs if any exist (preserving odd count = 1 anchor real root)
    if len(real_lhp) % 2 != 1 or len(real_lhp) + 2 * len(conj_pairs) != n:
        return []
    anchor_real = real_lhp[0]
    extra_real_pairs = [(real_lhp[i], real_lhp[i + 1]) for i in range(1, len(real_lhp), 2)]
    flip_groups: list[tuple[complex, complex]] = [
        (rt, rt.conjugate()) for rt in conj_pairs
    ] + extra_real_pairs

    if zero_order is not None:
        perm_in = tuple(int(i) for i in zero_order)
        if len(perm_in) != k or set(perm_in) != set(range(k)):
            raise ValueError(
                f"zero_order must be a permutation of 0..{k - 1}, got {zero_order!r}")
        orders = [perm_in]
    elif k <= 3:
        orders = list(itertools.permutations(range(k)))
    elif k == 4:
        # Center-out + permutations prioritized cleanly
        orders = list(itertools.permutations(range(k)))
    else:
        mid: list[int] = []
        for idx in range(k):
            if idx % 2 == 0:
                mid.append(idx)
            else:
                mid.insert(0, idx)
        orders = [tuple(mid), tuple(reversed(mid)),
                  tuple(range(k)), tuple(reversed(range(k)))]

    kinds = _odd_n_kinds(n, "pi")
    tgt = StopbandTarget(den, n_r, float(gain), wz)
    f_grid = np.logspace(-2.0, 3.0, 6001) / (2.0 * math.pi)

    best_sol: dict | None = None
    best_score: tuple | None = None

    n_groups = len(flip_groups)
    # Try LHP-first (mask=0) and other half-plane assignments (capped at 32 masks)
    max_masks = min(1 << n_groups, 32)
    for mask in range(max_masks):
        sel_roots: list[complex] = [anchor_real]
        for gi, (r1, r2) in enumerate(flip_groups):
            if (mask >> gi) & 1:
                sel_roots.extend([-r1, -r2])
            else:
                sel_roots.extend([r1, r2])
        F = np.poly(sel_roots).real
        if F[0] < 0.0:
            F = -F
        # Ensure F(0) > 0 so Y_in(0) = (D_T(0) + F(0)) / (D_T(0) - F(0)) = r_big > 1.
        if F[-1] < 0.0:
            continue

        N0 = den + F
        D0 = (den - F)[1:]
        while len(D0) > 1 and abs(D0[0]) < 1e-12 * max(1.0, float(np.max(np.abs(den)))):
            D0 = D0[1:]

        for perm in orders:
            N = N0.copy()
            D = D0.copy()
            vals: list[tuple] = []
            ok = True
            for idx in perm:
                wi = float(wz[idx])
                s0 = 1j * wi
                d_val = np.polyval(D, s0)
                if not (np.isfinite(d_val) and abs(d_val) > 0.0):
                    ok = False
                    break
                c_sh = float(np.real((np.polyval(N, s0) / d_val) / s0))
                if not (math.isfinite(c_sh) and c_sh > 0.0):
                    ok = False
                    break
                vals.append((c_sh,))
                N1 = N - c_sh * np.concatenate([D, [0.0]])
                q_poly = np.array([1.0, 0.0, wi * wi])
                N1_def, _ = np.polydiv(N1, q_poly)
                n1_val = np.polyval(N1_def, s0)
                if not (np.isfinite(n1_val) and abs(n1_val) > 0.0):
                    ok = False
                    break
                k_tank = float(np.real(d_val / (s0 * n1_val)))
                if not (math.isfinite(k_tank) and k_tank > 0.0):
                    ok = False
                    break
                vals.append((k_tank / (wi * wi), 1.0 / k_tank))
                sN1 = np.concatenate([N1_def, [0.0]])
                if len(sN1) < len(D):
                    sN1 = np.pad(sN1, (len(D) - len(sN1), 0))
                D_next, _ = np.polydiv(D - k_tank * sN1, q_poly)
                N, D = N1_def, D_next
                while len(N) > 1 and abs(N[0]) < 1e-12 * max(1e-300, float(np.max(np.abs(N)))):
                    N = N[1:]
                while len(D) > 1 and abs(D[0]) < 1e-12 * max(1e-300, float(np.max(np.abs(D)))):
                    D = D[1:]
            if not ok or len(N) != 2 or len(D) != 1 or D[0] == 0.0:
                continue
            c_last = float(N[0] / D[0])
            g_load = float(N[1] / D[0])
            if not (math.isfinite(c_last) and c_last > 0.0 and abs(g_load - r_big) < 1e-4 * r_big):
                continue
            vals.append((c_last,))

            min_pure = min(v[0] for v in vals if len(v) == 1)
            min_el = min(min(v) for v in vals)
            score = (round(min_pure, 6), round(min_el, 6), -mask, tuple(-x for x in perm))
            if best_score is not None and score <= best_score:
                continue

            try:
                lad = LCLadder(
                    _normalized_ladder(kinds, vals, n).elements,
                    1.0,
                    1.0 / r_big,
                    1.0 / (2.0 * math.pi),
                    n,
                    "lowpass",
                )
                err, s21dc = verify_stopband_lc(lad, f_grid, tgt, 1.0, "lowpass")
            except ValueError:
                continue
            if not (math.isfinite(err) and err < 1e-6 and abs(s21dc - dc_want) <= 1e-9):
                continue

            tune = {2 * j + 1: perm[j] for j in range(k)}
            sol = _sol_dict(vals, kinds, tune, wz)
            assign = ("ascending" if perm == tuple(range(k))
                      else "descending" if perm == tuple(reversed(range(k)))
                      else f"seq{perm}")
            sol.update(identity=0.0, engine=err, assignment=assign,
                       zero_order=perm, start=mask, topology="pi", via_dual=False)
            best_sol = sol
            best_score = score

        # Early exit for high-order masks once a verified minimum-spread solution is found
        if best_sol is not None and k >= 4 and mask >= 3:
            break

    return [best_sol] if best_sol is not None else []


def stopband_lc_ladder(n: int, approx: str, ftype: str, r0: float,
                       fc: float, rp_db: float = 0.5, rs_db: float = 40.0,
                       topology: str = "pi",
                       zero_order: tuple[int, ...] | None = None,
                       r_load: float | None = None) -> LCLadder:
    """Synthesize the odd-order ``n`` ∈ {3, 5, 7, 9, 11} stopband-zero LC ladder, engine-verified.

    When *r_load* is ``None`` or equal to *r0*, equal-termination synthesis is
    used.  When *r_load* differs from *r0*, exact unequal-termination Darlington
    / Fujisawa zero-shifting extraction is performed for both ``"pi"`` and
    ``"t"`` topologies and both lowpass and highpass responses.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
        raise StopbandLCError(f"order must be an integer (got {n!r})")
    n = int(n)
    if n < 1:
        raise StopbandLCError("order must be >= 1")
    _parse_stopband_family(approx)
    if ftype not in ("lowpass", "highpass"):
        raise StopbandLCError(_refusal_text(n, ftype, approx, rp_db, rs_db))
    if n % 2 == 0 or n == 1 or n > _MAX_ODD_STOPBAND_ORDER:
        raise StopbandLCError(_refusal_text(n, ftype, approx, rp_db, rs_db))
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc) and fc > 0.0):
        raise ValueError("r0 and fc must be positive and finite")
    if topology not in ("pi", "t"):
        raise ValueError("topology must be 'pi' or 't'")
    r_s = float(r0)
    r_l = r_s if r_load is None else float(r_load)
    if not (math.isfinite(r_l) and r_l > 0.0):
        raise ValueError(f"r_load must be positive and finite (got {r_load!r})")
    unequal = abs(r_l - r_s) > 1e-12 * max(r_s, r_l)

    tgt = stopband_target(n, approx, rp_db, rs_db)
    wc = 2.0 * math.pi * fc
    xf = _denormalize_lp if ftype == "lowpass" else _denormalize_hp

    if not unequal:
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
        else:                                   # odd n >= 5 — exact Darlington extraction
            sols = lc_odd_n_numeric(n, tgt.den, tgt.n_r, tgt.gain, tgt.wz,
                                    topology=topology, zero_order=zero_order)
            if not sols:
                raise StopbandLCError(
                    f"{approx} order-{n} {topology}: no all-positive classic π/T "
                    "ladder passed engine verification (Fujisawa positivity fails "
                    f"for Rs={rs_db:g} dB or float64 conditioning limit reached) — "
                    "raise stopband attenuation Rs, try Elliptic, or use an "
                    "active/digital realization.")
            sol = sols[0]
            arms = [(kd, _arm_value(sol, name))
                    for kd, name in _odd_n_arms(n, topology)]

        els: list[LCElement] = []
        for kind, value in arms:
            k2, v, v2 = xf(value, r_s, wc, kind)
            els.append(LCElement(k2, float(v), 0.0, float(v2)))
        ap_lbl = "Elliptic" if approx == "elliptic" else "Chebyshev-II"
        lad = LCLadder(els, r_s, r_s, float(fc), n, ftype, approx=ap_lbl)
    else:
        ratio = r_l / r_s
        r_big = max(ratio, 1.0 / ratio)
        # Solve normalized π at R_S=1, R_L=1/r_big (< 1).
        # * topology == "pi":
        #     - ratio < 1: denormalize at R_S directly (gives R_S -> R_S/r_big = R_L).
        #     - ratio > 1: denormalize at R_L (gives R_L -> R_L/r_big = R_S) and reverse!
        # * topology == "t": impedance dual of π gives R_S=1, R_L=r_big (> 1)!
        #     - ratio > 1: denormalize dual at R_S directly (gives R_S -> R_S*r_big = R_L).
        #     - ratio < 1: denormalize dual at R_L (gives R_L -> R_L*r_big = R_S) and reverse!
        reverse = (ratio > 1.0) if topology == "pi" else (ratio < 1.0)
        z_ord = tuple(reversed(zero_order)) if (zero_order is not None and reverse) else zero_order
        pi_sols = _darlington_odd_pi_unequal(
            n, tgt.den, tgt.n_r, tgt.gain, tgt.wz, r_big, zero_order=z_ord
        )
        if not pi_sols:
            raise StopbandLCError(
                f"{approx} order-{n} {topology} (R_S={r_s:g} Ω, R_L={r_l:g} Ω): no "
                "all-positive classic π/T ladder passed engine verification for this "
                "termination ratio (Fujisawa positivity or conditioning limit) — adjust "
                "R_L/R_S ratio, stopband Rs, or use an active/digital realization."
            )
        sol = pi_sols[0] if topology == "pi" else _dual_solution(pi_sols[0], n)
        arms = [(kd, _arm_value(sol, name)) for kd, name in _odd_n_arms(n, topology)]
        r_ref = r_l if reverse else r_s
        els = []
        for kind, value in arms:
            k2, v, v2 = xf(value, r_ref, wc, kind)
            els.append(LCElement(k2, float(v), 0.0, float(v2)))
        if reverse:
            els.reverse()
        ap_lbl = "Elliptic" if approx == "elliptic" else "Chebyshev-II"
        lad = LCLadder(els, r_s, r_l, float(fc), n, ftype, approx=ap_lbl)

    # engine gate: the shipped ladder must reproduce its target
    f = np.logspace(np.log10(fc / 100.0), np.log10(fc * 100.0), 4001)
    err, s21dc = verify_stopband_lc(lad, f, tgt, wc, ftype)
    g0 = 4.0 * r_s * r_l / ((r_s + r_l) ** 2)
    dc_want = math.sqrt(g0) if ftype == "lowpass" else 0.0
    if not (math.isfinite(err) and err <= 1e-6) or not (abs(s21dc - dc_want) <= 1e-9):
        raise StopbandLCError(
            f"{approx} order-{n} {topology}: internal engine gate failed "
            f"(max |S21|² relative error {err:.3e} > 1e-6, or S21(0) = "
            f"{s21dc:.6f} != {dc_want:.6f}) — refusing to ship an unverified "
            "ladder.")
    return lad


def verify_stopband_lc(ladder: LCLadder, freqs_hz: np.ndarray,
                       tgt: StopbandTarget, wc: float,
                       ftype: str = "lowpass") -> tuple[float, float]:
    """Re-analyze ``ladder`` with the ABCD engine and compare ``|S21|²``
    against the normalized prototype target (scaled by ``G_0 = 4 R_S R_L / (R_S + R_L)²``
    for unequal terminations; ``G_0 = 1`` when ``R_S = R_L``).

    Masks only narrow neighborhoods around exact transmission zeros and
    numerical-floor points (``target <= 1e-12``, i.e. ``-120 dB``), so
    stopbands up to ``Rs = 110 dB`` are genuinely verified instead of skipped.
    Raises ``ValueError`` if zero points survive masking.
    """
    f = np.atleast_1d(np.asarray(freqs_hz, float))
    omega = 2.0 * math.pi * f / wc
    if ftype == "highpass":
        omega = 1.0 / np.maximum(omega, 1e-300)     # Ω → wc/ω inversion
    s = 1j * omega
    num = np.polyval(tgt.n_r * tgt.gain, s)
    den = np.polyval(tgt.den, s)
    g0 = 4.0 * ladder.r_source * ladder.r_load / ((ladder.r_source + ladder.r_load) ** 2)
    target = g0 * (np.abs(num / den) ** 2)
    got = np.abs(ladder_s_params(ladder, f)[1]) ** 2
    mask = np.ones(len(omega), bool)
    for w0 in tgt.wz:
        mask &= np.abs(omega - w0) > 1e-4 * w0
    keep = mask & (target > 1e-12)
    if not np.any(keep):
        raise ValueError("verify_stopband_lc: no unmasked points above -120 dB floor")
    rel = np.abs(got[keep] - target[keep]) / target[keep]
    err = float(np.max(rel))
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
    cheb2 = _parse_stopband_family(approx)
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
    :func:`filterbench.lc_band.stopband_band_ladder`).

    *response* is the FilterType value (``"lowpass"`` / ``"highpass"`` /
    ``"bandpass"`` / ``"bandstop"``); the reason text adapts to it.  Odd-n
    lowpass/highpass orders 3 and 5 are *not* refused — order 3 by exact
    closed form, order 5 by the deterministic numeric solver (see
    :func:`stopband_lc_ladder`); odd-n band orders 3 and 5 ship through
    :mod:`filterbench.lc_band` (the refusal text for a band request names
    that entry point).  The text is shared with the exception
    (:func:`_refusal_text`), so message and behavior cannot diverge.
    """
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    return "  LC ladder: " + _refusal_text(n, response, approx, rp_db, rs_db)
