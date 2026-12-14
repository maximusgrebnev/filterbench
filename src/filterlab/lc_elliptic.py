"""Elliptic / Chebyshev-II LC ladder synthesis — the realizability theorem.

Status
------
**Odd orders (n = 3, 5, 7, …) ARE realizable** as exact LC chains with tuned
resonant arms, in closed form.  **Even orders are NOT realizable** — a
structural obstruction (exact, no search involved): even-n elliptic fails at
DC, even-n Chebyshev-II fails at high frequency.  Order 1 is degenerate (one
element, no zeros).  This module synthesizes the odd-n order-3 chains
(:func:`stopband_lc_ladder`, closed forms :func:`lc_pi3_closed` /
:func:`lc_t3_closed`), reports the family structure
(:func:`elliptic_lc_chain_family`), and refuses everything else honestly
(:func:`elliptic_lc_refusal`).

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

   Orders 5, 7, … extend the same structure (5-arm π
   ``[C₁][tank₂][C₃][tank₄][C₅]``, one tuned resonator per zero pair,
   square 5×5 polynomial system); the closed form is roadmap — the order-3
   synthesis below is the verified, shipped case.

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
structural DC/HF arguments above (exact values, not search residuals).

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

from .core.prototype import _chebyshev2_lp, _elliptic_lp
from .lc import LCElement, LCLadder, ladder_s_params

__all__ = [
    "StopbandLCError", "StopbandTarget",
    "elliptic_transmission_zeros", "stopband_target",
    "lc_pi3_closed", "lc_t3_closed",
    "stopband_lc_ladder", "verify_stopband_lc",
    "elliptic_lc_chain_family", "elliptic_lc_refusal",
]


class StopbandLCError(ValueError):
    """A stopband-zero LC ladder cannot be synthesized for this request.

    Raised for even orders (structural impossibility — see the module
    theorem), for band responses (LP→BP transformation of the π/T ladder is
    roadmap), for order 1 (degenerate), and for order ≥ 5 (closed form is
    roadmap; order 3 is the verified, shipped case).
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
            f"{approx} order-{n} {response}: band forms need the LP→BP "
            "transformation of the verified odd-n π/T ladder (each element "
            "becomes a resonator; the order doubles: the 4-element order-3 "
            "π maps to an 8-element band ladder).  That transformation is "
            "roadmap — not stubbed with unverified formulas.  Use the "
            "order-3 lowpass/highpass --lc (exact, engine-verified), or "
            "design the band filter digitally (fully supported).")
    return (
        f"{approx} order-{n}: the odd-n closed-form synthesis (tuned-tank "
        "π / T ladder, Commercial Filter CAD' \"Classic LC Tank\") is shipped and "
        "engine-verified for order 3; the 5-arm generalization (square 5×5 "
        "polynomial system, one tuned resonator per zero pair) is roadmap.  "
        "Use order 3 --lc, Butterworth / Chebyshev-I for other LC ladders, "
        f"or design {approx} digitally (fully supported).")


def stopband_lc_ladder(n: int, approx: str, ftype: str, r0: float,
                       fc: float, rp_db: float = 0.5, rs_db: float = 40.0,
                       topology: str = "pi") -> LCLadder:
    """Synthesize the order-``n`` stopband-zero LC ladder, engine-verified.

    Supported: odd ``n`` (order 3 closed form), ``ftype`` lowpass/highpass,
    ``approx`` elliptic / Chebyshev-II, ``topology`` "pi" (default — the
    Commercial Filter CAD "Classic LC Tank" form) or "t" (its impedance dual).
    Everything else raises :class:`StopbandLCError` with the structural /
    roadmap reason (even n, band responses, order 1, order ≥ 5).

    The returned ladder passes this module's own engine gate
    (:func:`verify_stopband_lc`, dense grid, < 1e-6 relative) before it is
    returned — a synthesis that does not reproduce its target is an error,
    never a silent clip.
    """
    n = int(n)
    if n < 1:
        raise StopbandLCError("order must be >= 1")
    if (n % 2 == 0 or n == 1 or n > 3
            or ftype not in ("lowpass", "highpass")):
        raise StopbandLCError(_refusal_text(n, ftype, approx, rp_db, rs_db))
    if r0 <= 0 or fc <= 0:
        raise ValueError("r0 and fc must be positive")
    if topology not in ("pi", "t"):
        raise ValueError("topology must be 'pi' or 't'")

    tgt = stopband_target(n, approx, rp_db, rs_db)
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
    ``P_red = (2/d₀)·D_T``) — **square**, which is why the closed forms
    exist (order 3: :func:`lc_pi3_closed` / :func:`lc_t3_closed`).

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
    :func:`stopband_lc_ladder` cannot synthesize (even orders, band
    responses, order 1, order ≥ 5).

    *response* is the FilterType value (``"lowpass"`` / ``"highpass"`` /
    ``"bandpass"`` / ``"bandstop"``); the reason text adapts to it.  Odd-n
    lowpass/highpass order 3 is *not* refused — it synthesizes (see
    :func:`stopband_lc_ladder`).  The text is shared with the exception
    (:func:`_refusal_text`), so message and behavior cannot diverge.
    """
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    return "  LC ladder: " + _refusal_text(n, response, approx, rp_db, rs_db)
