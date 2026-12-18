"""Coupled-resonator bandpass, equal-inductor Norton BP, and all-pole Darlington LC ladders.

Implements Phase-2 RF bandpass & differential synthesis topologies:

1. **All-Pole Doubly-Terminated Prototypes** (:func:`allpole_doubly_terminated_g`,
   :func:`allpole_lc_ladder`):
   Closed-form ``g``-values for Butterworth & Chebyshev Type-I, plus exact
   Darlington spectral factorization + Cauer-I continued-fraction extraction
   for **Bessel, Gaussian, and Legendre (Optimum-L)** — verified by re-analyzing
   the extracted ladder through the ABCD engine against ``analyze(proto)``.

2. **Coupled-Resonator Shunt-C Bandpass** (:func:`coupled_shunt_c_bandpass`):
   Exact wideband synthesis of identical-inductor series LC resonators coupled
   by shunt capacitors (Orchard–Temes 1968 general-Chebyshev / maximally-flat
   ``(n_dc = 1, n_inf = 2n - 1)`` Darlington extraction + Capacitive T-Norton
   inductor equalization, Zverev §10.4; wideband passband-aligned synthesis for
   Bessel/Gaussian/Legendre), eliminating the narrowband K-inverter frequency
   shift at arbitrary fractional bandwidths.  Supports optional capacitive end
   coupling (``end_coupled=True`` enabling arbitrary realizable common
   inductance ``target_l_h``) and ``swap_end_lc``.

3. **Coupled-Resonator Series-C Bandpass** (:func:`coupled_series_c_bandpass`):
   Exact ``s → 1/s`` frequency-inversion & impedance dual
   (``(n_dc = 2n - 1, n_inf = 1)``): identical-inductor parallel shunt LC
   resonators coupled by series capacitors ("top-C coupled bandpass"), with
   optional wideband-aligned series capacitive end coupling
   (``end_coupled=True`` enabling arbitrary larger practical RF inductors
   ``target_l_h > L_min``).

4. **Equal-Inductor Bandpass** (:func:`equal_inductors_bandpass`):
   Exact circuit identity derived from the classical bandpass ladder by
   automated symmetric capacitive Norton transformations
   (:func:`~filterbench.lc_transforms.norton_transform`).  Equalizes **every**
   inductor in the bandpass ladder to one identical value while reproducing
   the exact classical bandpass transfer function to ``< 1e-10 dB`` across
   both narrowband and wideband designs.

5. **Balanced (Differential) Derivation** (:func:`to_balanced_ladder`):
   Marks any passive LC ladder as balanced differential (every series arm
   splits symmetrically as ``Z/2`` across ``+`` and ``−`` rails: ``L/2``,
   ``2·C``, ``R_S/2``, while shunt arms and ``R_L`` bridge differentially
   between the two rails with identical differential ABCD / S-parameters).
"""
from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import math

import numpy as np
from scipy.optimize import least_squares

from .core.prototype import design_prototype
from .core.response import analyze
from .core.spec import Approximation, FilterSpec, FilterType
from .lc import (
    LCElement,
    LCLadder,
    butterworth_g,
    ladder_gt_db,
    ladder_s_params,
    lc_highpass,
    lc_lowpass,
)
from .lc_band import (
    band_transform,
    butterworth_bandpass,
    butterworth_bandstop,
    chebyshev_bandpass,
    chebyshev_bandstop,
)
from .lc_chebyshev import (
    LCSynthesisError,
    chebyshev_g,
    chebyshev_highpass,
    chebyshev_lowpass,
)
from .lc_transforms import norton_transform

__all__ = [
    "CoupledResonatorResult",
    "ALLPOLE_APPROXIMATIONS",
    "chebyshev_even_min_r_ratio",
    "allpole_doubly_terminated_g",
    "allpole_lc_ladder",
    "coupled_shunt_c_bandpass",
    "coupled_series_c_bandpass",
    "equal_inductors_bandpass",
    "to_balanced_ladder",
]

_W2PI = 2.0 * math.pi

ALLPOLE_APPROXIMATIONS: frozenset[Approximation] = frozenset({
    Approximation.BUTTERWORTH,
    Approximation.CHEBYSHEV1,
    Approximation.BESSEL,
    Approximation.GAUSSIAN,
    Approximation.LEGENDRE,
})


def _coerce_approx(approx: Approximation | str) -> Approximation:
    if isinstance(approx, Approximation):
        return approx
    key = str(approx).strip().lower()
    for a in Approximation:
        if a.value == key:
            return a
    raise ValueError(f"Unknown approximation {approx!r}")


def _validate_band_args(n: int, r0: float, f1: float, f2: float, *, min_n: int = 2) -> tuple[int, float, float, float]:
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < min_n:
        raise ValueError(f"Prototype order N must be an integer >= {min_n} (got {n!r})")
    if not (math.isfinite(r0) and r0 > 0.0):
        raise ValueError(f"Reference impedance r0 must be positive and finite (got {r0!r})")
    if not (math.isfinite(f1) and math.isfinite(f2) and 0.0 < f1 < f2):
        raise ValueError(f"Band edges must satisfy 0 < f1 < f2 (got f1={f1!r}, f2={f2!r})")
    return int(n), float(r0), float(f1), float(f2)


@dataclass(frozen=True)
class CoupledResonatorResult:
    """Synthesized coupled-resonator or equal-inductor bandpass filter."""

    ladder: LCLadder
    coupling_kind: str  # "shunt_c" | "series_c" | "equal_l"
    resonator_l_h: float
    natural_l_h: float
    l_bounds_h: tuple[float, float]
    resonator_freqs_hz: tuple[float, ...]
    end_coupled: bool = False
    swap_end_lc: bool = False
    max_error_db: float | None = None

    def describe(self, approx: str = "Chebyshev") -> str:
        tag = {
            "shunt_c": "Coupled-Resonator Shunt-C",
            "series_c": "Coupled-Resonator Series-C",
            "equal_l": "Equal-Inductor (Norton)",
        }.get(self.coupling_kind, self.coupling_kind)
        extra = []
        if self.end_coupled:
            extra.append("End-Coupled")
        if self.swap_end_lc:
            extra.append("Swap-End-LC")
        if self.max_error_db is not None:
            tag_err = "exact |ΔG_T|" if self.max_error_db < 1e-6 else "|ΔG_T|"
            extra.append(f"{tag_err}={self.max_error_db:.2e} dB")
        suffix = f" [{', '.join(extra)}]" if extra else ""
        return self.ladder.describe(approx=f"{approx} {tag}{suffix}")


# ---------------------------------------------------------------------------
# 1. Exact doubly-terminated all-pole g-values (Butterworth, Cheb-I, Bessel,
#    Gaussian, Legendre via Darlington factorization + Cauer-I)
# ---------------------------------------------------------------------------

def allpole_doubly_terminated_g(
    approx: Approximation | str,
    n: int,
    rp_db: float = 0.5,
    *,
    verify_tol_db: float = 1e-5,
) -> tuple[np.ndarray, float]:
    """Return doubly-terminated normalized lowpass prototype ``(g, r_load)``.

    ``r_source = 1.0``, cutoff ``w_c = 1.0 rad/s``, series-first convention
    (``g[0]`` is the first reactive element).

    * **Butterworth** & **Chebyshev Type-I**: closed-form exact formulas.
    * **Bessel, Gaussian, Legendre**: exact Darlington spectral factorization
      ``|ρ(jω)|² = 1 − |H(jω)|²`` (minimum-phase LHP reflection zeros) and
      Cauer-I continued-fraction expansion, verified against ``analyze(proto)``.
    """
    ap = _coerce_approx(approx)
    if ap not in ALLPOLE_APPROXIMATIONS:
        raise ValueError(
            f"allpole_doubly_terminated_g supports all-pole families "
            f"(Butterworth, Chebyshev-I, Bessel, Gaussian, Legendre); got {ap.value!r}"
        )
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError(f"Order N must be a positive integer (got {n!r})")
    n = int(n)
    if ap is Approximation.BUTTERWORTH:
        return butterworth_g(n), 1.0
    if ap is Approximation.CHEBYSHEV1:
        return chebyshev_g(n, rp_db)
    if n == 1:
        return np.array([2.0], dtype=float), 1.0

    spec = FilterSpec(
        approx=ap,
        ftype=FilterType.LOWPASS,
        order=n,
        cutoff_hz=1.0 / _W2PI,
    )
    proto = design_prototype(spec)
    if len(proto.zeros) != 0:
        raise LCSynthesisError(f"Expected all-pole prototype for {ap.value}, found {len(proto.zeros)} zeros")

    # D(s) normalized so D(0) = 1 => |H(0)| = 1, rho(0) = 0, R_L = R_S = 1.
    D = np.poly(proto.poles).real
    D = D / D[-1]
    signs = (-1.0) ** np.arange(len(D) - 1, -1, -1)
    P = np.polymul(D, D * signs).real
    Q = P.copy()
    Q[-1] -= 1.0  # |D(jw)|^2 - 1 at s = jw

    roots = np.roots(Q)
    tol_r = 1e-6 * max(1.0, float(np.max(np.abs(roots))))
    lhp: list[complex] = []
    origin_cnt = 0
    jw_roots: list[complex] = []
    for r in roots:
        if abs(r) <= tol_r:
            origin_cnt += 1
        elif r.real < -tol_r:
            lhp.append(complex(r))
        elif abs(r.real) <= tol_r:
            jw_roots.append(complex(r))

    lhp.extend([0.0 + 0.0j] * (origin_cnt // 2))
    if jw_roots:
        jw_sorted = sorted(jw_roots, key=lambda z: (round(z.imag, 5), z.real))
        lhp.extend(jw_sorted[::2])

    if len(lhp) != n:
        raise LCSynthesisError(
            f"Darlington spectral factorization for {ap.value} N={n} yielded "
            f"{len(lhp)} reflection zeros instead of {n} (ill-conditioned at high order)."
        )

    N_poly = np.poly(lhp).real
    if abs(N_poly[0]) < 1e-30:
        raise LCSynthesisError(f"Degenerate reflection numerator for {ap.value} N={n}")
    N_poly = N_poly * (abs(D[0]) / abs(N_poly[0]))

    # Z_in(s) = (D(s) + N(s)) / (D(s) - N(s))
    num = D + N_poly
    den = D - N_poly
    scale_ref = max(abs(D[0]), 1.0)
    while len(den) > 1 and abs(den[0]) <= 1e-11 * scale_ref:
        den = den[1:]

    gs: list[float] = []
    a, b = num.copy(), den.copy()
    for step in range(n):
        if len(b) == 0 or abs(b[0]) <= 1e-30:
            raise LCSynthesisError(f"Cauer-I division terminated early at step {step} for {ap.value} N={n}")
        q, r = np.polydiv(a, b)
        g_k = float(q[0])
        if not (math.isfinite(g_k) and g_k > 0.0):
            raise LCSynthesisError(
                f"Non-positive element g_{step + 1}={g_k:.4g} in Darlington extraction for {ap.value} N={n}"
            )
        gs.append(g_k)
        b_ref = max(abs(b[0]), 1e-30)
        while len(r) > 1 and abs(r[0]) <= 1e-10 * b_ref:
            r = r[1:]
        a, b = b, r

    g_arr = np.asarray(gs, dtype=float)

    # Verification gate: re-analyze extracted ladder against exact prototype!
    els = [LCElement("L_series" if k % 2 == 1 else "C_shunt", float(gk)) for k, gk in enumerate(g_arr, start=1)]
    lad = LCLadder(els, 1.0, 1.0, 1.0 / _W2PI, n, "lowpass")
    f_chk = np.geomspace(0.02, 4.0, 160) / _W2PI
    ref_db = analyze(proto, w=_W2PI * f_chk).mag_db
    got_db = ladder_gt_db(lad, f_chk)
    err = float(np.max(np.abs(got_db - ref_db)))
    if not math.isfinite(err) or err > verify_tol_db:
        raise LCSynthesisError(
            f"Darlington doubly-terminated ladder for {ap.value} N={n} failed verification "
            f"(max |ΔG_T| = {err:.3e} dB > {verify_tol_db:g} dB)"
        )
    return g_arr, 1.0


def to_balanced_ladder(ladder: LCLadder, balanced: bool = True) -> LCLadder:
    """Return a copy of *ladder* marked as balanced differential (or single-ended).

    In a balanced ladder, every series impedance ``Z`` splits symmetrically as
    ``Z/2`` across the ``+`` and ``−`` signal rails (``L/2``, ``2·C``,
    ``R_S/2``), while shunt branches and ``R_L`` bridge differentially across
    the two rails.  Differential 2-port ABCD and S-parameters are identically
    preserved.
    """
    return _dc_replace(ladder, balanced=bool(balanced))


def chebyshev_even_min_r_ratio(rp_db: float) -> float:
    """Minimum realizable termination ratio ``max(R_L/R_S, R_S/R_L)`` for even-order Chebyshev I.

    At DC, an even-order Chebyshev Type-I prototype has ``|H(0)|² = 10^(-Rp/10) = 1/(1+ε²)``
    while its passband peaks hit ``1.0``.  A passive lossless doubly-terminated ladder has
    DC transducer gain ``G_0 = 4r/(1+r)²`` and peak gain ``G_0 / |H(0)|² <= 1``, which forces
    ``r >= (sqrt(1 + ε²) + ε)²`` (or ``r <= 1 / r_crit``).
    """
    if not (math.isfinite(rp_db) and rp_db > 0.0):
        raise ValueError(f"rp_db must be positive and finite (got {rp_db!r})")
    eps = math.sqrt(10.0 ** (float(rp_db) / 10.0) - 1.0)
    return float((math.sqrt(1.0 + eps * eps) + eps) ** 2)


def _allpole_unequal_g(
    ap: Approximation,
    n: int,
    rp_db: float,
    r_big: float,
    *,
    verify_tol_db: float = 1e-4,
) -> np.ndarray:
    """Exact Darlington doubly-terminated normalized ``g``-values for ``R_L / R_S = r_big >= 1``.

    Returns series-first ``g[0..n-1]`` for normalized ``R_S = 1, R_L = r_big, wc = 1 rad/s``
    (i.e. ``L_series`` first, ending in ``R_L = r_big``; impedance dual ``C_shunt`` first
    ends in ``R_L = 1 / r_big``).  Verified against ``analyze(proto)`` through ABCD.
    """
    if not (math.isfinite(r_big) and r_big >= 1.0):
        raise ValueError(f"r_big must be finite and >= 1.0 (got {r_big!r})")
    if n == 1:
        if ap is Approximation.CHEBYSHEV1:
            eps = math.sqrt(10.0 ** (float(rp_db) / 10.0) - 1.0)
            return np.array([eps * (1.0 + r_big)], dtype=float)
        return np.array([1.0 + r_big], dtype=float)

    t_dc = 1.0
    if ap is Approximation.CHEBYSHEV1 and n % 2 == 0:
        r_crit = chebyshev_even_min_r_ratio(rp_db)
        t_dc = 10.0 ** (-float(rp_db) / 10.0)
        if r_big < r_crit * (1.0 - 1e-9):
            raise LCSynthesisError(
                f"Even-order Chebyshev-I N={n} (Rp={rp_db:g} dB) cannot realize termination ratio "
                f"{r_big:.4g}: passive realizability requires R_L/R_S ≥ {r_crit:.4g} or "
                f"≤ {1.0 / r_crit:.4g}."
            )
        if abs(r_big - r_crit) <= 1e-8 * r_crit:
            g_nat, _ = chebyshev_g(n, rp_db)
            return np.asarray(g_nat, dtype=float)

    spec_kw: dict = {
        "approx": ap,
        "ftype": FilterType.LOWPASS,
        "order": n,
        "cutoff_hz": 1.0 / _W2PI,
    }
    if ap is Approximation.CHEBYSHEV1:
        spec_kw["rp_db"] = float(rp_db)
    proto = design_prototype(FilterSpec(**spec_kw))
    if len(proto.zeros) != 0:
        raise LCSynthesisError(f"Expected all-pole prototype for {ap.value}, found {len(proto.zeros)} zeros")

    g0 = 4.0 * r_big / ((1.0 + r_big) ** 2)

    # D(s) normalized so D(0) = 1 => |H(jw)|^2 = t_dc / |D(jw)|^2,
    # |S21(jw)|^2 = G0 / |D(jw)|^2 = (G0 / t_dc) * |H(jw)|^2.
    D = np.poly(proto.poles).real
    D = D / D[-1]
    signs = (-1.0) ** np.arange(len(D) - 1, -1, -1)
    P = np.polymul(D, D * signs).real
    Q = P.copy()
    Q[-1] -= g0

    roots = np.roots(Q)
    tol_r = 1e-7 * max(1.0, float(np.max(np.abs(roots))))
    lhp: list[complex] = []
    origin_cnt = 0
    jw_roots: list[complex] = []
    for rt in roots:
        if abs(rt) <= tol_r:
            origin_cnt += 1
        elif rt.real < -tol_r:
            lhp.append(complex(rt))
        elif abs(rt.real) <= tol_r:
            jw_roots.append(complex(rt))
    lhp.extend([0.0 + 0.0j] * (origin_cnt // 2))
    if jw_roots:
        jw_sorted = sorted(jw_roots, key=lambda z: (round(z.imag, 5), z.real))
        lhp.extend(jw_sorted[::2])

    if len(lhp) != n:
        raise LCSynthesisError(
            f"Darlington spectral factorization for unequal-R {ap.value} N={n} (ratio={r_big:.4g}) "
            f"yielded {len(lhp)} reflection zeros instead of {n}."
        )

    N_poly = np.poly(lhp).real
    if abs(N_poly[0]) < 1e-30:
        raise LCSynthesisError(f"Degenerate reflection numerator for {ap.value} N={n}")
    N_poly = N_poly * (abs(D[0]) / abs(N_poly[0]))

    # Choose sign of N(0) so Z_in(0) = (D(0) + N(0)) / (D(0) - N(0)) = r_big >= 1.
    if N_poly[-1] < 0.0:
        N_poly = -N_poly

    num = D + N_poly
    den = D - N_poly
    scale_ref = max(abs(D[0]), 1.0)
    while len(den) > 1 and abs(den[0]) <= 1e-11 * scale_ref:
        den = den[1:]

    gs: list[float] = []
    a, b = num.copy(), den.copy()
    for step in range(n):
        if len(b) == 0 or abs(b[0]) <= 1e-30:
            raise LCSynthesisError(
                f"Cauer-I division terminated early at step {step} for unequal-R {ap.value} N={n}"
            )
        q, rem = np.polydiv(a, b)
        g_k = float(q[0])
        if not (math.isfinite(g_k) and g_k > 0.0):
            raise LCSynthesisError(
                f"Non-positive element g_{step + 1}={g_k:.4g} in unequal-R Darlington extraction "
                f"for {ap.value} N={n} (ratio={r_big:.4g})"
            )
        gs.append(g_k)
        b_ref = max(abs(b[0]), 1e-30)
        while len(rem) > 1 and abs(rem[0]) <= 1e-10 * b_ref:
            rem = rem[1:]
        a, b = b, rem

    g_arr = np.asarray(gs, dtype=float)

    # Engine verification gate: re-analyze extracted ladder against exact scaled prototype
    els = [LCElement("L_series" if k % 2 == 1 else "C_shunt", float(gk)) for k, gk in enumerate(g_arr, start=1)]
    lad = LCLadder(els, 1.0, float(r_big), 1.0 / _W2PI, n, "lowpass")
    f_chk = np.geomspace(0.02, 4.0, 160) / _W2PI
    shift_db = 10.0 * math.log10(g0 / t_dc)
    ref_db = analyze(proto, w=_W2PI * f_chk).mag_db + shift_db
    got_db = ladder_gt_db(lad, f_chk)
    err = float(np.max(np.abs(got_db - ref_db)))
    if not math.isfinite(err) or err > verify_tol_db:
        raise LCSynthesisError(
            f"Unequal-R Darlington ladder for {ap.value} N={n} (ratio={r_big:.4g}) failed "
            f"verification (max |ΔG_T| = {err:.3e} dB > {verify_tol_db:g} dB)"
        )
    return g_arr


def _approx_display_name(ap: Approximation) -> str:
    return {
        Approximation.BUTTERWORTH: "Butterworth",
        Approximation.CHEBYSHEV1: "Chebyshev-I",
        Approximation.BESSEL: "Bessel",
        Approximation.GAUSSIAN: "Gaussian",
        Approximation.LEGENDRE: "Legendre",
    }.get(ap, ap.value.title())


def allpole_lc_ladder(
    approx: Approximation | str,
    ftype: FilterType | str,
    n: int,
    r0: float,
    fc_hz: float,
    *,
    r_load: float | None = None,
    cutoff2_hz: float | None = None,
    rp_db: float = 0.5,
    topology: str = "pi",
    balanced: bool = False,
) -> LCLadder:
    """Synthesize an exact doubly-terminated LC ladder for any all-pole family.

    Covers Butterworth, Chebyshev-I, Bessel, Gaussian, and Legendre across
    Lowpass, Highpass, Bandpass, and Bandstop in both ``"pi"`` (shunt-1st)
    and ``"t"`` (series-1st) exact dual forms.

    When *r_load* is ``None``, equal terminations ``R_L = R_S = r0`` are used
    (or the natural unequal termination ``R_L = r_crit * r0`` / ``r0 / r_crit``
    for even-order Chebyshev-I).  When *r_load* is explicitly provided and
    differs from *r0* (or equals *r0* on even-order Chebyshev-I, where passive
    realizability is enforced), exact unequal-termination Darlington synthesis
    is performed.
    """
    ap = _coerce_approx(approx)
    ft = ftype if isinstance(ftype, FilterType) else FilterType(str(ftype).lower())
    if topology not in ("pi", "t"):
        raise ValueError(f"topology must be 'pi' or 't' (got {topology!r})")
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc_hz) and fc_hz > 0.0):
        raise ValueError("r0 and fc_hz must be positive and finite")
    if r_load is not None:
        if not (math.isfinite(r_load) and r_load > 0.0):
            raise ValueError(f"r_load must be positive and finite (got {r_load!r})")
        r_load = float(r_load)

    is_even_cheb = (ap is Approximation.CHEBYSHEV1 and int(n) % 2 == 0)
    use_equal_path = (
        r_load is None
        or (not is_even_cheb and abs(r_load - float(r0)) <= 1e-12 * max(float(r0), r_load))
    )

    if use_equal_path:
        if ap is Approximation.BUTTERWORTH:
            if ft is FilterType.LOWPASS:
                lad = lc_lowpass(n, r0, fc_hz, topology=topology)
            elif ft is FilterType.HIGHPASS:
                lad = lc_highpass(n, r0, fc_hz, topology=topology)
            elif ft is FilterType.BANDPASS:
                if cutoff2_hz is None:
                    raise ValueError("bandpass requires cutoff2_hz")
                lad = butterworth_bandpass(n, r0, fc_hz, cutoff2_hz, topology=topology)
            else:
                if cutoff2_hz is None:
                    raise ValueError("bandstop requires cutoff2_hz")
                lad = butterworth_bandstop(n, r0, fc_hz, cutoff2_hz, topology=topology)
            return to_balanced_ladder(lad, balanced)

        if ap is Approximation.CHEBYSHEV1:
            if ft is FilterType.LOWPASS:
                lad = chebyshev_lowpass(n, r0, rp_db, fc_hz, topology=topology)
            elif ft is FilterType.HIGHPASS:
                lad = chebyshev_highpass(n, r0, rp_db, fc_hz, topology=topology)
            elif ft is FilterType.BANDPASS:
                if cutoff2_hz is None:
                    raise ValueError("bandpass requires cutoff2_hz")
                lad = chebyshev_bandpass(n, r0, rp_db, fc_hz, cutoff2_hz, topology=topology)
            else:
                if cutoff2_hz is None:
                    raise ValueError("bandstop requires cutoff2_hz")
                lad = chebyshev_bandstop(n, r0, rp_db, fc_hz, cutoff2_hz, topology=topology)
            return to_balanced_ladder(lad, balanced)

        # Bessel, Gaussian, Legendre (equal terminations) via verified Darlington g-values
        g, rl = allpole_doubly_terminated_g(ap, n, rp_db=rp_db)
        shunt_first = (topology == "pi")

        if ft in (FilterType.LOWPASS, FilterType.HIGHPASS):
            wc = _W2PI * fc_hz
            els: list[LCElement] = []
            for k, gk in enumerate(g, start=1):
                is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
                if ft is FilterType.LOWPASS:
                    els.append(
                        LCElement("C_shunt", float(gk) / (r0 * wc))
                        if is_shunt
                        else LCElement("L_series", float(gk) * r0 / wc)
                    )
                else:
                    els.append(
                        LCElement("L_shunt", r0 / (float(gk) * wc))
                        if is_shunt
                        else LCElement("C_series", 1.0 / (float(gk) * r0 * wc))
                    )
            r_l_out = r0 / rl if shunt_first else r0 * rl
            return LCLadder(
                els, float(r0), float(r_l_out), float(fc_hz), int(n), ft.value,
                balanced=bool(balanced), approx=_approx_display_name(ap),
            )

        if cutoff2_hz is None:
            raise ValueError(f"{ft.value} requires cutoff2_hz")
        proto_els = [
            LCElement("C_shunt", float(gk) / r0) if ((k % 2 == 1) if shunt_first else (k % 2 == 0))
            else LCElement("L_series", float(gk) * r0)
            for k, gk in enumerate(g, start=1)
        ]
        r_l_out = (r0 / rl) if shunt_first else (r0 * rl)
        proto_lad = LCLadder(
            proto_els, float(r0), float(r_l_out), 1.0 / _W2PI, int(n), "lowpass",
            approx=_approx_display_name(ap),
        )
        lad = band_transform(proto_lad, float(fc_hz), float(cutoff2_hz), ft.value)
        return to_balanced_ladder(lad, balanced)

    # Unequal-termination exact Darlington synthesis (r_load explicitly specified)
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError(f"Order N must be a positive integer (got {n!r})")
    n = int(n)
    r_s = float(r0)
    r_l = float(r_load)
    ratio = r_l / r_s
    r_big = max(ratio, 1.0 / ratio)

    if is_even_cheb:
        r_crit = chebyshev_even_min_r_ratio(rp_db)
        if r_big < r_crit * (1.0 - 1e-9):
            raise LCSynthesisError(
                f"Even-order Chebyshev-I N={n} (Rp={rp_db:g} dB) cannot realize R_S={r_s:g} Ω, "
                f"R_L={r_l:g} Ω: passive realizability requires R_L ≥ {r_s * r_crit:.4g} Ω or "
                f"R_L ≤ {r_s / r_crit:.4g} Ω."
            )

    g = _allpole_unequal_g(ap, n, rp_db, r_big)

    # Exact port-orientation theorem:
    # * Odd n: both 'pi' and 't' exist for any r > 0.
    #   - 't' with r >= 1: series-first at R_S.
    #   - 'pi' with r <= 1: shunt-first dual at R_S.
    #   - 't' with r < 1: series-first at R_L, then reversed!
    #   - 'pi' with r > 1: shunt-first dual at R_L, then reversed!
    # * Even n: shunt C MUST sit on max(R_S, R_L), series L on min(R_S, R_L).
    #   - r >= 1: series-first at R_S (L on R_S, C on R_L).
    #   - r < 1: shunt-first dual at R_S (C on R_S, L on R_L).
    if n % 2 == 1:
        shunt_first = (topology == "pi")
        if topology == "t":
            r_ref = r_s if ratio >= 1.0 else r_l
            reverse = (ratio < 1.0)
        else:
            r_ref = r_s if ratio <= 1.0 else r_l
            reverse = (ratio > 1.0)
    else:
        shunt_first = (ratio < 1.0)
        r_ref = r_s
        reverse = False

    def _build_lp_elements(wc_val: float) -> list[LCElement]:
        out: list[LCElement] = []
        for k, gk in enumerate(g, start=1):
            is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
            out.append(
                LCElement("C_shunt", float(gk) / (r_ref * wc_val))
                if is_shunt
                else LCElement("L_series", float(gk) * r_ref / wc_val)
            )
        if reverse:
            out.reverse()
        return out

    if ft is FilterType.LOWPASS:
        els = _build_lp_elements(_W2PI * fc_hz)
        return LCLadder(
            els, r_s, r_l, float(fc_hz), n, "lowpass",
            balanced=bool(balanced), approx=_approx_display_name(ap),
        )

    if ft is FilterType.HIGHPASS:
        wc = _W2PI * fc_hz
        els = []
        for k, gk in enumerate(g, start=1):
            is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
            els.append(
                LCElement("L_shunt", r_ref / (float(gk) * wc))
                if is_shunt
                else LCElement("C_series", 1.0 / (float(gk) * r_ref * wc))
            )
        if reverse:
            els.reverse()
        return LCLadder(
            els, r_s, r_l, float(fc_hz), n, "highpass",
            balanced=bool(balanced), approx=_approx_display_name(ap),
        )

    if cutoff2_hz is None:
        raise ValueError(f"{ft.value} requires cutoff2_hz")
    proto_els = _build_lp_elements(1.0)
    proto_lad = LCLadder(proto_els, r_s, r_l, 1.0 / _W2PI, n, "lowpass", approx=_approx_display_name(ap))
    lad = band_transform(proto_lad, float(fc_hz), float(cutoff2_hz), ft.value)
    return to_balanced_ladder(lad, balanced)


# ---------------------------------------------------------------------------
# 2. Exact Wideband Coupled-Resonator Core (Darlington + Capacitive T-Norton)
# ---------------------------------------------------------------------------

def _balanced_poly_from_poles(s_poles: np.ndarray) -> np.ndarray:
    """Build monic real polynomial prod(s - p_k) via conjugate-pair balanced tree."""
    used = [False] * len(s_poles)
    factors: list[np.ndarray] = []
    for i, p in enumerate(s_poles):
        if used[i]:
            continue
        if abs(p.imag) < 1e-10:
            used[i] = True
            factors.append(np.array([1.0, -float(p.real)], dtype=np.float64))
        else:
            best_j = min(
                (j for j in range(i + 1, len(s_poles)) if not used[j]),
                key=lambda j: abs(s_poles[j] - p.conjugate()),
            )
            used[i] = used[best_j] = True
            q = s_poles[best_j]
            factors.append(np.array([1.0, -float((p + q).real), float((p * q).real)], dtype=np.float64))
    while len(factors) > 1:
        nxt: list[np.ndarray] = []
        for i in range(0, len(factors), 2):
            if i + 1 < len(factors):
                nxt.append(np.convolve(factors[i], factors[i + 1]))
            else:
                nxt.append(factors[i])
        factors = nxt
    return factors[0]


def _orchard_temes_cheb1_spec(
    f1: float, f2: float, rp_db: float, n: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact Orchard-Temes (1968) general-Chebyshev (n_dc=1, n_inf=2n-1) data.

    In normalized geometric-center units (w0 = sqrt(f1*f2) = 1, w1 = sqrt(f1/f2),
    w2 = sqrt(f2/f1)), the characteristic function is

        K(w) = eps * poly_u(w^2) / w,    |K(w)| <= eps on [w1, w2], |K(w1)| = |K(w2)| = eps,

    with exact equiripple oscillation of n reflection zeros inside [w1, w2].
    The LHP Hurwitz poles of E(s) are solved in the conformal z-plane
    (degree 2n instead of 4n in s) for machine-precision conditioning up to N=10+.
    """
    w1 = math.sqrt(f1 / f2)
    w2 = math.sqrt(f2 / f1)
    a0 = w2 / w1
    eps = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    n_dc, n_inf = 1, 2 * n - 1

    # Q(z) = (z + 1)^n_inf * (z + a0)^n_dc in ascending powers of z
    q = np.array([1.0], dtype=np.float64)
    for _ in range(n_inf):
        q = np.convolve(q, [1.0, 1.0])
    for _ in range(n_dc):
        q = np.convolve(q, [a0, 1.0])

    # z-plane Feldtkeller factor: ((r + 1) Q(z) + (r - 1) Q(-z)) = 0
    q_neg = q.copy()
    q_neg[1::2] *= -1.0
    r = math.sqrt(1.0 + eps * eps)
    p_z = (r + 1.0) * q + (r - 1.0) * q_neg
    z_roots = np.roots(p_z[::-1])
    s_poles = []
    for zr in z_roots:
        z2 = zr * zr
        s2 = (w2 * w2 - w1 * w1 * z2) / (z2 - 1.0)
        sr = np.sqrt(s2)
        s_poles.append(-sr if sr.real > 0.0 else sr)

    # Exact even characteristic polynomial poly_u(u) in ascending powers of u = w^2
    e_z = q[0::2]
    poly_u = np.zeros(n + 1, dtype=np.float64)
    p1 = np.array([-w1 * w1, 1.0], dtype=np.float64)
    p2 = np.array([-w2 * w2, 1.0], dtype=np.float64)
    for k in range(n + 1):
        term = np.array([e_z[k]], dtype=np.float64)
        for _ in range(k):
            term = np.convolve(term, p2)
        for _ in range(n - k):
            term = np.convolve(term, p1)
        poly_u += term
    poly_u /= ((w2 * w2 - w1 * w1) ** n) / (w1 ** n_dc)
    return poly_u, np.array(s_poles, dtype=np.complex128), eps


def _butterworth_shunt_c_spec(
    f1: float, f2: float, n: int
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact maximally-flat (n_dc=1, n_inf=2n-1) bandpass polynomial and LHP poles.

    Characteristic function K(w) = C * (w^2 - wc^2)^n / w has 2n-1 vanishing
    derivatives at w = wc and hits |K(w1)| = |K(w2)| = 1 (-3.0103 dB) exactly
    at both band edges when wc^2 = (w1^2 * w2^(1/n) + w2^2 * w1^(1/n)) / (w1^(1/n) + w2^(1/n)).
    """
    w1 = math.sqrt(f1 / f2)
    w2 = math.sqrt(f2 / f1)
    a = w1 ** (1.0 / n)
    b = w2 ** (1.0 / n)
    wc2 = (w1 * w1 * b + w2 * w2 * a) / (a + b)
    c_scale = w1 / ((wc2 - w1 * w1) ** n)

    poly_u = np.array([1.0], dtype=np.float64)
    for _ in range(n):
        poly_u = np.convolve(poly_u, [-wc2, 1.0])
    poly_u *= c_scale

    # Feldtkeller c^2*(s^2+wc^2)^(2n) - s^2 = 0 factors into poly_u(-s^2) +- s = 0
    p_desc = np.zeros(2 * n + 1, dtype=np.float64)
    for k in range(n + 1):
        p_desc[2 * (n - k)] = poly_u[k] * ((-1.0) ** k)
    p_desc[-2] -= 1.0
    roots = np.roots(p_desc)
    s_poles = np.array([-r if r.real > 0.0 else r for r in roots], dtype=np.complex128)
    return poly_u, s_poles, 1.0


def _shunt_c_narrowband_norm(
    ap: Approximation, n: int, w_fb: float, rp_db: float
) -> tuple[float, list[float], list[float]] | None:
    """Narrowband K-inverter normalized seed (L_norm, c_ser_norm, c_sh_norm) at w0=1, r0=1."""
    g, _rl = allpole_doubly_terminated_g(ap, n, rp_db=rp_db)
    l_n = float(g[0]) / w_fb
    c_cpl = [math.sqrt(float(g[i]) * float(g[i + 1])) / (w_fb * l_n) for i in range(n - 1)]
    c_ser: list[float] = []
    for i in range(n):
        sub = (0.0 if i == 0 else 1.0 / c_cpl[i - 1]) + (0.0 if i == n - 1 else 1.0 / c_cpl[i])
        inv_c = l_n - sub
        if not (math.isfinite(inv_c) and inv_c > 0.0):
            return None
        c_ser.append(1.0 / inv_c)
    return l_n, c_ser, c_cpl


def _build_norm_shunt_c_ladder(
    l_n: float, c_ser_half: np.ndarray | list[float], c_sh_half: np.ndarray | list[float], n: int, w1: float, w2: float
) -> LCLadder:
    n_cr = (n + 1) // 2
    n_cc = n // 2
    cs = list(c_ser_half[:n_cr]) + list(c_ser_half[: n - n_cr])[::-1]
    cc = list(c_sh_half[:n_cc]) + list(c_sh_half[: (n - 1) - n_cc])[::-1]
    els: list[LCElement] = []
    for i in range(n):
        els.append(LCElement("C_series", float(cs[i])))
        els.append(LCElement("L_series", float(l_n)))
        if i < n - 1:
            els.append(LCElement("C_shunt", float(cc[i])))
    return LCLadder(els, 1.0, 1.0, 1.0 / _W2PI, 2 * n, "bandpass", (w1 / _W2PI, w2 / _W2PI))


def _darlington_t_norton_shunt_c_norm(
    poly_u: np.ndarray,
    s_poles: np.ndarray,
    eps: float,
    n: int,
    f1: float,
    f2: float,
    *,
    nb_seed: tuple[float, list[float], list[float]] | None = None,
) -> tuple[float, list[float], list[float], float]:
    """Exact Darlington extraction + Capacitive T-Norton equalization in normalized units.

    1. Build Z_in(s) = (E(s) + F(s)) / (E(s) - F(s)) where F(s) = eps * poly_u(-s^2).
    2. Peel the single transmission zero at s = 0 (series capacitor C_0).
    3. Extract the first half of the lowpass-like L-C ladder at s = inf.
    4. Apply exact Capacitive T-Norton transformations (Zverev §10.4) at each stage
       to equalize every inductor to L_eq = L_1, distributing C_0 across all n
       series resonators and producing a strictly symmetric R_S = R_L = 1 ladder.
    5. Verify against the defining exact target |S21|^2 = 1 / (1 + |K(w)|^2);
       run a fast bounded symmetric polish whenever high order or ultra-narrow
       bandwidth leaves numerical polynomial drift > 1e-9 dB.
    """
    w1 = math.sqrt(f1 / f2)
    w2 = math.sqrt(f2 / f1)
    n_cr = (n + 1) // 2
    n_cc = n // 2

    # Chebyshev-clustered passband verification grid (exact edge + interior density)
    theta = np.linspace(0.0, math.pi, 32 * n + 20)
    wn = 0.5 * (w1 + w2) - 0.5 * (w2 - w1) * np.cos(theta)
    fn = wn / _W2PI
    k_val = eps * np.polyval(poly_u[::-1], wn * wn) / wn
    t_gt = 1.0 / (1.0 + k_val * k_val)
    t_gt_db = 10.0 * np.log10(t_gt)

    def _eval_candidate(l_v: float, cs_h: list[float] | np.ndarray, cc_h: list[float] | np.ndarray) -> tuple[float, np.ndarray]:
        lad = _build_norm_shunt_c_ladder(l_v, cs_h, cc_h, n, w1, w2)
        _, s21 = ladder_s_params(lad, fn)
        mag2 = np.abs(s21) ** 2
        db = 10.0 * np.log10(np.maximum(mag2, 1e-30))
        return float(np.max(np.abs(db - t_gt_db))), mag2 - t_gt

    extracted: tuple[float, list[float], list[float], float] | None = None
    try:
        f_v = np.array([eps * poly_u[k] * ((-1.0) ** k) for k in range(n + 1)], dtype=np.float64)
        e_desc = _balanced_poly_from_poles(s_poles) * abs(f_v[-1])
        f_desc = np.zeros(2 * n + 1, dtype=np.float64)
        for k in range(n + 1):
            f_desc[2 * (n - k)] = f_v[k]
        if f_desc[0] < 0.0:
            f_desc = -f_desc

        num = e_desc + f_desc
        den = (e_desc - f_desc)[1:]
        inv_c0 = float(num[-1] / den[-2])
        den_red = den[:-1]
        pad = np.zeros_like(num)
        pad[2:] = inv_c0 * den_red
        num = (num - pad)[:-1]
        den = den_red

        n_k_steps = (n // 2) + 1 if (n % 2 == 1) else (n // 2)
        n_g_needed = min(2 * n_k_steps + 1, 2 * n - 1)
        a, b = num.copy(), den.copy()
        g_vals: list[float] = []
        for k in range(n_g_needed):
            g_k = float(a[0] / b[0])
            if not (math.isfinite(g_k) and g_k > 0.0):
                raise ValueError("non-positive Cauer quotient")
            g_vals.append(g_k)
            sub = np.zeros_like(a)
            sub[: len(b)] = g_k * b
            a_new = a - sub
            if k < 2 * n - 2:
                a, b = b, a_new[2:]

        ls = [g_vals[2 * i] for i in range((len(g_vals) + 1) // 2)]
        cs = [g_vals[2 * i + 1] for i in range(len(g_vals) // 2)]
        l_eq = ls[0]
        inv_c_rem = inv_c0
        c_ser_half: list[float] = []
        c_sh_half: list[float] = []
        for k in range(n_k_steps):
            t = math.sqrt(l_eq / ls[k + 1])
            cs_k = cs[k]
            inv_c_k = inv_c_rem - (t - 1.0) / cs_k
            if not (math.isfinite(inv_c_k) and inv_c_k > 0.0 and t > 1.0):
                raise ValueError("T-Norton branch non-positive")
            c_ser_half.append(1.0 / inv_c_k)
            c_sh_half.append(cs_k / t)
            inv_c_rem = t * (t - 1.0) / cs_k
            t2 = t * t
            for j in range(k + 1, len(ls)):
                ls[j] *= t2
            for j in range(k + 1, len(cs)):
                cs[j] /= t2

        cs_full = c_ser_half[:n_cr] + c_ser_half[: n - n_cr][::-1]
        cc_full = c_sh_half[:n_cc] + c_sh_half[: (n - 1) - n_cc][::-1]
        err_db, _ = _eval_candidate(l_eq, c_ser_half[:n_cr], c_sh_half[:n_cc])
        if math.isfinite(err_db):
            extracted = (l_eq, cs_full, cc_full, err_db)
    except Exception:
        extracted = None

    # Pick best seed (Darlington vs narrowband fallback)
    if extracted is not None and extracted[3] <= 1e-9:
        return extracted

    candidates: list[tuple[float, list[float], list[float], float]] = []
    if extracted is not None:
        candidates.append(extracted)
    if nb_seed is not None:
        nb_l, nb_cs, nb_cc = nb_seed
        nb_err, _ = _eval_candidate(nb_l, nb_cs[:n_cr], nb_cc[:n_cc])
        if math.isfinite(nb_err):
            candidates.append((nb_l, nb_cs, nb_cc, nb_err))

    if not candidates:
        raise ValueError(
            f"Exact wideband coupled-resonator synthesis could not converge for N={n} "
            f"at [{f1:g}, {f2:g}] Hz."
        )

    candidates.sort(key=lambda c: c[3])
    best_l, best_cs, best_cc, best_err = candidates[0]

    # Fast bounded symmetric polish to restore machine precision at high N / narrow w
    x0 = np.log(np.array([best_l] + best_cs[:n_cr] + best_cc[:n_cc], dtype=np.float64))

    def _res(x: np.ndarray) -> np.ndarray:
        vals = np.exp(x)
        _, diff = _eval_candidate(float(vals[0]), vals[1 : 1 + n_cr], vals[1 + n_cr :])
        return diff * 1e3

    try:
        sol = least_squares(
            _res,
            x0,
            bounds=(x0 - 1.0, x0 + 1.0),
            method="trf",
            ftol=1e-13,
            xtol=1e-13,
            gtol=1e-13,
            max_nfev=150,
        )
        vals = np.exp(sol.x)
        pl_l = float(vals[0])
        pl_cs_h = [float(v) for v in vals[1 : 1 + n_cr]]
        pl_cc_h = [float(v) for v in vals[1 + n_cr :]]
        pl_err, _ = _eval_candidate(pl_l, pl_cs_h, pl_cc_h)
        if math.isfinite(pl_err) and pl_err < best_err:
            best_l = pl_l
            best_cs = pl_cs_h + pl_cs_h[: n - n_cr][::-1]
            best_cc = pl_cc_h + pl_cc_h[: (n - 1) - n_cc][::-1]
            best_err = pl_err
    except Exception:
        pass

    return best_l, best_cs, best_cc, best_err


def _exact_coupled_shunt_c_norm(
    ap: Approximation, n: int, f1: float, f2: float, rp_db: float
) -> tuple[float, list[float], list[float], float | None, np.ndarray, np.ndarray]:
    """Return normalized (L_n, c_ser, c_sh, exact_err_db, wn_grid, t_gt_grid) for Shunt-C.

    * Chebyshev I: exact Orchard-Temes (n_dc=1, n_inf=2n-1) Darlington + T-Norton.
    * Butterworth: exact maximally-flat (n_dc=1, n_inf=2n-1) Darlington + T-Norton.
    * Bessel / Gaussian / Legendre: wideband passband-aligned symmetric fit to the
      prototype bandpass transfer function (exact -3.0103 dB edges at f1 and f2).
    """
    f0 = math.sqrt(f1 * f2)
    w_fb = (f2 - f1) / f0
    w1 = math.sqrt(f1 / f2)
    w2 = math.sqrt(f2 / f1)
    n_cr = (n + 1) // 2
    n_cc = n // 2

    theta = np.linspace(0.0, math.pi, 32 * n + 20)
    wn = 0.5 * (w1 + w2) - 0.5 * (w2 - w1) * np.cos(theta)

    if ap is Approximation.CHEBYSHEV1:
        poly_u, s_poles, eps = _orchard_temes_cheb1_spec(f1, f2, rp_db, n)
        nb = _shunt_c_narrowband_norm(ap, n, w_fb, rp_db)
        l_n, cs, cc, err_db = _darlington_t_norton_shunt_c_norm(
            poly_u, s_poles, eps, n, f1, f2, nb_seed=nb
        )
        k_val = eps * np.polyval(poly_u[::-1], wn * wn) / wn
        t_gt = 1.0 / (1.0 + k_val * k_val)
        return l_n, cs, cc, err_db, wn, t_gt

    if ap is Approximation.BUTTERWORTH:
        poly_u, s_poles, eps = _butterworth_shunt_c_spec(f1, f2, n)
        nb = _shunt_c_narrowband_norm(ap, n, w_fb, rp_db)
        l_n, cs, cc, err_db = _darlington_t_norton_shunt_c_norm(
            poly_u, s_poles, eps, n, f1, f2, nb_seed=nb
        )
        k_val = eps * np.polyval(poly_u[::-1], wn * wn) / wn
        t_gt = 1.0 / (1.0 + k_val * k_val)
        return l_n, cs, cc, err_db, wn, t_gt

    # Bessel / Gaussian / Legendre: target the exact prototype BP |H(jw)|^2 on [f1, f2]
    spec = FilterSpec(approx=ap, ftype=FilterType.BANDPASS, order=n, cutoff_hz=f1, cutoff2_hz=f2)
    proto = design_prototype(spec)
    f_phys = wn * f0
    t_gt = 10.0 ** (analyze(proto, w=_W2PI * f_phys).mag_db / 10.0)

    seed = _shunt_c_narrowband_norm(ap, n, w_fb, rp_db)
    if seed is None:
        # Wideband Bessel/Gaussian narrowband K-inverter can go negative; seed from exact Butterworth
        pu_bw, sp_bw, eps_bw = _butterworth_shunt_c_spec(f1, f2, n)
        l_b, cs_b, cc_b, _ = _darlington_t_norton_shunt_c_norm(pu_bw, sp_bw, eps_bw, n, f1, f2)
        seed = (l_b, cs_b, cc_b)

    l_s, cs_s, cc_s = seed
    if w_fb <= 0.01:
        return l_s, cs_s, cc_s, None, wn, t_gt

    x0 = np.log(np.array([l_s] + cs_s[:n_cr] + cc_s[:n_cc], dtype=np.float64))
    fn = wn / _W2PI
    wts = np.ones_like(wn)
    wts[0] = wts[-1] = 25.0

    def _res_ap(x: np.ndarray) -> np.ndarray:
        vals = np.exp(x)
        lad = _build_norm_shunt_c_ladder(float(vals[0]), vals[1 : 1 + n_cr], vals[1 + n_cr :], n, w1, w2)
        _, s21 = ladder_s_params(lad, fn)
        return (np.abs(s21) ** 2 - t_gt) * wts

    sol = least_squares(
        _res_ap,
        x0,
        bounds=(x0 - 2.0, x0 + 2.0),
        method="trf",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
        max_nfev=300,
    )
    vals = np.exp(sol.x)
    l_f = float(vals[0])
    cs_h = [float(v) for v in vals[1 : 1 + n_cr]]
    cc_h = [float(v) for v in vals[1 + n_cr :]]
    cs_f = cs_h + cs_h[: n - n_cr][::-1]
    cc_f = cc_h + cc_h[: (n - 1) - n_cc][::-1]
    return l_f, cs_f, cc_f, None, wn, t_gt


# ---------------------------------------------------------------------------
# 2b. Coupled-Resonator Shunt-C Bandpass
# ---------------------------------------------------------------------------

def coupled_shunt_c_bandpass(
    approx: Approximation | str,
    n: int,
    r0: float,
    f1: float,
    f2: float,
    *,
    r_load: float | None = None,
    rp_db: float = 0.5,
    target_l_h: float | None = None,
    end_coupled: bool = False,
    swap_end_lc: bool = False,
    balanced: bool = False,
) -> CoupledResonatorResult:
    """Synthesize a Shunt-C Coupled-Resonator Bandpass LC filter.

    All *n* resonators are series LC branches sharing one identical inductor
    ``L_r`` coupled by shunt capacitors, with exact wideband synthesis
    (Orchard–Temes / maximally-flat Darlington + Capacitive T-Norton for
    Chebyshev I and Butterworth; wideband passband-aligned synthesis for
    Bessel / Gaussian / Legendre) so passband edges land accurately on
    ``[f1, f2]``.

    Supports arbitrary unequal terminations ``r_load != r0`` with **zero excess
    mismatch loss** by adding a shunt capacitive impedance-matching end section
    on whichever port(s) exceed the internal resonator impedance ``r_eff``,
    then polishing all capacitors with ``L_r`` strictly fixed.

    * ``end_coupled=False`` (default): when ``R_S = R_L``, resonators 1 and *n*
      connect directly to ``R_S`` and ``R_L`` with ``L_r = L_nat``; when
      ``R_S != R_L``, the lower-impedance port connects directly and the
      higher-impedance port adds one shunt matching capacitor.
    * ``end_coupled=True``: shunt input/output coupling capacitors transform
      ``R_S`` and ``R_L`` down, allowing any realizable user inductor
      ``target_l_h < L_nat`` (defaults to ``0.5 * L_nat`` when omitted),
      wideband-polished with ``L_r`` fixed to keep ``[f1, f2]`` centered.
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)
    r_s = float(r0)
    r_l = r_s if r_load is None else float(r_load)
    if not (math.isfinite(r_l) and r_l > 0.0):
        raise ValueError(f"Load impedance r_load must be positive and finite (got {r_load!r})")
    unequal = abs(r_l - r_s) > 1e-12 * max(r_s, r_l)

    f0 = math.sqrt(f1 * f2)
    bw = f2 - f1
    w0 = _W2PI * f0
    w_fb = bw / f0

    l_norm, c_ser_norm, c_sh_norm, exact_err_db, wn_grid, t_gt_grid = _exact_coupled_shunt_c_norm(
        ap, n, f1, f2, rp_db
    )
    r_min = min(r_s, r_l)
    l_nat = l_norm * r_min / w0
    n_cr = (n + 1) // 2
    n_cc = n // 2

    def _shunt_c_asym_init(l_cand: float) -> tuple[float | None, float | None, list[float], list[float]] | None:
        if not (0.0 < l_cand <= l_nat * (1.0 + 1e-12) and math.isfinite(l_cand)):
            return None
        r_eff = (l_cand / l_nat) * r_min
        if not (math.isfinite(r_eff) and r_eff > 0.0):
            return None
        c_res_sc = [c / (r_eff * w0) for c in c_ser_norm]
        c_cpl_sc = [c / (r_eff * w0) for c in c_sh_norm]
        ce_s: float | None = None
        ce_l: float | None = None
        if r_s > r_eff * (1.0 + 1e-12):
            qs = math.sqrt(r_s / r_eff - 1.0)
            ce_s = qs / (w0 * r_s)
            inv_c0 = (1.0 / c_res_sc[0]) - w0 * r_eff * qs
            if not (math.isfinite(inv_c0) and inv_c0 > 0.0):
                return None
            c_res_sc[0] = 1.0 / inv_c0
        if r_l > r_eff * (1.0 + 1e-12):
            ql = math.sqrt(r_l / r_eff - 1.0)
            ce_l = ql / (w0 * r_l)
            inv_cn = (1.0 / c_res_sc[-1]) - w0 * r_eff * ql
            if not (math.isfinite(inv_cn) and inv_cn > 0.0):
                return None
            c_res_sc[-1] = 1.0 / inv_cn
        return ce_s, ce_l, c_res_sc, c_cpl_sc

    c_end_s: float | None = None
    c_end_l: float | None = None

    if not end_coupled and not unequal:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R0={r_s:g} Ω (direct-coupled natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        l_bounds = (l_nat, l_nat)
        c_ser_phys = [c / (r_s * w0) for c in c_ser_norm]
        c_sh_phys = [c / (r_s * w0) for c in c_sh_norm]
        max_err_out = exact_err_db
    elif not end_coupled and unequal:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R_S={r_s:g} Ω, R_L={r_l:g} Ω (natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        l_bounds = (l_nat, l_nat)
        init_asym = _shunt_c_asym_init(l_r)
        if init_asym is None:
            raise ValueError(
                f"Coupled-Resonator Shunt-C cannot match R_S={r_s:g} Ω to R_L={r_l:g} Ω at "
                f"fractional bandwidth {w_fb * 100:.1f}% (negative end resonator capacitor). "
                "Enable End-Coupled with smaller L, reduce bandwidth/ratio, or use Classical π/T."
            )
        c_end_s0, c_end_l0, c_res0, c_cpl0 = init_asym
        f_pb = wn_grid * f0
        wts = np.ones_like(f_pb)
        wts[0] = wts[-1] = 15.0
        has_s = c_end_s0 is not None
        has_l = c_end_l0 is not None

        def _make_asym_sh_lad(x: np.ndarray) -> LCLadder:
            vals = np.exp(x)
            pos = 0
            el_list: list[LCElement] = []
            if has_s:
                el_list.append(LCElement("C_shunt", float(vals[pos])))
                pos += 1
            cr = [float(v) for v in vals[pos : pos + n]]
            pos += n
            cc = [float(v) for v in vals[pos : pos + (n - 1)]]
            pos += (n - 1)
            for idx_i in range(n):
                el_list.append(LCElement("C_series", cr[idx_i]))
                el_list.append(LCElement("L_series", l_r))
                if idx_i < n - 1:
                    el_list.append(LCElement("C_shunt", cc[idx_i]))
            if has_l:
                el_list.append(LCElement("C_shunt", float(vals[pos])))
            return LCLadder(el_list, r_s, r_l, f0, 2 * n, "bandpass", (f1, f2))

        seed_vec: list[float] = []
        if has_s:
            seed_vec.append(float(c_end_s0))
        seed_vec.extend(c_res0)
        seed_vec.extend(c_cpl0)
        if has_l:
            seed_vec.append(float(c_end_l0))
        x0 = np.log(np.array(seed_vec, dtype=np.float64))

        def _res_asym_sh(x: np.ndarray) -> np.ndarray:
            _, s21 = ladder_s_params(_make_asym_sh_lad(x), f_pb)
            return (np.abs(s21) ** 2 - t_gt_grid) * wts * 1e3

        base_cost = float(np.sum(_res_asym_sh(x0) ** 2))
        c_end_s, c_end_l = c_end_s0, c_end_l0
        c_ser_phys, c_sh_phys = c_res0, c_cpl0
        try:
            sol = least_squares(
                _res_asym_sh,
                x0,
                bounds=(x0 - 1.5, x0 + 1.5),
                method="trf",
                ftol=1e-11,
                xtol=1e-11,
                gtol=1e-11,
                max_nfev=220,
            )
            if float(np.sum(_res_asym_sh(sol.x) ** 2)) < base_cost:
                vals = np.exp(sol.x)
                pos = 0
                if has_s:
                    c_end_s = float(vals[pos])
                    pos += 1
                c_ser_phys = [float(v) for v in vals[pos : pos + n]]
                pos += n
                c_sh_phys = [float(v) for v in vals[pos : pos + (n - 1)]]
                pos += (n - 1)
                if has_l:
                    c_end_l = float(vals[pos])
        except Exception:
            pass
        max_err_out = None
    else:
        l_end_max = l_nat
        l_hi = l_end_max * 0.999

        def _shunt_c_end_init(l_cand: float) -> tuple[float, float, list[float], list[float]] | None:
            if not (0.0 < l_cand < l_end_max):
                return None
            pack = _shunt_c_asym_init(l_cand)
            if pack is None or pack[0] is None or pack[1] is None:
                return None
            return pack[0], pack[1], pack[2], pack[3]

        lo_bad = 0.0
        hi_ok = l_hi
        if _shunt_c_end_init(hi_ok) is None:
            found = False
            for frac in (0.9, 0.75, 0.5, 0.3, 0.15, 0.05):
                if _shunt_c_end_init(l_end_max * frac) is not None:
                    hi_ok = l_end_max * frac
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"Coupled-Resonator Shunt-C (end-coupled) is not realizable at "
                    f"fractional bandwidth {w_fb * 100:.1f}% (negative series capacitor). "
                    "Reduce bandwidth or use Classical / Equal-Inductor BP."
                )
        lo_search, hi_search = lo_bad, hi_ok
        for _ in range(48):
            mid = 0.5 * (lo_search + hi_search)
            if _shunt_c_end_init(mid) is not None:
                hi_search = mid
            else:
                lo_search = mid
        l_lo = hi_search * 1.01
        l_bounds = (l_lo, l_hi)

        if target_l_h is None:
            cand = 0.5 * l_end_max
            l_r = cand if _shunt_c_end_init(cand) is not None else 0.5 * (l_lo + l_hi)
        else:
            l_r = float(target_l_h)
            if not (math.isfinite(l_r) and l_r > 0.0):
                raise ValueError(f"target_l_h must be positive and finite (got {target_l_h!r})")
            if l_r >= l_end_max:
                raise ValueError(
                    f"Shunt-C end-coupled inductance L={l_r:.4g} H must be strictly less than "
                    f"L_max={l_end_max:.4g} H (for larger L, use Series-C End-Coupled)."
                )
            if _shunt_c_end_init(l_r) is None:
                raise ValueError(
                    f"Shunt-C end-coupled inductance L={l_r:.4g} H yields a negative series "
                    f"resonator capacitor; valid range is [{l_lo:.4g}, {l_hi:.4g}] H."
                )

        init_pack = _shunt_c_end_init(l_r)
        assert init_pack is not None
        c_end_s0, c_end_l0, c_res0, c_cpl0 = init_pack

        # Polish capacitors with L_r strictly fixed to eliminate wideband end-coupling shift
        f_pb = wn_grid * f0
        wts = np.ones_like(f_pb)
        wts[0] = wts[-1] = 15.0

        if not unequal:
            def _make_sh_end_lad(x: np.ndarray) -> LCLadder:
                vals = np.exp(x)
                ce = float(vals[0])
                cr_h = [float(v) for v in vals[1 : 1 + n_cr]]
                cc_h = [float(v) for v in vals[1 + n_cr :]]
                cr = cr_h + cr_h[: n - n_cr][::-1]
                cc = cc_h + cc_h[: (n - 1) - n_cc][::-1]
                el_list: list[LCElement] = [LCElement("C_shunt", ce)]
                for idx_i in range(n):
                    el_list.append(LCElement("C_series", cr[idx_i]))
                    el_list.append(LCElement("L_series", l_r))
                    if idx_i < n - 1:
                        el_list.append(LCElement("C_shunt", cc[idx_i]))
                el_list.append(LCElement("C_shunt", ce))
                return LCLadder(el_list, r_s, r_l, f0, 2 * n, "bandpass", (f1, f2))

            x0 = np.log(np.array([c_end_s0] + c_res0[:n_cr] + c_cpl0[:n_cc], dtype=np.float64))

            def _res_end(x: np.ndarray) -> np.ndarray:
                _, s21 = ladder_s_params(_make_sh_end_lad(x), f_pb)
                return (np.abs(s21) ** 2 - t_gt_grid) * wts * 1e3

            base_cost = float(np.sum(_res_end(x0) ** 2))
            c_end_s = c_end_l = c_end_s0
            c_ser_phys = c_res0
            c_sh_phys = c_cpl0
            try:
                sol = least_squares(
                    _res_end,
                    x0,
                    bounds=(x0 - 1.5, x0 + 1.5),
                    method="trf",
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=1e-11,
                    max_nfev=150,
                )
                if float(np.sum(_res_end(sol.x) ** 2)) < base_cost:
                    vals = np.exp(sol.x)
                    c_end_s = c_end_l = float(vals[0])
                    cr_h = [float(v) for v in vals[1 : 1 + n_cr]]
                    cc_h = [float(v) for v in vals[1 + n_cr :]]
                    c_ser_phys = cr_h + cr_h[: n - n_cr][::-1]
                    c_sh_phys = cc_h + cc_h[: (n - 1) - n_cc][::-1]
            except Exception:
                pass
        else:
            def _make_sh_end_asym(x: np.ndarray) -> LCLadder:
                vals = np.exp(x)
                ce_s_v = float(vals[0])
                cr = [float(v) for v in vals[1 : 1 + n]]
                cc = [float(v) for v in vals[1 + n : 2 * n]]
                ce_l_v = float(vals[2 * n])
                el_list: list[LCElement] = [LCElement("C_shunt", ce_s_v)]
                for idx_i in range(n):
                    el_list.append(LCElement("C_series", cr[idx_i]))
                    el_list.append(LCElement("L_series", l_r))
                    if idx_i < n - 1:
                        el_list.append(LCElement("C_shunt", cc[idx_i]))
                el_list.append(LCElement("C_shunt", ce_l_v))
                return LCLadder(el_list, r_s, r_l, f0, 2 * n, "bandpass", (f1, f2))

            x0 = np.log(np.array([c_end_s0] + c_res0 + c_cpl0 + [c_end_l0], dtype=np.float64))

            def _res_end_asym(x: np.ndarray) -> np.ndarray:
                _, s21 = ladder_s_params(_make_sh_end_asym(x), f_pb)
                return (np.abs(s21) ** 2 - t_gt_grid) * wts * 1e3

            base_cost = float(np.sum(_res_end_asym(x0) ** 2))
            c_end_s, c_end_l = c_end_s0, c_end_l0
            c_ser_phys, c_sh_phys = c_res0, c_cpl0
            try:
                sol = least_squares(
                    _res_end_asym,
                    x0,
                    bounds=(x0 - 1.5, x0 + 1.5),
                    method="trf",
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=1e-11,
                    max_nfev=220,
                )
                if float(np.sum(_res_end_asym(sol.x) ** 2)) < base_cost:
                    vals = np.exp(sol.x)
                    c_end_s = float(vals[0])
                    c_ser_phys = [float(v) for v in vals[1 : 1 + n]]
                    c_sh_phys = [float(v) for v in vals[1 + n : 2 * n]]
                    c_end_l = float(vals[2 * n])
            except Exception:
                pass
        max_err_out = None

    els: list[LCElement] = []
    if c_end_s is not None:
        els.append(LCElement("C_shunt", c_end_s))
    res_freqs: list[float] = []
    for i in range(n):
        c_i = c_ser_phys[i]
        res_freqs.append(1.0 / (_W2PI * math.sqrt(l_r * c_i)))
        is_end = (i == 0 or i == n - 1)
        if swap_end_lc and is_end:
            els.append(LCElement("L_series", l_r))
            els.append(LCElement("C_series", c_i))
        else:
            els.append(LCElement("C_series", c_i))
            els.append(LCElement("L_series", l_r))
        if i < n - 1:
            els.append(LCElement("C_shunt", c_sh_phys[i]))
    if c_end_l is not None:
        els.append(LCElement("C_shunt", c_end_l))

    lad = LCLadder(
        els,
        r_source=r_s,
        r_load=r_l,
        cutoff_hz=f0,
        order=2 * n,
        response="bandpass",
        band=(f1, f2),
        balanced=bool(balanced),
        approx=_approx_display_name(ap),
    )
    if max_err_out is None:
        _, s21_chk = ladder_s_params(lad, wn_grid * f0)
        got_db = 10.0 * np.log10(np.maximum(np.abs(s21_chk) ** 2, 1e-30))
        tgt_db = 10.0 * np.log10(np.maximum(t_gt_grid, 1e-30))
        max_err_out = float(np.max(np.abs(got_db - tgt_db)))
    return CoupledResonatorResult(
        ladder=lad,
        coupling_kind="shunt_c",
        resonator_l_h=l_r,
        natural_l_h=l_nat,
        l_bounds_h=l_bounds,
        resonator_freqs_hz=tuple(res_freqs),
        end_coupled=bool(end_coupled or unequal),
        swap_end_lc=bool(swap_end_lc),
        max_error_db=max_err_out,
    )


# ---------------------------------------------------------------------------
# 3. Coupled-Resonator Series-C Bandpass (Exact Frequency-Inversion Dual)
# ---------------------------------------------------------------------------

def coupled_series_c_bandpass(
    approx: Approximation | str,
    n: int,
    r0: float,
    f1: float,
    f2: float,
    *,
    r_load: float | None = None,
    rp_db: float = 0.5,
    target_l_h: float | None = None,
    end_coupled: bool = False,
    swap_end_lc: bool = False,
    balanced: bool = False,
) -> CoupledResonatorResult:
    """Synthesize a Series-C (Top-C) Coupled-Resonator Bandpass LC filter.

    Exact ``s → 1/s`` frequency-inversion & impedance dual of
    :func:`coupled_shunt_c_bandpass`: all *n* resonators are parallel shunt LC
    tanks sharing one identical inductor ``L_r`` coupled by series capacitors
    (``n_dc = 2n - 1, n_inf = 1``), eliminating the narrowband J-inverter
    upward frequency shift at arbitrary fractional bandwidths.

    Supports arbitrary unequal terminations ``r_load != r0`` with **zero excess
    mismatch loss** via series capacitive end-coupling on whichever port(s) are
    below the internal resonator impedance ``r_eff``.

    * ``end_coupled=False``: when ``R_S = R_L``, direct termination fixes
      ``L_r = L_nat``; when ``R_S != R_L``, the higher-impedance port connects
      directly and the lower-impedance port adds one series matching capacitor.
    * ``end_coupled=True``: series input/output coupling capacitors step up
      impedance, allowing any realizable larger RF inductor ``target_l_h > L_nat``
      (defaults to ``3.0 * L_nat`` when omitted), wideband-polished with ``L_r``
      fixed to keep ``[f1, f2]`` centered.
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)
    r_s = float(r0)
    r_l = r_s if r_load is None else float(r_load)
    if not (math.isfinite(r_l) and r_l > 0.0):
        raise ValueError(f"Load impedance r_load must be positive and finite (got {r_load!r})")
    unequal = abs(r_l - r_s) > 1e-12 * max(r_s, r_l)

    f0 = math.sqrt(f1 * f2)
    bw = f2 - f1
    w0 = _W2PI * f0
    w_fb = bw / f0

    # Exact s -> 1/s & Z <-> Y duality from normalized Shunt-C solution:
    #   L_shunt_norm = 1 / L_series_norm
    #   C_shunt_norm = 1 / C_series_norm
    #   C_series_cpl = 1 / C_shunt_cpl
    l_sh_norm, c_ser_sh_norm, c_cpl_sh_norm, exact_err_db, wn_sh_grid, t_gt_sh_grid = _exact_coupled_shunt_c_norm(
        ap, n, f1, f2, rp_db
    )
    l_norm = 1.0 / l_sh_norm
    c_sh_norm = [1.0 / c for c in c_ser_sh_norm]
    c_cpl_norm = [1.0 / c for c in c_cpl_sh_norm]

    # Frequency-inverted grid wn_se = 1 / wn_sh maps [w1, w2] -> [w2, w1]
    wn_se_grid = (1.0 / wn_sh_grid)[::-1]
    t_gt_se_grid = t_gt_sh_grid[::-1]

    r_max = max(r_s, r_l)
    l_nat = l_norm * r_max / w0
    n_cr = (n + 1) // 2
    n_cc = n // 2

    def _series_c_asym_init(l_cand: float) -> tuple[float | None, float | None, list[float], list[float]] | None:
        if not (l_cand >= l_nat * (1.0 - 1e-12) and math.isfinite(l_cand)):
            return None
        r_eff = (l_cand / l_nat) * r_max
        if not (math.isfinite(r_eff) and r_eff > 0.0):
            return None
        c_res_sc = [c / (r_eff * w0) for c in c_sh_norm]
        c_cpl_sc = [c / (r_eff * w0) for c in c_cpl_norm]
        ce_s: float | None = None
        ce_l: float | None = None
        if r_s < r_eff * (1.0 - 1e-12):
            qs = math.sqrt(r_eff / r_s - 1.0)
            ce_s = 1.0 / (w0 * r_s * qs)
            c0 = c_res_sc[0] - qs / (w0 * r_eff)
            if not (math.isfinite(c0) and c0 > 0.0):
                return None
            c_res_sc[0] = c0
        if r_l < r_eff * (1.0 - 1e-12):
            ql = math.sqrt(r_eff / r_l - 1.0)
            ce_l = 1.0 / (w0 * r_l * ql)
            cn = c_res_sc[-1] - ql / (w0 * r_eff)
            if not (math.isfinite(cn) and cn > 0.0):
                return None
            c_res_sc[-1] = cn
        return ce_s, ce_l, c_res_sc, c_cpl_sc

    c_end_s: float | None = None
    c_end_l: float | None = None

    if not end_coupled and not unequal:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R0={r_s:g} Ω (direct-coupled natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        l_bounds = (l_nat, l_nat)
        c_sh_phys = [c / (r_s * w0) for c in c_sh_norm]
        c_cpl_phys = [c / (r_s * w0) for c in c_cpl_norm]
        max_err_out = exact_err_db
    elif not end_coupled and unequal:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R_S={r_s:g} Ω, R_L={r_l:g} Ω (natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        l_bounds = (l_nat, l_nat)
        init_asym = _series_c_asym_init(l_r)
        if init_asym is None:
            raise ValueError(
                f"Coupled-Resonator Series-C cannot match R_S={r_s:g} Ω to R_L={r_l:g} Ω at "
                f"fractional bandwidth {w_fb * 100:.1f}% (negative end shunt capacitor). "
                "Enable End-Coupled with larger L, reduce bandwidth/ratio, or use Classical π/T."
            )
        c_end_s0, c_end_l0, c_res0, c_cpl0 = init_asym
        f_pb = wn_se_grid * f0
        wts = np.ones_like(f_pb)
        wts[0] = wts[-1] = 15.0
        has_s = c_end_s0 is not None
        has_l = c_end_l0 is not None

        def _make_asym_se_lad(x: np.ndarray) -> LCLadder:
            vals = np.exp(x)
            pos = 0
            el_list: list[LCElement] = []
            if has_s:
                el_list.append(LCElement("C_series", float(vals[pos])))
                pos += 1
            cr = [float(v) for v in vals[pos : pos + n]]
            pos += n
            cc = [float(v) for v in vals[pos : pos + (n - 1)]]
            pos += (n - 1)
            for idx_i in range(n):
                el_list.append(LCElement("L_shunt", l_r))
                el_list.append(LCElement("C_shunt", cr[idx_i]))
                if idx_i < n - 1:
                    el_list.append(LCElement("C_series", cc[idx_i]))
            if has_l:
                el_list.append(LCElement("C_series", float(vals[pos])))
            return LCLadder(el_list, r_s, r_l, f0, 2 * n, "bandpass", (f1, f2))

        seed_vec: list[float] = []
        if has_s:
            seed_vec.append(float(c_end_s0))
        seed_vec.extend(c_res0)
        seed_vec.extend(c_cpl0)
        if has_l:
            seed_vec.append(float(c_end_l0))
        x0 = np.log(np.array(seed_vec, dtype=np.float64))

        def _res_asym_se(x: np.ndarray) -> np.ndarray:
            _, s21 = ladder_s_params(_make_asym_se_lad(x), f_pb)
            return (np.abs(s21) ** 2 - t_gt_se_grid) * wts * 1e3

        base_cost = float(np.sum(_res_asym_se(x0) ** 2))
        c_end_s, c_end_l = c_end_s0, c_end_l0
        c_sh_phys, c_cpl_phys = c_res0, c_cpl0
        try:
            sol = least_squares(
                _res_asym_se,
                x0,
                bounds=(x0 - 1.5, x0 + 1.5),
                method="trf",
                ftol=1e-11,
                xtol=1e-11,
                gtol=1e-11,
                max_nfev=220,
            )
            if float(np.sum(_res_asym_se(sol.x) ** 2)) < base_cost:
                vals = np.exp(sol.x)
                pos = 0
                if has_s:
                    c_end_s = float(vals[pos])
                    pos += 1
                c_sh_phys = [float(v) for v in vals[pos : pos + n]]
                pos += n
                c_cpl_phys = [float(v) for v in vals[pos : pos + (n - 1)]]
                pos += (n - 1)
                if has_l:
                    c_end_l = float(vals[pos])
        except Exception:
            pass
        max_err_out = None
    else:
        l_end_min = l_nat

        def _series_c_end_init(l_cand: float) -> tuple[float, float, list[float], list[float]] | None:
            if not (l_cand > l_end_min and math.isfinite(l_cand)):
                return None
            pack = _series_c_asym_init(l_cand)
            if pack is None or pack[0] is None or pack[1] is None:
                return None
            return pack[0], pack[1], pack[2], pack[3]

        lo_ok = l_end_min * 1.02
        if _series_c_end_init(lo_ok) is None:
            found = False
            for mult in (1.1, 1.5, 2.0, 3.0, 5.0, 10.0):
                if _series_c_end_init(l_end_min * mult) is not None:
                    lo_ok = l_end_min * mult
                    found = True
                    break
            if not found:
                raise ValueError(
                    f"Coupled-Resonator Series-C (end-coupled) is not realizable at "
                    f"fractional bandwidth {w_fb * 100:.1f}% (negative shunt capacitor). "
                    "Reduce bandwidth or use Classical / Equal-Inductor BP."
                )
        hi_probe = lo_ok
        while hi_probe < lo_ok * 1e6 and _series_c_end_init(hi_probe * 2.0) is not None:
            hi_probe *= 2.0
        if _series_c_end_init(hi_probe * 2.0) is None:
            lo_s, hi_s = hi_probe, hi_probe * 2.0
            for _ in range(48):
                mid = 0.5 * (lo_s + hi_s)
                if _series_c_end_init(mid) is not None:
                    lo_s = mid
                else:
                    hi_s = mid
            l_hi = lo_s * 0.99
        else:
            l_hi = hi_probe
        l_lo = l_end_min * 1.005
        l_bounds = (l_lo, l_hi)

        if target_l_h is None:
            cand = min(l_end_min * 3.0, 0.5 * (l_lo + l_hi))
            l_r = cand if _series_c_end_init(cand) is not None else lo_ok
        else:
            l_r = float(target_l_h)
            if not (math.isfinite(l_r) and l_r > 0.0):
                raise ValueError(f"target_l_h must be positive and finite (got {target_l_h!r})")
            if l_r <= l_end_min:
                raise ValueError(
                    f"Series-C end-coupled inductance L={l_r:.4g} H must be strictly greater than "
                    f"L_min={l_end_min:.4g} H (for smaller L, use Shunt-C End-Coupled)."
                )
            if _series_c_end_init(l_r) is None:
                raise ValueError(
                    f"Series-C end-coupled inductance L={l_r:.4g} H yields a negative shunt "
                    f"resonator capacitor; valid range is [{l_lo:.4g}, {l_hi:.4g}] H."
                )

        init_pack = _series_c_end_init(l_r)
        assert init_pack is not None
        c_end_s0, c_end_l0, c_res0, c_cpl0 = init_pack

        # Polish capacitors with L_r strictly fixed to eliminate wideband end-coupling shift
        f_pb = wn_se_grid * f0
        wts = np.ones_like(f_pb)
        wts[0] = wts[-1] = 15.0

        if not unequal:
            def _make_se_end_lad(x: np.ndarray) -> LCLadder:
                vals = np.exp(x)
                ce = float(vals[0])
                cr_h = [float(v) for v in vals[1 : 1 + n_cr]]
                cc_h = [float(v) for v in vals[1 + n_cr :]]
                cr = cr_h + cr_h[: n - n_cr][::-1]
                cc = cc_h + cc_h[: (n - 1) - n_cc][::-1]
                el_list: list[LCElement] = [LCElement("C_series", ce)]
                for idx_i in range(n):
                    el_list.append(LCElement("L_shunt", l_r))
                    el_list.append(LCElement("C_shunt", cr[idx_i]))
                    if idx_i < n - 1:
                        el_list.append(LCElement("C_series", cc[idx_i]))
                el_list.append(LCElement("C_series", ce))
                return LCLadder(el_list, r_s, r_l, f0, 2 * n, "bandpass", (f1, f2))

            x0 = np.log(np.array([c_end_s0] + c_res0[:n_cr] + c_cpl0[:n_cc], dtype=np.float64))

            def _res_end_se(x: np.ndarray) -> np.ndarray:
                _, s21 = ladder_s_params(_make_se_end_lad(x), f_pb)
                return (np.abs(s21) ** 2 - t_gt_se_grid) * wts * 1e3

            base_cost = float(np.sum(_res_end_se(x0) ** 2))
            c_end_s = c_end_l = c_end_s0
            c_sh_phys = c_res0
            c_cpl_phys = c_cpl0
            try:
                sol = least_squares(
                    _res_end_se,
                    x0,
                    bounds=(x0 - 1.5, x0 + 1.5),
                    method="trf",
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=1e-11,
                    max_nfev=150,
                )
                if float(np.sum(_res_end_se(sol.x) ** 2)) < base_cost:
                    vals = np.exp(sol.x)
                    c_end_s = c_end_l = float(vals[0])
                    cr_h = [float(v) for v in vals[1 : 1 + n_cr]]
                    cc_h = [float(v) for v in vals[1 + n_cr :]]
                    c_sh_phys = cr_h + cr_h[: n - n_cr][::-1]
                    c_cpl_phys = cc_h + cc_h[: (n - 1) - n_cc][::-1]
            except Exception:
                pass
        else:
            def _make_se_end_asym(x: np.ndarray) -> LCLadder:
                vals = np.exp(x)
                ce_s_v = float(vals[0])
                cr = [float(v) for v in vals[1 : 1 + n]]
                cc = [float(v) for v in vals[1 + n : 2 * n]]
                ce_l_v = float(vals[2 * n])
                el_list: list[LCElement] = [LCElement("C_series", ce_s_v)]
                for idx_i in range(n):
                    el_list.append(LCElement("L_shunt", l_r))
                    el_list.append(LCElement("C_shunt", cr[idx_i]))
                    if idx_i < n - 1:
                        el_list.append(LCElement("C_series", cc[idx_i]))
                el_list.append(LCElement("C_series", ce_l_v))
                return LCLadder(el_list, r_s, r_l, f0, 2 * n, "bandpass", (f1, f2))

            x0 = np.log(np.array([c_end_s0] + c_res0 + c_cpl0 + [c_end_l0], dtype=np.float64))

            def _res_end_se_asym(x: np.ndarray) -> np.ndarray:
                _, s21 = ladder_s_params(_make_se_end_asym(x), f_pb)
                return (np.abs(s21) ** 2 - t_gt_se_grid) * wts * 1e3

            base_cost = float(np.sum(_res_end_se_asym(x0) ** 2))
            c_end_s, c_end_l = c_end_s0, c_end_l0
            c_sh_phys, c_cpl_phys = c_res0, c_cpl0
            try:
                sol = least_squares(
                    _res_end_se_asym,
                    x0,
                    bounds=(x0 - 1.5, x0 + 1.5),
                    method="trf",
                    ftol=1e-11,
                    xtol=1e-11,
                    gtol=1e-11,
                    max_nfev=220,
                )
                if float(np.sum(_res_end_se_asym(sol.x) ** 2)) < base_cost:
                    vals = np.exp(sol.x)
                    c_end_s = float(vals[0])
                    c_sh_phys = [float(v) for v in vals[1 : 1 + n]]
                    c_cpl_phys = [float(v) for v in vals[1 + n : 2 * n]]
                    c_end_l = float(vals[2 * n])
            except Exception:
                pass
        max_err_out = None

    els: list[LCElement] = []
    if c_end_s is not None:
        els.append(LCElement("C_series", c_end_s))
    res_freqs: list[float] = []
    for i in range(n):
        c_sh = c_sh_phys[i]
        res_freqs.append(1.0 / (_W2PI * math.sqrt(l_r * c_sh)))
        is_end = (i == 0 or i == n - 1)
        if swap_end_lc and is_end:
            els.append(LCElement("C_shunt", c_sh))
            els.append(LCElement("L_shunt", l_r))
        else:
            els.append(LCElement("L_shunt", l_r))
            els.append(LCElement("C_shunt", c_sh))
        if i < n - 1:
            els.append(LCElement("C_series", c_cpl_phys[i]))
    if c_end_l is not None:
        els.append(LCElement("C_series", c_end_l))

    lad = LCLadder(
        els,
        r_source=r_s,
        r_load=r_l,
        cutoff_hz=f0,
        order=2 * n,
        response="bandpass",
        band=(f1, f2),
        balanced=bool(balanced),
        approx=_approx_display_name(ap),
    )
    if max_err_out is None:
        _, s21_chk = ladder_s_params(lad, wn_se_grid * f0)
        got_db = 10.0 * np.log10(np.maximum(np.abs(s21_chk) ** 2, 1e-30))
        tgt_db = 10.0 * np.log10(np.maximum(t_gt_se_grid, 1e-30))
        max_err_out = float(np.max(np.abs(got_db - tgt_db)))
    return CoupledResonatorResult(
        ladder=lad,
        coupling_kind="series_c",
        resonator_l_h=l_r,
        natural_l_h=l_nat,
        l_bounds_h=l_bounds,
        resonator_freqs_hz=tuple(res_freqs),
        end_coupled=bool(end_coupled or unequal),
        swap_end_lc=bool(swap_end_lc),
        max_error_db=max_err_out,
    )


# ---------------------------------------------------------------------------
# 4. Exact Equal-Inductor Bandpass (Automated Symmetric Norton Scaling)
# ---------------------------------------------------------------------------

def _coalesce_adjacent_caps(ladder: LCLadder) -> LCLadder:
    """Merge any adjacent lossless C_shunt (parallel) or C_series (series) arms."""
    merged: list[LCElement] = []
    for el in ladder.elements:
        if merged and el.kind == merged[-1].kind and el.r_esr == 0.0 and merged[-1].r_esr == 0.0:
            if el.kind == "C_shunt":
                merged[-1] = LCElement("C_shunt", merged[-1].value + el.value)
                continue
            if el.kind == "C_series":
                c1, c2 = merged[-1].value, el.value
                merged[-1] = LCElement("C_series", (c1 * c2) / (c1 + c2))
                continue
        merged.append(el)
    return _dc_replace(ladder, elements=merged)


def _equal_l_norton_core(
    base_lad: LCLadder,
    ap: Approximation,
    n: int,
    f1: float,
    f2: float,
    verify_tol_db: float,
) -> tuple[LCLadder, float, float]:
    """Run automated capacitive Norton coil equalization on a shunt-first BP ladder."""
    split_els: list[LCElement] = []
    i = 0
    raw = base_lad.elements
    while i < len(raw):
        if i + 1 < len(raw) and {raw[i].kind, raw[i + 1].kind} == {"L_series", "C_series"}:
            l_el = raw[i] if raw[i].kind == "L_series" else raw[i + 1]
            c_el = raw[i + 1] if raw[i].kind == "L_series" else raw[i]
            split_els.extend([
                LCElement("C_series", 2.0 * c_el.value),
                l_el,
                LCElement("C_series", 2.0 * c_el.value),
            ])
            i += 2
        else:
            split_els.append(raw[i])
            i += 1

    cur = _dc_replace(base_lad, elements=split_els, approx=_approx_display_name(ap))
    l_target = next(e.value for e in cur.elements if e.kind == "L_shunt")

    idx = 0
    while idx < len(cur.elements):
        if cur.elements[idx].kind == "C_series":
            nxt_l = next(
                (cur.elements[j].value for j in range(idx + 1, len(cur.elements)) if cur.elements[j].kind.startswith("L")),
                None,
            )
            if nxt_l is not None and abs(nxt_l - l_target) / l_target > 1e-12:
                ratio = math.sqrt(l_target / nxt_l)
                try:
                    nt = norton_transform(cur, idx, ratio, side="load")
                except ValueError as exc:
                    raise ValueError(
                        f"Equal-Inductor Norton BP is not realizable for {ap.value} N={n} "
                        f"at bandwidth {(f2 - f1) / math.sqrt(f1 * f2) * 100:.1f}% "
                        f"(negative shunt capacitor during absorption): {exc}"
                    ) from exc
                cur = nt.ladder
                if not nt.absorbed_ca:
                    idx += 1
        idx += 1

    cur = _coalesce_adjacent_caps(cur)

    all_ls = [e.value for e in cur.elements if e.kind.startswith("L")]
    spread = (max(all_ls) - min(all_ls)) / l_target if all_ls else 0.0
    if spread > 1e-9:
        raise LCSynthesisError(f"Equal-Inductor BP did not equalize all coils (spread={spread:.3e})")

    f_chk = np.geomspace(f1 / 3.0, f2 * 3.0, 260)
    err = float(np.max(np.abs(ladder_gt_db(cur, f_chk) - ladder_gt_db(base_lad, f_chk))))
    if not math.isfinite(err) or err > verify_tol_db:
        raise LCSynthesisError(
            f"Equal-Inductor BP failed ABCD verification (max |ΔG_T|={err:.3e} dB > {verify_tol_db:g} dB)"
        )
    return cur, l_target, err


def equal_inductors_bandpass(
    approx: Approximation | str,
    n: int,
    r0: float,
    f1: float,
    f2: float,
    *,
    r_load: float | None = None,
    rp_db: float = 0.5,
    balanced: bool = False,
    verify_tol_db: float = 1e-8,
) -> CoupledResonatorResult:
    """Exact Equal-Inductor Bandpass ladder via automated capacitive Norton transforms.

    Transforms the classical shunt-first (``"pi"``) bandpass ladder by splitting
    each internal series capacitor into two halves flanking its series inductor
    and applying exact :func:`~filterbench.lc_transforms.norton_transform` steps
    so **every** inductor in the network equals ``L_target = L_1_shunt`` to
    machine precision while preserving the exact bandpass transducer gain
    ``G_T(f)`` (verified ``< 1e-8 dB``).

    When *r_load* is explicitly provided and differs from *r0*, solves for the
    exact underlying prototype load impedance whose post-Norton output port
    matches ``r_load`` (odd orders support arbitrary ``R_L / R_S`` ratios; even
    orders support ratios beyond the fixed shunt-to-series coil step).
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)
    r_s = float(r0)
    if r_load is not None:
        if not (math.isfinite(r_load) and r_load > 0.0):
            raise ValueError(f"r_load must be positive and finite (got {r_load!r})")
        r_l_req = float(r_load)
    else:
        r_l_req = None

    def _run_for_base_rl(r_src: float, rl_base: float | None) -> tuple[LCLadder, float, float]:
        base = allpole_lc_ladder(
            ap, FilterType.BANDPASS, n, r_src, f1,
            r_load=rl_base, cutoff2_hz=f2, rp_db=rp_db, topology="pi", balanced=False,
        )
        return _equal_l_norton_core(base, ap, n, f1, f2, verify_tol_db)

    if r_l_req is None or (n % 2 == 1 and abs(r_l_req - r_s) <= 1e-12 * r_s):
        cur, l_target, err = _run_for_base_rl(r_s, None)
        if math.isclose(cur.r_load, cur.r_source, rel_tol=1e-9, abs_tol=0.0):
            cur = _dc_replace(cur, r_load=cur.r_source)
    else:
        # For even N with r_l_req > r_s, build shunt-first from the high-R port (r_l_req -> r_s) and reverse!
        reverse_ports = (n % 2 == 0 and r_l_req > r_s)
        src_eff = r_l_req if reverse_ports else r_s
        dst_eff = r_s if reverse_ports else r_l_req

        def _eval_rl(rl_b: float) -> tuple[float, tuple[LCLadder, float, float]] | None:
            try:
                pack = _run_for_base_rl(src_eff, rl_b)
                return pack[0].r_load, pack
            except (ValueError, LCSynthesisError):
                return None

        # Bracket dst_eff by scanning log-spaced prototype loads around src_eff
        if n % 2 == 1:
            if dst_eff > src_eff:
                lo_b, hi_b = src_eff, src_eff * 1.1
                hi_pack = _eval_rl(hi_b)
                while hi_pack is not None and hi_pack[0] < dst_eff and hi_b < src_eff * 1e5:
                    lo_b = hi_b
                    hi_b *= 2.0
                    hi_pack = _eval_rl(hi_b)
                lo_pack = _eval_rl(lo_b)
            else:
                hi_b, lo_b = src_eff, src_eff / 1.1
                lo_pack = _eval_rl(lo_b)
                while lo_pack is not None and lo_pack[0] > dst_eff and lo_b > src_eff * 1e-5:
                    hi_b = lo_b
                    lo_b /= 2.0
                    lo_pack = _eval_rl(lo_b)
                hi_pack = _eval_rl(hi_b)
        else:
            # Even N: shunt-first requires rl_b < src_eff (and <= src_eff / r_crit for Cheb-I)
            r_max_b = src_eff
            if ap is Approximation.CHEBYSHEV1:
                r_max_b = src_eff / chebyshev_even_min_r_ratio(rp_db) * 0.999999
            hi_b = r_max_b
            hi_pack = _eval_rl(hi_b)
            lo_b = hi_b * 0.5
            lo_pack = _eval_rl(lo_b)
            while lo_pack is not None and lo_pack[0] > dst_eff and lo_b > src_eff * 1e-6:
                hi_b, hi_pack = lo_b, lo_pack
                lo_b *= 0.25
                lo_pack = _eval_rl(lo_b)

        if lo_pack is None or hi_pack is None or not (
            min(lo_pack[0], hi_pack[0]) <= dst_eff <= max(lo_pack[0], hi_pack[0])
        ):
            raise ValueError(
                f"Equal-Inductor Norton BP for {ap.value} N={n} cannot realize "
                f"R_S={r_s:g} Ω → R_L={r_l_req:g} Ω (fixed shunt-to-series coil ratio "
                "constraint). Use Coupled-Resonator Shunt-C / Series-C BP or Classical π/T."
            )

        best_pack = hi_pack[1]
        log_lo, log_hi = math.log(lo_b), math.log(hi_b)
        val_lo = lo_pack[0]
        for _ in range(48):
            mid = math.exp(0.5 * (log_lo + log_hi))
            mp = _eval_rl(mid)
            if mp is None:
                break
            val_m, best_pack = mp
            if abs(val_m - dst_eff) <= 1e-10 * dst_eff:
                break
            if (val_m < dst_eff) == (val_lo < dst_eff):
                log_lo = math.log(mid)
                val_lo = val_m
            else:
                log_hi = math.log(mid)

        cur, l_target, err = best_pack
        if abs(cur.r_load - dst_eff) > 1e-4 * dst_eff:
            raise ValueError(
                f"Equal-Inductor Norton BP could not match R_L={r_l_req:g} Ω "
                f"(nearest realizable {cur.r_load:.4g} Ω)."
            )
        if reverse_ports:
            cur = _dc_replace(
                cur,
                elements=list(reversed(cur.elements)),
                r_source=r_s,
                r_load=r_l_req,
            )
        else:
            cur = _dc_replace(cur, r_source=r_s, r_load=r_l_req)

    all_ls = [e.value for e in cur.elements if e.kind.startswith("L")]
    cur = to_balanced_ladder(cur, balanced)
    return CoupledResonatorResult(
        ladder=cur,
        coupling_kind="equal_l",
        resonator_l_h=l_target,
        natural_l_h=l_target,
        l_bounds_h=(l_target, l_target),
        resonator_freqs_hz=tuple([cur.cutoff_hz] * len(all_ls)),
        end_coupled=False,
        swap_end_lc=False,
        max_error_db=err,
    )
