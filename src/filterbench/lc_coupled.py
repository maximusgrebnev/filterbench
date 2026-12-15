"""Coupled-resonator bandpass, equal-inductor Norton BP, and all-pole Darlington LC ladders.

Implements Phase-2 RF bandpass & differential synthesis topologies:

1. **All-Pole Doubly-Terminated Prototypes** (:func:`allpole_doubly_terminated_g`,
   :func:`allpole_lc_ladder`):
   Closed-form ``g``-values for Butterworth & Chebyshev Type-I, plus exact
   Darlington spectral factorization + Cauer-I continued-fraction extraction
   for **Bessel, Gaussian, and Legendre (Optimum-L)** — verified by re-analyzing
   the extracted ladder through the ABCD engine against ``analyze(proto)``.

2. **Coupled-Resonator Shunt-C Bandpass** (:func:`coupled_shunt_c_bandpass`):
   Identical-inductor series LC resonators coupled by shunt-capacitor
   K-inverters (Matthaei–Young–Jones §8.02, Zverev Ch. 7, Commercial Filter CAD
   "Coupled Resonator Shunt C"), with optional capacitive end coupling
   (``end_coupled=True`` enabling arbitrary realizable common inductance
   ``target_l_h``) and ``swap_end_lc``.

3. **Coupled-Resonator Series-C Bandpass** (:func:`coupled_series_c_bandpass`):
   Exact J-inverter dual: identical-inductor parallel shunt LC resonators
   coupled by series capacitors ("top-C coupled bandpass"), with optional
   series capacitive end coupling (``end_coupled=True`` enabling arbitrary
   larger practical RF inductors ``target_l_h > L_min``).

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

from .core.prototype import design_prototype
from .core.response import analyze
from .core.spec import Approximation, FilterSpec, FilterType
from .lc import (
    LCElement,
    LCLadder,
    butterworth_g,
    ladder_gt_db,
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
            extra.append(f"exact |ΔG_T|={self.max_error_db:.2e} dB")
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


def allpole_lc_ladder(
    approx: Approximation | str,
    ftype: FilterType | str,
    n: int,
    r0: float,
    fc_hz: float,
    *,
    cutoff2_hz: float | None = None,
    rp_db: float = 0.5,
    topology: str = "pi",
    balanced: bool = False,
) -> LCLadder:
    """Synthesize an exact doubly-terminated LC ladder for any all-pole family.

    Covers Butterworth, Chebyshev-I, Bessel, Gaussian, and Legendre across
    Lowpass, Highpass, Bandpass, and Bandstop in both ``"pi"`` (shunt-1st)
    and ``"t"`` (series-1st) exact dual forms.
    """
    ap = _coerce_approx(approx)
    ft = ftype if isinstance(ftype, FilterType) else FilterType(str(ftype).lower())
    if topology not in ("pi", "t"):
        raise ValueError(f"topology must be 'pi' or 't' (got {topology!r})")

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

    # Bessel, Gaussian, Legendre via verified Darlington g-values
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc_hz) and fc_hz > 0.0):
        raise ValueError("r0 and fc_hz must be positive and finite")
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
        r_load = r0 / rl if shunt_first else r0 * rl
        return LCLadder(els, float(r0), float(r_load), float(fc_hz), int(n), ft.value, balanced=bool(balanced))

    if cutoff2_hz is None:
        raise ValueError(f"{ft.value} requires cutoff2_hz")
    proto_els = [
        LCElement("C_shunt", float(gk) / r0) if ((k % 2 == 1) if shunt_first else (k % 2 == 0))
        else LCElement("L_series", float(gk) * r0)
        for k, gk in enumerate(g, start=1)
    ]
    r_load = (r0 / rl) if shunt_first else (r0 * rl)
    proto_lad = LCLadder(proto_els, float(r0), float(r_load), 1.0 / _W2PI, int(n), "lowpass")
    lad = band_transform(proto_lad, float(fc_hz), float(cutoff2_hz), ft.value)
    return to_balanced_ladder(lad, balanced)


# ---------------------------------------------------------------------------
# 2. Coupled-Resonator Shunt-C Bandpass (K-inverter coupled series LC)
# ---------------------------------------------------------------------------

def coupled_shunt_c_bandpass(
    approx: Approximation | str,
    n: int,
    r0: float,
    f1: float,
    f2: float,
    *,
    rp_db: float = 0.5,
    target_l_h: float | None = None,
    end_coupled: bool = False,
    swap_end_lc: bool = False,
    balanced: bool = False,
) -> CoupledResonatorResult:
    """Synthesize a Shunt-C Coupled-Resonator Bandpass LC filter.

    All *n* resonators are series LC branches sharing one identical inductor
    ``L_r`` coupled by shunt capacitors (K-inverters), matching Commercial Filter CAD'
    *Coupled Resonator Shunt C* topology.

    * ``end_coupled=False`` (default): resonators 1 and *n* connect directly to
      ``R_S`` and ``R_L``; the common inductor is fixed at
      ``L_nat = g0·g1·R0 / (w0·w)`` where ``w = (f2 - f1) / sqrt(f1·f2)``.
    * ``end_coupled=True``: shunt input/output coupling capacitors transform
      ``R_S`` and ``R_L`` down, allowing any realizable user inductor
      ``target_l_h < L_max`` (defaults to ``0.5 * L_max`` when omitted).
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)
    g, rl = allpole_doubly_terminated_g(ap, n, rp_db=rp_db)
    g0, gn1 = 1.0, float(rl)

    f0 = math.sqrt(f1 * f2)
    bw = f2 - f1
    w0 = _W2PI * f0
    w_fb = bw / f0

    l_nat = (g0 * float(g[0]) * r0) / (w0 * w_fb)
    l_end_max = (min(g0 * float(g[0]), float(g[-1]) * gn1) * r0) / (w0 * w_fb)

    if not end_coupled:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R0={r0:g} Ω (direct-coupled natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        r_load = r0 * (g0 * float(g[0])) / (float(g[-1]) * gn1)
        l_bounds = (l_nat, l_nat)
    else:
        r_load = r0
        # Compute safe upper bound strictly below l_end_max
        l_hi = l_end_max * 0.999
        # Check minimum realizable L_r (where end-resonator 1/C_1 > 0)
        # 1/C_1 = w0^2 L_r - w0*Reff_s*sqrt(R0/Reff_s - 1) - w0*K_12
        # Let's bracket minimum L_r via quick bisection if needed.
        def _shunt_c_valid(l_cand: float) -> bool:
            if not (0.0 < l_cand < l_end_max):
                return False
            xr = w0 * l_cand
            c0 = 1.0 / (w0 * xr)
            reff_s = w_fb * xr / (g0 * float(g[0]))
            reff_l = w_fb * xr / (float(g[-1]) * gn1)
            if reff_s >= r0 or reff_l >= r_load:
                return False
            inv_ce_l = w0 * reff_s * math.sqrt(r0 / reff_s - 1.0)
            inv_ce_r = w0 * reff_l * math.sqrt(r_load / reff_l - 1.0)
            inv_cc = [w0 * (w_fb * xr / math.sqrt(float(g[i]) * float(g[i + 1]))) for i in range(n - 1)]
            for idx in range(n):
                sub = (inv_ce_l if idx == 0 else inv_cc[idx - 1]) + (inv_ce_r if idx == n - 1 else inv_cc[idx])
                if (1.0 / c0) - sub <= 0.0:
                    return False
            return True

        # Find lower bound by halving then bisecting
        lo_bad = 0.0
        hi_ok = l_hi
        if not _shunt_c_valid(hi_ok):
            # Try scanning down to find a valid point
            found = False
            for frac in (0.9, 0.75, 0.5, 0.3, 0.15, 0.05):
                if _shunt_c_valid(l_end_max * frac):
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
            if _shunt_c_valid(mid):
                hi_search = mid
            else:
                lo_search = mid
        l_lo = hi_search * 1.01
        l_bounds = (l_lo, l_hi)

        if target_l_h is None:
            # Pick a comfortable practical inductance inside (l_lo, l_hi)
            cand = 0.5 * l_end_max
            l_r = cand if _shunt_c_valid(cand) else 0.5 * (l_lo + l_hi)
        else:
            l_r = float(target_l_h)
            if not (math.isfinite(l_r) and l_r > 0.0):
                raise ValueError(f"target_l_h must be positive and finite (got {target_l_h!r})")
            if l_r >= l_end_max:
                raise ValueError(
                    f"Shunt-C end-coupled inductance L={l_r:.4g} H must be strictly less than "
                    f"L_max={l_end_max:.4g} H (for larger L, use Series-C End-Coupled)."
                )
            if not _shunt_c_valid(l_r):
                raise ValueError(
                    f"Shunt-C end-coupled inductance L={l_r:.4g} H yields a negative series "
                    f"resonator capacitor; valid range is [{l_lo:.4g}, {l_hi:.4g}] H."
                )

    x_r = w0 * l_r
    c0 = 1.0 / (w0 * x_r)
    c_cpl = [1.0 / (w0 * (w_fb * x_r / math.sqrt(float(g[i]) * float(g[i + 1])))) for i in range(n - 1)]

    els: list[LCElement] = []
    inv_ce_left = 0.0
    inv_ce_right = 0.0
    c_end_out: float | None = None

    if end_coupled:
        reff_s = w_fb * x_r / (g0 * float(g[0]))
        reff_l = w_fb * x_r / (float(g[-1]) * gn1)
        c_in = math.sqrt(r0 / reff_s - 1.0) / (w0 * r0)
        c_end_out = math.sqrt(r_load / reff_l - 1.0) / (w0 * r_load)
        inv_ce_left = w0 * reff_s * math.sqrt(r0 / reff_s - 1.0)
        inv_ce_right = w0 * reff_l * math.sqrt(r_load / reff_l - 1.0)
        els.append(LCElement("C_shunt", c_in))

    res_freqs: list[float] = []
    for i in range(n):
        sub = (inv_ce_left if i == 0 else 1.0 / c_cpl[i - 1]) + (inv_ce_right if i == n - 1 else 1.0 / c_cpl[i])
        inv_c_i = (1.0 / c0) - sub
        if inv_c_i <= 0.0:
            raise ValueError(
                f"Coupled-Resonator Shunt-C cannot realize resonator {i + 1} at "
                f"fractional bandwidth {w_fb * 100:.1f}% (negative series capacitor). "
                "Reduce fractional bandwidth or use Classical / Equal-Inductor BP."
            )
        c_i = 1.0 / inv_c_i
        res_freqs.append(1.0 / (_W2PI * math.sqrt(l_r * c_i)))
        is_end = (i == 0 or i == n - 1)
        if swap_end_lc and is_end:
            els.append(LCElement("L_series", l_r))
            els.append(LCElement("C_series", c_i))
        else:
            els.append(LCElement("C_series", c_i))
            els.append(LCElement("L_series", l_r))
        if i < n - 1:
            els.append(LCElement("C_shunt", c_cpl[i]))

    if end_coupled and c_end_out is not None:
        els.append(LCElement("C_shunt", c_end_out))

    lad = LCLadder(
        els,
        r_source=r0,
        r_load=r_load,
        cutoff_hz=f0,
        order=2 * n,
        response="bandpass",
        band=(f1, f2),
        balanced=bool(balanced),
    )
    return CoupledResonatorResult(
        ladder=lad,
        coupling_kind="shunt_c",
        resonator_l_h=l_r,
        natural_l_h=l_nat,
        l_bounds_h=l_bounds,
        resonator_freqs_hz=tuple(res_freqs),
        end_coupled=bool(end_coupled),
        swap_end_lc=bool(swap_end_lc),
    )


# ---------------------------------------------------------------------------
# 3. Coupled-Resonator Series-C Bandpass (J-inverter coupled shunt LC tanks)
# ---------------------------------------------------------------------------

def coupled_series_c_bandpass(
    approx: Approximation | str,
    n: int,
    r0: float,
    f1: float,
    f2: float,
    *,
    rp_db: float = 0.5,
    target_l_h: float | None = None,
    end_coupled: bool = False,
    swap_end_lc: bool = False,
    balanced: bool = False,
) -> CoupledResonatorResult:
    """Synthesize a Series-C (Top-C) Coupled-Resonator Bandpass LC filter.

    Exact J-inverter dual of :func:`coupled_shunt_c_bandpass`: all *n*
    resonators are parallel shunt LC tanks sharing one identical inductor
    ``L_r`` coupled by series capacitors, matching Commercial Filter CAD'
    *Coupled Resonator Series C* topology.

    * ``end_coupled=False``: direct termination fixes ``L_nat = w·R0 / (w0·g0·g1)``.
    * ``end_coupled=True``: series input/output coupling capacitors step up
      impedance, allowing any realizable larger RF inductor ``target_l_h > L_min``
      (defaults to ``3.0 * L_min`` when omitted).
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)
    g, rl = allpole_doubly_terminated_g(ap, n, rp_db=rp_db)
    g0, gn1 = 1.0, float(rl)

    f0 = math.sqrt(f1 * f2)
    bw = f2 - f1
    w0 = _W2PI * f0
    w_fb = bw / f0

    l_nat = (w_fb * r0) / (w0 * g0 * float(g[0]))
    l_end_min = (w_fb * r0) / (w0 * min(g0 * float(g[0]), float(g[-1]) * gn1))

    if not end_coupled:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R0={r0:g} Ω (direct-coupled natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        r_load = r0 * (float(g[-1]) * gn1) / (g0 * float(g[0]))
        l_bounds = (l_nat, l_nat)
    else:
        r_load = r0

        def _series_c_valid(l_cand: float) -> bool:
            if not (l_cand > l_end_min and math.isfinite(l_cand)):
                return False
            br = 1.0 / (w0 * l_cand)
            c0 = br / w0
            j01 = math.sqrt((1.0 / r0) * w_fb * br / (g0 * float(g[0])))
            jn = math.sqrt((1.0 / r_load) * w_fb * br / (float(g[-1]) * gn1))
            if j01 * r0 >= 1.0 or jn * r_load >= 1.0:
                return False
            c01 = j01 / (w0 * math.sqrt(1.0 - (j01 * r0) ** 2))
            cn = jn / (w0 * math.sqrt(1.0 - (jn * r_load) ** 2))
            ce_l = c01 / (1.0 + (w0 * c01 * r0) ** 2)
            ce_r = cn / (1.0 + (w0 * cn * r_load) ** 2)
            cc = [(w_fb * br / math.sqrt(float(g[i]) * float(g[i + 1]))) / w0 for i in range(n - 1)]
            for idx in range(n):
                sub = (ce_l if idx == 0 else cc[idx - 1]) + (ce_r if idx == n - 1 else cc[idx])
                if c0 - sub <= 0.0:
                    return False
            return True

        # Find exact upper realizable bound (at large L_r, ce_l ~ C0*sqrt(...) eventually exceeds C0)
        lo_ok = l_end_min * 1.02
        if not _series_c_valid(lo_ok):
            found = False
            for mult in (1.1, 1.5, 2.0, 3.0, 5.0, 10.0):
                if _series_c_valid(l_end_min * mult):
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
        while hi_probe < lo_ok * 1e6 and _series_c_valid(hi_probe * 2.0):
            hi_probe *= 2.0
        if not _series_c_valid(hi_probe * 2.0):
            lo_s, hi_s = hi_probe, hi_probe * 2.0
            for _ in range(48):
                mid = 0.5 * (lo_s + hi_s)
                if _series_c_valid(mid):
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
            l_r = cand if _series_c_valid(cand) else lo_ok
        else:
            l_r = float(target_l_h)
            if not (math.isfinite(l_r) and l_r > 0.0):
                raise ValueError(f"target_l_h must be positive and finite (got {target_l_h!r})")
            if l_r <= l_end_min:
                raise ValueError(
                    f"Series-C end-coupled inductance L={l_r:.4g} H must be strictly greater than "
                    f"L_min={l_end_min:.4g} H (for smaller L, use Shunt-C End-Coupled)."
                )
            if not _series_c_valid(l_r):
                raise ValueError(
                    f"Series-C end-coupled inductance L={l_r:.4g} H yields a negative shunt "
                    f"resonator capacitor; valid range is [{l_lo:.4g}, {l_hi:.4g}] H."
                )

    b_r = 1.0 / (w0 * l_r)
    c0 = b_r / w0
    c_cpl = [(w_fb * b_r / math.sqrt(float(g[i]) * float(g[i + 1]))) / w0 for i in range(n - 1)]

    els: list[LCElement] = []
    ce_left = 0.0
    ce_right = 0.0
    c_end_out: float | None = None

    if end_coupled:
        j01 = math.sqrt((1.0 / r0) * w_fb * b_r / (g0 * float(g[0])))
        jn = math.sqrt((1.0 / r_load) * w_fb * b_r / (float(g[-1]) * gn1))
        c01 = j01 / (w0 * math.sqrt(1.0 - (j01 * r0) ** 2))
        c_end_out = jn / (w0 * math.sqrt(1.0 - (jn * r_load) ** 2))
        ce_left = c01 / (1.0 + (w0 * c01 * r0) ** 2)
        ce_right = c_end_out / (1.0 + (w0 * c_end_out * r_load) ** 2)
        els.append(LCElement("C_series", c01))

    res_freqs: list[float] = []
    for i in range(n):
        c_sub = (ce_left if i == 0 else c_cpl[i - 1]) + (ce_right if i == n - 1 else c_cpl[i])
        c_sh = c0 - c_sub
        if c_sh <= 0.0:
            raise ValueError(
                f"Coupled-Resonator Series-C cannot realize resonator {i + 1} at "
                f"fractional bandwidth {w_fb * 100:.1f}% (negative shunt capacitor). "
                "Reduce fractional bandwidth or use Classical / Equal-Inductor BP."
            )
        res_freqs.append(1.0 / (_W2PI * math.sqrt(l_r * c_sh)))
        is_end = (i == 0 or i == n - 1)
        if swap_end_lc and is_end:
            els.append(LCElement("C_shunt", c_sh))
            els.append(LCElement("L_shunt", l_r))
        else:
            els.append(LCElement("L_shunt", l_r))
            els.append(LCElement("C_shunt", c_sh))
        if i < n - 1:
            els.append(LCElement("C_series", c_cpl[i]))

    if end_coupled and c_end_out is not None:
        els.append(LCElement("C_series", c_end_out))

    lad = LCLadder(
        els,
        r_source=r0,
        r_load=r_load,
        cutoff_hz=f0,
        order=2 * n,
        response="bandpass",
        band=(f1, f2),
        balanced=bool(balanced),
    )
    return CoupledResonatorResult(
        ladder=lad,
        coupling_kind="series_c",
        resonator_l_h=l_r,
        natural_l_h=l_nat,
        l_bounds_h=l_bounds,
        resonator_freqs_hz=tuple(res_freqs),
        end_coupled=bool(end_coupled),
        swap_end_lc=bool(swap_end_lc),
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


def equal_inductors_bandpass(
    approx: Approximation | str,
    n: int,
    r0: float,
    f1: float,
    f2: float,
    *,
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

    For odd orders of symmetric families (Butterworth, Chebyshev-I), both port
    terminations remain exactly ``R_S = R_L = R0``.
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)
    base_lad = allpole_lc_ladder(
        ap, FilterType.BANDPASS, n, r0, f1, cutoff2_hz=f2, rp_db=rp_db, topology="pi", balanced=False
    )

    # Split each (L_series, C_series) series resonator into (2*C, L_series, 2*C)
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

    cur = LCLadder(
        split_els,
        base_lad.r_source,
        base_lad.r_load,
        base_lad.cutoff_hz,
        base_lad.order,
        base_lad.response,
        band=base_lad.band,
    )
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
                # Advance idx past any inserted left-side shunt cap so we stay on the transformed C_series
                if not nt.absorbed_ca:
                    idx += 1
        idx += 1

    cur = _coalesce_adjacent_caps(cur)

    # Verification gate: identical inductors + exact G_T match!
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
