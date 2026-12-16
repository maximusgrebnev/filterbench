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
    ``[f1, f2]`` at any fractional bandwidth with ``R_S = R_L = r0``.

    * ``end_coupled=False`` (default): resonators 1 and *n* connect directly to
      ``R_S`` and ``R_L``; the common inductor is the exact natural value
      ``L_nat``.
    * ``end_coupled=True``: shunt input/output coupling capacitors transform
      ``R_S`` and ``R_L`` down, allowing any realizable user inductor
      ``target_l_h < L_nat`` (defaults to ``0.5 * L_nat`` when omitted),
      wideband-polished with ``L_r`` fixed to keep ``[f1, f2]`` centered.
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)

    f0 = math.sqrt(f1 * f2)
    bw = f2 - f1
    w0 = _W2PI * f0
    w_fb = bw / f0

    l_norm, c_ser_norm, c_sh_norm, exact_err_db, wn_grid, t_gt_grid = _exact_coupled_shunt_c_norm(
        ap, n, f1, f2, rp_db
    )
    l_nat = l_norm * r0 / w0
    r_load = r0
    n_cr = (n + 1) // 2
    n_cc = n // 2

    if not end_coupled:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R0={r0:g} Ω (direct-coupled natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        l_bounds = (l_nat, l_nat)
        c_ser_phys = [c / (r0 * w0) for c in c_ser_norm]
        c_sh_phys = [c / (r0 * w0) for c in c_sh_norm]
        c_end_phys: float | None = None
        max_err_out = exact_err_db
    else:
        l_end_max = l_nat
        l_hi = l_end_max * 0.999

        def _shunt_c_end_init(l_cand: float) -> tuple[float, list[float], list[float]] | None:
            if not (0.0 < l_cand < l_end_max):
                return None
            k_sc = l_cand / l_nat
            r_eff = k_sc * r0
            if r_eff >= r0 or r_eff <= 0.0:
                return None
            q_end = math.sqrt(r0 / r_eff - 1.0)
            c_end = q_end / (w0 * r0)
            inv_ce = w0 * r_eff * q_end
            c_res_sc = [c / (r_eff * w0) for c in c_ser_norm]
            c_cpl_sc = [c / (r_eff * w0) for c in c_sh_norm]
            inv_c1 = (1.0 / c_res_sc[0]) - inv_ce
            if not (math.isfinite(inv_c1) and inv_c1 > 0.0):
                return None
            c_res_sc[0] = 1.0 / inv_c1
            c_res_sc[-1] = c_res_sc[0]
            return c_end, c_res_sc, c_cpl_sc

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
        c_end0, c_res0, c_cpl0 = init_pack

        # Polish capacitors with L_r strictly fixed to eliminate wideband end-coupling shift
        f_pb = wn_grid * f0
        wts = np.ones_like(f_pb)
        wts[0] = wts[-1] = 15.0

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
            return LCLadder(el_list, r0, r_load, f0, 2 * n, "bandpass", (f1, f2))

        x0 = np.log(np.array([c_end0] + c_res0[:n_cr] + c_cpl0[:n_cc], dtype=np.float64))

        def _res_end(x: np.ndarray) -> np.ndarray:
            _, s21 = ladder_s_params(_make_sh_end_lad(x), f_pb)
            return (np.abs(s21) ** 2 - t_gt_grid) * wts * 1e3

        base_cost = float(np.sum(_res_end(x0) ** 2))
        c_end_phys = c_end0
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
                c_end_phys = float(vals[0])
                cr_h = [float(v) for v in vals[1 : 1 + n_cr]]
                cc_h = [float(v) for v in vals[1 + n_cr :]]
                c_ser_phys = cr_h + cr_h[: n - n_cr][::-1]
                c_sh_phys = cc_h + cc_h[: (n - 1) - n_cc][::-1]
        except Exception:
            pass
        max_err_out = None

    els: list[LCElement] = []
    if c_end_phys is not None:
        els.append(LCElement("C_shunt", c_end_phys))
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
    if c_end_phys is not None:
        els.append(LCElement("C_shunt", c_end_phys))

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

    * ``end_coupled=False``: direct termination fixes ``L_r = L_nat`` with
      ``R_S = R_L = r0``.
    * ``end_coupled=True``: series input/output coupling capacitors step up
      impedance, allowing any realizable larger RF inductor ``target_l_h > L_nat``
      (defaults to ``3.0 * L_nat`` when omitted), wideband-polished with ``L_r``
      fixed to keep ``[f1, f2]`` centered.
    """
    n, r0, f1, f2 = _validate_band_args(n, r0, f1, f2, min_n=2)
    ap = _coerce_approx(approx)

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

    l_nat = l_norm * r0 / w0
    r_load = r0
    n_cr = (n + 1) // 2
    n_cc = n // 2

    if not end_coupled:
        if target_l_h is not None and abs(float(target_l_h) - l_nat) > 1e-6 * l_nat:
            raise ValueError(
                f"Custom target_l_h={target_l_h:.4g} H requires end_coupled=True to preserve "
                f"R0={r0:g} Ω (direct-coupled natural inductance is {l_nat:.4g} H)."
            )
        l_r = l_nat
        l_bounds = (l_nat, l_nat)
        c_sh_phys = [c / (r0 * w0) for c in c_sh_norm]
        c_cpl_phys = [c / (r0 * w0) for c in c_cpl_norm]
        c_end_phys: float | None = None
        max_err_out = exact_err_db
    else:
        l_end_min = l_nat

        def _series_c_end_init(l_cand: float) -> tuple[float, list[float], list[float]] | None:
            if not (l_cand > l_end_min and math.isfinite(l_cand)):
                return None
            k_sc = l_cand / l_nat
            r_eff = k_sc * r0
            if r_eff <= r0:
                return None
            q_end = math.sqrt(r_eff / r0 - 1.0)
            c_end = 1.0 / (w0 * r0 * q_end)
            c_p_sub = q_end / (w0 * r_eff)
            c_res_sc = [c / (r_eff * w0) for c in c_sh_norm]
            c_cpl_sc = [c / (r_eff * w0) for c in c_cpl_norm]
            c1 = c_res_sc[0] - c_p_sub
            if not (math.isfinite(c1) and c1 > 0.0):
                return None
            c_res_sc[0] = c1
            c_res_sc[-1] = c1
            return c_end, c_res_sc, c_cpl_sc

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
        c_end0, c_res0, c_cpl0 = init_pack

        # Polish capacitors with L_r strictly fixed to eliminate wideband end-coupling shift
        f_pb = wn_se_grid * f0
        wts = np.ones_like(f_pb)
        wts[0] = wts[-1] = 15.0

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
            return LCLadder(el_list, r0, r_load, f0, 2 * n, "bandpass", (f1, f2))

        x0 = np.log(np.array([c_end0] + c_res0[:n_cr] + c_cpl0[:n_cc], dtype=np.float64))

        def _res_end_se(x: np.ndarray) -> np.ndarray:
            _, s21 = ladder_s_params(_make_se_end_lad(x), f_pb)
            return (np.abs(s21) ** 2 - t_gt_se_grid) * wts * 1e3

        base_cost = float(np.sum(_res_end_se(x0) ** 2))
        c_end_phys = c_end0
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
                c_end_phys = float(vals[0])
                cr_h = [float(v) for v in vals[1 : 1 + n_cr]]
                cc_h = [float(v) for v in vals[1 + n_cr :]]
                c_sh_phys = cr_h + cr_h[: n - n_cr][::-1]
                c_cpl_phys = cc_h + cc_h[: (n - 1) - n_cc][::-1]
        except Exception:
            pass
        max_err_out = None

    els: list[LCElement] = []
    if c_end_phys is not None:
        els.append(LCElement("C_series", c_end_phys))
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
    if c_end_phys is not None:
        els.append(LCElement("C_series", c_end_phys))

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
