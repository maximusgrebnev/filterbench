"""Bandpass / bandstop LC ladders via lowpass-prototype transformations.

A lowpass prototype ladder (cutoff 1 rad/s, impedance R0) is mapped onto a
band [f1, f2] by the classic frequency transformations, with

    w0^2 = w1·w2        (geometric center — the band's resonant frequency)
    B    = w2 − w1      (bandwidth, rad/s)

    bandpass:  Omega(w) = (w^2 − w0^2) / (B·w)
    bandstop:  Omega(w) = B·w / (w0^2 − w^2)

both dimensionless, both sending the prototype's Omega = 0 / ±1 / ±inf to
the band center / edges / (for BS) the rejection pole.  Element-wise, with
g_k the normalized prototype element (R0 = 1, wc = 1) and the mapping
substituted into every prototype impedance/admittance:

    BP series L = g_k   ->  series L'-C' branch resonating at w0:
        L' = R0·g_k / B            [H]      (ohm·s⁻¹/s⁻¹·... = H·s⁻¹·s = H)
        C' = B / (R0·g_k·w0²)      [F]
    BP shunt C = g_k    ->  parallel L'-C' resonator at w0:
        L' = R0·B / (g_k·w0²)      [H]
        C' = g_k / (R0·B)          [F]
    BS series L = g_k   ->  parallel-resonant tank as series arm (L_p || C_p):
        L_p = R0·g_k·B / w0²       [H]
        C_p = 1 / (R0·g_k·B)       [F]
    BS shunt C = g_k    ->  series-resonant branch as shunt arm (L_s - C_s):
        L_s = R0 / (g_k·B)         [H]
        C_s = g_k·B / (R0·w0²)     [F]

Every resonator resonates at exactly w0 (checked in the tests: the L·C
products all equal 1/w0²).  The prototype's terminations carry through
unchanged — R_S = R0, R_L = g_{N+1}·R0 — because the transformation
realizes G_T,band(w) = G_T,prototype(Omega(w)) *exactly*: the element
values above are R0-scaled prototype impedances evaluated at the mapped
frequency, so the terminated transfer function is the prototype's at Omega.
That is why the even-order Chebyshev load theorem survives the mapping
(BP/BS G_T at the band center = prototype G_T at Omega = 0: 0 dB odd,
−Rp even with R_L = (sqrt(1+eps²)+eps)²·R0), and why the band edges land
on the prototype's Omega = ±1 points (first −Rp for Chebyshev, −3.01 dB
for Butterworth).

**Resonant-arm prototypes** (elliptic / Chebyshev-II odd n — the π/T
resonant LC tank ladders of :mod:`filterbench.lc_elliptic`) are supported
too: a prototype tank/slc arm tuned to w_z becomes a Foster-I pair of
band resonators ringing at the two band images w± of w_z (p1·p2 = w0² —
geometrically symmetric about the band center, interlacing it, so every
Foster coefficient is positive and the ladder stays passive).  The public
entry point is :func:`stopband_band_ladder`, engine-verified by the
composition G_T,band(w) = G_T,prototype(Omega(w)) on a dense grid.

Prototype order n realizes band order 2n — the same convention as
FilterSpec (spec.order is the *prototype* order for band filters; the
realized pole count doubles).

Verification (verify_band) re-analyzes the built ladder with the ABCD
engine and compares against the defining band spec
    G_T = 1 / (1 + eps²·C_n²(Omega))          (Chebyshev I)
    G_T = 1 / (1 + |Omega|^{2n})              (Butterworth)
in the log domain, so arbitrarily deep stopbands and narrow bands cannot
overflow.  A mismatch raises rather than shipping wrong coils.
"""
from __future__ import annotations

import math

import numpy as np

from .lc import LCLadder, LCElement, ladder_gt_db, ladder_s_params
from .lc_chebyshev import LCSynthesisError, chebyshev_g, chebyshev_t_real

__all__ = [
    "BandTransformError",
    "band_map_omega",
    "band_transform",
    "butterworth_bandpass",
    "butterworth_bandstop",
    "chebyshev_bandpass",
    "chebyshev_bandstop",
    "stopband_band_ladder",
    "verify_band",
    "verify_stopband_band",
]

_W2PI = 2.0 * math.pi


class BandTransformError(LCSynthesisError):
    """Raised when a band ladder fails its defining-spec re-analysis."""


def _validate_band(f1: float, f2: float) -> None:
    if not (math.isfinite(f1) and math.isfinite(f2)):
        raise ValueError("band edges must be finite")
    if f1 <= 0.0 or f2 <= f1:
        raise ValueError(f"need 0 < f1 < f2, got f1={f1:g}, f2={f2:g}")


def _resonator_poles(L: float, C: float, w0sq: float, bw: float,
                     response: str) -> tuple[float, float]:
    """Squared resonant frequencies (p1² > p2²) of the two Foster-I
    resonators that realize a band-transformed resonator arm.

    Substituting the band mapping into a prototype tank ``Z = sL/(1+s²LC)``
    (or slc ``Y = sC/(1+s²LC)``, whose dual has the same structure) turns
    the arm into a 4th-order reactance

        K·s·(s² + w0²) / [(s² + p1²)(s² + p2²)]

    whose pole pair is the two band images w± of the prototype's
    transmission zero w_z (with the tuning L·C = 1/w_z²:  p1·p2 = w0²,
    the images are geometrically symmetric about the band center; and
    (p1²−w0²)(p2²−w0²) = −w0²·bw²/(LC) for bandpass, −w0²·LC·bw² for
    bandstop — strictly negative either way, so the poles interlace w0
    and the Foster coefficients below are guaranteed positive).

    Bandpass quartic (x = s²):  LC·x² + (2LC·w0² + B²)·x + LC·w0⁴ = 0.
    Bandstop quartic:           x² + (2w0² + LC·B²)·x + w0⁴ = 0.
    """
    lc = L * C
    if lc <= 0.0:
        raise ValueError("resonator arm needs positive L and C")
    if response == "bandpass":
        b = 2.0 * lc * w0sq + bw * bw
        root = bw * math.sqrt(bw * bw + 4.0 * lc * w0sq)
        p1sq = (b + root) / (2.0 * lc)
        # Subtraction-free Vieta: p1^2 * p2^2 = w0^4 identically.
        p2sq = w0sq * (w0sq / p1sq)
    elif response == "bandstop":
        b = 2.0 * w0sq + lc * bw * bw
        root = bw * math.sqrt(lc) * math.sqrt(lc * bw * bw + 4.0 * w0sq)
        p1sq = (b + root) / 2.0
        p2sq = w0sq * (w0sq / p1sq)
    else:
        raise ValueError(f"response must be bandpass/bandstop, got "
                         f"{response!r}")
    if not (math.isfinite(p1sq) and math.isfinite(p2sq)) or p2sq <= 0.0 or p1sq <= p2sq:
        raise ValueError("band-transformed resonator poles are not real "
                         "and distinct — refusing")
    return p1sq, p2sq


def _foster_pair(K: float, p1sq: float, p2sq: float,
                 w0sq: float) -> tuple[float, float]:
    """Foster-I coefficients (A, B) of  K·s·(s²+w0²)/[(s²+p1²)(s²+p2²)]
    = A·s/(s²+p1²) + B·s/(s²+p2²).  Using p1²·p2² = w0⁴ algebraically
    eliminates every cancellation subtraction:
        A = K·p1²/(p1² + w0²),   B = K·w0²/(p1² + w0²)."""
    denom = p1sq + w0sq
    A = K * (p1sq / denom)
    B = K * (w0sq / denom)
    if A <= 0.0 or B <= 0.0 or not (math.isfinite(A) and math.isfinite(B)):
        raise ValueError("Foster coefficients are not positive — the "
                         "transformed arm is not realizable as a positive "
                         "LC ladder section")
    return A, B


def band_map_omega(f_hz, f1: float, f2: float, response: str) -> np.ndarray:
    """Normalized prototype frequency Omega(w) of the band mapping.

    ``response`` is "bandpass" or "bandstop".  At the bandstop geometric
    center the mapping has a pole: Omega → ±inf (sign depends on the side),
    returned as inf — callers must not feed that point to anything that
    cannot cope with infinity (verify_band masks it explicitly).
    """
    if response not in ("bandpass", "bandstop"):
        raise ValueError(f"response must be bandpass/bandstop, got {response!r}")
    _validate_band(f1, f2)
    w = _W2PI * np.asarray(f_hz, dtype=float)
    w1, w2 = _W2PI * f1, _W2PI * f2
    w0sq = w1 * w2
    bw = w2 - w1
    if response == "bandpass":
        # (w → 0 gives Omega → -inf: the mapping's DC limit, returned as
        #  inf with the division warning suppressed — the log-domain spec
        #  handles ±inf natively.)
        with np.errstate(divide="ignore", invalid="ignore"):
            return (w * w - w0sq) / (bw * w)
    with np.errstate(divide="ignore", invalid="ignore"):
        return bw * w / (w0sq - w * w)


# ---------------------------------------------------------------------------
# the transformation itself
# ---------------------------------------------------------------------------

def band_transform(proto: LCLadder, f1: float, f2: float,
                   response: str) -> LCLadder:
    """Map a lowpass prototype *proto* onto the band [f1, f2] (Hz).

    *proto* must be a lowpass ladder at (R0, wc = 1 rad/s) whose arms are
    series L / shunt C (the g-value ladders of :mod:`filterbench.lc` /
    :mod:`filterbench.lc_chebyshev`) **or** resonant arms — a series
    parallel-LC tank (``LpCp_series``) or a shunt series-LC branch
    (``LsCs_shunt``), as the elliptic / Chebyshev-II odd-n π/T ladders of
    :mod:`filterbench.lc_elliptic` carry.  Terminations pass through
    unchanged.  Returns a new band ladder with realized order 2·N_proto
    and ``band = (f1, f2)``.

    Element-wise (B = w2−w1, w0² = w1·w2), each arm's immittance is the
    prototype's evaluated at the band mapping:

    * plain arms (resonating at w0): series L → series L'-C'; shunt C →
      parallel L'-C'; (BS: series L → tank; shunt C → series-LC branch);
    * **resonant arms** (Foster-I of the transformed 4th-order
      reactance): a prototype tank/slc tuned to w_z becomes **two** band
      resonators in series (tank) or in parallel (slc), resonating at the
      two band images w± of w_z — p1·p2 = w0², interlacing w0 (see
      :func:`_resonator_poles`).  A resonant-arm prototype (elliptic /
      Chebyshev-II odd n, k resonator arms) therefore yields a band ladder
      with 2·(n−k) + 4·k = 2n + 2k elements but a realized (pole) order of
      2·proto.order = 2n — the mapping is 2-to-1 on poles, and the extra
      tank reactances cancel pairwise (verified through the engine in the
      test-suite: the band ladder reproduces the prototype response at
      Omega(w) exactly).  Plain g-value prototypes keep the classic
      bookkeeping: n arms → 2n elements → order 2n.
    """
    if proto.response != "lowpass":
        raise ValueError(
            f"band transform needs a lowpass prototype, got {proto.response!r}")
    for el in proto.elements:
        if el.kind not in ("L_series", "C_shunt", "LpCp_series",
                           "LsCs_shunt"):
            raise ValueError(
                f"band transform expects prototype arms L_series/C_shunt "
                f"(plain) or LpCp_series/LsCs_shunt (resonant), got "
                f"{el.kind!r}")
        if (el.r_series != 0.0 or el.r_esr != 0.0
                or el.q_coil is not None or el.q_cap is not None):
            raise ValueError(
                "band transform expects a lossless prototype — apply finite "
                "component Q after the band transform at the band center f0")
    if not math.isclose(proto.cutoff_rad, 1.0, rel_tol=1e-6, abs_tol=1e-9):
        raise ValueError(
            f"band transform expects a normalized lowpass prototype "
            f"(wc = 1 rad/s, cutoff_hz = 1/(2*pi)); got cutoff_hz = "
            f"{proto.cutoff_hz:g} Hz (wc = {proto.cutoff_rad:g} rad/s)")
    if response not in ("bandpass", "bandstop"):
        raise ValueError(f"response must be bandpass/bandstop, got {response!r}")
    _validate_band(f1, f2)

    w1, w2 = _W2PI * f1, _W2PI * f2
    w0sq = w1 * w2
    bw = w2 - w1

    els: list[LCElement] = []
    for el in proto.elements:
        v = el.value  # prototype value at R0, wc = 1 rad/s
        if el.kind == "LpCp_series" or el.kind == "LsCs_shunt":
            # resonant arm: Foster-I into two band resonators at the images
            # w± of the prototype zero.  K differs by arm kind and
            # response; the impedance form (tank, series arm) maps each
            # Foster term to a parallel LC (C = 1/A, L = A/p²); the
            # admittance form (slc, shunt arm) to a series LC branch
            # (L = 1/A, C = A/p²).
            L, C = el.value, el.value2
            p1sq, p2sq = _resonator_poles(L, C, w0sq, bw, response)
            # K of  K·s·(s²+w0²)/[(s²+p1²)(s²+p2²)]  — the impedance
            # (tank) / admittance (slc) duals:  Z: B/C (BP), L·B (BS);
            # Y: B/L (BP), C·B (BS).  Derived by substituting the band
            # mapping Ω(s) = (s²+w0²)/(B·s) [BP] / B·s/(s²+w0²) [BS]
            # into the prototype arm immittance and clearing denominators.
            if el.kind == "LpCp_series":
                K = bw / C if response == "bandpass" else L * bw
            else:
                K = bw / L if response == "bandpass" else C * bw
            A, B = _foster_pair(K, p1sq, p2sq, w0sq)
            if el.kind == "LpCp_series":
                els.append(LCElement("LpCp_series", A / p1sq, 0.0, 1.0 / A))
                els.append(LCElement("LpCp_series", B / p2sq, 0.0, 1.0 / B))
            else:
                els.append(LCElement("LsCs_shunt", 1.0 / A, 0.0, A / p1sq))
                els.append(LCElement("LsCs_shunt", 1.0 / B, 0.0, B / p2sq))
        elif response == "bandpass":
            if el.kind == "L_series":
                # series L -> series L'-C' branch (resonates at w0)
                els.append(LCElement("L_series", v / bw))
                els.append(LCElement("C_series", bw / (v * w0sq)))
            else:
                # shunt C -> parallel L'-C' resonator (resonates at w0)
                els.append(LCElement("L_shunt", bw / (v * w0sq)))
                els.append(LCElement("C_shunt", v / bw))
        else:
            if el.kind == "L_series":
                # series L -> parallel tank (L_p || C_p) as series arm
                els.append(LCElement("LpCp_series", v * bw / w0sq,
                                     value2=1.0 / (v * bw)))
            else:
                # shunt C -> series branch (L_s - C_s) as shunt arm
                # Y_band = M_bs·g/R0 = s·(g·B/(R0·w0²)) / (1 + s²·R0/(g·B)
                #          · g·B/(R0·w0²))  ⇒  C_s = v·B/w0², L_s = 1/(v·B)
                els.append(LCElement("LsCs_shunt", 1.0 / (v * bw),
                                     value2=v * bw / w0sq))
    f0 = math.sqrt(f1 * f2)
    # Realized order = realized pole count = 2·N_proto: the band mapping is
    # 2-to-1 (each prototype pole s_p spawns the two roots of
    # s² − B·s_p·s + w0² = 0), so every prototype pole doubles.  For plain
    # g-value prototypes proto.order == len(proto.elements) (the historic
    # 2·len formula); for resonant-arm prototypes (elliptic/Cheb2 odd n,
    # k resonator arms) the ladder carries more elements than poles — the
    # band ladder has 2·(n−k) + 4·k = 2n + 2k elements against 2n poles,
    # the tank reactances cancelling pairwise.  proto.order is the spec
    # (pole) order in both cases, which is what LCLadder.order documents.
    return LCLadder(els, proto.r_source, proto.r_load, f0,
                    2 * proto.order, response, band=(f1, f2),
                    balanced=proto.balanced, approx=proto.approx)


def _prototype_lowpass(n: int, r0: float, approx: str,
                       rp_db: float, *, topology: str = "t") -> LCLadder:
    """Normalized-cutoff (wc = 1 rad/s) prototype at impedance *r0*."""
    from .lc import lc_lowpass
    from .lc_chebyshev import chebyshev_lowpass
    fc_norm = 1.0 / _W2PI  # Hz such that wc = 2π·fc = 1 rad/s
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("order must be a positive integer")
    if not (math.isfinite(r0) and r0 > 0.0):
        raise ValueError("r0 must be positive and finite")
    if approx == "butterworth":
        return lc_lowpass(int(n), r0, fc_norm, topology=topology)
    if approx == "chebyshev1":
        if not (math.isfinite(rp_db) and rp_db > 0.0):
            raise ValueError("chebyshev1 needs positive finite rp_db")
        return chebyshev_lowpass(int(n), r0, rp_db, fc_norm, topology=topology)
    raise ValueError(f"unsupported prototype approximation {approx!r}")


def butterworth_bandpass(n: int, r0: float, f1: float, f2: float, *,
                         topology: str = "t") -> LCLadder:
    """Butterworth bandpass LC ladder, prototype order *n* (realized 2n)."""
    proto = _prototype_lowpass(n, r0, "butterworth", 0.0, topology=topology)
    return band_transform(proto, f1, f2, "bandpass")


def butterworth_bandstop(n: int, r0: float, f1: float, f2: float, *,
                         topology: str = "t") -> LCLadder:
    """Butterworth bandstop LC ladder, prototype order *n* (realized 2n)."""
    proto = _prototype_lowpass(n, r0, "butterworth", 0.0, topology=topology)
    return band_transform(proto, f1, f2, "bandstop")


def chebyshev_bandpass(n: int, r0: float, rp_db: float,
                       f1: float, f2: float, *,
                       topology: str = "t") -> LCLadder:
    """Chebyshev Type-I bandpass LC ladder (prototype order *n*, realized 2n).

    Band edges are the first −Rp points; even *n* carries the unequal load
    ``R_L = rl·R0`` (``topology="t"``) or ``R_L = R0/rl`` (``topology="pi"``).
    """
    proto = _prototype_lowpass(n, r0, "chebyshev1", rp_db, topology=topology)
    return band_transform(proto, f1, f2, "bandpass")


def chebyshev_bandstop(n: int, r0: float, rp_db: float,
                       f1: float, f2: float, *,
                       topology: str = "t") -> LCLadder:
    """Chebyshev Type-I bandstop LC ladder (prototype order *n*, realized 2n)."""
    proto = _prototype_lowpass(n, r0, "chebyshev1", rp_db, topology=topology)
    return band_transform(proto, f1, f2, "bandstop")


def stopband_band_ladder(n: int, approx: str, r0: float, f1: float,
                         f2: float, response: str = "bandpass",
                         rp_db: float = 0.5, rs_db: float = 40.0,
                         topology: str = "pi", tol_db: float = 1e-8,
                         zero_order: tuple[int, ...] | None = None,
                         r_load: float | None = None
                         ) -> LCLadder:
    """Elliptic / Chebyshev-II band ladder — the band form of roadmap #9.

    The LP→BP/BS transform (:func:`band_transform`) applied to the
    engine-verified odd-n stopband-zero π/T prototype of
    :func:`filterbench.lc_elliptic.stopband_lc_ladder` (normalized cutoff,
    impedance *r0*).  *approx*: "elliptic" / "chebyshev2"; *response*:
    "bandpass" / "bandstop"; *topology*: "pi" / "t" (the canonical Cauer
    resonant LC tank form and its impedance dual).

    The band response is *defined* by the composition
    G_T,band(w) = G_T,prototype(Omega(w)), and the result is verified
    exactly that way: a dense grid (band + both stopbands) must reproduce
    the prototype's re-analyzed response at the mapped frequency to
    within *tol_db* (dB).  The transmission zeros ride along as deep dips
    at the band images w± of the prototype zeros w_z — the Foster
    resonators ring there exactly (p1·p2 = w0², geometric symmetry).
    A mismatch raises :class:`BandTransformError`; a prototype the
    elliptic module refuses (even n, order ≥ 7, order 1, ...) raises
    :class:`filterbench.lc_elliptic.StopbandLCError` unchanged.

    Realized order = 2·n (pole count: the mapping is 2-to-1).  Elements:
    bandpass returns 2·n (every prototype arm becomes an L-C pair);
    bandstop returns n + k composite arms (plain arms as single
    composites, each resonator arm as a pair) — 2·(n + k) reactive
    elements in both cases, k = number of resonator arms.
    """
    from .lc_elliptic import stopband_lc_ladder
    if response not in ("bandpass", "bandstop"):
        raise ValueError(f"response must be bandpass/bandstop, got "
                         f"{response!r}")
    # normalized prototype: wc = 2π·fc = 1 rad/s  ⇒  fc = 1/(2π) Hz
    proto = stopband_lc_ladder(n, approx, "lowpass", r0, 1.0 / _W2PI,
                               rp_db, rs_db, topology=topology,
                               zero_order=zero_order, r_load=r_load)
    band = band_transform(proto, f1, f2, response)

    # composition verification: G_T,band(f) == G_T,proto(Omega(f))
    f_arr = np.geomspace(f1 / 100.0, f2 * 100.0, 20001)
    omega = band_map_omega(f_arr, f1, f2, response)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        _, s21p = ladder_s_params(proto, omega / _W2PI)
        _, s21b = ladder_s_params(band, f_arr)
        got = 10.0 * np.log10(np.abs(s21b) ** 2)
        want = 10.0 * np.log10(np.abs(s21p) ** 2)
    mask = (~np.isfinite(got) & ~np.isfinite(want)) | (want < -2800.0)
    if response == "bandstop":
        f0 = math.sqrt(f1 * f2)
        mask |= np.abs(f_arr - f0) <= 1e-11 * f0
    if np.all(mask):
        raise BandTransformError("composition verification sweep had zero unmasked points")
    diff = np.abs(got - want)
    diff[mask] = 0.0
    if not np.all(np.isfinite(diff)):
        raise BandTransformError(
            f"{approx} order-{n} {response} band ladder: composition "
            f"verification hit a non-finite deviation outside the masked "
            f"singularities — refusing to ship")
    err = float(np.max(diff))
    if err >= tol_db:
        raise BandTransformError(
            f"{approx} order-{n} {response} band ladder fails composition "
            f"verification: max |G_T,band − G_T,proto(Omega)| = {err:.3e} "
            f"dB ≥ {tol_db:.1e} dB")
    return band


# ---------------------------------------------------------------------------
# verification — defining band spec in the log domain
# ---------------------------------------------------------------------------

_LN10 = math.log(10.0)


def _log10_pow10(y: np.ndarray) -> np.ndarray:
    """log10(1 + 10^y) elementwise, overflow-safe (y may be ±inf)."""
    return np.logaddexp(0.0, y * _LN10) / _LN10


def _butterworth_spec_db(n: int, omega: np.ndarray) -> np.ndarray:
    """−10·log10(1 + |Omega|^{2n}) in the log domain (never overflows)."""
    aw = np.abs(np.asarray(omega, dtype=float))
    y = np.full_like(aw, -np.inf)
    pos = aw > 0.0
    y[pos] = 2.0 * n * np.log10(aw[pos])
    return -10.0 * _log10_pow10(y)


def _chebyshev_spec_db(n: int, eps: float, omega: np.ndarray) -> np.ndarray:
    """−10·log10(1 + eps²·C_n²(Omega)) in the log domain.

    C_n² is formed as 10^{2·log10|C_n|}: inside the band from the cosine
    form (zeros of C_n → −inf → the spec correctly returns 0 dB peaks),
    outside from cosh with an asymptotic tail past x ≈ 300 where
    cosh²(x) ≈ e^{2x}/4 (relative error < e^{−600} — far below any
    physical tolerance).
    """
    aw = np.abs(np.asarray(omega, dtype=float))
    y = np.empty_like(aw)  # log10(eps²·C_n²)
    log_eps2 = 2.0 * math.log10(eps)
    inside = aw <= 1.0
    c_in = np.cos(n * np.arccos(aw[inside]))
    with np.errstate(divide="ignore"):
        y[inside] = 2.0 * np.log10(np.abs(c_in)) + log_eps2
    x_out = n * np.arccosh(aw[~inside])
    safe = x_out < 300.0
    y_safe = np.empty_like(x_out)
    with np.errstate(divide="ignore", invalid="ignore"):
        y_safe[safe] = 2.0 * np.log10(np.abs(np.cosh(x_out[safe])))
    y_safe[~safe] = 2.0 * x_out[~safe] / _LN10 - 2.0 * math.log10(2.0)
    y[~inside] = y_safe + log_eps2
    return -10.0 * _log10_pow10(y)


def verify_band(ladder: LCLadder, f_hz, approx: str = "butterworth",
                rp_db: float = 0.5, n_proto: int | None = None,
                tol_db: float = 1e-8) -> float:
    """Max |G_T(ladder) − defining band spec| (dB); raises above *tol_db*.

    The spec is the lowpass defining response evaluated at the mapped
    frequency: 1/(1+eps²C_n²(Omega)) for Chebyshev I, 1/(1+|Omega|^{2n})
    for Butterworth.  *n_proto* defaults to ``ladder.order // 2``.

    Bandstop ladders have a pole at the geometric center (Omega → inf,
    G_T → −inf): the network and the spec are *both* singular at exactly
    that frequency, so such points are masked out of the max (a wrong
    ladder leaves the neighbors finite and the check still fails loudly).
    Any other non-finite deviation raises — silence is not an option.
    """
    if not ladder.is_band or ladder.band is None:
        raise ValueError("verify_band needs a band ladder (band=(f1, f2))")
    if n_proto is None:
        n_proto = ladder.order // 2
    f1, f2 = ladder.band
    f_arr = np.atleast_1d(np.asarray(f_hz, dtype=float))
    omega = band_map_omega(f_arr, f1, f2, ladder.response)
    if approx == "butterworth":
        g0 = 4.0 * ladder.r_source * ladder.r_load / ((ladder.r_source + ladder.r_load) ** 2)
        spec = _butterworth_spec_db(n_proto, omega) + 10.0 * math.log10(g0)
    elif approx == "chebyshev1":
        if not (math.isfinite(rp_db) and rp_db > 0.0):
            raise ValueError("chebyshev1 verification needs positive finite rp_db")
        eps = math.sqrt(math.expm1(rp_db * _LN10 / 10.0))
        g0 = 4.0 * ladder.r_source * ladder.r_load / ((ladder.r_source + ladder.r_load) ** 2)
        t_dc = (1.0 / (1.0 + eps * eps)) if (n_proto % 2 == 0) else 1.0
        spec = _chebyshev_spec_db(n_proto, eps, omega) + 10.0 * math.log10(g0 / t_dc)
    else:
        raise ValueError(f"unsupported approximation {approx!r}")

    got = np.atleast_1d(ladder_gt_db(ladder, f_arr))
    mask = np.zeros(f_arr.shape, dtype=bool)
    if ladder.response == "bandstop":
        f0 = ladder.cutoff_hz
        mask |= np.abs(f_arr - f0) <= 1e-11 * f0
    mask |= (~np.isfinite(got) & ~np.isfinite(spec)) | (spec < -2800.0)
    if np.all(mask):
        raise BandTransformError("band ladder verification sweep had zero unmasked points")
    diff = np.abs(got - spec)
    diff[mask] = 0.0
    if not np.all(np.isfinite(diff)):
        bad = np.nonzero(~np.isfinite(diff))[0]
        k = int(bad[0])
        fk = float(f_arr[k])
        raise BandTransformError(
            f"band ladder verification produced a non-finite deviation at "
            f"f = {fk:g} Hz (G_T = {got[k]}, spec = {spec[k]}) — the sweep "
            "hits a resonance the network cannot represent")
    err = float(np.max(diff))
    if not math.isfinite(err) or err > tol_db:
        raise BandTransformError(
            f"band ladder verification failed: max G_T deviation {err:.3e} "
            f"dB > {tol_db:g} dB ({ladder.response}, prototype N={n_proto})")
    return err


def verify_stopband_band(ladder: LCLadder, f_hz, approx: str = "elliptic",
                         rp_db: float = 0.5, rs_db: float = 40.0,
                         tol_db: float = 1e-5) -> float:
    """Max |G_T(ladder) − defining band spec| (dB); raises above *tol_db*.

    The spec is the odd-n stopband target |gain·N_R(Ω)/D_T(Ω)|² of
    :func:`filterbench.lc_elliptic.stopband_target` (pure target data — no
    ladder synthesis) evaluated at the mapped frequency Ω(f): the band
    response *is* the prototype's at Ω, and the target *is* the prototype's
    defining response.  The prototype order is inferred from
    ``ladder.order // 2`` (the mapping doubles the pole count).

    Masking (verify_band's rule, extended): the bandstop center pole
    (Ω → ±inf, both sides singular), and every point where the **spec** is
    non-finite — at an exact transmission-zero image the spec is
    mathematically −inf while the network's float evaluation there is
    singularity noise (the engine's structural nan, or the −3000 dB
    clamp), so exact-zero points carry no comparison signal; the neighbors
    do (a misplaced resonator leaves them off-spec and fails loudly), and
    the zero *locations* are pinned exactly by the image/resonator tests
    in the suite.  *tol_db* = 1e-5 dB sits above the order-5 solver's
    engine floor (~2.5e-7 dB measured on the Chebyshev-II targets, whose
    LP ladders match their targets to ~6e-8 relative).
    """
    if not ladder.is_band or ladder.band is None:
        raise ValueError("verify_stopband_band needs a band ladder "
                         "(band=(f1, f2))")
    from .lc_elliptic import stopband_target
    n_proto = ladder.order // 2
    tgt = stopband_target(n_proto, approx, rp_db, rs_db)
    f1, f2 = ladder.band
    f_arr = np.atleast_1d(np.asarray(f_hz, dtype=float))
    omega = band_map_omega(f_arr, f1, f2, ladder.response)
    s = 1j * omega
    g0 = 4.0 * ladder.r_source * ladder.r_load / ((ladder.r_source + ladder.r_load) ** 2)
    g0_db = 10.0 * math.log10(g0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        num = np.polyval(tgt.n_r, s)
        den = np.polyval(tgt.den, s)
        spec = (20.0 * math.log10(tgt.gain)
                + 20.0 * np.log10(np.abs(num))
                - 20.0 * np.log10(np.abs(den))
                + g0_db)
    got = np.atleast_1d(ladder_gt_db(ladder, f_arr))
    # Mask ONLY genuine spec singularities (never ~np.isfinite(got), which would
    # silently mask broken/NaN ladders to 0 dB!).
    mask = ~np.isfinite(spec) | (spec < -2800.0)
    if ladder.response == "bandstop":
        f0 = ladder.cutoff_hz
        mask |= np.abs(f_arr - f0) <= 1e-11 * f0
    if np.all(mask):
        raise BandTransformError(
            "stopband band verification sweep had zero unmasked points")
    diff = np.abs(got - spec)
    diff[mask] = 0.0
    if not np.all(np.isfinite(diff)):
        bad = np.nonzero(~np.isfinite(diff))[0]
        k = int(bad[0])
        raise BandTransformError(
            f"stopband band verification produced a non-finite deviation "
            f"at f = {float(f_arr[k]):g} Hz (G_T = {got[k]}, "
            f"spec = {spec[k]}) — the sweep hits a resonance the network "
            "cannot represent")
    err = float(np.max(diff))
    if not math.isfinite(err) or err > tol_db:
        raise BandTransformError(
            f"stopband band ladder verification failed: max G_T deviation "
            f"{err:.3e} dB > {tol_db:g} dB ({ladder.response}, "
            f"prototype N={n_proto})")
    return err