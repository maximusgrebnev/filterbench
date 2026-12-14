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

from .lc import LCLadder, LCElement, ladder_gt_db
from .lc_chebyshev import LCSynthesisError, chebyshev_g, chebyshev_t_real

__all__ = [
    "BandTransformError",
    "band_map_omega",
    "band_transform",
    "butterworth_bandpass",
    "butterworth_bandstop",
    "chebyshev_bandpass",
    "chebyshev_bandstop",
    "verify_band",
]

_W2PI = 2.0 * math.pi


class BandTransformError(LCSynthesisError):
    """Raised when a band ladder fails its defining-spec re-analysis."""


def _validate_band(f1: float, f2: float) -> None:
    if not (math.isfinite(f1) and math.isfinite(f2)):
        raise ValueError("band edges must be finite")
    if f1 <= 0.0 or f2 <= f1:
        raise ValueError(f"need 0 < f1 < f2, got f1={f1:g}, f2={f2:g}")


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

    *proto* must be a lowpass ladder of plain series-L / shunt-C elements
    (the g-value ladders of :mod:`filterlab.lc` / :mod:`filterlab.lc_chebyshev`
    qualify; an elliptic prototype will too once its extraction exists).
    Terminations pass through unchanged.  Returns a new band ladder with
    realized order 2·N_proto and ``band = (f1, f2)``.
    """
    if proto.response != "lowpass":
        raise ValueError(
            f"band transform needs a lowpass prototype, got {proto.response!r}")
    for el in proto.elements:
        if el.kind not in ("L_series", "C_shunt"):
            raise ValueError(
                f"band transform expects plain L_series/C_shunt prototype "
                f"elements, got {el.kind!r}")
    if response not in ("bandpass", "bandstop"):
        raise ValueError(f"response must be bandpass/bandstop, got {response!r}")
    _validate_band(f1, f2)

    w1, w2 = _W2PI * f1, _W2PI * f2
    w0sq = w1 * w2
    bw = w2 - w1

    els: list[LCElement] = []
    for el in proto.elements:
        v = el.value  # prototype value at R0, wc = 1 rad/s
        if response == "bandpass":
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
    return LCLadder(els, proto.r_source, proto.r_load, f0,
                    2 * len(proto.elements), response, band=(f1, f2))


def _prototype_lowpass(n: int, r0: float, approx: str,
                       rp_db: float) -> LCLadder:
    """Normalized-cutoff (wc = 1 rad/s) prototype at impedance *r0*."""
    from .lc import lc_lowpass
    from .lc_chebyshev import chebyshev_lowpass
    fc_norm = 1.0 / _W2PI  # Hz such that wc = 2π·fc = 1 rad/s
    if n < 1:
        raise ValueError("order must be >= 1")
    if r0 <= 0:
        raise ValueError("r0 must be positive")
    if approx == "butterworth":
        return lc_lowpass(n, r0, fc_norm)
    if approx == "chebyshev1":
        if not (rp_db > 0.0):
            raise ValueError("chebyshev1 needs rp_db > 0")
        return chebyshev_lowpass(n, r0, rp_db, fc_norm)
    raise ValueError(f"unsupported prototype approximation {approx!r}")


def butterworth_bandpass(n: int, r0: float, f1: float, f2: float) -> LCLadder:
    """Butterworth bandpass LC ladder, prototype order *n* (realized 2n)."""
    proto = _prototype_lowpass(n, r0, "butterworth", 0.0)
    return band_transform(proto, f1, f2, "bandpass")


def butterworth_bandstop(n: int, r0: float, f1: float, f2: float) -> LCLadder:
    """Butterworth bandstop LC ladder, prototype order *n* (realized 2n)."""
    proto = _prototype_lowpass(n, r0, "butterworth", 0.0)
    return band_transform(proto, f1, f2, "bandstop")


def chebyshev_bandpass(n: int, r0: float, rp_db: float,
                       f1: float, f2: float) -> LCLadder:
    """Chebyshev Type-I bandpass LC ladder (prototype order *n*, realized 2n).

    Band edges are the first −Rp points; even *n* carries the unequal load
    R_L = (sqrt(1+eps²)+eps)²·R0 (the even-order DC theorem maps to the
    band center, where the prototype's Omega = 0 minimum lives).
    """
    proto = _prototype_lowpass(n, r0, "chebyshev1", rp_db)
    return band_transform(proto, f1, f2, "bandpass")


def chebyshev_bandstop(n: int, r0: float, rp_db: float,
                       f1: float, f2: float) -> LCLadder:
    """Chebyshev Type-I bandstop LC ladder (prototype order *n*, realized 2n)."""
    proto = _prototype_lowpass(n, r0, "chebyshev1", rp_db)
    return band_transform(proto, f1, f2, "bandstop")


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
    omega = band_map_omega(f_hz, f1, f2, ladder.response)
    if approx == "butterworth":
        spec = _butterworth_spec_db(n_proto, omega)
    elif approx == "chebyshev1":
        if not (rp_db > 0.0):
            raise ValueError("chebyshev1 verification needs rp_db > 0")
        eps = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
        spec = _chebyshev_spec_db(n_proto, eps, omega)
    else:
        raise ValueError(f"unsupported approximation {approx!r}")

    got = ladder_gt_db(ladder, f_hz)
    f_arr = np.asarray(f_hz, dtype=float)
    # Exact-pole mask (bandstop at the geometric center): the spec is
    # mathematically -inf there and the network's float evaluation at a
    # pole is noise (tank impedance cancels to ~1e-16, giving an
    # arbitrary -300-ish dB).  Points within 1e-11 relative of f0 are
    # excluded — the notch itself is pinned by neighbors (which compare
    # cleanly: both sides diverge at the same 20n·log10 rate) and by the
    # zero-location test, not by a point evaluation.  A *wrong* ladder
    # leaves the neighbors off-spec and still fails loudly.
    mask = np.zeros(f_arr.shape, dtype=bool)
    if ladder.response == "bandstop":
        f0 = ladder.cutoff_hz
        mask |= np.abs(f_arr - f0) <= 1e-11 * f0
    # Backstop: points where network and spec are both non-finite for any
    # other reason (e.g. BP swept down to f = 0 exactly) are singular on
    # both sides by construction.
    mask |= ~np.isfinite(got) & ~np.isfinite(spec)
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
    if err > tol_db:
        raise BandTransformError(
            f"band ladder verification failed: max G_T deviation {err:.3e} "
            f"dB > {tol_db:g} dB ({ladder.response}, prototype N={n_proto})")
    return err