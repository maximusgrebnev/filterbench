"""Digital filter design: IIR (bilinear transform) and FIR (windowed-sinc).

IIR path
--------
1. Prewarp the digital critical frequencies so the *digital* cutoff lands
   exactly where the user asked:  Wa = 2·fs·tan(pi·f_d/fs)  (the same
   prewarp scipy/iirfilter applies).
2. Synthesize the analog prototype with our verified core (all five
   approximations) at the prewarped edge.
3. Map to the z-domain with the bilinear transform (our own zpk-level
   implementation, cross-checked against scipy.signal.bilinear_zpk):

       z = (2fs + s_analog·... )  ⇔  pole/zero:  z_d = (fs2 + a)/(fs2 - a)
       zeros at infinity → z = -1 (Nyquist);  gain: k·Π(fs2−z_a)/Π(fs2−p_a)

4. Group into second-order sections (SOS) for numerical robustness.

FIR path
--------
Windowed-sinc: ideal lowpass/highpass/bandpass/bandstop impulse responses
sampled at n = 0..N-1, centered at M = (N-1)/2 (linear phase), multiplied by
rectangular / Hann / Hamming / Blackman / Kaiser windows.  Cross-checked
tap-for-tap against scipy.signal.firwin.

Everything here is verified in tests/test_digital.py against scipy's design
functions *and* against defining properties (prewarp exactness, linear phase,
window sidelobe levels, SOS == full zpk response).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import signal as _sig
from scipy import special as _sp

from .core import (
    Approximation,
    FilterSpec,
    FilterType,
    FrequencyResponse,
    design_prototype,
)

__all__ = [
    "DigitalFilter",
    "design_iir",
    "design_fir",
    "bilinear_zpk",
    "prewarp",
    "window_taps",
    "WINDOWS",
]

WINDOWS = ("rectangular", "hann", "hamming", "blackman", "kaiser")


# ---------------------------------------------------------------------------
# Bilinear transform (zpk level) — our implementation
# ---------------------------------------------------------------------------

def prewarp(f_digital_hz: float, fs: float) -> float:
    """Pre-distort a digital critical frequency (Hz) to its analog edge (rad/s).

    Wa = 2·fs·tan(pi·f_d/fs) — guarantees the bilinear-transformed filter has
    its critical frequency exactly at f_digital_hz.
    """
    if fs <= 0:
        raise ValueError("fs must be positive")
    if not 0 < f_digital_hz < fs / 2:
        raise ValueError("digital frequency must lie in (0, fs/2)")
    return 2.0 * fs * np.tan(np.pi * f_digital_hz / fs)


def bilinear_zpk(z: np.ndarray, p: np.ndarray, k: float, fs: float):
    """Bilinear-transform an analog zpk model to the z-domain.

    z_d = (fs2 + a)/(fs2 - a) for every finite pole/zero ``a`` (fs2 = 2·fs);
    the ``len(p) - len(z)`` zeros at infinity land at z = -1 (Nyquist);
    gain compensation k·Π(fs2 − z_a)/Π(fs2 − p_a).
    """
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    if fs <= 0:
        raise ValueError("fs must be positive")
    fs2 = 2.0 * fs
    degree = len(p) - len(z)
    if degree < 0:
        raise ValueError("more zeros than poles: not a proper analog filter")
    zd = (fs2 + z) / (fs2 - z)
    pd = (fs2 + p) / (fs2 - p)
    zd = np.concatenate((zd, -np.ones(degree, dtype=complex)))
    # Gain compensation: k·Π(fs2 − z_a)/Π(fs2 − p_a)  (zeros at ∞ contribute
    # no factor; the Nyquist zeros are accounted for by the z = -1 factors).
    # Log-domain ratio: the individual products overflow float64 at very high
    # order even when the ratio itself is modest.
    from .core.prototype import _log_ratio
    ratio = _log_ratio(fs2 - z if len(z) else [], fs2 - p)
    kd = float(np.real(complex(k) * ratio))
    return zd, pd, kd


# ---------------------------------------------------------------------------
# Unified digital filter result
# ---------------------------------------------------------------------------

@dataclass
class DigitalFilter:
    """A designed digital filter: FIR taps or IIR SOS (+ digital zpk)."""

    kind: str                      # "fir" | "iir"
    fs: float
    taps: np.ndarray | None = None             # FIR: impulse response
    sos: np.ndarray | None = None              # IIR: second-order sections
    zeros: np.ndarray | None = None            # IIR: digital z-plane zeros
    poles: np.ndarray | None = None            # IIR: digital z-plane poles
    gain: float = 1.0
    approx: Approximation | None = None
    ftype: FilterType | None = None
    order: int = 0
    window: str | None = None
    info: dict = field(default_factory=dict)

    # -- response ----------------------------------------------------------

    def response(self, f_hz: np.ndarray | None = None,
                 points: int = 2000) -> FrequencyResponse:
        """Evaluate mag/phase/group-delay over [0, fs/2] (Hz)."""
        if f_hz is None:
            f_hz = np.linspace(0.0, self.fs / 2, points)
        f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
        if np.any(f_hz < 0) or np.any(f_hz > self.fs / 2 + 1e-9):
            raise ValueError("digital frequencies must lie in [0, fs/2]")
        w = 2.0 * np.pi * f_hz / self.fs          # rad/sample
        z = np.exp(1j * w)
        if self.kind == "fir":
            h = np.asarray(self.taps)
            n_idx = np.arange(len(h))
            h_eval = (z[:, None] ** (-n_idx)[None, :]) @ h
        else:
            h_eval = np.ones(len(z), dtype=complex)
            for row in np.atleast_2d(self.sos):
                b, a = row[0:3], row[3:6]
                h_eval *= (b[0] + b[1] * z ** -1 + b[2] * z ** -2) / \
                          (a[0] + a[1] * z ** -1 + a[2] * z ** -2)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h_eval), 1e-12))
        phase_deg = np.degrees(np.unwrap(np.angle(h_eval)))
        # Group delay: tau = -d(phi)/d(omega) in samples, /fs for seconds.
        omega = w
        if len(omega) >= 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                dphi = np.gradient(np.unwrap(np.angle(h_eval)), omega)
                gd = -dphi / self.fs
        else:
            gd = np.zeros(len(omega))
        gd = np.where(np.isfinite(gd), gd, 0.0)
        return FrequencyResponse(w=omega * self.fs, f_hz=f_hz,
                                 mag_db=mag_db, phase_deg=phase_deg,
                                 group_delay=gd)

    # -- metrics -------------------------------------------------------------

    def metrics(self) -> dict:
        """Passband/stopband summary + group delay (FIR: linear-phase check)."""
        out: dict = {}
        if self.kind == "fir":
            n = len(self.taps)
            out["group_delay_samples"] = (n - 1) / 2.0
            out["taps"] = n
        else:
            out["sections"] = int(np.atleast_2d(self.sos).shape[0])
            out["poles_inside_unit_circle"] = bool(
                np.all(np.abs(self.poles) < 1.0))
        return out

    def describe(self) -> str:
        if self.kind == "fir":
            head = (f"FIR {self.ftype.value if self.ftype else 'lowpass'} "
                    f"{self.order}-tap windowed-sinc, {self.window} window, "
                    f"fs={self.fs:g} Hz")
            if self.info.get("cutoff2_hz"):
                head += (f", edges {self.info['cutoff_hz']:g}.."
                         f"{self.info['cutoff2_hz']:g} Hz")
            else:
                head += f", cutoff {self.info.get('cutoff_hz'):g} Hz"
            return head
        approx = self.approx.value if self.approx else "iir"
        head = (f"IIR {approx} {self.ftype.value if self.ftype else ''} "
                f"N={self.order}, fs={self.fs:g} Hz "
                f"(bilinear, prewarped)")
        if self.info.get("cutoff2_hz"):
            head += (f", edges {self.info['cutoff_hz']:g}.."
                     f"{self.info['cutoff2_hz']:g} Hz")
        else:
            head += f", cutoff {self.info.get('cutoff_hz'):g} Hz"
        return head

    def time_response(self, kind: str = "step", n: int = 1001):
        """Unit step (``kind="step"``) or impulse (``"impulse"``) response.

        Returns a :class:`filterlab.core.timedomain.TimeResponse` whose
        ``t`` axis is in seconds (sample index / fs).  FIR responses are
        exact convolutions with the tap train; IIR responses run the SOS
        cascade through ``sosfilt`` (section-chained state, no polynomial
        expansion, so no overflow at any order).
        """
        from .core.timedomain import TimeResponse

        if kind not in ("step", "impulse"):
            raise ValueError(f"kind must be 'step' or 'impulse', got {kind!r}")
        x = np.ones(n) if kind == "step" else np.zeros(n)
        if kind == "impulse":
            x[0] = 1.0
        if self.kind == "fir":
            y = _sig.lfilter(self.taps, np.array([1.0]), x)
        else:
            y = _sig.sosfilt(self.sos, x)
        return TimeResponse(t=np.arange(n) / self.fs, y=np.asarray(y))


# ---------------------------------------------------------------------------
# IIR design
# ---------------------------------------------------------------------------

def design_iir(spec: FilterSpec, fs: float) -> DigitalFilter:
    """Digital IIR from an analog prototype via prewarped bilinear transform.

    ``spec.cutoff_hz``/``cutoff2_hz`` are *digital* frequencies in Hz; they are
    prewarped so the realized digital filter hits them exactly.
    """
    # Prewarp the digital edges to analog rad/s, then back to "analog Hz"
    # so the core's spec-driven denormalization does the scaling.
    wa = prewarp(spec.cutoff_hz, fs)
    analog_cutoff_hz = wa / (2.0 * np.pi)
    cutoff2 = None
    if spec.is_band:
        wb = prewarp(spec.cutoff2_hz, fs)
        cutoff2 = wb / (2.0 * np.pi)
    # The stopband edge is also a digital frequency: prewarp it too, so an
    # auto-order search runs entirely in the prewarped analog domain and the
    # bilinear transform maps the realized edge back exactly.
    fstop_a = None
    if spec.fstop_hz is not None:
        fstop_a = prewarp(spec.fstop_hz, fs) / (2.0 * np.pi)

    analog_spec = FilterSpec(
        approx=spec.approx, ftype=spec.ftype, order=spec.order,
        cutoff_hz=analog_cutoff_hz, cutoff2_hz=cutoff2,
        rp_db=spec.rp_db, rs_db=spec.rs_db, fstop_hz=fstop_a,
        asymmetric=spec.asymmetric, order_hi=spec.order_hi,
    )
    proto = design_prototype(analog_spec)

    zd, pd, kd = bilinear_zpk(proto.zeros, proto.poles, proto.gain, fs)
    sos = _sig.zpk2sos(zd, pd, kd)

    return DigitalFilter(
        kind="iir", fs=fs, sos=np.atleast_2d(sos),
        zeros=zd, poles=pd, gain=kd,
        approx=spec.approx, ftype=spec.ftype, order=len(proto.poles),
        info={"cutoff_hz": spec.cutoff_hz,
              "cutoff2_hz": spec.cutoff2_hz,
              "rp_db": spec.rp_db, "rs_db": spec.rs_db,
              "asymmetric": spec.asymmetric, "order_hi": spec.order_hi},
    )


# ---------------------------------------------------------------------------
# FIR design (windowed-sinc)
# ---------------------------------------------------------------------------

def window_taps(n: int, kind: str = "hamming", beta: float | None = None) -> np.ndarray:
    """Symmetric window of length n (same convention as scipy.signal.get_window)."""
    if n < 1:
        raise ValueError("window length must be >= 1")
    if kind == "rectangular":
        return np.ones(n)
    if n == 1:
        return np.ones(1)
    m = np.arange(n)
    x = 2.0 * np.pi * m / (n - 1)
    if kind == "hann":
        return 0.5 - 0.5 * np.cos(x)
    if kind == "hamming":
        return 0.54 - 0.46 * np.cos(x)
    if kind == "blackman":
        return 0.42 - 0.5 * np.cos(x) + 0.08 * np.cos(2.0 * x)
    if kind == "kaiser":
        if beta is None:
            raise ValueError("kaiser window needs beta")
        arg = beta * np.sqrt(np.maximum(1.0 - ((m - (n - 1) / 2) / ((n - 1) / 2)) ** 2, 0.0))
        return _sp.i0(arg) / _sp.i0(beta)
    raise ValueError(f"unknown window {kind!r}; choose from {WINDOWS}")


def design_fir(numtaps: int, cutoff_hz: float, fs: float,
               window: str = "hamming", beta: float | None = None,
               ftype: FilterType = FilterType.LOWPASS,
               cutoff2_hz: float | None = None,
               scale: bool = True) -> DigitalFilter:
    """Windowed-sinc FIR design (linear phase).

    Built with the classic band-decomposition method (same construction as
    scipy.signal.firwin, cross-checked tap-for-tap in the tests):

        bands = passband edge pairs in half-cycles (f / (fs/2));
        h = Σ_bands [right·sinc(right·m) − left·sinc(left·m)] · window,
        m = n − (N−1)/2,  sinc(x) = sin(πx)/(πx).

    With ``scale=True`` (default) the taps are normalized to unity gain at
    the first passband edge (DC for LP/BS, Nyquist for HP, band centre for BP).
    Filters that must pass Nyquist (highpass, bandstop) require an odd number
    of taps — a type-II (even-length) linear-phase FIR has a forced zero there.
    """
    if numtaps < 1:
        raise ValueError("numtaps must be >= 1")
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}")
    ftype = FilterType(ftype)  # tolerate plain strings from UI layers
    nyq = fs / 2.0
    if not 0 < cutoff_hz < nyq:
        raise ValueError("cutoff must lie in (0, fs/2)")
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    if is_band:
        if cutoff2_hz is None or not cutoff_hz < cutoff2_hz < nyq:
            raise ValueError("band FIR needs cutoff < cutoff2 < fs/2")

    # Passbands in half-cycle units, as (left, right) edge pairs.
    f1 = cutoff_hz / nyq
    f2 = (cutoff2_hz / nyq) if is_band else None
    if ftype is FilterType.LOWPASS:
        bands = [(0.0, f1)]
    elif ftype is FilterType.HIGHPASS:
        bands = [(f1, 1.0)]
    elif ftype is FilterType.BANDPASS:
        bands = [(f1, f2)]
    else:  # BANDSTOP
        bands = [(0.0, f1), (f2, 1.0)]

    # Nyquist-passing responses need odd length (type II forces H(Nyq) = 0).
    passes_nyquist = any(right == 1.0 for _, right in bands)
    if passes_nyquist and numtaps % 2 == 0:
        raise ValueError(
            "highpass/bandstop need an odd number of taps (an even-length "
            "linear-phase FIR has a forced zero at Nyquist)")

    m = np.arange(numtaps, dtype=float) - 0.5 * (numtaps - 1)
    h = np.zeros(numtaps)
    for left, right in bands:
        h += right * np.sinc(right * m) - left * np.sinc(left * m)
    h *= window_taps(numtaps, window, beta)

    if scale:
        left, right = bands[0]
        if left == 0.0:
            scale_freq = 0.0
        elif right == 1.0:
            scale_freq = 1.0
        else:
            scale_freq = 0.5 * (left + right)
        h = h / np.sum(h * np.cos(np.pi * m * scale_freq))

    return DigitalFilter(
        kind="fir", fs=fs, taps=h, ftype=ftype, order=numtaps, window=window,
        info={"cutoff_hz": cutoff_hz, "cutoff2_hz": cutoff2_hz,
              "beta": beta, "scale": scale},
    )