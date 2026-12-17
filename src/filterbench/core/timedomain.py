"""Time-domain response (step / impulse) of analog prototypes.

The frequency response (:mod:`filterbench.core.response`) fully characterises a
stable filter, but settling behaviour is what bench work actually measures.
Given the (b, a) polynomial form — exact algebra from zpk, with the same
float64 overflow contract as :mod:`filterbench.core.tf` — the response is the
solution of the defining ODE, computed with a high-accuracy state-space
solver.  Verification anchors (see tests):

* first-order RC closed form  y_step(t) = 1 − e^(−wc·t),
  y_impulse(t) = wc·e^(−wc·t)  (exact, solver-independent);
* final-value theorem:  y_step(∞) = H(0)  for stable filters;
* impulse area = H(0) for strictly-proper designs;
* agreement with scipy's own step/impulse on the same (b, a).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import signal as _sig

from .prototype import Prototype
from .tf import PolynomialOverflowError

__all__ = ["TimeResponse", "RingingMetrics", "step_response", "impulse_response",
           "analyze_ringing", "dc_gain"]


@dataclass
class TimeResponse:
    """Sampled time response.

    Attributes
    ----------
    t:
        Time vector.  Seconds for analog designs; for digital designs the
        caller gets sample-index time ``n/fs`` (see
        :meth:`filterbench.digital.DigitalFilter.time_response`).
    y:
        Response samples (unit step or unit impulse excitation).
    """

    t: np.ndarray
    y: np.ndarray

    @property
    def final_value(self) -> float:
        """Last sample — the steady-state value (stable designs only)."""
        return float(self.y[-1])

    def settling_time(self, band: float = 0.02,
                      target: float | None = None) -> float:
        """Last time the response leaves a ±band window around steady state (seconds).

        2% band by default (classic settling-time definition).  For non-zero
        steady state (e.g. LP/BS step response), the tolerance is
        ``band * |target|`` around ``target`` (defaulting to ``final_value``).
        When ``target == 0.0`` (HP/BP step or impulse responses), the band is
        ``±band * max(|y|)`` around 0.  Returns the final sample's time if the
        response never settles inside the band.
        """
        if not (math.isfinite(band) and 0.0 < band < 1.0):
            raise ValueError(f"band must lie in (0, 1) (got {band})")
        if len(self.t) == 0:
            raise ValueError("empty time response")
        ref = self.final_value if target is None else float(target)
        if ref == 0.0:
            peak = float(np.max(np.abs(self.y)))
            if peak == 0.0:
                return float(self.t[0])
            tol = band * peak
        else:
            tol = band * abs(ref)
        lo, hi = ref - tol, ref + tol
        inside = (self.y >= lo) & (self.y <= hi)
        if not np.any(inside):
            return float(self.t[-1])
        # Last index from which the response stays inside the band.
        last_out = int(np.max(np.where(~inside)[0])) if np.any(~inside) else -1
        return float(self.t[min(last_out + 1, len(self.t) - 1)])


def dc_gain(proto: Prototype) -> float:
    """H(0) = gain·Π(−z)/Π(−p), evaluated in the log domain (overflow-proof)."""
    g = float(proto.gain)
    if g == 0.0:
        return 0.0
    z = np.asarray(proto.zeros, dtype=complex)
    p = np.asarray(proto.poles, dtype=complex)
    if len(p) and np.any(p == 0):
        raise ZeroDivisionError("pole at origin: DC gain is infinite")
    if len(z) and np.any(z == 0):
        return 0.0          # transmission zero at DC (bandpass/highpass-style)
    log_mag = math.log(abs(g))
    angle = math.pi if g < 0.0 else 0.0
    if len(z):
        d = -z
        log_mag += float(np.sum(np.log(np.abs(d))))
        angle += float(np.sum(np.angle(d)))
    if len(p):
        d = -p
        log_mag -= float(np.sum(np.log(np.abs(d))))
        angle -= float(np.sum(np.angle(d)))
    if log_mag > 700.0:
        raise OverflowError(f"DC gain e^{log_mag:+.1f} exceeds float64 range")
    if log_mag < -700.0:
        return 0.0
    mag = math.exp(log_mag)
    return mag if math.cos(angle) >= 0.0 else -mag


def _time_vector(proto: Prototype, points: int) -> np.ndarray:
    """0 … 6/slowest-decay-time, with Nyquist-safe resolution on oscillatory poles."""
    if points < 2:
        raise ValueError(f"points must be >= 2 (got {points})")
    if len(proto.poles):
        sigma = float(np.min(-proto.poles.real))
        t_max = 6.0 / sigma if sigma > 0 else 10.0
        w_osc = float(np.max(np.abs(proto.poles.imag)))
        if w_osc > 0.0:
            # Ensure at least ~8 samples per oscillation cycle (capped to avoid OOM).
            min_pts = int(math.ceil(t_max * w_osc / (2.0 * math.pi) * 8.0)) + 1
            points = max(points, min(min_pts, 20001))
    else:
        t_max = 10.0
    return np.linspace(0.0, t_max, points)


def _normalized_zpk(proto: Prototype) -> tuple[_sig.ZerosPolesGain, float]:
    """Frequency-normalized ZPK model (characteristic pole scale = 1 rad/s).

    Scaling s' = s / w_scale keeps state-space matrices O(1) at kHz, MHz, and
    GHz alike, eliminating the companion-matrix blow-up of raw (b, a) polynomials.
    """
    z = np.asarray(proto.zeros, dtype=complex)
    p = np.asarray(proto.poles, dtype=complex)
    mags = np.abs(p)
    pos = mags[mags > 0]
    w_scale = float(np.exp(np.mean(np.log(pos)))) if len(pos) else 1.0
    z_n = z / w_scale
    p_n = p / w_scale
    g = float(proto.gain)
    if g == 0.0:
        k_n = 0.0
    else:
        # H(s) = g * prod(s - z)/prod(s - p) = (g * w_scale^(len(z)-len(p))) * prod(s'-z')/prod(s'-p')
        log_k = math.log(abs(g)) + (len(z) - len(p)) * math.log(w_scale)
        if not (-700.0 <= log_k <= 700.0):
            raise PolynomialOverflowError(
                f"normalized gain e^{log_k:+.1f} outside float64 range")
        k_n = math.copysign(math.exp(log_k), g)
    return _sig.ZerosPolesGain(z_n, p_n, k_n), w_scale


def step_response(proto: Prototype, t: np.ndarray | None = None,
                  points: int = 2001) -> TimeResponse:
    """Unit-step response of *proto* over ``t`` (seconds, starting at 0)."""
    if t is None:
        t = _time_vector(proto, points)
    t = np.asarray(t, dtype=float)
    sys_n, w_scale = _normalized_zpk(proto)
    _, y_c = _sig.step(sys_n, T=t * w_scale)
    y = np.asarray(np.real(y_c), dtype=float)
    if not np.all(np.isfinite(y)):
        raise PolynomialOverflowError(
            f"step response produced non-finite values at order {len(proto.poles)}")
    return TimeResponse(t=t, y=y)


def impulse_response(proto: Prototype, t: np.ndarray | None = None,
                     points: int = 2001) -> TimeResponse:
    """Unit-impulse response (regular part for t >= 0+) of *proto* over ``t``.

    For proper-but-not-strictly-proper designs (HP / BS where ``len(z)==len(p)``)
    the true impulse response includes an analytical ``D * delta(t)`` term at
    ``t = 0`` (with ``D = proto.gain``); SciPy's ``impulse`` returns the
    regular part ``h_reg(t)`` for ``t >= 0+`` without the Dirac impulse.
    """
    if t is None:
        t = _time_vector(proto, points)
    t = np.asarray(t, dtype=float)
    sys_n, w_scale = _normalized_zpk(proto)
    _, y_c = _sig.impulse(sys_n, T=t * w_scale)
    y = np.asarray(np.real(y_c), dtype=float) * w_scale
    if not np.all(np.isfinite(y)):
        raise PolynomialOverflowError(
            f"impulse response produced non-finite values at order {len(proto.poles)}")
    return TimeResponse(t=t, y=y)


@dataclass(frozen=True)
class RingingMetrics:
    """Quantitative impulse-response ringing analysis (filter ringing).

    Filter ringing is the damped oscillation of a filter's impulse response
    :math:`h(t)` after (and, for linear-phase FIR filters, also before) its
    main peak.  Steeper frequency-domain transitions (Chebyshev, Elliptic,
    high-order brick-wall FIR) store more reactive energy near cutoff and
    exhibit stronger ringing than maximally-flat-delay families (Gaussian,
    Bessel).
    """

    peak_value: float
    peak_time_s: float
    first_undershoot: float | None
    first_undershoot_time_s: float | None
    ringing_ratio_pct: float
    pre_ringing_value: float | None
    pre_ringing_time_s: float | None
    pre_ringing_pct: float
    ringing_freq_hz: float | None
    ringing_period_s: float | None
    settling_time_s: float
    ringing_duration_s: float
    ringing_cycles: float
    ringing_energy_pct: float
    settle_band: float
    severity: str

    def short_summary(self) -> str:
        """Compact one-line summary for chart badges, PDF specs, and logs."""
        ts_val, ts_u = _fmt_time_pair(self.settling_time_s)
        parts: list[str] = []
        if self.pre_ringing_pct >= 0.5 and self.ringing_ratio_pct >= 0.5:
            parts.append(f"Pre {self.pre_ringing_pct:.1f}% / Post {self.ringing_ratio_pct:.1f}%")
        elif self.ringing_ratio_pct >= 0.25:
            parts.append(f"1st lobe {self.ringing_ratio_pct:.1f}%")
        else:
            parts.append("0% overshoot")
        if self.ringing_freq_hz is not None and self.ringing_ratio_pct >= 0.5:
            f_val, f_u = _fmt_freq_pair(self.ringing_freq_hz)
            parts.append(f"f_ring {f_val:.3g} {f_u}")
        parts.append(f"{int(round(self.settle_band * 100))}% settle {ts_val:.3g} {ts_u}")
        parts.append(f"({self.severity})")
        return " · ".join(parts)

    def describe(self) -> str:
        """Multi-line engineering report of filter ringing metrics."""
        tp_v, tp_u = _fmt_time_pair(self.peak_time_s)
        ts_v, ts_u = _fmt_time_pair(self.settling_time_s)
        dur_v, dur_u = _fmt_time_pair(self.ringing_duration_s)
        band_pct = int(round(self.settle_band * 100))
        lines = [
            f"Filter Ringing (Impulse Response) — {self.severity}:",
            f"  main peak:          {self.peak_value:.4g} @ {tp_v:.4g} {tp_u}",
            f"  post-ring (1st opposite-polarity lobe): {self.ringing_ratio_pct:.2f}% of peak"
            + (
                f" ({self.first_undershoot:.4g} @ {_fmt_time_str(self.first_undershoot_time_s)})"
                if (self.first_undershoot is not None and self.first_undershoot_time_s is not None)
                else " (none)"
            ),
        ]
        if self.pre_ringing_pct >= 0.1 and self.pre_ringing_time_s is not None:
            lines.append(
                f"  pre-ring (1st opposite-polarity lobe):  {self.pre_ringing_pct:.2f}% of peak"
                f" ({self.pre_ringing_value:.4g} @ {_fmt_time_str(self.pre_ringing_time_s)})"
            )
        if self.ringing_freq_hz is not None and self.ringing_period_s is not None:
            fv, fu = _fmt_freq_pair(self.ringing_freq_hz)
            lines.append(
                f"  ringing frequency:  {fv:.4g} {fu} (period {_fmt_time_str(self.ringing_period_s)})"
            )
        if self.ringing_ratio_pct < self.settle_band * 100.0 or self.ringing_cycles <= 0.0:
            cyc_str = f"within ±{band_pct}% threshold"
        else:
            cyc_str = f"~{self.ringing_cycles:.1f} cycles"
        lines.extend([
            f"  ringing decay ({band_pct}%): settled @ {ts_v:.4g} {ts_u}"
            f" (duration {dur_v:.4g} {dur_u}, {cyc_str})",
            f"  ringing energy:     {self.ringing_energy_pct:.2f}% of impulse energy outside main lobe",
        ])
        return "\n".join(lines)


def _fmt_time_pair(t_s: float) -> tuple[float, str]:
    at = abs(t_s)
    if at == 0.0 or at >= 1.0:
        return t_s, "s"
    if at >= 1e-3:
        return t_s * 1e3, "ms"
    if at >= 1e-6:
        return t_s * 1e6, "µs"
    if at >= 1e-9:
        return t_s * 1e9, "ns"
    return t_s * 1e12, "ps"


def _fmt_time_str(t_s: float) -> str:
    v, u = _fmt_time_pair(t_s)
    return f"{v:.4g} {u}"


def _fmt_freq_pair(f_hz: float) -> tuple[float, str]:
    af = abs(f_hz)
    if af >= 1e9:
        return f_hz / 1e9, "GHz"
    if af >= 1e6:
        return f_hz / 1e6, "MHz"
    if af >= 1e3:
        return f_hz / 1e3, "kHz"
    return f_hz, "Hz"


def analyze_ringing(imp: TimeResponse, *, settle_band: float = 0.02) -> RingingMetrics:
    """Measure filter ringing metrics from an impulse :class:`TimeResponse`.

    Works identically for analog prototypes (:func:`impulse_response`),
    digital IIR filters, and linear-phase FIR filters (capturing both causal
    post-ringing and symmetric Gibbs pre-ringing).
    """
    t = np.asarray(imp.t, dtype=float)
    y = np.asarray(imp.y, dtype=float)
    if t.size < 2 or y.size != t.size:
        raise ValueError("impulse TimeResponse must contain at least 2 matching samples")
    if not (np.all(np.isfinite(t)) and np.all(np.isfinite(y))):
        raise ValueError("impulse TimeResponse contains non-finite values")

    abs_y = np.abs(y)
    peak_idx = int(np.argmax(abs_y))
    peak_val = float(y[peak_idx])
    peak_abs = abs(peak_val)
    peak_t = float(t[peak_idx])

    if peak_abs <= 0.0:
        return RingingMetrics(
            peak_value=0.0,
            peak_time_s=peak_t,
            first_undershoot=None,
            first_undershoot_time_s=None,
            ringing_ratio_pct=0.0,
            pre_ringing_value=None,
            pre_ringing_time_s=None,
            pre_ringing_pct=0.0,
            ringing_freq_hz=None,
            ringing_period_s=None,
            settling_time_s=float(t[0]),
            ringing_duration_s=0.0,
            ringing_cycles=0.0,
            ringing_energy_pct=0.0,
            settle_band=settle_band,
            severity="None (Aperiodic)",
        )

    # Orient main peak positive so opposite-sign ringing troughs are negative.
    sign = 1.0 if peak_val >= 0.0 else -1.0
    yn = y * sign
    noise_floor = 1e-9 * peak_abs

    # Linearly interpolated zero crossings (ignoring flat-zero prefix/suffix).
    zero_crossings: list[float] = []
    for i in range(len(yn) - 1):
        y0, y1 = float(yn[i]), float(yn[i + 1])
        if (y0 > noise_floor and y1 < -noise_floor) or (y0 < -noise_floor and y1 > noise_floor):
            frac = abs(y0) / (abs(y0) + abs(y1))
            zero_crossings.append(float(t[i] + frac * (t[i + 1] - t[i])))
        elif abs(y0) <= noise_floor and i > 0:
            yp = float(yn[i - 1])
            if (yp > noise_floor and y1 < -noise_floor) or (yp < -noise_floor and y1 > noise_floor):
                zero_crossings.append(float(t[i]))

    zc_before = [tc for tc in zero_crossings if tc < peak_t]
    zc_after = [tc for tc in zero_crossings if tc > peak_t]

    # Settling time relative to ±settle_band * |h_peak| around 0.
    t_settle = float(imp.settling_time(band=settle_band, target=0.0))
    ring_dur = max(0.0, t_settle - peak_t)

    # Post-ringing: first opposite-sign lobe immediately following main peak.
    first_under: float | None = None
    first_under_t: float | None = None
    ring_ratio = 0.0
    if zc_after:
        t_start = zc_after[0]
        t_end = zc_after[1] if len(zc_after) >= 2 else float(t[-1])
        mask = (t >= t_start) & (t <= t_end)
        if np.any(mask):
            sub_idx = np.where(mask)[0]
            j_u = int(sub_idx[np.argmin(yn[sub_idx])])
            if yn[j_u] < -noise_floor:
                first_under = float(y[j_u])
                first_under_t = float(t[j_u])
                ring_ratio = 100.0 * abs(first_under) / peak_abs

    # Pre-ringing: mirrored first opposite-sign lobe immediately preceding main peak
    # (Gibbs pre-ringing in linear-phase FIR / oscillatory BP).
    pre_val: float | None = None
    pre_t: float | None = None
    pre_pct = 0.0
    if zc_before:
        t_pre_end = zc_before[-1]
        t_pre_start = zc_before[-2] if len(zc_before) >= 2 else float(t[0])
        mask_pre = (t >= t_pre_start) & (t <= t_pre_end)
        if np.any(mask_pre):
            sub_pre = np.where(mask_pre)[0][::-1]  # scan outward from peak for exact mirror symmetry
            j_p = int(sub_pre[np.argmin(yn[sub_pre])])
            if yn[j_p] < -noise_floor:
                pre_val = float(y[j_p])
                pre_t = float(t[j_p])
                pre_pct = 100.0 * abs(pre_val) / peak_abs

    # Ringing frequency & significant post-peak cycles before settling.
    sig_zc_after = [tc for tc in zc_after if tc <= t_settle]
    ring_period: float | None = None
    ring_freq: float | None = None
    if len(sig_zc_after) >= 2:
        diffs = np.diff(sig_zc_after[: min(6, len(sig_zc_after))])
        pos_diffs = diffs[diffs > 0.0]
        if pos_diffs.size:
            ring_period = float(2.0 * np.median(pos_diffs))
            ring_freq = 1.0 / ring_period
    elif first_under_t is not None and first_under_t > peak_t:
        ring_period = float(2.0 * (first_under_t - peak_t))
        ring_freq = 1.0 / ring_period

    if (
        ring_ratio >= settle_band * 100.0
        and ring_period is not None
        and ring_period > 0.0
        and ring_dur > 0.0
    ):
        ring_cycles = float(ring_dur / ring_period)
    else:
        ring_cycles = 0.0

    # Fraction of impulse energy outside the main lobe.
    e_tot = float(np.sum(y * y))
    if e_tot > 0.0 and (zc_before or zc_after):
        t_lo = zc_before[-1] if zc_before else (float(t[0]) - 1.0)
        t_hi = zc_after[0] if zc_after else (float(t[-1]) + 1.0)
        outside = (t < t_lo) | (t > t_hi)
        ring_energy_pct = 100.0 * float(np.sum(y[outside] ** 2)) / e_tot
    else:
        ring_energy_pct = 0.0

    max_lobe = max(ring_ratio, pre_pct)
    if max_lobe < 0.25:
        severity = "None (Aperiodic)"
    elif max_lobe < 5.0:
        severity = "Minimal"
    elif max_lobe < 20.0:
        severity = "Moderate"
    else:
        severity = "High"

    return RingingMetrics(
        peak_value=peak_val,
        peak_time_s=peak_t,
        first_undershoot=first_under,
        first_undershoot_time_s=first_under_t,
        ringing_ratio_pct=ring_ratio,
        pre_ringing_value=pre_val,
        pre_ringing_time_s=pre_t,
        pre_ringing_pct=pre_pct,
        ringing_freq_hz=ring_freq,
        ringing_period_s=ring_period,
        settling_time_s=t_settle,
        ringing_duration_s=ring_dur,
        ringing_cycles=ring_cycles,
        ringing_energy_pct=ring_energy_pct,
        settle_band=settle_band,
        severity=severity,
    )
