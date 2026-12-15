"""Frequency-response evaluation from a zero-pole-gain model.

Given a :class:`~filterbench.core.prototype.Prototype`, compute magnitude (dB),
phase, and group delay over a frequency sweep.  This is the numeric core that
both the plot widget and any batch/verification script consume.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path

import numpy as np

from .prototype import Prototype

__all__ = ["FrequencyResponse", "analyze", "default_sweep"]


@dataclass
class FrequencyResponse:
    """Sampled frequency response."""

    w: np.ndarray          # angular frequencies (rad/s), ascending
    f_hz: np.ndarray       # same in Hz
    mag_db: np.ndarray     # 20*log10|H(jw)|
    phase_deg: np.ndarray  # unwrapped phase, degrees
    group_delay: np.ndarray  # -d(phase)/dw, seconds

    def at(self, f_target_hz: float) -> tuple[float, float]:
        """Interpolate (mag_db, phase_deg) at a given frequency (Hz).

        Uses log-frequency interpolation when the sweep is strictly positive,
        otherwise linear interpolation.  Raises ``ValueError`` if
        ``f_target_hz`` is non-finite or outside the sweep span.
        """
        f_t = float(f_target_hz)
        if not math.isfinite(f_t):
            raise ValueError(f"f_target_hz must be finite (got {f_target_hz})")
        if len(self.f_hz) == 0:
            raise ValueError("empty frequency sweep")
        lo, hi = float(self.f_hz[0]), float(self.f_hz[-1])
        tol = 1e-12 * max(1.0, abs(hi))
        if f_t < lo - tol or f_t > hi + tol:
            raise ValueError(
                f"f_target_hz={f_t:g} Hz lies outside sweep [{lo:g}, {hi:g}] Hz")
        f_clamped = min(max(f_t, lo), hi)
        if lo > 0.0 and len(self.f_hz) > 1:
            x = np.log(self.f_hz)
            xt = math.log(f_clamped)
        else:
            x = self.f_hz
            xt = f_clamped
        mag = float(np.interp(xt, x, self.mag_db))
        phase = float(np.interp(xt, x, self.phase_deg))
        return mag, phase

    def to_csv(self, path: str | Path) -> Path:
        """Export the sweep as CSV (f_hz, mag_db, phase_deg, group_delay).

        This is the "transfer-function vectors" export: the sampled
        response any other tool (spreadsheet, Python, MATLAB) can ingest.
        """
        path = Path(path)
        data = np.column_stack((self.f_hz, self.mag_db,
                                self.phase_deg, self.group_delay))
        np.savetxt(path, data, delimiter=",", fmt="%.10e",
                   header="f_hz,mag_db,phase_deg,group_delay_s",
                   comments="")
        return path


def default_sweep(w_corner: float, points_per_decade: int = 24,
                  decades_below: float = 2.0, decades_above: float = 2.0) -> np.ndarray:
    """Log-spaced sweep centered on ``w_corner`` (rad/s)."""
    if not (math.isfinite(w_corner) and w_corner > 0.0):
        raise ValueError(f"w_corner must be positive and finite (got {w_corner})")
    if points_per_decade < 1:
        raise ValueError(f"points_per_decade must be >= 1 (got {points_per_decade})")
    lo = w_corner / 10**decades_below
    hi = w_corner * 10**decades_above
    n = max(2, int(points_per_decade * (np.log10(hi) - np.log10(lo))) + 1)
    return np.logspace(np.log10(lo), np.log10(hi), n)


def _group_delay_from_zpk(z: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Analytic group delay: tau(w) = -d/dw arg H(jw).

    For H(s) = prod(s-z)/prod(s-p),  tau(w) = Re[ sum 1/(jw - p) - sum 1/(jw - z) ].

    At a transmission zero the delay spikes to +/-inf; we clamp those samples to
    a large finite value so plots and downstream math stay well-behaved.
    """
    w = np.atleast_1d(np.asarray(w, dtype=float))
    if not len(p) and not len(z):
        return np.zeros_like(w)
    s = 1j * w[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        pole_term = np.sum(1.0 / (s - p[None, :]), axis=1) if len(p) else 0.0
        zero_term = np.sum(1.0 / (s - z[None, :]), axis=1) if len(z) else 0.0
    tau = np.real(pole_term - zero_term)
    # Clamp +/-inf spikes to +/-1e6 and NaN (0/0 exact zero hit) to 0.0.
    tau = np.where(
        np.isfinite(tau),
        tau,
        np.where(np.isnan(tau), 0.0, np.sign(tau) * 1e6),
    )
    return tau


def analyze(proto: Prototype, w: np.ndarray | None = None,
            points_per_decade: int = 24,
            floor_db: float | None = -240.0) -> FrequencyResponse:
    """Evaluate the response of *proto* over sweep *w* (rad/s).

    Magnitude and phase are evaluated **in the log domain directly from the
    zpk model** —  log|H| = log|k| + Σ log|jw−z| − Σ log|jw−p|  — which is
    overflow-proof at any filter order (polynomial-coefficient evaluation
    overflows above ~N=30; auto-order designs can reach far higher).
    Phase accumulates continuous per-factor angles without destructive
    modulo-2π re-wrapping (preventing 360° aliasing on narrowband or
    high-order sweeps).  Group delay is analytic (see
    ``_group_delay_from_zpk``).
    """
    if w is None:
        mags = np.concatenate((
            np.abs(proto.poles),
            np.abs(proto.zeros[np.abs(proto.zeros) > 0]) if len(proto.zeros) else np.array([]),
        )) if (len(proto.poles) or len(proto.zeros)) else np.array([1.0])
        mags = mags[mags > 0]
        if len(mags):
            lo = float(np.min(mags)) / 100.0
            hi = float(np.max(mags)) * 100.0
            n = max(2, int(points_per_decade * (np.log10(hi) - np.log10(lo))) + 1)
            w = np.logspace(np.log10(lo), np.log10(hi), n)
        else:
            w = default_sweep(1.0, points_per_decade=points_per_decade)
    w = np.atleast_1d(np.asarray(w, dtype=float))

    s = 1j * w[:, None]
    gain = float(proto.gain)

    # -- magnitude: sum of logs (no overflow, no underflow) ----------------
    log_mag = np.full(w.shape, np.log(abs(gain)) if gain != 0.0 else -np.inf)
    with np.errstate(divide="ignore"):
        if len(proto.zeros):
            log_mag += np.sum(np.log(np.abs(s - proto.zeros[None, :])), axis=1)
        if len(proto.poles):
            log_mag -= np.sum(np.log(np.abs(s - proto.poles[None, :])), axis=1)
    mag_db = (20.0 / np.log(10.0)) * log_mag
    if floor_db is not None:
        mag_db = np.maximum(mag_db, float(floor_db))

    # -- phase: continuous factor-angle sum (no modulo-2pi aliasing) -------
    phase = np.full(w.shape, np.angle(gain) if gain != 0.0 else 0.0)
    if len(proto.zeros):
        # Continuous per-zero angle; jw-axis zeros jump cleanly by +pi
        # across w = Im(z).
        z_ang = np.angle(s - proto.zeros[None, :])
        phase += np.sum(z_ang, axis=1)
    if len(proto.poles):
        # For LHP poles Re(s - p) = -Re(p) > 0, angle(s - p) lies strictly
        # inside (-pi/2, +pi/2) — already continuous with zero branch cuts.
        phase -= np.sum(np.angle(s - proto.poles[None, :]), axis=1)
    phase_deg = np.degrees(phase)

    tau = _group_delay_from_zpk(proto.zeros, proto.poles, w)

    return FrequencyResponse(
        w=w,
        f_hz=w / (2.0 * np.pi),
        mag_db=mag_db,
        phase_deg=phase_deg,
        group_delay=tau,
    )