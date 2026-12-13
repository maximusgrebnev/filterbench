"""Frequency-response evaluation from a zero-pole-gain model.

Given a :class:`~filterlab.core.prototype.Prototype`, compute magnitude (dB),
phase, and group delay over a frequency sweep.  This is the numeric core that
both the plot widget and any batch/verification script consume.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as _sig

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
        """Interpolate (mag_db, phase_deg) at a given frequency."""
        i = int(np.argmin(np.abs(self.f_hz - f_target_hz)))
        return float(self.mag_db[i]), float(self.phase_deg[i])


def default_sweep(w_corner: float, points_per_decade: int = 24,
                  decades_below: float = 2.0, decades_above: float = 2.0) -> np.ndarray:
    """Log-spaced sweep centered on ``w_corner`` (rad/s)."""
    lo = w_corner / 10**decades_below
    hi = w_corner * 10**decades_above
    n = int(points_per_decade * (np.log10(hi) - np.log10(lo))) + 1
    return np.logspace(np.log10(lo), np.log10(hi), n)


def _group_delay_from_zpk(z: np.ndarray, p: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Analytic group delay: tau(w) = -d/dw arg H(jw).

    For H(s) = prod(s-z)/prod(s-p),  tau(w) = Re[ sum 1/(jw - p) - sum 1/(jw - z) ].

    At a transmission zero the delay spikes to +/-inf; we clamp those samples to
    a large finite value so plots and downstream math stay well-behaved.
    """
    if not len(p) and not len(z):
        return np.zeros_like(w)
    s = 1j * w[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        pole_term = np.sum(1.0 / (s - p[None, :]), axis=1) if len(p) else 0.0
        zero_term = np.sum(1.0 / (s - z[None, :]), axis=1) if len(z) else 0.0
    tau = np.real(pole_term - zero_term)
    # Clamp any non-finite spikes (at transmission zeros) to a bounded value.
    tau = np.where(np.isfinite(tau), tau, np.sign(tau + 1e-30) * 1e6)
    return tau


def analyze(proto: Prototype, w: np.ndarray | None = None,
            points_per_decade: int = 24) -> FrequencyResponse:
    """Evaluate the response of *proto* over sweep *w* (rad/s)."""
    if w is None:
        # Pick a sensible corner from the pole magnitudes.
        corner = float(np.max(np.abs(proto.poles))) if len(proto.poles) else 1.0
        w = default_sweep(corner, points_per_decade=points_per_decade)

    # Build transfer-function coefficients and use scipy's fast frequency eval.
    b, a = _sig.zpk2tf(proto.zeros, proto.poles, proto.gain)
    _, h = _sig.freqs(b, a, worN=w)

    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_deg = np.degrees(np.unwrap(np.angle(h)))
    tau = _group_delay_from_zpk(proto.zeros, proto.poles, w)

    return FrequencyResponse(
        w=w,
        f_hz=w / (2.0 * np.pi),
        mag_db=mag_db,
        phase_deg=phase_deg,
        group_delay=tau,
    )