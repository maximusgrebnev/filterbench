"""Frequency-response evaluation from a zero-pole-gain model.

Given a :class:`~filterlab.core.prototype.Prototype`, compute magnitude (dB),
phase, and group delay over a frequency sweep.  This is the numeric core that
both the plot widget and any batch/verification script consume.
"""
from __future__ import annotations

from dataclasses import dataclass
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
        """Interpolate (mag_db, phase_deg) at a given frequency."""
        i = int(np.argmin(np.abs(self.f_hz - f_target_hz)))
        return float(self.mag_db[i]), float(self.phase_deg[i])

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
    """Evaluate the response of *proto* over sweep *w* (rad/s).

    Magnitude and phase are evaluated **in the log domain directly from the
    zpk model** —  log|H| = log|k| + Σ log|jw−z| − Σ log|jw−p|  — which is
    overflow-proof at any filter order (polynomial-coefficient evaluation
    overflows above ~N=30; auto-order designs can reach far higher).
    Phase is the principal-value sum of per-factor angles, unwrapped along
    the sweep.  Group delay is analytic (see ``_group_delay_from_zpk``).
    """
    if w is None:
        # Pick a sensible corner from the pole magnitudes.
        corner = float(np.max(np.abs(proto.poles))) if len(proto.poles) else 1.0
        w = default_sweep(corner, points_per_decade=points_per_decade)
    w = np.asarray(w, dtype=float)

    s = 1j * w[:, None]
    gain = float(proto.gain)

    # -- magnitude: sum of logs (no overflow, no underflow) ----------------
    log_mag = np.full(w.shape, np.log(abs(gain)) if gain != 0.0 else -np.inf)
    if len(proto.zeros):
        log_mag += np.sum(np.log(np.abs(s - proto.zeros[None, :])), axis=1)
    if len(proto.poles):
        log_mag -= np.sum(np.log(np.abs(s - proto.poles[None, :])), axis=1)
    # Same floor as the old linear-domain code: 20*log10(max(|H|, 1e-12)).
    mag_db = np.maximum(20.0 / np.log(10.0) * log_mag, -240.0)

    # -- phase: principal-value sum of factor angles, then unwrap ----------
    phase = np.full(w.shape, np.angle(gain) if gain != 0.0 else 0.0)
    if len(proto.zeros):
        phase += np.sum(np.angle(s - proto.zeros[None, :]), axis=1)
    if len(proto.poles):
        phase -= np.sum(np.angle(s - proto.poles[None, :]), axis=1)
    # Wrap to (-pi, pi] (matches np.angle of the product), then unwrap.
    phase = (phase + np.pi) % (2.0 * np.pi) - np.pi
    phase_deg = np.degrees(np.unwrap(phase))

    tau = _group_delay_from_zpk(proto.zeros, proto.poles, w)

    return FrequencyResponse(
        w=w,
        f_hz=w / (2.0 * np.pi),
        mag_db=mag_db,
        phase_deg=phase_deg,
        group_delay=tau,
    )