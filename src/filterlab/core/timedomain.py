"""Time-domain response (step / impulse) of analog prototypes.

The frequency response (:mod:`filterlab.core.response`) fully characterises a
stable filter, but settling behaviour is what bench work actually measures.
Given the (b, a) polynomial form — exact algebra from zpk, with the same
float64 overflow contract as :mod:`filterlab.core.tf` — the response is the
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

import numpy as np
from scipy import signal as _sig

from .prototype import Prototype
from .tf import transfer_function

__all__ = ["TimeResponse", "step_response", "impulse_response",
           "dc_gain"]


@dataclass
class TimeResponse:
    """Sampled time response.

    Attributes
    ----------
    t:
        Time vector.  Seconds for analog designs; for digital designs the
        caller gets sample-index time ``n/fs`` (see
        :meth:`filterlab.digital.DigitalFilter.time_response`).
    y:
        Response samples (unit step or unit impulse excitation).
    """

    t: np.ndarray
    y: np.ndarray

    @property
    def final_value(self) -> float:
        """Last sample — the steady-state value (stable designs only)."""
        return float(self.y[-1])

    def settling_time(self, band: float = 0.02) -> float:
        """Last time the response leaves a ±band·|final| window (seconds).

        2% band by default (the classic settling-time definition).  Returns
        the final sample's time if the response never re-enters the band.
        """
        fv = self.final_value
        if fv == 0.0:
            return float(self.t[-1])
        lo, hi = fv * (1.0 - band), fv * (1.0 + band)
        inside = (self.y >= lo) & (self.y <= hi)
        if not np.any(inside):
            return float(self.t[-1])
        # Last index from which the response stays inside the band.
        last_out = int(np.max(np.where(~inside)[0])) if np.any(~inside) else -1
        return float(self.t[min(last_out + 1, len(self.t) - 1)])


def dc_gain(proto: Prototype) -> float:
    """H(0) = gain·Π(−z)/Π(−p), evaluated in the log domain (overflow-proof)."""
    z = np.asarray(proto.zeros, dtype=complex)
    p = np.asarray(proto.poles, dtype=complex)
    if len(z) and np.any(z == 0):
        return 0.0          # transmission zero at DC (bandpass/highpass-style)
    log_mag = np.log(abs(float(proto.gain))) if proto.gain != 0.0 else -np.inf
    angle = 0.0
    if len(z):
        d = -z
        log_mag += float(np.sum(np.log(np.abs(d))))
        angle += float(np.sum(np.angle(d)))
    if len(p):
        d = -p
        log_mag -= float(np.sum(np.log(np.abs(d))))
        angle -= float(np.sum(np.angle(d)))
    mag = float(np.exp(np.clip(log_mag, -700.0, 700.0)))
    return mag if np.cos(angle) >= 0.0 else -mag


def _time_vector(proto: Prototype, points: int) -> np.ndarray:
    """0 … 6/slowest-decay-time, ``points`` samples (settling well covered)."""
    if len(proto.poles):
        sigma = float(np.min(-proto.poles.real))
        t_max = 6.0 / sigma if sigma > 0 else 10.0
    else:
        t_max = 10.0
    return np.linspace(0.0, t_max, points)


def _lti(proto: Prototype):
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    return (b, a)


def step_response(proto: Prototype, t: np.ndarray | None = None,
                  points: int = 2001) -> TimeResponse:
    """Unit-step response of *proto* over ``t`` (seconds, starting at 0)."""
    if t is None:
        t = _time_vector(proto, points)
    t = np.asarray(t, dtype=float)
    _, y = _sig.step(_lti(proto), T=t)
    return TimeResponse(t=t, y=np.asarray(y, dtype=float))


def impulse_response(proto: Prototype, t: np.ndarray | None = None,
                     points: int = 2001) -> TimeResponse:
    """Unit-impulse response of *proto* over ``t`` (seconds, starting at 0).

    For proper-but-not-strictly-proper designs (e.g. band-stop, where the
    numerator and denominator degrees match) the response contains a Dirac
    term at t = 0; scipy places the feed-through value in the first sample.
    """
    if t is None:
        t = _time_vector(proto, points)
    t = np.asarray(t, dtype=float)
    _, y = _sig.impulse(_lti(proto), T=t)
    return TimeResponse(t=t, y=np.asarray(y, dtype=float))
