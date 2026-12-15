"""Verification for delay-equalizer synthesis (roadmap #15, half two).

The equalizer is an all-pass cascade (|H| = 1 exactly, so the filter's
magnitude is untouched) fitted by bounded least squares so that filter +
equalizer delay is flat over the band.  Checks: fit quality on feasible
bands, exact all-pass magnitude, honest refusal on infeasible ones,
determinism, validation, and the report's internal consistency.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.allpass import (
    DelayEqualizerError,
    design_delay_equalizer,
    verify_allpass,
)
from filterbench.core import Approximation, FilterSpec, FilterType
from filterbench.core.prototype import design_prototype
from filterbench.core.response import _group_delay_from_zpk


def _bp(order, f1, f2):
    return design_prototype(FilterSpec(approx=Approximation.BUTTERWORTH,
                                       ftype=FilterType.BANDPASS, order=order,
                                       cutoff_hz=f1, cutoff2_hz=f2))


def _w_band(f1, f2, points=400):
    return np.linspace(2 * np.pi * f1, 2 * np.pi * f2, points)


# ---------------------------------------------------------------------------
# feasible bands
# ---------------------------------------------------------------------------

def test_narrow_bp_equalizes():
    proto = _bp(3, 800.0, 1200.0)
    rep = design_delay_equalizer(proto, (800.0, 1200.0), n_sections=3)
    assert rep.rms_pct < 2.0
    assert rep.target_delay > 0
    assert len(rep.omega0s) == 3 and len(rep.qs) == 3
    assert np.all(rep.qs > 0)
    w_lo, w_hi = 2 * np.pi * 800 / 4, 2 * np.pi * 1200 * 4
    assert np.all((rep.omega0s >= w_lo) & (rep.omega0s <= w_hi))
    assert rep.delay_shares.sum() == pytest.approx(1.0, rel=1e-9)


def test_equalizer_magnitude_is_flat_and_delay_flat():
    proto = _bp(3, 800.0, 1200.0)
    rep = design_delay_equalizer(proto, (800.0, 1200.0), n_sections=3)
    w = _w_band(800.0, 1200.0, 500)
    # |H| of the cascade is exactly 1 -> the filter's magnitude is untouched
    assert verify_allpass(rep.cascade, w) < 1e-12
    # total delay (filter + equalizer) tracks the flat target C
    tau_f = _group_delay_from_zpk(proto.zeros, proto.poles, w)
    tot = tau_f + rep.cascade.group_delay(w)
    dev = np.sqrt(np.mean((tot - rep.target_delay) ** 2))
    assert dev / rep.target_delay < 0.02


def test_lp_band_equalizes():
    proto = design_prototype(FilterSpec(approx=Approximation.BUTTERWORTH,
                                        ftype=FilterType.LOWPASS, order=5,
                                        cutoff_hz=1000.0))
    rep = design_delay_equalizer(proto, (200.0, 1000.0), n_sections=2)
    assert rep.rms_pct < 2.0


def test_wide_band_needs_more_sections():
    proto = _bp(3, 500.0, 2000.0)
    r2 = design_delay_equalizer(proto, (500.0, 2000.0), n_sections=2)
    r4 = design_delay_equalizer(proto, (500.0, 2000.0), n_sections=4)
    assert r2.rms_pct < 10.0
    assert r4.rms_pct < r2.rms_pct          # more bumps fit better here


# ---------------------------------------------------------------------------
# honest refusal
# ---------------------------------------------------------------------------

def test_refusal_on_infeasible_band():
    proto = _bp(7, 50.0, 20000.0)
    with pytest.raises(DelayEqualizerError, match="rms residual"):
        design_delay_equalizer(proto, (50.0, 20000.0), n_sections=2)


def test_refusal_message_carries_numbers():
    proto = _bp(5, 100.0, 8000.0)
    with pytest.raises(DelayEqualizerError) as exc:
        design_delay_equalizer(proto, (100.0, 8000.0), n_sections=1)
    msg = str(exc.value)
    assert "%" in msg and "tolerance" in msg


# ---------------------------------------------------------------------------
# determinism + validation + report
# ---------------------------------------------------------------------------

def test_deterministic_same_seed():
    proto = _bp(3, 800.0, 1200.0)
    a = design_delay_equalizer(proto, (800.0, 1200.0), n_sections=2, seed=7)
    b = design_delay_equalizer(proto, (800.0, 1200.0), n_sections=2, seed=7)
    assert np.allclose(a.omega0s, b.omega0s)
    assert np.allclose(a.qs, b.qs)
    assert a.target_delay == b.target_delay


def test_validation():
    proto = _bp(3, 800.0, 1200.0)
    with pytest.raises(ValueError):
        design_delay_equalizer(proto, (800.0, 1200.0), n_sections=0)
    with pytest.raises(ValueError):
        design_delay_equalizer(proto, (1200.0, 800.0))
    with pytest.raises(ValueError):
        design_delay_equalizer(proto, (0.0, 1200.0))
    with pytest.raises(ValueError):
        design_delay_equalizer(proto, (800.0, 1200.0), max_rms_pct=0.0)
    with pytest.raises(ValueError):
        design_delay_equalizer(proto, (800.0, 1200.0), points=4)


def test_describe_report():
    proto = _bp(3, 800.0, 1200.0)
    rep = design_delay_equalizer(proto, (800.0, 1200.0), n_sections=2)
    s = rep.describe()
    assert "Delay equalizer" in s and "residual" in s
    assert s.count("section ") == 2


def test_cascade_order_and_metadata():
    proto = _bp(3, 800.0, 1200.0)
    rep = design_delay_equalizer(proto, (800.0, 1200.0), n_sections=3)
    assert rep.cascade.order == 6           # 3 x 2nd-order
    assert rep.cascade.omega0 is None       # a cascade has no single resonance
    assert rep.band == pytest.approx((2 * np.pi * 800, 2 * np.pi * 1200))
