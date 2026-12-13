"""Verification suite for the FilterLab synthesis core.

Each test checks a filter against the *defining property* of its approximation,
so a wrong pole formula fails loudly instead of silently producing bad designs.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterlab.core import (
    Approximation,
    FilterSpec,
    FilterType,
    analyze,
    design_prototype,
)
from filterlab.core.prototype import _reverse_bessel_coeffs, prototype_for_approx


def _lp_spec(approx, order, cutoff_hz=1000.0, **kw) -> FilterSpec:
    return FilterSpec(approx=approx, ftype=FilterType.LOWPASS,
                      order=order, cutoff_hz=cutoff_hz, **kw)


# ---------------------------------------------------------------------------
# Stability / structure
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", [Approximation.BUTTERWORTH,
                                     Approximation.CHEBYSHEV1,
                                     Approximation.BESSEL])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 7, 8])
def test_poles_are_stable(approx, order):
    proto = design_prototype(_lp_spec(approx, order))
    assert len(proto.poles) == order
    assert np.all(np.real(proto.poles) < 0), "all poles must be in LHP"


def test_butterworth_pole_magnitude_unit():
    """Butterworth *prototype* poles lie on the unit circle (normalized)."""
    spec = _lp_spec(Approximation.BUTTERWORTH, 6)
    proto = prototype_for_approx(Approximation.BUTTERWORTH, 6, spec)
    assert np.allclose(np.abs(proto.poles), 1.0, atol=1e-12)


def test_bessel_recurrence_known_coeffs():
    """theta_2 = 3s^2 + 3s + 1  ->  descending coeffs [3, 3, 1]."""
    assert np.allclose(_reverse_bessel_coeffs(2), [3.0, 3.0, 1.0])


# ---------------------------------------------------------------------------
# Butterworth
# ---------------------------------------------------------------------------

def test_butterworth_minus3db_at_cutoff():
    spec = _lp_spec(Approximation.BUTTERWORTH, 5, cutoff_hz=1000.0)
    proto = design_prototype(spec)
    resp = analyze(proto, w=np.array([spec.omega_c()]))
    assert resp.mag_db[0] == pytest.approx(-3.0103, abs=1e-3)


def test_butterworth_dc_gain_zero_db():
    proto = design_prototype(_lp_spec(Approximation.BUTTERWORTH, 4))
    resp = analyze(proto, w=np.array([1e-6]))
    assert resp.mag_db[0] == pytest.approx(0.0, abs=1e-6)


def test_butterworth_rolloff_20n_db_per_decade():
    """Well past cutoff, attenuation grows ~20·N dB/decade."""
    n = 5
    spec = _lp_spec(Approximation.BUTTERWORTH, n)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    w1, w2 = 10 * wc, 100 * wc  # one decade apart, deep in the stopband
    m1 = analyze(proto, w=np.array([w1])).mag_db[0]
    m2 = analyze(proto, w=np.array([w2])).mag_db[0]
    assert (m1 - m2) == pytest.approx(20 * n, abs=1.0)


# ---------------------------------------------------------------------------
# Chebyshev Type I
# ---------------------------------------------------------------------------

def test_chebyshev1_passband_equiripple():
    """Passband gain must oscillate between 0 dB and -Rp dB."""
    rp = 1.0
    spec = _lp_spec(Approximation.CHEBYSHEV1, 5, rp_db=rp)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    w = np.linspace(wc * 1e-4, wc, 6000)  # full passband [0, wc]
    mag = analyze(proto, w=w).mag_db
    assert mag.max() == pytest.approx(0.0, abs=1e-3)
    assert mag.min() == pytest.approx(-rp, abs=1e-2)


def test_chebyshev1_stopband_attenuation():
    """At the band edge the response is at -Rp; beyond it it keeps falling."""
    rp = 0.5
    spec = _lp_spec(Approximation.CHEBYSHEV1, 4, rp_db=rp)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    edge = analyze(proto, w=np.array([wc])).mag_db[0]
    assert edge == pytest.approx(-rp, abs=1e-2)
    deep = analyze(proto, w=np.array([3 * wc])).mag_db[0]
    assert deep < edge - 20  # clearly attenuated


# ---------------------------------------------------------------------------
# Bessel
# ---------------------------------------------------------------------------

def test_bessel_group_delay_flat_at_dc():
    """Bessel's signature: group delay is maximally flat at DC."""
    proto = design_prototype(_lp_spec(Approximation.BESSEL, 5))
    # Evaluate group delay very close to DC and a bit further out.
    resp = analyze(proto, w=np.array([1e-4, 1e-3, 1e-2, 5e-2, 1e-1]))
    tau = resp.group_delay
    # Flatness: the change over the low-frequency region is small relative to tau[0].
    spread = (tau.max() - tau.min()) / abs(tau[0])
    assert spread < 0.05, f"group delay not flat enough: spread={spread}"


def test_bessel_dc_gain_zero_db():
    proto = design_prototype(_lp_spec(Approximation.BESSEL, 4))
    resp = analyze(proto, w=np.array([1e-6]))
    assert resp.mag_db[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Frequency transforms
# ---------------------------------------------------------------------------

def test_highpass_blocks_dc_passes_high():
    spec = FilterSpec(approx=Approximation.BUTTERWORTH, ftype=FilterType.HIGHPASS,
                      order=4, cutoff_hz=1000.0)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    lo = analyze(proto, w=np.array([wc / 100])).mag_db[0]
    hi = analyze(proto, w=np.array([wc * 100])).mag_db[0]
    cut = analyze(proto, w=np.array([wc])).mag_db[0]
    assert lo < -60, "highpass must strongly attenuate well below cutoff"
    assert hi == pytest.approx(0.0, abs=1e-3), "highpass gain -> 0 dB at high f"
    assert cut == pytest.approx(-3.0103, abs=1e-2), "-3 dB at cutoff"


def test_bandpass_peaks_at_center():
    spec = FilterSpec(approx=Approximation.BUTTERWORTH, ftype=FilterType.BANDPASS,
                      order=2, cutoff_hz=500.0, cutoff2_hz=2000.0)
    proto = design_prototype(spec)
    w0 = np.sqrt(spec.omega_c() * spec.omega_c2())
    center = analyze(proto, w=np.array([w0])).mag_db[0]
    far_lo = analyze(proto, w=np.array([w0 / 50])).mag_db[0]
    far_hi = analyze(proto, w=np.array([w0 * 50])).mag_db[0]
    assert center > far_lo + 20
    assert center > far_hi + 20


# ---------------------------------------------------------------------------
# Not-yet-implemented approximations must fail loudly, not silently.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", [Approximation.CHEBYSHEV2, Approximation.ELLIPTIC])
def test_unimplemented_approx_raise(approx):
    with pytest.raises(NotImplementedError):
        design_prototype(_lp_spec(approx, 4, rs_db=40, fstop_hz=2000))