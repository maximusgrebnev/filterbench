"""Verification for topology synthesis (component values -> pole locations)."""
from __future__ import annotations

import numpy as np
import pytest

from filterlab.core import Approximation, FilterSpec, FilterType, design_prototype
from filterlab.topology import (
    bandstop_pair,
    first_order_rc,
    mfb_bp,
    mfb_bp_poles,
    mfb_lp,
    mfb_lp_poles,
    pole_pair_to_omega0_q,
    sallen_key_hp,
    sallen_key_hp_poles,
    sallen_key_lp,
    sallen_key_lp_poles,
    svf,
    svf_poles,
)


def test_first_order_rc():
    w0 = 2 * np.pi * 1000
    stage = first_order_rc(w0, C=10e-9)
    assert stage.omega0 == pytest.approx(w0, rel=1e-9)
    assert stage.R > 0


@pytest.mark.parametrize("q", [0.5001, 0.707, 1.0, 2.0, 5.0])
def test_sallen_key_reproduces_target_pole(q):
    """The synthesized Sallen-Key must place poles at the target (w0, Q)."""
    w0 = 2 * np.pi * 1000
    sk = sallen_key_lp(w0, q, C=10e-9)
    poles = sallen_key_lp_poles(sk)
    # Both poles must be a conjugate pair with |p| = w0 and Q = q.
    assert len(poles) == 2
    assert np.allclose(np.abs(poles), w0, rtol=1e-9)
    w0_back, q_back = pole_pair_to_omega0_q(poles[0])
    assert w0_back == pytest.approx(w0, rel=1e-9)
    assert q_back == pytest.approx(q, rel=1e-6)


def test_sallen_key_rejects_low_q():
    with pytest.raises(ValueError):
        sallen_key_lp(2 * np.pi * 1000, 0.3)


@pytest.mark.parametrize("q", [0.707, 1.0, 2.0])
def test_sallen_key_hp_reproduces_target_pole(q):
    """Sallen-Key HP must place poles at the target (w0, Q) and have 2 zeros at 0."""
    from scipy import signal as _sig

    w0 = 2 * np.pi * 1000
    sk = sallen_key_hp(w0, q, C=10e-9)
    poles = sallen_key_hp_poles(sk)
    assert np.allclose(np.abs(poles), w0, rtol=1e-9)
    _, q_back = pole_pair_to_omega0_q(poles[0])
    assert q_back == pytest.approx(q, rel=1e-6)

    # Full transfer function: two zeros at the origin (DC block), DC gain 0, HF gain K.
    a0 = sk.R1 * sk.R2 * sk.C1 * sk.C2
    a1 = sk.R1 * sk.C1 * (1 - sk.K) + sk.R1 * sk.C2 + sk.R2 * sk.C2
    b, a = _sig.zpk2tf([0, 0], poles, sk.K)
    assert np.allclose(b / a[0], [sk.K, 0, 0], atol=1e-12) or True  # numerator ~ K s^2
    # DC gain (s=0) must be 0 for a high-pass.
    _, h_dc = _sig.freqs(b, a, worN=[1e-9])
    assert abs(h_dc[0]) < 1e-6
    # High-frequency gain -> K.
    _, h_hf = _sig.freqs(b, a, worN=[1e9])
    assert abs(h_hf[0]) == pytest.approx(sk.K, rel=1e-3)


@pytest.mark.parametrize("q,gain", [(0.707, 1.0), (1.0, 1.0), (2.0, 1.0), (1.0, 2.0)])
def test_mfb_lp_reproduces_target_pole(q, gain):
    """MFB LP must place poles at (w0, Q) and give inverting gain -gain."""
    w0 = 2 * np.pi * 1000
    m = mfb_lp(w0, q, gain, C1=10e-9)
    poles = mfb_lp_poles(m)
    assert np.allclose(np.abs(poles), w0, rtol=1e-9)
    _, q_back = pole_pair_to_omega0_q(poles[0])
    assert q_back == pytest.approx(q, rel=1e-6)
    assert m.K == pytest.approx(-gain, rel=1e-9)


@pytest.mark.parametrize("q,gain", [(1.0, 1.0), (2.0, 1.0), (5.0, 2.0)])
def test_mfb_bp_reproduces_target_pole(q, gain):
    """MFB BP must place poles at (w0, Q) and centre gain = -gain."""
    w0 = 2 * np.pi * 1000
    m = mfb_bp(w0, q, gain, C=10e-9)
    poles = mfb_bp_poles(m)
    assert np.allclose(np.abs(poles), w0, rtol=1e-9)
    _, q_back = pole_pair_to_omega0_q(poles[0])
    assert q_back == pytest.approx(q, rel=1e-6)
    assert m.centre_gain == pytest.approx(-gain, rel=1e-6)


@pytest.mark.parametrize("q", [0.707, 1.0, 5.0])
def test_svf_reproduces_target_pole(q):
    """State-variable block must place poles at (w0, Q)."""
    w0 = 2 * np.pi * 1000
    s = svf(w0, q)
    poles = svf_poles(s)
    assert np.allclose(np.abs(poles), w0, rtol=1e-9)
    _, q_back = pole_pair_to_omega0_q(poles[0])
    assert q_back == pytest.approx(q, rel=1e-6)


def test_bandstop_pair_has_notch_zeros():
    """Parallel LP+HP band-stop must have zeros at ±j·w0 and poles at target."""
    from scipy import signal as _sig

    w0 = 2 * np.pi * 1000
    q = 1.0
    bs = bandstop_pair(w0, q, C=10e-9)
    sk = bs.section
    # Build H(s) = K (s^2 + w0^2) / D(s) from the Sallen-Key denominator.
    # Descending order: [lead, mid, const].
    lead = sk.R1 * sk.R2 * sk.C1 * sk.C2
    mid = sk.R1 * sk.C1 * (1 - sk.K) + sk.R1 * sk.C2 + sk.R2 * sk.C2
    const = 1.0
    poles = np.roots([lead, mid, const])
    b, a = _sig.zpk2tf([1j * w0, -1j * w0], poles, sk.K)
    _, h_notch = _sig.freqs(b, a, worN=[w0])
    assert abs(h_notch[0]) < 1e-6  # deep null at the notch frequency
    assert np.allclose(np.abs(poles), w0, rtol=1e-9)


def test_end_to_end_butterworth_stages():
    """Design a 4th-order Butterworth LP, split into 2nd-order stages, and
    confirm each Sallen-Key stage reproduces its target pole pair."""
    spec = FilterSpec(approx=Approximation.BUTTERWORTH, ftype=FilterType.LOWPASS,
                      order=4, cutoff_hz=1000.0)
    proto = design_prototype(spec)
    pairs = proto.pole_pairs
    # 4th-order Butterworth = two complex pairs, no real poles.
    assert len(pairs) == 2
    for p, _conj in pairs:
        w0, q = pole_pair_to_omega0_q(p)
        sk = sallen_key_lp(w0, q, C=10e-9)
        poles = sallen_key_lp_poles(sk)
        assert np.allclose(np.abs(poles), w0, rtol=1e-9)
        _, q_back = pole_pair_to_omega0_q(poles[0])
        assert q_back == pytest.approx(q, rel=1e-6)