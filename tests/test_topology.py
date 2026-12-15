"""Verification for topology synthesis (component values -> pole locations)."""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.core import Approximation, FilterSpec, FilterType, design_prototype
from filterbench.topology import (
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
    tow_thomas,
    twin_t_notch,
    twin_t_notch_poles,
    twin_t_notch_transfer,
    twin_t_notch_zeros,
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
    assert np.allclose(b / a[0], [sk.K, 0, 0], atol=1e-12)  # numerator = K s^2
    # DC gain (s=0) must be 0 for a high-pass.
    _, h_dc = _sig.freqs(b, a, worN=[1e-9])
    assert abs(h_dc[0]) < 1e-6
    # High-frequency gain -> K.
    _, h_hf = _sig.freqs(b, a, worN=[1e9])
    assert abs(h_hf[0]) == pytest.approx(sk.K, rel=1e-3)


def _sk_lp_nodal(R1, R2, C1, C2, K, s):
    """Sallen-Key LP by nodal analysis: Vin--R1--A--R2--B(=V+); C1: A->Vout;
    C2: B->GND; Vout = K*V+.  Solves the 3x3 complex system, Vin = 1."""
    A = np.array([
        [1 / R1 + 1 / R2 + s * C1, -1 / R2, -s * C1],
        [-1 / R2, 1 / R2 + s * C2, 0.0],
        [0.0, -K, 1.0],
    ], dtype=complex)
    b = np.array([1 / R1, 0.0, 0.0], dtype=complex)
    return np.linalg.solve(A, b)[2]


def _sk_hp_nodal(R1, R2, C1, C2, K, s):
    """Sallen-Key HP by nodal analysis: Vin--C1--A--C2--B(=V+); R1: A->Vout;
    R2: B->GND; Vout = K*V+.  Solves the 3x3 complex system, Vin = 1."""
    A = np.array([
        [s * C1 + s * C2 + 1 / R1, -s * C2, -1 / R1],
        [-s * C2, s * C2 + 1 / R2, 0.0],
        [0.0, -K, 1.0],
    ], dtype=complex)
    b = np.array([s * C1, 0.0, 0.0], dtype=complex)
    return np.linalg.solve(A, b)[2]


@pytest.mark.parametrize("q", [0.707, 1.0, 2.0, 5.0])
def test_sallen_key_lp_transfer_matches_nodal(q):
    """The LP closed form must equal a direct nodal solve of the circuit —
    not just its poles (a numerator scale error is invisible to poles)."""
    w0 = 2 * np.pi * 1000
    C = 10e-9
    sk = sallen_key_lp(w0, q, C=C)
    for w in np.logspace(np.log10(w0 / 100), np.log10(w0 * 100), 40):
        s = 1j * w
        h_ref = _sk_lp_nodal(sk.R1, sk.R2, sk.C1, sk.C2, sk.K, s)
        assert sk.h(s) == pytest.approx(h_ref, rel=1e-10, abs=1e-14)
    # Endpoints: DC gain K, HF roll-off to 0.
    assert sk.h(0j) == pytest.approx(sk.K, rel=1e-12)
    assert abs(sk.h(1j * 1e9)) < 1e-3 * sk.K


@pytest.mark.parametrize("q", [0.707, 1.0, 2.0, 5.0])
def test_sallen_key_hp_transfer_matches_nodal(q):
    """The HP closed form must equal a direct nodal solve — pins the
    numerator scale (HF gain -> K), which pole-only checks cannot see."""
    w0 = 2 * np.pi * 1000
    C = 10e-9
    sk = sallen_key_hp(w0, q, C=C)
    for w in np.logspace(np.log10(w0 / 100), np.log10(w0 * 100), 40):
        s = 1j * w
        h_ref = _sk_hp_nodal(sk.R1, sk.R2, sk.C1, sk.C2, sk.K, s)
        assert sk.h(s) == pytest.approx(h_ref, rel=1e-10, abs=1e-14)
    # Endpoints: DC blocked (two zeros at the origin), HF gain -> K.
    # (At 1e11 rad/s the residual (w0/Q)/w term is ~6e-8 — far below tol.)
    assert sk.h(0j) == 0.0
    assert sk.h(1j * 1e11) == pytest.approx(sk.K, rel=1e-6)


def test_bandstop_pair_sum_is_the_documented_notch():
    """LP + HP summed (the bandstop_pair recipe) must equal
    K·(s²+w0²)/D̃(s): notch zeros at ±j·w0, poles at the target pair.
    Built from the nodal-verified closed forms, end to end."""
    w0 = 2 * np.pi * 1000
    q = 2.0
    C = 10e-9
    bs = bandstop_pair(w0, q, C=C)
    sk = bs.section
    lp = sallen_key_lp(w0, q, C=C)
    hp = sallen_key_hp(w0, q, C=C)
    for w in np.logspace(np.log10(w0 / 100), np.log10(w0 * 100), 40):
        s = 1j * w
        h_sum = _sk_lp_nodal(lp.R1, lp.R2, lp.C1, lp.C2, lp.K, s) \
            + _sk_hp_nodal(hp.R1, hp.R2, hp.C1, hp.C2, hp.K, s)
        d_tilde = s**2 + (w0 / q) * s + w0**2
        h_doc = lp.K * (s**2 + w0**2) / d_tilde
        assert h_sum == pytest.approx(h_doc, rel=1e-9, abs=1e-12)
    # The zero itself: |H(j w0)| = 0 (exact by the formula, float-noise here).
    s_z = 1j * w0
    h_at_zero = lp.h(s_z) + hp.h(s_z)
    assert abs(h_at_zero) < 1e-9 * lp.K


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


def _mfb_bp_nodal(R1, R2, R3, C, s):
    """MFB BP by nodal analysis: R1 Vin->A; C1 A->INV; R2 A->GND;
    C2 Vout->A; R3 Vout->INV; ideal inverting op-amp at INV (virtual
    ground, zero input current).  Solves the 2x2 complex system, Vin = 1:

        node A:  V_A·(1/R1 + 2sC + 1/R2) − V_out·sC = Vin/R1
        INV:     sC·V_A + V_out/R3 = 0
    """
    A = np.array([
        [1 / R1 + 2 * s * C + 1 / R2, -s * C],
        [s * C, 1 / R3],
    ], dtype=complex)
    b = np.array([1 / R1, 0.0], dtype=complex)
    return np.linalg.solve(A, b)[1]


@pytest.mark.parametrize("q,gain", [(1.0, 1.0), (2.0, 1.0), (5.0, 2.0),
                                    (10.0, 0.5)])
def test_mfb_bp_transfer_matches_nodal(q, gain):
    """The MFB BP closed form must equal a direct nodal solve of the
    physical circuit — the numerator/denominator scales pinned against the
    hardware, not just the poles (pole checks miss numerator errors)."""
    w0 = 2 * np.pi * 1000
    m = mfb_bp(w0, q, gain, C=10e-9)
    for w in np.logspace(np.log10(w0 / 100), np.log10(w0 * 100), 40):
        s = 1j * w
        h_ref = _mfb_bp_nodal(m.R1, m.R2, m.R3, m.C, s)
        a1 = 2.0 / (m.R3 * m.C)
        w0sq = (1 / m.R1 + 1 / m.R2) / (m.R3 * m.C**2)
        h_doc = -(s / (m.R1 * m.C)) / (s**2 + a1 * s + w0sq)
        assert h_doc == pytest.approx(h_ref, rel=1e-10, abs=1e-14)
    # Origin zero and HF roll-off: H(0) = 0, |H| -> 0 as w -> inf.
    assert _mfb_bp_nodal(m.R1, m.R2, m.R3, m.C, 1e-9j) == \
        pytest.approx(0.0, abs=1e-9)
    assert abs(_mfb_bp_nodal(m.R1, m.R2, m.R3, m.C, 1e9j)) < 1e-3 * gain


def test_mfb_bp_equals_tow_thomas_bandpass():
    """The Tow-Thomas block synthesized from (w0, q, |centre_gain|, C)
    reproduces the MFB BP transfer exactly — the equivalence that lets
    the SPICE export place the 3-op-amp TT block (static R/C/E/G only)
    where the physical 1-op-amp MFB would go.  Pins R1 identity, the
    shared denominator coefficients, the centre gain, and the full
    band-pass response on a grid."""
    from filterbench.active_cascade import _stage_poly
    for w0, q, gain in [(2 * np.pi * 1000, 1.0, 1.0),
                        (2 * np.pi * 866.0254, 2.0, 0.9),
                        (2 * np.pi * 3464.1, 5.0, 0.5)]:
        m = mfb_bp(w0, q, gain, C=10e-9)
        tt = tow_thomas(w0, q, bp_gain=gain, cap=10e-9, lp_gain=1.0)
        # component-level identities
        assert tt.R1 == pytest.approx(m.R1, rel=1e-12)
        assert tt.omega0 == pytest.approx(m.omega0, rel=1e-12)
        assert tt.q == pytest.approx(m.q, rel=1e-12)
        assert tt.centre_gain == pytest.approx(m.centre_gain, rel=1e-10)
        # the hardware polynomials (what export verification compares):
        num_m, den_m = _stage_poly(m)
        for w in np.logspace(np.log10(w0 / 100), np.log10(w0 * 100), 40):
            s = 1j * w
            h_mfb = np.polyval(num_m, s) / np.polyval(den_m, s)
            assert tt.h_bp(s) == pytest.approx(h_mfb, rel=1e-10, abs=1e-14)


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


# ---------------------------------------------------------------------------
# Passive twin-T notch (balanced, Q = 1/4, pole-zero cancellation)
# ---------------------------------------------------------------------------

def _twin_t_target(s, w0):
    """The classic 2nd-order twin-T notch H(s) = (s^2+w0^2)/(s^2+4 w0 s+w0^2)."""
    return (s ** 2 + w0 ** 2) / (s ** 2 + 4.0 * w0 * s + w0 ** 2)


def test_twin_t_balanced_ratios():
    """The synthesis must hit the balanced twin-T ratios exactly:
    R1 = R2 = R, R3 = R/2, C1 = C2 = C, C3 = 2C, with w0 = 1/(R C)."""
    w0 = 2 * np.pi * 1000
    C = 10e-9
    tt = twin_t_notch(w0, C=C)
    R = 1.0 / (w0 * C)
    assert tt.R1 == pytest.approx(R, rel=1e-12)
    assert tt.R2 == pytest.approx(R, rel=1e-12)
    assert tt.R3 == pytest.approx(R / 2, rel=1e-12)
    assert tt.C1 == pytest.approx(C, rel=1e-12)
    assert tt.C2 == pytest.approx(C, rel=1e-12)
    assert tt.C3 == pytest.approx(2 * C, rel=1e-12)
    assert tt.omega0 == pytest.approx(w0, rel=1e-12)
    assert tt.q == pytest.approx(0.25, rel=1e-12)


@pytest.mark.parametrize("f0", [100.0, 1000.0, 10_000.0])
def test_twin_t_notch_at_target_frequency(f0):
    """|H(j w0)| ~ 0 (deep notch) and the response tracks the closed-form
    2nd-order target over four decades around the notch."""
    w0 = 2 * np.pi * f0
    tt = twin_t_notch(w0, C=10e-9)
    # deep null exactly at the notch
    assert abs(twin_t_notch_transfer(tt, np.array([w0]))[0]) < 1e-9
    # full response == (s^2+w0^2)/(s^2+4 w0 s+w0^2)
    w = np.logspace(np.log10(w0 / 1e4), np.log10(w0 * 1e4), 400)
    H = twin_t_notch_transfer(tt, w)
    target = _twin_t_target(1j * w, w0)
    assert np.allclose(H, target, rtol=1e-9, atol=1e-12)


def test_twin_t_passband_unity_gain():
    """A passive twin-T is lossless in the passband: |H| -> 1 at DC and HF."""
    w0 = 2 * np.pi * 1000
    tt = twin_t_notch(w0, C=10e-9)
    for w in (w0 * 1e-4, w0 * 1e4):
        assert abs(twin_t_notch_transfer(tt, np.array([w]))[0]) == pytest.approx(
            1.0, abs=1e-3)


def test_twin_t_zeros_are_notch_pair_plus_cancellation():
    """Raw 3rd-order zeros: the +-j w0 notch pair and one real zero at -w0
    (which cancels a pole)."""
    w0 = 2 * np.pi * 1000
    tt = twin_t_notch(w0, C=10e-9)
    zeros = twin_t_notch_zeros(tt)
    assert len(zeros) == 3
    # the +-j w0 pair
    jw = zeros[np.abs(zeros.real) < 1e-6 * w0]
    assert len(jw) == 2
    assert np.allclose(np.abs(jw.imag), w0, rtol=1e-9)
    assert np.allclose(jw.real, 0.0, atol=1e-6 * w0)
    # the real zero at -w0
    real_z = zeros[np.abs(zeros.imag) < 1e-6 * w0]
    assert any(z == pytest.approx(-w0, rel=1e-9) for z in real_z)


def test_twin_t_pole_zero_cancellation_and_q():
    """The balanced twin-T is 3rd-order raw but reduces to 2nd-order: the real
    pole at -w0 cancels the real zero at -w0, and the surviving pair satisfies
    product = w0^2, sum = -4 w0  =>  Q = 1/4."""
    w0 = 2 * np.pi * 1000
    tt = twin_t_notch(w0, C=10e-9)
    poles = twin_t_notch_poles(tt)
    assert len(poles) == 3
    # one pole sits exactly at -w0 (the cancelled mode)
    idx = int(np.argmin(np.abs(poles + w0)))
    assert poles[idx] == pytest.approx(-w0, rel=1e-9)
    effective = np.delete(poles, idx)
    # surviving pair: s^2 + 4 w0 s + w0^2  =>  sum = -4 w0, product = w0^2
    assert np.sum(effective) == pytest.approx(-4 * w0, rel=1e-6)
    assert np.prod(effective) == pytest.approx(w0 ** 2, rel=1e-6)
    # Q from the denominator's s-coefficient: w0/Q = -sum  =>  Q = 1/4
    Q = w0 / (-np.sum(effective))
    assert Q == pytest.approx(0.25, rel=1e-6)


def test_twin_t_rejects_bad_input():
    with pytest.raises(ValueError):
        twin_t_notch(0.0, C=10e-9)
    with pytest.raises(ValueError):
        twin_t_notch(-1.0, C=10e-9)
    with pytest.raises(ValueError):
        twin_t_notch(2 * np.pi * 1000, C=0.0)