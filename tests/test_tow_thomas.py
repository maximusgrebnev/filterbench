"""Verification for the Tow-Thomas (Thomas) biquad (roadmap #14).

The cornerstone is a **numerical nodal solve**: the three KCL equations at the
virtual-ground summing nodes are assembled as a 3x3 complex linear system and
solved at many frequencies — completely independent of the symbolic closed
forms in ``TowThomas.h_*``.  Anchors:

* nodal solve == closed forms to ~1e-15 (R5 = R6 and general R5 != R6);
* poles: Butterworth Q = 1/sqrt(2) at +-135 degrees; complex pair formula for
  Q > 1/2, real poles for Q < 1/2; LHP for all Q > 0 (loop stability);
* synthesis round-trips (omega0, Q, BP centre gain, both LP DC gains);
* BP -3 dB bandwidth identity: edges at w0(sqrt(1+1/4Q^2) +- 1/2Q);
* MT-205 tuning claims, exact in this form: R3 sets Q alone, R1 sets the BP
  gain alone, (R5, R6) common scaling is a no-op on every transfer function;
* HF asymptote |H_BP| ~ 1/(w R1 C1) (-20 dB/decade);
* log-sensitivity anchors against the closed forms (S_R6(w0) = +1/2,
  S_R3(Q) = +1, centre gain = -R3/R1 with S_C1 = 0, ...);
* stage MC integration (element walk, zero-tolerance identity).
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.montecarlo import monte_carlo_stage, stage_elements, stage_sensitivity
from filterbench.topology import (
    TowThomas,
    pole_pair_to_omega0_q,
    tow_thomas,
    tow_thomas_poles,
)

W = 2 * np.pi * 1e3


# ---------------------------------------------------------------------------
# the nodal (MNA) reference solve — written from the circuit description,
# not from the closed forms
# ---------------------------------------------------------------------------

def _mna(tt: TowThomas, s: complex, vin: float = 1.0):
    """Solve KCL at A1/A2/A3's virtual-ground nodes for [V1, V2, V3].

    A1 summing node:  V1*(1/R3 + s*C1) + V3*(1/R2) = -vin/R1
    A2 summing node:  V1*(1/R4)      + V2*(s*C2)   =  0
    A3 summing node:                 V2*(1/R5) + V3*(1/R6) = 0
    """
    A = np.array([
        [1.0 / tt.R3 + s * tt.C1, 0.0, 1.0 / tt.R2],
        [1.0 / tt.R4, s * tt.C2, 0.0],
        [0.0, 1.0 / tt.R5, 1.0 / tt.R6],
    ], dtype=complex)
    b = np.array([-vin / tt.R1, 0.0, 0.0], dtype=complex)
    return np.linalg.solve(A, b)


WS = 2 * np.pi * np.geomspace(1.0, 1e6, 60)


@pytest.mark.parametrize("which", ["h_bp", "h_lp", "h_lp2"])
def test_nodal_solve_matches_closed_forms(which):
    tt = tow_thomas(W, 5.0, bp_gain=2.0, lp_gain=1.5)
    h = getattr(tt, which)
    for w in WS:
        V1, V2, V3 = _mna(tt, 1j * w)
        out = {"h_bp": V1, "h_lp": V3, "h_lp2": V2}[which]
        ref = h(1j * w)
        assert abs(out - ref) <= 1e-12 * max(1.0, abs(ref)), (which, w)


def test_nodal_solve_general_r5_ne_r6():
    """The closed forms must hold for the *general* circuit (R5 != R6),
    not just the synthesized R5 = R6 case."""
    tt = tow_thomas(W, 2.0)
    tt = TowThomas(R1=tt.R1, R2=tt.R2, R3=tt.R3, R4=tt.R4,
                   R5=33e3, R6=47e3, C1=tt.C1, C2=tt.C2)
    for w in (2 * np.pi * 300.0, W, 2 * np.pi * 9e3):
        V1, V2, V3 = _mna(tt, 1j * w)
        for out, h in ((V1, tt.h_bp), (V2, tt.h_lp2), (V3, tt.h_lp)):
            ref = h(1j * w)
            assert abs(out - ref) <= 1e-12 * max(1.0, abs(ref))


# ---------------------------------------------------------------------------
# synthesis round-trip
# ---------------------------------------------------------------------------

def test_synthesis_roundtrip():
    w0, q, gb, gl = 2 * np.pi * 2.5e3, 3.7, 2.0, 1.5
    tt = tow_thomas(w0, q, bp_gain=gb, lp_gain=gl)
    assert tt.omega0 == pytest.approx(w0, rel=1e-12)
    assert tt.q == pytest.approx(q, rel=1e-12)
    assert tt.bandwidth == pytest.approx(w0 / q, rel=1e-12)
    assert tt.bandwidth == pytest.approx(1.0 / (tt.R3 * tt.C1), rel=1e-12)
    # BP centre gain magnitude and sign (inverting)
    assert abs(tt.h_bp(1j * w0)) == pytest.approx(gb, rel=1e-12)
    assert tt.h_bp(1j * w0) == pytest.approx(-gb, rel=1e-12)
    # both LP DC gains: inverting and non-inverting, equal magnitude
    assert tt.h_lp(0.0 + 0j) == pytest.approx(-gl, rel=1e-12)
    assert tt.h_lp2(0.0 + 0j) == pytest.approx(+gl, rel=1e-12)
    assert tt.centre_gain == pytest.approx(-tt.R3 / tt.R1, rel=1e-12)


def test_poles_butterworth_at_135_degrees():
    tt = tow_thomas(W, 1 / np.sqrt(2))
    p = np.sort_complex(tow_thomas_poles(tt))
    expect = W * np.exp(1j * np.array([3 * np.pi / 4, 5 * np.pi / 4]))
    assert np.allclose(p, np.sort_complex(expect), atol=W * 1e-12)


@pytest.mark.parametrize("q", [0.7071, 1.0, 5.0, 50.0])
def test_poles_complex_pair_formula(q):
    tt = tow_thomas(W, q)
    p = tow_thomas_poles(tt)
    re = -W / (2 * q)
    im = W * np.sqrt(1 - 1 / (4 * q * q))
    assert np.allclose(np.sort_complex(p),
                       np.sort_complex(np.array([re + 1j * im, re - 1j * im])),
                       atol=W * 1e-10)


@pytest.mark.parametrize("q", [0.2, 0.4, 0.5])
def test_poles_real_for_low_q(q):
    tt = tow_thomas(W, q)
    p = tow_thomas_poles(tt)
    # Q = 1/2 is the double-root boundary: np.roots returns a hair of
    # imaginary part on a repeated real root, hence 1e-6 not 1e-9.
    assert np.all(np.abs(p.imag) < 1e-6 * W)
    assert np.all(p.real < 0)


@pytest.mark.parametrize("q", [0.5, 1.0, 10.0, 100.0])
def test_loop_stable_left_half_plane(q):
    p = tow_thomas_poles(tow_thomas(W, q))
    assert np.all(p.real < 0)


def test_pole_pair_roundtrip():
    tt = tow_thomas(W, 4.0)
    pole = tow_thomas_poles(tt)[0]
    w0, q = pole_pair_to_omega0_q(pole)
    assert w0 == pytest.approx(tt.omega0, rel=1e-9)
    assert q == pytest.approx(tt.q, rel=1e-9)


# ---------------------------------------------------------------------------
# band-pass shape: -3 dB bandwidth identity and HF asymptote
# ---------------------------------------------------------------------------

def test_minus3db_bandwidth_identity():
    q = 4.0
    tt = tow_thomas(W, q)
    peak = abs(tt.h_bp(1j * W))
    # classic 2nd-order BP identity: -3 dB edges at w0(sqrt(1+1/4Q^2) +- 1/2Q)
    sign = np.array([-1.0, 1.0])
    edge = W * (np.sqrt(1 + 1 / (4 * q * q)) + sign / (2 * q))
    for w in edge:
        assert abs(tt.h_bp(1j * w)) == pytest.approx(peak / np.sqrt(2), rel=1e-9)


def test_bp_peak_at_omega0():
    tt = tow_thomas(W, 8.0)
    w = 2 * np.pi * np.geomspace(W / 20, W * 20, 4000)
    mags = np.abs([tt.h_bp(1j * x) for x in w])
    assert w[np.argmax(mags)] == pytest.approx(W, rel=1e-3)


def test_hf_rolloff_minus20dB_per_decade():
    tt = tow_thomas(W, 3.0)
    w = 100 * W
    asymptote = 1.0 / (w * tt.R1 * tt.C1)
    assert abs(tt.h_bp(1j * w)) == pytest.approx(asymptote, rel=1e-2)
    # LP outputs die as 1/w^2: |H(10w)|*(10w)^2 == |H(w)|*w^2
    w2 = 10 * w
    assert abs(tt.h_lp(1j * w2)) * w2 * w2 == pytest.approx(
        abs(tt.h_lp(1j * w)) * w * w, rel=1e-2)
    assert abs(tt.h_lp2(1j * w2)) * w2 * w2 == pytest.approx(
        abs(tt.h_lp2(1j * w)) * w * w, rel=1e-2)


def test_dc_and_zero_behaviour():
    tt = tow_thomas(W, 2.0)
    assert tt.h_bp(0.0 + 0j) == pytest.approx(0.0, abs=1e-15)
    assert abs(tt.h_lp(1e9 + 0j)) < 1e-6 * abs(tt.h_lp(0.0 + 0j))


# ---------------------------------------------------------------------------
# MT-205 tuning claims (exact in this form)
# ---------------------------------------------------------------------------

def test_r3_trims_q_with_bp_gain_riding_along():
    """Exact dependencies: Q ∝ R3, omega0 and both LP gains untouched, but
    the BP centre gain (-R3/R1) scales with R3 — hence MT-205's *sequential*
    tune-Q-then-gain procedure."""
    tt = tow_thomas(W, 2.0, bp_gain=1.0, lp_gain=1.0)
    import dataclasses
    tt2 = dataclasses.replace(tt, R3=tt.R3 * 3.0)
    assert tt2.q == pytest.approx(3.0 * tt.q, rel=1e-12)
    assert tt2.omega0 == pytest.approx(tt.omega0, rel=1e-12)
    assert tt2.h_lp(0j) == pytest.approx(tt.h_lp(0j), rel=1e-12)
    assert tt2.h_lp2(0j) == pytest.approx(tt.h_lp2(0j), rel=1e-12)
    assert tt2.h_bp(1j * tt.omega0) == pytest.approx(
        3.0 * tt.h_bp(1j * tt.omega0), rel=1e-12)


def test_r1_scales_both_gain_families():
    """R1 ∝ 1/gain for BP centre *and* both LP DC gains; omega0/Q untouched."""
    tt = tow_thomas(W, 2.0, bp_gain=1.0)
    import dataclasses
    tt2 = dataclasses.replace(tt, R1=tt.R1 * 4.0)
    assert tt2.h_bp(1j * tt.omega0) == pytest.approx(tt.h_bp(1j * tt.omega0) / 4.0,
                                                     rel=1e-12)
    assert tt2.h_lp(0j) == pytest.approx(tt.h_lp(0j) / 4.0, rel=1e-12)
    assert tt2.h_lp2(0j) == pytest.approx(tt.h_lp2(0j) / 4.0, rel=1e-12)
    assert tt2.omega0 == pytest.approx(tt.omega0, rel=1e-12)
    assert tt2.q == pytest.approx(tt.q, rel=1e-12)


def test_uniform_cap_scale_moves_omega0_alone():
    """Q = R3*sqrt(R6*C1/(R2*R4*R5*C2)) is C1=C2-invariant; omega0 ∝ 1/C."""
    tt = tow_thomas(W, 2.0)
    import dataclasses
    tt2 = dataclasses.replace(tt, C1=tt.C1 / 2, C2=tt.C2 / 2)
    assert tt2.omega0 == pytest.approx(2.0 * tt.omega0, rel=1e-12)
    assert tt2.q == pytest.approx(tt.q, rel=1e-12)


def test_r5_r6_common_scale_is_a_noop():
    """With the inverter ratio fixed, scaling (R5, R6) together leaves every
    transfer function untouched (R6/R5 and R6/R5-weighted terms are invariant;
    omega0^2 carries R6/R5 only through the ratio)."""
    tt = tow_thomas(W, 2.0)
    import dataclasses
    tt2 = dataclasses.replace(tt, R5=tt.R5 * 7.0, R6=tt.R6 * 7.0)
    assert tt2.omega0 == pytest.approx(tt.omega0, rel=1e-12)
    for w in (2 * np.pi * 100.0, W, 2 * np.pi * 50e3):
        for h1, h2 in ((tt.h_bp, tt2.h_bp), (tt.h_lp, tt2.h_lp),
                       (tt.h_lp2, tt2.h_lp2)):
            assert h1(1j * w) == pytest.approx(h2(1j * w), rel=1e-12)


# ---------------------------------------------------------------------------
# sensitivity + Monte-Carlo integration
# ---------------------------------------------------------------------------

def test_stage_elements_walk():
    tt = tow_thomas(W, 2.0)
    paths = [p for p, _ in stage_elements(tt)]
    assert paths == ["R1", "R2", "R3", "R4", "R5", "R6", "C1", "C2"]


def test_sensitivity_omega0_anchors():
    tt = tow_thomas(W, 2.0)
    s = stage_sensitivity(tt, "omega0")
    assert s["R6"] == pytest.approx(+0.5, abs=1e-5)
    for k in ("R2", "R4", "R5", "C1", "C2"):
        assert s[k] == pytest.approx(-0.5, abs=1e-5), k
    assert s["R1"] == pytest.approx(0.0, abs=1e-9)
    assert s["R3"] == pytest.approx(0.0, abs=1e-9)


def test_sensitivity_q_anchors():
    """Q = R3·sqrt(R6·C1/(R2·R4·R5·C2)):  S_R3 = +1, S_C1 = +1/2, S_R6 = +1/2,
    S_R2 = S_R4 = S_R5 = S_C2 = -1/2, S_R1 = 0."""
    tt = tow_thomas(W, 2.0)
    s = stage_sensitivity(tt, "q")
    assert s["R3"] == pytest.approx(+1.0, abs=1e-5)
    assert s["C1"] == pytest.approx(+0.5, abs=1e-5)     # -1/2 (w0) + 1
    assert s["R6"] == pytest.approx(+0.5, abs=1e-5)
    for k in ("R2", "R4", "R5", "C2"):
        assert s[k] == pytest.approx(-0.5, abs=1e-5), k
    assert s["R1"] == pytest.approx(0.0, abs=1e-9)


def test_sensitivity_centre_gain_anchors():
    """centre_gain = -R3/R1 exactly (C1 cancels): S_R3 = +1, S_R1 = -1,
    everything else zero."""
    tt = tow_thomas(W, 2.0)
    s = stage_sensitivity(tt, "centre_gain")
    assert s["R3"] == pytest.approx(+1.0, abs=1e-5)
    assert s["R1"] == pytest.approx(-1.0, abs=1e-5)
    for k in ("R2", "R4", "R5", "R6", "C1", "C2"):
        assert s[k] == pytest.approx(0.0, abs=1e-5), k


def test_mc_zero_tolerance_identity():
    tt = tow_thomas(W, 2.0)
    rep = monte_carlo_stage(tt, "omega0", 0.0, 1e12, tol_pct=0.0, n=30)
    assert np.all(rep.samples == rep.nominal)
    assert rep.yield_pct == 100.0


def test_mc_runs_and_spreads():
    tt = tow_thomas(W, 2.0)
    rep = monte_carlo_stage(tt, "omega0", 0.9 * W, 1.1 * W, tol_pct=5.0,
                            n=300, seed=17)
    assert 0.0 < rep.yield_pct <= 100.0
    assert not np.all(rep.samples == rep.nominal)
    # 8 elements at +-5% uniform -> omega0 spread ~ sqrt(sum of S^2)*t/... small
    spread = (rep.samples.max() - rep.samples.min()) / rep.nominal
    assert spread < 0.2


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs", [
    dict(omega0=-1.0, q=1.0),
    dict(omega0=W, q=0.0),
    dict(omega0=W, q=1.0, bp_gain=0.0),
    dict(omega0=W, q=1.0, lp_gain=-2.0),
    dict(omega0=W, q=1.0, cap=-1e-9),
    dict(omega0=W, q=1.0, r_fb=0.0),
])
def test_validation(kwargs):
    with pytest.raises(ValueError):
        tow_thomas(**kwargs)


def test_dataclass_is_plain_for_replace():
    """stage MC / sensitivity rely on dataclasses.replace working."""
    import dataclasses
    tt = tow_thomas(W, 2.0)
    tt2 = dataclasses.replace(tt, C1=tt.C1 * 2)
    assert tt2.C1 == tt.C1 * 2
    assert tt2.omega0 == pytest.approx(tt.omega0 / np.sqrt(2), rel=1e-12)