"""Verification for the Akerberg-Mossberg biquad (roadmap #14).

The cornerstone is a **numerical nodal solve**: the three KCL equations at the
virtual-ground summing nodes are assembled as a 3x3 complex linear system and
solved at many frequencies — completely independent of the symbolic closed
forms in ``AkerbergMossberg.h_*``.  Anchors:

* nodal solve == closed forms to ~1e-15 (synthesized and fully general
  element values, including unmatched Miller pair r1 != r2);
* the closed forms are the published eqs. 8.37a/b of Raut & Swamy
  (Akerberg & Mossberg 1974 canonical form, Fig. 8.29);
* equal-element design (Carter SLOA058 / TI SNAA287): omega0 = 1/(R_e·C),
  Q = R1/R_e, BP centre gain = Q, LP DC gain = -1;
* Biolkova ICT00/NSZS00 numeric example (the ideal AM is Tow-Thomas
  relabelled — their TT-labeled values map onto R/R1/R2/r/r1/r2):
  f0 = 100.7 kHz, Q = 5.01, B = 20.1 kHz;
* ideal-model equivalence: AM(R, R1, R2, r, r1, r2) == TT(R1_TT=R,
  R3_TT=R1, R2_TT=R2, R4_TT=r, R5_TT=r2, R6_TT=r1) transfer-for-transfer;
* poles, -3 dB bandwidth identity, HF asymptotes, tuning dependencies,
  log-sensitivity anchors, stage MC integration.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from filterbench.montecarlo import monte_carlo_stage, stage_elements, stage_sensitivity
from filterbench.topology import (
    AkerbergMossberg,
    TowThomas,
    akerberg_mossberg,
    akerberg_mossberg_poles,
    pole_pair_to_omega0_q,
    tow_thomas,
)

W = 2 * np.pi * 1e3


# ---------------------------------------------------------------------------
# the nodal (MNA) reference solve — written from the circuit description
# (Raut & Swamy Fig. 8.29), not from the closed forms
# ---------------------------------------------------------------------------

def _mna(am: AkerbergMossberg, s: complex, vin: float = 1.0):
    """Solve KCL at A1/A2/A3's virtual-ground nodes for [Vo1, Vo2i, Vo2].

    A1 summing node:  Vo1*(1/R1 + s*C1) + Vo2*(1/R2) = -vin/R
    A2 summing node:  Vo1*(1/r)         + Vo2i*(s*C2) =  0
    A3 summing node:                    Vo2i*(1/r2) + Vo2*(1/r1) = 0
    """
    A = np.array([
        [1.0 / am.R1 + s * am.C1, 0.0, 1.0 / am.R2],
        [1.0 / am.r, s * am.C2, 0.0],
        [0.0, 1.0 / am.r2, 1.0 / am.r1],
    ], dtype=complex)
    b = np.array([-vin / am.R, 0.0, 0.0], dtype=complex)
    v = np.linalg.solve(A, b)
    return v[0], v[2], v[1]        # (Vo1 = BP, Vo2 = LP, Vo2i = LP2)


WS = 2 * np.pi * np.geomspace(1.0, 1e6, 60)


def _general_am() -> AkerbergMossberg:
    """Fully general element values: nothing equal, Miller pair unmatched."""
    return AkerbergMossberg(R=7.3e3, R1=41e3, R2=22e3, r=1.9e3,
                            r1=33e3, r2=4.7e3, C1=8.2e-9, C2=15e-9)


@pytest.mark.parametrize("which", ["h_bp", "h_lp", "h_lp2"])
def test_nodal_solve_matches_closed_forms(which):
    am = akerberg_mossberg(W, 5.0, bp_gain=2.0, lp_gain=1.5)
    h = getattr(am, which)
    for w in WS:
        V1, V2, V2i = _mna(am, 1j * w)
        out = {"h_bp": V1, "h_lp": V2, "h_lp2": V2i}[which]
        ref = h(1j * w)
        assert abs(out - ref) <= 1e-12 * max(1.0, abs(ref)), (which, w)


def test_nodal_solve_general_elements_unmatched_miller():
    """The closed forms must hold for the *general* circuit (arbitrary R,
    C, and r1 != r2), not just the synthesized case."""
    am = _general_am()
    for w in (2 * np.pi * 300.0, W, 2 * np.pi * 9e3):
        V1, V2, V2i = _mna(am, 1j * w)
        for out, h in ((V1, am.h_bp), (V2, am.h_lp), (V2i, am.h_lp2)):
            ref = h(1j * w)
            assert abs(out - ref) <= 1e-12 * max(1.0, abs(ref))


def test_closed_forms_are_published_837():
    """Spot-check the (8.37a/b) coefficient structure directly: BP numerator
    -s/(R*C1), LP numerator -r1/(C1*C2*R*r*r2), shared denominator
    s^2 + s/(R1*C1) + r1/(C1*C2*r*r2*R2)."""
    am = _general_am()
    s = 3.7j
    d = s**2 + s / (am.R1 * am.C1) + am.r1 / (am.C1 * am.C2 * am.r * am.r2
                                              * am.R2)
    assert am.h_bp(s) == pytest.approx(-(s / (am.R * am.C1)) / d, rel=1e-14)
    assert am.h_lp(s) == pytest.approx(
        -(am.r1 / (am.C1 * am.C2 * am.R * am.r * am.r2)) / d, rel=1e-14)
    assert am.h_lp2(s) == pytest.approx(
        (1.0 / (am.R * am.r * am.C1 * am.C2)) / d, rel=1e-14)


# ---------------------------------------------------------------------------
# external numeric anchors from the public literature
# ---------------------------------------------------------------------------

def test_equal_element_design_anchors():
    """Carter SLOA058 / TI SNAA287 equal-element rules: C1=C2=C,
    R=R2=r=r1=r2=Re, R1=Q*Re  =>  omega0 = 1/(Re*C), Q = R1/Re,
    BP centre gain magnitude = Q, LP DC gain = -1 (inverting unity)."""
    Re, C, Q = 7.86e3, 100e-12, 3.0
    am = AkerbergMossberg(R=Re, R1=Q * Re, R2=Re, r=Re, r1=Re, r2=Re,
                          C1=C, C2=C)
    assert am.omega0 == pytest.approx(1.0 / (Re * C), rel=1e-12)
    assert am.q == pytest.approx(Q, rel=1e-12)
    assert am.bandwidth == pytest.approx(1.0 / (Q * Re * C), rel=1e-12)
    assert am.bandwidth == pytest.approx(am.omega0 / Q, rel=1e-12)
    assert am.centre_gain == pytest.approx(-Q, rel=1e-12)
    assert am.h_lp(0.0 + 0j) == pytest.approx(-1.0, rel=1e-12)
    assert am.h_lp2(0.0 + 0j) == pytest.approx(+1.0, rel=1e-12)


def test_biolekova_numeric_example():
    """Biolkova/Biolek/Hájek ICT00 example (Tow-Thomas labeling; the ideal AM
    is TT relabelled R=R1_TT, R1=R3_TT, R2=R2_TT, r=R4_TT, r2=R5_TT,
    r1=R6_TT): R1=R2=R3=24k, R4=955, R5=R6=1k, C1=C2=330p  =>
    f0 = 100.7 kHz, Q = 5.01, B = 20.1 kHz (paper values, 3 sig figs)."""
    am = AkerbergMossberg(R=24e3, R1=24e3, R2=24e3, r=955.0, r1=1e3,
                          r2=1e3, C1=330e-12, C2=330e-12)
    w0_paper = 2 * np.pi * 100.7e3
    assert am.omega0 == pytest.approx(w0_paper, rel=2e-3)
    assert am.q == pytest.approx(5.01, rel=2e-3)
    assert am.bandwidth == pytest.approx(2 * np.pi * 20.1e3, rel=2e-3)


def test_ideal_am_equals_relabelled_tow_thomas():
    """Structural test: for arbitrary element values, AM(R, R1, R2, r, r1,
    r2, C1, C2) reproduces TT(R1_TT=R, R3_TT=R1, R2_TT=R2, R4_TT=r,
    R5_TT=r2, R6_TT=r1, C1, C2) transfer-for-transfer — the documented
    ideal-model equivalence (the Miller pairing changes nothing ideal)."""
    tt = TowThomas(R1=7.3e3, R2=22e3, R3=41e3, R4=1.9e3, R5=4.7e3,
                   R6=33e3, C1=8.2e-9, C2=15e-9)
    am = AkerbergMossberg(R=tt.R1, R1=tt.R3, R2=tt.R2, r=tt.R4,
                          r1=tt.R6, r2=tt.R5, C1=tt.C1, C2=tt.C2)
    assert am.omega0 == pytest.approx(tt.omega0, rel=1e-13)
    assert am.q == pytest.approx(tt.q, rel=1e-13)
    for w in (2 * np.pi * 57.0, W, 2 * np.pi * 4e5):
        s = 1j * w
        assert am.h_bp(s) == pytest.approx(tt.h_bp(s), rel=1e-13)
        assert am.h_lp(s) == pytest.approx(tt.h_lp(s), rel=1e-13)
        assert am.h_lp2(s) == pytest.approx(tt.h_lp2(s), rel=1e-13)


# ---------------------------------------------------------------------------
# synthesis round-trip
# ---------------------------------------------------------------------------

def test_synthesis_roundtrip():
    w0, q, gb, gl = 2 * np.pi * 2.5e3, 3.7, 2.0, 1.5
    am = akerberg_mossberg(w0, q, bp_gain=gb, lp_gain=gl)
    assert am.omega0 == pytest.approx(w0, rel=1e-12)
    assert am.q == pytest.approx(q, rel=1e-12)
    assert am.bandwidth == pytest.approx(w0 / q, rel=1e-12)
    assert am.bandwidth == pytest.approx(1.0 / (am.R1 * am.C1), rel=1e-12)
    # BP centre gain magnitude and sign (inverting)
    assert abs(am.h_bp(1j * w0)) == pytest.approx(gb, rel=1e-12)
    assert am.h_bp(1j * w0) == pytest.approx(-gb, rel=1e-12)
    assert am.centre_gain == pytest.approx(-gb, rel=1e-12)
    # LP DC gain (inverting) and the internal LP2 node (matched Miller pair)
    assert am.h_lp(0.0 + 0j) == pytest.approx(-gl, rel=1e-12)
    assert am.h_lp2(0.0 + 0j) == pytest.approx(+gl, rel=1e-12)


def test_synthesis_unmatched_miller_lp2_scales():
    """H_LP2(0) = +R2*r2/(R*r1): with r1 = 2*r2 the internal LP is half the
    external one (and 180 deg apart), while H_LP(0) = -R2/R is untouched."""
    am = akerberg_mossberg(W, 4.0, bp_gain=1.0, lp_gain=2.0)
    am = dataclasses.replace(am, r1=2.0 * am.r2)
    assert am.h_lp(0.0 + 0j) == pytest.approx(-2.0, rel=1e-12)
    assert am.h_lp2(0.0 + 0j) == pytest.approx(+1.0, rel=1e-12)


# ---------------------------------------------------------------------------
# poles
# ---------------------------------------------------------------------------

def test_poles_butterworth_at_135_degrees():
    am = akerberg_mossberg(W, 1 / np.sqrt(2))
    p = np.sort_complex(akerberg_mossberg_poles(am))
    expect = W * np.exp(1j * np.array([3 * np.pi / 4, 5 * np.pi / 4]))
    assert np.allclose(p, np.sort_complex(expect), atol=W * 1e-12)


@pytest.mark.parametrize("q", [0.7071, 1.0, 5.0, 50.0])
def test_poles_complex_pair_formula(q):
    am = akerberg_mossberg(W, q)
    p = akerberg_mossberg_poles(am)
    re = -W / (2 * q)
    im = W * np.sqrt(1 - 1 / (4 * q * q))
    assert np.allclose(np.sort_complex(p),
                       np.sort_complex(np.array([re + 1j * im, re - 1j * im])),
                       atol=W * 1e-10)


@pytest.mark.parametrize("q", [0.2, 0.4, 0.5])
def test_poles_real_for_low_q(q):
    am = akerberg_mossberg(W, q)
    p = akerberg_mossberg_poles(am)
    # Q = 1/2 is the double-root boundary: np.roots returns a hair of
    # imaginary part on a repeated real root, hence 1e-6 not 1e-9.
    assert np.all(np.abs(p.imag) < 1e-6 * W)
    assert np.all(p.real < 0)


@pytest.mark.parametrize("q", [0.5, 1.0, 10.0, 100.0])
def test_loop_stable_left_half_plane(q):
    p = akerberg_mossberg_poles(akerberg_mossberg(W, q))
    assert np.all(p.real < 0)


def test_pole_pair_roundtrip():
    am = akerberg_mossberg(W, 4.0)
    pole = akerberg_mossberg_poles(am)[0]
    w0, q = pole_pair_to_omega0_q(pole)
    assert w0 == pytest.approx(am.omega0, rel=1e-9)
    assert q == pytest.approx(am.q, rel=1e-9)


# ---------------------------------------------------------------------------
# band-pass shape: -3 dB bandwidth identity and HF asymptote
# ---------------------------------------------------------------------------

def test_minus3db_bandwidth_identity():
    q = 4.0
    am = akerberg_mossberg(W, q)
    peak = abs(am.h_bp(1j * W))
    # classic 2nd-order BP identity: -3 dB edges at w0(sqrt(1+1/4Q^2) +- 1/2Q)
    sign = np.array([-1.0, 1.0])
    edge = W * (np.sqrt(1 + 1 / (4 * q * q)) + sign / (2 * q))
    for w in edge:
        assert abs(am.h_bp(1j * w)) == pytest.approx(peak / np.sqrt(2),
                                                     rel=1e-9)


def test_bp_peak_at_omega0():
    am = akerberg_mossberg(W, 8.0)
    w = 2 * np.pi * np.geomspace(W / 20, W * 20, 4000)
    mags = np.abs([am.h_bp(1j * x) for x in w])
    assert w[np.argmax(mags)] == pytest.approx(W, rel=1e-3)


def test_hf_rolloff_minus20dB_per_decade():
    am = akerberg_mossberg(W, 3.0)
    w = 100 * W
    asymptote = 1.0 / (w * am.R * am.C1)
    assert abs(am.h_bp(1j * w)) == pytest.approx(asymptote, rel=1e-2)
    # LP outputs die as 1/w^2: |H(10w)|*(10w)^2 == |H(w)|*w^2
    w2 = 10 * w
    assert abs(am.h_lp(1j * w2)) * w2 * w2 == pytest.approx(
        abs(am.h_lp(1j * w)) * w * w, rel=1e-2)
    assert abs(am.h_lp2(1j * w2)) * w2 * w2 == pytest.approx(
        abs(am.h_lp2(1j * w)) * w * w, rel=1e-2)


def test_dc_and_zero_behaviour():
    am = akerberg_mossberg(W, 2.0)
    assert am.h_bp(0.0 + 0j) == pytest.approx(0.0, abs=1e-15)
    assert abs(am.h_lp(1e9 + 0j)) < 1e-6 * abs(am.h_lp(0.0 + 0j))


# ---------------------------------------------------------------------------
# tuning claims (exact in this form)
# ---------------------------------------------------------------------------

def test_r1_trims_q_with_bp_gain_riding_along():
    """Exact dependencies: Q ∝ R1, omega0 and both LP gains untouched, but
    the BP centre gain (-R1/R) scales with R1 — hence re-trim R for gain."""
    am = akerberg_mossberg(W, 2.0, bp_gain=1.0, lp_gain=1.0)
    am2 = dataclasses.replace(am, R1=am.R1 * 3.0)
    assert am2.q == pytest.approx(3.0 * am.q, rel=1e-12)
    assert am2.omega0 == pytest.approx(am.omega0, rel=1e-12)
    assert am2.h_lp(0j) == pytest.approx(am.h_lp(0j), rel=1e-12)
    assert am2.h_lp2(0j) == pytest.approx(am.h_lp2(0j), rel=1e-12)
    assert am2.h_bp(1j * am.omega0) == pytest.approx(
        3.0 * am.h_bp(1j * am.omega0), rel=1e-12)


def test_r_scales_both_gain_families():
    """R ∝ 1/gain for the BP centre *and* both LP DC gains; omega0/Q
    untouched."""
    am = akerberg_mossberg(W, 2.0, bp_gain=1.0)
    am2 = dataclasses.replace(am, R=am.R * 4.0)
    assert am2.h_bp(1j * am.omega0) == pytest.approx(
        am.h_bp(1j * am.omega0) / 4.0, rel=1e-12)
    assert am2.h_lp(0j) == pytest.approx(am.h_lp(0j) / 4.0, rel=1e-12)
    assert am2.h_lp2(0j) == pytest.approx(am.h_lp2(0j) / 4.0, rel=1e-12)
    assert am2.omega0 == pytest.approx(am.omega0, rel=1e-12)
    assert am2.q == pytest.approx(am.q, rel=1e-12)


def test_r2_rides_omega0_and_q():
    """R2 sets the LP gain but is NOT orthogonal: omega0 ∝ 1/√R2 and
    Q = omega0·R1·C1 ∝ 1/√R2 ride along (documented non-orthogonality)."""
    am = akerberg_mossberg(W, 2.0, lp_gain=1.0)
    am2 = dataclasses.replace(am, R2=am.R2 * 4.0)
    assert am2.h_lp(0j) == pytest.approx(4.0 * am.h_lp(0j), rel=1e-12)
    assert am2.omega0 == pytest.approx(am.omega0 / 2.0, rel=1e-12)
    assert am2.q == pytest.approx(am.q / 2.0, rel=1e-12)


def test_uniform_cap_scale_moves_omega0_alone():
    """Q = omega0·R1·C1 with omega0 ∝ 1/C and C1 ∝ 1/C is C-invariant;
    bandwidth 1/(R1·C1) doubles with omega0."""
    am = akerberg_mossberg(W, 2.0)
    am2 = dataclasses.replace(am, C1=am.C1 / 2, C2=am.C2 / 2)
    assert am2.omega0 == pytest.approx(2.0 * am.omega0, rel=1e-12)
    assert am2.q == pytest.approx(am.q, rel=1e-12)
    assert am2.bandwidth == pytest.approx(2.0 * am.bandwidth, rel=1e-12)


# ---------------------------------------------------------------------------
# sensitivity + Monte-Carlo integration
# ---------------------------------------------------------------------------

def test_stage_elements_walk():
    am = akerberg_mossberg(W, 2.0)
    paths = [p for p, _ in stage_elements(am)]
    assert paths == ["R", "R1", "R2", "r", "r1", "r2", "C1", "C2"]


def test_sensitivity_omega0_anchors():
    """omega0^2 = r1/(C1·C2·r·r2·R2): S_r1 = +1/2, S_R2 = S_r = S_r2 =
    S_C1 = S_C2 = -1/2, S_R = S_R1 = 0."""
    am = akerberg_mossberg(W, 2.0)
    s = stage_sensitivity(am, "omega0")
    assert s["r1"] == pytest.approx(+0.5, abs=1e-5)
    for k in ("R2", "r", "r2", "C1", "C2"):
        assert s[k] == pytest.approx(-0.5, abs=1e-5), k
    assert s["R"] == pytest.approx(0.0, abs=1e-9)
    assert s["R1"] == pytest.approx(0.0, abs=1e-9)


def test_sensitivity_q_anchors():
    """Q = omega0·R1·C1: S_R1 = +1, S_r1 = +1/2, S_C1 = -1/2 + 1 = +1/2,
    S_R2 = S_r = S_r2 = S_C2 = -1/2, S_R = 0."""
    am = akerberg_mossberg(W, 2.0)
    s = stage_sensitivity(am, "q")
    assert s["R1"] == pytest.approx(+1.0, abs=1e-5)
    assert s["r1"] == pytest.approx(+0.5, abs=1e-5)
    assert s["C1"] == pytest.approx(+0.5, abs=1e-5)
    for k in ("R2", "r", "r2", "C2"):
        assert s[k] == pytest.approx(-0.5, abs=1e-5), k
    assert s["R"] == pytest.approx(0.0, abs=1e-9)


def test_sensitivity_centre_gain_anchors():
    """centre_gain = -R1/R exactly: S_R1 = +1, S_R = -1, everything else
    zero."""
    am = akerberg_mossberg(W, 2.0)
    s = stage_sensitivity(am, "centre_gain")
    assert s["R1"] == pytest.approx(+1.0, abs=1e-5)
    assert s["R"] == pytest.approx(-1.0, abs=1e-5)
    for k in ("R2", "r", "r1", "r2", "C1", "C2"):
        assert s[k] == pytest.approx(0.0, abs=1e-5), k


def test_mc_zero_tolerance_identity():
    am = akerberg_mossberg(W, 2.0)
    rep = monte_carlo_stage(am, "omega0", 0.0, 1e12, tol_pct=0.0, n=30)
    assert np.all(rep.samples == rep.nominal)
    assert rep.yield_pct == 100.0


def test_mc_runs_and_spreads():
    am = akerberg_mossberg(W, 2.0)
    rep = monte_carlo_stage(am, "omega0", 0.9 * W, 1.1 * W, tol_pct=5.0,
                            n=300, seed=17)
    assert 0.0 < rep.yield_pct <= 100.0
    assert not np.all(rep.samples == rep.nominal)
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
])
def test_validation(kwargs):
    with pytest.raises(ValueError):
        akerberg_mossberg(**kwargs)


def test_dataclass_is_plain_for_replace():
    """stage MC / sensitivity rely on dataclasses.replace working."""
    am = akerberg_mossberg(W, 2.0)
    am2 = dataclasses.replace(am, C1=am.C1 * 2)
    assert am2.C1 == am.C1 * 2
    assert am2.omega0 == pytest.approx(am.omega0 / np.sqrt(2), rel=1e-12)