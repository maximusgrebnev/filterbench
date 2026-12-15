"""Comprehensive regression tests pinning every audited bug fix across FilterBench."""
from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy import signal as sig

from filterbench.active_cascade import active_cascade, user_notch_pz, ActiveSynthesisError
from filterbench.allpass import design_delay_equalizer
from filterbench.cli import main as cli_main
from filterbench.core import (
    Approximation,
    FilterSpec,
    FilterType,
    analyze,
    design_prototype,
    impulse_response,
    step_response,
)
from filterbench.core.gaussian_lp import gaussian_minus3db
from filterbench.core.legendre_lp import legendre_L_coeffs, legendre_poles
from filterbench.core.timedomain import dc_gain
from filterbench.digital import design_fir, design_iir, window_taps
from filterbench.eseries import nearest, round_ladder
from filterbench.exports import (
    active_spice_netlist,
    interp_touchstone,
    read_touchstone,
    write_active_spice,
    write_spice_netlist,
    write_touchstone_s2p,
)
from filterbench.lc import (
    LCElement,
    ladder_gt_db,
    ladder_s_params,
    ladder_transfer,
    lc_highpass,
    lc_lowpass,
    with_component_q,
)
from filterbench.lc_band import butterworth_bandpass
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.lc_transforms import norton_transform
from filterbench.matching import l_match
from filterbench.montecarlo import monte_carlo_gt, sensitivity
from filterbench.plotting import plot_design, plot_smith_chart
from filterbench.smith import z_to_gamma
from filterbench.spice_sim import SpiceParseError, parse_spice_netlist
from filterbench.topology import SallenKeyHP, mfb_lp, twin_t_notch


# ---------------------------------------------------------------------------
# Core math, prototypes, response, time-domain
# ---------------------------------------------------------------------------

def test_spec_rejects_nan_inf_bool_and_nonpositive_ripples():
    with pytest.raises(ValueError):
        FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, True, 1000.0)
    with pytest.raises(ValueError):
        FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 4, float("nan"))
    with pytest.raises(ValueError):
        FilterSpec(Approximation.CHEBYSHEV1, FilterType.LOWPASS, 4, 1000.0, rp_db=0.0)
    with pytest.raises(ValueError):
        FilterSpec(Approximation.CHEBYSHEV2, FilterType.LOWPASS, 4, 1000.0, rs_db=0.0)


@pytest.mark.parametrize("n", [27, 35, 50])
def test_bessel_high_order_matches_scipy_besselap(n):
    proto = design_prototype(FilterSpec(Approximation.BESSEL, FilterType.LOWPASS, n, 1.0 / (2 * math.pi)))
    _, p_ref, _ = sig.besselap(n, norm="mag")
    got = np.sort_complex(proto.poles)
    ref = np.sort_complex(p_ref)
    assert np.max(np.abs(got - ref)) / np.max(np.abs(ref)) < 1e-11


def test_legendre_high_order_no_branch_cut_crash():
    for n in (27, 32):
        poles = legendre_poles(n)
        assert len(poles) == n
        assert np.all(poles.real < 0.0)
    coeffs = legendre_L_coeffs(5)
    assert len(coeffs) == 6
    assert abs(coeffs[0]) < 1e-12
    assert float(np.sum(coeffs)) == pytest.approx(1.0, abs=1e-12)


def test_gaussian_high_order_no_factorial_overflow():
    w3 = gaussian_minus3db(180)
    assert math.isfinite(w3) and w3 > 0.0


def test_response_at_interpolates_and_phase_no_720_wrap():
    # Narrowband bandpass phase should stay smooth without 720° jumps
    proto = design_prototype(FilterSpec(
        Approximation.BUTTERWORTH, FilterType.BANDPASS, 4, 9900.0, 10100.0,
    ))
    resp = analyze(proto, w=2 * math.pi * np.linspace(9500.0, 10500.0, 2001))
    assert float(np.max(np.abs(np.diff(resp.phase_deg)))) < 30.0
    # Interpolation at midpoint
    mid_mag, _ = resp.at(10000.0)
    assert mid_mag == pytest.approx(0.0, abs=1e-3)


def test_timedomain_mhz_no_overflow_and_negative_settling():
    from dataclasses import replace as dc_replace
    proto = design_prototype(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 7, 58e6))
    st = step_response(proto, points=400)
    im = impulse_response(proto, points=400)
    assert np.all(np.isfinite(st.y)) and np.all(np.isfinite(im.y))
    assert st.y[-1] == pytest.approx(1.0, abs=1e-2)
    assert dc_gain(proto) == pytest.approx(1.0, rel=1e-9)
    # Negative inverting prototype step settling time must not return NaN
    neg_proto = dc_replace(proto, gain=-proto.gain)
    assert dc_gain(neg_proto) == pytest.approx(-1.0, rel=1e-9)
    ts = step_response(neg_proto, points=400).settling_time()
    assert ts is not None and math.isfinite(ts) and ts > 0.0


def test_eseries_highpass_and_independent_l_c_rounding():
    hp = lc_highpass(5, 50.0, 10e6)
    rounded, rep = round_ladder(hp, series_l="E12", series_c="E24")
    assert "fc..5fc" in rep.describe()
    assert len(rounded.elements) == 5
    assert nearest(1e-300, "E24")[0] > 0.0


def test_smith_matching_allpass_montecarlo_fixes():
    assert z_to_gamma(complex(math.inf, 0.0), 50.0) == pytest.approx(1.0 + 0j)
    m = l_match(50.0, 200.0, 2 * math.pi * 10e6, lowpass=True)
    assert np.isfinite(m.z_in(0.0))
    eq = design_delay_equalizer(
        design_prototype(FilterSpec(Approximation.CHEBYSHEV1, FilterType.LOWPASS, 4, 1e9, rp_db=0.5)),
        f_band_hz=(1e8, 9e8),
        n_sections=1,
    )
    assert math.isfinite(eq.rms_pct)
    lad = lc_lowpass(3, 50.0, 1e3)
    # Sensitivity must not double-perturb symmetric equal elements
    s_rep = sensitivity(lad, 1e3)
    assert len(s_rep) == 3
    mc_rep = monte_carlo_gt(lad, np.array([1e3]), tol_pct=5.0, n=50, seed=1)
    assert np.all(np.isfinite(mc_rep.gt_mean_db)) and np.all(np.isfinite(mc_rep.gt_p05_db))


# ---------------------------------------------------------------------------
# Passive LC & Q_L / Q_C & Bandpass Norton
# ---------------------------------------------------------------------------

def test_component_q_both_models_passive_and_monotonic():
    lad = stopband_lc_ladder(7, "Elliptic", "lowpass", 50.0, 58e6, 0.08, 50.0, "pi")
    f = np.geomspace(1e6, 300e6, 400)
    for const_q in (False, True):
        l_hi = with_component_q(lad, q_coil=500.0, q_cap=1000.0, freq_dependent=const_q)
        l_lo = with_component_q(lad, q_coil=100.0, q_cap=200.0, freq_dependent=const_q)
        s11, s21 = ladder_s_params(l_lo, f)
        assert np.all(np.abs(s11) ** 2 + np.abs(s21) ** 2 <= 1.0 + 1e-12)
        assert ladder_gt_db(l_lo, np.array([58e6]))[0] < ladder_gt_db(l_hi, np.array([58e6]))[0]


def test_bandpass_norton_transform_across_multi_shunt():
    bp = butterworth_bandpass(3, 50.0, 900.0, 1100.0)
    res = norton_transform(bp, 1, ratio=1.1)
    f = np.geomspace(400.0, 2500.0, 200)
    assert np.max(np.abs(ladder_gt_db(res.ladder, f) - ladder_gt_db(bp, f))) < 1e-9


# ---------------------------------------------------------------------------
# Active, SPICE, Touchstone, Plotting, CLI, Digital
# ---------------------------------------------------------------------------

def test_active_cascade_and_topology_regressions():
    # 1. 1st-order BW LP (unity gain rounding dead-zone)
    p1 = design_prototype(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 1, 1000.0))
    assert active_cascade(p1.poles, p1.zeros, p1.gain).verify()["identity"] < 1e-12
    # 2. Distant 500 kHz user notch on 1 kHz LP
    p4 = design_prototype(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 4, 1000.0))
    np_z, nz_z = user_notch_pz(2 * math.pi * 500e3, 10.0)
    assert active_cascade(np.concatenate([p4.poles, np_z]), nz_z, p4.gain).verify()["identity"] < 1e-12
    # 3. Tampered NotchSection.hp.R1 caught by verify()
    pe = design_prototype(FilterSpec(Approximation.ELLIPTIC, FilterType.LOWPASS, 3, 1000.0, rp_db=0.5, rs_db=40.0))
    ce = active_cascade(pe.poles, pe.zeros, pe.gain)
    ce.stages[0].hp.R1 *= 1.1
    with pytest.raises(ActiveSynthesisError):
        ce.verify()
    # 4. Asymmetric SallenKeyHP matches SPICE MNA
    sk = SallenKeyHP(R1=10e3, R2=22e3, C1=10e-9, C2=4.7e-9, K=1.8)
    net = f"VS in 0 AC 1\nC1 in a {sk.C1}\nC2 a b {sk.C2}\nR1 a o {sk.R1}\nR2 b 0 {sk.R2}\nE1 o 0 b 0 {sk.K}\n"
    f = np.geomspace(100.0, 1e5, 40)
    assert np.allclose(parse_spice_netlist(net).ac(f)["o"], sk.h(1j * 2 * np.pi * f), rtol=1e-12)
    # 5. MFB LP Vieta R2 and perturbed Twin-T
    m = mfb_lp(2 * math.pi * 1e3, 10.0, 2.0, C1=10e-9, C2=20e-6)
    assert m.omega0 == pytest.approx(2 * math.pi * 1e3, rel=1e-9)
    tt = twin_t_notch(2 * math.pi * 1e3)
    tt.R3 *= 1.2
    assert tt.q != 0.25


def test_spice_and_touchstone_regressions(tmp_path):
    # 1. >=12 stage cascade has unique device names and simulates cleanly
    p22 = design_prototype(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 22, 1000.0))
    c22 = active_cascade(p22.poles, p22.zeros, p22.gain)
    net = active_spice_netlist(c22)
    circ = parse_spice_netlist(net)
    names = [d.name.upper() for d in circ.devices]
    assert len(names) == len(set(names))
    # 2. Lossy LC SPICE simulates back to ladder_transfer
    lad_q = with_component_q(lc_lowpass(3, 50.0, 1e3), q_coil=50.0, q_cap=100.0, freq_dependent=False)
    p_cir = write_spice_netlist(lad_q, tmp_path / "lossy.cir", sig=17)
    circ_lc = parse_spice_netlist(p_cir.read_text(encoding="utf-8"))
    f = np.geomspace(100.0, 1e4, 50)
    vout = circ_lc.ac(f)["n3"]
    href = ladder_transfer(lad_q, 1j * 2 * np.pi * f)
    assert np.allclose(vout, href, rtol=1e-11)
    # 3. Duplicate device names rejected
    with pytest.raises(SpiceParseError, match="duplicate"):
        parse_spice_netlist("V1 in 0 AC 1\nR1 in 0 1k\nr1 in 0 2k\n")
    # 4. Atomic write_active_spice does not leave file on failure
    p_fail = tmp_path / "fail.cir"
    with pytest.raises(Exception):
        write_active_spice(c22, p_fail, tol=-1.0, n_grid=10)
    assert not p_fail.exists()
    # 5. Touchstone overflow DB and NaN rejection
    bad_db = tmp_path / "big.s2p"
    bad_db.write_text("# HZ S DB R 50\n1e6 9000 0 0 0 0 0 0 0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overflows"):
        read_touchstone(bad_db)
    good = write_touchstone_s2p(lc_lowpass(3, 50.0, 1e3), np.array([500.0, 1000.0]), tmp_path / "ok.s2p")
    td = read_touchstone(good)
    with pytest.raises(ValueError, match="finite"):
        interp_touchstone(td, np.array([float("nan")]))


def test_plotting_no_leaked_figures_and_smith_arcs(tmp_path):
    plt.close("all")
    proto = design_prototype(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 4, 1000.0))
    resp = analyze(proto)
    fig = plot_design(proto, resp, cutoff_hz=1000.0)
    assert len(plt.get_fignums()) == 1
    assert fig.axes[0].get_xscale() == "log"
    plt.close(fig)
    fig_s = plot_smith_chart(np.array([50.0 + 0j, 25.0 + 25j]), z0=50.0)
    plt.close(fig_s)
    assert len(plt.get_fignums()) == 0


def test_cli_regressions(tmp_path, capsys):
    # 1. Gaussian bandpass --lc synthesizes verified Darlington band LC ladder
    rc = cli_main(["design", "--approx", "gaussian", "--type", "bandpass",
                   "--order", "3", "--cutoff", "500", "--cutoff2", "2000", "--lc"])
    assert rc == 0
    out_g = capsys.readouterr().out
    assert "Gaussian bandpass LC ladder" in out_g and "Darlington" in out_g
    # 2. Chebyshev II --lc --lc-q computes true lossless ideal gain (~-40 dB, not -0.5 dB!)
    rc = cli_main(["design", "--approx", "chebyshev2", "--type", "lowpass",
                   "--order", "3", "--cutoff", "1000", "--rs", "40",
                   "--lc", "--lc-q", "100", "--lc-q-cap", "300", "--lc-q-const"])
    out = capsys.readouterr().out
    assert rc == 0 and "ideal -40.000 dB" in out
    # 3. Orphan flag & bad order return rc 2
    assert cli_main(["design", "--order", "abc", "--cutoff", "1000"]) == 2
    assert cli_main(["design", "--order", "4", "--cutoff", "1000", "--lc-q", "100"]) == 2
    # 4. cmd_s2p catches non-passive port 2 via SVD and prints S21 = m[1, 0]
    p = tmp_path / "nonpassive.s2p"
    p.write_text("# HZ S RI R 50\n1e6 0.0 0.0  0.5 0.0  0.1 0.0  2.0 0.0\n", encoding="utf-8")
    rc = cli_main(["s2p", str(p)])
    out = capsys.readouterr().out
    assert rc == 0 and "NON-passive" in out and "-6.0206" in out


def test_digital_regressions():
    # 1. Impulse-invariant has ~0 dB passband gain (T-scaled)
    dig = design_iir(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 4, 1000.0),
                     48000.0, method="impulse-invariant")
    assert abs(dig.response(np.array([10.0])).mag_db[0]) < 0.2
    # 2. Matched-z HP has no +119 dB blowup and high-order N=13 has no NaN
    hp = design_iir(FilterSpec(Approximation.BUTTERWORTH, FilterType.HIGHPASS, 4, 1000.0),
                    20000.0, method="matched-z")
    assert float(np.max(hp.response().mag_db)) < 1.0
    lp13 = design_iir(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 13, 1000.0),
                      20000.0, method="matched-z")
    assert np.all(np.isfinite(lp13.response().mag_db))
    # 3. Oversampled step-invariant N=5/6 works without numerator-vanished crash
    si6 = design_iir(FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 6, 100.0),
                     48000.0, method="step-invariant")
    assert np.all(np.isfinite(si6.response().mag_db))
    # 4. FIR edge cases
    with pytest.raises(ValueError, match="vanishes"):
        design_fir(2, 1000.0, 48000.0, window="hann")
    assert np.all(np.isfinite(window_taps(31, "kaiser", beta=800.0)))
    with pytest.raises(ValueError):
        window_taps(1, "not_a_window")
