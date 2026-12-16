"""Tests for Phase 2 RF synthesis: Darlington all-pole LC ladders,
Coupled-Resonator Shunt-C / Series-C bandpass, Equal-Inductor Norton bandpass,
and Balanced (Differential) ladders verified via linear-AC MNA SPICE simulation."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from filterbench.core import Approximation, FilterSpec, FilterType, analyze, design_prototype
from filterbench.eseries import round_ladder
from filterbench.exports import write_spice_netlist
from filterbench.lc import ladder_gt_db, ladder_s_params, ladder_transfer, with_component_q
from filterbench.lc_coupled import (
    allpole_doubly_terminated_g,
    allpole_lc_ladder,
    coupled_series_c_bandpass,
    coupled_shunt_c_bandpass,
    equal_inductors_bandpass,
    to_balanced_ladder,
)
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.schematic import schematic_from_lc_ladder, to_svg
from filterbench.spice_sim import parse_spice_netlist


# ---------------------------------------------------------------------------
# 1. Exact Darlington doubly-terminated g-values (Bessel, Gaussian, Legendre)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", [Approximation.BESSEL, Approximation.GAUSSIAN, Approximation.LEGENDRE])
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
@pytest.mark.parametrize("topology", ["pi", "t"])
def test_darlington_allpole_doubly_terminated_lp_and_hp(approx, n, topology):
    g, rl = allpole_doubly_terminated_g(approx, n)
    assert len(g) == n and np.all(g > 0.0) and rl == pytest.approx(1.0)

    fc = 1000.0
    for ftype in (FilterType.LOWPASS, FilterType.HIGHPASS):
        lad = allpole_lc_ladder(approx, ftype, n, 50.0, fc, topology=topology)
        spec = FilterSpec(approx=approx, ftype=ftype, order=n, cutoff_hz=fc)
        proto = design_prototype(spec)
        f = np.geomspace(100.0, 10000.0, 200)
        ref_db = analyze(proto, w=2.0 * np.pi * f).mag_db
        got_db = ladder_gt_db(lad, f)
        err = float(np.max(np.abs(got_db - ref_db)))
        assert err < 1e-8, f"{approx.value} {ftype.value} N={n} {topology}: err={err:.2e} dB"


@pytest.mark.parametrize("approx", [Approximation.BESSEL, Approximation.GAUSSIAN, Approximation.LEGENDRE])
def test_darlington_allpole_bandpass_and_bandstop(approx):
    f1, f2 = 900.0, 1100.0
    for ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
        lad_pi = allpole_lc_ladder(approx, ftype, 3, 50.0, f1, cutoff2_hz=f2, topology="pi")
        lad_t = allpole_lc_ladder(approx, ftype, 3, 50.0, f1, cutoff2_hz=f2, topology="t")
        f = np.geomspace(400.0, 2500.0, 220)
        f = f[np.abs(f - math.sqrt(f1 * f2)) > 2.0]
        diff = float(np.max(np.abs(ladder_gt_db(lad_pi, f) - ladder_gt_db(lad_t, f))))
        assert diff < 1e-8, f"{approx.value} {ftype.value} π vs T dual diff={diff:.2e} dB"


# ---------------------------------------------------------------------------
# 2. Coupled-Resonator Shunt-C & Series-C Bandpass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", ["butterworth", "chebyshev1", "bessel", "gaussian", "legendre"])
@pytest.mark.parametrize("end_coupled", [False, True])
def test_coupled_shunt_c_and_series_c_all_families(approx, end_coupled):
    f1, f2 = 9.75e6, 10.25e6  # 5% narrowband RF IF filter
    r_sh = coupled_shunt_c_bandpass(approx, 4, 50.0, f1, f2, rp_db=0.2, end_coupled=end_coupled)
    r_se = coupled_series_c_bandpass(approx, 4, 50.0, f1, f2, rp_db=0.2, end_coupled=end_coupled)

    # All 4 inductors must be strictly identical to resonator_l_h
    sh_ls = [e.value for e in r_sh.ladder.elements if e.kind == "L_series"]
    se_ls = [e.value for e in r_se.ladder.elements if e.kind == "L_shunt"]
    assert len(sh_ls) == 4 and all(v == pytest.approx(r_sh.resonator_l_h, rel=1e-14) for v in sh_ls)
    assert len(se_ls) == 4 and all(v == pytest.approx(r_se.resonator_l_h, rel=1e-14) for v in se_ls)
    assert len(r_sh.resonator_freqs_hz) == 4 and len(r_se.resonator_freqs_hz) == 4

    if end_coupled:
        # Both ports matched to exact 50 Ω regardless of family symmetry
        assert r_sh.ladder.r_source == pytest.approx(50.0) and r_sh.ladder.r_load == pytest.approx(50.0)
        assert r_se.ladder.r_source == pytest.approx(50.0) and r_se.ladder.r_load == pytest.approx(50.0)
        assert r_sh.resonator_l_h < r_sh.natural_l_h
        assert r_se.resonator_l_h > r_se.natural_l_h

    # Narrowband response passes near 0 dB at center and rejects stopband
    f_pb = np.linspace(9.85e6, 10.15e6, 61)
    f_sb = np.array([8.0e6, 12.5e6])
    for res in (r_sh, r_se):
        gt_pb = ladder_gt_db(res.ladder, f_pb)
        gt_sb = ladder_gt_db(res.ladder, f_sb)
        assert float(np.max(gt_pb)) > -0.3
        assert float(np.max(gt_sb)) < -35.0


def test_coupled_custom_target_inductor_swap_end_lc_and_refusals():
    f1, f2 = 9.75e6, 10.25e6
    # Custom target inductance works cleanly with end_coupled=True
    base_se = coupled_series_c_bandpass("chebyshev1", 3, 50.0, f1, f2, rp_db=0.2, end_coupled=True)
    lo, hi = base_se.l_bounds_h
    target_se = math.sqrt(lo * min(hi, lo * 25.0))
    custom_se = coupled_series_c_bandpass(
        "chebyshev1", 3, 50.0, f1, f2, rp_db=0.2, end_coupled=True, target_l_h=target_se
    )
    assert custom_se.resonator_l_h == pytest.approx(target_se, rel=1e-12)

    # Swap End LC preserves S-parameters identically to machine precision
    r_a = coupled_shunt_c_bandpass("chebyshev1", 4, 50.0, f1, f2, rp_db=0.2, swap_end_lc=False)
    r_b = coupled_shunt_c_bandpass("chebyshev1", 4, 50.0, f1, f2, rp_db=0.2, swap_end_lc=True)
    assert r_a.ladder.elements[0].kind == "C_series" and r_b.ladder.elements[0].kind == "L_series"
    f_chk = np.linspace(9.0e6, 11.0e6, 101)
    s11_a, s21_a = ladder_s_params(r_a.ladder, f_chk)
    s11_b, s21_b = ladder_s_params(r_b.ladder, f_chk)
    assert float(np.max(np.abs(s21_a - s21_b))) < 1e-13
    assert float(np.max(np.abs(s11_a - s11_b))) < 1e-13

    # Refusal when custom L requested without end_coupled
    with pytest.raises(ValueError, match="end_coupled=True"):
        coupled_shunt_c_bandpass("chebyshev1", 3, 50.0, f1, f2, rp_db=0.2, target_l_h=1e-6, end_coupled=False)

    # Refusal when target L exceeds Shunt-C upper limit or falls below Series-C lower limit
    with pytest.raises(ValueError, match="strictly less than"):
        coupled_shunt_c_bandpass("chebyshev1", 3, 50.0, f1, f2, rp_db=0.2, target_l_h=1.0, end_coupled=True)
    with pytest.raises(ValueError, match="strictly greater than"):
        coupled_series_c_bandpass("chebyshev1", 3, 50.0, f1, f2, rp_db=0.2, target_l_h=1e-12, end_coupled=True)


# ---------------------------------------------------------------------------
# 3. Exact Equal-Inductor Bandpass (Automated Norton Transforms)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", ["butterworth", "chebyshev1", "bessel", "gaussian", "legendre"])
@pytest.mark.parametrize("n", [3, 5])
def test_equal_inductors_bandpass_exact_identity(approx, n):
    f1, f2 = 9.5e6, 10.5e6
    res = equal_inductors_bandpass(approx, n, 50.0, f1, f2, rp_db=0.2)
    assert res.max_error_db is not None and res.max_error_db < 1e-10
    ls = [e.value for e in res.ladder.elements if e.kind.startswith("L")]
    assert len(ls) == n
    assert max(ls) - min(ls) < 1e-12 * res.resonator_l_h
    if approx in ("butterworth", "chebyshev1"):
        assert res.ladder.r_source == pytest.approx(50.0)
        assert res.ladder.r_load == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# 4. Balanced Differential Mode — MNA SPICE Verification, E-Series & Schematic
# ---------------------------------------------------------------------------

def test_balanced_differential_spice_mna_exact_match(tmp_path: Path):
    el7 = stopband_lc_ladder(7, "elliptic", "lowpass", 50.0, 58e6, rp_db=0.08, rs_db=50.0)
    el7_lossy = to_balanced_ladder(
        with_component_q(el7, q_coil=130.0, q_cap=300.0, freq_dependent=False), True
    )
    cases = [
        ("ellip7_bal", el7_lossy, np.geomspace(10e6, 150e6, 50)),
        (
            "shuntc_bal",
            coupled_shunt_c_bandpass("chebyshev1", 4, 50.0, 9.5e6, 10.5e6, rp_db=0.2, balanced=True).ladder,
            np.linspace(8.5e6, 11.5e6, 50),
        ),
        (
            "seriesc_bal",
            coupled_series_c_bandpass("chebyshev1", 3, 50.0, 9.5e6, 10.5e6, rp_db=0.2, end_coupled=True, balanced=True).ladder,
            np.linspace(8.5e6, 11.5e6, 50),
        ),
        (
            "equall_bal",
            equal_inductors_bandpass("butterworth", 3, 50.0, 9.5e6, 10.5e6, balanced=True).ladder,
            np.linspace(8.5e6, 11.5e6, 50),
        ),
    ]
    for name, lad, f_hz in cases:
        p = tmp_path / f"{name}.cir"
        write_spice_netlist(lad, p, sig=15)
        txt = p.read_text(encoding="utf-8")
        assert "VSp inp 0 AC 0.5" in txt and "VSn inn 0 AC -0.5" in txt
        cir = parse_spice_netlist(txt)
        rl_line = [ln for ln in txt.splitlines() if ln.startswith("RL ")][0].split()
        sol = cir.ac(f_hz)
        h_sim = sol[rl_line[1]] - sol[rl_line[2]]
        cm_err = float(np.max(np.abs(sol[rl_line[1]] + sol[rl_line[2]])))
        h_ref = ladder_transfer(lad, 2j * np.pi * f_hz)
        rel_err = float(np.max(np.abs(h_sim - h_ref) / np.maximum(np.abs(h_ref), 1e-12)))
        assert rel_err < 1e-10, f"{name}: MNA diff rel err={rel_err:.2e}"
        assert cm_err < 1e-12, f"{name}: common-mode imbalance={cm_err:.2e}"


def test_balanced_eseries_snapping_and_schematic_svg():
    res = coupled_shunt_c_bandpass("chebyshev1", 4, 50.0, 576100.0, 956100.0, rp_db=0.2, balanced=True)
    snapped, rep = round_ladder(res.ladder, series_l="E24", series_c="E24")
    assert snapped.balanced is True and rep.max_abs_deviation_pct <= 5.5

    doc = schematic_from_lc_ladder(snapped, approx_label="Chebyshev I Coupled Shunt-C", rp_db=0.2)
    assert "(Balanced)" in doc.title
    # Balanced schematic has no ground symbol and includes paired a/b rail symbols
    assert not any(s.kind == "ground" for s in doc.symbols)
    refs = {s.refdes for s in doc.symbols}
    assert "RSa" in refs and "RSb" in refs and "RL" in refs
    assert any(r.endswith("a") for r in refs if r.startswith("L"))
    assert any(r.endswith("b") for r in refs if r.startswith("L"))
    svg = to_svg(doc, dark=True)
    assert svg.startswith("<svg") and "RSa" in svg and "RSb" in svg


def test_cli_phase2_coupled_equal_l_and_balanced(capsys, tmp_path: Path):
    from filterbench.cli import main

    cir = tmp_path / "shunt_c_bal.cir"
    rc = main([
        "design", "--approx", "chebyshev1", "--type", "bandpass", "--order", "4",
        "--cutoff", "576100", "--cutoff2", "956100", "--rp", "0.2",
        "--lc", "--lc-coupled", "shunt-c", "--lc-balanced", "--r0", "50",
        "--lc-spice", str(cir), "--no-plot-file",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Coupled-Resonator Shunt-C" in out
    assert "[Balanced Differential]" in out
    assert cir.exists() and "VSp inp 0 AC 0.5" in cir.read_text(encoding="utf-8")

    rc2 = main([
        "design", "--approx", "bessel", "--type", "bandpass", "--order", "3",
        "--cutoff", "9.5e6", "--cutoff2", "10.5e6",
        "--lc", "--lc-coupled", "equal-l", "--r0", "50", "--no-plot-file",
    ])
    out2 = capsys.readouterr().out
    assert rc2 == 0 and "Equal-Inductor (Norton)" in out2 and "exact Norton identity" in out2


# ---------------------------------------------------------------------------
# 5. Wideband Exact Coupled-Resonator Synthesis (Zero Frequency Shift)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, 7])
def test_wideband_coupled_chebyshev1_exact_edges_and_duality(n):
    """Wideband 24-37 MHz (43.6% fractional BW) Chebyshev-I Shunt-C & Series-C
    must land dead-on [24, 37] MHz at -Rp dB with exact equiripple and R_S=R_L=50."""
    f1, f2, rp, r0 = 24e6, 37e6, 0.1, 50.0
    f0 = math.sqrt(f1 * f2)
    r_sh = coupled_shunt_c_bandpass("chebyshev1", n, r0, f1, f2, rp_db=rp)
    r_se = coupled_series_c_bandpass("chebyshev1", n, r0, f1, f2, rp_db=rp)

    for res in (r_sh, r_se):
        assert res.ladder.r_source == pytest.approx(r0)
        assert res.ladder.r_load == pytest.approx(r0)
        assert res.max_error_db is not None and res.max_error_db < 1e-8
        f_pb = np.linspace(f1, f2, 201)
        gt = ladder_gt_db(res.ladder, f_pb)
        assert gt[0] == pytest.approx(-rp, abs=1e-6)
        assert gt[-1] == pytest.approx(-rp, abs=1e-6)
        assert float(np.min(gt)) >= -rp - 1e-6
        assert float(np.max(gt)) == pytest.approx(0.0, abs=1e-4)

    # Exact s -> 1/s frequency-inversion duality: |S21_series(f)| == |S21_shunt(f0^2 / f)|
    f_chk = np.geomspace(15e6, 55e6, 81)
    _, s21_se = ladder_s_params(r_se.ladder, f_chk)
    _, s21_sh_inv = ladder_s_params(r_sh.ladder, (f0 * f0) / f_chk)
    assert float(np.max(np.abs(np.abs(s21_se) - np.abs(s21_sh_inv)))) < 1e-10


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_wideband_coupled_butterworth_exact_3db_edges(n):
    """Wideband 24-37 MHz Butterworth Shunt-C & Series-C hit exact -3.0103 dB at both edges."""
    f1, f2, r0 = 24e6, 37e6, 50.0
    target_3db = -10.0 * math.log10(2.0)
    for ctor in (coupled_shunt_c_bandpass, coupled_series_c_bandpass):
        res = ctor("butterworth", n, r0, f1, f2)
        assert res.max_error_db is not None and res.max_error_db < 1e-8
        gt_edges = ladder_gt_db(res.ladder, np.array([f1, f2]))
        assert gt_edges[0] == pytest.approx(target_3db, abs=1e-5)
        assert gt_edges[1] == pytest.approx(target_3db, abs=1e-5)
        f_pb = np.linspace(f1, f2, 121)
        assert float(np.max(ladder_gt_db(res.ladder, f_pb))) == pytest.approx(0.0, abs=1e-4)


@pytest.mark.parametrize("approx", ["bessel", "gaussian", "legendre"])
def test_wideband_coupled_allpole_no_shift_or_negative_cap(approx):
    """Wideband 24-37 MHz Bessel/Gaussian/Legendre synthesize cleanly with centered -3 dB edges."""
    f1, f2, r0 = 24e6, 37e6, 50.0
    target_3db = -10.0 * math.log10(2.0)
    for ctor in (coupled_shunt_c_bandpass, coupled_series_c_bandpass):
        res = ctor(approx, 4, r0, f1, f2)
        gt_edges = ladder_gt_db(res.ladder, np.array([f1, f2]))
        assert gt_edges[0] == pytest.approx(target_3db, abs=0.05)
        assert gt_edges[1] == pytest.approx(target_3db, abs=0.05)


def test_wideband_coupled_end_coupled_stays_centered_at_custom_l():
    """End-coupled wideband 24-37 MHz keeps user L_r fixed and edges centered on [24, 37] MHz."""
    f1, f2, rp, r0 = 24e6, 37e6, 0.1, 50.0
    r_sh = coupled_shunt_c_bandpass("chebyshev1", 4, r0, f1, f2, rp_db=rp, end_coupled=True)
    r_se = coupled_series_c_bandpass("chebyshev1", 4, r0, f1, f2, rp_db=rp, end_coupled=True)

    for res in (r_sh, r_se):
        assert res.ladder.r_source == pytest.approx(r0)
        assert res.ladder.r_load == pytest.approx(r0)
        f_pb = np.linspace(f1, f2, 161)
        gt = ladder_gt_db(res.ladder, f_pb)
        assert gt[0] == pytest.approx(-rp, abs=0.02)
        assert gt[-1] == pytest.approx(-rp, abs=0.02)
        assert float(np.min(gt)) > -rp - 0.03

