"""Tests for Phase 3 RF tuning & real-world parasitics:
1. Parasitic Coil DCR, Coil SRF (C_par), and Capacitor ESL — passivity,
   UHF stopband flyback physics, BOM annotations, and linear-AC MNA SPICE
   verification (single-ended AND balanced differential < 1e-10).
2. Sequence Zeros permutation optimizer for odd-order Elliptic & Chebyshev-II
   LC ladders (LP, HP, BP, BS).
3. Discrete Fit E-series optimizer (locking standard E6..E96 inductors and
   optimizing continuous or discrete E-series capacitors, single-ended & balanced).
4. Phase 3 CLI flags (--lc-dcr, --lc-srf, --lc-esl, --lc-sequence-zeros, --lc-fit).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from filterbench.exports import write_spice_netlist
from filterbench.lc import (
    LCElement,
    ladder_gt_db,
    ladder_s_params,
    ladder_transfer,
    lc_lowpass,
    with_component_q,
    with_parasitics,
)
from filterbench.lc_coupled import coupled_shunt_c_bandpass, to_balanced_ladder
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.lc_tuning import discrete_fit_optimize, sequence_zeros_analyze
from filterbench.schematic import schematic_from_lc_ladder
from filterbench.spice_sim import parse_spice_netlist


# ---------------------------------------------------------------------------
# 1. Parasitics (DCR, SRF, ESL): Validation, Passivity, Flyback, MNA SPICE
# ---------------------------------------------------------------------------

def test_parasitics_validation_guards():
    with pytest.raises(ValueError, match="dcr_ohm"):
        LCElement("L_series", 1e-6, dcr_ohm=-0.1)
    with pytest.raises(ValueError, match="inductors"):
        LCElement("C_shunt", 1e-9, dcr_ohm=0.5)
    with pytest.raises(ValueError, match="srf_hz"):
        LCElement("L_series", 1e-6, srf_hz=0.0)
    with pytest.raises(ValueError, match="inductors"):
        LCElement("C_shunt", 1e-9, srf_hz=1e8)
    with pytest.raises(ValueError, match="esl_h"):
        LCElement("C_shunt", 1e-9, esl_h=-1e-9)
    with pytest.raises(ValueError, match="capacitor"):
        LCElement("L_series", 1e-6, esl_h=1e-9)


def test_parasitics_passivity_and_uhf_stopband_flyback():
    ideal = lc_lowpass(5, 50.0, 50e6, topology="pi")
    par = with_parasitics(
        with_component_q(ideal, q_coil=120.0, q_cap=300.0, freq_dependent=True),
        dcr_ohm=0.35,
        srf_hz=300e6,
        esl_h=1.2e-9,
    )
    f = np.geomspace(1e6, 1e9, 400)
    s11, s21 = ladder_s_params(par, f)
    # Strict passivity across DC..1 GHz including above SRF and cap ESL resonance
    assert float(np.max(np.abs(s11) ** 2 + np.abs(s21) ** 2)) <= 1.0 + 1e-12
    # Real DCR raises DC insertion loss slightly above 0 dB
    gt_dc = float(ladder_gt_db(par, np.array([1e4]))[0])
    assert -0.5 < gt_dc < -0.01
    # Above coil SRF (300 MHz) & shunt cap ESL resonances, UHF stopband flies back above ideal
    gt_id_hi = float(ladder_gt_db(ideal, np.array([1.2e9]))[0])
    gt_par_hi = float(ladder_gt_db(par, np.array([1.2e9]))[0])
    assert gt_par_hi > gt_id_hi + 40.0

    # BOM & schematic display DCR, SRF, ESL annotations
    doc = schematic_from_lc_ladder(par, approx_label="Butterworth")
    loss_cols = " ".join(r.loss_q for r in doc.bom)
    assert "DCR=" in loss_cols and "SRF=" in loss_cols and "ESL=" in loss_cols


@pytest.mark.parametrize("balanced", [False, True])
def test_parasitics_spice_mna_exact_match(tmp_path: Path, balanced: bool):
    el7 = stopband_lc_ladder(7, "elliptic", "lowpass", 50.0, 58e6, rp_db=0.08, rs_db=50.0)
    lad = to_balanced_ladder(
        with_parasitics(
            with_component_q(el7, q_coil=130.0, q_cap=300.0, freq_dependent=False),
            dcr_ohm=0.25,
            srf_hz=350e6,
            esl_h=0.8e-9,
        ),
        balanced,
    )
    f_hz = np.geomspace(5e6, 400e6, 70)
    cir_path = tmp_path / f"par_{balanced}.cir"
    write_spice_netlist(lad, cir_path, sig=15)
    txt = cir_path.read_text(encoding="utf-8")
    assert "Cpar" in txt and "Lesl" in txt
    cir = parse_spice_netlist(txt)
    sol = cir.ac(f_hz)
    rl_line = [ln for ln in txt.splitlines() if ln.startswith("RL ")][0].split()
    h_sim = (sol[rl_line[1]] - sol[rl_line[2]]) if balanced else sol[rl_line[1]]
    h_ref = ladder_transfer(lad, 2j * np.pi * f_hz)
    rel_err = float(np.max(np.abs(h_sim - h_ref) / np.maximum(np.abs(h_ref), 1e-12)))
    assert rel_err < 1e-10


# ---------------------------------------------------------------------------
# 2. Sequence Zeros Permutation Optimizer
# ---------------------------------------------------------------------------

def test_sequence_zeros_elliptic_n7_finds_optimal_spread_and_all_6_perms():
    rep = sequence_zeros_analyze(
        7, "elliptic", "lowpass", 50.0, 58e6,
        rp_db=0.08, rs_db=50.0, q_coil=130.0, q_cap=300.0,
    )
    assert rep.n_total_perms == 6
    assert len(rep.candidates) == 6
    # Best permutation places closest notch (70.57 MHz) in the middle tank!
    assert rep.best.zero_order[1] == 0
    assert rep.best.l_spread < rep.candidates[-1].l_spread
    assert rep.best.combined_spread <= rep.candidates[-1].combined_spread
    # Every permutation realizes the exact same lossless transfer function!
    f_v = np.geomspace(10e6, 150e6, 120)
    ref_db = ladder_gt_db(rep.candidates[0].ladder, f_v)
    for c in rep.candidates[1:]:
        diff = float(np.max(np.abs(ladder_gt_db(c.ladder, f_v) - ref_db)))
        assert diff < 1e-6


def test_sequence_zeros_bandpass_and_chebyshev2():
    rep_bp = sequence_zeros_analyze(
        5, "elliptic", "bandpass", 50.0, 9.0e6, cutoff2_hz=11.0e6,
        rp_db=0.2, rs_db=45.0, topology="pi",
    )
    assert rep_bp.n_total_perms == 2 and len(rep_bp.candidates) >= 1
    assert rep_bp.best.ladder.is_band

    rep_c2 = sequence_zeros_analyze(
        5, "chebyshev2", "lowpass", 50.0, 10e6, rs_db=50.0, topology="t",
    )
    assert rep_c2.n_total_perms == 2 and len(rep_c2.candidates) >= 1


# ---------------------------------------------------------------------------
# 3. Discrete Fit Optimizer (Lock Inductors, Optimize Capacitors)
# ---------------------------------------------------------------------------

def test_discrete_fit_recovers_elliptic_passband_and_notches():
    el7 = stopband_lc_ladder(7, "elliptic", "lowpass", 50.0, 58e6, rp_db=0.08, rs_db=50.0)

    # Continuous optimized caps with locked E12 inductors
    rep_c = discrete_fit_optimize(el7, series_l="E12", series_c=None, q_coil=130.0, q_cap=300.0)
    assert rep_c.after_cost < rep_c.before_cost * 0.1
    assert rep_c.after_pb_delta_db < rep_c.before_pb_delta_db
    assert rep_c.after_notch_err_pct < 0.05

    # Discrete E24 optimized caps with locked E12 inductors
    rep_d = discrete_fit_optimize(el7, series_l="E12", series_c="E24", q_coil=130.0, q_cap=300.0)
    assert rep_d.after_cost <= rep_d.before_cost
    assert rep_d.after_pb_delta_db <= rep_d.before_pb_delta_db


def test_discrete_fit_balanced_coupled_resonator_bp():
    res = coupled_shunt_c_bandpass("chebyshev1", 4, 50.0, 9.5e6, 10.5e6, rp_db=0.2, balanced=True)
    rep = discrete_fit_optimize(res.ladder, series_l="E12", series_c="E24")
    assert rep.fitted_ladder.balanced is True
    assert rep.after_cost <= rep.before_cost
    assert len(rep.changes) == len(res.ladder.elements)


# ---------------------------------------------------------------------------
# 4. Phase 3 CLI Flags
# ---------------------------------------------------------------------------

def test_cli_phase3_sequence_zeros_fit_and_parasitics(capsys, tmp_path: Path):
    from filterbench.cli import main

    cir = tmp_path / "ellip_fit_par.cir"
    rc = main([
        "design", "--approx", "elliptic", "--type", "lowpass", "--order", "7",
        "--cutoff", "58e6", "--rp", "0.08", "--rs", "50",
        "--lc", "--r0", "50", "--lc-q", "130", "--lc-q-cap", "300",
        "--lc-dcr", "0.2", "--lc-srf", "350e6", "--lc-esl", "0.6e-9",
        "--lc-eseries", "E12", "--lc-fit", "--lc-fit-c", "E24",
        "--lc-sequence-zeros", "--lc-spice", str(cir), "--no-plot-file",
    ])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Sequence Zeros — elliptic lowpass N=7" in out
    assert "Discrete Fit Optimizer (Lock L=E12, Optimize C=E24)" in out
    assert cir.exists() and "Cpar" in cir.read_text(encoding="utf-8")


def test_discrete_fit_report_flags_s11_reflection_tradeoff():
    """When worst-case passband |S11| worsens (moves closer to 0 dB) for an S21 win,
    describe() explicitly flags the reflection trade-off."""
    from filterbench.lc_tuning import DiscreteFitReport
    from filterbench.lc import lc_lowpass

    lad = lc_lowpass(3, 50.0, 10e6)
    rep = DiscreteFitReport(
        ideal_ladder=lad,
        naive_ladder=lad,
        fitted_ladder=lad,
        series_l="E96",
        series_c="E6",
        before_pb_delta_db=6.518,
        after_pb_delta_db=1.384,
        before_worst_s11_db=-6.88,
        after_worst_s11_db=-2.42,
        before_notch_err_pct=1.25,
        after_notch_err_pct=0.10,
        before_cost=8.832,
        after_cost=2.218,
        changes=(),
    )
    txt = rep.describe()
    assert "reflection trade-off: +4.46 dB worse for S21 fit" in txt
    assert "Max Notch Freq Error: 1.25%  ->  0.10%" in txt


def test_chebyshev2_passband_uses_minus3db_edge_not_stopband_edge():
    """Chebyshev-II cutoff_hz is the -Rs stopband edge; Discrete Fit and E-series must
    evaluate passband |S21| and |S11| inside the true -3 dB passband, not the -50 dB skirt."""
    from filterbench.eseries import round_ladder
    from filterbench.lc import with_parasitics
    from filterbench.lc_coupled import to_balanced_ladder
    from filterbench.lc_elliptic import stopband_lc_ladder
    from filterbench.lc_tuning import discrete_fit_optimize

    lad = stopband_lc_ladder(7, "chebyshev2", "lowpass", 50.0, 145e6, 0.5, 60.0, topology="pi")

    # E-series passband report evaluates [0.2*f3dB .. f3dB] instead of probing up to the -60 dB edge
    _, es_rep = round_ladder(lad, series_l="E12", series_c="E24")
    assert es_rep.passband_region == "0.2f3dB..f3dB"
    assert es_rep.passband_max_delta_db < 3.0

    # Discrete Fit reports real passband return loss (< -6 dB, never -0.00 dB) and improves both S21 and S11
    fit_rep = discrete_fit_optimize(lad, series_l="E12", series_c="E48")
    assert fit_rep.before_worst_s11_db < -6.0
    assert fit_rep.after_worst_s11_db < -6.0
    assert fit_rep.after_pb_delta_db < fit_rep.before_pb_delta_db
    assert fit_rep.after_cost < fit_rep.before_cost

    # Balanced DCR uses SI engineering prefixes (0.0005 Ω -> 500 µΩ)
    bal = with_parasitics(to_balanced_ladder(lad, True), dcr_ohm=0.001, srf_hz=500e6, esl_h=5e-12)
    assert "DCR = 500 µΩ" in bal.describe()


