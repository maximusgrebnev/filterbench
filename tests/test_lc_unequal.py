"""Comprehensive tests for independent Source R_S and Load R_L (unequal-termination) synthesis.

Covers:
1. All-pole doubly-terminated Darlington synthesis (Butterworth, Chebyshev-I odd & even,
   Bessel, Gaussian, Legendre; LP/HP/BP/BS; pi & T; R_L < R_S and R_L > R_S).
2. Even-order Chebyshev-I passive realizability bound (forbids ratios inside (1/r_crit, r_crit)).
3. Stopband-zero unequal-termination synthesis (Elliptic & Chebyshev-II, odd N=3,5,7,
   LP/HP/BP/BS, pi & T).
4. Zero-mismatch-loss Coupled-Resonator Shunt-C & Series-C Bandpass (direct & end-coupled).
5. Equal-Inductor Norton Bandpass exact R_L matching.
6. Project .fbench.json persistence & backward compatibility, .ftr GenResis/LoadResis import,
   CLI --r-load option, and GUI Source R_S / Load R_L follow toggle + EN/RU PDF export.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from filterbench.cli import main as cli_main
from filterbench.core.prototype import design_prototype
from filterbench.core.response import analyze
from filterbench.core.spec import Approximation, FilterSpec, FilterType
from filterbench.ftr_import import parse_ftr_text
from filterbench.lc import ladder_gt_db, ladder_s_params
from filterbench.lc_band import stopband_band_ladder, verify_band, verify_stopband_band
from filterbench.lc_chebyshev import LCSynthesisError
from filterbench.lc_coupled import (
    allpole_lc_ladder,
    chebyshev_even_min_r_ratio,
    coupled_series_c_bandpass,
    coupled_shunt_c_bandpass,
    equal_inductors_bandpass,
)
from filterbench.lc_elliptic import stopband_lc_ladder, stopband_target, verify_stopband_lc
from filterbench.lc_tuning import sequence_zeros_analyze
from filterbench.project import FilterProject, load_project, save_project, validate_project_dict


# ---------------------------------------------------------------------------
# 1. All-pole unequal-R synthesis (Darlington)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", ["butterworth", "chebyshev1", "bessel", "gaussian", "legendre"])
@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("r_s,r_l", [(50.0, 25.0), (50.0, 200.0), (200.0, 50.0)])
def test_allpole_unequal_lp_hp_exact_gt(approx: str, n: int, r_s: float, r_l: float):
    rp = 0.5
    if approx == "chebyshev1" and n % 2 == 0:
        r_crit = chebyshev_even_min_r_ratio(rp)
        if max(r_l / r_s, r_s / r_l) < r_crit:
            pytest.skip("inside even Chebyshev-I forbidden ratio")

    g0 = 4.0 * r_s * r_l / ((r_s + r_l) ** 2)
    t_dc = (10.0 ** (-rp / 10.0)) if (approx == "chebyshev1" and n % 2 == 0) else 1.0
    shift_db = 10.0 * math.log10(g0 / t_dc)

    for ftype in ("lowpass", "highpass"):
        spec = FilterSpec(
            approx=Approximation(approx),
            ftype=FilterType(ftype),
            order=n,
            cutoff_hz=10e6,
            rp_db=rp,
        )
        proto = design_prototype(spec)
        f_chk = np.geomspace(1e6, 100e6, 120)
        ref_db = analyze(proto, w=2.0 * math.pi * f_chk).mag_db + shift_db

        for topo in ("pi", "t"):
            lad = allpole_lc_ladder(
                approx, ftype, n, r_s, 10e6, r_load=r_l, rp_db=rp, topology=topo
            )
            assert lad.r_source == pytest.approx(r_s, rel=1e-12)
            assert lad.r_load == pytest.approx(r_l, rel=1e-12)
            assert all(e.value > 0.0 and math.isfinite(e.value) for e in lad.elements)
            got_db = ladder_gt_db(lad, f_chk)
            assert float(np.max(np.abs(got_db - ref_db))) < 1e-4


@pytest.mark.parametrize("approx", ["butterworth", "chebyshev1"])
@pytest.mark.parametrize("n", [3, 4, 5])
@pytest.mark.parametrize("ftype", ["bandpass", "bandstop"])
@pytest.mark.parametrize("r_s,r_l", [(50.0, 200.0), (200.0, 50.0)])
def test_allpole_unequal_band_verify(approx: str, n: int, ftype: str, r_s: float, r_l: float):
    lad = allpole_lc_ladder(
        approx, ftype, n, r_s, 10e6, r_load=r_l, cutoff2_hz=15e6, rp_db=0.5, topology="pi"
    )
    assert lad.r_source == pytest.approx(r_s)
    assert lad.r_load == pytest.approx(r_l)
    f_grid = np.geomspace(2e6, 50e6, 400)
    err = verify_band(lad, f_grid, approx=approx, rp_db=0.5, tol_db=1e-4)
    assert err < 1e-4


def test_even_chebyshev_forbidden_ratio_raises_and_boundary_succeeds():
    r_crit = chebyshev_even_min_r_ratio(0.5)
    assert r_crit == pytest.approx(1.98406, rel=1e-4)

    # Strictly inside forbidden interval (50/1.984, 50*1.984) -> must raise LCSynthesisError
    for bad_rl in (50.0, 75.0, 95.0, 30.0):
        with pytest.raises(LCSynthesisError, match="passive realizability"):
            allpole_lc_ladder("chebyshev1", "lowpass", 4, 50.0, 10e6, r_load=bad_rl, rp_db=0.5)

    # At exact boundary r_crit -> succeeds with 0 dB passband peaks
    lad_hi = allpole_lc_ladder("chebyshev1", "lowpass", 4, 50.0, 10e6, r_load=50.0 * r_crit, rp_db=0.5)
    assert lad_hi.r_source == pytest.approx(50.0)
    assert lad_hi.r_load == pytest.approx(50.0 * r_crit)
    peak = float(np.max(ladder_gt_db(lad_hi, np.linspace(1e5, 10e6, 300))))
    assert peak == pytest.approx(0.0, abs=1e-3)


# ---------------------------------------------------------------------------
# 2. Stopband unequal-R synthesis (Elliptic & Chebyshev-II)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", ["elliptic", "chebyshev2"])
@pytest.mark.parametrize("n", [3, 5, 7])
@pytest.mark.parametrize("topo", ["pi", "t"])
@pytest.mark.parametrize("r_s,r_l", [(50.0, 25.0), (50.0, 150.0), (150.0, 50.0)])
def test_stopband_unequal_lp_hp(approx: str, n: int, topo: str, r_s: float, r_l: float):
    fc = 10e6
    tgt = stopband_target(n, approx, 0.5, 40.0)
    f_grid = np.geomspace(fc / 50.0, fc * 50.0, 1500)
    g0 = 4.0 * r_s * r_l / ((r_s + r_l) ** 2)
    for ftype in ("lowpass", "highpass"):
        lad = stopband_lc_ladder(
            n, approx, ftype, r_s, fc, rp_db=0.5, rs_db=40.0, topology=topo, r_load=r_l
        )
        assert lad.r_source == pytest.approx(r_s, rel=1e-12)
        assert lad.r_load == pytest.approx(r_l, rel=1e-12)
        err, s21dc = verify_stopband_lc(lad, f_grid, tgt, 2.0 * math.pi * fc, ftype)
        assert err < 1e-6
        dc_want = math.sqrt(g0) if ftype == "lowpass" else 0.0
        assert s21dc == pytest.approx(dc_want, abs=1e-8)


@pytest.mark.parametrize("approx", ["elliptic", "chebyshev2"])
@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_stopband_unequal_band_and_sequence_zeros(approx: str, resp: str):
    blad = stopband_band_ladder(
        5, approx, 50.0, 10e6, 15e6, response=resp, rp_db=0.5, rs_db=40.0, topology="pi", r_load=150.0
    )
    assert blad.r_source == pytest.approx(50.0)
    assert blad.r_load == pytest.approx(150.0)
    err = verify_stopband_band(blad, np.geomspace(2e6, 50e6, 500), approx=approx, rp_db=0.5, rs_db=40.0)
    assert err < 1e-5

    if resp == "bandpass":
        rep = sequence_zeros_analyze(
            5, approx, "lowpass", 50.0, 10e6, r_load=150.0, rp_db=0.5, rs_db=40.0, topology="pi"
        )
        assert len(rep.candidates) >= 1
        assert rep.best.ladder.r_source == pytest.approx(50.0)
        assert rep.best.ladder.r_load == pytest.approx(150.0)


# ---------------------------------------------------------------------------
# 3. Coupled-Resonator & Equal-Inductor Bandpass unequal-R
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kind", ["shunt_c", "series_c"])
@pytest.mark.parametrize("end_coupled", [False, True])
@pytest.mark.parametrize("r_s,r_l", [(50.0, 200.0), (200.0, 50.0), (50.0, 75.0)])
def test_coupled_bandpass_unequal_zero_mismatch_loss(kind: str, end_coupled: bool, r_s: float, r_l: float):
    fn = coupled_shunt_c_bandpass if kind == "shunt_c" else coupled_series_c_bandpass
    res = fn("chebyshev1", 4, r_s, 37.6e6, 55.4e6, r_load=r_l, rp_db=0.5, end_coupled=end_coupled)
    lad = res.ladder
    assert lad.r_source == pytest.approx(r_s, rel=1e-12)
    assert lad.r_load == pytest.approx(r_l, rel=1e-12)
    ls = [e.value for e in lad.elements if e.kind.startswith("L")]
    assert len(ls) == 4
    assert (max(ls) - min(ls)) / max(ls) < 1e-12
    f_pb = np.linspace(37.6e6, 55.4e6, 200)
    gt = ladder_gt_db(lad, f_pb)
    assert float(np.max(gt)) == pytest.approx(0.0, abs=0.05)
    edges = ladder_gt_db(lad, np.array([37.6e6, 55.4e6]))
    assert float(edges[0]) == pytest.approx(-0.5, abs=0.08)
    assert float(edges[1]) == pytest.approx(-0.5, abs=0.08)


@pytest.mark.parametrize("r_s,r_l", [(50.0, 150.0), (150.0, 50.0)])
def test_equal_inductors_bandpass_unequal_exact_ports(r_s: float, r_l: float):
    res = equal_inductors_bandpass("butterworth", 3, r_s, 37.6e6, 55.4e6, r_load=r_l)
    lad = res.ladder
    assert lad.r_source == pytest.approx(r_s, rel=1e-9)
    assert lad.r_load == pytest.approx(r_l, rel=1e-6)
    ls = [e.value for e in lad.elements if e.kind.startswith("L")]
    assert len(ls) == 3
    assert (max(ls) - min(ls)) / max(ls) < 1e-12


# ---------------------------------------------------------------------------
# 4. Project schema, .ftr import, and CLI --r-load
# ---------------------------------------------------------------------------

def test_project_r_load_roundtrip_and_legacy_compat(tmp_path: Path):
    proj = FilterProject(name="Unequal 50 to 200")
    proj.params["r0"] = 50.0
    proj.params["r_load"] = 200.0
    proj.params["r_load_linked"] = False
    path = tmp_path / "unequal.fbench.json"
    save_project(proj, path)

    loaded = load_project(path)
    assert loaded.params["r0"] == pytest.approx(50.0)
    assert loaded.params["r_load"] == pytest.approx(200.0)
    assert loaded.params["r_load_linked"] is False

    # Legacy file missing r_load & r_load_linked -> inherits r0 and linked=True
    legacy_raw = {
        "schema_version": 1,
        "name": "Legacy 75",
        "params": {"r0": 75.0},
    }
    validated = validate_project_dict(legacy_raw)
    assert validated["params"]["r0"] == pytest.approx(75.0)
    assert validated["params"]["r_load"] == pytest.approx(75.0)
    assert validated["params"]["r_load_linked"] is True


def test_ftr_import_wires_unequal_gen_and_load_resistance():
    txt = """\
LegacyFTR=14.0
FilterType=3
FilterClass=0
Order=5
F1val=10MHz
GenResis=50 Ohms
LoadResis=200 Ohms
Fshunt=1
passive=1
lbasicpanel=1
Basic_QType=2
Basic_BasOrd=5
Basic_LowPassRequire[1]=10MHz
Basic_ToposelectText=Classical
"""
    res = parse_ftr_text(txt, name="LPF_50_200")
    assert res.warnings == []
    assert res.project.params["r0"] == pytest.approx(50.0)
    assert res.project.params["r_load"] == pytest.approx(200.0)
    assert res.project.params["r_load_linked"] is False
    assert "R_S=50" in res.summary and "R_L=200" in res.summary


def test_cli_r_load_flag_end_to_end(capsys):
    rc = cli_main([
        "design", "--approx", "butterworth", "--type", "lowpass",
        "--order", "5", "--cutoff", "10e6", "--lc", "--r0", "50", "--r-load", "200",
        "--no-plot-file",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "R_S=50" in out and "R_L=200" in out

    rc_bp = cli_main([
        "design", "--approx", "chebyshev1", "--type", "bandpass",
        "--order", "4", "--cutoff", "37.6e6", "--cutoff2", "55.4e6",
        "--rp", "0.5", "--lc", "--lc-coupled", "shunt-c",
        "--r0", "50", "--r-load", "200", "--no-plot-file",
    ])
    assert rc_bp == 0
    out_bp = capsys.readouterr().out
    assert "R_S=50" in out_bp and "R_L=200" in out_bp

    # --r-load without --lc -> exit 2
    rc_err = cli_main([
        "design", "--approx", "butterworth", "--type", "lowpass",
        "--order", "3", "--cutoff", "1e6", "--r-load", "200", "--no-plot-file",
    ])
    assert rc_err == 2


# ---------------------------------------------------------------------------
# 5. GUI Source R_S / Load R_L follow toggle, validation, and EN/RU PDF
# ---------------------------------------------------------------------------

def test_gui_rs_rl_follow_and_independent_synthesis(tmp_path: Path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from filterbench.ui.main_window import FilterBenchWindow

    _app = QApplication.instance() or QApplication([])
    win = FilterBenchWindow(prompt_on_close=False)

    # Default: linked (= R_S ON), R_L follows R_S automatically
    assert win.ck_rl_follow.isChecked() is True
    assert win.sp_rl.isEnabled() is False
    win.sp_r0.setValue(75.0)
    assert win.sp_rl.value() == pytest.approx(75.0)
    win.on_design()
    assert win._last_lc_real is not None
    assert win._last_lc_real.r_source == pytest.approx(75.0)
    assert win._last_lc_real.r_load == pytest.approx(75.0)
    assert "--r-load" not in win.build_cli_command()

    # Unlink (= R_S OFF), synthesize 50 -> 200 ohm Butterworth N=5
    win.sp_r0.setValue(50.0)
    win.ck_rl_follow.setChecked(False)
    assert win.sp_rl.isEnabled() is True
    win.sp_rl.setValue(200.0)
    win.sp_order.setValue(5)
    win.on_design()
    assert win._last_lc_real is not None
    assert win._last_lc_real.r_source == pytest.approx(50.0)
    assert win._last_lc_real.r_load == pytest.approx(200.0)
    assert "--r-load 200" in win.build_cli_command()

    # PDF report data shows separate Source R_S and Load R_L in both EN and RU
    pdf_en = win.build_pdf_report_data(language="en")
    keys_en = [k for k, _v in pdf_en.spec_summary]
    assert "Source R_S" in keys_en and "Load R_L" in keys_en

    pdf_ru = win.build_pdf_report_data(language="ru")
    keys_ru = [k for k, _v in pdf_ru.spec_summary]
    assert "Источник R_S" in keys_ru and "Нагрузка R_L" in keys_ru

    # Even-order Chebyshev-I forbidden ratio triggers live validation issue with one-click fix
    idx_ch = win.cb_approx.findData(Approximation.CHEBYSHEV1)
    win.cb_approx.setCurrentIndex(idx_ch)
    win.sp_order.setValue(4)
    win.sp_rp.setValue(0.5)
    win.sp_rl.setValue(75.0)
    issue = win._validate_current_params()
    assert issue is not None and issue.field_key == "r_load"
    issue.apply_fix()
    assert win._validate_current_params() is None

    # Active mode hides Load R_L row; back to LC shows it
    idx_act = win.cb_analog_mode.findData("active")
    win.cb_analog_mode.setCurrentIndex(idx_act)
    win._sync_visibility()
    assert win._rl_row.isHidden() is True
    idx_pi = win.cb_analog_mode.findData("lc_pi")
    win.cb_analog_mode.setCurrentIndex(idx_pi)
    win._sync_visibility()
    assert win._rl_row.isHidden() is False

    # Re-linking snaps R_L back to R_S
    win.ck_rl_follow.setChecked(True)
    assert win.sp_rl.isEnabled() is False
    assert win.sp_rl.value() == pytest.approx(win.sp_r0.value())
