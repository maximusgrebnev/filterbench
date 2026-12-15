"""Verification tests for Track 1 Quick Wins:
- Active biquad topology selector (auto, mfb, tow_thomas, akerberg_mossberg, state_variable)
- Active E-series R/C snapping with degradation report & MNA SPICE verification
- Display precision (3/4/5 sig figs) across Settings, Schematic & BOM
- CLI hooks for --active-topo, --active-eseries-r/c, --lc-split, --lc-norton, --lc-pi-to-t, --lc-t-to-pi
"""
from __future__ import annotations

import pytest

from filterbench.active_cascade import (
    ACTIVE_TOPOLOGIES,
    BiquadStage,
    active_cascade,
)
from filterbench.cli import main as cli_main
from filterbench.core import Approximation, FilterSpec, FilterType, design_prototype
from filterbench.eseries import round_active_cascade
from filterbench.exports import active_spice_netlist, verify_active_spice
from filterbench.lc import lc_lowpass
from filterbench.montecarlo import monte_carlo_stage, stage_sensitivity
from filterbench.project import default_project, load_project, save_project
from filterbench.schematic import (
    schematic_from_active_cascade,
    schematic_from_lc_ladder,
    schematic_from_st_ladder,
)
from filterbench.settings import AppSettings, load_settings, save_settings
from filterbench.singly_terminated import st_lowpass
from filterbench.topology import AkerbergMossberg, MFBLP, StateVariable, TowThomas


@pytest.mark.parametrize("topo", ACTIVE_TOPOLOGIES)
@pytest.mark.parametrize(
    "ftype,fc,f2",
    [
        (FilterType.LOWPASS, 1000.0, None),
        (FilterType.HIGHPASS, 1000.0, None),
        (FilterType.BANDPASS, 1000.0, 3000.0),
        (FilterType.BANDSTOP, 1000.0, 3000.0),
    ],
)
def test_all_active_biquad_topologies_verify_and_mna_spice(topo, ftype, fc, f2):
    """Every active biquad topology passes exact rational identity AND linear-AC MNA SPICE."""
    spec = FilterSpec(Approximation.CHEBYSHEV1, ftype, 3, fc, f2, rp_db=0.5)
    proto = design_prototype(spec)
    casc = active_cascade(
        proto.poles, proto.zeros, proto.gain, cap=10e-9, stage_topology=topo
    )
    assert casc.stage_topology == topo
    m = casc.verify()
    assert m["identity"] < 1e-11
    assert m["grid"] < 1e-8

    # Verify expected biquad stage types actually appear where applicable
    if ftype is FilterType.LOWPASS:
        if topo == "mfb":
            assert any(isinstance(st, MFBLP) for st in casc.stages)
        elif topo == "tow_thomas":
            assert any(isinstance(st, BiquadStage) and isinstance(st.biquad, TowThomas) for st in casc.stages)
        elif topo == "akerberg_mossberg":
            assert any(isinstance(st, BiquadStage) and isinstance(st.biquad, AkerbergMossberg) for st in casc.stages)
        elif topo == "state_variable":
            assert any(isinstance(st, BiquadStage) and isinstance(st.biquad, StateVariable) for st in casc.stages)
    if ftype is FilterType.HIGHPASS and topo == "state_variable":
        assert any(
            isinstance(st, BiquadStage) and isinstance(st.biquad, StateVariable) and st.output == "hp"
            for st in casc.stages
        )

    # Full MNA SPICE simulation cross-check (< 1e-10)
    net = active_spice_netlist(casc)
    sv = verify_active_spice(casc, net, n_grid=401)
    assert sv["deviation"] < 1e-10

    # Schematic & BOM generation covers every stage type cleanly
    doc = schematic_from_active_cascade(casc, sig=4)
    assert len(doc.bom) == len(casc.stages)


@pytest.mark.parametrize("topo", ACTIVE_TOPOLOGIES)
def test_active_eseries_snapping_reports_degradation_and_verifies_mna(topo):
    spec = FilterSpec(Approximation.ELLIPTIC, FilterType.LOWPASS, 4, 3400.0, rp_db=0.5, rs_db=45.0)
    proto = design_prototype(spec)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain, cap=10e-9, stage_topology=topo)

    # Exact pass-through gives zero deviation
    exact_c, exact_rep = round_active_cascade(casc, series_r="exact", series_c="exact")
    assert exact_rep.max_abs_deviation_pct == pytest.approx(0.0)
    assert exact_rep.max_mag_delta_db == pytest.approx(0.0, abs=1e-12)
    assert exact_rep.max_pole_shift_pct == pytest.approx(0.0, abs=1e-12)

    # E96 resistors + E24 capacitors produces bounded shifts and MNA-exact SPICE
    rnd, rep = round_active_cascade(casc, series_r="E96", series_c="E24")
    assert 0.0 < rep.max_abs_deviation_pct <= 5.0
    assert rep.max_mag_delta_db >= 0.0
    assert "Active E-series rounding" in rep.describe()
    sv = verify_active_spice(rnd, active_spice_netlist(rnd), n_grid=401)
    assert sv["deviation"] < 1e-10


def test_biquad_stage_montecarlo_and_sensitivity():
    """Wrapped BiquadStage works directly with montecarlo.stage_sensitivity & monte_carlo_stage."""
    spec = FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 4, 1000.0)
    proto = design_prototype(spec)
    for topo in ("tow_thomas", "akerberg_mossberg", "state_variable"):
        casc = active_cascade(proto.poles, proto.zeros, proto.gain, cap=10e-9, stage_topology=topo)
        st = next(s for s in casc.stages if isinstance(s, BiquadStage))
        sens = stage_sensitivity(st, "omega0")
        assert len(sens) >= 4
        rep = monte_carlo_stage(st, "omega0", st.omega0 * 0.85, st.omega0 * 1.15, tol_pct=2.0, n=60, seed=7)
        assert rep.yield_pct > 50.0


def test_display_precision_settings_and_schematics(tmp_path):
    s = AppSettings(display_digits=5)
    p = tmp_path / "settings.json"
    save_settings(s, p)
    loaded = load_settings(p)
    assert loaded.display_digits == 5
    # Out-of-range digit setting normalizes safely back to 4
    assert AppSettings(display_digits=99).normalized().display_digits == 4

    lad = lc_lowpass(5, 50.0, 12.345e6)
    doc3 = schematic_from_lc_ladder(lad, sig=3)
    doc5 = schematic_from_lc_ladder(lad, sig=5)
    # 5-digit values contain more precision than 3-digit values
    l1_3 = next(b.value for b in doc3.bom if b.refdes.startswith(("L", "C")))
    l1_5 = next(b.value for b in doc5.bom if b.refdes.startswith(("L", "C")))
    assert len(l1_5) > len(l1_3)

    st = st_lowpass(4, 50.0, 12.345e6, "load")
    st_doc5 = schematic_from_st_ladder(st, sig=5)
    assert len(st_doc5.bom) >= 4


def test_cli_active_topo_eseries_and_lc_transforms(capsys, tmp_path):
    spice_out = tmp_path / "tt_e96.cir"
    rc = cli_main([
        "design", "--approx", "chebyshev1", "--type", "lowpass", "--order", "4",
        "--cutoff", "1000", "--rp", "0.5", "--components",
        "--active-topo", "tow_thomas",
        "--active-eseries-r", "E96", "--active-eseries-c", "E24",
        "--spice", str(spice_out),
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "Tow-Thomas LP" in out
    assert "Active E-series rounding (R=E96, C=E24)" in out
    assert spice_out.exists()

    # LC transforms CLI flags: split + Norton on Butterworth N=3 LP (pi: C1-L2-C3)
    rc2 = cli_main([
        "design", "--approx", "butterworth", "--type", "lowpass", "--order", "3",
        "--cutoff", "10e6", "--lc", "--r0", "50", "--lc-topology", "pi",
        "--lc-split", "1:2",
    ])
    assert rc2 == 0
    out2 = capsys.readouterr().out
    assert "Element split applied (index=1, count=2)" in out2

    # Project persistence for new active fields
    proj = default_project()
    proj.params["analog_mode"] = "active"
    proj.params["active_stage_topo"] = "state_variable"
    proj.params["active_eseries_r"] = "E96"
    proj.params["active_eseries_c"] = "E24"
    pp = tmp_path / "act_svf.fbench.json"
    save_project(proj, pp)
    back = load_project(pp)
    assert back.params["active_stage_topo"] == "state_variable"
    assert back.params["active_eseries_r"] == "E96"
    assert back.params["active_eseries_c"] == "E24"


def test_lc_transforms_preserve_finite_q_and_parasitics_exact_identity():
    """split_element and scale_impedance preserve finite Q_L/Q_C + DCR/SRF/ESL
    with exact machine-precision S21/S11 invariance."""
    import numpy as np
    from filterbench.lc import ladder_s_params, with_component_q, with_parasitics
    from filterbench.lc_transforms import scale_impedance, split_element

    lad = lc_lowpass(3, 50.0, 10e6, topology="pi")
    lad = with_component_q(lad, q_coil=130.0, q_cap=300.0, freq_dependent=True)
    lad = with_parasitics(lad, dcr_ohm=0.2, srf_hz=400e6, esl_h=0.5e-9)

    f = np.geomspace(1e6, 50e6, 200)
    s11_0, s21_0 = ladder_s_params(lad, f)

    for idx in (0, 1, 2):
        sp = split_element(lad, idx, 2)
        s11_s, s21_s = ladder_s_params(sp, f)
        assert float(np.max(np.abs(s21_s - s21_0))) < 1e-13
        assert float(np.max(np.abs(s11_s - s11_0))) < 1e-13

    sc = scale_impedance(lad, 2.5)
    s11_z, s21_z = ladder_s_params(sc, f)
    assert float(np.max(np.abs(s21_z - s21_0))) < 1e-13
    assert float(np.max(np.abs(s11_z - s11_0))) < 1e-13


def test_norton_and_star_delta_preserve_uniform_constant_q():
    """Norton transform and pi_to_t/t_to_pi preserve uniform constant-Q with exact S21/S11."""
    import numpy as np
    from filterbench.lc import ladder_s_params, with_component_q
    from filterbench.lc_band import butterworth_bandpass
    from filterbench.lc_transforms import norton_transform, pi_to_t, t_to_pi

    bp = with_component_q(
        butterworth_bandpass(3, 50.0, 9.5e6, 10.5e6),
        q_coil=130.0,
        q_cap=300.0,
        freq_dependent=True,
    )
    f = np.geomspace(5e6, 20e6, 200)
    s11_0, s21_0 = ladder_s_params(bp, f)

    # Norton load-side on C_series[1] -> produces C_shunt-C_series-C_shunt (also verifies constant-Q)
    n1 = norton_transform(bp, 1, 1.15, side="load").ladder
    s11_1, s21_1 = ladder_s_params(n1, f)
    assert float(np.max(np.abs(s21_1 - s21_0))) < 1e-13
    assert float(np.max(np.abs(s11_1 - s11_0))) < 1e-13

    # Norton source-side on L_series[4]
    n2 = norton_transform(bp, 4, 1.12, side="source").ladder
    s11_2, s21_2 = ladder_s_params(n2, f)
    assert float(np.max(np.abs(s21_2 - s21_0))) < 1e-13
    assert float(np.max(np.abs(s11_2 - s11_0))) < 1e-13

    # Also test pi_to_t -> t_to_pi roundtrip on a constant-Q C-pi window
    from filterbench.lc import LCElement, LCLadder
    cpi = LCLadder(
        [
            LCElement("C_shunt", 20e-12, q_cap=300.0, q_freq_dependent=True),
            LCElement("C_series", 10e-12, q_cap=300.0, q_freq_dependent=True),
            LCElement("C_shunt", 25e-12, q_cap=300.0, q_freq_dependent=True),
        ],
        50.0, 50.0, 10e6, 3, "lowpass",
    )
    ct = pi_to_t(cpi, 0)
    cback = t_to_pi(ct, 0)
    s11_p, s21_p = ladder_s_params(cpi, f)
    s11_t, s21_t = ladder_s_params(ct, f)
    s11_b, s21_b = ladder_s_params(cback, f)
    assert float(np.max(np.abs(s21_t - s21_p))) < 1e-13
    assert float(np.max(np.abs(s11_t - s11_p))) < 1e-13
    assert float(np.max(np.abs(s21_b - s21_p))) < 1e-13


