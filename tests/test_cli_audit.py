"""Systematic CLI & calculation audit suite (Layers 2–6).

Covers:
- Combinatorial CLI smoke & hygiene checks across all 6 subcommands
- Orphan-flag, adversarial, NaN/Inf, and incompatibility validation (rc == 2)
- Coupled-resonator unified post-processing pipeline (--lc-fit, parasitics, SRF)
- Independent SPICE MNA, SciPy, Passivity, and Digital time-domain oracles
- Preset CLI parity and RU localization leak checks
"""
from __future__ import annotations

import io
import math
import re
import shlex
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np
import pytest
from scipy import signal as _sig

from filterbench.active_cascade import active_cascade, user_notch_pz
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
from filterbench.digital import design_fir, design_iir
from filterbench.exports import active_spice_netlist, verify_active_spice, write_spice_netlist
from filterbench.lc import ladder_s_params, lc_lowpass, with_component_q, with_parasitics
from filterbench.lc_band import band_transform
from filterbench.lc_coupled import equal_inductors_bandpass, to_balanced_ladder
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.pdf_report import localize_log_text
from filterbench.presets import BUILTIN_PRESETS
from filterbench.spice_sim import parse_spice_netlist

_NAN_INF_RE = re.compile(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", re.IGNORECASE)
_ALLOWED_INF_RE = re.compile(r"(?:R_S|R_L|SRF|Q_L|Q_C)\s*=\s*inf\b", re.IGNORECASE)
_REAL_POLE_NOISE_RE = re.compile(r"±\s*[0-9.]+e-(?:0[7-9]|[1-9]\d)j")


def _run_cli(argv: list[str]) -> tuple[int, str, str]:
    out_buf, err_buf = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as wlist:
        warnings.simplefilter("always", RuntimeWarning)
        try:
            with redirect_stdout(out_buf), redirect_stderr(err_buf):
                rc = cli_main(argv)
            code = int(rc)
        except SystemExit as se:
            code = int(se.code) if isinstance(se.code, int) else 2
    rt_warns = [w for w in wlist if issubclass(w.category, RuntimeWarning)]
    assert not rt_warns, f"RuntimeWarning on {argv}: {[str(w.message) for w in rt_warns]}"
    return code, out_buf.getvalue(), err_buf.getvalue()


def _assert_stdout_clean(out: str, tag: str) -> None:
    for ln in out.splitlines():
        cleaned = _ALLOWED_INF_RE.sub("", ln)
        assert not _NAN_INF_RE.search(cleaned), f"[{tag}] NaN/Inf in stdout: {ln}"
        assert not _REAL_POLE_NOISE_RE.search(ln), f"[{tag}] tiny imag noise on real pole: {ln}"


def test_all_builtin_preset_cli_commands_succeed_cleanly():
    """Every built-in preset's documented CLI command exits 0 with clean stdout."""
    for preset in BUILTIN_PRESETS:
        cli_str = preset["cli"].strip()
        assert cli_str.startswith("filterbench ")
        argv = shlex.split(cli_str)[1:]
        if argv[0] == "design" and "--no-plot-file" not in argv:
            argv.append("--no-plot-file")
        rc, out, err = _run_cli(argv)
        assert rc == 0, f"Preset {preset['key']} CLI failed (rc={rc}): {err}"
        _assert_stdout_clean(out, preset["key"])


def test_lc_coupled_uses_unified_post_processing_pipeline(tmp_path: Path):
    """--lc-coupled supports --lc-fit, --lc-dcr/srf/esl, --lc-eseries-l/c, and lossy exports."""
    s2p_p = tmp_path / "coupled.s2p"
    rc, out, err = _run_cli([
        "design", "--approx", "butterworth", "--type", "bandpass", "--order", "3",
        "--cutoff", "9.7e6", "--cutoff2", "11.8e6", "--lc", "--lc-coupled", "equal-l",
        "--lc-balanced", "--r0", "50", "--lc-fit", "--lc-eseries", "E24", "--lc-fit-c", "E24",
        "--lc-s2p", str(s2p_p), "--no-plot-file",
    ])
    assert rc == 0, err
    assert "Equal-Inductor Norton BP: 146 nH shunt coils; 73 nH per rail in series arm (146 nH total)" in out
    assert "Discrete Fit Optimizer (Lock L=E24, Optimize C=E24)" in out
    assert s2p_p.exists()

    rc2, out2, err2 = _run_cli([
        "design", "--approx", "chebyshev1", "--type", "bandpass", "--order", "3",
        "--cutoff", "10.2e6", "--cutoff2", "11.2e6", "--rp", "0.2",
        "--lc", "--lc-coupled", "series-c", "--lc-end-coupled", "--r0", "50",
        "--lc-dcr", "0.05", "--lc-srf", "5e6", "--lc-esl", "5e-12", "--no-plot-file",
    ])
    assert rc2 == 0, err2
    assert "parasitics applied: DCR=0.05 Ω" in out2
    assert "Warning: inductor SRF" in out2


@pytest.mark.parametrize("tag,argv", [
    ("orphan_lc_fit", ["design", "--cutoff", "1e6", "--lc-fit", "--no-plot-file"]),
    ("orphan_lc_coupled", ["design", "--cutoff", "1e6", "--cutoff2", "2e6", "--type", "bandpass", "--lc-coupled", "shunt-c", "--no-plot-file"]),
    ("orphan_lc_dcr", ["design", "--cutoff", "1e6", "--lc-dcr", "0.5", "--no-plot-file"]),
    ("orphan_lc_srf", ["design", "--cutoff", "1e6", "--lc-srf", "100e6", "--no-plot-file"]),
    ("orphan_lc_esl", ["design", "--cutoff", "1e6", "--lc-esl", "1e-9", "--no-plot-file"]),
    ("orphan_lc_balanced", ["design", "--cutoff", "1e6", "--lc-balanced", "--no-plot-file"]),
    ("orphan_lc_split", ["design", "--cutoff", "1e6", "--lc-split", "0:2", "--no-plot-file"]),
    ("orphan_lc_norton", ["design", "--cutoff", "1e6", "--lc-norton", "0:1.2", "--no-plot-file"]),
    ("orphan_lc_topo", ["design", "--cutoff", "1e6", "--lc-topology", "pi", "--no-plot-file"]),
    ("orphan_active_topo", ["design", "--cutoff", "1e3", "--active-topo", "mfb", "--no-plot-file"]),
    ("orphan_active_es_r", ["design", "--cutoff", "1e3", "--active-eseries-r", "E24", "--no-plot-file"]),
    ("orphan_active_es_c", ["design", "--cutoff", "1e3", "--active-eseries-c", "E24", "--no-plot-file"]),
    ("neg_dcr", ["design", "--cutoff", "1e6", "--lc", "--lc-dcr", "-0.1", "--no-plot-file"]),
    ("nan_dcr", ["design", "--cutoff", "1e6", "--lc", "--lc-dcr", "nan", "--no-plot-file"]),
    ("neg_esl", ["design", "--cutoff", "1e6", "--lc", "--lc-esl", "-1e-9", "--no-plot-file"]),
    ("nan_esl", ["design", "--cutoff", "1e6", "--lc", "--lc-esl", "nan", "--no-plot-file"]),
    ("neg_srf", ["design", "--cutoff", "1e6", "--lc", "--lc-srf", "-1e6", "--no-plot-file"]),
    ("zero_srf", ["design", "--cutoff", "1e6", "--lc", "--lc-srf", "0", "--no-plot-file"]),
    ("st_with_dcr", ["design", "--cutoff", "1e6", "--lc", "--st", "load", "--lc-dcr", "0.1", "--no-plot-file"]),
    ("st_with_fit", ["design", "--cutoff", "1e6", "--lc", "--st", "load", "--lc-fit", "--no-plot-file"]),
    ("st_with_coupled", ["design", "--type", "bandpass", "--cutoff", "1e6", "--cutoff2", "2e6", "--lc", "--st", "load", "--lc-coupled", "shunt-c", "--no-plot-file"]),
    ("st_with_balanced", ["design", "--cutoff", "1e6", "--lc", "--st", "load", "--lc-balanced", "--no-plot-file"]),
    ("fir_beta_on_hamming", ["fir", "--taps", "65", "--cutoff", "4000", "--fs", "48000", "--window", "hamming", "--beta", "5"]),
    ("match_nan_rs", ["match", "--rs", "nan", "--rl", "100", "--f0", "100e6"]),
    ("match_inf_f0", ["match", "--rs", "50", "--rl", "100", "--f0", "inf"]),
    ("allpass_nan_f0", ["allpass", "--f0", "nan", "--order", "2", "--q", "2"]),
    ("allpass_inf_q", ["allpass", "--f0", "1000", "--order", "2", "--q", "inf"]),
])
def test_adversarial_and_orphan_cli_flags_return_rc_2(tag: str, argv: list[str]):
    """Invalid, orphan, NaN/Inf, and incompatible CLI flags must fail cleanly with rc == 2."""
    rc, _out, err = _run_cli(argv)
    assert rc == 2, f"[{tag}] expected rc=2, got rc={rc}; stderr={err!r}"
    assert err.strip(), f"[{tag}] expected informative stderr message"


def test_independent_spice_mna_and_digital_oracles(tmp_path: Path):
    """Cross-check LC/Active SPICE netlists via independent MNA solver and digital invariance."""
    # 1. Passive LC MNA vs ABCD (balanced + parasitics)
    ladders = [
        ("bw5_par", with_parasitics(
            with_component_q(lc_lowpass(5, 50.0, 10e6), q_coil=100.0, q_cap=250.0, freq_dependent=False),
            dcr_ohm=0.2, srf_hz=300e6, esl_h=5e-12,
        )),
        ("ellip3_bs_bal", to_balanced_ladder(
            band_transform(
                stopband_lc_ladder(3, "elliptic", "lowpass", 50.0, 1.0 / (2.0 * math.pi), rp_db=0.2, rs_db=40.0),
                88e6, 108e6, "bandstop",
            ),
            balanced=True,
        )),
        ("equal_l_bal", equal_inductors_bandpass(Approximation.BUTTERWORTH, 3, 50.0, 9.7e6, 11.8e6, balanced=True).ladder),
    ]
    for name, lad in ladders:
        cir = write_spice_netlist(lad, tmp_path / f"{name}.cir", sig=12)
        net = cir.read_text(encoding="utf-8")
        ckt = parse_spice_netlist(net)
        f = np.geomspace(lad.cutoff_hz / 10.0, lad.cutoff_hz * 10.0, 80)
        res = ckt.ac(f)
        rload = next(d for d in ckt.devices if d.name.lower() in ("rl", "rload"))
        v1 = np.zeros(len(f), dtype=complex) if ckt.node_names[rload.npos] == "0" else res[ckt.node_names[rload.npos]]
        v2 = np.zeros(len(f), dtype=complex) if ckt.node_names[rload.nneg] == "0" else res[ckt.node_names[rload.nneg]]
        v_src = 2.0 if "AC 2" in net.upper() else 1.0
        s21_sim = (2.0 * math.sqrt(lad.r_source / lad.r_load)) * (np.abs(v1 - v2) / v_src)
        s11_abcd, s21_abcd = ladder_s_params(lad, f)
        assert float(np.max(np.abs(s11_abcd) ** 2 + np.abs(s21_abcd) ** 2)) <= 1.0 + 1e-9
        db_sim = 20.0 * np.log10(np.maximum(s21_sim, 1e-12))
        db_abcd = 20.0 * np.log10(np.maximum(np.abs(s21_abcd), 1e-12))
        mask = db_abcd > -80.0
        assert float(np.max(np.abs(db_sim[mask] - db_abcd[mask]))) < 1e-6, name

    # 2. Active cascade MNA (notches + practical divider)
    spec = FilterSpec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 4, 1000.0)
    proto = design_prototype(spec)
    p, z = np.asarray(proto.poles, complex), np.asarray(proto.zeros, complex)
    for fn in (50.0, 150.0):
        pz, zz = user_notch_pz(2.0 * math.pi * fn, 15.0)
        p, z = np.concatenate([p, pz]), np.concatenate([z, zz])
    casc = active_cascade(p, z, proto.gain, cap=10e-9)
    m_act = verify_active_spice(casc, active_spice_netlist(casc))
    assert m_act["deviation"] < 1e-9

    # 3. Digital step-invariant & impulse-invariant sample exactness + FIR vs firwin
    fs = 48000.0
    t = np.arange(0, 48) / fs
    sp_st = FilterSpec(Approximation.BESSEL, FilterType.LOWPASS, 4, 4000.0)
    s_a = step_response(design_prototype(sp_st), t=t).y
    s_d = _sig.sosfilt(design_iir(sp_st, fs=fs, method="step-invariant").sos, np.ones(48))
    assert float(np.max(np.abs(s_d - s_a))) < 1e-12

    sp_im = FilterSpec(Approximation.CHEBYSHEV1, FilterType.LOWPASS, 5, 5000.0, rp_db=0.2)
    h_a = impulse_response(design_prototype(sp_im), t=t[1:]).y
    imp = np.zeros(48)
    imp[0] = 1.0
    h_d = _sig.sosfilt(design_iir(sp_im, fs=fs, method="impulse-invariant").sos, imp)[1:]
    ratio = h_d[5] / h_a[5]
    assert float(np.max(np.abs(h_d - ratio * h_a)) / np.max(np.abs(h_d))) < 1e-12

    dig_fir = design_fir(129, 5500.0, fs, window="kaiser", beta=8.0)
    assert float(np.max(np.abs(dig_fir.taps - _sig.firwin(129, 5500.0, fs=fs, window=("kaiser", 8.0))))) < 1e-12


def test_ru_localization_covers_coupled_active_eseries_and_auto_order():
    """RU log localization translates coupled-coil notes, active E-series reports, and auto-order bumps."""
    raw = "\n".join([
        "Coupled Series-C: 3 identical coils L = 170.2 nH (natural L = 56.75 nH, realizable [57 nH .. 8.35 µH])",
        "Active E-series rounding (R=E24, C=E12):",
        "  max part deviation: 6.56 %",
        "  max |Δ|H|| across feature band: 0.528 dB",
        "  max pole frequency shift: 3.63 %",
        "Auto-order N=6 → N=7 (Odd N = 3..11 for passive LC (switch Topology to Active Op-Amp for even or higher N))",
        "Synthesized new ABCD Verified baseline (previous Discrete Fit / LC Transformed BOMs remain stored until Reset BOM)",
        "Verification: ✓ ABCD Verified (ideal: 1.0e-10 dB, then Q, E-series L=E12, C=E24 & parasitics applied) · seq(1, 0, 2)",
    ])
    ru = localize_log_text(raw, "ru")
    assert "3 одинак. катушки L = 170.2 nH (естеств. L = 56.75 nH, реализуемо [57 nH .. 8.35 µH])" in ru
    assert "Подбор ряда E для активн. схемы (R=E24, C=E12):" in ru
    assert "макс. откл. номинала: 6.56 %" in ru
    assert "макс. |Δ|H|| в рабочей полосе: 0.528 dB" in ru
    assert "макс. сдвиг частоты полюса: 3.63 %" in ru
    assert "Авто-порядок N=6 → N=7 (для пассивн. LC нужен нечётный N = 3..11" in ru
    assert "Синтезирован новый базовый вариант «ABCD проверено» (предыдущие BOM «Подбор E» / «LC трансформ.» сохраняются до «Сброс BOM»)" in ru
    assert "ряд E L=E12, C=E24" in ru
    for bad in ("identical", "realizable", "rounding", "deviation", "across", "shift", "Auto-order", "switch", "Synthesized", "baseline", "previous", "remain", "stored", "until", "E-series"):
        assert bad not in ru


def test_touchstone_and_describe_tolerate_float_ulp_r_load(tmp_path):
    """Equal-inductor Norton BP and float-ULP R_L drift export Touchstone .s2p and format R_S=R_L cleanly."""
    from dataclasses import replace as _dc_replace
    import numpy as np

    from filterbench.exports import write_spice_netlist, write_touchstone_s2p
    from filterbench.lc import lc_lowpass
    from filterbench.lc_coupled import equal_inductors_bandpass

    res = equal_inductors_bandpass("butterworth", 3, 50.0, 9.7e6, 11.7e6, balanced=True)
    assert res.ladder.r_source == res.ladder.r_load == 50.0
    assert "R_S=R_L=50 Ω" in res.ladder.describe()

    # Synthetic 1e-14 ULP drift (such as double Norton transform) still counts as equal termination
    drifted = _dc_replace(lc_lowpass(3, 50.0, 1e6), r_load=50.0 + 1.4e-14)
    assert "R_S=R_L=50 Ω" in drifted.describe()
    s2p = write_touchstone_s2p(drifted, np.geomspace(1e5, 1e7, 21), tmp_path / "ulp.s2p")
    assert s2p.exists() and "# HZ S RI R 50" in s2p.read_text(encoding="utf-8")
    cir = write_spice_netlist(drifted, tmp_path / "ulp.cir")
    assert "R_S=R_L=50 ohm" in cir.read_text(encoding="utf-8")

    # Genuine unequal termination is still rejected by Touchstone v1.0
    unequal = _dc_replace(lc_lowpass(3, 50.0, 1e6), r_load=75.0)
    with pytest.raises(ValueError, match="single reference resistance"):
        write_touchstone_s2p(unequal, np.geomspace(1e5, 1e7, 21), tmp_path / "bad.s2p")

