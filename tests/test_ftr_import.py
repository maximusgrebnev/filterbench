"""Tests for legacy plain-text .ftr / .tfr filter design importer."""
from __future__ import annotations

import math
import os
from pathlib import Path

import pytest

from filterbench.ftr_import import (
    FTRImportError,
    _parse_ftr_number,
    is_ftr_path,
    load_ftr_file,
    parse_ftr_text,
)
from filterbench.lc_elliptic import stopband_lc_ladder

# Minimal faithful excerpts matching real legacy .ftr schemas
_SAMPLE_ELLIPTIC_LPF_FTR = """\
LegacyFTR=14.0
FilterType=7
FilterClass=0
Order=5
F1val=39MHz
F2val=200M
F3val=30 dB
Ripple=.08 dB
MinFreq=3.9 M
MaxFreq=390 M
AnalogorDigital=0
GenResis=50 Ohms
LoadResis=50 Ohms
Fshunt=1
Fseries=0
Lqdef=130
Cqdef=300
passive=1
active=0
digital=0
lbasicpanel=1
Basic_requirements[1]=.08 dB
Basic_requirements[2]=30 dB
Basic_requirements[3]=50 Ohms
Basic_requirements[4]=130
Basic_requirements[5]=300
Basic_QType=6
Basic_LowPassRequire[1]=39MHz
Basic_LowPassRequire[2]=50 MHz
Basic_Toposelect=0
Basic_ToposelectText=Minimum Inductors
Basic_BasOrd=5
MinBasicFreq=3.9 MHz
MaxBasicFreq=390 MHz
CIR1=5
cirrl=50
cirrg=50
ciritype=6
cirnorder=5
cirlopas=1
circutfr=245044226.980003864
cirdbrip=-0.08
cirstopdb=30
cirqcap=300
cirqind=130
cirtyp[1]=2
cirsiz[1]=4.4083927137956724853e-11
cirori[1]=0
cirtyp[2]=5
cirtl[2]=1.344422953064445854e-07
cirtc[2]=7.5757204654050585349e-11
cirori[2]=1
cirtyp[3]=2
cirsiz[3]=1.139391095006494804e-10
cirori[3]=0
cirtyp[4]=5
cirtl[4]=2.2436759019640747022e-07
cirtc[4]=2.2561050214902383378e-11
cirori[4]=1
cirtyp[5]=2
cirsiz[5]=7.2639461517915256161e-11
cirori[5]=0
"""

_SAMPLE_COUPLED_BPF_FTR = """\
LegacyFTR=14.0
FilterType=4
FilterClass=2
Order=4
F1val=48MHz
F2val=18 MHz
F3val=35 dB
Ripple=.2 dB
MinFreq=4.8 M
MaxFreq=480 M
AnalogorDigital=0
GenResis=50 Ohms
LoadResis=50 Ohms
Fshunt=0
Fseries=1
Lqdef=Inf
Cqdef=Inf
passive=1
active=0
digital=0
lbasicpanel=1
Basic_requirements[1]=.2 dB
Basic_requirements[2]=35 dB
Basic_requirements[3]=50 Ohms
Basic_requirements[4]=Inf
Basic_requirements[5]=Inf
Basic_QType=3
Basic_BandPassRequire[1]=48MHz
Basic_BandPassRequire[2]=18 MHz
Basic_BandPassRequire[3]=50 MHz
Basic_Toposelect=4
Basic_ToposelectText=Coupled Resonator Shunt C
Basic_BasOrd=4
MinBasicFreq=4.8 MHz
MaxBasicFreq=480 MHz
cirbw1=250299871.398262084
cirbw2=363397206.927494586
"""


def test_parse_ftr_si_numbers():
    assert _parse_ftr_number("39MHz") == pytest.approx(39e6)
    assert _parse_ftr_number("18 MHz") == pytest.approx(18e6)
    assert _parse_ftr_number("3.9 M") == pytest.approx(3.9e6)
    assert _parse_ftr_number("50 Ohms") == pytest.approx(50.0)
    assert _parse_ftr_number("10 KOhms") == pytest.approx(10e3)
    assert _parse_ftr_number(".08 dB") == pytest.approx(0.08)
    assert _parse_ftr_number("256.4 n") == pytest.approx(256.4e-9)
    assert _parse_ftr_number("1.27 mm") == pytest.approx(1.27e-3)
    assert _parse_ftr_number("200 um") == pytest.approx(200e-6)
    assert _parse_ftr_number("10G") == pytest.approx(10e9)
    assert _parse_ftr_number("Inf") is None
    assert _parse_ftr_number("") is None


def test_is_ftr_path_supports_both_ftr_and_tfr():
    assert is_ftr_path("LPF25-37.6.ftr")
    assert is_ftr_path("BPF37.6-55.4.FTR")
    assert is_ftr_path("legacy_design.tfr")
    assert is_ftr_path("LEGACY.TFR")
    assert not is_ftr_path("project.fbench.json")
    assert not is_ftr_path("meas.s2p")


def test_parse_elliptic_lpf_matches_reference_synthesis():
    res = parse_ftr_text(_SAMPLE_ELLIPTIC_LPF_FTR, name="LPF25-37.6")
    p = res.project.params
    assert res.warnings == []
    assert p["domain"] == "analog"
    assert p["approx"] == "elliptic"
    assert p["ftype"] == "lowpass"
    assert p["order"] == 5
    assert p["cutoff_hz"] == pytest.approx(39e6)
    assert p["rp_db"] == pytest.approx(0.08)
    assert p["rs_db"] == pytest.approx(30.0)
    assert p["r0"] == pytest.approx(50.0)
    assert p["analog_mode"] == "lc_pi"
    assert p["use_ql"] is True and p["ql"] == pytest.approx(130.0)
    assert p["use_qc"] is True and p["qc"] == pytest.approx(300.0)
    assert res.plot_fmin_hz == pytest.approx(3.9e6)
    assert res.plot_fmax_hz == pytest.approx(390e6)
    assert len(res.reference_elements) == 5

    # Verify FilterBench synthesis matches all 5 embedded .ftr elements to < 0.01%
    ladder = stopband_lc_ladder(
        p["order"], p["approx"], p["ftype"], p["r0"], p["cutoff_hz"], p["rp_db"], p["rs_db"], topology="pi"
    )
    assert len(ladder.elements) == len(res.reference_elements)
    for el, ref in zip(ladder.elements, res.reference_elements):
        assert el.kind == ref["kind"]
        assert el.value == pytest.approx(ref["value"], rel=1e-4)
        if "value2" in ref:
            assert el.value2 == pytest.approx(ref["value2"], rel=1e-4)


def test_parse_coupled_shunt_c_bandpass():
    res = parse_ftr_text(_SAMPLE_COUPLED_BPF_FTR, name="BPF37.6-55.4")
    p = res.project.params
    assert res.warnings == []
    assert p["domain"] == "analog"
    assert p["approx"] == "chebyshev1"
    assert p["ftype"] == "bandpass"
    assert p["order"] == 4
    assert p["rp_db"] == pytest.approx(0.2)
    assert p["rs_db"] == pytest.approx(35.0)
    assert p["r0"] == pytest.approx(50.0)
    assert p["analog_mode"] == "lc_coupled_shunt_c"
    assert p["use_ql"] is False
    assert p["use_qc"] is False
    # Exact geometric center 48 MHz & BW 18 MHz
    assert math.sqrt(p["cutoff_hz"] * p["cutoff2_hz"]) == pytest.approx(48e6, rel=1e-6)
    assert (p["cutoff2_hz"] - p["cutoff_hz"]) == pytest.approx(18e6, rel=1e-6)


@pytest.mark.parametrize(
    "fclass,topo_text,expected_ftype,expected_mode",
    [
        (1, "Minimum Inductors", "highpass", "lc_t"),
        (1, "Minimum Capacitors", "highpass", "lc_pi"),
        (2, "Coupled Resonator Series C", "bandpass", "lc_coupled_series_c"),
        (2, "Equal Inductors", "bandpass", "lc_equal_l"),
        (0, "Singly Terminated at Load", "lowpass", "st_load"),
        (0, "Singly Terminated at Source", "lowpass", "st_source"),
        (3, "Classical", "bandstop", "lc_pi"),
    ],
)
def test_topology_and_response_mappings(fclass: int, topo_text: str, expected_ftype: str, expected_mode: str):
    txt = f"""\
LegacyFTR=14.0
FilterType=3
FilterClass={fclass}
Order=3
F1val=10MHz
F2val=2MHz
GenResis=50 Ohms
LoadResis=50 Ohms
Fshunt=1
Fseries=0
passive=1
lbasicpanel=1
Basic_QType=2
Basic_BasOrd=3
Basic_ToposelectText={topo_text}
Basic_LowPassRequire[1]=10MHz
Basic_HighPassRequire[1]=10MHz
Basic_BandPassRequire[1]=10MHz
Basic_BandPassRequire[2]=2MHz
Basic_BandStopRequire[1]=10MHz
Basic_BandStopRequire[2]=2MHz
"""
    res = parse_ftr_text(txt, name="test_topo")
    assert res.project.params["approx"] == "butterworth"
    assert res.project.params["ftype"] == expected_ftype
    assert res.project.params["analog_mode"] == expected_mode


def test_parse_active_and_digital_modes():
    active_txt = """\
LegacyFTR=14.0
FilterType=2
FilterClass=0
Order=4
F1val=5kHz
passive=0
active=1
digital=0
"""
    r_act = parse_ftr_text(active_txt, name="act_bessel")
    assert r_act.project.params["domain"] == "analog"
    assert r_act.project.params["approx"] == "bessel"
    assert r_act.project.params["analog_mode"] == "active"

    iir_txt = """\
LegacyFTR=14.0
FilterType=5
FilterClass=0
Order=6
F1val=4kHz
F3val=60 dB
AnalogorDigital=1
digital=1
IIRFIR=0
DigType=0
SampFreq=48kHz
"""
    r_iir = parse_ftr_text(iir_txt, name="iir_cheb2")
    assert r_iir.project.params["domain"] == "iir"
    assert r_iir.project.params["approx"] == "chebyshev2"
    assert r_iir.project.params["fs_hz"] == pytest.approx(48e3)
    assert r_iir.project.params["iir_method"] == "bilinear"

    fir_txt = """\
LegacyFTR=14.0
FilterType=3
FilterClass=1
Order=4
F1val=6kHz
AnalogorDigital=1
digital=1
IIRFIR=1
FIRtaps=64
SampFreq=48kHz
"""
    r_fir = parse_ftr_text(fir_txt, name="fir_hp")
    assert r_fir.project.params["domain"] == "fir"
    assert r_fir.project.params["ftype"] == "highpass"
    # Highpass FIR enforces odd tap count
    assert r_fir.project.params["fir_taps"] == 65


def test_load_ftr_file_and_error_cases(tmp_path: Path):
    tfr_path = tmp_path / "design.tfr"
    tfr_path.write_text(_SAMPLE_ELLIPTIC_LPF_FTR, encoding="utf-8")
    res = load_ftr_file(tfr_path)
    assert res.source_name == "design"
    assert res.project.params["cutoff_hz"] == pytest.approx(39e6)

    with pytest.raises(FTRImportError):
        load_ftr_file(tmp_path / "missing.ftr")

    empty = tmp_path / "empty.ftr"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(FTRImportError):
        load_ftr_file(empty)

    binary = tmp_path / "bin.ftr"
    binary.write_bytes(b"\x00\x01\x02\x03not_text")
    with pytest.raises(FTRImportError):
        load_ftr_file(binary)

    bad_json = tmp_path / "bad.ftr"
    bad_json.write_text('{"schema_version": 1}', encoding="utf-8")
    with pytest.raises(FTRImportError):
        load_ftr_file(bad_json)


def test_gui_import_ftr_and_open_project_dispatch(tmp_path: Path):
    """End-to-end GUI import via import_ftr_file() and open_project() for .ftr/.tfr."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from filterbench.ui.main_window import FilterBenchWindow

    _app = QApplication.instance() or QApplication([])
    win = FilterBenchWindow(prompt_on_close=False)
    win.set_theme("light")

    lpf_file = tmp_path / "LPF25-37.6.ftr"
    lpf_file.write_text(_SAMPLE_ELLIPTIC_LPF_FTR, encoding="utf-8")
    assert win.import_ftr_file(lpf_file) is True
    # Preserves active theme, synthesizes cleanly, and marks imported workspace unsaved
    assert win._pal["name"] == "light"
    assert win._project_path is None
    assert win._project_name == "LPF25-37.6"
    assert win._project_dirty is True
    assert win._last_lc_real is not None
    assert len(win._last_lc_real.elements) == 5
    assert "ABCD" in win.lbl_verify.text()

    # Also test dispatching .tfr through open_project()
    bpf_file = tmp_path / "BPF37.6-55.4.tfr"
    bpf_file.write_text(_SAMPLE_COUPLED_BPF_FTR, encoding="utf-8")
    assert win.open_project(bpf_file) is True
    assert win._project_name == "BPF37.6-55.4"
    assert win.cb_analog_mode.currentData() == "lc_coupled_shunt_c"
    assert win._last_lc_real is not None
    assert "Coupled" in win.lbl_verify.text() or "ABCD" in win.lbl_verify.text()


def test_gui_import_ftr_file_dialog_path(tmp_path: Path, monkeypatch):
    """Triggering File -> Import Filter File (.ftr / .tfr)... with path=None opens the dialog and imports cleanly."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication, QFileDialog
    from filterbench.ui.main_window import FilterBenchWindow

    _app = QApplication.instance() or QApplication([])
    win = FilterBenchWindow(prompt_on_close=False)

    ftr_file = tmp_path / "LPF25-37.6.ftr"
    ftr_file.write_text(_SAMPLE_ELLIPTIC_LPF_FTR, encoding="utf-8")

    captured: dict[str, str] = {}

    def _fake_open(_parent, caption, directory, flt):
        captured["caption"] = caption
        captured["directory"] = directory
        captured["filter"] = flt
        return str(ftr_file), flt

    monkeypatch.setattr(QFileDialog, "getOpenFileName", staticmethod(_fake_open))

    assert win.import_ftr_file() is True
    assert captured["directory"]
    assert "*.ftr" in captured["filter"] and "*.tfr" in captured["filter"]
    assert win._project_name == "LPF25-37.6"
    assert win._last_lc_real is not None
    assert len(win._last_lc_real.elements) == 5

