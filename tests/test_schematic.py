"""Unit tests for the UI-agnostic schematic layout IR and SVG exporter."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from filterbench.active_cascade import active_cascade
from filterbench.core import Approximation, FilterSpec, FilterType, design_prototype
from filterbench.lc import lc_highpass, lc_lowpass, with_component_q
from filterbench.lc_band import butterworth_bandpass, butterworth_bandstop
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.schematic import (
    format_si,
    schematic_from_active_cascade,
    schematic_from_lc_ladder,
    schematic_from_st_ladder,
    to_svg,
)
from filterbench.singly_terminated import st_lowpass


def test_format_si_ranges():
    assert format_si(50.0, "Ω") == "50 Ω"
    assert format_si(119.5e-9, "H") == "119.5 nH"
    assert format_si(32.44e-12, "F") == "32.44 pF"
    assert format_si(58e6, "Hz") == "58 MHz"
    assert format_si(float("inf"), "Ω") == "∞ Ω"


def test_elliptic_n7_lossy_schematic_and_svg():
    lad = stopband_lc_ladder(7, "Elliptic", "lowpass", 50.0, 58e6, 0.08, 50.0, "pi")
    lossy = with_component_q(lad, q_coil=130.0, q_cap=300.0, freq_dependent=True)
    doc = schematic_from_lc_ladder(lossy, approx_label="Elliptic", rp_db=0.08, rs_db=50.0,
                                   badge="✓ Verified")
    # 7 arms: 4 shunt C + 3 series tanks -> 10 reactive parts + RS + RL = 12 BOM rows
    assert len(doc.bom) == 12
    freq_ann = [a.text for a in doc.annotations if a.role == "freq"]
    assert len(freq_ann) == 3
    assert any("80.83" in t for t in freq_ann)
    assert any("70.57" in t for t in freq_ann)
    assert any("129.3" in t for t in freq_ann)
    q_strs = [s.q_str for s in doc.symbols if s.q_str]
    assert "Q=130" in q_strs and "Q=300" in q_strs

    for dark in (False, True):
        svg = to_svg(doc, dark=dark)
        root = ET.fromstring(svg)
        assert root.tag.endswith("svg")
        assert "80.83 MHz" in svg
        assert "Q=130" in svg


def test_lp_hp_bp_bs_lc_schematics_valid_svg():
    ladders = [
        lc_lowpass(5, 50.0, 1e3),
        lc_highpass(4, 50.0, 2e3),
        butterworth_bandpass(3, 50.0, 500.0, 2000.0),
        butterworth_bandstop(3, 50.0, 500.0, 2000.0),
        stopband_lc_ladder(3, "Elliptic", "lowpass", 50.0, 1e6, 0.5, 40.0, "t"),
    ]
    for lad in ladders:
        doc = schematic_from_lc_ladder(lad, approx_label="Test")
        assert doc.width > 0 and doc.height > 0
        assert len(doc.symbols) >= 4
        assert len(doc.bom) >= 2
        root = ET.fromstring(to_svg(doc, dark=True))
        assert root.tag.endswith("svg")


@pytest.mark.parametrize("side,want_src", [
    ("load", "ac_source"),
    ("source", "ac_source"),
    ("current", "i_source"),
])
def test_singly_terminated_schematics(side, want_src):
    st = st_lowpass(5, 50.0, 1e3, side)
    doc = schematic_from_st_ladder(st)
    kinds = {s.kind for s in doc.symbols}
    assert want_src in kinds
    if side == "source":
        assert "port" in kinds   # open load port
    root = ET.fromstring(to_svg(doc))
    assert root.tag.endswith("svg")


def test_active_cascade_schematic_and_svg():
    spec = FilterSpec(
        approx=Approximation.CHEBYSHEV2, ftype=FilterType.BANDPASS,
        order=3, order_hi=5, cutoff_hz=1000.0, cutoff2_hz=3000.0,
        rs_db=40.0, asymmetric=True,
    )
    proto = design_prototype(spec)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain, cap=10e-9)
    doc = schematic_from_active_cascade(casc, title=spec.describe())
    blocks = [s for s in doc.symbols if s.kind == "opamp_block"]
    assert len(blocks) == len(casc.stages)
    assert len(doc.bom) == len(casc.stages)
    root = ET.fromstring(to_svg(doc, dark=True))
    assert root.tag.endswith("svg")
