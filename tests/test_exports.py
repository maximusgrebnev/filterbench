"""Verification suite for Touchstone .s2p and SPICE netlist exports.

The Touchstone 2-port order is the classic format trap (column-major:
S11, S21, S12, S22 — "21" before "12"), and a transposing bug is invisible
on symmetric networks.  So the order is pinned with an *asymmetric*
even-order ladder where S11 ≠ S22, and every written file is parsed back
and compared against the in-memory S-matrix.  The SPICE netlist is checked
structurally (source/termination/load, element kinds and values within
formatter precision, .ac line) for both LP and HP topologies.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

from filterbench.exports import (_spice_value, ladder_s_matrix,
                               write_spice_netlist, write_touchstone_s2p)
from filterbench.lc import lc_highpass, lc_lowpass


def _parse_s2p(path):
    """Minimal Touchstone v1.0 reader (independent of the writer)."""
    lines = [ln for ln in path.read_text().splitlines()
             if ln.strip() and not ln.lstrip().startswith("!")]
    option = lines[0]
    rows = []
    for ln in lines[1:]:
        rows.append([float(t) for t in ln.split()])
    return option, np.array(rows)


# ---------------------------------------------------------------------------
# S-matrix properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [2, 3, 5, 7])
def test_s_matrix_unitarity_and_reciprocity(n):
    lad = lc_lowpass(n, 50.0, 1e3)
    f = np.geomspace(10.0, 1e6, 300)
    sm = ladder_s_matrix(lad, f)
    assert sm.shape == (len(f), 2, 2)
    # lossless: each column of the S-matrix is unit
    col1 = np.abs(sm[:, 0, 0]) ** 2 + np.abs(sm[:, 1, 0]) ** 2
    col2 = np.abs(sm[:, 0, 1]) ** 2 + np.abs(sm[:, 1, 1]) ** 2
    assert np.max(np.abs(col1 - 1.0)) < 1e-9
    assert np.max(np.abs(col2 - 1.0)) < 1e-9
    # reciprocal
    assert np.allclose(sm[:, 0, 1], sm[:, 1, 0], atol=0.0)


def test_s_matrix_symmetric_ladder_has_equal_return_loss():
    lad = lc_lowpass(5, 50.0, 1e3)          # odd N: electrically symmetric
    f = np.geomspace(10.0, 1e6, 200)
    sm = ladder_s_matrix(lad, f)
    assert np.allclose(sm[:, 0, 0], sm[:, 1, 1], rtol=1e-10)


def test_s_matrix_asymmetric_ladder_differs_at_ports():
    lad = lc_lowpass(4, 50.0, 1e3)          # even N: NOT symmetric
    f = np.array([3e3])
    sm = ladder_s_matrix(lad, f)
    assert not np.allclose(sm[0, 0, 0], sm[0, 1, 1])   # S11 ≠ S22 somewhere


# ---------------------------------------------------------------------------
# Touchstone file
# ---------------------------------------------------------------------------

def test_s2p_option_line_and_shape(tmp_path):
    lad = lc_lowpass(5, 50.0, 1e3)
    f = np.geomspace(10.0, 1e5, 50)
    p = write_touchstone_s2p(lad, f, tmp_path / "x.s2p")
    option, data = _parse_s2p(p)
    assert option.startswith("#") and " S RI R 50" in option
    assert data.shape == (50, 9)            # f + 4 complex pairs
    assert np.all(np.diff(data[:, 0]) > 0)  # increasing frequency


def test_s2p_column_major_order_pinned_by_asymmetric_ladder(tmp_path):
    """The file's 2nd/3rd pairs must be S21/S12 and 4th pair S22 — checked
    on an even-order ladder where S11 ≠ S22, so a transposed writer fails."""
    lad = lc_lowpass(4, 50.0, 1e3)
    f = np.geomspace(10.0, 1e5, 40)
    p = write_touchstone_s2p(lad, f, tmp_path / "y.s2p")
    _, data = _parse_s2p(p)
    sm = ladder_s_matrix(lad, f)
    # guard: the ladder really is asymmetric at these frequencies
    assert np.max(np.abs(sm[:, 0, 0] - sm[:, 1, 1])) > 1e-3
    np.testing.assert_allclose(data[:, 1] + 1j * data[:, 2],
                               sm[:, 0, 0].real + 1j * sm[:, 0, 0].imag,
                               atol=1e-8)
    # S21 (column-major slot 2)
    np.testing.assert_allclose(data[:, 3] + 1j * data[:, 4],
                               sm[:, 1, 0], atol=1e-8)
    # S12 (slot 3)
    np.testing.assert_allclose(data[:, 5] + 1j * data[:, 6],
                               sm[:, 0, 1], atol=1e-8)
    # S22 (slot 4)
    np.testing.assert_allclose(data[:, 7] + 1j * data[:, 8],
                               sm[:, 1, 1], atol=1e-8)


def test_s2p_rejects_unequal_terminations(tmp_path):
    from filterbench.lc import LCLadder, LCElement
    lad = LCLadder([LCElement("L_series", 1e-3), LCElement("C_shunt", 1e-9)],
                   50.0, 75.0, 1e3, 2, "lowpass")
    with pytest.raises(ValueError, match="single reference"):
        write_touchstone_s2p(lad, np.array([1e3]), tmp_path / "z.s2p")


def test_s2p_rejects_bad_sweep(tmp_path):
    lad = lc_lowpass(3, 50.0, 1e3)
    with pytest.raises(ValueError):
        write_touchstone_s2p(lad, np.array([2e3, 1e3]), tmp_path / "a.s2p")
    with pytest.raises(ValueError):
        write_touchstone_s2p(lad, np.array([]), tmp_path / "b.s2p")


# ---------------------------------------------------------------------------
# SPICE netlist
# ---------------------------------------------------------------------------

def test_spice_value_suffixes():
    # 1e6 must be MEG (bare M is milli in SPICE); sub-unit suffixes lowercase
    # for readability — SPICE is case-insensitive.
    assert _spice_value(4.91816e-3) == "4.91816m"
    assert _spice_value(5.15036e-6) == "5.15036u"
    assert _spice_value(2.2e3) == "2.2K"
    assert _spice_value(1e6) == "1MEG"          # never bare M (that's milli!)
    assert _spice_value(0.5) == "500m"
    with pytest.raises(ValueError):
        _spice_value(-1.0)


_SPICE_SCALE = {"t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3, "": 1.0,
                "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15}
_SPICE_SUFFIX = re.compile(r"(meg|[a-z])$", re.IGNORECASE)


def _spice_num(tok: str) -> float:
    """Parse a SPICE value token, applying its engineering suffix."""
    m = _SPICE_SUFFIX.search(tok)
    if m is None:
        return float(tok)
    suffix = m.group(1).lower()
    if suffix not in _SPICE_SCALE:
        raise ValueError(f"unknown SPICE suffix {suffix!r} in {tok!r}")
    return float(tok[:m.start()]) * _SPICE_SCALE[suffix]


def _parse_spice_elements(path):
    els = []
    for ln in path.read_text().splitlines():
        m = re.match(r"^([LC])(\d+)\s+(\S+)\s+(\S+)\s+(\S+)$", ln.strip())
        if m:
            els.append((m.group(1) + m.group(2), m.group(3), m.group(4),
                        _spice_num(m.group(5))))
    return els


def test_spice_lowpass_netlist_structure(tmp_path):
    lad = lc_lowpass(5, 50.0, 1e3)
    p = write_spice_netlist(lad, tmp_path / "lp.cir")
    text = p.read_text()
    assert "VS in 0 AC 1" in text
    assert "RS in n1 50" in text
    assert re.search(r"^RL n\d+ 0 50$", text, re.M)
    assert ".ac dec" in text and text.rstrip().endswith(".end")
    els = _parse_spice_elements(p)
    assert [e[0] for e in els] == ["L1", "C2", "L3", "C4", "L5"]
    for (name, n1, n2, val), el in zip(els, lad.elements):
        assert name[0] == el.kind[0]
        assert val == pytest.approx(el.value, rel=1e-5)
        # series elements bridge two nodes; shunt elements hit ground
        if el.kind.endswith("shunt"):
            assert n2 == "0"
        else:
            assert n2 != "0"


def test_spice_highpass_netlist_is_dual(tmp_path):
    lad = lc_highpass(3, 50.0, 1e3)
    p = write_spice_netlist(lad, tmp_path / "hp.cir")
    els = _parse_spice_elements(p)
    assert [e[0] for e in els] == ["C1", "L2", "C3"]
    for (_, _n1, n2, _v), el in zip(els, lad.elements):
        assert (n2 == "0") == el.kind.endswith("shunt")


def test_spice_netlist_connectivity_chain(tmp_path):
    """Node names must chain: each series element's output is the next
    element's input (or the load); shunt elements hang off the current node."""
    lad = lc_lowpass(4, 50.0, 1e3)
    p = write_spice_netlist(lad, tmp_path / "chain.cir")
    els = _parse_spice_elements(p)
    text = p.read_text()
    m = re.search(r"^RL (\S+) 0", text, re.M)
    assert m, "no RL line"
    node = re.search(r"^RS in (\S+)", text, re.M).group(1)
    for k, (name, n1, n2, _v) in enumerate(els):
        assert n1 == node, (name, n1, node)
        if lad.elements[k].kind.endswith("series"):
            node = n2
    assert m.group(1) == node
