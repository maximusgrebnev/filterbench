"""Verification for the Touchstone v1 reader (import side of exports).

Anchors: write→read round-trip against the in-memory S-matrix; hand-built
RI/MA/DB files with known values; all four frequency units; the column-major
2-port order pinned with S21 != S12; s1p support; honest refusal of v2 files,
>=3-port files, non-S types, malformed lines, and out-of-order frequencies;
interpolation exactness and refusal outside the sweep.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.exports import (
    TouchstoneData,
    interp_touchstone,
    ladder_s_matrix,
    read_touchstone,
    write_touchstone_s2p,
)
from filterbench.lc import lc_lowpass

R = np.radians


def _write(tmp_path, text, name="x.s2p"):
    p = tmp_path / name
    p.write_text(text)
    return p


# ---------------------------------------------------------------------------
# round-trip against the in-memory matrix
# ---------------------------------------------------------------------------

def test_round_trip_matches_internal(tmp_path):
    lad = lc_lowpass(5, 50.0, 1e6)
    f = np.logspace(4, 8, 101)
    p = write_touchstone_s2p(lad, f, tmp_path / "rt.s2p")
    back = read_touchstone(p)
    ref = ladder_s_matrix(lad, f)
    assert np.allclose(back.s, ref, rtol=0, atol=1e-9)
    assert np.allclose(back.f_hz, f, rtol=1e-9)   # writer prints 10 sig digits
    assert back.r_ref == 50.0


def test_round_trip_even_order_asymmetric(tmp_path):
    """Even-order ladder has S11 != S22: a transposing reader cannot hide."""
    lad = lc_lowpass(4, 50.0, 1e6)
    f = np.logspace(4, 8, 51)
    p = write_touchstone_s2p(lad, f, tmp_path / "asym.s2p")
    back = read_touchstone(p)
    ref = ladder_s_matrix(lad, f)
    assert not np.allclose(ref[:, 0, 0], ref[:, 1, 1])      # asymmetric
    assert np.allclose(back.s[:, 0, 0], ref[:, 0, 0], atol=1e-9)
    assert np.allclose(back.s[:, 1, 1], ref[:, 1, 1], atol=1e-9)


# ---------------------------------------------------------------------------
# notations and units (hand-built anchors)
# ---------------------------------------------------------------------------

def test_ri_github_format(tmp_path):
    # the Agilent/Keysight doc's own example line
    p = _write(tmp_path, "# GHZ S RI R 50.0\n"
               "1.0000  0.3926  -0.1211  -0.0003  -0.0021  "
               "-0.0003  -0.0021  0.3926  -0.1211\n")
    d = read_touchstone(p)
    assert d.f_hz[0] == pytest.approx(1e9, rel=1e-12)
    assert d.s[0, 0, 0] == pytest.approx(0.3926 - 0.1211j, abs=1e-12)
    assert d.s[0, 0, 1] == pytest.approx(-0.0003 - 0.0021j, abs=1e-12)
    assert d.s[0, 1, 0] == pytest.approx(-0.0003 - 0.0021j, abs=1e-12)
    assert d.s[0, 1, 1] == pytest.approx(0.3926 - 0.1211j, abs=1e-12)


def test_ma_order_and_conversion(tmp_path):
    p = _write(tmp_path, "# HZ S MA R 50\n"
               "1e6  0.5 90.0  0.8 45.0  0.2 -30.0  0.6 0.0\n")
    d = read_touchstone(p)
    # file pairs are S11, S21, S12, S22 (column-major); matrix indices:
    # S11 -> [0,0], S21 -> [1,0], S12 -> [0,1], S22 -> [1,1]
    assert d.s[0, 0, 0] == pytest.approx(0.5j, rel=1e-12)
    assert d.s[0, 1, 0] == pytest.approx(0.8 * np.exp(1j * R(45)), rel=1e-12)
    assert d.s[0, 0, 1] == pytest.approx(0.2 * np.exp(1j * R(-30)), rel=1e-12)
    assert d.s[0, 1, 1] == pytest.approx(0.6, rel=1e-12)
    # S21 and S12 distinct -> the column-major order is pinned, not transposed
    assert d.s[0, 1, 0] != d.s[0, 0, 1]


def test_db_conversion(tmp_path):
    p = _write(tmp_path, "# MHZ S DB R 50\n"
               "100.0 -6.020599913 0.0 0.0 0.0 0.0 0.0 0.0 90.0\n")
    d = read_touchstone(p)
    assert abs(d.s[0, 0, 0]) == pytest.approx(0.5, rel=1e-9)
    assert d.f_hz[0] == pytest.approx(1e8, rel=1e-12)
    assert np.degrees(np.angle(d.s[0, 1, 1])) == pytest.approx(90.0, abs=1e-9)


@pytest.mark.parametrize("unit,scale", [("HZ", 1.0), ("KHZ", 1e3),
                                        ("MHZ", 1e6), ("GHZ", 1e9)])
def test_frequency_units(tmp_path, unit, scale):
    p = _write(tmp_path, f"# {unit} S RI R 50\n1.0 0.0 0.0 1.0 0.0 1.0 0.0 "
                         "0.0 0.0\n", name="u.s2p")
    d = read_touchstone(p)
    assert d.f_hz[0] == pytest.approx(scale, rel=1e-12)


def test_lowercase_option_line(tmp_path):
    p = _write(tmp_path, "# hz s ri r 75\n1e6 1 0 0 0 0 0 1 0\n")
    d = read_touchstone(p)
    assert d.r_ref == 75.0


def test_r50_single_token(tmp_path):
    p = _write(tmp_path, "# HZ S RI R50\n1e6 0.1 0.0 0.9 0.0 0.9 0.0 "
                         "0.1 0.0\n")
    assert read_touchstone(p).r_ref == 50.0


def test_comments_anywhere(tmp_path):
    p = _write(tmp_path, "! leading comment\n"
               "! another\n"
               "# HZ S RI R 50   ! trailing on option line\n"
               "1e6 0.1 0.0 0.9 0.0 0.9 0.0 0.1 0.0   ! trailing on data\n"
               "! final comment\n")
    d = read_touchstone(p)
    assert len(d.comments) >= 3
    assert d.s.shape == (1, 2, 2)


def test_s1p_file(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n1e6 0.2 0.1\n2e6 0.3 0.0\n",
               name="one.s1p")
    d = read_touchstone(p)
    assert d.s.shape == (2, 1, 1)
    assert d.s[1, 0, 0] == pytest.approx(0.3, rel=1e-12)


# ---------------------------------------------------------------------------
# honest refusals
# ---------------------------------------------------------------------------

def test_v2_file_refused(tmp_path):
    p = _write(tmp_path, "[Version] 2.0\n# HZ S RI R 50\n"
               "1e6 0.1 0 0.9 0 0.9 0 0.1 0\n")
    with pytest.raises(ValueError, match="v2"):
        read_touchstone(p)


def test_three_port_refused(tmp_path):
    row = "1e6 " + " ".join(["0.1 0.0"] * 9)
    p = _write(tmp_path, f"# HZ S RI R 50\n{row}\n", name="three.s3p")
    with pytest.raises(ValueError, match="1- and 2-port"):
        read_touchstone(p)


def test_non_s_type_refused(tmp_path):
    p = _write(tmp_path, "# HZ Y RI R 50\n1e6 0.1 0 0.9 0 0.9 0 0.1 0\n")
    with pytest.raises(ValueError, match="not"):
        read_touchstone(p)


def test_missing_option_refused(tmp_path):
    p = _write(tmp_path, "! no option line\n1e6 0.1 0 0.9 0 0.9 0 0.1 0\n")
    with pytest.raises(ValueError, match="option line"):
        read_touchstone(p)


def test_duplicate_option_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n# HZ S RI R 50\n"
               "1e6 0.1 0 0.9 0 0.9 0 0.1 0\n")
    with pytest.raises(ValueError, match="duplicate"):
        read_touchstone(p)


def test_missing_r_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI 50\n1e6 0.1 0 0.9 0 0.9 0 0.1 0\n")
    with pytest.raises(ValueError, match="reference"):
        read_touchstone(p)


def test_unknown_unit_and_format_refused(tmp_path):
    p = _write(tmp_path, "# THZ S RI R 50\n1e6 0 0 1 0 1 0 0 0\n")
    with pytest.raises(ValueError, match="unit"):
        read_touchstone(p)
    p = _write(tmp_path, "# HZ S XY R 50\n1e6 0 0 1 0 1 0 0 0\n")
    with pytest.raises(ValueError, match="format"):
        read_touchstone(p)


def test_wrong_column_count_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n"
               "1e6 0.1 0 0.9 0 0.9 0 0.1 0\n"
               "2e6 0.1 0 0.9 0\n")
    with pytest.raises(ValueError, match="columns"):
        read_touchstone(p)


def test_non_increasing_frequencies_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n"
               "2e6 0 0 1 0 1 0 0 0\n1e6 0 0 1 0 1 0 0 0\n")
    with pytest.raises(ValueError, match="increasing"):
        read_touchstone(p)


def test_non_finite_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n1e6 nan 0 1 0 1 0 0 0\n")
    with pytest.raises(ValueError, match="non-finite"):
        read_touchstone(p)


def test_extension_mismatch_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n1e6 0 0 1 0 1 0 0 0\n",
               name="wrong.s1p")
    with pytest.raises(ValueError, match="extension"):
        read_touchstone(p)


def test_empty_file_refused(tmp_path):
    p = _write(tmp_path, "! only comments\n# HZ S RI R 50\n")
    with pytest.raises(ValueError, match="no data"):
        read_touchstone(p)


def test_binary_file_friendly_error(tmp_path):
    p = tmp_path / "bad.s2p"
    p.write_bytes(bytes([0x89, 0x50, 0x4e, 0x47]))
    with pytest.raises(ValueError, match="not valid text"):
        read_touchstone(p)


# ---------------------------------------------------------------------------
# interpolation
# ---------------------------------------------------------------------------

def test_interp_linear_is_exact_midpoint(tmp_path):
    # S21 ramps linearly 0 -> 1+1j between 1e6 and 2e6
    rows = []
    for k in range(11):
        t = k / 10.0
        rows.append(f"{1e6 * (1 + t):.10e} {0.0} {0.0} "
                    f"{t:.10e} {t:.10e} {t:.10e} {t:.10e} {0.0} {0.0}")
    p = _write(tmp_path, "# HZ S RI R 50\n" + "\n".join(rows) + "\n")
    d = read_touchstone(p)
    got = interp_touchstone(d, np.array([1.5e6]))[0]
    assert got[0, 1] == pytest.approx(0.5 + 0.5j, rel=1e-12)


def test_interp_out_of_range_refused(tmp_path):
    p = _write(tmp_path, "# HZ S RI R 50\n"
               "1e6 0 0 1 0 1 0 0 0\n2e6 0 0 1 0 1 0 0 0\n")
    d = read_touchstone(p)
    with pytest.raises(ValueError, match="outside"):
        interp_touchstone(d, np.array([5e5]))
    with pytest.raises(ValueError, match="outside"):
        interp_touchstone(d, np.array([3e6]))


def test_interp_at_nodes_reproduces_file(tmp_path):
    lad = lc_lowpass(3, 50.0, 1e6)
    f = np.logspace(4, 8, 41)
    p = write_touchstone_s2p(lad, f, tmp_path / "i.s2p")
    d = read_touchstone(p)
    got = interp_touchstone(d, f[[0, 20, 40]])
    assert np.allclose(got, d.s[[0, 20, 40]], atol=1e-12)


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------

def test_cli_s2p_inspect(tmp_path, capsys):
    from filterbench.cli import main
    lad = lc_lowpass(5, 50.0, 1e6)
    f = np.logspace(4, 8, 101)
    p = write_touchstone_s2p(lad, f, tmp_path / "cli.s2p")
    rc = main(["s2p", str(p)])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2-port" in out and "R = 50" in out
    assert "passive" in out
    # at fc the doubly-terminated Butterworth reads -3.01 dB on S21
    assert "-3.01" in out


def test_cli_s2p_at(tmp_path, capsys):
    from filterbench.cli import main
    lad = lc_lowpass(5, 50.0, 1e6)
    f = np.logspace(4, 8, 101)
    p = write_touchstone_s2p(lad, f, tmp_path / "cli2.s2p")
    rc = main(["s2p", str(p), "--at", "1e6"])
    out = capsys.readouterr().out
    assert rc == 0 and "-3.01" in out


def test_cli_s2p_errors(tmp_path, capsys):
    from filterbench.cli import main
    bad = _write(tmp_path, "# HZ S RI R 50\n2e6 0 0 1 0 1 0 0 0\n"
                           "1e6 0 0 1 0 1 0 0 0\n")
    rc = main(["s2p", str(bad)])
    assert rc == 2
    assert "increasing" in capsys.readouterr().err
    rc = main(["s2p", str(tmp_path / "missing.s2p")])
    assert rc == 2
