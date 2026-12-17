"""Verification suite for E-series (IEC 60063) rounding.

The tables are checked structurally (counts, monotonicity, subset and
decimation relations mandated by IEC 60063, proximity to the geometric
rule) and the rounding pipeline is checked against its re-verification:
rounded elements must be exact table members and the reported degradation
must match an independent recomputation.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterbench.eseries import (
    E_SERIES,
    SERIES_TOLERANCE_PCT,
    ElementRounding,
    nearest,
    round_ladder,
)
from filterbench.lc import lc_highpass, lc_lowpass, ladder_gt_db, verify_butterworth


# ---------------------------------------------------------------------------
# Tables vs IEC 60063 structure
# ---------------------------------------------------------------------------

def test_table_sizes_and_range():
    for name, count in [("E6", 6), ("E12", 12), ("E24", 24),
                        ("E48", 48), ("E96", 96)]:
        table = E_SERIES[name]
        assert len(table) == count, name
        assert all(1.0 <= v < 10.0 for v in table), name
        assert all(b > a for a, b in zip(table, table[1:])), name


def test_subset_and_decimation_relations():
    # IEC: E6 ⊂ E12 ⊂ E24 (two-significant-digit families)
    assert set(E_SERIES["E6"]) <= set(E_SERIES["E12"])
    assert set(E_SERIES["E12"]) <= set(E_SERIES["E24"])
    # IEC: E48 decimates E96 (every second term), E96 decimates E192
    assert E_SERIES["E48"] == E_SERIES["E96"][::2]
    assert set(E_SERIES["E48"]) <= set(E_SERIES["E96"])


def test_tables_follow_geometric_rule_within_tolerance():
    """E96 within 1% of 10^(k/96), E48 within 1% of 10^(k/48), E24 within
    6% of 10^(k/24) (documented historical departures at 2.7…4.7 and 8.2)."""
    for k, v in enumerate(E_SERIES["E96"]):
        ideal = 10.0 ** (k / 96.0)
        assert abs(v - ideal) / ideal < 0.01, (k, v, ideal)
    for k, v in enumerate(E_SERIES["E48"]):
        ideal = 10.0 ** (k / 48.0)
        assert abs(v - ideal) / ideal < 0.01, (k, v, ideal)
    for k, v in enumerate(E_SERIES["E24"]):
        ideal = 10.0 ** (k / 24.0)
        assert abs(v - ideal) / ideal < 0.06, (k, v, ideal)


def test_known_anchors():
    assert E_SERIES["E6"][0] == 1.0 and E_SERIES["E6"][-1] == 6.8
    assert 2.7 in E_SERIES["E24"] and 3.0 in E_SERIES["E24"]
    assert 9.1 == E_SERIES["E24"][-1]
    assert E_SERIES["E96"][-1] == 9.76
    # IEC Table 3 tolerance pairings
    assert SERIES_TOLERANCE_PCT == {"E6": 20.0, "E12": 10.0, "E24": 5.0,
                                    "E48": 2.0, "E96": 1.0}


# ---------------------------------------------------------------------------
# nearest()
# ---------------------------------------------------------------------------

def test_nearest_picks_closest_relative():
    r, dev = nearest(4.6e-6, "E24")          # between 3.9 and 4.7 µH... 4.6 closer to 4.7
    assert r == pytest.approx(4.7e-6)
    assert dev == pytest.approx(100 * (4.7 - 4.6) / 4.6, rel=1e-9)
    r2, _ = nearest(1.44, "E12")             # 1.44 -> 1.5 (12.5% is nearest in E12)
    assert r2 == pytest.approx(1.5)
    r3, _ = nearest(1.44, "E24")             # E24 has 1.5 and 1.3... 1.4 closer to 1.5
    assert r3 == pytest.approx(1.5)


def test_nearest_wraps_at_decade():
    r, _ = nearest(9.95, "E96")              # 9.95 -> 10.0 (= 1.0 next decade)
    assert r == pytest.approx(10.0)
    r2, _ = nearest(9950.0, "E24")
    assert r2 == pytest.approx(10000.0)


def test_nearest_exact_members_unchanged():
    for name in ("E12", "E24", "E96"):
        for v in E_SERIES[name]:
            r, dev = nearest(v * 1e-3, name)
            assert r == pytest.approx(v * 1e-3, rel=1e-12)
            assert dev == pytest.approx(0.0, abs=1e-12)


def test_nearest_rejects_bad_input():
    with pytest.raises(ValueError):
        nearest(-1.0)
    with pytest.raises(ValueError):
        nearest(0.0)
    with pytest.raises(ValueError):
        nearest(1.0, "E77")


# ---------------------------------------------------------------------------
# round_ladder: rounded values are table members; report matches recompute
# ---------------------------------------------------------------------------

def test_rounded_elements_are_table_members():
    lad = lc_lowpass(5, 50.0, 1e3)
    rounded, report = round_ladder(lad, "E24")
    for el in rounded.elements:
        mant = el.value / 10.0 ** math.floor(math.log10(el.value))
        assert any(abs(mant - t) < 1e-9 * max(1.0, t) for t in E_SERIES["E24"]), \
            f"{el.value} is not an E24 value"
    assert len(report.elements) == len(lad.elements)
    assert report.series == "E24"


def test_report_matches_independent_recompute():
    lad = lc_lowpass(5, 50.0, 1e3)
    rounded, report = round_ladder(lad, "E24")
    fc = lad.cutoff_hz
    f_pass = np.geomspace(0.2 * fc, fc, 400)
    d_pass = np.max(np.abs(ladder_gt_db(rounded, f_pass)
                           - ladder_gt_db(lad, f_pass)))
    assert report.passband_max_delta_db == pytest.approx(d_pass, rel=1e-12)
    d_stop = ladder_gt_db(rounded, np.array([2 * fc]))[0] \
        - ladder_gt_db(lad, np.array([2 * fc]))[0]
    assert report.stopband_delta_db == pytest.approx(d_stop, rel=1e-12)
    # per-element deviations consistent
    for entry, el in zip(report.elements, lad.elements):
        assert entry.deviation_pct == pytest.approx(
            100 * (entry.rounded - el.value) / el.value, rel=1e-9)
    assert report.max_abs_deviation_pct == pytest.approx(
        max(abs(e.deviation_pct) for e in report.elements), rel=1e-12)


def test_fc_shift_is_the_realized_minus3db_point():
    """The reported cutoff shift must locate the rounded ladder's actual
    -3.01 dB crossing (independent bisection in the test)."""
    lad = lc_lowpass(5, 50.0, 1e3)
    rounded, report = round_ladder(lad, "E24")

    target = -3.0102999566398140
    lo, hi = lad.cutoff_hz / 8, lad.cutoff_hz * 8
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        g = ladder_gt_db(rounded, np.array([mid]))[0]
        if g > target:
            lo = mid
        else:
            hi = mid
    fc_real = 0.5 * (lo + hi)
    expect = 100 * (fc_real - lad.cutoff_hz) / lad.cutoff_hz
    assert report.fc_shift_pct == pytest.approx(expect, rel=1e-6, abs=1e-6)


def test_rounding_degradation_is_small_for_e24_and_bigger_for_e6():
    """Coarser series → larger reported degradation (same seed-free design)."""
    lad = lc_lowpass(5, 50.0, 1e3)
    _, rep24 = round_ladder(lad, "E24")
    _, rep6 = round_ladder(lad, "E6")
    assert rep6.max_abs_deviation_pct > rep24.max_abs_deviation_pct
    # E24 (±5%) rounding must not wreck the passband badly
    assert rep24.passband_max_delta_db < 1.0


def test_highpass_stopband_probe_is_below_cutoff():
    lad = lc_highpass(5, 50.0, 1e3)
    rounded, report = round_ladder(lad, "E24")
    # HP stopband is below fc: recompute at fc/2 independently
    d = ladder_gt_db(rounded, np.array([500.0]))[0] \
        - ladder_gt_db(lad, np.array([500.0]))[0]
    assert report.stopband_delta_db == pytest.approx(d, rel=1e-12)


def test_rounded_ladder_still_verifies_as_butterworth_shape():
    """Rounded ladder keeps the Butterworth *shape* claim honest: it is no
    longer exact (that's the point of the report), but the nominal one is."""
    lad = lc_lowpass(5, 50.0, 1e3)
    f = np.geomspace(10.0, 1e5, 400)
    verify_butterworth(lad, f)               # nominal: exact
    rounded, _ = round_ladder(lad, "E24")
    err = float(np.max(np.abs(ladder_gt_db(rounded, f)
                              - ladder_gt_db(lad, f))))
    assert err > 1e-6                        # rounding genuinely moved it
    assert err < 3.0                         # ...but not catastrophically


def test_element_rounding_describe_runs():
    e = ElementRounding("L_series", 4.63e-6, 4.7e-6, 1.51)
    assert "L_series" in e.describe()


def test_independent_series_l_and_series_c_with_none_keeps_other_exact():
    """Passing series_l=None, series_c='E24' must leave inductors exact (NOT snap
    them to the default E24), and series_l='E12', series_c=None must leave caps exact."""
    from filterbench.lc_coupled import coupled_shunt_c_bandpass
    from filterbench.lc_elliptic import stopband_lc_ladder

    # 1. Pure L_series / C_series / C_shunt (24-37 MHz Coupled Shunt-C)
    lad = coupled_shunt_c_bandpass("chebyshev1", 4, 50.0, 24e6, 37e6, rp_db=0.1).ladder

    caps_only, rep_c = round_ladder(lad, series_l=None, series_c="E24")
    assert rep_c.series == "L:exact/C:E24"
    assert "nan" not in rep_c.describe().lower()
    for orig, snapped in zip(lad.elements, caps_only.elements):
        if orig.kind.startswith("L_"):
            assert snapped.value == orig.value
        else:
            exp, _ = nearest(orig.value, "E24")
            assert snapped.value == pytest.approx(exp, rel=1e-12)

    inds_only, rep_l = round_ladder(lad, series_l="E12", series_c=None)
    assert rep_l.series == "L:E12/C:exact"
    for orig, snapped in zip(lad.elements, inds_only.elements):
        if orig.kind.startswith("L_"):
            exp, _ = nearest(orig.value, "E12")
            assert snapped.value == pytest.approx(exp, rel=1e-12)
        else:
            assert snapped.value == orig.value

    # 2. Composite resonant tanks (LpCp_series: value=L, value2=C)
    el7 = stopband_lc_ladder(7, "elliptic", "lowpass", 50.0, 58e6, rp_db=0.08, rs_db=50.0)
    el_caps_only, _ = round_ladder(el7, series_l=None, series_c="E24")
    for orig, snapped in zip(el7.elements, el_caps_only.elements):
        if orig.value2:
            assert snapped.value == orig.value  # tank L untouched
            exp_c, _ = nearest(orig.value2, "E24")
            assert snapped.value2 == pytest.approx(exp_c, rel=1e-12)
        else:
            exp_c, _ = nearest(orig.value, "E24")
            assert snapped.value == pytest.approx(exp_c, rel=1e-12)


def test_cli_separate_lc_eseries_l_and_c_flags(capsys):
    """CLI supports --lc-eseries-l and --lc-eseries-c independently and reproduces L=E24/C=E48."""
    from filterbench.cli import main

    rc = main([
        "design", "--approx", "elliptic", "--type", "lowpass", "--order", "7",
        "--cutoff", "58e6", "--rp", "0.08", "--rs", "50",
        "--lc", "--r0", "50", "--lc-topology", "pi",
        "--lc-eseries-l", "E24", "--lc-eseries-c", "E48",
        "--no-plot-file",
    ])
    assert rc == 0
    out = capsys.readouterr().out
    assert "E-series rounding (L:E24/C:E48):" in out
    assert "4.63 %" in out
    assert "0.419 dB" in out

    # Singly-terminated still refuses --lc-eseries-l / --lc-eseries-c
    rc_st = main([
        "design", "--approx", "butterworth", "--type", "lowpass", "--order", "3",
        "--cutoff", "1000", "--lc", "--st", "load", "--lc-eseries-c", "E48",
    ])
    assert rc_st == 2
    assert "--lc-eseries-c" in capsys.readouterr().err


def test_balanced_eseries_describe_prints_on_series_rail_values():
    """Balanced mode snaps & prints per-rail L/2 and 2*C values belonging strictly to E24 / E96."""
    import math
    from filterbench.lc_coupled import to_balanced_ladder
    from filterbench.lc_elliptic import stopband_lc_ladder

    lad = to_balanced_ladder(
        stopband_lc_ladder(7, "elliptic", "lowpass", 50.0, 58e6, rp_db=0.08, rs_db=50.0, r_load=75.0),
        True,
    )
    snapped, rep = round_ladder(lad, series_l="E24", series_c="E96")
    desc = snapped.describe(approx="Elliptic")
    rep_desc = rep.describe()

    # Every series tank rail L must be an exact E24 value and rail C an exact E96 value
    for el in snapped.elements:
        if el.kind == "LpCp_series":
            l_rail = 0.5 * el.value
            c_rail = 2.0 * el.value2
            l_near, l_dev = nearest(l_rail, "E24")
            c_near, c_dev = nearest(c_rail, "E96")
            assert abs(l_dev) < 1e-9
            assert abs(c_dev) < 1e-9
            f0_rail = 1.0 / (2.0 * math.pi * math.sqrt(l_rail * c_rail))
            assert f0_rail == pytest.approx(el.resonates_at_hz, rel=1e-12)

    # describe() and RoundingReport print physical per-rail values (91 nH, 68 nH, 78.7 pF),
    # never off-series unsplit equivalents (182 nH, 136 nH, 39.35 pF)
    assert "91 nH || 17.4 pF" in desc
    assert "68 nH || 78.7 pF" in desc
    assert "series resonator ×2 rails" in desc
    assert "182 nH" not in desc and "136 nH" not in desc and "39.35 pF" not in desc
    assert "(rail)" in rep_desc
    assert "9.1e-08" in rep_desc and "7.87e-11" in rep_desc

