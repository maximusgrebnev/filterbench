"""Verification for lumped impedance matching (L / Pi / T networks).

Every synthesis is checked by reconstructing Z_in(w0) from the returned
component values and confirming Z_in == R_S (real).  Also checks reciprocity
(the load port then sees R_L), the virtual-resistance orientation constraints,
the Q relationships, and the single-element impossibility theorem.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.matching import (
    MatchL,
    MatchPi,
    MatchT,
    l_match,
    match_q_min,
    pi_match,
    t_match,
)

W0 = 2 * np.pi * 100e6  # 100 MHz design frequency


# ---------------------------------------------------------------------------
# L-match
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rs,rl", [(50., 100.), (100., 50.), (50., 200.),
                                   (200., 50.), (75., 300.), (300., 75.)])
@pytest.mark.parametrize("lowpass", [True, False])
def test_l_match_matches(rs, rl, lowpass):
    """Z_in(w0) == R_S (real) for every direction and both filter senses."""
    m = l_match(rs, rl, W0, lowpass=lowpass)
    z = m.z_in(W0)
    assert abs(z - rs) < 1e-9 * rs
    assert abs(z.imag) < 1e-9 * rs          # purely real at the design point


@pytest.mark.parametrize("rs,rl", [(50., 100.), (200., 50.), (50., 200.)])
def test_l_match_q_formula(rs, rl):
    rhi, rlo = max(rs, rl), min(rs, rl)
    m = l_match(rs, rl, W0)
    assert m.q == pytest.approx(np.sqrt(rhi / rlo - 1.0), rel=1e-12)
    assert m.q == pytest.approx(match_q_min(rs, rl), rel=1e-12)


@pytest.mark.parametrize("rs,rl", [(50., 100.), (100., 50.), (50., 200.)])
def test_l_match_shunt_on_larger_resistance(rs, rl):
    """The shunt arm sits across the larger resistance (the orientation rule)."""
    m = l_match(rs, rl, W0)
    assert m.shunt_on_load == (rl >= rs)
    # the shunt reactance is across whichever port is larger
    rhi = max(rs, rl)
    assert m.xp == pytest.approx(rhi / m.q, rel=1e-12)


def test_l_match_equal_resistances_raises():
    with pytest.raises(ValueError, match="already matched"):
        l_match(50.0, 50.0, W0)


@pytest.mark.parametrize("lowpass", [True, False])
def test_l_match_element_values_consistent(lowpass):
    """The L/C property values reproduce the stored reactance magnitudes."""
    rs, rl = 50.0, 100.0
    m = l_match(rs, rl, W0, lowpass=lowpass)
    if lowpass:
        assert m.series_L * W0 == pytest.approx(m.xs, rel=1e-12)
        assert 1.0 / (W0 * m.shunt_C) == pytest.approx(m.xp, rel=1e-12)
        assert m.series_C is None and m.shunt_L is None
    else:
        assert 1.0 / (W0 * m.series_C) == pytest.approx(m.xs, rel=1e-12)
        assert m.shunt_L * W0 == pytest.approx(m.xp, rel=1e-12)
        assert m.series_L is None and m.shunt_C is None
    assert m.series_L is None or m.series_L > 0
    assert (m.series_C or m.shunt_C or m.shunt_L) > 0


# ---------------------------------------------------------------------------
# Pi-match
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rs,rl", [(50., 100.), (100., 50.), (50., 200.),
                                   (200., 50.), (75., 300.)])
@pytest.mark.parametrize("lowpass", [True, False])
def test_pi_match_matches_via_rv(rs, rl, lowpass):
    rhi = max(rs, rl)
    rv = rhi / (1.0 + 2.0 ** 2)             # Q = 2
    m = pi_match(rs, rl, W0, rv=rv, lowpass=lowpass)
    z = m.z_in(W0)
    assert abs(z - rs) < 1e-9 * rs
    assert abs(z.imag) < 1e-9 * rs


@pytest.mark.parametrize("rs,rl", [(50., 100.), (100., 50.), (50., 200.)])
def test_pi_rv_and_q_paths_agree(rs, rl):
    """Specifying Q converts to the same R_v and gives the identical network."""
    rhi = max(rs, rl)
    q = 2.5
    by_q = pi_match(rs, rl, W0, q=q)
    by_rv = pi_match(rs, rl, W0, rv=rhi / (1.0 + q ** 2))
    assert by_q.rv == pytest.approx(by_rv.rv, rel=1e-12)
    assert by_q.xs == pytest.approx(by_rv.xs, rel=1e-12)
    assert abs(by_q.z_in(W0) - rs) < 1e-9 * rs


@pytest.mark.parametrize("rs,rl", [(50., 100.), (200., 50.)])
def test_pi_section_qs(rs, rl):
    rv = max(rs, rl) / (1.0 + 2.0 ** 2)
    m = pi_match(rs, rl, W0, rv=rv)
    assert m.qa == pytest.approx(np.sqrt(rl / rv - 1.0), rel=1e-12)
    assert m.qb == pytest.approx(np.sqrt(rs / rv - 1.0), rel=1e-12)
    # shared series reactance = R_v (Q_A + Q_B); shunts = R_port / Q
    assert m.xs == pytest.approx(rv * (m.qa + m.qb), rel=1e-12)
    assert m.xp_source == pytest.approx(rs / m.qb, rel=1e-12)
    assert m.xp_load == pytest.approx(rl / m.qa, rel=1e-12)


def test_pi_rv_orientation_and_bounds():
    """Pi needs 0 < R_v < min(R_S, R_L); out-of-range raises."""
    m = pi_match(50.0, 100.0, W0, rv=25.0)
    assert 0 < m.rv < min(50.0, 100.0)
    with pytest.raises(ValueError, match="R_v"):
        pi_match(50.0, 100.0, W0, rv=100.0)   # >= min
    with pytest.raises(ValueError, match="R_v"):
        pi_match(50.0, 100.0, W0, rv=0.0)


def test_pi_q_must_exceed_qmin():
    qmin = match_q_min(50.0, 100.0)          # = 1.0
    with pytest.raises(ValueError, match="Q_min"):
        pi_match(50.0, 100.0, W0, q=qmin)    # exactly Q_min -> R_v = R_lo, invalid
    with pytest.raises(ValueError, match="Q_min"):
        pi_match(50.0, 100.0, W0, q=qmin * 0.5)


# ---------------------------------------------------------------------------
# T-match
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rs,rl", [(50., 100.), (100., 50.), (50., 200.),
                                   (200., 50.), (75., 300.)])
@pytest.mark.parametrize("lowpass", [True, False])
def test_t_match_matches_via_rv(rs, rl, lowpass):
    rlo = min(rs, rl)
    rv = rlo * (1.0 + 2.0 ** 2)              # Q = 2
    m = t_match(rs, rl, W0, rv=rv, lowpass=lowpass)
    z = m.z_in(W0)
    assert abs(z - rs) < 1e-9 * rs
    assert abs(z.imag) < 1e-9 * rs


@pytest.mark.parametrize("rs,rl", [(50., 100.), (100., 50.), (50., 200.)])
def test_t_rv_and_q_paths_agree(rs, rl):
    rlo = min(rs, rl)
    q = 3.0
    by_q = t_match(rs, rl, W0, q=q)
    by_rv = t_match(rs, rl, W0, rv=rlo * (1.0 + q ** 2))
    assert by_q.rv == pytest.approx(by_rv.rv, rel=1e-12)
    assert abs(by_q.z_in(W0) - rs) < 1e-9 * rs


@pytest.mark.parametrize("rs,rl", [(50., 100.), (200., 50.)])
def test_t_section_qs(rs, rl):
    rv = min(rs, rl) * (1.0 + 2.0 ** 2)
    m = t_match(rs, rl, W0, rv=rv)
    assert m.qa == pytest.approx(np.sqrt(rv / rl - 1.0), rel=1e-12)
    assert m.qb == pytest.approx(np.sqrt(rv / rs - 1.0), rel=1e-12)
    assert m.xs_source == pytest.approx(m.qb * rs, rel=1e-12)
    assert m.xs_load == pytest.approx(m.qa * rl, rel=1e-12)
    # center shunt = parallel sum of the two section shunts (R_v/Q_B, R_v/Q_A)
    assert 1.0 / m.xp == pytest.approx(m.qb / rv + m.qa / rv, rel=1e-12)


def test_t_rv_orientation_and_bounds():
    """T needs R_v > max(R_S, R_L); out-of-range raises."""
    m = t_match(50.0, 100.0, W0, rv=200.0)
    assert m.rv > max(50.0, 100.0)
    with pytest.raises(ValueError, match="R_v"):
        t_match(50.0, 100.0, W0, rv=50.0)    # <= max
    with pytest.raises(ValueError, match="R_v"):
        t_match(50.0, 100.0, W0, rv=100.0)


def test_t_q_must_exceed_qmin():
    with pytest.raises(ValueError, match="Q_min"):
        t_match(50.0, 100.0, W0, q=1.0)      # Q_min = 1.0 -> R_v = R_lo... invalid


# ---------------------------------------------------------------------------
# rv/q argument validation (shared)
# ---------------------------------------------------------------------------

def test_pi_t_need_exactly_one_of_rv_q():
    with pytest.raises(ValueError, match="exactly one"):
        pi_match(50.0, 100.0, W0)                    # neither
    with pytest.raises(ValueError, match="exactly one"):
        pi_match(50.0, 100.0, W0, rv=20.0, q=2.0)    # both
    with pytest.raises(ValueError, match="exactly one"):
        t_match(50.0, 100.0, W0)
    with pytest.raises(ValueError, match="exactly one"):
        t_match(50.0, 100.0, W0, rv=200.0, q=2.0)


@pytest.mark.parametrize("fn", [l_match,
                                lambda *a: pi_match(*a, rv=20.0),
                                lambda *a: t_match(*a, rv=200.0)])
def test_positive_inputs_required(fn):
    with pytest.raises(ValueError):
        fn(-50.0, 100.0, W0)     # negative resistance
    with pytest.raises(ValueError):
        fn(50.0, 100.0, -W0)     # negative frequency


# ---------------------------------------------------------------------------
# Reciprocity: a lossless reciprocal match presents R_L at the load port
# ---------------------------------------------------------------------------

def _pi_zin_from_load(p: MatchPi, w) -> complex:
    if p.lowpass:
        zs = 1j * p.xs * (w / p.omega0)
        zp_src = -1j * p.xp_source * (p.omega0 / w)
        zp_load = -1j * p.xp_load * (p.omega0 / w)
    else:
        zs = -1j * p.xs * (p.omega0 / w)
        zp_src = 1j * p.xp_source * (w / p.omega0)
        zp_load = 1j * p.xp_load * (w / p.omega0)
    # from port 2: zp_load || (zs + (zp_src || R_S))
    return 1.0 / (1.0 / zp_load + 1.0 / (zs + 1.0 / (1.0 / zp_src + 1.0 / p.rs)))


def _t_zin_from_load(t: MatchT, w) -> complex:
    if t.lowpass:
        zs_src = 1j * t.xs_source * (w / t.omega0)
        zs_load = 1j * t.xs_load * (w / t.omega0)
        zp = -1j * t.xp * (t.omega0 / w)
    else:
        zs_src = -1j * t.xs_source * (t.omega0 / w)
        zs_load = -1j * t.xs_load * (t.omega0 / w)
        zp = 1j * t.xp * (w / t.omega0)
    # from port 2: zs_load + (zp || (zs_src + R_S))
    return zs_load + 1.0 / (1.0 / zp + 1.0 / (zs_src + t.rs))


@pytest.mark.parametrize("rs,rl", [(50., 100.), (50., 200.), (200., 50.)])
def test_reciprocity_pi(rs, rl):
    p = pi_match(rs, rl, W0, q=2.0)
    z2 = _pi_zin_from_load(p, W0)
    assert abs(z2 - rl) < 1e-9 * rl
    assert abs(z2.imag) < 1e-9 * rl


@pytest.mark.parametrize("rs,rl", [(50., 100.), (50., 200.), (200., 50.)])
def test_reciprocity_t(rs, rl):
    t = t_match(rs, rl, W0, q=2.0)
    z2 = _t_zin_from_load(t, W0)
    assert abs(z2 - rl) < 1e-9 * rl
    assert abs(z2.imag) < 1e-9 * rl


# ---------------------------------------------------------------------------
# Single-element impossibility theorem
# ---------------------------------------------------------------------------

def test_single_element_cannot_match_distinct_resistances():
    """No single reactive element at any frequency makes Z_in == R_S (real)
    for two distinct real resistances.  Brute-force sweep: the closest any
    single element gets is bounded far away from zero."""
    rs, rl = 50.0, 100.0
    w = np.logspace(np.log10(1e3), np.log10(1e11), 20000)
    vals = np.logspace(-9, -3, 200)
    tol = 1e-6 * rs
    for kind in ("series_L", "series_C", "shunt_L", "shunt_C"):
        best = np.inf
        for v in vals:
            if kind == "series_L":
                zin = rl + 1j * w * v
            elif kind == "series_C":
                zin = rl + 1.0 / (1j * w * v)
            elif kind == "shunt_L":
                zin = 1.0 / (1.0 / (1j * w * v) + 1.0 / rl)
            else:  # shunt_C
                zin = 1.0 / (1.0 / (1j / (w * v)) + 1.0 / rl)
            best = min(best, float(np.min(np.abs(zin - rs))))
        assert best > tol, f"{kind} came within {best} of a match"
        # series elements carry the exact structural floor |R_L - R_S|
        if kind.startswith("series"):
            assert best >= abs(rl - rs) - 1e-9


def test_single_element_series_floor_is_exact():
    """For a series element |Z_in - R_S| >= |R_L - R_S| always (triangle ineq)."""
    rs, rl = 50.0, 200.0
    w = np.logspace(np.log10(1e3), np.log10(1e11), 5000)
    for v in np.logspace(-9, -3, 50):
        for zin in (rl + 1j * w * v, rl + 1.0 / (1j * w * v)):
            assert np.min(np.abs(zin - rs)) >= abs(rl - rs) - 1e-9


# ---------------------------------------------------------------------------
# describe()
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("m", [
    l_match(50., 100., W0),
    l_match(50., 100., W0, lowpass=False),
    pi_match(50., 100., W0, q=2.0),
    t_match(50., 100., W0, q=2.0),
])
def test_describe_is_informative(m):
    s = m.describe()
    assert isinstance(s, str) and len(s) > 10
    assert "f0" in s
    # component magnitudes appear with units
    assert any(u in s for u in (" H", " pF"))


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------

def test_cli_l_match(capsys):
    from filterbench.cli import main
    rc = main(["match", "--rs", "50", "--rl", "100", "--f0", "100e6"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "L-match" in out
    assert "verified" in out
    assert "Q_min" in out


def test_cli_pi_and_t_match(capsys):
    from filterbench.cli import main
    rc = main(["match", "--rs", "50", "--rl", "100", "--f0", "100e6",
               "--topology", "pi", "--q", "2"])
    out = capsys.readouterr().out
    assert rc == 0 and "Pi-match" in out and "R_v" in out

    rc = main(["match", "--rs", "50", "--rl", "100", "--f0", "100e6",
               "--topology", "t", "--rv", "250"])
    out = capsys.readouterr().out
    assert rc == 0 and "T-match" in out


def test_cli_match_equal_resistances_error(capsys):
    from filterbench.cli import main
    rc = main(["match", "--rs", "50", "--rl", "50", "--f0", "100e6"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "already matched" in err


def test_cli_match_pi_needs_q_or_rv(capsys):
    from filterbench.cli import main
    rc = main(["match", "--rs", "50", "--rl", "100", "--f0", "100e6",
               "--topology", "pi"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "exactly one" in err


def test_cli_pi_match_uses_si_inductor_and_capacitor_units(capsys):
    from filterbench.cli import main
    rc = main(["match", "--rs", "50", "--rl", "12.5", "--f0", "145e6",
               "--topology", "pi", "--q", "3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert " nH" in out
    assert " pF" in out
    assert "e-08 H" not in out
    assert "|Z_in - R_S| = 0.00e+00" in out
