"""Verification suite for the singly-terminated Butterworth LC ladders.

The synthesis is Cauer method I: the even/odd split of the Butterworth
polynomial B_N(s) gives the driving-point immittances Z_out = B/A (load
side, source shorted) and Z_in = A/C (source side, load open), whose
continued-fraction quotients are the element g-values.  Every ladder is
verified by *re-analyzing the network*: ABCD through the shared ladder
machinery must reproduce |H|² = 1/(1+(w/wc)^2N) (LP) or its complement (HP)
over four decades — so a wrong split, denormalization, or structure fails
loudly instead of printing bad coils.

Anchors, independent of the synthesis itself:
  * hand-derived closed forms for N ≤ 3 (both sides);
  * the exact endpoint identities g = sin(pi/2N) (near the termination)
    and g = N·sin(pi/2N) (input end) — mirrored on the source side;
  * the mirror theorem g_source(n) == reverse(g_load(n));
  * |H(fc)|² = 1/2 exactly and the -20N dB/decade roll-off slope.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterlab.lc import LCElement, ladder_abcd
from filterlab.singly_terminated import (
    STSynthesisError,
    STLadder,
    _butterworth_poly,
    _polydiv,
    _trim,
    st_highpass,
    st_highpass_g,
    st_lowpass,
    st_lowpass_g,
)

RSQRT2 = math.sqrt(2.0)


# ---------------------------------------------------------------------------
# hand-derived closed forms (independent of the Cauer machinery)
# ---------------------------------------------------------------------------

def test_g_values_hand_derived_small_n():
    # N=1: single series L (load) / shunt C (source): g = 1 both sides.
    assert st_lowpass_g(1, "load") == pytest.approx([1.0], abs=1e-12)
    assert st_lowpass_g(1, "source") == pytest.approx([1.0], abs=1e-12)
    # N=2 load: series L, shunt C into R_L.  H = 1/(1 + sL + s^2·L·C·R_L)...
    # matched to s^2 + sqrt(2)s + 1:  L = sqrt(2), C = 1/sqrt(2).
    assert st_lowpass_g(2, "load") == pytest.approx(
        [RSQRT2, 1.0 / RSQRT2], abs=1e-12)
    # N=2 source (mirror): shunt... no — series L = 1/sqrt(2), shunt C = sqrt(2).
    assert st_lowpass_g(2, "source") == pytest.approx(
        [1.0 / RSQRT2, RSQRT2], abs=1e-12)
    # N=3 load: L-C-L.  A = 1+s^2·L1·C2, B = s(L1+L3)+s^3·L1L3C2 matched to
    # s^3+2s^2+2s+1  ->  L3 = 1/2, L1 = 3/2, C2 = 4/3 (all checks pass).
    assert st_lowpass_g(3, "load") == pytest.approx([1.5, 4.0 / 3.0, 0.5],
                                                    abs=1e-12)
    # N=3 source: C-L-C (open load absorbs nothing — must end shunt).
    # A = 1+s^2·L2·C3, C = s(C1+C3)+s^3·L2C1C3  ->  C1 = 1/2, L2 = 4/3,
    # C3 = 3/2.
    assert st_lowpass_g(3, "source") == pytest.approx([0.5, 4.0 / 3.0, 1.5],
                                                      abs=1e-12)


def test_endpoint_identities():
    """g near the termination = sin(pi/2N); g at the input end = N·sin(pi/2N).

    Mirrored on the source side.  Exact to ~1e-14 for N ≤ 20; the tolerance
    scales with the B_N coefficient precision beyond (same law as the
    verification tolerance).
    """
    for n in range(1, 31):
        gl = st_lowpass_g(n, "load")
        gs = st_lowpass_g(n, "source")
        near = math.sin(math.pi / (2 * n))
        inp = n * math.sin(math.pi / (2 * n))
        tol_near = 1e-11
        tol_inp = 1e-10 * max(1.0, float(np.max(np.abs(_butterworth_poly(n)))) / 1e4)
        assert gl[-1] == pytest.approx(near, abs=tol_near), n
        assert gl[0] == pytest.approx(inp, abs=tol_inp), n
        assert gs[0] == pytest.approx(near, abs=tol_near), n
        assert gs[-1] == pytest.approx(inp, abs=tol_inp), n


def test_mirror_theorem():
    """Z_in(source side) = 1/Z_out(load side) for the same B_N — the two
    solutions are exact ladder mirrors."""
    for n in range(1, 31):
        gl = st_lowpass_g(n, "load")
        gs = st_lowpass_g(n, "source")
        assert gs == pytest.approx(gl[::-1], abs=1e-11), n


def test_hp_g_values_equal_lp_g_values():
    """The highpass is the element-wise dual — same Cauer g-values."""
    for n in (1, 3, 5, 8):
        for side in ("load", "source"):
            assert st_highpass_g(n, side) == pytest.approx(
                st_lowpass_g(n, side), abs=1e-12)


# ---------------------------------------------------------------------------
# network re-analysis: the defining Butterworth response
# ---------------------------------------------------------------------------

def _four_decades(fc):
    return np.logspace(math.log10(fc / 100.0), math.log10(fc * 100.0), 2001)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 10])
@pytest.mark.parametrize("side", ["load", "source"])
def test_lowpass_matches_butterworth(n, side):
    fc, r0 = 1000.0, 50.0
    lad = st_lowpass(n, r0, fc, side)
    err = lad.verify(_four_decades(fc))
    assert err <= 1e-9
    # -3.01 dB exactly at cutoff
    h = lad.transfer(2j * math.pi * fc)
    assert abs(h) ** 2 == pytest.approx(0.5, abs=1e-12)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7, 10])
@pytest.mark.parametrize("side", ["load", "source"])
def test_highpass_matches_butterworth_complement(n, side):
    fc, r0 = 1000.0, 50.0
    lad = st_highpass(n, r0, fc, side)
    err = lad.verify(_four_decades(fc))
    assert err <= 1e-9
    # passband asymptote: |H| -> 1 at 100·fc; the stopband is 40N dB down at
    # fc/100 (two decades × the 20N dB/decade HP roll-off)
    db_hi = lad.transfer_db(np.array([100.0 * fc]))[0]
    db_lo = lad.transfer_db(np.array([fc / 100.0]))[0]
    assert db_hi == pytest.approx(0.0, abs=1e-3 * n)
    assert db_lo == pytest.approx(-40.0 * n, abs=0.1)


@pytest.mark.parametrize("n", [2, 3, 5])
@pytest.mark.parametrize("side", ["load", "source"])
def test_lowpass_rolloff_slope(n, side):
    """-20N dB per decade measured between 10·fc and 100·fc (the asymptotic
    region; at fc the -3 dB point bends the slope)."""
    fc = 1000.0
    lad = st_lowpass(n, 50.0, fc, side)
    db = lad.transfer_db(np.array([10.0 * fc, 100.0 * fc]))
    slope = db[1] - db[0]
    assert slope == pytest.approx(-20.0 * n, abs=0.05)


def test_verify_rejects_tampered_elements():
    """A wrong element value must fail the re-analysis loudly."""
    lad = st_lowpass(3, 50.0, 1000.0, "load")
    els = list(lad.elements)
    els[0] = LCElement("L_series", els[0].value * 1.01)  # +1% on L1
    tampered = STLadder(els, lad.side, lad.r0, lad.cutoff_hz, lad.order,
                        lad.response)
    with pytest.raises(STSynthesisError):
        tampered.verify(_four_decades(1000.0), tol_db=1e-9)


def test_verify_frequencies_must_be_positive():
    lad = st_lowpass(3, 50.0, 1000.0, "load")
    with pytest.raises(ValueError):
        lad.verify(np.array([0.0, 1000.0]))
    with pytest.raises(ValueError):
        lad.verify(np.array([-5.0]))


# ---------------------------------------------------------------------------
# structure, denormalization, and the ladder bridge
# ---------------------------------------------------------------------------

def test_structure_rules():
    # load side starts with a series element; source side ends with a shunt.
    for n in (1, 2, 3, 4, 5, 6):
        lp_l = st_lowpass(n, 50.0, 1000.0, "load")
        assert "series" in lp_l.elements[0].kind
        hp_l = st_highpass(n, 50.0, 1000.0, "load")
        assert "series" in hp_l.elements[0].kind
        lp_s = st_lowpass(n, 50.0, 1000.0, "source")
        assert "shunt" in lp_s.elements[-1].kind
        hp_s = st_highpass(n, 50.0, 1000.0, "source")
        assert "shunt" in hp_s.elements[-1].kind
        # alternation + response/kind mapping
        for el in lp_l.elements:
            assert el.kind in ("L_series", "C_shunt")
        for el in hp_s.elements:
            assert el.kind in ("C_series", "L_shunt")
        kinds = [e.kind for e in lp_l.elements]
        for a, b in zip(kinds, kinds[1:]):
            assert ("series" in a) != ("series" in b)


def test_denormalization():
    r0, fc = 50.0, 1000.0
    wc = 2.0 * math.pi * fc
    g = st_lowpass_g(3, "load")  # [3/2, 4/3, 1/2]
    lad = st_lowpass(3, r0, fc, "load")
    assert lad.elements[0].value == pytest.approx(1.5 * r0 / wc, rel=1e-12)
    assert lad.elements[1].value == pytest.approx((4.0 / 3.0) / (r0 * wc),
                                                  rel=1e-12)
    assert lad.elements[2].value == pytest.approx(0.5 * r0 / wc, rel=1e-12)
    # highpass dual map
    hp = st_highpass(3, r0, fc, "source")  # g = [1/2, 4/3, 3/2], C-L-C? no:
    # source side odd n -> shunt first: L_shunt, C_series, L_shunt
    assert hp.elements[0].kind == "L_shunt"
    assert hp.elements[0].value == pytest.approx(r0 / (0.5 * wc), rel=1e-12)
    assert hp.elements[1].kind == "C_series"
    assert hp.elements[1].value == pytest.approx(1.0 / ((4.0 / 3.0) * r0 * wc),
                                                 rel=1e-12)
    assert hp.elements[2].value == pytest.approx(r0 / (1.5 * wc), rel=1e-12)


def test_hp_is_lp_dual_elementwise():
    """The dual map v -> 1/(v·wc²) (L↔C, position preserved): series
    L = g·r0/wc ↔ series C = 1/(g·r0·wc); shunt C = g/(r0·wc) ↔ shunt
    L = r0/(g·wc).  Both collapse to C/L = 1/(v·wc²)."""
    r0, fc = 75.0, 2500.0
    wc = 2.0 * math.pi * fc
    for n in (1, 2, 4, 5):
        for side in ("load", "source"):
            lp = st_lowpass(n, r0, fc, side)
            hp = st_highpass(n, r0, fc, side)
            for el_lp, el_hp in zip(lp.elements, hp.elements):
                if el_lp.kind == "L_series":
                    assert el_hp.kind == "C_series"
                elif el_lp.kind == "C_shunt":
                    assert el_hp.kind == "L_shunt"
                else:
                    pytest.fail(f"unexpected LP kind {el_lp.kind}")
                assert el_hp.value == pytest.approx(
                    1.0 / (el_lp.value * wc * wc), rel=1e-12)


def test_terminations_and_transfer_consistency():
    r0, fc = 50.0, 1000.0
    lad = st_lowpass(3, r0, fc, "load")
    assert lad.r_source == 0.0
    assert lad.r_load == r0
    src = st_lowpass(3, r0, fc, "source")
    assert src.r_source == r0
    assert math.isinf(src.r_load)
    # transfer == the defining ABCD forms, pointwise
    for w in (2j * math.pi * fc * 0.1, 2j * math.pi * fc, 2j * math.pi * fc * 7):
        total = ladder_abcd(lad.to_ladder(), w)
        a, b = total[0, 0], total[0, 1]
        assert lad.transfer(w) == pytest.approx(1.0 / (a + b / r0), rel=1e-13)
        total_s = ladder_abcd(src.to_ladder(), w)
        a_s, c_s = total_s[0, 0], total_s[1, 0]
        assert src.transfer(w) == pytest.approx(1.0 / (a_s + r0 * c_s),
                                                rel=1e-13)


def test_describe_mentions_undefined_s_parameters():
    text = st_lowpass(3, 50.0, 1000.0, "load").describe()
    assert "singly-terminated" in text
    assert "R_S = 0" in text
    assert "undefined" in text
    text_s = st_highpass(2, 600.0, 5000.0, "source").describe()
    assert "R_L = inf" in text_s
    assert "singly terminated at the source" in text_s


# ---------------------------------------------------------------------------
# structural refusals (honest, never silently wrong)
# ---------------------------------------------------------------------------

def test_refuse_bad_order_and_side():
    for bad in (0, -1, 2.5):
        with pytest.raises(ValueError):
            st_lowpass(bad, 50.0, 1000.0, "load")
        with pytest.raises(ValueError):
            st_highpass(bad, 50.0, 1000.0, "source")
    for bad in ("drain", "", "Load", None):
        with pytest.raises(ValueError):
            st_lowpass(3, 50.0, 1000.0, bad)
        with pytest.raises(ValueError):
            st_lowpass_g(3, bad)


def test_refuse_bad_scales():
    for r0, fc in ((0.0, 1000.0), (-50.0, 1000.0), (float("nan"), 1000.0),
                   (float("inf"), 1000.0), (50.0, 0.0), (50.0, -1.0),
                   (50.0, float("inf"))):
        with pytest.raises(ValueError):
            st_lowpass(3, r0, fc, "load")


def test_refuse_bad_structure_in_constructor():
    els = list(st_lowpass(3, 50.0, 1000.0, "load").elements)
    # load side must start series: shunt first (still alternating, so the
    # start rule is what trips)
    bad_first = [LCElement("C_shunt", 1e-9), LCElement("L_series", 1e-3),
                 LCElement("C_shunt", 2e-9)]
    with pytest.raises(ValueError, match="series element"):
        STLadder(bad_first, "load", 50.0, 1000.0, 3, "lowpass")
    # source side must end shunt: L-C-L alternates fine but ends series
    bad_last = [LCElement("L_series", 1e-3), LCElement("C_shunt", 1e-9),
                LCElement("L_series", 2e-3)]
    with pytest.raises(ValueError, match="shunt element"):
        STLadder(bad_last, "source", 50.0, 1000.0, 3, "lowpass")
    # alternation
    nonalt = [LCElement("L_series", 1e-3), LCElement("L_series", 2e-3),
              LCElement("C_shunt", 1e-9)]
    with pytest.raises(ValueError, match="alternate"):
        STLadder(nonalt, "load", 50.0, 1000.0, 3, "lowpass")
    # response/kind mapping: LP with a series C is wrong
    mismatch = [LCElement("C_series", 1e-9), LCElement("C_shunt", 1e-9),
                LCElement("L_series", 1e-3)]
    with pytest.raises(ValueError, match="mismatch"):
        STLadder(mismatch, "load", 50.0, 1000.0, 3, "lowpass")
    # non-positive element value
    neg = [LCElement("L_series", -1e-3)]
    with pytest.raises(ValueError, match="positive"):
        STLadder(neg, "load", 50.0, 1000.0, 1, "lowpass")
    # order != element count
    with pytest.raises(ValueError, match="element count"):
        STLadder(els, "load", 50.0, 1000.0, 4, "lowpass")
    # band response refused at the class level
    with pytest.raises(ValueError, match="roadmap"):
        STLadder(els, "load", 50.0, 1000.0, 3, "bandpass")


# ---------------------------------------------------------------------------
# high order: the order-aware verification tolerance
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [20, 24, 30])
@pytest.mark.parametrize("side", ["load", "source"])
def test_high_order_synthesizes_and_verifies(n, side):
    """Beyond N=20 the B_N coefficient scale limits re-analysis fidelity;
    the order-aware default tolerance tracks it, and the *measured* error
    stays <= 1e-6 dB through N=30 (physically exact)."""
    fc, r0 = 1000.0, 50.0
    lp = st_lowpass(n, r0, fc, side)      # auto-verifies on construction
    hp = st_highpass(n, r0, fc, side)
    f = _four_decades(fc)
    assert lp.verify(f) <= 1e-6
    assert hp.verify(f) <= 1e-6
    # explicit strict tolerance still honored where it holds (N <= 20)
    if n <= 20:
        assert lp.verify(f, tol_db=1e-9) <= 1e-9


# ---------------------------------------------------------------------------
# polynomial internals (the CF engine's arithmetic)
# ---------------------------------------------------------------------------

def test_polydiv_basics():
    # 2s / 1 = 2s, no remainder
    q, r = _polydiv(np.array([0.0, 2.0]), np.array([1.0]))
    assert q == pytest.approx([0.0, 2.0]) and np.allclose(r, 0.0)
    # (2s + s^3) / (1 + 2s^2) = s/2  remainder 3s/2
    q, r = _polydiv(np.array([0.0, 2.0, 0.0, 1.0]),
                    np.array([1.0, 0.0, 2.0]))
    assert q == pytest.approx([0.0, 0.5])
    assert r == pytest.approx([0.0, 1.5])


def test_trim_drops_relative_noise():
    p = np.array([1.0, 0.5, 1e-14, 2e-14])
    assert _trim(p) == pytest.approx([1.0, 0.5])
    assert np.allclose(_trim(np.array([0.0, 0.0])), [0.0])


def test_butterworth_poly_known_values():
    assert _butterworth_poly(1) == pytest.approx([1.0, 1.0])
    assert _butterworth_poly(2) == pytest.approx([1.0, RSQRT2, 1.0])
    assert _butterworth_poly(3) == pytest.approx([1.0, 2.0, 2.0, 1.0])
    b4 = _butterworth_poly(4)
    assert b4 == pytest.approx([1.0, 2.6131259, 3.4142136, 2.6131259, 1.0],
                               abs=1e-6)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def test_cli_lowpass_load(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--lc", "--st", "load",
               "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out
    assert "R_S = 0" in out
    assert "L1 = 11.9366 mH" in out          # 1.5·50/(2π·1000)
    assert "verified:" in out
    assert "-3.010 dB" in out


def test_cli_highpass_source(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "highpass",
               "--order", "5", "--cutoff", "10000", "--lc", "--st", "source",
               "--r0", "600"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_L = inf" in out
    assert "singly terminated at the source" in out
    assert "L1 = 30.9022 mH" in out          # 600/(sin(pi/10)·2π·1e4)
    assert "verified:" in out


def test_cli_st_requires_lc(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--st", "load"])
    assert rc == 2
    assert "--st selects" in capsys.readouterr().err


def test_cli_st_refuses_band(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--lc", "--st", "load"])
    assert rc == 2
    assert "resonant-arm" in capsys.readouterr().err


def test_cli_st_refuses_non_butterworth(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--rp", "0.5",
               "--lc", "--st", "load"])
    assert rc == 2
    assert "Butterworth-only" in capsys.readouterr().err


@pytest.mark.parametrize("flag", ["--lc-q", "--lc-eseries", "--lc-mc",
                                  "--lc-s2p", "--lc-spice"])
def test_cli_st_refuses_undefined_analysis_tools(flag, capsys, tmp_path):
    """G_T / S-parameter tools are meaningless for singly-terminated ladders;
    the CLI refuses instead of printing nonsense (exit 2, never silent)."""
    from filterlab.cli import main
    argv = ["design", "--approx", "butterworth", "--type", "lowpass",
            "--order", "3", "--cutoff", "1000", "--lc", "--st", "load"]
    if flag in ("--lc-eseries",):
        argv += [flag, "E24"]
    elif flag in ("--lc-mc",):
        argv += [flag, "200"]
    elif flag in ("--lc-s2p", "--lc-spice"):
        argv += [flag, str(tmp_path / ("out" + (".s2p" if flag == "--lc-s2p"
                                                else ".cir")))]
    else:
        argv += [flag, "50"]
    rc = main(argv)
    assert rc == 2
    assert "not defined" in capsys.readouterr().err


def test_cli_sides_differ(capsys):
    from filterlab.cli import main
    rc1 = main(["design", "--approx", "butterworth", "--type", "lowpass",
                "--order", "3", "--cutoff", "1000", "--lc", "--st", "load"])
    out1 = capsys.readouterr().out
    rc2 = main(["design", "--approx", "butterworth", "--type", "lowpass",
                "--order", "3", "--cutoff", "1000", "--lc", "--st", "source"])
    out2 = capsys.readouterr().out
    assert rc1 == 0 and rc2 == 0
    assert "L1 = 11.9366 mH" in out1     # load: L1 = 1.5·50/wc
    # source side (odd n) is C-L-C: C1 = 0.5/(50·wc), L2 = (4/3)·50/wc
    assert "C1 = 1.59155 µF" in out2
    assert "L2 = 10.6103 mH" in out2


def test_cli_auto_order_with_st(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "auto", "--cutoff", "1000", "--fstop", "3000",
               "--rs", "40", "--lc", "--st", "load"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out
    assert "verified:" in out