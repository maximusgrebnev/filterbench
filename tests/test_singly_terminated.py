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

Band ladders (BP/BS) are the band transform of the ST lowpass prototype —
the manual's diplexer construction ("reactive elements are calculated
assuming a zero ohm source resistance").  Their anchors: hand-derived
N ≤ 2 element values (both sides, both responses); every resonator
ringing at exactly f0 = sqrt(f1·f2) (L·C·w0² = 1); the grid-free algebraic
identity H_band(s) = 1/B_N(Omega(s)) at random complex s; band edges at
|H|² = 1/2; the bandstop center null; the BP geometric symmetry
|H(w0²/w)| = |H(w)|; and the band-level mirror H_source == H_load.

The current-driven mode (side="current": R_S = ∞ ideal current source,
R_L = r0 — the manual's "open current source") is the J-dual of the load
side: dualizing every element kind in place conjugates the chain ABCD by
J = [[0,1],[1,0]], so Z_t = V_out/I_src = r0·H of the load-side ladder and
the g-table is shared.  Anchors: the grid-free identity
Z_t(s) = r0/B_N(s/wc) (LP) / r0·(s/wc)^N/B_N(s/wc) (HP); the cross-identity
against the *shipped load-side engine*; hand-derived N ≤ 3 values;
Z_t(0)/Z_t(∞)/|Z_t(wc)| anchors; the shunt-first structural gate (input
series elements are unobservable in Z_t); and the order-aware dB fidelity
carried over digit-for-digit.

Chebyshev-I (odd order only — the DC theorem): every lossless LC ladder has
ABCD(0) = I, so |H(0)| = 1 (load/source) or |Z_t(0)| = r0 (current), while
the exact Chebyshev-I spec has |H(0)| = 1/sqrt(1+eps²) < 1 for EVEN order —
unreachable in all three ST modes; odd order has T_N(0) = 0 and is
realizable.  The even-N refusal is pinned numerically too: the Cauer
fraction still extracts positive g-values for even N, and they realize the
spec shifted up by exactly rp dB with H(0) = 1 (a different filter —
refused, never silently shipped).  Odd-N anchors: hand-derived N=1 (g = eps)
and N=3 values; the spectral factor cross-built independently via np.roots
spectral factorization (the engine uses the explicit ellipse pole formula);
the exact spec 1/(1+eps²·T_N²) on a four-decade grid for all sides × both
responses (≤ 1.1e-12 dB for N ≤ 9); the grid-free identity H = 1/P(s); the
cross-identities Z_t = r0·H(load), H(source) = H(load), and the mirror
g_source = reverse(g_load); the measured conditioning ceiling (odd N ≤ 33
under the factor-tree spectral factor, 2.2e-4 dB worst — N=35 refused with
the measured numbers).

Chebyshev-I bands inherit all of it: the band transform acts element-wise
on *normalized* immittances, so the g-tables, side rules, J-dual current
side, and the DC theorem carry over (the even-N +rp shift survives the
transform — pinned: bandpass edges at 0 dB instead of −rp, bandstop
|H(0)| = 1 instead of 1/sqrt(1+eps²)).  Band anchors: N=1 hand pins from
g = eps; N=3 denormalized element values recomputed from the independent
spectral factor; the band spec 1/(1+eps²·T_N(Omega)²) built from the
definition (T_N by recurrence, Omega inline in Hz and in s) for all sides ×
both responses; band-edge anchors |metric| = −rp / 20·log10(r0) − rp
exactly (|Omega| = 1 at the edges, T_N(±1)² = 1); grid-free
H = 1/P(Omega(s)); the N ≤ 33 ceiling on bands (2.2e-4 dB-ohm worst).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterbench.lc import LCLadder, LCElement, ladder_abcd, ladder_transfer
from filterbench.lc_band import _chebyshev_spec_db
from filterbench.singly_terminated import (
    STBandLadder,
    STSynthesisError,
    STLadder,
    _allpole_spec_db,
    _butterworth_poly,
    _cauer_g_values,
    _chebyshev1_eps,
    _chebyshev1_poly,
    _chebyshev1_tol_db,
    _polydiv,
    _st_char_poly,
    _st_family_poles,
    _trim,
    st_bandpass,
    st_bandstop,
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
    # non-positive element value (rejected at LCElement construction)
    with pytest.raises(ValueError, match="positive"):
        neg = [LCElement("L_series", -1e-3)]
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
    from filterbench.cli import main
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
    from filterbench.cli import main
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
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--st", "load"])
    assert rc == 2
    assert "--st selects" in capsys.readouterr().err


@pytest.mark.parametrize("approx,extra", [
    ("chebyshev2", ["--rp", "0.5"]),
    ("elliptic", ["--rp", "0.5", "--rs", "40"])])
def test_cli_st_refuses_unsupported_families(approx, extra, capsys):
    """The ST families are butterworth/chebyshev1/bessel/gaussian/legendre;
    chebyshev2 and elliptic are refused by name (roadmap — their Cauer
    targets are unverified ground)."""
    from filterbench.cli import main
    rc = main(["design", "--approx", approx, "--type", "lowpass",
               "--order", "3", "--cutoff", "1000"] + extra +
              ["--lc", "--st", "load"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "roadmap" in err and approx in err


@pytest.mark.parametrize("flag", ["--lc-q", "--lc-eseries", "--lc-mc",
                                  "--lc-s2p", "--lc-spice"])
def test_cli_st_refuses_undefined_analysis_tools(flag, capsys, tmp_path):
    """G_T / S-parameter tools are meaningless for singly-terminated ladders;
    the CLI refuses instead of printing nonsense (exit 2, never silent)."""
    from filterbench.cli import main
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
    from filterbench.cli import main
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
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "auto", "--cutoff", "1000", "--fstop", "3000",
               "--rs", "40", "--lc", "--st", "load"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out
    assert "verified:" in out


# ---------------------------------------------------------------------------
# band ladders — the band transform of the ST lowpass prototype
# (the manual's diplexer construction: "reactive elements are calculated
# assuming a zero ohm source resistance")
# ---------------------------------------------------------------------------

def _band_build(n, r0, f1, f2, side, response):
    """ST band ladder via the public API (auto-verifies on construction)."""
    if response == "bandpass":
        return st_bandpass(n, r0, f1, f2, side)
    return st_bandstop(n, r0, f1, f2, side)


def _band_omega_s(s, f1, f2, response):
    """s-domain band mapping (at s = jw this is band_map_omega)."""
    w0sq = (2.0 * math.pi * f1) * (2.0 * math.pi * f2)
    bw = 2.0 * math.pi * (f2 - f1)
    if response == "bandpass":
        return (s * s + w0sq) / (bw * s)
    return bw * s / (s * s + w0sq)


def test_band_hand_derived_values():
    """Hand-derived element values for N=1, N=2 (both sides, both
    responses) — independent of the band_transform machinery.

    N=1 load BP: series arm g=1 -> series L' = r0/B, C' = B/(r0·w0²).
    N=1 load BS: series arm g=1 -> tank Lp = r0·B/w0², Cp = 1/(r0·B).
    N=1 source BP: shunt arm g=1 (C = 1/r0 at wc=1) -> parallel
    L' = B·r0/w0², C' = 1/(r0·B).  N=1 source BS: shunt arm -> branch
    Ls = r0/B, Cs = B/(r0·w0²).
    N=2 load: LP g = [√2 (series), 1/√2 (shunt)] -> the four values below.
    """
    r0, f1, f2 = 50.0, 900.0, 1100.0
    w0sq = (2 * math.pi * f1) * (2 * math.pi * f2)
    bw = 2 * math.pi * (f2 - f1)

    bp = st_bandpass(1, r0, f1, f2, "load")
    assert [e.kind for e in bp.elements] == ["L_series", "C_series"]
    assert [e.value for e in bp.elements] == pytest.approx(
        [r0 / bw, bw / (r0 * w0sq)], rel=1e-12)
    bs = st_bandstop(1, r0, f1, f2, "load")
    assert len(bs.elements) == 1
    tank = bs.elements[0]
    assert tank.kind == "LpCp_series"
    assert tank.value == pytest.approx(r0 * bw / w0sq, rel=1e-12)
    assert tank.value2 == pytest.approx(1.0 / (r0 * bw), rel=1e-12)

    bps = st_bandpass(1, r0, f1, f2, "source")
    assert bps.elements[0].kind == "L_shunt"
    assert bps.elements[1].kind == "C_shunt"
    assert bps.elements[0].value == pytest.approx(bw * r0 / w0sq, rel=1e-12)
    assert bps.elements[1].value == pytest.approx(1.0 / (r0 * bw), rel=1e-12)
    bss = st_bandstop(1, r0, f1, f2, "source")
    assert bss.elements[0].kind == "LsCs_shunt"
    assert bss.elements[0].value == pytest.approx(r0 / bw, rel=1e-12)
    assert bss.elements[0].value2 == pytest.approx(bw / (r0 * w0sq),
                                                   rel=1e-12)

    # N=2 load: arms [series √2, shunt 1/√2]
    bp2 = st_bandpass(2, r0, f1, f2, "load")
    assert [e.kind for e in bp2.elements] == ["L_series", "C_series",
                                              "L_shunt", "C_shunt"]
    assert [e.value for e in bp2.elements] == pytest.approx(
        [RSQRT2 * r0 / bw, bw / (RSQRT2 * r0 * w0sq),
         bw * r0 * RSQRT2 / w0sq, 1.0 / (RSQRT2 * r0 * bw)], rel=1e-12)
    bs2 = st_bandstop(2, r0, f1, f2, "load")
    assert [e.kind for e in bs2.elements] == ["LpCp_series", "LsCs_shunt"]
    assert [e.value for e in bs2.elements] == pytest.approx(
        [RSQRT2 * r0 * bw / w0sq, r0 * RSQRT2 / bw], rel=1e-12)
    assert [e.value2 for e in bs2.elements] == pytest.approx(
        [1.0 / (RSQRT2 * r0 * bw), bw / (RSQRT2 * r0 * w0sq)], rel=1e-12)


def test_band_resonators_at_f0():
    """Every resonator rings at exactly f0 = sqrt(f1·f2): the band
    transform guarantees L·C = 1/w0² for every arm."""
    for n in (1, 2, 3, 5, 8):
        for side in ("load", "source"):
            for response in ("bandpass", "bandstop"):
                lad = _band_build(n, 50.0, 900.0, 1100.0, side, response)
                w0sq = (2 * math.pi * 900.0) * (2 * math.pi * 1100.0)
                if response == "bandpass":
                    prods = [lad.elements[i].value * lad.elements[i + 1].value
                             for i in range(0, len(lad.elements), 2)]
                else:
                    prods = [e.value * e.value2 for e in lad.elements]
                for p in prods:
                    assert p * w0sq == pytest.approx(1.0, abs=1e-12)


def test_band_algebraic_identity():
    """Grid-free: H_band(s) == 1/B_N(Omega(s)) at random complex s —
    the whole synthesis claim in one line (both sides, both responses)."""
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 5, 8):
        bn = _butterworth_poly(n)
        for side in ("load", "source"):
            for response in ("bandpass", "bandstop"):
                lad = _band_build(n, 50.0, 900.0, 1100.0, side, response)
                for _ in range(25):
                    s = complex(rng.uniform(-5.0, 5.0) * 2 * math.pi * 1000.0,
                                rng.uniform(0.3, 30.0) * 2 * math.pi * 1000.0)
                    om = _band_omega_s(s, 900.0, 1100.0, response)
                    want = 1.0 / np.polyval(bn, om)
                    got = complex(lad.transfer(s).item())
                    assert abs(got - want) / max(abs(want), 1e-300) < 1e-10


@pytest.mark.parametrize("n", [1, 3, 5])
@pytest.mark.parametrize("side", ["load", "source"])
@pytest.mark.parametrize("response", ["bandpass", "bandstop"])
def test_band_edges_minus_3db(n, side, response):
    """Omega = ∓1 at the band edges for both responses -> |H|² = 1/2."""
    lad = _band_build(n, 50.0, 900.0, 1100.0, side, response)
    h = lad.transfer(np.array([2j * math.pi * 900.0, 2j * math.pi * 1100.0]))
    assert np.abs(np.abs(h) ** 2 - 0.5).max() < 1e-12


@pytest.mark.parametrize("side", ["load", "source"])
def test_bandstop_center_null(side):
    """The rejection pole at f0: |H| → 0 (sampled off the exact singularity,
    where the network's float evaluation is nan by construction)."""
    lad = st_bandstop(3, 50.0, 900.0, 1100.0, side)
    for eps in (1e-6, -1e-6):
        h = lad.transfer(np.array([2j * math.pi * lad.f0 * (1.0 + eps)]))
        assert abs(h[0]) < 1e-4


@pytest.mark.parametrize("side", ["load", "source"])
def test_bandpass_geometric_symmetry(side):
    """|H| is invariant under w → w0²/w (the mapping sends Omega → Omega
    there — the band response is geometrically symmetric about f0)."""
    lad = st_bandpass(3, 50.0, 900.0, 1100.0, side)
    w0sq = (2 * math.pi * 900.0) * (2 * math.pi * 1100.0)
    w = 2j * math.pi * np.array([700.0, 1300.0, 2500.0])
    h1 = np.abs(lad.transfer(w))
    h2 = np.abs(lad.transfer(w0sq / w))
    assert np.abs(h1 - h2).max() < 1e-12 * max(h1.max(), 1e-30)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("side", ["load", "source"])
@pytest.mark.parametrize("ratio", [1.25, 2.0, 10.0])
def test_band_verify_sweep(n, side, ratio):
    """|H| re-analysis vs the composed band spec, narrow to wide bands."""
    fa, fb = 1000.0, 1000.0 * ratio
    for response in ("bandpass", "bandstop"):
        lad = _band_build(n, 50.0, fa, fb, side, response)
        f = np.geomspace(fa / 100.0, fb * 100.0, 4001)
        assert lad.verify(f) <= 1e-9


@pytest.mark.parametrize("n", [20, 24, 30])
@pytest.mark.parametrize("side", ["load", "source"])
def test_band_high_order(n, side):
    """The order-aware tolerance law carries over: band fidelity is limited
    by B_N's coefficients, exactly as the LP/HP engine (measured identical
    to the last digit).  Measured: 5.5e-11 @ N=20, 2.6e-10 @ N=24,
    3.1e-8 @ N=30 — physically exact at every order."""
    fa, fb = 1000.0, 2000.0
    lim = {20: 1e-9, 24: 1e-8, 30: 1e-6}[n]
    for response in ("bandpass", "bandstop"):
        lad = _band_build(n, 50.0, fa, fb, side, response)
        f = np.geomspace(fa / 100.0, fb * 100.0, 4001)
        assert lad.verify(f) <= lim


def test_band_mirror_theorem():
    """Band-level mirror: both sides realize the *identical* H(s)
    (1/B_N(Omega) — verified pointwise), and the arm-kind sequences are
    duals of one another reversed (series arm <-> shunt arm)."""
    rng = np.random.default_rng(11)
    for n in (1, 2, 3, 4, 5, 8):
        for response in ("bandpass", "bandstop"):
            bl = _band_build(n, 50.0, 900.0, 1100.0, "load", response)
            bs = _band_build(n, 50.0, 900.0, 1100.0, "source", response)
            for _ in range(20):
                s = complex(rng.uniform(-5.0, 5.0) * 2 * math.pi * 1000.0,
                            rng.uniform(0.5, 20.0) * 2 * math.pi * 1000.0)
                hl = complex(bl.transfer(s).item())
                hs = complex(bs.transfer(s).item())
                assert abs(hl - hs) / max(abs(hl), 1e-300) < 1e-12
            if response == "bandpass":
                kl = [bl.elements[i].kind for i in range(0, len(bl.elements), 2)]
                ks = [bs.elements[i].kind for i in range(0, len(bs.elements), 2)]
                dual = {"L_series": "L_shunt", "L_shunt": "L_series"}
            else:
                kl = [e.kind for e in bl.elements]
                ks = [e.kind for e in bs.elements]
                dual = {"LpCp_series": "LsCs_shunt",
                        "LsCs_shunt": "LpCp_series"}
            assert ks == [dual[k] for k in kl[::-1]]
            # terminations follow the side
            assert (bl.r_source, bl.r_load) == (0.0, 50.0)
            assert bs.r_source == 50.0 and math.isinf(bs.r_load)


def test_band_denormalization():
    """Element values == the hand formulas applied to the ST LP g-values
    (N=3, both responses, load side): no separate band g-table exists."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    w0sq = (2 * math.pi * f1) * (2 * math.pi * f2)
    bw = 2 * math.pi * (f2 - f1)
    g = st_lowpass_g(3, "load")  # [3/2, 4/3, 1/2], arms [S, sh, S]
    bp = st_bandpass(3, r0, f1, f2, "load")
    assert bp.elements[0].value == pytest.approx(g[0] * r0 / bw, rel=1e-12)
    assert bp.elements[1].value == pytest.approx(bw / (g[0] * r0 * w0sq),
                                                 rel=1e-12)
    assert bp.elements[2].value == pytest.approx(bw * r0 / (g[1] * w0sq),
                                                 rel=1e-12)
    assert bp.elements[3].value == pytest.approx(g[1] / (r0 * bw), rel=1e-12)
    assert bp.elements[4].value == pytest.approx(g[2] * r0 / bw, rel=1e-12)
    assert bp.elements[5].value == pytest.approx(bw / (g[2] * r0 * w0sq),
                                                 rel=1e-12)
    bs = st_bandstop(3, r0, f1, f2, "load")
    assert bs.elements[0].value == pytest.approx(g[0] * r0 * bw / w0sq,
                                                 rel=1e-12)
    assert bs.elements[0].value2 == pytest.approx(1.0 / (g[0] * r0 * bw),
                                                  rel=1e-12)
    assert bs.elements[1].value == pytest.approx(r0 / (g[1] * bw), rel=1e-12)
    assert bs.elements[1].value2 == pytest.approx(g[1] * bw / (r0 * w0sq),
                                                  rel=1e-12)
    assert bs.elements[2].value == pytest.approx(g[2] * r0 * bw / w0sq,
                                                 rel=1e-12)


def test_band_to_ladder_bridge():
    lad = st_bandstop(2, 600.0, 4000.0, 6000.0, "source")
    ll = lad.to_ladder()
    assert ll.r_source == 600.0 and math.isinf(ll.r_load)
    assert ll.order == 2 * lad.order == 4          # realized = 2·prototype
    assert ll.response == "bandstop"
    assert ll.band == (4000.0, 6000.0)
    assert ll.cutoff_hz == pytest.approx(math.sqrt(4000.0 * 6000.0),
                                         rel=1e-12)
    assert lad.realized_order == 4
    assert lad.f0 == pytest.approx(math.sqrt(4000.0 * 6000.0), rel=1e-12)


def test_band_describe():
    text = st_bandpass(3, 50.0, 900.0, 1100.0, "load").describe()
    assert "bandpass" in text and "singly-terminated" in text
    assert "prototype N=3" in text and "realized order 6" in text
    assert "f1=900 Hz" in text and "f2=1100 Hz" in text
    assert "R_S = 0" in text and "undefined" in text
    text_s = st_bandstop(2, 600.0, 4000.0, 6000.0, "source").describe()
    assert "R_L = inf" in text_s
    assert "singly terminated at the source" in text_s
    assert "series resonator" in text_s and "shunt resonator" in text_s


# ---------------------------------------------------------------------------
# band structural refusals
# ---------------------------------------------------------------------------

def test_band_refuse_bad_inputs():
    for bad in (0, -2):
        with pytest.raises(ValueError):
            st_bandpass(bad, 50.0, 900.0, 1100.0, "load")
    with pytest.raises(ValueError):
        st_bandpass(3, 50.0, 1100.0, 900.0, "load")     # f1 >= f2
    with pytest.raises(ValueError):
        st_bandstop(3, 50.0, -1.0, 1100.0, "load")      # negative edge
    with pytest.raises(ValueError):
        st_bandpass(3, 0.0, 900.0, 1100.0, "load")      # r0 = 0
    with pytest.raises(ValueError):
        st_bandpass(3, 50.0, 900.0, 1100.0, "drain")    # bad side


def test_band_refuse_bad_structure():
    base = st_bandpass(3, 50.0, 900.0, 1100.0, "load")
    els = list(base.elements)
    band = (900.0, 1100.0)
    # load side must start with a series arm (shunt first is wrong)
    bad_first = [LCElement("C_shunt", 1e-9)] + els[1:]
    with pytest.raises(ValueError, match="structure mismatch"):
        STBandLadder(bad_first, "load", 50.0, band, 3, "bandpass")
    # element count must be 2N for BP
    with pytest.raises(ValueError, match="2·N = 6"):
        STBandLadder(els[:-1], "load", 50.0, band, 3, "bandpass")
    # a resonator that does not ring at f0 is not the synthesis
    off = [LCElement("L_series", els[0].value * 1.01), els[1]] + els[2:]
    with pytest.raises(ValueError, match="ring at f0"):
        STBandLadder(off, "load", 50.0, band, 3, "bandpass")
    # response must be a band response
    with pytest.raises(ValueError, match="band transform"):
        STBandLadder(els, "load", 50.0, band, 3, "lowpass")
    # negative element value (rejected at LCElement construction)
    with pytest.raises(ValueError, match="positive"):
        neg = [LCElement("L_series", -1e-3), LCElement("C_series", 1e-9)]
        STBandLadder(neg, "load", 50.0, band, 1, "bandpass")
    # BS: kind sequence must match the (side, N) arm pattern
    bs = st_bandstop(3, 50.0, 900.0, 1100.0, "source")
    bs_els = list(bs.elements)  # [LsCs_shunt, LpCp_series, LsCs_shunt]
    swapped = [bs_els[0], bs_els[0], bs_els[2]]
    with pytest.raises(ValueError, match="structure mismatch"):
        STBandLadder(swapped, "source", 50.0, band, 3, "bandstop")


def test_band_verify_rejects_tampered_elements():
    """Verify-level tamper: scale one arm's L by 1.01 and its C by 1/1.01 —
    the resonator still rings at f0 (the structural gate passes) but the
    arm's impedance level is wrong, so the re-analysis must fail loudly.
    (A plain +1% on L alone is caught earlier, at construction — see
    test_band_refuse_bad_structure.)"""
    lad = st_bandpass(3, 50.0, 900.0, 1100.0, "load")
    els = list(lad.elements)
    els[0] = LCElement("L_series", els[0].value * 1.01)
    els[1] = LCElement("C_series", els[1].value / 1.01)
    tampered = STBandLadder(els, lad.side, lad.r0, lad.band, lad.order,
                            lad.response)
    f = np.geomspace(9.0, 110000.0, 4001)
    with pytest.raises(STSynthesisError):
        tampered.verify(f)


def test_band_verify_frequencies_must_be_positive():
    lad = st_bandpass(3, 50.0, 900.0, 1100.0, "load")
    with pytest.raises(ValueError):
        lad.verify(np.array([0.0, 1000.0]))
    with pytest.raises(ValueError):
        lad.verify(np.array([-5.0]))


# ---------------------------------------------------------------------------
# band CLI
# ---------------------------------------------------------------------------

def test_cli_bandpass_load(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--lc", "--st", "load", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out and "bandpass" in out
    assert "prototype N=3" in out and "realized order 6" in out
    assert "R_S = 0" in out
    # hand-checked element values (g = [3/2, 4/3, 1/2], B = 2π·200)
    assert "L = 59.6831 mH" in out
    assert "C = 428.7 nF" in out
    assert "L = 1.20572 mH" in out
    assert "C = 21.2207 µF" in out
    assert "L = 19.8944 mH" in out
    assert "C = 1.2861 µF" in out
    assert "verified:" in out
    assert "-3.010 / -3.010 dB" in out


def test_cli_bandstop_source(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandstop",
               "--order", "2", "--cutoff", "4000", "--cutoff2", "6000",
               "--lc", "--st", "source", "--r0", "600"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_L = inf" in out
    assert "singly terminated at the source" in out
    # hand-checked: tank 5.62698 mH || 187.566 nF, branch 33.7619 mH + 31.261 nF
    assert "5.62698 mH || 187.566 nF" in out
    assert "33.7619 mH + 31.261 nF" in out
    assert "verified:" in out
    assert "-3.010 / -3.010 dB" in out


@pytest.mark.parametrize("approx,extra", [
    ("chebyshev2", ["--rp", "0.5"]),
    ("elliptic", ["--rp", "0.5", "--rs", "40"])])
def test_cli_band_st_refuses_unsupported_families(approx, extra, capsys):
    # Bessel/Gaussian/Legendre bands are WIRED (per-family ceilings); the
    # refusal below is for the truly-unsupported families
    from filterbench.cli import main
    rc = main(["design", "--approx", approx, "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100"]
              + extra + ["--lc", "--st", "load"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "roadmap" in err and approx in err


def test_cli_band_st_chebyshev_refuses_even(capsys):
    """Even prototype order + band + --st: the DC theorem refusal fires
    with the full theorem text (the shift survives the band transform)."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "bandpass",
               "--order", "4", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--lc", "--st", "load"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ODD order only" in err
    assert "DC theorem" in err


def test_cli_band_st_refuses_undefined_tools(capsys, tmp_path):
    """The G_T/S-parameter refusal extends to band ladders unchanged."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--lc", "--st", "load", "--lc-q", "50"])
    assert rc == 2
    assert "not defined" in capsys.readouterr().err
    rc = main(["design", "--approx", "butterworth", "--type", "bandstop",
               "--order", "2", "--cutoff", "4000", "--cutoff2", "6000",
               "--lc", "--st", "source",
               "--lc-spice", str(tmp_path / "out.cir")])
    assert rc == 2
    assert "not defined" in capsys.readouterr().err


def test_cli_band_auto_order_with_st(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "auto", "--cutoff", "900", "--cutoff2", "1100",
               "--fstop", "2000", "--rs", "40", "--lc", "--st", "load"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out
    assert "verified:" in out


# ---------------------------------------------------------------------------
# the current-driven mode — the manual's "open current source"
# (R_S = inf ideal current source, R_L = r0): the J-dual of the load side.
# Dualizing every kind in place conjugates the chain ABCD by J = [[0,1],[1,0]],
# so Z_t = V_out/I_src = r0·H(load-side ladder) and the g-table is shared.
# ---------------------------------------------------------------------------

def test_current_hand_derived_values():
    """Hand-derived element values for N = 1..3, both responses — the
    load-side g-values with dualized kinds (shunt-first), denormalized by
    the same LP/HP formulas."""
    r0, fc = 50.0, 1000.0
    wc = 2 * math.pi * fc
    S2 = math.sqrt(2.0)

    # N=1: g=[1] (load side starts series) -> current side [shunt]
    lp1 = st_lowpass(1, r0, fc, "current")
    assert lp1.elements[0].kind == "C_shunt"
    assert lp1.elements[0].value == pytest.approx(1.0 / (r0 * wc), rel=1e-12)
    hp1 = st_highpass(1, r0, fc, "current")
    assert hp1.elements[0].kind == "L_shunt"
    assert hp1.elements[0].value == pytest.approx(r0 / wc, rel=1e-12)

    # N=2: load g = [sqrt2 (S), 1/sqrt2 (h)] -> current [h C sqrt2, S L 1/sqrt2]
    lp2 = st_lowpass(2, r0, fc, "current")
    assert [e.kind for e in lp2.elements] == ["C_shunt", "L_series"]
    assert [e.value for e in lp2.elements] == pytest.approx(
        [S2 / (r0 * wc), r0 / (S2 * wc)], rel=1e-12)
    hp2 = st_highpass(2, r0, fc, "current")
    assert [e.kind for e in hp2.elements] == ["L_shunt", "C_series"]
    assert [e.value for e in hp2.elements] == pytest.approx(
        [r0 / (S2 * wc), S2 / (r0 * wc)], rel=1e-12)

    # N=3: load g = [3/2, 4/3, 1/2], kinds [S,h,S] -> current [h,S,h]
    lp3 = st_lowpass(3, r0, fc, "current")
    assert [e.kind for e in lp3.elements] == ["C_shunt", "L_series",
                                              "C_shunt"]
    assert [e.value for e in lp3.elements] == pytest.approx(
        [1.5 / (r0 * wc), (4 / 3) * r0 / wc, 0.5 / (r0 * wc)], rel=1e-12)
    hp3 = st_highpass(3, r0, fc, "current")
    assert [e.kind for e in hp3.elements] == ["L_shunt", "C_series",
                                              "L_shunt"]
    assert [e.value for e in hp3.elements] == pytest.approx(
        [(2 / 3) * r0 / wc, 3 / (4 * r0 * wc), 2 * r0 / wc], rel=1e-12)


def test_current_g_table_shared_with_load():
    """The J-dual reads off the same continued fraction: the g-table is
    identical to the load side, endpoint identities included (input end
    g = N·sin(pi/2N), termination end g = sin(pi/2N))."""
    for n in range(1, 11):
        assert st_lowpass_g(n, "current") == pytest.approx(
            st_lowpass_g(n, "load"), rel=1e-14)
        assert st_highpass_g(n, "current") == pytest.approx(
            st_highpass_g(n, "load"), rel=1e-14)
        g = st_lowpass_g(n, "current")
        tol = 1e-10 * max(1.0, float(np.max(np.abs(_butterworth_poly(n)))) / 1e4)
        assert abs(g[0] - n * math.sin(math.pi / (2 * n))) < max(tol, 1e-10)
        assert abs(g[-1] - math.sin(math.pi / (2 * n))) < 1e-11


def test_current_identity_grid_free():
    """Grid-free: Z_t(s) = r0/B_N(s/wc) (LP) / r0·(s/wc)^N/B_N(s/wc) (HP)
    at random complex s — the whole synthesis claim in one line."""
    rng = np.random.default_rng(7)
    r0, fc = 50.0, 1000.0
    wc = 2 * math.pi * fc
    for n in (1, 2, 3, 5, 8):
        bn = _butterworth_poly(n)
        for response in ("lowpass", "highpass"):
            fn = st_lowpass if response == "lowpass" else st_highpass
            lad = fn(n, r0, fc, "current")
            for _ in range(25):
                sn = complex(rng.uniform(-5.0, 5.0), rng.uniform(0.3, 30.0))
                if response == "lowpass":
                    want = r0 / np.polyval(bn, sn)
                else:
                    want = r0 * sn ** n / np.polyval(bn, sn)
                got = complex(lad.transfer_zt(sn * wc).item())
                assert abs(got - want) / max(abs(want), 1e-300) < 1e-10


def test_current_cross_identity_load_side():
    """Z_t(current ladder) == r0 · H(load-side ladder) — mode 2 tied
    pointwise to the *shipped, independently verified* voltage-driven
    engine (the J-duality: dual ABCD swaps A<->D, B<->C)."""
    rng = np.random.default_rng(11)
    r0, fc = 600.0, 2500.0
    wc = 2 * math.pi * fc
    for n in (1, 2, 3, 4, 5, 8):
        for response in ("lowpass", "highpass"):
            fn = st_lowpass if response == "lowpass" else st_highpass
            cur = fn(n, r0, fc, "current")
            volt = fn(n, r0, fc, "load")
            for _ in range(20):
                s = complex(rng.uniform(-4.0, 4.0), rng.uniform(0.5, 20.0)) * wc
                zt = complex(cur.transfer_zt(s).item())
                h = complex(volt.transfer(s).item())
                assert abs(zt - r0 * h) / max(abs(r0 * h), 1e-300) < 1e-12


@pytest.mark.parametrize("response", ["lowpass", "highpass"])
@pytest.mark.parametrize("n", [1, 3, 5])
def test_current_anchors(response, n):
    """Z_t(0) = r0 (LP) / 0 (HP);  Z_t(inf) = 0 (LP) / r0 (HP);
    |Z_t(wc)|^2 = r0^2/2 — the transimpedance analog of the |H| anchors."""
    r0, fc = 50.0, 1000.0
    wc = 2 * math.pi * fc
    fn = st_lowpass if response == "lowpass" else st_highpass
    lad = fn(n, r0, fc, "current")
    z0 = complex(lad.transfer_zt(1e-13 * 1j * wc).item())
    zinf = complex(lad.transfer_zt(1j * wc * 1e7).item())
    zwc = complex(lad.transfer_zt(1j * wc).item())
    if response == "lowpass":
        assert abs(z0 - r0) < 1e-6 * r0
        assert abs(zinf) < 1e-6 * r0
    else:
        assert abs(z0) < 1e-6 * r0
        assert abs(zinf - r0) < 1e-3 * r0
    assert abs(abs(zwc) ** 2 - r0 ** 2 / 2) < 1e-9 * r0 ** 2


@pytest.mark.parametrize("n", [1, 3, 5, 8])
@pytest.mark.parametrize("r0", [50.0, 600.0])
@pytest.mark.parametrize("response", ["lowpass", "highpass"])
def test_current_verify_sweep(n, r0, response):
    """|Z_t| re-analysis (dB-ohm) vs the r0-offset Butterworth target —
    same order-aware tolerance law as the voltage-driven sides."""
    fn = st_lowpass if response == "lowpass" else st_highpass
    lad = fn(n, r0, 1000.0, "current")
    assert lad.verify() <= 1e-9


@pytest.mark.parametrize("n", [20, 24, 30])
@pytest.mark.parametrize("response", ["lowpass", "highpass"])
def test_current_high_order(n, response):
    """The fidelity is B_N-coefficient-limited exactly as the LP engine —
    measured: 4.8e-12 dB @ N=16, 2.6e-10 @ N=24, 3.1e-8 @ N=30 (dB-ohm)."""
    fn = st_lowpass if response == "lowpass" else st_highpass
    lad = fn(n, 50.0, 1000.0, "current")
    lim = {20: 1e-9, 24: 1e-8, 30: 1e-6}[n]
    assert lad.verify() <= lim


def test_current_describe():
    text = st_lowpass(3, 50.0, 1000.0, "current").describe()
    assert "R_S = inf (open — ideal current source)" in text
    assert "R_L = 50 ohm" in text
    assert "singly terminated at the load" in text
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in text
    assert "undefined" in text


def test_current_to_ladder_bridge():
    lad = st_lowpass(3, 50.0, 1000.0, "current")
    ll = lad.to_ladder()
    assert ll.r_source == math.inf
    assert ll.r_load == 50.0
    assert ll.order == 3 and ll.response == "lowpass"
    assert lad.r_source == math.inf and lad.r_load == 50.0


def test_current_metric_strictness():
    """Each metric is only defined on its drive: transfer() refuses
    side='current' (no EMF), transfer_zt() refuses the voltage-driven
    sides — no silently meaningless numbers."""
    cur = st_lowpass(3, 50.0, 1000.0, "current")
    volt = st_lowpass(3, 50.0, 1000.0, "load")
    with pytest.raises(ValueError, match="undefined for current drive"):
        cur.transfer(2j)
    with pytest.raises(ValueError, match=r"side='current'"):
        volt.transfer_zt(2j)
    src = st_lowpass(3, 50.0, 1000.0, "source")
    with pytest.raises(ValueError, match=r"side='current'"):
        src.transfer_zt(2j)


def test_current_structural_gates():
    # series-first current ladder: the input series element is unobservable
    # in Z_t (it carries the full source current) — not the synthesis
    with pytest.raises(ValueError, match="start with a shunt"):
        STLadder([LCElement("L_series", 1e-3), LCElement("C_shunt", 1e-6)],
                 "current", 50.0, 1000.0, 2, "lowpass")
    # bad side value mentions all three modes
    with pytest.raises(ValueError, match="load.*source.*current"):
        st_lowpass(3, 50.0, 1000.0, "drain")
    # band ladders are the J-dual of the load side too: the current-side
    # band ladder starts shunt (reversing the load-side band ladder is a
    # different network and is refused)
    bp = st_bandpass(3, 50.0, 900.0, 1100.0, "current")
    with pytest.raises(ValueError, match="structure mismatch"):
        STBandLadder(list(bp.elements)[::-1], "current", 50.0,
                     (900.0, 1100.0), 3, "bandpass")
    # even order: current band still starts shunt (unlike the source side,
    # which starts series for even N)
    bp2 = st_bandpass(2, 50.0, 900.0, 1100.0, "current")
    assert [e.kind for e in bp2.elements][:2] == ["L_shunt", "C_shunt"]


def test_current_verify_rejects_tampered_elements():
    """A +1% element edit must fail the Z_t re-analysis loudly."""
    lad = st_lowpass(3, 50.0, 1000.0, "current")
    els = list(lad.elements)
    els[0] = LCElement("C_shunt", els[0].value * 1.01)
    tampered = STLadder(els, "current", 50.0, 1000.0, 3, "lowpass")
    with pytest.raises(STSynthesisError):
        tampered.verify(np.logspace(2, 6, 501))


def test_current_verify_frequencies_must_be_positive():
    lad = st_lowpass(3, 50.0, 1000.0, "current")
    with pytest.raises(ValueError):
        lad.verify(np.array([0.0, 1000.0]))
    with pytest.raises(ValueError):
        lad.verify(np.array([-5.0]))


# ---------------------------------------------------------------------------
# current-mode CLI
# ---------------------------------------------------------------------------

def test_cli_current_lowpass(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--lc", "--st", "current",
               "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_S = inf (open — ideal current source)" in out
    assert "singly terminated at the load" in out
    # hand-checked: g = [3/2, 4/3, 1/2] dualized -> [shunt C, series L, shunt C]
    assert "C1 = 4.77465 µF" in out     # 1.5/(50·2π·1000)
    assert "L2 = 10.6103 mH" in out     # (4/3)·50/(2π·1000)
    assert "C3 = 1.59155 µF" in out     # 0.5/(50·2π·1000)
    assert "verified:" in out
    # |Z_t(fc)| = r0/sqrt(2) -> 20·log10(50) − 3.010 = 30.969 dB-ohm
    assert "30.969 dB-ohm" in out
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in out


def test_cli_current_highpass(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "highpass",
               "--order", "3", "--cutoff", "1000", "--lc", "--st", "current",
               "--r0", "75"])
    out = capsys.readouterr().out
    assert rc == 0
    # hand-checked dual denormalization at r0 = 75:
    assert "L1 = 7.95775 mH" in out     # 75/(1.5·2π·1000)
    assert "C2 = 1.59155 µF" in out     # 1/((4/3)·75·2π·1000)
    assert "L3 = 23.8732 mH" in out     # 75/(0.5·2π·1000)
    # |Z_t(fc)| = 20·log10(75) − 3.010 = 34.491 dB-ohm
    assert "34.491 dB-ohm" in out
    assert "verified:" in out


def test_cli_current_bandpass(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--lc", "--st", "current", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_S = inf (open — ideal current source)" in out
    assert "prototype N=3" in out and "realized order 6" in out
    # hand-checked: arms [shunt 3/2, series 4/3, shunt 1/2], B = 2π·200
    assert "L = 1.07175 mH" in out     # B·r0/(g·w0²), g = 3/2
    assert "C = 23.8732 µF" in out     # g/(r0·B), g = 3/2
    assert "L = 53.0516 mH" in out     # g·r0/B, g = 4/3
    assert "C = 482.288 nF" in out     # B/(g·r0·w0²), g = 4/3
    assert "L = 3.21525 mH" in out     # B·r0/(g·w0²), g = 1/2
    assert "C = 7.95775 µF" in out     # g/(r0·B), g = 1/2
    assert "verified:" in out
    # band edges: |Z_t| = r0/√2 -> 20·log10(50) − 3.010 = 30.969 dB-ohm
    assert "30.969 / 30.969 dB-ohm" in out
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in out


def test_cli_current_bandstop(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandstop",
               "--order", "2", "--cutoff", "4000", "--cutoff2", "6000",
               "--lc", "--st", "current", "--r0", "600"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_S = inf" in out and "singly terminated at the load" in out
    # the J-dual of the source-side ladder: same element values, kinds
    # reversed (shunt branch first, tank second)
    assert "33.7619 mH + 31.261 nF" in out
    assert "5.62698 mH || 187.566 nF" in out
    assert "verified:" in out
    # band edges: 20·log10(600) − 3.010 = 52.553 dB-ohm
    assert "52.553 / 52.553 dB-ohm" in out


def test_cli_current_band_auto_order(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "auto", "--cutoff", "900", "--cutoff2", "1100",
               "--fstop", "2000", "--rs", "40", "--lc", "--st", "current"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out
    assert "verified:" in out


@pytest.mark.parametrize("flag", ["--lc-q", "--lc-eseries", "--lc-mc",
                                   "--lc-s2p", "--lc-spice"])
def test_cli_current_refuses_undefined_tools(flag, capsys, tmp_path):
    """The G_T/S-parameter refusal extends to the current mode, and its
    message names the transimpedance metric."""
    from filterbench.cli import main
    argv = ["design", "--approx", "butterworth", "--type", "lowpass",
            "--order", "3", "--cutoff", "1000", "--lc", "--st", "current"]
    if flag == "--lc-eseries":
        argv += [flag, "E24"]
    elif flag == "--lc-mc":
        argv += [flag, "200"]
    elif flag in ("--lc-s2p", "--lc-spice"):
        argv += [flag, str(tmp_path / ("out" + (".s2p" if flag == "--lc-s2p"
                                                else ".cir")))]
    else:
        argv += [flag, "50"]
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert "not defined" in err
    assert "|Z_t| = |V_out/I_src|" in err


@pytest.mark.parametrize("approx,extra", [
    ("chebyshev2", ["--rp", "0.5"]),
    ("elliptic", ["--rp", "0.5", "--rs", "40"])])
def test_cli_current_st_refuses_unsupported_families(approx, extra, capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", approx, "--type", "lowpass",
               "--order", "3", "--cutoff", "1000"] + extra +
              ["--lc", "--st", "current"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "roadmap" in err and approx in err


def test_cli_current_auto_order(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "auto", "--cutoff", "1000", "--fstop", "3000",
               "--rs", "40", "--lc", "--st", "current"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "singly-terminated" in out
    assert "verified:" in out


# ---------------------------------------------------------------------------
# current-driven band ladders — the J-duality commutes with the band
# transform (it acts element-wise on NORMALIZED immittances: BP makes both
# arm kinds g·Omega, BS both g·B²/(w0²·Omega)), so the current-side band
# ladder is the J-dual of the load-side one and
#     Z_t_band = r0 · H_band(load) = r0 / B_N(Omega(s)).
# ---------------------------------------------------------------------------

def test_current_band_hand_derived_values():
    """Hand-derived element values, N = 1 and 2, both responses — the
    current-side arms (shunt-first) with the BP/BS resonator formulas:
    series g -> L' = g·r0/B, C' = B/(g·r0·w0²) [BP]; tank Lp = g·r0·B/w0²,
    Cp = 1/(g·r0·B) [BS]; shunt g -> L' = B·r0/(g·w0²), C' = g/(r0·B) [BP];
    branch Ls = r0/(g·B), Cs = g·B/(r0·w0²) [BS]."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    w0sq = (2 * math.pi * f1) * (2 * math.pi * f2)
    bw = 2 * math.pi * (f2 - f1)
    S2 = math.sqrt(2.0)

    bp1 = st_bandpass(1, r0, f1, f2, "current")
    assert [e.kind for e in bp1.elements] == ["L_shunt", "C_shunt"]
    assert [e.value for e in bp1.elements] == pytest.approx(
        [bw * r0 / w0sq, 1.0 / (r0 * bw)], rel=1e-12)
    bs1 = st_bandstop(1, r0, f1, f2, "current")
    assert [e.kind for e in bs1.elements] == ["LsCs_shunt"]
    assert bs1.elements[0].value == pytest.approx(r0 / bw, rel=1e-12)
    assert bs1.elements[0].value2 == pytest.approx(bw / (r0 * w0sq),
                                                   rel=1e-12)

    # N=2: current arms [shunt g=sqrt2, series g=1/sqrt2]
    bp2 = st_bandpass(2, r0, f1, f2, "current")
    assert [e.kind for e in bp2.elements] == ["L_shunt", "C_shunt",
                                              "L_series", "C_series"]
    assert [e.value for e in bp2.elements] == pytest.approx(
        [bw * r0 / (S2 * w0sq), S2 / (r0 * bw),
         r0 / (S2 * bw), S2 * bw / (r0 * w0sq)], rel=1e-12)
    bs2 = st_bandstop(2, r0, f1, f2, "current")
    assert [e.kind for e in bs2.elements] == ["LsCs_shunt", "LpCp_series"]
    assert [e.value for e in bs2.elements] == pytest.approx(
        [r0 / (S2 * bw), r0 * bw / (S2 * w0sq)], rel=1e-12)
    assert [e.value2 for e in bs2.elements] == pytest.approx(
        [S2 * bw / (r0 * w0sq), S2 / (r0 * bw)], rel=1e-12)


def test_current_band_identity_grid_free():
    """Grid-free: Z_t(s) = r0/B_N(Omega(s)) at random complex s — measured
    worst 3.9e-15 relative over N = 1..13, both responses."""
    rng = np.random.default_rng(7)
    r0, f1, f2 = 50.0, 900.0, 1100.0
    for n in (1, 2, 3, 5, 8):
        bn = _butterworth_poly(n)
        for response in ("bandpass", "bandstop"):
            lad = _band_build(n, r0, f1, f2, "current", response)
            for _ in range(25):
                s = complex(rng.uniform(-5.0, 5.0) * 2 * math.pi * 1000.0,
                            rng.uniform(0.3, 30.0) * 2 * math.pi * 1000.0)
                om = _band_omega_s(s, f1, f2, response)
                want = r0 / np.polyval(bn, om)
                got = complex(lad.transfer_zt(s).item())
                assert abs(got - want) / max(abs(want), 1e-300) < 1e-10


def test_current_band_cross_identity_load_side():
    """Z_t_band(current) == r0 · H_band(load-side) — ties the current band
    ladder pointwise to the shipped load-side engine (measured 1.2e-15)."""
    rng = np.random.default_rng(11)
    r0, f1, f2 = 50.0, 900.0, 1100.0
    for n in (1, 2, 3, 5, 8):
        for response in ("bandpass", "bandstop"):
            cur = _band_build(n, r0, f1, f2, "current", response)
            volt = _band_build(n, r0, f1, f2, "load", response)
            for _ in range(20):
                s = complex(rng.uniform(-5.0, 5.0) * 2 * math.pi * 1000.0,
                            rng.uniform(0.5, 20.0) * 2 * math.pi * 1000.0)
                zt = complex(cur.transfer_zt(s).item())
                h = complex(volt.transfer(s).item())
                assert abs(zt - r0 * h) / max(abs(r0 * h), 1e-300) < 1e-12


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("response", ["bandpass", "bandstop"])
def test_current_band_resonators_at_f0(n, response):
    """Every resonator rings at exactly f0 = sqrt(f1·f2) — the band
    transform of the (shared) g-table guarantees L·C = 1/w0²."""
    lad = _band_build(n, 50.0, 900.0, 1100.0, "current", response)
    w0sq = (2 * math.pi * 900.0) * (2 * math.pi * 1100.0)
    if response == "bandpass":
        prods = [lad.elements[i].value * lad.elements[i + 1].value
                 for i in range(0, len(lad.elements), 2)]
    else:
        prods = [e.value * e.value2 for e in lad.elements]
    for p in prods:
        assert p * w0sq == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n", [1, 3, 5])
@pytest.mark.parametrize("response", ["bandpass", "bandstop"])
def test_current_band_edges_minus_3db_ohm(n, response):
    """Omega = ∓1 at the band edges -> |Z_t|² = r0²/2 (dB-ohm:
    20·log10(r0) − 3.010)."""
    r0 = 50.0
    lad = _band_build(n, r0, 900.0, 1100.0, "current", response)
    z = lad.transfer_zt(np.array([2j * math.pi * 900.0, 2j * math.pi * 1100.0]))
    assert np.abs(np.abs(z) ** 2 - r0 ** 2 / 2).max() < 1e-9 * r0 ** 2


@pytest.mark.parametrize("response", ["bandpass", "bandstop"])
def test_current_bandstop_center_null(response):
    """The rejection pole at f0: |Z_t| → 0 (sampled off the exact
    singularity, where the float evaluation is nan by construction)."""
    lad = st_bandstop(3, 50.0, 900.0, 1100.0, "current")
    for eps in (1e-6, -1e-6):
        z = lad.transfer_zt(np.array([2j * math.pi * lad.f0 * (1.0 + eps)]))
        assert abs(z[0]) < 1e-4 * 50.0


def test_current_bandpass_geometric_symmetry():
    """|Z_t| is invariant under w → w0²/w (Omega fixed by the involution)."""
    lad = st_bandpass(3, 50.0, 900.0, 1100.0, "current")
    w0sq = (2 * math.pi * 900.0) * (2 * math.pi * 1100.0)
    w = 2j * math.pi * np.array([700.0, 1300.0, 2500.0])
    z1 = np.abs(lad.transfer_zt(w))
    z2 = np.abs(lad.transfer_zt(w0sq / w))
    assert np.abs(z1 - z2).max() < 1e-12 * max(z1.max(), 1e-30)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("ratio", [1.25, 2.0, 10.0])
def test_current_band_verify_sweep(n, ratio):
    """|Z_t| re-analysis (dB-ohm) vs the composed band spec, narrow to
    wide bands."""
    fa, fb = 1000.0, 1000.0 * ratio
    for response in ("bandpass", "bandstop"):
        lad = _band_build(n, 50.0, fa, fb, "current", response)
        f = np.geomspace(fa / 100.0, fb * 100.0, 4001)
        assert lad.verify(f) <= 1e-9


@pytest.mark.parametrize("n", [20, 24, 30])
def test_current_band_high_order(n):
    """The order-aware tolerance carries over digit-for-digit (measured
    2.6e-10 @ N=24, 3.1e-8 @ N=30 dB-ohm — the B_N coefficient limit,
    which the band mapping does not touch)."""
    fa, fb = 1000.0, 2000.0
    lim = {20: 1e-9, 24: 1e-8, 30: 1e-6}[n]
    for response in ("bandpass", "bandstop"):
        lad = _band_build(n, 50.0, fa, fb, "current", response)
        f = np.geomspace(fa / 100.0, fb * 100.0, 4001)
        assert lad.verify(f) <= lim


def test_current_band_describe():
    text = st_bandpass(3, 50.0, 900.0, 1100.0, "current").describe()
    assert "R_S = inf (open — ideal current source)" in text
    assert "singly terminated at the load" in text
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in text
    text_s = st_bandstop(2, 600.0, 4000.0, 6000.0, "current").describe()
    assert "shunt resonator" in text_s and "series resonator" in text_s


def test_current_band_to_ladder_bridge():
    lad = st_bandstop(2, 600.0, 4000.0, 6000.0, "current")
    ll = lad.to_ladder()
    assert ll.r_source == math.inf and ll.r_load == 600.0
    assert ll.order == 2 * lad.order == 4
    assert ll.response == "bandstop"
    assert ll.band == (4000.0, 6000.0)
    assert ll.cutoff_hz == pytest.approx(math.sqrt(4000.0 * 6000.0),
                                         rel=1e-12)
    assert lad.realized_order == 4
    assert lad.f0 == pytest.approx(math.sqrt(4000.0 * 6000.0), rel=1e-12)


def test_current_band_metric_strictness():
    cur = st_bandpass(3, 50.0, 900.0, 1100.0, "current")
    volt = st_bandpass(3, 50.0, 900.0, 1100.0, "load")
    with pytest.raises(ValueError, match="undefined for current drive"):
        cur.transfer(2j)
    with pytest.raises(ValueError, match=r"side='current'"):
        volt.transfer_zt(2j)


def test_current_band_verify_rejects_tampered_elements():
    """Resonance-preserving tamper (L×1.01, C÷1.01 keeps L·C·w0² = 1 but
    breaks the impedance level) — the structural gate passes, the Z_t
    re-analysis must fail loudly."""
    lad = st_bandpass(3, 50.0, 900.0, 1100.0, "current")
    els = list(lad.elements)
    els[2] = LCElement("L_series", els[2].value * 1.01)
    els[3] = LCElement("C_series", els[3].value / 1.01)
    tampered = STBandLadder(els, "current", 50.0, (900.0, 1100.0), 3,
                            "bandpass")
    f = np.geomspace(9.0, 110000.0, 4001)
    with pytest.raises(STSynthesisError):
        tampered.verify(f)


def test_cli_current_band_refuses_undefined_tools(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--lc", "--st", "current", "--lc-q", "50"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not defined" in err
    assert "|Z_t| = |V_out/I_src|" in err


# ---------------------------------------------------------------------------
# Chebyshev-I — odd order only (the DC theorem), measured ceiling N <= 33.
#
# The synthesis is the SAME Cauer continued fraction with the Chebyshev-I
# spectral factor P of 1 + eps^2 T_N(s/j)^2 in place of B_N (P(0) = 1 for
# odd N — T_N(0) = 0 — which is exactly the compatibility condition the DC
# theorem identifies: every lossless LC ladder has ABCD(0) = I, so
# |H(0)| = 1 / |Z_t(0)| = r0 always, while the even-N spec demands
# |H(0)| = 1/sqrt(1+eps^2) < 1 — unreachable, refused with the theorem).
# ---------------------------------------------------------------------------

def _cheb_P_independent(n: int, rp_db: float) -> np.ndarray:
    """LHP spectral factor of 1 + eps^2·T_n(s/j)^2 built INDEPENDENTLY of
    the engine: T_n expanded by recurrence, spec polynomial assembled, LHP
    roots via np.roots, P normalized to P(0) = 1 (ascending).  The engine
    instead uses the explicit ellipse pole formula — two constructions that
    share no code or algorithm."""
    eps = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    T = [np.array([1.0]), np.array([0.0, 1.0])]
    for k in range(2, n + 1):
        t2 = np.zeros(k + 1)
        t2[1:] = 2 * T[k - 1]
        t1 = np.zeros(k + 1)
        t1[:k - 1] = T[k - 2]
        T.append(t2 - t1)
    Q = T[n] * np.array([(-1j) ** k for k in range(n + 1)])
    Q2 = np.convolve(Q, Q)
    spec = np.zeros(2 * n + 1, dtype=complex)
    spec[:len(Q2)] += eps ** 2 * Q2
    spec[0] += 1.0
    r = np.roots(spec[::-1])
    lhp = r[np.real(r) < -1e-9]
    assert len(lhp) == n, (n, rp_db, len(lhp))
    P = np.real(np.poly(lhp)[::-1])
    return P / P[0]


def _cheb_g_independent(n: int, rp_db: float, side: str):
    """(g, kinds) from the independent spectral factor through the engine's
    Cauer fraction — the root construction is independent; the fraction
    itself is the shared (heavily pinned) machinery.  side="current" is
    dualized inside `_cauer_g_values` (do not dualize again)."""
    P = _cheb_P_independent(n, rp_db)
    return _cauer_g_values(n, side, P)


def test_chebyshev1_hand_derived_values():
    # N=1: P = 1 + eps·s (T_1 = w) — the single element IS eps:
    # load/source/current g = eps;  |H|^2 = 1/(1 + eps^2 w^2) = the spec.
    eps = _chebyshev1_eps(0.5)
    for side in ("load", "source", "current"):
        g = st_lowpass_g(1, side, "chebyshev1", 0.5)
        assert len(g) == 1 and abs(g[0] - eps) < 1e-15, (side, g)
    r0, fc, wc = 50.0, 1000.0, 2.0 * math.pi * 1000.0
    lp = st_lowpass(1, r0, fc, "load", "chebyshev1", 0.5)
    assert lp.elements[0].kind == "L_series"
    assert lp.elements[0].value == pytest.approx(eps * r0 / wc, rel=1e-12)
    hp = st_highpass(1, r0, fc, "load", "chebyshev1", 0.5)
    assert hp.elements[0].kind == "C_series"
    assert hp.elements[0].value == pytest.approx(1.0 / (eps * r0 * wc),
                                                 rel=1e-12)
    # |H(fc)|^2 = 1/(1+eps^2) = the spec at the band edge — exactly -rp dB
    h_fc = abs(complex(lp.transfer(2j * math.pi * fc).item()))
    assert 20.0 * math.log10(h_fc) == pytest.approx(-0.5, abs=1e-12)

    # N=3, rp=0.5 (probe-pinned; the two independent P constructions agree
    # to ~1e-12 here): g = [1.3464859, 1.30014517, 0.79814003]
    g_ref = [1.3464859, 1.30014517, 0.79814003]
    g = st_lowpass_g(3, "load", "chebyshev1", 0.5)
    assert g == pytest.approx(g_ref, rel=1e-8)
    g_ind, _ = _cheb_g_independent(3, 0.5, "load")
    assert np.array(g_ind) == pytest.approx(g_ref, rel=1e-8)
    # denormalized at (50, 1000): L1 = 10.715 mH, C2 = 4.13849 uF,
    # L3 = 6.3514 mH (the CLI pins below)
    lad = st_lowpass(3, r0, fc, "load", "chebyshev1", 0.5)
    assert [e.value for e in lad.elements] == pytest.approx(
        [g_ref[0] * r0 / wc, g_ref[1] / (r0 * wc), g_ref[2] * r0 / wc],
        rel=1e-8)


def test_chebyshev1_exact_spec_all_sides():
    """All sides x both responses x N <= 9 x rp in {0.1, 0.5, 3}: the ABCD
    re-analysis matches 1/(1+eps^2 T_N^2) (measured worst 1.1e-12 dB)."""
    r0, fc = 50.0, 1000.0
    f = np.logspace(math.log10(fc / 100.0), math.log10(fc * 100.0), 4001)
    for rp_db in (0.1, 0.5, 3.0):
        eps = _chebyshev1_eps(rp_db)
        for n in (1, 3, 5, 9):
            wn = f / fc
            for side in ("load", "source", "current"):
                for response in ("lowpass", "highpass"):
                    ctor = st_lowpass if response == "lowpass" else st_highpass
                    lad = ctor(n, r0, fc, side, "chebyshev1", rp_db)
                    arg = wn if response == "lowpass" else 1.0 / wn
                    tgt = _chebyshev_spec_db(n, eps, arg)
                    if side == "current":
                        tgt = tgt + 20.0 * math.log10(r0)
                    got = lad.transfer_db(f)
                    err = float(np.max(np.abs(got - tgt)))
                    assert err <= 1e-9, (side, response, n, rp_db, err)
                    assert lad.verify() <= 1e-9


def test_chebyshev1_grid_free_identity():
    """H(s) = 1/P(s) at random complex s, P cross-built via np.roots
    spectral factorization (independent of the ellipse formula).  Tolerance
    1e-7: the np.roots coefficient conditioning dominates (worst 1.19e-9
    absolute coefficient difference for N <= 9, measured)."""
    rng = np.random.default_rng(5)
    r0, fc, wc = 50.0, 1000.0, 2.0 * math.pi * 1000.0
    for n in (1, 3, 5, 9):
        for rp_db in (0.5, 3.0):
            P = _cheb_P_independent(n, rp_db)
            for side in ("load", "source", "current"):
                lad = st_lowpass(n, r0, fc, side, "chebyshev1", rp_db)
                for _ in range(25):
                    s = complex(rng.uniform(-5, 5) * wc,
                                rng.uniform(0.3, 30.0) * wc)
                    want = 1.0 / np.polyval(P[::-1], s / wc)
                    if side == "current":
                        got = complex(lad.transfer_zt(s).item()) / r0
                    else:
                        got = complex(lad.transfer(s).item())
                    assert abs(got - want) / max(abs(want), 1e-300) < 1e-7


def test_chebyshev1_cross_identities():
    """The side identities carry over from Butterworth digit-for-digit:
    Z_t(current) = r0·H(load) (measured 6.9e-16), H(source) = H(load),
    g_source = reverse(g_load), g_current = g_load (shared table)."""
    rng = np.random.default_rng(7)
    r0, fc, wc = 50.0, 1000.0, 2.0 * math.pi * 1000.0
    n, rp_db = 5, 0.5
    load = st_lowpass(n, r0, fc, "load", "chebyshev1", rp_db)
    src = st_lowpass(n, r0, fc, "source", "chebyshev1", rp_db)
    cur = st_lowpass(n, r0, fc, "current", "chebyshev1", rp_db)
    g_load = st_lowpass_g(n, "load", "chebyshev1", rp_db)
    g_src = st_lowpass_g(n, "source", "chebyshev1", rp_db)
    g_cur = st_lowpass_g(n, "current", "chebyshev1", rp_db)
    assert np.array_equal(g_src, g_load[::-1])
    assert np.array_equal(g_cur, g_load)
    for _ in range(30):
        s = complex(rng.uniform(-4, 4) * wc, rng.uniform(0.5, 20.0) * wc)
        h_load = complex(load.transfer(s).item())
        h_src = complex(src.transfer(s).item())
        zt = complex(cur.transfer_zt(s).item())
        assert abs(h_src - h_load) / abs(h_load) < 1e-12
        assert abs(zt - r0 * h_load) / abs(r0 * h_load) < 1e-12
    # band-edge anchor: |H(fc)| = -rp dB and |Z_t(fc)| = 20log10(r0) - rp
    h_fc = abs(complex(load.transfer(2j * math.pi * fc).item()))
    assert 20.0 * math.log10(h_fc) == pytest.approx(-rp_db, abs=1e-12)
    zt_fc = abs(complex(cur.transfer_zt(2j * math.pi * fc).item()))
    assert (20.0 * math.log10(zt_fc)
            == pytest.approx(20.0 * math.log10(r0) - rp_db, abs=1e-12))


def test_chebyshev1_dc_theorem_even_order():
    """The refusal names the theorem, and the theorem's numbers are pinned:
    (a) even-N Chebyshev ST is refused at synthesis AND at the class;
    (b) the Cauer fraction still extracts positive g for even N, and the
    resulting ladder realizes the spec shifted up by exactly rp dB with
    H(0) = 1 — a different filter, which is why it is refused rather than
    silently shipped."""
    eps = _chebyshev1_eps(0.5)
    for n in (2, 4):
        with pytest.raises(ValueError, match="ODD order only"):
            st_lowpass(n, 50.0, 1000.0, "load", "chebyshev1", 0.5)
        with pytest.raises(ValueError, match="DC theorem"):
            st_highpass(n, 50.0, 1000.0, "current", "chebyshev1", 0.5)
    msg = ""
    try:
        st_lowpass(2, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    except ValueError as e:
        msg = str(e)
    assert "ABCD(0) = I" in msg          # the structural fact
    assert "1/sqrt(1 + eps" in msg       # the unreachable DC value
    assert "doubly-terminated" in msg    # the actionable alternative
    # class-level enforcement (hand-built even-N ladder)
    g_even, kinds_even = _cheb_g_independent(2, 0.5, "load")
    els = [LCElement("L_series" if k == "series" else "C_shunt", gv)
           for k, gv in zip(kinds_even, g_even)]
    with pytest.raises(ValueError, match="ODD order only"):
        STLadder(els, "load", 1.0, 1.0 / (2 * math.pi), 2, "lowpass",
                 approx="chebyshev1", rp_db=0.5)
    # (b) the realized response of the even-N ladder: exact + rp dB
    r0, fc, wc = 50.0, 1000.0, 2.0 * math.pi * 1000.0
    els = [LCElement("L_series" if k == "series" else "C_shunt",
                     gv * r0 / wc if k == "series" else gv / (r0 * wc))
           for k, gv in zip(kinds_even, g_even)]
    lad = LCLadder(els, 0.0, r0, fc, 2, "lowpass")
    f = np.logspace(math.log10(fc / 100.0), math.log10(fc * 100.0), 4001)
    wn = f / fc
    exact = _chebyshev_spec_db(2, eps, wn)
    got = ladder_transfer(lad, 1j * 2.0 * math.pi * f)
    got_db = 20.0 * np.log10(np.abs(got))
    shift = 10.0 * math.log10(1.0 + eps ** 2)   # = rp dB
    assert np.max(np.abs(got_db - (exact + shift))) <= 1e-9
    assert np.max(np.abs(got_db - exact)) > shift / 2.0   # NOT the spec
    h0 = abs(ladder_transfer(lad, np.array([1e-13j])))[0]
    assert h0 == pytest.approx(1.0, abs=1e-12)   # the forced DC limit


def test_chebyshev1_order_cap():
    """Odd N <= 33 verified (measured worst 2.2e-4 dB at N=33 rp=0.5,
    3.0e-7 at N=25, 8.0e-6 at N=29); N=35 refused with the measured
    numbers — the refusal quotes the degradation past the ceiling, where
    the error grows ~30x per +4 orders and passes the ripple itself."""
    for rp_db in (0.5, 3.0):
        for n, bound in ((17, 5e-9), (25, 2.5e-6), (29, 7e-5),
                         (33, 1.1e-3)):
            lad = st_lowpass(n, 50.0, 1000.0, "load", "chebyshev1", rp_db)
            assert lad.verify() <= bound
    hp = st_highpass(33, 75.0, 500.0, "current", "chebyshev1", 0.5)
    assert hp.verify() <= 1.1e-3
    with pytest.raises(ValueError, match=r"verified for odd order ≤ 33"):
        st_lowpass(35, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    msg = ""
    try:
        st_lowpass(35, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    except ValueError as e:
        msg = str(e)
    assert "1.0e-2" in msg and "0.92" in msg   # the measured degradation
    # the tolerance law keeps >= 25x margin over the measured worst error
    # (2.2e-4 dB at N=33 rp=0.5 -> tol 0.243, margin ~1100x)
    assert _chebyshev1_tol_db(33, _chebyshev1_eps(0.5)) >= 1e-2


def test_chebyshev1_high_order_fidelity():
    """The fidelity law across the ceiling (factor-tree construction;
    measured rp=0.5: 5.9e-12 @ N=11, ~1e-9 @ N=15-17, 1.4e-8 @ N=21,
    3.0e-7 @ N=25, 8.0e-6 @ N=29, 2.1e-4 @ N=33; same shape at rp=3).
    Bounds sit 5-9x over the measured worst across rp ∈ {0.5, 3} — a
    regression that grows the error 5x fails here long before verify()'s
    order-aware tolerance would notice."""
    r0, fc = 50.0, 1000.0
    bounds = {11: 1e-7, 13: 1e-7, 15: 1e-7, 17: 1e-7,
              21: 1e-7, 25: 2.5e-6, 29: 7e-5, 33: 1.1e-3}
    for rp_db in (0.5, 3.0):
        for n, bound in bounds.items():
            for side in ("load", "current"):
                lad = st_lowpass(n, r0, fc, side, "chebyshev1", rp_db)
                assert lad.verify() <= bound
    # bands inherit the law (the transform acts on normalized immittances):
    # measured BP/BS worst 2.2e-4 dB at N=33 — same bound
    for rp_db in (0.5, 3.0):
        bp = st_bandpass(33, 50.0, 800.0, 2000.0, "load", "chebyshev1", rp_db)
        assert bp.verify() <= 1.1e-3


def test_chebyshev1_poly_factor_tree_beats_np_poly():
    """The spectral factor's construction is load-bearing: np.poly's
    sequential convolution loses digits at high order (the ellipse poles
    spread over |p| ~ 20x at n=29), the sorted factor tree does not.
    Pinned against the root-product ground truth (accurate to 2.3e-13 at
    every order): at n=25 the tree measures ~6e-8 relative where np.poly
    measures ~1.4e-5 — a regression to sequential accumulation fails here
    with 200x margin, long before verify()'s order-aware tolerance would
    notice at any order the gate allows."""
    eps = _chebyshev1_eps(0.5)
    n = 25
    P = _chebyshev1_poly(n, eps)
    beta = math.asinh(1.0 / eps) / n
    k = np.arange(1, n + 1)
    th = (2 * k - 1) * np.pi / (2 * n)
    roots = -np.sinh(beta) * np.sin(th) + 1j * np.cosh(beta) * np.cos(th)
    Om = np.geomspace(1e-3, 1e3, 4001)
    s = 1j * Om
    truth = np.prod(1.0 - s[None, :] / roots[:, None], axis=0)
    got = np.polyval(P[::-1], s)
    rel = float(np.max(np.abs(got / truth - 1.0)))
    assert rel < 1e-6
    # and the normalization invariant: P(0) = 1 exactly (every factor's
    # constant term is 1.0, so the product's is too)
    assert P[0] == 1.0


def test_chebyshev1_family_and_rp_gates():
    # bessel/gaussian/legendre joined the ST family set (their own section
    # below); only chebyshev2/elliptic remain refused, by name
    for bad in ("chebyshev2", "elliptic"):
        with pytest.raises(ValueError, match="roadmap"):
            st_lowpass(3, 50.0, 1000.0, "load", bad, 0.5)
    with pytest.raises(ValueError, match="rp_db > 0"):
        st_lowpass(3, 50.0, 1000.0, "load", "chebyshev1")
    with pytest.raises(ValueError, match="rp_db > 0"):
        st_lowpass(3, 50.0, 1000.0, "load", "chebyshev1", 0.0)
    els = st_lowpass(3, 50.0, 1000.0, "load", "chebyshev1", 0.5).elements
    with pytest.raises(ValueError, match="rp_db > 0"):
        STLadder(els, "load", 50.0, 1000.0, 3, "lowpass",
                 approx="chebyshev1")
    # the ellipse-formula spectral factor itself: odd-only internal guard
    with pytest.raises(STSynthesisError, match="even order"):
        _chebyshev1_poly(4, _chebyshev1_eps(0.5))
    with pytest.raises(ValueError, match="positive and finite"):
        _chebyshev1_poly(3, -0.5)


def test_chebyshev1_structural_gates():
    """Odd-N arm patterns per side (the parity structure is the same as
    Butterworth: load series-first/series-last, source shunt-first/shunt-
    last, current shunt-first), HP dual kinds, and the reversal gate."""
    load = st_lowpass(3, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    kinds = [e.kind for e in load.elements]
    assert kinds == ["L_series", "C_shunt", "L_series"]
    src = st_lowpass(3, 50.0, 1000.0, "source", "chebyshev1", 0.5)
    assert [e.kind for e in src.elements] == ["C_shunt", "L_series",
                                              "C_shunt"]
    cur = st_lowpass(3, 50.0, 1000.0, "current", "chebyshev1", 0.5)
    assert [e.kind for e in cur.elements][0] == "C_shunt"
    hp = st_highpass(5, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    assert [e.kind for e in hp.elements] == ["C_series", "L_shunt",
                                             "C_series", "L_shunt",
                                             "C_series"]
    # a reversed load-side ladder is a different network (the g-table
    # reverses too) — the current gate refuses it (series-first)
    with pytest.raises(ValueError, match="start with a shunt"):
        STLadder(list(load.elements)[::-1], "current", 50.0, 1000.0, 3,
                 "lowpass", approx="chebyshev1", rp_db=0.5)
    # N=5 load: series-first AND series-last (odd order)
    load5 = st_lowpass(5, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    assert load5.elements[0].kind == "L_series"
    assert load5.elements[-1].kind == "L_series"


def test_chebyshev1_verify_rejects_tampered_elements():
    """Resonance-style tamper (L x1.01, C /1.01) passes the structural
    gates but breaks the Chebyshev re-analysis — caught loudly."""
    lad = st_lowpass(3, 50.0, 1000.0, "load", "chebyshev1", 0.5)
    els = list(lad.elements)
    els[0] = LCElement("L_series", els[0].value * 1.01)
    els[1] = LCElement("C_shunt", els[1].value / 1.01)
    tampered = STLadder(els, "load", 50.0, 1000.0, 3, "lowpass",
                        approx="chebyshev1", rp_db=0.5)
    f = np.logspace(math.log10(10.0), math.log10(100000.0), 4001)
    with pytest.raises(STSynthesisError):
        tampered.verify(f)


def test_chebyshev1_describe():
    text = st_lowpass(3, 50.0, 1000.0, "load", "chebyshev1", 0.5).describe()
    assert "Chebyshev-I (rp = 0.5 dB) lowpass LC ladder" in text
    assert "R_S = 0 (shorted — ideal voltage source)" in text
    assert "|H| = |V_out/V_src|" in text
    text_c = st_highpass(3, 50.0, 1000.0, "current", "chebyshev1",
                         1.0).describe()
    assert "Chebyshev-I (rp = 1 dB) highpass LC ladder" in text_c
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in text_c
    # the Butterworth describe is unchanged
    assert st_lowpass(3, 50.0, 1000.0, "load").describe().startswith(
        "Butterworth lowpass LC ladder")


def test_cli_chebyshev_st_lowpass_load(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--rp", "0.5",
               "--lc", "--st", "load", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Chebyshev-I (rp = 0.5 dB) lowpass LC ladder" in out
    assert "L1 = 10.715 mH" in out
    assert "C2 = 4.13849 µF" in out
    assert "L3 = 6.3514 mH" in out
    assert "1/(1+eps^2·T_N(f/fc)^2)" in out
    assert "|H(fc)| = -0.500 dB = −0.5 at the band edge" in out
    assert "verified:" in out


def test_cli_chebyshev_st_lowpass_current(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--rp", "0.5",
               "--lc", "--st", "current", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in out
    assert "|Z_t(fc)| = 33.479 dB-ohm = 20·log10(r0) − 0.5" in out
    assert "verified:" in out


def test_cli_chebyshev_st_highpass_source(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "highpass",
               "--order", "5", "--cutoff", "500", "--rp", "1.0",
               "--lc", "--st", "source", "--r0", "75"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_S = 75 ohm, R_L = inf (open load)" in out
    assert "T_N(fc/f)" in out
    assert "|H(fc)| = -1.000 dB = −1 at the band edge" in out
    assert "verified:" in out


def test_cli_chebyshev_even_order_refused(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--rp", "0.5",
               "--lc", "--st", "load", "--r0", "50"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ODD order only" in err
    assert "DC theorem" in err


def test_cli_chebyshev_cap_refused(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "35", "--cutoff", "1000", "--rp", "0.5",
               "--lc", "--st", "load", "--r0", "50"])
    assert rc == 2
    assert r"verified for odd order ≤ 33" in capsys.readouterr().err


def test_cli_chebyshev_auto_order_refuses_even(capsys):
    """Auto order resolves the DOUBLY-terminated prototype's order (even
    here) — the ST Chebyshev refusal fires with the theorem and the
    actionable guidance instead of silently altering the order."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "auto", "--cutoff", "1000", "--rp", "0.5",
               "--rs", "40", "--fstop", "3000", "--lc", "--st", "load",
               "--r0", "50"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "ODD order only" in err
    assert "n−1 / n+1" in err


def test_cli_chebyshev_st_refuses_undefined_tools(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--rp", "0.5",
               "--lc", "--st", "load", "--lc-eseries", "E24", "--r0", "50"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "--lc-eseries" in err
    assert "not defined" in err


# ---------------------------------------------------------------------------
# Chebyshev-I bands — the band transform of the ST Chebyshev prototype.
#
# The transform acts element-wise on *normalized* immittances, so the g-table,
# the side rules, the J-dual current side, and the DC theorem all carry over
# unchanged: odd prototype order only (the even-N +rp shift survives the
# transform — bandstop |H(0)| = 1 where the spec demands 1/sqrt(1+eps²),
# bandpass edges at 0 dB where the spec demands −rp dB, since T_N(±1)² = 1
# for every N), measured ceiling N ≤ 33.  The band spec is the LP spec at
# the mapped frequency: |H|² = 1/(1 + eps²·T_N(Omega)²), Omega =
# (w²−w0²)/(B·w) (BP) or B·w/(w0²−w²) (BS); current side + 20·log10(r0)
# dB-ohm.  Omega mappings below are written inline from the definition (Hz
# form — the 2π's cancel) — independent of the engine's band_map_omega.
# ---------------------------------------------------------------------------

def _band_omega(f, f1, f2, response):
    """Omega(s) at real frequencies, inline from the definition (Hz form)."""
    f0sq = f1 * f2
    if response == "bandpass":
        return (f * f - f0sq) / ((f2 - f1) * f)
    return (f2 - f1) * f / (f0sq - f * f)


def _band_omega_s(s, f1, f2, response):
    """Omega(s) at complex s (rad/s), inline: (s²+w0²)/(B·s) BP, its
    reciprocal-form B·s/(s²+w0²) BS — the s-domain definition the band
    transform implements element-wise."""
    w1, w2 = 2.0 * math.pi * f1, 2.0 * math.pi * f2
    b, w0sq = w2 - w1, w1 * w2
    if response == "bandpass":
        return (s * s + w0sq) / (b * s)
    return b * s / (s * s + w0sq)


def _cheb_t2(n: int, x: np.ndarray) -> np.ndarray:
    """T_n(x)² by the three-term recurrence — independent of chebval and of
    the engine's cos/cosh spec form."""
    t_prev = np.ones_like(x)           # T_0 = 1
    t = x.copy()                       # T_1 = x
    for _ in range(2, n + 1):
        t_prev, t = t, 2.0 * x * t - t_prev
    return t ** 2


def _band_target_db(lad, f, response, r0):
    """The band spec in dB from the definition 1/(1+eps²T_N(Omega)²) with
    T_N by recurrence in-band / cosh out-of-band, + 20log10(r0) for the
    current side; BS-f0 singularity and non-finite pairs masked (verify's
    rule).  Returns (target_db, mask)."""
    eps = _chebyshev1_eps(lad.rp_db)
    om = _band_omega(f, lad.f1, lad.f2, response)
    aom = np.abs(om)
    # T_N(Omega)^2 — even in Omega for every N, so the signed mapping is safe
    t2 = np.empty_like(aom)
    inside = aom <= 1.0
    t2[inside] = _cheb_t2(lad.order, aom[inside])
    x = lad.order * np.arccosh(aom[~inside])
    t2[~inside] = np.cosh(x) ** 2          # |Omega| <= 1e3 here: no overflow
    tgt = -10.0 * np.log10(1.0 + eps ** 2 * t2)
    if lad.side == "current":
        tgt = tgt + 20.0 * math.log10(r0)
    got = lad.transfer_db(f)
    mask = ~np.isfinite(got) & ~np.isfinite(tgt)
    if response == "bandstop":
        mask |= np.abs(f - lad.f0) <= 1e-11 * lad.f0
    return tgt, mask


def test_chebyshev_band_hand_pins():
    """N=1 (the single prototype arm IS eps) and N=3 denormalized at
    (50 ohm, 900-1100 Hz), recomputed in-test from the INDEPENDENT spectral
    factor through the band formulas — no shared code with the engine."""
    r0, f1, f2, rp = 50.0, 900.0, 1100.0, 0.5
    eps = math.sqrt(10.0 ** (rp / 10.0) - 1.0)
    w1, w2 = 2 * math.pi * f1, 2 * math.pi * f2
    b, w0sq = w2 - w1, w1 * w2
    # N=1: one series arm (load) -> BP: series L'-C'; BS: tank Lp||Cp
    bp1 = st_bandpass(1, r0, f1, f2, "load", "chebyshev1", rp)
    assert [e.kind for e in bp1.elements] == ["L_series", "C_series"]
    assert bp1.elements[0].value == pytest.approx(eps * r0 / b, rel=1e-12)
    assert bp1.elements[1].value == pytest.approx(b / (eps * r0 * w0sq),
                                                  rel=1e-12)
    bs1 = st_bandstop(1, r0, f1, f2, "load", "chebyshev1", rp)
    assert bs1.elements[0].kind == "LpCp_series"
    assert bs1.elements[0].value == pytest.approx(eps * r0 * b / w0sq,
                                                  rel=1e-12)
    assert bs1.elements[0].value2 == pytest.approx(1.0 / (eps * r0 * b),
                                                   rel=1e-12)
    # N=3 load: g from the independent P, arms mapped by the band formulas
    g_ind, kinds_ind = _cheb_g_independent(3, rp, "load")
    assert kinds_ind == ["series", "shunt", "series"]
    want_bp, want_bs = [], []
    for gv, k in zip(g_ind, kinds_ind):
        if k == "series":
            want_bp += [gv * r0 / b, b / (gv * r0 * w0sq)]
            want_bs += [gv * r0 * b / w0sq, 1.0 / (gv * r0 * b)]
        else:
            want_bp += [b * r0 / (gv * w0sq), gv / (r0 * b)]
            want_bs += [r0 / (gv * b), gv * b / (r0 * w0sq)]
    bp3 = st_bandpass(3, r0, f1, f2, "load", "chebyshev1", rp)
    got_bp = [e.value for e in bp3.elements]
    assert got_bp == pytest.approx(want_bp, rel=1e-9)
    # the CLI-pinned values (probe anchors, digit-for-digit)
    assert got_bp[0] == pytest.approx(0.053575, rel=1e-4)   # 53.575 mH
    assert got_bp[1] == pytest.approx(477.577e-9, rel=1e-4)
    assert got_bp[2] == pytest.approx(1.2365e-3, rel=1e-4)
    assert got_bp[3] == pytest.approx(20.6925e-6, rel=1e-4)
    assert got_bp[4] == pytest.approx(0.031757, rel=1e-4)
    assert got_bp[5] == pytest.approx(805.686e-9, rel=1e-4)
    bs3 = st_bandstop(3, r0, f1, f2, "load", "chebyshev1", rp)
    got_bs = []
    for e in bs3.elements:
        got_bs += [e.value, e.value2]
    assert got_bs == pytest.approx(want_bs, rel=1e-9)


def test_chebyshev_band_exact_spec_all_sides():
    """BP/BS x all sides x N in {1, 3, 5} x rp in {0.1, 0.5, 3}: the ABCD
    re-analysis matches 1/(1+eps²T_N(Omega)²) built from the DEFINITION
    (chebval in-band, cosh out) — not the engine's spec helper."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    f = np.geomspace(f1 / 100.0, f2 * 100.0, 4001)
    for rp_db in (0.1, 0.5, 3.0):
        for n in (1, 3, 5):
            for side in ("load", "source", "current"):
                for response in ("bandpass", "bandstop"):
                    ctor = st_bandpass if response == "bandpass" else st_bandstop
                    lad = ctor(n, r0, f1, f2, side, "chebyshev1", rp_db)
                    tgt, mask = _band_target_db(lad, f, response, r0)
                    got = lad.transfer_db(f)
                    diff = np.abs(got - tgt)
                    diff[mask] = 0.0
                    err = float(np.max(diff))
                    assert err <= 1e-9, (side, response, n, rp_db, err)
                    assert lad.verify() <= 1e-9


def test_chebyshev_band_grid_free_identity():
    """H(s) = 1/P(Omega(s)) and Z_t = r0/P(Omega(s)) at random complex s,
    Omega written inline from the s-domain definition, P cross-built via
    np.roots spectral factorization."""
    rng = np.random.default_rng(11)
    r0, f1, f2, wc_ref = 50.0, 900.0, 1100.0, 2 * math.pi * 994.987
    for n in (1, 3, 5):
        for rp_db in (0.5, 3.0):
            P = _cheb_P_independent(n, rp_db)
            for response in ("bandpass", "bandstop"):
                ctor = (st_bandpass if response == "bandpass"
                        else st_bandstop)
                for side in ("load", "source", "current"):
                    lad = ctor(n, r0, f1, f2, side, "chebyshev1", rp_db)
                    for _ in range(25):
                        s = complex(rng.uniform(-8, 8) * wc_ref,
                                    rng.uniform(0.5, 40.0) * wc_ref)
                        om = _band_omega_s(s, f1, f2, response)
                        want = 1.0 / np.polyval(P[::-1], om)
                        if side == "current":
                            got = complex(lad.transfer_zt(s).item()) / r0
                        else:
                            got = complex(lad.transfer(s).item())
                        assert abs(got - want) / max(abs(want), 1e-300) < 1e-7


def test_chebyshev_band_edge_anchors():
    """|Omega| = 1 at both edges for every N -> T_N(±1)² = 1 -> the metric
    is exactly −rp dB (voltage-driven) / 20log10(r0) − rp dB-ohm (current),
    both responses, all sides."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    for rp_db in (0.5, 3.0):
        for n in (3, 5):
            for response in ("bandpass", "bandstop"):
                ctor = (st_bandpass if response == "bandpass"
                        else st_bandstop)
                for side in ("load", "source", "current"):
                    lad = ctor(n, r0, f1, f2, side, "chebyshev1", rp_db)
                    edge = lad.transfer_db(np.array([f1, f2]))
                    if side == "current":
                        want = 20.0 * math.log10(r0) - rp_db
                    else:
                        want = -rp_db
                    assert edge == pytest.approx([want, want], abs=1e-12)


def test_chebyshev_band_cross_identities():
    """The side identities carry over to bands: Z_t(current) = r0·H(load)
    (the J-dual reads the same P(Omega)), H(source) = H(load), and the band
    g-tables ARE the LP ones (no separate band synthesis)."""
    rng = np.random.default_rng(13)
    r0, f1, f2, wc_ref = 50.0, 900.0, 1100.0, 2 * math.pi * 995.0
    n, rp_db = 5, 0.5
    for response in ("bandpass", "bandstop"):
        ctor = (st_bandpass if response == "bandpass" else st_bandstop)
        load = ctor(n, r0, f1, f2, "load", "chebyshev1", rp_db)
        src = ctor(n, r0, f1, f2, "source", "chebyshev1", rp_db)
        cur = ctor(n, r0, f1, f2, "current", "chebyshev1", rp_db)
        # the band ladder IS the transform of the SAME LP g-table — checked
        # through the public API against hand-written band formulas
        g_lp = st_lowpass_g(n, "load", "chebyshev1", rp_db)
        w1, w2 = 2 * math.pi * f1, 2 * math.pi * f2
        b_, w0sq = w2 - w1, w1 * w2
        if response == "bandpass":
            want = []
            for i, gv in enumerate(g_lp):
                if i % 2 == 0:      # load side: series-first arms
                    want += [gv * r0 / b_, b_ / (gv * r0 * w0sq)]
                else:
                    want += [b_ * r0 / (gv * w0sq), gv / (r0 * b_)]
            got = [e.value for e in load.elements]
            assert got == pytest.approx(want, rel=1e-12)
        for _ in range(30):
            s = complex(rng.uniform(-6, 6) * wc_ref,
                        rng.uniform(0.5, 25.0) * wc_ref)
            h_load = complex(load.transfer(s).item())
            h_src = complex(src.transfer(s).item())
            zt = complex(cur.transfer_zt(s).item())
            assert abs(h_src - h_load) / abs(h_load) < 1e-12
            assert abs(zt - r0 * h_load) / abs(r0 * h_load) < 1e-12


def test_chebyshev_band_dc_theorem_even_order():
    """Even prototype order + band: refused at synthesis AND class level,
    and the theorem's numbers are pinned — the even-N ladder from the raw
    Cauer fraction realizes the band spec shifted up by exactly rp dB
    (BP: edges at 0 dB instead of −rp; BS: |H(0)| = 1 where the spec
    demands 1/sqrt(1+eps²))."""
    r0, f1, f2, rp = 50.0, 900.0, 1100.0, 0.5
    eps = _chebyshev1_eps(rp)
    for n in (2, 4):
        with pytest.raises(ValueError, match="ODD order only"):
            st_bandpass(n, r0, f1, f2, "load", "chebyshev1", rp)
        with pytest.raises(ValueError, match="DC theorem"):
            st_bandstop(n, r0, f1, f2, "current", "chebyshev1", rp)
    # class-level enforcement: even-order BP elements in an STBandLadder
    def _cheb_P_even(nn, eps_):
        beta = math.asinh(1.0 / eps_) / nn
        k = np.arange(1, nn + 1)
        theta = (2 * k - 1) * np.pi / (2 * nn)
        roots = (-np.sinh(beta) * np.sin(theta)
                 + 1j * np.cosh(beta) * np.cos(theta))
        P = np.real(np.poly(roots)[::-1])
        return P / P[0]
    P4 = _cheb_P_even(4, eps)
    g4, kinds4 = _cauer_g_values(4, "load", P4)
    els = [LCElement("L_series" if k == "series" else "C_shunt",
                     gv * r0 if k == "series" else gv / r0)
           for k, gv in zip(kinds4, g4)]
    proto = LCLadder(els, 0.0, r0, 1.0 / (2 * math.pi), 4, "lowpass")
    from filterbench.lc_band import band_transform
    band_els = band_transform(proto, f1, f2, "bandpass").elements
    with pytest.raises(ValueError, match="ODD order only"):
        STBandLadder(list(band_els), "load", r0, (f1, f2), 4, "bandpass",
                     approx="chebyshev1", rp_db=rp)
    # the realized response of the refused ladder: exact + rp dB everywhere
    raw = LCLadder(list(band_els), 0.0, r0, math.sqrt(f1 * f2), 8,
                   "bandpass", band=(f1, f2))
    f = np.geomspace(f1 / 100.0, f2 * 100.0, 4001)
    got_db = 20.0 * np.log10(np.abs(ladder_transfer(raw, 2j * math.pi * f)))
    om = _band_omega(f, f1, f2, "bandpass")
    exact = _chebyshev_spec_db(4, eps, om)
    shift = 10.0 * math.log10(1.0 + eps ** 2)      # = rp dB
    assert np.max(np.abs(got_db - (exact + shift))) <= 1e-9
    assert np.max(np.abs(got_db - exact)) > shift / 2.0
    # BP edges at 0 dB (not −rp): T_N(±1)² = 1 for every N
    edge = 20.0 * np.log10(np.abs(
        ladder_transfer(raw, 2j * math.pi * np.array([f1, f2]))))
    assert edge == pytest.approx([0.0, 0.0], abs=1e-12)
    # BS even-N: |H(0)| = 1 (ladder-forced) vs spec 1/sqrt(1+eps²)
    bs_els = band_transform(proto, f1, f2, "bandstop").elements
    raw_bs = LCLadder(list(bs_els), 0.0, r0, math.sqrt(f1 * f2), 4,
                      "bandstop", band=(f1, f2))
    h0 = abs(ladder_transfer(raw_bs, np.array([1e-13j]))[0])
    assert h0 == pytest.approx(1.0, abs=1e-12)
    # the demanded DC value: 1/sqrt(1+eps²) = 10^(−rp/20) — the ladder
    # cannot reach it (ABCD(0) = I forces h0 = 1)
    demanded = 10.0 ** (-rp / 20.0)
    assert demanded == pytest.approx(1.0 / math.sqrt(1.0 + eps ** 2),
                                     abs=1e-15)
    assert abs(h0 - demanded) > 1e-3


def test_chebyshev_band_order_cap():
    """Odd N ≤ 33 verified on bands (measured worst 2.2e-4 dB-ohm at N=33);
    N=35 refused with the measured numbers."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    for rp_db in (0.5, 3.0):
        for side in ("load", "current"):
            bp = st_bandpass(17, r0, f1, f2, side, "chebyshev1", rp_db)
            bs = st_bandstop(17, r0, f1, f2, side, "chebyshev1", rp_db)
            assert bp.verify() <= 1e-8
            assert bs.verify() <= 1e-8
            bp = st_bandpass(33, r0, f1, f2, side, "chebyshev1", rp_db)
            bs = st_bandstop(33, r0, f1, f2, side, "chebyshev1", rp_db)
            assert bp.verify() <= 1.1e-3
            assert bs.verify() <= 1.1e-3
    with pytest.raises(ValueError, match=r"verified for odd order ≤ 33"):
        st_bandpass(35, r0, f1, f2, "load", "chebyshev1", 0.5)


def test_chebyshev_band_structural_gates():
    """Arm patterns per side (family-independent — the parity structure is
    the prototype's), HP-free (bands have no dual), resonators at f0."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    bp = st_bandpass(3, r0, f1, f2, "load", "chebyshev1", 0.5)
    assert [e.kind for e in bp.elements] == [
        "L_series", "C_series", "L_shunt", "C_shunt",
        "L_series", "C_series"]
    bs_src = st_bandstop(3, r0, f1, f2, "source", "chebyshev1", 0.5)
    # odd prototype order -> source side starts shunt (ends shunt rule)
    assert [e.kind for e in bs_src.elements] == [
        "LsCs_shunt", "LpCp_series", "LsCs_shunt"]
    bp_cur = st_bandpass(3, r0, f1, f2, "current", "chebyshev1", 0.5)
    assert [e.kind for e in bp_cur.elements][:2] == ["L_shunt", "C_shunt"]
    # even prototype order on the source side starts series (Butterworth
    # gate, family-independent) — checked via the shipped butterworth path
    bs_src4 = st_bandstop(4, r0, f1, f2, "source")
    assert bs_src4.elements[0].kind == "LpCp_series"
    # hand-edited ladder breaking L·C·w0² = 1 is not the synthesis
    els = list(bp.elements)
    els[1] = LCElement("C_series", els[1].value * 1.01)
    with pytest.raises(ValueError, match="ring at f0"):
        STBandLadder(els, "load", r0, (f1, f2), 3, "bandpass",
                     approx="chebyshev1", rp_db=0.5)


def test_chebyshev_band_verify_rejects_tampered():
    """Resonance-preserving tamper (L ×1.01, C ÷1.01 on one BP pair — the
    structural gate passes) breaks the Chebyshev re-analysis."""
    r0, f1, f2 = 50.0, 900.0, 1100.0
    lad = st_bandpass(3, r0, f1, f2, "load", "chebyshev1", 0.5)
    els = list(lad.elements)
    els[0] = LCElement("L_series", els[0].value * 1.01)
    els[1] = LCElement("C_series", els[1].value / 1.01)
    tampered = STBandLadder(els, "load", r0, (f1, f2), 3, "bandpass",
                            approx="chebyshev1", rp_db=0.5)
    f = np.geomspace(f1 / 100.0, f2 * 100.0, 4001)
    with pytest.raises(STSynthesisError):
        tampered.verify(f)


def test_chebyshev_band_describe():
    text = st_bandpass(3, 50.0, 900.0, 1100.0, "load", "chebyshev1",
                       0.5).describe()
    assert "Chebyshev-I (rp = 0.5 dB) bandpass LC ladder" in text
    assert "prototype N=3 (realized order 6)" in text
    assert "R_S = 0 (shorted — ideal voltage source)" in text
    text_c = st_bandstop(3, 600.0, 900.0, 1100.0, "current", "chebyshev1",
                         1.0).describe()
    assert "Chebyshev-I (rp = 1 dB) bandstop LC ladder" in text_c
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in text_c
    # the Butterworth describe is unchanged
    assert st_bandpass(3, 50.0, 900.0, 1100.0, "load").describe().startswith(
        "Butterworth bandpass LC ladder")


def test_cli_chebyshev_st_bandpass_load(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--lc", "--st", "load", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Chebyshev-I (rp = 0.5 dB) bandpass LC ladder" in out
    assert "L = 53.575 mH" in out
    assert "C = 477.577 nF" in out
    assert "L = 1.2365 mH" in out
    assert "C = 20.6925 µF" in out
    assert "L = 31.757 mH" in out
    assert "C = 805.686 nF" in out
    assert "1/(1+eps^2·T_N(Omega)^2)" in out
    assert "band edges: -0.500 / -0.500 dB = −0.5" in out
    assert "verified:" in out


def test_cli_chebyshev_st_bandstop_current(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "bandstop",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--lc", "--st", "current", "--r0", "600"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "|Z_t| = |V_out/I_src| (dB-ohm)" in out
    assert ("band edges: 55.063 / 55.063 dB-ohm = "
            "20·log10(r0) − 0.5") in out
    assert "verified:" in out


def test_cli_chebyshev_band_cap_refused(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "bandstop",
               "--order", "35", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--lc", "--st", "load", "--r0", "50"])
    assert rc == 2
    assert r"verified for odd order ≤ 33" in capsys.readouterr().err


def test_cli_chebyshev_band_refuses_undefined_tools(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "bandpass",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--lc", "--st", "load", "--lc-mc", "200",
               "--r0", "50"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "not defined" in err

# ---------------------------------------------------------------------------
# ST all-pole families: Bessel / Gaussian / Legendre
# ---------------------------------------------------------------------------

_ALLPOLE = (("bessel", 21), ("gaussian", 19), ("legendre", 25))
# measured worst full-range fidelity (dB) per family, with the pin above it
_ALLPOLE_PIN = {"bessel": 1e-10, "gaussian": 1e-11, "legendre": 1e-6}


@pytest.mark.parametrize("fam,cap", _ALLPOLE)
def test_allpole_full_range_fidelity(fam, cap):
    """Every order up to the measured ceiling, all three sides, LP and HP:
    synthesis + self-verification across the whole verified range.  Worst
    measured: Bessel 7.4e-12 dB, Gaussian 4.9e-13, Legendre 8.0e-8."""
    worst = 0.0
    for n in range(1, cap + 1):
        for resp, fn in (("lowpass", st_lowpass), ("highpass", st_highpass)):
            for side in ("load", "source", "current"):
                lad = fn(n, 50.0, 1e3, side, approx=fam)
                assert len(lad.elements) == n, (fam, n, side)
                worst = max(worst, lad.verify())
    assert worst < _ALLPOLE_PIN[fam], (fam, worst)


@pytest.mark.parametrize("fam,cap", _ALLPOLE)
def test_allpole_mirror_identity(fam, cap):
    """g_source == reverse(g_load): the Cauer mirror theorem is
    family-agnostic (Z_in = 1/Z_out for the same characteristic
    polynomial)."""
    for n in range(1, cap + 1):
        gl = st_lowpass_g(n, "load", approx=fam)
        gs = st_lowpass_g(n, "source", approx=fam)
        assert gs == pytest.approx(gl[::-1], abs=1e-11), (fam, n)


@pytest.mark.parametrize("fam,cap", _ALLPOLE)
def test_allpole_char_poly(fam, cap):
    """The family characteristic polynomial: ascending, P(0) = 1, real
    coefficients.  Low orders: its roots are exactly the core family poles
    (the coefficient->root round trip is Wilkinson-ill-conditioned at high
    order — measured 2.4e-5 at gaussian n=19 — so the root check lives
    where it is well-conditioned).  Every order: the expanded coefficients
    reproduce the root-product spectral identity |P(jx)|^2 =
    prod(1 + x^2/p_k^2) on a grid — measured worst deviation Bessel 4.8e-12,
    Gaussian 4.2e-13, Legendre 6.9e-9 dB (the Legendre coefficients span
    ~1e8 at n=25, which is the scale the identity inherits)."""
    for n in (1, 2, 3, 5, 8, 13, cap):
        P = _st_char_poly(fam, n, None)
        assert np.isrealobj(P)
        # P(0) = 1 is the DC theorem's algebraic face: |H(0)| = 1 for the
        # lossless ladder at DC, every order, no parity constraint
        assert P[0] == pytest.approx(1.0, abs=1e-12), (fam, n)
        poles = _st_family_poles(fam, n)
        if n <= 8:
            got = np.sort_complex(np.roots(P[::-1]))
            want = np.sort_complex(poles)
            scale = max(1.0, float(np.max(np.abs(want))))
            assert np.max(np.abs(got - want)) < 1e-8 * scale, (fam, n)
        x = np.logspace(-2.0, 2.0, 40)
        via_coef = -10.0 * np.log10(np.abs(np.polyval(P[::-1], 1j * x)) ** 2)
        np.testing.assert_allclose(
            via_coef, _allpole_spec_db(poles, x), atol=1e-6,
            err_msg=f"{fam} n={n}: coefficients vs root product")


def test_allpole_spec_db_reproduces_butterworth_closed_form():
    """The root-product target is the strict generalization of the closed
    forms: fed the Butterworth poles it reproduces −10·log10(1 + x^2N)
    (independent identity check of the helper itself)."""
    for n in (1, 2, 3, 5, 8):
        # Butterworth poles: exp(j·pi·(2k+n−1)/(2n)), k = 1..n (LHP half)
        poles = np.exp(1j * np.pi * (2 * np.arange(1, n + 1) + n - 1)
                       / (2 * n))
        x = np.logspace(-2.0, 2.0, 50)
        got = _allpole_spec_db(poles, x)
        want = -10.0 * np.log10(1.0 + x ** (2 * n))
        np.testing.assert_allclose(got, want, atol=1e-10)
    # even-function in x (the target depends on x^2 only)
    x = np.array([0.5, 2.0, 7.0])
    poles = np.exp(1j * np.pi * (2 * np.arange(1, 4) + 2) / 6.0)
    np.testing.assert_allclose(_allpole_spec_db(poles, x),
                               _allpole_spec_db(poles, -x), atol=0, rtol=0)


@pytest.mark.parametrize("fam,cap", _ALLPOLE)
def test_allpole_grid_free_identity(fam, cap):
    """The whole synthesis claim in one line per side, at random complex s:
    Z_t(current) = r0/P(x) and H(load) = 1/P(x), with x = s/wc (lowpass) or
    wc/s (highpass) and P the family characteristic polynomial.  Measured
    worst relative error 6e-15 across the sampled orders."""
    rng = np.random.default_rng(7)
    r0, fc = 600.0, 2500.0
    wc = 2.0 * math.pi * fc
    for n in (2, 3, 5, 8, 13):
        if n > cap:
            continue
        P = _st_char_poly(fam, n, None)[::-1]  # descending for np.polyval
        for resp in ("lowpass", "highpass"):
            fn = st_lowpass if resp == "lowpass" else st_highpass
            cur = fn(n, r0, fc, "current", approx=fam)
            volt = fn(n, r0, fc, "load", approx=fam)
            for _ in range(12):
                sn = complex(rng.uniform(-4.0, 4.0), rng.uniform(0.5, 20.0))
                s = sn * wc
                x = sn if resp == "lowpass" else 1.0 / sn
                want = 1.0 / np.polyval(P, x)
                zt = complex(cur.transfer_zt(s).item())
                h = complex(volt.transfer(s).item())
                assert abs(zt - r0 * want) / abs(r0 * want) < 1e-10, (fam, n, resp)
                assert abs(h - want) / abs(want) < 1e-10, (fam, n, resp)


@pytest.mark.parametrize("fam,cap", _ALLPOLE)
def test_allpole_band_legs(fam, cap):
    """BP/BS band legs: the band transform of the family prototype — same
    g-tables, realized order 2n, resonators at f0, verify against the
    composed band spec on all three sides."""
    n = min(3, cap)
    w0sq = (2 * math.pi * 900.0) * (2 * math.pi * 1100.0)
    for response, ctor in (("bandpass", st_bandpass),
                           ("bandstop", st_bandstop)):
        for side in ("load", "source", "current"):
            lad = ctor(n, 50.0, 900.0, 1100.0, side, approx=fam)
            assert lad.realized_order == 2 * n
            assert "singly-terminated" in lad.describe()
            lad.verify()
            if response == "bandpass":
                prods = [lad.elements[i].value * lad.elements[i + 1].value
                         for i in range(0, len(lad.elements), 2)]
            else:
                prods = [e.value * e.value2 for e in lad.elements]
            for p in prods:
                assert p * w0sq == pytest.approx(1.0, abs=1e-12), (fam, n)


@pytest.mark.parametrize("fam,cap", _ALLPOLE)
def test_allpole_current_table_shared(fam, cap):
    """The current side shares the load g-table (J-duality): the
    transimpedance requirement C + D reads off the *same* continued
    fraction — identical g-values, kinds dualized in place."""
    for n in (1, 2, 3, 5, 8):
        if n > cap:
            continue
        poly = _st_char_poly(fam, n, None)
        gl, kl = _cauer_g_values(n, "load", poly)
        gc, kc = _cauer_g_values(n, "current", poly)
        assert gc == pytest.approx(gl, abs=1e-12), (fam, n)
        assert kc == ["shunt" if k == "series" else "series" for k in kl], \
            (fam, n)


@pytest.mark.parametrize("fam,over,phrase", [
    ("bessel", 27, "mis-terminates"),
    ("gaussian", 26, "mis-terminates"),
    ("legendre", 27, "branch-cut")])
def test_allpole_cap_refusal(fam, over, phrase):
    """Orders beyond the measured ceiling are refused by name, before any
    synthesis; orders 23 (Bessel) and 21 (Gaussian) now synthesize cleanly."""
    with pytest.raises(ValueError) as excinfo:
        st_lowpass(over, 50.0, 1e3, "load", approx=fam)
    msg = str(excinfo.value)
    assert phrase in msg and fam in msg.lower()


def test_allpole_lifted_cauer_orders_verify():
    """Exact-parity Cauer-I lifts the old Bessel n=23 / Gaussian n=21 walls."""
    f = np.logspace(1, 5, 1000)
    assert st_lowpass(23, 50.0, 1e3, "load", approx="bessel").verify(f) < 1e-6
    assert st_lowpass(21, 50.0, 1e3, "load", approx="gaussian").verify(f) < 1e-6


def test_allpole_rp_db_refused():
    """rp_db is Chebyshev-I's ripple — passing it to another family is an
    error, never a silent ignore (the spec default 0.5 would otherwise
    masquerade as meaningful)."""
    for fam in ("bessel", "gaussian", "legendre"):
        with pytest.raises(ValueError, match="Chebyshev-I ripple"):
            st_lowpass(3, 50.0, 1e3, "load", approx=fam, rp_db=0.5)
        with pytest.raises(ValueError, match="Chebyshev-I ripple"):
            st_bandpass(3, 50.0, 900.0, 1100.0, "load",
                        approx=fam, rp_db=0.1)


def test_allpole_describe():
    for fam, label in (("bessel", "Bessel"), ("gaussian", "Gaussian"),
                       ("legendre", "Legendre")):
        lad = st_lowpass(5, 50.0, 1e3, "load", approx=fam)
        d = lad.describe()
        assert d.startswith(f"{label} lowpass LC ladder")
        assert "singly-terminated" in d and "N=5" in d


@pytest.mark.parametrize("fam,order", [("bessel", "5"), ("gaussian", "4"),
                                       ("legendre", "5")])
def test_cli_allpole_st_lowpass(fam, order, capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", fam, "--type", "lowpass",
               "--order", order, "--cutoff", "1000", "--r0", "50",
               "--lc", "--st", "load"])
    out = capsys.readouterr().out
    assert rc == 0
    assert fam.capitalize() in out
    assert "verified: ABCD" in out          # not a substring of "unverified"
    assert "not implemented" not in out


@pytest.mark.parametrize("fam,order", [("bessel", "5"), ("gaussian", "4"),
                                       ("legendre", "5")])
def test_cli_allpole_st_highpass_current(fam, order, capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", fam, "--type", "highpass",
               "--order", order, "--cutoff", "1000", "--r0", "50",
               "--lc", "--st", "current"])
    out = capsys.readouterr().out
    assert rc == 0
    assert fam.capitalize() in out
    assert "dB-ohm" in out and "verified: ABCD" in out


def test_cli_allpole_st_bandpass_gaussian(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "gaussian", "--type", "bandpass",
               "--order", "4", "--cutoff", "900", "--cutoff2", "1100",
               "--r0", "50", "--lc", "--st", "source"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Gaussian" in out and "realized order 8" in out
    assert "verified: ABCD" in out


def test_cli_allpole_st_bandstop_bessel(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "bessel", "--type", "bandstop",
               "--order", "3", "--cutoff", "900", "--cutoff2", "1100",
               "--r0", "50", "--lc", "--st", "current"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Bessel" in out and "realized order 6" in out
    assert "dB-ohm" in out and "verified: ABCD" in out


@pytest.mark.parametrize("fam,order,phrase", [
    ("bessel", "27", "mis-terminates"),
    ("gaussian", "26", "mis-terminates"),
    ("legendre", "27", "branch-cut")])
def test_cli_allpole_cap_refused(fam, order, phrase, capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", fam, "--type", "lowpass",
               "--order", order, "--cutoff", "1000", "--r0", "50",
               "--lc", "--st", "load"])
    assert rc == 2
    err = capsys.readouterr().err
    assert phrase in err and f"<= {order}" not in err  # refusal, not acceptance


def test_cli_allpole_auto_order_legendre(capsys):
    """auto-order is defined for Legendre (stopband-driven) — it flows
    through the ST gate and synthesizes."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "legendre", "--type", "lowpass",
               "--order", "auto", "--cutoff", "1000", "--fstop", "3000",
               "--rs", "40", "--r0", "50", "--lc", "--st", "load"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Legendre" in out and "verified: ABCD" in out


def test_cli_allpole_auto_order_bessel_refused(capsys):
    """auto-order stays undefined for Bessel (delay-driven order — the
    named refusal predates and outlives the ST wiring)."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "bessel", "--type", "lowpass",
               "--order", "auto", "--cutoff", "1000", "--fstop", "3000",
               "--rs", "40", "--r0", "50", "--lc", "--st", "load"])
    assert rc == 2
    err = capsys.readouterr().err
    assert "delay" in err and "auto-order" in err
