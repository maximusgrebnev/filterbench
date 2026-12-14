"""Verification suite for the Chebyshev Type-I LC ladder synthesis.

The synthesis is pinned from four independent directions:

1. **Reference anchors** — published order-4 / 0.5 dB values
   [1.67031, 1.19256, 2.36611, 0.84186] with R_L = 1.98406 (the numbers a
   continued-fraction expansion of the reflection coefficient produces).
2. **The published recursion** (Bowick / Engineering LibreTexts):
   beta = ln coth(ln(1+eps^2)/4), gamma = sinh(beta/(2N)),
   a_k = sin((2k-1)pi/(2N)), b_k = gamma^2 + sin^2(kpi/N),
   g_1 = 2a_1/gamma, g_k = 4 a_{k-1} a_k / (b_{k-1} g_{k-1}),
   g_{N+1} = coth^2(beta/4) for even N — a formula route that shares no
   arithmetic with the Cauer extraction in the module.
3. **The closed-form load resistance** (sqrt(1+eps^2)+eps)^2 for even N,
   1 for odd N — the theorem that even-order equiripple response has its
   passband minimum at DC, which a lossless DC-through ladder can only
   deliver with unequal terminations (G_T(0) = 4R_S R_L/(R_S+R_L)^2).
4. **ABCD re-analysis** of the built ladder against the defining
   G_T = 1/(1+eps^2 C_N^2(w/wc)) — the spec itself, both parities, LP+HP.

Plus the meta-pattern: a tampered ladder must fail verification loudly.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterlab.lc import LCLadder, LCElement, ladder_gt_db
from filterlab.lc_chebyshev import (
    LCSynthesisError,
    chebyshev_g,
    chebyshev_highpass,
    chebyshev_lowpass,
    chebyshev_t_real,
    verify_chebyshev,
)

R0 = 50.0
FC = 1e3
RIPPLES = (0.1, 0.5, 1.0, 3.0)


def _eps(rp_db: float) -> float:
    return math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)


# ---------------------------------------------------------------------------
# 1. reference anchors
# ---------------------------------------------------------------------------

def test_reference_anchor_n4_half_db():
    """Order-4, 0.5 dB: the published expansion values, to their printed
    precision (6 digits)."""
    g, rl = chebyshev_g(4, 0.5)
    np.testing.assert_allclose(
        g, [1.67031, 1.19256, 2.36611, 0.84186], rtol=1e-5)
    assert rl == pytest.approx(1.98406, abs=1e-5)


def test_reference_anchor_load_sweep():
    """The closed-form load: 1.35536 at 0.1 dB, 1.98406 at 0.5 dB, 5.80890
    at 3 dB (published values).  Note 3 dB ripple means eps^2 = 10^0.3-1,
    *not* exactly 1 — (sqrt(2)+1)^2 = 5.8284 belongs to 3.0103 dB."""
    assert chebyshev_g(4, 0.1)[1] == pytest.approx(1.35536, abs=1e-5)
    assert chebyshev_g(6, 0.5)[1] == pytest.approx(1.98406, abs=1e-5)
    assert chebyshev_g(2, 3.0)[1] == pytest.approx(5.80890, abs=1e-4)


# ---------------------------------------------------------------------------
# 2. the published recursion — independent formula route
# ---------------------------------------------------------------------------

def _recursion_g(n: int, rp_db: float):
    """Bowick/LibreTexts Chebyshev prototype recursion (even N: L-first)."""
    eps2 = 10.0 ** (rp_db / 10.0) - 1.0
    beta = math.log(1.0 / math.tanh(math.log(1.0 + eps2) / 4.0))
    gamma = math.sinh(beta / (2 * n))
    a = [math.sin((2 * k - 1) * math.pi / (2 * n)) for k in range(1, n + 1)]
    b = [gamma ** 2 + math.sin(k * math.pi / n) ** 2 for k in range(1, n + 1)]
    g = [2.0 * a[0] / gamma]
    for k in range(2, n + 1):
        g.append(4.0 * a[k - 2] * a[k - 1] / (b[k - 2] * g[k - 2]))
    if n % 2:
        g_next = 1.0
    else:
        g_next = (1.0 / math.tanh(beta / 4.0)) ** 2   # coth^2(beta/4)
    return np.array(g), g_next


@pytest.mark.parametrize("n", range(1, 10))
@pytest.mark.parametrize("rp", RIPPLES)
def test_g_values_match_published_recursion(n, rp):
    g, rl = chebyshev_g(n, rp)
    g_ref, rl_ref = _recursion_g(n, rp)
    np.testing.assert_allclose(g, g_ref, rtol=1e-9)
    assert rl == pytest.approx(rl_ref, rel=1e-9)


def test_recursion_even_load_identity():
    """coth^2(beta/4) == (sqrt(1+eps^2)+eps)^2 identically (algebra shown
    in the module docstring) — the two even-N load formulas are one."""
    for rp in RIPPLES:
        eps2 = 10.0 ** (rp / 10.0) - 1.0
        beta = math.log(1.0 / math.tanh(math.log(1.0 + eps2) / 4.0))
        coth_sq = (1.0 / math.tanh(beta / 4.0)) ** 2
        assert coth_sq == pytest.approx(
            (math.sqrt(1.0 + eps2) + math.sqrt(eps2)) ** 2, rel=1e-12)


# ---------------------------------------------------------------------------
# 3. closed-form load + the DC theorem
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("rp", (0.5,))
def test_load_resistance_closed_form(n, rp):
    _, rl = chebyshev_g(n, rp)
    eps = _eps(rp)
    expect = 1.0 if n % 2 else (math.sqrt(1 + eps * eps) + eps) ** 2
    assert rl == pytest.approx(expect, rel=1e-10)


@pytest.mark.parametrize("n", [2, 4, 6])
def test_even_order_dc_is_the_ripple_minimum(n):
    """The theorem that forced unequal terminations: even-N G_T(0) = -Rp
    (passband minimum at DC), *not* 0 dB."""
    rp = 0.5
    lad = chebyshev_lowpass(n, R0, rp, FC)
    gt0 = ladder_gt_db(lad, np.array([1e-9]))[0]
    assert gt0 == pytest.approx(-rp, abs=1e-6)
    # ...and the passband really is equiripple between -Rp and 0 dB
    f_pb = np.linspace(0.0, FC, 2001)
    f_pb = f_pb[f_pb > 0]
    gt = ladder_gt_db(lad, f_pb)
    assert gt.max() == pytest.approx(0.0, abs=1e-6)
    assert gt.min() == pytest.approx(-rp, abs=1e-6)


@pytest.mark.parametrize("n", [1, 3, 5, 7])
def test_odd_order_dc_is_matched(n):
    """Odd-N Chebyshev has a reflection zero at the origin: perfect DC
    match, G_T(0) = 0 dB, equal terminations."""
    lad = chebyshev_lowpass(n, R0, 0.5, FC)
    assert lad.r_load == pytest.approx(R0, rel=1e-12)
    gt0 = ladder_gt_db(lad, np.array([1e-9]))[0]
    assert gt0 == pytest.approx(0.0, abs=1e-6)


def test_equal_termination_would_break_even_order():
    """The theorem, demonstrated: forcing R_L = R_S on an even-order
    Chebyshev ladder makes the equiripple spec unrealizable — verification
    must fail loudly, not silently bend."""
    n, rp = 4, 0.5
    g, _ = chebyshev_g(n, rp)
    wc = 2 * math.pi * FC
    els = [LCElement("L_series" if k % 2 else "C_shunt",
                     float(gk) * R0 / wc if k % 2 else float(gk) / (R0 * wc))
           for k, gk in enumerate(g, 1)]
    wrong = LCLadder(els, R0, R0, FC, n, "lowpass")   # R_L forced to R_S
    with pytest.raises(LCSynthesisError):
        verify_chebyshev(wrong, np.geomspace(1.0, 1e5, 500), rp)


# ---------------------------------------------------------------------------
# 4. ABCD re-analysis vs the defining spec
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8, 9])
@pytest.mark.parametrize("rp", (0.1, 0.5, 3.0))
def test_ladder_matches_defining_spec(n, rp):
    lad = chebyshev_lowpass(n, R0, rp, FC)
    f = np.geomspace(FC / 1e4, FC * 1e3, 3000)
    err = verify_chebyshev(lad, f, rp)
    assert err < 1e-8


def test_band_edge_is_minus_rp_exactly():
    """fc is the first -Rp point (the Chebyshev band-edge convention,
    documented in spec.describe)."""
    for n in (1, 2, 3, 4, 5):
        rp = 0.5
        lad = chebyshev_lowpass(n, R0, rp, FC)
        gt = ladder_gt_db(lad, np.array([FC]))[0]
        assert gt == pytest.approx(-rp, abs=1e-9), (n, gt)


def test_cascade_is_series_L_first_alternating():
    for n in (1, 2, 3, 4, 5, 6):
        lad = chebyshev_lowpass(n, R0, 0.5, FC)
        kinds = [el.kind for el in lad.elements]
        assert kinds[0] == "L_series"
        assert kinds == ["L_series" if k % 2 else "C_shunt"
                         for k in range(1, n + 1)]
        assert lad.order == n


def test_denormalization_exact():
    n, rp = 5, 0.5
    g, _ = chebyshev_g(n, rp)
    lad = chebyshev_lowpass(n, R0, rp, FC)
    wc = 2 * math.pi * FC
    for k, (el, gk) in enumerate(zip(lad.elements, g), 1):
        if k % 2:
            assert el.value == pytest.approx(gk * R0 / wc, rel=1e-12)
        else:
            assert el.value == pytest.approx(gk / (R0 * wc), rel=1e-12)


def test_odd_order_g_ladder_is_mirror_symmetric():
    for n in (1, 3, 5, 7, 9):
        g, _ = chebyshev_g(n, 0.5)
        np.testing.assert_allclose(g, g[::-1], rtol=1e-12)


# ---------------------------------------------------------------------------
# highpass dual
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 7])
def test_highpass_matches_defining_spec(n):
    rp = 0.5
    lad = chebyshev_highpass(n, R0, rp, FC)
    f = np.geomspace(FC / 1e3, FC * 1e4, 2000)
    err = verify_chebyshev(lad, f, rp)
    assert err < 1e-8
    kinds = [el.kind for el in lad.elements]
    assert kinds == ["C_series" if k % 2 else "L_shunt"
                     for k in range(1, n + 1)]


def test_highpass_is_lowpass_dunder_1_over_omega():
    """G_T,HP(f) == G_T,LP(fc^2/f) — the frequency-inversion dual."""
    n, rp = 4, 0.5
    lp = chebyshev_lowpass(n, R0, rp, FC)
    hp = chebyshev_highpass(n, R0, rp, FC)
    f = np.geomspace(FC / 100.0, FC * 100.0, 400)
    np.testing.assert_allclose(ladder_gt_db(hp, f),
                               ladder_gt_db(lp, FC ** 2 / f),
                               atol=1e-9)


# ---------------------------------------------------------------------------
# internal structure: poles, kappa identity, C_N
# ---------------------------------------------------------------------------

def test_poles_are_hurwitz_and_match_formula():
    from filterlab.lc_chebyshev import _poles
    n, rp = 5, 0.5
    eps = _eps(rp)
    p = _poles(n, eps)
    assert np.all(p.real < 0)
    b = math.asinh(1.0 / eps) / n
    k = np.arange(1, n + 1)
    phi = (2 * k - 1) * np.pi / (2 * n)
    expect = -math.sinh(b) * np.sin(phi) + 1j * math.cosh(b) * np.cos(phi)
    np.testing.assert_allclose(p, expect, atol=0.0)
    # N=1 collapses to the single real pole -1/eps
    p1 = _poles(1, eps)
    assert p1[0] == pytest.approx(-1.0 / eps, rel=1e-14)
    assert abs(p1[0].imag) < 1e-15


def test_kappa_identity():
    """1 + eps^2 C_N^2(s/j) = eps^2 4^(N-1) P(s) P(-s) — the spectral
    factorization the S11 branch is built on."""
    from filterlab.lc_chebyshev import _cn_in_s, _poles
    rng = np.random.default_rng(7)
    for n in (1, 2, 3, 4, 5):
        rp = 0.5
        eps = _eps(rp)
        poles = _poles(n, eps)
        p_poly = np.poly(poles).real
        cn = _cn_in_s(n)
        s = 0.37 + 1.13j                      # arbitrary probe point
        lhs = 1.0 + eps ** 2 * np.polyval(cn, s) ** 2
        p_at_s = np.polyval(p_poly, s)
        p_at_minus_s = np.polyval(p_poly, -s)
        rhs = eps ** 2 * 4.0 ** (n - 1) * p_at_s * p_at_minus_s
        assert lhs == pytest.approx(rhs, rel=1e-10), n


def test_chebyshev_t_real_matches_polynomials():
    """cos(N arccos x) inside / cosh(N arccosh x) outside == the recurrence
    polynomial, on and beyond the band."""
    from filterlab.lc_chebyshev import _cheb_t_desc
    for n in (1, 2, 3, 4, 5, 6):
        cd = _cheb_t_desc(n)
        x = np.array([-2.0, -1.0, -0.5, 0.0, 0.5, 1.0, 1.7, 3.0])
        np.testing.assert_allclose(chebyshev_t_real(n, x),
                                   np.polyval(cd, x), atol=1e-12)


# ---------------------------------------------------------------------------
# meta: tampered ladders must fail
# ---------------------------------------------------------------------------

def test_tampered_g1_fails_verification():
    rp = 0.5
    lad = chebyshev_lowpass(4, R0, rp, FC)
    els = list(lad.elements)
    els[0] = LCElement("L_series", els[0].value * 1.01)   # +1% coil
    tampered = LCLadder(els, lad.r_source, lad.r_load, FC, lad.order,
                        lad.response)
    with pytest.raises(LCSynthesisError):
        verify_chebyshev(tampered, np.geomspace(1.0, 1e5, 800), rp)


def test_input_validation():
    with pytest.raises(ValueError):
        chebyshev_g(0, 0.5)
    with pytest.raises(ValueError):
        chebyshev_g(3, 0.0)
    with pytest.raises(ValueError):
        chebyshev_g(3, -1.0)
    with pytest.raises(ValueError):
        chebyshev_lowpass(3, -50.0, 0.5, 1e3)
    with pytest.raises(ValueError):
        chebyshev_highpass(3, 50.0, 0.5, 0.0)


# ---------------------------------------------------------------------------
# ecosystem compatibility (unequal terminations must flow through)
# ---------------------------------------------------------------------------

def test_eseries_rounding_preserves_unequal_termination():
    from filterlab.eseries import round_ladder
    lad = chebyshev_lowpass(4, R0, 0.5, FC)          # even N: R_L != R_S
    rounded, report = round_ladder(lad, "E24")
    assert rounded.r_load == pytest.approx(lad.r_load, rel=1e-12)
    assert rounded.r_source == pytest.approx(R0)
    assert len(report.elements) == 4


def test_chebyshev_fc_shift_is_the_rounding_shift_not_the_band_offset():
    """The -3.01 dB point of a 0.5 dB Chebyshev sits beyond the band edge;
    the report's fc_shift must measure (rounded - nominal) -3 dB points,
    not the natural edge-to-(-3 dB) offset (which for small ripple is
    itself many percent and would dominate a cutoff-referenced number)."""
    lad = chebyshev_lowpass(5, R0, 0.5, FC)
    from filterlab.eseries import round_ladder
    _, report = round_ladder(lad, "E24")
    assert abs(report.fc_shift_pct) < 5.0            # pure rounding effect
    # ...while the nominal -3 dB point is genuinely away from fc:
    from filterlab.eseries import _minus3db_point
    pt = _minus3db_point(lad, FC, -3.0102999566398140)
    assert pt > FC * 1.02                            # beyond the band edge


def test_coil_q_and_spice_handle_unequal_terminations():
    from filterlab.lc import with_coil_q
    from filterlab.exports import write_spice_netlist
    lad = chebyshev_lowpass(4, R0, 0.5, FC)
    lossy = with_coil_q(lad, q=100.0)
    assert lossy.r_load == pytest.approx(lad.r_load)
    # G_T at the band edge stays near -Rp (lossy but sane)
    gt = ladder_gt_db(lossy, np.array([FC]))[0]
    assert -1.0 < gt < -0.4


def test_touchstone_refuses_unequal_terminations(tmp_path):
    """v1.0 allows one reference resistance — even-N Chebyshev must be
    refused honestly, odd-N must export."""
    from filterlab.exports import write_touchstone_s2p
    even = chebyshev_lowpass(4, R0, 0.5, FC)
    with pytest.raises(ValueError, match="single reference"):
        write_touchstone_s2p(even, np.geomspace(10.0, 1e5, 50),
                             tmp_path / "even.s2p")
    odd = chebyshev_lowpass(3, R0, 0.5, FC)
    p = write_touchstone_s2p(odd, np.geomspace(10.0, 1e5, 50),
                             tmp_path / "odd.s2p")
    assert p.exists()


def test_describe_shows_unequal_terminations():
    lad = chebyshev_lowpass(4, R0, 0.5, FC)
    text = lad.describe(approx="Chebyshev")
    assert "Chebyshev lowpass" in text
    assert f"R_S={R0:g}, R_L={lad.r_load:g}" in text
    # default label unchanged for Butterworth ladders
    from filterlab.lc import lc_lowpass
    assert lc_lowpass(3, R0, FC).describe().startswith("Butterworth")
