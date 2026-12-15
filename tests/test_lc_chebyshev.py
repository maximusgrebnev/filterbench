"""Verification suite for the Chebyshev Type-I LC ladder synthesis.

The synthesis is pinned from six independent directions:

1. **Reference anchors** — published order-4 / 0.5 dB values
   [1.67031, 1.19256, 2.36611, 0.84186] with R_L = 1.98406 (the numbers a
   continued-fraction expansion of the reflection coefficient produces).
2. **The published recursion** (Bowick / Engineering LibreTexts) — the
   module's *primary* route, re-transcribed here independently:
   beta = ln coth(ln(1+eps^2)/4), gamma = sinh(beta/(2N)),
   a_k = sin((2k-1)pi/(2N)), b_k = gamma^2 + sin^2(kpi/N),
   g_1 = 2a_1/gamma, g_k = 4 a_{k-1} a_k / (b_{k-1} g_{k-1}),
   g_{N+1} = coth^2(beta/4) for even N — a formula route that shares no
   arithmetic with the Cauer extraction.
3. **The Cauer extraction** — the module's *structural cross-check*,
   transcribed here independently as well: wherever it runs (moderate
   order) it must agree with the recursion to 1e-9; its high-order noise
   breakdown must downgrade the cross-check, never refuse the design
   (the artifact gate vouches instead).
4. **The closed-form load resistance** (sqrt(1+eps^2)+eps)^2 for even N,
   1 for odd N — the theorem that even-order equiripple response has its
   passband minimum at DC, which a lossless DC-through ladder can only
   deliver with unequal terminations (G_T(0) = 4R_S R_L/(R_S+R_L)^2).
5. **ABCD re-analysis** of the built ladder against the defining
   G_T = 1/(1+eps^2 C_N^2(w/wc)) — the spec itself, both parities, LP+HP,
   through N=64: the orders that used to hit the extraction's noise wall
   (LCSynthesisError at N >= ~15) must now synthesize *and* verify.
6. **The guards have teeth** — a monkeypatched wrong recursion must be
   caught by the cross-check where the extraction runs, and by the
   artifact gate where it does not.

Plus the meta-pattern: a tampered ladder must fail verification loudly.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterbench.lc import LCLadder, LCElement, ladder_gt_db
from filterbench.lc_chebyshev import (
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
# 3. the Cauer cross-check — route agreement + breakdown semantics
# ---------------------------------------------------------------------------

def _extraction_g(n: int, rp_db: float):
    """The structural route transcribed independently of the module's
    chebyshev_g: poles -> pairwise polynomial -> S11 -> Z_in -> Cauer."""
    from filterbench.lc_chebyshev import (_cauer_extract, _cn_in_s, _I_CYCLE,
                                        _poles, _poly_from_poles)
    eps = _eps(rp_db)
    poles = _poles(n, eps)
    p_poly = _poly_from_poles(poles)
    cn = _cn_in_s(n)
    num = _I_CYCLE[n % 4] * cn
    den = (2.0 ** (n - 1)) * p_poly.astype(complex)
    return _cauer_extract(den + num, den - num, n, tol=1e-9)


@pytest.mark.parametrize("n", [4, 7, 10, 13])
@pytest.mark.parametrize("rp", RIPPLES)
def test_extraction_crosscheck_agrees_with_recursion(n, rp):
    """Wherever the extraction runs (moderate order — the noise floor is
    ~1e-13 there, three orders under the 1e-9 strip tolerance), it must
    agree with the primary recursion route.  Measured agreement is
    <= 1.5e-11; pinned at 1e-9, seven orders under any structural error."""
    g_ex_list, rl_ex = _extraction_g(n, rp)
    g_ex = np.array([x.real for x in g_ex_list])
    g_ref, rl_ref = _recursion_g(n, rp)
    np.testing.assert_allclose(g_ex, g_ref, rtol=1e-9)
    assert rl_ex.real == pytest.approx(rl_ref, rel=1e-9)


def test_extraction_breakdown_downgrades_not_refuses(monkeypatch):
    """A noise-floor breakdown of the extraction (degree mismatch at high
    order) is a tool limitation, not a disagreement: the cross-check
    downgrades to "unavailable" and the artifact gate vouches for the
    recursion on its own.  Pinned deterministically by making the
    extraction raise — the same contract the real N=25 breakdown follows."""
    import filterbench.lc_chebyshev as mod

    def _breakdown(*args, **kwargs):
        raise LCSynthesisError("element 9: expected a pole at infinity "
                               "(degenerate ladder structure)")

    monkeypatch.setattr(mod, "_cauer_extract", _breakdown)
    g, rl = mod.chebyshev_g(25, 0.5)          # must NOT raise
    assert np.all(g > 0)
    lad = mod.chebyshev_lowpass(25, R0, 0.5, FC)
    f = np.geomspace(FC / 1e4, FC * 1e3, 2000)   # N=25: no overflow
    assert mod.verify_chebyshev(lad, f, 0.5) < 1e-8


def test_order25_ships_where_extraction_used_to_wall():
    """The historical failure — chebyshev_g(25, 0.5) raised
    LCSynthesisError ("expected a pole at infinity") — is a regression
    pin: the public route must ship and verify.  Whether the *raw*
    extraction breaks down at N=25 on a given platform is BLAS-dependent
    noise, not a contract (a future platform where it completes is an
    improvement), so only the public half is asserted; the downgrade
    mechanism itself is pinned deterministically by the monkeypatched
    test above."""
    g, rl = chebyshev_g(25, 0.5)
    assert np.all(g > 0) and math.isfinite(rl)
    lad = chebyshev_lowpass(25, R0, 0.5, FC)
    f = np.geomspace(FC / 1e4, FC * 1e3, 2000)
    assert verify_chebyshev(lad, f, 0.5) < 1e-8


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
# high-order synthesis — past the old extraction wall
# ---------------------------------------------------------------------------

def _capped_grid(fc: float, n: int, low_omega: float = 1e-4):
    """Sweep grid respecting the artifact gate's overflow cap: past
    N·arccosh(omega) ~ 300 the defining spec itself overflows float64,
    so the comparison there would be meaningless, not the ladder."""
    om_top = min(1e3, math.cosh(300.0 / n))
    return np.geomspace(fc * low_omega, fc * om_top, 3000)


@pytest.mark.parametrize("n", [15, 16, 17, 21, 25, 30, 40, 64])
@pytest.mark.parametrize("rp", RIPPLES)
def test_large_order_synthesizes_and_verifies(n, rp):
    """The orders that used to raise LCSynthesisError (the extraction's
    noise wall at N >= ~15) now synthesize: the published recursion is
    the primary route and the ladder it denotes verifies against the
    defining spec at every order — the wall was numerical, never a
    realizability limit."""
    g, rl = chebyshev_g(n, rp)
    assert np.all(np.isfinite(g)) and np.all(g > 0)
    eps = _eps(rp)
    expect = 1.0 if n % 2 else (math.sqrt(1 + eps * eps) + eps) ** 2
    assert rl == pytest.approx(expect, rel=1e-10)
    lad = chebyshev_lowpass(n, R0, rp, FC)
    assert verify_chebyshev(lad, _capped_grid(FC, n), rp) < 1e-8


@pytest.mark.parametrize("n", [15, 25])
def test_highpass_large_order_verifies(n):
    """The frequency-inversion dual inherits the fixed g-values; the HP
    sweep's overflow risk sits at the *low* end (omega = fc/f -> inf),
    so the cap applies there."""
    rp = 0.5
    lad = chebyshev_highpass(n, R0, rp, FC)
    om_top = min(1e3, math.cosh(300.0 / n))
    f = np.geomspace(FC / om_top, FC * 1e3, 3000)
    assert verify_chebyshev(lad, f, rp) < 1e-8


def test_band_prototypes_inherit_high_orders():
    """lc_band's Chebyshev prototype goes through chebyshev_lowpass —
    the wall used to cap band designs at prototype N ~ 14; a 15th-order
    prototype (30 realized elements) must now build and verify."""
    from filterbench.lc_band import chebyshev_bandpass, verify_band
    f1, f2 = 900.0, 1100.0
    lad = chebyshev_bandpass(15, R0, 0.5, f1, f2)
    assert lad.order == 30
    f = np.logspace(np.log10(f1 / 100), np.log10(f2 * 100), 3000)
    assert verify_band(lad, f, "chebyshev1", 0.5) < 1e-8


# ---------------------------------------------------------------------------
# internal structure: poles, kappa identity, C_N
# ---------------------------------------------------------------------------

def test_poles_are_hurwitz_and_match_formula():
    from filterbench.lc_chebyshev import _poles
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
    from filterbench.lc_chebyshev import _cn_in_s, _poles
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
    from filterbench.lc_chebyshev import _cheb_t_desc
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


def test_crosscheck_catches_wrong_g(monkeypatch):
    """The cross-check is not decorative: a recursion route returning a
    wrong g must be caught by the Cauer extraction wherever the
    extraction runs — here N=4, where it completes."""
    import filterbench.lc_chebyshev as mod
    g_ok, rl_ok = mod._recursion_g(4, 0.5)
    g_bad = g_ok.copy()
    g_bad[0] *= 1.01                        # +1% first coil
    monkeypatch.setattr(mod, "_recursion_g", lambda n, rp: (g_bad, rl_ok))
    with pytest.raises(LCSynthesisError, match="disagree"):
        mod.chebyshev_g(4, 0.5)


def test_artifact_gate_catches_wrong_g(monkeypatch):
    """Where the extraction cannot run (noise-floor breakdown), the
    artifact gate is the only guard — and it has teeth: a wrong g must
    be caught by the ABCD re-analysis against the defining spec, at an
    order where the cross-check is unavailable."""
    import filterbench.lc_chebyshev as mod
    g_ok, rl_ok = mod._recursion_g(25, 0.5)
    g_bad = g_ok.copy()
    g_bad[0] *= 1.01
    monkeypatch.setattr(mod, "_recursion_g", lambda n, rp: (g_bad, rl_ok))

    def _breakdown(*args, **kwargs):
        raise LCSynthesisError("element 9: expected a pole at infinity")

    monkeypatch.setattr(mod, "_cauer_extract", _breakdown)
    with pytest.raises(LCSynthesisError, match="artifact gate"):
        mod.chebyshev_g(25, 0.5)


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
    from filterbench.eseries import round_ladder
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
    from filterbench.eseries import round_ladder
    _, report = round_ladder(lad, "E24")
    assert abs(report.fc_shift_pct) < 5.0            # pure rounding effect
    # ...while the nominal -3 dB point is genuinely away from fc:
    from filterbench.eseries import _minus3db_point
    pt = _minus3db_point(lad, FC, -3.0102999566398140)
    assert pt > FC * 1.02                            # beyond the band edge


def test_coil_q_and_spice_handle_unequal_terminations():
    from filterbench.lc import with_coil_q
    from filterbench.exports import write_spice_netlist
    lad = chebyshev_lowpass(4, R0, 0.5, FC)
    lossy = with_coil_q(lad, q=100.0)
    assert lossy.r_load == pytest.approx(lad.r_load)
    # G_T at the band edge stays near -Rp (lossy but sane)
    gt = ladder_gt_db(lossy, np.array([FC]))[0]
    assert -1.0 < gt < -0.4


def test_touchstone_refuses_unequal_terminations(tmp_path):
    """v1.0 allows one reference resistance — even-N Chebyshev must be
    refused honestly, odd-N must export."""
    from filterbench.exports import write_touchstone_s2p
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
    from filterbench.lc import lc_lowpass
    assert lc_lowpass(3, R0, FC).describe().startswith("Butterworth")


# ---------------------------------------------------------------------------
# CLI end-to-end: the orders that used to be refused now ship
# ---------------------------------------------------------------------------

def test_cli_lc_chebyshev_large_order(capsys):
    """N=25 used to die in synthesis with LCSynthesisError; the CLI must
    now print the ladder, the odd-order equal terminations, and the
    ABCD verification line."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "25", "--rp", "0.5", "--cutoff", "1000",
               "--lc", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Chebyshev lowpass LC ladder, N=25" in out
    assert "R_S=R_L=50" in out               # odd order: equal terminations
    assert "verified:" in out


def test_cli_lc_chebyshev_even_order_note(capsys):
    """Even order past the old wall: the closed-form load denormalizes
    (1.98406 · 50 = 99.2028) and the CLI must explain why R_L != R_S."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "lowpass",
               "--order", "30", "--rp", "0.5", "--cutoff", "1000",
               "--lc", "--r0", "50"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "R_S=50, R_L=99.2028" in out
    assert "even order" in out
    assert "verified:" in out
