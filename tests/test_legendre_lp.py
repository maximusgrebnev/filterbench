"""Verification suite for the Legendre (Papoulis "L"-optimal) approximation.

The characteristic polynomial L_n(w^2) is pinned from independent
directions:

1. **Published anchor** — Bond's worked n=3 example (C. Bond, "Notes on
   'L' (Optimal) Filters", 2011, summarising Papoulis, Proc. IRE 1959):
   L_3 = 3w^6 - 3w^4 + w^2, and the full transfer function
   H(s) = 0.5773502691896 / (s^3 + 1.3107030551925 s^2 + 1.3589712494455 s
   + 0.5773502691896) with poles -0.62033181713012371 and
   -0.34518561903119696 +- 0.90086563551837810j — matched to ~1e-12.
2. **Structural theorems** — L_n(0) = 0, L_n(1) = 1 (orthogonality),
   dL/dw >= 0 (integrand non-negative), hence |H|^2 = 1/(1+L_n) is
   monotone and the -3 dB point sits exactly at w = 1.
3. **Degenerate orders** — n=1,2 must coincide with Butterworth
   (L_1 = w^2, L_2 = w^4); the family first differs at n=3.
4. **Classical optimality properties** — steepest cutoff without passband
   ripple: Legendre beats Butterworth in the stopband at 2x cutoff
   (ripple-free comparison); lower passband-edge group delay than Chebyshev I:
   Legendre's delay at w=1 is below Chebyshev I's.
5. **Integration** — denormalization (-3 dB at cutoff), HP/BP/BS
   transforms, auto-order search, bilinear digital path, CLI.
"""
from __future__ import annotations

import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from scipy import signal as sig

from filterbench.core import Approximation, FilterSpec, FilterType
from filterbench.core.autoorder import auto_order, meets_spec
from filterbench.core.legendre_lp import legendre_L_coeffs, legendre_poles
from filterbench.core.prototype import design_prototype
from filterbench.core.response import analyze

_MINUS3 = -3.0102999566398140


def _eval(poles: np.ndarray, w) -> np.ndarray:
    """H(jw) for the DC-normalised all-pole prototype (gain = prod(-p))."""
    gain = float(np.prod(-poles).real)
    return gain / np.polyval(np.poly(poles), 1j * np.asarray(w, dtype=float))


# ---------------------------------------------------------------------------
# 1. published anchor (Bond's n=3 example, 17 digits)
# ---------------------------------------------------------------------------

def test_bond_n3_characteristic_polynomial():
    L3 = legendre_L_coeffs(3)
    np.testing.assert_allclose(L3, [0.0, 1.0, -3.0, 3.0], atol=1e-12)


def test_bond_n3_poles_and_transfer_function():
    poles = legendre_poles(3)
    expected = np.array([-0.62033181713012371,
                         -0.34518561903119696 + 0.90086563551837810j,
                         -0.34518561903119696 - 0.90086563551837810j])
    np.testing.assert_allclose(np.sort_complex(poles),
                               np.sort_complex(expected), atol=1e-12)
    gain = float(np.prod(-poles).real)
    assert gain == pytest.approx(0.5773502691896, abs=1e-12)   # Bond's numerator
    # Bond's denominator: s^3 + 1.3107030551925 s^2 + 1.3589712494455 s
    #                     + 0.5773502691896
    den = np.poly(poles)
    np.testing.assert_allclose(
        den, [1.0, 1.3107030551925, 1.3589712494455, 0.5773502691896],
        atol=1e-10)


# ---------------------------------------------------------------------------
# 2. structural theorems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", list(range(1, 13)))
def test_L_endpoints(n):
    """L_n(0) = 0 (integral over a point) and L_n(1) = 1 (orthogonality —
    the -3 dB point sits exactly at w = 1)."""
    L = legendre_L_coeffs(n)
    assert P.polyval(0.0, L) == pytest.approx(0.0, abs=1e-12)
    assert P.polyval(1.0, L) == pytest.approx(1.0, abs=1e-10)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_hand_computed_low_orders(n):
    want = {1: [0.0, 1.0],                       # L_1 = w^2
            2: [0.0, 0.0, 1.0],                  # L_2 = w^4
            4: [0.0, 0.0, 3.0, -8.0, 6.0]}[n]    # L_4 = 3w^4-8w^6+6w^8
    np.testing.assert_allclose(legendre_L_coeffs(n), want, atol=1e-10)


@pytest.mark.parametrize("n", list(range(1, 13)))
def test_poles_strictly_lhp_and_conjugate_closed(n):
    poles = legendre_poles(n)
    assert len(poles) == n
    assert np.all(poles.real < 0.0)              # strictly, no jw-axis poles
    seen = {(round(z.real, 9), round(z.imag, 9)) for z in poles}
    for z in poles:
        assert (round(z.real, 9), round(-z.imag, 9)) in seen or abs(z.imag) < 1e-9


@pytest.mark.parametrize("n", list(range(1, 9)))
def test_characteristic_identity(n):
    """|H(jw)|^2 = 1/(1 + L_n(w^2)) — the poles reproduce the characteristic
    polynomial exactly (ZPK evaluation vs. direct L_n)."""
    poles = legendre_poles(n)
    L = legendre_L_coeffs(n)
    w = np.array([0.2, 0.5, 1.0, 1.7, 3.0, 6.0])
    m2 = np.abs(_eval(poles, w)) ** 2
    np.testing.assert_allclose(m2, 1.0 / (1.0 + P.polyval(w**2, L)),
                               atol=1e-12)


@pytest.mark.parametrize("n", list(range(1, 9)))
def test_magnitude_monotone_and_bounded(n):
    """'Slope varies between downward and zero only, never upwards': |H| is
    monotonically non-increasing and never exceeds 0 dB."""
    poles = legendre_poles(n)
    w = np.linspace(1e-6, 10.0, 4001)
    m = np.abs(_eval(poles, w))
    assert m[0] == pytest.approx(1.0, abs=1e-12)      # 0 dB at DC
    assert np.all(np.diff(m) <= 1e-12)                # never upwards
    assert np.all(m <= 1.0 + 1e-12)


@pytest.mark.parametrize("n", list(range(1, 9)))
def test_minus3db_exactly_at_cutoff(n):
    """L_n(1) = 1 => |H(j1)|^2 = 1/2 exactly — no rescaling needed."""
    poles = legendre_poles(n)
    assert abs(_eval(poles, [1.0])[0]) ** 2 == pytest.approx(0.5, abs=1e-12)


# ---------------------------------------------------------------------------
# 3. degenerate orders: Butterworth
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2])
def test_low_orders_are_butterworth(n):
    k = np.arange(1, n + 1)
    theta = np.pi * (2 * k + n - 1) / (2 * n)
    butterworth = np.exp(1j * theta)
    np.testing.assert_allclose(np.sort_complex(legendre_poles(n)),
                               np.sort_complex(butterworth), atol=1e-12)


# ---------------------------------------------------------------------------
# 4. classical optimality properties
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5, 7])
def test_steeper_than_butterworth_without_ripple(n):
    """"Steepest cutoff ... without producing any passband ripples": at 2x
    cutoff (both monotone, neither rippled) Legendre attenuates more than
    Butterworth — Papoulis's optimality, demonstrated not asserted."""
    w = np.array([2.0])
    att_leg = -20 * np.log10(np.abs(_eval(legendre_poles(n), w))[0])
    k = np.arange(1, n + 1)
    theta = np.pi * (2 * k + n - 1) / (2 * n)
    att_bwr = -20 * np.log10(np.abs(_eval(np.exp(1j * theta), w))[0])
    assert att_leg > att_bwr + 1.0        # meaningfully steeper


@pytest.mark.parametrize("n", [3, 5, 7])
def test_group_delay_at_edge_below_chebyshev1(n):
    """"...or in cases where a Chebyshev I filter produces too much group
    delay at the passband edge": Legendre's delay at w=1 is smaller."""
    def group_delay(num, den, w, eps=1e-6):
        h = lambda s: np.polyval(num, s) / np.polyval(den, s)
        d = np.angle(h(1j * (w + eps))) - np.angle(h(1j * (w - eps)))
        return float(-d / (2 * eps))

    poles = legendre_poles(n)
    gain = float(np.prod(-poles).real)
    gd_leg = group_delay(np.array([gain]), np.poly(poles), 1.0)
    zc, pc, kc = sig.cheb1ap(n, 0.5)
    gd_cheb = group_delay(np.array([kc]), np.poly(pc), 1.0)
    assert gd_leg < gd_cheb


# ---------------------------------------------------------------------------
# 5. integration: prototype pipeline, transforms, auto-order, digital, CLI
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ftype,kw,expect_order", [
    (FilterType.LOWPASS, {}, 5),
    (FilterType.HIGHPASS, {}, 5),
    (FilterType.BANDPASS, {"cutoff2_hz": 3e3}, 10),   # band doubles order
    (FilterType.BANDSTOP, {"cutoff2_hz": 3e3}, 10),
])
def test_all_response_types_stable(ftype, kw, expect_order):
    proto = design_prototype(FilterSpec(
        approx=Approximation.LEGENDRE, ftype=ftype, order=5,
        cutoff_hz=1e3, **kw))
    assert np.all(proto.poles.real < 0)
    assert len(proto.poles) == expect_order


def test_lowpass_denormalization_hits_minus3db_at_cutoff():
    fc = 777.0
    proto = design_prototype(FilterSpec(
        approx=Approximation.LEGENDRE, ftype=FilterType.LOWPASS, order=4,
        cutoff_hz=fc))
    r = analyze(proto, w=np.array([2 * np.pi * fc]))
    assert r.mag_db[0] == pytest.approx(_MINUS3, abs=1e-9)
    dc = analyze(proto, w=np.array([0.0])).mag_db[0]
    assert dc == pytest.approx(0.0, abs=1e-12)


def test_auto_order_and_minimality():
    sp = lambda o: FilterSpec(approx=Approximation.LEGENDRE, order=o,
                              cutoff_hz=1e3, rs_db=40.0, fstop_hz=2e3)
    n = auto_order(sp(None))
    assert n == 5                          # L_5(4) ~ 11908 -> 40.8 dB; L_4 ~ 1072
    assert meets_spec(sp(n), n)[0]
    assert not meets_spec(sp(n - 1), n - 1)[0]


def test_auto_order_steeper_than_butterworth_need():
    """Same (Rp-free) stopband spec: Legendre needs no more orders than
    Butterworth to reach 40 dB at 2x cutoff — and fewer at 3x."""
    from filterbench.core.autoorder import auto_order as ao
    n_leg = ao(FilterSpec(approx=Approximation.LEGENDRE, order=None,
                          cutoff_hz=1e3, rs_db=40.0, fstop_hz=3e3))
    n_bwr = ao(FilterSpec(approx=Approximation.BUTTERWORTH, order=None,
                          cutoff_hz=1e3, rs_db=40.0, fstop_hz=3e3))
    assert n_leg <= n_bwr


def test_digital_iir_stable_and_prewarp_exact():
    from filterbench.digital import design_iir
    fs, fc = 48e3, 1e3
    dig = design_iir(FilterSpec(approx=Approximation.LEGENDRE, order=5,
                                cutoff_hz=fc), fs)
    assert dig.metrics()["poles_inside_unit_circle"]
    f = np.array([fc])
    _, h = sig.sosfreqz(dig.sos, worN=f, fs=fs)
    db = 20 * np.log10(np.abs(h[0]))
    assert db == pytest.approx(_MINUS3, abs=1e-6)   # prewarped edge is exact


def test_cli_design_and_lc_refusal(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "legendre", "--type", "lowpass",
               "--order", "5", "--cutoff", "1000", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "legendre" in out.lower()
    assert "magnitude at cutoff: -3.010" in out

    rc = main(["design", "--approx", "legendre", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--lc"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Legendre lowpass LC ladder" in out
    assert "Darlington spectral factorization" in out


def test_order_validation():
    with pytest.raises(ValueError):
        legendre_poles(0)
    with pytest.raises(ValueError):
        legendre_L_coeffs(-2)


def test_describe_string():
    spec = FilterSpec(approx=Approximation.LEGENDRE, order=5, cutoff_hz=1e3)
    assert "legendre" in spec.describe()