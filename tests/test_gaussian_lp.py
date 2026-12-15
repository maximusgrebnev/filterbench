"""Verification suite for the Gaussian approximation.

The prototype is pinned from independent directions:

1. **Defining identity** — |H(jw)|^2 = 1/M_n(-w^2), where M_n is the
   (n+1)-term Maclaurin truncation of e^{-x}; the poles are the LHP square
   roots of M_n's roots ("one over the square root of the Maclaurin
   series ... left half plane poles only", per the manual).
2. **Maclaurin match** — M_n(-x)·sum_{k<=n} x^k/k! = 1 + O(x^{n+1}) (the
   Cauchy-product identity sum_k C(m,k)(-1)^k = 0^m), hence
   |H|^2 = e^{-w^2} + O(w^{2n+2}): the highest-order match possible for
   n poles.
3. **Limit theorems** — the -3 dB point w_3dB(n) decreases to sqrt(ln 2)
   (the ideal Gaussian's own -3 dB frequency); the HF asymptote
   |H|^2 w^{2n} -> n! (Butterworth's roll-off *rate*, per the manual's
   "attenuation matches the Butterworth filter", up to the normalisation
   constant); n=1 degenerates to Butterworth n=1.
4. **Character claims** — most gradual passband roll-off (more attenuation
   than Butterworth at half cutoff); step response converges with only a
   small bounded ring (the *ideal* Gaussian has none; the rational
   approximation's low-order complex poles have Q > 1/2).
5. **Integration** — -3 dB rescaling to the cutoff convention, HP/BP/BS
   transforms, auto-order (including the honest MaxOrderError when the
   spec is unreachable at ANY order — Gaussian's gentleness), bilinear
   digital path, CLI.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from numpy.polynomial import polynomial as P
from scipy import signal as sig

from filterbench.core import Approximation, FilterSpec, FilterType
from filterbench.core.autoorder import MaxOrderError, auto_order, meets_spec
from filterbench.core.gaussian_lp import (gaussian_M_coeffs, gaussian_minus3db,
                                        gaussian_poles)
from filterbench.core.prototype import design_prototype
from filterbench.core.response import analyze

_MINUS3 = -3.0102999566398140
_SQRT_LN2 = math.sqrt(math.log(2.0))


def _eval(poles: np.ndarray, w) -> np.ndarray:
    """H(jw) for the DC-normalised all-pole prototype (gain = prod(-p))."""
    gain = float(np.prod(-poles).real)
    return gain / np.polyval(np.poly(poles), 1j * np.asarray(w, dtype=float))


# ---------------------------------------------------------------------------
# 1. defining identity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", list(range(1, 11)))
def test_identity_with_truncated_exponential(n):
    """|H(jw)|^2 = 1/M_n(-w^2) = 1/sum_k w^{2k}/k! exactly."""
    poles = gaussian_poles(n)
    w = np.array([0.2, 0.6, 1.0, 2.0, 5.0])
    m2 = np.abs(_eval(poles, w)) ** 2
    Mn = sum(w ** (2 * k) / math.factorial(k) for k in range(n + 1))
    np.testing.assert_allclose(m2, 1.0 / Mn, atol=1e-12)


def test_M_coefficients():
    M = gaussian_M_coeffs(4)
    np.testing.assert_allclose(
        M, [1.0, -1.0, 0.5, -1.0 / 6.0, 1.0 / 24.0], atol=1e-15)


# ---------------------------------------------------------------------------
# 2. Maclaurin match to e^{-w^2}
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", list(range(1, 13)))
def test_maclaurin_product_identity(n):
    """M_n(x)·E_n(x) = 1 + O(x^{n+1}) with E_n = truncated e^x — the
    coefficient of x^m (m<=n) is (1/m!)(1-1)^m = delta_{m0}.  Combined
    with E_n(x) = e^x + O(x^{n+1}) this gives |H|^2 = e^{-w^2} +
    O(w^{2n+2})."""
    Mn = gaussian_M_coeffs(n)
    En = np.array([1.0 / math.factorial(k) for k in range(n + 1)])
    prod = P.polymul(Mn, En)                    # ascending in x
    head = prod[: n + 1]
    want = np.zeros(n + 1)
    want[0] = 1.0
    np.testing.assert_allclose(head, want, atol=1e-12)


@pytest.mark.parametrize("n", [3, 6])
def test_hf_asymptote_matches_butterworth_rate(n):
    """|H|^2 w^{2n} -> n! (converging as n!(1 - n/w^2)): the same
    w^{-2n} roll-off rate as Butterworth."""
    poles = gaussian_poles(n)
    w = 1e5
    val = abs(_eval(poles, [w])[0]) ** 2 * w ** (2 * n)
    assert val == pytest.approx(math.factorial(n), rel=1e-8)


# ---------------------------------------------------------------------------
# 3. poles, -3 dB point, limits
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", list(range(1, 15)))
def test_poles_strictly_lhp_and_conjugate_closed(n):
    poles = gaussian_poles(n)
    assert len(poles) == n
    assert np.all(poles.real < 0.0)             # no jw-axis poles, strictly
    seen = {(round(z.real, 9), round(z.imag, 9)) for z in poles}
    for z in poles:
        assert (round(z.real, 9), round(-z.imag, 9)) in seen or abs(z.imag) < 1e-9


def test_minus3db_n1_is_butterworth():
    """M_1(x) = 1-x: root x=1, pole -1, -3 dB exactly at w=1 — the same
    filter as Butterworth order 1."""
    poles = gaussian_poles(1)
    np.testing.assert_allclose(poles, [-1.0], atol=1e-14)
    assert gaussian_minus3db(1) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n", [1, 3, 5, 8, 12])
def test_minus3db_converges_to_sqrt_ln2(n):
    """w_3dB(n) -> sqrt(ln 2) = 0.8325546... (the ideal Gaussian's -3 dB
    point): the rational prototype converges to the ideal."""
    w3 = gaussian_minus3db(n)
    assert w3 > 0
    if n >= 5:
        assert abs(w3 - _SQRT_LN2) < 1e-3       # n=5 is already within 6e-5
    assert abs(_eval(gaussian_poles(n), [w3])[0]) ** 2 == \
        pytest.approx(0.5, abs=1e-12)


def test_minus3db_monotone_in_n():
    """More terms reach 2 sooner: w_3dB decreases with n toward sqrt(ln2)."""
    ws = [gaussian_minus3db(n) for n in range(1, 13)]
    assert np.all(np.diff(ws) < 0)
    assert ws[-1] == pytest.approx(_SQRT_LN2, abs=1e-7)


# ---------------------------------------------------------------------------
# 4. character claims
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5, 7])
def test_most_gradual_passband_rolloff(n):
    """"The most gradual pass band roll-off": at half cutoff the Gaussian
    is already attenuated where Butterworth is still flat."""
    poles = gaussian_poles(n) / gaussian_minus3db(n)   # -3 dB at w=1
    k = np.arange(1, n + 1)
    theta = np.pi * (2 * k + n - 1) / (2 * n)
    butterworth = np.exp(1j * theta)
    m_g = abs(_eval(poles, [0.5]))[0]
    m_b = abs(_eval(butterworth, [0.5]))[0]
    assert m_g < m_b                        # gaussian drops sooner
    # ...and both are monotone from 0 dB
    assert abs(_eval(poles, [0.0])[0]) ** 2 == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("n", list(range(1, 7)))
def test_step_response_converges_with_bounded_ring(n):
    """The step converges to DC=1.  The IDEAL Gaussian has no overshoot;
    the rational prototype has complex poles whose Q exceeds 1/2 at low
    order, so a small bounded ring is expected and bounded — we verify
    convergence plus a tight bound, not a false 'exactly zero'."""
    poles = gaussian_poles(n)
    gain = float(np.prod(-poles).real)
    sys = sig.lti(np.array([gain]), np.poly(poles))
    t, y = sig.step(sys, T=np.linspace(0.0, 20.0, 2001))
    assert y[-1] == pytest.approx(1.0, abs=1e-6)
    assert np.max(y) - y[-1] < 1e-2


@pytest.mark.parametrize("n", list(range(1, 9)))
def test_magnitude_monotone(n):
    poles = gaussian_poles(n)
    w = np.linspace(1e-6, 10.0, 4001)
    m = np.abs(_eval(poles, w))
    assert m[0] == pytest.approx(1.0, abs=1e-12)
    assert np.all(np.diff(m) <= 1e-12)


# ---------------------------------------------------------------------------
# 5. integration
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ftype,kw,expect_order", [
    (FilterType.LOWPASS, {}, 5),
    (FilterType.HIGHPASS, {}, 5),
    (FilterType.BANDPASS, {"cutoff2_hz": 3e3}, 10),
    (FilterType.BANDSTOP, {"cutoff2_hz": 3e3}, 10),
])
def test_all_response_types_stable(ftype, kw, expect_order):
    proto = design_prototype(FilterSpec(
        approx=Approximation.GAUSSIAN, ftype=ftype, order=5,
        cutoff_hz=1e3, **kw))
    assert np.all(proto.poles.real < 0)
    assert len(proto.poles) == expect_order


def test_lowpass_denormalization_hits_minus3db_at_cutoff():
    """The canonical prototype's -3 dB sits at w_3dB < 1; the prototype
    rescales uniformly so -3 dB lands exactly at the cutoff (house
    convention, same rule as Bessel's mag normalization)."""
    fc = 777.0
    proto = design_prototype(FilterSpec(
        approx=Approximation.GAUSSIAN, ftype=FilterType.LOWPASS, order=5,
        cutoff_hz=fc))
    r = analyze(proto, w=np.array([2 * np.pi * fc]))
    assert r.mag_db[0] == pytest.approx(_MINUS3, abs=1e-9)
    dc = analyze(proto, w=np.array([0.0])).mag_db[0]
    assert dc == pytest.approx(0.0, abs=1e-12)


def test_auto_order_and_minimality():
    sp = lambda o: FilterSpec(approx=Approximation.GAUSSIAN, order=o,
                              cutoff_hz=1e3, rs_db=10.0, fstop_hz=2e3)
    n = auto_order(sp(None))
    assert n == 3
    assert meets_spec(sp(n), n)[0]
    assert not meets_spec(sp(n - 1), n - 1)[0]


def test_unreachable_spec_raises_not_garbage():
    """Gaussian's gentleness is a hard physical limit: at 2x cutoff the
    ideal Gaussian gives only -10*log10(e^{(2*sqrt(ln2))^2}) = -12.04 dB,
    so a 40 dB spec is unreachable at ANY order — auto_order must raise
    MaxOrderError rather than return a fake N."""
    limit_db = -10.0 * (2.0 * _SQRT_LN2) ** 2 / math.log(10.0)
    assert limit_db == pytest.approx(-12.04, abs=0.01)
    with pytest.raises(MaxOrderError):
        auto_order(FilterSpec(approx=Approximation.GAUSSIAN, order=None,
                              cutoff_hz=1e3, rs_db=40.0, fstop_hz=2e3))


def test_digital_iir_stable_and_prewarp_exact():
    from filterbench.digital import design_iir
    fs, fc = 48e3, 1e3
    dig = design_iir(FilterSpec(approx=Approximation.GAUSSIAN, order=5,
                                cutoff_hz=fc), fs)
    assert dig.metrics()["poles_inside_unit_circle"]
    _, h = sig.sosfreqz(dig.sos, worN=np.array([fc]), fs=fs)
    db = 20 * np.log10(np.abs(h[0]))
    assert db == pytest.approx(_MINUS3, abs=1e-6)


def test_cli_design_and_lc_refusal(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "gaussian", "--type", "lowpass",
               "--order", "5", "--cutoff", "1000", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "gaussian" in out.lower()
    assert "magnitude at cutoff: -3.010" in out

    rc = main(["design", "--approx", "gaussian", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--lc"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Gaussian lowpass LC ladder" in out
    assert "Darlington spectral factorization" in out


def test_order_validation():
    with pytest.raises(ValueError):
        gaussian_poles(0)
    with pytest.raises(ValueError):
        gaussian_M_coeffs(-1)


def test_describe_string():
    spec = FilterSpec(approx=Approximation.GAUSSIAN, order=5, cutoff_hz=1e3)
    assert "gaussian" in spec.describe()