"""Verification suite for the FilterBench synthesis core.

Each test checks a filter against the *defining property* of its approximation,
so a wrong pole formula fails loudly instead of silently producing bad designs.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.core import (
    Approximation,
    FilterSpec,
    FilterType,
    analyze,
    design_prototype,
)
from filterbench.core.prototype import _reverse_bessel_coeffs, prototype_for_approx


def _lp_spec(approx, order, cutoff_hz=1000.0, **kw) -> FilterSpec:
    return FilterSpec(approx=approx, ftype=FilterType.LOWPASS,
                      order=order, cutoff_hz=cutoff_hz, **kw)


# ---------------------------------------------------------------------------
# Stability / structure
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", [Approximation.BUTTERWORTH,
                                     Approximation.CHEBYSHEV1,
                                     Approximation.CHEBYSHEV2,
                                     Approximation.ELLIPTIC,
                                     Approximation.BESSEL])
@pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 7, 8])
def test_poles_are_stable(approx, order):
    kw = {}
    if approx in (Approximation.CHEBYSHEV2, Approximation.ELLIPTIC):
        kw = dict(rs_db=60.0)
    if approx is Approximation.ELLIPTIC:
        kw = dict(rp_db=1.0, rs_db=60.0)
    proto = design_prototype(_lp_spec(approx, order, **kw))
    assert len(proto.poles) == order
    assert np.all(np.real(proto.poles) < 0), "all poles must be in LHP"


def test_butterworth_pole_magnitude_unit():
    """Butterworth *prototype* poles lie on the unit circle (normalized)."""
    spec = _lp_spec(Approximation.BUTTERWORTH, 6)
    proto = prototype_for_approx(Approximation.BUTTERWORTH, 6, spec)
    assert np.allclose(np.abs(proto.poles), 1.0, atol=1e-12)


def test_bessel_recurrence_known_coeffs():
    """theta_2 = 3s^2 + 3s + 1  ->  descending coeffs [3, 3, 1]."""
    assert np.allclose(_reverse_bessel_coeffs(2), [3.0, 3.0, 1.0])


def test_bessel_high_order_exact_no_root_wall():
    """The balanced skew-tridiagonal + kve Aberth-Ehrlich solver eliminates the
    historical np.roots wall (orders >= 27) and the n=20..26 monomial drift,
    reproducing scipy.signal.besselap(n, norm='mag') accurately to high order."""
    from scipy import signal as _sig
    from filterbench.core.prototype import _bessel_lp

    for n in (20, 26, 27, 30, 40):
        _, poles, _ = _bessel_lp(n)
        assert len(poles) == n
        assert np.all(np.isfinite(poles))
        assert np.all(np.real(poles) < 0.0)
        # Even orders must have zero spurious real poles.
        real_cnt = int(np.sum(np.abs(poles.imag) < 1e-10))
        assert real_cnt == (n % 2)
        _, p_sp, _ = _sig.besselap(n, norm="mag")
        np.testing.assert_allclose(
            np.sort_complex(poles), np.sort_complex(p_sp), rtol=1e-11, atol=1e-11
        )


# ---------------------------------------------------------------------------
# Butterworth
# ---------------------------------------------------------------------------

def test_butterworth_minus3db_at_cutoff():
    spec = _lp_spec(Approximation.BUTTERWORTH, 5, cutoff_hz=1000.0)
    proto = design_prototype(spec)
    resp = analyze(proto, w=np.array([spec.omega_c()]))
    assert resp.mag_db[0] == pytest.approx(-3.0103, abs=1e-3)


def test_butterworth_dc_gain_zero_db():
    proto = design_prototype(_lp_spec(Approximation.BUTTERWORTH, 4))
    resp = analyze(proto, w=np.array([1e-6]))
    assert resp.mag_db[0] == pytest.approx(0.0, abs=1e-6)


def test_butterworth_rolloff_20n_db_per_decade():
    """Well past cutoff, attenuation grows ~20·N dB/decade."""
    n = 5
    spec = _lp_spec(Approximation.BUTTERWORTH, n)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    w1, w2 = 10 * wc, 100 * wc  # one decade apart, deep in the stopband
    m1 = analyze(proto, w=np.array([w1])).mag_db[0]
    m2 = analyze(proto, w=np.array([w2])).mag_db[0]
    assert (m1 - m2) == pytest.approx(20 * n, abs=1.0)


# ---------------------------------------------------------------------------
# Chebyshev Type I
# ---------------------------------------------------------------------------

def test_chebyshev1_passband_equiripple():
    """Passband gain must oscillate between 0 dB and -Rp dB."""
    rp = 1.0
    spec = _lp_spec(Approximation.CHEBYSHEV1, 5, rp_db=rp)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    w = np.linspace(wc * 1e-4, wc, 6000)  # full passband [0, wc]
    mag = analyze(proto, w=w).mag_db
    assert mag.max() == pytest.approx(0.0, abs=1e-3)
    assert mag.min() == pytest.approx(-rp, abs=1e-2)


def test_chebyshev1_stopband_attenuation():
    """At the band edge the response is at -Rp; beyond it it keeps falling."""
    rp = 0.5
    spec = _lp_spec(Approximation.CHEBYSHEV1, 4, rp_db=rp)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    edge = analyze(proto, w=np.array([wc])).mag_db[0]
    assert edge == pytest.approx(-rp, abs=1e-2)
    deep = analyze(proto, w=np.array([3 * wc])).mag_db[0]
    assert deep < edge - 20  # clearly attenuated


# ---------------------------------------------------------------------------
# Bessel
# ---------------------------------------------------------------------------

def test_bessel_group_delay_flat_at_dc():
    """Bessel's signature: group delay is maximally flat at DC."""
    proto = design_prototype(_lp_spec(Approximation.BESSEL, 5))
    # Evaluate group delay very close to DC and a bit further out.
    resp = analyze(proto, w=np.array([1e-4, 1e-3, 1e-2, 5e-2, 1e-1]))
    tau = resp.group_delay
    # Flatness: the change over the low-frequency region is small relative to tau[0].
    spread = (tau.max() - tau.min()) / abs(tau[0])
    assert spread < 0.05, f"group delay not flat enough: spread={spread}"


def test_bessel_dc_gain_zero_db():
    proto = design_prototype(_lp_spec(Approximation.BESSEL, 4))
    resp = analyze(proto, w=np.array([1e-6]))
    assert resp.mag_db[0] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Frequency transforms
# ---------------------------------------------------------------------------

def test_highpass_blocks_dc_passes_high():
    spec = FilterSpec(approx=Approximation.BUTTERWORTH, ftype=FilterType.HIGHPASS,
                      order=4, cutoff_hz=1000.0)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    lo = analyze(proto, w=np.array([wc / 100])).mag_db[0]
    hi = analyze(proto, w=np.array([wc * 100])).mag_db[0]
    cut = analyze(proto, w=np.array([wc])).mag_db[0]
    assert lo < -60, "highpass must strongly attenuate well below cutoff"
    assert hi == pytest.approx(0.0, abs=1e-3), "highpass gain -> 0 dB at high f"
    assert cut == pytest.approx(-3.0103, abs=1e-2), "-3 dB at cutoff"


def test_bandpass_peaks_at_center():
    spec = FilterSpec(approx=Approximation.BUTTERWORTH, ftype=FilterType.BANDPASS,
                      order=2, cutoff_hz=500.0, cutoff2_hz=2000.0)
    proto = design_prototype(spec)
    w0 = np.sqrt(spec.omega_c() * spec.omega_c2())
    center = analyze(proto, w=np.array([w0])).mag_db[0]
    far_lo = analyze(proto, w=np.array([w0 / 50])).mag_db[0]
    far_hi = analyze(proto, w=np.array([w0 * 50])).mag_db[0]
    assert center > far_lo + 20
    assert center > far_hi + 20


# ---------------------------------------------------------------------------
# Chebyshev Type II (inverse Chebyshev)
# ---------------------------------------------------------------------------

def _cheby2_zpk(n, rs):
    from filterbench.core.prototype import _chebyshev2_lp
    return _chebyshev2_lp(n, rs)


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("rs", [20.0, 40.0, 60.0])
def test_chebyshev2_matches_scipy(n, rs):
    """Poles/zeros/gain must match scipy.signal.cheby2 (verified reference)."""
    from scipy import signal as _sig
    z, p, g = _cheby2_zpk(n, rs)
    z2, p2, g2 = _sig.cheby2(n, rs, 1.0, "low", analog=True, output="zpk")
    assert np.allclose(np.sort_complex(z), np.sort_complex(z2), atol=1e-9)
    assert np.allclose(np.sort_complex(p), np.sort_complex(p2), atol=1e-9)
    assert g == pytest.approx(g2, rel=1e-9)


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_chebyshev2_equiripple_stopband(n):
    """Stopband |H| must oscillate between 0 and -Rs (equiripple), and touch
    -Rs exactly at the band edge (the defining Type II property)."""
    rs = 50.0
    spec = _lp_spec(Approximation.CHEBYSHEV2, n, cutoff_hz=1000.0, rs_db=rs)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    # Band edge: |H| == -Rs exactly.
    edge = analyze(proto, w=np.array([wc])).mag_db[0]
    assert edge == pytest.approx(-rs, abs=1e-6)
    # DC gain is 1 (0 dB) — monotonic passband starts flat at DC.
    dc = analyze(proto, w=np.array([wc * 1e-4])).mag_db[0]
    assert dc == pytest.approx(0.0, abs=1e-3)
    # In the stopband the response must dip to (near) -inf at the transmission
    # zeros and never exceed -Rs + tolerance at the ripple peaks.
    w_stop = np.logspace(np.log10(wc * 1.05), np.log10(wc * 50), 4000)
    mags = analyze(proto, w=w_stop).mag_db
    assert mags.max() <= -rs + 1e-6, "stopband peaks must not exceed -Rs"
    assert mags.min() < -rs - 20, "stopband must contain deep transmission zeros"


@pytest.mark.parametrize("n", [3, 4])
def test_chebyshev2_zeros_on_jw_axis(n):
    """Type II transmission zeros lie exactly on the imaginary axis."""
    z, p, g = _cheby2_zpk(n, 40.0)
    assert np.all(np.abs(np.real(z)) < 1e-12)
    # Odd order: n-1 finite zeros; even order: n finite zeros.
    assert len(z) == (n - 1 if n % 2 else n)


def test_chebyshev2_monotonic_passband():
    """Passband attenuation rises monotonically from DC to the band edge."""
    spec = _lp_spec(Approximation.CHEBYSHEV2, 5, cutoff_hz=1000.0, rs_db=60)
    proto = design_prototype(spec)
    w = np.logspace(np.log10(spec.omega_c() * 1e-3),
                    np.log10(spec.omega_c()), 300)
    mags = analyze(proto, w=w).mag_db
    assert np.all(np.diff(mags) <= 1e-9), "passband must be monotonic (no ripple)"


def test_chebyshev2_rejects_bad_rs():
    with pytest.raises(ValueError):
        _lp_spec(Approximation.CHEBYSHEV2, 4, rs_db=0.0)
    from filterbench.core.prototype import _chebyshev2_lp
    with pytest.raises(ValueError):
        _cheby2_zpk(4, 0.0)


# ---------------------------------------------------------------------------
# Elliptic (Cauer)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("rp,rs", [(0.5, 40.0), (1.0, 60.0), (3.0, 50.0)])
def test_elliptic_matches_scipy(n, rp, rs):
    """Poles/zeros/gain must match scipy.signal.ellip (verified reference)."""
    from scipy import signal as _sig
    from filterbench.core.prototype import _elliptic_lp
    z, p, g = _elliptic_lp(n, rp, rs)
    z2, p2, g2 = _sig.ellip(n, rp, rs, 1.0, "low", analog=True, output="zpk")
    assert np.allclose(np.sort_complex(z), np.sort_complex(z2), atol=1e-9)
    assert np.allclose(np.sort_complex(p), np.sort_complex(p2), atol=1e-9)
    assert g == pytest.approx(g2, rel=1e-9)


@pytest.mark.parametrize("n", [3, 4, 5, 6])
def test_elliptic_equiripple_both_bands(n):
    """Elliptic: equiripple passband (0 .. -Rp) AND equiripple stopband
    (peaks at -Rs, deep zeros) — the maximally-selective property.

    Note: unlike Chebyshev II, the elliptic band edge is the *-Rp* point; the
    transition band extends beyond it, so the stopband onset is found as the
    first frequency from which |H| stays at or below -Rs."""
    rp, rs = 1.0, 60.0
    spec = _lp_spec(Approximation.ELLIPTIC, n, cutoff_hz=1000.0,
                    rp_db=rp, rs_db=rs)
    proto = design_prototype(spec)
    wc = spec.omega_c()
    # Passband edge: |H| == -Rp exactly.
    edge = analyze(proto, w=np.array([wc])).mag_db[0]
    assert edge == pytest.approx(-rp, abs=1e-6)
    # Passband ripple stays within [-Rp, 0].
    w_pass = np.logspace(np.log10(wc * 1e-3), np.log10(wc), 2000)
    m_pass = analyze(proto, w=w_pass).mag_db
    assert m_pass.max() <= 1e-6 and m_pass.min() >= -rp - 1e-6

    # Find the stopband onset: first frequency from which |H| never exceeds
    # -Rs again (the transition band lies between wc and this point).
    w_scan = np.logspace(np.log10(wc * 1.01), np.log10(wc * 300), 20000)
    m_scan = analyze(proto, w=w_scan).mag_db
    below = np.nonzero(m_scan <= -rs + 1e-6)[0]
    assert len(below), "response must reach -Rs somewhere beyond the edge"
    onset = below[0]
    assert np.all(m_scan[onset:] <= -rs + 1e-6), \
        "beyond the onset the response must stay in the stopband"
    # Just before the onset we are still in the transition (above -Rs).
    assert onset > 0 and m_scan[onset - 1] > -rs
    # Equiripple: peaks touch -Rs, and transmission zeros dip far below it.
    assert m_scan[onset:].max() == pytest.approx(-rs, abs=1e-3)
    assert m_scan[onset:].min() < -rs - 20, "stopband must contain zeros"


@pytest.mark.parametrize("n", [3, 4, 5])
def test_elliptic_zeros_on_jw_axis(n):
    from filterbench.core.prototype import _elliptic_lp
    z, p, g = _elliptic_lp(n, 1.0, 50.0)
    assert np.all(np.abs(np.real(z)) < 1e-12)
    assert len(z) == (n - 1 if n % 2 else n)


def test_elliptic_odd_dc_unity_even_dc_minus_rp():
    """Odd order: |H(0)| = 1; even order: |H(0)| = -Rp (the passband touches
    its minimum at DC).  Evaluated from the zpk model, not the raw gain k."""
    from filterbench.core.prototype import _elliptic_lp
    rp = 2.0

    def dc_gain(n):
        z, p, g = _elliptic_lp(n, rp, 50.0)
        num = np.prod(-z) if len(z) else 1.0
        den = np.prod(-p)
        return abs(g * num / den)

    assert 20 * np.log10(dc_gain(3)) == pytest.approx(0.0, abs=1e-9)
    assert 20 * np.log10(dc_gain(4)) == pytest.approx(-rp, abs=1e-9)


def test_elliptic_rejects_bad_specs():
    from filterbench.core.prototype import _elliptic_lp
    with pytest.raises(ValueError):
        _elliptic_lp(4, 0.0, 40.0)     # rp must be > 0
    with pytest.raises(ValueError):
        _elliptic_lp(4, 40.0, 10.0)    # rs must exceed rp


# ---------------------------------------------------------------------------
# Band-type transforms with finite-zero prototypes (Cheb II / elliptic)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", [Approximation.CHEBYSHEV2,
                                    Approximation.ELLIPTIC])
def test_bandstop_equals_lp_composition(approx):
    """H_BS(s) must equal H_LP(bw·s/(s²+w0²)) pointwise — verifies the zero
    mapping in _lp_to_bandstop for prototypes with finite jw zeros."""
    from filterbench.core.prototype import prototype_for_approx
    spec = FilterSpec(approx=approx, ftype=FilterType.BANDSTOP, order=3,
                      cutoff_hz=500, cutoff2_hz=2000,
                      rp_db=1.0, rs_db=40, fstop_hz=3000)
    proto = design_prototype(spec)
    lp = prototype_for_approx(approx, 3, spec)
    w0 = np.sqrt(spec.omega_c() * spec.omega_c2())
    bw = spec.omega_c2() - spec.omega_c()

    def evalzpk(z, p, g, s):
        s = np.asarray(s)
        num = (np.prod(s[:, None] - np.asarray(z)[None, :], axis=1)
               if len(z) else np.ones(len(s), dtype=complex))
        den = np.prod(s[:, None] - np.asarray(p)[None, :], axis=1)
        return g * num / den

    w = np.logspace(np.log10(50), np.log10(2e5), 400)
    s = 1j * w
    u = bw * s / (s**2 + w0**2)
    h1 = evalzpk(proto.zeros, proto.poles, proto.gain, s)
    h2 = evalzpk(lp.zeros, lp.poles, lp.gain, u)
    assert np.allclose(20 * np.log10(np.abs(h1)), 20 * np.log10(np.abs(h2)),
                       atol=1e-8)


@pytest.mark.parametrize("approx", [Approximation.CHEBYSHEV2,
                                    Approximation.ELLIPTIC])
def test_band_types_stable_and_notched(approx):
    """Bandpass/bandstop realizations of finite-zero prototypes stay stable
    and bandstop keeps a deep null at the band center."""
    kw = dict(rs_db=40.0)
    if approx is Approximation.ELLIPTIC:
        kw.update(rp_db=1.0)
    # bandpass
    spec = FilterSpec(approx=approx, ftype=FilterType.BANDPASS, order=2,
                      cutoff_hz=500, cutoff2_hz=2000, **kw)
    proto = design_prototype(spec)
    assert np.all(np.real(proto.poles) < 0)
    assert len(proto.poles) == 4 and len(proto.zeros) == 4
    # bandstop: deep null at geometric center, 0 dB far from the band
    spec = FilterSpec(approx=approx, ftype=FilterType.BANDSTOP, order=2,
                      cutoff_hz=500, cutoff2_hz=2000, **kw)
    proto = design_prototype(spec)
    assert np.all(np.real(proto.poles) < 0)
    w0 = np.sqrt(spec.omega_c() * spec.omega_c2())
    center = analyze(proto, w=np.array([w0])).mag_db[0]
    far = analyze(proto, w=np.array([w0 * 30])).mag_db[0]
    assert center < far - 30, "bandstop must null deeply at the band center"
    assert far == pytest.approx(0.0, abs=1.0), "HF must pass at ~0 dB"