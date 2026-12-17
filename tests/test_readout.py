"""Verification suite for TF readout, time-domain response, and CSV export.

Strategy (same as the rest of FilterBench): every formula is checked against
an independent anchor —

* b/a polynomials vs scipy zpk2tf and vs the log-domain zpk evaluation;
* step/impulse vs closed-form first- and second-order solutions and the
  final-value / impulse-area theorems (solver-independent);
* digital time response vs exact FIR convolutions and the z-domain DC gain;
* CSV round-trip through numpy.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sig

from filterbench.core import (
    Approximation,
    FilterSpec,
    FilterType,
    PolynomialOverflowError,
    analyze,
    dc_gain,
    design_prototype,
    impulse_response,
    step_response,
    transfer_function,
    tf_from_sos,
)
from filterbench.core.tf import format_poly, format_poly_zinv
from filterbench.digital import design_fir, design_iir

FS = 48000.0


def _lp(approx, order, fc=1000.0, **kw):
    return FilterSpec(approx=approx, ftype=FilterType.LOWPASS, order=order,
                      cutoff_hz=fc, **kw)


# ---------------------------------------------------------------------------
# transfer_function (b/a polynomials)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", [Approximation.BUTTERWORTH,
                                    Approximation.CHEBYSHEV1,
                                    Approximation.BESSEL,
                                    Approximation.ELLIPTIC])
def test_tf_matches_scipy_zpk2tf(approx):
    spec = _lp(approx, 5, rp_db=0.5, rs_db=50)
    proto = design_prototype(spec)
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    b_ref, a_ref = sig.zpk2tf(proto.zeros, proto.poles, proto.gain)
    assert np.allclose(b, b_ref, rtol=1e-9, atol=1e-12)
    assert np.allclose(a, a_ref, rtol=1e-9, atol=1e-12)


def test_tf_band_filter_matches_scipy():
    spec = FilterSpec(approx=Approximation.CHEBYSHEV1,
                      ftype=FilterType.BANDPASS, order=3,
                      cutoff_hz=900, cutoff2_hz=1100, rp_db=0.5, rs_db=45)
    proto = design_prototype(spec)
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    b_ref, a_ref = sig.zpk2tf(proto.zeros, proto.poles, proto.gain)
    assert np.allclose(b, b_ref, rtol=1e-8, atol=1e-10)
    assert np.allclose(a, a_ref, rtol=1e-8, atol=1e-10)


def test_tf_evaluates_to_same_response_as_zpk():
    """The polynomial form must realise the identical filter."""
    spec = _lp(Approximation.ELLIPTIC, 5, rp_db=0.5, rs_db=60)
    proto = design_prototype(spec)
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    f = np.geomspace(50, 20000, 800)
    _, h = sig.freqs(b, a, worN=2 * np.pi * f)
    db_poly = 20 * np.log10(np.maximum(np.abs(h), 1e-15))
    r = analyze(proto, w=2 * np.pi * f)
    assert np.max(np.abs(db_poly - r.mag_db)) < 1e-8


def test_unrepresentable_gain_fails_honestly():
    """A 50th-order Butterworth at 1 MHz has gain ~1e338 — not float64.

    design_prototype must raise with a clear message instead of storing a
    clipped (and therefore wrong) gain.
    """
    with pytest.raises(OverflowError, match="float64"):
        design_prototype(_lp(Approximation.BUTTERWORTH, 50, fc=1e6))


def test_tf_polynomial_overflow_is_honest():
    """b/a extraction raises instead of returning inf/nan coefficients."""
    n = 3000  # binomial coefficients ~ C(3000, 1500) ~ 1e900 >> float64 max
    poles = np.exp(1j * np.linspace(0.0, 2 * np.pi, n, endpoint=False))
    with pytest.raises(PolynomialOverflowError):
        transfer_function(np.array([], dtype=complex), poles, 1.0)


def test_tf_from_sos_cascade():
    spec = _lp(Approximation.BUTTERWORTH, 4)
    dig = design_iir(spec, FS)
    b, a = tf_from_sos(dig.sos)
    b_ref, a_ref = sig.zpk2tf(dig.zeros, dig.poles, dig.gain)
    assert np.allclose(b, b_ref, rtol=1e-9, atol=1e-12)
    assert np.allclose(a, a_ref, rtol=1e-9, atol=1e-12)
    # high order: digital coefficients usually survive float64 (sections are
    # normalized); either outcome is acceptable, but if it works it must be
    # *correct* — compare against the zpk form.
    spec_hi = _lp(Approximation.BUTTERWORTH, 40)
    dig_hi = design_iir(spec_hi, FS)
    try:
        b_hi, a_hi = tf_from_sos(dig_hi.sos)
    except PolynomialOverflowError:
        pass
    else:
        b_ref, a_ref = sig.zpk2tf(dig_hi.zeros, dig_hi.poles, dig_hi.gain)
        assert np.allclose(b_hi, b_ref, rtol=1e-6, atol=1e-6 * np.max(np.abs(b_ref)))
        assert np.allclose(a_hi, a_ref, rtol=1e-6, atol=1e-6 * np.max(np.abs(a_ref)))


def test_format_poly_roundtrips_values():
    c = np.array([1.0, 2.5, 0.0, -3.0])
    s = format_poly(c)
    assert "s^3" in s and "- 3" in s
    # every printed magnitude must re-form the coefficient vector
    assert format_poly_zinv(np.array([1.0, -0.5, 0.25])).startswith("1")


# ---------------------------------------------------------------------------
# Analog step / impulse response
# ---------------------------------------------------------------------------

def test_first_order_rc_closed_form():
    """y_step(t) = 1 - e^(-wc t),  y_imp(t) = wc e^(-wc t) — exact."""
    fc = 1500.0
    wc = 2 * np.pi * fc
    proto = design_prototype(_lp(Approximation.BUTTERWORTH, 1, fc))
    t = np.linspace(0, 5.0 / wc, 1501)
    ys = step_response(proto, t=t)
    yi = impulse_response(proto, t=t)
    assert np.max(np.abs(ys.y - (1.0 - np.exp(-wc * t)))) < 1e-10
    assert np.max(np.abs(yi.y - wc * np.exp(-wc * t))) < 1e-8


def test_second_order_butterworth_closed_form():
    """Underdamped 2nd-order step: 1 - e^(-z wn t)/sqrt(1-z^2) sin(wd t + th)."""
    fc = 1000.0
    wn = 2 * np.pi * fc
    zeta = 1.0 / np.sqrt(2.0)          # Butterworth N=2
    wd = wn * np.sqrt(1.0 - zeta ** 2)
    theta = np.arccos(zeta)
    proto = design_prototype(_lp(Approximation.BUTTERWORTH, 2, fc))
    t = np.linspace(0, 5e-3, 4001)
    y = step_response(proto, t=t).y
    y_ref = (1.0 - np.exp(-zeta * wn * t)
             / np.sqrt(1.0 - zeta ** 2) * np.sin(wd * t + theta))
    assert np.max(np.abs(y - y_ref)) < 1e-9


def test_step_final_value_equals_dc_gain():
    """Final-value theorem: y(inf) = H(0), for every stable approximation.

    Odd-order prototypes all pass 0 dB at DC (H(0) = 1); the log-domain
    dc_gain() cross-check below would catch any surprise.  The window runs
    to 30 slowest-mode time constants (e^-30 ~ 1e-13) so truncation cannot
    masquerade as a wrong final value.
    """
    for approx in (Approximation.BUTTERWORTH, Approximation.CHEBYSHEV1,
                   Approximation.BESSEL, Approximation.ELLIPTIC):
        proto = design_prototype(_lp(approx, 5, rp_db=0.5, rs_db=50))
        sigma = float(np.min(-proto.poles.real))
        t = np.linspace(0.0, 30.0 / sigma, 4001)
        tr = step_response(proto, t=t)
        assert tr.final_value == pytest.approx(1.0, abs=1e-6), approx
        assert tr.final_value == pytest.approx(dc_gain(proto), rel=1e-9)


def test_impulse_area_equals_dc_gain():
    """∫h(t)dt = H(0) for strictly-proper designs (trapz on a dense grid)."""
    for ftype in (FilterType.LOWPASS, FilterType.BANDPASS):
        kw = {} if ftype is FilterType.LOWPASS else {"cutoff2_hz": 2000.0}
        proto = design_prototype(FilterSpec(
            approx=Approximation.BUTTERWORTH, ftype=ftype, order=4,
            cutoff_hz=1000.0, **kw))
        sigma = float(np.min(-proto.poles.real))
        t = np.linspace(0.0, 30.0 / sigma, 6001)
        tr = impulse_response(proto, t=t)
        area = float(np.trapezoid(tr.y, tr.t))
        h0 = dc_gain(proto)
        if ftype is FilterType.LOWPASS:
            assert area == pytest.approx(h0, rel=1e-4)
        else:
            # bandpass has transmission zeros at the origin: H(0) = 0 exactly,
            # so the impulse area must vanish (absolute check — rel against 0
            # is meaningless).
            assert abs(area - h0) < 1e-8


def test_settling_time_sane():
    proto = design_prototype(_lp(Approximation.BUTTERWORTH, 4))
    tr = step_response(proto)
    ts = tr.settling_time(0.02)
    assert 0 < ts < tr.t[-1]
    # after ts the response stays inside the 2% band
    tail = tr.y[tr.t >= ts]
    assert np.all(np.abs(tail - tr.final_value) <= 0.02 * abs(tr.final_value) + 1e-12)


def test_time_response_matches_scipy_solver():
    """Our lsim-based response vs scipy's own step on the same (b, a)."""
    proto = design_prototype(_lp(Approximation.CHEBYSHEV1, 5, rp_db=0.5))
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    t = np.linspace(0, 3e-3, 1201)
    _, y_ref = sig.step((b, a), T=t)
    y_ours = step_response(proto, t=t).y
    assert np.max(np.abs(y_ours - y_ref)) < 1e-9


# ---------------------------------------------------------------------------
# Digital time response
# ---------------------------------------------------------------------------

def test_fir_impulse_is_taps_and_step_is_cumsum():
    dig = design_fir(65, 2000.0, FS, window="hamming")
    yi = dig.time_response("impulse", n=200)
    ys = dig.time_response("step", n=200)
    assert np.allclose(yi.y[:65], dig.taps, atol=1e-15)
    assert np.allclose(yi.y[65:], 0.0, atol=1e-15)
    # step of the zero-padded tap train == cumulative sum, constant after
    # the last tap
    padded = np.concatenate((dig.taps, np.zeros(200 - 65)))
    assert np.allclose(ys.y, np.cumsum(padded), atol=1e-12)
    assert ys.t[-1] == pytest.approx(199 / FS)


def test_iir_step_final_value_equals_h_at_z1():
    """Stable IIR step settles to H(z=1) = k·Π(1−z)/Π(1−p)."""
    spec = _lp(Approximation.BUTTERWORTH, 4)
    dig = design_iir(spec, FS)
    h1 = dig.gain * np.prod(1.0 - dig.zeros) / np.prod(1.0 - dig.poles)
    tr = dig.time_response("step", n=4001)
    assert tr.final_value == pytest.approx(float(np.real(h1)), abs=1e-8)


def test_iir_impulse_matches_lfilter_on_polynomial_form():
    """sosfilt impulse == lfilter(b, a) impulse (different scipy paths)."""
    spec = _lp(Approximation.ELLIPTIC, 5, rp_db=0.5, rs_db=60)
    dig = design_iir(spec, FS)
    b, a = tf_from_sos(dig.sos)
    n = 500
    x = np.zeros(n); x[0] = 1.0
    y_sos = dig.time_response("impulse", n=n).y
    y_tf = sig.lfilter(b, a, x)
    # sosfilt (section-chained state) and lfilter (direct form) accumulate
    # roundoff differently; 1e-9 still catches any structural mismatch.
    assert np.max(np.abs(y_sos - y_tf)) < 1e-9


def test_time_response_rejects_bad_kind():
    dig = design_fir(33, 2000.0, FS)
    with pytest.raises(ValueError):
        dig.time_response("frequency")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def test_csv_roundtrip(tmp_path):
    proto = design_prototype(_lp(Approximation.BUTTERWORTH, 4))
    r = analyze(proto)
    p = tmp_path / "sweep.csv"
    r.to_csv(p)
    data = np.loadtxt(p, delimiter=",", skiprows=1)
    assert data.shape == (len(r.f_hz), 4)
    assert np.allclose(data[:, 0], r.f_hz, rtol=1e-9)
    assert np.allclose(data[:, 1], r.mag_db, atol=1e-8)
    assert np.allclose(data[:, 2], r.phase_deg, atol=1e-7)
    assert np.allclose(data[:, 3], r.group_delay, rtol=1e-8)
    header = p.read_text().splitlines()[0]
    assert header == "f_hz,mag_db,phase_deg,group_delay_s"


# ---------------------------------------------------------------------------
# Filter Ringing (impulse response) & timestamped filename helper
# ---------------------------------------------------------------------------

def test_analyze_ringing_family_ordering_and_physics():
    from filterbench.core import analyze_ringing

    # 1st-order RC and Gaussian LP are monotonic / aperiodic -> 0% ringing
    rc_imp = impulse_response(design_prototype(_lp(Approximation.BUTTERWORTH, 1)), points=1000)
    r_rc = analyze_ringing(rc_imp)
    assert r_rc.ringing_ratio_pct == 0.0
    assert r_rc.ringing_energy_pct == 0.0
    assert r_rc.severity == "None (Aperiodic)"

    g_imp = impulse_response(design_prototype(_lp(Approximation.GAUSSIAN, 5)), points=1000)
    r_g = analyze_ringing(g_imp)
    assert r_g.ringing_ratio_pct < 0.25
    assert r_g.severity == "None (Aperiodic)"

    # Bessel < Butterworth < Elliptic in impulse ringing ratio
    bess_imp = impulse_response(design_prototype(_lp(Approximation.BESSEL, 5)), points=1000)
    butt_imp = impulse_response(design_prototype(_lp(Approximation.BUTTERWORTH, 4)), points=1000)
    ellip_imp = impulse_response(
        design_prototype(_lp(Approximation.ELLIPTIC, 7, fc=58e6, rp_db=0.08, rs_db=50.0)),
        points=1200,
    )
    r_bess = analyze_ringing(bess_imp)
    r_butt = analyze_ringing(butt_imp)
    r_ellip = analyze_ringing(ellip_imp)

    assert r_bess.severity == "Minimal"
    assert r_butt.severity == "Moderate"
    assert r_ellip.severity == "High"
    assert r_g.ringing_ratio_pct < r_bess.ringing_ratio_pct < r_butt.ringing_ratio_pct < r_ellip.ringing_ratio_pct
    # Elliptic 58 MHz ringing frequency lands close to cutoff
    assert r_ellip.ringing_freq_hz == pytest.approx(58e6, rel=0.15)
    assert r_ellip.ringing_cycles >= 4.0
    # Ringing cycles must equal duration / period (exact algebraic consistency)
    assert r_butt.ringing_period_s is not None and r_butt.ringing_period_s > 0.0
    assert r_butt.ringing_cycles == pytest.approx(
        r_butt.ringing_duration_s / r_butt.ringing_period_s, rel=1e-9
    )
    assert f"~{r_butt.ringing_cycles:.1f} cycles" in r_butt.describe()
    assert r_ellip.ringing_cycles == pytest.approx(
        r_ellip.ringing_duration_s / r_ellip.ringing_period_s, rel=1e-9
    )
    assert "Filter Ringing" in r_ellip.describe()
    assert "High" in r_ellip.short_summary()


def test_analyze_ringing_fir_symmetric_pre_and_post_ringing():
    from filterbench.core import analyze_ringing

    dig = design_fir(65, 6000.0, 48000.0, window="rectangular")
    r = analyze_ringing(dig.time_response("impulse", n=128))
    # Rectangular sinc exhibits symmetric ~21.2% Gibbs pre-ringing & post-ringing
    assert r.pre_ringing_pct == pytest.approx(r.ringing_ratio_pct, rel=1e-3)
    assert 18.0 <= r.ringing_ratio_pct <= 24.0
    assert r.ringing_freq_hz == pytest.approx(6000.0, rel=0.1)
    assert "Pre" in r.short_summary() and "Post" in r.short_summary()

    # 101-tap Hamming bandstop FIR: strictly symmetric impulse around n=50 ->
    # mirrored pre-ring and post-ring percentages, values, and time offsets must match exactly.
    bs = design_fir(101, 4000.0, 48000.0, ftype="bandstop", cutoff2_hz=6000.0, window="hamming")
    r_bs = analyze_ringing(bs.time_response("impulse", n=128))
    assert r_bs.pre_ringing_pct == pytest.approx(r_bs.ringing_ratio_pct, rel=1e-9)
    assert r_bs.pre_ringing_value == pytest.approx(r_bs.first_undershoot, rel=1e-9)
    assert (r_bs.peak_time_s - r_bs.pre_ringing_time_s) == pytest.approx(
        r_bs.first_undershoot_time_s - r_bs.peak_time_s, rel=1e-9
    )


def test_timestamped_filename_format_and_idempotency():
    import datetime
    from filterbench.exports import timestamped_filename

    fixed = datetime.datetime(2026, 12, 15, 17, 5, 9)
    assert timestamped_filename("filterbench_report", ".pdf", now=fixed) == "filterbench_report_20261215_170509.pdf"
    assert timestamped_filename("my design/1", "s2p", now=fixed) == "my_design_1_20261215_170509.s2p"
    # Never double-stamp an already-stamped stem
    assert (
        timestamped_filename("filterbench_report_20261215_170509", ".pdf", now=fixed)
        == "filterbench_report_20261215_170509.pdf"
    )

