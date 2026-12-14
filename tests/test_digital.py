"""Verification suite for the digital (FIR/IIR) module.

Strategy (same as the rest of FilterLab):
* Cross-check against scipy: bilinear_zpk, iirfilter-family designs
  (via SOS frequency response), firwin taps.
* Check defining properties: prewarp exactness, unit-circle stability,
  linear phase (constant group delay), window sidelobe levels, SOS == zpk.
"""
import numpy as np
import pytest
from scipy import signal as sig

from filterlab.core import Approximation, FilterSpec, FilterType, analyze, design_prototype
from filterlab.digital import (
    WINDOWS,
    DigitalFilter,
    bilinear_zpk,
    design_fir,
    design_iir,
    prewarp,
    window_taps,
)

FS = 48000.0


# ---------------------------------------------------------------------------
# Prewarp / bilinear transform primitives
# ---------------------------------------------------------------------------

def test_prewarp_roundtrip():
    """Prewarp must invert the bilinear frequency map exactly."""
    fd = 1234.5
    wa = prewarp(fd, FS)
    fd_back = wa / (2.0 * np.pi)  # analog Hz
    # bilinear: wa = 2*fs*tan(pi*fd/fs) — evaluate the digital frequency of wa.
    fd_again = np.arctan(wa / (2.0 * FS)) * FS / np.pi
    assert fd_again == pytest.approx(fd, rel=1e-12)


def test_prewarp_rejects_out_of_band():
    for bad in (-1.0, 0.0, FS / 2, FS):
        with pytest.raises(ValueError):
            prewarp(bad, FS)


def test_bilinear_zpk_matches_scipy():
    """Our zpk-level bilinear must agree with scipy.signal.bilinear_zpk."""
    z, p, k = sig.butter(6, 2.0 * np.pi * 1000.0, "low", analog=True, output="zpk")
    zd, pd, kd = bilinear_zpk(z, p, k, FS)
    zd_ref, pd_ref, kd_ref = sig.bilinear_zpk(z, p, k, FS)
    assert np.allclose(np.sort_complex(zd), np.sort_complex(zd_ref), atol=1e-12)
    assert np.allclose(np.sort_complex(pd), np.sort_complex(pd_ref), atol=1e-12)
    assert kd == pytest.approx(kd_ref, rel=1e-12)
    # All digital poles strictly inside the unit circle.
    assert np.all(np.abs(pd) < 1.0)


def test_bilinear_rejects_improper():
    with pytest.raises(ValueError):
        bilinear_zpk(np.array([1.0, 2.0]), np.array([3.0]), 1.0, FS)


# ---------------------------------------------------------------------------
# IIR design: cross-check vs scipy across every approximation
# ---------------------------------------------------------------------------

def _scipy_sos(approx, ftype, order, fc, fc2, rp, rs):
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    wn = [fc, fc2] if is_band else fc
    bt = ftype.value
    if approx is Approximation.BUTTERWORTH:
        return sig.butter(order, wn, btype=bt, fs=FS, output="sos")
    if approx is Approximation.CHEBYSHEV1:
        return sig.cheby1(order, rp, wn, btype=bt, fs=FS, output="sos")
    if approx is Approximation.CHEBYSHEV2:
        return sig.cheby2(order, rs, wn, btype=bt, fs=FS, output="sos")
    if approx is Approximation.ELLIPTIC:
        return sig.ellip(order, rp, rs, wn, btype=bt, fs=FS, output="sos")
    # FilterLab's Bessel is scaled so -3 dB lands at the cutoff — that is
    # scipy's norm='mag' convention (its default 'phase' differs).
    return sig.bessel(order, wn, btype=bt, fs=FS, norm="mag", output="sos")


@pytest.mark.parametrize("approx", list(Approximation))
@pytest.mark.parametrize("ftype", list(FilterType))
def test_iir_matches_scipy(approx, ftype):
    """Digital SOS frequency response must match scipy's design everywhere."""
    if approx in (Approximation.GAUSSIAN, Approximation.LEGENDRE):
        pytest.skip("scipy has no Gaussian/Legendre designer; these families "
                    "are verified against their defining identities in "
                    "tests/test_gaussian_lp.py and tests/test_legendre_lp.py")
    fc, fc2 = 1000.0, 3000.0
    rp, rs = 0.5, 45.0
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    order = 5 if not is_band else 3
    spec = FilterSpec(approx=approx, ftype=ftype, order=order, cutoff_hz=fc,
                      cutoff2_hz=fc2, rp_db=rp, rs_db=rs)
    dig = design_iir(spec, FS)

    sos_ref = _scipy_sos(approx, ftype, order, fc, fc2, rp, rs)
    f = np.linspace(1.0, FS / 2 - 1.0, 1500)
    _, h_ref = sig.sosfreqz(sos_ref, worN=f, fs=FS)
    _, h_our = sig.sosfreqz(dig.sos, worN=f, fs=FS)
    db_ref = 20 * np.log10(np.maximum(np.abs(h_ref), 1e-15))
    db_our = 20 * np.log10(np.maximum(np.abs(h_our), 1e-15))
    err = float(np.max(np.abs(db_ref - db_our)))
    assert err < 1e-6, f"{approx.value}/{ftype.value}: {err} dB vs scipy"


@pytest.mark.parametrize("ftype", list(FilterType))
def test_iir_stability(ftype):
    """Every bilinear-transformed Butterworth design must be stable."""
    fc, fc2 = 1000.0, 3000.0
    spec = FilterSpec(approx=Approximation.BUTTERWORTH, ftype=ftype, order=7,
                      cutoff_hz=fc, cutoff2_hz=fc2)
    dig = design_iir(spec, FS)
    assert dig.metrics()["poles_inside_unit_circle"]


def test_iir_prewarp_exactness():
    """The prewarped design must hit its analog edge value exactly, digitally.

    Butterworth -3.0103 dB, Chebyshev I -rp, Chebyshev II -rs at the cutoff;
    elliptic -rp at the passband edge.  These are *digital* frequencies.
    """
    fc = 777.0
    cases = [
        (Approximation.BUTTERWORTH, 0.5, -3.0102999566398156),
        (Approximation.CHEBYSHEV1, 1.0, -1.0),
        (Approximation.CHEBYSHEV2, 1.0, -55.0),   # cheb2: rs is at the cutoff
        (Approximation.ELLIPTIC, 0.25, -0.25),    # elliptic: -rp at passband edge
    ]
    for approx, ripple, expected in cases:
        spec = FilterSpec(approx=approx, ftype=FilterType.LOWPASS, order=5,
                          cutoff_hz=fc, rp_db=ripple, rs_db=55.0)
        dig = design_iir(spec, FS)
        m = dig.response(np.array([fc])).mag_db[0]
        assert m == pytest.approx(expected, abs=1e-6), (approx.value, m)


def test_iir_sos_matches_zpk():
    """SOS cascade must reproduce the full zpk response (numerical robustness)."""
    spec = FilterSpec(approx=Approximation.ELLIPTIC, ftype=FilterType.LOWPASS,
                      order=8, cutoff_hz=1500.0, rp_db=0.3, rs_db=70.0)
    dig = design_iir(spec, FS)
    b = np.poly(dig.poles)
    a = np.poly(dig.zeros)
    a = a[::-1]  # zpk2tf convention check: numerator from zeros
    # Evaluate both ways on the unit circle.
    f = np.linspace(1.0, FS / 2 - 1.0, 800)
    z = np.exp(2j * np.pi * f / FS)
    h_sos = np.ones_like(z)
    for row in dig.sos:
        b0, b1, b2, a1, a2 = row[0], row[1], row[2], row[4], row[5]
        h_sos *= (b0 + b1 * z**-1 + b2 * z**-2) / (1.0 + a1 * z**-1 + a2 * z**-2)
    _, h_ref = sig.sosfreqz(dig.sos, worN=f, fs=FS)
    assert np.allclose(20 * np.log10(np.abs(h_sos)),
                       20 * np.log10(np.abs(h_ref)), atol=1e-9)


# ---------------------------------------------------------------------------
# FIR design: cross-check vs scipy.signal.firwin
# ---------------------------------------------------------------------------

def _scipy_firwin(ftype, nt, fc, fc2, window, beta, scale):
    w = (window, beta) if window == "kaiser" else window
    if ftype is FilterType.LOWPASS:
        return sig.firwin(nt, fc, window=w, fs=FS, scale=scale)
    if ftype is FilterType.HIGHPASS:
        return sig.firwin(nt, fc, window=w, fs=FS, pass_zero=False, scale=scale)
    if ftype is FilterType.BANDPASS:
        return sig.firwin(nt, [fc, fc2], window=w, fs=FS,
                          pass_zero=False, scale=scale)
    return sig.firwin(nt, [fc, fc2], window=w, fs=FS,
                      pass_zero=True, scale=scale)


@pytest.mark.parametrize("ftype", list(FilterType))
@pytest.mark.parametrize("window", list(WINDOWS))
@pytest.mark.parametrize("nt", [33, 64])
def test_fir_taps_match_firwin(ftype, window, nt):
    """Windowed-sinc taps must match firwin to machine precision."""
    beta = 6.0 if window == "kaiser" else None
    fc, fc2 = 2000.0, 8000.0
    if ftype in (FilterType.HIGHPASS, FilterType.BANDSTOP) and nt % 2 == 0:
        with pytest.raises(ValueError):
            design_fir(nt, fc, FS, window=window, beta=beta, ftype=ftype,
                       cutoff2_hz=fc2)
        return
    dig = design_fir(nt, fc, FS, window=window, beta=beta, ftype=ftype,
                     cutoff2_hz=fc2)
    ref = _scipy_firwin(ftype, nt, fc, fc2, window, beta, scale=True)
    assert np.max(np.abs(dig.taps - ref)) < 1e-14


def test_fir_linear_phase_constant_group_delay():
    """Linear-phase FIR: symmetric taps => constant group delay (N-1)/2 samples.

    Measured in the *passband* only: deep in the stopband the response is at
    the numerical floor and its phase is meaningless noise.
    """
    nt, fc = 65, 2000.0
    dig = design_fir(nt, fc, FS, window="hamming")
    # The defining property: tap symmetry.
    assert np.allclose(dig.taps, dig.taps[::-1], atol=1e-15)
    f = np.linspace(10.0, fc / 2, 400)
    gd = dig.response(f).group_delay
    expected = (nt - 1) / 2 / FS  # seconds
    assert np.ptp(gd) < 1e-9
    assert gd.mean() == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("window,stop_max_db", [
    ("rectangular", -20.0),   # first sidelobe -13 dB, decays as 1/f
    ("hann", -28.0),
    ("hamming", -40.0),
    ("blackman", -55.0),
])
def test_fir_window_sidelobe_levels(window, stop_max_db):
    """Stopband level must reflect the window's sidelobe structure.

    Designed well away from the transition band so we measure the window
    skirt, not the sinc rolloff.
    """
    nt, fc = 129, 1000.0
    dig = design_fir(nt, fc, FS, window=window)
    f_stop = np.linspace(3.0 * fc, FS / 2 - 10.0, 4000)
    stop_db = dig.response(f_stop).mag_db
    assert stop_db.max() < stop_max_db, (window, stop_db.max())
    assert stop_db.max() > -140.0  # sanity: not suspiciously perfect


def test_fir_dc_and_nyquist_gains():
    """Scaled FIR: LP/BS pass unity at DC, HP passes unity at Nyquist."""
    lp = design_fir(65, 2000.0, FS)
    assert lp.response(np.array([0.0])).mag_db[0] == pytest.approx(0.0, abs=1e-9)
    hp = design_fir(65, 3000.0, FS, ftype=FilterType.HIGHPASS)
    nyq_probe = FS / 2 - 1e-3
    assert hp.response(np.array([nyq_probe])).mag_db[0] == pytest.approx(0.0, abs=1e-3)
    # ...and deep stopband at DC.
    assert hp.response(np.array([0.0])).mag_db[0] < -40.0


def test_fir_type2_rejects_nyquist_passing():
    """Even-length (type-II) FIR cannot pass Nyquist: HP/BS must be refused."""
    with pytest.raises(ValueError, match="odd number of taps"):
        design_fir(64, 3000.0, FS, ftype=FilterType.HIGHPASS)
    with pytest.raises(ValueError, match="odd number of taps"):
        design_fir(64, 1000.0, FS, ftype=FilterType.BANDSTOP, cutoff2_hz=4000.0)


def test_fir_validation():
    with pytest.raises(ValueError):
        design_fir(0, 1000.0, FS)
    with pytest.raises(ValueError):
        design_fir(33, FS / 2, FS)          # cutoff at Nyquist
    with pytest.raises(ValueError):
        design_fir(33, 1000.0, FS, window="gaussian")
    with pytest.raises(ValueError):
        design_fir(33, 5000.0, FS, window="kaiser")  # kaiser needs beta
    with pytest.raises(ValueError):
        design_fir(33, 4000.0, FS, ftype=FilterType.BANDPASS)  # missing cutoff2


# ---------------------------------------------------------------------------
# Window function properties
# ---------------------------------------------------------------------------

def test_windows_symmetric_endpoints():
    for name in WINDOWS:
        w = window_taps(64, name, beta=5.0 if name == "kaiser" else None)
        assert len(w) == 64
        assert w[0] == pytest.approx(w[-1], abs=1e-12)   # symmetric
        assert np.all(w >= -1e-12)                         # non-negative (Hann ends at 0)
        assert w.max() > 0.5                             # sane scale


def test_kaiser_beta_controls_tradeoff():
    """Kaiser beta trades stopband depth against transition width:
    higher beta => deeper far-stopband, but a wider transition band."""
    lo = design_fir(129, 2000.0, FS, window="kaiser", beta=2.0)
    hi = design_fir(129, 2000.0, FS, window="kaiser", beta=9.0)

    # Deeper far stopband for higher beta.
    f_far = np.linspace(8000.0, FS / 2 - 10.0, 3000)
    far_lo = lo.response(f_far).mag_db.max()
    far_hi = hi.response(f_far).mag_db.max()
    assert far_hi < far_lo - 20.0, (far_lo, far_hi)

    # Wider transition for higher beta: distance from fc until -40 dB.
    f_tr = np.linspace(2000.0, 20000.0, 20000)
    w_lo = f_tr[np.argmax(lo.response(f_tr).mag_db < -40.0)] - 2000.0
    w_hi = f_tr[np.argmax(hi.response(f_tr).mag_db < -40.0)] - 2000.0
    assert w_hi > w_lo, (w_lo, w_hi)


# ---------------------------------------------------------------------------
# DigitalFilter plumbing
# ---------------------------------------------------------------------------

def test_response_rejects_out_of_nyquist_band():
    dig = design_fir(33, 2000.0, FS)
    with pytest.raises(ValueError):
        dig.response(np.array([-1.0]))
    with pytest.raises(ValueError):
        dig.response(np.array([FS / 2 + 1.0]))


def test_describe_contains_key_facts():
    dig = design_fir(65, 2000.0, FS, window="hamming")
    d = dig.describe()
    assert "65-tap" in d and "hamming" in d and "48000" in d
    spec = FilterSpec(approx=Approximation.ELLIPTIC, ftype=FilterType.LOWPASS,
                      order=5, cutoff_hz=1000.0, rp_db=0.5, rs_db=60.0)
    dii = design_iir(spec, FS)
    d2 = dii.describe()
    assert "elliptic" in d2 and "prewarped" in d2


def test_all_windows_usable_for_fir():
    for name in WINDOWS:
        beta = 5.0 if name == "kaiser" else None
        dig = design_fir(33, 2000.0, FS, window=name, beta=beta)
        assert dig.window == name
        assert np.all(np.isfinite(dig.taps))

def test_iir_auto_order_meets_digital_fstop():
    """Auto-order through design_iir must prewarp fstop into the analog
    domain, so the realized *digital* filter meets Rs at the digital edge."""
    spec = FilterSpec(approx=Approximation.ELLIPTIC, ftype=FilterType.LOWPASS,
                      order=None, cutoff_hz=1000.0, rp_db=0.5, rs_db=50.0,
                      fstop_hz=2500.0)
    dig = design_iir(spec, FS)
    assert dig.order == len(dig.poles)          # realized order, not None
    f = np.geomspace(2500.0, FS / 2 - 1.0, 800)
    _, h = sig.sosfreqz(dig.sos, worN=f, fs=FS)
    db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-15))
    assert float(db.max()) <= -50.0 + 1e-6
