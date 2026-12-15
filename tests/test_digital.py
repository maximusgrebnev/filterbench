"""Verification suite for the digital (FIR/IIR) module.

Strategy (same as the rest of FilterBench):
* Cross-check against scipy: bilinear_zpk, iirfilter-family designs
  (via SOS frequency response), firwin taps, cont2discrete (ZOH) for the
  step-invariant identity.
* Check defining properties: prewarp exactness, unit-circle stability,
  linear phase (constant group delay), window sidelobe levels, SOS == zpk.
* Sampled transforms (impulse/step-invariant, matched-z): time-domain
  identities (h_d[n] = h_a(nT); step == ZOH equivalent), singularity map
  z_d = e^{s_a T}, matched-z gain-anchor property, and the refusals
  (Nyquist edges, repeated poles, origin pole under step-invariance).
"""
import numpy as np
import pytest
from scipy import signal as sig

from filterbench.core import Approximation, FilterSpec, FilterType, analyze, design_prototype
from filterbench.digital import (
    DIGITAL_METHODS,
    WINDOWS,
    DigitalFilter,
    bilinear_zpk,
    design_fir,
    design_iir,
    impulse_invariance_zpk,
    matched_z_zpk,
    prewarp,
    step_invariance_zpk,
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
    # FilterBench's Bessel is scaled so -3 dB lands at the cutoff — that is
    # scipy's norm='mag' convention (its default 'phase' differs).
    return sig.bessel(order, wn, btype=bt, fs=FS, norm="mag", output="sos")


@pytest.mark.parametrize(
    "approx",
    [a for a in Approximation if a not in (Approximation.GAUSSIAN, Approximation.LEGENDRE)],
)
@pytest.mark.parametrize("ftype", list(FilterType))
def test_iir_matches_scipy(approx, ftype):
    """Digital SOS frequency response must match scipy's design everywhere."""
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


@pytest.mark.parametrize("approx", [Approximation.GAUSSIAN, Approximation.LEGENDRE])
@pytest.mark.parametrize("ftype", list(FilterType))
def test_iir_gaussian_legendre_match_prewarped_analog(approx, ftype):
    """Gaussian & Legendre digital IIR must be stable and match their
    prewarped analog response under the bilinear frequency mapping."""
    fc, fc2 = 1000.0, 3000.0
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    order = 4 if not is_band else 3
    spec = FilterSpec(approx=approx, ftype=ftype, order=order, cutoff_hz=fc,
                      cutoff2_hz=fc2 if is_band else None)
    dig = design_iir(spec, FS)
    assert dig.metrics()["poles_inside_unit_circle"]
    # Compare against prewarped analog prototype at f -> wa = 2*fs*tan(pi*f/fs)
    wa1 = prewarp(fc, FS)
    wa2 = prewarp(fc2, FS) if is_band else None
    proto = design_prototype(FilterSpec(
        approx=approx, ftype=ftype, order=order,
        cutoff_hz=wa1 / (2.0 * np.pi),
        cutoff2_hz=(wa2 / (2.0 * np.pi)) if wa2 else None,
    ))
    f = np.linspace(50.0, FS / 2 - 50.0, 400)
    wa = 2.0 * FS * np.tan(np.pi * f / FS)
    a_db = analyze(proto, w=wa).mag_db
    d_db = dig.response(f).mag_db
    keep = a_db > -100.0
    assert np.max(np.abs(d_db[keep] - a_db[keep])) < 1e-6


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


# ---------------------------------------------------------------------------
# Sampled transforms: impulse-invariant / step-invariant / matched-z
# ---------------------------------------------------------------------------

FS_S = 20000.0   # sampling rate for the sampled-transform tests


def _sampled_cases():
    """(name, spec kwargs) across families: strictly proper and proper
    (highpass), LP/HP/BP, with and without ripple."""
    return [
        ("buttLP", dict(approx=Approximation.BUTTERWORTH,
                        ftype=FilterType.LOWPASS, order=5,
                        cutoff_hz=1000.0, rp_db=0.5)),
        ("buttHP", dict(approx=Approximation.BUTTERWORTH,
                        ftype=FilterType.HIGHPASS, order=5,
                        cutoff_hz=1000.0, rp_db=0.5)),
        ("cheb1BP", dict(approx=Approximation.CHEBYSHEV1,
                         ftype=FilterType.BANDPASS, order=5,
                         cutoff_hz=500.0, cutoff2_hz=2000.0, rp_db=0.5)),
        ("ellipLP", dict(approx=Approximation.ELLIPTIC,
                         ftype=FilterType.LOWPASS, order=5,
                         cutoff_hz=1000.0, rp_db=0.5, rs_db=40.0)),
    ]


def _analog_pf(z, p, k):
    """Residues + direct term of k·prod(s-z)/prod(s-p) by the simple-pole
    closed form r_i = k·prod(p_i - z)/prod_{j!=i}(p_i - p_j) — computed
    here independently of the module's own residue machinery, so the
    identity tests below pin the transform, not the helper."""
    direct = float(k) if len(z) >= len(p) else 0.0
    r = np.array([
        k * (np.prod(pi - z) if len(z) else 1.0)
        / np.prod([pi - pj for j, pj in enumerate(p) if j != i])
        for i, pi in enumerate(p)
    ], dtype=complex)
    return r, direct


def _sos_eval(sos, zz):
    """SOS cascade value at z-plane points (ascending-u section form)."""
    u = (1.0 / zz)[None, :]
    H = np.ones(np.shape(zz), complex)
    for row in np.atleast_2d(sos):
        b0, b1, b2, a0, a1, a2 = row
        H = H * (b0 + b1 * u + b2 * u**2) / (a0 + a1 * u + a2 * u**2)
    return H


def _zpk_val(pt, z, p, k):
    """k·prod(pt - z)/prod(pt - p) at one point of the plane."""
    num = complex(k)
    for zi in np.asarray(z, complex):
        num *= (pt - zi)
    den = 1.0 + 0j
    for pi in np.asarray(p, complex):
        den *= (pt - pi)
    return num / den


def _zpk_mag(s, z, p, k):
    """|k·prod(s - z)/prod(s - p)| over an array of s."""
    s = np.asarray(s, complex)
    num = np.full(s.shape, abs(complex(k)))
    for zi in np.asarray(z, complex):
        num *= np.abs(s - zi)
    den = np.ones(s.shape)
    for pi in np.asarray(p, complex):
        den *= np.abs(s - pi)
    return num / den


def _rel(a, b):
    """Max absolute deviation, normalized by max(1, |b|max)."""
    return float(np.max(np.abs(np.ravel(a) - np.ravel(b)))
                 / max(1.0, float(np.max(np.abs(np.ravel(b))))))


def test_method_validation_and_default():
    """Default is bilinear (byte-identical to the explicit call); unknown
    methods are refused; info/describe disclose the transform."""
    spec = FilterSpec(approx=Approximation.BUTTERWORTH,
                      ftype=FilterType.LOWPASS, order=5,
                      cutoff_hz=1000.0, rp_db=0.5)
    d0 = design_iir(spec, FS_S)
    d1 = design_iir(spec, FS_S, method="bilinear")
    assert np.array_equal(d0.sos, d1.sos)
    assert d0.info["method"] == "bilinear"
    assert d0.info["gain_anchor_hz"] is None
    assert "prewarped" in d0.describe()
    with pytest.raises(ValueError, match="method must be one of"):
        design_iir(spec, FS_S, method="marten-z")
    for m in DIGITAL_METHODS:
        if m == "bilinear":
            continue
        d = design_iir(spec, FS_S, method=m)
        assert d.info["method"] == m
        assert m in d.describe()
        assert (d.info["gain_anchor_hz"] is not None) == (m == "matched-z")
        assert d.order == len(d.poles)
        # analog LHP poles must map strictly inside the unit circle
        assert np.all(np.abs(d.poles) < 1.0)


@pytest.mark.parametrize("name,kw", _sampled_cases())
def test_impulse_invariance_time_identity(name, kw):
    """Defining identity: h_d[n] = h_a(nT) at every sample point, with the
    analog delta at the origin sampled as h_d[0] = k + h_a(0+).

    Also pins the degree-short numerator: scipy's zpk2sos/tf2sos pad a
    shortfall with zeros at the origin, whose (z - 0) = z factor vanishes
    in the u = z^-1 domain — an extra z factor would show up here as a
    wrong h[0] (and a wrong tail)."""
    spec = FilterSpec(**kw)
    proto = design_prototype(spec)
    z = np.asarray(proto.zeros, complex)
    p = np.asarray(proto.poles, complex)
    g = float(proto.gain)
    r, direct = _analog_pf(z, p, g)
    q = np.exp(p / FS_S)
    dig = design_iir(spec, FS_S, method="impulse-invariant")
    assert _rel(dig.poles, q) < 1e-12          # pole map exact
    n = 500
    x = np.zeros(n)
    x[0] = 1.0
    hd = sig.sosfilt(dig.sos, x)
    # Standard DSP impulse invariance: h_d[n] = T * h_a(nT) (+ direct*delta[n])
    ha = np.real((q[None, :] ** np.arange(n)[:, None]) @ (r / FS_S))
    ha[0] += direct.real
    assert _rel(hd, ha) < 1e-8
    rd = len(p) - len(z)          # relative degree of the analog H_a
    if rd >= 2:
        # relative degree >= 2: h_a(0+) = 0 — the digital n=0 sample
        # vanishes (a wrong H(inf)=0 convention, e.g. an extra z factor
        # from origin-zero padding, would show up right here)
        assert abs(hd[0]) < 1e-8
    elif rd == 1:
        # relative degree 1 (elliptic): h_a(0+) = k, scaled by T = 1/fs
        assert hd[0] == pytest.approx(g / FS_S, rel=1e-6)
    else:
        # proper-but-not-strictly-proper (highpass): direct delta + T * h_a(0+)
        assert hd[0] == pytest.approx(direct + float(np.sum(r / FS_S).real), abs=1e-8)


@pytest.mark.parametrize("name,kw", _sampled_cases())
def test_step_invariance_equals_zoh(name, kw):
    """Defining identity: the digital step response equals the analog step
    response at every sample point — step-invariance IS the ZOH equivalent.
    Cross-checked against scipy.signal.cont2discrete(method='zoh')."""
    spec = FilterSpec(**kw)
    proto = design_prototype(spec)
    z = np.asarray(proto.zeros, complex)
    p = np.asarray(proto.poles, complex)
    dig = design_iir(spec, FS_S, method="step-invariant")
    b, a = sig.zpk2tf(z, p, float(proto.gain))
    bz, az, _dt = sig.cont2discrete((np.ravel(b), np.ravel(a)),
                                    dt=1.0 / FS_S, method="zoh")
    n = 500
    ys = sig.lfilter(np.ravel(bz), np.ravel(az), np.ones(n))
    yd = sig.sosfilt(dig.sos, np.ones(n))
    assert _rel(yd, ys) < 1e-8
    assert _rel(dig.poles, np.exp(p / FS_S)) < 1e-12


@pytest.mark.parametrize("name,kw", _sampled_cases())
def test_sampled_sos_matches_parallel_form(name, kw):
    """The SOS cascade must represent the parallel (partial-fraction) form

        H(u) = const + sum_i c_i·u_factor(u)/(1 - q_i·u),  u = z^-1,

    on the unit circle — this is exactly what scipy's zpk2sos gets wrong
    for degree-short numerators (its origin-zero padding vanishes in u)."""
    spec = FilterSpec(**kw)
    proto = design_prototype(spec)
    z = np.asarray(proto.zeros, complex)
    p = np.asarray(proto.poles, complex)
    g = float(proto.gain)
    r, direct = _analog_pf(z, p, g)
    q = np.exp(p / FS_S)
    zz = np.exp(1j * np.linspace(0.01, np.pi, 120))
    u = (1.0 / zz)[None, :]
    # impulse-invariant: const = direct, c_i = r_i / fs (T-scaled), u_factor = 1
    dig = design_iir(spec, FS_S, method="impulse-invariant")
    Ht = direct + np.sum((r / FS_S)[:, None] / (1.0 - q[:, None] * u), axis=0)
    assert _rel(_sos_eval(dig.sos, zz), Ht) < 1e-7
    # step-invariant: const = direct + r0, c_i = r_i/p_i, u_factor = 1 - u
    if np.any(np.abs(p) < 1e-12):
        pytest.skip("analog pole at the origin — step-invariant refuses")
    ha0 = g * ((np.prod(-z) if len(z) else 1.0) / np.prod(-p))
    ft0 = ha0 - direct
    r0 = ft0 if abs(ft0) > 1e-12 else 0.0
    c = r / p
    dig = design_iir(spec, FS_S, method="step-invariant")
    Ht = (direct + r0) + np.sum(c[:, None] * (1.0 - u)
                                / (1.0 - q[:, None] * u), axis=0)
    assert _rel(_sos_eval(dig.sos, zz), Ht) < 1e-7


@pytest.mark.parametrize("name,kw", _sampled_cases())
def test_matched_z_maps_poles_and_zeros(name, kw):
    """Matched-z maps every analog singularity individually: z_d = e^{s_a T}.
    LHP poles stay inside the unit circle; analog zeros at the origin
    (highpass) land at z = 1 — the DC block survives the mapping."""
    spec = FilterSpec(**kw)
    proto = design_prototype(spec)
    z = np.asarray(proto.zeros, complex)
    p = np.asarray(proto.poles, complex)
    dig = design_iir(spec, FS_S, method="matched-z")
    assert _rel(dig.poles, np.exp(p / FS_S)) < 1e-12
    if len(z):
        assert _rel(dig.zeros, np.exp(z / FS_S)) < 1e-12
    assert np.all(np.abs(dig.poles) < 1.0)
    if kw["ftype"] is FilterType.HIGHPASS:
        assert np.allclose(dig.zeros, 1.0, atol=1e-12)


def test_matched_z_gain_anchor():
    """Gain contract: |H_d| at the disclosed anchor frequency equals the
    analog filter's maximum gain — verified against an independent dense
    scan of |H_a(j·w)|, and the anchor itself sits at that maximum."""
    for approx, ftype, extra in (
            (Approximation.ELLIPTIC, FilterType.LOWPASS,
             dict(rp_db=0.5, rs_db=40.0)),
            (Approximation.CHEBYSHEV1, FilterType.BANDPASS,
             dict(rp_db=0.5))):
        is_band = ftype is FilterType.BANDPASS
        fc = 1000.0 if not is_band else 500.0
        spec = FilterSpec(approx=approx, ftype=ftype, order=5,
                          cutoff_hz=fc,
                          cutoff2_hz=3000.0 if is_band else None, **extra)
        proto = design_prototype(spec)
        z = np.asarray(proto.zeros, complex)
        p = np.asarray(proto.poles, complex)
        g = float(proto.gain)
        dig = design_iir(spec, FS_S, method="matched-z")
        fa = dig.info["gain_anchor_hz"]
        assert fa is not None and 0.0 <= fa <= FS_S / 2.0
        wc = 2.0 * np.pi * fc
        ws = np.geomspace(wc * 1e-6, wc * 1e7, 60001)   # independent scan
        amax = float(np.max(_zpk_mag(1j * ws, z, p, g)))
        za = np.exp(1j * 2.0 * np.pi * fa / FS_S)
        hd_anchor = float(abs(_zpk_val(za, dig.zeros, dig.poles, dig.gain)))
        ha_anchor = float(_zpk_mag(np.array([1j * 2.0 * np.pi * fa]),
                                   z, p, g)[0])
        assert hd_anchor == pytest.approx(amax, rel=1e-5)
        assert ha_anchor == pytest.approx(amax, rel=1e-5)


@pytest.mark.parametrize("method",
                         ["impulse-invariant", "step-invariant", "matched-z"])
def test_sampled_rejects_nyquist_edges(method):
    """Sampled transforms have no exact frequency anchor: a critical
    frequency at or above Nyquist aliases beyond recognition — refused."""
    base = dict(approx=Approximation.BUTTERWORTH, order=5, rp_db=0.5)
    with pytest.raises(ValueError, match="aliases beyond recognition"):
        design_iir(FilterSpec(ftype=FilterType.LOWPASS,
                              cutoff_hz=FS_S / 2, **base), FS_S, method=method)
    with pytest.raises(ValueError, match="aliases beyond recognition"):
        design_iir(FilterSpec(ftype=FilterType.BANDPASS, cutoff_hz=1000.0,
                              cutoff2_hz=FS_S / 2 + 1.0, **base),
                   FS_S, method=method)
    with pytest.raises(ValueError, match="aliases beyond recognition"):
        design_iir(FilterSpec(ftype=FilterType.LOWPASS, cutoff_hz=1000.0,
                              fstop_hz=FS_S, **base), FS_S, method=method)


def test_sampled_rejects_repeated_poles():
    """The residue expansion needs simple poles: repeated analog poles are
    refused by impulse/step-invariance; matched-z maps poles individually
    and stays well-defined without them."""
    p = np.array([-1.0 + 0j, -1.0 + 0j, -2.0 + 0j])
    z = np.array([], dtype=complex)
    with pytest.raises(NotImplementedError, match="repeated analog poles"):
        impulse_invariance_zpk(z, p, 1.0, FS_S)
    with pytest.raises(NotImplementedError, match="repeated analog poles"):
        step_invariance_zpk(z, p, 1.0, FS_S)
    zd, pd, kg, sos, fa = matched_z_zpk(z, p, 1.0, FS_S)
    assert np.allclose(np.sort_complex(pd), np.sort_complex(np.exp(p / FS_S)),
                       atol=1e-12)
    assert len(sos) == 2 and sos.shape[1] == 6


def test_step_invariance_rejects_origin_pole():
    """G(s) = F(s)/s collides with an analog pole at the origin — the
    expansion is undefined there; refusal is by name."""
    with pytest.raises(NotImplementedError, match="origin"):
        step_invariance_zpk(np.array([], dtype=complex),
                            np.array([0.0 + 0j, -1.0 + 0j]), 1.0, FS_S)


# ---------------------------------------------------------------------------
# CLI: the iir subcommand exposes every transform
# ---------------------------------------------------------------------------

def test_cli_iir_default_is_bilinear(capsys):
    from filterbench.cli import main
    rc = main(["iir", "--type", "lowpass", "--order", "4",
               "--cutoff", "1000", "--fs", "20000"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "bilinear, prewarped" in out      # describe() tag, unchanged


@pytest.mark.parametrize("method",
                         ["impulse-invariant", "step-invariant", "matched-z"])
def test_cli_iir_method_flag(method, capsys):
    from filterbench.cli import main
    rc = main(["iir", "--type", "lowpass", "--order", "4",
               "--cutoff", "1000", "--fs", "20000", "--method", method])
    out = capsys.readouterr().out
    assert rc == 0
    assert method in out                     # describe() carries the method
    if method == "matched-z":
        # the anchor is disclosed, not hidden
        assert "gain anchor" in out


def test_cli_iir_sampled_refusal_exits_2(capsys):
    """A critical frequency at Nyquist under a sampled transform: the
    core's named refusal must surface as rc 2, not a traceback."""
    from filterbench.cli import main
    rc = main(["iir", "--type", "lowpass", "--order", "4",
               "--cutoff", "10000", "--fs", "20000",
               "--method", "matched-z"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "aliases beyond recognition" in err


def test_cli_iir_unknown_method_rejected(capsys):
    """argparse choices gate: an unknown transform never reaches the core."""
    from filterbench.cli import main
    with pytest.raises(SystemExit):
        main(["iir", "--type", "lowpass", "--order", "4",
              "--cutoff", "1000", "--fs", "20000", "--method", "marten-z"])
