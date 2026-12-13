"""Verification suite for minimum-order synthesis (auto order).

Three independent verification layers:
1. Realized-spec check: the filter at N_auto must meet (Rp, Rs, fstop) on
   dense grids; N_auto − 1 must violate it (proves minimality).
2. Closed-form cross-check: Butterworth and Chebyshev I have classical
   order formulas — the search must reproduce them.
3. scipy cross-check: scipy.signal.{buttord, cheb1ord, ellipord} implement
   the same spec semantics (analog=True) — they must agree.
"""
import numpy as np
import pytest
from scipy import signal as sig

from filterlab.core import (
    Approximation,
    FilterSpec,
    FilterType,
    MaxOrderError,
    analyze,
    auto_order,
    design_prototype,
    meets_spec,
)


def _spec(approx, ftype, fc, fc2=None, rp=0.5, rs=40.0, fstop=None, order=None):
    return FilterSpec(approx=approx, ftype=ftype, order=order, cutoff_hz=fc,
                      cutoff2_hz=fc2, rp_db=rp, rs_db=rs, fstop_hz=fstop)


# ---------------------------------------------------------------------------
# Closed-form cross-checks (LP / HP)
# ---------------------------------------------------------------------------

def test_butterworth_closed_form_lp():
    """N >= log10(10^(Rs/10)-1) / (2 log10(ws/wc)) — classical bound."""
    for fc, fs, rs in [(1000, 3000, 40), (1e3, 5e3, 60), (100, 220, 30),
                       (10e3, 12e3, 50)]:
        n = auto_order(_spec(Approximation.BUTTERWORTH, FilterType.LOWPASS,
                             fc, rs=rs, fstop=fs))
        formula = np.log10(10 ** (rs / 10) - 1) / (2 * np.log10(fs / fc))
        assert n == int(np.ceil(formula - 1e-9)), (fc, fs, rs, n, formula)


def test_butterworth_closed_form_hp():
    for fc, fs, rs in [(2000, 500, 40), (1e3, 100, 60), (5e3, 4e3, 45)]:
        n = auto_order(_spec(Approximation.BUTTERWORTH, FilterType.HIGHPASS,
                             fc, rs=rs, fstop=fs))
        formula = np.log10(10 ** (rs / 10) - 1) / (2 * np.log10(fc / fs))
        assert n == int(np.ceil(formula - 1e-9)), (fc, fs, rs, n, formula)


def test_chebyshev1_closed_form_lp():
    """N >= acosh(sqrt(10^(Rs/10)-1) / sqrt(10^(Rp/10)-1)) / acosh(ws/wc)."""
    for rp, rs, ratio in [(0.5, 40, 3.0), (1.0, 60, 2.5), (0.1, 50, 4.0)]:
        fc, fs = 1000.0, 1000.0 * ratio
        n = auto_order(_spec(Approximation.CHEBYSHEV1, FilterType.LOWPASS,
                             fc, rp=rp, rs=rs, fstop=fs))
        num = np.arccosh(np.sqrt(10 ** (rs / 10) - 1) /
                         np.sqrt(10 ** (rp / 10) - 1))
        formula = num / np.arccosh(ratio)
        assert n == int(np.ceil(formula - 1e-9)), (rp, rs, ratio, n, formula)


# ---------------------------------------------------------------------------
# scipy cross-checks (LP / HP, analog)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("rp,rs", [(0.5, 40.0), (1.0, 60.0), (0.1, 50.0)])
@pytest.mark.parametrize("ratio", [1.5, 2.0, 5.0])
def test_chebyshev1_matches_scipy_ord(rp, rs, ratio):
    fc, fs = 1000.0, 1000.0 * ratio
    n_ours = auto_order(_spec(Approximation.CHEBYSHEV1, FilterType.LOWPASS,
                              fc, rp=rp, rs=rs, fstop=fs))
    n_ref, _ = sig.cheb1ord(fc, fs, rp, rs, analog=True)
    assert n_ours == int(n_ref), (rp, rs, ratio, n_ours, n_ref)


@pytest.mark.parametrize("rs", [30.0, 40.0, 60.0])
@pytest.mark.parametrize("ratio", [2.0, 3.0, 8.0])
def test_butterworth_matches_scipy_buttord(rs, ratio):
    fc, fs = 1000.0, 1000.0 * ratio
    n_ours = auto_order(_spec(Approximation.BUTTERWORTH, FilterType.LOWPASS,
                              fc, rs=rs, fstop=fs))
    n_ref, _ = sig.buttord(fc, fs, 3.010299956639814, rs, analog=True)
    assert n_ours == int(n_ref), (rs, ratio, n_ours, n_ref)


@pytest.mark.parametrize("rp,rs", [(0.5, 40.0), (0.25, 60.0)])
@pytest.mark.parametrize("ratio", [2.0, 4.0])
def test_elliptic_matches_scipy_ellipord(rp, rs, ratio):
    fc, fs = 1000.0, 1000.0 * ratio
    n_ours = auto_order(_spec(Approximation.ELLIPTIC, FilterType.LOWPASS,
                              fc, rp=rp, rs=rs, fstop=fs))
    n_ref, _ = sig.ellipord(fc, fs, rp, rs, analog=True)
    assert n_ours == int(n_ref), (rp, rs, ratio, n_ours, n_ref)


@pytest.mark.parametrize("approx", [Approximation.BUTTERWORTH,
                                    Approximation.CHEBYSHEV1,
                                    Approximation.ELLIPTIC])
def test_highpass_matches_scipy(approx):
    fc, fs, rp, rs = 2000.0, 400.0, 0.5, 45.0
    n_ours = auto_order(_spec(approx, FilterType.HIGHPASS, fc, rp=rp, rs=rs,
                              fstop=fs))
    # scipy's *ord infers highpass from wp > ws (no btype kwarg exists).
    if approx is Approximation.BUTTERWORTH:
        n_ref, _ = sig.buttord(fc, fs, 3.010299956639814, rs, analog=True)
    elif approx is Approximation.CHEBYSHEV1:
        n_ref, _ = sig.cheb1ord(fc, fs, rp, rs, analog=True)
    else:
        n_ref, _ = sig.ellipord(fc, fs, rp, rs, analog=True)
    assert n_ours == int(n_ref), (approx, n_ours, n_ref)


# ---------------------------------------------------------------------------
# Realized-spec + minimality for every supported approximation x type
# ---------------------------------------------------------------------------

_CASES = [
    # (approx, ftype, fc, fc2, rp, rs, fstop)
    (Approximation.BUTTERWORTH, FilterType.LOWPASS, 1000, None, 0.5, 40, 2500),
    (Approximation.CHEBYSHEV1, FilterType.LOWPASS, 1000, None, 0.5, 45, 2200),
    (Approximation.ELLIPTIC, FilterType.LOWPASS, 1000, None, 0.5, 50, 2000),
    (Approximation.BUTTERWORTH, FilterType.HIGHPASS, 2000, None, 0.5, 40, 700),
    (Approximation.CHEBYSHEV1, FilterType.HIGHPASS, 2000, None, 1.0, 50, 800),
    (Approximation.ELLIPTIC, FilterType.HIGHPASS, 3000, None, 0.25, 55, 900),
    (Approximation.BUTTERWORTH, FilterType.BANDPASS, 900, 1100, 0.5, 40, 1600),
    (Approximation.CHEBYSHEV1, FilterType.BANDPASS, 900, 1100, 0.5, 45, 1500),
    (Approximation.ELLIPTIC, FilterType.BANDPASS, 800, 1200, 0.5, 50, 1700),
    (Approximation.BUTTERWORTH, FilterType.BANDSTOP, 900, 1100, 0.5, 40, 1000),
    (Approximation.CHEBYSHEV1, FilterType.BANDSTOP, 900, 1100, 0.5, 45, 980),
    (Approximation.ELLIPTIC, FilterType.BANDSTOP, 800, 1200, 0.5, 50, 1000),
]


@pytest.mark.parametrize("approx,ftype,fc,fc2,rp,rs,fstop", _CASES)
def test_realized_meets_spec_and_minimal(approx, ftype, fc, fc2, rp, rs, fstop):
    """N_auto meets the spec on dense grids; N_auto-1 violates it."""
    spec = _spec(approx, ftype, fc, fc2, rp=rp, rs=rs, fstop=fstop)
    n = auto_order(spec)
    assert n >= 1

    # The realized design must pass the spec check ...
    ok, reason = meets_spec(spec, n)
    assert ok, reason
    # ... and one order less must fail (minimality), when n > 1.
    if n > 1:
        ok_lo, _ = meets_spec(spec, n - 1)
        assert not ok_lo, f"N={n-1} should violate the spec"

    # Independent dense-grid verification of the realized filter itself.
    proto = design_prototype(_spec(approx, ftype, fc, fc2, rp=rp, rs=rs,
                                   fstop=fstop, order=n))
    if ftype is FilterType.LOWPASS:
        f_stop = np.geomspace(fstop, fstop * 100, 3000)
        r = analyze(proto, w=2 * np.pi * f_stop)
        assert r.mag_db.max() <= -rs + 1e-6
        f_pass = np.linspace(0, fc, 2000)
        rp_min = analyze(proto, w=2 * np.pi * f_pass).mag_db.min()
        if approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
            assert rp_min >= -rp - 1e-6
    elif ftype is FilterType.HIGHPASS:
        f_stop = np.geomspace(fstop / 100, fstop, 3000)
        r = analyze(proto, w=2 * np.pi * f_stop)
        assert r.mag_db.max() <= -rs + 1e-6
    elif ftype is FilterType.BANDPASS:
        f_out = (np.geomspace(fstop, fstop * 100, 2000) if fstop > fc2
                 else np.geomspace(fstop / 100, fstop, 2000))
        r = analyze(proto, w=2 * np.pi * f_out)
        assert r.mag_db.max() <= -rs + 1e-6
        f_pass = np.linspace(fc, fc2, 2000)
        rp_min = analyze(proto, w=2 * np.pi * f_pass).mag_db.min()
        if approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
            assert rp_min >= -rp - 1e-6
    else:  # BANDSTOP
        r = analyze(proto, w=np.array([2 * np.pi * fstop]))
        assert r.mag_db[0] <= -rs + 1e-6


@pytest.mark.parametrize("approx,ftype,fc,fc2,rp,rs,fstop", _CASES)
def test_band_order_matches_scipy_where_applicable(approx, ftype, fc, fc2,
                                                   rp, rs, fstop):
    """Band cases cross-checked against scipy's *ord with mirrored edges.

    The realized band filter is geometrically symmetric (f <-> f0^2/f), so
    one stopband edge implies its mirror; scipy gets both.
    """
    if ftype not in (FilterType.BANDPASS, FilterType.BANDSTOP):
        pytest.skip("LP/HP covered by dedicated tests")
    f0 = np.sqrt(fc * fc2)
    mirror = f0 * f0 / fstop
    ws = sorted([fstop, mirror])
    spec = _spec(approx, ftype, fc, fc2, rp=rp, rs=rs, fstop=fstop)
    n_ours = auto_order(spec)
    try:
        # scipy's *ord infers the band type from edge ordering:
        #   bandpass: wp[0] >= ws[0]  (stopband edges outside the passband)
        #   bandstop: wp[0] <  ws[0]  (stopband edges inside the passband)
        if approx is Approximation.CHEBYSHEV1:
            n_ref, _ = sig.cheb1ord([fc, fc2], ws, rp, rs, analog=True)
        elif approx is Approximation.ELLIPTIC:
            n_ref, _ = sig.ellipord([fc, fc2], ws, rp, rs, analog=True)
        else:
            n_ref, _ = sig.buttord([fc, fc2], ws, 3.010299956639814, rs,
                                   analog=True)
    except ValueError as e:
        pytest.skip(f"scipy edge convention mismatch: {e}")
    assert n_ours == int(n_ref), (n_ours, n_ref)


# ---------------------------------------------------------------------------
# Honest refusals and error paths
# ---------------------------------------------------------------------------

def test_bessel_auto_order_refuses():
    with pytest.raises(NotImplementedError, match="delay"):
        auto_order(_spec(Approximation.BESSEL, FilterType.LOWPASS, 1000,
                         fstop=3000))


def test_chebyshev2_auto_order_refuses():
    with pytest.raises(NotImplementedError, match="degenerate"):
        auto_order(_spec(Approximation.CHEBYSHEV2, FilterType.LOWPASS, 1000,
                         rs=40, fstop=1000))


def test_missing_fstop():
    with pytest.raises(ValueError, match="fstop"):
        auto_order(_spec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 1000))


def test_wrong_side_fstop():
    with pytest.raises(ValueError):
        auto_order(_spec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 1000,
                         fstop=500))          # below cutoff for LP
    with pytest.raises(ValueError):
        auto_order(_spec(Approximation.BUTTERWORTH, FilterType.HIGHPASS, 1000,
                         fstop=2000))         # above cutoff for HP
    with pytest.raises(ValueError):
        auto_order(_spec(Approximation.BUTTERWORTH, FilterType.BANDPASS, 900,
                     1100, fstop=1000))       # inside passband
    with pytest.raises(ValueError):
        auto_order(_spec(Approximation.BUTTERWORTH, FilterType.BANDSTOP, 900,
                     1100, fstop=1500))       # outside rejection band


def test_unreachable_spec_raises():
    with pytest.raises(MaxOrderError):
        auto_order(_spec(Approximation.BUTTERWORTH, FilterType.LOWPASS, 1000,
                         rs=120, fstop=1010))  # 120 dB one percent away


def test_design_prototype_auto_end_to_end():
    spec = _spec(Approximation.ELLIPTIC, FilterType.LOWPASS, 1000,
                 rp=0.5, rs=50, fstop=2000, order=None)
    proto = design_prototype(spec)
    assert proto.order >= 1
    assert spec.order is None, "design_prototype must not mutate the spec"
    # realized filter meets the spec at the stopband edge
    r = analyze(proto, w=np.array([2 * np.pi * 2000.0]))
    assert r.mag_db[0] <= -50.0 + 1e-6


def test_higher_rs_never_lowers_order():
    base = dict(ftype=FilterType.LOWPASS, fc=1000, fs=3000, rp=0.5)
    ns = [auto_order(_spec(Approximation.CHEBYSHEV1, base["ftype"], base["fc"],
                           rp=base["rp"], rs=rs, fstop=base["fs"]))
          for rs in (30, 40, 50, 60, 80)]
    assert ns == sorted(ns)
    assert ns[-1] > ns[0]