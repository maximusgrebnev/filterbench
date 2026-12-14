"""Verification for the frequency-asymmetrical bandpass (roadmap #12).

Construction:  H_BP(s) = H_LP(s; w2) · H_HP(s; w1)  — the wideband
band-pass cascade (Commercial Filter CAD' "frequency asymmetrical bandpass":
separate low-pass and high-pass leg orders, upper edge = LP-leg cutoff,
lower edge = HP-leg cutoff).  Anchors:

* **leg identity**: the cascade equals the LP-leg × HP-leg product built by
  the *independent*, already-verified LP / HP design paths, pointwise to
  ~1e-12 (complex, both parities of leg order);
* **closed-form magnitude**: Butterworth cascade = the exact product of the
  two Butterworth magnitude formulas; Chebyshev-I cascade = the product with
  T_N written from its trig/hyperbolic definition — both independent of
  FilterLab's own Chebyshev machinery;
* **scipy cross-check** of each leg (analog butter / cheb1ap + lp2lp/lp2hp);
* zero structure: order_hi zeros at the origin, order zeros at infinity,
  poles = union of the legs' poles, all LHP, realized order = n_lo + n_hi;
* passband containment in [−2·Rp, 0] dB (cheb1) and [−6.02, 0] dB
  (butterworth), exact −3 dB-ish edge values (butterworth);
* the cascade is a *wideband* construction: midband droop shrinks with
  f2/f1 and the f1→0 / f2→∞ limits recover the single legs;
* digital end-to-end: design_iir's prewarped cascade matches the analog
  composite at the prewarped edges;
* spec validation refusals (family, missing order_hi, auto order, non-band)
  and the CLI's honest LC / component-synthesis refusals.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import signal as sgn

from filterlab.core.prototype import Prototype, design_prototype
from filterlab.core.response import analyze
from filterlab.core.spec import Approximation, FilterSpec, FilterType
from filterlab.digital import design_iir

TWO_PI = 2.0 * np.pi


# ---------------------------------------------------------------------------
# helpers — written independently of FilterLab's internals
# ---------------------------------------------------------------------------

def _eval(pr: Prototype, w) -> np.ndarray:
    """H(j·w) by direct zero-pole-gain product (test orders are small)."""
    s = 1j * np.asarray(w, dtype=float)[:, None]
    num = (np.prod(s - pr.zeros[None, :], axis=1) if len(pr.zeros)
           else np.ones(len(s), dtype=complex))
    den = (np.prod(s - pr.poles[None, :], axis=1) if len(pr.poles)
           else np.ones(len(s), dtype=complex))
    return pr.gain * num / den


def _T(n: int, x) -> np.ndarray:
    """Chebyshev T_n from its defining trig/hyperbolic identity."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    inner = np.abs(x) <= 1.0
    out[inner] = np.cos(n * np.arccos(np.clip(x[inner], -1.0, 1.0)))
    out[~inner] = np.cosh(n * np.arccosh(np.abs(x[~inner]))) * np.sign(x[~inner]) ** n
    return out


def _asym_spec(approx=Approximation.BUTTERWORTH, n_lo=3, n_hi=5,
               f1=1e3, f2=1e4, rp=0.5) -> FilterSpec:
    return FilterSpec(approx=approx, ftype=FilterType.BANDPASS, order=n_lo,
                      order_hi=n_hi, cutoff_hz=f1, cutoff2_hz=f2, rp_db=rp,
                      asymmetric=True)


FAMILIES = [Approximation.BUTTERWORTH, Approximation.CHEBYSHEV1]
ORDERS = [(3, 5), (1, 1), (4, 3), (2, 6)]


# ---------------------------------------------------------------------------
# leg identity — the cascade IS the product of two verified LP/HP designs
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", FAMILIES)
def test_leg_identity(approx):
    n_lo, n_hi, f1, f2 = 3, 5, 1e3, 1e4
    casc = design_prototype(_asym_spec(approx, n_lo, n_hi, f1, f2))
    lp_leg = design_prototype(FilterSpec(
        approx=approx, ftype=FilterType.LOWPASS, order=n_lo,
        cutoff_hz=f2, rp_db=0.5))
    hp_leg = design_prototype(FilterSpec(
        approx=approx, ftype=FilterType.HIGHPASS, order=n_hi,
        cutoff_hz=f1, rp_db=0.5))
    w = TWO_PI * np.geomspace(f1 / 50, f2 * 50, 240)
    h_c = _eval(casc, w)
    h_ref = _eval(lp_leg, w) * _eval(hp_leg, w)
    assert np.max(np.abs(h_c - h_ref)) <= 1e-12 * np.max(np.abs(h_ref))


@pytest.mark.parametrize("approx", FAMILIES)
@pytest.mark.parametrize("n_lo,n_hi", ORDERS)
def test_closed_form_magnitude_product(approx, n_lo, n_hi):
    """|H|² = |H_LP|²·|H_HP|² with each leg's textbook closed form."""
    f1, f2, rp = 1e3, 1e4, 0.5
    casc = design_prototype(_asym_spec(approx, n_lo, n_hi, f1, f2, rp))
    w1, w2 = TWO_PI * f1, TWO_PI * f2
    w = TWO_PI * np.geomspace(f1 / 30, f2 * 30, 400)
    got = np.abs(_eval(casc, w))
    if approx is Approximation.BUTTERWORTH:
        expect = 1.0 / np.sqrt((1 + (w / w2) ** (2 * n_lo))
                               * (1 + (w1 / w) ** (2 * n_hi)))
    else:
        eps2 = 10 ** (rp / 10) - 1.0
        expect = 1.0 / np.sqrt((1 + eps2 * _T(n_lo, w / w2) ** 2)
                               * (1 + eps2 * _T(n_hi, w1 / w) ** 2))
    assert np.max(np.abs(got - expect) / expect) <= 1e-11


@pytest.mark.parametrize("approx", FAMILIES)
def test_scipy_leg_crosscheck(approx):
    """Each leg against scipy's own analog design (independent library)."""
    n_lo, n_hi, f1, f2, rp = 4, 3, 1e3, 1e4, 0.5
    w1, w2 = TWO_PI * f1, TWO_PI * f2
    casc = design_prototype(_asym_spec(approx, n_lo, n_hi, f1, f2, rp))
    lp_leg = design_prototype(FilterSpec(
        approx=approx, ftype=FilterType.LOWPASS, order=n_lo,
        cutoff_hz=f2, rp_db=rp))
    hp_leg = design_prototype(FilterSpec(
        approx=approx, ftype=FilterType.HIGHPASS, order=n_hi,
        cutoff_hz=f1, rp_db=rp))
    w = TWO_PI * np.geomspace(f1 / 10, f2 * 10, 120)

    if approx is Approximation.BUTTERWORTH:
        b_lp, a_lp = sgn.butter(n_lo, w2, "low", analog=True)
        b_hp, a_hp = sgn.butter(n_hi, w1, "high", analog=True)
    else:
        # cheb1ap is all-pole (z empty); scipy's lp2* transforms take (b, a).
        z, p, k = sgn.cheb1ap(n_lo, rp)
        b_lp, a_lp = sgn.lp2lp(*sgn.zpk2tf(z, p, k), w2)
        z, p, k = sgn.cheb1ap(n_hi, rp)
        b_hp, a_hp = sgn.lp2hp(*sgn.zpk2tf(z, p, k), w1)

    def db(h):
        return 20 * np.log10(np.maximum(np.abs(h), 1e-300))

    s = 1j * w
    for pr, (b, a) in ((lp_leg, (b_lp, a_lp)), (hp_leg, (b_hp, a_hp))):
        ours = db(_eval(pr, w))
        ref = db(np.polyval(b, s) / np.polyval(a, s))
        assert np.max(np.abs(ours - ref)) < 1e-9
    # and the cascade against the product of the two scipy legs
    casc_ref = db(np.polyval(b_lp, s) / np.polyval(a_lp, s)
                  * np.polyval(b_hp, s) / np.polyval(a_hp, s))
    assert np.max(np.abs(db(_eval(casc, w)) - casc_ref)) < 1e-9


# ---------------------------------------------------------------------------
# structure: poles, zeros, realized order
# ---------------------------------------------------------------------------

def test_zero_pole_structure():
    n_lo, n_hi, f1, f2 = 5, 3, 1e3, 1e4
    pr = design_prototype(_asym_spec(Approximation.BUTTERWORTH, n_lo, n_hi,
                                     f1, f2))
    assert len(pr.poles) == n_lo + n_hi
    assert pr.order == n_lo + n_hi
    assert np.all(pr.poles.real < 0)                    # stable
    assert len(pr.zeros) == n_hi                        # all at the origin
    assert np.all(np.abs(pr.zeros) < 1e-9 * TWO_PI * f1)
    # pole set = union of the independently built legs' pole sets
    lp_leg = design_prototype(FilterSpec(
        approx=Approximation.BUTTERWORTH, ftype=FilterType.LOWPASS,
        order=n_lo, cutoff_hz=f2))
    hp_leg = design_prototype(FilterSpec(
        approx=Approximation.BUTTERWORTH, ftype=FilterType.HIGHPASS,
        order=n_hi, cutoff_hz=f1))
    union = np.sort_complex(np.concatenate([lp_leg.poles, hp_leg.poles]))
    assert np.allclose(np.sort_complex(pr.poles), union,
                       rtol=0, atol=1e-9 * TWO_PI * f2)


def test_default_analyze_sweep_is_finite():
    """The GUI/CLI default sweep path works on the cascade proto."""
    pr = design_prototype(_asym_spec())
    r = analyze(pr)
    assert np.all(np.isfinite(r.mag_db))
    assert len(r.w) > 10


# ---------------------------------------------------------------------------
# passband semantics (the documented 2× worst case)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", FAMILIES)
def test_passband_containment(approx):
    rp = 0.5
    f1, f2 = 1e3, 1e4
    pr = design_prototype(_asym_spec(approx, 3, 5, f1, f2, rp))
    w = TWO_PI * np.linspace(f1, f2, 2000)
    m = analyze(pr, w=w).mag_db
    floor = -2 * rp if approx is Approximation.CHEBYSHEV1 else -6.0206
    assert m.min() >= floor - 1e-6
    assert m.max() <= 1e-6


def test_butterworth_edge_values_exact():
    """At each band edge one leg sits exactly at -3 dB; the other contributes
    its closed-form in-band value."""
    n_lo, n_hi, f1, f2 = 3, 5, 1e3, 1e4
    pr = design_prototype(_asym_spec(Approximation.BUTTERWORTH, n_lo, n_hi,
                                     f1, f2))
    w1, w2 = TWO_PI * f1, TWO_PI * f2
    r = analyze(pr, w=np.array([w1, w2]))
    at_f1_db = 10 * np.log10(0.5 / (1 + (w1 / w2) ** (2 * n_lo)))
    at_f2_db = 10 * np.log10(0.5 / (1 + (w1 / w2) ** (2 * n_hi)))
    assert r.mag_db[0] == pytest.approx(at_f1_db, abs=1e-9)
    assert r.mag_db[1] == pytest.approx(at_f2_db, abs=1e-9)


def test_asymptotic_rolloffs():
    """order·20 dB/dec above the band (LP leg), order_hi·20 dB/dec below
    (HP leg) — directional bounds; the exact values are pinned by the
    closed-form tests."""
    n_lo, n_hi, f1, f2 = 3, 5, 1e3, 1e4
    pr = design_prototype(_asym_spec(Approximation.BUTTERWORTH, n_lo, n_hi,
                                     f1, f2))
    hi = analyze(pr, w=np.array([TWO_PI * f2 * 100])).mag_db[0]
    lo = analyze(pr, w=np.array([TWO_PI * f1 / 100])).mag_db[0]
    assert -40 * n_lo - 0.01 <= hi <= -40 * n_lo + 1e-9
    assert -40 * n_hi - 0.05 <= lo <= -40 * n_hi + 1e-9


# ---------------------------------------------------------------------------
# the cascade is the *wideband* construction
# ---------------------------------------------------------------------------

def test_narrow_lower_edge_limit_recovers_lp_leg():
    """f1 → 0 makes the HP leg transparent across the band: the cascade
    converges to the LP leg."""
    n_lo, f2 = 4, 1e4
    f1 = f2 / 1000.0
    pr = design_prototype(_asym_spec(Approximation.BUTTERWORTH, n_lo, 2,
                                     f1, f2))
    lp_leg = design_prototype(FilterSpec(
        approx=Approximation.BUTTERWORTH, ftype=FilterType.LOWPASS,
        order=n_lo, cutoff_hz=f2))
    w = TWO_PI * np.linspace(f2 / 3, f2, 200)
    ratio = np.abs(_eval(pr, w)) / np.abs(_eval(lp_leg, w))
    assert np.max(np.abs(ratio - 1.0)) < 1e-6


def test_narrow_upper_edge_limit_recovers_hp_leg():
    n_hi, f1 = 4, 1e3
    f2 = 1000.0 * f1
    pr = design_prototype(_asym_spec(Approximation.BUTTERWORTH, 2, n_hi,
                                     f1, f2))
    hp_leg = design_prototype(FilterSpec(
        approx=Approximation.BUTTERWORTH, ftype=FilterType.HIGHPASS,
        order=n_hi, cutoff_hz=f1))
    w = TWO_PI * np.linspace(f1, 3 * f1, 200)
    ratio = np.abs(_eval(pr, w)) / np.abs(_eval(hp_leg, w))
    assert np.max(np.abs(ratio - 1.0)) < 1e-6


def test_midband_droop_vanishes_with_band_separation():
    """Documented wideband caveat: the cascade's midband droop (both legs
    in-band but short of their passband levels) shrinks as f2/f1 grows."""
    droops = []
    for ratio in (1.5, 10.0, 1000.0):
        f1, f2 = 1e3, 1e3 * ratio
        pr = design_prototype(_asym_spec(Approximation.BUTTERWORTH, 4, 4,
                                         f1, f2))
        w = TWO_PI * np.linspace(f1, f2, 400)
        droops.append(-float(analyze(pr, w=w).mag_db.max()))
    assert droops[0] > droops[1] > droops[2]
    assert droops[2] < 0.01          # wideband: essentially flat midband


# ---------------------------------------------------------------------------
# digital end-to-end
# ---------------------------------------------------------------------------

def test_digital_cascade_end_to_end():
    fs, f1, f2 = 1e5, 1e3, 1e4
    n_lo, n_hi = 3, 5
    spec = _asym_spec(Approximation.BUTTERWORTH, n_lo, n_hi, f1, f2)
    dig = design_iir(spec, fs)
    assert dig.order == n_lo + n_hi
    assert dig.sos.shape == (4, 6)
    assert np.all(np.abs(dig.poles) < 1.0)              # stable
    # bilinear preserves magnitude exactly at prewarped frequencies
    wa1 = 2 * fs * np.tan(np.pi * f1 / fs)
    analog = np.abs(_eval(design_prototype(FilterSpec(
        approx=spec.approx, ftype=spec.ftype, order=n_lo, order_hi=n_hi,
        cutoff_hz=wa1 / TWO_PI, cutoff2_hz=(2 * fs * np.tan(np.pi * f2 / fs))
        / TWO_PI, rp_db=spec.rp_db, asymmetric=True)), [wa1]))[0]
    # worN is in Hz when fs is given (rad/sample otherwise)
    _, h = sgn.sosfreqz(dig.sos, worN=np.array([f1]), fs=fs)
    digital = np.abs(h[0])
    assert abs(digital - analog) <= 1e-9 * max(1.0, analog)


# ---------------------------------------------------------------------------
# spec validation + describe
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("kwargs,exc", [
    (dict(ftype=FilterType.LOWPASS), ValueError),
    (dict(ftype=FilterType.BANDSTOP, cutoff2_hz=2e4), ValueError),
    (dict(order_hi=None), ValueError),
    (dict(order_hi=0), ValueError),
    (dict(order_hi=-2), ValueError),
    (dict(order=0), ValueError),
    (dict(approx=Approximation.BESSEL), NotImplementedError),
    (dict(approx=Approximation.CHEBYSHEV2, rs_db=40.0), NotImplementedError),
    (dict(approx=Approximation.ELLIPTIC, rp_db=0.5, rs_db=40.0),
     NotImplementedError),
    (dict(approx=Approximation.LEGENDRE), NotImplementedError),
    (dict(approx=Approximation.GAUSSIAN), NotImplementedError),
])
def test_spec_validation(kwargs, exc):
    base = dict(approx=Approximation.BUTTERWORTH,
                ftype=FilterType.BANDPASS, order=3, order_hi=5,
                cutoff_hz=1e3, cutoff2_hz=1e4, asymmetric=True)
    base.update(kwargs)
    with pytest.raises(exc):
        FilterSpec(**base)


def test_auto_order_guard():
    """order=None set after construction (GUI 'auto' checkbox path) is still
    caught by auto_order — a joint (LP×HP) order search is future work."""
    import dataclasses
    sp = _asym_spec()
    sp.order = None                        # bypasses __post_init__
    from filterlab.core.autoorder import auto_order
    with pytest.raises(NotImplementedError, match="joint search"):
        auto_order(sp)
    # and construction-time refusal
    with pytest.raises(NotImplementedError):
        dataclasses.replace(sp, order=None)


def test_describe_and_symmetric_unaffected():
    sp = _asym_spec(Approximation.CHEBYSHEV1, 3, 5)
    d = sp.describe()
    assert "asym-bandpass" in d and "N=3+5" in d and "Rp=0.5 dB/leg" in d
    # order_hi is ignored when asymmetric is False: plain band transform
    plain = FilterSpec(approx=Approximation.BUTTERWORTH,
                       ftype=FilterType.BANDPASS, order=3, cutoff_hz=1e3,
                       cutoff2_hz=1e4, order_hi=7)
    pr = design_prototype(plain)
    assert pr.order == 6 and "asym" not in plain.describe()


# ---------------------------------------------------------------------------
# CLI wiring: design, iir, and the honest LC / component refusals
# ---------------------------------------------------------------------------

def test_cli_design_asym(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "chebyshev1", "--type", "bandpass",
               "--order", "3", "--order-hi", "5", "--cutoff", "1000",
               "--cutoff2", "10000", "--rp", "0.5", "--asym"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "asym-bandpass N=3+5" in out
    assert "order (realized): 8" in out


def test_cli_design_asym_lc_refusal_and_component_cascade(capsys):
    """--lc on asym still refuses (no LC chain); --components now goes
    through the verified active-cascade engine (roadmap #13) instead of
    the old stage-bank roadmap refusal."""
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--order-hi", "5", "--cutoff", "1000",
               "--cutoff2", "10000", "--asym", "--lc", "--components"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "no LC chain synthesis" in out
    assert "parametric / Tx-line" in out
    assert "stage-bank synthesis is roadmap" not in out
    assert "MFB BP (origin zero)" in out          # HP leg's odd zero budget
    assert "verified: coefficient identity" in out
    assert "Sallen-Key LP" in out                 # LP leg's pole pair


def test_cli_iir_asym(capsys):
    from filterlab.cli import main
    rc = main(["iir", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--order-hi", "5", "--cutoff", "1000",
               "--cutoff2", "10000", "--fs", "100000", "--asym"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "sections: 4" in out


def test_cli_asym_unsupported_family(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "bessel", "--type", "bandpass",
               "--order", "3", "--order-hi", "5", "--cutoff", "1000",
               "--cutoff2", "10000", "--asym"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Butterworth / Chebyshev-I" in err


def test_cli_asym_missing_order_hi(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "bandpass",
               "--order", "3", "--cutoff", "1000", "--cutoff2", "10000",
               "--asym"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "order_hi" in err