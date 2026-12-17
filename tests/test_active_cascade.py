"""Verification for the active-cascade synthesis engine (roadmap #13).

Three levels, mirroring the module's own verification contract:

1. **stage level** — every stage's closed form is checked against a direct
   nodal solve of its circuit (Sallen-Key LP/HP inside the notch summer,
   the inverting summer KCL itself, and the three gain-stage topologies),
   so a numerator-scale or sign error cannot hide behind a pole check;
2. **cascade level** — the full cascade's rational function is compared
   against the prototype's exact poles/zeros/gain through an *independent*
   path (``transfer_function``), across every approximation and response,
   including the Butterworth high-pass regression (the old per-family
   recipe placed one origin zero too few and rolled off at HF) and the
   band-stop prototypes whose zeros are n-fold at ±j·w0;
3. **refusal level** — structurally impossible inputs raise
   ``ActiveSynthesisError`` with the reason, and a tampered component
   (Rb off by 1%) is caught by ``verify`` — the verification is a
   measurement, not a label.
"""
from __future__ import annotations

import math
from dataclasses import replace as dc_replace

import numpy as np
import pytest

from filterbench.active_cascade import (
    ActiveCascade,
    ActiveSynthesisError,
    FirstOrderHP,
    GainStage,
    MFBBP,
    NotchSection,
    active_cascade,
    first_order_hp,
    gain_stage,
    notch_section,
    user_notch_pz,
)
from filterbench.core import (
    Approximation,
    FilterSpec,
    FilterType,
    design_prototype,
    transfer_function,
)
from filterbench.topology import SallenKeyHP, SallenKeyLP

RP = 0.5
RS = 40.0


# ---------------------------------------------------------------------------
# Nodal solvers (duplicated from test_topology.py to keep this file
# self-contained; identical equations)
# ---------------------------------------------------------------------------

def _sk_lp_nodal(R1, R2, C1, C2, K, s):
    """Sallen-Key LP by nodal analysis: Vin--R1--A--R2--B(=V+); C1: A->Vout;
    C2: B->GND; Vout = K*V+.  Solves the 3x3 complex system, Vin = 1."""
    A = np.array([
        [1 / R1 + 1 / R2 + s * C1, -1 / R2, -s * C1],
        [-1 / R2, 1 / R2 + s * C2, 0.0],
        [0.0, -K, 1.0],
    ], dtype=complex)
    b = np.array([1 / R1, 0.0, 0.0], dtype=complex)
    return np.linalg.solve(A, b)[2]


def _sk_hp_nodal(R1, R2, C1, C2, K, s):
    """Sallen-Key HP by nodal analysis: Vin--C1--A--C2--B(=V+); R1: A->Vout;
    R2: B->GND; Vout = K*V+.  Solves the 3x3 complex system, Vin = 1."""
    A = np.array([
        [s * C1 + s * C2 + 1 / R1, -s * C2, -1 / R1],
        [-s * C2, s * C2 + 1 / R2, 0.0],
        [0.0, -K, 1.0],
    ], dtype=complex)
    b = np.array([s * C1, 0.0, 0.0], dtype=complex)
    return np.linalg.solve(A, b)[2]


def _summer_nodal(v_lp, v_hp, Ra, Rb, Rf):
    """Inverting summer by KCL at the virtual ground: the summing node is
    at 0 V and draws no current, so  v_lp/Ra + v_hp/Rb + vout/Rf = 0."""
    return -Rf * (v_lp / Ra + v_hp / Rb)


def _grid(w_ref: float, n: int = 41) -> np.ndarray:
    return np.logspace(np.log10(w_ref / 100), np.log10(w_ref * 100), n)


# ---------------------------------------------------------------------------
# 1. Stage level — nodal verification
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q", [0.707, 1.0, 1.844, 5.0])
@pytest.mark.parametrize("rho", [1.0, 2.0, 5.0])
def test_notch_section_matches_nodal_composition(q, rho):
    """The notch closed form must equal the circuit end to end: nodal
    Sallen-Key LP and HP outputs, summed by the summer's KCL — not merely
    its zeros and poles (a summer-scale error is invisible to those)."""
    w0 = 2 * np.pi * 1000
    C = 10e-9
    ns = notch_section(w0, q, zero_omega=rho * w0, cap=C)
    lp, hp = ns.lp, ns.hp
    # identical R/C/K => one shared denominator (the whole trick)
    assert (lp.R1, lp.R2, lp.C1, lp.C2, lp.K) == \
           (hp.R1, hp.R2, hp.C1, hp.C2, hp.K)
    n_compared = 0
    for w in _grid(w0):
        s = 1j * w
        v_lp = _sk_lp_nodal(lp.R1, lp.R2, lp.C1, lp.C2, lp.K, s)
        v_hp = _sk_hp_nodal(hp.R1, hp.R2, hp.C1, hp.C2, hp.K, s)
        h_ref = _summer_nodal(v_lp, v_hp, ns.Ra, ns.Rb, ns.Rf)
        h_cf = ns.h(s)
        # At the zero itself the closed form is exactly 0 while the nodal
        # 3x3 solve carries ~1e-14 of noise — both sides are zero, so the
        # comparison carries no signal there (the exact-zero assertion
        # below pins it).  Mask the neighborhood on *both* sides.
        if min(abs(h_cf), abs(h_ref)) < 1e-10 * abs(ns.h(0j)):
            continue
        assert h_cf == pytest.approx(h_ref, rel=1e-10, abs=1e-14)
        n_compared += 1
    assert n_compared >= 20              # the mask must not eat the grid
    # endpoints: DC gain -K*Rf/Ra, HF gain -K*Rf/Rb
    a0 = lp.R1 * lp.R2 * lp.C1 * lp.C2
    assert ns.h(0j) == pytest.approx(-lp.K * ns.Rf / ns.Ra, rel=1e-12)
    assert ns.h(1j * 1e11) == pytest.approx(-lp.K * ns.Rf / ns.Rb, rel=1e-6)
    # exact zero at the resistor-ratio frequency
    wz = w0 * math.sqrt(ns.Rb / ns.Ra)
    assert wz == pytest.approx(rho * w0, rel=1e-12)
    assert abs(ns.h(1j * wz)) < 1e-9 * abs(ns.h(0j))


@pytest.mark.parametrize("q", [1.0, 2.0])
def test_notch_zero_moves_with_resistor_ratio_only(q):
    """Rb/Ra sets the zero; the shared SK pair (poles) must not move."""
    w0 = 2 * np.pi * 1000
    ns1 = notch_section(w0, q, zero_omega=2.0 * w0)
    ns2 = notch_section(w0, q, zero_omega=3.0 * w0)
    assert ns1.zero_omega == pytest.approx(2.0 * w0, rel=1e-12)
    assert ns2.zero_omega == pytest.approx(3.0 * w0, rel=1e-12)
    # poles identical (same omega0, Q => same R/C/K)
    for attr in ("R1", "R2", "C1", "C2", "K"):
        assert getattr(ns1.lp, attr) == getattr(ns2.lp, attr)
    p1 = np.roots([1.0, ns1.lp.omega0 / ns1.lp.q, ns1.lp.omega0 ** 2])
    p2 = np.roots([1.0, ns2.lp.omega0 / ns2.lp.q, ns2.lp.omega0 ** 2])
    assert np.allclose(np.sort_complex(p1), np.sort_complex(p2), atol=1e-9)


def test_notch_section_rescales_summer_and_refuses_absurd():
    """Extreme zero/pole ratios rescale the summer resistors to stay in
    the sane range; an infeasible ratio is refused, not shipped."""
    w0 = 2 * np.pi * 1000
    # rho = 100: Rb would be 1e8 at rf = 10k -> rescale down (rf = 1k)
    ns = notch_section(w0, 1.0, zero_omega=100.0 * w0)
    assert 100.0 <= ns.Ra <= 10e6
    assert 100.0 <= ns.Rb <= 10e6
    assert ns.Rb / ns.Ra == pytest.approx(1e4, rel=1e-9)   # ratio preserved
    # rho = 1e4: no resistor pair in range realizes the ratio -> refuse
    with pytest.raises(ActiveSynthesisError, match="feasible range"):
        notch_section(w0, 1.0, zero_omega=1e4 * w0)


def test_notch_section_q_limit():
    """Q <= 0.5 has no equal-R/equal-C Sallen-Key section."""
    with pytest.raises(ValueError, match="Q > 0.5"):
        notch_section(2 * np.pi * 1000, 0.4, zero_omega=2 * np.pi * 1000)


@pytest.mark.parametrize("q", [0.707, 1.0, 2.0])
def test_first_order_hp(q):
    """CR high-pass: H = s/(s + 1/RC); zero at the origin, pole at -wp,
    HF gain 1."""
    wp = 2 * np.pi * 1000
    st = first_order_hp(wp)
    for w in _grid(wp):
        s = 1j * w
        assert st.h(s) == pytest.approx(s / (s + wp), rel=1e-12)
    assert st.h(0j) == 0.0
    assert st.h(1j * 1e11) == pytest.approx(1.0, rel=1e-5)
    assert 1.0 / (st.R * st.C) == pytest.approx(wp, rel=1e-12)


@pytest.mark.parametrize("g", [-5.0, -0.25, 0.5, 1.0, 3.0, 12.0])
def test_gain_stage_modes_match_nodal(g):
    """Each gain mode's closed form (a constant G) must equal the nodal
    solve of its resistor network — pins signs and the mode selection."""
    st = gain_stage(g)
    assert st.g == pytest.approx(g, rel=1e-14)
    for s in (0j, 1j, 1e6 * 1j):        # gain is frequency-independent
        assert st.h(s) == pytest.approx(g, rel=1e-14)
    if g < 0:                            # inverting: virtual-ground KCL
        vout = -st.Rf / st.Rin * 1.0
        assert vout == pytest.approx(g, rel=1e-12)
    elif g < 1.0:                        # divider into a buffer
        v = 1.0 * st.Rg2 / (st.Rg + st.Rg2)
        assert v == pytest.approx(g, rel=1e-12)
    else:                                # non-inverting: V- = V+ = Vin
        vout = 1.0 * (1.0 + st.Rf / st.Rg)
        assert vout == pytest.approx(g, rel=1e-12)


@pytest.mark.parametrize("g", [0.0, -1e7, 1e7, 1e-9, float("nan"),
                               float("inf")])
def test_gain_stage_refusals(g):
    """Zero gain deletes the filter; gains outside the single-op-amp
    resistor window are refused, not shipped with absurd resistors."""
    with pytest.raises(ActiveSynthesisError):
        gain_stage(g)


# ---------------------------------------------------------------------------
# 2. Cascade level — identity against the prototype, every family
# ---------------------------------------------------------------------------

def _proto(approx, n, ftype, cutoff=1000.0, cutoff2=2000.0):
    kw = {}
    if approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2):
        kw = dict(rp_db=RP if approx is Approximation.ELLIPTIC else 0.1,
                  rs_db=RS)
    if ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
        kw["cutoff2_hz"] = cutoff2
    spec = FilterSpec(approx=approx, ftype=ftype, order=n,
                      cutoff_hz=cutoff, **kw)
    return spec, design_prototype(spec)


_FAMILIES = [
    pytest.param(a, n, ft, id=f"{a.value}-n{n}-{ft.value}")
    for a in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2,
              Approximation.BUTTERWORTH, Approximation.CHEBYSHEV1,
              Approximation.BESSEL, Approximation.GAUSSIAN,
              Approximation.LEGENDRE)
    for n in (3, 4, 5)
    for ft in (FilterType.LOWPASS, FilterType.HIGHPASS,
               FilterType.BANDPASS, FilterType.BANDSTOP)
    # cheb2 n=3 bandstop over [1k, 2k] is structurally refused (3 jω zero
    # pairs, 2 complex pole pairs) — covered by its own refusal test.
    if not (a is Approximation.CHEBYSHEV2 and n == 3
            and ft is FilterType.BANDSTOP)
]


@pytest.mark.parametrize("approx,n,ftype", _FAMILIES)
def test_cascade_reproduces_prototype_exactly(approx, n, ftype):
    """Every family/response the analog prototype supports: the cascade's
    rational function must equal gain*Z(s)/P(s) — checked through the
    independent ``transfer_function`` path, on a dense grid."""
    _, proto = _proto(approx, n, ftype)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    w = np.logspace(1, math.log10(max(1e4, 20 * np.pi * 5000)), 600)
    s = 1j * w
    ht = np.polyval(b, s) / np.polyval(a, s)
    hc = casc.transfer(s)
    # Mask the deep-null neighborhoods (same philosophy as the engine's
    # grid leg): float cancellation there carries no comparison signal —
    # at an m-fold zero the polyval noise floor is ~1e-7 (measured on the
    # gaussian n=5 band-stop, whose 10 zeros are all 5-fold at ±j·w0),
    # while a missing/misplaced zero blows the ratio up to O(1) at the
    # *flanking* unmasked points.  1e-6 keeps every detection.
    mask = np.abs(ht) > 1e-6 * np.abs(ht).max()
    ratio = np.abs(hc[mask] / ht[mask] - 1.0)
    assert ratio.max() < 1e-6
    m = casc.verify()
    assert m["identity"] < 1e-9
    assert m["grid"] < 1e-6
    assert casc.opamp_count >= 1
    assert isinstance(casc.stages[-1], GainStage)


@pytest.mark.parametrize("approx", [Approximation.ELLIPTIC,
                                    Approximation.CHEBYSHEV2])
def test_cascade_carries_transmission_zeros(approx):
    """The point of #13: the cascade reproduces the finite transmission
    zeros (deep nulls) that pole-only stages cannot — the elliptic LP
    notch at the family's zero frequency is deep in the realized
    cascade, and the DC gain matches the prototype's."""
    _, proto = _proto(approx, 3, FilterType.LOWPASS)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    wz = max(abs(z.imag) for z in proto.zeros)
    # deep null exactly at the prototype's zero frequency
    at_zero = abs(casc.transfer(1j * wz))
    ref = abs(casc.transfer(1j * wz * 1.5))
    assert at_zero < 1e-6 * ref
    # and the prototype's own anchors
    h_dc = casc.transfer(0j)
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    assert h_dc == pytest.approx(np.polyval(b, 0j) / np.polyval(a, 0j),
                                 rel=1e-9)


def test_butterworth_hp3_origin_zero_regression():
    """The old per-family HP recipe gave the real pole a passive RC
    *low-pass*: 2 origin zeros instead of 3, and an HF asymptote rolling
    off (-78 dB at 1e8 rad/s where the target is 0 dB).  The engine's
    CR-HP stage (origin zero + real pole) fixes both."""
    _, proto = _proto(Approximation.BUTTERWORTH, 3, FilterType.HIGHPASS)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    # three zeros, all at the origin
    assert len(casc.zeros) == 3
    assert np.max(np.abs(np.asarray(casc.zeros))) < 1e-9
    # HF gain -> |proto.gain| = 1 (the old recipe: ~1.3e-4)
    h_hf = abs(casc.transfer(1j * 1e8))
    assert h_hf == pytest.approx(abs(proto.gain), rel=1e-3)
    # a CR high-pass stage is present (the stage the old recipe lacked)
    assert any(isinstance(st, FirstOrderHP) for st in casc.stages)
    casc.verify()


def test_butterworth_bs3_notches_are_nfold_at_w0():
    """Band-stop prototypes carry n copies of every zero at ±j·w0
    (measured: 3 at each, to 2e-12 of w0).  The engine hosts them in
    notch sections sharing ω_z = ω0, and the m-fold roots are matched
    with the multiplicity-aware tolerance (np.roots resolves an m-fold
    root only to ~eps^(1/m))."""
    _, proto = _proto(Approximation.BUTTERWORTH, 3, FilterType.BANDSTOP,
                      cutoff=1000.0, cutoff2=2000.0)
    w0 = math.sqrt(1000.0 * 2000.0) * 2 * np.pi
    zs = np.asarray(proto.zeros, complex)
    assert len(zs) == 6
    assert np.max(np.abs(np.abs(zs) - w0)) < 1e-8      # all at ±j·w0
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    notches = [st for st in casc.stages if isinstance(st, NotchSection)]
    assert len(notches) == 3
    for ns in notches:
        assert ns.zero_omega == pytest.approx(w0, rel=1e-9)
    m = casc.verify()
    assert m["identity"] < 1e-9
    # exact zeros: |H| at ±j·w0 is float-noise, orders below the peak
    peak = np.max(np.abs(casc.transfer(1j * np.logspace(2, 6, 200))))
    assert np.max(np.abs(casc.transfer(1j * w0))) < 1e-6 * peak


def test_asym_bp_origin_zero_budget():
    """Frequency-asymmetrical BP (LP leg + HP leg): the HP leg's odd
    origin-zero budget lands in an MFB band-pass stage (origin zero +
    complex pole pair) — the structure the old per-pair recipe could not
    express.  Verified end to end."""
    spec = FilterSpec(approx=Approximation.BUTTERWORTH,
                      ftype=FilterType.BANDPASS, order=3,
                      cutoff_hz=1000.0, cutoff2_hz=10000.0,
                      asymmetric=True, order_hi=5, rp_db=RP)
    proto = design_prototype(spec)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    assert any(isinstance(st, MFBBP) for st in casc.stages)
    assert sum(1 for st in casc.stages
               if isinstance(st, FirstOrderHP)) == 2   # two real poles
    b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
    w = np.logspace(2, 6, 400)
    s = 1j * w
    ht = np.polyval(b, s) / np.polyval(a, s)
    hc = casc.transfer(s)
    mask = np.abs(ht) > 1e-6 * np.abs(ht).max()
    assert np.abs(hc[mask] / ht[mask] - 1.0).max() < 1e-8
    casc.verify()


# ---------------------------------------------------------------------------
# User-placed notches
# ---------------------------------------------------------------------------

def test_user_notch_pz_structure():
    wz = 2 * np.pi * 60
    q = 10.0
    poles, zeros = user_notch_pz(wz, q)
    sig = -wz / (2 * q)
    wd = wz * math.sqrt(1 - 1 / (4 * q**2))
    assert poles[0].real == pytest.approx(sig, rel=1e-12)
    assert abs(poles[0].imag) == pytest.approx(wd, rel=1e-12)
    assert poles[1] == pytest.approx(np.conj(poles[0]), rel=1e-12)
    assert abs(poles[0]) == pytest.approx(wz, rel=1e-12)   # |p| = wz
    assert zeros[0] == pytest.approx(1j * wz, rel=1e-12)
    assert zeros[1] == pytest.approx(-1j * wz, rel=1e-12)
    with pytest.raises(ValueError, match="Q"):
        user_notch_pz(wz, 0.5)
    with pytest.raises(ValueError):
        user_notch_pz(-1.0, q)


def test_user_notches_inserted_into_butterworth_lp():
    """60/180 Hz notches (Q = 10) on a 1 kHz Butterworth LP n=4: exact
    deep nulls at the user frequencies, and the base passband (far below
    the notches) kept to within the section's own pole ripple."""
    _, proto = _proto(Approximation.BUTTERWORTH, 4, FilterType.LOWPASS)
    poles = np.asarray(proto.poles, complex)
    zeros = np.asarray(proto.zeros, complex)
    for f in (60.0, 180.0):
        pz, zz = user_notch_pz(2 * np.pi * f, 10.0)
        poles = np.concatenate([poles, pz])
        zeros = np.concatenate([zeros, zz])
    casc = active_cascade(poles, zeros, proto.gain)
    assert len(casc.zeros) == 4          # two user notch pairs
    f_hz = np.array([60.0, 180.0])
    depth = casc.magnitude_db(f_hz)
    assert np.all(depth < -100.0)            # deep nulls (float cancellation)
    base = active_cascade(proto.poles, proto.zeros, proto.gain)
    f_pb = np.logspace(math.log10(5), math.log10(30), 200)
    dev = np.abs(casc.magnitude_db(f_pb) - base.magnitude_db(f_pb))
    assert dev.max() < 0.05                  # measured: ~0.02 dB
    casc.verify()


def test_user_notch_on_elliptic_keeps_family_zeros():
    """A user notch added to an elliptic design must not disturb the
    family's own transmission zero — both nulls present, cascade exact."""
    _, proto = _proto(Approximation.ELLIPTIC, 3, FilterType.LOWPASS)
    poles = np.asarray(proto.poles, complex)
    zeros = np.asarray(proto.zeros, complex)
    pz, zz = user_notch_pz(2 * np.pi * 50.0, 10.0)
    poles = np.concatenate([poles, pz])
    zeros = np.concatenate([zeros, zz])
    casc = active_cascade(poles, zeros, proto.gain)
    wz_family = max(abs(z.imag) for z in proto.zeros)
    ref = abs(casc.transfer(1j * wz_family * 1.3))
    assert abs(casc.transfer(1j * wz_family)) < 1e-6 * ref
    assert abs(casc.transfer(1j * 2 * np.pi * 50.0)) < 1e-6 * ref
    casc.verify()


# ---------------------------------------------------------------------------
# 3. Refusal level — structure, stability, sanity, tamper detection
# ---------------------------------------------------------------------------

def _bp2():
    return (np.array([-1000 + 1000j, -1000 - 1000j]), np.array([]), 1.0)


def test_refusal_complex_zero():
    poles, _, g = _bp2()
    with pytest.raises(ActiveSynthesisError, match="off the j"):
        active_cascade(poles, np.array([1 + 1j, 1 - 1j]), g)


def test_refusal_more_zero_pairs_than_pole_pairs():
    """cheb2 BS n=3 over a wide band: the LP->BS mapping leaves 2 real
    poles and 3 jω zero pairs — zero pairs with no resonant section to
    hang from is refused (not dropped, not approximated)."""
    _, proto = _proto(Approximation.CHEBYSHEV2, 3, FilterType.BANDSTOP,
                      cutoff=1000.0, cutoff2=2000.0)
    with pytest.raises(ActiveSynthesisError, match="zero pairs but only"):
        active_cascade(proto.poles, proto.zeros, proto.gain)


def test_refusal_rhp_and_axis_poles():
    with pytest.raises(ActiveSynthesisError, match="right half plane"):
        active_cascade(np.array([100 + 100j, 100 - 100j]), np.array([]), 1.0)
    with pytest.raises(ActiveSynthesisError, match="jω axis"):
        active_cascade(np.array([100j, -100j]), np.array([]), 1.0)


def test_refusal_non_conjugate_closed():
    with pytest.raises(ActiveSynthesisError, match="conjugate"):
        active_cascade(np.array([-1000 + 1000j, -3000.0]), np.array([]), 1.0)
    with pytest.raises(ActiveSynthesisError, match="conjugate"):
        active_cascade(np.array([-1000 + 1000j, -1000 - 1000j]),
                       np.array([1e-9 + 1j, -1e-9 - 1j]), 1.0)


def test_refusal_gain_and_budget():
    with pytest.raises(ActiveSynthesisError, match="nonzero"):
        active_cascade(np.array([-1000 + 1000j, -1000 - 1000j]),
                       np.array([]), 0.0)
    with pytest.raises(ActiveSynthesisError, match="empty pole set"):
        active_cascade(np.array([]), np.array([]), 1.0)
    with pytest.raises(ValueError, match="cap"):
        active_cascade(np.array([-1000 + 1000j, -1000 - 1000j]),
                       np.array([]), 1.0, cap=0.0)


def test_tampered_component_fails_verification():
    """Verification is a measurement: moving a notch summer resistor 1%
    moves the zero off the prototype's and must be caught loudly."""
    _, proto = _proto(Approximation.ELLIPTIC, 3, FilterType.LOWPASS)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    casc.verify()                                    # clean build passes
    i = next(k for k, st in enumerate(casc.stages)
             if isinstance(st, NotchSection))
    st = casc.stages[i]
    casc.stages[i] = dc_replace(st, Rb=st.Rb * 1.01)
    with pytest.raises(ActiveSynthesisError, match="verification failed"):
        casc.verify()
    # and a tampered gain stage is caught too
    casc2 = active_cascade(proto.poles, proto.zeros, proto.gain)
    g = casc2.stages[-1]
    casc2.stages[-1] = dc_replace(g, Rf=g.Rf * 1.02)
    with pytest.raises(ActiveSynthesisError, match="verification failed"):
        casc2.verify()


def test_describe_lists_every_stage_kind():
    _, proto = _proto(Approximation.ELLIPTIC, 3, FilterType.LOWPASS)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    text = casc.describe()
    assert "notch" in text
    assert "1st-order RC LP" in text
    assert "gain" in text
    assert "totals:" in text and "op-amps" in text


def test_opamp_count_accounts_for_notch_stages():
    """A notch section costs 3 op-amps (two Sallen-Key + the summer);
    passive RC/CR stages cost none."""
    _, proto = _proto(Approximation.ELLIPTIC, 3, FilterType.LOWPASS)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain)
    # 1 notch (3) + 1 passive RC (0) + 1 gain stage (1) = 4
    assert casc.opamp_count == 4


# ---------------------------------------------------------------------------
# CLI wiring (roadmap #13)
# ---------------------------------------------------------------------------

def test_cli_elliptic_components_now_synthesize(capsys):
    """The old per-family refusal ('notch-stage synthesis is on the
    roadmap') is gone: every family routes through the verified engine."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--rp", "0.5",
               "--rs", "40", "--components"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "roadmap" not in out
    assert "stage 1: notch" in out
    assert "verified: coefficient identity" in out
    assert "totals:" in out


def test_cli_user_notch_insertion(capsys):
    """--notch-hz extends the design: exact zeros at the user frequencies
    appear in the pole/zero printout and in the stage list."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--components",
               "--notch-hz", "60,180", "--notch-q", "10"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "user notches: 60 Hz, 180 Hz" in out
    assert out.count("stage 1: notch") + out.count("stage 2: notch") >= 1
    # the two user notch frequencies appear as hosted zeros
    assert "60 Hz" in out and "180 Hz" in out
    assert "verified: coefficient identity" in out


def test_cli_notch_requires_components(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--notch-hz", "60"])
    assert rc == 2
    assert "--components" in capsys.readouterr().err


@pytest.mark.parametrize("notch_hz,notch_q,fragment", [
    ("60,abc", "10", "not a number"),
    ("", "10", "empty field"),
    ("-5", "10", "positive and finite"),
    ("60", "0.5", "Sallen-Key limit"),
    ("60", "nan", "Sallen-Key limit"),
])
def test_cli_notch_bad_input_exits_2(capsys, notch_hz, notch_q, fragment):
    from filterbench.cli import main
    rc = main(["design", "--approx", "butterworth", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--components",
               "--notch-hz", notch_hz, "--notch-q", notch_q])
    assert rc == 2
    assert fragment in capsys.readouterr().err


def test_cli_structural_refusal_prints_reason(capsys):
    """cheb2 BS n=3 over a wide band: the engine refuses with the reason
    (zero pairs without pole pairs to host them), rc stays 0 — the design
    itself is fine, only the stage realization is structurally blocked."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev2", "--type", "bandstop",
               "--order", "3", "--cutoff", "1000", "--cutoff2", "2000",
               "--rs", "40", "--components"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "component synthesis: 3 jω zero pairs but only 2 complex pole" in out
    assert "stage 1:" not in out


def test_bw4_with_mains_notches_orders_lp_stages_by_ascending_q():
    """Lower-Q Sallen-Key LP (Q≈0.5412) must precede higher-Q (Q≈1.307) for dynamic headroom."""
    from filterbench.active_cascade import user_notch_pz
    from filterbench.topology import SallenKeyLP

    spec, proto = _proto(Approximation.BUTTERWORTH, 4, FilterType.LOWPASS, cutoff=1000.0)
    p = np.asarray(proto.poles, complex)
    z = np.asarray(proto.zeros, complex)
    for f_n in (50.0, 150.0):
        pz, zz = user_notch_pz(2.0 * np.pi * f_n, 15.0)
        p = np.concatenate([p, pz])
        z = np.concatenate([z, zz])
    casc = active_cascade(p, z, proto.gain, cap=10e-9)
    lp_qs = [st.q for st in casc.stages if isinstance(st, SallenKeyLP)]
    assert len(lp_qs) == 2
    assert lp_qs[0] < lp_qs[1]
    assert lp_qs[0] == pytest.approx(0.541196, rel=1e-4)
    assert lp_qs[1] == pytest.approx(1.306563, rel=1e-4)
    # Unit consistency: Ω used across active stage descriptions
    desc = casc.describe()
    assert " Ω" in desc and " ohm" not in desc


def test_cheb2_subsonic_hp_divider_keeps_practical_resistors_and_warns_above_200k():
    """Cheb-II N=5 80 Hz HP (G≈0.00732) scales Rg2 down so Rg <= 100 kΩ instead of 1.36 MΩ;
    extreme attenuation (Rg > 200 kΩ) still synthesizes accurately and emits a PCB note."""
    spec = FilterSpec(
        approx=Approximation.CHEBYSHEV2,
        ftype=FilterType.HIGHPASS,
        order=5,
        cutoff_hz=80.0,
        rs_db=50.0,
    )
    proto = design_prototype(spec)
    casc = active_cascade(proto.poles, proto.zeros, proto.gain, cap=100e-9)
    gs = casc.stages[-1]
    assert isinstance(gs, GainStage) and gs.mode == "divider"
    assert gs.Rg <= 100e3 + 1e-6
    assert gs.Rg2 >= 100.0
    assert gs.Rg2 / (gs.Rg + gs.Rg2) == pytest.approx(gs.g, rel=1e-12)
    assert "high R > 200 kΩ" not in casc.describe()

    # Extreme attenuation (G = 2e-4 -> Rg ≈ 500 kΩ with Rg2 = 100 Ω) emits warning note
    gs_ext = gain_stage(2e-4)
    assert gs_ext.mode == "divider" and gs_ext.Rg > 200e3
    casc_ext = ActiveCascade(
        stages=[gs_ext], poles=np.array([-1.0]), zeros=np.array([]), gain=2e-4, cap=10e-9
    )
    assert "high R > 200 kΩ" in casc_ext.describe()
