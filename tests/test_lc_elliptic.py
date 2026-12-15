"""Verification suite for the elliptic / Chebyshev-II LC realizability theorem.

The module ``filterbench.lc_elliptic`` records a two-sided result:

* **Odd orders ARE realizable** — exact LC chains with tuned resonant arms
  (the Commercial Filter CAD "Classic LC Tank" π gate, and its impedance-dual T).
  Order 3 ships as exact closed forms; order 5 ships as a deterministic
  numeric solver (fixed seed, engine-gated).  This suite pins the closed
  forms against verified reference values, the solver against its engine
  gate / determinism / π↔T duality, the tuning invariant ``L_t·C_t =
  1/w_z²``, and the ABCD engine's dense-grid re-analysis of every
  synthesized ladder.
* **Even orders are structurally impossible** — even-n elliptic has
  ``S21(0) = 10^(-rp/20) ∉ {0,1}`` (DC: every equal-termination LC chain has
  ``S21(0) ∈ {0,1}`` exactly); even-n Chebyshev-II has ``S21(∞) = gain =
  10^(-rs/20) ∉ {0,1}`` (HF: DC-transparent chains force ``S21(∞) ∈ {0,1}``).
  These are exact structural facts, not search residuals.

Supporting directions (unchanged from the original suite):

1. the prototypes really carry finite transmission zeros (``|H(j w_i)| = 0``
   to machine precision, stopband, both parities);
2. odd-n elliptic decays as ``w^-1`` (n−1 zeros against n poles) while an
   order-n pure chain decays as ``w^-n`` — the two families are different
   networks, and the difference is exactly what the tuned resonators buy;
3. a real Butterworth LC chain has no finite transmission zero.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterbench.core.prototype import _chebyshev2_lp, _elliptic_lp
from filterbench.lc import lc_lowpass, ladder_s_params
from filterbench.lc_elliptic import (StopbandLCError, elliptic_lc_chain_family,
                                   elliptic_lc_refusal,
                                   elliptic_transmission_zeros, lc_odd_n_numeric,
                                   lc_pi3_closed, lc_t3_closed,
                                   stopband_lc_ladder, stopband_target,
                                   verify_stopband_lc)

RP = 0.5      # passband ripple (dB)
RS = 40.0     # stopband attenuation (dB)
R0 = 50.0     # LC termination (ohm)
FC = 1000.0   # LC cutoff (Hz)
WC = 2.0 * math.pi * FC


def _mag_at(z, p, k, w: float) -> float:
    """|H(j w)| for the ZPK model H(s) = k·prod(s-z)/prod(s-p).

    Mirrors the log-domain evaluation in :func:`filterbench.core.response.analyze`
    but takes the *normalized* prototype directly (cutoff = 1 rad/s), so the
    zero frequencies line up with ``elliptic_transmission_zeros``.
    """
    s = 1j * w
    num = np.prod(np.abs(s - z)) if len(z) else 1.0
    den = np.prod(np.abs(s - p))
    return float(abs(k) * num / den)


# ---------------------------------------------------------------------------
# 1. the transmission zeros exist, are real, finite, and stopband
# ---------------------------------------------------------------------------

# Pinned distinct zero frequencies (rp=0.5, rs=40), ascending.  These are the
# |H| = 0 points the tuned resonator arms reproduce exactly.
ANCHORS = {
    3: [3.103098],
    4: [1.734663, 3.861380],
    5: [1.312605, 1.879956],
    6: [1.144340, 1.362253, 3.156811],
    7: [1.069178, 1.165240, 1.704071],
}


@pytest.mark.parametrize("n", sorted(ANCHORS))
def test_transmission_zero_anchors(n):
    wz = elliptic_transmission_zeros(n, RP, RS)
    np.testing.assert_allclose(wz, ANCHORS[n], rtol=1e-5)


@pytest.mark.parametrize("n", range(1, 9))
def test_zero_count_is_floor_n_over_2(n):
    """Odd n -> n-1 finite zeros in +-pairs -> (n-1)/2 distinct; even n ->
    n finite zeros -> n/2 distinct.  Both equal floor(n/2)."""
    wz = elliptic_transmission_zeros(n, RP, RS)
    assert len(wz) == n // 2


@pytest.mark.parametrize("n", sorted(ANCHORS))
def test_magnitude_vanishes_at_every_zero(n):
    """|H(j w_i)| = 0 to machine precision at each transmission zero — the
    defining property the pure-chain S21 = 2/Xi can never match, and the
    tuned resonators reproduce exactly."""
    z, p, k = _elliptic_lp(n, RP, RS)
    for w in elliptic_transmission_zeros(n, RP, RS):
        assert _mag_at(z, p, k, float(w)) < 1e-12


@pytest.mark.parametrize("n", sorted(ANCHORS))
def test_zeros_are_in_the_stopband(n):
    """Every transmission zero lies beyond the normalized cutoff (w = 1),
    i.e. these are genuine stopband zeros, not passband artifacts."""
    wz = elliptic_transmission_zeros(n, RP, RS)
    assert np.all(wz > 1.0)


def test_order_one_has_no_finite_zeros():
    """Elliptic order 1 is a single real pole with no finite zero — the
    degenerate case collapses to one reactive element."""
    assert len(elliptic_transmission_zeros(1, RP, RS)) == 0
    with pytest.raises(ValueError):
        elliptic_transmission_zeros(0, RP, RS)


# ---------------------------------------------------------------------------
# 2. odd-n elliptic decays as w^-1 (|H|·w -> the gain constant)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5, 7])
def test_odd_order_hf_decay_is_w_minus_one(n):
    """|H(j w)|·w -> gain k as w -> inf: the hallmark of n-1 finite zeros
    against n poles.  A pure chain of order n decays as w^-n instead; the
    odd-n π/T ladder matches the prototype because its shunt arms (C for
    LP) supply the extra HF rolloff."""
    z, p, k = _elliptic_lp(n, RP, RS)
    for w in (1e4, 1e5, 1e6):
        assert _mag_at(z, p, k, float(w)) * w == pytest.approx(k, rel=1e-4)


# ---------------------------------------------------------------------------
# 3. even-n structure: improper HF (elliptic) + DC/HF values outside {0,1}
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [4, 6])
def test_even_order_is_improper(n):
    """|H(inf)| -> 10^(-Rs/20) != 0 for even n: the high-frequency gain is
    pinned by the stopband spec, independent of n."""
    z, p, k = _elliptic_lp(n, RP, RS)
    target = 10.0 ** (-RS / 20.0)
    for w in (1e5, 1e6):
        assert _mag_at(z, p, k, float(w)) == pytest.approx(target, rel=1e-6)


@pytest.mark.parametrize("n", [4, 6])
def test_even_elliptic_dc_value_not_in_zero_one(n):
    """The structural impossibility, quantitatively: even-n elliptic's DC
    value is H(0) = 10^(-rp/20) = 0.944061 — strictly between 0 and 1 —
    while every equal-termination LC chain has S21(0) ∈ {0, 1} exactly."""
    z, p, k = _elliptic_lp(n, RP, RS)
    h0 = _mag_at(z, p, k, 0.0)
    assert h0 == pytest.approx(10.0 ** (-RP / 20.0), rel=1e-9)
    assert min(abs(h0 - 1.0), abs(h0)) > 1e-3      # nowhere near {0, 1}


@pytest.mark.parametrize("n", [4, 6])
def test_even_chebyshev2_hf_gain_not_in_zero_one(n):
    """Even-n Chebyshev-II: all zeros finite, so S21(∞) = gain =
    10^(-rs/20) = 0.01 exactly — while a DC-transparent (S21(0)=1) chain's
    all-resonator HF behavior forces S21(∞) ∈ {0, 1}."""
    z, p, k = _chebyshev2_lp(n, RS)
    gain = float(np.real(k))
    assert gain == pytest.approx(10.0 ** (-RS / 20.0), rel=1e-9)
    assert min(abs(gain - 1.0), abs(gain)) > 1e-3
    # and its DC value is 1 (DC-compatible — the obstruction is at HF only)
    assert _mag_at(z, p, gain, 0.0) == pytest.approx(1.0, rel=1e-9)


# ---------------------------------------------------------------------------
# 4. a real Butterworth LC chain has no finite transmission zero
# ---------------------------------------------------------------------------

def test_butterworth_chain_has_no_finite_transmission_zero():
    """The constructive counterexample: a real 3rd-order Butterworth LC ladder
    (L-C-L chain) keeps |S21| strictly positive over six decades and decays as
    w^-3 (= w^-n), never vanishing at any finite frequency — exactly the
    behavior the pure-chain theorem says an elliptic prototype cannot be
    matched by (the π/T ladder fixes it with tuned resonant arms)."""
    lad = lc_lowpass(3, R0, FC)
    f = np.logspace(math.log10(FC / 100), math.log10(FC * 1000), 4000)
    _, s21 = ladder_s_params(lad, f)
    mag = np.abs(s21)
    # strictly positive everywhere on the finite sweep (no transmission zero)
    assert mag.min() > 1e-15
    # the minimum sits at the high-frequency end (still decaying toward 0 as
    # w -> inf, never reaching it at finite w)
    assert f[mag.argmin()] > FC
    # HF asymptote |S21| ~ w^-3:  |S21|·f^3 is constant over the top decade
    hi = f[-500:]
    const = mag[-1] * f[-1] ** 3
    assert np.allclose(mag[-500:] * hi ** 3, const, rtol=1e-3)


def test_chain_and_prototype_decay_rates_differ():
    """Direct side-by-side: over one decade the elliptic n=3 prototype falls
    ~20 dB (|H| ~ w^-1) while the 3rd-order Butterworth chain falls ~60 dB
    (|S21| ~ w^-3) — a 40 dB/decade gap that no choice of single-reactance
    arms closes (and that the π/T ladder's terminal capacitors do close)."""
    z, p, k = _elliptic_lp(3, RP, RS)
    e_lo, e_hi = _mag_at(z, p, k, 1e4), _mag_at(z, p, k, 1e5)
    elliptic_slope = 20 * math.log10(e_hi / e_lo)     # ~ -20 dB/decade
    # Butterworth chain: |S21| ~ C/w^3
    lad = lc_lowpass(3, R0, FC)
    f_lo, f_hi = FC * 10, FC * 100
    b_lo = abs(ladder_s_params(lad, np.array([f_lo]))[1][0])
    b_hi = abs(ladder_s_params(lad, np.array([f_hi]))[1][0])
    chain_slope = 20 * math.log10(b_hi / b_lo)        # ~ -60 dB/decade
    assert elliptic_slope == pytest.approx(-20, abs=2)
    assert chain_slope == pytest.approx(-60, abs=2)
    assert chain_slope - elliptic_slope < -30         # chain is far steeper


# ---------------------------------------------------------------------------
# 5. the odd-n closed forms: verified reference values + invariants
# ---------------------------------------------------------------------------
#
# Reference values from the verified discovery runs (scratch_exact_pi.py /
# scratch_exact_pi2.py, ABCD-engine confirmed): elliptic n=3 for two spec
# pairs and Chebyshev-II n=3 (a *double-root* case — the quadratic's exact
# discriminant vanishes; the double-root value d₁/d₀ is the exact solution).

# (C1, L, C, C3) normalized π solutions, R₀ = wc = 1
PI3_REF = {
    ("elliptic", 0.5, 40.0): (1.517236311629, 1.013145051576,
                              0.102503214873, 1.517236414867),
    ("elliptic", 0.1, 60.0): (1.022519349903, 1.133453591283,
                              0.011917816863, 1.022519453141),
    ("chebyshev II", 0.5, 40.0): (2.838493860733, 5.676987721465,
                                  0.132112316742, 2.838493860733),
}
# (L1, L2, C2, L3) normalized T solutions (impedance duals)
T3_REF = {
    ("elliptic", 0.5, 40.0): (1.517236307493, 0.102503214873,
                              1.013145051576, 1.517236419003),
    ("elliptic", 0.1, 60.0): (1.022519349903, 0.011917816863,
                              1.133453591283, 1.022519453141),
    ("chebyshev II", 0.5, 40.0): (2.838493860733, 0.132112316742,
                                  5.676987721465, 2.838493860733),
}
_CASES = list(PI3_REF)


@pytest.mark.parametrize("case", _CASES)
def test_pi3_closed_form_matches_verified_reference(case):
    approx, rp, rs = case
    tgt = stopband_target(3, approx, rp, rs)
    sols = lc_pi3_closed(tgt.den, tgt.gain, tgt.wz)
    assert len(sols) == 1, f"expected exactly one π solution, got {len(sols)}"
    got = (sols[0]["C1"], sols[0]["L"], sols[0]["C"], sols[0]["C3"])
    np.testing.assert_allclose(got, PI3_REF[case], rtol=1e-7)


@pytest.mark.parametrize("case", _CASES)
def test_t3_closed_form_matches_verified_reference(case):
    approx, rp, rs = case
    tgt = stopband_target(3, approx, rp, rs)
    sols = lc_t3_closed(tgt.den, tgt.gain, tgt.wz)
    assert len(sols) == 1, f"expected exactly one T solution, got {len(sols)}"
    got = (sols[0]["L1"], sols[0]["L2"], sols[0]["C2"], sols[0]["L3"])
    np.testing.assert_allclose(got, T3_REF[case], rtol=1e-7)


@pytest.mark.parametrize("case", _CASES)
def test_tuning_invariant_is_exact(case):
    """The structural forcing: every resonator is tuned to the transmission
    zero, L_t·C_t = 1/w_z² (= gain/d₀ — the DC condition S21(0) = 1), in
    both families and both topologies."""
    approx, rp, rs = case
    tgt = stopband_target(3, approx, rp, rs)
    for sol in lc_pi3_closed(tgt.den, tgt.gain, tgt.wz):
        assert sol["L"] * sol["C"] * tgt.wz[0] ** 2 == pytest.approx(1.0,
                                                                     rel=1e-9)
        assert sol["tune_err"] < 1e-9
    for sol in lc_t3_closed(tgt.den, tgt.gain, tgt.wz):
        assert sol["L2"] * sol["C2"] * tgt.wz[0] ** 2 == pytest.approx(1.0,
                                                                       rel=1e-9)
        assert sol["tune_err"] < 1e-9


@pytest.mark.parametrize("case", [("elliptic", 0.5, 40.0),
                                  ("elliptic", 0.1, 60.0)])
def test_elliptic_pi_is_symmetric_and_satisfies_identities(case):
    """Elliptic n=3 equal-termination π ladder is electrically symmetric
    (C₁ = C₃, vanishing P-quadratic discriminant to float64 rounding) and
    satisfies every closed-form coefficient identity."""
    approx, rp, rs = case
    tgt = stopband_target(3, approx, rp, rs)
    sol = lc_pi3_closed(tgt.den, tgt.gain, tgt.wz)[0]
    assert abs(sol["disc"]) < 1e-12
    assert sol["C1"] == pytest.approx(sol["C3"], rel=1e-12)
    d = tgt.den / tgt.den[0]
    d3, d2, d1, d0 = (float(x) for x in d)
    S = sol["C1"] + sol["C3"]
    P = sol["C1"] * sol["C3"]
    # coefficient identities of the verified closed form
    assert sol["L"] == pytest.approx(2.0 * d1 / d0 - S, rel=1e-9)
    assert sol["C"] == pytest.approx(S * tgt.gain / (2.0 * (d2 - tgt.gain)),
                                     rel=1e-9)
    assert P == pytest.approx(sol["C"] * (2.0 * d3 / tgt.gain - S), rel=1e-9)
    # S is a root of the S-quadratic: S² − (2d₁/d₀)·S + 2(d₂−gain)/d₀ = 0
    b = 2.0 * d1 / d0
    assert S * S - b * S + 2.0 * (d2 - tgt.gain) / d0 == pytest.approx(
        0.0, abs=1e-9)


def test_chebyshev2_n3_is_an_exact_double_root():
    """Chebyshev-II n=3 (rs=40): the π/T quadratics have vanishing exact
    discriminants — the solutions are exact double roots at d₁/d₀ (the float
    evaluation lands at ~1e-14).  C₁ = C₃ = S/2 and L = S exactly."""
    tgt = stopband_target(3, "Chebyshev II", rs_db=RS)
    d = tgt.den / tgt.den[0]
    _d3, _d2, d1, d0 = (float(x) for x in d)
    S_double = d1 / d0
    sol = lc_pi3_closed(tgt.den, tgt.gain, tgt.wz)[0]
    assert sol["L"] == pytest.approx(S_double, rel=1e-9)
    assert sol["C1"] == pytest.approx(S_double / 2.0, rel=1e-9)
    assert sol["C3"] == pytest.approx(S_double / 2.0, rel=1e-9)
    assert abs(sol["disc"]) < 1e-9            # noise-level, not genuinely ≠ 0
    # the zero frequency is 2/√3 for rs=40 (inverse-Chebyshev closed form)
    assert tgt.wz[0] == pytest.approx(2.0 / math.sqrt(3.0), rel=1e-9)
    # tuning: L·C = gain/d₀ = 0.75 exactly
    assert sol["L"] * sol["C"] == pytest.approx(tgt.gain / d0, rel=1e-9)


# ---------------------------------------------------------------------------
# 6. ladder synthesis: denormalization, engine gate, refusals
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("approx", ["Elliptic", "Chebyshev II"])
@pytest.mark.parametrize("ftype", ["lowpass", "highpass"])
@pytest.mark.parametrize("topology", ["pi", "t"])
def test_stopband_ladder_engine_verified(approx, ftype, topology):
    """Every synthesized ladder reproduces its target through the ABCD engine
    to < 1e-8 (achieved: ~1e-11), with the structural DC value: S21(0) = 1
    (lowpass) / 0 (highpass)."""
    lad = stopband_lc_ladder(3, approx, ftype, R0, FC, RP, RS, topology)
    assert lad.order == 3
    assert lad.r_source == lad.r_load == R0
    assert len(lad.elements) == 3
    tgt = stopband_target(3, approx, RP, RS)
    f = np.logspace(math.log10(FC / 100), math.log10(FC * 100), 3001)
    err, dc = verify_stopband_lc(lad, f, tgt, WC, ftype)
    assert err < 1e-8
    dc_want = 1.0 if ftype == "lowpass" else 0.0
    assert dc == pytest.approx(dc_want, abs=1e-9)


def test_lp_pi_denormalization_and_resonance():
    """LP π at (R₀=50, fc=1 kHz): shunt C = C_norm/(R₀·wc), tank =
    (L·R₀/wc, C/(R₀·wc)); the tank resonates exactly at the transmission
    zero, f₀ = w_z·fc."""
    lad = stopband_lc_ladder(3, "Elliptic", "lowpass", R0, FC, RP, RS, "pi")
    tgt = stopband_target(3, "Elliptic", RP, RS)
    sol = lc_pi3_closed(tgt.den, tgt.gain, tgt.wz)[0]
    kinds = [e.kind for e in lad.elements]
    assert kinds == ["C_shunt", "LpCp_series", "C_shunt"]
    assert lad.elements[0].value == pytest.approx(sol["C1"] / (R0 * WC),
                                                  rel=1e-12)
    tank = lad.elements[1]
    assert tank.value == pytest.approx(sol["L"] * R0 / WC, rel=1e-12)
    assert tank.value2 == pytest.approx(sol["C"] / (R0 * WC), rel=1e-12)
    assert lad.elements[2].value == pytest.approx(sol["C3"] / (R0 * WC),
                                                  rel=1e-12)
    # resonance at the zero:  f₀ = w_z·wc/(2π) = w_z·fc
    assert tank.resonates_at_hz == pytest.approx(tgt.wz[0] * FC, rel=1e-9)


def test_hp_pi_denormalization_and_resonance():
    """HP π (frequency inversion): shunt C → shunt L = R₀/(C·wc), tank →
    (R₀/(C·wc), 1/(L·R₀·wc)); the zero maps to f₀ = fc/w_z."""
    lad = stopband_lc_ladder(3, "Elliptic", "highpass", R0, FC, RP, RS, "pi")
    tgt = stopband_target(3, "Elliptic", RP, RS)
    sol = lc_pi3_closed(tgt.den, tgt.gain, tgt.wz)[0]
    kinds = [e.kind for e in lad.elements]
    assert kinds == ["L_shunt", "LpCp_series", "L_shunt"]
    assert lad.elements[0].value == pytest.approx(R0 / (sol["C1"] * WC),
                                                  rel=1e-12)
    tank = lad.elements[1]
    assert tank.value == pytest.approx(R0 / (sol["C"] * WC), rel=1e-12)
    assert tank.value2 == pytest.approx(1.0 / (sol["L"] * R0 * WC), rel=1e-12)
    assert lad.elements[2].value == pytest.approx(R0 / (sol["C3"] * WC),
                                                  rel=1e-12)
    assert tank.resonates_at_hz == pytest.approx(FC / tgt.wz[0], rel=1e-9)


def test_lp_t_denormalization():
    """LP T: series L → L·R₀/wc; shunt slc → (L·R₀/wc, C/(R₀·wc))."""
    lad = stopband_lc_ladder(3, "Elliptic", "lowpass", R0, FC, RP, RS, "t")
    tgt = stopband_target(3, "Elliptic", RP, RS)
    sol = lc_t3_closed(tgt.den, tgt.gain, tgt.wz)[0]
    kinds = [e.kind for e in lad.elements]
    assert kinds == ["L_series", "LsCs_shunt", "L_series"]
    assert lad.elements[0].value == pytest.approx(sol["L1"] * R0 / WC,
                                                  rel=1e-12)
    slc = lad.elements[1]
    assert slc.value == pytest.approx(sol["L2"] * R0 / WC, rel=1e-12)
    assert slc.value2 == pytest.approx(sol["C2"] / (R0 * WC), rel=1e-12)
    assert lad.elements[2].value == pytest.approx(sol["L3"] * R0 / WC,
                                                  rel=1e-12)


@pytest.mark.parametrize("n, resp, approx, rp, rs, needle", [
    (4, "lowpass", "Elliptic", RP, RS, "0.944061"),       # DC obstruction
    (6, "lowpass", "Elliptic", RP, RS, "DC"),
    (4, "lowpass", "Chebyshev II", RP, RS, "0.01"),       # HF obstruction
    (6, "bandstop", "Chebyshev II", RP, RS, "high-frequency"),
    (3, "bandpass", "Elliptic", RP, RS, "LP→BP"),         # band → lc_band
    (3, "bandstop", "Elliptic", RP, RS, "stopband_band_ladder"),
    (13, "lowpass", "Elliptic", RP, RS, "conditioning"),  # n≥13 float64 limit
    (13, "highpass", "Chebyshev II", RP, RS, "conditioning"),
    (1, "lowpass", "Elliptic", RP, RS, "degenerate"),
])
def test_synthesis_refusals_are_structural(n, resp, approx, rp, rs, needle):
    """Everything the synthesizer refuses carries the honest structural /
    conditioning reason (never a guessed ladder)."""
    with pytest.raises(StopbandLCError) as exc_info:
        stopband_lc_ladder(n, approx, resp, R0, FC, rp, rs)
    assert needle in str(exc_info.value)
    # and the public message function tells the same story
    msg = elliptic_lc_refusal(n, resp, approx=approx, rp_db=rp, rs_db=rs)
    assert needle in msg
    assert msg.startswith("  LC ladder: ")


def test_chebyshev2_n7_rs40_fujisawa_refusal_and_rs50_success():
    """Chebyshev-II n=7 at Rs=40 dB violates Fujisawa all-positive realizability
    and refuses honestly; raising Rs to 50 dB yields an exact verified ladder."""
    with pytest.raises(StopbandLCError, match="Fujisawa"):
        stopband_lc_ladder(7, "Chebyshev II", "highpass", R0, FC, RP, 40.0)
    lad = stopband_lc_ladder(7, "Chebyshev II", "lowpass", R0, FC, RP, 50.0)
    tgt = stopband_target(7, "Chebyshev II", RP, 50.0)
    f = np.logspace(math.log10(FC / 100), math.log10(FC * 100), 3001)
    err, dc = verify_stopband_lc(lad, f, tgt, WC, "lowpass")
    assert err < 1e-10
    assert dc == pytest.approx(1.0, abs=1e-12)


def test_elliptic_n7_58mhz_matches_reference_benchmark():
    """7th-order 58 MHz Elliptic LP (Rp=0.08 dB, Rs=50 dB, 50 ohm, pi):
    exact Darlington zero-shifting matches Commercial Filter CAD's 10 components
    and notch frequencies (80.83 / 70.57 / 129.3 MHz) to 4 significant figures."""
    fc = 58e6
    lad = stopband_lc_ladder(7, "Elliptic", "lowpass", 50.0, fc,
                             rp_db=0.08, rs_db=50.0, topology="pi")
    assert [e.kind for e in lad.elements] == [
        "C_shunt", "LpCp_series", "C_shunt", "LpCp_series",
        "C_shunt", "LpCp_series", "C_shunt"
    ]
    assert lad.elements[0].value * 1e12 == pytest.approx(38.65, rel=1e-3)
    assert lad.elements[1].value * 1e9 == pytest.approx(119.5, rel=1e-3)
    assert lad.elements[1].value2 * 1e12 == pytest.approx(32.44, rel=1e-3)
    assert lad.elements[1].resonates_at_hz * 1e-6 == pytest.approx(80.83, rel=1e-3)
    assert lad.elements[2].value * 1e12 == pytest.approx(68.97, rel=1e-3)
    assert lad.elements[3].value * 1e9 == pytest.approx(114.3, rel=1e-3)
    assert lad.elements[3].value2 * 1e12 == pytest.approx(44.50, rel=1e-3)
    assert lad.elements[3].resonates_at_hz * 1e-6 == pytest.approx(70.57, rel=1e-3)
    assert lad.elements[4].value * 1e12 == pytest.approx(79.44, rel=1e-3)
    assert lad.elements[5].value * 1e9 == pytest.approx(172.0, rel=1e-3)
    assert lad.elements[5].value2 * 1e12 == pytest.approx(8.809, rel=1e-3)
    assert lad.elements[5].resonates_at_hz * 1e-6 == pytest.approx(129.3, rel=1e-3)
    assert lad.elements[6].value * 1e12 == pytest.approx(54.90, rel=1e-3)
    # Also verify finite Q_L=130 + Q_C=300 stays strictly passive
    from filterbench.lc import with_component_q
    lossy = with_component_q(lad, q_coil=130.0, q_cap=300.0, freq_dependent=True)
    f = np.geomspace(5e6, 250e6, 1000)
    s11, s21 = ladder_s_params(lossy, f)
    assert np.all(np.abs(s11) ** 2 + np.abs(s21) ** 2 <= 1.0 + 1e-12)


def test_even_elliptic_refusal_quotes_the_dc_number():
    msg = elliptic_lc_refusal(4, "lowpass", approx="Elliptic",
                              rp_db=RP, rs_db=RS)
    assert "10^(-0.5/20)" in msg
    assert "0.944061" in msg
    assert "{0, 1}" in msg


def test_even_chebyshev2_refusal_quotes_the_hf_gain():
    msg = elliptic_lc_refusal(4, "lowpass", approx="Chebyshev II",
                              rp_db=RP, rs_db=RS)
    assert "10^(-40/20)" in msg
    assert "0.01" in msg


def test_refusal_degenerate_order_one():
    msg = elliptic_lc_refusal(1, "lowpass", approx="Elliptic")
    assert "degenerate" in msg.lower()
    assert "Butterworth order-1" in msg


def test_order5_message_says_shipped():
    """Orders 5..11 ship via exact Darlington / Fujisawa zero-shifting."""
    msg = elliptic_lc_refusal(5, "lowpass", approx="Elliptic")
    assert "shipped" in msg
    assert "Darlington" in msg
    assert "not realizable" not in msg


def test_order7_message_says_shipped_and_order13_reports_ceiling():
    """Order 7 is shipped; order 13 reports the float64 conditioning ceiling."""
    msg7 = elliptic_lc_refusal(7, "lowpass", approx="Elliptic")
    assert "shipped" in msg7
    assert "Darlington" in msg7
    msg13 = elliptic_lc_refusal(13, "lowpass", approx="Elliptic")
    assert "conditioning" in msg13
    assert "3..11" in msg13


# ---------------------------------------------------------------------------
# 6b. order-5: the deterministic numeric solver (π family + T dual)
# ---------------------------------------------------------------------------

N5_SPECS = [
    ("Elliptic", 0.5, 40.0),
    ("Elliptic", 0.1, 60.0),
    ("Chebyshev II", 0.5, 40.0),
]


@pytest.mark.parametrize("approx, rp, rs", N5_SPECS)
def test_n5_solver_returns_one_engine_gated_solution(approx, rp, rs):
    """The solver ships at most one candidate, and only after the engine
    gate: identity residual < 1e-7, |S21|² relative error < 1e-6."""
    tgt = stopband_target(5, approx, rp, rs)
    sols = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)
    assert len(sols) == 1
    sol = sols[0]
    assert sol["engine"] < 1e-6
    assert sol["identity"] < 1e-6
    assert sol["topology"] == "pi"
    for key in ("p0", "p1", "p2", "L0", "C0", "L1", "C1"):
        assert sol[key] > 0.0               # passive: every element > 0


# Pinned π element values (normalized R₀ = wc = 1) from exact Darlington /
# Fujisawa zero-shifting extraction (exact S11 & S21 to ~1e-12; fixes the
# earlier least_squares Chebyshev-II flat-valley drift).
N5_PI_REF = {
    ("Elliptic", 0.5, 40.0): dict(p0=1.140707748812, L0=0.704911476583,
                                  C0=0.823374602079, p1=1.885913384323,
                                  L1=1.020365580198, C1=0.277299287579,
                                  p2=1.485533012563),
    ("Elliptic", 0.1, 60.0): dict(p0=0.985221307924, L0=1.153878757237,
                                  C0=0.189903743402, p1=1.802205264345,
                                  L1=1.296988741802, C1=0.069521892321,
                                  p2=1.090454890590),
    ("Chebyshev II", 0.5, 40.0): dict(p0=0.512367882151, L0=1.855072295529,
                                      C0=0.487586655985, p1=2.810979163169,
                                      L1=2.252810565310,
                                      C1=0.153360210633, p2=0.784535815519),
}


@pytest.mark.parametrize("approx, rp, rs", N5_SPECS)
def test_n5_pi_values_match_verified_reference(approx, rp, rs):
    """The shipped solver reproduces its pinned, engine-verified element
    values (regression pin — a changed basin or budget must show up here)."""
    tgt = stopband_target(5, approx, rp, rs)
    sol = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)[0]
    ref = N5_PI_REF[(approx, rp, rs)]
    for key, want in ref.items():
        assert sol[key] == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("approx, rp, rs", N5_SPECS)
def test_n5_solver_is_deterministic(approx, rp, rs):
    """Fixed seed → the same input always yields the same ladder."""
    tgt = stopband_target(5, approx, rp, rs)
    a = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)[0]
    b = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)[0]
    assert a == b


@pytest.mark.parametrize("approx, rp, rs", N5_SPECS)
def test_n5_tuning_invariant(approx, rp, rs):
    """Each resonator is tuned exactly to a transmission zero,
    ``L_j·C_j = 1/w_i²`` — the structural forcing of the module theorem,
    automatic in the solver (the tuned C is computed from the tuning)."""
    tgt = stopband_target(5, approx, rp, rs)
    sol = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)[0]
    assert len(sol["tuning"]) == 2
    for j, wz in enumerate(sol["tuning"]):
        assert sol[f"L{j}"] * sol[f"C{j}"] * wz ** 2 == pytest.approx(
            1.0, rel=1e-9)
    assert sorted(sol["tuning"]) == pytest.approx(sorted(tgt.wz), rel=1e-12)


@pytest.mark.parametrize("approx, rp, rs", N5_SPECS)
def test_n5_t_is_the_impedance_dual_of_pi(approx, rp, rs):
    """T = dual of π in normalized units: shunt C ↔ series L at equal
    value; tank (L, C) ↔ series-LC (C, L).  Exact through the dual path;
    ~1e-6 through an independent solve — the rel=1e-4 band covers both."""
    tgt = stopband_target(5, approx, rp, rs)
    pi = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz,
                          topology="pi")[0]
    t = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz,
                         topology="t")[0]
    for j in range(3):
        assert t[f"p{j}"] == pytest.approx(pi[f"p{j}"], rel=1e-4)
    for j in range(2):
        assert t[f"L{j}"] == pytest.approx(pi[f"C{j}"], rel=1e-4)
        assert t[f"C{j}"] == pytest.approx(pi[f"L{j}"], rel=1e-4)


@pytest.mark.parametrize("approx", ["Elliptic", "Chebyshev II"])
@pytest.mark.parametrize("ftype", ["lowpass", "highpass"])
@pytest.mark.parametrize("topology", ["pi", "t"])
def test_n5_stopband_ladder_engine_verified(approx, ftype, topology):
    """Every shipped order-5 ladder (both families, both responses, both
    topologies) reproduces its target through the ABCD engine, with the
    structural DC value: S21(0) = 1 (lowpass) / 0 (highpass)."""
    lad = stopband_lc_ladder(5, approx, ftype, R0, FC, RP, RS, topology)
    assert lad.order == 5
    assert len(lad.elements) == 5            # k+1 pure arms + k resonators
    assert lad.r_source == lad.r_load == R0
    tgt = stopband_target(5, approx, RP, RS)
    f = np.logspace(math.log10(FC / 100), math.log10(FC * 100), 3001)
    err, dc = verify_stopband_lc(lad, f, tgt, WC, ftype)
    assert err < 1e-6
    dc_want = 1.0 if ftype == "lowpass" else 0.0
    assert dc == pytest.approx(dc_want, abs=1e-9)


def test_n5_lp_pi_denormalization_and_resonance():
    """LP π order 5 at (R₀=50, fc=1 kHz): shunt C = p/(R₀·wc); tank =
    (L·R₀/wc, C/(R₀·wc)); the tanks resonate at w_z·fc (the transmission
    zeros map to the ladder's resonator frequencies)."""
    tgt = stopband_target(5, "Elliptic", RP, RS)
    sol = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)[0]
    lad = stopband_lc_ladder(5, "Elliptic", "lowpass", R0, FC, RP, RS)
    assert [el.kind for el in lad.elements] == [
        "C_shunt", "LpCp_series", "C_shunt", "LpCp_series", "C_shunt"]
    assert lad.elements[0].value == pytest.approx(sol["p0"] / (R0 * WC),
                                                  rel=1e-12)
    assert lad.elements[2].value == pytest.approx(sol["p1"] / (R0 * WC),
                                                  rel=1e-12)
    assert lad.elements[4].value == pytest.approx(sol["p2"] / (R0 * WC),
                                                  rel=1e-12)
    for j, el in ((0, lad.elements[1]), (1, lad.elements[3])):
        assert el.value == pytest.approx(sol[f"L{j}"] * R0 / WC, rel=1e-12)
        assert el.value2 == pytest.approx(sol[f"C{j}"] / (R0 * WC), rel=1e-12)
        assert el.resonates_at_hz == pytest.approx(sol["tuning"][j] * FC,
                                                   rel=1e-9)


def test_n5_hp_pi_denormalization_and_resonance():
    """HP π order 5: frequency inversion s → wc/s — shunt C → shunt L =
    R₀/(p·wc); series tank → (R₀/(C·wc), 1/(L·R₀·wc)); the tanks resonate
    at fc/w_z (the zeros invert with the response)."""
    tgt = stopband_target(5, "Elliptic", RP, RS)
    sol = lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz)[0]
    lad = stopband_lc_ladder(5, "Elliptic", "highpass", R0, FC, RP, RS)
    assert [el.kind for el in lad.elements] == [
        "L_shunt", "LpCp_series", "L_shunt", "LpCp_series", "L_shunt"]
    assert lad.elements[0].value == pytest.approx(R0 / (sol["p0"] * WC),
                                                  rel=1e-12)
    assert lad.elements[2].value == pytest.approx(R0 / (sol["p1"] * WC),
                                                  rel=1e-12)
    assert lad.elements[4].value == pytest.approx(R0 / (sol["p2"] * WC),
                                                  rel=1e-12)
    for j, el in ((0, lad.elements[1]), (1, lad.elements[3])):
        assert el.value == pytest.approx(R0 / (sol[f"C{j}"] * WC), rel=1e-12)
        assert el.value2 == pytest.approx(1.0 / (sol[f"L{j}"] * R0 * WC),
                                          rel=1e-12)
        assert el.resonates_at_hz == pytest.approx(FC / sol["tuning"][j],
                                                   rel=1e-9)


def test_n5_solver_input_validation():
    """The solver refuses malformed requests loudly (never guesses)."""
    tgt = stopband_target(5, "Elliptic", RP, RS)
    with pytest.raises(ValueError):
        lc_odd_n_numeric(4, tgt.den, tgt.n_r, tgt.gain, tgt.wz)   # even n
    with pytest.raises(ValueError):
        lc_odd_n_numeric(3, tgt.den, tgt.n_r, tgt.gain, tgt.wz)   # closed form
    with pytest.raises(ValueError):
        lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz,
                         topology="L")
    with pytest.raises(ValueError):
        lc_odd_n_numeric(5, tgt.den, tgt.n_r, tgt.gain, tgt.wz[:1])
    with pytest.raises(ValueError):
        lc_odd_n_numeric(5, tgt.den[:-1], tgt.n_r, tgt.gain, tgt.wz)


def test_closed_forms_still_require_a_cubic():
    """The n=3 closed forms are not silently fed higher orders."""
    with pytest.raises(ValueError):
        lc_pi3_closed(np.ones(6), 0.05, np.array([1.3, 1.9]))
    with pytest.raises(ValueError):
        lc_t3_closed(np.ones(6), 0.05, np.array([1.3, 1.9]))


# ---------------------------------------------------------------------------
# 7. the family census (corrected)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5, 7, 9])
def test_chain_family_is_square_for_odd_n(n):
    """Corrected census: k = (n−1)/2 tuned resonators alternating with k+1
    pure arms (n arms, 3k+1 components); after the k tuning substitutions
    there are n free element values against n coefficient equations —
    SQUARE, which is why the closed forms exist."""
    got = elliptic_lc_chain_family(n, "elliptic")
    k = (n - 1) // 2
    assert got == (k, k + 1, n, n)
    assert got[2] == got[3]                 # square, not over-determined


@pytest.mark.parametrize("n, approx", [(2, "Elliptic"), (4, "Elliptic"),
                                       (2, "Chebyshev II"), (4, "Chebyshev II")])
def test_chain_family_raises_for_even_n(n, approx):
    """Even n has no family at all — the structural DC (elliptic) / HF
    (Chebyshev-II) obstruction."""
    with pytest.raises(ValueError) as exc_info:
        elliptic_lc_chain_family(n, approx)
    text = str(exc_info.value)
    if "cheb" in approx.lower():
        assert "high-frequency" in text
    else:
        assert "DC" in text


def test_chain_family_rejects_order_one():
    with pytest.raises(ValueError):
        elliptic_lc_chain_family(1, "elliptic")


# ---------------------------------------------------------------------------
# 8. CLI wiring (end-to-end)
# ---------------------------------------------------------------------------

def test_cli_elliptic_lowpass_lc_synthesizes(capsys):
    """The headline: odd-n elliptic --lc now produces the verified ladder
    instead of the old (wrong) refusal."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--rp", "0.5", "--rs",
               "40", "--lc", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Elliptic lowpass LC ladder, N=3" in out
    assert "verified" in out
    assert "not realizable" not in out
    assert "Classic LC Tank" in out          # the zero/resonance note


def test_cli_chebyshev2_highpass_lc_synthesizes(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev2", "--type", "highpass",
               "--order", "3", "--cutoff", "1000", "--rs", "40", "--lc",
               "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Chebyshev II highpass LC ladder, N=3" in out
    assert "verified" in out
    assert "not realizable" not in out


def test_cli_even_order_lc_refusal(capsys):
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "4", "--cutoff", "1000", "--rp", "0.5", "--rs",
               "40", "--lc", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "0.944061" in out                 # the structural DC number
    assert "not realizable" not in out       # old wording is gone


def test_cli_bandstop_lc_synthesizes(capsys):
    """The band forms left the roadmap: --lc on an odd-n chebyshev2
    bandstop synthesizes the LP→BS transform of the π ladder."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "chebyshev2", "--type", "bandstop",
               "--order", "3", "--cutoff", "500", "--cutoff2", "2000",
               "--rs", "40", "--lc", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Chebyshev II bandstop LC ladder, prototype N=3" in out
    assert "realized order 6" in out
    assert "verified" in out
    assert "-40 dB" in out                  # edge anchor
    assert "Foster resonator pairs ring at the band images" in out
    assert "roadmap" not in out


def test_cli_bandpass_lc_order5_synthesizes(capsys):
    """Order-5 elliptic bandpass end-to-end: the numeric-solver prototype
    mapped to the band, verified against the band spec."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "bandpass",
               "--order", "5", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--rs", "40", "--lc", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Elliptic bandpass LC ladder, prototype N=5" in out
    assert "realized order 10" in out
    assert "verified" in out
    assert "-0.5 dB" in out                 # edge anchor
    assert "roadmap" not in out


def test_cli_even_band_lc_refusal(capsys):
    """Even prototype order stays structurally impossible at any response —
    the band request refuses with the DC/HF obstruction text."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "bandpass",
               "--order", "4", "--cutoff", "900", "--cutoff2", "1100",
               "--rp", "0.5", "--rs", "40", "--lc", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "0.944061" in out                # the structural DC number
    assert "LC ladder:" in out


def test_cli_order5_lc_synthesizes(capsys):
    """The order-5 generalization left the roadmap: --lc on an elliptic
    order-5 lowpass now synthesizes the 5-arm tuned-resonator ladder."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "5", "--cutoff", "1000", "--rp", "0.5", "--rs",
               "40", "--lc", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "Elliptic lowpass LC ladder, N=5" in out
    assert "verified" in out
    assert "Classic LC Tank" in out          # the zero/resonance note
    assert "roadmap" not in out


def test_cli_elliptic_digital_design_still_works(capsys):
    """The LC work changes nothing about the digital (ZPK/IIR) elliptic
    path — it still produces a design."""
    from filterbench.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "5", "--cutoff", "1000", "--rp", "0.5", "--rs",
               "40", "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "elliptic" in out.lower()
