"""Verification suite for the elliptic / Chebyshev-II LC realizability theorem.

The module ``filterlab.lc_elliptic`` records a *negative* result: stopband-zero
lowpass/highpass filters (elliptic, Chebyshev-II) are **not realizable** as a
chain of single L/C arms, because a pure chain's transfer S21 = 2/Xi can only
vanish at w = 0 or w = inf, never at a finite stopband frequency.  This suite
pins the theorem from four independent, numeric directions:

1. **The prototypes really do carry finite transmission zeros** — the distinct
   real frequencies ``w_i`` where ``|H(j w_i)| = 0`` to machine precision, for
   both parities (odd n: n-1 finite zeros; even n: n finite zeros).
2. **Odd-n elliptic decays as w^-1** (|H|·w -> the DC/HF gain constant), the
   signature of n-1 finite zeros against n poles.  A pure chain of order n
   must decay as w^-n instead, so the two families cannot be one network.
3. **Even-n elliptic is improper** — |H(inf)| -> 10^(-Rs/20) != 0 (a
   stopband-set feedthrough), while every LC chain forces S21(inf) = 0.
4. **A real Butterworth LC chain has no finite transmission zero** — its |S21|
   stays bounded away from zero over six decades and decays as w^-2n/2 = w^-n,
   the exact opposite of the elliptic prototype.

Together these make the refusal in ``elliptic_lc_refusal`` (and the CLI wiring
that prints it) a theorem-backed honest stub, not a gap waiting to be filled
with guessed formulas.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterlab.core.prototype import _butterworth_lp, _elliptic_lp
from filterlab.lc import lc_lowpass, ladder_s_params
from filterlab.lc_elliptic import elliptic_lc_refusal, elliptic_transmission_zeros

RP = 0.5      # passband ripple (dB)
RS = 40.0     # stopband attenuation (dB)
R0 = 50.0     # LC termination (ohm)
FC = 1000.0   # LC cutoff (Hz)


def _mag_at(z, p, k, w: float) -> float:
    """|H(j w)| for the ZPK model H(s) = k·prod(s-z)/prod(s-p).

    Mirrors the log-domain evaluation in :func:`filterlab.core.response.analyze`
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
# |H| = 0 points a pure LC chain cannot reproduce.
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
    defining property that a pure chain (S21 = 2/Xi) can never match."""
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
    degenerate case collapses to one reactive element (no obstruction)."""
    assert len(elliptic_transmission_zeros(1, RP, RS)) == 0
    with pytest.raises(ValueError):
        elliptic_transmission_zeros(0, RP, RS)


# ---------------------------------------------------------------------------
# 2. odd-n elliptic decays as w^-1 (|H|·w -> the gain constant)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [3, 5, 7])
def test_odd_order_hf_decay_is_w_minus_one(n):
    """|H(j w)|·w -> gain k as w -> inf: the hallmark of n-1 finite zeros
    against n poles.  A pure chain of order n decays as w^-n instead, so an
    odd-n elliptic and any n-element LC chain are different networks."""
    z, p, k = _elliptic_lp(n, RP, RS)
    for w in (1e4, 1e5, 1e6):
        assert _mag_at(z, p, k, float(w)) * w == pytest.approx(k, rel=1e-4)


# ---------------------------------------------------------------------------
# 3. even-n elliptic is improper (feedthrough = stopband floor)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [4, 6])
def test_even_order_is_improper(n):
    """|H(inf)| -> 10^(-Rs/20) != 0 for even n: the high-frequency gain is
    pinned by the stopband spec, independent of n.  Every LC chain forces
    S21(inf) = 0 (the input series inductor opens), so even-n elliptic is
    excluded twice over."""
    z, p, k = _elliptic_lp(n, RP, RS)
    target = 10.0 ** (-RS / 20.0)
    for w in (1e5, 1e6):
        assert _mag_at(z, p, k, float(w)) == pytest.approx(target, rel=1e-6)


# ---------------------------------------------------------------------------
# 4. a real Butterworth LC chain has no finite transmission zero
# ---------------------------------------------------------------------------

def test_butterworth_chain_has_no_finite_transmission_zero():
    """The constructive counterexample: a real 3rd-order Butterworth LC ladder
    (L-C-L chain) keeps |S21| strictly positive over six decades and decays as
    w^-3 (= w^-n), never vanishing at any finite frequency — exactly the
    behavior the theorem says an elliptic prototype cannot be matched by."""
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
    (|S21| ~ w^-3) — a 40 dB/decade gap that no choice of L/C values closes."""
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
# 5. the refusal message is theorem-backed and honest
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("resp", ["lowpass", "highpass", "bandpass", "bandstop"])
def test_refusal_message_names_the_obstruction(resp):
    msg = elliptic_lc_refusal(5, resp, approx="Elliptic")
    assert "not realizable as a" in msg
    assert "resonant" in msg.lower()
    assert "transmission zero" in msg.lower()
    assert "order-5" in msg


def test_refusal_mentions_tank_topology_and_band_wall():
    msg = elliptic_lc_refusal(4, "bandstop", approx="Elliptic")
    assert "Classic LC Tank" in msg or "Bridged T" in msg
    assert "second wall" in msg          # band filters need direct synthesis


def test_refusal_degenerate_order_one():
    msg = elliptic_lc_refusal(1, "lowpass", approx="Elliptic")
    assert "degenerate" in msg.lower()
    assert "Butterworth order-1" in msg


def test_chebyshev_ii_shares_the_obstruction():
    """Chebyshev-II carries finite transmission zeros too, so the same
    refusal (with the family name) applies."""
    msg = elliptic_lc_refusal(5, "lowpass", approx="Chebyshev II")
    assert "Chebyshev II" in msg
    # and its zeros are real (the obstruction is shared)
    from filterlab.core.prototype import _chebyshev2_lp
    z, _p, _k = _chebyshev2_lp(5, RS)
    wz = np.unique(np.round(np.sort(np.abs(np.asarray(z).imag)), 9))
    assert len(wz) == 2                   # (5-1)/2 distinct stopband zeros
    assert np.all(wz > 1.0)


# ---------------------------------------------------------------------------
# 6. CLI wiring prints the refusal (end-to-end)
# ---------------------------------------------------------------------------

def test_cli_elliptic_lowpass_lc_refusal(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "3", "--cutoff", "1000", "--lc"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "not realizable as a" in out
    assert "resonant" in out.lower()


def test_cli_chebyshev2_bandstop_lc_refusal(capsys):
    from filterlab.cli import main
    rc = main(["design", "--approx", "chebyshev2", "--type", "bandstop",
               "--order", "3", "--cutoff", "500", "--cutoff2", "2000",
               "--rs", "40", "--lc"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "not realizable as a" in out
    assert "second wall" in out          # band-filter wording


def test_cli_elliptic_digital_design_still_works(capsys):
    """The refusal is LC-only: the digital (ZPK/IIR) elliptic path is
    unaffected and still produces a design."""
    from filterlab.cli import main
    rc = main(["design", "--approx", "elliptic", "--type", "lowpass",
               "--order", "5", "--cutoff", "1000", "--rp", "0.5", "--rs", "40",
               "--no-plot-file"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "elliptic" in out.lower()