"""Verification suite for the passive LC ladder synthesis.

The ladder is verified by *re-analyzing the network*: the ABCD cascade of the
built elements must reproduce the defining Butterworth transducer gain
G_T = 1/(1+(w/wc)^(2N)) — so a wrong g-formula or denormalization fails loudly.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.lc import (
    LCElement,
    LCLadder,
    butterworth_g,
    butterworth_target_db,
    ladder_gt_db,
    ladder_transfer,
    lc_highpass,
    lc_lowpass,
    verify_butterworth,
)


# ---------------------------------------------------------------------------
# g-values vs the classic published tables
# ---------------------------------------------------------------------------

def test_g_values_match_classic_tables():
    assert butterworth_g(3) == pytest.approx([1.0, 2.0, 1.0], abs=1e-12)
    assert butterworth_g(4) == pytest.approx(
        [0.76537, 1.84776, 1.84776, 0.76537], abs=1e-5)
    assert butterworth_g(5) == pytest.approx(
        [0.61803, 1.61803, 2.00000, 1.61803, 0.61803], abs=1e-5)


def test_g_values_symmetric_and_positive():
    for n in range(1, 9):
        g = butterworth_g(n)
        assert len(g) == n
        assert np.all(g > 0)
        assert np.allclose(g, g[::-1], atol=1e-12), "Butterworth g must be symmetric"


# ---------------------------------------------------------------------------
# Ladder structure
# ---------------------------------------------------------------------------

def test_lowpass_structure_alternates():
    lad = lc_lowpass(6, 50.0, 1e3)
    kinds = [el.kind for el in lad.elements]
    assert kinds == ["L_series", "C_shunt"] * 3
    assert lad.r_source == lad.r_load == 50.0


def test_highpass_structure_is_dual():
    lad = lc_highpass(6, 50.0, 1e3)
    kinds = [el.kind for el in lad.elements]
    assert kinds == ["C_series", "L_shunt"] * 3


def test_denormalization_scaling():
    """L = g·R0/wc, C = g/(R0·wc); HP duals 1/(g·R0·wc), R0/(g·wc)."""
    n, r0, fc = 5, 75.0, 2e3
    wc = 2 * np.pi * fc
    g = butterworth_g(n)
    lp = lc_lowpass(n, r0, fc)
    for k, el in enumerate(lp.elements):
        if el.kind == "L_series":
            assert el.value == pytest.approx(g[k] * r0 / wc, rel=1e-12)
        else:
            assert el.value == pytest.approx(g[k] / (r0 * wc), rel=1e-12)
    hp = lc_highpass(n, r0, fc)
    for k, el in enumerate(hp.elements):
        if el.kind == "C_series":
            assert el.value == pytest.approx(1.0 / (g[k] * r0 * wc), rel=1e-12)
        else:
            assert el.value == pytest.approx(r0 / (g[k] * wc), rel=1e-12)


def test_first_order_hand_value():
    """N=1 LP: single series L = 2·R0/wc (g1 = 2·sin(pi/2) = 2)."""
    lad = lc_lowpass(1, 50.0, 1e3)
    assert len(lad.elements) == 1
    assert lad.elements[0].value == pytest.approx(2 * 50.0 / (2 * np.pi * 1e3),
                                                  rel=1e-12)


# ---------------------------------------------------------------------------
# The defining property: transducer gain == Butterworth target
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_lowpass_gt_matches_butterworth(n):
    lad = lc_lowpass(n, 50.0, 1e3)
    f = np.logspace(1, 7, 3000)
    err = verify_butterworth(lad, f)
    assert err < 1e-9


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6, 7, 8])
def test_highpass_gt_matches_butterworth(n):
    lad = lc_highpass(n, 50.0, 1e3)
    f = np.logspace(1, 7, 3000)
    err = verify_butterworth(lad, f)
    assert err < 1e-9


@pytest.mark.parametrize("r0,fc", [(50.0, 1e3), (75.0, 10e3), (300.0, 50e3),
                                   (600.0, 100.0)])
def test_verification_across_impedance_and_frequency_scaling(r0, fc):
    """The same g-set denormalized to different R0/fc must still verify —
    proves the denormalization, not a lucky fit, is doing the work."""
    f = np.logspace(np.log10(fc / 100), np.log10(fc * 100), 2000)
    verify_butterworth(lc_lowpass(7, r0, fc), f)
    verify_butterworth(lc_highpass(6, r0, fc), f)


def test_minus3db_at_cutoff():
    lad = lc_lowpass(5, 50.0, 1e3)
    gt = ladder_gt_db(lad, np.array([1e3]))[0]
    assert gt == pytest.approx(-3.0103, abs=1e-3)


# ---------------------------------------------------------------------------
# The verification itself has teeth
# ---------------------------------------------------------------------------

def test_verify_catches_tampered_ladder():
    """Perturbing one element by 1% must make verification fail loudly."""
    lad = lc_lowpass(5, 50.0, 1e3)
    bad = LCElement(lad.elements[0].kind, lad.elements[0].value * 1.01)
    tampered = LCLadder([bad] + lad.elements[1:], lad.r_source, lad.r_load,
                        lad.cutoff_hz, lad.order, lad.response)
    f = np.logspace(1, 6, 500)
    with pytest.raises(AssertionError):
        verify_butterworth(tampered, f)


def test_target_function_symmetry():
    """LP target at f equals HP target at fc^2/f (duality sanity)."""
    lad_lp = lc_lowpass(4, 50.0, 1e3)
    lad_hp = lc_highpass(4, 50.0, 1e3)
    f = np.array([100.0, 1000.0, 10e3])
    assert np.allclose(butterworth_target_db(lad_lp, f),
                       butterworth_target_db(lad_hp, 1e6 / f), atol=1e-12)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError):
        butterworth_g(0)
    with pytest.raises(ValueError):
        lc_lowpass(4, -1.0, 1e3)
    with pytest.raises(ValueError):
        lc_highpass(4, 50.0, 0.0)

# ---------------------------------------------------------------------------
# S-parameters, image impedances, finite-Q analysis
# ---------------------------------------------------------------------------

from filterbench.lc import (  # noqa: E402
    ladder_abcd,
    ladder_image_impedances,
    ladder_s_params,
    with_coil_q,
)


@pytest.mark.parametrize("n", [1, 2, 3, 5, 7])
def test_s11_boundary_values_and_unitarity(n):
    """Lossless ladder: |S11|² + |S21|² = 1 exactly; S11(0)=0, S11(∞)=1 (LP)."""
    lad = lc_lowpass(n, 50.0, 1e3)
    f = np.geomspace(1.0, 1e6, 500)
    s11, s21 = ladder_s_params(lad, f)
    unit = np.abs(s11) ** 2 + np.abs(s21) ** 2
    assert np.max(np.abs(unit - 1.0)) < 1e-9
    # G_T = |S21|² (the two analysis paths must agree)
    gt = ladder_gt_db(lad, f)
    assert np.max(np.abs(gt - 10.0 * np.log10(np.abs(s21) ** 2))) < 1e-9
    # LP boundaries: matched at DC, fully reflective at infinity
    s11_dc, _ = ladder_s_params(lad, np.array([1e-6]))
    s11_hi, _ = ladder_s_params(lad, np.array([1e9]))
    assert abs(s11_dc[0]) < 1e-6
    assert abs(abs(s11_hi[0]) - 1.0) < 1e-6
    # HP is the mirror image
    lad_hp = lc_highpass(n, 50.0, 1e3)
    s11_lo, _ = ladder_s_params(lad_hp, np.array([1e-6]))
    s11_hi2, _ = ladder_s_params(lad_hp, np.array([1e9]))
    assert abs(abs(s11_lo[0]) - 1.0) < 1e-6
    assert abs(s11_hi2[0]) < 1e-6


@pytest.mark.parametrize("n", [2, 3, 4, 5])
def test_image_impedance_identities(n):
    """Z01·Z02 = B/C; fixed-point property; symmetric ladder → Z01 = Z02."""
    lad = lc_lowpass(n, 50.0, 1e3)
    f = np.array([50.0, 500.0, 1000.0, 5000.0])
    z01, z02 = ladder_image_impedances(lad, f)
    total = ladder_abcd(lad, 2j * np.pi * f)
    b_over_c = total[..., 0, 1] / total[..., 1, 0]
    assert np.allclose(z01 * z02, b_over_c, rtol=1e-10)
    # fixed point: port-1 input impedance with port 2 terminated in Z02 is Z01
    a, b = total[..., 0, 0], total[..., 0, 1]
    c, d = total[..., 1, 0], total[..., 1, 1]
    z_in = (a * z02 + b) / (c * z02 + d)
    assert np.allclose(z_in, z01, rtol=1e-10)
    if n % 2:  # odd-order g-ladders are electrically symmetric
        assert np.allclose(z01, z02, rtol=1e-10)


def test_image_impedance_degenerate_raises():
    lone = LCLadder([LCElement("L_series", 1e-3)], 50.0, 50.0, 1e3, 1,
                    "lowpass")
    with pytest.raises(ValueError, match="degenerate"):
        ladder_image_impedances(lone, np.array([1e3]))


def test_finite_q_recovers_lossless_limit():
    """Q → ∞ (R_s → 0) must reproduce the lossless Butterworth G_T."""
    lad = lc_lowpass(5, 50.0, 1e3)
    f = np.geomspace(10.0, 1e5, 800)
    ideal = ladder_gt_db(lad, f)
    lossless = with_coil_q(lad, q=1e12)
    got = ladder_gt_db(lossless, f)
    assert np.max(np.abs(got - ideal)) < 1e-6


def test_finite_q_adds_insertion_loss_monotonically():
    """Lower Q → more loss at cutoff, approaching -3.01 dB from below."""
    lad = lc_lowpass(5, 50.0, 1e3)
    f = np.array([1e3])
    gt = {q: ladder_gt_db(with_coil_q(lad, q), f)[0]
          for q in (20.0, 50.0, 200.0, 2000.0)}
    assert gt[20.0] < gt[50.0] < gt[200.0] < gt[2000.0] < -3.0103
    # a crude-coil ladder must lose a clearly audible amount at cutoff
    assert gt[20.0] < -3.5


def test_finite_q_passivity_and_loss_bound():
    """With loss: G_T + |S11|² ≤ 1 (dissipation ≥ 0) and G_T ≤ ideal G_T."""
    lad = lc_lowpass(5, 50.0, 1e3)
    lossy = with_coil_q(lad, q=50.0)
    f = np.geomspace(10.0, 1e5, 600)
    s11, s21 = ladder_s_params(lossy, f)
    power = np.abs(s11) ** 2 + np.abs(s21) ** 2
    assert np.max(power) < 1.0 + 1e-9          # never creates energy
    ideal = 10.0 ** (ladder_gt_db(lad, f) / 10.0)
    got = np.abs(s21) ** 2
    assert np.all(got <= ideal * (1.0 + 1e-9))  # loss only reduces delivery


def test_coil_q_series_resistance_value():
    """R_s = ω_cut·L/Q exactly, inductors only."""
    lad = lc_lowpass(3, 50.0, 1e3)
    q = 80.0
    lossy = with_coil_q(lad, q)
    w = 2 * np.pi * 1e3
    for nominal, actual in zip(lad.elements, lossy.elements):
        if nominal.kind.startswith("L"):
            assert actual.r_series == pytest.approx(w * nominal.value / q)
        else:
            assert actual.r_series == 0.0


def test_r_series_rejected_on_capacitors_and_negative():
    with pytest.raises(ValueError):
        LCElement("C_shunt", 1e-9, r_series=1.0)
    with pytest.raises(ValueError):
        LCElement("L_series", 1e-3, r_series=-1.0)
