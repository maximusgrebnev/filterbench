"""Exactness tests for :mod:`filterbench.lc_transforms` (roadmap #16).

Every transform is an exact circuit identity.  The anchors are independent
of the implementation:

* Norton branch values vs the published G3OTK numeric example (series C
  8.93 pF, n = sqrt(2.2)):  π branches 2.91 / 6.02 / −1.96 pF, absorbed
  238.3 / 109.1 pF, right-hand side scaled to 2.2 µH and 5588 Ω.
* The ABCD theorem ``M' = [[A/n, nB], [C/n, nD]]`` checked directly on
  :func:`filterbench.lc.ladder_abcd` output at a complex frequency.
* S11 / S21 / G_T pointwise invariance and the exact load-voltage scaling
  (×n on the load side, ×1/n on the source side) through
  :func:`filterbench.lc.ladder_s_params`.
* Star-delta formulas vs first-principles three-terminal admittance
  matrices (Kron-reduced star node) at random complex ``s``, both families,
  both directions, plus value round-trips.
* Splitting: machine-precision S-identity for every pure kind.
* Scaling: S-invariance (impedance, plus end-to-end ``verify_butterworth``)
  and ``S_new(k·f) = S_old(f)`` (frequency).
* Honest refusals: unabsorbable negative branches, lossy arms, mixed-family
  and composite windows, composite splitting, n = 1, bad indices/types.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.lc import (LCElement, LCLadder, ladder_abcd, ladder_gt_db,
                          ladder_s_params, ladder_transfer, lc_highpass,
                          lc_lowpass, verify_butterworth)
from filterbench.lc_transforms import (NortonTransform, norton_transform,
                                     pi_to_t, scale_frequency,
                                     scale_impedance, split_element, t_to_pi)

RS = RL = 2540.0
N_G3OTK = float(np.sqrt(2.2))

# Tolerances: every identity below is exact in real arithmetic; the sweeps
# are float64 evaluations of rational functions, so 1e-12..1e-13 absolute on
# O(1) S-parameter values is floating-point noise, not slack for wrong math.
S_TOL = 1e-12
DB_TOL = 1e-11


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def g3otk_ladder() -> LCLadder:
    """Capacitive-pi coupled section: C-shunt / C-series / C-shunt / L-series.

    The published G3OTK Norton example works exactly on this topology:
    series C 8.93 pF transformed with n = sqrt(2.2) must reproduce their
    Fig. 7 values (C2 238.3 p, C5' 6.02 p, C3 109.1 p, L3 2.2 µ, R_L 5588 Ω).
    """
    return LCLadder(
        [LCElement("C_shunt", 235.4e-12),
         LCElement("C_series", 8.93e-12),
         LCElement("C_shunt", 244.4e-12),
         LCElement("L_series", 1e-6)],
        RS, RL, 1e7, 3, "bandpass", (8e6, 1.25e7))


def all_c_ladder() -> LCLadder:
    """All-capacitor ladder — same-family shunt neighbours everywhere."""
    return LCLadder(
        [LCElement("C_shunt", 100e-12), LCElement("C_series", 20e-12),
         LCElement("C_shunt", 150e-12), LCElement("C_series", 30e-12),
         LCElement("C_shunt", 120e-12)],
        50.0, 50.0, 1e7, 5, "lowpass")


def l_family_ladder() -> LCLadder:
    """All-inductor ladder whose shunt neighbours can absorb both signs.

    Parallel inductors combine as 1/L = 1/L1 + 1/L2, so absorbing a negative
    branch CC needs the *scaled* neighbour to satisfy L_right < |CC| (for
    n > 1) — 0.5 µ against |CC| = 9 µ at n = 3 here.
    """
    return LCLadder(
        [LCElement("L_shunt", 1e-6), LCElement("L_series", 2e-6),
         LCElement("L_shunt", 0.5e-6)],
        100.0, 100.0, 1e5, 3, "lowpass")


def composite_band_ladder() -> LCLadder:
    """Band ladder with resonant composite arms (for refusal checks)."""
    return LCLadder(
        [LCElement("LpCp_series", 1e-6, 0.25, 1e-9),
         LCElement("LsCs_shunt", 2e-6, 0.0, 0.5e-9),
         LCElement("LpCp_series", 1.5e-6, 0.0, 0.8e-9)],
        50.0, 50.0, 1e7, 3, "bandpass", (8e6, 1.25e7))


def _s_diff(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)))


# ---------------------------------------------------------------------------
# Norton — published-value anchor, ABCD theorem, functional invariance
# ---------------------------------------------------------------------------

def test_norton_g3otk_published_anchor():
    """Branch + absorbed + scaled values match the published example."""
    lad = g3otk_ladder()
    res = norton_transform(lad, 1, N_G3OTK)
    assert isinstance(res, NortonTransform)
    n = N_G3OTK
    C = 8.93e-12
    # exact formula values (independent hand computation)
    assert res.ca == pytest.approx(C * (n - 1.0) / n, rel=1e-15)
    assert res.cb == pytest.approx(C / n, rel=1e-15)
    assert res.cc == pytest.approx(C * (1.0 - n) / (n * n), rel=1e-15)
    # published G3OTK values, rounded to 3 significant digits
    assert res.ca * 1e12 == pytest.approx(2.91, abs=0.005)
    assert res.cb * 1e12 == pytest.approx(6.02, abs=0.005)
    assert res.cc * 1e12 == pytest.approx(-1.96, abs=0.005)
    # absorption into the same-family shunt neighbours + right-side scaling
    assert res.absorbed_ca and res.absorbed_cc
    els = res.ladder.elements
    assert [e.kind for e in els] == ["C_shunt", "C_series", "C_shunt",
                                     "L_series"]
    assert els[0].value * 1e12 == pytest.approx(238.3, abs=0.05)  # 235.4+2.91
    assert els[1].value * 1e12 == pytest.approx(6.02, abs=0.005)
    assert els[2].value * 1e12 == pytest.approx(109.1, abs=0.05)  # 244.4/2.2−1.96
    assert els[3].value == pytest.approx(2.2e-6, rel=1e-12)       # 1 µ × 2.2
    assert res.ladder.r_load == pytest.approx(5588.0, rel=1e-12)  # 2540 × 2.2
    assert res.ladder.r_source == RS


@pytest.mark.parametrize("ratio", [0.5, N_G3OTK, 2.0, 3.7])
def test_norton_abcd_theorem(ratio):
    """M' = [[A/n, nB], [C/n, nD]] — the algebraic core of the invariance."""
    lad = g3otk_ladder()
    res = norton_transform(lad, 1, ratio)
    n = float(ratio)
    s = 0.37 + 1.21j  # generic complex frequency (off the jω axis)
    M = ladder_abcd(lad, s)
    Mp = ladder_abcd(res.ladder, s)
    expected = np.array([[M[0, 0] / n, n * M[0, 1]],
                         [M[1, 0] / n, n * M[1, 1]]], dtype=complex)
    scale = max(float(np.max(np.abs(M))), 1.0)
    assert np.max(np.abs(Mp - expected)) < 1e-12 * scale


def test_norton_abcd_theorem_other_families():
    """The theorem holds for C-family and L-family arms alike."""
    for lad, idx, n in ((all_c_ladder(), 1, 1.5), (l_family_ladder(), 1, 2.0)):
        res = norton_transform(lad, idx, n)
        s = 0.9 + 2.3j
        M = ladder_abcd(lad, s)
        Mp = ladder_abcd(res.ladder, s)
        expected = np.array([[M[0, 0] / n, n * M[0, 1]],
                             [M[1, 0] / n, n * M[1, 1]]], dtype=complex)
        scale = max(float(np.max(np.abs(M))), 1.0)
        assert np.max(np.abs(Mp - expected)) < 1e-12 * scale


@pytest.mark.parametrize("ratio", [0.5, N_G3OTK, 2.0])
def test_norton_load_side_invariance(ratio):
    """S11, S21, G_T pointwise identical; load voltage scales by exactly n."""
    lad = g3otk_ladder()
    res = norton_transform(lad, 1, ratio)
    n = float(ratio)
    assert res.ladder.r_load == pytest.approx(lad.r_load * n * n, rel=1e-15)
    assert res.ladder.r_source == RS
    f = np.linspace(5e6, 1.5e7, 301)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_n, s21_n = ladder_s_params(res.ladder, f)
    assert _s_diff(s11_n, s11_o) < S_TOL
    assert _s_diff(s21_n, s21_o) < S_TOL
    assert _s_diff(ladder_gt_db(res.ladder, f), ladder_gt_db(lad, f)) < DB_TOL
    # |V_L| scales by exactly n (delivered power unchanged)
    w = 2j * np.pi * f
    H_o = np.abs(ladder_transfer(lad, w))
    H_n = np.abs(ladder_transfer(res.ladder, w))
    good = H_o > 1e-9 * np.max(H_o)
    assert good.any()
    assert np.max(np.abs(H_n[good] / H_o[good] - n)) < 1e-10 * n


def test_norton_source_side_invariance():
    """side='source': R_S scales by n², S11/S21 identical, H scales by 1/n."""
    lad = g3otk_ladder()
    res = norton_transform(lad, 1, N_G3OTK, side="source")
    n = N_G3OTK
    assert res.ladder.r_source == pytest.approx(RS * n * n, rel=1e-15)
    assert res.ladder.r_load == RL
    # both π branches absorbed (mirror of the load-side case)
    assert res.absorbed_ca and res.absorbed_cc
    assert len(res.ladder.elements) == 4
    f = np.linspace(5e6, 1.5e7, 301)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_n, s21_n = ladder_s_params(res.ladder, f)
    # lossless reciprocal two-ports have S22 = −S11, so S11 invariance here
    # also certifies S22 invariance (the "set source res without changing
    # the delivered response" claim).
    assert _s_diff(s11_n, s11_o) < S_TOL
    assert _s_diff(s21_n, s21_o) < S_TOL
    w = 2j * np.pi * f
    H_o = np.abs(ladder_transfer(lad, w))
    H_n = np.abs(ladder_transfer(res.ladder, w))
    good = H_o > 1e-9 * np.max(H_o)
    assert np.max(np.abs(H_n[good] / H_o[good] - 1.0 / n)) < 1e-10 / n


def test_norton_all_c_ladder():
    """Multi-position Norton on an all-capacitor ladder, n > 1 and n < 1."""
    lad = all_c_ladder()
    f = np.linspace(1e6, 3e8, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    for idx, n in ((1, 1.5), (3, 0.7)):
        res = norton_transform(lad, idx, n)
        s11_n, s21_n = ladder_s_params(res.ladder, f)
        assert _s_diff(s11_n, s11_o) < S_TOL, f"idx={idx}, n={n}"
        assert _s_diff(s21_n, s21_o) < S_TOL, f"idx={idx}, n={n}"
        k = n * n
        assert res.ladder.r_load == pytest.approx(50.0 * k, rel=1e-15)


def test_norton_l_family_exact_branches():
    """L-family branch formulas, step-up and step-down, with absorption.

    Parallel-inductor absorption is harmonic (1/L = 1/L1 + 1/L2), *not*
    value addition — a scratch-stage bug this test caught.
    """
    lad = l_family_ladder()
    f = np.logspace(5, 8, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    # n = 3: CA = 2µ·3/2 = 3µ → 1µ∥3µ = 0.75µ; CB = 6µ;
    #        CC = 2µ·9/(1−3) = −9µ → (0.5µ·9)∥(−9µ) = 4.5·(−9)/(−4.5) = 9µ
    # n = 0.5: CA = −2µ → 1µ∥(−2µ) = 2µ; CB = 1µ; CC = 2µ·0.25/0.5 = 1µ
    #          → (0.125µ)∥1µ = 0.111…µ
    expected = {3.0: (3e-6, 6e-6, -9e-6, 0.75e-6, 9e-6),
                0.5: (-2e-6, 1e-6, 1e-6, 2e-6, 0.125e-6 * 1e-6 / 1.125e-6)}
    for n, (ca, cb, cc, left_val, right_val) in expected.items():
        res = norton_transform(lad, 1, n)
        assert res.ca == pytest.approx(ca, rel=1e-12)
        assert res.cb == pytest.approx(cb, rel=1e-12)
        assert res.cc == pytest.approx(cc, rel=1e-12)
        assert res.absorbed_ca and res.absorbed_cc
        assert res.ladder.elements[0].value == pytest.approx(left_val,
                                                             rel=1e-12)
        assert res.ladder.elements[2].value == pytest.approx(right_val,
                                                             rel=1e-12)
        assert res.ladder.r_load == pytest.approx(100.0 * n * n, rel=1e-12)
        s11_n, s21_n = ladder_s_params(res.ladder, f)
        assert _s_diff(s11_n, s11_o) < S_TOL, n
        assert _s_diff(s21_n, s21_o) < S_TOL, n


def test_norton_added_branches_when_no_neighbour():
    """Positive branches with no same-family neighbour are added as new arms.

    The negative branch still needs its same-family absorber: for n > 1 that
    is CA > 0 (added when the source side is empty) with CC < 0 absorbed on
    the right; for n < 1 it mirrors.  A negative branch with *no* absorber
    is refused as unrealizable.
    """
    # n > 1, C arm at index 0: CA > 0 added as a new shunt arm; CC < 0
    # absorbed into the C_shunt neighbour on the scaled right side.
    lad = LCLadder([LCElement("C_series", 10e-12),
                    LCElement("C_shunt", 100e-12),
                    LCElement("L_series", 1e-6)],
                   50.0, 50.0, 1e7, 3, "lowpass")
    n = 2.0
    C = 10e-12
    res = norton_transform(lad, 0, n)
    assert res.ca == pytest.approx(C * (n - 1) / n, rel=1e-15)   # +5 pF added
    assert not res.absorbed_ca
    assert res.absorbed_cc
    kinds = [e.kind for e in res.ladder.elements]
    assert kinds == ["C_shunt", "C_series", "C_shunt", "L_series"]
    assert res.ladder.elements[0].value == pytest.approx(5e-12, rel=1e-15)
    assert res.ladder.elements[1].value == pytest.approx(5e-12, rel=1e-15)
    # right shunt: 100 pF / n² − |CC| = 25 − 2.5 = 22.5 pF
    assert res.ladder.elements[2].value == pytest.approx(22.5e-12, rel=1e-12)
    assert res.ladder.elements[3].value == pytest.approx(4e-6, rel=1e-12)
    assert res.ladder.r_load == pytest.approx(200.0, rel=1e-12)
    f = np.linspace(1e6, 1e8, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_n, s21_n = ladder_s_params(res.ladder, f)
    assert _s_diff(s11_n, s11_o) < S_TOL
    assert _s_diff(s21_n, s21_o) < S_TOL

    # n < 1 mirrored: CA < 0 absorbed on the left, CC > 0 added at the end.
    lad2 = LCLadder([LCElement("C_shunt", 100e-12),
                     LCElement("C_series", 10e-12)],
                    50.0, 50.0, 1e7, 2, "lowpass")
    res2 = norton_transform(lad2, 1, 0.5)
    assert res2.ca == pytest.approx(-10e-12, rel=1e-15)
    assert res2.absorbed_ca          # 100 − 10 = 90 pF
    assert not res2.absorbed_cc      # +20 pF added (no right neighbour)
    assert res2.ladder.elements[0].value == pytest.approx(90e-12, rel=1e-15)
    assert res2.ladder.elements[1].value == pytest.approx(20e-12, rel=1e-15)
    assert res2.ladder.elements[2].value == pytest.approx(20e-12, rel=1e-15)
    assert res2.ladder.r_load == pytest.approx(12.5, rel=1e-12)
    s11_o2, s21_o2 = ladder_s_params(lad2, f)
    s11_n2, s21_n2 = ladder_s_params(res2.ladder, f)
    assert _s_diff(s11_n2, s11_o2) < S_TOL
    assert _s_diff(s21_n2, s21_o2) < S_TOL

    # the L arm at the chain end with n > 1 has a negative CC and no right
    # neighbour → refused.
    with pytest.raises(ValueError, match="not realizable"):
        norton_transform(lad, 2, n)


def test_norton_refusals():
    lad = g3otk_ladder()
    with pytest.raises(ValueError, match="ratio"):
        norton_transform(lad, 1, 1.0)          # identity: Z_A diverges
    with pytest.raises(ValueError, match="positive"):
        norton_transform(lad, 1, -0.5)
    with pytest.raises(ValueError, match="number"):
        norton_transform(lad, 1, "2")
    with pytest.raises(ValueError, match="side"):
        norton_transform(lad, 1, 2.0, side="middle")
    with pytest.raises(ValueError, match="out of range"):
        norton_transform(lad, 9, 2.0)
    with pytest.raises(ValueError, match="pure series arm"):
        norton_transform(lad, 0, 2.0)          # shunt arm
    # lossy series arm
    lossy = LCLadder(
        [LCElement("C_shunt", 235.4e-12), LCElement("C_series", 8.93e-12),
         LCElement("C_shunt", 244.4e-12), LCElement("L_series", 1e-6, 1.0)],
        RS, RL, 1e7, 3, "bandpass", (8e6, 1.25e7))
    with pytest.raises(ValueError, match="r_series"):
        norton_transform(lossy, 3, 2.0)
    # negative CC at the chain end (no right neighbour to absorb)
    with pytest.raises(ValueError, match="not realizable"):
        norton_transform(lad, 3, 2.0)
    # negative CA with no left neighbour (step-down at index 0)
    hp = lc_highpass(5, 50.0, 1e7)
    with pytest.raises(ValueError, match="not realizable"):
        norton_transform(hp, 0, 0.5)
    # absorption would drive the neighbour non-positive
    with pytest.raises(ValueError, match="not realizable"):
        norton_transform(lad, 1, 100.0)
    # composite series arm
    with pytest.raises(ValueError, match="pure series arm"):
        norton_transform(composite_band_ladder(), 0, 2.0)
    # structural: an alternating Butterworth ladder has opposite-family
    # neighbours everywhere, so the negative branch can never be absorbed
    butter = lc_lowpass(5, 50.0, 1e7)
    with pytest.raises(ValueError, match="not realizable"):
        norton_transform(butter, 0, 2.0)
    with pytest.raises(ValueError, match="not realizable"):
        norton_transform(butter, 2, 0.8)


def test_norton_composes_with_split():
    """Norton then split: S-parameters still identical to the original."""
    lad = g3otk_ladder()
    res = norton_transform(lad, 1, N_G3OTK)
    sp = split_element(res.ladder, 1, 3)  # split the transformed series C
    f = np.linspace(5e6, 1.5e7, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_s, s21_s = ladder_s_params(sp, f)
    assert _s_diff(s11_s, s11_o) < S_TOL
    assert _s_diff(s21_s, s21_o) < S_TOL


# ---------------------------------------------------------------------------
# star-delta (π <-> T)
# ---------------------------------------------------------------------------

def _y_delta(ya: complex, yb: complex, yc: complex) -> np.ndarray:
    """Nodal admittance matrix of a Δ (π) network, nodes (1, 2, g).

    ``ya`` = arm 1–g (left shunt), ``yb`` = arm 1–2 (series),
    ``yc`` = arm 2–g (right shunt) — built from raw arm admittances,
    independent of any star-delta formula.
    """
    return np.array([[ya + yb, -yb, -ya],
                     [-yb, yb + yc, -yc],
                     [-ya, -yc, ya + yc]], dtype=complex)


def _y_star_kron(yl: complex, yr: complex, yg: complex) -> np.ndarray:
    """Nodal admittance matrix of a Y (T) network with the star node o
    Kron-reduced out — again first principles, no star-delta formula."""
    Y = np.zeros((4, 4), dtype=complex)  # nodes (1, 2, g, o)
    for i, y in ((0, yl), (1, yr), (2, yg)):
        Y[i, i] += y
        Y[3, 3] += y
        Y[i, 3] -= y
        Y[3, i] -= y
    Yaa, Yao, Yoo = Y[:3, :3], Y[:3, 3], Y[3, 3]
    return Yaa - np.outer(Yao, Yao) / Yoo


def _arm_admittance(el: LCElement, s: complex) -> complex:
    if el.kind.startswith("C"):
        return s * el.value
    return 1.0 / (s * el.value)


@pytest.mark.parametrize("family", ["C", "L"])
@pytest.mark.parametrize("s", [2j * np.pi * 1e7, 0.37 + 1.21j])
def test_star_delta_ymatrix(family, s):
    """π↔T formulas reproduce the first-principles 3-terminal Y matrices."""
    rng = np.random.default_rng(20261214)
    if family == "C":
        a, b, c = rng.uniform(50e-12, 500e-12, 3)
    else:
        a, b, c = rng.uniform(1e-6, 50e-6, 3)
    pi = LCLadder([LCElement(f"{family}_shunt", a),
                   LCElement(f"{family}_series", b),
                   LCElement(f"{family}_shunt", c)],
                  50.0, 50.0, 1e7, 3, "lowpass")
    t_lad = pi_to_t(pi, 0)
    assert [e.kind for e in t_lad.elements] == [f"{family}_series",
                                                f"{family}_shunt",
                                                f"{family}_series"]

    def y_of(lad: LCLadder) -> np.ndarray:
        els = lad.elements
        if els[0].kind.endswith("_shunt"):      # π: delta arms
            return _y_delta(*[_arm_admittance(e, s) for e in els])
        yl, yr, yg = (_arm_admittance(els[0], s),
                      _arm_admittance(els[2], s),
                      _arm_admittance(els[1], s))
        return _y_star_kron(yl, yr, yg)

    Y_pi, Y_t = y_of(pi), y_of(t_lad)
    scale = float(np.max(np.abs(Y_pi)))
    assert np.max(np.abs(Y_t - Y_pi)) < 1e-10 * scale

    # reverse direction: T → π recovers the same network (and the Y matrix)
    back = t_to_pi(t_lad, 0)
    assert [e.kind for e in back.elements] == [f"{family}_shunt",
                                               f"{family}_series",
                                               f"{family}_shunt"]
    assert np.max(np.abs(y_of(back) - Y_pi)) < 1e-10 * scale
    for e0, e1 in zip(pi.elements, back.elements):
        assert e1.value == pytest.approx(e0.value, rel=1e-12)


def test_star_delta_roundtrip_values():
    """pi → T → pi restores the original values to ~machine precision."""
    for family, vals in (("C", (235.4e-12, 8.93e-12, 244.4e-12)),
                         ("L", (25e-6, 2e-6, 50e-6))):
        pi = LCLadder([LCElement(f"{family}_shunt", vals[0]),
                       LCElement(f"{family}_series", vals[1]),
                       LCElement(f"{family}_shunt", vals[2])],
                      50.0, 50.0, 1e7, 3, "lowpass")
        back = t_to_pi(pi_to_t(pi, 0), 0)
        for e0, e1 in zip(pi.elements, back.elements):
            assert e1.value == pytest.approx(e0.value, rel=1e-12)


def test_star_delta_s_invariance():
    """π→T on a real ladder section leaves S11/S21 pointwise identical."""
    lad = g3otk_ladder()  # C π window at index 0
    t_lad = pi_to_t(lad, 0)
    f = np.linspace(5e6, 1.5e7, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_t, s21_t = ladder_s_params(t_lad, f)
    assert _s_diff(s11_t, s11_o) < S_TOL
    assert _s_diff(s21_t, s21_o) < S_TOL

    l_lad = LCLadder([LCElement("L_shunt", 10e-6),
                      LCElement("L_series", 3e-6),
                      LCElement("L_shunt", 8e-6)],
                     50.0, 50.0, 1e6, 3, "lowpass")
    t_l = pi_to_t(l_lad, 0)
    f2 = np.logspace(5, 8, 201)
    s11_o2, s21_o2 = ladder_s_params(l_lad, f2)
    s11_t2, s21_t2 = ladder_s_params(t_l, f2)
    assert _s_diff(s11_t2, s11_o2) < S_TOL
    assert _s_diff(s21_t2, s21_o2) < S_TOL


def test_star_delta_refusals():
    butter = lc_lowpass(5, 50.0, 1e7)  # alternating L/C — mixed family
    with pytest.raises(ValueError, match="same"):
        pi_to_t(butter, 1)             # [C_shunt, L_series, C_shunt]
    with pytest.raises(ValueError, match="three consecutive"):
        pi_to_t(butter, 3)             # only two elements left
    with pytest.raises(ValueError, match="series/shunt pattern"):
        t_to_pi(butter, 1)             # window is not series-shunt-series
    lossy = LCLadder([LCElement("L_shunt", 10e-6, 0.5),
                      LCElement("L_series", 3e-6),
                      LCElement("L_shunt", 8e-6)],
                     50.0, 50.0, 1e6, 3, "lowpass")
    with pytest.raises(ValueError, match="lossy"):
        pi_to_t(lossy, 0)
    # composite window in a position-valid order: the family check refuses
    comp = LCLadder([LCElement("LsCs_shunt", 2e-6, 0.0, 0.5e-9),
                     LCElement("LpCp_series", 1e-6, 0.0, 1e-9),
                     LCElement("LsCs_shunt", 3e-6, 0.0, 0.8e-9)],
                    50.0, 50.0, 1e7, 3, "bandpass", (8e6, 1.25e7))
    with pytest.raises(ValueError, match="same"):
        pi_to_t(comp, 0)
    with pytest.raises(ValueError, match="three consecutive"):
        pi_to_t(g3otk_ladder(), 2)     # window would run past the end


# ---------------------------------------------------------------------------
# splitting
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("idx", [0, 1, 2, 3])
@pytest.mark.parametrize("count", [3, 4])
def test_split_machine_precision(idx, count):
    lad = g3otk_ladder()
    sp = split_element(lad, idx, count)
    assert len(sp.elements) == len(lad.elements) + count - 1
    assert sp.order == lad.order
    assert sp.cutoff_hz == lad.cutoff_hz
    assert sp.r_source == lad.r_source and sp.r_load == lad.r_load
    f = np.linspace(5e6, 1.5e7, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_s, s21_s = ladder_s_params(sp, f)
    assert _s_diff(s11_s, s11_o) < 1e-13
    assert _s_diff(s21_s, s21_o) < 1e-13


def test_split_all_pure_kinds_and_losses():
    """Every pure kind splits, coil resistance divides/multiplies correctly."""
    lad = LCLadder([LCElement("L_series", 4e-6, 0.8),
                    LCElement("C_shunt", 9e-12),
                    LCElement("L_shunt", 6e-6, 0.3),
                    LCElement("C_series", 12e-12)],
                   50.0, 50.0, 1e7, 4, "lowpass")
    sp = split_element(lad, 0, 4)
    for e in sp.elements[:4]:
        assert e.kind == "L_series"
        assert e.value == pytest.approx(1e-6, rel=1e-15)
        assert e.r_series == pytest.approx(0.2, rel=1e-15)
    sp = split_element(lad, 2, 3)
    for e in sp.elements[2:5]:
        assert e.kind == "L_shunt"
        assert e.value == pytest.approx(18e-6, rel=1e-15)
        assert e.r_series == pytest.approx(0.9, rel=1e-15)
    f = np.logspace(5, 8, 101)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_s, s21_s = ladder_s_params(split_element(lad, 2, 3), f)
    assert _s_diff(s11_s, s11_o) < 1e-13
    assert _s_diff(s21_s, s21_o) < 1e-13


def test_split_resonant_tanks_exact_identity():
    """Splitting LpCp_series (L/m || m*C) and LsCs_shunt (m*L + C/m) is an exact identity."""
    lad = composite_band_ladder()
    f = np.linspace(5e6, 2.0e7, 201)
    s11_o, s21_o = ladder_s_params(lad, f)

    # Split series parallel-tank LpCp_series[0] into 3 identical series sub-tanks
    sp_ser = split_element(lad, 0, 3)
    assert len(sp_ser.elements) == len(lad.elements) + 2
    for e in sp_ser.elements[:3]:
        assert e.kind == "LpCp_series"
        assert e.value == pytest.approx(lad.elements[0].value / 3.0, rel=1e-15)
        assert e.value2 == pytest.approx(lad.elements[0].value2 * 3.0, rel=1e-15)
        assert e.r_series == pytest.approx(lad.elements[0].r_series / 3.0, rel=1e-15)
        assert e.resonates_at_hz == pytest.approx(lad.elements[0].resonates_at_hz, rel=1e-14)
    s11_s, s21_s = ladder_s_params(sp_ser, f)
    assert _s_diff(s11_s, s11_o) < 1e-13
    assert _s_diff(s21_s, s21_o) < 1e-13

    # Split shunt series-trap LsCs_shunt[1] into 2 identical parallel shunt traps
    sp_sh = split_element(lad, 1, 2)
    assert len(sp_sh.elements) == len(lad.elements) + 1
    for e in sp_sh.elements[1:3]:
        assert e.kind == "LsCs_shunt"
        assert e.value == pytest.approx(lad.elements[1].value * 2.0, rel=1e-15)
        assert e.value2 == pytest.approx(lad.elements[1].value2 / 2.0, rel=1e-15)
        assert e.resonates_at_hz == pytest.approx(lad.elements[1].resonates_at_hz, rel=1e-14)
    s11_h, s21_h = ladder_s_params(sp_sh, f)
    assert _s_diff(s11_h, s11_o) < 1e-13
    assert _s_diff(s21_h, s21_o) < 1e-13


def test_split_refusals():
    lad = g3otk_ladder()
    with pytest.raises(ValueError, match="integer"):
        split_element(lad, 1, 2.5)
    with pytest.raises(ValueError, match="integer"):
        split_element(lad, 1, True)
    with pytest.raises(ValueError, match=">= 1"):
        split_element(lad, 1, 0)
    with pytest.raises(ValueError, match="out of range"):
        split_element(lad, 9, 3)
    with pytest.raises(ValueError, match=">= 1"):
        split_element(lad, 1, -2)
    with pytest.raises(ValueError, match="out of range"):
        split_element(lad, -1, 2)


# ---------------------------------------------------------------------------
# impedance / frequency scaling
# ---------------------------------------------------------------------------

def test_scale_impedance_invariance():
    lad = lc_lowpass(5, 50.0, 1e7)
    scaled = scale_impedance(lad, 3.0)
    assert scaled.r_source == pytest.approx(150.0)
    assert scaled.r_load == pytest.approx(150.0)
    assert scaled.cutoff_hz == lad.cutoff_hz
    assert scaled.order == lad.order
    f = np.logspace(5, 9, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_s, s21_s = ladder_s_params(scaled, f)
    assert _s_diff(s11_s, s11_o) < 1e-13
    assert _s_diff(s21_s, s21_o) < 1e-13
    # end-to-end through the project's own verification engine: the scaled
    # ladder still *is* the N=5 Butterworth response (same G_T ⇒ same error)
    err_o = verify_butterworth(lad, f)
    err_s = verify_butterworth(scaled, f)
    assert err_o < 1e-9 and err_s < 1e-9
    assert abs(err_s - err_o) < 1e-12


def test_scale_impedance_composite_resonance():
    band = composite_band_ladder()
    for k in (0.5, 2.5, 10.0):
        sc = scale_impedance(band, k)
        for e0, e1 in zip(band.elements, sc.elements):
            assert e1.resonates_at_hz == pytest.approx(e0.resonates_at_hz,
                                                       rel=1e-12)
            assert e1.r_series == pytest.approx(e0.r_series * k, rel=1e-15)
        f = np.linspace(1e6, 1e8, 201)
        s11_o, s21_o = ladder_s_params(band, f)
        s11_s, s21_s = ladder_s_params(sc, f)
        assert _s_diff(s11_s, s11_o) < 1e-12
        assert _s_diff(s21_s, s21_o) < 1e-12


def test_scale_frequency_shifts_response():
    lad = lc_lowpass(5, 50.0, 1e7)
    k = 2.5
    up = scale_frequency(lad, k)
    assert up.cutoff_hz == pytest.approx(1e7 * k)
    assert up.r_source == lad.r_source and up.r_load == lad.r_load
    for e0, e1 in zip(lad.elements, up.elements):
        assert e1.value == pytest.approx(e0.value / k, rel=1e-15)
        assert e1.r_series == e0.r_series
    f = np.logspace(5, 9, 201)
    s11_o, s21_o = ladder_s_params(lad, f)
    s11_u, s21_u = ladder_s_params(up, f * k)   # S_new(k·f) = S_old(f)
    assert _s_diff(s11_u, s11_o) < 1e-13
    assert _s_diff(s21_u, s21_o) < 1e-13
    # the scaled ladder still verifies as Butterworth at the new cutoff
    err = verify_butterworth(up, f * k)
    assert err < 1e-9


def test_scale_frequency_band_edges():
    lad = g3otk_ladder()
    up = scale_frequency(lad, 3.0)
    assert up.band == pytest.approx((24e6, 37.5e6))
    assert up.cutoff_hz == pytest.approx(3e7)
    assert up.r_source == RS and up.r_load == RL


def test_scale_refusals():
    lad = lc_lowpass(3, 50.0, 1e7)
    for bad in (0.0, -2.0, "x", True):
        with pytest.raises(ValueError):
            scale_impedance(lad, bad)
        with pytest.raises(ValueError):
            scale_frequency(lad, bad)
    with pytest.raises(ValueError, match="positive"):
        scale_impedance(lad, float("nan"))


def test_norton_preserves_and_scales_esl_on_series_caps_and_keeps_approx():
    """Norton transform must preserve & scale ESL on newly created series/shunt C branches
    and preserve LCLadder.approx across all transforms."""
    from filterbench.lc import with_component_q, with_parasitics
    from filterbench.lc_band import band_transform
    from filterbench.lc_coupled import to_balanced_ladder
    from filterbench.lc_elliptic import stopband_lc_ladder

    # 1. Norton on series C arm with Q_C=300 and ESL=5 pH (2.5 pH per balanced rail)
    lad = to_balanced_ladder(g3otk_ladder(), balanced=True)
    lad = with_component_q(lad, q_coil=130.0, q_cap=300.0, freq_dependent=True)
    lad = with_parasitics(lad, dcr_ohm=0.01, esl_h=5e-12)
    c_idx = next(i for i, e in enumerate(lad.elements) if e.kind == "C_series")
    nt = norton_transform(lad, c_idx, 1.15, side="load")
    c_new = nt.ladder.elements[c_idx]
    assert c_new.kind == "C_series"
    assert c_new.q_cap == 300.0
    assert c_new.esl_h == pytest.approx(5e-12 * 1.15, rel=1e-12)
    assert "ESL =" in c_new.describe(balanced=True)

    # 2. Elliptic BS split_element preserves approx="Elliptic" (never reverts to Butterworth)
    el3 = stopband_lc_ladder(3, "elliptic", "lowpass", 50.0, 1.0 / (2.0 * np.pi), rp_db=0.2, rs_db=40.0)
    bs = to_balanced_ladder(band_transform(el3, 88e6, 108e6, "bandstop"), balanced=True)
    assert bs.approx == "Elliptic"
    sp = split_element(bs, 0, 2)
    assert sp.approx == "Elliptic"
    assert sp.describe().startswith("Elliptic bandstop LC ladder [Balanced Differential]")

