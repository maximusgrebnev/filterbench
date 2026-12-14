"""Verification suite for bandpass/bandstop LC ladders.

The LP→BP/BS element transformation is pinned from five independent
directions:

1. **Prototype consistency** — the band ladder's G_T at frequency f must
   equal the *prototype* ladder's G_T at the mapped frequency Ω(f), both
   re-analyzed with the same ABCD engine.  This checks the transformation
   itself, independent of any closed-form spec.
2. **Defining band spec** — verify_band compares the ABCD re-analysis
   against 1/(1+ε²C_n²(Ω)) (Chebyshev) / 1/(1+|Ω|^{2n}) (Butterworth),
   computed in the log domain.
3. **Structural theorems** — every resonator resonates at exactly
   f0 = √(f1·f2); band edges are the first −Rp (Chebyshev) / −3.01 dB
   (Butterworth) points; the band center carries the prototype's Ω=0
   behavior (0 dB matched odd order, −Rp even-order Chebyshev with the
   theorem-enforced R_L = (√(1+ε²)+ε)²·R0).
4. **Hand-computed anchors** — order-1 Butterworth BP/BS element values
   from the closed forms in the module docstring, and the exact
   short-circuit-at-f0 behavior of the order-1 BP.
5. **Meta** — a tampered element must fail verification loudly; a wrong
   (equal) termination on an even-order ladder must fail too.

Plus ecosystem compatibility: E-series rounding, Monte-Carlo (per-part
tolerance draws), finite coil Q on composite resonators, SPICE netlists,
Touchstone.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from filterlab.lc import (LCElement, LCLadder, ladder_gt_db, lc_highpass,
                          lc_lowpass, with_coil_q)
from filterlab.lc_band import (
    BandTransformError,
    band_map_omega,
    band_transform,
    butterworth_bandpass,
    butterworth_bandstop,
    chebyshev_bandpass,
    chebyshev_bandstop,
    verify_band,
)

R0 = 50.0
F1, F2 = 500.0, 2000.0
F0 = math.sqrt(F1 * F2)
B = 2.0 * math.pi * (F2 - F1)          # rad/s
W0SQ = (2.0 * math.pi) ** 2 * F1 * F2  # (rad/s)^2
_MINUS3 = -3.0102999566398140


def _sweep(n: int = 3000, bs_safe: bool = False) -> np.ndarray:
    """Log sweep from F1/100 to F2·100 (Hz).  bs_safe drops the immediate
    neighborhood of the bandstop center pole (the nominal ladder is
    singular there by construction)."""
    f = np.geomspace(F1 / 100.0, F2 * 100.0, n)
    if bs_safe:
        f = f[np.abs(f - F0) > 1e-9 * F0]
    return f


# ---------------------------------------------------------------------------
# 1. prototype consistency — G_T,band(f) == G_T,prototype(Omega(f))
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_band_equals_prototype_at_mapped_frequency(n, resp):
    """The transformation identity: the band ladder reproduces the
    prototype's transducer gain at the mapped frequency — checked against
    the prototype ladder itself (same ABCD engine), not a formula."""
    fc_norm = 1.0 / (2.0 * math.pi)     # prototype at wc = 1 rad/s
    proto = lc_lowpass(n, R0, fc_norm)
    band = band_transform(proto, F1, F2, resp)
    f = _sweep(bs_safe=(resp == "bandstop"))
    omega = band_map_omega(f, F1, F2, resp)
    np.testing.assert_allclose(
        ladder_gt_db(band, f),
        ladder_gt_db(proto, omega * fc_norm),
        atol=1e-8)


# ---------------------------------------------------------------------------
# 2. defining band spec (verify_band matrix)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("n", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("rp", [0.1, 0.5, 1.0])
@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_chebyshev_band_verification(n, rp, resp):
    ctor = (chebyshev_bandpass if resp == "bandpass" else chebyshev_bandstop)
    lad = ctor(n, R0, rp, F1, F2)
    err = verify_band(lad, _sweep(), "chebyshev1", rp)
    assert err < 1e-8


@pytest.mark.parametrize("n", [1, 2, 3, 5])
@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_butterworth_band_verification(n, resp):
    ctor = (butterworth_bandpass if resp == "bandpass"
            else butterworth_bandstop)
    lad = ctor(n, R0, F1, F2)
    err = verify_band(lad, _sweep(), "butterworth")
    assert err < 1e-8


def test_exact_bandstop_center_in_sweep_is_masked_not_fatal():
    """A sweep containing the exact geometric center (a pole of the nominal
    BS ladder) must verify cleanly — the mask excludes only that point."""
    lad = chebyshev_bandstop(4, R0, 0.5, F1, F2)
    f = np.concatenate(([F0], _sweep(n=800)))
    err = verify_band(lad, f, "chebyshev1", 0.5)
    assert err < 1e-8


# ---------------------------------------------------------------------------
# 3. structural theorems
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
@pytest.mark.parametrize("approx", ["butterworth", "chebyshev"])
def test_band_edges_are_the_first_minus_points(resp, approx):
    rp = 0.5
    if approx == "butterworth":
        ctor = (butterworth_bandpass if resp == "bandpass"
                else butterworth_bandstop)
        lad = ctor(3, R0, F1, F2)
        ideal = _MINUS3
    else:
        ctor = (chebyshev_bandpass if resp == "bandpass"
                else chebyshev_bandstop)
        lad = ctor(3, R0, rp, F1, F2)
        ideal = -rp
    gt = ladder_gt_db(lad, np.array([F1, F2]))
    np.testing.assert_allclose(gt, [ideal, ideal], atol=1e-9)


@pytest.mark.parametrize("n", [1, 3, 5])
def test_odd_order_band_center_is_matched(n):
    """Ω=0 maps to f0: odd-order prototypes are matched at DC, so the band
    center is 0 dB with equal terminations."""
    for lad in (chebyshev_bandpass(n, R0, 0.5, F1, F2),
                chebyshev_bandstop(n, R0, 0.5, F1, F2),
                butterworth_bandpass(n, R0, F1, F2),
                butterworth_bandstop(n, R0, F1, F2)):
        assert lad.r_load == pytest.approx(R0, rel=1e-12)
    gt_bp = ladder_gt_db(chebyshev_bandpass(n, R0, 0.5, F1, F2),
                         np.array([F0]))[0]
    assert gt_bp == pytest.approx(0.0, abs=1e-9)
    gt_bw = ladder_gt_db(butterworth_bandpass(n, R0, F1, F2),
                         np.array([F0]))[0]
    assert gt_bw == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("n", [2, 4, 6])
@pytest.mark.parametrize("rp", [0.1, 0.5, 1.0])
def test_even_order_chebyshev_center_is_the_ripple_minimum(n, rp):
    """The even-order DC theorem maps to the band center: G_T(f0) = -Rp,
    delivered only by R_L = (sqrt(1+eps^2)+eps)^2·R0."""
    eps = math.sqrt(10.0 ** (rp / 10.0) - 1.0)
    rl_expect = (math.sqrt(1 + eps * eps) + eps) ** 2 * R0
    for lad in (chebyshev_bandpass(n, R0, rp, F1, F2),
                chebyshev_bandstop(n, R0, rp, F1, F2)):
        assert lad.r_load == pytest.approx(rl_expect, rel=1e-10)
    gt = ladder_gt_db(chebyshev_bandpass(n, R0, rp, F1, F2),
                      np.array([F0]))[0]
    assert gt == pytest.approx(-rp, abs=1e-6)
    # ...and butterworth stays matched at the center regardless of parity
    gt_bw = ladder_gt_db(butterworth_bandpass(n, R0, F1, F2),
                         np.array([F0]))[0]
    assert gt_bw == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_every_resonator_resonates_at_f0(resp):
    """BP branches and BS arms are all tuned to the geometric center."""
    lad = (butterworth_bandpass(3, R0, F1, F2) if resp == "bandpass"
           else butterworth_bandstop(3, R0, F1, F2))
    w0sq = (2.0 * math.pi * F0) ** 2
    if resp == "bandpass":
        # series branches and shunt resonators are (L, C) consecutive pairs
        pairs = [(lad.elements[k], lad.elements[k + 1])
                 for k in range(0, len(lad.elements), 2)]
        for a, b in pairs:
            assert a.value * b.value == pytest.approx(1.0 / w0sq, rel=1e-12)
    else:
        for el in lad.elements:
            assert el.resonates_at_hz == pytest.approx(F0, rel=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_bandstop_notches_at_center(n):
    lad = butterworth_bandstop(n, R0, F1, F2)
    # geometric pair around f0: |Omega| identical on both sides, so the
    # notch is symmetric to machine precision
    f_lo = F0 * 0.999
    f_hi = F0 * F0 / f_lo
    gt = ladder_gt_db(lad, np.array([f_lo, f_hi]))
    assert np.all(gt < -40.0), (n, gt)
    np.testing.assert_allclose(gt[0], gt[1], rtol=1e-9)


def test_bandstop_passes_dc_and_infinity():
    """Ω→0 at both ends: the BS passbands (outside the rejection band) are
    the prototype's passband — matched at DC for odd order."""
    lad = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    gt = ladder_gt_db(lad, np.array([1e-3, 1e9]))
    np.testing.assert_allclose(gt, [0.0, 0.0], atol=1e-6)


# ---------------------------------------------------------------------------
# 4. hand-computed anchors
# ---------------------------------------------------------------------------

def test_order1_butterworth_bandpass_closed_form():
    """N=1: g1 = 2·sin(pi/2) = 2.  BP: L' = R0·g/B, C' = B/(R0·g·w0²)."""
    lad = butterworth_bandpass(1, R0, F1, F2)
    assert len(lad.elements) == 2
    assert lad.order == 2
    lp, cp = lad.elements
    assert lp.kind == "L_series" and cp.kind == "C_series"
    assert lp.value == pytest.approx(R0 * 2.0 / B, rel=1e-12)
    assert cp.value == pytest.approx(B / (R0 * 2.0 * W0SQ), rel=1e-12)
    # at f0 the branch is a short: matched terminations => exactly 0 dB
    assert ladder_gt_db(lad, np.array([F0]))[0] == pytest.approx(0.0,
                                                                 abs=1e-12)
    err = verify_band(lad, _sweep(n=400), "butterworth")
    assert err < 1e-9


def test_order1_butterworth_bandstop_closed_form():
    """N=1 BS: tank L_p = R0·g·B/w0², C_p = 1/(R0·g·B); the tank opens at
    f0 => deep notch; DC and infinity are matched (0 dB)."""
    lad = butterworth_bandstop(1, R0, F1, F2)
    assert len(lad.elements) == 1
    tank = lad.elements[0]
    assert tank.kind == "LpCp_series"
    assert tank.value == pytest.approx(R0 * 2.0 * B / W0SQ, rel=1e-12)
    assert tank.value2 == pytest.approx(1.0 / (R0 * 2.0 * B), rel=1e-12)
    gt_dc = ladder_gt_db(lad, np.array([1e-3]))[0]
    assert gt_dc == pytest.approx(0.0, abs=1e-6)
    # 1e-4 relative detuning from the center: Omega ~ B/(2·dw) => ~-82 dB
    gt_near = ladder_gt_db(lad, np.array([F0 * (1 - 1e-4)]))[0]
    assert gt_near < -60.0


def test_bandstop_element_kinds_alternate_from_tank():
    """BS from an L-first prototype: series arms are tanks, shunt arms are
    series-resonant branches, starting with a tank."""
    for n in (1, 2, 3, 4):
        lad = chebyshev_bandstop(n, R0, 0.5, F1, F2)
        kinds = [el.kind for el in lad.elements]
        assert kinds == ["LpCp_series" if k % 2 == 0 else "LsCs_shunt"
                         for k in range(n)]
        assert lad.order == 2 * n


def test_bandpass_structure_is_branch_resonator_alternation():
    lad = chebyshev_bandpass(4, R0, 0.5, F1, F2)
    kinds = [el.kind for el in lad.elements]
    # prototype L1 C2 L3 C4 -> (L,C) branch, (L,C) resonator, ...
    assert kinds == ["L_series", "C_series", "L_shunt", "C_shunt"] * 2
    assert lad.order == 8
    assert lad.band == (F1, F2)
    assert lad.cutoff_hz == pytest.approx(F0, rel=1e-15)
    assert lad.is_band


# ---------------------------------------------------------------------------
# 5. mapping sanity + validation
# ---------------------------------------------------------------------------

def test_map_omega_edges_and_center():
    om_bp = band_map_omega(np.array([F1, F0, F2]), F1, F2, "bandpass")
    np.testing.assert_allclose(om_bp, [-1.0, 0.0, 1.0], atol=1e-12)
    om_bs = np.abs(band_map_omega(np.array([F1, F2]), F1, F2, "bandstop"))
    np.testing.assert_allclose(om_bs, [1.0, 1.0], atol=1e-12)
    with np.errstate(divide="ignore"):
        om_pole = band_map_omega(np.array([F0]), F1, F2, "bandstop")
    assert np.isinf(om_pole[0])


def test_input_validation():
    with pytest.raises(ValueError):
        butterworth_bandpass(3, R0, F2, F1)          # reversed edges
    with pytest.raises(ValueError):
        chebyshev_bandstop(0, R0, 0.5, F1, F2)       # order < 1
    with pytest.raises(ValueError):
        chebyshev_bandpass(3, -R0, 0.5, F1, F2)      # negative R0
    with pytest.raises(ValueError):
        chebyshev_bandpass(3, R0, 0.0, F1, F2)       # rp must be > 0
    hp = lc_highpass(3, R0, 1e3)
    with pytest.raises(ValueError, match="lowpass prototype"):
        band_transform(hp, F1, F2, "bandpass")
    bs = butterworth_bandstop(3, R0, F1, F2)
    # (the response check fires first for a band ladder; to reach the
    # element-kind check, hand a lowpass-labelled ladder a composite part)
    fake = LCLadder([LCElement("LpCp_series", 1e-3, value2=1e-9)],
                    R0, R0, 1e3, 2, "lowpass")
    with pytest.raises(ValueError, match="plain L_series"):
        band_transform(fake, F1, F2, "bandpass")
    with pytest.raises(ValueError):
        verify_band(lc_lowpass(3, R0, 1e3), np.geomspace(10.0, 1e5, 50),
                    "butterworth")


# ---------------------------------------------------------------------------
# meta: tampered ladders must fail
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_tampered_element_fails_verification(resp):
    ctor = (chebyshev_bandpass if resp == "bandpass" else chebyshev_bandstop)
    lad = ctor(3, R0, 0.5, F1, F2)
    els = list(lad.elements)
    e = els[0]
    els[0] = LCElement(e.kind, e.value * 1.01, value2=e.value2)
    tampered = LCLadder(els, lad.r_source, lad.r_load, lad.cutoff_hz,
                        lad.order, lad.response, band=lad.band)
    with pytest.raises(BandTransformError):
        verify_band(tampered, _sweep(n=800), "chebyshev1", 0.5)


def test_wrong_load_fails_verification():
    """Even-order Chebyshev BP with equal terminations cannot realize the
    band-center minimum — verification must refuse."""
    lad = chebyshev_bandpass(4, R0, 0.5, F1, F2)
    wrong = LCLadder(lad.elements, lad.r_source, R0, lad.cutoff_hz,
                     lad.order, lad.response, band=lad.band)
    with pytest.raises(BandTransformError):
        verify_band(wrong, _sweep(n=800), "chebyshev1", 0.5)


# ---------------------------------------------------------------------------
# ecosystem: E-series, Monte-Carlo, coil Q, exports
# ---------------------------------------------------------------------------

def test_eseries_rounding_band_ladders():
    from filterlab.eseries import E_SERIES, round_ladder
    bp = chebyshev_bandpass(3, R0, 0.5, F1, F2)
    rounded, rep = round_ladder(bp, "E24")
    assert rounded.band == bp.band
    assert rounded.r_load == pytest.approx(bp.r_load)
    assert len(rep.elements) == 6                  # 2n simple parts
    assert math.isnan(rep.fc_shift_pct)            # n/a for bands
    assert rep.passband_region == f"{F1:g}..{F2:g} Hz"
    assert f"{F1:g}..{F2:g} Hz" in rep.describe()

    bs = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    rounded_bs, rep_bs = round_ladder(bs, "E24")
    assert len(rep_bs.elements) == 6               # 3 composites x 2 parts
    kinds = [e.kind for e in rep_bs.elements]
    assert kinds.count("LpCp_series·L") == 2
    assert kinds.count("LpCp_series·C") == 2
    assert kinds.count("LsCs_shunt·L") == 1
    assert kinds.count("LsCs_shunt·C") == 1
    assert rounded_bs.band == bs.band
    # every rounded part is still an E24 value (mantissa in the table, or
    # the decade wrap-around 10.0 -> mantissa 1.0 of the next decade)
    table = E_SERIES["E24"]
    for el in rounded_bs.elements:
        for v in (el.value, el.value2):
            if v:
                mant = v / 10.0 ** math.floor(math.log10(v))
                assert (any(abs(mant - t) < 1e-9 for t in table)
                        or mant == pytest.approx(1.0, abs=1e-9))


def test_monte_carlo_band_ladders():
    from filterlab.montecarlo import monte_carlo_gt, sensitivity
    bs = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    f_probe = np.array([F1 / 2, F1, F2, 2 * F2])
    rep = monte_carlo_gt(bs, f_probe, tol_pct=5.0, n=60, seed=11)
    assert rep.n_samples == 60
    assert np.all(np.isfinite(rep.gt_mean_db))
    # reproducibility
    rep2 = monte_carlo_gt(bs, f_probe, tol_pct=5.0, n=60, seed=11)
    np.testing.assert_array_equal(rep.gt_mean_db, rep2.gt_mean_db)
    # sensitivity: one row per physical part (composites count twice)
    s = sensitivity(bs, f_probe)
    assert s.shape == (2 * len(bs.elements), len(f_probe))
    assert np.all(np.isfinite(s))
    bp = chebyshev_bandpass(3, R0, 0.5, F1, F2)
    s_bp = sensitivity(bp, f_probe)
    assert s_bp.shape == (len(bp.elements), len(f_probe))


def test_coil_q_on_band_ladders():
    bs = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    # Q -> inf reproduces the lossless ladder
    ideal = with_coil_q(bs, 1e12)
    f = np.array([F1, F2, F0 * 1.01])
    np.testing.assert_allclose(ladder_gt_db(ideal, f),
                               ladder_gt_db(bs, f), atol=1e-6)
    # finite Q: tank coils carry the loss at f0, passivity holds, the band
    # edge degrades from its ideal -0.5 dB
    lossy = with_coil_q(bs, 50.0)
    for el in lossy.elements:
        if el.kind == "LpCp_series":
            assert el.r_series == pytest.approx(
                2 * math.pi * F0 * el.value / 50.0, rel=1e-12)
    gt = ladder_gt_db(lossy, np.array([F1]))[0]
    assert -2.5 < gt < -0.5                        # ideal is -0.5 dB
    from filterlab.lc import ladder_s_params
    s11, s21 = ladder_s_params(lossy, _sweep(n=400, bs_safe=True))
    pmax = float(np.max(np.abs(s11) ** 2 + np.abs(s21) ** 2))
    assert pmax <= 1.0 + 1e-9


def test_spice_netlist_band_topology(tmp_path):
    from filterlab.exports import write_spice_netlist
    bs = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    p = write_spice_netlist(bs, tmp_path / "bs.cir")
    text = p.read_text()
    lines = text.splitlines()
    assert "f1=500 Hz, f2=2000 Hz, f0=1000 Hz" in text
    # tank 1 bridges n1-n2 with L and C on the same pair
    assert any(l.startswith("L1 n1 n2 ") for l in lines)
    assert any(l.startswith("C1 n1 n2 ") for l in lines)
    # shunt branch: L to a mid node, C from the mid node to ground
    assert any(l.startswith("L2 n2 n3 ") for l in lines)
    assert any(l.startswith("C2 n3 0 ") for l in lines)
    # second tank bridges n2 to the output node; RL hangs there
    assert any(l.startswith("L3 n2 n4 ") for l in lines)
    assert any(l.startswith("C3 n2 n4 ") for l in lines)
    assert any(l.startswith("RL n4 0 50") for l in lines)
    # BP: series-branch elements chain node-to-node, resonator hangs.
    # Device names follow the ladder index (element 2 is a C -> "C2").
    bp = chebyshev_bandpass(2, R0, 0.5, F1, F2)
    lines_bp = write_spice_netlist(bp, tmp_path / "bp.cir").read_text().splitlines()
    assert any(l.startswith("L1 n1 n2 ") for l in lines_bp)
    assert any(l.startswith("C2 n2 n3 ") for l in lines_bp)
    assert any(l.startswith("L3 n3 0 ") for l in lines_bp)
    assert any(l.startswith("C4 n3 0 ") for l in lines_bp)
    assert any(l.startswith("RL n3 0 99.2028") for l in lines_bp)


def test_touchstone_band_exports(tmp_path):
    from filterlab.exports import write_touchstone_s2p
    # odd-order BS: matched => exports once the center pole is excluded
    bs = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    f_ok = np.geomspace(F1 / 10, F2 * 10, 50)
    f_ok = f_ok[np.abs(f_ok - F0) > 1e-6 * F0]
    p = write_touchstone_s2p(bs, f_ok, tmp_path / "bs.s2p")
    text = p.read_text()
    assert "nan" not in text and "inf" not in text
    # even-order Chebyshev: unequal terminations => v1.0 single-R refusal
    bp_even = chebyshev_bandpass(4, R0, 0.5, F1, F2)
    with pytest.raises(ValueError, match="single reference"):
        write_touchstone_s2p(bp_even, np.geomspace(F1 / 10, F2 * 10, 50),
                             tmp_path / "even.s2p")


def test_cli_band_sweep_excludes_center_pole(tmp_path):
    """The CLI's band sweep drops the exact-resonance point, so the .s2p
    write succeeds for a bandstop ladder."""
    from filterlab.cli import _print_exports
    from filterlab.core import FilterSpec, FilterType, Approximation
    spec = FilterSpec(approx=Approximation.CHEBYSHEV1,
                      ftype=FilterType.BANDSTOP, order=3,
                      cutoff_hz=F1, cutoff2_hz=F2, rp_db=0.5)
    lad = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    _print_exports(lad, spec, s2p=str(tmp_path / "cli.s2p"), spice=None)
    text = (tmp_path / "cli.s2p").read_text()
    assert "nan" not in text
    # the 401-point grid drops the center point when it lands on it
    n_rows = len(text.splitlines()) - 3
    assert 399 <= n_rows <= 401


def test_describe_band_header():
    lad = chebyshev_bandstop(3, R0, 0.5, F1, F2)
    text = lad.describe(approx="Chebyshev")
    assert "Chebyshev bandstop LC ladder" in text
    assert "prototype N=3 (realized order 6)" in text
    assert f"f1={F1:g} Hz, f2={F2:g} Hz, f0={F0:g} Hz" in text
    assert "series resonator" in text and "shunt resonator" in text
    # LP describe unchanged
    assert lc_lowpass(3, R0, 1e3).describe().startswith("Butterworth")