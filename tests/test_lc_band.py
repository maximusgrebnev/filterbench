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

from filterbench.lc import (LCElement, LCLadder, ladder_gt_db, ladder_s_params,
                          lc_highpass, lc_lowpass, with_coil_q)
from filterbench.lc_band import (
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
# 4b. resonant-arm prototypes — elliptic / Chebyshev-II band forms (#9)
# ---------------------------------------------------------------------------
#
# The odd-n stopband-zero π/T ladders of filterbench.lc_elliptic carry
# resonator arms (tuned tank / tuned slc).  band_transform maps each such
# arm to a Foster-I pair of band resonators ringing at the two band
# images w± of the prototype zero w_z; stopband_band_ladder is the public
# entry point and verifies the composition G_T,band(w) =
# G_T,proto(Omega(w)) through the engine before shipping.  These tests
# pin the structure, the image locations, the edge values and the
# refusals — independently of the module's own gate.

BF1, BF2 = 900.0, 1100.0          # band for the elliptic/Cheb2 forms
BAND_PROTOS = [                    # (n, approx, topology)
    (3, "elliptic", "pi"),
    (3, "elliptic", "t"),
    (3, "chebyshev2", "pi"),
    (5, "elliptic", "pi"),
    (5, "chebyshev2", "pi"),
]
_BAND_W2PI = 2.0 * math.pi


def _band_images(wz: float, f1: float, f2: float,
                 response: str) -> tuple[float, float]:
    """Band images (rad/s) of a prototype zero at Omega = ±wz, from the
    mapping solved for w — independent of the module's pole solver:

    bandpass:  (w² − w0²)/(B·w) = ±wz  ⇒  w² ∓ B·wz·w − w0² = 0
    bandstop:  B·w/(w0² − w²) = ±wz  ⇒  w² ± (B/wz)·w − w0² = 0
    """
    w1, w2 = _BAND_W2PI * f1, _BAND_W2PI * f2
    w0sq, bw = w1 * w2, w2 - w1
    if response == "bandpass":
        root = math.sqrt(bw * bw * wz * wz + 4.0 * w0sq)
        return ((bw * wz + root) / 2.0, (-bw * wz + root) / 2.0)
    root = math.sqrt(bw * bw / (wz * wz) + 4.0 * w0sq)
    return ((-bw / wz + root) / 2.0, (bw / wz + root) / 2.0)


def _normalized_proto(n: int, approx: str, topology: str) -> LCLadder:
    from filterbench.lc_elliptic import stopband_lc_ladder
    return stopband_lc_ladder(n, approx, "lowpass", 1.0,
                              1.0 / _BAND_W2PI, 0.5, 40.0,
                              topology=topology)


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
@pytest.mark.parametrize("n, approx, topo", BAND_PROTOS)
def test_stopband_band_ladder_composes_and_is_lossless(n, approx, topo,
                                                       resp):
    """The public synthesis passes its own composition gate, and an
    independent re-analysis confirms: unitarity (lossless), terminations
    carried through, every element positive (passive)."""
    from filterbench.lc_band import stopband_band_ladder
    lad = stopband_band_ladder(n, approx, R0, BF1, BF2, resp,
                               topology=topo)
    assert lad.order == 2 * n
    assert lad.band == (BF1, BF2)
    assert lad.cutoff_hz == pytest.approx(math.sqrt(BF1 * BF2), rel=1e-15)
    assert lad.r_source == R0 and lad.r_load == R0
    for el in lad.elements:
        assert el.value > 0.0
        if el.kind in ("LpCp_series", "LsCs_shunt"):
            assert el.value2 > 0.0
    fs = np.geomspace(BF1 / 50.0, BF2 * 50.0, 20001)
    s11, s21 = ladder_s_params(lad, fs)
    u = np.isfinite(s11) & np.isfinite(s21)
    assert u.sum() > 19000                      # not hiding behind masks
    dev = np.abs(np.abs(s11[u]) ** 2 + np.abs(s21[u]) ** 2 - 1.0)
    assert np.max(dev) < 1e-12


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
@pytest.mark.parametrize("n, approx, topo", BAND_PROTOS)
def test_stopband_band_structure(n, approx, topo, resp):
    """Element census: k resonator arms → 2·k composite resonators;
    plain arms → L-C pairs (BP) / single composites (BS).  π keeps tank
    composites, T keeps slc composites; order doubles."""
    from filterbench.lc_band import stopband_band_ladder
    proto = _normalized_proto(n, approx, topo)
    k = sum(1 for e in proto.elements
            if e.kind in ("LpCp_series", "LsCs_shunt"))
    assert k == (n - 1) // 2
    comp_kind = ("LpCp_series" if topo == "pi" else "LsCs_shunt")
    lad = stopband_band_ladder(n, approx, R0, BF1, BF2, resp,
                               topology=topo)
    kinds = [el.kind for el in lad.elements]
    assert kinds.count(comp_kind) == 2 * k      # Foster pair per resonator
    # exact alternation (π = shunt-first, T = series-first):
    #   BP:  (plain L-C pair)(resonator pair)... ending in a plain pair
    #   BS:  π: S (TT S)ᵏ      T: (T SS)ᵏ T
    plain_pi = ["L_shunt", "C_shunt"] if resp == "bandpass" \
        else ["LsCs_shunt"]
    plain_t = ["L_series", "C_series"] if resp == "bandpass" \
        else ["LpCp_series"]
    plain = plain_pi if topo == "pi" else plain_t
    res_pair = [comp_kind, comp_kind]
    if resp == "bandpass":
        assert kinds == (plain + res_pair) * k + plain
    else:
        if topo == "pi":
            assert kinds == plain + (res_pair + plain) * k
        else:
            assert kinds == (plain + res_pair) * k + plain
    assert lad.order == 2 * n
    # every composite rings at a positive frequency
    for el in lad.elements:
        if el.kind in ("LpCp_series", "LsCs_shunt"):
            assert el.value * el.value2 > 0.0


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
@pytest.mark.parametrize("n, approx, topo", BAND_PROTOS)
def test_band_images_are_the_transmission_zeros(n, approx, topo, resp):
    """Three independent legs: (i) the prototype dips deeply at ±w_z;
    (ii) the band ladder dips deeply at the mapping's images w±;
    (iii) the composite resonators ring at exactly those images."""
    from filterbench.lc_elliptic import stopband_target
    from filterbench.lc_band import stopband_band_ladder
    proto = _normalized_proto(n, approx, topo)
    tgt = stopband_target(n, approx, 0.5, 40.0)
    band = stopband_band_ladder(n, approx, R0, BF1, BF2, resp,
                                topology=topo)
    res = sorted(1.0 / math.sqrt(el.value * el.value2)
                 for el in band.elements
                 if el.kind in ("LpCp_series", "LsCs_shunt"))
    # bandstop's *plain*-arm composites ring at w0 by design (the module's
    # "every resonator resonates at f0" theorem for plain arms); the
    # resonator-arm images never land on w0 (strict interlacing p2 < w0 <
    # p1), so the w0 population is excluded from the image comparison.
    w0 = _BAND_W2PI * math.sqrt(BF1 * BF2)
    res_images = [r for r in res if abs(r / w0 - 1.0) > 1e-6]
    images = []
    # dip threshold: −80 dB.  The window minimum is floored by the zero's
    # quadratic rise away from the singularity (residue-dependent — the
    # exact image point is the engine's structural nan), measured worst
    # case 2.5e-10; a ladder *without* the resonator at the predicted
    # image shows the local stopband floor (≥1e-5) across the window, so
    # 1e-8 separates the two by ~40× / ~1000×.  The sharp assertion is
    # (iii) below.
    for wz in tgt.wz:
        wa, wb = _band_images(float(wz), BF1, BF2, resp)
        assert wa > 0.0 and wb > 0.0
        # (i) prototype dip at the zero itself
        win = np.linspace(wz * 0.995, wz * 1.005, 2001) / _BAND_W2PI
        _, s21 = ladder_s_params(proto, win)
        assert np.nanmin(np.abs(s21) ** 2) < 1e-8
        # (ii) band dip at the image
        fwin = np.linspace(wa * 0.995, wa * 1.005, 2001) / _BAND_W2PI
        _, s21 = ladder_s_params(band, fwin)
        assert np.nanmin(np.abs(s21) ** 2) < 1e-8
        fwin = np.linspace(wb * 0.995, wb * 1.005, 2001) / _BAND_W2PI
        _, s21 = ladder_s_params(band, fwin)
        assert np.nanmin(np.abs(s21) ** 2) < 1e-8
        images += [wa, wb]
    # (iii) resonator frequencies == image set (geometric symmetry:
    # the two images of one zero multiply to w0²)
    np.testing.assert_allclose(res_images, sorted(images), rtol=1e-9)
    for wz in tgt.wz:
        wa, wb = _band_images(float(wz), BF1, BF2, resp)
        assert wa * wb == pytest.approx(w0 * w0, rel=1e-12)


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
@pytest.mark.parametrize("n, approx, topo", BAND_PROTOS)
def test_band_edges_are_the_first_minus_points(n, approx, topo, resp):
    """f1/f2 land on the prototype's Omega = ±1 — the first −Rp (elliptic)
    / −Rs (Chebyshev-II) points, the same edge convention as the LP forms:
    G_T(edge) = 10^(−Rp/10) / 10^(−Rs/10).  Tolerance is in dB and sits
    above the n=5 solver's engine floor (~8e-8 dB measured on the
    Chebyshev-II targets) — still five-decimal-exact in dB."""
    from filterbench.lc_band import stopband_band_ladder
    lad = stopband_band_ladder(n, approx, R0, BF1, BF2, resp,
                               topology=topo)
    edge_db = -0.5 if approx == "elliptic" else -40.0
    for f in (BF1, BF2):
        _, s21 = ladder_s_params(lad, np.array([f]))
        g_db = 10.0 * math.log10(abs(s21[0]) ** 2)
        assert g_db == pytest.approx(edge_db, abs=1e-5)


def test_stopband_band_refusals():
    """Even n / order 1 / order ≥ 13 refuse through the elliptic module's
    honest structural / conditioning text; order 7 now synthesizes cleanly;
    bad response and reversed edges are ValueError."""
    from filterbench.lc_band import stopband_band_ladder, verify_stopband_band
    from filterbench.lc_elliptic import StopbandLCError
    with pytest.raises(StopbandLCError, match="even"):
        stopband_band_ladder(4, "elliptic", R0, BF1, BF2)
    with pytest.raises(StopbandLCError):
        stopband_band_ladder(1, "elliptic", R0, BF1, BF2)
    # Order 7 elliptic bandpass now succeeds and verifies cleanly
    lad7 = stopband_band_ladder(7, "elliptic", R0, BF1, BF2)
    f7 = np.geomspace(BF1 / 100.0, BF2 * 100.0, 2001)
    assert verify_stopband_band(lad7, f7, "elliptic", 0.5, 40.0) < 1e-6
    with pytest.raises(StopbandLCError, match="13"):
        stopband_band_ladder(13, "elliptic", R0, BF1, BF2)
    with pytest.raises(ValueError, match="bandpass/bandstop"):
        stopband_band_ladder(3, "elliptic", R0, BF1, BF2, "lowpass")
    with pytest.raises(ValueError, match="f1 < f2"):
        stopband_band_ladder(3, "elliptic", R0, BF2, BF1)


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
def test_stopband_band_dc_and_infinity_behavior(resp):
    """Bandstop passes DC and f→∞ (0 dB at both); bandpass blocks both
    (deep rejection outside the band)."""
    from filterbench.lc_band import stopband_band_ladder
    lad = stopband_band_ladder(3, "elliptic", R0, BF1, BF2, resp)
    if resp == "bandstop":
        for f in (BF1 / 1000.0, BF2 * 1000.0):
            _, s21 = ladder_s_params(lad, np.array([f]))
            assert 10.0 * math.log10(abs(s21[0]) ** 2) > -0.01
    else:
        for f in (BF1 / 1000.0, BF2 * 1000.0):
            _, s21 = ladder_s_params(lad, np.array([f]))
            assert 10.0 * math.log10(abs(s21[0]) ** 2) < -40.0


@pytest.mark.parametrize("resp", ["bandpass", "bandstop"])
@pytest.mark.parametrize("approx", ["elliptic", "chebyshev2"])
def test_verify_stopband_band_spec_and_tamper(resp, approx):
    """The public spec check (target formula composed with the mapping)
    passes on the synthesized ladder and fails loudly on a tampered one —
    the CLI's 'verified:' line is a real measurement, not a label."""
    from filterbench.lc_band import (BandTransformError, stopband_band_ladder,
                                   verify_stopband_band)
    lad = stopband_band_ladder(3, approx, R0, BF1, BF2, resp)
    f = np.geomspace(BF1 / 100.0, BF2 * 100.0, 3000)
    err = verify_stopband_band(lad, f, approx, 0.5, 40.0)
    assert err < 1e-5
    els = list(lad.elements)
    e = els[0]
    els[0] = LCElement(e.kind, e.value * 1.01, value2=e.value2)
    tampered = LCLadder(els, lad.r_source, lad.r_load, lad.cutoff_hz,
                        lad.order, lad.response, band=lad.band)
    with pytest.raises(BandTransformError):
        verify_stopband_band(tampered, f, approx, 0.5, 40.0)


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
    # element-kind check, hand a lowpass-labelled ladder an unsupported
    # part — plain BP/BS arms are L_series/C_shunt, resonant-arm
    # prototypes (elliptic/Cheb2 odd n) add LpCp_series/LsCs_shunt, but a
    # bare C_series/L_shunt prototype is neither and must be refused)
    fake = LCLadder([LCElement("C_series", 1e-9)], R0, R0, 1e3, 2, "lowpass")
    with pytest.raises(ValueError, match="band transform expects"):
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
    from filterbench.eseries import E_SERIES, round_ladder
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
    from filterbench.montecarlo import monte_carlo_gt, sensitivity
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
    from filterbench.lc import ladder_s_params
    s11, s21 = ladder_s_params(lossy, _sweep(n=400, bs_safe=True))
    pmax = float(np.max(np.abs(s11) ** 2 + np.abs(s21) ** 2))
    assert pmax <= 1.0 + 1e-9


def test_spice_netlist_band_topology(tmp_path):
    from filterbench.exports import write_spice_netlist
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
    from filterbench.exports import write_touchstone_s2p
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
    from filterbench.cli import _print_exports
    from filterbench.core import FilterSpec, FilterType, Approximation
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


@pytest.mark.parametrize("approx", ["butterworth", "chebyshev"])
@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_exact_pi_t_duality_all_band_classes(approx, n):
    """Exact π (shunt-1st) and T (series-1st) duals yield identical G_T(ω)
    across LP, HP, BP, and BS for both odd and even Butterworth / Chebyshev-I."""
    from filterbench.lc import lc_highpass, verify_butterworth
    from filterbench.lc_chebyshev import (
        chebyshev_highpass,
        chebyshev_lowpass,
        verify_chebyshev,
    )

    f_lh = np.geomspace(100.0, 20000.0, 220)
    f_band = _sweep(n=260)
    rp = 0.25

    if approx == "butterworth":
        lp_pi = lc_lowpass(n, R0, 1000.0, topology="pi")
        lp_t = lc_lowpass(n, R0, 1000.0, topology="t")
        hp_pi = lc_highpass(n, R0, 1000.0, topology="pi")
        hp_t = lc_highpass(n, R0, 1000.0, topology="t")
        bp_pi = butterworth_bandpass(n, R0, F1, F2, topology="pi")
        bp_t = butterworth_bandpass(n, R0, F1, F2, topology="t")
        bs_pi = butterworth_bandstop(n, R0, F1, F2, topology="pi")
        bs_t = butterworth_bandstop(n, R0, F1, F2, topology="t")

        assert lp_pi.elements[0].kind == "C_shunt" and lp_t.elements[0].kind == "L_series"
        assert hp_pi.elements[0].kind == "L_shunt" and hp_t.elements[0].kind == "C_series"
        assert bp_pi.elements[0].kind == "L_shunt" and bp_t.elements[0].kind == "L_series"
        assert bs_pi.elements[0].kind == "LsCs_shunt" and bs_t.elements[0].kind == "LpCp_series"

        assert verify_butterworth(lp_pi, f_lh) < 1e-10
        assert verify_butterworth(hp_pi, f_lh) < 1e-10
        assert verify_band(bp_pi, f_band, "butterworth") < 1e-9
        assert verify_band(bs_pi, f_band, "butterworth") < 1e-9
    else:
        lp_pi = chebyshev_lowpass(n, R0, rp, 1000.0, topology="pi")
        lp_t = chebyshev_lowpass(n, R0, rp, 1000.0, topology="t")
        hp_pi = chebyshev_highpass(n, R0, rp, 1000.0, topology="pi")
        hp_t = chebyshev_highpass(n, R0, rp, 1000.0, topology="t")
        bp_pi = chebyshev_bandpass(n, R0, rp, F1, F2, topology="pi")
        bp_t = chebyshev_bandpass(n, R0, rp, F1, F2, topology="t")
        bs_pi = chebyshev_bandstop(n, R0, rp, F1, F2, topology="pi")
        bs_t = chebyshev_bandstop(n, R0, rp, F1, F2, topology="t")

        if n % 2 == 0:
            # Dual inverts load impedance ratio around R0
            assert lp_pi.r_load < R0 < lp_t.r_load
            assert lp_pi.r_load * lp_t.r_load == pytest.approx(R0 * R0, rel=1e-12)
        else:
            assert lp_pi.r_load == pytest.approx(R0)
            assert lp_t.r_load == pytest.approx(R0)

        assert verify_chebyshev(lp_pi, f_lh, rp) < 1e-10
        assert verify_chebyshev(hp_pi, f_lh, rp) < 1e-10
        assert verify_band(bp_pi, f_band, "chebyshev1", rp_db=rp) < 1e-9
        assert verify_band(bs_pi, f_band, "chebyshev1", rp_db=rp) < 1e-9

    # Exact dual response match between π and T
    for pi_lad, t_lad, f_arr in (
        (lp_pi, lp_t, f_lh),
        (hp_pi, hp_t, f_lh),
        (bp_pi, bp_t, f_band),
        (bs_pi, bs_t, f_band),
    ):
        diff = float(np.max(np.abs(ladder_gt_db(pi_lad, f_arr) - ladder_gt_db(t_lad, f_arr))))
        assert diff < 1e-9, f"{approx} N={n} {pi_lad.response} dual diff={diff}"
