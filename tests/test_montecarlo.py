"""Verification suite for sensitivity & Monte-Carlo tolerance analysis.

An Monte-Carlo that silently mis-samples would report fantasy yields, so
every statistical claim is pinned to a deterministic anchor:

* tol = 0 reproduces the nominal curve exactly (yield 1 against nominal
  limits);
* fixed seeds are bit-reproducible, different seeds differ;
* p05 ≤ mean ≤ p95 and min ≤ mean ≤ max pointwise;
* yield shrinks monotonically with tolerance for fixed limits (same seed);
* the mean curve converges to nominal as n grows;
* sensitivity vanishes at DC (G_T pinned at 0 dB regardless of elements),
  respects the ladder's mirror symmetry exactly, and matches
  large-perturbation finite differences in the linear regime.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.lc import LCLadder, LCElement, ladder_gt_db, lc_lowpass
from filterbench.montecarlo import monte_carlo_gt, sensitivity

FC = 1e3
R0 = 50.0


def _lad(n=5):
    return lc_lowpass(n, R0, FC)


# ---------------------------------------------------------------------------
# deterministic anchors
# ---------------------------------------------------------------------------

def test_zero_tolerance_reproduces_nominal_exactly():
    lad = _lad()
    f = np.geomspace(100.0, 1e4, 200)
    nominal = ladder_gt_db(lad, f)
    rep = monte_carlo_gt(lad, f, tol_pct=0.0, n=8, seed=1)
    assert np.allclose(rep.gt_mean_db, nominal, atol=0.0)
    assert np.allclose(rep.gt_min_db, nominal)
    assert np.allclose(rep.gt_max_db, nominal)
    # yield against a limit the nominal curve satisfies everywhere
    rep2 = monte_carlo_gt(lad, f, tol_pct=0.0, n=4, seed=2,
                          limits=[(FC, -3.6, None), (2 * FC, None, -20.0)])
    assert rep2.yield_frac == 1.0


def test_seed_reproducibility():
    lad = _lad()
    f = np.geomspace(100.0, 1e4, 120)
    a = monte_carlo_gt(lad, f, tol_pct=5.0, n=30, seed=12345)
    b = monte_carlo_gt(lad, f, tol_pct=5.0, n=30, seed=12345)
    c = monte_carlo_gt(lad, f, tol_pct=5.0, n=30, seed=999)
    assert np.array_equal(a.gt_mean_db, b.gt_mean_db)
    assert np.array_equal(a.gt_p05_db, b.gt_p05_db)
    assert not np.array_equal(a.gt_mean_db, c.gt_mean_db)


def test_percentiles_bracket_mean_and_min_max():
    lad = _lad()
    f = np.geomspace(100.0, 1e4, 150)
    rep = monte_carlo_gt(lad, f, tol_pct=8.0, n=200, seed=7)
    assert np.all(rep.gt_min_db <= rep.gt_p05_db + 1e-12)
    assert np.all(rep.gt_p05_db <= rep.gt_mean_db + 1e-12)
    assert np.all(rep.gt_mean_db <= rep.gt_p95_db + 1e-12)
    assert np.all(rep.gt_p95_db <= rep.gt_max_db + 1e-12)


def test_yield_shrinks_monotonically_with_tolerance():
    lad = _lad()
    f = np.geomspace(100.0, 1e4, 100)
    limits = [(FC, -3.35, -2.85), (2 * FC, None, -25.0)]
    yields = [monte_carlo_gt(lad, f, tol_pct=t, n=300, seed=42,
                             limits=limits).yield_frac
              for t in (1.0, 3.0, 10.0)]
    assert yields[0] >= yields[1] >= yields[2]
    assert yields[2] < yields[0]          # tolerance genuinely costs yield
    assert 0.0 < yields[2]                # ...but not to zero for this spec


def test_mean_converges_to_nominal():
    lad = _lad()
    f = np.array([FC])
    nominal = ladder_gt_db(lad, f)[0]
    rep = monte_carlo_gt(lad, f, tol_pct=2.0, n=600, seed=3)
    # spread at fc is ~0.1 dB; the mean of 600 samples must sit close
    assert abs(rep.gt_mean_db[0] - nominal) < 0.05


def test_gaussian_vs_uniform_spread():
    """Uniform U(±tol) has std tol/√3; gaussian uses σ = tol/3 (the
    '3σ = tolerance' convention) — so the uniform box is the wider spread
    (√3× larger std).  Both must produce finite, different bands."""
    lad = _lad()
    f = np.array([FC])
    u = monte_carlo_gt(lad, f, tol_pct=5.0, n=400, seed=11,
                       distribution="uniform")
    g = monte_carlo_gt(lad, f, tol_pct=5.0, n=400, seed=11,
                       distribution="gaussian")
    assert np.all(np.isfinite(u.gt_mean_db)) and np.all(np.isfinite(g.gt_mean_db))
    u_spread = u.gt_max_db[0] - u.gt_min_db[0]
    g_spread = g.gt_max_db[0] - g.gt_min_db[0]
    assert u_spread > g_spread


def test_rejects_bad_inputs():
    lad = _lad()
    with pytest.raises(ValueError):
        monte_carlo_gt(lad, np.array([FC]), tol_pct=-1.0)
    with pytest.raises(ValueError):
        monte_carlo_gt(lad, np.array([FC]), n=0)
    with pytest.raises(ValueError):
        monte_carlo_gt(lad, np.array([FC]), distribution="poisson")


# ---------------------------------------------------------------------------
# sensitivity
# ---------------------------------------------------------------------------

def test_sensitivity_vanishes_at_dc():
    """G_T(0) = 0 dB for any element values — sensitivity must be ~0."""
    lad = _lad()
    s = sensitivity(lad, np.array([1e-6]))
    assert np.all(np.abs(s) < 1e-6)


def test_sensitivity_respects_ladder_symmetry():
    """A symmetric g-ladder (g_k = g_{N+1−k}) must have identical
    sensitivities for mirror elements — exact, not approximate."""
    for n in (3, 5, 7):
        lad = _lad(n)
        f = np.geomspace(0.3 * FC, 3 * FC, 40)
        s = sensitivity(lad, f)
        for k in range(n):
            # mirror ladders are exact reverses → identical G_T; the only
            # difference is FP rounding from the reversed product order,
            # amplified by the finite-difference divisor — 1e-9 is still
            # ~7 orders below any meaningful sensitivity difference.
            assert np.allclose(s[k], s[n - 1 - k], rtol=1e-9, atol=1e-9), \
                (n, k)


def test_sensitivity_matches_large_perturbation_in_linear_regime():
    lad = _lad(3)
    f = np.array([300.0, FC, 3 * FC])
    s = sensitivity(lad, f, rel_pert=1e-3)
    for k in range(len(lad.elements)):
        el = lad.elements[k]
        expect_s = s[k]
        for sign in (+1, -1):
            els_pert = list(lad.elements)          # fresh list — no aliasing
            els_pert[k] = LCElement(el.kind, el.value * (1.0 + sign * 0.01),
                                    r_series=el.r_series)
            pert = LCLadder(els_pert, lad.r_source, lad.r_load, lad.cutoff_hz,
                            lad.order, lad.response)
            # first-order prediction for a 1% change: sign·0.01·s (dB per
            # e-fold → per-1% ≈ s/100); allow curvature of the true response
            actual = ladder_gt_db(pert, f) - ladder_gt_db(lad, f)
            assert np.allclose(actual, sign * 0.01 * expect_s, atol=0.02), (k, sign)


def test_sensitivity_order_of_magnitude_sane():
    """A 1% element change must move G_T by a small, believable amount."""
    lad = _lad(5)
    f = np.geomspace(0.5 * FC, 2 * FC, 50)
    s = sensitivity(lad, f)
    per_pct = np.abs(s) / 100.0          # dB per 1%
    assert np.max(per_pct) < 1.0         # no element is hyper-critical
    assert np.max(per_pct) > 1e-4        # ...and none is inert


def test_sensitivity_on_lossy_ladder():
    """Finite-Q ladders (series R carried) sensitize without breaking."""
    from filterbench.lc import with_coil_q
    lad = with_coil_q(_lad(3), q=100.0)
    s = sensitivity(lad, np.array([FC]))
    assert s.shape == (3, 1)
    assert np.all(np.isfinite(s))


def test_batched_monte_carlo_matches_scalar_reference_elliptic_parasitics():
    """Vectorized 2D batched ABCD Monte Carlo matches scalar per-trial evaluation to <1e-12 dB."""
    from filterbench.lc import with_component_q, with_parasitics
    from filterbench.lc_elliptic import stopband_lc_ladder
    from filterbench.montecarlo import _draw, _n_units, _perturbed

    base = stopband_lc_ladder(7, "elliptic", "lowpass", 50.0, 58e6, rp_db=0.08, rs_db=50.0, topology="pi")
    lad = with_parasitics(
        with_component_q(base, q_coil=130.0, q_cap=300.0, freq_dependent=True),
        dcr_ohm=0.02, srf_hz=500e6, esl_h=50e-12,
    )
    f = np.geomspace(10e6, 150e6, 61)
    rep = monte_carlo_gt(lad, f, tol_pct=5.0, n=40, seed=77, distribution="gaussian")

    rng = np.random.default_rng(77)
    n_u = _n_units(lad)
    ref = np.empty((40, len(f)))
    for i in range(40):
        fac = _draw(rng, n_u, 5.0, "gaussian")
        ref[i] = ladder_gt_db(_perturbed(lad, fac), f)

    assert np.allclose(rep.gt_mean_db, ref.mean(axis=0), atol=1e-12, rtol=0.0)
    assert np.allclose(rep.gt_p05_db, np.percentile(ref, 5, axis=0), atol=1e-12, rtol=0.0)
    assert np.allclose(rep.gt_p95_db, np.percentile(ref, 95, axis=0), atol=1e-12, rtol=0.0)
