"""Verification for active-stage sensitivity + Monte-Carlo (roadmap #14).

Anchors are the *closed-form* sensitivities of the stage defining equations:
a metric that is a pure power product has exact log-sensitivities (e.g.
omega0 = 1/sqrt(R1·R2·C1·C2) -> -1/2 per element), so the central-difference
engine can be checked against algebra, not just against itself.  Also: seed
reproducibility, zero-tolerance identity, yield monotonicity in tolerance,
percentile bracketing, nested BandStopPair paths, and field subsetting.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.montecarlo import (
    monte_carlo_stage,
    stage_elements,
    stage_sensitivity,
)
from filterbench.topology import (
    SallenKeyLP,
    bandstop_pair,
    first_order_rc,
    mfb_bp,
    sallen_key_lp,
    svf,
)

W = 2 * np.pi * 1e3


# ---------------------------------------------------------------------------
# element extraction
# ---------------------------------------------------------------------------

def test_stage_elements_sk():
    sk = sallen_key_lp(W, 0.7071)
    paths = [p for p, _ in stage_elements(sk)]
    assert paths == ["R1", "R2", "C1", "C2"]     # K is held nominal, documented


def test_stage_elements_nested_bandstop():
    bs = bandstop_pair(W, 0.7071)
    paths = [p for p, _ in stage_elements(bs)]
    assert paths == ["section.R1", "section.R2", "section.C1", "section.C2"]


# ---------------------------------------------------------------------------
# analytic sensitivity anchors
# ---------------------------------------------------------------------------

def test_sk_lp_omega0_sensitivity_is_minus_half():
    """omega0 = 1/sqrt(R1 R2 C1 C2)  =>  d ln omega0 / d ln x = -1/2 for all."""
    sk = sallen_key_lp(W, 0.7071)
    s = stage_sensitivity(sk, "omega0")
    for p in ("R1", "R2", "C1", "C2"):
        assert s[p] == pytest.approx(-0.5, abs=1e-5)


def test_first_order_sensitivity_is_minus_one():
    rc = first_order_rc(W)
    s = stage_sensitivity(rc, "omega0")
    assert s["R"] == pytest.approx(-1.0, abs=1e-5)
    assert s["C"] == pytest.approx(-1.0, abs=1e-5)


def test_sv_sensitivity_analytic():
    """omega0 = sqrt(Rf/Rb)/(Rint·Cint):  +1/2 on Rf, -1/2 on Rb, -1 on the
    integrator R/C; Rin (input gain) and Rq (damping) do not touch omega0."""
    s = svf(W, 1.0)
    sens = stage_sensitivity(s, "omega0")
    assert sens["Rf"] == pytest.approx(0.5, abs=1e-5)
    assert sens["Rb"] == pytest.approx(-0.5, abs=1e-5)
    assert sens["Rint"] == pytest.approx(-1.0, abs=1e-5)
    assert sens["Cint"] == pytest.approx(-1.0, abs=1e-5)
    assert sens["Rin"] == pytest.approx(0.0, abs=1e-9)
    assert sens["Rq"] == pytest.approx(0.0, abs=1e-9)


def test_mfb_bp_sensitivity_invariants():
    """omega0 = sqrt((1/R1+1/R2)/(R3·C^2)):  S_R3 = -1/2, S_C = -1 exactly,
    and the two input-resistor sensitivities sum to -1/2 (the u = 1/R1+1/R2
    split depends on the synthesis ratios, their sum does not)."""
    bp = mfb_bp(2 * np.pi * 1e4, 2.0, gain=1.0)
    sens = stage_sensitivity(bp, "omega0")
    assert sens["R3"] == pytest.approx(-0.5, abs=1e-5)
    assert sens["C"] == pytest.approx(-1.0, abs=1e-5)
    assert sens["R1"] + sens["R2"] == pytest.approx(-0.5, abs=1e-5)
    # ratio split matches the synthesis: S_R1/S_R2 = R2/R1
    ratio = bp.R2 / bp.R1
    assert sens["R1"] / sens["R2"] == pytest.approx(ratio, rel=1e-4)


def test_q_sensitivity_differs_from_omega0():
    sk = sallen_key_lp(W, 5.0)          # high Q: K-sensitive
    s_om = stage_sensitivity(sk, "omega0")
    s_q = stage_sensitivity(sk, "q")
    assert s_om["R1"] == pytest.approx(-0.5, abs=1e-5)
    assert s_q["R1"] != pytest.approx(-0.5, abs=1e-2)


# ---------------------------------------------------------------------------
# Monte-Carlo behaviour
# ---------------------------------------------------------------------------

def test_zero_tolerance_is_identity():
    sk = sallen_key_lp(W, 0.7071)
    rep = monte_carlo_stage(sk, "omega0", 0.0, 1e12, tol_pct=0.0, n=50)
    assert np.all(rep.samples == rep.nominal)
    assert rep.yield_pct == 100.0


def test_seed_reproducibility():
    sk = sallen_key_lp(W, 0.7071)
    w = 2 * np.pi * 1e3
    a = monte_carlo_stage(sk, "omega0", 0.9 * w, 1.1 * w, tol_pct=5, n=100,
                          seed=42)
    b = monte_carlo_stage(sk, "omega0", 0.9 * w, 1.1 * w, tol_pct=5, n=100,
                          seed=42)
    c = monte_carlo_stage(sk, "omega0", 0.9 * w, 1.1 * w, tol_pct=5, n=100,
                          seed=43)
    assert np.array_equal(a.samples, b.samples)
    assert not np.array_equal(a.samples, c.samples)


def test_yield_monotone_in_tolerance():
    sk = sallen_key_lp(W, 0.7071)
    w = 2 * np.pi * 1e3
    yields = [monte_carlo_stage(sk, "q", 0.6, 0.8, tol_pct=t, n=400, seed=7).yield_pct
              for t in (1.0, 5.0, 20.0)]
    assert yields[0] >= yields[1] >= yields[2]
    assert yields[2] < yields[0]


def test_percentiles_bracket_and_order():
    sk = sallen_key_lp(W, 0.7071)
    w = 2 * np.pi * 1e3
    rep = monte_carlo_stage(sk, "omega0", 0.0, 1e12, tol_pct=5, n=500, seed=3)
    p = rep.percentiles()
    assert p["p5"] <= p["p50"] <= p["p95"]
    assert abs(p["p50"] - rep.nominal) / rep.nominal < 0.05


def test_gaussian_distribution_runs():
    sk = sallen_key_lp(W, 0.7071)
    w = 2 * np.pi * 1e3
    rep = monte_carlo_stage(sk, "omega0", 0.95 * w, 1.05 * w, tol_pct=3, n=300,
                            seed=11, distribution="gaussian")
    assert rep.distribution == "gaussian"
    assert 0.0 <= rep.yield_pct <= 100.0


def test_field_subset_restricts_perturbation():
    sk = sallen_key_lp(W, 0.7071)
    w = 2 * np.pi * 1e3
    rep = monte_carlo_stage(sk, "omega0", 0.0, 1e12, tol_pct=5, n=50, seed=5,
                            fields=["C1"])
    # with one cap perturbed ±5%, omega0 moves by ~2.5%: samples != nominal
    assert not np.all(rep.samples == rep.nominal)
    sens = stage_sensitivity(sk, "omega0")
    assert sens["R1"] == pytest.approx(-0.5, abs=1e-5)   # unchanged metric


def test_callable_metric():
    sk = sallen_key_lp(W, 0.7071)
    rep = monte_carlo_stage(sk, lambda s: s.omega0 / s.q, 0.5, 2.0,
                            tol_pct=2, n=50, seed=9)
    assert rep.metric == "<lambda>"
    assert rep.n == 50


def test_validation():
    sk = sallen_key_lp(W, 0.7071)
    with pytest.raises(ValueError):
        monte_carlo_stage(sk, "omega0", 1.0, 0.0)
    with pytest.raises(ValueError):
        monte_carlo_stage(sk, "omega0", 0.0, 1.0, tol_pct=-1)
    with pytest.raises(ValueError):
        monte_carlo_stage(sk, "omega0", 0.0, 1.0, n=0)
    with pytest.raises(ValueError):
        monte_carlo_stage(sk, "omega0", 0.0, 1.0, distribution="poisson")
    with pytest.raises(ValueError):
        monte_carlo_stage(sk, "omega0", 0.0, 1.0, fields=["R9"])
    with pytest.raises(ValueError):
        stage_sensitivity(sk, "omega0", rel_pert=0.0)
    with pytest.raises(ValueError):
        monte_carlo_stage(sk, "no_such_metric", 0.0, 1.0)


def test_nested_bandstop_mc_moves():
    bs = bandstop_pair(W, 0.7071)
    rep = monte_carlo_stage(bs, "omega0", 0.9 * W, 1.1 * W, tol_pct=5, n=200,
                            seed=2)
    assert 0.0 < rep.yield_pct < 100.0 or rep.yield_pct == 100.0
    assert not np.all(rep.samples == rep.nominal)


def test_summary_format():
    sk = sallen_key_lp(W, 0.7071)
    rep = monte_carlo_stage(sk, "omega0", 0.9 * W, 1.1 * W, tol_pct=5, n=100,
                            seed=1)
    s = rep.summary()
    assert "Monte-Carlo omega0" in s
    assert "yield" in s and "p5/p50/p95" in s


def test_stage_type_not_required_to_be_known():
    """A plain dataclass with R/C fields works (duck-typed elements)."""
    from dataclasses import dataclass

    @dataclass
    class Toy:
        R1: float
        C1: float
        K: float = 1.0

        @property
        def omega0(self):
            return 1.0 / np.sqrt(self.R1 * self.C1)

    toy = Toy(R1=1e3, C1=1e-9)
    assert [p for p, _ in stage_elements(toy)] == ["R1", "C1"]
    rep = monte_carlo_stage(toy, "omega0", 0.9e3, 1.1e3, tol_pct=5, n=100,
                            seed=4)
    assert rep.nominal == pytest.approx(1e3, rel=1e-12)   # 1/sqrt(R·C)
