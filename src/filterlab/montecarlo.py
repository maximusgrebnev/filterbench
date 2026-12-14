"""Element-tolerance sensitivity & Monte-Carlo yield for LC ladders.

A nominal design is a point in element space; real parts ship with a
tolerance (±5% E24, ±10% E12, …).  Two complementary views:

* :func:`sensitivity` — first-order (central-difference) response
  sensitivity to each element, in dB per 1% relative perturbation.  Cheap,
  linearised, good for "which element matters most".
* :func:`monte_carlo_gt` — full non-linear Monte-Carlo over the tolerance
  box: perturbed ladders are re-analysed with the *same* ABCD engine (no
  linearisation), giving percentile bands and, when limits are supplied,
  the yield fraction.

Verification anchors (tests/test_montecarlo.py): zero tolerance reproduces
the nominal curve exactly; fixed seeds are reproducible; percentiles bracket
the mean; yield shrinks monotonically with tolerance for fixed limits;
sensitivities vanish at DC (G_T is pinned at 0 dB there) and match
large-perturbation finite differences in the linear regime.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lc import LCLadder, LCElement, ladder_gt_db

__all__ = ["MonteCarloReport", "monte_carlo_gt", "sensitivity"]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _n_units(ladder: LCLadder) -> int:
    """Number of independently-toleranced physical parts.

    A composite resonant element (LpCp/LsCs) is two parts — its inductor
    and its capacitor are separate components with separate tolerances —
    so it counts twice.  For LP/HP ladders this equals len(elements).
    """
    return sum(2 if el.value2 else 1 for el in ladder.elements)


def _perturbed(ladder: LCLadder, factors: np.ndarray) -> LCLadder:
    """Apply multiplicative *factors* (one per physical part, in element
    order, L-then-C within a composite) to the ladder."""
    els = []
    i = 0
    for el in ladder.elements:
        if el.value2:
            els.append(LCElement(el.kind, float(el.value) * float(factors[i]),
                                 r_series=el.r_series,
                                 value2=float(el.value2) * float(factors[i + 1])))
            i += 2
        else:
            els.append(LCElement(el.kind, float(el.value) * float(factors[i]),
                                 r_series=el.r_series))
            i += 1
    return LCLadder(els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    band=ladder.band)


def _draw(rng: np.random.Generator, n_elem: int, tol_pct: float,
          distribution: str) -> np.ndarray:
    """Multiplicative perturbation factors in [1−t, 1+t] (uniform) or
    gaussian with σ = t/3 (documented: tails may exceed the tolerance)."""
    if not 0.0 <= tol_pct:
        raise ValueError("tol_pct must be >= 0")
    t = tol_pct / 100.0
    if t == 0.0:
        return np.ones(n_elem)
    if distribution == "uniform":
        return 1.0 + rng.uniform(-t, t, size=n_elem)
    if distribution == "gaussian":
        return 1.0 + rng.normal(0.0, t / 3.0, size=n_elem)
    raise ValueError(f"unknown distribution {distribution!r}")


# ---------------------------------------------------------------------------
# first-order sensitivity
# ---------------------------------------------------------------------------

def sensitivity(ladder: LCLadder, f_hz, rel_pert: float = 1e-3) -> np.ndarray:
    """∂G_T/∂(ln p) per physical part — dB change per *e-fold* part change.

    Central differences with relative step ``rel_pert`` (default 0.1%).
    Returns shape ``(n_units, len(f_hz))`` where *n_units* counts each
    composite resonator's L and C separately (element order, L first);
    for LP/HP ladders that is one row per element, exactly as before.
    Multiply by 0.01 for a per-1% reading (to first order).
    """
    f_hz = np.asarray(f_hz, dtype=float)
    n_units = _n_units(ladder)
    out = np.empty((n_units, len(f_hz)))
    row = 0
    for el in ladder.elements:
        for part in range(2 if el.value2 else 1):
            def _ladder(sign: float, _el=el, _part=part) -> LCLadder:
                els = []
                for e in ladder.elements:
                    if e is _el:
                        v, v2 = e.value, e.value2
                        if _part == 0:
                            v = e.value * (1.0 + sign)
                        else:
                            v2 = e.value2 * (1.0 + sign)
                        els.append(LCElement(e.kind, v, r_series=e.r_series,
                                             value2=v2))
                    else:
                        els.append(e)
                return LCLadder(els, ladder.r_source, ladder.r_load,
                                ladder.cutoff_hz, ladder.order,
                                ladder.response, band=ladder.band)
            up, dn = _ladder(rel_pert), _ladder(-rel_pert)
            d = (ladder_gt_db(up, f_hz) - ladder_gt_db(dn, f_hz)) / (2.0 * rel_pert)
            out[row] = d
            row += 1
    if not np.all(np.isfinite(out)):
        raise FloatingPointError("sensitivity produced non-finite values")
    return out


# ---------------------------------------------------------------------------
# Monte-Carlo
# ---------------------------------------------------------------------------

@dataclass
class MonteCarloReport:
    """Percentile bands of G_T over perturbed ladders (+ yield if limits)."""

    f_hz: np.ndarray
    gt_mean_db: np.ndarray
    gt_p05_db: np.ndarray
    gt_p95_db: np.ndarray
    gt_min_db: np.ndarray
    gt_max_db: np.ndarray
    n_samples: int
    tol_pct: float
    seed: int | None
    distribution: str
    # yield against ``limits`` (None when no limits were given)
    yield_frac: float | None
    limits: tuple | None


    def describe(self) -> str:
        lines = [f"Monte-Carlo: {self.n_samples} samples, "
                 f"±{self.tol_pct:g}% {self.distribution}, seed={self.seed}"]
        for f, m, lo, hi in zip(self.f_hz, self.gt_mean_db,
                                self.gt_p05_db, self.gt_p95_db):
            lines.append(f"  G_T({f:g} Hz): {m:8.3f} dB  "
                         f"[p05 {lo:8.3f} … p95 {hi:8.3f}]")
        if self.yield_frac is not None:
            lines.append(f"  yield vs limits: {100.0 * self.yield_frac:.1f} %")
        return "\n".join(lines)


def monte_carlo_gt(ladder: LCLadder, f_hz, tol_pct: float = 5.0, n: int = 200,
                   seed: int | None = None, distribution: str = "uniform",
                   limits: list[tuple[float, float | None, float | None]] | None = None,
                   ) -> MonteCarloReport:
    """Monte-Carlo the G_T of *ladder* under element tolerances.

    Parameters
    ----------
    tol_pct:
        Per-element tolerance in % (multiplicative, symmetric).
    n:
        Number of samples.
    seed:
        RNG seed — same seed ⇒ identical report (reproducibility).
    distribution:
        ``"uniform"`` (default) or ``"gaussian"`` (σ = tol/3).
    limits:
        Optional spec checks: each entry ``(f_eval_hz, min_db, max_db)``
        with either bound ``None`` for one-sided.  A sample passes when
        ``min_db ≤ G_T(f_eval) ≤ max_db`` for *every* entry; the yield is
        the passing fraction.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    f_hz = np.asarray(f_hz, dtype=float)
    rng = np.random.default_rng(seed)

    curves = np.empty((n, len(f_hz)))
    limit_fs = np.array([lim[0] for lim in (limits or [])], dtype=float)
    limit_vals = np.empty((n, len(limit_fs))) if len(limit_fs) else None

    for i in range(n):
        factors = _draw(rng, _n_units(ladder), tol_pct, distribution)
        pert = _perturbed(ladder, factors)
        if len(limit_fs):
            grid = np.concatenate((f_hz, limit_fs))
            gt = ladder_gt_db(pert, grid)
            curves[i] = gt[:len(f_hz)]
            limit_vals[i] = gt[len(f_hz):]
        else:
            curves[i] = ladder_gt_db(pert, f_hz)

    yield_frac = None
    if limits is not None:
        ok = np.ones(n, dtype=bool)
        for j, (_f, lo, hi) in enumerate(limits):
            col = limit_vals[:, j]
            if lo is not None:
                ok &= col >= lo
            if hi is not None:
                ok &= col <= hi
        yield_frac = float(np.mean(ok))

    return MonteCarloReport(
        f_hz=f_hz,
        gt_mean_db=curves.mean(axis=0),
        gt_p05_db=np.percentile(curves, 5, axis=0),
        gt_p95_db=np.percentile(curves, 95, axis=0),
        gt_min_db=curves.min(axis=0),
        gt_max_db=curves.max(axis=0),
        n_samples=n, tol_pct=tol_pct, seed=seed, distribution=distribution,
        yield_frac=yield_frac,
        limits=tuple(limits) if limits is not None else None,
    )
