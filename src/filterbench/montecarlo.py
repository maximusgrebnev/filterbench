"""Element-tolerance sensitivity & Monte-Carlo yield for LC ladders.

A nominal design is a point in element space; real parts ship with a
tolerance (±5% E24, ±10% E12, …).  Two complementary views:

* :func:`sensitivity` — first-order (central-difference) response
  sensitivity to each element, ``∂G_T/∂(ln p)`` in dB per e-fold relative
  perturbation (multiply by 0.01 for dB per 1%).  Cheap, linearised, good
  for "which element matters most".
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

from dataclasses import dataclass, replace as _dc_replace
import math

import numpy as np

from .lc import LCLadder, LCElement, _element_zy, ladder_gt_db

__all__ = ["MonteCarloReport", "monte_carlo_gt", "sensitivity",
           "stage_elements", "stage_sensitivity", "StageMonteCarloReport",
           "monte_carlo_stage"]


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
            els.append(_dc_replace(
                el,
                value=float(el.value) * float(factors[i]),
                value2=float(el.value2) * float(factors[i + 1]),
            ))
            i += 2
        else:
            els.append(_dc_replace(el, value=float(el.value) * float(factors[i])))
            i += 1
    return _dc_replace(ladder, elements=els)


def _draw(rng: np.random.Generator, n_elem: int, tol_pct: float,
          distribution: str) -> np.ndarray:
    """Multiplicative perturbation factors in [1−t, 1+t] (uniform) or
    gaussian with σ = t/3 truncated strictly positive (> 1e-6)."""
    if not (math.isfinite(tol_pct) and 0.0 <= tol_pct < 100.0):
        raise ValueError(
            f"tol_pct must be finite and in [0, 100) (got {tol_pct})")
    t = tol_pct / 100.0
    if t == 0.0:
        return np.ones(n_elem)
    if distribution == "uniform":
        return 1.0 + rng.uniform(-t, t, size=n_elem)
    if distribution == "gaussian":
        out = 1.0 + rng.normal(0.0, t / 3.0, size=n_elem)
        # Keep physical passive values strictly positive on rare >3σ tails.
        bad = out <= 1e-6
        while np.any(bad):
            out[bad] = 1.0 + rng.normal(0.0, t / 3.0, size=int(np.sum(bad)))
            bad = out <= 1e-6
        return out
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
    if not (math.isfinite(rel_pert) and 0.0 < rel_pert < 1.0):
        raise ValueError(f"rel_pert must be finite and in (0, 1) (got {rel_pert})")
    f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
    n_units = _n_units(ladder)
    out = np.empty((n_units, len(f_hz)))
    row = 0
    for idx, el in enumerate(ladder.elements):
        for part in range(2 if el.value2 else 1):
            def _ladder(sign: float, _idx=idx, _part=part) -> LCLadder:
                els = list(ladder.elements)
                e = els[_idx]
                if _part == 0:
                    els[_idx] = _dc_replace(e, value=e.value * (1.0 + sign))
                else:
                    els[_idx] = _dc_replace(e, value2=e.value2 * (1.0 + sign))
                return _dc_replace(ladder, elements=els)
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


def _batched_ladder_gt_db(
    ladder: LCLadder,
    factors_batch: np.ndarray,
    s_row: np.ndarray,
    abs_s_row: np.ndarray | None,
) -> np.ndarray:
    """Evaluate transducer gain G_T (dB) over a batch of perturbed ladders in vectorized 2D NumPy.

    ``factors_batch`` has shape ``(B, n_units)``; ``s_row`` has shape ``(1, M)``.
    Returns shape ``(B, M)`` matching ``ladder_gt_db(_perturbed(ladder, f), grid)``.
    """
    b_sz = factors_batch.shape[0]
    m_sz = s_row.shape[1]
    a = np.ones((b_sz, m_sz), dtype=complex)
    b = np.zeros((b_sz, m_sz), dtype=complex)
    c = np.zeros((b_sz, m_sz), dtype=complex)
    d = np.ones((b_sz, m_sz), dtype=complex)
    rs, rl = float(ladder.r_source), float(ladder.r_load)
    col = 0
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for el in ladder.elements:
            if el.value2:
                v1 = float(el.value) * factors_batch[:, col : col + 1]
                v2 = float(el.value2) * factors_batch[:, col + 1 : col + 2]
                col += 2
            else:
                v1 = float(el.value) * factors_batch[:, col : col + 1]
                v2 = None
                col += 1
            is_ser, zy = _element_zy(el, s_row, abs_s_row, v1=v1, v2=v2)
            if is_ser:
                b += a * zy
                d += c * zy
            else:
                a += b * zy
                c += d * zy
        denom = (a + rs * c) + (b + rs * d) / rl
        h = 1.0 / denom
        gt = (4.0 * rs / rl) * (h.real * h.real + h.imag * h.imag)
        return 10.0 * np.log10(np.maximum(gt, 1e-300))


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
    f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
    rng = np.random.default_rng(seed)

    n_f = len(f_hz)
    curves = np.empty((n, n_f))
    limit_fs = np.array([lim[0] for lim in (limits or [])], dtype=float)
    limit_vals = np.empty((n, len(limit_fs))) if len(limit_fs) else None

    grid = np.concatenate((f_hz, limit_fs)) if len(limit_fs) else f_hz
    s_row = (2j * np.pi * grid)[None, :]
    abs_s_row = np.abs(s_row) if any(el.q_freq_dependent for el in ladder.elements) else None
    n_units = _n_units(ladder)

    chunk_size = 256
    for start in range(0, n, chunk_size):
        stop = min(start + chunk_size, n)
        b_sz = stop - start
        # Preserve exact per-sample RNG draw sequence for bit-reproducible seeds
        factors_batch = np.empty((b_sz, n_units), dtype=float)
        for k in range(b_sz):
            factors_batch[k] = _draw(rng, n_units, tol_pct, distribution)
        gt_batch = _batched_ladder_gt_db(ladder, factors_batch, s_row, abs_s_row)
        if len(limit_fs):
            curves[start:stop] = gt_batch[:, :n_f]
            limit_vals[start:stop] = gt_batch[:, n_f:]
        else:
            curves[start:stop] = gt_batch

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


# ---------------------------------------------------------------------------
# active stages: sensitivity + Monte-Carlo
# ---------------------------------------------------------------------------
#
# The stage dataclasses in topology.py expose their passive components as
# R*/C* fields and derive omega0 / Q / gains from them, so a perturbed stage
# is just ``dataclasses.replace`` away and the metric (omega0, q, …) falls out
# of the same defining equations the synthesis was verified against.  The
# stage *gain* K of the Sallen-Key / MFB-LP sections is held at its nominal
# value: it is an amplifier / feedback-ratio parameter, and treating it as
# exact models passive-part tolerance with a trimmed gain network.  Pass
# ``fields=`` to perturb a subset (or to include K explicitly).

def stage_elements(stage) -> list[tuple[str, float]]:
    """``(dotted field path, value)`` for every passive R*/C* field of *stage*,
    recursing into nested dataclass fields (e.g. ``BandStopPair.section``)."""
    import dataclasses as _dc

    out: list[tuple[str, float]] = []

    def _walk(obj, prefix: str):
        for f in _dc.fields(obj):
            val = getattr(obj, f.name)
            path = f"{prefix}{f.name}"
            if _dc.is_dataclass(val) and not isinstance(val, type):
                _walk(val, path + ".")
            elif (f.name[:1].upper() in ("R", "C")
                  and isinstance(val, (int, float, np.floating))
                  and not isinstance(val, bool)
                  and float(val) != 0.0):
                # case-insensitive on purpose: the Akerberg-Mossberg Miller
                # pair uses the literature's lowercase r/r1/r2 (Raut & Swamy
                # Fig. 8.29); skip unused 0.0 placeholders (e.g. GainStage)
                out.append((path, float(val)))

    _walk(stage, "")
    return out


def _replace_field(stage, path: str, value: float):
    import dataclasses as _dc
    head, _, rest = path.partition(".")
    if rest:
        inner = getattr(stage, head)
        return _dc.replace(stage, **{head: _replace_field(inner, rest, value)})
    return _dc.replace(stage, **{head: value})


def _resolve_metric(stage, metric, *, context: str = "nominal"):
    if callable(metric):
        val = float(metric(stage))
        if not np.isfinite(val):
            raise ValueError(f"metric is not finite at the {context} design")
        return val
    name = str(metric)
    if not hasattr(stage, name):
        raise ValueError(f"stage has no metric {name!r}")
    val = getattr(stage, name)
    if not np.isfinite(val):
        raise ValueError(f"metric {name!r} is not finite at the {context} design")
    return float(val)


def stage_sensitivity(stage, metric, rel_pert: float = 1e-3) -> dict[str, float]:
    """Dimensionless Bode sensitivity ∂(ln metric)/∂(ln x) per passive element.

    Central differences with relative step ``rel_pert``:
    ``(metric(x*(1+d)) - metric(x*(1-d))) / (2*d*metric(x))``.
    For closed-form metrics the analytic value is exact: e.g. a Sallen-Key LP
    with omega0 = 1/sqrt(R1·R2·C1·C2) has sensitivity -1/2 to every R and C.
    """
    if not (math.isfinite(rel_pert) and 0.0 < rel_pert < 1.0):
        raise ValueError(f"rel_pert must be finite and in (0, 1) (got {rel_pert})")
    base = _resolve_metric(stage, metric, context="nominal")
    if base == 0.0:
        raise ValueError("nominal metric is zero; relative sensitivity undefined")
    out: dict[str, float] = {}
    for path, val in stage_elements(stage):
        up = _resolve_metric(_replace_field(stage, path, val * (1 + rel_pert)),
                             metric, context=f"perturbed {path}")
        dn = _resolve_metric(_replace_field(stage, path, val * (1 - rel_pert)),
                             metric, context=f"perturbed {path}")
        out[path] = (up - dn) / (2.0 * rel_pert * base)
    if not all(np.isfinite(v) for v in out.values()):
        raise FloatingPointError("stage sensitivity produced non-finite values")
    return out


@dataclass
class StageMonteCarloReport:
    metric: str
    nominal: float
    samples: np.ndarray
    lo: float
    hi: float
    yield_pct: float
    tol_pct: float
    distribution: str
    n: int

    def percentiles(self) -> dict[str, float]:
        q = np.percentile(self.samples, [5, 50, 95])
        return {"p5": float(q[0]), "p50": float(q[1]), "p95": float(q[2])}

    def summary(self) -> str:
        p = self.percentiles()
        return (f"Monte-Carlo {self.metric}: nominal {self.nominal:.6g}, "
                f"yield {self.yield_pct:.1f}% within [{self.lo:g}, {self.hi:g}] "
                f"at {self.tol_pct:g}% {self.distribution} "
                f"(n={self.n}; p5/p50/p95 = {p['p5']:.6g} / {p['p50']:.6g} / "
                f"{p['p95']:.6g})")


def monte_carlo_stage(stage, metric, lo: float, hi: float, tol_pct: float = 5.0,
                      n: int = 200, seed: int | None = None,
                      distribution: str = "uniform",
                      fields: list[str] | None = None) -> StageMonteCarloReport:
    """Yield study of an active stage: perturb its passive R/C fields by
    ``tol_pct`` percent (uniform ±t, or gaussian σ = t/3 — tails may exceed the
    tolerance, as documented for the LC study), evaluate ``metric`` (a callable
    or a stage attribute name such as ``"omega0"`` / ``"q"``), and report the
    fraction landing in ``[lo, hi]``.

    ``fields`` restricts the perturbation to a subset of
    :func:`stage_elements` paths (e.g. ``["C1"]``); ``None`` perturbs all.
    """
    if not (math.isfinite(tol_pct) and 0.0 <= tol_pct < 100.0):
        raise ValueError(f"tol_pct must be finite and in [0, 100) (got {tol_pct})")
    if n < 1:
        raise ValueError("n must be >= 1")
    if not lo <= hi:
        raise ValueError("lo must be <= hi")
    if distribution not in ("uniform", "gaussian"):
        raise ValueError(f"unknown distribution {distribution!r}")

    elem_map = dict(stage_elements(stage))
    paths = list(elem_map.keys())
    if fields is not None:
        unknown = [f for f in fields if f not in elem_map]
        if unknown:
            raise ValueError(f"unknown element fields: {unknown}")
        paths = list(fields)

    rng = np.random.default_rng(seed)
    metric_name = metric if isinstance(metric, str) else getattr(
        metric, "__name__", "metric")
    nominal = _resolve_metric(stage, metric, context="nominal")
    samples = np.empty(n)
    for i in range(n):
        factors = _draw(rng, len(paths), tol_pct, distribution)
        st = stage
        for path, factor in zip(paths, factors):
            st = _replace_field(st, path, elem_map[path] * float(factor))
        samples[i] = _resolve_metric(st, metric, context=f"sample {i}")
    yield_pct = float(np.mean((samples >= lo) & (samples <= hi)) * 100.0)
    return StageMonteCarloReport(
        metric=metric_name, nominal=nominal, samples=samples, lo=lo, hi=hi,
        yield_pct=yield_pct, tol_pct=tol_pct, distribution=distribution, n=n)
