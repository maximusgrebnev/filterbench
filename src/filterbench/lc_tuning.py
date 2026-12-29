"""Phase-3 RF LC Ladder Optimizers: Sequence Zeros & Discrete E-Series Fit.

Provides two production RF tuning tools for *Sequence Zeros* and
*Discrete E-Series Fit* workflows:

1. **Sequence Zeros Optimizer** (:func:`sequence_zeros_analyze`):
   Evaluates all realizable transmission-zero tank orderings (``k!`` permutations
   for odd-order Elliptic & Chebyshev-II ladders, ``N = 3, 5, 7, 9, 11``) using
   exact Darlington extraction (:func:`~filterbench.lc_elliptic.stopband_lc_ladder`),
   ranking every verified ladder by inductor spread, capacitor spread, combined
   component spread, and optional finite-Q passband insertion loss.

2. **Discrete Fit Optimizer** (:func:`discrete_fit_optimize`):
   Locks standard IEC 60063 E-series inductors (``E6..E96``) and re-tunes all
   capacitors — first analytically restoring exact notch / resonator frequencies,
   then running bounded passband + return-loss optimization (and optional discrete
   E-series neighborhood coordinate search when capacitors are also quantized) —
   to recover passband flatness, cutoff accuracy, and return loss.
"""
from __future__ import annotations

from dataclasses import dataclass, replace as _dc_replace
import itertools
import math

import numpy as np
from scipy.optimize import minimize

from .eseries import E_SERIES, nearest, round_ladder
from .lc import LCElement, LCLadder, ladder_gt_db, ladder_s_params, with_component_q, with_parasitics
from .lc_band import band_transform
from .lc_coupled import to_balanced_ladder
from .lc_elliptic import StopbandLCError, stopband_lc_ladder

__all__ = [
    "ZeroSequenceCandidate",
    "SequenceZerosReport",
    "DiscreteFitReport",
    "sequence_zeros_analyze",
    "discrete_fit_optimize",
]

_W2PI = 2.0 * math.pi


# ---------------------------------------------------------------------------
# 1. Sequence Zeros Permutation Optimizer (Elliptic / Chebyshev-II odd N)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ZeroSequenceCandidate:
    """One verified transmission-zero ordering of an Elliptic / Cheb-II LC ladder."""

    zero_order: tuple[int, ...]
    notch_freqs_hz: tuple[float, ...]
    ladder: LCLadder
    l_spread: float
    c_spread: float
    combined_spread: float
    edge_loss_db: float
    worst_pb_s11_db: float

    @property
    def label(self) -> str:
        return "(" + ", ".join(str(i) for i in self.zero_order) + ")"


@dataclass(frozen=True)
class SequenceZerosReport:
    """Ranked permutation analysis returned by :func:`sequence_zeros_analyze`."""

    approx: str
    ftype: str
    order: int
    topology: str
    score_by: str
    n_total_perms: int
    candidates: tuple[ZeroSequenceCandidate, ...]

    @property
    def best(self) -> ZeroSequenceCandidate:
        return self.candidates[0]

    def describe(self) -> str:
        lines = [
            f"Sequence Zeros — {self.approx} {self.ftype} N={self.order} ({self.topology}, "
            f"{len(self.candidates)}/{self.n_total_perms} realizable permutations, ranked by {self.score_by}):"
        ]
        for rank, c in enumerate(self.candidates, start=1):
            notches = ", ".join(f"{f / 1e6:.3g}M" if f >= 1e6 else (f"{f / 1e3:.3g}k" if f >= 1e3 else f"{f:.3g}") for f in c.notch_freqs_hz)
            lines.append(
                f"  #{rank:2d} seq={c.label:14s} L-spread={c.l_spread:6.2f}x  "
                f"C-spread={c.c_spread:6.2f}x  IL@edge={c.edge_loss_db:6.2f} dB  "
                f"S11_pb={c.worst_pb_s11_db:6.1f} dB  notches=[{notches}]"
            )
        return "\n".join(lines)


def _component_spreads(lad: LCLadder) -> tuple[float, float]:
    ls: list[float] = []
    cs: list[float] = []
    for el in lad.elements:
        if el.kind in ("LpCp_series", "LsCs_shunt"):
            ls.append(el.value)
            cs.append(el.value2)
        elif el.kind.startswith("L"):
            ls.append(el.value)
        else:
            cs.append(el.value)
    l_sp = (max(ls) / min(ls)) if len(ls) >= 2 else 1.0
    c_sp = (max(cs) / min(cs)) if len(cs) >= 2 else 1.0
    return float(l_sp), float(c_sp)


def _is_chebyshev2(lad: LCLadder) -> bool:
    """True when *lad* is a Chebyshev Type-II filter (cutoff/band = -Rs stopband edge)."""
    ap = (getattr(lad, "approx", None) or "").lower().replace("-", "").replace("_", "").replace(" ", "")
    return ap in ("chebyshev2", "chebyshevii", "cheb2")


def _lossless_ladder(lad: LCLadder) -> LCLadder:
    """Return a lossless, parasitic-free copy of *lad* for nominal -3 dB edge location."""
    els = [
        _dc_replace(
            el,
            r_series=0.0,
            r_esr=0.0,
            q_coil=None,
            q_cap=None,
            q_freq_dependent=False,
            dcr_ohm=0.0,
            srf_hz=None,
            esl_h=0.0,
        )
        for el in lad.elements
    ]
    return _dc_replace(lad, elements=els)


def _bisect_crossing(lad: LCLadder, f_a: float, f_b: float, target_db: float = -3.010299956639814) -> float | None:
    """Locate the crossing of *target_db* on ``[f_a, f_b]`` walking from ``f_a`` toward ``f_b``."""
    grid = np.geomspace(f_a, f_b, 257) if (f_a > 0.0 and f_b > 0.0) else np.linspace(f_a, f_b, 257)
    vals = ladder_gt_db(lad, grid)
    lo = hi = None
    g_lo = 0.0
    for i in range(len(grid) - 1):
        v0, v1 = float(vals[i]), float(vals[i + 1])
        if not (math.isfinite(v0) and math.isfinite(v1)):
            continue
        if (v0 <= target_db <= v1) or (v1 <= target_db <= v0):
            lo, hi = float(grid[i]), float(grid[i + 1])
            g_lo = v0
            break
    if lo is None or hi is None:
        return None
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        g_mid = float(ladder_gt_db(lad, np.array([mid]))[0])
        if (g_lo <= target_db) == (g_mid <= target_db):
            lo, g_lo = mid, g_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _passband_grid(lad: LCLadder, n_pts: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f_pass, f_edge)`` probes for passband return-loss and edge-loss evaluation.

    For Chebyshev Type-II ladders, ``cutoff_hz`` / ``band`` is the ``-Rs`` stopband
    edge rather than the passband edge; locates the true lossless ``-3.01 dB``
    passband edge(s) so passband ``|S11|`` and ``|ΔS21|`` measure the actual
    passband rather than the stopband skirt.
    """
    cheb2 = _is_chebyshev2(lad)
    nom = _lossless_ladder(lad) if cheb2 else lad

    if lad.is_band and lad.band is not None:
        f1, f2 = lad.band
        f0 = math.sqrt(f1 * f2)
        if lad.response == "bandpass":
            pb1, pb2 = f1, f2
            if cheb2:
                c1 = _bisect_crossing(nom, f1, f0)
                c2 = _bisect_crossing(nom, f2, f0)
                if c1 is not None and c2 is not None and c1 < c2:
                    pb1, pb2 = c1, c2
            bw = pb2 - pb1
            margin = 0.08 if cheb2 else 0.03
            lo = pb1 + margin * bw
            hi = pb2 - margin * bw
            f_pb = np.linspace(lo, hi, n_pts)
            f_edge = np.array([pb1, pb2], dtype=float)
        else:
            pb1, pb2 = f1, f2
            if cheb2:
                c1 = _bisect_crossing(nom, f1, f1 / 32.0)
                c2 = _bisect_crossing(nom, f2, f2 * 32.0)
                if c1 is not None and c2 is not None:
                    pb1, pb2 = c1, c2
            scale = 0.90 if cheb2 else 0.96
            f_pb = np.concatenate([
                np.geomspace(pb1 / 6.0, pb1 * scale, n_pts // 2),
                np.geomspace(pb2 / scale, pb2 * 6.0, n_pts // 2),
            ])
            f_edge = np.array([pb1, pb2], dtype=float)
    elif lad.response == "highpass":
        fc = lad.cutoff_hz
        pb_edge = fc
        if cheb2:
            c = _bisect_crossing(nom, fc, fc * 32.0)
            if c is not None:
                pb_edge = c
        mult = 1.12 if cheb2 else 1.03
        f_pb = np.geomspace(pb_edge * mult, pb_edge * 8.0, n_pts)
        f_edge = np.array([pb_edge], dtype=float)
    else:
        fc = lad.cutoff_hz
        pb_edge = fc
        if cheb2:
            c = _bisect_crossing(nom, fc, fc / 32.0)
            if c is not None:
                pb_edge = c
        mult = 0.88 if cheb2 else 0.97
        f_pb = np.geomspace(pb_edge / 8.0, pb_edge * mult, n_pts)
        f_edge = np.array([pb_edge], dtype=float)
    return f_pb, f_edge


def sequence_zeros_analyze(
    n: int,
    approx: str,
    ftype: str,
    r0: float,
    fc_hz: float,
    *,
    r_load: float | None = None,
    cutoff2_hz: float | None = None,
    rp_db: float = 0.5,
    rs_db: float = 40.0,
    topology: str = "pi",
    balanced: bool = False,
    q_coil: float | None = None,
    q_cap: float | None = None,
    q_const: bool = True,
    dcr_ohm: float = 0.0,
    srf_hz: float | None = None,
    esl_h: float = 0.0,
    score_by: str = "spread",
) -> SequenceZerosReport:
    """Evaluate all realizable transmission-zero permutations of an odd-N Elliptic / Cheb-II ladder.

    ``score_by`` chooses the ranking criterion:
    ``"spread"`` (combined ``L_spread * C_spread``, default), ``"l_spread"``,
    ``"c_spread"``, or ``"loss"`` (minimum finite-Q insertion loss at cutoff edge).
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or int(n) < 3 or int(n) % 2 == 0:
        raise ValueError(f"Sequence Zeros requires odd prototype order N >= 3 (got {n!r})")
    n = int(n)
    k = (n - 1) // 2
    if score_by not in ("spread", "l_spread", "c_spread", "loss"):
        raise ValueError(f"score_by must be 'spread', 'l_spread', 'c_spread', or 'loss' (got {score_by!r})")

    ft = str(ftype).strip().lower()
    is_band = ft in ("bandpass", "bandstop")
    if is_band and (cutoff2_hz is None or cutoff2_hz <= fc_hz):
        raise ValueError("Bandpass / bandstop Sequence Zeros requires cutoff2_hz > fc_hz")

    perms = list(itertools.permutations(range(k)))

    def _eval_perm(perm: tuple[int, ...]) -> ZeroSequenceCandidate | None:
        try:
            if is_band:
                proto_lad = stopband_lc_ladder(
                    n, approx, "lowpass", r0, 1.0 / _W2PI,
                    rp_db=rp_db, rs_db=rs_db, topology=topology, zero_order=perm,
                    r_load=r_load,
                )
                lad = band_transform(proto_lad, float(fc_hz), float(cutoff2_hz), ft)
            else:
                lad = stopband_lc_ladder(
                    n, approx, ft, r0, fc_hz,
                    rp_db=rp_db, rs_db=rs_db, topology=topology, zero_order=perm,
                    r_load=r_load,
                )
        except (StopbandLCError, ValueError):
            return None

        lad = to_balanced_ladder(lad, balanced)
        eval_lad = lad
        if q_coil is not None or q_cap is not None:
            eval_lad = with_component_q(eval_lad, q_coil=q_coil, q_cap=q_cap, freq_dependent=q_const)
        if dcr_ohm > 0.0 or srf_hz is not None or esl_h > 0.0:
            eval_lad = with_parasitics(eval_lad, dcr_ohm=dcr_ohm, srf_hz=srf_hz, esl_h=esl_h)

        l_sp, c_sp = _component_spreads(lad)
        f_pb, f_edge = _passband_grid(lad, n_pts=64)
        s11_pb, _s21_pb = ladder_s_params(eval_lad, f_pb)
        gt_edge = ladder_gt_db(eval_lad, f_edge)
        edge_loss = float(-np.min(gt_edge))
        worst_s11 = float(20.0 * np.log10(max(float(np.max(np.abs(s11_pb))), 1e-12)))
        notches = tuple(
            float(el.resonates_at_hz)
            for el in lad.elements
            if el.resonates_at_hz is not None
        )
        return ZeroSequenceCandidate(
            zero_order=perm,
            notch_freqs_hz=notches,
            ladder=lad,
            l_spread=l_sp,
            c_spread=c_sp,
            combined_spread=l_sp * c_sp,
            edge_loss_db=edge_loss,
            worst_pb_s11_db=worst_s11,
        )

    candidates = [c for p in perms if (c := _eval_perm(p)) is not None]

    if not candidates:
        raise StopbandLCError(
            f"No realizable all-positive zero sequence found for {approx} {ft} N={n} ({topology})."
        )

    key_fn = {
        "spread": lambda c: (c.combined_spread, c.l_spread, c.edge_loss_db),
        "l_spread": lambda c: (c.l_spread, c.c_spread, c.edge_loss_db),
        "c_spread": lambda c: (c.c_spread, c.l_spread, c.edge_loss_db),
        "loss": lambda c: (c.edge_loss_db, c.combined_spread),
    }[score_by]
    candidates.sort(key=key_fn)

    return SequenceZerosReport(
        approx=approx,
        ftype=ft,
        order=n,
        topology=topology,
        score_by=score_by,
        n_total_perms=len(perms),
        candidates=tuple(candidates),
    )


# ---------------------------------------------------------------------------
# 2. Discrete E-Series Fit Optimizer (Lock Inductors, Re-tune Capacitors)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DiscreteFitReport:
    """Before/after verification report from :func:`discrete_fit_optimize`."""

    ideal_ladder: LCLadder
    naive_ladder: LCLadder
    fitted_ladder: LCLadder
    series_l: str
    series_c: str | None
    before_pb_delta_db: float
    after_pb_delta_db: float
    before_worst_s11_db: float
    after_worst_s11_db: float
    before_notch_err_pct: float
    after_notch_err_pct: float
    before_cost: float
    after_cost: float
    changes: tuple[tuple[str, float, float, float], ...]  # (label, ideal, naive, fitted)

    def describe(self) -> str:
        c_tag = self.series_c or "Continuous"
        s11_delta = self.after_worst_s11_db - self.before_worst_s11_db
        s11_note = (
            f"  (reflection trade-off: +{s11_delta:.2f} dB worse for S21 fit)"
            if s11_delta > 0.05
            else ""
        )
        lines = [
            f"Discrete Fit Optimizer (Lock L={self.series_l}, Optimize C={c_tag}):",
            f"  Passband max |ΔS21| : {self.before_pb_delta_db:.3f} dB  ->  {self.after_pb_delta_db:.3f} dB",
            f"  Worst Passband |S11|: {self.before_worst_s11_db:.2f} dB  ->  {self.after_worst_s11_db:.2f} dB{s11_note}",
        ]
        if self.before_notch_err_pct > 0.0 or self.after_notch_err_pct > 0.0:
            lines.append(
                f"  Max Notch Freq Error: {self.before_notch_err_pct:.2f}%  ->  {self.after_notch_err_pct:.2f}%"
            )
        lines.append(f"  Composite Fit Cost  : {self.before_cost:.4g}  ->  {self.after_cost:.4g}")
        return "\n".join(lines)


def _eseries_neighbors(val: float, series: str, radius: int = 2) -> list[float]:
    """Return the nearest ``2*radius + 1`` standard IEC 60063 values around *val*."""
    if series not in E_SERIES or val <= 0.0 or not math.isfinite(val):
        return [val]
    mantissas = E_SERIES[series]
    m_len = len(mantissas)
    snapped, _dev = nearest(val, series)
    exp = math.floor(math.log10(snapped))
    norm = snapped / (10.0 ** exp)
    best_i = min(range(m_len), key=lambda i: abs(mantissas[i] - norm))
    out: list[float] = []
    for delta in range(-radius, radius + 1):
        idx = best_i + delta
        e_shift, m_idx = divmod(idx, m_len)
        cand = mantissas[m_idx] * (10.0 ** (exp + e_shift))
        if cand > 0.0 and cand not in out:
            out.append(cand)
    return out


def _cap_slots(lad: LCLadder) -> list[tuple[int, bool, bool]]:
    """Return ``(element_index, is_value2, is_balanced_series_cap)`` for every capacitor."""
    is_bal = bool(getattr(lad, "balanced", False))
    slots: list[tuple[int, bool, bool]] = []
    for idx, el in enumerate(lad.elements):
        if el.kind in ("LpCp_series", "LsCs_shunt"):
            slots.append((idx, True, is_bal and el.kind == "LpCp_series"))
        elif el.kind in ("C_series", "C_shunt"):
            slots.append((idx, False, is_bal and el.kind == "C_series"))
    return slots


def _get_cap_val(el: LCElement, is_val2: bool) -> float:
    return float(el.value2 if is_val2 else el.value)


def _with_caps(base_lad: LCLadder, slots: list[tuple[int, bool, bool]], cap_vals: np.ndarray) -> LCLadder:
    els = list(base_lad.elements)
    for (idx, is_val2, _bal_ser), cv in zip(slots, cap_vals):
        el = els[idx]
        if is_val2:
            els[idx] = _dc_replace(el, value2=float(cv))
        else:
            els[idx] = _dc_replace(el, value=float(cv))
    return _dc_replace(base_lad, elements=els)


def _apply_realworld(
    lad: LCLadder,
    *,
    q_coil: float | None,
    q_cap: float | None,
    q_const: bool,
    dcr_ohm: float,
    srf_hz: float | None,
    esl_h: float,
) -> LCLadder:
    out = lad
    if q_coil is not None or q_cap is not None:
        out = with_component_q(out, q_coil=q_coil, q_cap=q_cap, freq_dependent=q_const)
    if dcr_ohm > 0.0 or srf_hz is not None or esl_h > 0.0:
        out = with_parasitics(out, dcr_ohm=dcr_ohm, srf_hz=srf_hz, esl_h=esl_h)
    return out


def _notch_error_pct(ideal: LCLadder, cand: LCLadder) -> float:
    errs: list[float] = []
    for e0, e1 in zip(ideal.elements, cand.elements):
        f0 = e0.resonates_at_hz
        f1 = e1.resonates_at_hz
        if f0 is not None and f1 is not None and f0 > 0.0:
            errs.append(100.0 * abs(f1 - f0) / f0)
    return max(errs) if errs else 0.0


def discrete_fit_optimize(
    ideal_ladder: LCLadder,
    *,
    series_l: str = "E12",
    series_c: str | None = None,
    q_coil: float | None = None,
    q_cap: float | None = None,
    q_const: bool = True,
    dcr_ohm: float = 0.0,
    srf_hz: float | None = None,
    esl_h: float = 0.0,
    maxiter: int = 240,
) -> DiscreteFitReport:
    """Lock standard E-series inductors and re-tune capacitors to recover filter performance.

    1. Snaps every inductor in ``ideal_ladder`` to ``series_l`` (respecting balanced
       physical-rail snapping ``L/2`` when ``ideal_ladder.balanced`` is ``True``).
    2. Analytically re-tunes resonant tank/resonator capacitors so every notch and
       bandpass resonator restores its exact ideal resonant frequency.
    3. Optimizes all capacitors in log-space to match the ideal passband ``S21``,
       cutoff edge, and input return loss ``S11``.
    4. If ``series_c`` is given (e.g. ``"E24"`` / ``"E48"`` / ``"E96"``), performs
       discrete E-series neighborhood coordinate descent to find the optimal standard
       capacitor values.
    """
    if series_l not in E_SERIES and series_l != "exact":
        raise ValueError(f"Unknown inductor series {series_l!r}; expected one of {sorted(E_SERIES)} or 'exact'")
    if series_c is not None and series_c != "exact" and series_c not in E_SERIES:
        raise ValueError(f"Unknown capacitor series {series_c!r}; expected one of {sorted(E_SERIES)}, 'exact', or None")

    sc_eff = None if (series_c is None or series_c == "exact") else series_c
    rw_kw = dict(q_coil=q_coil, q_cap=q_cap, q_const=q_const, dcr_ohm=dcr_ohm, srf_hz=srf_hz, esl_h=esl_h)

    # Ideal target (with identical real-world loss/parasitics so we optimize purely against snapping error)
    ref_eval = _apply_realworld(ideal_ladder, **rw_kw)

    # Baseline naive snap (both L and C snapped blindly)
    naive_lossless, _ = round_ladder(ideal_ladder, series_l=series_l, series_c=(sc_eff or "exact"))
    naive_eval = _apply_realworld(naive_lossless, **rw_kw)

    # Lock inductors only to start re-tuning
    locked_l_lad, _ = round_ladder(ideal_ladder, series_l=series_l, series_c="exact")
    slots = _cap_slots(locked_l_lad)
    if not slots:
        # Pure inductor ladder (degenerate) — nothing to optimize
        f_pb, _ = _passband_grid(ideal_ladder, 64)
        s11_n, s21_n = ladder_s_params(naive_eval, f_pb)
        s11_r, s21_r = ladder_s_params(ref_eval, f_pb)
        pb_d = float(np.max(np.abs(20 * np.log10(np.maximum(np.abs(s21_n), 1e-12)) - 20 * np.log10(np.maximum(np.abs(s21_r), 1e-12)))))
        w_s11 = float(20 * np.log10(max(float(np.max(np.abs(s11_n))), 1e-12)))
        return DiscreteFitReport(
            ideal_ladder=ref_eval,
            naive_ladder=naive_eval,
            fitted_ladder=naive_eval,
            series_l=series_l,
            series_c=sc_eff,
            before_pb_delta_db=pb_d,
            after_pb_delta_db=pb_d,
            before_worst_s11_db=w_s11,
            after_worst_s11_db=w_s11,
            before_notch_err_pct=0.0,
            after_notch_err_pct=0.0,
            before_cost=pb_d,
            after_cost=pb_d,
            changes=(),
        )

    # Step 1: Analytical resonant pre-tuning (restores exact tank & BP resonator frequencies)
    retuned_els = list(locked_l_lad.elements)
    ideal_els = ideal_ladder.elements
    for i, (e0, e1) in enumerate(zip(ideal_els, retuned_els)):
        if e0.kind in ("LpCp_series", "LsCs_shunt") and e1.value > 0.0:
            retuned_els[i] = _dc_replace(e1, value2=e0.value2 * (e0.value / e1.value))
    # Also pre-tune adjacent BP resonator pairs (L_series+C_series or L_shunt+C_shunt)
    i = 0
    while i + 1 < len(retuned_els):
        k0, k1 = retuned_els[i].kind, retuned_els[i + 1].kind
        if {k0, k1} in ({"L_series", "C_series"}, {"L_shunt", "C_shunt"}):
            li = i if k0.startswith("L") else i + 1
            ci = i + 1 if li == i else i
            ratio_l = ideal_els[li].value / retuned_els[li].value
            retuned_els[ci] = _dc_replace(retuned_els[ci], value=ideal_els[ci].value * ratio_l)
            i += 2
        else:
            i += 1
    pre_lad = _dc_replace(locked_l_lad, elements=retuned_els)

    # Evaluation frequency grids (passband + cutoff edge + reference responses)
    f_pb, f_edge = _passband_grid(ideal_ladder, n_pts=48)
    f_eval = np.unique(np.concatenate([f_pb, f_edge]))
    s11_ref, s21_ref = ladder_s_params(ref_eval, f_eval)
    s21_ref_db = 20.0 * np.log10(np.maximum(np.abs(s21_ref), 1e-12))
    s11_ref_abs = np.abs(s11_ref)

    # Edge indices get extra weight to hold exact -3 dB / -Rp corner
    edge_mask = np.isin(f_eval, f_edge)
    pb_mask = ~edge_mask if np.any(~edge_mask) else np.ones_like(edge_mask, dtype=bool)
    weights = np.where(edge_mask, 3.0, 1.0)
    worst_s11_ref = float(np.max(s11_ref_abs[pb_mask]))

    def _cost(cand_lossless: LCLadder) -> float:
        cand = _apply_realworld(cand_lossless, **rw_kw)
        s11_c, s21_c = ladder_s_params(cand, f_eval)
        s21_c_db = 20.0 * np.log10(np.maximum(np.abs(s21_c), 1e-12))
        s11_c_abs = np.abs(s11_c)
        err_s21 = float(np.mean(weights * (s21_c_db - s21_ref_db) ** 2))
        err_s11 = float(np.mean(weights * (s11_c_abs - s11_ref_abs) ** 2)) * 18.0
        s11_excess = max(0.0, float(np.max(s11_c_abs[pb_mask])) - worst_s11_ref)
        err_s11_peak = 12.0 * (s11_excess ** 2)
        n_err = _notch_error_pct(ideal_ladder, cand_lossless)
        return err_s21 + err_s11 + err_s11_peak + 2.5 * (n_err ** 2)

    c_init = np.array([_get_cap_val(pre_lad.elements[idx], is_v2) for idx, is_v2, _ in slots], dtype=float)

    def _obj(x_log: np.ndarray) -> float:
        if np.any(np.abs(x_log) > 0.45):
            return 1e6 + float(np.sum(x_log ** 2)) * 1e4
        caps = c_init * np.exp(x_log)
        return _cost(_with_caps(pre_lad, slots, caps))

    cost_naive = _cost(naive_lossless)
    cost_pre = _cost(pre_lad)

    # Step 2: Continuous optimization in log-capacitance space (Powell — derivative-free & fast)
    res_opt = minimize(
        _obj,
        np.zeros(len(slots), dtype=float),
        method="Powell",
        options={"maxiter": maxiter, "ftol": 1e-6, "xtol": 1e-4},
    )
    opt_caps = c_init * np.exp(np.clip(res_opt.x, -0.45, 0.45))
    best_lad = _with_caps(pre_lad, slots, opt_caps)
    best_cost = _cost(best_lad)

    if cost_pre < best_cost:
        best_lad, best_cost = pre_lad, cost_pre

    # Step 3: If discrete E-series capacitors are requested, snap & run discrete neighborhood search!
    if sc_eff is not None:
        # Snap continuous-fit capacitors to nearest E-series (respecting balanced rail 2*C!)
        snapped_caps = np.empty(len(slots), dtype=float)
        for s_i, (idx, is_v2, is_bal_ser) in enumerate(slots):
            raw_c = _get_cap_val(best_lad.elements[idx], is_v2)
            if is_bal_ser:
                snapped_rail, _ = nearest(2.0 * raw_c, sc_eff)
                snapped_caps[s_i] = 0.5 * snapped_rail
            else:
                snapped_caps[s_i], _ = nearest(raw_c, sc_eff)
        disc_lad = _with_caps(best_lad, slots, snapped_caps)
        disc_cost = _cost(disc_lad)

        # Also check naive_lossless as alternative starting point
        if cost_naive < disc_cost:
            disc_lad = naive_lossless
            disc_cost = cost_naive
            snapped_caps = np.array([_get_cap_val(disc_lad.elements[idx], is_v2) for idx, is_v2, _ in slots], dtype=float)

        # 2 sweeps of ±2 E-series neighborhood coordinate descent
        cur_caps = snapped_caps.copy()
        for _sweep in range(2):
            improved = False
            for s_i, (_idx, _is_v2, is_bal_ser) in enumerate(slots):
                phys_cur = (2.0 * cur_caps[s_i]) if is_bal_ser else cur_caps[s_i]
                neigh = _eseries_neighbors(phys_cur, sc_eff, radius=2)
                best_c_val = cur_caps[s_i]
                for cand_phys in neigh:
                    cand_eff = (0.5 * cand_phys) if is_bal_ser else cand_phys
                    if abs(cand_eff - cur_caps[s_i]) <= 1e-15 * max(cur_caps[s_i], 1e-18):
                        continue
                    trial_caps = cur_caps.copy()
                    trial_caps[s_i] = cand_eff
                    trial_lad = _with_caps(disc_lad, slots, trial_caps)
                    c_val = _cost(trial_lad)
                    if c_val < disc_cost - 1e-12:
                        disc_cost = c_val
                        best_c_val = cand_eff
                        disc_lad = trial_lad
                        improved = True
                cur_caps[s_i] = best_c_val
            if not improved:
                break
        best_lad = disc_lad
        best_cost = disc_cost
    elif cost_naive < best_cost:
        best_lad, best_cost = naive_lossless, cost_naive

    fitted_eval = _apply_realworld(best_lad, **rw_kw)

    # Final comparison metrics
    def _metrics(eval_lad: LCLadder, lossless_lad: LCLadder) -> tuple[float, float, float]:
        s11_m, s21_m = ladder_s_params(eval_lad, f_pb)
        s11_r, s21_r = ladder_s_params(ref_eval, f_pb)
        pb_d = float(np.max(np.abs(
            20.0 * np.log10(np.maximum(np.abs(s21_m), 1e-12))
            - 20.0 * np.log10(np.maximum(np.abs(s21_r), 1e-12))
        )))
        w_s11 = float(20.0 * np.log10(max(float(np.max(np.abs(s11_m))), 1e-12)))
        n_err = _notch_error_pct(ideal_ladder, lossless_lad)
        return pb_d, w_s11, n_err

    b_pb, b_s11, b_notch = _metrics(naive_eval, naive_lossless)
    a_pb, a_s11, a_notch = _metrics(fitted_eval, best_lad)

    # Build per-element change table (showing physical rail values when balanced!)
    is_bal = bool(getattr(ideal_ladder, "balanced", False))
    changes: list[tuple[str, float, float, float]] = []
    for i, (e_id, e_nv, e_ft) in enumerate(zip(ideal_ladder.elements, naive_lossless.elements, best_lad.elements), start=1):
        if e_id.kind in ("LpCp_series", "LsCs_shunt"):
            l_mul = 0.5 if (is_bal and e_id.kind == "LpCp_series") else 1.0
            c_mul = 2.0 if (is_bal and e_id.kind == "LpCp_series") else 1.0
            changes.append((f"L{i} ({e_id.kind})", e_id.value * l_mul, e_nv.value * l_mul, e_ft.value * l_mul))
            changes.append((f"C{i} ({e_id.kind})", e_id.value2 * c_mul, e_nv.value2 * c_mul, e_ft.value2 * c_mul))
        else:
            is_l = e_id.kind.startswith("L")
            mul = (0.5 if is_l else 2.0) if (is_bal and e_id.kind.endswith("_series")) else 1.0
            sym = "L" if is_l else "C"
            changes.append((f"{sym}{i} ({e_id.kind})", e_id.value * mul, e_nv.value * mul, e_ft.value * mul))

    return DiscreteFitReport(
        ideal_ladder=ref_eval,
        naive_ladder=naive_eval,
        fitted_ladder=fitted_eval,
        series_l=series_l,
        series_c=sc_eff,
        before_pb_delta_db=b_pb,
        after_pb_delta_db=a_pb,
        before_worst_s11_db=b_s11,
        after_worst_s11_db=a_s11,
        before_notch_err_pct=b_notch,
        after_notch_err_pct=a_notch,
        before_cost=cost_naive,
        after_cost=best_cost,
        changes=tuple(changes),
    )
