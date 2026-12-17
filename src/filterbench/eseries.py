"""E-series (IEC 60063) preferred-value rounding for ladder elements.

Real parts come in preferred values; a design whose coils/caps are 4.63 µH
and 8.2 nF cannot be built as-drawn.  This module rounds every element to
the nearest IEC 60063 value and *re-verifies* the realized ladder with the
same ABCD engine, reporting exactly how the response degraded — standard
component-value snapping, honest about its cost.

Tables are the IEC 60063:2015 canonical values (not the 10^(k/n) formula:
the standard documents that E24 departs from the exact geometric rule for
historical reasons, and E48/E96 are decimations of E192).  Tolerance pairings
follow IEC Table 3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

__all__ = ["E_SERIES", "SERIES_TOLERANCE_PCT", "nearest", "round_ladder",
           "round_active_cascade", "RoundingReport", "ActiveRoundingReport",
           "ElementRounding"]

# IEC 60063:2015 Tables 1 & 2 — one decade each, ascending.
_E6 = (1.0, 1.5, 2.2, 3.3, 4.7, 6.8)
_E12 = (1.0, 1.2, 1.5, 1.8, 2.2, 2.7, 3.3, 3.9, 4.7, 5.6, 6.8, 8.2)
_E24 = (1.0, 1.1, 1.2, 1.3, 1.5, 1.6, 1.8, 2.0, 2.2, 2.4, 2.7, 3.0,
        3.3, 3.6, 3.9, 4.3, 4.7, 5.1, 5.6, 6.2, 6.8, 7.5, 8.2, 9.1)
_E96 = (1.00, 1.02, 1.05, 1.07, 1.10, 1.13, 1.15, 1.18,
        1.21, 1.24, 1.27, 1.30, 1.33, 1.37, 1.40, 1.43,
        1.47, 1.50, 1.54, 1.58, 1.62, 1.65, 1.69, 1.74,
        1.78, 1.82, 1.87, 1.91, 1.96, 2.00, 2.05, 2.10,
        2.15, 2.21, 2.26, 2.32, 2.37, 2.43, 2.49, 2.55,
        2.61, 2.67, 2.74, 2.80, 2.87, 2.94, 3.01, 3.09,
        3.16, 3.24, 3.32, 3.40, 3.48, 3.57, 3.65, 3.74,
        3.83, 3.92, 4.02, 4.12, 4.22, 4.32, 4.42, 4.53,
        4.64, 4.75, 4.87, 4.99, 5.11, 5.23, 5.36, 5.49,
        5.62, 5.76, 5.90, 6.04, 6.19, 6.34, 6.49, 6.65,
        6.81, 6.98, 7.15, 7.32, 7.50, 7.68, 7.87, 8.06,
        8.25, 8.45, 8.66, 8.87, 9.09, 9.31, 9.53, 9.76)

E_SERIES: dict[str, tuple[float, ...]] = {
    "E6": _E6,
    "E12": _E12,
    "E24": _E24,
    "E48": _E96[::2],   # IEC: E48 decimates E96 (every second term)
    "E96": _E96,
}

# IEC 60063 Table 3 — recommended tolerance pairing (resistors; caps similar).
SERIES_TOLERANCE_PCT = {"E6": 20.0, "E12": 10.0, "E24": 5.0,
                        "E48": 2.0, "E96": 1.0}


def nearest(value: float, series: str = "E24") -> tuple[float, float]:
    """Nearest IEC preferred value to *value*; returns (rounded, dev_pct).

    Nearest by relative difference within the decade (with wrap-around at
    the decade boundary, so 9.99 Ω rounds to 10.0 Ω, not 9.76 Ω).
    """
    if series not in E_SERIES:
        raise ValueError(f"unknown series {series!r}; "
                         f"choose from {sorted(E_SERIES)}")
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("value must be a positive finite number")
    table = E_SERIES[series]
    decade = math.floor(math.log10(value))
    scale = 10.0 ** decade
    if scale == 0.0:
        # Subnormal float64 underflow (e.g. 5e-324): rescale in two steps.
        mant = (value * 1e100) / (10.0 ** (decade + 100))
        candidates = [*table, 10.0]
        best = min(candidates, key=lambda c: abs(c - mant) / mant)
        rounded = (best * (10.0 ** (decade + 100))) * 1e-100
    else:
        mant = value / scale                     # in [1, 10)
        candidates = [*table, 10.0]              # wrap-around at the top
        best = min(candidates, key=lambda c: abs(c - mant) / mant)
        rounded = best * scale
    if not math.isfinite(rounded) or rounded <= 0.0:
        raise OverflowError(f"rounded value overflows float64 for value={value:g}")
    dev_pct = 100.0 * (rounded - value) / value
    return rounded, dev_pct


@dataclass
class ElementRounding:
    """One element's rounding outcome."""

    kind: str
    nominal: float
    rounded: float
    deviation_pct: float

    def describe(self) -> str:
        return (f"  {self.kind:9s} {self.nominal:>.6g} -> "
                f"{self.rounded:.6g}  ({self.deviation_pct:+.2f} %)")


@dataclass
class RoundingReport:
    """Re-verification of an E-series-rounded ladder against its nominal self."""

    series: str
    elements: list[ElementRounding]
    max_abs_deviation_pct: float
    fc_shift_pct: float          # -3.01 dB point shift (rounded vs nominal),
                                 # % — nan when not bracketed (honest n/a)
    passband_max_delta_db: float  # max |ΔG_T| over the passband region
                                  # ([0.2·fc, fc] LP/HP; [f1, f2] BP;
                                  #  outside the band for BS)
    passband_region: str          # human label of that region (for describe)
    stopband_delta_db: float      # ΔG_T at the stopband probe (rounded −
                                  # nominal): 2·fc LP, fc/2 HP, 2·f2 BP,
                                  # sqrt(f0·f2) BS

    def describe(self) -> str:
        tol = SERIES_TOLERANCE_PCT.get(self.series, float("nan"))
        hdr = (
            f"E-series rounding ({self.series}):"
            if math.isnan(tol)
            else f"E-series rounding ({self.series}, ±{tol:g}% parts):"
        )
        lines = [hdr]
        lines.extend(e.describe() for e in self.elements)
        lines.append(f"  max element deviation: {self.max_abs_deviation_pct:.2f} %")
        fc = "n/a" if math.isnan(self.fc_shift_pct) else f"{self.fc_shift_pct:+.2f} %"
        lines.append(f"  -3 dB point shift (vs nominal): {fc}")
        lines.append(f"  passband G_T change ({self.passband_region}): up to "
                     f"{self.passband_max_delta_db:.3f} dB")
        lines.append(f"  stopband G_T change: {self.stopband_delta_db:+.3f} dB "
                     "(probe: 2fc LP, fc/2 HP, 2f2 BP, sqrt(f0·f2) BS)")
        return "\n".join(lines)


def round_ladder(ladder, series: str | None = None, *,
                 series_l: str | None = None,
                 series_c: str | None = None):
    """Round elements of *ladder* to IEC E-series; return ``(ladder, report)``.

    * Positional ``series`` (e.g. ``round_ladder(lad, "E24")``) rounds both
      inductors and capacitors to that series (or defaults both to ``"E24"``
      when no series argument is passed).
    * Keyword ``series_l`` / ``series_c`` select independent coil/capacitor
      series (e.g. ``round_ladder(lad, series_l=None, series_c="E24")`` leaves
      inductors exact while snapping capacitors to E24; ``"exact"`` and ``None``
      both mean unrounded when ``series`` is omitted).
    All parasitic/Q fields on each ``LCElement`` are preserved.
    """
    from dataclasses import replace as _dc_replace
    from .lc import LCLadder

    if not ladder.elements:
        raise ValueError("cannot round an empty ladder")

    if series is None and series_l is None and series_c is None:
        sl = sc = "E24"
    elif series is not None:
        sl = series if series_l is None else series_l
        sc = series if series_c is None else series_c
    else:
        sl = "exact" if series_l is None else series_l
        sc = "exact" if series_c is None else series_c

    def _snap(val: float, ser: str) -> tuple[float, float]:
        if ser == "exact":
            return val, 0.0
        return nearest(val, ser)

    els = []
    entries = []
    is_bal = bool(getattr(ladder, "balanced", False))
    for el in ladder.elements:
        if el.value2:
            # Composite resonator: value is L, value2 is C.
            if is_bal and el.kind == "LpCp_series":
                rl_val, dev = _snap(0.5 * el.value, sl)
                rc_val, dev2 = _snap(2.0 * el.value2, sc)
                rounded, rounded2 = 2.0 * rl_val, 0.5 * rc_val
                els.append(_dc_replace(el, value=rounded, value2=rounded2))
                entries.append(ElementRounding(f"{el.kind}·L(rail)", 0.5 * el.value,
                                               rl_val, dev))
                entries.append(ElementRounding(f"{el.kind}·C(rail)", 2.0 * el.value2,
                                               rc_val, dev2))
            else:
                rounded, dev = _snap(el.value, sl)
                rounded2, dev2 = _snap(el.value2, sc)
                els.append(_dc_replace(el, value=rounded, value2=rounded2))
                entries.append(ElementRounding(f"{el.kind}·L", el.value,
                                               rounded, dev))
                entries.append(ElementRounding(f"{el.kind}·C", el.value2,
                                               rounded2, dev2))
        else:
            ser = sl if el.kind.startswith("L_") else sc
            if is_bal and el.kind == "L_series":
                rl_val, dev = _snap(0.5 * el.value, ser)
                rounded = 2.0 * rl_val
                els.append(_dc_replace(el, value=rounded))
                entries.append(ElementRounding("L_series(rail)", 0.5 * el.value,
                                               rl_val, dev))
            elif is_bal and el.kind == "C_series":
                rc_val, dev = _snap(2.0 * el.value, ser)
                rounded = 0.5 * rc_val
                els.append(_dc_replace(el, value=rounded))
                entries.append(ElementRounding("C_series(rail)", 2.0 * el.value,
                                               rc_val, dev))
            else:
                rounded, dev = _snap(el.value, ser)
                els.append(_dc_replace(el, value=rounded))
                entries.append(ElementRounding(el.kind, el.value, rounded, dev))
    rounded_ladder = LCLadder(els, ladder.r_source, ladder.r_load,
                              ladder.cutoff_hz, ladder.order, ladder.response,
                              band=ladder.band, balanced=is_bal, approx=ladder.approx)

    label = sl if sl == sc else f"L:{sl}/C:{sc}"
    report = _reverify(ladder, rounded_ladder, label, entries)
    return rounded_ladder, report


def _minus3db_point(ladder, fc: float, target: float) -> float:
    """Locate the transition-edge *target*-dB crossing near *fc*.

    Scans inward from the stopband edge so high-ripple Chebyshev filters
    (Rp > 3.01 dB) find the true cutoff transition rather than an interior
    passband ripple.  Returns nan when not bracketed within [fc/8, fc*8].
    """
    from .lc import ladder_gt_db
    is_hp = ladder.response == "highpass"
    grid = np.geomspace(fc / 8.0, fc * 8.0, 401)
    vals = ladder_gt_db(ladder, grid)
    # Walk from stopband toward passband to bracket the outermost transition crossing.
    order_idx = range(len(grid) - 1) if is_hp else range(len(grid) - 2, -1, -1)
    lo = hi = None
    g_lo = g_hi = 0.0
    for i in order_idx:
        v0, v1 = float(vals[i]), float(vals[i + 1])
        if (v0 <= target <= v1) or (v1 <= target <= v0):
            lo, hi = float(grid[i]), float(grid[i + 1])
            g_lo, g_hi = v0, v1
            break
    if lo is None or hi is None:
        return float("nan")
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        g_mid = float(ladder_gt_db(ladder, np.array([mid]))[0])
        if (g_lo <= target) == (g_mid <= target):
            lo, g_lo = mid, g_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _reverify(nominal, rounded, series, entries) -> RoundingReport:
    from .lc import ladder_gt_db
    from .lc_tuning import _bisect_crossing, _is_chebyshev2, _lossless_ladder

    fc = nominal.cutoff_hz
    cheb2 = _is_chebyshev2(nominal)
    nom_ideal = _lossless_ladder(nominal) if cheb2 else nominal

    if nominal.is_band:
        if nominal.band is None:
            raise ValueError("band ladder is missing band=(f1, f2)")
        f1, f2 = nominal.band
        f0 = math.sqrt(f1 * f2)
        if nominal.response == "bandpass":
            pb1, pb2 = f1, f2
            if cheb2:
                c1 = _bisect_crossing(nom_ideal, f1, f0)
                c2 = _bisect_crossing(nom_ideal, f2, f0)
                if c1 is not None and c2 is not None and c1 < c2:
                    pb1, pb2 = c1, c2
            f_pass = np.linspace(pb1, pb2, 400)
            f_stop = np.array([2.0 * f2])
            region = (f"{pb1:g}..{pb2:g} Hz (-3dB)" if cheb2 else f"{f1:g}..{f2:g} Hz")
        else:
            pb1, pb2 = f1, f2
            if cheb2:
                c1 = _bisect_crossing(nom_ideal, f1, f1 / 32.0)
                c2 = _bisect_crossing(nom_ideal, f2, f2 * 32.0)
                if c1 is not None and c2 is not None:
                    pb1, pb2 = c1, c2
            f_pass = np.concatenate((np.linspace(pb1 / 10.0, pb1, 200),
                                     np.linspace(pb2, pb2 * 10.0, 200)))
            f_stop = np.array([float(np.sqrt(fc * f2))])
            region = "outside band (-3dB)" if cheb2 else "outside band"
        d_pass = ladder_gt_db(rounded, f_pass) - ladder_gt_db(nominal, f_pass)
        d_stop = float(ladder_gt_db(rounded, f_stop)[0]
                       - ladder_gt_db(nominal, f_stop)[0])
        fc_shift = float("nan")
    else:
        pb_edge = fc
        if cheb2:
            c = (
                _bisect_crossing(nom_ideal, fc, fc * 32.0)
                if nominal.response == "highpass"
                else _bisect_crossing(nom_ideal, fc, fc / 32.0)
            )
            if c is not None:
                pb_edge = c
        if nominal.response == "highpass":
            f_pass = np.geomspace(pb_edge, 5.0 * pb_edge, 400)
            f_stop = np.array([fc / 2.0])
            region = "f3dB..5f3dB" if cheb2 else "fc..5fc"
        else:
            f_pass = np.geomspace(0.2 * pb_edge, pb_edge, 400)
            f_stop = np.array([2.0 * fc])
            region = "0.2f3dB..f3dB" if cheb2 else "0.2fc..fc"
        d_pass = ladder_gt_db(rounded, f_pass) - ladder_gt_db(nominal, f_pass)
        d_stop = float(ladder_gt_db(rounded, f_stop)[0]
                       - ladder_gt_db(nominal, f_stop)[0])

        target = -3.0102999566398140
        fc_realized = _minus3db_point(rounded, pb_edge, target)
        fc_nominal = _minus3db_point(nominal, pb_edge, target)
        if math.isfinite(fc_realized) and math.isfinite(fc_nominal):
            fc_shift = 100.0 * (fc_realized - fc_nominal) / fc_nominal
        else:
            fc_shift = float("nan")

    return RoundingReport(
        series=series,
        elements=entries,
        max_abs_deviation_pct=max(abs(e.deviation_pct) for e in entries),
        fc_shift_pct=fc_shift,
        passband_max_delta_db=float(np.max(np.abs(d_pass))),
        passband_region=region,
        stopband_delta_db=d_stop,
    )


@dataclass
class ActiveRoundingReport:
    """Re-verification of an E-series-rounded active op-amp cascade."""

    series_r: str
    series_c: str
    elements: list[ElementRounding]
    max_abs_deviation_pct: float
    max_mag_delta_db: float
    max_pole_shift_pct: float

    def describe(self) -> str:
        lines = [f"Active E-series rounding (R={self.series_r}, C={self.series_c}):"]
        lines.extend(e.describe() for e in self.elements)
        lines.append(f"  max part deviation: {self.max_abs_deviation_pct:.2f} %")
        lines.append(f"  max |Δ|H|| across feature band: {self.max_mag_delta_db:.3f} dB")
        lines.append(f"  max pole frequency shift: {self.max_pole_shift_pct:.2f} %")
        return "\n".join(lines)


def round_active_cascade(
    cascade,
    *,
    series_r: str | None = "E96",
    series_c: str | None = "E24",
):
    """Snap passive R/C parts of an :class:`ActiveCascade` to IEC E-series values.

    Pass ``None`` or ``"exact"`` for either series to leave that part type
    unrounded.  Returns ``(rounded_cascade, ActiveRoundingReport)``; the
    returned cascade's transfer function and SPICE MNA netlist use the
    exact snapped hardware values.
    """
    from dataclasses import replace as _dc_replace
    from .active_cascade import ActiveCascade, GainStage, _stage_poly
    from .montecarlo import _replace_field, stage_elements

    sr = "exact" if (series_r is None or series_r == "exact") else str(series_r)
    sc = "exact" if (series_c is None or series_c == "exact") else str(series_c)
    if sr != "exact" and sr not in E_SERIES:
        raise ValueError(f"unknown resistor series {sr!r}; choose from {sorted(E_SERIES)}")
    if sc != "exact" and sc not in E_SERIES:
        raise ValueError(f"unknown capacitor series {sc!r}; choose from {sorted(E_SERIES)}")

    entries: list[ElementRounding] = []
    new_stages = []
    for idx, st in enumerate(cascade.stages, start=1):
        new_st = st
        for path, val in stage_elements(st):
            leaf = path.rsplit(".", 1)[-1]
            is_r = leaf[:1].upper() == "R"
            ser = sr if is_r else sc
            if ser == "exact":
                r_val, dev = val, 0.0
            else:
                r_val, dev = nearest(val, ser)
                new_st = _replace_field(new_st, path, r_val)
            entries.append(ElementRounding(f"S{idx}.{path}", val, r_val, dev))
        if isinstance(new_st, GainStage):
            g_hw = float(_stage_poly(new_st)[0][0])
            new_st = _dc_replace(new_st, g=g_hw)
        new_stages.append(new_st)

    rounded = ActiveCascade(
        stages=new_stages,
        poles=np.array(cascade.poles, copy=True),
        zeros=np.array(cascade.zeros, copy=True),
        gain=cascade.gain,
        cap=cascade.cap,
        stage_topology=getattr(cascade, "stage_topology", "auto"),
    )

    feats = [abs(v) for v in np.concatenate(
        [np.abs(cascade.poles), np.abs(cascade.zeros)]) if abs(v) > 0]
    w_lo = min(feats) * 0.05 if feats else 1.0
    w_hi = max(feats) * 10.0 if feats else 100.0
    w = np.geomspace(w_lo, w_hi, 1200)
    h_nom = cascade.transfer(1j * w)
    h_rnd = rounded.transfer(1j * w)
    peak = float(np.max(np.abs(h_nom))) if h_nom.size else 1.0
    mask = np.isfinite(h_nom) & np.isfinite(h_rnd) & (np.abs(h_nom) > 1e-3 * peak) & (np.abs(h_rnd) > 1e-12)
    if np.any(mask):
        delta_db = np.abs(20.0 * np.log10(np.abs(h_rnd[mask])) - 20.0 * np.log10(np.abs(h_nom[mask])))
        max_mag_delta = float(np.max(delta_db))
    else:
        max_mag_delta = 0.0

    pole_shifts: list[float] = []
    for st_n, st_r in zip(cascade.stages, new_stages):
        if hasattr(st_n, "omega0") and hasattr(st_r, "omega0"):
            w_n = float(st_n.omega0)
            w_r = float(st_r.omega0)
            if w_n > 0.0 and math.isfinite(w_r):
                pole_shifts.append(100.0 * abs(w_r - w_n) / w_n)
    max_pole_shift = max(pole_shifts) if pole_shifts else 0.0
    max_dev = max((abs(e.deviation_pct) for e in entries), default=0.0)

    return rounded, ActiveRoundingReport(
        series_r=sr,
        series_c=sc,
        elements=entries,
        max_abs_deviation_pct=max_dev,
        max_mag_delta_db=max_mag_delta,
        max_pole_shift_pct=max_pole_shift,
    )
