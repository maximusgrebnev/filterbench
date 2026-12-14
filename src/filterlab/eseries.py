"""E-series (IEC 60063) preferred-value rounding for ladder elements.

Real parts come in preferred values; a design whose coils/caps are 4.63 µH
and 8.2 nF cannot be built as-drawn.  This module rounds every element to
the nearest IEC 60063 value and *re-verifies* the realized ladder with the
same ABCD engine, reporting exactly how the response degraded — the
CapCompute/ResisSelect workflow, honest about its cost.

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
           "RoundingReport", "ElementRounding"]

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
    mant = value / 10.0 ** decade            # in [1, 10)
    candidates = [*table, 10.0]              # wrap-around at the top
    best = min(candidates, key=lambda c: abs(c - mant) / mant)
    rounded = best * 10.0 ** decade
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
        lines = [f"E-series rounding ({self.series}, ±{tol:g}% parts):"]
        lines.extend(e.describe() for e in self.elements)
        lines.append(f"  max element deviation: {self.max_abs_deviation_pct:.2f} %")
        fc = "n/a" if math.isnan(self.fc_shift_pct) else f"{self.fc_shift_pct:+.2f} %"
        lines.append(f"  -3 dB point shift (vs nominal): {fc}")
        lines.append(f"  passband G_T change ({self.passband_region}): up to "
                     f"{self.passband_max_delta_db:.3f} dB")
        lines.append(f"  stopband G_T change: {self.stopband_delta_db:+.3f} dB "
                     "(probe: 2fc LP, fc/2 HP, 2f2 BP, sqrt(f0·f2) BS)")
        return "\n".join(lines)


def round_ladder(ladder, series: str = "E24"):
    """Round every element of *ladder* to *series*; return (ladder, report).

    The rounded ladder is re-analyzed with the same ABCD engine; the report
    quantifies the degradation (cutoff shift, passband/stopband G_T change)
    so the trade is visible instead of surprising.  Coil series resistances
    (finite-Q) are carried over unchanged.
    """
    from .lc import LCLadder, LCElement

    els = []
    entries = []
    for el in ladder.elements:
        rounded, dev = nearest(el.value, series)
        if el.value2:
            # Composite resonator: its L and C are separate physical parts
            # with separate preferred values — round and report each.
            rounded2, dev2 = nearest(el.value2, series)
            els.append(LCElement(el.kind, rounded, r_series=el.r_series,
                                 value2=rounded2))
            entries.append(ElementRounding(f"{el.kind}·L", el.value,
                                           rounded, dev))
            entries.append(ElementRounding(f"{el.kind}·C", el.value2,
                                           rounded2, dev2))
        else:
            els.append(LCElement(el.kind, rounded, r_series=el.r_series))
            entries.append(ElementRounding(el.kind, el.value, rounded, dev))
    rounded_ladder = LCLadder(els, ladder.r_source, ladder.r_load,
                              ladder.cutoff_hz, ladder.order, ladder.response,
                              band=ladder.band)

    report = _reverify(ladder, rounded_ladder, series, entries)
    return rounded_ladder, report


def _minus3db_point(ladder, fc: float, target: float) -> float:
    """Bisection-locate the ladder's *target*-dB point near *fc*.

    G_T is monotonic in the transition region for LP and HP ladders, so a
    bracketed bisection converges; returns nan when the target is not
    bracketed within [fc/8, fc·8] (honest "n/a" instead of a wild guess).
    """
    from .lc import ladder_gt_db
    lo, hi = fc / 8.0, fc * 8.0
    g_lo = ladder_gt_db(ladder, np.array([lo]))[0]
    g_hi = ladder_gt_db(ladder, np.array([hi]))[0]
    if not ((g_lo <= target <= g_hi) or (g_hi <= target <= g_lo)):
        return float("nan")
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        g_mid = ladder_gt_db(ladder, np.array([mid]))[0]
        if (g_lo <= target) == (g_mid <= target):
            lo, g_lo = mid, g_mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _reverify(nominal, rounded, series, entries) -> RoundingReport:
    from .lc import ladder_gt_db

    fc = nominal.cutoff_hz
    if nominal.is_band:
        # Band ladders have no single -3 dB point; the meaningful
        # degradation metrics are the passband/stopband deltas over the
        # right regions.  BP: passband = [f1, f2], stopband probe above
        # the upper edge.  BS: passband = outside the rejection band (both
        # sides), stopband probe at sqrt(f0·f2) — inside the rejection
        # band but away from the center pole, where a nominal evaluation
        # would be singular.  fc_shift stays nan ("n/a") by construction.
        f1, f2 = nominal.band
        if nominal.response == "bandpass":
            f_pass = np.linspace(f1, f2, 400)
            f_stop = np.array([2.0 * f2])
        else:
            f_pass = np.concatenate((np.linspace(f1 / 10.0, f1, 200),
                                     np.linspace(f2, f2 * 10.0, 200)))
            f_stop = np.array([float(np.sqrt(fc * f2))])
        d_pass = ladder_gt_db(rounded, f_pass) - ladder_gt_db(nominal, f_pass)
        d_stop = float(ladder_gt_db(rounded, f_stop)[0]
                       - ladder_gt_db(nominal, f_stop)[0])
        fc_shift = float("nan")
        region = (f"{f1:g}..{f2:g} Hz" if nominal.response == "bandpass"
                  else "outside band")
    else:
        f_pass = np.geomspace(0.2 * fc, fc, 400)
        d_pass = ladder_gt_db(rounded, f_pass) - ladder_gt_db(nominal, f_pass)
        # stopband probe: above the band for LP, below it for HP
        f_stop = np.array([2.0 * fc] if nominal.response == "lowpass"
                          else [fc / 2.0])
        d_stop = float(ladder_gt_db(rounded, f_stop)[0]
                       - ladder_gt_db(nominal, f_stop)[0])

        # Realized -3 dB point by bisection (G_T is monotonic for LP and
        # HP), measured as a *shift*: rounded point vs the nominal ladder's
        # own -3 dB point.  For Butterworth the nominal point is the
        # cutoff itself; for Chebyshev it sits beyond the -Rp band edge,
        # and comparing against the cutoff would fold that natural offset
        # into the "rounding" number.
        target = -3.0102999566398140
        fc_realized = _minus3db_point(rounded, fc, target)
        fc_nominal = _minus3db_point(nominal, fc, target)
        if math.isfinite(fc_realized) and math.isfinite(fc_nominal):
            fc_shift = 100.0 * (fc_realized - fc_nominal) / fc_nominal
        else:
            fc_shift = float("nan")
        region = "0.2fc..fc"

    return RoundingReport(
        series=series,
        elements=entries,
        max_abs_deviation_pct=max(abs(e.deviation_pct) for e in entries),
        fc_shift_pct=fc_shift,
        passband_max_delta_db=float(np.max(np.abs(d_pass))),
        passband_region=region,
        stopband_delta_db=d_stop,
    )
