"""Printable multi-page vector PDF engineering report generator for FilterBench.

Exports a complete, print-ready A4/US-Letter engineering dossier containing:
  • Page 1: Executive summary, specification table, reproducible CLI command,
            100% vector circuit schematic, and Bill of Materials (auto-paginated).
  • Page 2: Printable vector S-Parameters / Bode plots (Magnitude, Phase, Delay).
  • Page 3: RF Smith Chart, Polar locus, Pole-Zero map (or FIR taps), and
            Time-Domain step/impulse responses.
  • Page 4+: Complete network summary & wrapped, paginated Application Logs.

Pure Python + Matplotlib ``PdfPages`` (no Qt dependency), atomic file write,
and true white-paper print palette regardless of active GUI theme.
"""
from __future__ import annotations

import datetime
import math
import os
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon

from . import __version__
from .core.timedomain import TimeResponse, analyze_ringing
from .exports import timestamped_filename
from .schematic import BOMRow, SchematicDocument
from .smith import constant_r_circle, constant_x_circle

__all__ = ["PDFReportData", "export_pdf_report"]

# US Letter dimensions (inches) — prints cleanly on both Letter and A4 ("Fit")
PAGE_W = 8.5
PAGE_H = 11.0

# High-contrast print-ready palette (white paper, dark ink, colorblind-safe traces)
_PRINT = {
    "paper": "#FFFFFF",
    "ink": "#111827",
    "muted": "#4B5563",
    "hairline": "#CBD5E1",
    "band_bg": "#F1F5F9",
    "accent": "#0055D4",
    "accent_soft": "#EBF3FF",
    "badge_bg": "#DCFCE7",
    "badge_fg": "#166534",
    "wire": "#1F2937",
    "sym": "#0055D4",
    "q_col": "#047857",
    "freq_col": "#B45309",
    "base": "#93C5FD",
    "s21": "#004BB5",
    "s11": "#047857",
    "phase": "#C41224",
    "gd": "#6D28D9",
    "grid": "#E2E8F0",
    "spine": "#94A3B8",
}


@dataclass
class PDFReportData:
    """Complete dataset for a printable multi-page FilterBench PDF report."""

    project_name: str
    title: str
    domain: str
    verify_badge: str = ""
    cli_command: str = ""
    spec_summary: list[tuple[str, str]] = field(default_factory=list)
    schematic: SchematicDocument | None = None

    # Frequency response arrays
    f_hz: np.ndarray | None = None
    s21_db: np.ndarray | None = None
    phase_deg: np.ndarray | None = None
    group_delay_s: np.ndarray | None = None
    s11_db: np.ndarray | None = None
    base_s21_db: np.ndarray | None = None
    base_s11_db: np.ndarray | None = None
    base_phase_deg: np.ndarray | None = None
    base_gd_s: np.ndarray | None = None
    s11_complex: np.ndarray | None = None
    base_s11_complex: np.ndarray | None = None
    cutoff_hz: float | None = None
    cutoff2_hz: float | None = None
    log_freq: bool = True
    r0: float = 50.0
    notch_freqs_hz: list[float] = field(default_factory=list)

    # Pole-zero / FIR taps
    poles: np.ndarray | None = None
    zeros: np.ndarray | None = None
    pz_domain: str = "s"
    fir_taps: np.ndarray | None = None
    fir_window: str = ""

    # Time domain
    step_t: np.ndarray | None = None
    step_y: np.ndarray | None = None
    imp_t: np.ndarray | None = None
    imp_y: np.ndarray | None = None

    # Textual reports & logs
    network_details: str = ""
    logs_text: str = ""
    generated_at: str = ""


def _freq_scale_unit(f_hz: np.ndarray, ref_hz: float | None = None) -> tuple[float, str]:
    ref = ref_hz if (ref_hz and ref_hz > 0) else (float(np.max(f_hz)) if len(f_hz) else 1.0)
    if ref >= 1e9:
        return 1e9, "GHz"
    if ref >= 1e6:
        return 1e6, "MHz"
    if ref >= 1e3:
        return 1e3, "kHz"
    return 1.0, "Hz"


def _delay_scale_unit(gd_s: np.ndarray) -> tuple[float, str]:
    finite = gd_s[np.isfinite(gd_s)]
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    if peak == 0.0 or peak >= 1.0:
        return 1.0, "s"
    if peak >= 1e-3:
        return 1e3, "ms"
    if peak >= 1e-6:
        return 1e6, "µs"
    return 1e9, "ns"


def _time_scale_unit(t_max: float) -> tuple[float, str]:
    if t_max >= 1.0:
        return 1.0, "s"
    if t_max >= 1e-3:
        return 1e3, "ms"
    if t_max >= 1e-6:
        return 1e6, "µs"
    return 1e9, "ns"


def _omega_scale_unit(max_omega: float) -> tuple[float, str]:
    if max_omega >= 1e9:
        return 1e9, "Grad/s"
    if max_omega >= 1e6:
        return 1e6, "Mrad/s"
    if max_omega >= 1e3:
        return 1e3, "krad/s"
    return 1.0, "rad/s"


_SUP_MAP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def _pow10_label(exp: int) -> str:
    return f"×10{str(exp).translate(_SUP_MAP)}"


def _wrap_cell(text: str, width: int) -> str:
    """Wrap table cell text cleanly so it never overflows Matplotlib table column borders."""
    s = str(text or "").strip()
    if not s or len(s) <= width:
        return s
    if " · " in s:
        parts = s.split(" · ")
        lines: list[str] = []
        cur = ""
        for part in parts:
            cand = f"{cur} · {part}" if cur else part
            if len(cand) <= width:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                if len(part) <= width:
                    cur = part
                else:
                    wrapped_part = textwrap.wrap(
                        part, width=width, break_long_words=True, break_on_hyphens=False
                    )
                    lines.extend(wrapped_part[:-1])
                    cur = wrapped_part[-1] if wrapped_part else ""
        if cur:
            lines.append(cur)
        return "\n".join(lines)
    return textwrap.fill(s, width=width, break_long_words=True, break_on_hyphens=False)


def _draw_rounded_box(
    ax,
    *,
    fig_w_frac: float,
    fig_h_frac: float,
    radius_in: float = 0.08,
    facecolor: str,
    edgecolor: str,
    lw: float = 0.9,
) -> None:
    """Draw a true circular-corner rounded rectangle without aspect distortion."""
    w_in = fig_w_frac * PAGE_W
    h_in = fig_h_frac * PAGE_H
    r = min(radius_in, 0.42 * min(w_in, h_in))
    ax.set_xlim(0.0, w_in)
    ax.set_ylim(0.0, h_in)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.0), w_in, h_in,
        boxstyle=f"round,pad=0.0,rounding_size={r:.4f}",
        facecolor=facecolor, edgecolor=edgecolor, lw=lw,
        clip_on=False,
    ))


def _row_line_count(row: list[str]) -> int:
    return max((cell.count("\n") + 1 for cell in row), default=1)


def _row_height_in(n_lines: int, *, base_in: float = 0.215, extra_line_in: float = 0.135) -> float:
    return base_in + max(0, n_lines - 1) * extra_line_in


def _clip_line(text: str, max_chars: int) -> str:
    s = str(text or "")
    return s if len(s) <= max_chars else s[: max(1, max_chars - 1)].rstrip() + "…"


def _new_page() -> Figure:
    return Figure(figsize=(PAGE_W, PAGE_H), dpi=150, facecolor=_PRINT["paper"])


def _stamp_chrome(
    fig: Figure,
    *,
    project_name: str,
    title: str,
    timestamp: str,
    page_num: int,
    total_pages: int,
    is_cover: bool = False,
) -> None:
    """Stamp crisp running headers, footers, and page numbers onto a PDF figure."""
    if not is_cover:
        fig.text(0.065, 0.962, f"FilterBench v{__version__}  ·  {project_name}",
                 fontsize=8, fontweight="bold", color=_PRINT["accent"], va="center")
        fig.text(0.935, 0.962, title[:64], fontsize=8, color=_PRINT["muted"],
                 ha="right", va="center")
        ax_top = fig.add_axes([0.065, 0.948, 0.87, 0.002])
        ax_top.axis("off")
        ax_top.plot([0, 1], [0.5, 0.5], color=_PRINT["hairline"], lw=0.8)

    ax_bot = fig.add_axes([0.065, 0.044, 0.87, 0.002])
    ax_bot.axis("off")
    ax_bot.plot([0, 1], [0.5, 0.5], color=_PRINT["hairline"], lw=0.8)
    fig.text(0.065, 0.028, f"Generated {timestamp}  ·  FilterBench Open-Source EDA (Apache-2.0)",
             fontsize=7.5, color=_PRINT["muted"], va="center")
    fig.text(0.935, 0.028, f"Page {page_num} of {total_pages}",
             fontsize=8, fontweight="bold", color=_PRINT["ink"], ha="right", va="center")


def _draw_schematic_vector(ax, doc: SchematicDocument) -> None:
    """Render a :class:`SchematicDocument` as 100% vector paths on a Matplotlib Axes."""
    ax.set_facecolor(_PRINT["paper"])
    ax.set_xlim(-8.0, doc.width + 8.0)
    ax.set_ylim(doc.height + 6.0, -4.0)  # y grows downward like SchematicDocument
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # Subtle framing border
    frame = FancyBboxPatch(
        (0.0, 0.0), doc.width, doc.height,
        boxstyle="round,pad=0.0,rounding_size=8.0",
        facecolor="#FAFBFC", edgecolor=_PRINT["hairline"], linewidth=0.9, zorder=0,
    )
    ax.add_patch(frame)

    for w in doc.wires:
        ax.plot([w.x1, w.x2], [w.y1, w.y2], color=_PRINT["wire"], lw=1.25,
                solid_capstyle="round", zorder=2)

    for j in doc.junctions:
        ax.add_patch(Circle((j.x, j.y), 2.6, facecolor=_PRINT["wire"], edgecolor="none", zorder=4))

    for s in doc.symbols:
        x, y, sp = s.x, s.y, s.span
        h = sp * 0.5
        if s.kind == "inductor":
            step = sp / 4.0
            if s.orientation == "H":
                for k in range(4):
                    cx = x - h + (k + 0.5) * step
                    # Note y-axis is inverted, so theta 180..360 arches upward visually!
                    arc = Arc((cx, y), step, step * 1.05, angle=0, theta1=180, theta2=360,
                              color=_PRINT["sym"], lw=1.55, zorder=3)
                    ax.add_patch(arc)
                if s.value_str:
                    ax.text(x, y - 24, s.value_str, ha="center", va="center",
                            fontsize=6.5, family="monospace", color=_PRINT["ink"])
                if s.q_str:
                    ax.text(x, y - 13, s.q_str, ha="center", va="center",
                            fontsize=5.8, family="monospace", color=_PRINT["q_col"])
                ax.text(x, y + 11, s.refdes, ha="center", va="center",
                        fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["muted"])
            else:
                for k in range(4):
                    cy = y - h + (k + 0.5) * step
                    arc = Arc((x, cy), step * 1.05, step, angle=0, theta1=-90, theta2=90,
                              color=_PRINT["sym"], lw=1.55, zorder=3)
                    ax.add_patch(arc)
                ax.text(x + 11, y - 9, s.refdes, ha="left", va="center",
                        fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["muted"])
                if s.value_str:
                    ax.text(x + 11, y + 1, s.value_str, ha="left", va="center",
                            fontsize=6.5, family="monospace", color=_PRINT["ink"])
                if s.q_str:
                    ax.text(x + 11, y + 11, s.q_str, ha="left", va="center",
                            fontsize=5.8, family="monospace", color=_PRINT["q_col"])

        elif s.kind == "capacitor":
            if s.orientation == "H":
                gap = 4.0
                ax.plot([x - h, x - gap], [y, y], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x + gap, x + h], [y, y], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x - gap, x - gap], [y - 10.5, y + 10.5], color=_PRINT["sym"], lw=1.9, zorder=3)
                ax.plot([x + gap, x + gap], [y - 10.5, y + 10.5], color=_PRINT["sym"], lw=1.9, zorder=3)
                if s.value_str:
                    ax.text(x, y - 26, s.value_str, ha="center", va="center",
                            fontsize=6.3, family="monospace", color=_PRINT["ink"])
                if s.q_str:
                    ax.text(x, y - 16.5, s.q_str, ha="center", va="center",
                            fontsize=5.6, family="monospace", color=_PRINT["q_col"])
                ax.text(x, y + 19, s.refdes, ha="center", va="center",
                        fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["muted"])
            else:
                gap = 3.5
                ax.plot([x, x], [y - h, y - gap], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x, x], [y + gap, y + h], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x - 10.5, x + 10.5], [y - gap, y - gap], color=_PRINT["sym"], lw=1.9, zorder=3)
                ax.plot([x - 10.5, x + 10.5], [y + gap, y + gap], color=_PRINT["sym"], lw=1.9, zorder=3)
                ax.text(x + 13, y - 9, s.refdes, ha="left", va="center",
                        fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["muted"])
                if s.value_str:
                    ax.text(x + 13, y + 1, s.value_str, ha="left", va="center",
                            fontsize=6.5, family="monospace", color=_PRINT["ink"])
                if s.q_str:
                    ax.text(x + 13, y + 11, s.q_str, ha="left", va="center",
                            fontsize=5.8, family="monospace", color=_PRINT["q_col"])

        elif s.kind == "resistor":
            n_zig = 6
            if s.orientation == "H":
                dx = sp / (n_zig + 1)
                xs = [x - h] + [x - h + k * dx for k in range(1, n_zig + 1)] + [x + h]
                ys = [y] + [y + (-5.5 if k % 2 else 5.5) for k in range(1, n_zig + 1)] + [y]
                ax.plot(xs, ys, color=_PRINT["wire"], lw=1.35, zorder=3)
                if s.value_str:
                    ax.text(x, y - 14, s.value_str, ha="center", va="center",
                            fontsize=6.5, family="monospace", color=_PRINT["ink"])
                ax.text(x, y + 14, s.refdes, ha="center", va="center",
                        fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["muted"])
            else:
                dy = sp / (n_zig + 1)
                xs = [x] + [x + (-5.5 if k % 2 else 5.5) for k in range(1, n_zig + 1)] + [x]
                ys = [y - h] + [y - h + k * dy for k in range(1, n_zig + 1)] + [y + h]
                ax.plot(xs, ys, color=_PRINT["wire"], lw=1.35, zorder=3)
                ax.text(x + 11, y - 5, s.refdes, ha="left", va="center",
                        fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["muted"])
                if s.value_str:
                    ax.text(x + 11, y + 7, s.value_str, ha="left", va="center",
                            fontsize=6.5, family="monospace", color=_PRINT["ink"])

        elif s.kind in ("ac_source", "i_source"):
            ax.add_patch(Circle((x, y), h, facecolor="#FFFFFF", edgecolor=_PRINT["wire"], lw=1.35, zorder=3))
            if s.kind == "ac_source":
                ts = np.linspace(-1.0, 1.0, 40)
                ax.plot(x + ts * 9.0, y - np.sin(ts * np.pi) * 5.0,
                        color=_PRINT["sym"], lw=1.4, zorder=4)
            else:
                ax.plot([x, x], [y + 8, y - 8], color=_PRINT["sym"], lw=1.4, zorder=4)
                ax.plot([x - 4.5, x, x + 4.5], [y - 2.5, y - 8, y - 2.5], color=_PRINT["sym"], lw=1.4, zorder=4)

        elif s.kind == "ground":
            ax.plot([x - 11, x + 11], [y, y], color=_PRINT["wire"], lw=1.3)
            ax.plot([x - 7, x + 7], [y + 4, y + 4], color=_PRINT["wire"], lw=1.3)
            ax.plot([x - 3.5, x + 3.5], [y + 8, y + 8], color=_PRINT["wire"], lw=1.3)

        elif s.kind == "port":
            ax.add_patch(Circle((x, y), 3.6, facecolor="#FFFFFF", edgecolor=_PRINT["sym"], lw=1.4, zorder=4))
            ax.text(x, y - 14, s.refdes, ha="center", va="center",
                    fontsize=6.0, fontweight="bold", family="monospace", color=_PRINT["ink"])

        elif s.kind == "opamp_block":
            bw, bh = sp, 88.0
            box = FancyBboxPatch(
                (x - bw * 0.5, y - bh * 0.5), bw, bh,
                boxstyle="round,pad=0.0,rounding_size=7.0",
                facecolor="#FFFFFF", edgecolor=_PRINT["sym"], lw=1.3, zorder=3,
            )
            ax.add_patch(box)
            ax.text(x, y - 22, s.refdes, ha="center", va="center",
                    fontsize=6.2, fontweight="bold", family="monospace", color=_PRINT["ink"], zorder=4)
            if s.value_str:
                ax.text(x, y - 1, s.value_str, ha="center", va="center",
                        fontsize=6.0, family="monospace", color=_PRINT["ink"], zorder=4)
            if s.extra_str:
                ax.text(x, y + 20, s.extra_str, ha="center", va="center",
                        fontsize=5.6, family="monospace", color=_PRINT["q_col"], zorder=4)

    for a in doc.annotations:
        if a.role == "title":
            ax.text(a.x, a.y - 3, a.text, ha="left", va="center",
                    fontsize=8.2, fontweight="bold", color=_PRINT["ink"])
        elif a.role == "freq":
            ax.text(a.x, a.y - 2, a.text, ha="center", va="center",
                    fontsize=6.2, fontweight="bold", family="monospace", color=_PRINT["freq_col"])
        else:
            ax.text(a.x, a.y - 2, a.text, ha="left", va="center",
                    fontsize=6.4, color=_PRINT["muted"])

    if doc.badge:
        ax.text(doc.width - 14.0, 20.0, doc.badge, ha="right", va="center",
                fontsize=6.5, fontweight="bold", family="monospace", color=_PRINT["q_col"])


_BOM_COL_WIDTHS = [0.09, 0.16, 0.18, 0.13, 0.11, 0.05, 0.12, 0.16]
_BOM_COL_CHARS = [9, 16, 18, 13, 11, 4, 12, 16]


def _wrap_bom_row(r: BOMRow) -> list[str]:
    raw = [r.refdes, r.kind, r.value, r.loss_q, r.resonance, str(r.qty), r.ideal_value, r.delta_status]
    return [_wrap_cell(val, w) for val, w in zip(raw, _BOM_COL_CHARS)]


def _draw_bom_table(
    ax,
    wrapped_rows: list[list[str]],
    *,
    ax_height_in: float,
    heading: str = "Bill of Materials (BOM)",
) -> None:
    ax.axis("off")
    ax.text(0.0, 1.015, heading, fontsize=9.5, fontweight="bold",
            color=_PRINT["accent"], transform=ax.transAxes, va="bottom")
    headers = ["RefDes", "Element", "Value", "Q / Loss", "Resonance", "Qty", "Ideal", "Δ / Status"]
    tbl = ax.table(
        cellText=wrapped_rows,
        colLabels=headers,
        colWidths=_BOM_COL_WIDTHS,
        loc="upper center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.9)

    hdr_h = _row_height_in(1, base_in=0.22) / max(0.25, ax_height_in)
    row_heights = [
        _row_height_in(_row_line_count(row), base_in=0.205, extra_line_in=0.125) / max(0.25, ax_height_in)
        for row in wrapped_rows
    ]
    for (r, c), cell in tbl.get_celld().items():
        cell.PAD = 0.038
        cell.set_edgecolor(_PRINT["hairline"])
        cell.set_linewidth(0.55)
        if r == 0:
            cell.set_height(hdr_h)
            cell.set_facecolor(_PRINT["accent_soft"])
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color(_PRINT["accent"])
        else:
            cell.set_height(row_heights[r - 1])
            cell.set_facecolor("#FFFFFF" if r % 2 else "#F8FAFC")
            cell.get_text().set_color(_PRINT["ink"])
            if c in (0, 2, 3, 4, 5, 6, 7):
                cell.get_text().set_family("monospace")


def _build_cover_and_bom_pages(data: PDFReportData) -> list[Figure]:
    """Build Page 1 (Summary + Schematic + BOM) and overflow BOM pages if needed."""
    pages: list[Figure] = []
    fig = _new_page()

    # Top title banner (true geometric circular corners via physical-inch axes)
    banner_w, banner_h = 0.87, 0.066
    banner_y = 0.892
    banner = fig.add_axes([0.065, banner_y, banner_w, banner_h])
    _draw_rounded_box(
        banner,
        fig_w_frac=banner_w,
        fig_h_frac=banner_h,
        radius_in=0.09,
        facecolor=_PRINT["accent_soft"],
        edgecolor=_PRINT["accent"],
        lw=1.0,
    )
    banner.text(0.025, 0.67, "FilterBench Engineering Design Report",
                fontsize=13, fontweight="bold", color=_PRINT["accent"], transform=banner.transAxes, va="center")
    sub_limit = 56 if data.verify_badge else 84
    sub_text = _clip_line(f"{data.project_name}  ·  {data.title}", sub_limit)
    banner.text(0.025, 0.26, sub_text,
                fontsize=9.1, fontweight="bold", color=_PRINT["ink"], transform=banner.transAxes, va="center")
    if data.verify_badge:
        banner.text(0.975, 0.50, _clip_line(data.verify_badge, 32), fontsize=8.3, fontweight="bold",
                    color=_PRINT["badge_fg"], ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=0.35", facecolor=_PRINT["badge_bg"],
                              edgecolor="#86EFAC", lw=0.8),
                    transform=banner.transAxes)

    # 2-column Specification Summary Table with cell wrapping (zero overflow)
    spec_rows = data.spec_summary or [("Design", data.title), ("Domain", data.domain.upper())]
    half = (len(spec_rows) + 1) // 2
    left_s = spec_rows[:half]
    right_s = spec_rows[half:]
    spec_col_widths = [0.16, 0.34, 0.16, 0.34]
    spec_col_chars = [16, 33, 16, 33]
    table_rows: list[list[str]] = []
    for i in range(half):
        k1, v1 = left_s[i]
        k2, v2 = right_s[i] if i < len(right_s) else ("", "")
        table_rows.append([
            _wrap_cell(k1, spec_col_chars[0]),
            _wrap_cell(v1, spec_col_chars[1]),
            _wrap_cell(k2, spec_col_chars[2]),
            _wrap_cell(v2, spec_col_chars[3]),
        ])

    spec_row_h_in = [
        _row_height_in(_row_line_count(row), base_in=0.205, extra_line_in=0.125)
        for row in table_rows
    ]
    spec_total_in = max(0.45, sum(spec_row_h_in))
    spec_h = min(0.22, spec_total_in / PAGE_H)
    spec_top = banner_y - 0.028
    spec_y = spec_top - spec_h
    ax_sp = fig.add_axes([0.065, spec_y, 0.87, spec_h])
    ax_sp.axis("off")
    ax_sp.text(0.0, 1.03, "Design Specification", fontsize=9.5, fontweight="bold",
               color=_PRINT["accent"], transform=ax_sp.transAxes, va="bottom")
    stbl = ax_sp.table(
        cellText=table_rows,
        colWidths=spec_col_widths,
        loc="upper center",
        cellLoc="left",
    )
    stbl.auto_set_font_size(False)
    stbl.set_fontsize(7.5)
    sp_ax_in = spec_h * PAGE_H
    for (r, c), cell in stbl.get_celld().items():
        cell.PAD = 0.045
        cell.set_height(spec_row_h_in[r] / sp_ax_in)
        cell.set_edgecolor(_PRINT["hairline"])
        cell.set_linewidth(0.5)
        if c in (0, 2):
            cell.set_facecolor(_PRINT["band_bg"])
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color(_PRINT["muted"])
        else:
            cell.set_facecolor("#FFFFFF")
            cell.get_text().set_color(_PRINT["ink"])

    # CLI command strip (auto-sized height + crisp geometric rounded corners)
    cli_lines = textwrap.wrap(f"$ {data.cli_command or 'filterbench'}", width=92) or ["$ filterbench"]
    if len(cli_lines) > 3:
        cli_lines = cli_lines[:2] + [_clip_line(" ".join(cli_lines[2:]), 92)]
    cli_h_in = 0.17 + 0.13 * len(cli_lines)
    cli_h = cli_h_in / PAGE_H
    cli_y = spec_y - 0.014 - cli_h
    ax_cli = fig.add_axes([0.065, cli_y, 0.87, cli_h])
    _draw_rounded_box(
        ax_cli,
        fig_w_frac=0.87,
        fig_h_frac=cli_h,
        radius_in=0.06,
        facecolor="#F8FAFC",
        edgecolor=_PRINT["hairline"],
        lw=0.7,
    )
    ax_cli.text(0.015, 0.50, "\n".join(cli_lines), fontsize=6.8, family="monospace",
                color=_PRINT["ink"], va="center", transform=ax_cli.transAxes)

    # Vector Circuit Schematic + Height-Aware Paginated BOM
    bom_rows = data.schematic.bom if data.schematic is not None else []
    wrapped_bom = [_wrap_bom_row(r) for r in bom_rows]
    if data.schematic is not None:
        sch_h = 0.238
        sch_y = cli_y - sch_h - 0.028
        ax_sch = fig.add_axes([0.065, sch_y, 0.87, sch_h])
        fig.text(0.065, sch_y + sch_h + 0.005, "Circuit Schematic (Vector)",
                 fontsize=9.5, fontweight="bold", color=_PRINT["accent"])
        _draw_schematic_vector(ax_sch, data.schematic)

        bom_top = sch_y - 0.026
        bom_bot = 0.062
        bom_avail_h = max(0.08, bom_top - bom_bot)
        bom_avail_in = bom_avail_h * PAGE_H

        # Fit as many wrapped BOM rows onto Page 1 as physically fit above the footer
        bom_first: list[list[str]] = []
        used_in = _row_height_in(1, base_in=0.22)  # header row
        split_idx = 0
        for row in wrapped_bom:
            rh = _row_height_in(_row_line_count(row), base_in=0.205, extra_line_in=0.125)
            if used_in + rh <= bom_avail_in + 1e-6 or not bom_first:
                bom_first.append(row)
                used_in += rh
                split_idx += 1
            else:
                break
        bom_rest = wrapped_bom[split_idx:]
        if bom_first:
            ax_bom = fig.add_axes([0.065, bom_bot, 0.87, bom_avail_h])
            _draw_bom_table(ax_bom, bom_first, ax_height_in=bom_avail_in)
        pages.append(fig)

        # Overflow BOM pages sized dynamically by wrapped row height
        ov_h = 0.835
        ov_in = ov_h * PAGE_H
        idx_r = 0
        while idx_r < len(bom_rest):
            chunk: list[list[str]] = []
            used_ov = _row_height_in(1, base_in=0.22)
            while idx_r < len(bom_rest):
                rh = _row_height_in(_row_line_count(bom_rest[idx_r]), base_in=0.205, extra_line_in=0.125)
                if used_ov + rh <= ov_in + 1e-6 or not chunk:
                    chunk.append(bom_rest[idx_r])
                    used_ov += rh
                    idx_r += 1
                else:
                    break
            bf = _new_page()
            ax_b2 = bf.add_axes([0.065, 0.075, 0.87, ov_h])
            _draw_bom_table(ax_b2, chunk, ax_height_in=ov_in, heading="Bill of Materials (Continued)")
            pages.append(bf)
    else:
        # Digital IIR/FIR: place network description cleanly on cover page
        note_h = max(0.20, cli_y - 0.085)
        ax_note = fig.add_axes([0.065, 0.070, 0.87, note_h])
        ax_note.axis("off")
        ax_note.text(0.0, 0.98, "Filter Realization Summary", fontsize=9.5,
                     fontweight="bold", color=_PRINT["accent"], va="top", transform=ax_note.transAxes)
        txt = data.network_details or f"{data.title}\nDigital domain realization (no analog LC/op-amp schematic)."
        wrapped = "\n".join(textwrap.fill(ln, width=92) for ln in txt.splitlines())
        ax_note.text(0.0, 0.90, wrapped, fontsize=7.9, family="monospace",
                     color=_PRINT["ink"], va="top", transform=ax_note.transAxes)
        pages.append(fig)

    return pages


def _style_print_ax(ax, *, polar: bool = False) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.tick_params(colors=_PRINT["muted"], labelsize=8)
    ax.xaxis.label.set_color(_PRINT["ink"])
    ax.yaxis.label.set_color(_PRINT["ink"])
    ax.title.set_color(_PRINT["ink"])
    if polar:
        ax.spines["polar"].set_color(_PRINT["spine"])
    else:
        for sp in ax.spines.values():
            sp.set_color(_PRINT["spine"])
    ax.grid(True, which="both", color=_PRINT["grid"], linewidth=0.65)


def _build_bode_page(data: PDFReportData) -> Figure | None:
    """Page 2: Full printable vector S-Parameters / Bode Analysis."""
    if data.f_hz is None or data.s21_db is None:
        return None
    fig = _new_page()
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.0, 1.0],
                          left=0.11, right=0.935, top=0.905, bottom=0.095, hspace=0.28)
    ax_mag = fig.add_subplot(gs[0])
    ax_ph = fig.add_subplot(gs[1], sharex=ax_mag)
    ax_gd = fig.add_subplot(gs[2], sharex=ax_mag)

    f_div, f_unit = _freq_scale_unit(data.f_hz, data.cutoff_hz)
    x = data.f_hz / f_div

    if data.base_s21_db is not None:
        ax_mag.plot(x, data.base_s21_db, color=_PRINT["base"], lw=1.2, alpha=0.8,
                    ls="-", label="Base S21 (ideal)", zorder=2)
    if data.base_s11_db is not None:
        ax_mag.plot(x, data.base_s11_db, color=_PRINT["base"], lw=1.0, alpha=0.7,
                    ls="--", label="Base S11 (ideal)", zorder=2)
    lbl = "S21 (dB)" if data.s11_db is not None else "|H(f)| (dB)"
    ax_mag.plot(x, data.s21_db, color=_PRINT["s21"], lw=1.8, label=lbl, zorder=4)
    if data.s11_db is not None:
        ax_mag.plot(x, data.s11_db, color=_PRINT["s11"], lw=1.4, label="S11 (dB)", zorder=3)

    finite_mag = data.s21_db[np.isfinite(data.s21_db)]
    if finite_mag.size:
        y_top = max(2.0, min(20.0, float(np.max(finite_mag)) + 2.0))
        min_mag = float(np.min(finite_mag))
        p5_mag = float(np.percentile(finite_mag, 5))
        target_lo = min(p5_mag - 12.0, max(-100.0, min_mag - 6.0))
        y_lo = max(-100.0, min(-60.0, math.floor(target_lo / 5.0) * 5.0))
        ax_mag.set_ylim(y_lo, y_top)
    ax_mag.set_ylabel("Magnitude (dB)", fontsize=9)
    ax_mag.set_title(_clip_line(f"Frequency Response / S-Parameters — {data.title}", 72),
                     fontsize=10.2, fontweight="bold", pad=8)
    ax_mag.legend(loc="lower left", fontsize=8, framealpha=0.92, edgecolor=_PRINT["hairline"])
    _style_print_ax(ax_mag)

    # Derived synthesis special points on printable Bode Magnitude
    if data.cutoff_hz and data.cutoff_hz > 0 and data.f_hz[0] <= data.cutoff_hz <= data.f_hz[-1]:
        y_fc = float(np.interp(data.cutoff_hz, data.f_hz, data.s21_db))
        x_fc = data.cutoff_hz / f_div
        if math.isfinite(y_fc):
            # Pick horizontal side so callout stays well inside the axes borders
            if data.log_freq and data.f_hz[0] > 0:
                frac = (math.log10(data.cutoff_hz) - math.log10(data.f_hz[0])) / max(
                    1e-9, math.log10(data.f_hz[-1]) - math.log10(data.f_hz[0])
                )
            else:
                frac = (data.cutoff_hz - data.f_hz[0]) / max(1e-9, data.f_hz[-1] - data.f_hz[0])
            fc_dx, fc_ha = (8, "left") if frac < 0.32 else (-8, "right")
            ax_mag.plot([x_fc], [y_fc], marker="o", ms=5.0, mfc=_PRINT["s21"], mec="#FFFFFF", mew=0.9, zorder=6)
            ax_mag.annotate(
                f"fc: {x_fc:.3g} {f_unit} ({y_fc:.1f} dB)",
                xy=(x_fc, y_fc), xytext=(fc_dx, -14), textcoords="offset points",
                fontsize=7.2, fontweight="bold", ha=fc_ha, va="top", color=_PRINT["ink"],
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=_PRINT["s21"], lw=0.7),
            )
    if data.notch_freqs_hz:
        for k, fz in enumerate(sorted({z for z in data.notch_freqs_hz if data.f_hz[0] <= z <= data.f_hz[-1]})[:3]):
            xz = fz / f_div
            win = np.abs(data.f_hz - fz) <= 0.06 * fz
            yz = float(np.min(data.s21_db[win])) if np.any(win) else float(np.interp(fz, data.f_hz, data.s21_db))
            y_lo, y_hi = ax_mag.get_ylim()
            yp = max(y_lo + 2.0, min(y_hi - 2.0, yz))
            if data.log_freq and data.f_hz[0] > 0:
                z_frac = (math.log10(fz) - math.log10(data.f_hz[0])) / max(
                    1e-9, math.log10(data.f_hz[-1]) - math.log10(data.f_hz[0])
                )
            else:
                z_frac = (fz - data.f_hz[0]) / max(1e-9, data.f_hz[-1] - data.f_hz[0])
            nz_dx, nz_ha = (-6, "right") if z_frac > 0.78 else (5, "left")
            ax_mag.plot([xz], [yp], marker="v", ms=5.0, mfc=_PRINT["freq_col"], mec="#FFFFFF", mew=0.8, zorder=6)
            ax_mag.annotate(
                f"fz{k + 1}: {xz:.3g} {f_unit}",
                xy=(xz, yp), xytext=(nz_dx, 10 + (k % 2) * 12), textcoords="offset points",
                fontsize=7.0, fontweight="bold", ha=nz_ha, va="bottom", color=_PRINT["ink"],
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=_PRINT["freq_col"], lw=0.7),
            )

    if data.base_phase_deg is not None:
        ax_ph.plot(x, data.base_phase_deg, color=_PRINT["base"], lw=1.1, ls="--", label="Base Phase")
    if data.phase_deg is not None:
        ax_ph.plot(x, data.phase_deg, color=_PRINT["phase"], lw=1.4, label="Phase (deg)")
    ax_ph.set_ylabel("Phase (deg)", fontsize=9)
    _style_print_ax(ax_ph)

    if data.group_delay_s is not None:
        gd = np.asarray(data.group_delay_s, dtype=float)
        finite = gd[np.isfinite(gd)]
        lo = hi = None
        if finite.size >= 4:
            lo, hi = np.percentile(finite, [1, 99])
            gd = np.clip(gd, lo, hi)
        gd_mul, gd_unit = _delay_scale_unit(gd)
        if data.base_gd_s is not None:
            bgd = np.asarray(data.base_gd_s, dtype=float)
            if lo is not None and hi is not None:
                bgd = np.clip(bgd, lo, hi)
            ax_gd.plot(x, bgd * gd_mul, color=_PRINT["base"], lw=1.1, ls="--", label="Base Delay")
        ax_gd.plot(x, gd * gd_mul, color=_PRINT["gd"], lw=1.4, label=f"Delay ({gd_unit})")
        ax_gd.set_ylabel(f"Delay ({gd_unit})", fontsize=9)
    _style_print_ax(ax_gd)

    if data.log_freq and np.all(x > 0):
        for ax in (ax_mag, ax_ph, ax_gd):
            ax.set_xscale("log")
    for fc in (data.cutoff_hz, data.cutoff2_hz):
        if fc and fc > 0:
            xc = fc / f_div
            for ax in (ax_mag, ax_ph, ax_gd):
                ax.axvline(xc, color=_PRINT["muted"], ls="--", lw=0.9, alpha=0.75)

    ax_gd.set_xlabel(f"Frequency ({f_unit})", fontsize=9)
    return fig


def _build_rf_and_time_page(data: PDFReportData) -> Figure:
    """Page 3: 2×2 grid — Smith Chart, Polar, Pole-Zero/FIR Taps, and Time Domain."""
    fig = _new_page()
    gs = fig.add_gridspec(2, 2, left=0.095, right=0.905, top=0.902, bottom=0.140,
                          wspace=0.35, hspace=0.38)

    # 1. Smith Chart (Top-Left)
    ax_sm = fig.add_subplot(gs[0, 0])
    for r in (0.0, 0.2, 0.5, 1.0, 2.0, 5.0):
        (cx, _), rad = constant_r_circle(r)
        t = np.linspace(0.0, 2.0 * np.pi, 361)
        ax_sm.plot(cx + rad * np.cos(t), rad * np.sin(t), color=_PRINT["spine"], lw=0.55, alpha=0.6)
    for xv in (0.25, 0.5, 1.0, 2.0):
        for sx in (+xv, -xv):
            (cx, cy), rad = constant_x_circle(sx)
            g0 = (1j * sx - 1.0) / (1j * sx + 1.0)
            a_open = math.atan2(0.0 - cy, 1.0 - cx)
            a_rim = math.atan2(g0.imag - cy, g0.real - cx)
            da = (a_rim - a_open + math.pi) % (2.0 * math.pi) - math.pi
            ang = np.linspace(a_open, a_open + da, 180)
            ax_sm.plot(cx + rad * np.cos(ang), cy + rad * np.sin(ang),
                       color=_PRINT["spine"], lw=0.55, alpha=0.6)
    t = np.linspace(0.0, 2.0 * np.pi, 361)
    ax_sm.plot(np.cos(t), np.sin(t), color=_PRINT["ink"], lw=1.0)
    ax_sm.plot([-1.0, 1.0], [0.0, 0.0], color=_PRINT["ink"], lw=0.6, alpha=0.5)
    if data.base_s11_complex is not None:
        g = np.asarray(data.base_s11_complex, dtype=complex)
        ok = np.isfinite(g)
        ax_sm.plot(g.real[ok], g.imag[ok], color=_PRINT["base"], lw=1.0, label="Base S11")
    if data.s11_complex is not None:
        g = np.asarray(data.s11_complex, dtype=complex)
        ok = np.isfinite(g)
        ax_sm.plot(g.real[ok], g.imag[ok], color=_PRINT["s11"], lw=1.5, label="S11")
        ax_sm.legend(loc="upper right", fontsize=7, framealpha=0.9)
    else:
        ax_sm.text(0.0, -0.35, "Smith chart applies to Passive LC ladders",
                   ha="center", va="center", fontsize=7.5, color=_PRINT["muted"])
    ax_sm.set_xlim(-1.08, 1.08)
    ax_sm.set_ylim(-1.08, 1.08)
    ax_sm.set_aspect("equal")
    ax_sm.set_xlabel("Re(Γ)", fontsize=8)
    ax_sm.set_ylabel("Im(Γ)", fontsize=8)
    ax_sm.set_title(f"Smith Chart (R0 = {data.r0:g} Ω)", fontsize=9.2, fontweight="bold")
    _style_print_ax(ax_sm)
    ax_sm.grid(False)

    # 2. Polar Response (Top-Right)
    ax_pol = fig.add_subplot(gs[0, 1], projection="polar")
    if data.s21_db is not None and data.phase_deg is not None:
        mag = 10.0 ** (np.asarray(data.s21_db, float) / 20.0)
        theta = np.radians(data.phase_deg)
        ax_pol.plot(theta, mag, color=_PRINT["s21"], lw=1.4)
        if data.cutoff_hz and data.f_hz is not None and len(data.f_hz):
            i = int(np.argmin(np.abs(data.f_hz - data.cutoff_hz)))
            ax_pol.plot(theta[i], mag[i], marker="o", ms=5.5, color=_PRINT["phase"], label="fc")
            ax_pol.legend(loc="upper right", fontsize=7)
    ax_pol.set_title("Polar Response H(jω)", fontsize=9.2, fontweight="bold", pad=12)
    _style_print_ax(ax_pol, polar=True)

    # 3. Pole-Zero Map or FIR Taps (Bottom-Left)
    ax_pz = fig.add_subplot(gs[1, 0])
    if data.fir_taps is not None and len(data.fir_taps):
        n = np.arange(len(data.fir_taps))
        ml, sl, _ = ax_pz.stem(n, data.fir_taps, basefmt=" ")
        sl.set_color(_PRINT["s21"])
        ml.set_color(_PRINT["phase"])
        ax_pz.set_title(f"FIR Impulse Taps ({len(data.fir_taps)}, {data.fir_window})",
                        fontsize=9.2, fontweight="bold")
        ax_pz.set_xlabel("Sample n", fontsize=8)
        ax_pz.set_ylabel("h[n]", fontsize=8)
        _style_print_ax(ax_pz)
    else:
        poles = np.asarray(data.poles, dtype=complex) if data.poles is not None else np.array([], dtype=complex)
        zeros = np.asarray(data.zeros, dtype=complex) if data.zeros is not None else np.array([], dtype=complex)
        rad = 1.0 if data.pz_domain == "z" else (2.0 * math.pi * data.cutoff_hz if data.cutoff_hz else None)
        if data.pz_domain == "z":
            pz_scale, pz_unit = 1.0, ""
        else:
            mags = []
            if len(poles):
                mags.append(float(np.max(np.abs(poles))))
            if len(zeros):
                mags.append(float(np.max(np.abs(zeros))))
            if rad:
                mags.append(float(rad))
            pz_scale, pz_unit = _omega_scale_unit(max(mags) if mags else 1.0)

        p_s = poles / pz_scale
        z_s = zeros / pz_scale
        if len(p_s):
            ax_pz.scatter(p_s.real, p_s.imag, marker="x", s=55, lw=1.5, color=_PRINT["phase"], label="Poles")
        if len(z_s):
            ax_pz.scatter(z_s.real, z_s.imag, marker="o", s=50, lw=1.4,
                          facecolors="none", edgecolors=_PRINT["s21"], label="Zeros")
        ax_pz.axhline(0, color=_PRINT["spine"], lw=0.8)
        ax_pz.axvline(0, color=_PRINT["spine"], lw=0.8)
        if rad:
            t = np.linspace(0, 2 * np.pi, 361)
            r_s = rad / pz_scale
            ax_pz.plot(r_s * np.cos(t), r_s * np.sin(t), color=_PRINT["muted"], ls=":", lw=0.9)
        ax_pz.set_aspect("equal", adjustable="datalim")
        ax_pz.set_xlabel("Re(z)" if data.pz_domain == "z" else f"Real (σ, {pz_unit})", fontsize=8)
        ax_pz.set_ylabel("Im(z)" if data.pz_domain == "z" else f"Imag (jω, {pz_unit})", fontsize=8)
        ax_pz.set_title(f"{data.pz_domain}-Plane Pole-Zero Map", fontsize=9.2, fontweight="bold")
        if len(poles) or len(zeros):
            ax_pz.legend(loc="upper right", fontsize=7)
        _style_print_ax(ax_pz)

    # 4. Time-Domain Step & Impulse Response (Bottom-Right)
    ax_tm = fig.add_subplot(gs[1, 1])
    if data.step_t is not None and data.step_y is not None and len(data.step_t):
        t_max = float(max(
            data.step_t[-1],
            data.imp_t[-1] if (data.imp_t is not None and len(data.imp_t)) else 0.0,
        ))
        scale, unit = _time_scale_unit(t_max)
        ln_step, = ax_tm.plot(data.step_t * scale, data.step_y, color=_PRINT["s21"], lw=1.5, label="Step")
        ax_tm.set_ylabel("Step Response", fontsize=8, color=_PRINT["s21"])
        ax_tm.set_xlabel(f"Time ({unit})", fontsize=8)
        _style_print_ax(ax_tm)
        legend_handles = [ln_step]
        if data.imp_t is not None and data.imp_y is not None and len(data.imp_t):
            imp_arr = np.asarray(data.imp_y, dtype=float)
            peak_imp = float(np.max(np.abs(imp_arr))) if imp_arr.size else 0.0
            if peak_imp > 0.0 and (peak_imp >= 1e4 or peak_imp < 1e-2):
                imp_exp = int(math.floor(math.log10(peak_imp)))
                imp_div = 10.0 ** imp_exp
                imp_ylabel = f"Impulse / Ringing ({_pow10_label(imp_exp)})"
            else:
                imp_div = 1.0
                imp_ylabel = "Impulse / Ringing"

            ax_imp = ax_tm.twinx()
            ln_imp, = ax_imp.plot(
                data.imp_t * scale, imp_arr / imp_div,
                color=_PRINT["phase"], lw=1.2, alpha=0.88, label="Impulse",
            )
            legend_handles.append(ln_imp)
            ax_imp.axhline(0.0, color=_PRINT["phase"], lw=0.5, ls=":", alpha=0.45)
            ax_imp.set_ylabel(imp_ylabel, fontsize=7.8, color=_PRINT["phase"])
            ax_imp.tick_params(colors=_PRINT["phase"], labelsize=7.5)
            ax_imp.ticklabel_format(style="plain", axis="y")
            ax_imp.spines["right"].set_color(_PRINT["phase"])
            try:
                ring = analyze_ringing(TimeResponse(t=np.asarray(data.imp_t, float), y=imp_arr))
                band_y = (ring.settle_band * abs(ring.peak_value)) / imp_div
                if band_y > 0.0:
                    ax_imp.axhspan(-band_y, band_y, color=_PRINT["phase"], alpha=0.07)
                if ring.first_undershoot is not None and ring.first_undershoot_time_s is not None and ring.ringing_ratio_pct >= 0.5:
                    ax_imp.plot(
                        [ring.first_undershoot_time_s * scale], [ring.first_undershoot / imp_div],
                        marker="v", ms=4.5, mfc=_PRINT["freq_col"], mec="#FFFFFF", mew=0.6, zorder=6,
                    )
                # Place compact 2-line ringing summary cleanly BELOW the subplot x-axis
                # so it never overlaps any curve, negative lobe marker, or axis ticks.
                ring_line1 = f"Filter Ringing ({ring.severity}): 1st lobe {ring.ringing_ratio_pct:.1f}% · {ring.ringing_energy_pct:.1f}% energy"
                if ring.pre_ringing_pct >= 0.5:
                    ring_line1 += f" · pre {ring.pre_ringing_pct:.1f}%"
                ring_parts2: list[str] = []
                if ring.ringing_freq_hz is not None and ring.ringing_freq_hz > 0.0:
                    rf_div, rf_u = _freq_scale_unit(np.array([ring.ringing_freq_hz]), ring.ringing_freq_hz)
                    ring_parts2.append(f"f_ring {ring.ringing_freq_hz / rf_div:.3g} {rf_u}")
                if ring.settling_time_s is not None and ring.settling_time_s > 0.0:
                    st_mul, st_u = _time_scale_unit(ring.settling_time_s)
                    band_pct = int(round(ring.settle_band * 100.0))
                    ring_parts2.append(f"±{band_pct}% settle {ring.settling_time_s * st_mul:.3g} {st_u}")
                ring_caption = ring_line1 + ("\n" + " · ".join(ring_parts2) if ring_parts2 else "")
                ax_tm.text(
                    0.50, -0.22, ring_caption,
                    transform=ax_tm.transAxes, ha="center", va="top",
                    fontsize=6.5, fontweight="bold", color=_PRINT["ink"],
                    bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5F5",
                              edgecolor=_PRINT["phase"], lw=0.65, alpha=0.96),
                    zorder=7,
                )
            except ValueError:
                pass
        ax_tm.legend(
            legend_handles, [h.get_label() for h in legend_handles],
            loc="upper right", fontsize=6.8, framealpha=0.92, edgecolor=_PRINT["hairline"],
        )
        ax_tm.set_title("Time-Domain Step & Impulse Ringing", fontsize=9.2, fontweight="bold", pad=8)
    else:
        ax_tm.text(0.5, 0.5, "Time-domain response unavailable", ha="center", va="center",
                   fontsize=8, color=_PRINT["muted"], transform=ax_tm.transAxes)
        ax_tm.set_title("Time-Domain Response", fontsize=9.2, fontweight="bold")
        _style_print_ax(ax_tm)

    return fig


def _build_logs_pages(data: PDFReportData) -> list[Figure]:
    """Page 4+: Network realization details and complete auto-paginated App Logs."""
    sections: list[tuple[str, list[str]]] = []
    if data.network_details.strip():
        wrapped_net: list[str] = []
        for raw in data.network_details.rstrip().splitlines():
            wrapped_net.extend(textwrap.wrap(raw, width=96, replace_whitespace=False) or [""])
        sections.append(("Network Realization & Element Report", wrapped_net))

    log_body = data.logs_text.strip() or "(No application log entries recorded.)"
    wrapped_logs: list[str] = []
    for raw in log_body.splitlines():
        wrapped_logs.extend(textwrap.wrap(raw, width=96, replace_whitespace=False) or [""])
    sections.append(("Application Logs & Verification History", wrapped_logs))

    # Flatten into tagged display lines for clean pagination
    flat: list[tuple[str, str]] = []
    for title, lines in sections:
        flat.append(("HEADER", title))
        for ln in lines:
            flat.append(("LINE", ln))
        flat.append(("SPACER", ""))

    lines_per_page = 56
    pages: list[Figure] = []
    idx = 0
    page_chunk = 0
    while idx < len(flat):
        fig = _new_page()
        ax = fig.add_axes([0.065, 0.065, 0.87, 0.86])
        ax.axis("off")

        y = 0.99
        dy = 0.0165
        count = 0
        if page_chunk > 0 and flat[idx][0] != "HEADER":
            ax.text(0.0, y, "Application Logs (Continued)", fontsize=9.5,
                    fontweight="bold", color=_PRINT["accent"], va="top", transform=ax.transAxes)
            y -= dy * 1.6
            count += 2

        while idx < len(flat) and count < lines_per_page:
            kind, text = flat[idx]
            idx += 1
            if kind == "HEADER":
                if count > lines_per_page - 4:
                    idx -= 1
                    break
                ax.text(0.0, y, text, fontsize=9.8, fontweight="bold",
                        color=_PRINT["accent"], va="top", transform=ax.transAxes)
                y -= dy * 1.55
                count += 2
            elif kind == "SPACER":
                y -= dy * 0.65
                count += 1
            else:
                ax.text(0.005, y, text, fontsize=7.4, family="monospace",
                        color=_PRINT["ink"], va="top", transform=ax.transAxes)
                y -= dy
                count += 1

        pages.append(fig)
        page_chunk += 1

    return pages


def export_pdf_report(data: PDFReportData, path: str | Path) -> Path:
    """Render and atomically write a complete multi-page printable PDF report.

    If ``path`` is an existing directory, a timestamped filename
    ``<project_name>_YYYYMMDD_HHMMSS.pdf`` is generated inside it automatically.
    """
    dest = Path(path)
    if dest.exists() and dest.is_dir():
        stem = data.project_name or "filterbench_report"
        dest = dest / timestamped_filename(stem, ".pdf")
    elif dest.suffix.lower() != ".pdf":
        dest = dest.with_suffix(".pdf")
    dest.parent.mkdir(parents=True, exist_ok=True)

    timestamp = data.generated_at or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    pages: list[Figure] = []
    pages.extend(_build_cover_and_bom_pages(data))
    bode_fig = _build_bode_page(data)
    if bode_fig is not None:
        pages.append(bode_fig)
    pages.append(_build_rf_and_time_page(data))
    pages.extend(_build_logs_pages(data))

    total = len(pages)
    for page_idx, fig in enumerate(pages, start=1):
        _stamp_chrome(
            fig,
            project_name=data.project_name,
            title=data.title,
            timestamp=timestamp,
            page_num=page_idx,
            total_pages=total,
            is_cover=(page_idx == 1),
        )

    fd, tmp_name = tempfile.mkstemp(prefix=".fb_report_", suffix=".pdf", dir=str(dest.parent))
    os.close(fd)
    try:
        with PdfPages(tmp_name) as pdf:
            for fig in pages:
                pdf.savefig(fig, dpi=150, facecolor=_PRINT["paper"])
            meta = pdf.infodict()
            meta["Title"] = f"FilterBench Report — {data.title}"
            meta["Author"] = f"FilterBench v{__version__}"
            meta["Subject"] = f"Filter Synthesis, Schematic, BOM, S-Parameters & Logs ({data.project_name})"
            meta["Creator"] = f"FilterBench v{__version__}"
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    finally:
        for fig in pages:
            fig.clf()

    return dest
