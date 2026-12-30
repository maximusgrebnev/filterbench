"""Object-oriented Matplotlib Qt6 plot canvas with derived special points, zoom/pan, click-to-pin, and export."""
from __future__ import annotations

import csv
import io
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
# Import PySide6 BEFORE matplotlib's QtAgg backend so matplotlib binds to PySide6.
from PySide6.QtCore import QEvent, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication, QSizePolicy
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle

from ..core.timedomain import RingingMetrics, TimeResponse, analyze_ringing
from ..plotting import FreeSpacePlacer, apply_group_delay_ylim, passband_freq_mask
from ..smith import constant_r_circle, constant_x_circle
from .i18n import get_language as get_global_language, normalize_language
from .theme import DARK_PALETTE


_RING_SEV_RU: dict[str, str] = {
    "None (Aperiodic)": "Нет (апериодический)",
    "Minimal": "Минимальный",
    "Low": "Низкий",
    "Moderate": "Умеренный",
    "High": "Высокий",
    "Severe": "Сильный",
}


def freq_scale_unit(f_hz: np.ndarray, ref_hz: float | None = None) -> tuple[float, str]:
    """Choose clean SI frequency divisor and label (Hz / kHz / MHz / GHz)."""
    ref = ref_hz if (ref_hz and ref_hz > 0) else (
        float(np.max(f_hz)) if len(f_hz) else 1.0)
    if ref >= 1e9:
        return 1e9, "GHz"
    if ref >= 1e6:
        return 1e6, "MHz"
    if ref >= 1e3:
        return 1e3, "kHz"
    return 1.0, "Hz"


def delay_scale_unit(gd_s: np.ndarray) -> tuple[float, str]:
    """Choose clean SI group-delay multiplier and label (s / ms / µs / ns)."""
    finite = gd_s[np.isfinite(gd_s)]
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    if peak == 0.0 or peak >= 1.0:
        return 1.0, "s"
    if peak >= 1e-3:
        return 1e3, "ms"
    if peak >= 1e-6:
        return 1e6, "µs"
    return 1e9, "ns"


def _fmt_freq_compact(f_hz: float) -> str:
    if not math.isfinite(f_hz) or f_hz <= 0:
        return "0 Hz"
    if f_hz >= 1e9:
        return f"{f_hz / 1e9:.3g} GHz"
    if f_hz >= 1e6:
        return f"{f_hz / 1e6:.3g} MHz"
    if f_hz >= 1e3:
        return f"{f_hz / 1e3:.3g} kHz"
    return f"{f_hz:.3g} Hz"


def _interp_y(x_arr: np.ndarray, y_arr: np.ndarray, x0: float) -> float | None:
    if len(x_arr) < 2 or not (x_arr[0] <= x0 <= x_arr[-1]):
        return None
    val = float(np.interp(x0, x_arr, y_arr))
    return val if math.isfinite(val) else None


def _compute_step_metrics(t: np.ndarray, y: np.ndarray) -> dict[str, float | None]:
    """Derive steady-state value, peak overshoot, and 10%-90% rise time from step response."""
    out: dict[str, float | None] = {
        "y_ss": None, "t_peak": None, "y_peak": None,
        "overshoot_pct": None, "t10": None, "t90": None, "rise_time": None,
    }
    if len(t) < 8:
        return out
    finite = np.isfinite(t) & np.isfinite(y)
    if np.count_nonzero(finite) < 8:
        return out
    t_f, y_f = t[finite], y[finite]
    tail = y_f[max(0, int(0.85 * len(y_f))):]
    y_ss = float(np.mean(tail))
    out["y_ss"] = y_ss

    max_abs = float(np.max(np.abs(y_f))) if y_f.size else 0.0
    if max_abs > 0.0 and abs(y_ss) > max(1e-4, 0.05 * max_abs):
        # Compare signed polarity so inverting responses still detect peak properly
        sgn = 1.0 if y_ss >= 0 else -1.0
        idx_pk = int(np.argmax(sgn * y_f))
        y_pk = float(y_f[idx_pk])
        t_pk = float(t_f[idx_pk])
        out["t_peak"] = t_pk
        out["y_peak"] = y_pk
        os_pct = (sgn * y_pk - abs(y_ss)) / abs(y_ss) * 100.0
        if os_pct > 0.2:
            out["overshoot_pct"] = float(os_pct)
        # 10% and 90% first crossings
        norm = (sgn * y_f) / abs(y_ss)
        i10 = np.where(norm >= 0.10)[0]
        i90 = np.where(norm >= 0.90)[0]
        if i10.size and i90.size and i90[0] > i10[0]:
            def _cross(idx: int, lvl: float) -> float:
                if idx == 0:
                    return float(t_f[0])
                n0, n1 = float(norm[idx - 1]), float(norm[idx])
                if abs(n1 - n0) < 1e-12:
                    return float(t_f[idx])
                frac = (lvl - n0) / (n1 - n0)
                return float(t_f[idx - 1] + frac * (t_f[idx] - t_f[idx - 1]))
            t10 = _cross(int(i10[0]), 0.10)
            t90 = _cross(int(i90[0]), 0.90)
            out["t10"] = t10
            out["t90"] = t90
            out["rise_time"] = max(0.0, t90 - t10)
    return out


class PlotCanvas(FigureCanvasQTAgg):
    """High-contrast Matplotlib canvas with derived synthesis markers, zoom/pan, click-to-pin & export."""

    cursor_moved = Signal(str)
    pins_changed = Signal(int)
    view_changed = Signal(bool)

    def __init__(self, palette: dict | None = None,
                 figsize=(8.0, 5.2), dpi: int = 100,
                 language: str | None = None):
        self._pal = palette or DARK_PALETTE
        self._lang = normalize_language(language) if language is not None else None
        self.fig = Figure(
            figsize=figsize, dpi=dpi, facecolor=self._pal["plot_bg"],
            layout="constrained",
        )
        self._apply_layout_margins()
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setStyleSheet("background: transparent; border: none;")
        self._axes: dict[str, Any] = {}
        self._derived_points: list[dict[str, Any]] = []
        self._last_ringing: RingingMetrics | None = None
        self._deferred_render: Any = None
        self._flushing_deferred: bool = False
        self._trackers: dict[Any, dict[str, Any]] = {}
        self._plate_groups: list[dict[str, Any]] = []
        self._relayout_in_progress: bool = False
        self._orig_limits: dict[Any, dict[str, Any]] = {}
        self._target_limits: dict[Any, tuple[tuple[float, float], tuple[float, float]]] = {}
        self._shared_x_axes: list[Any] = []
        self._zoomed: bool = False
        self._layout_paused: bool = False
        self._pan_state: dict[str, Any] | None = None
        self._pins: list[dict[str, Any]] = []
        self._pin_seq: int = 0
        self._max_pins: int = 6
        self._chart_kind: str = ""
        self._last_anim_t: float = 0.0
        self._zoom_anim_timer = QTimer(self)
        self._zoom_anim_timer.setInterval(16)
        self._zoom_anim_timer.timeout.connect(self._step_zoom_animation)
        self._plate_timer = QTimer(self)
        self._plate_timer.setSingleShot(True)
        self._plate_timer.setInterval(110)
        self._plate_timer.timeout.connect(self._on_deferred_plate_relayout)
        self.mpl_connect("button_press_event", self._on_mouse_press)
        self.mpl_connect("button_release_event", self._on_mouse_release)
        self.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.mpl_connect("axes_leave_event", self._on_leave)
        self.mpl_connect("figure_leave_event", self._on_leave)

    def set_language(self, language: str) -> None:
        self._lang = normalize_language(language)

    def schedule_deferred_render(self, fn: Any) -> None:
        """Queue a lazy render for a hidden chart tab; flushes on first view or data access."""
        self._deferred_render = fn

    def flush_deferred_render(self) -> bool:
        """Execute any pending deferred render once; returns True if a render ran."""
        fn = self._deferred_render
        if fn is None or self._flushing_deferred:
            return False
        self._deferred_render = None
        self._flushing_deferred = True
        try:
            fn()
        finally:
            self._flushing_deferred = False
        return True

    @property
    def axes(self) -> dict[str, Any]:
        if self._deferred_render is not None and not self._flushing_deferred:
            self.flush_deferred_render()
        return self._axes

    @axes.setter
    def axes(self, value: dict[str, Any]) -> None:
        self._axes = value

    @property
    def derived_points(self) -> list[dict[str, Any]]:
        if self._deferred_render is not None and not self._flushing_deferred:
            self.flush_deferred_render()
        return self._derived_points

    @derived_points.setter
    def derived_points(self, value: list[dict[str, Any]]) -> None:
        self._derived_points = value

    @property
    def last_ringing(self) -> RingingMetrics | None:
        if self._deferred_render is not None and not self._flushing_deferred:
            self.flush_deferred_render()
        return self._last_ringing

    @last_ringing.setter
    def last_ringing(self, value: RingingMetrics | None) -> None:
        self._last_ringing = value

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        if self._deferred_render is not None:
            self.flush_deferred_render()

    def _is_ru(self) -> bool:
        lang = self._lang if self._lang is not None else get_global_language()
        return lang == "ru"

    def _t(self, en: str, ru: str) -> str:
        return ru if self._is_ru() else en

    def _apply_layout_margins(self) -> None:
        """Reserve guaranteed top/bottom margins so titles & x-labels never clip on HiDPI."""
        if getattr(self, "_layout_paused", False):
            self._layout_paused = False
            try:
                self.fig.set_layout_engine("constrained")
            except Exception:
                pass
        eng = self.fig.get_layout_engine()
        if eng is not None and type(eng).__name__ == "ConstrainedLayoutEngine":
            eng.set(
                w_pad=0.04,
                h_pad=0.05,
                wspace=0.03,
                hspace=0.04,
                rect=(0.004, 0.012, 0.994, 0.978),
            )

    def _fit_title(self, text: str, max_chars: int = 48) -> str:
        s = str(text or "")
        w_px = self.width()
        dyn_chars = max(max_chars, int(w_px / 8.2)) if w_px > 420 else max_chars
        return s if len(s) <= dyn_chars else (s[: dyn_chars - 1] + "…")

    def set_palette(self, palette: dict) -> None:
        self._pal = palette
        self.fig.set_facecolor(palette["plot_bg"])
        self.update()

    def _is_instrument(self) -> bool:
        return bool(self._pal.get("instrument_mode", False))

    def _plot_glow_under(self, ax, x_arr, y_arr, *, color: str, lw: float, zorder: float = 4.0) -> None:
        """Add subtle 589 nm sodium-vapor phosphor bloom strictly behind a plotted curve."""
        if not self._is_instrument():
            return
        ax.plot(
            x_arr, y_arr, color=color, lw=lw + 3.6, alpha=0.14,
            solid_capstyle="round", label="_nolegend_", zorder=max(1.0, zorder - 0.35),
        )
        ax.plot(
            x_arr, y_arr, color=color, lw=lw + 1.5, alpha=0.28,
            solid_capstyle="round", label="_nolegend_", zorder=max(1.1, zorder - 0.18),
        )

    def _draw_instrument_passband_bar(
        self,
        ax,
        x_arr: np.ndarray,
        f_div: float,
        cutoff_hz: float | None,
        cutoff2_hz: float | None,
        ftype: str | None,
    ) -> None:
        """Render diagonal-hatched (////) amber passband strip + inverted readout badge."""
        if not self._is_instrument() or len(x_arr) < 2:
            return
        pal = self._pal
        x_lo = float(x_arr[0])
        x_hi = float(x_arr[-1])
        if not (math.isfinite(x_lo) and math.isfinite(x_hi) and x_hi > x_lo):
            return
        ft = (ftype or "").strip().lower()
        fc1 = (cutoff_hz / f_div) if (cutoff_hz and cutoff_hz > 0) else None
        fc2 = (cutoff2_hz / f_div) if (cutoff2_hz and cutoff2_hz > 0) else None
        spans: list[tuple[float, float]] = []
        if fc1 is not None and fc2 is not None:
            a, b = min(fc1, fc2), max(fc1, fc2)
            if ft == "bandstop":
                if a > x_lo:
                    spans.append((x_lo, min(a, x_hi)))
                if b < x_hi:
                    spans.append((max(b, x_lo), x_hi))
            else:
                spans.append((max(a, x_lo), min(b, x_hi)))
        elif fc1 is not None:
            if ft == "highpass":
                spans.append((max(fc1, x_lo), x_hi))
            else:
                spans.append((x_lo, min(fc1, x_hi)))
        trans = ax.get_xaxis_transform()
        for s0, s1 in spans:
            if s1 <= s0:
                continue
            rect = Rectangle(
                (s0, 0.935),
                s1 - s0,
                0.065,
                transform=trans,
                facecolor="#1F1203",
                edgecolor=pal["accent"],
                hatch="////",
                linewidth=0.85,
                alpha=0.88,
                zorder=6,
                clip_on=True,
            )
            ax.add_patch(rect)
        # Inverted solid-amber cutoff frequency tag(s) along the top edge (sodium HUD style)
        for idx_c, fc_v in enumerate((fc1, fc2)):
            if fc_v is None or not (x_lo <= fc_v <= x_hi):
                continue
            tag = ("F1" if (fc2 is not None and idx_c == 0) else ("F2" if idx_c == 1 else "FC"))
            lbl = f" {tag} {fc_v:.3g} "
            t_art = ax.text(
                fc_v,
                0.986,
                lbl,
                transform=trans,
                color=pal.get("accent_fg", "#070401"),
                fontsize=6.4,
                family="monospace",
                fontweight="bold",
                ha="center",
                va="top",
                zorder=9,
                clip_on=True,
                bbox=dict(
                    boxstyle="square,pad=0.10",
                    facecolor=pal["accent"],
                    edgecolor=pal["accent"],
                    linewidth=0.6,
                ),
            )
            t_art.set_in_layout(False)

    def _style_ax(self, ax, *, polar: bool = False) -> None:
        pal = self._pal
        inst = self._is_instrument()
        ax.set_facecolor(pal["axes_bg"])
        ax.tick_params(colors=pal["muted"], labelsize=8.6 if inst else 9)
        ax.xaxis.label.set_color(pal["muted"])
        ax.yaxis.label.set_color(pal["muted"])
        ax.title.set_color(pal["text"])
        if inst:
            ax.title.set_family("monospace")
            ax.xaxis.label.set_family("monospace")
            ax.yaxis.label.set_family("monospace")
            for lbl in ax.get_xticklabels() + ax.get_yticklabels():
                lbl.set_family("monospace")
        if polar:
            ax.spines["polar"].set_color(pal["spine"])
            if inst:
                ax.spines["polar"].set_linewidth(1.05)
        else:
            for sp in ax.spines.values():
                sp.set_color(pal["spine"])
                if inst:
                    sp.set_linewidth(1.0)
        if inst:
            ax.grid(True, which="major", color=pal.get("grid_major", pal["grid"]), alpha=0.92, linewidth=0.75)
            ax.grid(True, which="minor", color=pal["grid"], alpha=0.75, linewidth=0.45)
        else:
            ax.grid(True, which="both", color=pal["grid"], alpha=0.85, linewidth=0.7)

    def _style_legend(self, ax, *, loc: str = "lower left") -> None:
        pal = self._pal
        inst = self._is_instrument()
        if ax.get_legend_handles_labels()[0]:
            leg = ax.legend(
                loc=loc, fontsize=7.8 if inst else 8.2,
                framealpha=0.92 if inst else 0.80,
                fancybox=not inst,
                facecolor=pal["card_bg"], edgecolor=pal["border"],
            )
            for txt in leg.get_texts():
                txt.set_color(pal["text"])
                if inst:
                    txt.set_family("monospace")

    def _axes_size_pt(
        self,
        ax,
        *,
        equal_aspect: bool = False,
        xlim: tuple[float, float] | None = None,
        ylim: tuple[float, float] | None = None,
        n_rows: int = 1,
        use_drawn_pos: bool = False,
    ) -> tuple[float, float]:
        """Estimate physical axes box dimensions in typographic points."""
        fig_w_in, fig_h_in = self.fig.get_size_inches()
        # Use original position for datalim axes so querying size never triggers
        # premature apply_aspect() before limits are fitted.
        pos = ax.get_position(original=(ax.get_adjustable() == "datalim" or not use_drawn_pos))
        w_pt = max(120.0, float(pos.width) * float(fig_w_in) * 72.0)
        h_pt = max(54.0, float(pos.height) * float(fig_h_in) * 72.0)
        if not use_drawn_pos and n_rows > 1:
            h_pt = max(54.0, h_pt * 0.78)
        if equal_aspect and ax.get_adjustable() != "datalim":
            if xlim is not None and ylim is not None:
                dx = abs(float(xlim[1]) - float(xlim[0]))
                dy = max(1e-12, abs(float(ylim[1]) - float(ylim[0])))
                data_ar = max(0.25, min(4.0, dx / dy))
            else:
                data_ar = 1.0
            if w_pt / h_pt > data_ar:
                w_pt = h_pt * data_ar
            else:
                h_pt = w_pt / data_ar
        return w_pt, h_pt

    def _build_live_placer(self, ax, *, equal_aspect: bool = False, n_rows: int = 1,
                           legend_loc: str | None = None, static_texts: list[Any] | None = None,
                           use_drawn_pos: bool = False) -> FreeSpacePlacer:
        """Build a FreeSpacePlacer bound to live zoomed/panned limits and plotted traces."""
        xlim = tuple(float(v) for v in ax.get_xlim())
        ylim = tuple(float(v) for v in ax.get_ylim())
        w_pt, h_pt = self._axes_size_pt(
            ax,
            equal_aspect=equal_aspect,
            xlim=xlim,
            ylim=ylim,
            n_rows=n_rows,
            use_drawn_pos=use_drawn_pos,
        )
        is_log_x = ax.get_xscale() == "log" and xlim[0] > 0.0 and xlim[1] > xlim[0]
        placer = FreeSpacePlacer(xlim, ylim, log_x=is_log_x, ax_w_pt=w_pt, ax_h_pt=h_pt)
        skip_artists: set[int] = set()
        for tr in self._trackers.values():
            for k in ("vline", "hline", "dot", "dot2"):
                art = tr.get(k)
                if art is not None:
                    skip_artists.add(id(art))
        for pin in self._pins:
            for art in pin.get("artists", ()):
                skip_artists.add(id(art))
        for ln in ax.get_lines():
            if id(ln) in skip_artists or not ln.get_visible():
                continue
            xd = np.asarray(ln.get_xdata(), dtype=float)
            yd = np.asarray(ln.get_ydata(), dtype=float)
            if xd.size >= 2 and xd.size == yd.size:
                placer.add_curve(xd, yd, weight=0.9)
        if legend_loc:
            placer.reserve_legend(legend_loc, ax.get_legend_handles_labels()[1])
        for st_txt in (static_texts or ()):
            placer.reserve_axes_text(st_txt)
        return placer

    def _relayout_plates(self, *, use_drawn_pos: bool = False, force: bool = False) -> bool:
        """Re-allocate derived & pinned point plates using live limits and axes size."""
        if not self._plate_groups and not self._pins:
            return False
        changed = False
        handled_axes: set[int] = set()

        for grp in self._plate_groups:
            ax = grp["ax"]
            if ax not in self.fig.axes:
                continue
            handled_axes.add(id(ax))
            ax_pins = [p for p in self._pins if p["ax"] is ax and not p["polar"]]
            xlim = tuple(float(v) for v in ax.get_xlim())
            ylim = tuple(float(v) for v in ax.get_ylim())
            w_pt, h_pt = self._axes_size_pt(
                ax,
                equal_aspect=grp.get("equal_aspect", False),
                xlim=xlim,
                ylim=ylim,
                n_rows=grp.get("n_rows", 1),
                use_drawn_pos=use_drawn_pos,
            )
            placer: FreeSpacePlacer = grp["placer"]
            dw = abs(w_pt - placer.ax_w_pt) / max(placer.ax_w_pt, 1.0)
            dh = abs(h_pt - placer.ax_h_pt) / max(placer.ax_h_pt, 1.0)
            limits_changed = (
                not math.isclose(xlim[0], placer.x0, rel_tol=1e-4, abs_tol=1e-9)
                or not math.isclose(xlim[1], placer.x1, rel_tol=1e-4, abs_tol=1e-9)
                or not math.isclose(ylim[0], placer.y0, rel_tol=1e-4, abs_tol=1e-9)
                or not math.isclose(ylim[1], placer.y1, rel_tol=1e-4, abs_tol=1e-9)
            )
            last_lim = grp.get("last_lim")
            last_wh = grp.get("last_wh")
            if (
                not force
                and not ax_pins
                and last_lim == (xlim, ylim)
                and last_wh is not None
                and abs(w_pt - last_wh[0]) / max(last_wh[0], 1.0) <= 0.05
                and abs(h_pt - last_wh[1]) / max(last_wh[1], 1.0) <= 0.05
            ):
                continue
            if not force and not limits_changed and not ax_pins and dw <= 0.05 and dh <= 0.05:
                continue

            if limits_changed:
                use_placer = self._build_live_placer(
                    ax,
                    equal_aspect=grp.get("equal_aspect", False),
                    n_rows=grp.get("n_rows", 1),
                    legend_loc=grp.get("legend_loc"),
                    static_texts=grp.get("static_texts", []),
                    use_drawn_pos=use_drawn_pos,
                )
            else:
                if "base_markers" not in grp:
                    grp["base_markers"] = list(placer.markers)
                else:
                    placer.markers = list(grp["base_markers"])
                placer.reset_placements(ax_w_pt=w_pt, ax_h_pt=h_pt)
                leg_loc = grp.get("legend_loc")
                if leg_loc:
                    placer.reserve_legend(leg_loc, ax.get_legend_handles_labels()[1])
                for st_txt in grp.get("static_texts", ()):
                    placer.reserve_axes_text(st_txt)
                use_placer = placer
            grp["last_lim"] = (xlim, ylim)
            grp["last_wh"] = (w_pt, h_pt)

            for pin in ax_pins:
                if xlim[0] <= pin["sx"] <= xlim[1] and ylim[0] <= pin["sy"] <= ylim[1]:
                    use_placer.add_marker(pin["sx"], pin["sy"])

            for ann, px, py, txt, alloc_kw in grp["items"]:
                in_view = (xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1])
                ann.set_visible(in_view)
                if not in_view:
                    continue
                xy_t, tc_t = use_placer.allocate(px, py, txt, **alloc_kw)
                ann.xyann = xy_t
                if ann.anncoords != tc_t:
                    ann.anncoords = tc_t

            for pin in ax_pins:
                ann = pin["ann"]
                px, py = pin["sx"], pin["sy"]
                in_view = (xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1])
                ann.set_visible(in_view)
                if not in_view:
                    continue
                xy_t, tc_t = use_placer.allocate(
                    px, py, pin["badge_text"], fontsize=float(pin.get("fontsize", 7.0)),
                    u_bounds=(0.02, 0.98), v_bounds=(0.04, 0.96),
                )
                ann.xyann = xy_t
                if ann.anncoords != tc_t:
                    ann.anncoords = tc_t
                ann.set_ha("center")
                ann.set_va("center")
            changed = True

        # Place pinned points on axes without derived plate groups (e.g. markers off or Polar)
        for ax in self.fig.axes:
            if id(ax) in handled_axes:
                continue
            ax_pins = [p for p in self._pins if p["ax"] is ax]
            if not ax_pins:
                continue
            if ax.name == "polar":
                r_hi = float(ax.get_ylim()[1])
                for idx_p, pin in enumerate(ax_pins):
                    ann = pin["ann"]
                    in_view = (0.0 <= pin["sy"] <= r_hi * 1.02)
                    ann.set_visible(in_view)
                    if not in_view:
                        continue
                    th = float(pin["sx"])
                    cx, cy = math.cos(th), math.sin(th)
                    dx = -16 if cx >= 0.0 else 16
                    dy = (-16 - 10 * (idx_p % 2)) if cy >= 0.0 else (16 + 10 * (idx_p % 2))
                    ann.xyann = (dx, dy)
                    ann.anncoords = "offset points"
                    ann.set_ha("right" if dx < 0 else "left")
                    ann.set_va("top" if dy < 0 else "bottom")
                changed = True
                continue
            xlim = tuple(float(v) for v in ax.get_xlim())
            ylim = tuple(float(v) for v in ax.get_ylim())
            is_eq = ax.get_aspect() in (1.0, "equal")
            use_placer = self._build_live_placer(
                ax,
                equal_aspect=is_eq,
                n_rows=max(1, len(self.fig.axes)),
                use_drawn_pos=use_drawn_pos,
            )
            for pin in ax_pins:
                if xlim[0] <= pin["sx"] <= xlim[1] and ylim[0] <= pin["sy"] <= ylim[1]:
                    use_placer.add_marker(pin["sx"], pin["sy"])
            for pin in ax_pins:
                ann = pin["ann"]
                px, py = pin["sx"], pin["sy"]
                in_view = (xlim[0] <= px <= xlim[1] and ylim[0] <= py <= ylim[1])
                ann.set_visible(in_view)
                if not in_view:
                    continue
                xy_t, tc_t = use_placer.allocate(
                    px, py, pin["badge_text"], fontsize=float(pin.get("fontsize", 7.0)),
                    u_bounds=(0.02, 0.98), v_bounds=(0.04, 0.96),
                )
                ann.xyann = xy_t
                if ann.anncoords != tc_t:
                    ann.anncoords = tc_t
                ann.set_ha("center")
                ann.set_va("center")
            changed = True

        return changed

    def _pause_constrained_layout(self) -> None:
        """Freeze axes geometry and disable constrained_layout during smooth interactive zoom/pan."""
        if self._layout_paused or not self.fig.axes:
            return
        positions = [(ax, ax.get_position().frozen()) for ax in self.fig.axes]
        try:
            self.fig.set_layout_engine("none")
        except Exception:
            pass
        for ax, pos in positions:
            try:
                ax.set_position(pos)
            except Exception:
                pass
        self._layout_paused = True

    def _restore_constrained_layout(self) -> None:
        """Re-enable constrained_layout for fresh plots or canvas resizes."""
        if not self._layout_paused:
            return
        self._layout_paused = False
        try:
            self.fig.set_layout_engine("constrained")
            self._apply_layout_margins()
        except Exception:
            pass

    def _sync_plate_visibility_fast(self) -> None:
        """Ultra-fast O(k) visibility check for derived & pinned plates during active zoom/pan."""
        for grp in self._plate_groups:
            ax = grp["ax"]
            if ax not in self.fig.axes:
                continue
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            for ann, px, py, _txt, _kw in grp["items"]:
                ann.set_visible(x0 <= px <= x1 and y0 <= py <= y1)
        for pin in self._pins:
            ax = pin["ax"]
            if ax not in self.fig.axes:
                continue
            if pin["polar"]:
                r_hi = float(ax.get_ylim()[1])
                pin["ann"].set_visible(0.0 <= pin["sy"] <= r_hi * 1.02)
            else:
                x0, x1 = ax.get_xlim()
                y0, y1 = ax.get_ylim()
                pin["ann"].set_visible(x0 <= pin["sx"] <= x1 and y0 <= pin["sy"] <= y1)

    def _on_deferred_plate_relayout(self) -> None:
        if self._zoom_anim_timer.isActive():
            self._plate_timer.start()
            return
        if self._pan_state is not None and self._pan_state.get("moved"):
            self._plate_timer.start()
            return
        if self._relayout_plates(force=True):
            self.draw_idle()

    def resizeEvent(self, event) -> None:
        if self._layout_paused and not self._zoom_anim_timer.isActive():
            self._restore_constrained_layout()
        super().resizeEvent(event)
        if not self._zoomed and self._orig_limits:
            for ax, orig in self._orig_limits.items():
                if ax in self.fig.axes and orig["equal"] and ax.get_adjustable() == "datalim":
                    self._fit_equal_datalim(ax, orig["base_xlim"], orig["base_ylim"])
                    orig["xlim"] = tuple(float(v) for v in ax.get_xlim())
                    orig["ylim"] = tuple(float(v) for v in ax.get_ylim())
        if self._plate_groups and not self._relayout_in_progress:
            self._relayout_plates()

    def draw(self) -> None:
        if self._deferred_render is not None and not self._flushing_deferred:
            self.flush_deferred_render()
        super().draw()
        if not self._zoomed and self._orig_limits and not self._zoom_anim_timer.isActive():
            for ax, orig in self._orig_limits.items():
                if ax in self.fig.axes and orig["equal"] and ax.get_adjustable() == "datalim":
                    orig["xlim"] = tuple(float(v) for v in ax.get_xlim())
                    orig["ylim"] = tuple(float(v) for v in ax.get_ylim())
        in_motion = (
            self._zoom_anim_timer.isActive()
            or (self._pan_state is not None and self._pan_state.get("moved"))
        )
        if in_motion:
            return
        if self._plate_groups and not self._relayout_in_progress:
            if self._relayout_plates(use_drawn_pos=True):
                self._relayout_in_progress = True
                try:
                    super().draw()
                finally:
                    self._relayout_in_progress = False
        if not self._zoomed and self._orig_limits and not self._zoom_anim_timer.isActive():
            for ax, orig in self._orig_limits.items():
                if ax in self.fig.axes and orig["equal"] and ax.get_adjustable() == "datalim":
                    orig["xlim"] = tuple(float(v) for v in ax.get_xlim())
                    orig["ylim"] = tuple(float(v) for v in ax.get_ylim())

    def _annotate_point(
        self,
        ax,
        x: float,
        y: float,
        text: str,
        *,
        color: str,
        marker: str = "o",
        ms: float = 6.0,
        xytext: tuple[float, float] = (8, 10),
        textcoords: str = "offset points",
        ha: str = "left",
        va: str = "bottom",
        fontsize: float = 7.6,
        box_pad: float = 0.28,
        zorder: int = 8,
    ):
        """Plot a derived special-point marker with a crisp themed callout badge."""
        pal = self._pal
        inst = self._is_instrument()
        ax.plot(
            [x], [y], marker="s" if (inst and marker == "o") else marker, ms=ms, mfc=color,
            mec=pal["plot_bg"], mew=1.2, linestyle="none", zorder=zorder,
        )
        arrow_kw: dict[str, Any] = dict(arrowstyle="-", color=color, lw=0.95 if inst else 0.8, alpha=0.9 if inst else 0.8)
        if inst:
            arrow_kw["connectionstyle"] = "angle,angleA=0,angleB=90,rad=0"
        ann = ax.annotate(
            text,
            xy=(x, y),
            xytext=xytext,
            textcoords=textcoords,
            fontsize=fontsize,
            fontweight="bold",
            family="monospace" if inst else "sans-serif",
            color=pal["text"],
            ha=ha,
            va=va,
            zorder=zorder + 1,
            bbox=dict(
                boxstyle=f"{'square' if inst else 'round'},pad={box_pad:.2f}",
                facecolor="#0B0601" if inst else pal["card_bg"],
                edgecolor=color,
                linewidth=1.1 if inst else 0.9,
                alpha=0.95 if inst else 0.88,
            ),
            arrowprops=arrow_kw,
        )
        ann.set_in_layout(False)
        return ann

    # ------------------------------------------------------------------
    # On-Chart Interactive Trackable Cursor (Inside Chart Window)
    # ------------------------------------------------------------------

    def _attach_tracker(self, ax, info: dict[str, Any], *, polar: bool = False) -> None:
        """Attach lightweight crosshair, snap marker(s), and floating callout inside ``ax``."""
        pal = self._pal
        accent = pal["accent"]
        x_arr = info.get("x")
        y_arr = info.get("y")
        x_init = float(x_arr[0]) if (x_arr is not None and len(x_arr) and math.isfinite(x_arr[0])) else 1.0
        y_init = float(y_arr[0]) if (y_arr is not None and len(y_arr) and math.isfinite(y_arr[0])) else 0.0
        if info.get("log_x") and x_init <= 0.0:
            x_init = 1.0

        # Preserve exact data limits so invisible tracker artists never perturb autoscaling
        prev_auto_x = ax.get_autoscalex_on()
        prev_auto_y = ax.get_autoscaley_on()
        ax.set_autoscale_on(False)

        vline = hline = x_pill = y_pill = None
        inst = self._is_instrument()
        if not polar:
            vline = ax.axvline(
                x_init, color=accent, lw=0.95 if inst else 0.9,
                ls="-" if inst else ":", alpha=0.68 if inst else 0.75, visible=False, zorder=15,
            )
            hline = ax.axhline(
                y_init, color=accent, lw=0.9 if inst else 0.9,
                ls="-" if inst else ":", alpha=0.55 if inst else 0.65, visible=False, zorder=15,
            )
            if inst:
                inv_fg = pal.get("accent_fg", "#070401")
                x_pill = ax.text(
                    x_init, 0.015, "", transform=ax.get_xaxis_transform(),
                    fontsize=7.2, family="monospace", fontweight="bold",
                    color=inv_fg, ha="center", va="bottom", visible=False, zorder=23,
                    bbox=dict(boxstyle="square,pad=0.18", facecolor=accent, edgecolor=accent, lw=0.7),
                )
                x_pill.set_in_layout(False)
                y_pill = ax.text(
                    0.992, y_init, "", transform=ax.get_yaxis_transform(),
                    fontsize=7.2, family="monospace", fontweight="bold",
                    color=inv_fg, ha="right", va="center", visible=False, zorder=23,
                    bbox=dict(boxstyle="square,pad=0.18", facecolor=accent, edgecolor=accent, lw=0.7),
                )
                y_pill.set_in_layout(False)

        dot, = ax.plot(
            [x_init], [y_init], marker="s" if inst else "o", ms=6.5 if inst else 7.0,
            mfc=accent, mec=pal["plot_bg"] if inst else pal["text"], mew=1.3,
            linestyle="none", visible=False, zorder=18,
        )
        dot2 = None
        if info.get("y2") is not None:
            dot2, = ax.plot(
                [x_init], [y_init], marker="s" if inst else "o", ms=5.8 if inst else 6.0,
                mfc=pal["s11_trace"], mec=pal["plot_bg"] if inst else pal["text"], mew=1.2,
                linestyle="none", visible=False, zorder=17,
            )

        callout = ax.annotate(
            "",
            xy=(x_init, y_init),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=8.0,
            family="monospace",
            color=pal["text"],
            visible=False,
            zorder=22,
            bbox=dict(
                boxstyle="square,pad=0.36" if inst else "round,pad=0.40",
                facecolor="#0B0601" if inst else pal["card_bg"],
                edgecolor=accent,
                linewidth=1.2 if inst else 1.15,
                alpha=0.96 if inst else 0.95,
            ),
        )
        callout.set_in_layout(False)
        ax.set_autoscalex_on(prev_auto_x)
        ax.set_autoscaley_on(prev_auto_y)
        info.update({
            "polar": polar,
            "vline": vline,
            "hline": hline,
            "x_pill": x_pill,
            "y_pill": y_pill,
            "dot": dot,
            "dot2": dot2,
            "callout": callout,
        })
        self._trackers[ax] = info

    def hide_trackers(self) -> None:
        """Hide all on-chart interactive cursor crosshairs, snap dots, and callouts."""
        changed = False
        for tr in self._trackers.values():
            for key in ("vline", "hline", "x_pill", "y_pill", "dot", "dot2", "callout"):
                art = tr.get(key)
                if art is not None and art.get_visible():
                    art.set_visible(False)
                    changed = True
        if changed:
            self.draw_idle()

    def _on_leave(self, _event) -> None:
        self.hide_trackers()

    def _snap_point(self, ax, xdata: float, ydata: float) -> dict[str, Any] | None:
        """Snap ``(xdata, ydata)`` inside ``ax`` to the closest curve sample and format readout."""
        tr = self._trackers.get(ax)
        if tr is None:
            return None
        if not (math.isfinite(xdata) and math.isfinite(ydata)):
            return None

        kind = tr["kind"]
        x_arr = tr.get("x")
        y_arr = tr.get("y")
        if x_arr is None or len(x_arr) == 0:
            return None

        sx = sy = 0.0
        sy2 = None
        idx = 0
        lines: list[str] = []

        if kind in ("bode_mag", "bode_phase", "bode_gd", "time_step", "time_imp", "fir"):
            if tr.get("log_x") and xdata > 0 and np.all(x_arr > 0):
                idx = int(np.argmin(np.abs(np.log10(x_arr) - math.log10(xdata))))
            else:
                idx = int(np.argmin(np.abs(x_arr - xdata)))
            sx = float(x_arr[idx])
            sy = float(y_arr[idx])
            if not (math.isfinite(sx) and math.isfinite(sy)):
                return None

            if kind == "bode_mag":
                f_unit = tr["f_unit"]
                lines.append(f"f = {sx:.4g} {f_unit}")
                lbl1 = tr.get("y1_label", "S21")
                lines.append(f"{lbl1} = {sy:.2f} dB")
                y2_arr = tr.get("y2")
                if y2_arr is not None and idx < len(y2_arr) and math.isfinite(y2_arr[idx]):
                    sy2 = float(y2_arr[idx])
                    lines.append(f"S11 = {sy2:.2f} dB")
                b1 = tr.get("base_y1")
                if b1 is not None and idx < len(b1) and math.isfinite(b1[idx]):
                    lines.append(f"{self._t('Base', 'Идеал')} = {float(b1[idx]):.2f} dB")
            elif kind == "bode_phase":
                lines.append(f"f = {sx:.4g} {tr['f_unit']}")
                lines.append(f"{self._t('Phase', 'Фаза')} = {sy:.1f}°")
                b1 = tr.get("base_y1")
                if b1 is not None and idx < len(b1) and math.isfinite(b1[idx]):
                    lines.append(f"{self._t('Base', 'Идеал')} = {float(b1[idx]):.1f}°")
            elif kind == "bode_gd":
                lines.append(f"f = {sx:.4g} {tr['f_unit']}")
                lines.append(f"{self._t('Delay', 'ГВЗ')} = {sy:.4g} {tr['gd_unit']}")
                b1 = tr.get("base_y1")
                if b1 is not None and idx < len(b1) and math.isfinite(b1[idx]):
                    lines.append(f"{self._t('Base', 'Идеал')} = {float(b1[idx]):.4g} {tr['gd_unit']}")
            elif kind == "time_step":
                lines.append(f"t = {sx:.4g} {tr['t_unit']}")
                lines.append(f"{self._t('Step', 'ПХ')} = {sy:.4g}")
            elif kind == "time_imp":
                lines.append(f"t = {sx:.4g} {tr['t_unit']}")
                lines.append(f"h(t) = {sy:.4g}")
                pk = float(tr.get("peak_abs", 0.0))
                if pk > 0.0:
                    lines.append(
                        f"{self._t('Rel', 'Отн.')} = {100.0 * sy / pk:+.1f}% {self._t('of peak', 'от пика')}"
                    )
            elif kind == "fir":
                lines.append(f"{self._t('Tap n', 'Отвод n')} = {int(round(sx))}")
                lines.append(f"h[n] = {sy:.5g}")

        elif kind == "smith":
            d2 = (x_arr - xdata) ** 2 + (y_arr - ydata) ** 2
            idx = int(np.argmin(d2))
            sx, sy = float(x_arr[idx]), float(y_arr[idx])
            gamma = complex(sx, sy)
            gmag = abs(gamma)
            s11_db = 20.0 * math.log10(max(gmag, 1e-12))
            vswr = (1.0 + gmag) / max(1.0 - gmag, 1e-9)
            r0 = float(tr.get("r0", 50.0))
            if abs(1.0 - gamma) > 1e-9:
                z = r0 * (1.0 + gamma) / (1.0 - gamma)
                z_str = f"Z = {z.real:.3g} {'+' if z.imag >= 0 else '-'} j{abs(z.imag):.3g} Ω"
            else:
                z_str = "Z = ∞ Ω"
            f_arr = tr.get("f_hz")
            if f_arr is not None and idx < len(f_arr):
                lines.append(f"f = {_fmt_freq_compact(float(f_arr[idx]))}")
            lines.append(f"|S11| = {s11_db:.2f} dB  (VSWR {vswr:.2f})")
            lines.append(z_str)

        elif kind == "polar":
            px = y_arr * np.cos(x_arr)
            py = y_arr * np.sin(x_arr)
            cx = ydata * math.cos(xdata)
            cy = ydata * math.sin(xdata)
            idx = int(np.argmin((px - cx) ** 2 + (py - cy) ** 2))
            sx, sy = float(x_arr[idx]), float(y_arr[idx])
            f_arr = tr.get("f_hz")
            if f_arr is not None and idx < len(f_arr):
                lines.append(f"f = {_fmt_freq_compact(float(f_arr[idx]))}")
            lines.append(f"|H| = {sy:.4g} ({float(tr['mag_db'][idx]):.2f} dB)")
            lines.append(f"{self._t('Phase', 'Фаза')} = {float(tr['phase_deg'][idx]):.1f}°")

        elif kind == "pz":
            d2 = (x_arr - xdata) ** 2 + (y_arr - ydata) ** 2
            idx = int(np.argmin(d2))
            sx, sy = float(x_arr[idx]), float(y_arr[idx])
            tag = tr["labels"][idx]
            lines.append(tag)
            if tr["pz_domain"] == "z":
                r = math.hypot(sx, sy)
                ang = math.degrees(math.atan2(sy, sx))
                lines.append(f"z = {sx:.4g} {'+' if sy >= 0 else '-'} j{abs(sy):.4g}")
                lines.append(f"|z| = {r:.4f}   ∠ = {ang:.1f}°")
            else:
                pz_sc = float(tr.get("pz_scale", 1.0))
                sx_r, sy_r = sx * pz_sc, sy * pz_sc
                w0 = math.hypot(sx_r, sy_r)
                f0 = w0 / (2.0 * math.pi)
                lines.append(f"s = {sx_r:.3g} {'+' if sy_r >= 0 else '-'} j{abs(sy_r):.3g}")
                if sx_r < -1e-12 and w0 > 0:
                    q_val = w0 / (-2.0 * sx_r)
                    lines.append(f"f0 = {_fmt_freq_compact(f0)}   Q = {q_val:.3g}")
                else:
                    lines.append(f"f0 = {_fmt_freq_compact(f0)}")
        else:
            return None

        return {
            "kind": kind,
            "idx": idx,
            "sx": sx,
            "sy": sy,
            "sy2": sy2,
            "lines": lines,
            "text": "\n".join(lines),
            "polar": bool(tr["polar"]),
        }

    def update_tracker_at(self, ax, xdata: float, ydata: float) -> str | None:
        """Snap the in-chart trackable marker & floating callout inside ``ax`` to ``(xdata, ydata)``.

        Returns the formatted callout text (or ``None`` if no trackable trace exists).
        """
        tr = self._trackers.get(ax)
        if tr is None:
            return None
        snap = self._snap_point(ax, xdata, ydata)
        if snap is None:
            return None

        # Hide trackers on sibling subplots so only the active hovered chart tracks
        for other_ax, other_tr in self._trackers.items():
            if other_ax is not ax:
                for k in ("vline", "hline", "x_pill", "y_pill", "dot", "dot2", "callout"):
                    art = other_tr.get(k)
                    if art is not None:
                        art.set_visible(False)

        sx = snap["sx"]
        sy = snap["sy"]
        sy2 = snap["sy2"]
        text = snap["text"]
        tr["dot"].set_data([sx], [sy])
        tr["dot"].set_visible(True)
        if tr["dot2"] is not None:
            if sy2 is not None:
                tr["dot2"].set_data([sx], [sy2])
                tr["dot2"].set_visible(True)
            else:
                tr["dot2"].set_visible(False)

        if tr["vline"] is not None:
            tr["vline"].set_xdata([sx, sx])
            tr["vline"].set_visible(True)
        if tr["hline"] is not None:
            tr["hline"].set_ydata([sy, sy])
            tr["hline"].set_visible(True)
        if tr.get("x_pill") is not None:
            u_x = tr.get("f_unit") or tr.get("t_unit") or ""
            x_txt = f" {sx:.4g} {u_x} ".strip() if u_x else f" {sx:.4g} "
            tr["x_pill"].set_position((sx, 0.015))
            tr["x_pill"].set_text(f" {x_txt} ")
            tr["x_pill"].set_visible(True)
        if tr.get("y_pill") is not None:
            k_tr = tr.get("kind", "")
            if k_tr == "bode_mag":
                y_txt = f"{sy:.2f} dB"
            elif k_tr == "bode_phase":
                y_txt = f"{sy:.1f}°"
            elif k_tr == "bode_gd":
                y_txt = f"{sy:.4g} {tr.get('gd_unit', '')}".strip()
            else:
                y_txt = f"{sy:.4g}"
            tr["y_pill"].set_position((0.992, sy))
            tr["y_pill"].set_text(f" {y_txt} ")
            tr["y_pill"].set_visible(True)

        # Smart quadrant placement so callout stays inside chart bounds
        callout = tr["callout"]
        callout.xy = (sx, sy)
        callout.set_text(text)
        if not tr["polar"]:
            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            if tr.get("log_x") and x0 > 0 and x1 > 0 and sx > 0:
                x_frac = (math.log10(sx) - math.log10(x0)) / max(1e-12, math.log10(x1) - math.log10(x0))
            else:
                x_frac = (sx - x0) / max(1e-12, x1 - x0)
            y_frac = (sy - y0) / max(1e-12, y1 - y0)
            dx = -14 if x_frac > 0.58 else 14
            dy = -14 if y_frac > 0.62 else 14
            callout.set_position((dx, dy))
            callout.set_ha("right" if dx < 0 else "left")
            callout.set_va("top" if dy < 0 else "bottom")
        else:
            callout.set_position((12, 12))
            callout.set_ha("left")
            callout.set_va("bottom")
        callout.set_visible(True)

        self.draw_idle()
        self.cursor_moved.emit(text.replace("\n", "   |   "))
        return text

    # ------------------------------------------------------------------
    # Interactive Zoom, 4-Way Drag Pan, Reset View & Click-to-Pin
    # ------------------------------------------------------------------

    def _fit_equal_datalim(
        self, ax, xlim: tuple[float, float], ylim: tuple[float, float]
    ) -> None:
        """Expand data limits to fill the full viewport box while keeping 1:1 equal aspect."""
        w_in, h_in = self.fig.get_size_inches()
        pos = ax.get_position(original=True)
        w_box = float(pos.width) * float(w_in)
        h_box = float(pos.height) * float(h_in)
        if w_box > 1e-4 and h_box > 1e-4:
            box_ar = max(0.05, w_box / h_box)
            cx = 0.5 * (xlim[0] + xlim[1])
            cy = 0.5 * (ylim[0] + ylim[1])
            dx = max(abs(xlim[1] - xlim[0]), 1e-9)
            dy = max(abs(ylim[1] - ylim[0]), 1e-9)
            if dx / dy < box_ar:
                hx = 0.5 * dy * box_ar
                ax.set_xlim(cx - hx, cx + hx, auto=True)
                ax.set_ylim(ylim[0], ylim[1], auto=True)
                return
            hy = 0.5 * dx / box_ar
            ax.set_xlim(xlim[0], xlim[1], auto=True)
            ax.set_ylim(cy - hy, cy + hy, auto=True)
            return
        ax.set_xlim(xlim[0], xlim[1], auto=True)
        ax.set_ylim(ylim[0], ylim[1], auto=True)

    def _finalize_plot(
        self,
        *,
        chart_kind: str = "",
        shared_x_axes: list[Any] | None = None,
    ) -> None:
        """Capture baseline view limits, clear stale pins, and draw cleanly."""
        self._zoom_anim_timer.stop()
        self._plate_timer.stop()
        self._restore_constrained_layout()
        self._chart_kind = chart_kind
        self._pan_state = None
        had_pins = bool(self._pins)
        self._pins.clear()
        self._pin_seq = 0
        was_zoomed = self._zoomed
        self._zoomed = False
        self._orig_limits.clear()
        self._target_limits.clear()
        for ax in self.fig.axes:
            is_eq = ax.get_aspect() in (1.0, "equal")
            base_xl = tuple(float(v) for v in ax.get_xlim())
            base_yl = tuple(float(v) for v in ax.get_ylim())
            if is_eq and ax.get_adjustable() == "datalim":
                self._fit_equal_datalim(ax, base_xl, base_yl)
            self._orig_limits[ax] = {
                "xlim": tuple(float(v) for v in ax.get_xlim()),
                "ylim": tuple(float(v) for v in ax.get_ylim()),
                "base_xlim": base_xl,
                "base_ylim": base_yl,
                "polar": ax.name == "polar",
                "log_x": ax.get_xscale() == "log",
                "equal": is_eq,
            }
        self._shared_x_axes = list(shared_x_axes) if shared_x_axes is not None else []
        if had_pins:
            self.pins_changed.emit(0)
        if was_zoomed:
            self.view_changed.emit(False)
        self.draw_idle()

    def is_zoomed(self) -> bool:
        """Return True if the canvas has been zoomed or panned from its default view."""
        return bool(self._zoomed)

    def pin_count(self) -> int:
        return len(self._pins)

    @property
    def pinned_points(self) -> list[dict[str, Any]]:
        """Read-only snapshot of user-pinned points on this canvas."""
        return [
            {
                "id": int(p["id"]),
                "kind": str(p["kind"]),
                "x": float(p["sx"]),
                "y": float(p["sy"]),
                "y2": (float(p["sy2"]) if p["sy2"] is not None else None),
                "text": str(p["text"]),
            }
            for p in self._pins
        ]

    def _set_zoomed_flag(self, zoomed: bool) -> None:
        z = bool(zoomed)
        if z != self._zoomed:
            self._zoomed = z
            self.view_changed.emit(z)

    def _remove_pin_entry(self, pin: dict[str, Any]) -> None:
        for art in pin.get("artists", ()):
            try:
                art.remove()
            except Exception:
                pass

    def toggle_pin_at(self, ax, xdata: float, ydata: float) -> bool:
        """Pin or unpin the snapped trace point near ``(xdata, ydata)`` inside ``ax``.

        Returns ``True`` if a pin was added, ``False`` if an existing pin was removed or invalid.
        """
        if ax not in self.fig.axes:
            return False
        snap = self._snap_point(ax, xdata, ydata)
        if snap is None:
            return False

        sx, sy, sy2 = float(snap["sx"]), float(snap["sy"]), snap["sy2"]
        try:
            new_disp = ax.transData.transform((sx, sy))
        except Exception:
            new_disp = None

        # Toggle off if clicking near an existing pin on the same axis
        for i, existing in enumerate(self._pins):
            if existing["ax"] is not ax:
                continue
            same_pt = (
                math.isclose(existing["sx"], sx, rel_tol=1e-6, abs_tol=1e-12)
                and math.isclose(existing["sy"], sy, rel_tol=1e-6, abs_tol=1e-12)
            )
            near_px = False
            if new_disp is not None:
                try:
                    old_disp = ax.transData.transform((existing["sx"], existing["sy"]))
                    near_px = math.hypot(new_disp[0] - old_disp[0], new_disp[1] - old_disp[1]) <= 16.0
                except Exception:
                    near_px = False
            if same_pt or near_px:
                removed = self._pins.pop(i)
                self._remove_pin_entry(removed)
                self._relayout_plates(force=True)
                self.pins_changed.emit(len(self._pins))
                self.draw_idle()
                return False

        if len(self._pins) >= self._max_pins:
            oldest = self._pins.pop(0)
            self._remove_pin_entry(oldest)

        self._pin_seq += 1
        pin_id = self._pin_seq
        pal = self._pal
        accent = pal["accent"]

        lines = list(snap["lines"])
        # Keep on-chart pinned plates crisp & compact (2 lines on Bode/Time) so they never crowd
        if snap["kind"] == "bode_mag" and len(lines) >= 2:
            if sy2 is not None:
                tr_cur = self._trackers.get(ax, {})
                lbl1 = tr_cur.get("y1_label", "S21")
                badge_lines = [f"#{pin_id} · {lines[0]}", f"{lbl1} {sy:.2f} · S11 {float(sy2):.2f} dB"]
            else:
                badge_lines = [f"#{pin_id} · {lines[0]}", lines[1]]
        elif snap["kind"] in ("bode_phase", "bode_gd") and len(lines) >= 2:
            badge_lines = [f"#{pin_id} · {lines[0]}", lines[1]]
        elif lines:
            badge_lines = [f"#{pin_id} · {lines[0]}"] + lines[1:]
        else:
            badge_lines = [f"#{pin_id}"]
        badge_text = "\n".join(badge_lines)
        pin_fs = 6.7 if len(self.fig.axes) > 1 else 7.2
        pin_pad = 0.24 if len(self.fig.axes) > 1 else 0.30

        prev_ax = ax.get_autoscalex_on()
        prev_ay = ax.get_autoscaley_on()
        ax.set_autoscale_on(False)
        artists: list[Any] = []
        try:
            m1, = ax.plot(
                [sx], [sy],
                marker="D", ms=6.2, mfc=accent, mec=pal["text"], mew=1.2,
                linestyle="none", zorder=16,
            )
            artists.append(m1)
            if sy2 is not None and not snap["polar"]:
                m2, = ax.plot(
                    [sx], [float(sy2)],
                    marker="D", ms=5.2, mfc=pal["s11_trace"], mec=pal["text"], mew=1.0,
                    linestyle="none", zorder=15,
                )
                artists.append(m2)
            inst = self._is_instrument()
            pin_arrow_kw: dict[str, Any] = dict(arrowstyle="-", color=accent, lw=0.95 if inst else 0.9, alpha=0.9)
            if inst:
                pin_arrow_kw["connectionstyle"] = "angle,angleA=0,angleB=90,rad=0"
            ann = ax.annotate(
                badge_text,
                xy=(sx, sy),
                xytext=(12, 12),
                textcoords="offset points",
                fontsize=pin_fs,
                family="monospace",
                fontweight="bold",
                color=pal["text"],
                ha="left",
                va="bottom",
                zorder=17,
                bbox=dict(
                    boxstyle=f"{'square' if inst else 'round'},pad={pin_pad:.2f}",
                    facecolor="#0B0601" if inst else pal["card_bg"],
                    edgecolor=accent,
                    linewidth=1.15 if inst else 1.1,
                    alpha=0.96 if inst else 0.94,
                ),
                arrowprops=pin_arrow_kw,
            )
            ann.set_in_layout(False)
            artists.append(ann)
        finally:
            ax.set_autoscalex_on(prev_ax)
            ax.set_autoscaley_on(prev_ay)

        self._pins.append({
            "id": pin_id,
            "ax": ax,
            "kind": snap["kind"],
            "sx": sx,
            "sy": sy,
            "sy2": sy2,
            "lines": lines,
            "text": snap["text"],
            "badge_text": badge_text,
            "fontsize": pin_fs,
            "polar": bool(snap["polar"]),
            "artists": artists,
            "ann": ann,
        })
        self._relayout_plates(force=True)
        self.pins_changed.emit(len(self._pins))
        self.draw_idle()
        return True

    def clear_pins(self) -> int:
        """Remove all user-pinned markers from this canvas."""
        n = len(self._pins)
        if not n:
            return 0
        for pin in self._pins:
            self._remove_pin_entry(pin)
        self._pins.clear()
        self._pin_seq = 0
        self._relayout_plates(force=True)
        self.pins_changed.emit(0)
        self.draw_idle()
        return n

    def target_xlim(self, ax: Any) -> tuple[float, float] | None:
        """Return target x-limits (during smooth animated zoom) or current x-limits."""
        if ax in self._target_limits:
            return self._target_limits[ax][0]
        if ax in self.fig.axes:
            return tuple(float(v) for v in ax.get_xlim())
        return None

    def target_ylim(self, ax: Any) -> tuple[float, float] | None:
        """Return target y-limits (during smooth animated zoom) or current y-limits."""
        if ax in self._target_limits:
            return self._target_limits[ax][1]
        if ax in self.fig.axes:
            return tuple(float(v) for v in ax.get_ylim())
        return None

    def _compute_zoomed_limits(
        self,
        cur_ax: Any,
        x0: float,
        x1: float,
        y0: float,
        y1: float,
        factor: float,
        *,
        center: tuple[float, float] | None = None,
        update_x: bool = True,
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        orig = self._orig_limits[cur_ax]
        if orig["polar"]:
            orig_r1 = max(float(orig["ylim"][1]), 1e-6)
            new_r1 = max(0.05 * orig_r1, min(4.0 * orig_r1, float(y1) * factor))
            return (x0, x1), (0.0, new_r1)

        ox0, ox1 = orig["xlim"]
        oy0, oy1 = orig["ylim"]
        cx = float(center[0]) if (center is not None and math.isfinite(center[0])) else None
        cy = float(center[1]) if (center is not None and math.isfinite(center[1])) else None

        if orig["equal"]:
            cur_dx = max(abs(x1 - x0), 1e-12)
            orig_dx = max(abs(ox1 - ox0), 1e-12)
            eff_f = max(0.10 * orig_dx / cur_dx, min(6.0 * orig_dx / cur_dx, factor))
            ax_cx = cx if cx is not None else 0.5 * (x0 + x1)
            ax_cy = cy if cy is not None else 0.5 * (y0 + y1)
            return (
                (ax_cx - (ax_cx - x0) * eff_f, ax_cx + (x1 - ax_cx) * eff_f),
                (ax_cy - (ax_cy - y0) * eff_f, ax_cy + (y1 - ax_cy) * eff_f),
            )

        nx0, nx1 = x0, x1
        if update_x:
            if orig["log_x"] and x0 > 0.0 and x1 > x0 and ox0 > 0.0 and ox1 > ox0:
                lx0, lx1 = math.log10(x0), math.log10(x1)
                olx0, olx1 = math.log10(ox0), math.log10(ox1)
                orig_ls = max(olx1 - olx0, 0.1)
                cur_ls = max(lx1 - lx0, 1e-6)
                min_ls = max(0.04, 0.02 * orig_ls)
                max_ls = 4.0 * orig_ls
                eff_fx = max(min_ls / cur_ls, min(max_ls / cur_ls, factor))
                lc = math.log10(cx) if (cx is not None and cx > 0.0) else 0.5 * (lx0 + lx1)
                nx0 = 10.0 ** (lc - (lc - lx0) * eff_fx)
                nx1 = 10.0 ** (lc + (lx1 - lc) * eff_fx)
            else:
                orig_dx = max(abs(ox1 - ox0), 1e-12)
                cur_dx = max(abs(x1 - x0), 1e-12)
                eff_fx = max(0.02 * orig_dx / cur_dx, min(6.0 * orig_dx / cur_dx, factor))
                ax_cx = cx if cx is not None else 0.5 * (x0 + x1)
                nx0 = ax_cx - (ax_cx - x0) * eff_fx
                nx1 = ax_cx + (x1 - ax_cx) * eff_fx

        orig_dy = max(abs(oy1 - oy0), 1e-12)
        cur_dy = max(abs(y1 - y0), 1e-12)
        eff_fy = max(0.02 * orig_dy / cur_dy, min(6.0 * orig_dy / cur_dy, factor))
        ax_cy = cy if cy is not None else 0.5 * (y0 + y1)
        ny0 = ax_cy - (ax_cy - y0) * eff_fy
        ny1 = ax_cy + (y1 - ax_cy) * eff_fy
        return (nx0, nx1), (ny0, ny1)

    def _step_zoom_animation(self, *, blend_override: float | None = None) -> None:
        """Advance smooth time-delta exponential easing toward ``_target_limits``."""
        if not self._target_limits:
            self._zoom_anim_timer.stop()
            return
        now = time.perf_counter()
        if blend_override is not None:
            alpha = float(blend_override)
        else:
            dt = max(0.008, min(0.08, now - self._last_anim_t)) if self._last_anim_t > 0 else 0.016
            # ~55 ms exponential time constant: silky glide with crisp settle in ~150 ms
            alpha = 1.0 - math.exp(-dt / 0.055)
        self._last_anim_t = now

        still_moving = False
        shared_set = set(self._shared_x_axes)
        shared_x_applied: tuple[float, float] | None = None

        for ax, (tx, ty) in list(self._target_limits.items()):
            if ax not in self.fig.axes:
                self._target_limits.pop(ax, None)
                continue
            orig = self._orig_limits.get(ax)
            if orig is None:
                continue

            if orig["polar"]:
                _r0, r1 = ax.get_ylim()
                tr1 = float(ty[1])
                dr = tr1 - float(r1)
                if abs(dr) <= max(1e-4, 1e-3 * max(abs(tr1), 1.0)):
                    ax.set_ylim(0.0, tr1)
                else:
                    ax.set_ylim(0.0, float(r1) + dr * alpha)
                    still_moving = True
                continue

            cx0, cx1 = (float(v) for v in ax.get_xlim())
            cy0, cy1 = (float(v) for v in ax.get_ylim())
            tx0, tx1 = float(tx[0]), float(tx[1])
            ty0, ty1 = float(ty[0]), float(ty[1])

            # Blend X (geometrically in log10 space for log-X)
            if ax in shared_set and shared_x_applied is not None:
                nx0, nx1 = shared_x_applied
            else:
                if orig["log_x"] and cx0 > 0 and cx1 > 0 and tx0 > 0 and tx1 > 0:
                    lc0, lc1 = math.log10(cx0), math.log10(cx1)
                    lt0, lt1 = math.log10(tx0), math.log10(tx1)
                    span_l = max(abs(lt1 - lt0), 0.1)
                    if abs(lt0 - lc0) <= 1.2e-3 * span_l and abs(lt1 - lc1) <= 1.2e-3 * span_l:
                        nx0, nx1 = tx0, tx1
                    else:
                        nx0 = 10.0 ** (lc0 + (lt0 - lc0) * alpha)
                        nx1 = 10.0 ** (lc1 + (lt1 - lc1) * alpha)
                        still_moving = True
                else:
                    span_x = max(abs(tx1 - tx0), 1e-9)
                    if abs(tx0 - cx0) <= 1.2e-3 * span_x and abs(tx1 - cx1) <= 1.2e-3 * span_x:
                        nx0, nx1 = tx0, tx1
                    else:
                        nx0 = cx0 + (tx0 - cx0) * alpha
                        nx1 = cx1 + (tx1 - cx1) * alpha
                        still_moving = True
                if ax in shared_set:
                    shared_x_applied = (nx0, nx1)
                    for sax in self._shared_x_axes:
                        if sax in self.fig.axes:
                            sax.set_xlim(nx0, nx1)
                else:
                    ax.set_xlim(nx0, nx1, auto=True if orig["equal"] else False)

            # Blend Y linearly
            span_y = max(abs(ty1 - ty0), 1e-9)
            if abs(ty0 - cy0) <= 1.2e-3 * span_y and abs(ty1 - cy1) <= 1.2e-3 * span_y:
                ax.set_ylim(ty0, ty1, auto=True if orig["equal"] else False)
            else:
                ax.set_ylim(
                    cy0 + (ty0 - cy0) * alpha,
                    cy1 + (ty1 - cy1) * alpha,
                    auto=True if orig["equal"] else False,
                )
                still_moving = True

        self._sync_plate_visibility_fast()
        self.draw_idle()

        if not still_moving:
            self._zoom_anim_timer.stop()
            self._target_limits.clear()
            self._plate_timer.start()

    def zoom_by(
        self,
        factor: float,
        *,
        ax: Any | None = None,
        center: tuple[float, float] | None = None,
        animate: bool = True,
    ) -> bool:
        """Smoothly zoom axes by ``factor`` (< 1 zooms in, > 1 zooms out).

        Preserves log-X geometry, shared-X subplot sync, equal-aspect Smith/P-Z,
        and radial Polar scaling. When ``animate=True``, glides smoothly via a
        60 FPS exponential ease after an immediate first step.
        """
        if not self.fig.axes or not math.isfinite(factor) or factor <= 0.0:
            return False

        target_axes = [ax] if (ax is not None and ax in self.fig.axes) else list(self.fig.axes)
        if not target_axes:
            return False

        self.hide_trackers()
        self._pause_constrained_layout()

        shared_set = set(self._shared_x_axes)
        shared_new_x: tuple[float, float] | None = None
        changed = False

        for cur_ax in target_axes:
            if cur_ax not in self._orig_limits:
                continue
            if cur_ax in self._target_limits:
                bx, by = self._target_limits[cur_ax]
            else:
                bx = tuple(float(v) for v in cur_ax.get_xlim())
                by = tuple(float(v) for v in cur_ax.get_ylim())

            use_center = center if (ax is cur_ax) else None
            do_x = (cur_ax not in shared_set) or (shared_new_x is None)
            nx, ny = self._compute_zoomed_limits(
                cur_ax, bx[0], bx[1], by[0], by[1], factor,
                center=use_center, update_x=do_x,
            )
            if cur_ax in shared_set:
                if shared_new_x is None:
                    shared_new_x = nx
                else:
                    nx = shared_new_x
            self._target_limits[cur_ax] = (nx, ny)
            changed = True

        # Keep sibling shared-X axes synced in target limits
        if shared_new_x is not None:
            for sax in self._shared_x_axes:
                if sax in self.fig.axes and sax not in self._target_limits:
                    sy = tuple(float(v) for v in sax.get_ylim())
                    self._target_limits[sax] = (shared_new_x, sy)

        if not changed:
            return False

        self._set_zoomed_flag(True)
        if not animate:
            self._zoom_anim_timer.stop()
            for cur_ax, (tx, ty) in self._target_limits.items():
                if cur_ax not in self.fig.axes:
                    continue
                orig = self._orig_limits.get(cur_ax)
                if orig and orig["polar"]:
                    cur_ax.set_ylim(*ty)
                else:
                    eq = bool(orig and orig["equal"])
                    cur_ax.set_xlim(*tx, auto=eq)
                    cur_ax.set_ylim(*ty, auto=eq)
            self._target_limits.clear()
            self._relayout_plates(force=True)
            self.draw_idle()
            return True

        was_active = self._zoom_anim_timer.isActive()
        self._last_anim_t = time.perf_counter()
        if not was_active:
            # Zero-latency initial easing step + smooth glide to target
            self._step_zoom_animation(blend_override=0.34)
            if self._target_limits:
                self._zoom_anim_timer.start()
        self._plate_timer.start()
        return True

    def zoom_in(self, *, animate: bool = True) -> bool:
        """Gently zoom in smoothly around the chart center."""
        return self.zoom_by(0.80, animate=animate)

    def zoom_out(self, *, animate: bool = True) -> bool:
        """Gently zoom out smoothly around the chart center."""
        return self.zoom_by(1.25, animate=animate)

    def pan_by_fraction(self, dx_frac: float, dy_frac: float, *, ax: Any | None = None) -> bool:
        """Pan axes by a fraction of current visible span (used by keyboard arrows)."""
        if not self.fig.axes:
            return False
        self._zoom_anim_timer.stop()
        self._target_limits.clear()
        self._pause_constrained_layout()
        target_axes = [ax] if (ax is not None and ax in self.fig.axes) else list(self.fig.axes)
        shared_set = set(self._shared_x_axes)
        shared_x_done = False
        changed = False
        for cur_ax in target_axes:
            orig = self._orig_limits.get(cur_ax)
            if orig is None or orig["polar"]:
                continue
            x0, x1 = (float(v) for v in cur_ax.get_xlim())
            y0, y1 = (float(v) for v in cur_ax.get_ylim())
            if dx_frac != 0.0 and ((cur_ax not in shared_set) or not shared_x_done):
                if orig["log_x"] and x0 > 0.0 and x1 > x0:
                    lx0, lx1 = math.log10(x0), math.log10(x1)
                    dlx = dx_frac * (lx1 - lx0)
                    nx0, nx1 = 10.0 ** (lx0 + dlx), 10.0 ** (lx1 + dlx)
                else:
                    dx = dx_frac * (x1 - x0)
                    nx0, nx1 = x0 + dx, x1 + dx
                if cur_ax in shared_set:
                    for sax in self._shared_x_axes:
                        if sax in self.fig.axes:
                            sax.set_xlim(nx0, nx1)
                    shared_x_done = True
                else:
                    cur_ax.set_xlim(nx0, nx1, auto=bool(orig["equal"]))
                changed = True
            if dy_frac != 0.0:
                dy = dy_frac * (y1 - y0)
                cur_ax.set_ylim(y0 + dy, y1 + dy, auto=bool(orig["equal"]))
                changed = True
        if changed:
            self._set_zoomed_flag(True)
            self._sync_plate_visibility_fast()
            self._plate_timer.start()
            self.draw_idle()
        return changed

    def reset_view(self, *, animate: bool = False) -> None:
        """Restore all axes to their original synthesized limits."""
        self._zoom_anim_timer.stop()
        self._plate_timer.stop()
        self._target_limits.clear()
        if not self._orig_limits:
            return
        if animate:
            self._pause_constrained_layout()
            for ax, orig in self._orig_limits.items():
                if ax in self.fig.axes:
                    self._target_limits[ax] = (orig["xlim"], orig["ylim"])
            self._set_zoomed_flag(False)
            self._last_anim_t = time.perf_counter()
            self._step_zoom_animation(blend_override=0.35)
            if self._target_limits:
                self._zoom_anim_timer.start()
            return
        self._restore_constrained_layout()
        for ax, orig in self._orig_limits.items():
            if ax not in self.fig.axes:
                continue
            if orig["polar"]:
                ax.set_ylim(*orig["ylim"])
            elif orig["equal"] and ax.get_adjustable() == "datalim":
                ax.set_xlim(*orig["xlim"], auto=True)
                ax.set_ylim(*orig["ylim"], auto=True)
            else:
                ax.set_xlim(*orig["xlim"])
                ax.set_ylim(*orig["ylim"])
        self._set_zoomed_flag(False)
        self._relayout_plates(force=True)
        self.draw_idle()

    def _hit_axis_and_data(self, pos: QPointF) -> tuple[Any | None, tuple[float, float] | None]:
        """Map Qt logical widget position ``pos`` to ``(ax, (xdata, ydata))``."""
        if not self.fig.axes:
            return None, None
        dpr = float(getattr(self, "device_pixel_ratio", 1.0) or 1.0)
        x_fig = float(pos.x()) * dpr
        y_fig = (float(self.height()) - float(pos.y())) * dpr
        for ax in reversed(self.fig.axes):
            bbox = ax.bbox
            if bbox.x0 <= x_fig <= bbox.x1 and bbox.y0 <= y_fig <= bbox.y1:
                try:
                    inv = ax.transData.inverted().transform((x_fig, y_fig))
                    xd, yd = float(inv[0]), float(inv[1])
                    if math.isfinite(xd) and math.isfinite(yd):
                        return ax, (xd, yd)
                except Exception:
                    pass
                return ax, None
        return None, None

    def event(self, ev) -> bool:
        if ev.type() == QEvent.NativeGesture:
            if getattr(ev, "gestureType", None) and ev.gestureType() == Qt.ZoomNativeGesture:
                # Silky macOS trackpad pinch-to-zoom centered under pointer
                scale_delta = max(-0.14, min(0.14, float(ev.value()) * 0.65))
                if abs(scale_delta) > 1e-4:
                    pos = ev.position() if hasattr(ev, "position") else QPointF(self.width() * 0.5, self.height() * 0.5)
                    ax, center = self._hit_axis_and_data(pos)
                    self.zoom_by(math.exp(-scale_delta), ax=ax, center=center, animate=True)
                ev.accept()
                return True
        return super().event(ev)

    def wheelEvent(self, event) -> None:  # noqa: N802
        """Proportional, silky-smooth cursor-centered zoom for trackpads & mouse wheels."""
        px_y = event.pixelDelta().y()
        ang_y = event.angleDelta().y()
        if px_y != 0:
            delta_log = max(-0.075, min(0.075, float(px_y) * 0.0020))
        elif ang_y != 0:
            delta_log = max(-0.13, min(0.13, (float(ang_y) / 120.0) * 0.10))
        else:
            event.ignore()
            return
        ax, center = self._hit_axis_and_data(event.position())
        if ax is None:
            ax = self.fig.axes[0] if self.fig.axes else None
        if ax is not None:
            self.zoom_by(math.exp(-delta_log), ax=ax, center=center, animate=True)
        event.accept()

    def _on_mouse_press(self, event) -> None:
        if event.dblclick:
            self._pan_state = None
            self.reset_view()
            return
        if event.inaxes is None or event.button not in (1, 2, 3):
            return
        self._zoom_anim_timer.stop()
        self._target_limits.clear()
        ax = event.inaxes
        orig = self._orig_limits.get(ax)
        self._pan_state = {
            "button": int(event.button),
            "ax": ax,
            "polar": bool(orig["polar"]) if orig is not None else (ax.name == "polar"),
            "log_x": bool(orig["log_x"]) if orig is not None else (ax.get_xscale() == "log"),
            "x_px": float(event.x),
            "y_px": float(event.y),
            "xdata": event.xdata,
            "ydata": event.ydata,
            "bbox": ax.bbox,
            "xlim": tuple(float(v) for v in ax.get_xlim()),
            "ylim": tuple(float(v) for v in ax.get_ylim()),
            "moved": False,
        }

    def _on_mouse_move(self, event) -> None:
        if self._pan_state is not None:
            st = self._pan_state
            if st["polar"]:
                return
            dx_px = float(event.x) - st["x_px"]
            dy_px = float(event.y) - st["y_px"]
            if not st["moved"] and math.hypot(dx_px, dy_px) > 4.0:
                st["moved"] = True
                self.hide_trackers()
                self._pause_constrained_layout()
                self.setCursor(Qt.ClosedHandCursor)
            if st["moved"]:
                ax = st["ax"]
                bbox = st["bbox"]
                bw = max(float(bbox.width), 1.0)
                bh = max(float(bbox.height), 1.0)
                x0, x1 = st["xlim"]
                y0, y1 = st["ylim"]
                if st["log_x"] and x0 > 0.0 and x1 > x0:
                    lx0, lx1 = math.log10(x0), math.log10(x1)
                    dlx = (dx_px / bw) * (lx1 - lx0)
                    nx0, nx1 = 10.0 ** (lx0 - dlx), 10.0 ** (lx1 - dlx)
                else:
                    dx = (dx_px / bw) * (x1 - x0)
                    nx0, nx1 = x0 - dx, x1 - dx
                dy = (dy_px / bh) * (y1 - y0)
                orig_p = self._orig_limits.get(ax)
                eq_p = bool(orig_p and orig_p["equal"])
                if ax in self._shared_x_axes:
                    for sax in self._shared_x_axes:
                        if sax in self.fig.axes:
                            sax.set_xlim(nx0, nx1)
                else:
                    ax.set_xlim(nx0, nx1, auto=eq_p)
                ax.set_ylim(y0 - dy, y1 - dy, auto=eq_p)
                self._set_zoomed_flag(True)
                self._sync_plate_visibility_fast()
                self.draw_idle()
            return

        if self._zoom_anim_timer.isActive():
            return
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            self.hide_trackers()
            return
        self.update_tracker_at(event.inaxes, float(event.xdata), float(event.ydata))

    def _on_mouse_release(self, event) -> None:
        st = self._pan_state
        self._pan_state = None
        self.unsetCursor()
        if st is None:
            return
        if st["moved"]:
            self._plate_timer.start()
            return
        if st["button"] == 1 and st["xdata"] is not None and st["ydata"] is not None:
            self.toggle_pin_at(st["ax"], float(st["xdata"]), float(st["ydata"]))
        elif st["button"] == 3:
            self.clear_pins()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        key = event.key()
        if key in (Qt.Key_Plus, Qt.Key_Equal):
            self.zoom_in()
            event.accept()
            return
        if key in (Qt.Key_Minus, Qt.Key_Underscore):
            self.zoom_out()
            event.accept()
            return
        if key == Qt.Key_Left:
            self.pan_by_fraction(-0.08, 0.0)
            event.accept()
            return
        if key == Qt.Key_Right:
            self.pan_by_fraction(+0.08, 0.0)
            event.accept()
            return
        if key == Qt.Key_Up:
            self.pan_by_fraction(0.0, +0.08)
            event.accept()
            return
        if key == Qt.Key_Down:
            self.pan_by_fraction(0.0, -0.08)
            event.accept()
            return
        if key in (Qt.Key_R, Qt.Key_0):
            self.reset_view()
            event.accept()
            return
        if key == Qt.Key_Escape:
            self.clear_pins()
            event.accept()
            return
        super().keyPressEvent(event)

    # ------------------------------------------------------------------
    # Direct Chart Export Helpers (PNG, SVG, Clipboard, Pinned CSV)
    # ------------------------------------------------------------------

    def export_png(self, path: str | Path, *, dpi: int = 220) -> Path:
        """Save the active chart figure (including zoom/pan & pins) as a HiDPI PNG."""
        self.flush_deferred_render()
        out = Path(path)
        self.hide_trackers()
        self.fig.savefig(
            out,
            format="png",
            dpi=int(dpi),
            facecolor=self._pal["plot_bg"],
            bbox_inches="tight",
            pad_inches=0.12,
        )
        return out

    def export_svg(self, path: str | Path) -> Path:
        """Save the active chart figure (including zoom/pan & pins) as vector SVG."""
        self.flush_deferred_render()
        out = Path(path)
        self.hide_trackers()
        self.fig.savefig(
            out,
            format="svg",
            facecolor=self._pal["plot_bg"],
            bbox_inches="tight",
            pad_inches=0.12,
        )
        return out

    def copy_image_to_clipboard(self, *, dpi: int = 200) -> bool:
        """Render the active chart as HiDPI PNG and copy it to the system clipboard."""
        self.flush_deferred_render()
        self.hide_trackers()
        buf = io.BytesIO()
        self.fig.savefig(
            buf,
            format="png",
            dpi=int(dpi),
            facecolor=self._pal["plot_bg"],
            bbox_inches="tight",
            pad_inches=0.12,
        )
        img = QImage.fromData(buf.getvalue(), "PNG")
        if img.isNull():
            return False
        cb = QApplication.clipboard()
        if cb is None:
            return False
        cb.setImage(img)
        return True

    def export_pins_csv(self, path: str | Path) -> Path:
        """Export user-pinned points on this canvas to a clean UTF-8 CSV file."""
        out = Path(path)
        with out.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(["pin", "chart", "x", "y", "y2", "readout"])
            for p in self.pinned_points:
                writer.writerow([
                    f"#{p['id']}",
                    p["kind"],
                    f"{p['x']:.12g}",
                    f"{p['y']:.12g}",
                    "" if p["y2"] is None else f"{p['y2']:.12g}",
                    p["text"].replace("\n", " | "),
                ])
        return out

    # -- Tab 1: Magnitude / S-Parameters + Phase + Group Delay ---------------

    def plot_response(
        self,
        f_hz: np.ndarray,
        mag_db: np.ndarray,
        phase_deg: np.ndarray,
        group_delay_s: np.ndarray,
        *,
        title: str = "Frequency Response",
        cutoff_hz: float | None = None,
        cutoff2_hz: float | None = None,
        log_freq: bool = True,
        base_f_hz: np.ndarray | None = None,
        base_s21_db: np.ndarray | None = None,
        base_s11_db: np.ndarray | None = None,
        base_phase_deg: np.ndarray | None = None,
        base_gd_s: np.ndarray | None = None,
        s11_db: np.ndarray | None = None,
        show_base: bool = True,
        show_s21: bool = True,
        show_s11: bool = True,
        show_gd: bool = True,
        show_markers: bool = True,
        notch_freqs_hz: list[float] | None = None,
        view_mode: str = "all",
        overlay_f_hz: np.ndarray | None = None,
        overlay_s21_db: np.ndarray | None = None,
        overlay_s11_db: np.ndarray | None = None,
        overlay_label: str = "Measured .s2p",
        compare_overlay: dict[str, Any] | None = None,
        ftype: str | None = None,
        clip_negative_notch: bool = True,
    ) -> None:
        """Plot Bode / S-parameter charts with derived special points and in-chart tracking."""
        pal = self._pal
        mode = view_mode if view_mode in ("all", "mag", "phase", "gd") else "all"
        self.fig.clear()
        self._apply_layout_margins()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self._plate_groups.clear()
        self.derived_points = []

        f_div, f_unit = freq_scale_unit(f_hz, cutoff_hz)
        x = f_hz / f_div
        bx = base_f_hz / f_div if base_f_hz is not None else x
        use_log = bool(log_freq and len(x) > 0 and np.all(x > 0))
        cmp_col = "#32D7E8" if pal.get("is_dark", True) else "#008B9B"
        cmp_lbl = str(compare_overlay.get("label", "Compare Ref")) if compare_overlay else ""
        cmp_short = cmp_lbl if len(cmp_lbl) <= 28 else (cmp_lbl[:27] + "…")

        axes_map: dict[str, Any] = {}
        ax_list: list = []

        def _render_mag(ax, *, full_pane: bool) -> None:
            if show_base and base_s21_db is not None and show_s21:
                ax.plot(bx, base_s21_db, color=pal["base_trace"], lw=1.25,
                        alpha=0.55, ls="-", label=self._t("Base S21 (ideal)", "Идеал S21"), zorder=2)
            if show_base and base_s11_db is not None and show_s11:
                ax.plot(bx, base_s11_db, color=pal["base_trace"], lw=1.05,
                        alpha=0.45, ls="--", label=self._t("Base S11 (ideal)", "Идеал S11"), zorder=2)
            if show_s21:
                lbl = "S21 (dB)" if s11_db is not None else "|H(f)| (dB)"
                lw_s21 = 2.0 if full_pane else 1.85
                ax.plot(x, mag_db, color=pal["s21_trace"], lw=lw_s21, label=lbl, zorder=4)
                self._plot_glow_under(ax, x, mag_db, color=pal["s21_trace"], lw=lw_s21, zorder=4)
            if show_s11 and s11_db is not None:
                lw_s11 = 1.65 if full_pane else 1.5
                ax.plot(x, s11_db, color=pal["s11_trace"], lw=lw_s11, label="S11 (dB)", zorder=3)
                self._plot_glow_under(ax, x, s11_db, color=pal["s11_trace"], lw=lw_s11, zorder=3)
            if overlay_f_hz is not None and len(overlay_f_hz) > 0:
                ox = np.asarray(overlay_f_hz, dtype=float) / f_div
                ov_col = "#FF2D55" if not pal.get("is_dark", True) else "#FF6482"
                ov_col2 = "#AF52DE" if not pal.get("is_dark", True) else "#BF5AF2"
                if show_s21 and overlay_s21_db is not None:
                    ax.plot(ox, overlay_s21_db, color=ov_col, lw=1.55, ls=":",
                            label=f"{overlay_label} S21", zorder=5)
                if show_s11 and overlay_s11_db is not None:
                    ax.plot(ox, overlay_s11_db, color=ov_col2, lw=1.35, ls="-.",
                            label=f"{overlay_label} S11", zorder=5)
            if compare_overlay is not None and compare_overlay.get("f_hz") is not None:
                cx = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                c_s21 = compare_overlay.get("s21_db")
                c_s11 = compare_overlay.get("s11_db")
                ref_pfx = self._t("Ref", "Эталон")
                if show_s21 and c_s21 is not None and len(cx) == len(c_s21):
                    ax.plot(cx, c_s21, color=cmp_col, lw=1.6, ls="--",
                            alpha=0.92, label=f"{ref_pfx}: {cmp_short}", zorder=5)
                if show_s11 and c_s11 is not None and len(cx) == len(c_s11):
                    ax.plot(cx, c_s11, color=cmp_col, lw=1.15, ls=":",
                            alpha=0.72, label=f"{ref_pfx} S11", zorder=4)
            ax.set_ylabel(self._t("Magnitude (dB)", "Амплитуда (dB)"))
            mag_t = f"{title} — {self._t('Mag', 'АЧХ')}" if full_pane else title
            ax.set_title(
                self._fit_title(mag_t, 66 if full_pane else 48),
                fontsize=8.3,
                fontweight="bold",
                pad=7,
            )
            self._style_ax(ax)

            y_lo, y_top = -70.0, 3.0
            finite_mag = mag_db[np.isfinite(mag_db)]
            if finite_mag.size:
                y_top = max(2.0, min(20.0, float(np.max(finite_mag)) + 2.5))
                min_mag = float(np.min(finite_mag))
                p5_mag = float(np.percentile(finite_mag, 5))
                target_lo = min(p5_mag - 12.0, max(-100.0, min_mag - 6.0))
                y_lo = max(-100.0, min(-60.0, math.floor(target_lo / 5.0) * 5.0))
                ax.set_ylim(y_lo, y_top)

            # Determine legend corner upfront so interior callouts stay clear of it
            mag_leg_loc = "lower left"
            if show_s11 and s11_db is not None and len(s11_db) >= 4:
                n_edge = max(1, len(s11_db) // 8)
                s11_left = s11_db[:n_edge]
                s11_left_fin = s11_left[np.isfinite(s11_left)]
                if s11_left_fin.size and float(np.min(s11_left_fin)) < -60.0:
                    mag_leg_loc = "lower right"

            # Finalize x-scale & x-limits before free-space plate allocation
            if use_log:
                ax.set_xscale("log")
            if len(x) >= 2 and math.isfinite(x[0]) and math.isfinite(x[-1]) and x[-1] > x[0]:
                ax.set_xlim(float(x[0]), float(x[-1]))
            self._draw_instrument_passband_bar(ax, x, f_div, cutoff_hz, cutoff2_hz, ftype)

            # Derived synthesis & analysis special points on Magnitude (curve-free allocation)
            if show_markers and show_s21 and len(f_hz) >= 4:
                placed_x: list[float] = []
                x0_v, x1_v = float(x[0]), float(x[-1])

                def _far_enough(xv: float) -> bool:
                    for px in placed_x:
                        if use_log and xv > 0 and px > 0:
                            if abs(math.log10(xv) - math.log10(px)) < 0.08:
                                return False
                        elif abs(xv - px) < 0.06 * max(1e-12, x1_v - x0_v):
                            return False
                    return True

                w_pt, h_pt = self._axes_size_pt(ax, n_rows=1 if full_pane else (3 if show_gd else 2))
                placer = FreeSpacePlacer(
                    ax.get_xlim(), ax.get_ylim(), log_x=use_log,
                    ax_w_pt=w_pt, ax_h_pt=h_pt,
                )
                mag_plate_items: list[tuple[Any, float, float, str, dict[str, Any]]] = []
                if show_s21:
                    placer.add_curve(x, mag_db, weight=1.0)
                if show_s11 and s11_db is not None:
                    placer.add_curve(x, s11_db, weight=1.0)
                if show_base and base_s21_db is not None and show_s21:
                    placer.add_curve(bx, base_s21_db, weight=0.45)
                if show_base and base_s11_db is not None and show_s11:
                    placer.add_curve(bx, base_s11_db, weight=0.40)
                if overlay_f_hz is not None and len(overlay_f_hz) > 0:
                    ox_p = np.asarray(overlay_f_hz, dtype=float) / f_div
                    if show_s21 and overlay_s21_db is not None:
                        placer.add_curve(ox_p, overlay_s21_db, weight=0.85)
                    if show_s11 and overlay_s11_db is not None:
                        placer.add_curve(ox_p, overlay_s11_db, weight=0.80)
                if compare_overlay is not None and compare_overlay.get("f_hz") is not None:
                    cx_p = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                    if show_s21 and compare_overlay.get("s21_db") is not None:
                        placer.add_curve(cx_p, compare_overlay["s21_db"], weight=0.85)
                    if show_s11 and compare_overlay.get("s11_db") is not None:
                        placer.add_curve(cx_p, compare_overlay["s11_db"], weight=0.80)
                placer.reserve_legend(mag_leg_loc, ax.get_legend_handles_labels()[1])
                for fc_vl in (cutoff_hz, cutoff2_hz):
                    if fc_vl and fc_vl > 0:
                        placer.add_vline(fc_vl / f_div)

                u_fc1 = placer.to_uv(cutoff_hz / f_div, y_top)[0] if (cutoff_hz and cutoff_hz > 0) else None
                u_fc2 = placer.to_uv(cutoff2_hz / f_div, y_top)[0] if (cutoff2_hz and cutoff2_hz > 0) else None

                # Collect all candidate markers upfront so no plate covers another marker
                fc_items: list[tuple[int, float, float, float, str]] = []
                for idx_c, fc in enumerate((cutoff_hz, cutoff2_hz)):
                    if fc and fc > 0:
                        yv = _interp_y(f_hz, mag_db, fc)
                        if yv is not None and y_lo <= yv <= y_top:
                            xc = fc / f_div
                            lbl_c = ("f1" if (cutoff2_hz and idx_c == 0) else ("f2" if idx_c == 1 else "fc"))
                            fc_items.append((idx_c, fc, xc, yv, lbl_c))
                            placed_x.append(xc)
                            placer.add_marker(xc, yv)

                notch_items: list[tuple[int, float, float, float]] = []
                if notch_freqs_hz:
                    uniq_notches = sorted({fz for fz in notch_freqs_hz if f_hz[0] <= fz <= f_hz[-1]})
                    placed_notches_x: list[float] = []
                    for fz in uniq_notches:
                        if len(notch_items) >= 3:
                            break
                        xz = fz / f_div
                        too_close = False
                        for pnx in placed_notches_x:
                            if use_log and xz > 0 and pnx > 0:
                                if abs(math.log10(xz) - math.log10(pnx)) < 0.015:
                                    too_close = True
                                    break
                            elif abs(xz - pnx) < 0.015 * max(1e-12, x1_v - x0_v):
                                too_close = True
                                break
                        if too_close:
                            continue
                        win = np.abs(f_hz - fz) <= 0.035 * fz
                        if np.any(win):
                            sub_idx = np.where(win)[0]
                            j = int(sub_idx[np.argmin(mag_db[sub_idx])])
                            xz_m = float(x[j])
                            yz_m = float(mag_db[j])
                        else:
                            yz_m = _interp_y(f_hz, mag_db, fz) or y_lo
                            xz_m = xz
                        y_plot = max(y_lo + 2.0, min(y_top - 2.0, yz_m))
                        notch_items.append((len(notch_items), xz_m, y_plot, yz_m))
                        placed_x.append(xz_m)
                        placed_notches_x.append(xz_m)
                        placer.add_marker(xz_m, y_plot)

                s11_item: tuple[float, float, float, float] | None = None
                if show_s11 and s11_db is not None and len(s11_db) == len(f_hz):
                    valid_s11 = np.isfinite(s11_db)
                    if np.any(valid_s11):
                        j_s11 = int(np.argmin(np.where(valid_s11, s11_db, 0.0)))
                        s11_min = float(s11_db[j_s11])
                        x_s11 = float(x[j_s11])
                        if s11_min <= -12.0 and _far_enough(x_s11) and y_lo <= s11_min <= y_top:
                            y_plot = max(y_lo + 3.0, s11_min)
                            s11_item = (x_s11, y_plot, s11_min, float(f_hz[j_s11]))
                            placer.add_marker(x_s11, y_plot)

                # 1. Cutoff corner point(s) (fc, or f1 / f2)
                plate_fs = 7.6 if full_pane else 6.9
                plate_pad = 0.28 if full_pane else 0.22
                ft_low = (ftype or "").strip().lower()
                is_hp_mag = ft_low == "highpass"
                if not ft_low and cutoff_hz and not cutoff2_hz:
                    m_l = mag_db[f_hz < cutoff_hz]
                    m_r = mag_db[f_hz > cutoff_hz]
                    m_l_fin = m_l[np.isfinite(m_l)]
                    m_r_fin = m_r[np.isfinite(m_r)]
                    if m_l_fin.size and m_r_fin.size and float(np.median(m_r_fin)) > float(np.median(m_l_fin)) + 3.0:
                        is_hp_mag = True
                for idx_c, fc, xc, yv, lbl_c in fc_items:
                    u_c, _ = placer.to_uv(xc, yv)
                    lbl_txt = f"{lbl_c}: {xc:.3g} {f_unit} ({yv:.1f} dB)"
                    fc_pr = None
                    if cutoff2_hz:
                        if idx_c == 0:
                            pref_dx = -0.85 if u_c >= 0.26 else 0.85
                            if u_c >= 0.26:
                                fc_pr = (0.015, min(0.985, u_c + 0.04))
                        else:
                            pref_dx = 0.85 if u_c <= 0.74 else -0.85
                            if u_c <= 0.74:
                                fc_pr = (max(0.015, u_c - 0.04), 0.985)
                    elif is_hp_mag:
                        pref_dx = 0.85 if u_c <= 0.75 else -0.85
                        if u_c <= 0.75:
                            fc_pr = (max(0.015, u_c - 0.04), 0.985)
                    else:
                        pref_dx = -0.85 if u_c >= 0.25 else 0.85
                        if u_c >= 0.25:
                            fc_pr = (0.015, min(0.985, u_c + 0.04))
                    kw_fc: dict[str, Any] = {
                        "fontsize": plate_fs,
                        "prefer_dx": pref_dx, "prefer_dy": -0.35, "prefer_u_range": fc_pr,
                    }
                    xy_t, tc_t = placer.allocate(xc, yv, lbl_txt, **kw_fc)
                    ann_fc = self._annotate_point(
                        ax, xc, yv, lbl_txt,
                        color=pal["s21_trace"], marker="o", ms=6.0,
                        xytext=xy_t, textcoords=tc_t, ha="center", va="center",
                        fontsize=plate_fs, box_pad=plate_pad,
                    )
                    mag_plate_items.append((ann_fc, xc, yv, lbl_txt, kw_fc))
                    self.derived_points.append({
                        "chart": "bode_mag", "kind": lbl_c, "f_hz": fc, "mag_db": yv,
                    })

                # 2. Best Return-Loss Match (deepest S11 null)
                if s11_item is not None:
                    x_s11, y_plot, s11_min, f_s11 = s11_item
                    u_s11, _ = placer.to_uv(x_s11, y_plot)
                    s11_txt = f"{self._t('S11 min', 'S11 мин')}: {s11_min:.1f} dB"
                    if u_s11 < 0.14:
                        kw_s11: dict[str, Any] = {
                            "fontsize": plate_fs,
                            "prefer_dx": 1.0, "prefer_dy": 0.45,
                            "u_bounds": (0.04, 0.96), "coord_mode": "offset_points",
                        }
                    elif u_s11 > 0.82:
                        kw_s11 = {
                            "fontsize": plate_fs,
                            "prefer_dx": -1.0, "prefer_dy": 0.45,
                            "u_bounds": (0.04, 0.96), "coord_mode": "offset_points",
                        }
                    else:
                        s11_pr = None
                        if u_fc1 is not None and u_fc2 is None:
                            if u_s11 < u_fc1 and u_fc1 > 0.25:
                                s11_pr = (0.015, min(0.985, u_fc1 + 0.03))
                            elif u_s11 > u_fc1 and u_fc1 < 0.75:
                                s11_pr = (max(0.015, u_fc1 - 0.03), 0.985)
                        kw_s11 = {
                            "fontsize": plate_fs,
                            "prefer_dx": 0.0, "prefer_dy": -0.55,
                            "prefer_u_range": s11_pr, "coord_mode": "axes_fraction",
                        }
                    xy_t, tc_t = placer.allocate(x_s11, y_plot, s11_txt, **kw_s11)
                    ann_s11 = self._annotate_point(
                        ax, x_s11, y_plot, s11_txt,
                        color=pal["s11_trace"], marker="D", ms=5.5,
                        xytext=xy_t, textcoords=tc_t, ha="center", va="center",
                        fontsize=plate_fs, box_pad=plate_pad,
                    )
                    mag_plate_items.append((ann_s11, x_s11, y_plot, s11_txt, kw_s11))
                    self.derived_points.append({
                        "chart": "bode_mag", "kind": "s11_min", "f_hz": f_s11, "s11_db": s11_min,
                    })

                # 3. Synthesized Transmission-Zero / Tank Notches (up to 3) in stopband free space
                for k_n, xz_m, y_plot, yz_m in notch_items:
                    u_z, _ = placer.to_uv(xz_m, y_plot)
                    fz_txt = f"fz{k_n + 1}: {xz_m:.3g} {f_unit}"
                    nz_pr = None
                    pref_dx = 0.45
                    if u_fc1 is not None and u_fc2 is not None:
                        if u_z < u_fc1 and u_fc1 > 0.22:
                            nz_pr = (0.015, max(0.20, u_fc1 - 0.01))
                            pref_dx = -0.45
                        elif u_z > u_fc2 and u_fc2 < 0.78:
                            nz_pr = (min(0.80, u_fc2 + 0.01), 0.985)
                            pref_dx = 0.45
                    elif u_fc1 is not None and u_z < u_fc1 and u_fc1 > 0.22:
                        nz_pr = (0.015, max(0.20, u_fc1 - 0.01))
                        pref_dx = -0.45
                    elif u_fc1 is not None and u_z >= u_fc1 and u_fc1 < 0.78:
                        nz_pr = (min(0.80, u_fc1 + 0.01), 0.985)
                        pref_dx = 0.45
                    kw_fz: dict[str, Any] = {
                        "fontsize": plate_fs,
                        "prefer_dx": pref_dx, "prefer_dy": 0.55,
                        "prefer_u_range": nz_pr,
                    }
                    xy_t, tc_t = placer.allocate(xz_m, y_plot, fz_txt, **kw_fz)
                    ann_fz = self._annotate_point(
                        ax, xz_m, y_plot, fz_txt,
                        color=pal["freq_color"], marker="v", ms=6.0,
                        xytext=xy_t, textcoords=tc_t, ha="center", va="center",
                        fontsize=plate_fs, box_pad=plate_pad,
                    )
                    mag_plate_items.append((ann_fz, xz_m, y_plot, fz_txt, kw_fz))
                    self.derived_points.append({
                        "chart": "bode_mag", "kind": f"fz{k_n + 1}", "f_hz": float(xz_m * f_div), "mag_db": yz_m,
                    })

                if mag_plate_items:
                    self._plate_groups.append({
                        "ax": ax,
                        "placer": placer,
                        "equal_aspect": False,
                        "n_rows": 1 if full_pane else (3 if show_gd else 2),
                        "legend_loc": mag_leg_loc,
                        "static_texts": [],
                        "items": mag_plate_items,
                    })

            self._style_legend(ax, loc=mag_leg_loc)
            self._attach_tracker(ax, {
                "kind": "bode_mag",
                "x": x,
                "y": mag_db,
                "y2": s11_db if (show_s11 and s11_db is not None) else None,
                "base_y1": base_s21_db if (show_base and base_s21_db is not None) else None,
                "y1_label": "S21" if s11_db is not None else "|H|",
                "f_unit": f_unit,
                "log_x": use_log,
            })

        def _render_phase(ax, *, full_pane: bool) -> None:
            if show_base and base_phase_deg is not None:
                ax.plot(bx, base_phase_deg, color=pal["base_trace"], lw=1.2,
                        alpha=0.55, ls="--", label=self._t("Base Phase (ideal)", "Идеал фаза"), zorder=2)
            lw_ph = 1.8 if full_pane else 1.35
            ax.plot(x, phase_deg, color=pal["phase_trace"],
                    lw=lw_ph, label=self._t("Phase (deg)", "Фаза (град.)"), zorder=4)
            self._plot_glow_under(ax, x, phase_deg, color=pal["phase_trace"], lw=lw_ph, zorder=4)
            if compare_overlay is not None and compare_overlay.get("f_hz") is not None:
                cx = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                c_ph = compare_overlay.get("phase_deg")
                if c_ph is not None and len(cx) == len(c_ph):
                    ax.plot(cx, c_ph, color=cmp_col, lw=1.3, ls="--",
                            alpha=0.88, label=f"{self._t('Ref', 'Эталон')}: {cmp_short}", zorder=5)
            ax.set_ylabel(self._t("Phase (deg)", "Фаза (град.)"))
            if full_pane:
                ax.set_title(self._fit_title(f"{title} — {self._t('Phase', 'ФЧХ')}", 66), fontsize=8.8, fontweight="bold", pad=7)
                self._style_legend(ax, loc="lower left")
            self._style_ax(ax)

            if use_log:
                ax.set_xscale("log")
            if len(x) >= 2 and math.isfinite(x[0]) and math.isfinite(x[-1]) and x[-1] > x[0]:
                ax.set_xlim(float(x[0]), float(x[-1]))
            self._draw_instrument_passband_bar(ax, x, f_div, cutoff_hz, cutoff2_hz, ftype)
            ph_vals = [np.asarray(phase_deg, dtype=float)]
            if show_base and base_phase_deg is not None:
                ph_vals.append(np.asarray(base_phase_deg, dtype=float))
            if compare_overlay is not None and compare_overlay.get("phase_deg") is not None:
                ph_vals.append(np.asarray(compare_overlay["phase_deg"], dtype=float))
            ph_fin = np.concatenate([arr[np.isfinite(arr)] for arr in ph_vals if np.any(np.isfinite(arr))]) if ph_vals else np.empty(0)
            if ph_fin.size:
                p_lo, p_hi = float(np.min(ph_fin)), float(np.max(ph_fin))
                p_pad = max(5.0, 0.07 * max(p_hi - p_lo, 1.0))
                ax.set_ylim(p_lo - p_pad, p_hi + p_pad)

            if show_markers and cutoff_hz and cutoff_hz > 0:
                ph_c = _interp_y(f_hz, phase_deg, cutoff_hz)
                if ph_c is not None:
                    xc = cutoff_hz / f_div
                    w_pt, h_pt = self._axes_size_pt(ax, n_rows=1 if full_pane else (3 if show_gd else 2))
                    placer_ph = FreeSpacePlacer(
                        ax.get_xlim(), ax.get_ylim(), log_x=use_log,
                        ax_w_pt=w_pt, ax_h_pt=h_pt,
                    )
                    placer_ph.add_curve(x, phase_deg, weight=1.0)
                    if show_base and base_phase_deg is not None:
                        placer_ph.add_curve(bx, base_phase_deg, weight=0.65)
                    if compare_overlay is not None and compare_overlay.get("f_hz") is not None and compare_overlay.get("phase_deg") is not None:
                        cx_ph = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                        placer_ph.add_curve(cx_ph, compare_overlay["phase_deg"], weight=0.85)
                    if full_pane:
                        placer_ph.reserve_legend("lower left", ax.get_legend_handles_labels()[1])
                    for fc_vl in (cutoff_hz, cutoff2_hz):
                        if fc_vl and fc_vl > 0:
                            placer_ph.add_vline(fc_vl / f_div)
                    ph_fs = 7.6 if full_pane else 6.9
                    ph_pad = 0.28 if full_pane else 0.22
                    ph_txt = f"φ(fc) = {ph_c:.0f}°"
                    kw_ph: dict[str, Any] = {"fontsize": ph_fs}
                    xy_t, tc_t = placer_ph.allocate(xc, ph_c, ph_txt, **kw_ph)
                    ann_ph = self._annotate_point(
                        ax, xc, ph_c, ph_txt,
                        color=pal["phase_trace"], marker="o", ms=5.5,
                        xytext=xy_t, textcoords=tc_t, ha="center", va="center",
                        fontsize=ph_fs, box_pad=ph_pad,
                    )
                    self._plate_groups.append({
                        "ax": ax,
                        "placer": placer_ph,
                        "equal_aspect": False,
                        "n_rows": 1 if full_pane else (3 if show_gd else 2),
                        "legend_loc": "lower left" if full_pane else None,
                        "static_texts": [],
                        "items": [(ann_ph, xc, ph_c, ph_txt, kw_ph)],
                    })
                    self.derived_points.append({
                        "chart": "bode_phase", "kind": "phase_fc", "f_hz": cutoff_hz, "phase_deg": ph_c,
                    })

            self._attach_tracker(ax, {
                "kind": "bode_phase",
                "x": x,
                "y": phase_deg,
                "base_y1": base_phase_deg if (show_base and base_phase_deg is not None) else None,
                "f_unit": f_unit,
                "log_x": use_log,
            })

        def _render_gd(ax, *, full_pane: bool) -> None:
            gd_raw = np.asarray(group_delay_s, dtype=float)
            pb_mask = passband_freq_mask(
                f_hz, cutoff_hz=cutoff_hz, cutoff2_hz=cutoff2_hz, mag_db=mag_db, ftype=ftype,
            )
            pb_gd = gd_raw[pb_mask]
            pb_pos = pb_gd[np.isfinite(pb_gd) & (pb_gd >= 0.0)]
            gd_mul, gd_unit = delay_scale_unit(pb_pos if pb_pos.size >= 4 else gd_raw)
            gd_scaled = gd_raw * gd_mul
            bgd_scaled = None
            if show_base and base_gd_s is not None:
                bgd_scaled = np.asarray(base_gd_s, dtype=float) * gd_mul
                ax.plot(bx, bgd_scaled, color=pal["base_trace"], lw=1.2,
                        alpha=0.55, ls="--", label=self._t("Base Delay (ideal)", "Идеал ГВЗ"), zorder=2)
            lw_gd = 1.8 if full_pane else 1.35
            ax.plot(x, gd_scaled, color=pal["gd_trace"],
                    lw=lw_gd, label=f"{self._t('Group Delay', 'ГВЗ')} ({gd_unit})", zorder=4)
            self._plot_glow_under(ax, x, gd_scaled, color=pal["gd_trace"], lw=lw_gd, zorder=4)
            if compare_overlay is not None and compare_overlay.get("f_hz") is not None:
                cx = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                c_gd = compare_overlay.get("group_delay_s")
                if c_gd is not None and len(cx) == len(c_gd):
                    c_gd_arr = np.asarray(c_gd, dtype=float)
                    ax.plot(cx, c_gd_arr * gd_mul, color=cmp_col, lw=1.3, ls="--",
                            alpha=0.88, label=f"{self._t('Ref', 'Эталон')}: {cmp_short}", zorder=5)
            ax.set_ylabel(f"{self._t('Delay', 'ГВЗ')} ({gd_unit})")
            if full_pane:
                ax.set_title(self._fit_title(f"{title} — {self._t('Delay', 'ГВЗ')}", 66), fontsize=8.8, fontweight="bold", pad=7)
                self._style_legend(ax, loc="upper right")
            self._style_ax(ax)

            fin_gd = gd_scaled[np.isfinite(gd_scaled)]
            y_min_raw = float(np.min(fin_gd)) if fin_gd.size else 0.0
            clip_note = self._t(
                f"↓ Clipped at notches (min: {y_min_raw:.3g} {gd_unit})",
                f"↓ Обрезано на нулях (мин: {y_min_raw:.3g} {gd_unit})",
            )
            if use_log:
                ax.set_xscale("log")
            if len(x) >= 2 and math.isfinite(x[0]) and math.isfinite(x[-1]) and x[-1] > x[0]:
                ax.set_xlim(float(x[0]), float(x[-1]))
            self._draw_instrument_passband_bar(ax, x, f_div, cutoff_hz, cutoff2_hz, ftype)
            pre_gd_texts = len(ax.texts)
            gd_ylo, gd_yhi = apply_group_delay_ylim(
                ax, f_hz, gd_scaled, cutoff_hz,
                fc2_hz=cutoff2_hz, mag_db=mag_db, ftype=ftype,
                unit=gd_unit,
                clip_negative_notch=clip_negative_notch,
                note_text=clip_note,
                note_loc="bottom_notch",
                note_bg=pal["card_bg"],
                note_edge=pal["gd_trace"],
                note_fg=pal["text"],
            )

            if show_markers and len(gd_scaled) > 2:
                # Pick passband/corner peak so stopband anomalies never hijack Peak τ
                cand = np.isfinite(gd_scaled) & pb_mask & (gd_scaled <= gd_yhi)
                if not np.any(cand):
                    cand = np.isfinite(gd_scaled) & (gd_scaled <= gd_yhi)
                if np.any(cand):
                    j_pk = int(np.argmax(np.where(cand, gd_scaled, -np.inf)))
                    x_pk, y_pk = float(x[j_pk]), float(gd_scaled[j_pk])
                    if y_pk > 0:
                        w_pt, h_pt = self._axes_size_pt(ax, n_rows=1 if full_pane else 3)
                        placer_gd = FreeSpacePlacer(
                            ax.get_xlim(), ax.get_ylim(), log_x=use_log,
                            ax_w_pt=w_pt, ax_h_pt=h_pt,
                        )
                        placer_gd.add_curve(x, gd_scaled, weight=1.0)
                        if bgd_scaled is not None:
                            placer_gd.add_curve(bx, bgd_scaled, weight=0.65)
                        if compare_overlay is not None and compare_overlay.get("f_hz") is not None and compare_overlay.get("group_delay_s") is not None:
                            cx_gd = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                            placer_gd.add_curve(cx_gd, np.asarray(compare_overlay["group_delay_s"], dtype=float) * gd_mul, weight=0.85)
                        if full_pane:
                            placer_gd.reserve_legend("upper right", ax.get_legend_handles_labels()[1])
                        clip_texts = list(ax.texts[pre_gd_texts:])
                        for clip_t in clip_texts:
                            placer_gd.reserve_axes_text(clip_t)
                        for fc_vl in (cutoff_hz, cutoff2_hz):
                            if fc_vl and fc_vl > 0:
                                placer_gd.add_vline(fc_vl / f_div)
                        u_pk, _ = placer_gd.to_uv(x_pk, y_pk)
                        gd_fs = 7.6 if full_pane else 6.9
                        gd_pad = 0.28 if full_pane else 0.22
                        gd_txt = f"{self._t('Peak τ', 'Пик τ')}: {y_pk:.3g} {gd_unit}"
                        kw_gd: dict[str, Any] = {
                            "fontsize": gd_fs,
                            "prefer_dx": (-0.65 if u_pk > 0.32 else 0.65),
                            "prefer_dy": 0.15,
                        }
                        xy_t, tc_t = placer_gd.allocate(x_pk, y_pk, gd_txt, **kw_gd)
                        ann_gd = self._annotate_point(
                            ax, x_pk, y_pk, gd_txt,
                            color=pal["gd_trace"], marker="^", ms=5.5,
                            xytext=xy_t, textcoords=tc_t, ha="center", va="center",
                            fontsize=gd_fs, box_pad=gd_pad,
                        )
                        self._plate_groups.append({
                            "ax": ax,
                            "placer": placer_gd,
                            "equal_aspect": False,
                            "n_rows": 1 if full_pane else 3,
                            "legend_loc": "upper right" if full_pane else None,
                            "static_texts": clip_texts,
                            "items": [(ann_gd, x_pk, y_pk, gd_txt, kw_gd)],
                        })
                        self.derived_points.append({
                            "chart": "bode_gd", "kind": "gd_peak", "f_hz": float(f_hz[j_pk]),
                            "delay": y_pk, "unit": gd_unit,
                        })

            self._attach_tracker(ax, {
                "kind": "bode_gd",
                "x": x,
                "y": gd_scaled,
                "base_y1": bgd_scaled,
                "f_unit": f_unit,
                "gd_unit": gd_unit,
                "log_x": use_log,
            })

        if mode == "mag":
            ax_mag = self.fig.add_subplot(111)
            axes_map["mag"] = ax_mag
            ax_list = [ax_mag]
            _render_mag(ax_mag, full_pane=True)
        elif mode == "phase":
            ax_ph = self.fig.add_subplot(111)
            axes_map["phase"] = ax_ph
            ax_list = [ax_ph]
            _render_phase(ax_ph, full_pane=True)
        elif mode == "gd":
            ax_gd = self.fig.add_subplot(111)
            axes_map["gd"] = ax_gd
            ax_list = [ax_gd]
            _render_gd(ax_gd, full_pane=True)
        else:
            n_rows = 3 if show_gd else 2
            ratios = [2.2, 1.0, 1.0] if show_gd else [2.2, 1.0]
            gs = self.fig.add_gridspec(n_rows, 1, height_ratios=ratios, hspace=0.14)
            ax_mag = self.fig.add_subplot(gs[0])
            ax_ph = self.fig.add_subplot(gs[1], sharex=ax_mag)
            axes_map = {"mag": ax_mag, "phase": ax_ph}
            ax_list = [ax_mag, ax_ph]
            _render_mag(ax_mag, full_pane=False)
            _render_phase(ax_ph, full_pane=False)
            if show_gd:
                ax_gd = self.fig.add_subplot(gs[2], sharex=ax_mag)
                axes_map["gd"] = ax_gd
                ax_list.append(ax_gd)
                _render_gd(ax_gd, full_pane=False)

        self.axes = axes_map

        if use_log:
            for ax in ax_list:
                ax.set_xscale("log")
        if len(x) >= 2 and math.isfinite(x[0]) and math.isfinite(x[-1]) and x[-1] > x[0]:
            for ax in ax_list:
                ax.set_xlim(float(x[0]), float(x[-1]))

        for fc in (cutoff_hz, cutoff2_hz):
            if fc and fc > 0:
                xc = fc / f_div
                for ax in ax_list:
                    ax.axvline(xc, color=pal["marker_color"], ls="--", lw=1.0, alpha=0.75)

        ax_list[-1].set_xlabel(f"{self._t('Frequency', 'Частота')} ({f_unit})")
        self._finalize_plot(chart_kind="bode", shared_x_axes=ax_list)

    # -- Tab 2: Smith Chart (S11 reflection disk, true circular arcs) --------

    def plot_smith(
        self,
        s11: np.ndarray | None,
        *,
        base_s11: np.ndarray | None = None,
        f_hz: np.ndarray | None = None,
        cutoff_hz: float | None = None,
        r0: float = 50.0,
        show_base: bool = True,
        show_markers: bool = True,
        title: str = "Smith Chart (S11)",
        overlay_s11: np.ndarray | None = None,
        overlay_label: str = "Measured .s2p",
        compare_overlay: dict[str, Any] | None = None,
        ftype: str | None = None,
        clip_negative_notch: bool = True,
    ) -> None:
        pal = self._pal
        self._deferred_render = None
        self.fig.clear()
        self._apply_layout_margins()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self._plate_groups.clear()
        self._derived_points = []
        ax = self.fig.add_subplot(111)
        self.axes = {"smith": ax}
        ax.set_facecolor(pal["axes_bg"])

        grid_col = pal["spine"]
        for r in (0.0, 0.2, 0.5, 1.0, 2.0, 5.0):
            (cx, _), rad = constant_r_circle(r)
            t = np.linspace(0.0, 2.0 * np.pi, 361)
            ax.plot(cx + rad * np.cos(t), rad * np.sin(t),
                    color=grid_col, lw=0.7, alpha=0.65)
            ax.text((r - 1.0) / (r + 1.0), -0.055, f"{r:g}", fontsize=7.5,
                    color=pal["muted"], ha="center", va="top", clip_on=True)

        for x in (0.25, 0.5, 1.0, 2.0):
            for sx in (+x, -x):
                (cx, cy), rad = constant_x_circle(sx)
                g0 = (1j * sx - 1.0) / (1j * sx + 1.0)
                a_open = math.atan2(0.0 - cy, 1.0 - cx)
                a_rim = math.atan2(g0.imag - cy, g0.real - cx)
                da = (a_rim - a_open + math.pi) % (2.0 * math.pi) - math.pi
                ang = np.linspace(a_open, a_open + da, 240)
                ax.plot(cx + rad * np.cos(ang), cy + rad * np.sin(ang),
                        color=grid_col, lw=0.7, alpha=0.65)

        t = np.linspace(0.0, 2.0 * np.pi, 361)
        ax.plot(np.cos(t), np.sin(t), color=pal["wire_color"], lw=1.2, alpha=0.8)
        ax.plot([-1.0, 1.0], [0.0, 0.0], color=pal["wire_color"], lw=0.8, alpha=0.6)
        ax.plot(0.0, 0.0, marker="+", ms=9, color=pal["s11_trace"], mew=1.8, zorder=4)

        g_ok: np.ndarray | None = None
        f_ok: np.ndarray | None = None
        bg_ok: np.ndarray | None = None
        if show_base and base_s11 is not None:
            g = np.asarray(base_s11, dtype=complex)
            ok = np.isfinite(g)
            bg_ok = g[ok]
            ax.plot(bg_ok.real, bg_ok.imag, color=pal["base_trace"], lw=1.1,
                    alpha=0.55, label=self._t("Base S11 (ideal)", "Идеал S11"), zorder=4)

        if s11 is not None:
            g = np.asarray(s11, dtype=complex)
            ok = np.isfinite(g)
            ax.plot(g.real[ok], g.imag[ok], color=pal["s11_trace"], lw=1.8,
                    label="S11", zorder=5)
            self._plot_glow_under(ax, g.real[ok], g.imag[ok], color=pal["s11_trace"], lw=1.8, zorder=5)
            if np.any(ok):
                g_ok = g[ok]
                f_ok = f_hz[ok] if (f_hz is not None and len(f_hz) == len(g)) else None
                ax.plot(g_ok.real[0], g_ok.imag[0], marker="o", ms=5.5,
                        color=pal["s21_trace"], zorder=6, label=self._t("Start", "Старт"))
                ax.plot(g_ok.real[-1], g_ok.imag[-1], marker="s", ms=5.5,
                        color=pal["phase_trace"], zorder=6, label=self._t("Stop", "Стоп"))
                self._attach_tracker(ax, {
                    "kind": "smith",
                    "x": g_ok.real,
                    "y": g_ok.imag,
                    "f_hz": f_ok,
                    "r0": r0,
                })

        og_ok: np.ndarray | None = None
        if overlay_s11 is not None:
            og = np.asarray(overlay_s11, dtype=complex)
            ook = np.isfinite(og)
            if np.any(ook):
                og_ok = og[ook]
                ov_col = "#FF2D55" if not pal.get("is_dark", True) else "#FF6482"
                ax.plot(og_ok.real, og_ok.imag, color=ov_col, lw=1.55, ls=":",
                        label=f"{overlay_label} S11", zorder=6)
        cmp_s11 = compare_overlay.get("s11_complex") if compare_overlay else None
        cg_ok: np.ndarray | None = None
        if cmp_s11 is not None:
            cg = np.asarray(cmp_s11, dtype=complex)
            cok = np.isfinite(cg)
            if np.any(cok):
                cg_ok = cg[cok]
                cmp_col = "#32D7E8" if pal.get("is_dark", True) else "#008B9B"
                c_lbl = str(compare_overlay.get("label", "Compare Ref"))
                c_short = c_lbl if len(c_lbl) <= 22 else (c_lbl[:21] + "…")
                ax.plot(cg_ok.real, cg_ok.imag, color=cmp_col, lw=1.5, ls="--",
                        alpha=0.9, label=f"{self._t('Ref', 'Эталон')}: {c_short}", zorder=6)

        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal", adjustable="datalim")

        if show_markers and g_ok is not None and g_ok.size:
            w_pt, h_pt = self._axes_size_pt(
                ax, equal_aspect=True, xlim=(-1.08, 1.08), ylim=(-1.08, 1.08),
            )
            placer_sm = FreeSpacePlacer(
                (-1.08, 1.08), (-1.08, 1.08), log_x=False,
                ax_w_pt=w_pt, ax_h_pt=h_pt,
            )
            placer_sm.add_curve(g_ok.real, g_ok.imag, weight=1.0)
            if bg_ok is not None and bg_ok.size:
                placer_sm.add_curve(bg_ok.real, bg_ok.imag, weight=0.65)
            if og_ok is not None and og_ok.size:
                placer_sm.add_curve(og_ok.real, og_ok.imag, weight=0.85)
            if cg_ok is not None and cg_ok.size:
                placer_sm.add_curve(cg_ok.real, cg_ok.imag, weight=0.85)
            # Lightly avoid outer rim circle and real-axis r-tick labels
            placer_sm.add_curve(np.cos(t), np.sin(t), weight=0.35)
            placer_sm.add_curve(np.linspace(-1.0, 1.0, 41), np.zeros(41), weight=0.22)
            placer_sm.reserve_legend("upper right", ax.get_legend_handles_labels()[1])
            placer_sm.add_marker(float(g_ok.real[0]), float(g_ok.imag[0]))
            placer_sm.add_marker(float(g_ok.real[-1]), float(g_ok.imag[-1]))

            j_min = int(np.argmin(np.abs(g_ok)))
            g_min = g_ok[j_min]
            vswr = (1.0 + abs(g_min)) / max(1.0 - abs(g_min), 1e-9)
            placer_sm.add_marker(float(g_min.real), float(g_min.imag))

            g_fc: complex | None = None
            if cutoff_hz and f_ok is not None and len(f_ok):
                j_fc = int(np.argmin(np.abs(f_ok - cutoff_hz)))
                g_fc = g_ok[j_fc]
                placer_sm.add_marker(float(g_fc.real), float(g_fc.imag))

            # Separate directional hints when fc and Best Match sit close together
            sm_items: list[tuple[Any, float, float, str, dict[str, Any]]] = []
            bm_pref_dy = -0.55 if (g_fc is not None and float(g_fc.imag) >= float(g_min.imag)) else 0.55
            fc_pref_dy = -bm_pref_dy
            bm_txt = f"{self._t('Best Match', 'Лучш. согл.')} (VSWR {vswr:.2f})"
            kw_bm: dict[str, Any] = {"prefer_dx": -0.45, "prefer_dy": bm_pref_dy}
            xy_bm, tc_bm = placer_sm.allocate(float(g_min.real), float(g_min.imag), bm_txt, **kw_bm)
            ann_bm = self._annotate_point(
                ax, float(g_min.real), float(g_min.imag), bm_txt,
                color=pal["s11_trace"], marker="*", ms=8.5,
                xytext=xy_bm, textcoords=tc_bm, ha="center", va="center",
            )
            sm_items.append((ann_bm, float(g_min.real), float(g_min.imag), bm_txt, kw_bm))
            self.derived_points.append({
                "chart": "smith", "kind": "best_match", "vswr": vswr,
            })

            if g_fc is not None and cutoff_hz:
                fc_txt = f"fc ({_fmt_freq_compact(cutoff_hz)})"
                kw_sfc: dict[str, Any] = {"prefer_dx": -0.45, "prefer_dy": fc_pref_dy}
                xy_fc, tc_fc = placer_sm.allocate(float(g_fc.real), float(g_fc.imag), fc_txt, **kw_sfc)
                ann_sfc = self._annotate_point(
                    ax, float(g_fc.real), float(g_fc.imag), fc_txt,
                    color=pal["s21_trace"], marker="D", ms=6.0,
                    xytext=xy_fc, textcoords=tc_fc, ha="center", va="center",
                )
                sm_items.append((ann_sfc, float(g_fc.real), float(g_fc.imag), fc_txt, kw_sfc))
                self.derived_points.append({
                    "chart": "smith", "kind": "fc", "f_hz": cutoff_hz,
                })
            self._plate_groups.append({
                "ax": ax,
                "placer": placer_sm,
                "equal_aspect": True,
                "xlim": (-1.08, 1.08),
                "ylim": (-1.08, 1.08),
                "n_rows": 1,
                "legend_loc": "upper right",
                "static_texts": [],
                "items": sm_items,
            })

        if s11 is None and overlay_s11 is None and cmp_s11 is None:
            ax.text(
                0.0, -0.35,
                self._t(
                    "Smith chart displays S11 for Passive LC ladders.",
                    "Диаграмма Смита показывает S11 для пассивных LC-цепей.",
                ),
                ha="center", va="center", color=pal["muted"], fontsize=9.5,
            )

        ax.set_xlabel("Re(Γ)")
        ax.set_ylabel("Im(Γ)")
        ax.set_title(self._fit_title(title, 50), fontsize=9.5, fontweight="bold", pad=8)
        for sp in ax.spines.values():
            sp.set_color(pal["spine"])
        ax.tick_params(colors=pal["muted"], labelsize=9)
        ax.xaxis.label.set_color(pal["muted"])
        ax.yaxis.label.set_color(pal["muted"])
        ax.title.set_color(pal["text"])
        self._style_legend(ax, loc="upper right")
        self._finalize_plot(chart_kind="smith")

    # -- Tab 3: Polar Plot ---------------------------------------------------

    def plot_polar(
        self,
        f_hz: np.ndarray,
        mag_db: np.ndarray,
        phase_deg: np.ndarray,
        *,
        cutoff_hz: float | None = None,
        show_markers: bool = True,
        title: str = "Polar Response H(jω)",
        compare_overlay: dict[str, Any] | None = None,
    ) -> None:
        pal = self._pal
        self._deferred_render = None
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self._plate_groups.clear()
        self._derived_points = []
        if "polar" in self._axes and self._axes["polar"] in self.fig.axes:
            ax = self._axes["polar"]
            ax.cla()
        else:
            self.fig.clear()
            ax = self.fig.add_subplot(111, projection="polar")
            self._axes = {"polar": ax}
        mag = 10.0 ** (np.asarray(mag_db, float) / 20.0)
        theta = np.radians(phase_deg)
        # Keep primary curve as ax.get_lines()[0] (pinned by tests/test_gui.py)
        ax.plot(theta, mag, color=pal["s21_trace"], lw=1.6, zorder=4)
        self._plot_glow_under(ax, theta, mag, color=pal["s21_trace"], lw=1.6, zorder=4)
        if compare_overlay is not None and compare_overlay.get("s21_db") is not None and compare_overlay.get("phase_deg") is not None:
            cmag = 10.0 ** (np.asarray(compare_overlay["s21_db"], float) / 20.0)
            cth = np.radians(np.asarray(compare_overlay["phase_deg"], float))
            cmp_col = "#32D7E8" if pal.get("is_dark", True) else "#008B9B"
            c_lbl = str(compare_overlay.get("label", "Compare Ref"))
            c_short = c_lbl if len(c_lbl) <= 22 else (c_lbl[:21] + "…")
            ax.plot(cth, cmag, color=cmp_col, lw=1.4, ls="--", alpha=0.88,
                    label=f"{self._t('Ref', 'Эталон')}: {c_short}", zorder=3)
        if cutoff_hz and cutoff_hz > 0 and len(f_hz):
            i = int(np.argmin(np.abs(f_hz - cutoff_hz)))
            f_div, f_unit = freq_scale_unit(f_hz, cutoff_hz)
            ax.plot(theta[i], mag[i], marker="o", ms=7, color=pal["phase_trace"],
                    zorder=4, label=f"fc = {cutoff_hz / f_div:.4g} {f_unit}")
            if show_markers:
                raw_deg = float(phase_deg[i])
                wrap_deg = ((raw_deg + 180.0) % 360.0) - 180.0
                if wrap_deg <= -180.0:
                    wrap_deg = 180.0
                th_i = float(theta[i])
                cx = math.cos(th_i)
                cy = math.sin(th_i)
                # Anchor callout inward inside the unit circle so it never overlaps rim degree ticks
                dx = -16 if cx >= 0.0 else 16
                ha_p = "right" if cx >= 0.0 else "left"
                if abs(wrap_deg) <= 35.0 or cy >= 0.0:
                    dy, va_p = -16, "top"
                else:
                    dy, va_p = 14, "bottom"
                self._annotate_point(
                    ax, th_i, float(mag[i]),
                    f"fc: {mag[i]:.2f} ∠{wrap_deg:.0f}°",
                    color=pal["phase_trace"], marker="o", ms=6.5,
                    xytext=(dx, dy), ha=ha_p, va=va_p,
                )
                self.derived_points.append({
                    "chart": "polar", "kind": "fc", "f_hz": cutoff_hz,
                    "mag": float(mag[i]), "phase_deg": raw_deg, "wrapped_deg": wrap_deg,
                })
            self._style_legend(ax, loc="upper right")
        ax.set_title(self._fit_title(title, 50), fontsize=9.5, fontweight="bold", pad=14)
        self._style_ax(ax, polar=True)
        self._attach_tracker(ax, {
            "kind": "polar",
            "x": theta,
            "y": mag,
            "f_hz": f_hz,
            "mag_db": mag_db,
            "phase_deg": phase_deg,
        }, polar=True)
        self._finalize_plot(chart_kind="polar")

    # -- Tab 4: Pole-Zero / FIR Impulse Taps ---------------------------------

    def plot_pz(
        self,
        poles: np.ndarray,
        zeros: np.ndarray,
        *,
        domain: str = "s",
        cutoff_hz: float | None = None,
        show_markers: bool = True,
        title: str = "Pole-Zero Map",
    ) -> None:
        pal = self._pal
        self._deferred_render = None
        self.fig.clear()
        self._apply_layout_margins()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self._plate_groups.clear()
        self._derived_points = []
        ax = self.fig.add_subplot(111)
        self.axes = {"pz": ax}

        poles = np.asarray(poles, dtype=complex)
        zeros = np.asarray(zeros, dtype=complex)
        pz_scale = 1.0
        w_unit = self._t("rad/s", "рад/с")
        if domain != "z":
            mags = [abs(p) for p in poles] + [abs(z) for z in zeros]
            if cutoff_hz and cutoff_hz > 0:
                mags.append(2.0 * math.pi * cutoff_hz)
            max_w = max(mags) if mags else 1.0
            if max_w >= 1e9:
                pz_scale, w_unit = 1e9, self._t("Grad/s", "Град/с")
            elif max_w >= 1e6:
                pz_scale, w_unit = 1e6, self._t("Mrad/s", "Мрад/с")
            elif max_w >= 1e3:
                pz_scale, w_unit = 1e3, self._t("krad/s", "крад/с")
        poles_s = poles / pz_scale
        zeros_s = zeros / pz_scale
        if len(poles_s):
            ax.scatter(poles_s.real, poles_s.imag, marker="x", s=85, lw=1.8,
                       color=pal["pole_color"], label=self._t("Poles", "Полюсы"), zorder=4)
        if len(zeros_s):
            ax.scatter(zeros_s.real, zeros_s.imag, marker="o", s=70, lw=1.6,
                       facecolors="none", edgecolors=pal["zero_color"],
                       label=self._t("Zeros", "Нули"), zorder=4)
        ax.axhline(0, color=pal["spine"], lw=0.9)
        ax.axvline(0, color=pal["spine"], lw=0.9)

        rad = 1.0 if domain == "z" else ((2.0 * math.pi * cutoff_hz) / pz_scale if (cutoff_hz and cutoff_hz > 0) else None)
        circ_x = circ_y = None
        if rad is not None:
            t = np.linspace(0, 2 * np.pi, 361)
            circ_x, circ_y = rad * np.cos(t), rad * np.sin(t)
            ax.plot(circ_x, circ_y, color=pal["marker_color"],
                    ls=":", lw=1.0, alpha=0.75)

        ax.autoscale_view()
        if domain != "z":
            xlo, xhi = ax.get_xlim()
            ylo, yhi = ax.get_ylim()
            half_y = 0.5 * max(yhi - ylo, 1e-6)
            half_x = 0.5 * max(xhi - xlo, 1e-6)
            min_half_x = 0.65 * half_y
            if half_x < min_half_x:
                ax.set_xlim(min(xlo, -min_half_x * 0.85), max(xhi, min_half_x * 1.15))
        ax.set_aspect("equal", adjustable="datalim")

        # Derived dominant pole callout (curve- and marker-aware free space)
        if show_markers and len(poles_s):
            pz_xlim, pz_ylim = ax.get_xlim(), ax.get_ylim()
            w_pt, h_pt = self._axes_size_pt(
                ax, equal_aspect=True, xlim=pz_xlim, ylim=pz_ylim,
            )
            placer_pz = FreeSpacePlacer(
                pz_xlim, pz_ylim, log_x=False, ax_w_pt=w_pt, ax_h_pt=h_pt,
            )
            if circ_x is not None and circ_y is not None:
                placer_pz.add_curve(circ_x, circ_y, weight=0.6)
            placer_pz.add_vline(0.0)
            placer_pz.add_hline(0.0)
            for p_pt in poles_s:
                placer_pz.add_marker(float(p_pt.real), float(p_pt.imag))
            for z_pt in zeros_s:
                placer_pz.add_marker(float(z_pt.real), float(z_pt.imag))
            placer_pz.reserve_legend("upper right", ax.get_legend_handles_labels()[1])
            pz_items: list[tuple[Any, float, float, str, dict[str, Any]]] = []

            if domain == "z":
                j_dom = int(np.argmax(np.abs(poles_s)))
                p_dom = poles_s[j_dom]
                r_max = abs(p_dom)
                pz_txt = f"max |z| = {r_max:.4f}"
                kw_pz: dict[str, Any] = {"prefer_dx": -0.5, "prefer_dy": 0.5}
                xy_pz, tc_pz = placer_pz.allocate(float(p_dom.real), float(p_dom.imag), pz_txt, **kw_pz)
                ann_pz = self._annotate_point(
                    ax, float(p_dom.real), float(p_dom.imag), pz_txt,
                    color=pal["pole_color"], marker="o", ms=7.0,
                    xytext=xy_pz, textcoords=tc_pz, ha="center", va="center",
                )
                pz_items.append((ann_pz, float(p_dom.real), float(p_dom.imag), pz_txt, kw_pz))
                self.derived_points.append({"chart": "pz", "kind": "max_pole_radius", "r_max": r_max})
            else:
                upper = [p for p in poles_s if p.imag >= -1e-9 and p.real < -1e-12]
                if upper:
                    p_dom = max(upper, key=lambda p: abs(p) / (-2.0 * p.real))
                    q_max = abs(p_dom) / (-2.0 * p_dom.real)
                    pz_txt = f"{self._t('Dominant', 'Домин.')} Q={q_max:.2f}"
                    kw_pz = {"prefer_dx": 0.65, "prefer_dy": 0.35}
                    xy_pz, tc_pz = placer_pz.allocate(float(p_dom.real), float(p_dom.imag), pz_txt, **kw_pz)
                    ann_pz = self._annotate_point(
                        ax, float(p_dom.real), float(p_dom.imag), pz_txt,
                        color=pal["pole_color"], marker="o", ms=6.5,
                        xytext=xy_pz, textcoords=tc_pz, ha="center", va="center",
                    )
                    pz_items.append((ann_pz, float(p_dom.real), float(p_dom.imag), pz_txt, kw_pz))
                    self.derived_points.append({"chart": "pz", "kind": "dominant_pole", "q_max": q_max})
            if pz_items:
                self._plate_groups.append({
                    "ax": ax,
                    "placer": placer_pz,
                    "equal_aspect": True,
                    "xlim": pz_xlim,
                    "ylim": pz_ylim,
                    "n_rows": 1,
                    "legend_loc": "upper right",
                    "static_texts": [],
                    "items": pz_items,
                })

        ax.set_xlabel("Re(z)" if domain == "z" else self._t(f"Real (σ, {w_unit})", f"Веществ. (σ, {w_unit})"))
        ax.set_ylabel("Im(z)" if domain == "z" else self._t(f"Imag (jω, {w_unit})", f"Мним. (jω, {w_unit})"))
        ax.set_title(self._fit_title(title, 50), fontsize=9.5, fontweight="bold", pad=8)
        self._style_ax(ax)
        self._style_legend(ax, loc="upper right")

        all_pts = list(poles_s) + list(zeros_s)
        p_lbl = self._t("Pole", "Полюс")
        z_lbl = self._t("Zero", "Ноль")
        all_labels = [f"{p_lbl} #{k + 1}" for k in range(len(poles_s))] + [f"{z_lbl} #{k + 1}" for k in range(len(zeros_s))]
        if all_pts:
            self._attach_tracker(ax, {
                "kind": "pz",
                "x": np.array([p.real for p in all_pts], dtype=float),
                "y": np.array([p.imag for p in all_pts], dtype=float),
                "labels": all_labels,
                "pz_domain": domain,
                "pz_scale": pz_scale,
            })
        self._finalize_plot(chart_kind="pz")

    def plot_fir_taps(self, taps: np.ndarray, window: str, *, show_markers: bool = True) -> None:
        pal = self._pal
        self._deferred_render = None
        self.fig.clear()
        self._apply_layout_margins()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self._plate_groups.clear()
        self._derived_points = []
        ax = self.fig.add_subplot(111)
        self.axes = {"taps": ax}
        n = np.arange(len(taps), dtype=float)
        markerline, stemlines, _ = ax.stem(n, taps, basefmt=" ")
        stemlines.set_color(pal["s21_trace"])
        markerline.set_color(pal["zero_color"])
        if show_markers and len(taps):
            ax.margins(y=0.22)
            ax.autoscale_view()
            c_idx = int(np.argmax(np.abs(taps)))
            delay_smp = 0.5 * (len(taps) - 1)
            w_pt, h_pt = self._axes_size_pt(ax)
            placer_fir = FreeSpacePlacer(
                ax.get_xlim(), ax.get_ylim(), log_x=False, ax_w_pt=w_pt, ax_h_pt=h_pt,
            )
            placer_fir.add_curve(n, taps, weight=1.0)
            placer_fir.add_hline(0.0)
            fir_txt = self._t(
                f"Peak n={c_idx} · Delay={delay_smp:g} smp",
                f"Пик n={c_idx} · Задерж.={delay_smp:g} отсч.",
            )
            kw_fir: dict[str, Any] = {
                "prefer_dx": 0.0,
                "prefer_dy": (1.0 if float(taps[c_idx]) >= 0.0 else -1.0),
            }
            xy_f, tc_f = placer_fir.allocate(float(c_idx), float(taps[c_idx]), fir_txt, **kw_fir)
            ann_fir = self._annotate_point(
                ax, float(c_idx), float(taps[c_idx]), fir_txt,
                color=pal["freq_color"], marker="o", ms=6.0,
                xytext=xy_f, textcoords=tc_f, ha="center", va="center",
            )
            self._plate_groups.append({
                "ax": ax,
                "placer": placer_fir,
                "equal_aspect": False,
                "n_rows": 1,
                "legend_loc": None,
                "static_texts": [],
                "items": [(ann_fir, float(c_idx), float(taps[c_idx]), fir_txt, kw_fir)],
            })
            self.derived_points.append({"chart": "fir", "kind": "center_tap", "n": c_idx, "delay": delay_smp})
        ax.set_title(
            self._t(
                f"FIR Impulse Response ({len(taps)} taps, {window} window)",
                f"ИХ FIR ({len(taps)} отводов, окно {window})",
            ),
            fontsize=9.5, fontweight="bold", pad=8,
        )
        ax.set_xlabel(self._t("Sample n", "Отсчёт n"))
        ax.set_ylabel("h[n]")
        self._style_ax(ax)
        self._attach_tracker(ax, {"kind": "fir", "x": n, "y": np.asarray(taps, dtype=float)})
        self._finalize_plot(chart_kind="fir")

    # -- Tab 5: Time Domain (Step & Impulse) ---------------------------------

    def plot_time(
        self,
        step_t: np.ndarray,
        step_y: np.ndarray,
        imp_t: np.ndarray | None = None,
        imp_y: np.ndarray | None = None,
        *,
        show_markers: bool = True,
        ringing_settle_band: float = 0.02,
        title: str = "Time-Domain Response",
        compare_overlay: dict[str, Any] | None = None,
        view_mode: str = "all",
    ) -> None:
        pal = self._pal
        self._deferred_render = None
        self.fig.clear()
        self._apply_layout_margins()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self._plate_groups.clear()
        self._derived_points = []

        has_imp = imp_t is not None and imp_y is not None
        mode = view_mode if view_mode in ("all", "step", "impulse") else "all"
        if not has_imp:
            mode = "step"

        t_max = float(max(step_t[-1] if len(step_t) else 0.0,
                          imp_t[-1] if (has_imp and len(imp_t)) else 0.0))
        if t_max >= 1.0:
            scale, unit = 1.0, "s"
        elif t_max >= 1e-3:
            scale, unit = 1e3, "ms"
        elif t_max >= 1e-6:
            scale, unit = 1e6, "µs"
        else:
            scale, unit = 1e9, "ns"

        cmp_col = "#32D7E8" if pal.get("is_dark", True) else "#008B9B"

        # Always compute ringing metrics when impulse data exists so switching to
        # Step-only full-pane view never drops ringing diagnostics in summaries/logs.
        ti_s = ti_scaled = yi = None
        peak_abs = 0.0
        ring: RingingMetrics | None = None
        if has_imp:
            ti_s = np.asarray(imp_t, dtype=float)
            ti_scaled = ti_s * scale
            yi = np.asarray(imp_y, dtype=float)
            peak_abs = float(np.max(np.abs(yi))) if (len(yi) and np.all(np.isfinite(yi))) else 0.0
            try:
                if len(ti_s) >= 2 and np.all(np.isfinite(ti_s)) and np.all(np.isfinite(yi)):
                    ring = analyze_ringing(TimeResponse(t=ti_s, y=yi), settle_band=ringing_settle_band)
            except ValueError:
                ring = None
        self.last_ringing = ring

        def _render_step(ax_s, *, full_pane: bool, n_rows: int) -> None:
            ts_scaled = np.asarray(step_t, dtype=float) * scale
            ys = np.asarray(step_y, dtype=float)
            lw_st = 1.85 if full_pane else 1.7
            ax_s.plot(
                ts_scaled, ys,
                color=pal["s21_trace"], lw=lw_st,
                label=self._t("Active Step", "ПХ (активн.)"),
                zorder=4,
            )
            self._plot_glow_under(ax_s, ts_scaled, ys, color=pal["s21_trace"], lw=lw_st, zorder=4)
            has_cmp_step = (
                compare_overlay is not None
                and compare_overlay.get("step_t") is not None
                and compare_overlay.get("step_y") is not None
            )
            cmp_step_t = cmp_step_y = None
            if has_cmp_step:
                c_lbl = str(compare_overlay.get("label", "Compare Ref"))
                c_short = c_lbl if len(c_lbl) <= 24 else (c_lbl[:23] + "…")
                cmp_step_t = np.asarray(compare_overlay["step_t"], dtype=float) * scale
                cmp_step_y = np.asarray(compare_overlay["step_y"], dtype=float)
                ax_s.plot(
                    cmp_step_t, cmp_step_y,
                    color=cmp_col, lw=1.4, ls="--", alpha=0.88,
                    label=f"{self._t('Ref', 'Эталон')}: {c_short}",
                )
                self._style_legend(ax_s, loc="lower right")
            ax_s.set_ylabel(self._t("Step Response", "Переходная х-ка"))
            if full_pane and has_imp:
                step_prefix = self._t("Step Response", "Переходная х-ка")
                base_tail = title.split(" · ", 1)[1] if " · " in title else ""
                step_title = f"{step_prefix} · {base_tail}" if base_tail else f"{title} — {step_prefix}"
                ax_s.set_title(self._fit_title(step_title, 48), fontsize=8.8, fontweight="bold", pad=7)
            else:
                ax_s.set_title(self._fit_title(title, 48), fontsize=8.8, fontweight="bold", pad=7)
            if full_pane:
                ax_s.set_xlabel(f"{self._t('Time', 'Время')} ({unit})")
            self._style_ax(ax_s)

            ax_s.autoscale_view()
            ys_fin_list = [ys[np.isfinite(ys)]]
            if cmp_step_y is not None and np.any(np.isfinite(cmp_step_y)):
                ys_fin_list.append(cmp_step_y[np.isfinite(cmp_step_y)])
            ys_all_fin = (
                np.concatenate([a for a in ys_fin_list if a.size])
                if any(a.size for a in ys_fin_list)
                else np.empty(0)
            )
            if show_markers and ys_all_fin.size:
                ys_min, ys_max = float(np.min(ys_all_fin)), float(np.max(ys_all_fin))
                ys_span = max(ys_max - ys_min, 1e-6)
                ax_s.set_ylim(ys_min - 0.08 * ys_span, ys_max + 0.22 * ys_span)

            if show_markers:
                sm = _compute_step_metrics(ts_scaled, ys)
                if sm["y_ss"] is not None:
                    ax_s.axhline(sm["y_ss"], color=pal["marker_color"], ls=":", lw=0.9, alpha=0.7)
                rt_txt = None
                if sm["rise_time"] is not None and sm["rise_time"] > 0:
                    s_ylo, s_yhi = ax_s.get_ylim()
                    tail_y = float(np.nanmedian(ys[max(0, int(0.65 * len(ys))):])) if len(ys) else 0.5
                    tail_v = (tail_y - s_ylo) / max(1e-12, s_yhi - s_ylo)
                    if has_cmp_step or tail_v < 0.35:
                        rt_y, rt_va = 0.94, "top"
                    else:
                        rt_y, rt_va = 0.08, "bottom"
                    inst_rt = self._is_instrument()
                    rt_txt = ax_s.text(
                        0.985, rt_y,
                        self._t(
                            f"Rise Time (10–90%): {sm['rise_time']:.3g} {unit}",
                            f"Время нараст. (10–90%): {sm['rise_time']:.3g} {unit}",
                        ),
                        transform=ax_s.transAxes, ha="right", va=rt_va,
                        fontsize=7.6, fontweight="bold",
                        family="monospace" if inst_rt else "sans-serif",
                        color=pal["text"],
                        bbox=dict(boxstyle="square,pad=0.28" if inst_rt else "round,pad=0.28",
                                  facecolor="#0B0601" if inst_rt else pal["card_bg"],
                                  edgecolor=pal["accent"], lw=1.05 if inst_rt else 0.85,
                                  alpha=0.95 if inst_rt else 0.88),
                    )
                    rt_txt.set_in_layout(False)
                    self.derived_points.append({
                        "chart": "time_step", "kind": "rise_time", "rise_time": sm["rise_time"], "unit": unit,
                    })
                if sm["t_peak"] is not None and sm["y_peak"] is not None and sm["overshoot_pct"] is not None:
                    w_pt, h_pt = self._axes_size_pt(ax_s, n_rows=n_rows)
                    placer_st = FreeSpacePlacer(
                        ax_s.get_xlim(), ax_s.get_ylim(), log_x=False, ax_w_pt=w_pt, ax_h_pt=h_pt,
                    )
                    placer_st.add_curve(ts_scaled, ys, weight=1.0)
                    if cmp_step_t is not None and cmp_step_y is not None:
                        placer_st.add_curve(cmp_step_t, cmp_step_y, weight=0.85)
                    if sm["y_ss"] is not None:
                        placer_st.add_hline(sm["y_ss"])
                    if has_cmp_step:
                        placer_st.reserve_legend("lower right", ax_s.get_legend_handles_labels()[1])
                    if rt_txt is not None:
                        placer_st.reserve_axes_text(rt_txt)
                    pk_txt = self._t(
                        f"Peak: {sm['y_peak']:.3g} (+{sm['overshoot_pct']:.1f}% OS)",
                        f"Пик: {sm['y_peak']:.3g} (+{sm['overshoot_pct']:.1f}% выбр.)",
                    )
                    kw_st: dict[str, Any] = {"prefer_dx": 0.6, "prefer_dy": 0.75}
                    xy_pk, tc_pk = placer_st.allocate(sm["t_peak"], sm["y_peak"], pk_txt, **kw_st)
                    ann_pk = self._annotate_point(
                        ax_s, sm["t_peak"], sm["y_peak"], pk_txt,
                        color=pal["freq_color"], marker="o", ms=5.5,
                        xytext=xy_pk, textcoords=tc_pk, ha="center", va="center",
                    )
                    self._plate_groups.append({
                        "ax": ax_s,
                        "placer": placer_st,
                        "equal_aspect": False,
                        "n_rows": n_rows,
                        "legend_loc": "lower right" if has_cmp_step else None,
                        "static_texts": [rt_txt] if rt_txt is not None else [],
                        "items": [(ann_pk, sm["t_peak"], sm["y_peak"], pk_txt, kw_st)],
                    })
                    self.derived_points.append({
                        "chart": "time_step", "kind": "overshoot",
                        "t": sm["t_peak"], "overshoot_pct": sm["overshoot_pct"],
                    })

            self._attach_tracker(ax_s, {
                "kind": "time_step", "x": ts_scaled, "y": ys, "t_unit": unit,
            })

        def _render_impulse(ax_i, *, full_pane: bool, n_rows: int) -> None:
            assert ti_scaled is not None and yi is not None
            lw_imp = 1.8 if full_pane else 1.55
            ax_i.plot(
                ti_scaled, yi,
                color=pal["phase_trace"], lw=lw_imp,
                label=self._t("Impulse h(t)", "ИХ h(t)"),
                zorder=4,
            )
            self._plot_glow_under(ax_i, ti_scaled, yi, color=pal["phase_trace"], lw=lw_imp, zorder=4)
            has_cmp_imp = (
                compare_overlay is not None
                and compare_overlay.get("imp_t") is not None
                and compare_overlay.get("imp_y") is not None
            )
            cmp_imp_t = cmp_imp_y = None
            if has_cmp_imp:
                c_lbl = str(compare_overlay.get("label", "Compare Ref"))
                c_short = c_lbl if len(c_lbl) <= 24 else (c_lbl[:23] + "…")
                cmp_imp_t = np.asarray(compare_overlay["imp_t"], dtype=float) * scale
                cmp_imp_y = np.asarray(compare_overlay["imp_y"], dtype=float)
                ax_i.plot(
                    cmp_imp_t, cmp_imp_y,
                    color=cmp_col, lw=1.35, ls="--", alpha=0.85,
                    label=f"{self._t('Ref', 'Эталон')}: {c_short}" if full_pane else self._t("Ref Impulse", "Эталон ИХ"),
                )
                if full_pane:
                    self._style_legend(ax_i, loc="lower left")
            ax_i.axhline(0.0, color=pal["spine"], lw=0.75, ls=":", alpha=0.65)
            ax_i.set_ylabel(self._t("Impulse / Ringing", "Импульс / Звон"))
            ax_i.set_xlabel(f"{self._t('Time', 'Время')} ({unit})")
            if full_pane:
                imp_prefix = self._t("Impulse / Ringing", "Импульс / Звон")
                base_tail = title.split(" · ", 1)[1] if " · " in title else ""
                imp_title = f"{imp_prefix} · {base_tail}" if base_tail else f"{title} — {imp_prefix}"
                ax_i.set_title(self._fit_title(imp_title, 48), fontsize=8.8, fontweight="bold", pad=7)
            self._style_ax(ax_i)

            ax_i.autoscale_view()
            yi_fin_list = [yi[np.isfinite(yi)]]
            if cmp_imp_y is not None and np.any(np.isfinite(cmp_imp_y)):
                yi_fin_list.append(cmp_imp_y[np.isfinite(cmp_imp_y)])
            yi_all_fin = (
                np.concatenate([a for a in yi_fin_list if a.size])
                if any(a.size for a in yi_fin_list)
                else np.empty(0)
            )
            if show_markers and yi_all_fin.size:
                yi_min, yi_max = float(np.min(yi_all_fin)), float(np.max(yi_all_fin))
                yi_span = max(yi_max - yi_min, 1e-12)
                ax_i.set_ylim(yi_min - 0.22 * yi_span, yi_max + 0.16 * yi_span)

            if ring is not None and peak_abs > 0.0:
                band_y = ring.settle_band * peak_abs
                ax_i.axhspan(-band_y, band_y, color=pal["phase_trace"], alpha=0.07, zorder=1)

            if show_markers and len(yi):
                w_pt, h_pt = self._axes_size_pt(ax_i, n_rows=n_rows)
                placer_imp = FreeSpacePlacer(
                    ax_i.get_xlim(), ax_i.get_ylim(), log_x=False, ax_w_pt=w_pt, ax_h_pt=h_pt,
                )
                placer_imp.add_curve(ti_scaled, yi, weight=1.0)
                if cmp_imp_t is not None and cmp_imp_y is not None:
                    placer_imp.add_curve(cmp_imp_t, cmp_imp_y, weight=0.85)
                placer_imp.add_hline(0.0)
                if full_pane and has_cmp_imp:
                    placer_imp.reserve_legend("lower left", ax_i.get_legend_handles_labels()[1])
                ring_txt = None
                imp_items: list[tuple[Any, float, float, str, dict[str, Any]]] = []

                # Draw settling line & summary card first so point plates reserve around them
                if ring is not None:
                    t_settle_sc = ring.settling_time_s * scale
                    if 0.0 < t_settle_sc < float(ti_scaled[-1]):
                        ax_i.axvline(t_settle_sc, color=pal["marker_color"], ls="--", lw=0.95, alpha=0.8)
                        placer_imp.add_vline(t_settle_sc)
                    self.derived_points.append({
                        "chart": "time_imp", "kind": "ringing_settle",
                        "t_s": ring.settling_time_s, "severity": ring.severity,
                    })

                    sev_disp = _RING_SEV_RU.get(ring.severity, ring.severity) if self._is_ru() else ring.severity
                    ring_lines = [f"{self._t('Filter Ringing', 'Звон фильтра')} · {sev_disp}"]
                    if ring.pre_ringing_pct >= 0.5 and ring.ringing_ratio_pct >= 0.5:
                        ring_lines.append(
                            self._t(
                                f"Pre {ring.pre_ringing_pct:.1f}% / Post {ring.ringing_ratio_pct:.1f}%",
                                f"Пред {ring.pre_ringing_pct:.1f}% / После {ring.ringing_ratio_pct:.1f}%",
                            )
                        )
                    elif ring.ringing_ratio_pct >= 0.25:
                        ring_lines.append(
                            self._t(
                                f"1st lobe {ring.ringing_ratio_pct:.1f}% · {ring.ringing_energy_pct:.1f}% energy",
                                f"1-й лепесток {ring.ringing_ratio_pct:.1f}% · {ring.ringing_energy_pct:.1f}% энергии",
                            )
                        )
                    else:
                        ring_lines.append(self._t("0% 1st lobe (aperiodic)", "0% 1-й лепесток (апериодич.)"))
                    band_pct = int(round(ring.settle_band * 100))
                    if ring.ringing_freq_hz is not None and ring.ringing_ratio_pct >= 0.5:
                        ring_lines.append(
                            self._t(
                                f"f_ring {_fmt_freq_compact(ring.ringing_freq_hz)} · {band_pct}% settle {t_settle_sc:.3g} {unit}",
                                f"f_звона {_fmt_freq_compact(ring.ringing_freq_hz)} · устан. {band_pct}%: {t_settle_sc:.3g} {unit}",
                            )
                        )
                    else:
                        ring_lines.append(
                            self._t(
                                f"{band_pct}% settle {t_settle_sc:.3g} {unit}",
                                f"устан. {band_pct}%: {t_settle_sc:.3g} {unit}",
                            )
                        )

                    i_ylo, i_yhi = ax_i.get_ylim()
                    v_zero = (0.0 - i_ylo) / max(1e-12, i_yhi - i_ylo)
                    r_y, r_va = (0.94, "top") if v_zero <= 0.55 else (0.06, "bottom")
                    inst_rg = self._is_instrument()
                    ring_txt = ax_i.text(
                        0.985, r_y, "\n".join(ring_lines),
                        transform=ax_i.transAxes, ha="right", va=r_va,
                        fontsize=7.1, fontweight="bold",
                        family="monospace" if inst_rg else "sans-serif",
                        color=pal["text"],
                        bbox=dict(boxstyle="square,pad=0.28" if inst_rg else "round,pad=0.28",
                                  facecolor="#0B0601" if inst_rg else pal["card_bg"],
                                  edgecolor=pal["phase_trace"], lw=1.05 if inst_rg else 0.85,
                                  alpha=0.95 if inst_rg else 0.90),
                    )
                    ring_txt.set_in_layout(False)
                    placer_imp.reserve_axes_text(ring_txt)

                # Register all impulse markers upfront so plates never cover another marker
                ok = np.isfinite(yi)
                j_ipk = int(np.argmax(np.where(ok, np.abs(yi), -1.0))) if np.any(ok) else None
                if j_ipk is not None:
                    placer_imp.add_marker(float(ti_scaled[j_ipk]), float(yi[j_ipk]))
                has_ring_lobe = (
                    ring is not None
                    and ring.first_undershoot is not None
                    and ring.first_undershoot_time_s is not None
                    and ring.ringing_ratio_pct >= 0.5
                )
                if has_ring_lobe:
                    placer_imp.add_marker(ring.first_undershoot_time_s * scale, ring.first_undershoot)
                has_pre_ring = (
                    ring is not None
                    and ring.pre_ringing_value is not None
                    and ring.pre_ringing_time_s is not None
                    and ring.pre_ringing_pct >= 0.5
                )
                if has_pre_ring:
                    placer_imp.add_marker(ring.pre_ringing_time_s * scale, ring.pre_ringing_value)

                if j_ipk is not None:
                    ipk_t, ipk_y = float(ti_scaled[j_ipk]), float(yi[j_ipk])
                    ipk_txt = f"{self._t('Peak', 'Пик')}: {ipk_y:.3g} @ {ipk_t:.3g} {unit}"
                    kw_ip: dict[str, Any] = {
                        "prefer_dx": 0.65,
                        "prefer_dy": (0.25 if ipk_y >= 0.0 else -0.25),
                    }
                    xy_ip, tc_ip = placer_imp.allocate(ipk_t, ipk_y, ipk_txt, **kw_ip)
                    ann_ip = self._annotate_point(
                        ax_i, ipk_t, ipk_y, ipk_txt,
                        color=pal["phase_trace"], marker="o", ms=5.5,
                        xytext=xy_ip, textcoords=tc_ip, ha="center", va="center",
                    )
                    imp_items.append((ann_ip, ipk_t, ipk_y, ipk_txt, kw_ip))
                    self.derived_points.append({
                        "chart": "time_imp", "kind": "impulse_peak",
                        "t": ipk_t, "y": ipk_y,
                    })

                if has_pre_ring and ring is not None:
                    tp_r = ring.pre_ringing_time_s * scale
                    yp_r = float(ring.pre_ringing_value)
                    pr_txt = f"{self._t('Pre-Ring', 'Предзвон')}: {ring.pre_ringing_pct:.1f}%"
                    kw_pr: dict[str, Any] = {
                        "prefer_dx": -0.45 if tp_r > 0.18 * float(ti_scaled[-1]) else 0.55,
                        "prefer_dy": (-0.65 if yp_r < 0.0 else 0.65),
                    }
                    xy_pr, tc_pr = placer_imp.allocate(tp_r, yp_r, pr_txt, **kw_pr)
                    ann_pr = self._annotate_point(
                        ax_i, tp_r, yp_r, pr_txt,
                        color=pal["gd_trace"], marker="^", ms=5.0,
                        xytext=xy_pr, textcoords=tc_pr, ha="center", va="center",
                    )
                    imp_items.append((ann_pr, tp_r, yp_r, pr_txt, kw_pr))
                    self.derived_points.append({
                        "chart": "time_imp", "kind": "pre_ringing",
                        "t": tp_r, "ratio_pct": ring.pre_ringing_pct,
                    })

                if has_ring_lobe and ring is not None:
                    tu = ring.first_undershoot_time_s * scale
                    yu = float(ring.first_undershoot)
                    lobe_sign = "+" if yu > 0 else "-"
                    rl_txt = f"{self._t('1st Ring', '1-й звон')}: {lobe_sign}{ring.ringing_ratio_pct:.1f}%"
                    kw_rl: dict[str, Any] = {
                        "prefer_dx": 0.75,
                        "prefer_dy": (-0.55 if yu < 0.0 else 0.55),
                    }
                    xy_rl, tc_rl = placer_imp.allocate(tu, yu, rl_txt, **kw_rl)
                    ann_rl = self._annotate_point(
                        ax_i, tu, yu, rl_txt,
                        color=pal["freq_color"], marker="v", ms=5.5,
                        xytext=xy_rl, textcoords=tc_rl, ha="center", va="center",
                    )
                    imp_items.append((ann_rl, tu, yu, rl_txt, kw_rl))
                    self.derived_points.append({
                        "chart": "time_imp", "kind": "ringing_lobe",
                        "t": tu, "ratio_pct": ring.ringing_ratio_pct,
                    })

                if imp_items:
                    self._plate_groups.append({
                        "ax": ax_i,
                        "placer": placer_imp,
                        "equal_aspect": False,
                        "n_rows": n_rows,
                        "legend_loc": "lower left" if (full_pane and has_cmp_imp) else None,
                        "static_texts": [ring_txt] if ring_txt is not None else [],
                        "items": imp_items,
                    })

            self._attach_tracker(ax_i, {
                "kind": "time_imp", "x": ti_scaled, "y": yi, "t_unit": unit,
                "peak_abs": peak_abs,
            })

        if mode == "step":
            ax_s = self.fig.add_subplot(111)
            self.axes = {"step": ax_s}
            _render_step(ax_s, full_pane=True, n_rows=1)
            time_axes = [ax_s]
        elif mode == "impulse":
            ax_i = self.fig.add_subplot(111)
            self.axes = {"impulse": ax_i}
            _render_impulse(ax_i, full_pane=True, n_rows=1)
            time_axes = [ax_i]
        else:
            gs = self.fig.add_gridspec(2, 1, hspace=0.30)
            ax_s = self.fig.add_subplot(gs[0])
            ax_i = self.fig.add_subplot(gs[1], sharex=ax_s)
            self.axes = {"step": ax_s, "impulse": ax_i}
            _render_step(ax_s, full_pane=False, n_rows=2)
            _render_impulse(ax_i, full_pane=False, n_rows=2)
            time_axes = [ax_s, ax_i]

        self._finalize_plot(chart_kind="time", shared_x_axes=time_axes)
