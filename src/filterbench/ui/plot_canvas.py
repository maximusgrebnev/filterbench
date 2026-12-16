"""Object-oriented Matplotlib Qt6 plot canvas with derived special points & on-chart cursor tracker."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
# Import PySide6 BEFORE matplotlib's QtAgg backend so matplotlib binds to PySide6.
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QSizePolicy
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure

from ..core.timedomain import RingingMetrics, TimeResponse, analyze_ringing
from ..smith import constant_r_circle, constant_x_circle
from .i18n import get_language as get_global_language, normalize_language
from .theme import DARK_PALETTE


_RING_SEV_RU: dict[str, str] = {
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
    """High-contrast Matplotlib canvas with derived synthesis markers & on-chart tracking."""

    cursor_moved = Signal(str)

    def __init__(self, palette: dict | None = None,
                 figsize=(8.0, 5.2), dpi: int = 100,
                 language: str | None = None):
        self._pal = palette or DARK_PALETTE
        self._lang = normalize_language(language) if language is not None else None
        self.fig = Figure(
            figsize=figsize, dpi=dpi, facecolor=self._pal["plot_bg"],
            layout="constrained",
        )
        super().__init__(self.fig)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.axes: dict[str, Any] = {}
        self.derived_points: list[dict[str, Any]] = []
        self.last_ringing: RingingMetrics | None = None
        self._trackers: dict[Any, dict[str, Any]] = {}
        self.mpl_connect("motion_notify_event", self._on_mouse_move)
        self.mpl_connect("axes_leave_event", self._on_leave)
        self.mpl_connect("figure_leave_event", self._on_leave)

    def set_language(self, language: str) -> None:
        self._lang = normalize_language(language)

    def _is_ru(self) -> bool:
        lang = self._lang if self._lang is not None else get_global_language()
        return lang == "ru"

    def _t(self, en: str, ru: str) -> str:
        return ru if self._is_ru() else en

    def _fit_title(self, text: str, max_chars: int = 48) -> str:
        s = str(text or "")
        return s if len(s) <= max_chars else (s[: max_chars - 1] + "…")

    def set_palette(self, palette: dict) -> None:
        self._pal = palette
        self.fig.set_facecolor(palette["plot_bg"])

    def _style_ax(self, ax, *, polar: bool = False) -> None:
        pal = self._pal
        ax.set_facecolor(pal["axes_bg"])
        ax.tick_params(colors=pal["muted"], labelsize=9)
        ax.xaxis.label.set_color(pal["muted"])
        ax.yaxis.label.set_color(pal["muted"])
        ax.title.set_color(pal["text"])
        if polar:
            ax.spines["polar"].set_color(pal["spine"])
        else:
            for sp in ax.spines.values():
                sp.set_color(pal["spine"])
        ax.grid(True, which="both", color=pal["grid"], alpha=0.85, linewidth=0.7)

    def _style_legend(self, ax, *, loc: str = "lower left") -> None:
        pal = self._pal
        if ax.get_legend_handles_labels()[0]:
            leg = ax.legend(
                loc=loc, fontsize=8.2, framealpha=0.80,
                facecolor=pal["card_bg"], edgecolor=pal["border"],
            )
            for txt in leg.get_texts():
                txt.set_color(pal["text"])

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
        ha: str = "left",
        va: str = "bottom",
        zorder: int = 8,
    ) -> None:
        """Plot a derived special-point marker with a crisp themed callout badge."""
        pal = self._pal
        ax.plot(
            [x], [y], marker=marker, ms=ms, mfc=color,
            mec=pal["plot_bg"], mew=1.2, linestyle="none", zorder=zorder,
        )
        ann = ax.annotate(
            text,
            xy=(x, y),
            xytext=xytext,
            textcoords="offset points",
            fontsize=7.6,
            fontweight="bold",
            color=pal["text"],
            ha=ha,
            va=va,
            zorder=zorder + 1,
            bbox=dict(
                boxstyle="round,pad=0.28",
                facecolor=pal["card_bg"],
                edgecolor=color,
                linewidth=0.9,
                alpha=0.88,
            ),
            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, alpha=0.8),
        )
        ann.set_in_layout(False)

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

        vline = hline = None
        if not polar:
            vline = ax.axvline(x_init, color=accent, lw=0.9, ls=":", alpha=0.75, visible=False, zorder=15)
            hline = ax.axhline(y_init, color=accent, lw=0.9, ls=":", alpha=0.65, visible=False, zorder=15)

        dot, = ax.plot(
            [x_init], [y_init], marker="o", ms=7.0, mfc=accent, mec=pal["text"], mew=1.4,
            linestyle="none", visible=False, zorder=18,
        )
        dot2 = None
        if info.get("y2") is not None:
            dot2, = ax.plot(
                [x_init], [y_init], marker="o", ms=6.0, mfc=pal["s11_trace"], mec=pal["text"], mew=1.2,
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
                boxstyle="round,pad=0.40",
                facecolor=pal["card_bg"],
                edgecolor=accent,
                linewidth=1.15,
                alpha=0.95,
            ),
        )
        callout.set_in_layout(False)
        ax.set_autoscalex_on(prev_auto_x)
        ax.set_autoscaley_on(prev_auto_y)
        info.update({
            "polar": polar,
            "vline": vline,
            "hline": hline,
            "dot": dot,
            "dot2": dot2,
            "callout": callout,
        })
        self._trackers[ax] = info

    def hide_trackers(self) -> None:
        """Hide all on-chart interactive cursor crosshairs, snap dots, and callouts."""
        changed = False
        for tr in self._trackers.values():
            for key in ("vline", "hline", "dot", "dot2", "callout"):
                art = tr.get(key)
                if art is not None and art.get_visible():
                    art.set_visible(False)
                    changed = True
        if changed:
            self.draw_idle()

    def _on_leave(self, _event) -> None:
        self.hide_trackers()

    def update_tracker_at(self, ax, xdata: float, ydata: float) -> str | None:
        """Snap the in-chart trackable marker & floating callout inside ``ax`` to ``(xdata, ydata)``.

        Returns the formatted callout text (or ``None`` if no trackable trace exists).
        """
        tr = self._trackers.get(ax)
        if tr is None:
            return None
        if not (math.isfinite(xdata) and math.isfinite(ydata)):
            return None

        # Hide trackers on sibling subplots so only the active hovered chart tracks
        for other_ax, other_tr in self._trackers.items():
            if other_ax is not ax:
                for k in ("vline", "hline", "dot", "dot2", "callout"):
                    art = other_tr.get(k)
                    if art is not None:
                        art.set_visible(False)

        kind = tr["kind"]
        x_arr = tr.get("x")
        y_arr = tr.get("y")
        if x_arr is None or len(x_arr) == 0:
            return None

        sx = sy = 0.0
        sy2 = None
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
            # Nearest point on polar locus in Cartesian projection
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
                w0 = math.hypot(sx, sy)
                f0 = w0 / (2.0 * math.pi)
                lines.append(f"s = {sx:.3g} {'+' if sy >= 0 else '-'} j{abs(sy):.3g}")
                if sx < -1e-12 and w0 > 0:
                    q_val = w0 / (-2.0 * sx)
                    lines.append(f"f0 = {_fmt_freq_compact(f0)}   Q = {q_val:.3g}")
                else:
                    lines.append(f"f0 = {_fmt_freq_compact(f0)}")

        else:
            return None

        text = "\n".join(lines)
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

    def _on_mouse_move(self, event) -> None:
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            self.hide_trackers()
            return
        self.update_tracker_at(event.inaxes, float(event.xdata), float(event.ydata))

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
    ) -> None:
        """Plot Bode / S-parameter charts with derived special points and in-chart tracking."""
        pal = self._pal
        mode = view_mode if view_mode in ("all", "mag", "phase", "gd") else "all"
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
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
                ax.plot(x, mag_db, color=pal["s21_trace"], lw=2.0 if full_pane else 1.85,
                        label=lbl, zorder=4)
            if show_s11 and s11_db is not None:
                ax.plot(x, s11_db, color=pal["s11_trace"], lw=1.65 if full_pane else 1.5,
                        label="S11 (dB)", zorder=3)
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
                self._fit_title(mag_t, 47),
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

            # Derived synthesis & analysis special points on Magnitude
            if show_markers and show_s21 and len(f_hz) >= 4:
                placed_x: list[float] = []

                def _far_enough(xv: float) -> bool:
                    for px in placed_x:
                        if use_log and xv > 0 and px > 0:
                            if abs(math.log10(xv) - math.log10(px)) < 0.08:
                                return False
                        elif abs(xv - px) < 0.06 * max(1e-12, float(x[-1] - x[0])):
                            return False
                    return True

                # 1. Cutoff corner point(s) (fc, f2)
                for idx_c, fc in enumerate((cutoff_hz, cutoff2_hz)):
                    if fc and fc > 0:
                        yv = _interp_y(f_hz, mag_db, fc)
                        if yv is not None and y_lo <= yv <= y_top:
                            xc = fc / f_div
                            lbl_c = ("f1" if (cutoff2_hz and idx_c == 0) else ("f2" if idx_c == 1 else "fc"))
                            dx = -8 if idx_c == 0 else 8
                            ha = "right" if idx_c == 0 else "left"
                            self._annotate_point(
                                ax, xc, yv,
                                f"{lbl_c}: {xc:.3g} {f_unit} ({yv:.1f} dB)",
                                color=pal["s21_trace"], marker="o", ms=6.0,
                                xytext=(dx, -16 if idx_c == 0 else -18),
                                ha=ha, va="top",
                            )
                            placed_x.append(xc)
                            self.derived_points.append({
                                "chart": "bode_mag", "kind": lbl_c, "f_hz": fc, "mag_db": yv,
                            })

                # 2. Synthesized Transmission-Zero / Tank Notches (up to 3 distinct)
                if notch_freqs_hz:
                    uniq_notches = sorted({fz for fz in notch_freqs_hz if f_hz[0] <= fz <= f_hz[-1]})
                    shown_n = 0
                    for fz in uniq_notches:
                        if shown_n >= 3:
                            break
                        xz = fz / f_div
                        if not _far_enough(xz):
                            continue
                        # Find exact local trough near fz
                        win = np.abs(f_hz - fz) <= 0.06 * fz
                        if np.any(win):
                            sub_idx = np.where(win)[0]
                            j = int(sub_idx[np.argmin(mag_db[sub_idx])])
                            xz_m = float(x[j])
                            yz_m = float(mag_db[j])
                        else:
                            yz_m = _interp_y(f_hz, mag_db, fz) or y_lo
                            xz_m = xz
                        y_plot = max(y_lo + 2.0, min(y_top - 2.0, yz_m))
                        dy_off = 12 + (shown_n % 2) * 14
                        self._annotate_point(
                            ax, xz_m, y_plot,
                            f"fz{shown_n + 1}: {xz_m:.3g} {f_unit}",
                            color=pal["freq_color"], marker="v", ms=6.0,
                            xytext=(6, dy_off), ha="left", va="bottom",
                        )
                        placed_x.append(xz_m)
                        shown_n += 1
                        self.derived_points.append({
                            "chart": "bode_mag", "kind": f"fz{shown_n}", "f_hz": float(xz_m * f_div), "mag_db": yz_m,
                        })

                # 3. Best Return-Loss Match (deepest S11 null)
                if show_s11 and s11_db is not None and len(s11_db) == len(f_hz):
                    valid_s11 = np.isfinite(s11_db)
                    if np.any(valid_s11):
                        j_s11 = int(np.argmin(np.where(valid_s11, s11_db, 0.0)))
                        s11_min = float(s11_db[j_s11])
                        x_s11 = float(x[j_s11])
                        if s11_min <= -12.0 and _far_enough(x_s11) and y_lo <= s11_min <= y_top:
                            y_plot = max(y_lo + 3.0, s11_min)
                            if use_log and x[0] > 0.0 and x[-1] > x[0] and x_s11 > 0.0:
                                u_s11 = (math.log10(x_s11) - math.log10(float(x[0]))) / (
                                    math.log10(float(x[-1])) - math.log10(float(x[0]))
                                )
                            else:
                                u_s11 = (x_s11 - float(x[0])) / max(1e-12, float(x[-1] - x[0]))
                            if u_s11 < 0.14:
                                s11_dx, s11_dy, s11_ha = 28, (16 if y_plot <= y_lo + 6.0 else 12), "left"
                            elif u_s11 > 0.82:
                                s11_dx, s11_dy, s11_ha = -24, (16 if y_plot <= y_lo + 6.0 else 12), "right"
                            elif u_s11 > 0.65:
                                s11_dx, s11_dy, s11_ha = -10, 10, "right"
                            else:
                                s11_dx, s11_dy, s11_ha = 8, 10, "left"
                            self._annotate_point(
                                ax, x_s11, y_plot,
                                f"{self._t('S11 min', 'S11 мин')}: {s11_min:.1f} dB",
                                color=pal["s11_trace"], marker="D", ms=5.5,
                                xytext=(s11_dx, s11_dy), ha=s11_ha, va="bottom",
                            )
                            self.derived_points.append({
                                "chart": "bode_mag", "kind": "s11_min", "f_hz": float(f_hz[j_s11]), "s11_db": s11_min,
                            })

            # Move legend to lower right when left-edge S11 dives below -60 dB (avoids S11 & S11 min overlap)
            mag_leg_loc = "lower left"
            if show_s11 and s11_db is not None and len(s11_db) >= 4:
                n_edge = max(1, len(s11_db) // 8)
                s11_left = s11_db[:n_edge]
                s11_left_fin = s11_left[np.isfinite(s11_left)]
                if s11_left_fin.size and float(np.min(s11_left_fin)) < -60.0:
                    mag_leg_loc = "lower right"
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
            ax.plot(x, phase_deg, color=pal["phase_trace"],
                    lw=1.8 if full_pane else 1.35, label=self._t("Phase (deg)", "Фаза (град.)"), zorder=4)
            if compare_overlay is not None and compare_overlay.get("f_hz") is not None:
                cx = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                c_ph = compare_overlay.get("phase_deg")
                if c_ph is not None and len(cx) == len(c_ph):
                    ax.plot(cx, c_ph, color=cmp_col, lw=1.3, ls="--",
                            alpha=0.88, label=f"{self._t('Ref', 'Эталон')}: {cmp_short}", zorder=5)
            ax.set_ylabel(self._t("Phase (deg)", "Фаза (град.)"))
            if full_pane:
                ax.set_title(self._fit_title(f"{title} — {self._t('Phase', 'ФЧХ')}", 50), fontsize=8.8, fontweight="bold", pad=7)
                self._style_legend(ax, loc="lower left")
            self._style_ax(ax)

            if show_markers and cutoff_hz and cutoff_hz > 0:
                ph_c = _interp_y(f_hz, phase_deg, cutoff_hz)
                if ph_c is not None:
                    xc = cutoff_hz / f_div
                    self._annotate_point(
                        ax, xc, ph_c,
                        f"φ(fc) = {ph_c:.0f}°",
                        color=pal["phase_trace"], marker="o", ms=5.5,
                        xytext=(10, 6), ha="left", va="bottom",
                    )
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
            gd = np.asarray(group_delay_s, dtype=float)
            finite = gd[np.isfinite(gd)]
            lo = hi = None
            if finite.size >= 4:
                lo, hi = np.percentile(finite, [1, 99])
                gd = np.clip(gd, lo, hi)
            gd_mul, gd_unit = delay_scale_unit(gd)
            gd_scaled = gd * gd_mul
            bgd_scaled = None
            if show_base and base_gd_s is not None:
                bgd = np.asarray(base_gd_s, dtype=float)
                if lo is not None and hi is not None:
                    bgd = np.clip(bgd, lo, hi)
                bgd_scaled = bgd * gd_mul
                ax.plot(bx, bgd_scaled, color=pal["base_trace"], lw=1.2,
                        alpha=0.55, ls="--", label=self._t("Base Delay (ideal)", "Идеал ГВЗ"), zorder=2)
            ax.plot(x, gd_scaled, color=pal["gd_trace"],
                    lw=1.8 if full_pane else 1.35, label=f"{self._t('Group Delay', 'ГВЗ')} ({gd_unit})", zorder=4)
            if compare_overlay is not None and compare_overlay.get("f_hz") is not None:
                cx = np.asarray(compare_overlay["f_hz"], dtype=float) / f_div
                c_gd = compare_overlay.get("group_delay_s")
                if c_gd is not None and len(cx) == len(c_gd):
                    c_gd_arr = np.asarray(c_gd, dtype=float)
                    if lo is not None and hi is not None:
                        c_gd_arr = np.clip(c_gd_arr, lo, hi)
                    ax.plot(cx, c_gd_arr * gd_mul, color=cmp_col, lw=1.3, ls="--",
                            alpha=0.88, label=f"{self._t('Ref', 'Эталон')}: {cmp_short}", zorder=5)
            ax.set_ylabel(f"{self._t('Delay', 'ГВЗ')} ({gd_unit})")
            if full_pane:
                ax.set_title(self._fit_title(f"{title} — {self._t('Delay', 'ГВЗ')}", 50), fontsize=8.8, fontweight="bold", pad=7)
                self._style_legend(ax, loc="upper right")
            self._style_ax(ax)

            if show_markers and len(gd_scaled) > 2:
                ok = np.isfinite(gd_scaled)
                if np.any(ok):
                    j_pk = int(np.argmax(np.where(ok, gd_scaled, -np.inf)))
                    x_pk, y_pk = float(x[j_pk]), float(gd_scaled[j_pk])
                    if y_pk > 0:
                        self._annotate_point(
                            ax, x_pk, y_pk,
                            f"{self._t('Peak τ', 'Пик τ')}: {y_pk:.3g} {gd_unit}",
                            color=pal["gd_trace"], marker="^", ms=5.5,
                            xytext=(10, -10), ha="left", va="top",
                        )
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
            gs = self.fig.add_gridspec(n_rows, 1, height_ratios=ratios, hspace=0.28)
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
        self.draw_idle()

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
    ) -> None:
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self.derived_points = []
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
                    color=pal["muted"], ha="center", va="top")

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

        if show_base and base_s11 is not None:
            g = np.asarray(base_s11, dtype=complex)
            ok = np.isfinite(g)
            ax.plot(g.real[ok], g.imag[ok], color=pal["base_trace"], lw=1.1,
                    alpha=0.55, label=self._t("Base S11 (ideal)", "Идеал S11"), zorder=4)

        if s11 is not None:
            g = np.asarray(s11, dtype=complex)
            ok = np.isfinite(g)
            ax.plot(g.real[ok], g.imag[ok], color=pal["s11_trace"], lw=1.8,
                    label="S11", zorder=5)
            if np.any(ok):
                g_ok = g[ok]
                f_ok = f_hz[ok] if (f_hz is not None and len(f_hz) == len(g)) else None
                ax.plot(g_ok.real[0], g_ok.imag[0], marker="o", ms=5.5,
                        color=pal["s21_trace"], zorder=6, label=self._t("Start", "Старт"))
                ax.plot(g_ok.real[-1], g_ok.imag[-1], marker="s", ms=5.5,
                        color=pal["phase_trace"], zorder=6, label=self._t("Stop", "Стоп"))

                if show_markers:
                    # Best return-loss match (min |Γ|)
                    j_min = int(np.argmin(np.abs(g_ok)))
                    g_min = g_ok[j_min]
                    vswr = (1.0 + abs(g_min)) / max(1.0 - abs(g_min), 1e-9)
                    bm_ha = "right" if float(g_min.real) > 0.30 else ("center" if float(g_min.real) > -0.25 else "left")
                    bm_dx = -10 if bm_ha == "right" else (0 if bm_ha == "center" else 10)
                    self._annotate_point(
                        ax, float(g_min.real), float(g_min.imag),
                        f"{self._t('Best Match', 'Лучш. согл.')} (VSWR {vswr:.2f})",
                        color=pal["s11_trace"], marker="*", ms=8.5,
                        xytext=(bm_dx, 14), ha=bm_ha, va="bottom",
                    )
                    self.derived_points.append({
                        "chart": "smith", "kind": "best_match", "vswr": vswr,
                    })
                    # Cutoff point fc on Smith disk
                    if cutoff_hz and f_ok is not None and len(f_ok):
                        j_fc = int(np.argmin(np.abs(f_ok - cutoff_hz)))
                        g_fc = g_ok[j_fc]
                        self._annotate_point(
                            ax, float(g_fc.real), float(g_fc.imag),
                            f"fc ({_fmt_freq_compact(cutoff_hz)})",
                            color=pal["s21_trace"], marker="D", ms=6.0,
                            xytext=(-10, -16), ha="right", va="top",
                        )
                        self.derived_points.append({
                            "chart": "smith", "kind": "fc", "f_hz": cutoff_hz,
                        })

                self._attach_tracker(ax, {
                    "kind": "smith",
                    "x": g_ok.real,
                    "y": g_ok.imag,
                    "f_hz": f_ok,
                    "r0": r0,
                })
        if overlay_s11 is not None:
            og = np.asarray(overlay_s11, dtype=complex)
            ook = np.isfinite(og)
            if np.any(ook):
                ov_col = "#FF2D55" if not pal.get("is_dark", True) else "#FF6482"
                ax.plot(og.real[ook], og.imag[ook], color=ov_col, lw=1.55, ls=":",
                        label=f"{overlay_label} S11", zorder=6)
        cmp_s11 = compare_overlay.get("s11_complex") if compare_overlay else None
        if cmp_s11 is not None:
            cg = np.asarray(cmp_s11, dtype=complex)
            cok = np.isfinite(cg)
            if np.any(cok):
                cmp_col = "#32D7E8" if pal.get("is_dark", True) else "#008B9B"
                c_lbl = str(compare_overlay.get("label", "Compare Ref"))
                c_short = c_lbl if len(c_lbl) <= 22 else (c_lbl[:21] + "…")
                ax.plot(cg.real[cok], cg.imag[cok], color=cmp_col, lw=1.5, ls="--",
                        alpha=0.9, label=f"{self._t('Ref', 'Эталон')}: {c_short}", zorder=6)

        if s11 is None and overlay_s11 is None and cmp_s11 is None:
            ax.text(
                0.0, -0.35,
                self._t(
                    "Smith chart displays S11 for Passive LC ladders.",
                    "Диаграмма Смита показывает S11 для пассивных LC-цепей.",
                ),
                ha="center", va="center", color=pal["muted"], fontsize=9.5,
            )

        ax.set_xlim(-1.08, 1.08)
        ax.set_ylim(-1.08, 1.08)
        ax.set_aspect("equal")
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
        self.draw_idle()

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
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self.derived_points = []
        if "polar" in self.axes and self.axes["polar"] in self.fig.axes:
            ax = self.axes["polar"]
            ax.cla()
        else:
            self.fig.clear()
            ax = self.fig.add_subplot(111, projection="polar")
            self.axes = {"polar": ax}
        mag = 10.0 ** (np.asarray(mag_db, float) / 20.0)
        theta = np.radians(phase_deg)
        # Keep primary curve as ax.get_lines()[0] (pinned by tests/test_gui.py)
        ax.plot(theta, mag, color=pal["s21_trace"], lw=1.6)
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
                self._annotate_point(
                    ax, float(theta[i]), float(mag[i]),
                    f"fc: {mag[i]:.2f} ∠{phase_deg[i]:.0f}°",
                    color=pal["phase_trace"], marker="o", ms=6.5,
                    xytext=(12, 10), ha="left", va="bottom",
                )
                self.derived_points.append({
                    "chart": "polar", "kind": "fc", "f_hz": cutoff_hz,
                    "mag": float(mag[i]), "phase_deg": float(phase_deg[i]),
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
        self.draw_idle()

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
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self.derived_points = []
        ax = self.fig.add_subplot(111)
        self.axes = {"pz": ax}

        poles = np.asarray(poles, dtype=complex)
        zeros = np.asarray(zeros, dtype=complex)
        if len(poles):
            ax.scatter(poles.real, poles.imag, marker="x", s=85, lw=1.8,
                       color=pal["pole_color"], label=self._t("Poles", "Полюсы"), zorder=4)
        if len(zeros):
            ax.scatter(zeros.real, zeros.imag, marker="o", s=70, lw=1.6,
                       facecolors="none", edgecolors=pal["zero_color"],
                       label=self._t("Zeros", "Нули"), zorder=4)
        ax.axhline(0, color=pal["spine"], lw=0.9)
        ax.axvline(0, color=pal["spine"], lw=0.9)

        rad = 1.0 if domain == "z" else (2.0 * math.pi * cutoff_hz if (cutoff_hz and cutoff_hz > 0) else None)
        if rad is not None:
            t = np.linspace(0, 2 * np.pi, 361)
            ax.plot(rad * np.cos(t), rad * np.sin(t), color=pal["marker_color"],
                    ls=":", lw=1.0, alpha=0.75)

        # Derived dominant pole callout
        if show_markers and len(poles):
            if domain == "z":
                j_dom = int(np.argmax(np.abs(poles)))
                p_dom = poles[j_dom]
                r_max = abs(p_dom)
                self._annotate_point(
                    ax, float(p_dom.real), float(p_dom.imag),
                    f"max |z| = {r_max:.4f}",
                    color=pal["pole_color"], marker="o", ms=7.0,
                    xytext=(-12, 10), ha="right", va="bottom",
                )
                self.derived_points.append({"chart": "pz", "kind": "max_pole_radius", "r_max": r_max})
            else:
                upper = [p for p in poles if p.imag >= -1e-9 and p.real < -1e-12]
                if upper:
                    p_dom = max(upper, key=lambda p: abs(p) / (-2.0 * p.real))
                    q_max = abs(p_dom) / (-2.0 * p_dom.real)
                    self._annotate_point(
                        ax, float(p_dom.real), float(p_dom.imag),
                        f"{self._t('Dominant', 'Домин.')} Q={q_max:.2f}",
                        color=pal["pole_color"], marker="o", ms=6.5,
                        xytext=(10, 8), ha="left", va="bottom",
                    )
                    self.derived_points.append({"chart": "pz", "kind": "dominant_pole", "q_max": q_max})

        ax.set_xlabel("Re(z)" if domain == "z" else self._t("Real (σ, rad/s)", "Веществ. (σ, rad/s)"))
        ax.set_ylabel("Im(z)" if domain == "z" else self._t("Imag (jω, rad/s)", "Мним. (jω, rad/s)"))
        ax.set_title(self._fit_title(title, 50), fontsize=9.5, fontweight="bold", pad=8)
        self._style_ax(ax)
        self._style_legend(ax, loc="upper right")
        ax.set_aspect("equal")

        all_pts = list(poles) + list(zeros)
        p_lbl = self._t("Pole", "Полюс")
        z_lbl = self._t("Zero", "Ноль")
        all_labels = [f"{p_lbl} #{k + 1}" for k in range(len(poles))] + [f"{z_lbl} #{k + 1}" for k in range(len(zeros))]
        if all_pts:
            self._attach_tracker(ax, {
                "kind": "pz",
                "x": np.array([p.real for p in all_pts], dtype=float),
                "y": np.array([p.imag for p in all_pts], dtype=float),
                "labels": all_labels,
                "pz_domain": domain,
            })
        self.draw_idle()

    def plot_fir_taps(self, taps: np.ndarray, window: str, *, show_markers: bool = True) -> None:
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self.derived_points = []
        ax = self.fig.add_subplot(111)
        self.axes = {"taps": ax}
        n = np.arange(len(taps), dtype=float)
        markerline, stemlines, _ = ax.stem(n, taps, basefmt=" ")
        stemlines.set_color(pal["s21_trace"])
        markerline.set_color(pal["zero_color"])
        if show_markers and len(taps):
            ax.margins(y=0.18)
            c_idx = int(np.argmax(np.abs(taps)))
            delay_smp = 0.5 * (len(taps) - 1)
            self._annotate_point(
                ax, float(c_idx), float(taps[c_idx]),
                self._t(
                    f"Peak n={c_idx} · Delay={delay_smp:g} smp",
                    f"Пик n={c_idx} · Задерж.={delay_smp:g} отсч.",
                ),
                color=pal["freq_color"], marker="o", ms=6.0,
                xytext=(0, 10), ha="center", va="bottom",
            )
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
        self.draw_idle()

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
    ) -> None:
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        self._trackers.clear()
        self.derived_points = []
        n_rows = 2 if (imp_t is not None and imp_y is not None) else 1
        gs = self.fig.add_gridspec(n_rows, 1, hspace=0.30)
        ax_s = self.fig.add_subplot(gs[0])
        self.axes = {"step": ax_s}
        t_max = float(max(step_t[-1] if len(step_t) else 0.0,
                          imp_t[-1] if (imp_t is not None and len(imp_t)) else 0.0))
        if t_max >= 1.0:
            scale, unit = 1.0, "s"
        elif t_max >= 1e-3:
            scale, unit = 1e3, "ms"
        elif t_max >= 1e-6:
            scale, unit = 1e6, "µs"
        else:
            scale, unit = 1e9, "ns"

        ts_scaled = np.asarray(step_t, dtype=float) * scale
        ys = np.asarray(step_y, dtype=float)
        ax_s.plot(ts_scaled, ys, color=pal["s21_trace"], lw=1.7, label=self._t("Active Step", "ПХ (активн.)"))
        cmp_col = "#32D7E8" if pal.get("is_dark", True) else "#008B9B"
        if compare_overlay is not None and compare_overlay.get("step_t") is not None and compare_overlay.get("step_y") is not None:
            c_lbl = str(compare_overlay.get("label", "Compare Ref"))
            c_short = c_lbl if len(c_lbl) <= 24 else (c_lbl[:23] + "…")
            ax_s.plot(
                np.asarray(compare_overlay["step_t"], dtype=float) * scale,
                np.asarray(compare_overlay["step_y"], dtype=float),
                color=cmp_col, lw=1.4, ls="--", alpha=0.88, label=f"{self._t('Ref', 'Эталон')}: {c_short}",
            )
            self._style_legend(ax_s, loc="lower right")
        ax_s.set_ylabel(self._t("Step Response", "Переходная х-ка"))
        ax_s.set_title(self._fit_title(title, 48), fontsize=8.8, fontweight="bold", pad=7)
        self._style_ax(ax_s)

        if show_markers:
            sm = _compute_step_metrics(ts_scaled, ys)
            if sm["y_ss"] is not None:
                ax_s.axhline(sm["y_ss"], color=pal["marker_color"], ls=":", lw=0.9, alpha=0.7)
            if sm["t_peak"] is not None and sm["y_peak"] is not None and sm["overshoot_pct"] is not None:
                self._annotate_point(
                    ax_s, sm["t_peak"], sm["y_peak"],
                    self._t(
                        f"Peak: {sm['y_peak']:.3g} (+{sm['overshoot_pct']:.1f}% OS)",
                        f"Пик: {sm['y_peak']:.3g} (+{sm['overshoot_pct']:.1f}% выбр.)",
                    ),
                    color=pal["freq_color"], marker="o", ms=5.5,
                    xytext=(10, -6), ha="left", va="top",
                )
                self.derived_points.append({
                    "chart": "time_step", "kind": "overshoot",
                    "t": sm["t_peak"], "overshoot_pct": sm["overshoot_pct"],
                })
            if sm["rise_time"] is not None and sm["rise_time"] > 0:
                rt_txt = ax_s.text(
                    0.985, 0.10,
                    self._t(
                        f"Rise Time (10–90%): {sm['rise_time']:.3g} {unit}",
                        f"Время нараст. (10–90%): {sm['rise_time']:.3g} {unit}",
                    ),
                    transform=ax_s.transAxes, ha="right", va="bottom",
                    fontsize=7.6, fontweight="bold", color=pal["text"],
                    bbox=dict(boxstyle="round,pad=0.28", facecolor=pal["card_bg"],
                              edgecolor=pal["accent"], lw=0.85, alpha=0.88),
                )
                rt_txt.set_in_layout(False)
                self.derived_points.append({
                    "chart": "time_step", "kind": "rise_time", "rise_time": sm["rise_time"], "unit": unit,
                })

        self._attach_tracker(ax_s, {
            "kind": "time_step", "x": ts_scaled, "y": ys, "t_unit": unit,
        })

        if n_rows == 2:
            ax_i = self.fig.add_subplot(gs[1], sharex=ax_s)
            self.axes["impulse"] = ax_i
            ti_s = np.asarray(imp_t, dtype=float)
            ti_scaled = ti_s * scale
            yi = np.asarray(imp_y, dtype=float)
            ax_i.plot(ti_scaled, yi, color=pal["phase_trace"], lw=1.55, label=self._t("Impulse h(t)", "ИХ h(t)"))
            if compare_overlay is not None and compare_overlay.get("imp_t") is not None and compare_overlay.get("imp_y") is not None:
                ax_i.plot(
                    np.asarray(compare_overlay["imp_t"], dtype=float) * scale,
                    np.asarray(compare_overlay["imp_y"], dtype=float),
                    color=cmp_col, lw=1.3, ls="--", alpha=0.85, label=self._t("Ref Impulse", "Эталон ИХ"),
                )
            ax_i.axhline(0.0, color=pal["spine"], lw=0.75, ls=":", alpha=0.65)
            ax_i.set_ylabel(self._t("Impulse / Ringing", "Импульс / Звон"))
            ax_i.set_xlabel(f"{self._t('Time', 'Время')} ({unit})")
            self._style_ax(ax_i)

            peak_abs = float(np.max(np.abs(yi))) if (len(yi) and np.all(np.isfinite(yi))) else 0.0
            ring: RingingMetrics | None = None
            try:
                if len(ti_s) >= 2 and np.all(np.isfinite(ti_s)) and np.all(np.isfinite(yi)):
                    ring = analyze_ringing(TimeResponse(t=ti_s, y=yi), settle_band=ringing_settle_band)
            except ValueError:
                ring = None
            self.last_ringing = ring

            if ring is not None and peak_abs > 0.0:
                band_y = ring.settle_band * peak_abs
                ax_i.axhspan(-band_y, band_y, color=pal["phase_trace"], alpha=0.07, zorder=1)

            if show_markers and len(yi):
                ok = np.isfinite(yi)
                if np.any(ok):
                    j_ipk = int(np.argmax(np.where(ok, np.abs(yi), -1.0)))
                    self._annotate_point(
                        ax_i, float(ti_scaled[j_ipk]), float(yi[j_ipk]),
                        f"{self._t('Peak', 'Пик')}: {yi[j_ipk]:.3g} @ {ti_scaled[j_ipk]:.3g} {unit}",
                        color=pal["phase_trace"], marker="o", ms=5.5,
                        xytext=(10, -4), ha="left", va="top",
                    )
                    self.derived_points.append({
                        "chart": "time_imp", "kind": "impulse_peak",
                        "t": float(ti_scaled[j_ipk]), "y": float(yi[j_ipk]),
                    })

                if ring is not None:
                    # 1st post-peak ringing undershoot lobe
                    if (
                        ring.first_undershoot is not None
                        and ring.first_undershoot_time_s is not None
                        and ring.ringing_ratio_pct >= 0.5
                    ):
                        tu = ring.first_undershoot_time_s * scale
                        self._annotate_point(
                            ax_i, tu, ring.first_undershoot,
                            f"{self._t('1st Ring', '1-й звон')}: -{ring.ringing_ratio_pct:.1f}%",
                            color=pal["freq_color"], marker="v", ms=5.5,
                            xytext=(8, 10), ha="left", va="bottom",
                        )
                        self.derived_points.append({
                            "chart": "time_imp", "kind": "ringing_lobe",
                            "t": tu, "ratio_pct": ring.ringing_ratio_pct,
                        })

                    # Pre-ringing lobe (linear-phase FIR Gibbs pre-ringing / BP)
                    if (
                        ring.pre_ringing_value is not None
                        and ring.pre_ringing_time_s is not None
                        and ring.pre_ringing_pct >= 0.5
                    ):
                        tp_r = ring.pre_ringing_time_s * scale
                        self._annotate_point(
                            ax_i, tp_r, ring.pre_ringing_value,
                            f"{self._t('Pre-Ring', 'Предзвон')}: {ring.pre_ringing_pct:.1f}%",
                            color=pal["gd_trace"], marker="^", ms=5.0,
                            xytext=(-8, 10), ha="right", va="bottom",
                        )
                        self.derived_points.append({
                            "chart": "time_imp", "kind": "pre_ringing",
                            "t": tp_r, "ratio_pct": ring.pre_ringing_pct,
                        })

                    # 2% ringing settling marker
                    ts_scaled = ring.settling_time_s * scale
                    if 0.0 < ts_scaled < float(ti_scaled[-1]):
                        ax_i.axvline(ts_scaled, color=pal["marker_color"], ls="--", lw=0.95, alpha=0.8)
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
                                f"1-й выбр. {ring.ringing_ratio_pct:.1f}% · {ring.ringing_energy_pct:.1f}% энергии",
                            )
                        )
                    else:
                        ring_lines.append(self._t("0% overshoot (aperiodic)", "0% выброса (апериодич.)"))
                    band_pct = int(round(ring.settle_band * 100))
                    if ring.ringing_freq_hz is not None and ring.ringing_ratio_pct >= 0.5:
                        ring_lines.append(
                            self._t(
                                f"f_ring {_fmt_freq_compact(ring.ringing_freq_hz)} · {band_pct}% settle {ts_scaled:.3g} {unit}",
                                f"f_звона {_fmt_freq_compact(ring.ringing_freq_hz)} · устан. {band_pct}%: {ts_scaled:.3g} {unit}",
                            )
                        )
                    else:
                        ring_lines.append(
                            self._t(
                                f"{band_pct}% settle {ts_scaled:.3g} {unit}",
                                f"устан. {band_pct}%: {ts_scaled:.3g} {unit}",
                            )
                        )

                    ring_txt = ax_i.text(
                        0.985, 0.56, "\n".join(ring_lines),
                        transform=ax_i.transAxes, ha="right", va="center",
                        fontsize=7.1, fontweight="bold", color=pal["text"],
                        bbox=dict(boxstyle="round,pad=0.28", facecolor=pal["card_bg"],
                                  edgecolor=pal["phase_trace"], lw=0.85, alpha=0.90),
                    )
                    ring_txt.set_in_layout(False)

            self._attach_tracker(ax_i, {
                "kind": "time_imp", "x": ti_scaled, "y": yi, "t_unit": unit,
                "peak_abs": peak_abs,
            })
        else:
            self.last_ringing = None
            ax_s.set_xlabel(f"{self._t('Time', 'Время')} ({unit})")

        self.draw_idle()
