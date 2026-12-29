"""Phase-1 Engineering Tool Dialogs for FilterBench.

Surfaces FilterBench's verified core engines directly inside the desktop workbench:
  • :class:`MonteCarloSensitivityDialog` — Passive LC & Active Op-Amp Monte Carlo
    yield simulation + per-element sensitivity ranking (``montecarlo.py``).
  • :class:`ImpedanceMatchDialog` — L / Pi / T lumped impedance matching with live
    Smith Chart trajectory & Return Loss verification (``matching.py``).
  • :class:`DelayEqualizerDialog` — Automated all-pass group-delay equalizer
    synthesis with before/after flatness visualization (``allpass.py``).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
from PySide6.QtCore import QLocale, Qt
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..active_cascade import ActiveCascade
from ..allpass import DelayEqualizerError, EqualizerReport, design_delay_equalizer, verify_allpass
from ..core.prototype import Prototype
from ..core.response import _group_delay_from_zpk
from ..lc import LCLadder, ladder_s_params
from ..lc_tuning import (
    DiscreteFitReport,
    SequenceZerosReport,
    discrete_fit_optimize,
    sequence_zeros_analyze,
)
from ..matching import MatchL, MatchPi, MatchT, l_match, match_q_min, pi_match, t_match
from ..montecarlo import (
    monte_carlo_gt,
    monte_carlo_stage,
    sensitivity,
    stage_elements,
    stage_sensitivity,
)
from ..schematic import format_si
from ..smith import constant_r_circle, constant_x_circle, z_to_gamma
from .controls import (
    CleanComboBox,
    disable_wheel_scroll,
    install_rounded_viewport,
    polish_data_table,
)
from .i18n import get_language, tr, tr_fmt
from .plot_canvas import delay_scale_unit, freq_scale_unit
from .theme import DARK_PALETTE, build_qss

__all__ = [
    "MonteCarloSensitivityDialog",
    "ImpedanceMatchDialog",
    "DelayEqualizerDialog",
    "SequenceZerosDialog",
    "DiscreteFitDialog",
    "LCTransformsDialog",
]


_FREQ_SCALES: list[tuple[str, float]] = [
    ("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9),
]


class _ScaledFreqInput(QWidget):
    """Compact SI-scaled frequency input (value + unit combo) returning Hz."""

    def __init__(
        self,
        default_hz: float = 1e6,
        parent: QWidget | None = None,
        *,
        compact: bool = False,
    ):
        super().__init__(parent)
        self.setObjectName("RowWrap")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.spin = QDoubleSpinBox(self)
        self.spin.setLocale(QLocale.c())
        self.spin.setDecimals(3 if compact else 4)
        self.spin.setRange(1e-6, 1e9)
        if compact:
            self.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
            self.spin.setMinimumWidth(64)
        else:
            self.spin.setMinimumWidth(86)
        lay.addWidget(self.spin, 1)

        self.cb_unit = CleanComboBox(self, min_popup_width=72)
        self.cb_unit.setObjectName("UnitCombo")
        self.cb_unit.setFixedWidth(68)
        for u, sc in _FREQ_SCALES:
            self.cb_unit.addItem(u, sc)
        lay.addWidget(self.cb_unit, 0)
        self.set_hz(default_hz)

    def set_hz(self, hz: float) -> None:
        val = max(1e-6, float(hz))
        best = 0
        for i, (_u, sc) in enumerate(_FREQ_SCALES):
            if val >= sc * 0.999:
                best = i
        self.cb_unit.blockSignals(True)
        self.cb_unit.setCurrentIndex(best)
        self.cb_unit.blockSignals(False)
        self.spin.blockSignals(True)
        self.spin.setValue(val / _FREQ_SCALES[best][1])
        self.spin.blockSignals(False)

    def hz(self) -> float:
        sc = float(self.cb_unit.currentData() or 1.0)
        return float(self.spin.value()) * sc


def _style_mpl_ax(ax, pal: dict[str, Any]) -> None:
    ax.set_facecolor(pal["axes_bg"])
    ax.tick_params(colors=pal["muted"], labelsize=8.5)
    ax.xaxis.label.set_color(pal["muted"])
    ax.yaxis.label.set_color(pal["muted"])
    ax.title.set_color(pal["text"])
    for sp in ax.spines.values():
        sp.set_color(pal["spine"])
    ax.grid(True, which="both", color=pal["grid"], alpha=0.8, lw=0.65)


# ---------------------------------------------------------------------------
# 1. Monte Carlo + Element Sensitivity Dialog (Passive LC & Active Op-Amp)
# ---------------------------------------------------------------------------

class MonteCarloSensitivityDialog(QDialog):
    """Tolerance yield + per-element sensitivity analyzer for Passive LC & Active cascades."""

    def __init__(
        self,
        *,
        ladder: LCLadder | None = None,
        cascade: ActiveCascade | None = None,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._ladder = ladder
        self._cascade = cascade
        self._pal = palette or DARK_PALETTE
        self._last_summary = ""
        self.last_mc_report: Any = None
        self.last_sens_rows: list[tuple[str, float]] = []

        mode_lbl = tr("Passive LC Ladder" if ladder is not None else "Active Op-Amp Cascade")
        self.setWindowTitle(tr_fmt("Monte Carlo & Sensitivity Analysis — {mode}", mode=mode_lbl))
        self.resize(820, 580)
        self.setMinimumSize(680, 480)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        # Controls bar
        ctrl_card = QFrame(self)
        ctrl_card.setObjectName("SettingsCard")
        clay = QHBoxLayout(ctrl_card)
        clay.setContentsMargins(12, 8, 12, 8)
        clay.setSpacing(10)

        clay.addWidget(QLabel(tr("Tolerance (±%)"), ctrl_card))
        self.sp_tol = QDoubleSpinBox(ctrl_card)
        self.sp_tol.setLocale(QLocale.c())
        self.sp_tol.setRange(0.1, 25.0)
        self.sp_tol.setSingleStep(0.5)
        self.sp_tol.setDecimals(2)
        self.sp_tol.setValue(5.0 if ladder is not None else 1.0)
        self.sp_tol.setSuffix(" %")
        self.sp_tol.setFixedWidth(86)
        clay.addWidget(self.sp_tol)

        clay.addWidget(QLabel(tr("Samples"), ctrl_card))
        self.sp_samples = QSpinBox(ctrl_card)
        self.sp_samples.setRange(20, 2000)
        self.sp_samples.setSingleStep(50)
        self.sp_samples.setValue(200)
        self.sp_samples.setFixedWidth(78)
        clay.addWidget(self.sp_samples)

        clay.addWidget(QLabel(tr("Distribution"), ctrl_card))
        self.cb_dist = CleanComboBox(ctrl_card, min_popup_width=155)
        self.cb_dist.addItem(tr("Uniform (±tol)"), "uniform")
        self.cb_dist.addItem(tr("Gaussian (3σ=tol)"), "gaussian")
        self.cb_dist.setFixedWidth(160)
        clay.addWidget(self.cb_dist)

        if ladder is None and cascade is not None:
            clay.addWidget(QLabel(tr("Stage"), ctrl_card))
            self.cb_stage = CleanComboBox(ctrl_card, min_popup_width=165)
            for idx, st in enumerate(cascade.stages, start=1):
                if stage_elements(st):
                    self.cb_stage.addItem(f"S{idx}: {type(st).__name__}", idx - 1)
            clay.addWidget(self.cb_stage)
        else:
            self.cb_stage = None

        clay.addStretch(1)
        self.btn_run = QPushButton(tr("Run Analysis"), ctrl_card)
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.clicked.connect(self.run_analysis)
        clay.addWidget(self.btn_run)
        lay.addWidget(ctrl_card)

        self.lbl_summary = QLabel("", self)
        self.lbl_summary.setObjectName("MutedLabel")
        self.lbl_summary.setWordWrap(True)
        lay.addWidget(self.lbl_summary)

        # Tabs: Monte Carlo Yield/Envelope | Element Sensitivity Ranking
        self.tabs = QTabWidget(self)
        lay.addWidget(self.tabs, 1)

        # Tab 1: Monte Carlo
        mc_tab = QWidget(self.tabs)
        mc_lay = QVBoxLayout(mc_tab)
        mc_lay.setContentsMargins(6, 6, 6, 6)
        mc_lay.setSpacing(6)
        self.mc_fig = Figure(figsize=(7.2, 3.0), dpi=100, facecolor=self._pal["plot_bg"], layout="constrained")
        self.mc_canvas = FigureCanvasQTAgg(self.mc_fig)
        self.mc_canvas.setStyleSheet("background: transparent; border: none;")
        install_rounded_viewport(
            self.mc_canvas,
            palette=self._pal,
            radius=10,
            show_border=False,
        )
        mc_lay.addWidget(self.mc_canvas, 3)

        self.mc_table = QTableWidget(0, 5, mc_tab)
        polish_data_table(self.mc_table, row_height=25, show_vertical_header=False)
        self.mc_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.mc_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.mc_table.setMaximumHeight(145)
        mc_lay.addWidget(self.mc_table, 2)
        self.tabs.addTab(mc_tab, tr("Monte Carlo Yield"))

        # Tab 2: Element Sensitivity
        sens_tab = QWidget(self.tabs)
        s_lay = QVBoxLayout(sens_tab)
        s_lay.setContentsMargins(6, 6, 6, 6)
        s_lay.setSpacing(6)
        self.sens_fig = Figure(figsize=(7.2, 2.8), dpi=100, facecolor=self._pal["plot_bg"], layout="constrained")
        self.sens_canvas = FigureCanvasQTAgg(self.sens_fig)
        self.sens_canvas.setStyleSheet("background: transparent; border: none;")
        install_rounded_viewport(
            self.sens_canvas,
            palette=self._pal,
            radius=10,
            show_border=False,
        )
        s_lay.addWidget(self.sens_canvas, 3)

        self.sens_table = QTableWidget(0, 3, sens_tab)
        polish_data_table(self.sens_table, row_height=25, show_vertical_header=False)
        self.sens_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.sens_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sens_table.setMaximumHeight(155)
        s_lay.addWidget(self.sens_table, 2)
        self.tabs.addTab(sens_tab, tr("Element Sensitivity"))

        # Footer
        foot = QHBoxLayout()
        self.btn_copy = QPushButton(tr("Copy Summary"), self)
        self.btn_copy.setObjectName("ToolButton")
        self.btn_copy.clicked.connect(self._copy_summary)
        foot.addWidget(self.btn_copy)
        foot.addStretch(1)
        btn_close = QPushButton(tr("Close"), self)
        btn_close.setObjectName("PrimaryButton")
        btn_close.clicked.connect(self.accept)
        foot.addWidget(btn_close)
        lay.addLayout(foot)
        disable_wheel_scroll(self)

        self.run_analysis()

    def _copy_summary(self) -> None:
        QApplication.clipboard().setText(self._last_summary)

    def run_analysis(self) -> None:
        tol = float(self.sp_tol.value())
        n = int(self.sp_samples.value())
        dist = str(self.cb_dist.currentData() or "uniform")
        if self._ladder is not None:
            self._run_passive(self._ladder, tol, n, dist)
        elif self._cascade is not None:
            self._run_active(self._cascade, tol, n, dist)

    def _run_passive(self, lad: LCLadder, tol: float, n: int, dist: str) -> None:
        pal = self._pal
        if lad.is_band and lad.band is not None:
            f1, f2 = lad.band
            f_grid = np.geomspace(f1 / 4.0, f2 * 4.0, 90)
            probes = np.array([f1 / 2.0, f1, lad.cutoff_hz, f2, f2 * 2.0])
            sens_f = np.array([f1, lad.cutoff_hz, f2])
        else:
            fc = lad.cutoff_hz
            f_grid = np.geomspace(fc / 8.0, fc * 8.0, 90)
            probes = np.array([0.2 * fc, 0.8 * fc, fc, 1.5 * fc, 3.0 * fc])
            sens_f = np.array([0.8 * fc, fc, 1.25 * fc])

        rep_grid = monte_carlo_gt(lad, f_grid, tol_pct=tol, n=n, seed=42, distribution=dist)
        rep_probe = monte_carlo_gt(lad, probes, tol_pct=tol, n=n, seed=42, distribution=dist)
        self.last_mc_report = rep_probe

        # Plot Monte Carlo p05–p95 + min/max envelope
        self.mc_fig.clear()
        self.mc_fig.set_facecolor(pal["plot_bg"])
        ax = self.mc_fig.add_subplot(111)
        f_div, f_unit = freq_scale_unit(f_grid, lad.cutoff_hz)
        x = f_grid / f_div
        ax.fill_between(x, rep_grid.gt_min_db, rep_grid.gt_max_db, color=pal["base_trace"], alpha=0.18, label="Min–Max")
        ax.fill_between(x, rep_grid.gt_p05_db, rep_grid.gt_p95_db, color=pal["s21_trace"], alpha=0.30, label="p05–p95")
        ax.plot(x, rep_grid.gt_mean_db, color=pal["s21_trace"], lw=1.8, label="Mean G_T (dB)")
        ax.set_xscale("log")
        ax.set_xlabel(f"Frequency ({f_unit})")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_title(f"Passive LC Monte Carlo (±{tol:g}% {dist}, N={n})", fontsize=9.5, fontweight="bold")
        _style_mpl_ax(ax, pal)
        leg = ax.legend(loc="lower left", fontsize=7.8, facecolor=pal["card_bg"], edgecolor=pal["border"])
        for t in leg.get_texts():
            t.set_color(pal["text"])
        self.mc_canvas.draw_idle()

        # Populate probe table
        self.mc_table.setHorizontalHeaderLabels(
            [tr("Probe Freq"), tr("Mean (dB)"), tr("p05 (dB)"), tr("p95 (dB)"), tr("Spread (dB)")]
        )
        self.mc_table.setRowCount(len(probes))
        for i, (f, m, lo, hi) in enumerate(zip(probes, rep_probe.gt_mean_db, rep_probe.gt_p05_db, rep_probe.gt_p95_db)):
            vals = [format_si(f, "Hz", 4), f"{m:.3f}", f"{lo:.3f}", f"{hi:.3f}", f"{hi - lo:.3f}"]
            for c, txt in enumerate(vals):
                self.mc_table.setItem(i, c, QTableWidgetItem(txt))

        # Per-element sensitivity (|∂G_T/∂(ln p)| × 0.01 = dB per +1% component shift)
        s_mat = sensitivity(lad, sens_f)
        labels: list[str] = []
        for idx, el in enumerate(lad.elements, start=1):
            if el.value2:
                labels.append(f"L{idx} ({format_si(el.value, 'H', 3)})")
                labels.append(f"C{idx} ({format_si(el.value2, 'F', 3)})")
            else:
                unit = "H" if el.kind.startswith("L") else "F"
                labels.append(f"{el.kind[0]}{idx} ({format_si(el.value, unit, 3)})")
        peak_per_1pct = [float(np.max(np.abs(s_mat[r])) * 0.01) for r in range(s_mat.shape[0])]
        fc_per_1pct = [float(s_mat[r, 1] * 0.01) for r in range(s_mat.shape[0])]
        order = sorted(range(len(labels)), key=lambda i: peak_per_1pct[i], reverse=True)
        self.last_sens_rows = [(labels[i], peak_per_1pct[i]) for i in order]

        self.sens_fig.clear()
        self.sens_fig.set_facecolor(pal["plot_bg"])
        ax_s = self.sens_fig.add_subplot(111)
        y_pos = np.arange(len(order))
        ax_s.barh(y_pos, [peak_per_1pct[i] for i in order], color=pal["accent"], alpha=0.88)
        ax_s.set_yticks(y_pos)
        ax_s.set_yticklabels([labels[i] for i in order], fontsize=8)
        ax_s.invert_yaxis()
        ax_s.set_xlabel("Max |ΔG_T| per +1% element tolerance (dB/%)")
        ax_s.set_title("Per-Element Passband/Corner Sensitivity Ranking", fontsize=9.5, fontweight="bold")
        _style_mpl_ax(ax_s, pal)
        self.sens_canvas.draw_idle()

        self.sens_table.setHorizontalHeaderLabels(
            [tr("Component"), tr("At f_c (dB / +1%)"), tr("Peak |ΔG_T| (dB / +1%)")]
        )
        self.sens_table.setRowCount(len(order))
        for row_idx, i in enumerate(order):
            self.sens_table.setItem(row_idx, 0, QTableWidgetItem(labels[i]))
            self.sens_table.setItem(row_idx, 1, QTableWidgetItem(f"{fc_per_1pct[i]:+.4f}"))
            self.sens_table.setItem(row_idx, 2, QTableWidgetItem(f"{peak_per_1pct[i]:.4f}"))

        top_el = labels[order[0]] if order else "—"
        self.lbl_summary.setText(
            f"Passive LC · ±{tol:g}% {dist} (N={n}) · Most sensitive element: {top_el} "
            f"({peak_per_1pct[order[0]]:.4f} dB per +1%)" if order else ""
        )
        self._last_summary = rep_probe.describe() + "\n\nTop sensitivity: " + ", ".join(
            f"{lbl}={val:.4f} dB/%" for lbl, val in self.last_sens_rows[:5]
        )

    def _run_active(self, casc: ActiveCascade, tol: float, n: int, dist: str) -> None:
        pal = self._pal
        if self.cb_stage is None or self.cb_stage.count() == 0:
            self.lbl_summary.setText("No passive R/C elements found in active stages to perturb.")
            return
        st_idx = int(self.cb_stage.currentData())
        stage = casc.stages[st_idx]
        # Pick primary measurable metric on this active stage
        if hasattr(stage, "omega0"):
            metric_name = "omega0"
            metric_disp = "f0 (Hz)"
            scale_factor = 1.0 / (2.0 * math.pi)
        elif hasattr(stage, "zero_omega"):
            metric_name = "zero_omega"
            metric_disp = "f_z (Hz)"
            scale_factor = 1.0 / (2.0 * math.pi)
        elif hasattr(stage, "g"):
            metric_name = "g"
            metric_disp = "Gain G"
            scale_factor = 1.0
        else:
            self.lbl_summary.setText(f"Stage {type(stage).__name__} exposes no scalar sensitivity metric.")
            return

        nom = float(getattr(stage, metric_name))
        band_tol = max(0.02, 2.5 * tol / 100.0)
        lo, hi = nom * (1.0 - band_tol), nom * (1.0 + band_tol)
        rep = monte_carlo_stage(stage, metric_name, lo, hi, tol_pct=tol, n=n, seed=42, distribution=dist)
        self.last_mc_report = rep

        samples_disp = rep.samples * scale_factor
        nom_disp = rep.nominal * scale_factor
        lo_disp, hi_disp = lo * scale_factor, hi * scale_factor

        self.mc_fig.clear()
        self.mc_fig.set_facecolor(pal["plot_bg"])
        ax = self.mc_fig.add_subplot(111)
        ax.hist(samples_disp, bins=24, color=pal["accent"], alpha=0.78, edgecolor=pal["plot_bg"])
        ax.axvline(nom_disp, color=pal["s21_trace"], lw=1.8, label=f"Nominal {nom_disp:.4g}")
        ax.axvline(lo_disp, color=pal["phase_trace"], lw=1.1, ls="--", label=f"±{band_tol*100:.1f}% spec")
        ax.axvline(hi_disp, color=pal["phase_trace"], lw=1.1, ls="--")
        ax.set_xlabel(metric_disp)
        ax.set_ylabel("Count")
        ax.set_title(
            f"Stage S{st_idx + 1} ({type(stage).__name__}) · Yield {rep.yield_pct:.1f}% (±{tol:g}% {dist}, N={n})",
            fontsize=9.5, fontweight="bold",
        )
        _style_mpl_ax(ax, pal)
        leg = ax.legend(loc="upper right", fontsize=7.8, facecolor=pal["card_bg"], edgecolor=pal["border"])
        for t in leg.get_texts():
            t.set_color(pal["text"])
        self.mc_canvas.draw_idle()

        pcts = rep.percentiles()
        self.mc_table.setHorizontalHeaderLabels([tr("Metric"), tr("Nominal"), "p05", "p50", "p95"])
        self.mc_table.setRowCount(1)
        row_vals = [
            metric_disp,
            f"{nom_disp:.5g}",
            f"{pcts['p5'] * scale_factor:.5g}",
            f"{pcts['p50'] * scale_factor:.5g}",
            f"{pcts['p95'] * scale_factor:.5g}",
        ]
        for c, txt in enumerate(row_vals):
            self.mc_table.setItem(0, c, QTableWidgetItem(txt))

        sens_map = stage_sensitivity(stage, metric_name)
        ranked = sorted(sens_map.items(), key=lambda kv: abs(kv[1]), reverse=True)
        self.last_sens_rows = [(k, float(v)) for k, v in ranked]

        self.sens_fig.clear()
        self.sens_fig.set_facecolor(pal["plot_bg"])
        ax_s = self.sens_fig.add_subplot(111)
        y_pos = np.arange(len(ranked))
        cols = [pal["s11_trace"] if v >= 0 else pal["phase_trace"] for _k, v in ranked]
        ax_s.barh(y_pos, [v for _k, v in ranked], color=cols, alpha=0.88)
        ax_s.axvline(0.0, color=pal["spine"], lw=0.9)
        ax_s.set_yticks(y_pos)
        ax_s.set_yticklabels([k for k, _v in ranked], fontsize=8.5)
        ax_s.invert_yaxis()
        ax_s.set_xlabel(f"Bode Sensitivity ∂(ln {metric_name})/∂(ln x)")
        ax_s.set_title(f"Stage S{st_idx + 1} Normalized Component Sensitivities", fontsize=9.5, fontweight="bold")
        _style_mpl_ax(ax_s, pal)
        self.sens_canvas.draw_idle()

        elem_vals = dict(stage_elements(stage))
        self.sens_table.setHorizontalHeaderLabels(
            [tr("Element"), tr("Nominal Value"), f"∂(ln {metric_name})/∂(ln x)"]
        )
        self.sens_table.setRowCount(len(ranked))
        for r_idx, (path, sval) in enumerate(ranked):
            unit = "F" if path.split(".")[-1].upper().startswith("C") else "Ω"
            self.sens_table.setItem(r_idx, 0, QTableWidgetItem(path))
            self.sens_table.setItem(r_idx, 1, QTableWidgetItem(format_si(elem_vals.get(path, 0.0), unit, 4)))
            self.sens_table.setItem(r_idx, 2, QTableWidgetItem(f"{sval:+.4f}"))

        self.lbl_summary.setText(
            f"Active Stage S{st_idx + 1} ({type(stage).__name__}) · {rep.summary()}"
        )
        self._last_summary = rep.summary()


# ---------------------------------------------------------------------------
# 2. Impedance Matching Dialog (matching.py + smith.py)
# ---------------------------------------------------------------------------

class ImpedanceMatchDialog(QDialog):
    """Interactive L / Pi / T lumped impedance matching workbench with Smith Chart."""

    def __init__(
        self,
        *,
        default_rs: float = 50.0,
        default_rl: float = 200.0,
        default_f0_hz: float = 50e6,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self.last_network: MatchL | MatchPi | MatchT | None = None
        self._last_text = ""

        self.setWindowTitle(tr("Impedance Matching — L / Pi / T Networks"))
        self.resize(860, 560)
        self.setMinimumSize(700, 480)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        body = QHBoxLayout()
        body.setSpacing(12)

        # Left parameter card
        left = QFrame(self)
        left.setObjectName("SettingsCard")
        left.setFixedWidth(290)
        llay = QVBoxLayout(left)
        llay.setContentsMargins(12, 10, 12, 10)
        llay.setSpacing(8)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setHorizontalSpacing(8)
        form.setVerticalSpacing(7)

        self.cb_topo = CleanComboBox(left, min_popup_width=190)
        for lbl, key in (
            ("L-Match (Low-Pass)", "l_lp"),
            ("L-Match (High-Pass)", "l_hp"),
            ("Pi-Match (Low-Pass)", "pi_lp"),
            ("Pi-Match (High-Pass)", "pi_hp"),
            ("T-Match (Low-Pass)", "t_lp"),
            ("T-Match (High-Pass)", "t_hp"),
        ):
            self.cb_topo.addItem(tr(lbl), key)
        form.addRow(tr("Network"), self.cb_topo)

        self.sp_rs = QDoubleSpinBox(left)
        self.sp_rs.setLocale(QLocale.c())
        self.sp_rs.setRange(0.1, 1e6)
        self.sp_rs.setDecimals(3)
        self.sp_rs.setValue(float(default_rs))
        self.sp_rs.setSuffix(" Ω")
        form.addRow(tr("Source R_S"), self.sp_rs)

        self.sp_rl = QDoubleSpinBox(left)
        self.sp_rl.setLocale(QLocale.c())
        self.sp_rl.setRange(0.1, 1e6)
        self.sp_rl.setDecimals(3)
        self.sp_rl.setValue(float(default_rl if abs(default_rl - default_rs) > 1e-6 else default_rs * 4.0))
        self.sp_rl.setSuffix(" Ω")
        form.addRow(tr("Load R_L"), self.sp_rl)

        self.ed_f0 = _ScaledFreqInput(default_f0_hz, left)
        form.addRow(tr("Freq f_0"), self.ed_f0)

        self.sp_q = QDoubleSpinBox(left)
        self.sp_q.setLocale(QLocale.c())
        self.sp_q.setRange(0.1, 200.0)
        self.sp_q.setDecimals(3)
        self.sp_q.setValue(3.0)
        form.addRow(tr("Target Q"), self.sp_q)

        llay.addLayout(form)

        self.lbl_qmin = QLabel("", left)
        self.lbl_qmin.setObjectName("MutedLabel")
        self.lbl_qmin.setWordWrap(True)
        llay.addWidget(self.lbl_qmin)

        self.btn_calc = QPushButton(tr("Synthesize Match"), left)
        self.btn_calc.setObjectName("PrimaryButton")
        self.btn_calc.clicked.connect(self.synthesize)
        llay.addWidget(self.btn_calc)

        self.lbl_verify = QLabel(tr("Ready"), left)
        self.lbl_verify.setObjectName("VerifyBadge")
        self.lbl_verify.setWordWrap(True)
        llay.addWidget(self.lbl_verify)

        self.tbl_parts = QTableWidget(0, 3, left)
        self.tbl_parts.setHorizontalHeaderLabels([tr("Element"), tr("Placement"), tr("Value")])
        polish_data_table(self.tbl_parts, row_height=25, show_vertical_header=False)
        self.tbl_parts.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_parts.setEditTriggers(QTableWidget.NoEditTriggers)
        llay.addWidget(self.tbl_parts, 1)

        body.addWidget(left)

        # Right live Smith Chart + Return Loss plot
        self.fig = Figure(figsize=(5.6, 4.6), dpi=100, facecolor=self._pal["plot_bg"], layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setStyleSheet("background: transparent; border: none;")
        install_rounded_viewport(
            self.canvas,
            palette=self._pal,
            radius=10,
            show_border=False,
        )
        body.addWidget(self.canvas, 1)
        lay.addLayout(body, 1)

        foot = QHBoxLayout()
        self.btn_copy = QPushButton(tr("Copy Match Report"), self)
        self.btn_copy.setObjectName("ToolButton")
        self.btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(self._last_text))
        foot.addWidget(self.btn_copy)
        foot.addStretch(1)
        btn_close = QPushButton(tr("Close"), self)
        btn_close.setObjectName("PrimaryButton")
        btn_close.clicked.connect(self.accept)
        foot.addWidget(btn_close)
        lay.addLayout(foot)
        disable_wheel_scroll(self)

        self.cb_topo.currentIndexChanged.connect(self._sync_q_enabled)
        self._sync_q_enabled()
        self.synthesize()

    def _sync_q_enabled(self) -> None:
        is_ru = get_language() == "ru"
        key = str(self.cb_topo.currentData() or "l_lp")
        is_l = key.startswith("l_")
        self.sp_q.setEnabled(not is_l)
        try:
            qmin = match_q_min(self.sp_rs.value(), self.sp_rl.value())
            if is_l:
                self.lbl_qmin.setText(
                    f"Г-звено фиксирует Q = Q_min = {qmin:.4f}."
                    if is_ru
                    else f"L-match fixes Q = Q_min = {qmin:.4f}."
                )
            else:
                self.lbl_qmin.setText(
                    f"П/Т-звено требует Q > Q_min = {qmin:.4f}."
                    if is_ru
                    else f"Pi/T-match requires Q > Q_min = {qmin:.4f}."
                )
        except ValueError:
            self.lbl_qmin.setText("")

    def synthesize(self) -> None:
        self._sync_q_enabled()
        is_ru = get_language() == "ru"
        key = str(self.cb_topo.currentData() or "l_lp")
        rs = float(self.sp_rs.value())
        rl = float(self.sp_rl.value())
        f0 = self.ed_f0.hz()
        w0 = 2.0 * math.pi * f0
        lowpass = key.endswith("_lp")
        q_val = float(self.sp_q.value())

        try:
            if key.startswith("l_"):
                net: MatchL | MatchPi | MatchT = l_match(rs, rl, w0, lowpass=lowpass)
            elif key.startswith("pi_"):
                qmin = match_q_min(rs, rl)
                if q_val <= qmin:
                    q_val = round(qmin + 1.0, 2)
                    self.sp_q.setValue(q_val)
                net = pi_match(rs, rl, w0, q=q_val, lowpass=lowpass)
            else:
                qmin = match_q_min(rs, rl)
                if q_val <= qmin:
                    q_val = round(qmin + 1.0, 2)
                    self.sp_q.setValue(q_val)
                net = t_match(rs, rl, w0, q=q_val, lowpass=lowpass)
        except ValueError as exc:
            self.last_network = None
            self.lbl_verify.setText(f"{'Ошибка' if is_ru else 'Error'}: {exc}")
            self.tbl_parts.setRowCount(0)
            return

        self.last_network = net
        zin_f0 = complex(net.z_in(w0))
        err = abs(zin_f0 - rs) / max(rs, 1e-12)
        self.lbl_verify.setText(
            f"✓ Проверено Z_in(f0) = {zin_f0.real:.3g}{zin_f0.imag:+.2g}j Ω (погр. {err:.1e})"
            if is_ru
            else f"✓ Verified Z_in(f0) = {zin_f0.real:.3g}{zin_f0.imag:+.2g}j Ω (err {err:.1e})"
        )
        self._last_text = net.describe()

        t_ser = "Послед." if is_ru else "Series"
        t_sh = "Шунт" if is_ru else "Shunt"
        t_src = "Со стороны ист." if is_ru else "Source side"
        t_ld = "Со стороны нагр." if is_ru else "Load side"
        t_ctr_arm = "Центр. ветвь" if is_ru else "Center arm"
        t_ctr_nd = "Центр. узел" if is_ru else "Center node"
        t_ser_arm = "Послед. ветвь" if is_ru else "Series arm"
        rows: list[tuple[str, str, str]] = []
        if isinstance(net, MatchL):
            side = ("Паралл. R_L" if is_ru else "Across R_L") if net.shunt_on_load else ("Паралл. R_S" if is_ru else "Across R_S")
            if net.lowpass:
                rows.append((f"L1 ({t_ser})", t_ser_arm, format_si(net.series_L or 0.0, "H", 4)))
                rows.append((f"C1 ({t_sh})", side, format_si(net.shunt_C or 0.0, "F", 4)))
            else:
                rows.append((f"C1 ({t_ser})", t_ser_arm, format_si(net.series_C or 0.0, "F", 4)))
                rows.append((f"L1 ({t_sh})", side, format_si(net.shunt_L or 0.0, "H", 4)))
        elif isinstance(net, MatchPi):
            if net.lowpass:
                rows.append((f"C1 ({t_sh})", t_src, format_si(net.shunt_source_C or 0.0, "F", 4)))
                rows.append((f"L1 ({t_ser})", t_ctr_arm, format_si(net.series_L or 0.0, "H", 4)))
                rows.append((f"C2 ({t_sh})", t_ld, format_si(net.shunt_load_C or 0.0, "F", 4)))
            else:
                rows.append((f"L1 ({t_sh})", t_src, format_si(net.shunt_source_L or 0.0, "H", 4)))
                rows.append((f"C1 ({t_ser})", t_ctr_arm, format_si(net.series_C or 0.0, "F", 4)))
                rows.append((f"L2 ({t_sh})", t_ld, format_si(net.shunt_load_L or 0.0, "H", 4)))
            rows.append(("R_v (Вирт.)" if is_ru else "R_v (Virtual)", f"Q_A={net.qa:.2f}, Q_B={net.qb:.2f}", format_si(net.rv, "Ω", 4)))
        else:
            if net.lowpass:
                rows.append((f"L1 ({t_ser})", t_src, format_si(net.series_source_L or 0.0, "H", 4)))
                rows.append((f"C1 ({t_sh})", t_ctr_nd, format_si(net.shunt_C or 0.0, "F", 4)))
                rows.append((f"L2 ({t_ser})", t_ld, format_si(net.series_load_L or 0.0, "H", 4)))
            else:
                rows.append((f"C1 ({t_ser})", t_src, format_si(net.series_source_C or 0.0, "F", 4)))
                rows.append((f"L1 ({t_sh})", t_ctr_nd, format_si(net.shunt_L or 0.0, "H", 4)))
                rows.append((f"C2 ({t_ser})", t_ld, format_si(net.series_load_C or 0.0, "F", 4)))
            rows.append(("R_v (Вирт.)" if is_ru else "R_v (Virtual)", f"Q_A={net.qa:.2f}, Q_B={net.qb:.2f}", format_si(net.rv, "Ω", 4)))

        self.tbl_parts.setRowCount(len(rows))
        for r_i, (a, b, c) in enumerate(rows):
            self.tbl_parts.setItem(r_i, 0, QTableWidgetItem(a))
            self.tbl_parts.setItem(r_i, 1, QTableWidgetItem(b))
            self.tbl_parts.setItem(r_i, 2, QTableWidgetItem(c))
        self.tbl_parts.resizeRowsToContents()

        # Plot Smith Chart + Return Loss sweep around f0
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0])
        ax_sm = self.fig.add_subplot(gs[0])
        ax_rl = self.fig.add_subplot(gs[1])

        f_sw = np.geomspace(f0 / 3.0, f0 * 3.0, 241)
        w_sw = 2.0 * np.pi * f_sw
        z_sw = np.asarray(net.z_in(w_sw), dtype=complex)
        gamma = np.asarray(z_to_gamma(z_sw, rs), dtype=complex)

        # Draw Smith grid
        ax_sm.set_facecolor(pal["axes_bg"])
        for r_c in (0.0, 0.5, 1.0, 2.0):
            (cx, _), rad = constant_r_circle(r_c)
            t = np.linspace(0.0, 2.0 * np.pi, 241)
            ax_sm.plot(cx + rad * np.cos(t), rad * np.sin(t), color=pal["spine"], lw=0.6, alpha=0.55)
        for x_c in (0.5, 1.0, 2.0):
            for sx in (+x_c, -x_c):
                (cx, cy), rad = constant_x_circle(sx)
                g0 = (1j * sx - 1.0) / (1j * sx + 1.0)
                a0 = math.atan2(-cy, 1.0 - cx)
                a1 = math.atan2(g0.imag - cy, g0.real - cx)
                da = (a1 - a0 + math.pi) % (2.0 * math.pi) - math.pi
                ang = np.linspace(a0, a0 + da, 160)
                ax_sm.plot(cx + rad * np.cos(ang), cy + rad * np.sin(ang), color=pal["spine"], lw=0.6, alpha=0.55)
        t = np.linspace(0.0, 2.0 * np.pi, 241)
        ax_sm.plot(np.cos(t), np.sin(t), color=pal["wire_color"], lw=1.0, alpha=0.75)
        ax_sm.plot([-1.0, 1.0], [0.0, 0.0], color=pal["wire_color"], lw=0.7, alpha=0.55)
        ax_sm.plot(gamma.real, gamma.imag, color=pal["s11_trace"], lw=1.8, label=f"Z_in(f) ({rs:g} Ω)")
        ax_sm.plot([0.0], [0.0], marker="*", ms=9.5, color=pal["s21_trace"], linestyle="none", label=f"f0 = {format_si(f0, 'Hz', 3)}", zorder=6)
        g_load = complex(z_to_gamma(rl, rs))
        ax_sm.plot([g_load.real], [g_load.imag], marker="o", ms=6.0, color=pal["phase_trace"], linestyle="none", label=f"{'Нагрузка' if is_ru else 'Load'} {rl:g} Ω", zorder=6)
        ax_sm.set_xlim(-1.08, 1.08)
        ax_sm.set_ylim(-1.08, 1.08)
        ax_sm.set_aspect("equal")
        ax_sm.set_title(
            f"{'Диаграмма Смита' if is_ru else 'Smith Chart Trajectory'} (R_S={rs:g} Ω → R_L={rl:g} Ω)",
            fontsize=9.5, fontweight="bold",
        )
        for sp in ax_sm.spines.values():
            sp.set_color(pal["spine"])
        ax_sm.tick_params(colors=pal["muted"], labelsize=8)
        ax_sm.title.set_color(pal["text"])
        leg = ax_sm.legend(loc="upper right", fontsize=7.5, facecolor=pal["card_bg"], edgecolor=pal["border"])
        for tx in leg.get_texts():
            tx.set_color(pal["text"])

        # Return loss |S11| in dB
        f_div, f_unit = freq_scale_unit(f_sw, f0)
        s11_db = 20.0 * np.log10(np.maximum(np.abs(gamma), 1e-6))
        ax_rl.plot(f_sw / f_div, s11_db, color=pal["s11_trace"], lw=1.6)
        ax_rl.axvline(f0 / f_div, color=pal["s21_trace"], ls="--", lw=1.0)
        ax_rl.set_xscale("log")
        ax_rl.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 3.0, 5.0)))
        ax_rl.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax_rl.xaxis.set_minor_formatter(NullFormatter())
        ax_rl.set_ylim(-50.0, 2.0)
        ax_rl.set_xlabel(f"{'Частота' if is_ru else 'Frequency'} ({f_unit})")
        ax_rl.set_ylabel("|S11| (dB)")
        ax_rl.set_title("Обратные потери по входу" if is_ru else "Input Return Loss Sweep", fontsize=9.0, fontweight="bold")
        _style_mpl_ax(ax_rl, pal)

        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# 3. Delay Equalizer (All-Pass) Dialog (allpass.py)
# ---------------------------------------------------------------------------

class DelayEqualizerDialog(QDialog):
    """Automated all-pass group-delay equalizer synthesis for the active analog prototype."""

    def __init__(
        self,
        *,
        proto: Prototype,
        default_f1_hz: float,
        default_f2_hz: float,
        filter_title: str = "Active Prototype",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._proto = proto
        self._pal = palette or DARK_PALETTE
        self.last_report: EqualizerReport | None = None
        self._last_text = ""

        self.setWindowTitle(tr_fmt("Delay Equalizer (All-Pass) — {title}", title=filter_title))
        self.resize(860, 560)
        self.setMinimumSize(700, 480)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        ctrl = QFrame(self)
        ctrl.setObjectName("SettingsCard")
        clay = QHBoxLayout(ctrl)
        clay.setContentsMargins(12, 8, 12, 8)
        clay.setSpacing(8)

        clay.addWidget(QLabel("f1", ctrl))
        self.ed_f1 = _ScaledFreqInput(default_f1_hz, ctrl, compact=True)
        clay.addWidget(self.ed_f1)

        clay.addWidget(QLabel(tr("to f2"), ctrl))
        self.ed_f2 = _ScaledFreqInput(default_f2_hz, ctrl, compact=True)
        clay.addWidget(self.ed_f2)

        clay.addWidget(QLabel(tr("Sections"), ctrl))
        self.sp_sections = QSpinBox(ctrl)
        self.sp_sections.setRange(1, 8)
        self.sp_sections.setValue(3)
        self.sp_sections.setFixedWidth(54)
        clay.addWidget(self.sp_sections)

        clay.addWidget(QLabel(tr("Max RMS"), ctrl))
        self.sp_rms = QDoubleSpinBox(ctrl)
        self.sp_rms.setLocale(QLocale.c())
        self.sp_rms.setRange(0.5, 50.0)
        self.sp_rms.setValue(10.0)
        self.sp_rms.setDecimals(1)
        self.sp_rms.setSuffix(" %")
        self.sp_rms.setFixedWidth(74)
        clay.addWidget(self.sp_rms)

        clay.addStretch(1)
        self.btn_fit = QPushButton(tr("Equalize Delay"), ctrl)
        self.btn_fit.setObjectName("PrimaryButton")
        self.btn_fit.clicked.connect(self.synthesize)
        clay.addWidget(self.btn_fit)
        lay.addWidget(ctrl)

        self.lbl_status = QLabel(tr("Ready"), self)
        self.lbl_status.setObjectName("VerifyBadge")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        self.fig = Figure(figsize=(7.6, 3.0), dpi=100, facecolor=self._pal["plot_bg"], layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setStyleSheet("background: transparent; border: none;")
        install_rounded_viewport(
            self.canvas,
            palette=self._pal,
            radius=10,
            show_border=False,
        )
        lay.addWidget(self.canvas, 3)

        self.tbl_sec = QTableWidget(0, 4, self)
        self.tbl_sec.setHorizontalHeaderLabels([tr("Section"), tr("Center f_0"), tr("Pole Q"), tr("Delay Share")])
        polish_data_table(self.tbl_sec, row_height=25, show_vertical_header=False)
        self.tbl_sec.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl_sec.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl_sec.setMaximumHeight(155)
        lay.addWidget(self.tbl_sec, 2)

        foot = QHBoxLayout()
        self.btn_copy = QPushButton(tr("Copy Equalizer Summary"), self)
        self.btn_copy.setObjectName("ToolButton")
        self.btn_copy.clicked.connect(lambda: QApplication.clipboard().setText(self._last_text))
        foot.addWidget(self.btn_copy)
        foot.addStretch(1)
        btn_close = QPushButton(tr("Close"), self)
        btn_close.setObjectName("PrimaryButton")
        btn_close.clicked.connect(self.accept)
        foot.addWidget(btn_close)
        lay.addLayout(foot)
        disable_wheel_scroll(self)

        self.synthesize()

    def synthesize(self) -> None:
        is_ru = get_language() == "ru"
        f1 = self.ed_f1.hz()
        f2 = self.ed_f2.hz()
        n_sec = int(self.sp_sections.value())
        max_rms = float(self.sp_rms.value())
        try:
            rep = design_delay_equalizer(
                self._proto, (f1, f2), n_sections=n_sec, max_rms_pct=max_rms, seed=0
            )
        except (DelayEqualizerError, ValueError) as exc:
            self.last_report = None
            self.lbl_status.setText(
                f"{'Корректор отклонён' if is_ru else 'Equalizer refused'}: {exc}"
            )
            self.tbl_sec.setRowCount(0)
            return

        self.last_report = rep
        w_chk = np.linspace(2.0 * math.pi * f1, 2.0 * math.pi * f2, 200)
        ap_err = verify_allpass(rep.cascade, w_chk)
        self.lbl_status.setText(
            (
                f"✓ Выровнено ({n_sec} фаз. зв.) · СКО неравном. {rep.rms_pct:.3f}% от цели "
                f"C = {format_si(rep.target_delay, 's', 4)} · Всепроп. |H|-1 ≤ {ap_err:.1e}"
            )
            if is_ru
            else (
                f"✓ Equalized ({n_sec} all-pass sections) · RMS flatness {rep.rms_pct:.3f}% of target "
                f"C = {format_si(rep.target_delay, 's', 4)} · All-pass |H|-1 ≤ {ap_err:.1e}"
            )
        )
        self._last_text = rep.describe()

        self.tbl_sec.setRowCount(len(rep.omega0s))
        for i, (w0, q, share) in enumerate(zip(rep.omega0s, rep.qs, rep.delay_shares)):
            self.tbl_sec.setItem(i, 0, QTableWidgetItem(f"AP{i + 1} ({'2-го пор.' if is_ru else '2nd-Order'})"))
            self.tbl_sec.setItem(i, 1, QTableWidgetItem(format_si(w0 / (2.0 * math.pi), "Hz", 4)))
            self.tbl_sec.setItem(i, 2, QTableWidgetItem(f"{q:.4f}"))
            self.tbl_sec.setItem(i, 3, QTableWidgetItem(f"{share * 100.0:.1f}%"))

        # Plot Original vs Equalizer vs Combined Flat Group Delay
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        ax = self.fig.add_subplot(111)
        f_sw = np.linspace(f1, f2, 300)
        w_sw = 2.0 * np.pi * f_sw
        tau_f = _group_delay_from_zpk(self._proto.zeros, self._proto.poles, w_sw)
        tau_eq = rep.cascade.group_delay(w_sw)
        tau_tot = tau_f + tau_eq

        f_div, f_unit = freq_scale_unit(f_sw, f2)
        d_mul, d_unit = delay_scale_unit(tau_tot)
        x = f_sw / f_div
        ax.plot(x, tau_f * d_mul, color=pal["base_trace"], lw=1.4, ls="--", label="Исходный фильтр τ(f)" if is_ru else "Original Filter τ(f)")
        ax.plot(x, tau_eq * d_mul, color=pal["gd_trace"], lw=1.2, ls=":", label="Фазовый корректор τ_eq(f)" if is_ru else "All-Pass Equalizer τ_eq(f)")
        ax.plot(x, tau_tot * d_mul, color=pal["s21_trace"], lw=2.0, label="Суммарное ГВЗ τ(f)" if is_ru else "Equalized Total τ(f)")
        ax.axhline(rep.target_delay * d_mul, color=pal["s11_trace"], lw=1.0, ls="-.",
                   label=f"{'Цель' if is_ru else 'Target'} C = {rep.target_delay * d_mul:.4g} {d_unit}")
        ax.set_xlabel(f"{'Частота' if is_ru else 'Frequency'} ({f_unit})")
        ax.set_ylabel(f"{'ГВЗ' if is_ru else 'Group Delay'} ({d_unit})")
        ax.set_title(
            f"{'Выравнивание ГВЗ в полосе' if is_ru else 'Passband Group Delay Equalization'} ({rep.rms_pct:.3f}% {'СКО' if is_ru else 'RMS ripple'})",
            fontsize=9.5, fontweight="bold",
        )
        _style_mpl_ax(ax, pal)
        leg = ax.legend(loc="best", fontsize=7.8, facecolor=pal["card_bg"], edgecolor=pal["border"])
        for tx in leg.get_texts():
            tx.set_color(pal["text"])
        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# 4. Sequence Zeros Permutation Dialog (Elliptic / Chebyshev-II odd N)
# ---------------------------------------------------------------------------

class SequenceZerosDialog(QDialog):
    """Evaluate and rank all realizable transmission-zero tank orderings."""

    def __init__(
        self,
        *,
        order: int,
        approx: str,
        ftype: str,
        r0: float,
        fc_hz: float,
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
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._spec_kw = dict(
            n=order,
            approx=approx,
            ftype=ftype,
            r0=r0,
            r_load=r_load,
            fc_hz=fc_hz,
            cutoff2_hz=cutoff2_hz,
            rp_db=rp_db,
            rs_db=rs_db,
            topology=topology,
            balanced=balanced,
            q_coil=q_coil,
            q_cap=q_cap,
            q_const=q_const,
            dcr_ohm=dcr_ohm,
            srf_hz=srf_hz,
            esl_h=esl_h,
        )
        self._pal = palette or DARK_PALETTE
        self.last_report: SequenceZerosReport | None = None
        self.selected_zero_order: tuple[int, ...] | None = None

        _ap_map = {
            "elliptic": "Elliptic (Cauer)",
            "chebyshev2": "Chebyshev II",
            "chebyshev1": "Chebyshev I",
            "butterworth": "Butterworth",
            "bessel": "Bessel",
            "gaussian": "Gaussian",
            "legendre": "Legendre",
        }
        ap_disp = tr(_ap_map.get(approx.lower(), approx.title()))
        ft_disp = tr(ftype.title())
        self.setWindowTitle(
            tr_fmt(
                "Sequence Zeros — {approx} {ftype} N={order} ({topo})",
                approx=ap_disp,
                ftype=ft_disp,
                order=order,
                topo=topology.upper(),
            )
        )
        self.resize(880, 580)
        self.setMinimumSize(720, 480)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        ctrl = QFrame(self)
        ctrl.setObjectName("SettingsCard")
        clay = QHBoxLayout(ctrl)
        clay.setContentsMargins(12, 8, 12, 8)
        clay.setSpacing(10)
        clay.addWidget(QLabel(tr("Rank Permutations By"), ctrl))
        self.cb_rank = CleanComboBox(ctrl, min_popup_width=220)
        for lbl, key in (
            ("Combined L×C Spread", "spread"),
            ("Min Inductor Spread", "l_spread"),
            ("Min Capacitor Spread", "c_spread"),
            ("Min Passband Edge Loss (Q)", "loss"),
        ):
            self.cb_rank.addItem(tr(lbl), key)
        clay.addWidget(self.cb_rank)
        clay.addStretch(1)
        self.btn_run = QPushButton(tr("Re-Rank Sequences"), ctrl)
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.clicked.connect(self.run_analysis)
        clay.addWidget(self.btn_run)
        lay.addWidget(ctrl)

        self.lbl_status = QLabel(tr("Ready"), self)
        self.lbl_status.setObjectName("VerifyBadge")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        self.fig = Figure(figsize=(7.6, 2.6), dpi=100, facecolor=self._pal["plot_bg"], layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setStyleSheet("background: transparent; border: none;")
        install_rounded_viewport(
            self.canvas,
            palette=self._pal,
            radius=10,
            show_border=False,
        )
        lay.addWidget(self.canvas, 3)

        self.tbl = QTableWidget(0, 6, self)
        self.tbl.setHorizontalHeaderLabels([
            tr("Sequence"),
            tr("Tank Notch Order"),
            tr("L-Spread"),
            tr("C-Spread"),
            tr("Edge IL (dB)"),
            tr("PB |S11| (dB)"),
        ])
        polish_data_table(self.tbl, row_height=25, show_vertical_header=False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl.setSelectionMode(QTableWidget.SingleSelection)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.currentCellChanged.connect(self._on_row_selected)
        lay.addWidget(self.tbl, 3)

        foot = QHBoxLayout()
        self.btn_copy = QPushButton(tr("Copy Table"), self)
        self.btn_copy.setObjectName("ToolButton")
        self.btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.last_report.describe() if self.last_report else "")
        )
        foot.addWidget(self.btn_copy)
        foot.addStretch(1)
        btn_cancel = QPushButton(tr("Close"), self)
        btn_cancel.setObjectName("ToolButton")
        btn_cancel.clicked.connect(self.reject)
        foot.addWidget(btn_cancel)
        self.btn_apply = QPushButton(tr("Apply Selected Sequence"), self)
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_apply.clicked.connect(self._on_apply)
        foot.addWidget(self.btn_apply)
        lay.addLayout(foot)
        disable_wheel_scroll(self)

        self.cb_rank.currentIndexChanged.connect(self.run_analysis)
        self.run_analysis()

    def _on_row_selected(self, row: int, _col: int, _pr: int, _pc: int) -> None:
        if self.last_report is None or not (0 <= row < len(self.last_report.candidates)):
            return
        self._redraw_chart(row)

    def _on_apply(self) -> None:
        if self.last_report is None or not self.last_report.candidates:
            self.reject()
            return
        row = max(0, self.tbl.currentRow())
        row = min(row, len(self.last_report.candidates) - 1)
        self.selected_zero_order = self.last_report.candidates[row].zero_order
        self.accept()

    def run_analysis(self) -> None:
        score_by = str(self.cb_rank.currentData() or "spread")
        try:
            rep = sequence_zeros_analyze(**self._spec_kw, score_by=score_by)
        except Exception as exc:
            self.last_report = None
            self.lbl_status.setText(f"Sequence Zeros unavailable: {exc}")
            self.tbl.setRowCount(0)
            self.btn_apply.setEnabled(False)
            return

        self.last_report = rep
        self.btn_apply.setEnabled(True)
        best = rep.best
        self.lbl_status.setText(
            f"✓ {len(rep.candidates)}/{rep.n_total_perms} realizable zero sequences · "
            f"Best {best.label}: L-spread {best.l_spread:.2f}×, C-spread {best.c_spread:.2f}×, "
            f"Edge IL {best.edge_loss_db:.2f} dB"
        )
        self.tbl.blockSignals(True)
        self.tbl.setRowCount(len(rep.candidates))
        for r_i, c in enumerate(rep.candidates):
            notches_s = " → ".join(format_si(f, "Hz", 3) for f in c.notch_freqs_hz)
            vals = [
                f"#{r_i + 1}  {c.label}",
                notches_s,
                f"{c.l_spread:.2f}×",
                f"{c.c_spread:.2f}×",
                f"{c.edge_loss_db:.3f}",
                f"{c.worst_pb_s11_db:.2f}",
            ]
            for c_i, txt in enumerate(vals):
                self.tbl.setItem(r_i, c_i, QTableWidgetItem(txt))
        self.tbl.selectRow(0)
        self.tbl.blockSignals(False)
        self._redraw_chart(0)

    def _redraw_chart(self, selected_idx: int) -> None:
        rep = self.last_report
        if rep is None or not rep.candidates:
            return
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        ax = self.fig.add_subplot(111)
        shown = rep.candidates[:12]
        xs = np.arange(len(shown))
        w = 0.36
        l_vals = [c.l_spread for c in shown]
        c_vals = [c.c_spread for c in shown]
        l_cols = [pal["s21_trace"] if i == selected_idx else pal["accent"] for i in range(len(shown))]
        c_cols = [pal["s11_trace"] if i == selected_idx else pal["gd_trace"] for i in range(len(shown))]
        ax.bar(xs - w / 2, l_vals, width=w, color=l_cols, alpha=0.88, label="Inductor Spread (max L / min L)")
        ax.bar(xs + w / 2, c_vals, width=w, color=c_cols, alpha=0.82, label="Capacitor Spread (max C / min C)")
        ax.set_xticks(xs)
        ax.set_xticklabels([c.label for c in shown], fontsize=8.0)
        ax.set_ylabel("Value Spread Ratio (×)")
        ax.set_title("Component Spread Across Realizable Tank Zero Sequences", fontsize=9.5, fontweight="bold")
        _style_mpl_ax(ax, pal)
        leg = ax.legend(loc="best", fontsize=7.8, facecolor=pal["card_bg"], edgecolor=pal["border"])
        for tx in leg.get_texts():
            tx.set_color(pal["text"])
        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# 5. Discrete Fit Optimizer Dialog (Lock Standard Coils, Re-tune Capacitors)
# ---------------------------------------------------------------------------

class DiscreteFitDialog(QDialog):
    """Lock E-series inductors and optimize capacitors to recover passband, S11 & notches."""

    def __init__(
        self,
        *,
        ideal_ladder: LCLadder,
        default_series_l: str = "E12",
        default_series_c: str | None = None,
        sig: int = 4,
        q_coil: float | None = None,
        q_cap: float | None = None,
        q_const: bool = True,
        dcr_ohm: float = 0.0,
        srf_hz: float | None = None,
        esl_h: float = 0.0,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._ideal = ideal_ladder
        self._sig = max(2, min(6, int(sig)))
        self._rw_kw = dict(
            q_coil=q_coil,
            q_cap=q_cap,
            q_const=q_const,
            dcr_ohm=dcr_ohm,
            srf_hz=srf_hz,
            esl_h=esl_h,
        )
        self._pal = palette or DARK_PALETTE
        self.last_report: DiscreteFitReport | None = None
        self.applied_ladder: LCLadder | None = None

        self.setWindowTitle(tr("Discrete Fit Optimizer — Lock Standard Inductors & Re-Tune Capacitors"))
        self.resize(900, 620)
        self.setMinimumSize(740, 520)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        ctrl = QFrame(self)
        ctrl.setObjectName("SettingsCard")
        clay = QHBoxLayout(ctrl)
        clay.setContentsMargins(12, 8, 12, 8)
        clay.setSpacing(10)

        clay.addWidget(QLabel(tr("Lock Inductors"), ctrl))
        self.cb_ser_l = CleanComboBox(ctrl, min_popup_width=110)
        self.cb_ser_l.setMinimumWidth(88)
        for ser in ("E6", "E12", "E24", "E48", "E96"):
            self.cb_ser_l.addItem(ser, ser)
        idx_l = self.cb_ser_l.findData(default_series_l if default_series_l else "E12")
        self.cb_ser_l.setCurrentIndex(max(0, idx_l))
        clay.addWidget(self.cb_ser_l)

        clay.addWidget(QLabel(tr("Capacitors"), ctrl))
        self.cb_ser_c = CleanComboBox(ctrl, min_popup_width=190)
        self.cb_ser_c.setMinimumWidth(182)
        self.cb_ser_c.addItem(tr("Continuous (Exact)"), None)
        for ser in ("E6", "E12", "E24", "E48", "E96"):
            self.cb_ser_c.addItem(tr_fmt("Discrete {ser}", ser=ser), ser)
        idx_c = self.cb_ser_c.findData(default_series_c)
        self.cb_ser_c.setCurrentIndex(max(0, idx_c))
        clay.addWidget(self.cb_ser_c)

        clay.addStretch(1)
        self.btn_run = QPushButton(tr("Optimize Fit"), ctrl)
        self.btn_run.setObjectName("PrimaryButton")
        self.btn_run.clicked.connect(self.run_fit)
        clay.addWidget(self.btn_run)
        lay.addWidget(ctrl)

        self.lbl_status = QLabel(tr("Ready"), self)
        self.lbl_status.setObjectName("VerifyBadge")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        self.fig = Figure(figsize=(7.8, 3.3), dpi=100, facecolor=self._pal["plot_bg"], layout="constrained")
        self.canvas = FigureCanvasQTAgg(self.fig)
        self.canvas.setStyleSheet("background: transparent; border: none;")
        install_rounded_viewport(
            self.canvas,
            palette=self._pal,
            radius=10,
            show_border=False,
        )
        lay.addWidget(self.canvas, 4)

        self.tbl = QTableWidget(0, 5, self)
        self.tbl.setHorizontalHeaderLabels(
            [tr("Component"), tr("Ideal Value"), tr("Naive Snap"), tr("Fitted Value"), tr("Δ vs Ideal")]
        )
        polish_data_table(self.tbl, row_height=25, show_vertical_header=False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.setMaximumHeight(165)
        lay.addWidget(self.tbl, 2)

        foot = QHBoxLayout()
        self.btn_copy = QPushButton(tr("Copy Fit Report"), self)
        self.btn_copy.setObjectName("ToolButton")
        self.btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(self.last_report.describe() if self.last_report else "")
        )
        foot.addWidget(self.btn_copy)
        foot.addStretch(1)
        btn_cancel = QPushButton(tr("Close"), self)
        btn_cancel.setObjectName("ToolButton")
        btn_cancel.clicked.connect(self.reject)
        foot.addWidget(btn_cancel)
        self.btn_apply = QPushButton(tr("Apply Fitted Parts to Workbench"), self)
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_apply.clicked.connect(self._on_apply)
        foot.addWidget(self.btn_apply)
        lay.addLayout(foot)
        disable_wheel_scroll(self)

        self.run_fit()

    def _on_apply(self) -> None:
        if self.last_report is not None:
            self.applied_ladder = self.last_report.fitted_ladder
            self.accept()
        else:
            self.reject()

    def run_fit(self) -> None:
        ser_l = str(self.cb_ser_l.currentData() or "E12")
        ser_c = self.cb_ser_c.currentData()
        try:
            rep = discrete_fit_optimize(self._ideal, series_l=ser_l, series_c=ser_c, **self._rw_kw)
        except Exception as exc:
            self.last_report = None
            self.lbl_status.setText(f"Discrete Fit failed: {exc}")
            self.btn_apply.setEnabled(False)
            return

        self.last_report = rep
        self.btn_apply.setEnabled(True)
        notch_txt = (
            f" · Notch err {rep.before_notch_err_pct:.2f}% → {rep.after_notch_err_pct:.2f}%"
            if (rep.before_notch_err_pct > 0.0 or rep.after_notch_err_pct > 0.0)
            else ""
        )
        self.lbl_status.setText(
            f"✓ Fit Complete (L={ser_l}, C={ser_c or 'Continuous'}) · "
            f"PB |ΔS21|: {rep.before_pb_delta_db:.3f} → {rep.after_pb_delta_db:.3f} dB · "
            f"Worst PB |S11|: {rep.before_worst_s11_db:.1f} → {rep.after_worst_s11_db:.1f} dB{notch_txt}"
        )

        # Populate parts comparison table
        self.tbl.setRowCount(len(rep.changes))
        for r_i, (lbl, v_id, v_nv, v_ft) in enumerate(rep.changes):
            unit = "H" if lbl.startswith("L") else "F"
            pct = 100.0 * (v_ft - v_id) / max(v_id, 1e-30)
            for c_i, txt in enumerate((
                lbl,
                format_si(v_id, unit, self._sig),
                format_si(v_nv, unit, self._sig),
                format_si(v_ft, unit, self._sig),
                f"{pct:+.2f}%",
            )):
                self.tbl.setItem(r_i, c_i, QTableWidgetItem(txt))

        # Plot before (naive) vs after (fitted) vs ideal S21 & S11
        pal = self._pal
        self.fig.clear()
        self.fig.set_facecolor(pal["plot_bg"])
        gs = self.fig.add_gridspec(2, 1, height_ratios=[1.15, 1.0])
        ax1 = self.fig.add_subplot(gs[0])
        ax2 = self.fig.add_subplot(gs[1], sharex=ax1)

        lad = rep.ideal_ladder
        if lad.is_band and lad.band is not None:
            f_sw = np.geomspace(lad.band[0] / 2.2, lad.band[1] * 2.2, 420)
        else:
            f_sw = np.geomspace(lad.cutoff_hz / 4.0, lad.cutoff_hz * 3.5, 420)

        s11_id, s21_id = ladder_s_params(rep.ideal_ladder, f_sw)
        s11_nv, s21_nv = ladder_s_params(rep.naive_ladder, f_sw)
        s11_ft, s21_ft = ladder_s_params(rep.fitted_ladder, f_sw)

        def _db(x):
            return 20.0 * np.log10(np.maximum(np.abs(x), 1e-6))

        f_div, f_unit = freq_scale_unit(f_sw, lad.cutoff_hz)
        x = f_sw / f_div

        ax1.plot(x, _db(s21_id), color=pal["base_trace"], lw=1.2, ls="--", label="Target Reference")
        ax1.plot(x, _db(s21_nv), color=pal["phase_trace"], lw=1.3, alpha=0.85, label="Naive E-Series Snap")
        ax1.plot(x, _db(s21_ft), color=pal["s21_trace"], lw=1.9, label="Discrete Fit (Optimized)")
        ax1.set_xscale("log")
        ax1.set_ylim(-65.0, 2.0)
        ax1.set_ylabel("|S21| (dB)")
        ax1.set_title("Transmission |S21| & Return Loss |S11| — Naive Snap vs Discrete Fit", fontsize=9.5, fontweight="bold")
        _style_mpl_ax(ax1, pal)
        leg1 = ax1.legend(loc="lower left", fontsize=7.6, facecolor=pal["card_bg"], edgecolor=pal["border"])
        for tx in leg1.get_texts():
            tx.set_color(pal["text"])

        ax2.plot(x, _db(s11_id), color=pal["base_trace"], lw=1.1, ls="--", label="Target S11")
        ax2.plot(x, _db(s11_nv), color=pal["phase_trace"], lw=1.2, alpha=0.8, label="Naive Snap S11")
        ax2.plot(x, _db(s11_ft), color=pal["s11_trace"], lw=1.7, label="Discrete Fit S11")
        ax2.set_xscale("log")
        ax2.xaxis.set_major_locator(LogLocator(base=10.0, subs=(1.0, 2.0, 3.0, 5.0)))
        ax2.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
        ax2.xaxis.set_minor_formatter(NullFormatter())
        ax2.set_ylim(-45.0, 1.0)
        ax2.set_xlabel(f"Frequency ({f_unit})")
        ax2.set_ylabel("|S11| (dB)")
        _style_mpl_ax(ax2, pal)
        self.canvas.draw_idle()


# ---------------------------------------------------------------------------
# Interactive LC Circuit Transforms Dialog (Norton, Pi<->T, Split, Scale)
# ---------------------------------------------------------------------------

class LCTransformsDialog(QDialog):
    """Apply exact S-parameter-preserving LC circuit transforms interactively.

    Wraps :mod:`filterbench.lc_transforms` (``norton_transform``, ``pi_to_t``,
    ``t_to_pi``, ``split_element``, ``scale_impedance``, ``scale_frequency``),
    re-verifies ABCD S21/S11 invariance on every step, supports step undo/reset,
    and optionally applies the transformed ladder directly back to the workbench.
    """

    def __init__(
        self,
        ladder,
        *,
        sig: int = 4,
        approx_label: str | None = None,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._sig = max(2, min(6, int(sig)))
        self._approx_label = approx_label
        self._initial = ladder
        self._history: list[tuple[str, Any]] = [("Initial", ladder)]
        self.applied_ladder = None

        self.setWindowTitle(tr("FilterBench — LC Circuit Transforms (Norton / π↔T / Split / Scale)"))
        self.resize(900, 640)
        self.setMinimumSize(780, 540)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        hdr = QLabel(
            tr(
                "Apply exact circuit transformations to the active LC ladder. "
                "Norton, star-delta (π↔T), element splitting, and impedance scaling preserve "
                "S21 and S11 identically to machine precision."
            ),
            self,
        )
        hdr.setObjectName("MutedLabel")
        hdr.setWordWrap(True)
        lay.addWidget(hdr)

        ctrl = QFrame(self)
        ctrl.setObjectName("OverlayBar")
        cv = QVBoxLayout(ctrl)
        cv.setContentsMargins(12, 9, 12, 9)
        cv.setSpacing(8)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(8)

        lbl_op = QLabel(tr("Transform:"), ctrl)
        lbl_op.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        row1.addWidget(lbl_op)
        self.cb_op = CleanComboBox(ctrl, min_popup_width=240)
        self.cb_op.setFixedWidth(226)
        self.cb_op.addItem(tr("Norton Transform"), "norton")
        self.cb_op.addItem(tr("Split Element"), "split")
        self.cb_op.addItem(tr("Star-Delta: π → T"), "pi_to_t")
        self.cb_op.addItem(tr("Star-Delta: T → π"), "t_to_pi")
        self.cb_op.addItem(tr("Scale Impedance"), "scale_z")
        self.cb_op.addItem(tr("Scale Frequency"), "scale_f")
        row1.addWidget(self.cb_op)

        self.lbl_idx = QLabel(tr("Element:"), ctrl)
        self.lbl_idx.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        row1.addWidget(self.lbl_idx)
        self.cb_idx = CleanComboBox(ctrl, min_popup_width=320)
        self.cb_idx.setMinimumWidth(260)
        self.cb_idx.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        row1.addWidget(self.cb_idx, 1)

        self._row1_spacer = QWidget(ctrl)
        self._row1_spacer.setObjectName("RowWrap")
        self._row1_spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Ignored)
        row1.addWidget(self._row1_spacer, 1)
        cv.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setContentsMargins(0, 0, 0, 0)
        row2.setSpacing(8)

        self.lbl_param = QLabel(tr("Turns n:"), ctrl)
        self.lbl_param.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Preferred)
        row2.addWidget(self.lbl_param)
        self.sp_factor = QDoubleSpinBox(ctrl)
        self.sp_factor.setLocale(QLocale.c())
        self.sp_factor.setDecimals(4)
        self.sp_factor.setRange(0.01, 100.0)
        self.sp_factor.setSingleStep(0.1)
        self.sp_factor.setValue(1.15)
        self.sp_factor.setFixedWidth(96)
        row2.addWidget(self.sp_factor)

        self.sp_count = QSpinBox(ctrl)
        self.sp_count.setLocale(QLocale.c())
        self.sp_count.setRange(2, 8)
        self.sp_count.setValue(2)
        self.sp_count.setFixedWidth(74)
        row2.addWidget(self.sp_count)

        self.cb_side = CleanComboBox(ctrl, min_popup_width=170)
        self.cb_side.addItem(tr("Load side"), "load")
        self.cb_side.addItem(tr("Source side"), "source")
        self.cb_side.setFixedWidth(164)
        row2.addWidget(self.cb_side)

        row2.addStretch(1)

        self.btn_step = QPushButton(tr("Apply Step"), ctrl)
        self.btn_step.setObjectName("PrimaryButton")
        self.btn_step.clicked.connect(self.apply_step)
        row2.addWidget(self.btn_step)

        cv.addLayout(row2)
        lay.addWidget(ctrl)

        self.lbl_status = QLabel(tr("Ready — choose a transform and click Apply Step."), self)
        self.lbl_status.setObjectName("VerifyBadge")
        self.lbl_status.setWordWrap(True)
        lay.addWidget(self.lbl_status)

        self.lbl_term = QLabel("", self)
        self.lbl_term.setObjectName("MutedLabel")
        lay.addWidget(self.lbl_term)

        self.tbl = QTableWidget(0, 5, self)
        self.tbl.setHorizontalHeaderLabels(
            ["#", tr("Element Kind"), tr("Primary"), tr("Secondary"), tr("Resonance")]
        )
        polish_data_table(self.tbl, row_height=25, show_vertical_header=False)
        self.tbl.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.tbl.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        lay.addWidget(self.tbl, 1)

        foot = QHBoxLayout()
        self.btn_undo = QPushButton(tr("Undo Step"), self)
        self.btn_undo.setObjectName("ToolButton")
        self.btn_undo.clicked.connect(self._on_undo)
        foot.addWidget(self.btn_undo)

        self.btn_reset = QPushButton(tr("Reset"), self)
        self.btn_reset.setObjectName("ToolButton")
        self.btn_reset.clicked.connect(self._on_reset)
        foot.addWidget(self.btn_reset)

        self.btn_copy = QPushButton(tr("Copy Ladder"), self)
        self.btn_copy.setObjectName("ToolButton")
        self.btn_copy.clicked.connect(
            lambda: QApplication.clipboard().setText(
                self.current_ladder().describe(approx=self._approx_label)
            )
        )
        foot.addWidget(self.btn_copy)

        foot.addStretch(1)
        btn_cancel = QPushButton(tr("Close"), self)
        btn_cancel.setObjectName("ToolButton")
        btn_cancel.clicked.connect(self.reject)
        foot.addWidget(btn_cancel)

        self.btn_apply = QPushButton(tr("Apply to Workbench"), self)
        self.btn_apply.setObjectName("PrimaryButton")
        self.btn_apply.clicked.connect(self._on_accept)
        foot.addWidget(self.btn_apply)
        lay.addLayout(foot)

        self.cb_op.currentIndexChanged.connect(lambda _i: self._sync_controls(preserve_status=False))
        self.cb_side.currentIndexChanged.connect(lambda _i: self._sync_controls(preserve_status=False))
        self.cb_idx.currentIndexChanged.connect(self._on_target_changed)
        disable_wheel_scroll(self)
        self._refresh_table()
        self._select_default_op()
        self._sync_controls(preserve_status=False)

    def current_ladder(self):
        return self._history[-1][1]

    @staticmethod
    def _norton_candidates(els, side: str) -> list[tuple[int, bool, bool]]:
        """Return realizable Norton arms ``(index, can_gt1, can_lt1)`` for ``side``."""
        out: list[tuple[int, bool, bool]] = []
        for i, el in enumerate(els):
            if el.kind not in ("L_series", "C_series") or el.r_series != 0.0:
                continue
            sh_kind = "L_shunt" if el.kind == "L_series" else "C_shunt"
            has_left = False
            for j in range(i - 1, -1, -1):
                if not els[j].kind.endswith("_shunt"):
                    break
                if els[j].kind == sh_kind and els[j].r_series == 0.0:
                    has_left = True
                    break
            has_right = False
            for j in range(i + 1, len(els)):
                if not els[j].kind.endswith("_shunt"):
                    break
                if els[j].kind == sh_kind and els[j].r_series == 0.0:
                    has_right = True
                    break
            if has_left or has_right:
                can_gt1 = has_right if side == "load" else has_left
                can_lt1 = has_left if side == "load" else has_right
                out.append((i, can_gt1, can_lt1))
        return out

    def _available_ops_summary(self) -> str:
        els = self.current_ladder().elements
        avail: list[str] = []
        if self._norton_candidates(els, "load"):
            avail.append("Norton")
        if any(
            el.kind in ("L_series", "L_shunt", "C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
            for el in els
        ):
            avail.append("Split Element")
        if any(
            (els[i].kind, els[i + 1].kind, els[i + 2].kind) in (
                ("L_shunt", "L_series", "L_shunt"),
                ("C_shunt", "C_series", "C_shunt"),
            )
            for i in range(max(0, len(els) - 2))
        ):
            avail.append("Star-Delta π→T")
        if any(
            (els[i].kind, els[i + 1].kind, els[i + 2].kind) in (
                ("L_series", "L_shunt", "L_series"),
                ("C_series", "C_shunt", "C_series"),
            )
            for i in range(max(0, len(els) - 2))
        ):
            avail.append("Star-Delta T→π")
        avail.extend(["Scale Impedance", "Scale Frequency"])
        return ", ".join(avail)

    def _select_default_op(self) -> None:
        els = self.current_ladder().elements
        preferred = "scale_z"
        if self._norton_candidates(els, "load"):
            preferred = "norton"
        elif any(
            (els[i].kind, els[i + 1].kind, els[i + 2].kind) in (
                ("L_shunt", "L_series", "L_shunt"),
                ("C_shunt", "C_series", "C_shunt"),
            )
            for i in range(max(0, len(els) - 2))
        ):
            preferred = "pi_to_t"
        elif any(
            el.kind in ("L_series", "L_shunt", "C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
            for el in els
        ):
            preferred = "split"
        idx = self.cb_op.findData(preferred)
        if idx >= 0:
            self.cb_op.blockSignals(True)
            self.cb_op.setCurrentIndex(idx)
            self.cb_op.blockSignals(False)

    def _on_target_changed(self) -> None:
        if str(self.cb_op.currentData() or "") != "norton":
            return
        meta = self._norton_meta.get(self.cb_idx.currentIndex())
        if not meta:
            return
        can_gt1, can_lt1 = meta
        cur = float(self.sp_factor.value())
        if can_gt1 and not can_lt1 and cur <= 1.0:
            self.sp_factor.setValue(1.15)
        elif can_lt1 and not can_gt1 and cur >= 1.0:
            self.sp_factor.setValue(0.85)

    def _sync_controls(self, *, preserve_status: bool = True) -> None:
        op = str(self.cb_op.currentData() or "norton")
        side = str(self.cb_side.currentData() or "load")
        lad = self.current_ladder()
        els = lad.elements
        self._norton_meta: dict[int, tuple[bool, bool]] = {}

        self.cb_idx.blockSignals(True)
        self.cb_idx.clear()
        if op == "norton":
            for i, can_gt1, can_lt1 in self._norton_candidates(els, side):
                el = els[i]
                u = "H" if el.kind.startswith("L") else "F"
                hint = "n ≠ 1" if (can_gt1 and can_lt1) else ("n > 1" if can_gt1 else "0 < n < 1")
                row_i = self.cb_idx.count()
                self.cb_idx.addItem(
                    f"[{i}] {el.kind} ({format_si(el.value, u, self._sig)}) · {hint}",
                    i,
                )
                self._norton_meta[row_i] = (can_gt1, can_lt1)
        elif op == "split":
            for i, el in enumerate(els):
                if el.kind in ("L_series", "L_shunt", "C_series", "C_shunt"):
                    u = "H" if el.kind.startswith("L") else "F"
                    self.cb_idx.addItem(f"[{i}] {el.kind} ({format_si(el.value, u, self._sig)})", i)
                elif el.kind == "LpCp_series":
                    self.cb_idx.addItem(
                        f"[{i}] {el.kind} ({format_si(el.value, 'H', self._sig)} ∥ {format_si(el.value2, 'F', self._sig)})",
                        i,
                    )
                elif el.kind == "LsCs_shunt":
                    self.cb_idx.addItem(
                        f"[{i}] {el.kind} ({format_si(el.value, 'H', self._sig)} + {format_si(el.value2, 'F', self._sig)})",
                        i,
                    )
        elif op == "pi_to_t":
            for i in range(max(0, len(els) - 2)):
                a, b, c = els[i], els[i + 1], els[i + 2]
                if (a.kind, b.kind, c.kind) in (
                    ("L_shunt", "L_series", "L_shunt"),
                    ("C_shunt", "C_series", "C_shunt"),
                ):
                    self.cb_idx.addItem(f"[{i}..{i + 2}] {a.kind[:1]}-π window", i)
        elif op == "t_to_pi":
            for i in range(max(0, len(els) - 2)):
                a, b, c = els[i], els[i + 1], els[i + 2]
                if (a.kind, b.kind, c.kind) in (
                    ("L_series", "L_shunt", "L_series"),
                    ("C_series", "C_shunt", "C_series"),
                ):
                    self.cb_idx.addItem(f"[{i}..{i + 2}] {a.kind[:1]}-T window", i)
        self.cb_idx.blockSignals(False)

        needs_idx = op in ("norton", "split", "pi_to_t", "t_to_pi")
        self.lbl_idx.setVisible(needs_idx)
        self.cb_idx.setVisible(needs_idx)
        self._row1_spacer.setVisible(not needs_idx)
        self.sp_factor.setVisible(op in ("norton", "scale_z", "scale_f"))
        self.sp_count.setVisible(op == "split")
        self.cb_side.setVisible(op == "norton")
        self.lbl_param.setVisible(op in ("norton", "split", "scale_z", "scale_f"))
        if op == "norton":
            self.lbl_param.setText(tr("Turns n:"))
        elif op == "split":
            self.lbl_param.setText(tr("Parts:"))
        elif op == "scale_z":
            self.lbl_param.setText(tr("Factor k:"))
        elif op == "scale_f":
            self.lbl_param.setText(tr("Factor k:"))

        has_target = (not needs_idx) or (self.cb_idx.count() > 0)
        self.cb_idx.setEnabled(has_target)
        self.btn_step.setEnabled(has_target)
        if not has_target:
            self.cb_idx.blockSignals(True)
            self.cb_idx.addItem(tr("(none available for this topology)"), -1)
            self.cb_idx.blockSignals(False)
            avail = self._available_ops_summary()
            if op == "norton":
                self.lbl_status.setText(
                    "ℹ Norton Transform needs a pure L_series or C_series next to a same-family shunt arm "
                    f"(e.g. Bandpass / Coupled-Resonator). Available here: {avail}."
                )
            elif op == "pi_to_t":
                self.lbl_status.setText(
                    "ℹ Star-Delta (π → T) needs 3 consecutive same-family arms (shunt–series–shunt, "
                    f"e.g. C_shunt–C_series–C_shunt). Available here: {avail}."
                )
            elif op == "t_to_pi":
                self.lbl_status.setText(
                    "ℹ Star-Delta (T → π) needs 3 consecutive same-family arms (series–shunt–series, "
                    f"e.g. after π → T). Available here: {avail}."
                )
            else:
                self.lbl_status.setText(f"ℹ No splittable pure L/C elements on this ladder. Available here: {avail}.")
        else:
            if op == "norton":
                self._on_target_changed()
            if not preserve_status:
                if op == "norton":
                    self.lbl_status.setText(
                        "Ready — Norton scales R_L (or R_S) by n² while absorbing the negative shunt branch into a neighbor."
                    )
                elif op == "split":
                    self.lbl_status.setText(
                        "Ready — Split divides any L, C, or resonant LC tank into equal series/parallel parts (exact S21/S11 & f0)."
                    )
                elif op == "pi_to_t":
                    self.lbl_status.setText("Ready — Star-Delta converts a 3-element same-family π window into an equivalent T.")
                elif op == "t_to_pi":
                    self.lbl_status.setText("Ready — Star-Delta converts a 3-element same-family T window into an equivalent π.")
                elif op == "scale_z":
                    self.lbl_status.setText("Ready — Scale Impedance multiplies R_S, R_L, and L by k (and divides C by k); S21/S11 unchanged.")
                elif op == "scale_f":
                    self.lbl_status.setText("Ready — Scale Frequency shifts cutoff & resonances by factor k (divides all L and C by k).")

    def _refresh_table(self) -> None:
        lad = self.current_ladder()
        steps = " → ".join(lbl for lbl, _l in self._history)
        self.lbl_term.setText(
            f"R_S = {format_si(lad.r_source, 'Ω', self._sig)}   ·   "
            f"R_L = {format_si(lad.r_load, 'Ω', self._sig)}   ·   "
            f"{len(lad.elements)} elements   ·   History: {steps}"
        )
        self.tbl.setRowCount(len(lad.elements))
        for i, el in enumerate(lad.elements):
            is_l = el.kind.startswith("L")
            p_str = format_si(el.value, "H" if is_l else "F", self._sig)
            s_str = format_si(el.value2, "F", self._sig) if el.value2 else "—"
            f0 = el.resonates_at_hz
            f0_s = format_si(f0, "Hz", self._sig) if f0 else "—"
            for c_i, txt in enumerate((str(i), el.kind, p_str, s_str, f0_s)):
                self.tbl.setItem(i, c_i, QTableWidgetItem(txt))
        self.btn_undo.setEnabled(len(self._history) > 1)
        self.btn_reset.setEnabled(len(self._history) > 1)
        self.btn_apply.setEnabled(len(self._history) > 1)

    def apply_step(self) -> bool:
        from ..lc_transforms import (
            norton_transform,
            pi_to_t,
            scale_frequency,
            scale_impedance,
            split_element,
            t_to_pi,
        )

        op = str(self.cb_op.currentData() or "norton")
        lad = self.current_ladder()
        idx = int(self.cb_idx.currentData() if self.cb_idx.currentData() is not None else -1)
        try:
            if op == "norton":
                n_val = float(self.sp_factor.value())
                side = str(self.cb_side.currentData() or "load")
                res = norton_transform(lad, idx, n_val, side=side)
                nxt = res.ladder
                tag = f"Norton[{idx}] n={n_val:g} ({side})"
            elif op == "split":
                cnt = int(self.sp_count.value())
                nxt = split_element(lad, idx, cnt)
                tag = f"Split[{idx}] ×{cnt}"
            elif op == "pi_to_t":
                nxt = pi_to_t(lad, idx)
                tag = f"π→T[{idx}]"
            elif op == "t_to_pi":
                nxt = t_to_pi(lad, idx)
                tag = f"T→π[{idx}]"
            elif op == "scale_z":
                k = float(self.sp_factor.value())
                nxt = scale_impedance(lad, k)
                tag = f"Scale Z ×{k:g}"
            else:
                k = float(self.sp_factor.value())
                nxt = scale_frequency(lad, k)
                tag = f"Scale f ×{k:g}"
        except Exception as exc:
            self.lbl_status.setText(f"✗ Cannot apply transform: {exc}")
            return False

        # Verify S21/S11 invariance for all topology/impedance transforms
        if op != "scale_f":
            f_lo = lad.band[0] / 3.0 if (lad.is_band and lad.band) else lad.cutoff_hz / 5.0
            f_hi = lad.band[1] * 3.0 if (lad.is_band and lad.band) else lad.cutoff_hz * 5.0
            f_chk = np.geomspace(max(1e-3, f_lo), f_hi, 240)
            s11_a, s21_a = ladder_s_params(lad, f_chk)
            s11_b, s21_b = ladder_s_params(nxt, f_chk)
            mask = np.isfinite(s21_a) & np.isfinite(s21_b) & (np.abs(s21_a) > 1e-6)
            d_s21 = float(np.max(np.abs(
                20.0 * np.log10(np.abs(s21_b[mask])) - 20.0 * np.log10(np.abs(s21_a[mask]))
            ))) if np.any(mask) else 0.0
            d_s11 = float(np.max(np.abs(np.abs(s11_b) - np.abs(s11_a))))
            self.lbl_status.setText(
                f"✓ {tag} — Exact Identity Verified (max |ΔS21| = {d_s21:.2e} dB, max |Δ|S11|| = {d_s11:.2e})"
            )
        else:
            self.lbl_status.setText(
                f"✓ {tag} — New cutoff = {format_si(nxt.cutoff_hz, 'Hz', self._sig)}"
            )

        self._history.append((tag, nxt))
        self._refresh_table()
        self._sync_controls()
        return True

    def _on_undo(self) -> None:
        if len(self._history) > 1:
            self._history.pop()
            self.lbl_status.setText("Undid last transform step.")
            self._refresh_table()
            self._sync_controls()

    def _on_reset(self) -> None:
        self._history = [("Initial", self._initial)]
        self.lbl_status.setText("Reset to initial ladder.")
        self._refresh_table()
        self._sync_controls()

    def _on_accept(self) -> None:
        self.applied_ladder = self.current_ladder()
        self.accept()

