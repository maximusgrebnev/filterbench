"""Xcode 26/27-style Settings dialog for FilterBench.

Matches modern macOS / Xcode grouped-card Settings UI:
  • Section headers above rounded cards with 1px hairline dividers
  • Primary title + subtle muted description on the left
  • iOS pill ToggleSwitch controls and clean borderless up/down chevron selectors on the right
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..settings import VALID_LANGUAGES, AppSettings, default_settings
from .controls import CleanComboBox, ToggleSwitch, disable_wheel_scroll
from .i18n import LANGUAGE_LABELS, get_language, set_language, tr
from .theme import DARK_PALETTE, THEME_ORDER, THEMES, build_qss


class SettingsDialog(QDialog):
    """Modern Xcode-style grouped Settings dialog with live apply."""

    settings_changed = Signal(object)

    def __init__(
        self,
        settings: AppSettings,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._loading = False
        self._switches: list[ToggleSwitch] = []
        self._section_labels: list[tuple[QLabel, str]] = []
        self._row_labels: list[tuple[QLabel, str]] = []
        self._combo_specs: list[tuple[CleanComboBox, list[tuple[str, Any]], bool]] = []

        self.setWindowTitle(tr("FilterBench Settings"))
        self.resize(620, 720)
        self.setMinimumSize(540, 540)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        inner = QWidget(scroll)
        inner.setObjectName("SidebarInner")
        self._body = QVBoxLayout(inner)
        self._body.setContentsMargins(2, 2, 10, 6)
        self._body.setSpacing(14)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # ---- Section 1: Appearance & Workspace ----
        self.cb_language = self._make_combo(
            [(LANGUAGE_LABELS[k], k) for k in VALID_LANGUAGES],
            translate=False,
        )
        self.cb_theme = self._make_combo(
            [(THEMES[k]["label"], k) for k in THEME_ORDER]
        )
        self.cb_layout = self._make_combo([
            ("Split (Circuit | Charts)", "side_by_side"),
            ("Stacked (Circuit / Charts)", "stacked"),
            ("Circuit Full", "circuit_only"),
            ("Charts Full", "charts_only"),
        ])
        self.sw_left_pane = self._make_switch()
        self.sw_right_pane = self._make_switch()
        self._add_section("Appearance & Workspace", [
            (
                "Interface Language",
                "Switch UI, Context Help, and Documentation between English and Russian. Preset names, units, E-series, and filenames remain in English.",
                self.cb_language,
            ),
            ("Color Theme", "Switch between Xcode Midnight Dark, Dark Gray, Clean Light, and Light Gray.", self.cb_theme),
            ("Default Panel Layout", "Preferred arrangement for Circuit Schematic/BOM/Logs and Analysis Charts.", self.cb_layout),
            ("Show Left Inspector on Startup", "Keep the filter specification & real-world parts sidebar open.", self.sw_left_pane),
            ("Show Right Context Help on Startup", "Display live hover/focus engineering reference beside the workbench.", self.sw_right_pane),
        ])

        # ---- Section 2: Synthesis & Real-World Defaults ----
        self.cb_default_r0 = self._make_combo([
            ("50 Ω (RF Standard)", 50.0),
            ("75 Ω (Video / CATV)", 75.0),
            ("600 Ω (Audio / Telecom)", 600.0),
            ("1 kΩ (High-Z)", 1000.0),
        ])
        self.cb_display_digits = self._make_combo([
            ("3 Significant Digits (Compact)", 3),
            ("4 Significant Digits (Default)", 4),
            ("5 Significant Digits (High Precision)", 5),
        ])
        self.sw_const_q = self._make_switch()
        self.sw_auto_synth = self._make_switch()
        self._add_section("Synthesis & Real-World Parts", [
            ("Default Reference Impedance R0", "Starting termination impedance when creating a New Project.", self.cb_default_r0),
            ("Component Value Display Precision", "Number of significant digits shown on Schematic, BOM, and exported PDF reports.", self.cb_display_digits),
            ("Constant-Q RF Loss Model by Default", "Use frequency-dependent R_L(ω)=ωL/Q_L and G_C(ω)=ωC/Q_C instead of fixed-f0 ESR.", self.sw_const_q),
            ("Auto-Synthesize on Parameter Change", "Immediately re-synthesize schematic, BOM, and charts while editing controls instead of waiting for ▶.", self.sw_auto_synth),
        ])

        # ---- Section 3: Charts & Filter Ringing ----
        self.cb_bode_view = self._make_combo([
            ("All (Stacked Split)", "all"),
            ("Magnitude Full-Pane", "mag"),
            ("Phase Full-Pane", "phase"),
            ("Group Delay Full-Pane", "gd"),
        ])
        self.sw_points = self._make_switch()
        self.sw_base = self._make_switch()
        self.cb_ring_band = self._make_combo([
            ("±1% of Peak (Strict)", 0.01),
            ("±2% of Peak (Standard)", 0.02),
            ("±5% of Peak (Fast)", 0.05),
        ])
        self._add_section("Charts & Filter Ringing", [
            ("Default Bode View", "Show Magnitude, Phase, and Group Delay together or expand a single plot.", self.cb_bode_view),
            ("Show Derived Special Points", "Annotate fc, tank/zero notches, deepest S11 match, best VSWR, and ringing lobes.", self.sw_points),
            ("Show Ideal Base Curve Overlay", "Compare lossy/E-series real-world ladders against the ideal prototype response.", self.sw_base),
            ("Filter Ringing Settling Band", "Tolerance band around zero used to measure impulse ringing decay time and cycles.", self.cb_ring_band),
        ])

        # ---- Section 4: Projects, Exports & Filenames ----
        self.sw_auto_save = self._make_switch()
        self.sw_timestamp = self._make_switch()
        self.cb_spice_grid = self._make_combo([
            ("4,001 Points (Production Gate)", 4001),
            ("1,001 Points (Fast Preview)", 1001),
        ])
        self._add_section("Projects, Exports & Filenames", [
            (
                "Auto-Save Project After First Save",
                "Automatically save workspace edits to your .fbench.json file once a project has been saved somewhere or opened. Brand-new unsaved projects are never written automatically.",
                self.sw_auto_save,
            ),
            ("Append Date & Time to Export Filenames", "Automatically stamp _YYYYMMDD_HHMMSS onto default .pdf, .cir, .s2p, .csv, .svg, .png, and project files.", self.sw_timestamp),
            ("Active SPICE Simulation Verification Grid", "Frequency sweep resolution used by the built-in MNA AC verifier before shipping .cir files.", self.cb_spice_grid),
        ])

        self._body.addStretch(1)

        # Bottom action bar
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.btn_reset = QPushButton("Reset to Defaults", self)
        self.btn_reset.setObjectName("ToolButton")
        self.btn_reset.clicked.connect(self._on_reset)
        foot.addWidget(self.btn_reset)
        foot.addStretch(1)
        self.btn_done = QPushButton("Done", self)
        self.btn_done.setObjectName("PrimaryButton")
        self.btn_done.setDefault(True)
        self.btn_done.clicked.connect(self.accept)
        foot.addWidget(self.btn_done)
        outer.addLayout(foot)

        self.apply_palette(self._pal)
        self.load_from_settings(settings)
        self.retranslate_ui()

        # Wire live change signals
        for cb in (self.cb_language, self.cb_theme, self.cb_layout, self.cb_default_r0, self.cb_display_digits, self.cb_bode_view, self.cb_ring_band, self.cb_spice_grid):
            cb.currentIndexChanged.connect(self._emit_changed)
        for sw in self._switches:
            sw.toggled.connect(self._emit_changed)
        disable_wheel_scroll(self)

    def _make_combo(
        self, items: list[tuple[str, Any]], *, translate: bool = True
    ) -> CleanComboBox:
        cb = CleanComboBox(self)
        cb.setObjectName("SettingsCombo")
        for lbl, val in items:
            cb.addItem(tr(lbl) if translate else lbl, val)
        self._combo_specs.append((cb, list(items), translate))
        return cb

    def _make_switch(self) -> ToggleSwitch:
        sw = ToggleSwitch("", self, palette=self._pal, compact=False)
        self._switches.append(sw)
        return sw

    def _add_section(self, title: str, rows: list[tuple[str, str, QWidget]]) -> None:
        sec_lbl = QLabel(tr(title), self)
        sec_lbl.setObjectName("SettingsSectionTitle")
        self._section_labels.append((sec_lbl, title))
        self._body.addWidget(sec_lbl)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        clay = QVBoxLayout(card)
        clay.setContentsMargins(14, 6, 14, 6)
        clay.setSpacing(0)

        for idx, (name, desc, control) in enumerate(rows):
            if idx > 0:
                div = QFrame(card)
                div.setObjectName("SettingsDivider")
                clay.addWidget(div)

            row_w = QWidget(card)
            row_w.setObjectName("RowWrap")
            rlay = QHBoxLayout(row_w)
            rlay.setContentsMargins(0, 9, 0, 9)
            rlay.setSpacing(14)

            txt_col = QVBoxLayout()
            txt_col.setContentsMargins(0, 0, 0, 0)
            txt_col.setSpacing(2)
            lbl_t = QLabel(tr(name), row_w)
            lbl_t.setObjectName("SettingsTitle")
            self._row_labels.append((lbl_t, name))
            txt_col.addWidget(lbl_t)
            if desc:
                lbl_d = QLabel(tr(desc), row_w)
                lbl_d.setObjectName("SettingsDesc")
                lbl_d.setWordWrap(True)
                self._row_labels.append((lbl_d, desc))
                txt_col.addWidget(lbl_d)

            rlay.addLayout(txt_col, 1)
            rlay.addWidget(control, 0, Qt.AlignRight | Qt.AlignVCenter)
            clay.addWidget(row_w)

        self._body.addWidget(card)

    def retranslate_ui(self, lang: str | None = None) -> None:
        """Retranslate all SettingsDialog labels, combo items, and buttons live."""
        active = get_language() if lang is None else lang
        self.setWindowTitle(tr("FilterBench Settings", active))
        for lbl, key in self._section_labels:
            lbl.setText(tr(key, active))
        for lbl, key in self._row_labels:
            lbl.setText(tr(key, active))
        for cb, items, do_tr in self._combo_specs:
            if not do_tr:
                continue
            cb.blockSignals(True)
            try:
                cur_val = cb.currentData()
                for idx, (raw_lbl, _val) in enumerate(items):
                    if idx < cb.count():
                        cb.setItemText(idx, tr(raw_lbl, active))
                pos = cb.findData(cur_val)
                if pos >= 0:
                    cb.setCurrentIndex(pos)
            finally:
                cb.blockSignals(False)
        self.btn_reset.setText(tr("Reset to Defaults", active))
        self.btn_done.setText(tr("Done", active))

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        for sw in self._switches:
            sw.set_palette(palette)

    def load_from_settings(self, s: AppSettings) -> None:
        self._loading = True
        self._last_export_dir = str(s.last_export_dir or "")
        try:
            for cb, val in (
                (self.cb_language, s.language),
                (self.cb_theme, s.theme),
                (self.cb_layout, s.default_layout),
                (self.cb_default_r0, s.default_r0),
                (self.cb_display_digits, s.display_digits),
                (self.cb_bode_view, s.default_bode_view),
                (self.cb_ring_band, s.ringing_settle_band),
                (self.cb_spice_grid, s.spice_verify_points),
            ):
                idx = cb.findData(val)
                if idx >= 0:
                    cb.setCurrentIndex(idx)
            self.sw_left_pane.setChecked(s.show_left_pane)
            self.sw_right_pane.setChecked(s.show_right_pane)
            self.sw_const_q.setChecked(s.constant_q_default)
            self.sw_auto_synth.setChecked(s.auto_synthesize)
            self.sw_points.setChecked(s.show_derived_points)
            self.sw_base.setChecked(s.show_base_overlay)
            self.sw_auto_save.setChecked(s.auto_save_project)
            self.sw_timestamp.setChecked(s.timestamp_filenames)
        finally:
            self._loading = False
        self.retranslate_ui(s.language)

    def current_settings(self) -> AppSettings:
        return AppSettings(
            language=str(self.cb_language.currentData() or "en"),
            theme=str(self.cb_theme.currentData()),
            default_layout=str(self.cb_layout.currentData()),
            show_left_pane=bool(self.sw_left_pane.isChecked()),
            show_right_pane=bool(self.sw_right_pane.isChecked()),
            default_r0=float(self.cb_default_r0.currentData()),
            constant_q_default=bool(self.sw_const_q.isChecked()),
            auto_synthesize=bool(self.sw_auto_synth.isChecked()),
            display_digits=int(self.cb_display_digits.currentData()),
            default_bode_view=str(self.cb_bode_view.currentData()),
            show_derived_points=bool(self.sw_points.isChecked()),
            show_base_overlay=bool(self.sw_base.isChecked()),
            ringing_settle_band=float(self.cb_ring_band.currentData()),
            auto_save_project=bool(self.sw_auto_save.isChecked()),
            timestamp_filenames=bool(self.sw_timestamp.isChecked()),
            spice_verify_points=int(self.cb_spice_grid.currentData()),
            last_export_dir=str(getattr(self, "_last_export_dir", "") or ""),
        ).normalized()

    def _emit_changed(self) -> None:
        if self._loading:
            return
        cur = self.current_settings()
        if cur.language != get_language():
            set_language(cur.language)
            self.retranslate_ui(cur.language)
        self.settings_changed.emit(cur)

    def _on_reset(self) -> None:
        self.load_from_settings(default_settings())
        self._emit_changed()
