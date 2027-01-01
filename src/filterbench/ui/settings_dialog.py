"""Grouped-card Settings dialog for FilterBench.

Features EMFieldBench-grade grouped-card Preferences UI:
  • Section headers above rounded cards with 1px hairline dividers
  • Primary title + subtle muted description on the left
  • Appearance section with Base Theme, 8 calibrated Color Schemes (2× HiDPI
    dual-dot swatches), custom Accent / Text / Muted color pickers + live
    preview bar, and macOS non-closing QColorDialog guard
  • Pill ToggleSwitch controls and clean borderless up/down chevron selectors
"""
from __future__ import annotations

import contextlib
import re
import shlex
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from PySide6.QtCore import QRectF, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QColor, QDesktopServices, QFont, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QColorDialog,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..ai.config import (
    EXAMPLE_MODELS_CONFIG_JSON,
    default_opencode_config_paths,
    import_models_json,
    parse_opencode_config,
    resolve_mcp_command,
)
from ..ai.mcp_install import (
    MCP_HARNESS_SPECS,
    build_harness_mcp_snippet,
    inspect_all_mcp_harnesses,
    install_mcp_harness,
    remove_mcp_harness,
)
from ..settings import (
    DEFAULT_AI_MAX_STEPS,
    MAX_AI_MAX_STEPS,
    VALID_LANGUAGES,
    AppSettings,
    default_ai_permissions,
    default_ai_workspace_dir,
    default_settings,
    normalize_ai_effort,
    normalize_ai_permissions,
    normalize_color_scheme,
    normalize_hex_color,
)
from .controls import CleanComboBox, ToggleSwitch, disable_wheel_scroll
from .i18n import LANGUAGE_LABELS, get_language, set_language, tr, tr_fmt
from .theme import (
    COLOR_SCHEME_LABELS,
    COLOR_SCHEME_ORDER,
    COLOR_SCHEMES,
    DARK_PALETTE,
    MONO_FONT_FAMILY,
    THEME_ORDER,
    THEMES,
    _contrast_fg,
    build_qss,
    get_palette,
    resolve_palette,
)


def _shorten_path(path_str: str) -> str:
    """Replace the user's home prefix with '~' for compact Settings display."""
    if not path_str:
        return ""
    try:
        home = str(Path.home())
    except Exception:
        return path_str
    if path_str == home:
        return "~"
    if path_str.startswith(home + "/") or path_str.startswith(home + "\\"):
        return "~" + path_str[len(home):]
    return path_str


def _make_color_swatch_icon(
    hex_color: str, border_hex: str, size: int = 12
) -> QIcon:
    """Crisp 2x HiDPI rounded color swatch icon for Settings color pickers."""
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setBrush(QColor(hex_color))
    p.setPen(QPen(QColor(border_hex), 1.0))
    p.drawRoundedRect(QRectF(1.0, 1.0, size - 2.0, size - 2.0), 3.2, 3.2)
    p.end()
    return QIcon(pm)


def _make_scheme_swatch_icon(
    accent_hex: str, text_hex: str, border_hex: str
) -> QIcon:
    """Crisp 2x HiDPI dual-dot icon previewing (accent, text) of a Color Scheme."""
    dpr = 2
    w, h = 24, 12
    pm = QPixmap(w * dpr, h * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    pen = QPen(QColor(border_hex), 0.9)
    p.setPen(pen)
    p.setBrush(QColor(accent_hex))
    p.drawEllipse(QRectF(1.0, 1.0, 10.0, 10.0))
    p.setBrush(QColor(text_hex))
    p.drawEllipse(QRectF(13.0, 1.0, 10.0, 10.0))
    p.end()
    return QIcon(pm)


class SettingsDialog(QDialog):
    """Modern grouped-card Settings dialog with live apply and Appearance customization."""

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
        self._custom_accent_color = normalize_hex_color(
            getattr(settings, "accent_color", "")
        )
        self._custom_text_color = normalize_hex_color(
            getattr(settings, "text_color", "")
        )
        self._custom_muted_color = normalize_hex_color(
            getattr(settings, "muted_text_color", "")
        )
        self._browsing_child: bool = False
        self._suppress_stray_reject: bool = False
        self._explicit_close: bool = False
        self._ai_active_model: str = str(getattr(settings, "ai_active_model", "") or "")
        self._ai_json_timer = QTimer(self)
        self._ai_json_timer.setSingleShot(True)
        self._ai_json_timer.setInterval(300)
        self._ai_json_timer.timeout.connect(self._on_ai_json_debounced)

        self.setWindowTitle(tr("FilterBench Settings"))
        self.resize(740, 760)
        self.setMinimumSize(620, 560)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 16, 18, 14)
        outer.setSpacing(12)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.NoFrame)
        self._scroll = scroll
        inner = QWidget(scroll)
        inner.setObjectName("SidebarInner")
        self._body = QVBoxLayout(inner)
        self._body.setContentsMargins(2, 2, 10, 6)
        self._body.setSpacing(14)
        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        # ---- Section 1: Appearance ----
        self.cb_language = self._make_combo(
            [(LANGUAGE_LABELS[k], k) for k in VALID_LANGUAGES],
            translate=False,
        )
        self.cb_theme = self._make_combo(
            [(THEMES[k]["label"], k) for k in THEME_ORDER]
        )
        self.cb_color_scheme = self._make_combo(
            [(COLOR_SCHEME_LABELS[k], k) for k in COLOR_SCHEME_ORDER]
        )
        self.cb_color_scheme.setIconSize(QSize(24, 12))
        self.cb_color_scheme.setMinimumWidth(220)
        custom_colors_ctrl = self._make_custom_colors_control()

        self._add_section("Appearance", [
            (
                "Interface Language",
                "Switch UI, Context Help, and Documentation between English and Russian. Preset names, units, E-series, and filenames remain in English.",
                self.cb_language,
            ),
            ("Color Theme", "Switch between Dark, Dark Gray, Sodium Vapor, Light, and Light Gray.", self.cb_theme),
            (
                "Color Scheme",
                "Calibrated UI control and text palettes — including muted, non-vivid blues (Steel, Soft Cobalt) and studio neutrals.",
                self.cb_color_scheme,
            ),
            (
                "UI Controls & Text Colors",
                "Fine-tune accent color (buttons, toggles, active indicators) plus primary and secondary text colors.",
                custom_colors_ctrl,
            ),
        ])

        # ---- Section 2: Workspace & Panels ----
        self.cb_layout = self._make_combo([
            ("Split (Circuit | Charts)", "side_by_side"),
            ("Stacked (Circuit / Charts)", "stacked"),
            ("Circuit Full", "circuit_only"),
            ("Charts Full", "charts_only"),
        ])
        self.sw_left_pane = self._make_switch()
        self.sw_right_pane = self._make_switch()
        self.cb_right_panel_mode = self._make_combo([
            ("Context Help", "help"),
            ("AI Copilot", "copilot"),
        ])
        self._add_section("Workspace & Panels", [
            ("Default Panel Layout", "Preferred arrangement for Circuit Schematic/BOM/Logs and Analysis Charts.", self.cb_layout),
            ("Show Left Inspector on Startup", "Keep the filter specification & real-world parts sidebar open.", self.sw_left_pane),
            ("Show Right Sidebar on Startup", "Display the right sidebar (AI Copilot / Context Help) beside the workbench.", self.sw_right_pane),
            ("Default Right Sidebar Tab", "Choose whether the right sidebar opens to Context Help or AI Copilot.", self.cb_right_panel_mode),
        ])

        # ---- Section 3: Synthesis & Real-World Defaults ----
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

        # ---- Section 4: Charts & Filter Ringing ----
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

        # ---- Section 5: Projects, Exports & Filenames ----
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

        # ---- Section 6: AI Copilot & MCP Connector ----
        self._build_ai_section()

        self._body.addStretch(1)

        # Bottom action bar
        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.btn_reset = QPushButton("Reset to Defaults", self)
        self.btn_reset.setObjectName("ToolButton")
        self.btn_reset.setAutoDefault(False)
        self.btn_reset.clicked.connect(self._on_reset)
        foot.addWidget(self.btn_reset)
        foot.addStretch(1)
        self.btn_done = QPushButton("Done", self)
        self.btn_done.setObjectName("PrimaryButton")
        self.btn_done.setAutoDefault(False)
        self.btn_done.setDefault(False)
        self.btn_done.clicked.connect(self.accept)
        foot.addWidget(self.btn_done)
        outer.addLayout(foot)

        self.apply_palette(self._pal)
        self.load_from_settings(settings)
        self.retranslate_ui()

        # Wire live change signals
        for cb in (
            self.cb_language,
            self.cb_layout,
            self.cb_right_panel_mode,
            self.cb_default_r0,
            self.cb_display_digits,
            self.cb_bode_view,
            self.cb_ring_band,
            self.cb_spice_grid,
        ):
            cb.currentIndexChanged.connect(self._emit_changed)
        self.cb_theme.currentIndexChanged.connect(self._on_theme_changed)
        self.cb_color_scheme.currentIndexChanged.connect(self._on_color_scheme_changed)
        self.sp_ai_max_steps.valueChanged.connect(self._emit_changed)
        self.ed_opencode_json.textChanged.connect(self._on_ai_json_text_changed)
        for sw in self._switches:
            sw.toggled.connect(self._emit_changed)
        disable_wheel_scroll(self)

    def _make_combo(
        self, items: list[tuple[str, Any]], *, translate: bool = True
    ) -> CleanComboBox:
        cb = CleanComboBox(self, align_right=True)
        cb.setObjectName("SettingsCombo")
        cb.setSizeAdjustPolicy(CleanComboBox.AdjustToContents)
        for lbl, val in items:
            cb.addItem(tr(lbl) if translate else lbl, val)
        self._combo_specs.append((cb, list(items), translate))
        return cb

    def _make_switch(self) -> ToggleSwitch:
        sw = ToggleSwitch("", self, palette=self._pal, compact=False)
        self._switches.append(sw)
        return sw

    def _make_custom_colors_control(self) -> QWidget:
        wrap = QWidget(self)
        wrap.setObjectName("RowWrap")
        vlay = QVBoxLayout(wrap)
        vlay.setContentsMargins(0, 0, 0, 0)
        vlay.setSpacing(6)

        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        def _make_swatch_btn(role: str) -> QPushButton:
            b = QPushButton("", wrap)
            b.setObjectName("PaneActionButton")
            b.setFixedHeight(28)
            b.setIconSize(QSize(12, 12))
            b.setAutoDefault(False)
            b.setCursor(Qt.PointingHandCursor)
            b.clicked.connect(lambda _=False, r=role: self._pick_custom_color(r))
            return b

        self.btn_accent_color = _make_swatch_btn("accent")
        self.btn_text_color = _make_swatch_btn("text")
        self.btn_muted_color = _make_swatch_btn("muted")
        self.btn_reset_colors = QPushButton("", wrap)
        self.btn_reset_colors.setObjectName("PaneActionButton")
        self.btn_reset_colors.setFixedHeight(28)
        self.btn_reset_colors.setAutoDefault(False)
        self.btn_reset_colors.setCursor(Qt.PointingHandCursor)
        self.btn_reset_colors.clicked.connect(self._reset_custom_colors)

        row.addWidget(self.btn_accent_color)
        row.addWidget(self.btn_text_color)
        row.addWidget(self.btn_muted_color)
        row.addWidget(self.btn_reset_colors)
        vlay.addLayout(row)

        self._color_preview_bar = QFrame(wrap)
        self._color_preview_bar.setObjectName("AppearancePreviewBar")
        play = QHBoxLayout(self._color_preview_bar)
        play.setContentsMargins(8, 4, 8, 4)
        play.setSpacing(10)
        self._lbl_prev_pill = QLabel("", self._color_preview_bar)
        self._lbl_prev_text = QLabel("", self._color_preview_bar)
        self._lbl_prev_muted = QLabel("", self._color_preview_bar)
        play.addWidget(self._lbl_prev_pill, 0)
        play.addWidget(self._lbl_prev_text, 0)
        play.addWidget(self._lbl_prev_muted, 0)
        play.addStretch(1)
        vlay.addWidget(self._color_preview_bar)
        return wrap

    # ---- macOS non-closing QColorDialog lifecycle guards ----

    def _restore_window_focus(self) -> None:
        if not self.isVisible():
            self.show()
        if self.isMinimized():
            self.showNormal()
        self.raise_()
        self.activateWindow()

    def _restore_after_child_dialog(self) -> None:
        if self._explicit_close:
            return
        self._restore_window_focus()

    def _clear_stray_reject_guard(self) -> None:
        self._suppress_stray_reject = False

    def _raise_if_visible(self) -> None:
        if self.isVisible() and not self._explicit_close:
            self.raise_()
            self.activateWindow()

    def showEvent(self, event) -> None:
        self._explicit_close = False
        super().showEvent(event)

    def accept(self) -> None:
        self._explicit_close = True
        self._suppress_stray_reject = False
        super().accept()

    def reject(self) -> None:
        if self._browsing_child or self._suppress_stray_reject:
            return
        self._explicit_close = True
        super().reject()

    def done(self, result: int) -> None:
        if self._browsing_child or (
            self._suppress_stray_reject and result == int(QDialog.Rejected)
        ):
            return
        self._explicit_close = True
        super().done(result)

    def closeEvent(self, event) -> None:
        if self._browsing_child:
            event.ignore()
            return
        self._explicit_close = True
        super().closeEvent(event)

    # ---- Appearance handlers ----

    def _on_theme_changed(self) -> None:
        if self._loading:
            return
        theme_key = str(self.cb_theme.currentData() or "dark")
        is_dark = bool(get_palette(theme_key).get("is_dark", True))
        # Auto-clear text overrides that would become illegible on the opposite polarity
        if self._custom_text_color:
            is_light_ink = _contrast_fg(self._custom_text_color) == "#14161A"
            if is_dark != is_light_ink:
                self._custom_text_color = ""
        if self._custom_muted_color:
            is_light_ink = _contrast_fg(self._custom_muted_color) == "#14161A"
            if is_dark != is_light_ink:
                self._custom_muted_color = ""
        self._refresh_appearance_controls()
        self._emit_changed()

    def _on_color_scheme_changed(self) -> None:
        if self._loading:
            return
        self._custom_accent_color = ""
        self._custom_text_color = ""
        self._custom_muted_color = ""
        self._refresh_appearance_controls()
        self._emit_changed()

    def set_custom_color(self, role: str, hex_color: str) -> None:
        """Set or clear a custom color override ('accent', 'text', or 'muted')."""
        norm = normalize_hex_color(hex_color)
        if role == "accent":
            self._custom_accent_color = norm
        elif role == "text":
            self._custom_text_color = norm
        elif role == "muted":
            self._custom_muted_color = norm
        else:
            return
        self._refresh_appearance_controls()
        self._emit_changed()

    def _pick_custom_color(self, role: str) -> None:
        if self._browsing_child:
            return
        cur_pal = self._resolved_preview_palette()
        key_map = {
            "accent": ("accent", "Select UI Accent Color"),
            "text": ("text", "Select Primary Text Color"),
            "muted": ("muted", "Select Secondary Text Color"),
        }
        pal_key, title_key = key_map.get(role, ("accent", "Select UI Accent Color"))
        initial = QColor(str(cur_pal.get(pal_key, "#2E8BFF")))
        self._explicit_close = False
        self._browsing_child = True
        self._suppress_stray_reject = True
        picked = QColor()
        try:
            picked = QColorDialog.getColor(initial, self, tr(title_key))
        finally:
            self._browsing_child = False
            self._restore_after_child_dialog()
            QTimer.singleShot(0, self._restore_after_child_dialog)
            QTimer.singleShot(80, self._restore_after_child_dialog)
            QTimer.singleShot(180, self._raise_if_visible)
            QTimer.singleShot(120, self._clear_stray_reject_guard)
        if picked.isValid():
            self.set_custom_color(role, picked.name().upper())
            self._restore_after_child_dialog()
            QTimer.singleShot(40, self._raise_if_visible)

    def _reset_custom_colors(self) -> None:
        if not (
            self._custom_accent_color
            or self._custom_text_color
            or self._custom_muted_color
        ):
            return
        self._custom_accent_color = ""
        self._custom_text_color = ""
        self._custom_muted_color = ""
        self._refresh_appearance_controls()
        self._emit_changed()

    def _resolved_preview_palette(self) -> dict[str, Any]:
        theme_key = str(self.cb_theme.currentData() or "dark")
        scheme_key = normalize_color_scheme(self.cb_color_scheme.currentData())
        return resolve_palette(
            theme_key,
            color_scheme=scheme_key,
            accent_color=self._custom_accent_color,
            text_color=self._custom_text_color,
            muted_text_color=self._custom_muted_color,
        )

    def _refresh_appearance_controls(self, lang: str | None = None) -> None:
        if not hasattr(self, "cb_color_scheme"):
            return
        active = get_language() if lang is None else lang
        pal = self._resolved_preview_palette()
        is_dark = bool(pal.get("is_dark", True))
        mode = "dark" if is_dark else "light"
        border_hex = str(pal.get("border", "#30333F" if is_dark else "#D6DAE2"))
        base_pal = get_palette(str(self.cb_theme.currentData() or "dark"))

        self.cb_color_scheme.blockSignals(True)
        try:
            for idx in range(self.cb_color_scheme.count()):
                sk = str(self.cb_color_scheme.itemData(idx) or "default")
                ov = COLOR_SCHEMES.get(sk, {}).get(mode, {})
                acc = str(ov.get("accent") or base_pal["accent"])
                txt = str(ov.get("text") or base_pal["text"])
                self.cb_color_scheme.setItemIcon(
                    idx, _make_scheme_swatch_icon(acc, txt, border_hex)
                )
        finally:
            self.cb_color_scheme.blockSignals(False)
        self.cb_color_scheme.updateGeometry()

        acc_hex = str(pal.get("accent", "#2E8BFF"))
        txt_hex = str(pal.get("text", "#ECEEF2"))
        mut_hex = str(pal.get("muted", "#8E929E"))
        acc_fg = str(pal.get("accent_fg", "#FFFFFF"))
        card_bg = str(pal.get("input_bg", pal.get("card_bg", "#1C1E24")))

        self.btn_accent_color.setIcon(_make_color_swatch_icon(acc_hex, border_hex))
        self.btn_accent_color.setText(tr("Accent", active))
        self.btn_accent_color.setToolTip(
            tr_fmt("UI control accent color: {hex} (click to pick)", active, hex=acc_hex)
        )

        self.btn_text_color.setIcon(_make_color_swatch_icon(txt_hex, border_hex))
        self.btn_text_color.setText(tr("Text", active))
        self.btn_text_color.setToolTip(
            tr_fmt("Primary interface text color: {hex} (click to pick)", active, hex=txt_hex)
        )

        self.btn_muted_color.setIcon(_make_color_swatch_icon(mut_hex, border_hex))
        self.btn_muted_color.setText(tr("Muted", active))
        self.btn_muted_color.setToolTip(
            tr_fmt("Secondary & muted text color: {hex} (click to pick)", active, hex=mut_hex)
        )

        has_custom = bool(
            self._custom_accent_color
            or self._custom_text_color
            or self._custom_muted_color
        )
        self.btn_reset_colors.setText(tr("Reset", active))
        self.btn_reset_colors.setToolTip(
            tr("Reset custom color overrides back to the active scheme", active)
        )
        self.btn_reset_colors.setEnabled(has_custom)

        self._color_preview_bar.setStyleSheet(
            f"QFrame#AppearancePreviewBar {{ background: {card_bg}; "
            f"border: 1px solid {border_hex}; border-radius: 7px; }}"
        )
        self._lbl_prev_pill.setText(tr("Synthesize", active))
        self._lbl_prev_pill.setStyleSheet(
            f"background: {acc_hex}; color: {acc_fg}; border: none; "
            "border-radius: 5px; padding: 2px 9px; font-size: 11px; font-weight: 600;"
        )
        self._lbl_prev_text.setText(tr("Primary text", active))
        self._lbl_prev_text.setStyleSheet(
            f"background: transparent; color: {txt_hex}; border: none; "
            "font-size: 11.5px; font-weight: 600;"
        )
        self._lbl_prev_muted.setText(tr("Secondary label", active))
        self._lbl_prev_muted.setStyleSheet(
            f"background: transparent; color: {mut_hex}; border: none; "
            "font-size: 11px;"
        )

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

    def _build_ai_section(self) -> None:
        """Build Section 6: AI Copilot workspace, permissions, models JSON, and MCP harnesses."""
        sec_lbl = QLabel(tr("AI Copilot & MCP Connector"), self)
        sec_lbl.setObjectName("SettingsSectionTitle")
        self._section_labels.append((sec_lbl, "AI Copilot & MCP Connector"))
        self._body.addWidget(sec_lbl)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        self._ai_section_card = card
        clay = QVBoxLayout(card)
        clay.setContentsMargins(14, 8, 14, 12)
        clay.setSpacing(0)

        # Row 0: AI Projects / Artifacts Folder
        ws_wrap = QWidget(card)
        ws_wrap.setObjectName("RowWrap")
        wlay = QVBoxLayout(ws_wrap)
        wlay.setContentsMargins(0, 9, 0, 9)
        wlay.setSpacing(6)

        lbl_ws_t = QLabel(tr("AI Projects & Artifacts Folder"), ws_wrap)
        lbl_ws_t.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_ws_t, "AI Projects & Artifacts Folder"))
        lbl_ws_d = QLabel(
            tr(
                "Root folder where each AI conversation stores its own sub-folder of synthesized .fbench.json filters, Touchstone .s2p files, SPICE netlists, and reports."
            ),
            ws_wrap,
        )
        lbl_ws_d.setObjectName("SettingsDesc")
        lbl_ws_d.setWordWrap(True)
        self._row_labels.append(
            (
                lbl_ws_d,
                "Root folder where each AI conversation stores its own sub-folder of synthesized .fbench.json filters, Touchstone .s2p files, SPICE netlists, and reports.",
            )
        )
        wlay.addWidget(lbl_ws_t)
        wlay.addWidget(lbl_ws_d)

        ws_ctrl = QHBoxLayout()
        ws_ctrl.setContentsMargins(0, 2, 0, 0)
        ws_ctrl.setSpacing(6)
        self.ed_ai_workspace_dir = QLineEdit(ws_wrap)
        self.ed_ai_workspace_dir.setFixedHeight(30)
        self.ed_ai_workspace_dir.setClearButtonEnabled(True)
        self.ed_ai_workspace_dir.setPlaceholderText(_shorten_path(str(default_ai_workspace_dir())))
        self.ed_ai_workspace_dir.returnPressed.connect(self._emit_changed)
        self.ed_ai_workspace_dir.editingFinished.connect(self._emit_changed)
        self.ed_ai_workspace_dir.textEdited.connect(
            lambda txt: self._emit_changed() if not txt.strip() else None
        )
        ws_ctrl.addWidget(self.ed_ai_workspace_dir, 1)

        self.btn_browse_ai_ws = QPushButton(tr("Browse…"), ws_wrap)
        self.btn_browse_ai_ws.setObjectName("ToolButton")
        self.btn_browse_ai_ws.setFixedHeight(30)
        self.btn_browse_ai_ws.setAutoDefault(False)
        self.btn_browse_ai_ws.clicked.connect(self._on_browse_ai_workspace)
        ws_ctrl.addWidget(self.btn_browse_ai_ws)

        self.btn_new_ai_ws = QPushButton(tr("New…"), ws_wrap)
        self.btn_new_ai_ws.setObjectName("ToolButton")
        self.btn_new_ai_ws.setFixedHeight(30)
        self.btn_new_ai_ws.setAutoDefault(False)
        self.btn_new_ai_ws.clicked.connect(self._on_new_ai_workspace)
        ws_ctrl.addWidget(self.btn_new_ai_ws)

        self.btn_open_ai_ws = QPushButton(tr("Open"), ws_wrap)
        self.btn_open_ai_ws.setObjectName("ToolButton")
        self.btn_open_ai_ws.setFixedHeight(30)
        self.btn_open_ai_ws.setAutoDefault(False)
        self.btn_open_ai_ws.clicked.connect(self._on_open_ai_workspace)
        ws_ctrl.addWidget(self.btn_open_ai_ws)
        wlay.addLayout(ws_ctrl)
        clay.addWidget(ws_wrap)

        div_ws = QFrame(card)
        div_ws.setObjectName("SettingsDivider")
        clay.addWidget(div_ws)

        # Row 0b: AI Access Permissions
        perm_items = [
            ("Auto", "auto"),
            ("Ask", "ask"),
            ("Deny", "deny"),
        ]
        self.cb_perm_workspace = self._make_combo(perm_items)
        self.cb_perm_external = self._make_combo(perm_items)
        self.cb_perm_local_net = self._make_combo(perm_items)
        self.cb_perm_internet = self._make_combo(perm_items)
        self._perm_combos: dict[str, CleanComboBox] = {
            "workspace_write": self.cb_perm_workspace,
            "external_files": self.cb_perm_external,
            "local_network": self.cb_perm_local_net,
            "internet": self.cb_perm_internet,
        }
        perm_specs = [
            (
                "Workspace Project Files",
                "Creating and saving filter designs, sweeps, Touchstone .s2p, and SPICE files inside your AI workspace folder.",
                self.cb_perm_workspace,
            ),
            (
                "External Files & Folders",
                "Reading or writing files outside the configured AI workspace folder.",
                self.cb_perm_external,
            ),
            (
                "Local Network & Self-Hosted AI",
                "Calling local or LAN OpenAI-compatible servers (Ollama, LM Studio, vLLM, llama.cpp).",
                self.cb_perm_local_net,
            ),
            (
                "Internet Access (Web Search / Cloud AI)",
                "Sending prompts to cloud LLM APIs and performing datasheet web search or page fetch.",
                self.cb_perm_internet,
            ),
        ]
        for idx_p, (title_p, desc_p, cb_p) in enumerate(perm_specs):
            cb_p.currentIndexChanged.connect(self._emit_changed)
            if idx_p > 0:
                div_p = QFrame(card)
                div_p.setObjectName("SettingsDivider")
                clay.addWidget(div_p)
            prow = QWidget(card)
            prow.setObjectName("RowWrap")
            play = QHBoxLayout(prow)
            play.setContentsMargins(0, 8, 0, 8)
            play.setSpacing(14)
            ptxt = QVBoxLayout()
            ptxt.setContentsMargins(0, 0, 0, 0)
            ptxt.setSpacing(2)
            lbl_pt = QLabel(tr(title_p), prow)
            lbl_pt.setObjectName("SettingsTitle")
            self._row_labels.append((lbl_pt, title_p))
            lbl_pd = QLabel(tr(desc_p), prow)
            lbl_pd.setObjectName("SettingsDesc")
            lbl_pd.setWordWrap(True)
            self._row_labels.append((lbl_pd, desc_p))
            ptxt.addWidget(lbl_pt)
            ptxt.addWidget(lbl_pd)
            play.addLayout(ptxt, 1)
            play.addWidget(cb_p, 0, Qt.AlignRight | Qt.AlignVCenter)
            clay.addWidget(prow)

        div_perm = QFrame(card)
        div_perm.setObjectName("SettingsDivider")
        clay.addWidget(div_perm)

        # Row 1: Max Agent Tool Steps
        self.sp_ai_max_steps = QSpinBox(card)
        self.sp_ai_max_steps.setRange(1, MAX_AI_MAX_STEPS)
        self.sp_ai_max_steps.setValue(DEFAULT_AI_MAX_STEPS)
        self.sp_ai_max_steps.setKeyboardTracking(False)
        self.sp_ai_max_steps.setCorrectionMode(
            QSpinBox.CorrectionMode.CorrectToNearestValue
        )
        self.sp_ai_max_steps.setFixedSize(84, 28)

        row1 = QWidget(card)
        row1.setObjectName("RowWrap")
        r1lay = QHBoxLayout(row1)
        r1lay.setContentsMargins(0, 9, 0, 9)
        r1lay.setSpacing(14)
        t1 = QVBoxLayout()
        t1.setContentsMargins(0, 0, 0, 0)
        t1.setSpacing(2)
        lbl_steps_t = QLabel(tr("Max Agent Tool Steps"), row1)
        lbl_steps_t.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_steps_t, "Max Agent Tool Steps"))
        lbl_steps_d = QLabel(
            tr("Maximum tool calls (synthesize, sweep, optimize, Monte-Carlo, export) per Copilot turn."),
            row1,
        )
        lbl_steps_d.setObjectName("SettingsDesc")
        lbl_steps_d.setWordWrap(True)
        self._row_labels.append(
            (
                lbl_steps_d,
                "Maximum tool calls (synthesize, sweep, optimize, Monte-Carlo, export) per Copilot turn.",
            )
        )
        t1.addWidget(lbl_steps_t)
        t1.addWidget(lbl_steps_d)
        r1lay.addLayout(t1, 1)
        r1lay.addWidget(self.sp_ai_max_steps, 0, Qt.AlignRight | Qt.AlignVCenter)
        clay.addWidget(row1)

        div_eff = QFrame(card)
        div_eff.setObjectName("SettingsDivider")
        clay.addWidget(div_eff)

        # Row 1b: Default Model Reasoning Effort (canonical untranslated levels)
        self.cb_ai_effort = self._make_combo(
            [
                ("Auto", "auto"),
                ("Off", "none"),
                ("Low", "low"),
                ("Medium", "medium"),
                ("High", "high"),
                ("XHigh", "xhigh"),
                ("Max", "max"),
            ],
            translate=False,
        )
        self.cb_ai_effort.currentIndexChanged.connect(self._emit_changed)

        row_eff = QWidget(card)
        row_eff.setObjectName("RowWrap")
        re_lay = QHBoxLayout(row_eff)
        re_lay.setContentsMargins(0, 9, 0, 9)
        re_lay.setSpacing(14)
        te = QVBoxLayout()
        te.setContentsMargins(0, 0, 0, 0)
        te.setSpacing(2)
        lbl_eff_t = QLabel(tr("Default Reasoning Effort"), row_eff)
        lbl_eff_t.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_eff_t, "Default Reasoning Effort"))
        lbl_eff_d = QLabel(
            tr("Controls thinking depth for reasoning models (also selectable in the Copilot model menu)."),
            row_eff,
        )
        lbl_eff_d.setObjectName("SettingsDesc")
        lbl_eff_d.setWordWrap(True)
        self._row_labels.append(
            (
                lbl_eff_d,
                "Controls thinking depth for reasoning models (also selectable in the Copilot model menu).",
            )
        )
        te.addWidget(lbl_eff_t)
        te.addWidget(lbl_eff_d)
        re_lay.addLayout(te, 1)
        re_lay.addWidget(self.cb_ai_effort, 0, Qt.AlignRight | Qt.AlignVCenter)
        clay.addWidget(row_eff)

        div_json = QFrame(card)
        div_json.setObjectName("SettingsDivider")
        clay.addWidget(div_json)

        # Row 2: Providers & Models JSON editor + status + Add URL/API Key / Import / Clear
        json_wrap = QWidget(card)
        json_wrap.setObjectName("RowWrap")
        jlay = QVBoxLayout(json_wrap)
        jlay.setContentsMargins(0, 10, 0, 4)
        jlay.setSpacing(6)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(10)
        hdr_txt = QVBoxLayout()
        hdr_txt.setContentsMargins(0, 0, 0, 0)
        hdr_txt.setSpacing(2)
        lbl_jt = QLabel(tr("AI Providers & Models (JSON)"), json_wrap)
        lbl_jt.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_jt, "AI Providers & Models (JSON)"))
        lbl_jd = QLabel(
            tr(
                "Add any OpenAI-compatible endpoint (Ollama, LM Studio, OpenRouter, OpenAI, DeepSeek, Z.AI) or import JSON. FilterBench does not bundle hosted AI models — add your own provider below."
            ),
            json_wrap,
        )
        lbl_jd.setObjectName("SettingsDesc")
        lbl_jd.setWordWrap(True)
        self._row_labels.append(
            (
                lbl_jd,
                "Add any OpenAI-compatible endpoint (Ollama, LM Studio, OpenRouter, OpenAI, DeepSeek, Z.AI) or import JSON. FilterBench does not bundle hosted AI models — add your own provider below.",
            )
        )
        hdr_txt.addWidget(lbl_jt)
        hdr_txt.addWidget(lbl_jd)
        hdr.addLayout(hdr_txt, 1)

        self.lbl_ai_json_status = QLabel("", json_wrap)
        self.lbl_ai_json_status.setObjectName("SettingsDesc")
        self.lbl_ai_json_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        hdr.addWidget(self.lbl_ai_json_status, 0, Qt.AlignRight | Qt.AlignTop)
        jlay.addLayout(hdr)

        self.ed_opencode_json = QPlainTextEdit(json_wrap)
        self.ed_opencode_json.setObjectName("OpenCodeJsonEdit")
        mono = QFont(MONO_FONT_FAMILY)
        mono.setStyleHint(QFont.StyleHint.Monospace)
        mono.setPointSize(11)
        self.ed_opencode_json.setFont(mono)
        self.ed_opencode_json.setMinimumHeight(156)
        self.ed_opencode_json.setMaximumHeight(210)
        self.ed_opencode_json.setTabStopDistance(24)
        self.ed_opencode_json.setPlaceholderText(EXAMPLE_MODELS_CONFIG_JSON)
        jlay.addWidget(self.ed_opencode_json)

        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 2, 0, 0)
        btn_row.setSpacing(6)
        self.btn_ai_add_provider = QPushButton(tr("+ Add URL / API Key…"), json_wrap)
        self.btn_ai_add_provider.setObjectName("PrimaryButton")
        self.btn_ai_add_provider.setFixedHeight(27)
        self.btn_ai_add_provider.setAutoDefault(False)
        self.btn_ai_add_provider.clicked.connect(self._on_add_model_provider)
        btn_row.addWidget(self.btn_ai_add_provider)

        self.btn_ai_import = QPushButton(tr("Import JSON…"), json_wrap)
        self.btn_ai_import.setObjectName("ToolButton")
        self.btn_ai_import.setFixedHeight(27)
        self.btn_ai_import.setAutoDefault(False)
        self.btn_ai_import.clicked.connect(self._on_import_opencode_json)
        btn_row.addWidget(self.btn_ai_import)

        self.btn_ai_reset = QPushButton(tr("Clear Models"), json_wrap)
        self.btn_ai_reset.setObjectName("ToolButton")
        self.btn_ai_reset.setFixedHeight(27)
        self.btn_ai_reset.setAutoDefault(False)
        self.btn_ai_reset.clicked.connect(self._on_reset_opencode_json)
        btn_row.addWidget(self.btn_ai_reset)

        btn_row.addStretch(1)
        jlay.addLayout(btn_row)
        clay.addWidget(json_wrap)

        # Row 3: External MCP Harnesses
        div_mcp = QFrame(card)
        div_mcp.setObjectName("SettingsDivider")
        clay.addWidget(div_mcp)

        mcp_wrap = QWidget(card)
        mcp_wrap.setObjectName("RowWrap")
        mlay = QVBoxLayout(mcp_wrap)
        mlay.setContentsMargins(0, 10, 0, 4)
        mlay.setSpacing(6)

        mhdr = QHBoxLayout()
        mhdr.setContentsMargins(0, 0, 0, 0)
        mhdr.setSpacing(12)
        mhdr_txt = QVBoxLayout()
        mhdr_txt.setContentsMargins(0, 0, 0, 0)
        mhdr_txt.setSpacing(2)
        lbl_mh_t = QLabel(tr("External MCP Harnesses"), mcp_wrap)
        lbl_mh_t.setObjectName("SettingsTitle")
        self._row_labels.append((lbl_mh_t, "External MCP Harnesses"))
        lbl_mh_d = QLabel(
            tr(
                "One-click install FilterBench's MCP server into OpenCode, Claude Code, Claude Desktop, Codex CLI, Antigravity, Cursor, DeepSeek Harness, or ZCode / Z.ai (13 tools + methodology prompts)."
            ),
            mcp_wrap,
        )
        lbl_mh_d.setObjectName("SettingsDesc")
        lbl_mh_d.setWordWrap(True)
        self._row_labels.append(
            (
                lbl_mh_d,
                "One-click install FilterBench's MCP server into OpenCode, Claude Code, Claude Desktop, Codex CLI, Antigravity, Cursor, DeepSeek Harness, or ZCode / Z.ai (13 tools + methodology prompts).",
            )
        )
        mhdr_txt.addWidget(lbl_mh_t)
        mhdr_txt.addWidget(lbl_mh_d)
        mhdr.addLayout(mhdr_txt, 1)

        self.cb_mcp_transport = self._make_combo([
            ("Local (stdio)", "stdio"),
            ("Network (HTTP)", "streamable-http"),
        ])
        self.cb_mcp_transport.setFixedWidth(168)
        self.cb_mcp_transport.currentIndexChanged.connect(self._on_mcp_transport_changed)
        mhdr.addWidget(self.cb_mcp_transport, 0, Qt.AlignRight | Qt.AlignTop)
        mlay.addLayout(mhdr)

        self._mcp_http_row = QWidget(mcp_wrap)
        self._mcp_http_row.setObjectName("RowWrap")
        hlay = QHBoxLayout(self._mcp_http_row)
        hlay.setContentsMargins(0, 2, 0, 2)
        hlay.setSpacing(6)
        self.ed_mcp_http_url = QLineEdit(self._mcp_http_row)
        self.ed_mcp_http_url.setFixedHeight(30)
        self.ed_mcp_http_url.setMinimumWidth(220)
        self.ed_mcp_http_url.setText("http://127.0.0.1:8766/mcp")
        self.ed_mcp_http_url.editingFinished.connect(self.refresh_mcp_harnesses)
        self.ed_mcp_http_url.returnPressed.connect(self.refresh_mcp_harnesses)
        hlay.addWidget(self.ed_mcp_http_url, 1)

        self.btn_mcp_copy_http_cmd = QPushButton(tr("Copy Server Cmd"), self._mcp_http_row)
        self.btn_mcp_copy_http_cmd.setObjectName("ToolButton")
        self.btn_mcp_copy_http_cmd.setFixedHeight(30)
        self.btn_mcp_copy_http_cmd.setAutoDefault(False)
        self.btn_mcp_copy_http_cmd.clicked.connect(self._copy_mcp_http_server_cmd)
        hlay.addWidget(self.btn_mcp_copy_http_cmd)
        self._mcp_http_row.setVisible(False)
        mlay.addWidget(self._mcp_http_row)

        self._mcp_harness_rows: dict[str, dict[str, Any]] = {}
        self._mcp_hint_timer = QTimer(self)
        self._mcp_hint_timer.setSingleShot(True)
        self._mcp_hint_timer.timeout.connect(self._reset_mcp_hint)

        for idx_h, spec in enumerate(MCP_HARNESS_SPECS):
            if idx_h > 0:
                hdiv = QFrame(mcp_wrap)
                hdiv.setObjectName("SettingsDivider")
                mlay.addWidget(hdiv)
            hrow = QWidget(mcp_wrap)
            hrow.setObjectName("RowWrap")
            rlay = QHBoxLayout(hrow)
            rlay.setContentsMargins(0, 6, 0, 6)
            rlay.setSpacing(8)

            info_col = QVBoxLayout()
            info_col.setContentsMargins(0, 0, 0, 0)
            info_col.setSpacing(1)
            top_line = QHBoxLayout()
            top_line.setContentsMargins(0, 0, 0, 0)
            top_line.setSpacing(8)
            lbl_name = QLabel(spec.name, hrow)
            lbl_name.setObjectName("SettingsTitle")
            lbl_status = QLabel("", hrow)
            lbl_status.setObjectName("SettingsDesc")
            top_line.addWidget(lbl_name)
            top_line.addWidget(lbl_status)
            top_line.addStretch(1)
            lbl_path = QLabel("", hrow)
            lbl_path.setObjectName("SettingsDesc")
            info_col.addLayout(top_line)
            info_col.addWidget(lbl_path)
            rlay.addLayout(info_col, 1)

            btn_add = QPushButton("", hrow)
            btn_add.setObjectName("PrimaryButton")
            btn_add.setFixedHeight(26)
            btn_add.setAutoDefault(False)
            btn_add.clicked.connect(
                lambda _=False, hid=spec.id: self._on_mcp_harness_install(hid)
            )
            rlay.addWidget(btn_add)

            btn_remove = QPushButton("", hrow)
            btn_remove.setObjectName("ToolButton")
            btn_remove.setFixedHeight(26)
            btn_remove.setAutoDefault(False)
            btn_remove.clicked.connect(
                lambda _=False, hid=spec.id: self._on_mcp_harness_remove(hid)
            )
            btn_remove.setVisible(False)
            rlay.addWidget(btn_remove)

            btn_copy = QPushButton("", hrow)
            btn_copy.setObjectName("ToolButton")
            btn_copy.setFixedHeight(26)
            btn_copy.setAutoDefault(False)
            btn_copy.clicked.connect(
                lambda _=False, hid=spec.id: self._on_mcp_harness_copy(hid)
            )
            rlay.addWidget(btn_copy)

            mlay.addWidget(hrow)
            self._mcp_harness_rows[spec.id] = {
                "spec": spec,
                "lbl_name": lbl_name,
                "lbl_status": lbl_status,
                "lbl_path": lbl_path,
                "btn_add": btn_add,
                "btn_remove": btn_remove,
                "btn_copy": btn_copy,
            }

        self.lbl_ai_mcp_hint = QLabel("", mcp_wrap)
        self.lbl_ai_mcp_hint.setObjectName("SettingsDesc")
        self.lbl_ai_mcp_hint.setWordWrap(True)
        mlay.addWidget(self.lbl_ai_mcp_hint)

        clay.addWidget(mcp_wrap)
        self._body.addWidget(card)

    def scroll_to_ai_section(self) -> None:
        """Scroll Settings dialog down to the AI Copilot & MCP section."""
        if hasattr(self, "_scroll") and hasattr(self, "_ai_section_card"):
            QTimer.singleShot(
                0, lambda: self._scroll.ensureWidgetVisible(self._ai_section_card, 0, 24)
            )

    def _format_models_added(self, count: int, lang: str | None = None) -> str:
        active = get_language() if lang is None else lang
        n = max(0, int(count))
        if active == "ru":
            mod100 = n % 100
            mod10 = n % 10
            if mod10 == 1 and mod100 != 11:
                return "✓ Добавлена 1 модель" if n == 1 else f"✓ Добавлена {n} модель"
            if 2 <= mod10 <= 4 and not (12 <= mod100 <= 14):
                return f"✓ Добавлено {n} модели"
            return f"✓ Добавлено {n} моделей"
        if n == 1:
            return "✓ 1 model added"
        return f"✓ {n} models added"

    def _refresh_ai_json_status(self, lang: str | None = None) -> None:
        if not hasattr(self, "ed_opencode_json"):
            return
        active = get_language() if lang is None else lang
        raw = self.ed_opencode_json.toPlainText().strip()
        if not raw:
            self.lbl_ai_json_status.setText(tr("No models added", active))
            self.lbl_ai_json_status.setStyleSheet(
                f"color: {self._pal.get('muted', '#8E929E')};"
            )
            return
        parsed = parse_opencode_config(raw)
        if parsed.error:
            err_short = parsed.error.splitlines()[0][:72]
            self.lbl_ai_json_status.setText(
                tr_fmt("Config error: {err}", active, err=err_short)
            )
            self.lbl_ai_json_status.setStyleSheet(
                f"color: {self._pal.get('err_color', '#FF5A52')}; font-weight: 600;"
            )
        else:
            self.lbl_ai_json_status.setText(
                self._format_models_added(len(parsed.models), active)
            )
            self.lbl_ai_json_status.setStyleSheet(
                f"color: {self._pal.get('sync_fg', '#6EE78F')}; font-weight: 600;"
            )

    def _on_ai_json_text_changed(self) -> None:
        self._refresh_ai_json_status()
        if not self._loading:
            self._ai_json_timer.start()

    def _on_ai_json_debounced(self) -> None:
        if not self._loading:
            self._emit_changed()

    def _on_browse_ai_workspace(self) -> None:
        if self._browsing_child:
            return
        cur_raw = self.ed_ai_workspace_dir.text().strip()
        cur = Path(cur_raw).expanduser() if cur_raw else default_ai_workspace_dir()
        start_dir = str(
            cur if cur.exists() else cur.parent if cur.parent.exists() else Path.home()
        )
        self._explicit_close = False
        self._browsing_child = True
        self._suppress_stray_reject = True
        picked = ""
        try:
            picked = QFileDialog.getExistingDirectory(
                self, tr("Select AI Projects & Artifacts Folder"), start_dir
            )
        finally:
            self._browsing_child = False
            self._restore_after_child_dialog()
            QTimer.singleShot(0, self._restore_after_child_dialog)
            QTimer.singleShot(80, self._raise_if_visible)
            QTimer.singleShot(120, self._clear_stray_reject_guard)
        if not picked:
            return
        self.ed_ai_workspace_dir.setText(str(Path(picked).expanduser()))
        self._emit_changed()

    def _on_new_ai_workspace(self) -> None:
        if self._browsing_child:
            return
        cur_raw = self.ed_ai_workspace_dir.text().strip()
        base = Path(cur_raw).expanduser() if cur_raw else default_ai_workspace_dir()
        self._explicit_close = False
        self._browsing_child = True
        self._suppress_stray_reject = True
        raw_name = ""
        ok = False
        try:
            raw_name, ok = QInputDialog.getText(
                self,
                tr("New AI Workspace Folder"),
                tr_fmt(
                    "Folder name to create inside {path}:",
                    path=_shorten_path(str(base)),
                ),
            )
        finally:
            self._browsing_child = False
            self._restore_after_child_dialog()
            QTimer.singleShot(0, self._restore_after_child_dialog)
            QTimer.singleShot(80, self._raise_if_visible)
            QTimer.singleShot(120, self._clear_stray_reject_guard)
        if not ok:
            return
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", raw_name.strip()).strip(" .")
        if not cleaned:
            return
        dest = base / cleaned
        with contextlib.suppress(OSError):
            dest.mkdir(parents=True, exist_ok=True)
        self.ed_ai_workspace_dir.setText(str(dest))
        self._emit_changed()

    def _on_open_ai_workspace(self) -> None:
        cur_raw = self.ed_ai_workspace_dir.text().strip()
        target = Path(cur_raw).expanduser() if cur_raw else default_ai_workspace_dir()
        with contextlib.suppress(OSError):
            target.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(target)))

    def _on_add_model_provider(self) -> None:
        if self._browsing_child:
            return
        from .model_import_dialog import AddModelProviderDialog

        dlg = AddModelProviderDialog(
            self.ed_opencode_json.toPlainText().strip(),
            palette=self._pal,
            lang=get_language(),
            parent=self,
        )
        self._explicit_close = False
        self._browsing_child = True
        self._suppress_stray_reject = True
        code = 0
        try:
            code = dlg.exec()
        finally:
            self._browsing_child = False
            self._restore_after_child_dialog()
            QTimer.singleShot(0, self._restore_after_child_dialog)
            QTimer.singleShot(80, self._raise_if_visible)
            QTimer.singleShot(120, self._clear_stray_reject_guard)
        if code != QDialog.DialogCode.Accepted or not dlg.result_config_json:
            return
        self.ed_opencode_json.setPlainText(dlg.result_config_json)
        if dlg.set_default_checked and dlg.result_primary_model:
            self._ai_active_model = dlg.result_primary_model
        self._refresh_ai_json_status()
        self._emit_changed()

    def _on_import_opencode_json(self) -> None:
        if self._browsing_child:
            return
        start_dir = str(Path.home())
        for cand in default_opencode_config_paths():
            if cand.exists() or cand.parent.exists():
                start_dir = str(cand.parent)
                break
        self._explicit_close = False
        self._browsing_child = True
        self._suppress_stray_reject = True
        picked = ""
        try:
            picked, _ = QFileDialog.getOpenFileName(
                self,
                tr("Import AI Provider / Models JSON"),
                start_dir,
                "JSON files (*.json);;All files (*)",
            )
        finally:
            self._browsing_child = False
            self._restore_after_child_dialog()
            QTimer.singleShot(0, self._restore_after_child_dialog)
            QTimer.singleShot(80, self._raise_if_visible)
            QTimer.singleShot(120, self._clear_stray_reject_guard)
        if not picked:
            return
        try:
            text = Path(picked).read_text(encoding="utf-8")
            merged, _count = import_models_json(
                text,
                self.ed_opencode_json.toPlainText().strip(),
                merge=True,
            )
        except (OSError, ValueError) as exc:
            self.lbl_ai_json_status.setText(
                tr_fmt("Config error: {err}", err=str(exc))
            )
            self.lbl_ai_json_status.setStyleSheet(
                f"color: {self._pal.get('err_color', '#FF5A52')}; font-weight: 600;"
            )
            return
        self.ed_opencode_json.setPlainText(merged)
        self._refresh_ai_json_status()
        self._emit_changed()

    def _on_reset_opencode_json(self) -> None:
        self.ed_opencode_json.setPlainText("")
        self._ai_active_model = ""
        self._refresh_ai_json_status()
        self._emit_changed()

    def _active_mcp_http_url(self) -> str | None:
        if not hasattr(self, "cb_mcp_transport"):
            return None
        if str(self.cb_mcp_transport.currentData() or "stdio") != "streamable-http":
            return None
        return self.ed_mcp_http_url.text().strip() or "http://127.0.0.1:8766/mcp"

    def _reset_mcp_hint(self, lang: str | None = None) -> None:
        if hasattr(self, "lbl_ai_mcp_hint"):
            active = get_language() if lang is None else lang
            self.lbl_ai_mcp_hint.setStyleSheet("")
            self.lbl_ai_mcp_hint.setText(
                tr(
                    "Requires optional 'mcp' package (pip install \"filterbench[ai]\"). Restart the target AI client after adding.",
                    active,
                )
            )

    def _show_mcp_hint(
        self, text: str, *, is_error: bool = False, timeout_ms: int = 4500
    ) -> None:
        if not hasattr(self, "lbl_ai_mcp_hint"):
            return
        self.lbl_ai_mcp_hint.setText(text)
        if is_error:
            col = self._pal.get("err_color", "#FF5A52")
            self.lbl_ai_mcp_hint.setStyleSheet(f"color: {col}; font-weight: 600;")
        else:
            col = self._pal.get("sync_fg", "#6EE78F")
            self.lbl_ai_mcp_hint.setStyleSheet(f"color: {col};")
        self._mcp_hint_timer.start(timeout_ms)

    def _on_mcp_transport_changed(self) -> None:
        is_http = (
            str(self.cb_mcp_transport.currentData() or "stdio") == "streamable-http"
        )
        self._mcp_http_row.setVisible(is_http)
        self.refresh_mcp_harnesses()

    def _copy_mcp_http_server_cmd(self) -> None:
        raw_url = self.ed_mcp_http_url.text().strip() or "http://127.0.0.1:8766/mcp"
        parsed = urlparse(raw_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8766
        path = parsed.path or "/mcp"
        base_argv = resolve_mcp_command()
        full_argv = [
            *base_argv,
            "--transport",
            "streamable-http",
            "--host",
            host,
            "--port",
            str(port),
            "--path",
            path,
        ]
        cmd_str = " ".join(shlex.quote(tok) for tok in full_argv)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(cmd_str)
        self._show_mcp_hint(tr("Copied HTTP MCP server command to clipboard."))

    def _set_button_style(self, btn: QPushButton, obj_name: str) -> None:
        if btn.objectName() == obj_name:
            return
        btn.setObjectName(obj_name)
        st = btn.style()
        if st is not None:
            st.unpolish(btn)
            st.polish(btn)

    def refresh_mcp_harnesses(self, lang: str | None = None) -> None:
        if not hasattr(self, "_mcp_harness_rows"):
            return
        active = get_language() if lang is None else lang
        http_url = self._active_mcp_http_url()
        inspect_url = http_url
        url_error = ""
        if inspect_url is not None:
            parsed = urlparse(inspect_url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                url_error = f"Invalid URL: {inspect_url}"
                inspect_url = None
        statuses = inspect_all_mcp_harnesses(http_url=inspect_url)
        ok_col = self._pal.get("sync_fg", "#6EE78F")
        warn_col = self._pal.get("warn_fg", "#FFD60A")
        err_col = self._pal.get("err_color", "#FF5A52")

        for st in statuses:
            row = self._mcp_harness_rows.get(st.id)
            if row is None:
                continue
            lbl_status: QLabel = row["lbl_status"]
            lbl_path: QLabel = row["lbl_path"]
            btn_add: QPushButton = row["btn_add"]
            btn_remove: QPushButton = row["btn_remove"]
            btn_copy: QPushButton = row["btn_copy"]

            lbl_path.setText(_shorten_path(str(st.config_path)))
            lbl_path.setToolTip(str(st.resolved_path))
            btn_remove.setText(tr("Remove", active))
            btn_copy.setText(tr("Copy", active))

            http_blocked = http_url is not None and not st.supports_http
            if st.error:
                lbl_status.setText(tr("Config error", active))
                lbl_status.setStyleSheet(f"color: {err_col}; font-weight: 600;")
                lbl_status.setToolTip(st.error)
                btn_add.setText(tr("Add", active))
                btn_add.setEnabled(False)
                btn_remove.setVisible(False)
                btn_copy.setEnabled(not http_blocked)
                self._set_button_style(btn_add, "ToolButton")
                continue

            lbl_status.setToolTip("")
            if http_blocked:
                lbl_status.setText(tr("Local stdio only", active))
                lbl_status.setStyleSheet(f"color: {warn_col};")
                btn_add.setText(tr("Add", active))
                btn_add.setEnabled(False)
                btn_remove.setVisible(st.installed)
                btn_copy.setEnabled(False)
                self._set_button_style(btn_add, "ToolButton")
                continue

            btn_copy.setEnabled(not url_error)
            if st.installed and st.up_to_date and not url_error:
                lbl_status.setText(tr("Connected", active))
                lbl_status.setStyleSheet(f"color: {ok_col}; font-weight: 600;")
                btn_add.setText(tr("Added", active))
                btn_add.setEnabled(False)
                btn_remove.setVisible(True)
                self._set_button_style(btn_add, "ToolButton")
            elif st.installed:
                lbl_status.setText(tr("Update available", active))
                lbl_status.setStyleSheet(f"color: {warn_col}; font-weight: 600;")
                btn_add.setText(tr("Update", active))
                btn_add.setEnabled(not url_error)
                btn_remove.setVisible(True)
                self._set_button_style(btn_add, "PrimaryButton")
            else:
                st_lbl = "Detected" if st.harness_detected else "Not configured"
                lbl_status.setText(tr(st_lbl, active))
                lbl_status.setStyleSheet("")
                btn_add.setText(tr("Add", active))
                btn_add.setEnabled(not url_error)
                btn_remove.setVisible(False)
                self._set_button_style(btn_add, "PrimaryButton")

    def _on_mcp_harness_install(self, harness_id: str) -> None:
        http_url = self._active_mcp_http_url()
        row = self._mcp_harness_rows.get(harness_id)
        name = row["spec"].name if row else harness_id
        try:
            res = install_mcp_harness(harness_id, http_url=http_url)
        except (ValueError, OSError) as exc:
            self._show_mcp_hint(
                tr_fmt("Failed for {name}: {err}", name=name, err=str(exc)),
                is_error=True,
                timeout_ms=6500,
            )
            self.refresh_mcp_harnesses()
            return
        if res.action == "updated":
            msg = tr_fmt(
                "Updated FilterBench MCP in {name} ({path}).",
                name=res.name,
                path=_shorten_path(str(res.config_path)),
            )
        else:
            msg = tr_fmt(
                "Added FilterBench MCP to {name} ({path}).",
                name=res.name,
                path=_shorten_path(str(res.config_path)),
            )
        self._show_mcp_hint(msg, timeout_ms=5500)
        self.refresh_mcp_harnesses()

    def _on_mcp_harness_remove(self, harness_id: str) -> None:
        row = self._mcp_harness_rows.get(harness_id)
        name = row["spec"].name if row else harness_id
        try:
            res = remove_mcp_harness(harness_id)
        except (ValueError, OSError) as exc:
            self._show_mcp_hint(
                tr_fmt("Failed for {name}: {err}", name=name, err=str(exc)),
                is_error=True,
                timeout_ms=6500,
            )
            self.refresh_mcp_harnesses()
            return
        self._show_mcp_hint(
            tr_fmt(
                "Removed FilterBench MCP from {name} ({path}).",
                name=res.name,
                path=_shorten_path(str(res.config_path)),
            ),
            timeout_ms=4500,
        )
        self.refresh_mcp_harnesses()

    def _on_mcp_harness_copy(self, harness_id: str) -> None:
        http_url = self._active_mcp_http_url()
        row = self._mcp_harness_rows.get(harness_id)
        name = row["spec"].name if row else harness_id
        try:
            snippet = build_harness_mcp_snippet(
                harness_id, resolve_command=True, http_url=http_url
            )
        except ValueError as exc:
            self._show_mcp_hint(
                tr_fmt("Failed for {name}: {err}", name=name, err=str(exc)),
                is_error=True,
                timeout_ms=5500,
            )
            return
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(snippet)
        self._show_mcp_hint(
            tr_fmt("Copied {name} MCP snippet to clipboard.", name=name)
        )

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
            cb.updateGeometry()
        self.btn_reset.setText(tr("Reset to Defaults", active))
        self.btn_done.setText(tr("Done", active))
        if hasattr(self, "btn_browse_ai_ws"):
            self.btn_browse_ai_ws.setText(tr("Browse…", active))
            self.btn_new_ai_ws.setText(tr("New…", active))
            self.btn_open_ai_ws.setText(tr("Open", active))
            self.btn_ai_add_provider.setText(tr("+ Add URL / API Key…", active))
            self.btn_ai_import.setText(tr("Import JSON…", active))
            self.btn_ai_reset.setText(tr("Clear Models", active))
            self.btn_mcp_copy_http_cmd.setText(tr("Copy Server Cmd", active))
            self._refresh_ai_json_status(active)
            self.refresh_mcp_harnesses(active)
            if not self._mcp_hint_timer.isActive():
                self._reset_mcp_hint(active)
        self._refresh_appearance_controls(active)

    def apply_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.setStyleSheet(build_qss(palette))
        for sw in self._switches:
            sw.set_palette(palette)
        self._refresh_appearance_controls()
        self._refresh_ai_json_status()
        self.refresh_mcp_harnesses()

    def load_from_settings(self, s: AppSettings) -> None:
        self._loading = True
        self._last_export_dir = str(s.last_export_dir or "")
        self._custom_accent_color = normalize_hex_color(getattr(s, "accent_color", ""))
        self._custom_text_color = normalize_hex_color(getattr(s, "text_color", ""))
        self._custom_muted_color = normalize_hex_color(getattr(s, "muted_text_color", ""))
        self._ai_active_model = str(getattr(s, "ai_active_model", "") or "")
        try:
            for cb, val in (
                (self.cb_language, s.language),
                (self.cb_theme, s.theme),
                (self.cb_color_scheme, normalize_color_scheme(getattr(s, "color_scheme", "default"))),
                (self.cb_layout, s.default_layout),
                (self.cb_right_panel_mode, str(getattr(s, "right_panel_mode", "copilot") or "copilot")),
                (self.cb_default_r0, s.default_r0),
                (self.cb_display_digits, s.display_digits),
                (self.cb_bode_view, s.default_bode_view),
                (self.cb_ring_band, s.ringing_settle_band),
                (self.cb_spice_grid, s.spice_verify_points),
                (self.cb_ai_effort, normalize_ai_effort(getattr(s, "ai_reasoning_effort", "auto"))),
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

            self.ed_ai_workspace_dir.setText(str(getattr(s, "ai_workspace_dir", "") or ""))
            perms = normalize_ai_permissions(getattr(s, "ai_permissions", None))
            for scope, cb_p in self._perm_combos.items():
                pidx = cb_p.findData(perms.get(scope, "auto"))
                if pidx >= 0:
                    cb_p.setCurrentIndex(pidx)
            self.sp_ai_max_steps.setValue(
                int(getattr(s, "ai_max_steps", DEFAULT_AI_MAX_STEPS) or DEFAULT_AI_MAX_STEPS)
            )
            cfg_txt = str(getattr(s, "ai_opencode_config", "") or "")
            if self.ed_opencode_json.toPlainText() != cfg_txt:
                self.ed_opencode_json.setPlainText(cfg_txt)
        finally:
            self._loading = False
        self.retranslate_ui(s.language)

    def current_settings(self) -> AppSettings:
        perms = {
            scope: str(cb_p.currentData() or "auto")
            for scope, cb_p in self._perm_combos.items()
        }
        return AppSettings(
            language=str(self.cb_language.currentData() or "en"),
            theme=str(self.cb_theme.currentData()),
            color_scheme=normalize_color_scheme(self.cb_color_scheme.currentData()),
            accent_color=self._custom_accent_color,
            text_color=self._custom_text_color,
            muted_text_color=self._custom_muted_color,
            default_layout=str(self.cb_layout.currentData()),
            show_left_pane=bool(self.sw_left_pane.isChecked()),
            show_right_pane=bool(self.sw_right_pane.isChecked()),
            right_panel_mode=str(self.cb_right_panel_mode.currentData() or "copilot"),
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
            ai_opencode_config=self.ed_opencode_json.toPlainText().strip(),
            ai_active_model=self._ai_active_model,
            ai_reasoning_effort=str(self.cb_ai_effort.currentData() or "auto"),
            ai_max_steps=int(self.sp_ai_max_steps.value()),
            ai_workspace_dir=self.ed_ai_workspace_dir.text().strip(),
            ai_permissions=perms,
        ).normalized()

    def _emit_changed(self) -> None:
        if self._loading:
            return
        cur = self.current_settings()
        if cur.language != get_language():
            set_language(cur.language)
            self.retranslate_ui(cur.language)
        self.settings_changed.emit(cur)
        resolved = resolve_palette(
            cur.theme,
            color_scheme=cur.color_scheme,
            accent_color=cur.accent_color,
            text_color=cur.text_color,
            muted_text_color=cur.muted_text_color,
        )
        if resolved != self._pal:
            self.apply_palette(resolved)

    def _on_reset(self) -> None:
        self.load_from_settings(default_settings())
        self._emit_changed()
