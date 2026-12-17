"""Popup dialogs for interactive component editing (Schematic/BOM) and custom presets."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PySide6.QtCore import QLocale, Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..eseries import nearest
from ..presets import (
    BUILTIN_PRESETS,
    PRESET_GROUPS,
    load_user_presets,
    localize_preset_group,
)
from ..schematic import format_si
from .controls import BlueCheckBox, CleanComboBox, ToggleSwitch, disable_wheel_scroll
from .i18n import get_language, tr, tr_fmt
from .theme import DARK_PALETTE, build_qss


_UNIT_SCALES: dict[str, list[tuple[str, float]]] = {
    "H": [("pH", 1e-12), ("nH", 1e-9), ("µH", 1e-6), ("mH", 1e-3), ("H", 1.0)],
    "F": [("fF", 1e-15), ("pF", 1e-12), ("nF", 1e-9), ("µF", 1e-6), ("mF", 1e-3), ("F", 1.0)],
    "Ω": [("mΩ", 1e-3), ("Ω", 1.0), ("kΩ", 1e3), ("MΩ", 1e6)],
    "Hz": [("mHz", 1e-3), ("Hz", 1.0), ("kHz", 1e3), ("MHz", 1e6), ("GHz", 1e9)],
}


def _best_scale_index(value: float, unit: str) -> int:
    scales = _UNIT_SCALES.get(unit, [(unit, 1.0)])
    av = abs(value)
    best = 0
    for idx, (_lbl, sc) in enumerate(scales):
        if av >= sc * 0.999:
            best = idx
    return best


@dataclass(frozen=True)
class ComponentEditResult:
    """Validated values returned from :class:`ComponentEditDialog`."""

    value: float
    q_value: float | None = None
    apply_all_q: bool = False
    sync_r0: bool = False


class ComponentEditDialog(QDialog):
    """Popup editor for tuning a Schematic or BOM component value and Q factor."""

    def __init__(
        self,
        *,
        refdes: str,
        kind_label: str,
        current_value: float,
        unit: str,
        ideal_value: float | None = None,
        allow_q: bool = False,
        current_q: float | None = None,
        q_label: str = "Quality Factor Q",
        allow_apply_all_q: bool = False,
        allow_sync_r0: bool = False,
        default_sync_r0: bool = True,
        extra_hint: str = "",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._unit = unit
        self._scales = _UNIT_SCALES.get(unit, [(unit, 1.0)])
        self._ideal_value = ideal_value
        self._allow_q = allow_q
        self._allow_sync_r0 = allow_sync_r0
        self._current_scale = self._scales[_best_scale_index(current_value, unit)][1]
        self._updating_scale = False

        self.setWindowTitle(tr_fmt("Edit Component — {refdes}", refdes=refdes))
        self.setMinimumWidth(420)
        self.setStyleSheet(build_qss(palette or DARK_PALETTE))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        # Header card
        head = QFrame(self)
        head.setObjectName("OverlayBar")
        hlay = QHBoxLayout(head)
        hlay.setContentsMargins(10, 8, 10, 8)
        lbl_ref = QLabel(f"<b>{refdes}</b> — {kind_label}", head)
        hlay.addWidget(lbl_ref, 1)
        if ideal_value is not None:
            lbl_id = QLabel(tr_fmt("Ideal: {val}", val=format_si(ideal_value, unit, 4)), head)
            lbl_id.setObjectName("BrandBadge")
            hlay.addWidget(lbl_id)
        lay.addWidget(head)

        if extra_hint:
            hint_lbl = QLabel(extra_hint, self)
            hint_lbl.setObjectName("MutedLabel")
            hint_lbl.setWordWrap(True)
            lay.addWidget(hint_lbl)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        # Value + SI unit row
        val_wrap = QWidget(self)
        val_wrap.setObjectName("RowWrap")
        vh = QHBoxLayout(val_wrap)
        vh.setContentsMargins(0, 0, 0, 0)
        vh.setSpacing(6)

        self.sp_val = QDoubleSpinBox(val_wrap)
        self.sp_val.setLocale(QLocale.c())
        self.sp_val.setRange(1e-6, 1e12)
        self.sp_val.setDecimals(4)
        self.sp_val.setSingleStep(1.0)
        self.sp_val.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self.cb_unit = CleanComboBox(val_wrap, min_popup_width=82)
        self.cb_unit.setObjectName("UnitCombo")
        self.cb_unit.setFixedWidth(74)
        for lbl, sc in self._scales:
            self.cb_unit.addItem(lbl, sc)
        best_idx = _best_scale_index(current_value, unit)
        self.cb_unit.setCurrentIndex(best_idx)
        self._current_scale = self._scales[best_idx][1]
        self.sp_val.setValue(current_value / self._current_scale)
        self.cb_unit.currentIndexChanged.connect(self._on_unit_changed)

        vh.addWidget(self.sp_val, 1)
        vh.addWidget(self.cb_unit)
        form.addRow(tr("Value"), val_wrap)

        # Quick E-series snap buttons + Reset
        snap_wrap = QWidget(self)
        snap_wrap.setObjectName("RowWrap")
        sh = QHBoxLayout(snap_wrap)
        sh.setContentsMargins(0, 0, 0, 0)
        sh.setSpacing(6)
        for ser in ("E12", "E24", "E96"):
            btn = QPushButton(tr_fmt("Snap {ser}", ser=ser), snap_wrap)
            btn.setObjectName("ToolButton")
            btn.clicked.connect(lambda _c=False, s=ser: self._snap_to(s))
            sh.addWidget(btn)
        if ideal_value is not None:
            btn_rst = QPushButton(tr("Reset Ideal"), snap_wrap)
            btn_rst.setObjectName("ToolButton")
            btn_rst.clicked.connect(self._reset_ideal)
            sh.addWidget(btn_rst)
        sh.addStretch(1)
        form.addRow(tr("Quick Set"), snap_wrap)

        # Optional Q factor editor
        pal_use = palette or DARK_PALETTE
        self.ck_q: QCheckBox | None = None
        self.sp_q: QDoubleSpinBox | None = None
        self.ck_apply_all_q: QCheckBox | None = None
        if allow_q:
            q_wrap = QWidget(self)
            q_wrap.setObjectName("RowWrap")
            qh = QHBoxLayout(q_wrap)
            qh.setContentsMargins(0, 0, 0, 0)
            qh.setSpacing(8)
            self.ck_q = ToggleSwitch(tr("Finite"), q_wrap, palette=pal_use, compact=True)
            self.ck_q.setChecked(current_q is not None)
            self.sp_q = QDoubleSpinBox(q_wrap)
            self.sp_q.setLocale(QLocale.c())
            self.sp_q.setRange(1.0, 100000.0)
            self.sp_q.setDecimals(1)
            self.sp_q.setValue(float(current_q) if current_q is not None else (130.0 if unit == "H" else 300.0))
            self.sp_q.setEnabled(current_q is not None)
            self.ck_q.toggled.connect(self.sp_q.setEnabled)
            qh.addWidget(self.ck_q)
            qh.addWidget(self.sp_q, 1)
            form.addRow(tr(q_label), q_wrap)

            if allow_apply_all_q:
                apply_lbl = (
                    "Apply Q to all inductors && sync Left Panel"
                    if unit == "H"
                    else "Apply Q to all capacitors && sync Left Panel"
                )
                self.ck_apply_all_q = BlueCheckBox(tr(apply_lbl), self, palette=pal_use)
                self.ck_apply_all_q.setChecked(False)
                form.addRow("", self.ck_apply_all_q)

        # Optional R0 sync checkbox for RS / RL
        self.ck_sync_r0: QCheckBox | None = None
        if allow_sync_r0:
            self.ck_sync_r0 = BlueCheckBox(
                tr("Sync termination R0 in Left Panel (updates both RS && RL)"), self, palette=pal_use
            )
            self.ck_sync_r0.setChecked(default_sync_r0)
            form.addRow("", self.ck_sync_r0)

        lay.addLayout(form)

        # Dialog action buttons
        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        btn_cancel = QPushButton(tr("Cancel"), self)
        btn_cancel.clicked.connect(self.reject)
        btn_apply = QPushButton(tr("Apply && Update"), self)
        btn_apply.setObjectName("PrimaryButton")
        btn_apply.setDefault(True)
        btn_apply.clicked.connect(self.accept)
        btn_row.addWidget(btn_cancel)
        btn_row.addWidget(btn_apply)
        lay.addLayout(btn_row)
        disable_wheel_scroll(self)

    def _on_unit_changed(self) -> None:
        if self._updating_scale:
            return
        new_scale = float(self.cb_unit.currentData())
        raw = self.sp_val.value() * self._current_scale
        self._current_scale = new_scale
        self._updating_scale = True
        try:
            self.sp_val.setValue(raw / new_scale)
        finally:
            self._updating_scale = False

    def _set_raw_value(self, raw: float) -> None:
        idx = _best_scale_index(raw, self._unit)
        self._updating_scale = True
        try:
            self.cb_unit.setCurrentIndex(idx)
            self._current_scale = self._scales[idx][1]
            self.sp_val.setValue(raw / self._current_scale)
        finally:
            self._updating_scale = False

    def _snap_to(self, series: str) -> None:
        raw = self.raw_value()
        if raw <= 0:
            return
        snapped, _ = nearest(raw, series)
        self._set_raw_value(snapped)

    def _reset_ideal(self) -> None:
        if self._ideal_value is not None:
            self._set_raw_value(self._ideal_value)

    def raw_value(self) -> float:
        return float(self.sp_val.value()) * float(self.cb_unit.currentData())

    def result_data(self) -> ComponentEditResult:
        q_val: float | None = None
        if self._allow_q and self.ck_q is not None and self.sp_q is not None:
            q_val = float(self.sp_q.value()) if self.ck_q.isChecked() else None
        apply_all = bool(self.ck_apply_all_q.isChecked()) if self.ck_apply_all_q is not None else False
        sync_r0 = bool(self.ck_sync_r0.isChecked()) if self.ck_sync_r0 is not None else False
        return ComponentEditResult(
            value=self.raw_value(),
            q_value=q_val,
            apply_all_q=apply_all,
            sync_r0=sync_r0,
        )


class SavePresetDialog(QDialog):
    """Dialog to save the current filter workbench state as a categorized user preset."""

    def __init__(
        self,
        *,
        default_name: str,
        default_group: str = "Custom User Presets",
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setWindowTitle(tr("Save Current Design as Preset"))
        self.setMinimumWidth(420)
        self.setStyleSheet(build_qss(palette or DARK_PALETTE))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        form = QFormLayout()
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        self.ed_name = QLineEdit(default_name, self)
        self.ed_name.setPlaceholderText(tr("e.g., 144 MHz 2m Bandpass (Q=140)"))
        form.addRow(tr("Preset Name"), self.ed_name)

        self.cb_group = CleanComboBox(self)
        lang = get_language()
        for grp in PRESET_GROUPS:
            self.cb_group.addItem(localize_preset_group(grp, lang), grp)
        idx = self.cb_group.findData(default_group)
        if idx >= 0:
            self.cb_group.setCurrentIndex(idx)
        form.addRow(tr("Group"), self.cb_group)

        self.ed_notes = QLineEdit(self)
        self.ed_notes.setPlaceholderText(tr("Optional engineering notes or target spec"))
        form.addRow(tr("Notes"), self.ed_notes)

        lay.addLayout(form)

        row = QHBoxLayout()
        row.addStretch(1)
        btn_cancel = QPushButton(tr("Cancel"), self)
        btn_cancel.clicked.connect(self.reject)
        btn_save = QPushButton(tr("Save Preset"), self)
        btn_save.setObjectName("PrimaryButton")
        btn_save.setDefault(True)
        btn_save.clicked.connect(self._on_accept)
        row.addWidget(btn_cancel)
        row.addWidget(btn_save)
        lay.addLayout(row)
        disable_wheel_scroll(self)

    def _on_accept(self) -> None:
        if not self.ed_name.text().strip():
            self.ed_name.setFocus()
            return
        self.accept()

    def values(self) -> tuple[str, str, str]:
        return (
            self.ed_name.text().strip(),
            str(self.cb_group.currentData() or "Custom User Presets"),
            self.ed_notes.text().strip(),
        )


class ManagePresetsDialog(QDialog):
    """Dialog for inspecting and removing user-added presets while keeping built-ins protected."""

    remove_requested = Signal(str)

    def __init__(
        self,
        *,
        user_presets_path: str | Path | None = None,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self._user_presets_path = user_presets_path
        self._pal = palette or DARK_PALETTE
        self._remove_buttons: dict[str, QPushButton] = {}
        self.setWindowTitle(tr("Manage Custom Presets"))
        self.setMinimumSize(500, 360)
        self.resize(540, 420)
        self.setStyleSheet(build_qss(self._pal))

        lay = QVBoxLayout(self)
        lay.setContentsMargins(16, 14, 16, 12)
        lay.setSpacing(10)

        lbl_intro = QLabel(
            tr(
                "Remove your custom saved presets below. Built-in FilterBench presets are protected "
                "and always remain available."
            ),
            self,
        )
        lbl_intro.setObjectName("MutedLabel")
        lbl_intro.setWordWrap(True)
        lay.addWidget(lbl_intro)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.NoFrame)
        lay.addWidget(self._scroll, 1)

        foot = QHBoxLayout()
        foot.setSpacing(8)
        self.lbl_counts = QLabel("", self)
        self.lbl_counts.setObjectName("MutedLabel")
        foot.addWidget(self.lbl_counts, 1)

        btn_done = QPushButton(tr("Done"), self)
        btn_done.setObjectName("PrimaryButton")
        btn_done.setDefault(True)
        btn_done.clicked.connect(self.accept)
        foot.addWidget(btn_done)
        lay.addLayout(foot)

        self.refresh()

    def refresh(self) -> None:
        """Rebuild the custom presets list from disk."""
        user_items = load_user_presets(self._user_presets_path)
        self._remove_buttons = {}

        container = QWidget(self._scroll)
        container.setObjectName("SidebarInner")
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(2, 2, 8, 4)
        vlay.setSpacing(8)

        if not user_items:
            empty_card = QFrame(container)
            empty_card.setObjectName("SettingsCard")
            elay = QVBoxLayout(empty_card)
            elay.setContentsMargins(16, 22, 16, 22)
            lbl_empty = QLabel(
                tr(
                    "No custom user presets saved yet.\n"
                    "Click + next to the preset selector in the toolbar to save your current design."
                ),
                empty_card,
            )
            lbl_empty.setObjectName("MutedLabel")
            lbl_empty.setAlignment(Qt.AlignCenter)
            lbl_empty.setWordWrap(True)
            elay.addWidget(lbl_empty)
            vlay.addWidget(empty_card)
        else:
            card = QFrame(container)
            card.setObjectName("SettingsCard")
            clay = QVBoxLayout(card)
            clay.setContentsMargins(14, 6, 14, 6)
            clay.setSpacing(0)

            for idx, ex in enumerate(user_items):
                if idx > 0:
                    div = QFrame(card)
                    div.setObjectName("SettingsDivider")
                    clay.addWidget(div)

                row_w = QWidget(card)
                row_w.setObjectName("RowWrap")
                rlay = QHBoxLayout(row_w)
                rlay.setContentsMargins(0, 8, 0, 8)
                rlay.setSpacing(12)

                txt_col = QVBoxLayout()
                txt_col.setContentsMargins(0, 0, 0, 0)
                txt_col.setSpacing(2)
                lbl_t = QLabel(f"★ {ex['title']}", row_w)
                lbl_t.setObjectName("SettingsTitle")
                lbl_t.setWordWrap(True)
                txt_col.addWidget(lbl_t)

                sub_parts = [localize_preset_group(ex.get("group", "Custom User Presets"), get_language())]
                if ex.get("specs"):
                    sub_parts.append(ex["specs"])
                lbl_d = QLabel(" · ".join(sub_parts), row_w)
                lbl_d.setObjectName("SettingsDesc")
                lbl_d.setWordWrap(True)
                txt_col.addWidget(lbl_d)
                rlay.addLayout(txt_col, 1)

                key = ex["key"]
                btn_rm = QPushButton(tr("Remove"), row_w)
                btn_rm.setObjectName("ToolButton")
                btn_rm.setToolTip(tr_fmt("Remove custom preset '{title}'", title=ex["title"]))
                btn_rm.clicked.connect(lambda _chk=False, k=key: self.remove_requested.emit(k))
                rlay.addWidget(btn_rm, 0, Qt.AlignRight | Qt.AlignVCenter)
                self._remove_buttons[key] = btn_rm
                clay.addWidget(row_w)

            vlay.addWidget(card)

        vlay.addStretch(1)
        self._scroll.setWidget(container)
        if get_language() == "ru":
            self.lbl_counts.setText(
                tr_fmt(
                    "{n_user} custom presets · {n_builtin} built-in presets protected",
                    n_user=len(user_items),
                    n_builtin=len(BUILTIN_PRESETS),
                )
            )
        else:
            noun = "preset" if len(user_items) == 1 else "presets"
            self.lbl_counts.setText(
                f"{len(user_items)} custom {noun} · {len(BUILTIN_PRESETS)} built-in presets protected"
            )
