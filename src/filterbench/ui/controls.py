"""Custom modern desktop PySide6 controls for FilterBench.

Provides:
- :class:`ToggleSwitch`: modern pill toggle switch (``QCheckBox`` subclass)
- :class:`BlueCheckBox`: crisp rounded checkbox with contrast-safe checkmark
- :class:`CleanComboBox`: ``QComboBox`` with zero black popup-frame artifacts on macOS
- :class:`HairlineSplitter`: 6 px grab zone painting a crisp 1 px hairline + grip pill
- :func:`install_rounded_viewport`: smooth anti-aliased borderless rounded canvas corners
- :func:`polish_data_table` & :func:`autofit_table_columns`: unified Antigravity table chrome
- Vector icon generators for Left/Right sidebar toggles, Undo/Redo, and Settings gear
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QRegion,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListView,
    QMenu,
    QMenuBar,
    QSizePolicy,
    QSlider,
    QSplitter,
    QSplitterHandle,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionComboBox,
    QStylePainter,
    QWidget,
)

from .theme import DARK_PALETTE


def _theme_colors(pal: dict[str, Any]) -> dict[str, str]:
    is_dark = bool(pal.get("is_dark", True))
    return {
        "accent": pal.get("accent", "#2E8BFF"),
        "accent_hover": pal.get("accent_hover", "#52A0FF"),
        "accent_fg": pal.get("accent_fg", "#FFFFFF"),
        "text": pal.get("text", "#ECEEF2"),
        "muted": pal.get("muted", "#8E929E"),
        "track_off": "#434652" if is_dark else "#C6CAD3",
        "track_off_hover": "#545867" if is_dark else "#B0B6C2",
        "box_bg": pal.get("input_bg", "#1C1E24"),
        "box_border": "#525666" if is_dark else "#9EA5B4",
        "knob": "#FFFFFF",
        "knob_shadow": "#20000000" if is_dark else "#28000000",
    }


class ToggleSwitch(QCheckBox):
    """Modern pill toggle switch (100% QCheckBox API compatible)."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        compact: bool = True,
    ):
        super().__init__(text, parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._compact = compact
        self._hovered = False
        self._track_w = 30 if compact else 38
        self._track_h = 17 if compact else 22
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setSizePolicy(
            QSizePolicy.Fixed if not text else QSizePolicy.Minimum,
            QSizePolicy.Fixed,
        )

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        txt = self.text().replace("&&", "&")
        h = max(self._track_h + 6, fm.height() + 4)
        if not txt:
            return QSize(self._track_w + 2, h)
        text_w = fm.horizontalAdvance(txt)
        return QSize(self._track_w + 8 + text_w + 4, h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        c = _theme_colors(self._pal)
        inst = bool(self._pal.get("instrument_mode", False))

        enabled = self.isEnabled()
        checked = self.isChecked()

        tw = float(self._track_w)
        th = float(self._track_h)
        y0 = (self.height() - th) / 2.0
        x0 = 1.0
        track_rect = QRectF(x0, y0, tw, th)
        radius = 2.0 if inst else (th / 2.0)

        if checked:
            bg_col = QColor(c["accent_hover"] if (self._hovered and enabled) else c["accent"])
        elif inst:
            bg_col = QColor("#2C1A05" if (self._hovered and enabled) else "#1E1103")
        else:
            bg_col = QColor(c["track_off_hover"] if (self._hovered and enabled) else c["track_off"])
        if not enabled:
            bg_col.setAlpha(110)

        if inst:
            p.setPen(QPen(QColor(c["accent"] if checked else self._pal.get("border", "#5A360B")), 1.0))
        else:
            p.setPen(Qt.NoPen)
        p.setBrush(bg_col)
        p.drawRoundedRect(track_rect, radius, radius)

        # Crisp thumb (hardware square rocker in Sodium Vapor; circular thumb in standard themes)
        margin = 2.5 if inst else 2.0
        knob_d = th - 2.0 * margin
        knob_x = (x0 + tw - margin - knob_d) if checked else (x0 + margin)
        knob_y = y0 + margin

        if inst:
            knob_col = QColor("#070401" if checked else self._pal.get("text", "#FFB81C"))
            if not enabled:
                knob_col.setAlpha(140)
            p.setPen(Qt.NoPen)
            p.setBrush(knob_col)
            p.drawRect(QRectF(knob_x, knob_y, knob_d, knob_d))
        else:
            p.setBrush(QColor(0, 0, 0, 42 if enabled else 20))
            p.drawEllipse(QRectF(knob_x, knob_y + 0.8, knob_d, knob_d))

            knob_col = QColor(c["knob"])
            if not enabled:
                knob_col.setAlpha(190)
            p.setBrush(knob_col)
            p.drawEllipse(QRectF(knob_x, knob_y, knob_d, knob_d))

        # Optional text label to the right of the switch
        txt = self.text().replace("&&", "&")
        if txt:
            p.setFont(self.font())
            fg = QColor(c["text"] if enabled else c["muted"])
            p.setPen(fg)
            tx = int(x0 + tw + 8)
            p.drawText(
                QRectF(tx, 0, max(0.0, self.width() - tx), self.height()),
                Qt.AlignVCenter | Qt.AlignLeft,
                txt,
            )
        p.end()


class BlueCheckBox(QCheckBox):
    """Rounded accent checkbox with solid fill & crisp high-contrast checkmark."""

    def __init__(
        self,
        text: str = "",
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
    ):
        super().__init__(text, parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._hovered = False
        self._box = 15
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self.update()

    def sizeHint(self) -> QSize:
        fm = QFontMetrics(self.font())
        txt = self.text().replace("&&", "&")
        h = max(self._box + 6, fm.height() + 4)
        if not txt:
            return QSize(self._box + 4, h)
        return QSize(self._box + 7 + fm.horizontalAdvance(txt) + 4, h)

    def minimumSizeHint(self) -> QSize:
        return self.sizeHint()

    def hitButton(self, pos) -> bool:
        return self.rect().contains(pos)

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        c = _theme_colors(self._pal)

        enabled = self.isEnabled()
        checked = self.isChecked()

        bs = float(self._box)
        x0 = 1.5
        y0 = (self.height() - bs) / 2.0
        rect = QRectF(x0, y0, bs, bs)

        if checked:
            fill = QColor(c["accent_hover"] if (self._hovered and enabled) else c["accent"])
            if not enabled:
                fill.setAlpha(120)
            p.setPen(Qt.NoPen)
            p.setBrush(fill)
            p.drawRoundedRect(rect, 4.0, 4.0)

            # Crisp contrast-safe checkmark
            pen = QPen(QColor(c["accent_fg"]), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            p.setPen(pen)
            path = QPainterPath()
            path.moveTo(x0 + bs * 0.23, y0 + bs * 0.52)
            path.lineTo(x0 + bs * 0.43, y0 + bs * 0.72)
            path.lineTo(x0 + bs * 0.78, y0 + bs * 0.28)
            p.drawPath(path)
        else:
            bg = QColor(c["box_bg"])
            border = QColor(c["accent"] if (self._hovered and enabled) else c["box_border"])
            if not enabled:
                border.setAlpha(110)
            p.setBrush(bg)
            p.setPen(QPen(border, 1.3))
            p.drawRoundedRect(rect, 4.0, 4.0)

        txt = self.text().replace("&&", "&")
        if txt:
            p.setFont(self.font())
            fg = QColor(c["text"] if enabled else c["muted"])
            p.setPen(fg)
            tx = int(x0 + bs + 6.5)
            p.drawText(
                QRectF(tx, 0, max(0.0, self.width() - tx), self.height()),
                Qt.AlignVCenter | Qt.AlignLeft,
                txt,
            )
        p.end()


def _polish_combo_container(popup: QWidget) -> None:
    """Strip opaque square macOS frame from a QComboBox popup container."""
    popup.setObjectName("ComboPopupContainer")
    if not getattr(popup, "_fb_popup_polished", False):
        popup._fb_popup_polished = True
        popup.setWindowFlags(
            popup.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
        )
        popup.setAttribute(Qt.WA_TranslucentBackground, True)
        popup.setAutoFillBackground(False)
    popup.setStyleSheet(
        "QFrame#ComboPopupContainer { background: transparent; border: none; }"
    )


def polish_combo_popup(combo: QComboBox, min_width: int | None = None) -> None:
    """Eliminate macOS black corner artifacts behind rounded QComboBox popups."""
    view = combo.view()
    view.setObjectName("ComboPopupList")
    view.setFrameShape(view.Shape.NoFrame)
    if min_width is not None:
        view.setMinimumWidth(min_width)
    popup = view.window()
    if popup is not None and popup is not combo.window():
        _polish_combo_container(popup)


def _recolor_icon_pixmap(pm: QPixmap, color: QColor) -> QPixmap:
    out = QPixmap(pm.size())
    out.setDevicePixelRatio(pm.devicePixelRatio())
    out.fill(Qt.GlobalColor.transparent)
    p = QPainter(out)
    p.drawPixmap(0, 0, pm)
    p.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    p.fillRect(out.rect(), color)
    p.end()
    return out


def _tint_standard_menu_icons(
    menu: QMenu,
    fg_hex: str,
    sel_fg_hex: str,
    dis_fg_hex: str,
) -> None:
    """Ensure monochrome/standard Qt context-menu icons match the active Light/Dark theme."""
    if not fg_hex:
        return
    key = (fg_hex, sel_fg_hex, dis_fg_hex)
    fg_c = QColor(fg_hex)
    sel_c = QColor(sel_fg_hex or "#FFFFFF")
    dis_c = QColor(dis_fg_hex or fg_hex)
    for act in menu.actions():
        if act.isSeparator():
            continue
        base_ic = getattr(act, "_fb_orig_icon", None)
        if base_ic is None:
            ic = act.icon()
            if ic.isNull():
                continue
            # Only re-tint Qt standard / template / mask icons (e.g. macOS Copy/Select All SF Symbols)
            if not (ic.isMask() or bool(ic.name())):
                continue
            base_ic = QIcon(ic)
            act._fb_orig_icon = base_ic
        if getattr(act, "_fb_icon_theme_key", None) == key:
            continue
        pm = base_ic.pixmap(QSize(16, 16))
        if pm.isNull():
            continue
        tinted = QIcon()
        tinted.addPixmap(_recolor_icon_pixmap(pm, fg_c), QIcon.Mode.Normal, QIcon.State.Off)
        tinted.addPixmap(_recolor_icon_pixmap(pm, fg_c), QIcon.Mode.Normal, QIcon.State.On)
        tinted.addPixmap(_recolor_icon_pixmap(pm, sel_c), QIcon.Mode.Active, QIcon.State.Off)
        tinted.addPixmap(_recolor_icon_pixmap(pm, sel_c), QIcon.Mode.Active, QIcon.State.On)
        tinted.addPixmap(_recolor_icon_pixmap(pm, dis_c), QIcon.Mode.Disabled, QIcon.State.Off)
        act.setIcon(tinted)
        act._fb_icon_theme_key = key


def set_global_menu_qss(
    qss: str,
    *,
    fg: str = "",
    sel_fg: str = "#FFFFFF",
    dis_fg: str = "",
    app: QApplication | None = None,
) -> None:
    """Persist the active theme's QMenu stylesheet and icon colors on ``QApplication``."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return
    target_app._fb_menu_qss = str(qss or "")
    target_app._fb_menu_icon_colors = (str(fg or ""), str(sel_fg or "#FFFFFF"), str(dis_fg or ""))
    for tl in target_app.topLevelWidgets():
        if isinstance(tl, QMenu) and not isinstance(tl.parent(), QMenuBar):
            polish_menu_popup(tl)


def sync_app_theme_palette(
    pal: dict[str, Any],
    app: QApplication | None = None,
) -> None:
    """Sync QApplication's QPalette and Qt6 colorScheme hint with the active Light/Dark theme.

    Prevents macOS Dark Mode from injecting dark charcoal inactive text-selection
    highlights or white-on-white standard context-menu icons when using Light themes.
    """
    target_app = app or QApplication.instance()
    if target_app is None:
        return
    is_dark = bool(pal.get("is_dark", True))
    hints = target_app.styleHints() if hasattr(target_app, "styleHints") else None
    if hints is not None and hasattr(hints, "setColorScheme") and hasattr(Qt, "ColorScheme"):
        try:
            hints.setColorScheme(Qt.ColorScheme.Dark if is_dark else Qt.ColorScheme.Light)
        except Exception:
            pass
    from .theme import _blend_hex

    popup_bg = str(pal.get("popup_bg", pal["card_bg"]))
    sel_bg = QColor(
        _blend_hex(
            str(pal["accent"]),
            str(pal.get("card_bg", pal["window_bg"])) if is_dark else popup_bg,
            0.42 if is_dark else 0.24,
        )
    )
    sel_fg = QColor(str(pal["text"]))
    win_bg = QColor(str(pal["window_bg"]))
    base_bg = QColor(str(pal.get("input_bg", popup_bg)))
    txt_fg = QColor(str(pal["text"]))
    qpal = target_app.palette()
    for grp in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        qpal.setColor(grp, QPalette.ColorRole.Window, win_bg)
        qpal.setColor(grp, QPalette.ColorRole.WindowText, txt_fg)
        qpal.setColor(grp, QPalette.ColorRole.Base, base_bg)
        qpal.setColor(grp, QPalette.ColorRole.Text, txt_fg)
        qpal.setColor(grp, QPalette.ColorRole.Button, QColor(str(pal.get("pill_bg", base_bg.name()))))
        qpal.setColor(grp, QPalette.ColorRole.ButtonText, txt_fg)
        qpal.setColor(grp, QPalette.ColorRole.Highlight, sel_bg)
        qpal.setColor(grp, QPalette.ColorRole.HighlightedText, sel_fg)
    target_app.setPalette(qpal)


def polish_menu_popup(menu: QMenu) -> QMenu:
    """Eliminate opaque corner artifacts and prevent parent CSS from blanking QMenu popups."""
    if not getattr(menu, "_fb_popup_polished", False):
        menu._fb_popup_polished = True
        menu.setWindowFlags(
            menu.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
        )
        menu.setAttribute(Qt.WA_TranslucentBackground, True)
        menu.setAutoFillBackground(False)
    app = QApplication.instance()
    if app is not None and not getattr(menu, "_fb_custom_menu_qss", False):
        menu_qss = getattr(app, "_fb_menu_qss", "")
        if menu_qss and menu.styleSheet() != menu_qss:
            menu.setStyleSheet(menu_qss)
        ic_cols = getattr(app, "_fb_menu_icon_colors", None)
        if isinstance(ic_cols, tuple) and len(ic_cols) == 3:
            _tint_standard_menu_icons(menu, ic_cols[0], ic_cols[1], ic_cols[2])
    return menu


def set_global_tooltip_qss(
    qss: str,
    app: QApplication | None = None,
) -> None:
    """Persist the active theme's QToolTip stylesheet on ``QApplication`` so every
    ``QTipLabel`` (even unparented or across dialogs) uses the unified rounded style."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return
    target_app._fb_tooltip_qss = str(qss or "")
    for tl in target_app.topLevelWidgets():
        if tl.metaObject().className() == "QTipLabel":
            polish_tooltip_widget(tl)


def polish_tooltip_widget(tip: QWidget) -> None:
    """Remove macOS outer black rectangular frame, apply unified tooltip QSS, and clear extra margin."""
    if not getattr(tip, "_fb_popup_polished", False):
        tip._fb_popup_polished = True
        if not tip.isVisible():
            tip.setWindowFlags(
                Qt.ToolTip
                | Qt.FramelessWindowHint
                | Qt.NoDropShadowWindowHint
                | Qt.BypassGraphicsProxyWidget
            )
        tip.setAttribute(Qt.WA_TranslucentBackground, True)
        tip.setAutoFillBackground(False)
    app = QApplication.instance()
    tip_qss = getattr(app, "_fb_tooltip_qss", "") if app is not None else ""
    if tip_qss and tip.styleSheet() != tip_qss:
        tip.setStyleSheet(tip_qss)
    if hasattr(tip, "margin") and hasattr(tip, "setMargin") and tip.margin() != 0:
        tip.setMargin(0)
    if not tip.mask().isEmpty():
        tip.clearMask()


class GlobalPopupPolishFilter(QObject):
    """App-wide event filter eliminating macOS opaque corner/frame artifacts
    on ``QToolTip`` (``QTipLabel``), ``QMenu``, and ``QComboBox`` popups."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._polishing: set[int] = set()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype not in (QEvent.Polish, QEvent.Show, QEvent.Resize, QEvent.LayoutRequest):
            return False
        if not isinstance(obj, QWidget):
            return False
        oid = id(obj)
        if oid in self._polishing:
            return False
        cls_name = obj.metaObject().className()
        if cls_name == "QTipLabel":
            self._polishing.add(oid)
            try:
                was_margin = obj.margin() if hasattr(obj, "margin") else 0
                polish_tooltip_widget(obj)
                if etype in (QEvent.Show, QEvent.Resize, QEvent.LayoutRequest):
                    hint = obj.sizeHint()
                    if hint.isValid() and (
                        was_margin != 0
                        or obj.width() != hint.width()
                        or obj.height() != hint.height()
                    ):
                        obj.resize(hint)
                        if not obj.mask().isEmpty():
                            obj.clearMask()
            finally:
                self._polishing.discard(oid)
            return False
        if etype in (QEvent.Polish, QEvent.Show):
            if isinstance(obj, QMenu):
                if not isinstance(obj.parent(), QMenuBar):
                    self._polishing.add(oid)
                    try:
                        polish_menu_popup(obj)
                    finally:
                        self._polishing.discard(oid)
            elif etype == QEvent.Polish and cls_name == "QComboBoxPrivateContainer":
                self._polishing.add(oid)
                try:
                    _polish_combo_container(obj)
                finally:
                    self._polishing.discard(oid)
        return False


def install_global_popup_polish(
    app: QApplication | None = None,
) -> GlobalPopupPolishFilter | None:
    """Install the idempotent app-wide popup polish filter on ``QApplication``."""
    target_app = app or QApplication.instance()
    if target_app is None:
        return None
    existing = getattr(target_app, "_global_popup_polish_filter", None)
    if isinstance(existing, GlobalPopupPolishFilter):
        return existing
    flt = GlobalPopupPolishFilter(target_app)
    target_app.installEventFilter(flt)
    target_app._global_popup_polish_filter = flt
    return flt


class NoWheelEventFilter(QObject):
    """Ignore wheel / trackpad scroll on input fields so the containing panel scrolls instead."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Wheel:
            event.ignore()
            return True
        return False


def disable_wheel_scroll(root: QWidget) -> None:
    """Prevent mouse-wheel / touchpad scrolling from mutating spinboxes, combos, or sliders under *root*."""
    flt = getattr(root, "_no_wheel_filter", None)
    if flt is None:
        flt = NoWheelEventFilter(root)
        setattr(root, "_no_wheel_filter", flt)

    targets: list[QWidget] = []
    if isinstance(root, (QAbstractSpinBox, QComboBox, QSlider)):
        targets.append(root)
    for cls in (QAbstractSpinBox, QComboBox, QSlider):
        targets.extend(root.findChildren(cls))

    seen: set[int] = set()
    for w in targets:
        wid = id(w)
        if wid in seen:
            continue
        seen.add(wid)
        if getattr(w, "_no_wheel_installed", False):
            continue
        w.setFocusPolicy(Qt.StrongFocus)
        w.installEventFilter(flt)
        setattr(w, "_no_wheel_installed", True)


class CleanComboBox(QComboBox):
    """QComboBox with clean macOS rounded popup (zero black frame or gray item box)."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        min_popup_width: int | None = None,
        align_right: bool = False,
    ):
        super().__init__(parent)
        self._min_popup_width = min_popup_width
        self._align_right = bool(align_right)
        self.setFocusPolicy(Qt.StrongFocus)
        lv = QListView(self)
        lv.setObjectName("ComboPopupList")
        lv.setItemDelegate(QStyledItemDelegate(lv))
        lv.setFrameShape(QListView.NoFrame)
        lv.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.setView(lv)

    def set_align_right(self, align_right: bool) -> None:
        self._align_right = bool(align_right)
        self.updateGeometry()
        self.update()

    def wheelEvent(self, event) -> None:
        event.ignore()

    def _content_min_width(self) -> int:
        fm = self.fontMetrics()
        icon_pad = (max(self.iconSize().width(), 12) + 10) if not self.iconSize().isEmpty() else 0
        max_w = 0
        for i in range(self.count()):
            txt = self.itemText(i)
            if not txt:
                continue
            extra = icon_pad if not self.itemIcon(i).isNull() else 0
            max_w = max(max_w, fm.horizontalAdvance(txt) + extra)
        # Account for QSS left+right padding, drop-down arrow, borders, and macOS medium-weight glyph width.
        return max_w + 64 if max_w > 0 else 0

    def sizeHint(self):  # noqa: N802
        sz = super().sizeHint()
        if not self.isEditable() and (
            self._align_right or self.sizeAdjustPolicy() == QComboBox.AdjustToContents
        ):
            sz.setWidth(max(sz.width(), self._content_min_width()))
        return sz

    def minimumSizeHint(self):  # noqa: N802
        sz = super().minimumSizeHint()
        if not self.isEditable() and self.sizeAdjustPolicy() == QComboBox.AdjustToContents:
            sz.setWidth(max(sz.width(), self._content_min_width()))
        return sz

    def paintEvent(self, event) -> None:  # noqa: N802
        if not self._align_right or self.isEditable():
            super().paintEvent(event)
            return
        painter = QStylePainter(self)
        opt = QStyleOptionComboBox()
        self.initStyleOption(opt)
        text = opt.currentText
        icon = QIcon(opt.currentIcon)
        opt.currentText = ""
        opt.currentIcon = QIcon()
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, opt)
        edit_rect = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            opt,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        text_rect = edit_rect.adjusted(0, 0, -2, 0)
        fm = painter.fontMetrics()
        icon_w = 0
        icon_h = 0
        icon_gap = 6
        if not icon.isNull():
            isz = self.iconSize()
            icon_w = isz.width() if isz.width() > 0 else 16
            icon_h = isz.height() if isz.height() > 0 else 16
            avail_text_w = max(0, text_rect.width() - icon_w - icon_gap)
        else:
            avail_text_w = max(0, text_rect.width())
        elided = fm.elidedText(text, Qt.TextElideMode.ElideRight, avail_text_w)
        painter.drawItemText(
            text_rect,
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            opt.palette,
            self.isEnabled(),
            elided,
            QPalette.ColorRole.ButtonText,
        )
        if not icon.isNull() and icon_w > 0:
            tw = min(avail_text_w, fm.horizontalAdvance(elided))
            ix = text_rect.right() - tw - icon_gap - icon_w + 1
            iy = text_rect.top() + (text_rect.height() - icon_h) // 2
            mode = QIcon.Mode.Normal if self.isEnabled() else QIcon.Mode.Disabled
            icon.paint(
                painter,
                int(ix),
                int(iy),
                int(icon_w),
                int(icon_h),
                Qt.AlignmentFlag.AlignCenter,
                mode,
            )

    def required_popup_width(self) -> int:
        fm = QFontMetrics(self.view().font())
        icon_pad = self.iconSize().width() + 10 if not self.iconSize().isEmpty() else 0
        max_w = 0
        for i in range(self.count()):
            extra = icon_pad if not self.itemIcon(i).isNull() else 0
            max_w = max(max_w, fm.horizontalAdvance(self.itemText(i)) + extra)
        return max(self.width(), self._min_popup_width or 0, max_w + 56)

    def showPopup(self) -> None:
        polish_combo_popup(self, min_width=self.required_popup_width())
        super().showPopup()


# ---------------------------------------------------------------------------
# Crisp SF-Symbol-style Vector Icons (Sidebar Left/Right, Settings Gear, Undo)
# ---------------------------------------------------------------------------

def make_sidebar_icon(side: str, color: str, size: int = 16) -> QIcon:
    """Render an SF-Symbols-style ``sidebar.left`` or ``sidebar.right`` QIcon."""
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    col = QColor(color)
    pen = QPen(col, 1.35, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    outer = QRectF(1.5, 2.5, size - 3.0, size - 5.0)
    p.drawRoundedRect(outer, 2.6, 2.6)

    div_x = 6.2 if side == "left" else (size - 6.2)
    p.drawLine(QPointF(div_x, 2.7), QPointF(div_x, size - 2.7))

    thin = QPen(col, 1.15, Qt.SolidLine, Qt.RoundCap)
    p.setPen(thin)
    lx0 = 3.1 if side == "left" else (div_x + 1.5)
    lx1 = (div_x - 1.5) if side == "left" else (size - 3.1)
    for y in (5.3, 8.0, 10.7):
        p.drawLine(QPointF(lx0, y), QPointF(lx1, y))

    p.end()
    return QIcon(pm)


def make_gear_icon(color: str, size: int = 16) -> QIcon:
    """Render a crisp SF-Symbols-style Settings gear QIcon."""
    import math

    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    col = QColor(color)
    cx = cy = size / 2.0

    p.setPen(QPen(col, 2.1, Qt.SolidLine, Qt.RoundCap))
    for k in range(8):
        ang = k * (math.pi / 4.0)
        p.drawLine(
            QPointF(cx + 4.2 * math.cos(ang), cy + 4.2 * math.sin(ang)),
            QPointF(cx + 6.0 * math.cos(ang), cy + 6.0 * math.sin(ang)),
        )

    p.setPen(QPen(col, 1.55))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(cx, cy), 4.1, 4.1)

    p.setPen(QPen(col, 1.35))
    p.drawEllipse(QPointF(cx, cy), 1.6, 1.6)
    p.end()
    return QIcon(pm)


def make_undo_icon(color: str, size: int = 16, *, redo: bool = False) -> QIcon:
    """Render an SF-Symbols-style curved Undo (or Redo) arrow QIcon."""
    dpr = 2.0
    px = int(size * dpr)
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    if redo:
        p.translate(size, 0)
        p.scale(-1.0, 1.0)

    pen = QPen(QColor(color), 1.55, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.NoBrush)

    head = QPainterPath()
    head.moveTo(5.6, 3.0)
    head.lineTo(2.6, 5.8)
    head.lineTo(5.6, 8.6)
    p.drawPath(head)

    body = QPainterPath()
    body.moveTo(3.0, 5.8)
    body.lineTo(9.4, 5.8)
    body.arcTo(QRectF(5.8, 5.8, 7.2, 7.2), 90.0, -180.0)
    body.lineTo(5.2, 13.0)
    p.drawPath(body)

    p.end()
    return QIcon(pm)


# ---------------------------------------------------------------------------
# Unified Antigravity Data Table Helpers
# ---------------------------------------------------------------------------

def autofit_table_columns(
    table: Any,
    *,
    min_col_w: int = 44,
    max_col_w: int = 340,
    cell_pad: int = 20,
    header_pad: int = 24,
    min_widths: list[int] | None = None,
    stretch_last: bool | None = None,
    max_rows: int = 500,
) -> list[int]:
    """Fit every table column to its widest header or cell text (no silent truncation)."""
    if table is None:
        return []
    n_cols = int(table.columnCount())
    if n_cols <= 0:
        return []
    hh = table.horizontalHeader()
    hh.setSectionResizeMode(QHeaderView.Interactive)
    if stretch_last is not None:
        hh.setStretchLastSection(bool(stretch_last))
    hh.setMinimumSectionSize(min(34, int(min_col_w)))

    tbl_font = QFont(table.font())
    cell_fm = QFontMetrics(tbl_font)
    mono_font = QFont(tbl_font)
    mono_font.setStyleHint(QFont.Monospace)
    px_sz = tbl_font.pixelSize()
    mono_font.setPixelSize(max(11, px_sz if px_sz > 0 else 11))
    mono_fm = QFontMetrics(mono_font)

    hdr_font = QFont(hh.font())
    hdr_font.setWeight(QFont.DemiBold)
    hdr_fm = QFontMetrics(hdr_font)

    n_rows = min(int(table.rowCount()), int(max_rows))
    widths: list[int] = []
    for c in range(n_cols):
        floor = int(min_col_w)
        if min_widths is not None and c < len(min_widths):
            floor = max(floor, int(min_widths[c]))
        w = floor

        hdr_item = (
            table.horizontalHeaderItem(c)
            if hasattr(table, "horizontalHeaderItem")
            else None
        )
        hdr_txt = hdr_item.text() if hdr_item is not None else ""
        if hdr_txt:
            for ln in hdr_txt.splitlines() or [""]:
                w = max(w, hdr_fm.horizontalAdvance(ln) + int(header_pad))
        sec_sz = hh.sectionSizeFromContents(c)
        if sec_sz.isValid() and sec_sz.width() > 0:
            w = max(w, sec_sz.width() + 8)

        for r in range(n_rows):
            cw = table.cellWidget(r, c) if hasattr(table, "cellWidget") else None
            if cw is not None:
                hint_w = cw.sizeHint().width()
                if hint_w > 0:
                    w = max(w, hint_w + 14)
                continue
            it = table.item(r, c) if hasattr(table, "item") else None
            if it is None:
                continue
            txt = it.text()
            if not txt:
                continue
            it_font = it.font()
            use_fm = QFontMetrics(it_font) if it_font.bold() else cell_fm
            for ln in txt.splitlines() or [""]:
                w = max(
                    w,
                    use_fm.horizontalAdvance(ln) + int(cell_pad),
                    mono_fm.horizontalAdvance(ln) + int(cell_pad),
                )

        if n_rows > 0 and hasattr(table, "sizeHintForColumn"):
            sh = int(table.sizeHintForColumn(c))
            if sh > 0:
                w = max(w, sh + 10)

        w = min(max(floor, w), max(floor, int(max_col_w)))
        table.setColumnWidth(c, w)
        widths.append(w)
    return widths


def polish_data_table(
    table: Any,
    *,
    row_height: int = 26,
    alternating: bool = True,
    show_vertical_header: bool | None = None,
    header_align: Qt.AlignmentFlag | None = None,
    show_grid: bool = True,
) -> None:
    """Apply unified Antigravity table chrome, row cadence, and headers."""
    table.setAlternatingRowColors(bool(alternating))
    table.setShowGrid(bool(show_grid))
    table.setFrameShape(QFrame.StyledPanel)
    table.setWordWrap(False)
    table.setVerticalScrollMode(QAbstractItemView.ScrollPerPixel)
    table.setHorizontalScrollMode(QAbstractItemView.ScrollPerPixel)
    hh = table.horizontalHeader()
    hh.setHighlightSections(False)
    hh.setDefaultAlignment(
        header_align
        if header_align is not None
        else (Qt.AlignLeft | Qt.AlignVCenter)
    )
    vh = table.verticalHeader()
    vh.setHighlightSections(False)
    vh.setDefaultAlignment(Qt.AlignCenter)
    vh.setMinimumSectionSize(min(int(row_height), 24))
    vh.setDefaultSectionSize(int(row_height))
    if show_vertical_header is not None:
        vh.setVisible(bool(show_vertical_header))


# ---------------------------------------------------------------------------
# 1px Hairline Splitter with Discoverable Centered Grip Pill
# ---------------------------------------------------------------------------

class HairlineSplitterHandle(QSplitterHandle):
    """6 px hit-target splitter handle painting a crisp 1 px hairline + grip."""

    def __init__(self, orientation: Qt.Orientation, parent: QSplitter) -> None:
        super().__init__(orientation, parent)
        self._hovered = False
        self._pressed = False
        self.setMouseTracking(True)
        self.setAttribute(Qt.WA_Hover, True)
        self.setCursor(
            Qt.SplitHCursor if orientation == Qt.Horizontal else Qt.SplitVCursor
        )

    def _palette(self) -> dict[str, Any]:
        sp = self.splitter()
        pal = getattr(sp, "_palette", None)
        return pal if isinstance(pal, dict) else DARK_PALETTE

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._pressed = True
            self.update()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._pressed:
            self._pressed = False
            self.update()
        super().mouseReleaseEvent(event)

    def paintEvent(self, _event) -> None:
        pal = self._palette()
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        w = float(self.width())
        h = float(self.height())
        horiz = self.orientation() == Qt.Horizontal
        active = self._hovered or self._pressed

        line_col = QColor(
            pal.get("accent", "#2E8BFF")
            if active
            else pal.get("hairline", "#23252E")
        )
        p.setPen(Qt.NoPen)
        p.setBrush(line_col)
        thickness = 2.0 if active else 1.0
        if horiz:
            p.drawRect(QRectF((w - thickness) * 0.5, 0.0, thickness, h))
        else:
            p.drawRect(QRectF(0.0, (h - thickness) * 0.5, w, thickness))

        grip_col = QColor(
            pal.get("accent", "#2E8BFF")
            if active
            else pal.get("border", "#30333F")
        )
        p.setBrush(grip_col)
        if horiz and h >= 48.0:
            gw = 3.0 if active else 2.0
            gh = 30.0 if active else 22.0
            p.drawRoundedRect(
                QRectF((w - gw) * 0.5, (h - gh) * 0.5, gw, gh), 1.2, 1.2
            )
        elif not horiz and w >= 48.0:
            gw = 30.0 if active else 22.0
            gh = 3.0 if active else 2.0
            p.drawRoundedRect(
                QRectF((w - gw) * 0.5, (h - gh) * 0.5, gw, gh), 1.2, 1.2
            )
        p.end()


class HairlineSplitter(QSplitter):
    """QSplitter with an effortless 6 px grab zone and razor-clean 1 px line."""

    def __init__(
        self,
        orientation: Qt.Orientation = Qt.Horizontal,
        parent: QWidget | None = None,
        *,
        palette: dict[str, Any] | None = None,
        handle_width: int = 6,
    ) -> None:
        super().__init__(orientation, parent)
        self._palette: dict[str, Any] = dict(palette or DARK_PALETTE)
        self.setObjectName("HairlineSplitter")
        self.setHandleWidth(int(handle_width))
        self.setChildrenCollapsible(False)

    def createHandle(self) -> QSplitterHandle:
        return HairlineSplitterHandle(self.orientation(), self)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._palette = dict(palette or DARK_PALETTE)
        for idx in range(self.count()):
            h = self.handle(idx)
            if h is not None:
                h.update()
        self.update()


# ---------------------------------------------------------------------------
# Smooth Anti-Aliased Borderless Rounded Viewport Corners
# ---------------------------------------------------------------------------

VIEWPORT_CORNER_RADIUS: float = 10.0


def build_rounded_region(
    width: int, height: int, radius: float = VIEWPORT_CORNER_RADIUS
) -> QRegion:
    """Return a smooth high-resolution rounded-rectangle ``QRegion`` mask."""
    if width <= 2 or height <= 2:
        return QRegion()
    r = max(0.0, min(float(radius), 0.5 * min(width, height)))
    path = QPainterPath()
    path.addRoundedRect(QRectF(0.0, 0.0, float(width), float(height)), r, r)
    return QRegion(path.toFillPolygon().toPolygon())


class _RoundedViewportOverlay(QWidget):
    """Mouse-transparent anti-aliased corner smoother over a viewport canvas.

    Paints smooth outer corner spandrels in the surrounding chart-section
    background (``panel_bg`` / ``window_bg``) without any harsh 1-bit ``setMask``
    staircase or unwanted box border.
    """

    def __init__(
        self,
        parent: QWidget,
        *,
        palette: dict[str, Any] | None = None,
        radius: float = VIEWPORT_CORNER_RADIUS,
        show_border: bool = False,
    ) -> None:
        super().__init__(parent)
        self._pal: dict[str, Any] = dict(palette or DARK_PALETTE)
        self._radius = float(radius)
        self._show_border = bool(show_border)
        self.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setFocusPolicy(Qt.NoFocus)

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = dict(palette or DARK_PALETTE)
        self.update()

    def paintEvent(self, _event) -> None:
        w, h = float(self.width()), float(self.height())
        if w <= 2.0 or h <= 2.0:
            return
        r = max(0.0, min(self._radius, 0.5 * min(w, h)))
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)

        outer = QPainterPath()
        outer.addRect(QRectF(0.0, 0.0, w, h))
        inner = QPainterPath()
        inset = 0.5 if self._show_border else 0.0
        inner.addRoundedRect(
            QRectF(inset, inset, w - 2.0 * inset, h - 2.0 * inset), r, r
        )
        spandrels = outer.subtracted(inner)
        surround = str(
            self._pal.get("panel_bg", self._pal.get("window_bg", "#111216"))
        )
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(surround))
        p.drawPath(spandrels)

        if self._show_border:
            border_col = str(
                self._pal.get("hairline", self._pal.get("border", "#23252E"))
            )
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(border_col), 1.0))
            p.drawPath(inner)
        p.end()


class RoundedViewportDecorator(QObject):
    """Applies smooth anti-aliased rounded corners (no jagged mask) to any canvas."""

    def __init__(
        self,
        canvas: QWidget,
        *,
        palette: dict[str, Any] | None = None,
        radius: float = VIEWPORT_CORNER_RADIUS,
        show_border: bool = False,
    ) -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self._radius = float(radius)
        self._show_border = bool(show_border)
        self._overlay = _RoundedViewportOverlay(
            canvas,
            palette=palette,
            radius=self._radius,
            show_border=self._show_border,
        )
        canvas.clearMask()
        canvas.installEventFilter(self)
        self.sync()

    @property
    def radius(self) -> float:
        return self._radius

    @property
    def show_border(self) -> bool:
        return self._show_border

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._overlay.set_palette(palette)

    def sync(self) -> None:
        w, h = self._canvas.width(), self._canvas.height()
        if w > 2 and h > 2:
            self._overlay.setGeometry(0, 0, w, h)
            self._overlay.raise_()
            self._overlay.show()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if obj is self._canvas and event.type() in (
            QEvent.Resize,
            QEvent.Show,
            QEvent.Polish,
        ):
            self.sync()
        return False


def install_rounded_viewport(
    canvas: QWidget,
    *,
    palette: dict[str, Any] | None = None,
    radius: float = VIEWPORT_CORNER_RADIUS,
    show_border: bool = False,
) -> RoundedViewportDecorator:
    """Attach smooth anti-aliased rounded corners to a Matplotlib or QPainter canvas."""
    return RoundedViewportDecorator(
        canvas, palette=palette, radius=radius, show_border=show_border
    )


class ToastNotification(QFrame):
    """Floating transient confirmation pill that auto-hides."""

    def __init__(self, parent: QWidget, *, palette: dict[str, Any] | None = None):
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE
        self._kind: str = "success"
        self.setObjectName("ToastPill")
        self.setCursor(Qt.PointingHandCursor)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 7, 14, 7)
        lay.setSpacing(8)

        self._icon_lbl = QLabel("✓", self)
        self._icon_lbl.setAlignment(Qt.AlignCenter)
        self._icon_lbl.setFixedSize(18, 18)
        lay.addWidget(self._icon_lbl)

        self._text_lbl = QLabel("", self)
        self._text_lbl.setWordWrap(False)
        lay.addWidget(self._text_lbl)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)

        self.hide()
        self._apply_style()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette
        self._apply_style()

    def _apply_style(self) -> None:
        pal = self._pal
        is_dark = bool(pal.get("is_dark", True))
        if self._kind == "error":
            badge_bg = pal.get("err_color", "#FF5A52")
            border_col = pal.get("err_color", "#FF5A52")
            glyph = "!"
            badge_fg = "#FFFFFF"
        elif self._kind == "info":
            badge_bg = pal.get("accent", "#2E8BFF")
            border_col = pal.get("accent", "#2E8BFF")
            glyph = "i"
            badge_fg = pal.get("accent_fg", "#FFFFFF")
        else:
            badge_bg = "#30D158" if is_dark else "#18964B"
            border_col = "rgba(48, 209, 88, 0.55)" if is_dark else "rgba(24, 150, 75, 0.45)"
            glyph = "✓"
            badge_fg = "#FFFFFF"

        bg = "rgba(28, 30, 36, 0.96)" if is_dark else "rgba(255, 255, 255, 0.97)"
        fg = pal.get("text", "#ECEEF2")

        self.setStyleSheet(
            f"QFrame#ToastPill {{"
            f"  background-color: {bg};"
            f"  border: 1.2px solid {border_col};"
            f"  border-radius: 10px;"
            f"}}"
        )
        self._icon_lbl.setText(glyph)
        self._icon_lbl.setStyleSheet(
            f"background-color: {badge_bg};"
            f"color: {badge_fg};"
            f"border-radius: 9px;"
            f"font-size: 11px;"
            f"font-weight: 800;"
        )
        self._text_lbl.setStyleSheet(
            f"background: transparent;"
            f"color: {fg};"
            f"font-size: 12px;"
            f"font-weight: 600;"
        )

    def message(self) -> str:
        return self._text_lbl.text()

    def show_message(self, text: str, *, kind: str = "success", duration_ms: int = 2800) -> None:
        """Display ``text`` briefly and hide automatically after ``duration_ms``."""
        self._kind = kind
        self._apply_style()
        self._text_lbl.setText(text)
        self.adjustSize()
        self.reposition()
        self.show()
        self.raise_()
        self._timer.stop()
        if duration_ms > 0:
            self._timer.start(int(duration_ms))

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        pw, ph = parent.width(), parent.height()
        max_w = max(160, pw - 40)
        self.setMinimumWidth(0)
        self.setMaximumWidth(max_w)
        hint = self.sizeHint()
        w = min(hint.width(), max_w)
        h = hint.height()
        self.resize(w, h)
        x = max(12, (pw - w) // 2)
        y = max(56, ph - h - 34)
        self.move(x, y)

    def mousePressEvent(self, event) -> None:
        self._timer.stop()
        self.hide()
        super().mousePressEvent(event)


_DISCLOSURE_PIXMAP_CACHE: dict[tuple[bool, str, int], QPixmap] = {}
_DISCLOSURE_ICON_CACHE: dict[tuple[bool, str, int], QIcon] = {}


def make_disclosure_pixmap(
    expanded: bool,
    color: str = "#7A8294",
    size: int = 16,
) -> QPixmap:
    """Crisp 2x HiDPI filled expand/collapse disclosure triangle pixmap."""
    key = (bool(expanded), str(color), int(size))
    cached = _DISCLOSURE_PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached
    dpr = 2.0
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    c = float(size) * 0.5
    s = float(size) / 16.0
    tri = QPainterPath()
    if expanded:
        tri.moveTo(c - 5.6 * s, c - 3.1 * s)
        tri.lineTo(c + 5.6 * s, c - 3.1 * s)
        tri.lineTo(c, c + 4.3 * s)
    else:
        tri.moveTo(c - 3.1 * s, c - 5.6 * s)
        tri.lineTo(c + 4.3 * s, c)
        tri.lineTo(c - 3.1 * s, c + 5.6 * s)
    tri.closeSubpath()
    p.fillPath(tri, QColor(color))
    p.end()
    _DISCLOSURE_PIXMAP_CACHE[key] = pm
    return pm


def make_disclosure_icon(
    expanded: bool,
    color: str = "#7A8294",
    size: int = 16,
) -> QIcon:
    """Crisp HiDPI vector expand/collapse triangle icon."""
    key = (bool(expanded), str(color), int(size))
    cached = _DISCLOSURE_ICON_CACHE.get(key)
    if cached is not None:
        return cached
    icon = QIcon(make_disclosure_pixmap(expanded, color=color, size=size))
    _DISCLOSURE_ICON_CACHE[key] = icon
    return icon


def clear_widget_hover(widget: QWidget | None) -> None:
    """Clear stale macOS/Qt ``:hover`` / ``WA_UnderMouse`` state after a Popup closes."""
    if widget is None:
        return
    try:
        widget.setAttribute(Qt.WidgetAttribute.WA_UnderMouse, False)
        if hasattr(widget, "setDown"):
            widget.setDown(False)
        QApplication.sendEvent(widget, QEvent(QEvent.Type.Leave))
        st = widget.style()
        if st is not None:
            st.unpolish(widget)
            st.polish(widget)
        widget.update()
    except RuntimeError:
        pass

