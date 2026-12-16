"""Custom Apple/Xcode-styled PySide6 controls for FilterBench.

Provides:
- :class:`ToggleSwitch`: iOS / macOS Xcode pill toggle switch (``QCheckBox`` subclass)
- :class:`BlueCheckBox`: macOS Apple-Blue rounded checkbox with crisp white checkmark
- :class:`CleanComboBox`: ``QComboBox`` with zero black popup-frame artifacts on macOS
- Vector icon generators for SF-Symbol-style Left/Right sidebar toggles and Settings gear
"""
from __future__ import annotations

from typing import Any

from PySide6.QtCore import QEvent, QObject, QPointF, QRectF, QSize, Qt, QTimer
from PySide6.QtGui import QColor, QFontMetrics, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListView,
    QMenu,
    QSizePolicy,
    QSlider,
    QStyledItemDelegate,
    QWidget,
)

from .theme import DARK_PALETTE


def _theme_colors(pal: dict[str, Any]) -> dict[str, str]:
    is_dark = bool(pal.get("is_dark", True))
    return {
        "accent": pal.get("accent", "#0A84FF"),
        "accent_hover": pal.get("accent_hover", "#409CFF"),
        "text": pal.get("text", "#F5F5F7"),
        "muted": pal.get("muted", "#9898A2"),
        "track_off": "#434652" if is_dark else "#C6CAD3",
        "track_off_hover": "#545867" if is_dark else "#B0B6C2",
        "box_bg": pal.get("input_bg", "#17181D"),
        "box_border": "#525666" if is_dark else "#9EA5B4",
        "knob": "#FFFFFF",
        "knob_shadow": "#20000000" if is_dark else "#28000000",
    }


class ToggleSwitch(QCheckBox):
    """iOS / macOS Xcode-style pill toggle switch (100% QCheckBox API compatible).

    Supports both compact inline switches (track on left, optional text on right)
    and Xcode Settings-row switches (switch-only or label on left).
    """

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

        enabled = self.isEnabled()
        checked = self.isChecked()

        tw = float(self._track_w)
        th = float(self._track_h)
        y0 = (self.height() - th) / 2.0
        x0 = 1.0
        track_rect = QRectF(x0, y0, tw, th)
        radius = th / 2.0

        if checked:
            bg_col = QColor(c["accent_hover"] if (self._hovered and enabled) else c["accent"])
        else:
            bg_col = QColor(c["track_off_hover"] if (self._hovered and enabled) else c["track_off"])
        if not enabled:
            bg_col.setAlpha(110)

        p.setPen(Qt.NoPen)
        p.setBrush(bg_col)
        p.drawRoundedRect(track_rect, radius, radius)

        # Crisp white circular thumb with subtle shadow
        margin = 2.0
        knob_d = th - 2.0 * margin
        knob_x = (x0 + tw - margin - knob_d) if checked else (x0 + margin)
        knob_y = y0 + margin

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
    """Apple macOS rounded checkbox with solid blue fill & crisp white checkmark."""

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

            # Crisp vector white tick
            pen = QPen(QColor("#FFFFFF"), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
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


def polish_combo_popup(combo: QComboBox, min_width: int | None = None) -> None:
    """Eliminate macOS black corner artifacts behind rounded QComboBox popups."""
    view = combo.view()
    view.setObjectName("ComboPopupList")
    view.setFrameShape(view.Shape.NoFrame)
    if min_width is not None:
        view.setMinimumWidth(min_width)
    popup = view.window()
    if popup is not None and popup is not combo.window():
        popup.setObjectName("ComboPopupContainer")
        popup.setWindowFlags(popup.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        popup.setAttribute(Qt.WA_TranslucentBackground, True)
        popup.setStyleSheet("QFrame#ComboPopupContainer { background: transparent; border: none; }")


def polish_menu_popup(menu: QMenu) -> QMenu:
    """Eliminate opaque square corner artifacts behind rounded QMenu popups on macOS & Windows."""
    menu.setWindowFlags(
        menu.windowFlags() | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint
    )
    menu.setAttribute(Qt.WA_TranslucentBackground, True)
    return menu


class NoWheelEventFilter(QObject):
    """Ignore wheel / trackpad scroll on input fields so the containing panel scrolls instead."""

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Wheel:
            event.ignore()
            return True
        return False


def disable_wheel_scroll(root: QWidget) -> None:
    """Prevent mouse-wheel / touchpad scrolling from mutating spinboxes, combos, or sliders under *root*.

    Ignored wheel events bubble naturally to any enclosing ``QScrollArea`` so
    two-finger trackpad scrolling over inspector fields smoothly scrolls the
    panel content without accidentally changing parameter values.
    """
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

    def __init__(self, parent: QWidget | None = None, *, min_popup_width: int | None = None):
        super().__init__(parent)
        self._min_popup_width = min_popup_width
        self.setFocusPolicy(Qt.StrongFocus)
        lv = QListView(self)
        lv.setObjectName("ComboPopupList")
        lv.setItemDelegate(QStyledItemDelegate(lv))
        lv.setFrameShape(QListView.NoFrame)
        lv.setVerticalScrollMode(QListView.ScrollPerPixel)
        self.setView(lv)

    def wheelEvent(self, event) -> None:
        event.ignore()

    def required_popup_width(self) -> int:
        fm = QFontMetrics(self.view().font())
        max_w = 0
        for i in range(self.count()):
            max_w = max(max_w, fm.horizontalAdvance(self.itemText(i)))
        return max(self.width(), self._min_popup_width or 0, max_w + 48)

    def showPopup(self) -> None:
        polish_combo_popup(self, min_width=self.required_popup_width())
        super().showPopup()


# ---------------------------------------------------------------------------
# Crisp SF-Symbol-style Vector Icons (Sidebar Left/Right & Settings Gear)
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

    # Outer rounded frame
    outer = QRectF(1.5, 2.5, size - 3.0, size - 5.0)
    p.drawRoundedRect(outer, 2.6, 2.6)

    # Sidebar divider & subtle horizontal item lines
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

    # 8 rounded teeth
    p.setPen(QPen(col, 2.1, Qt.SolidLine, Qt.RoundCap))
    for k in range(8):
        ang = k * (math.pi / 4.0)
        p.drawLine(
            QPointF(cx + 4.2 * math.cos(ang), cy + 4.2 * math.sin(ang)),
            QPointF(cx + 6.0 * math.cos(ang), cy + 6.0 * math.sin(ang)),
        )

    # Outer ring
    p.setPen(QPen(col, 1.55))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QPointF(cx, cy), 4.1, 4.1)

    # Center hole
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

    # Arrowhead pointing left at top-left
    head = QPainterPath()
    head.moveTo(5.6, 3.0)
    head.lineTo(2.6, 5.8)
    head.lineTo(5.6, 8.6)
    p.drawPath(head)

    # Curved return tail sweeping right and down
    body = QPainterPath()
    body.moveTo(3.0, 5.8)
    body.lineTo(9.4, 5.8)
    body.arcTo(QRectF(5.8, 5.8, 7.2, 7.2), 90.0, -180.0)
    body.lineTo(5.2, 13.0)
    p.drawPath(body)

    p.end()
    return QIcon(pm)


class ToastNotification(QFrame):
    """Floating macOS/Xcode-style transient confirmation pill that auto-hides."""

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
            badge_bg = pal.get("err_color", "#FF453A")
            border_col = pal.get("err_color", "#FF453A")
            glyph = "!"
        elif self._kind == "info":
            badge_bg = pal.get("accent", "#0A84FF")
            border_col = pal.get("accent", "#0A84FF")
            glyph = "i"
        else:
            badge_bg = "#30D158" if is_dark else "#18964B"
            border_col = "rgba(48, 209, 88, 0.55)" if is_dark else "rgba(24, 150, 75, 0.45)"
            glyph = "✓"

        bg = "rgba(32, 34, 42, 0.96)" if is_dark else "rgba(255, 255, 255, 0.97)"
        fg = pal.get("text", "#F5F5F7")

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
            f"color: #FFFFFF;"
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


