"""Antigravity-style floating popovers & crisp vector icons for FilterBench AI Copilot.

Provides frameless floating popovers calibrated to ``ui/theme.py``:
- :class:`ModelPickerPopup`: Cascading Model + Thinking Effort double popover
  with dynamic right -> left -> overlap placement.
- :class:`EffortPickerPopup`: Standalone reasoning effort selector.
- :class:`ThreadPickerPopup`: Conversation switcher grouped into Pinned and
  Recent sections with a 3-dot (⋮) cascading menu (Pin, Rename, Folder, Delete).
- :class:`AddContextPopup`: ``+`` Add Context menu for attaching filter projects
  (`.fbench.json`, `.ftr`), Touchstone `.s2p`/`.s1p`, SPICE `.cir`, or folders.
- :class:`SlashCommandPalette`: Inline slash-command autocomplete palette.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime
from typing import Any

from PySide6.QtCore import QPoint, QPointF, QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import (
    QColor,
    QCursor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from ..ai.commands import SlashCommandSpec
from ..ai.config import ChatThread, ModelEndpoint
from ..ai.context import format_context_limit
from .controls import clear_widget_hover, make_gear_icon

_ICON_DPR = 2.0


def _fmt_ctx(limit: int) -> str:
    return format_context_limit(limit)


def _short_age(iso_ts: str | None, *, ru: bool) -> str:
    if not iso_ts:
        return ""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        delta = max(0.0, (datetime.now(UTC) - dt).total_seconds())
    except Exception:
        return ""
    if delta < 60:
        return "1м" if ru else "now"
    if delta < 3600:
        m = int(delta // 60)
        return f"{m}м" if ru else f"{m}m"
    if delta < 86400:
        h = int(delta // 3600)
        return f"{h}ч" if ru else f"{h}h"
    d = int(delta // 86400)
    return f"{d}д" if ru else f"{d}d"


def _new_hidpi_pixmap(size: int) -> tuple[QPixmap, QPainter]:
    px = max(16, int(round(float(size) * _ICON_DPR)))
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(_ICON_DPR)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    return pm, p


def make_copy_icon(color: str, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.drawRoundedRect(QRectF(s * 0.30, s * 0.30, s * 0.56, s * 0.56), 1.6, 1.6)
    back = QPainterPath()
    back.moveTo(s * 0.16, s * 0.62)
    back.lineTo(s * 0.16, s * 0.18)
    back.lineTo(s * 0.62, s * 0.18)
    p.drawPath(back)
    p.end()
    return QIcon(pm)


def make_download_icon(color: str, size: int = 13) -> QIcon:
    """Crisp 2x HiDPI download arrow into tray icon for saving .md / artifact files."""
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.3)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    cx = s * 0.50
    p.drawLine(QPointF(cx, s * 0.14), QPointF(cx, s * 0.62))
    p.drawLine(QPointF(cx - s * 0.21, s * 0.43), QPointF(cx, s * 0.64))
    p.drawLine(QPointF(cx + s * 0.21, s * 0.43), QPointF(cx, s * 0.64))
    tray = QPainterPath()
    tray.moveTo(s * 0.16, s * 0.66)
    tray.lineTo(s * 0.16, s * 0.84)
    tray.lineTo(s * 0.84, s * 0.84)
    tray.lineTo(s * 0.84, s * 0.66)
    p.drawPath(tray)
    p.end()
    return QIcon(pm)


def make_stop_icon(color: str, size: int = 12) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    pad = s * 0.14
    side = s - 2.0 * pad
    p.drawRoundedRect(QRectF(pad, pad, side, side), s * 0.16, s * 0.16)
    p.end()
    return QIcon(pm)


def make_send_arrow_icon(color: str = "#FFFFFF", size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), max(1.8, s * 0.145))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    cx = s * 0.50
    top_y = s * 0.21
    bot_y = s * 0.79
    wing_dx = s * 0.27
    wing_y = top_y + wing_dx
    p.drawLine(QPointF(cx, bot_y), QPointF(cx, top_y))
    head = QPainterPath()
    head.moveTo(cx - wing_dx, wing_y)
    head.lineTo(cx, top_y)
    head.lineTo(cx + wing_dx, wing_y)
    p.drawPath(head)
    p.end()
    return QIcon(pm)


def make_shield_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.35)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    path = QPainterPath()
    path.moveTo(s * 0.50, s * 0.12)
    path.lineTo(s * 0.82, s * 0.24)
    path.lineTo(s * 0.82, s * 0.52)
    path.cubicTo(s * 0.82, s * 0.72, s * 0.66, s * 0.84, s * 0.50, s * 0.90)
    path.cubicTo(s * 0.34, s * 0.84, s * 0.18, s * 0.72, s * 0.18, s * 0.52)
    path.lineTo(s * 0.18, s * 0.24)
    path.closeSubpath()
    p.drawPath(path)
    p.drawLine(QPointF(s * 0.50, s * 0.36), QPointF(s * 0.50, s * 0.56))
    p.drawPoint(QPointF(s * 0.50, s * 0.68))
    p.end()
    return QIcon(pm)


def detect_model_family(
    model_name: str = "",
    model_id: str = "",
    provider_id: str = "",
) -> str:
    hay = f"{model_name} {model_id}".lower()
    prov = (provider_id or "").lower()
    if "qwen" in hay:
        return "qwen"
    if any(k in hay for k in ("mistral", "mixtral", "codestral", "devstral", "pixtral")):
        return "mistral"
    if "claude" in hay or "anthropic" in prov:
        return "claude"
    if "gemini" in hay or "gemma" in hay or "google" in prov:
        return "gemini"
    if (
        "gpt" in hay
        or "chatgpt" in hay
        or any(hay.startswith(p) or f" {p}" in hay or f"/{p}" in hay for p in ("o1", "o3", "o4"))
        or "openai" in prov
    ):
        return "openai"
    if "muse" in hay or "glimmer" in hay:
        return "muse"
    if "inkling" in hay:
        return "inkling"
    if "deepseek" in hay:
        return "deepseek"
    if "llama" in hay or "meta" in prov:
        return "llama"
    return "generic"


_MODEL_PIXMAP_CACHE: dict[tuple[str, int, bool], QPixmap] = {}


def make_model_pixmap(
    model_name: str = "",
    model_id: str = "",
    provider_id: str = "",
    *,
    size: int = 16,
    is_dark: bool = True,
) -> QPixmap:
    fam = detect_model_family(model_name, model_id, provider_id)
    key = (fam, int(size), bool(is_dark))
    cached = _MODEL_PIXMAP_CACHE.get(key)
    if cached is not None:
        return cached

    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    c = s * 0.5

    if fam == "qwen":
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#6366F1"))
        grad.setColorAt(1.0, QColor("#8B5CF6"))
        hex_path = QPainterPath()
        r = s * 0.44
        for i in range(6):
            ang = math.radians(60 * i - 30)
            pt = QPointF(c + r * math.cos(ang), c + r * math.sin(ang))
            if i == 0:
                hex_path.moveTo(pt)
            else:
                hex_path.lineTo(pt)
        hex_path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(hex_path)
        inner_col = QColor("#1D1F26" if is_dark else "#FFFFFF")
        p.setBrush(inner_col)
        p.drawEllipse(QPointF(c, c), s * 0.16, s * 0.16)
        pen = QPen(inner_col, max(1.3, s * 0.10))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(QPointF(c + s * 0.08, c + s * 0.08), QPointF(c + s * 0.30, c + s * 0.30))
    elif fam == "mistral":
        rows = (
            ("#FACC15", ((0, 2), (5, 7))),
            ("#FBBF24", ((0, 3), (4, 7))),
            ("#F97316", ((0, 7),)),
            ("#EA580C", ((0, 2), (3, 4), (5, 7))),
            ("#DC2626", ((0, 2), (5, 7))),
        )
        margin = s * 0.10
        gw = (s - 2.0 * margin) / 7.0
        gh = (s - 2.0 * margin) / 5.0
        p.setPen(Qt.PenStyle.NoPen)
        for ri, (col, segs) in enumerate(rows):
            p.setBrush(QColor(col))
            y = margin + ri * gh
            for x0, x1 in segs:
                p.drawRect(QRectF(margin + x0 * gw, y, (x1 - x0) * gw, gh + 0.25))
    elif fam == "claude":
        pen = QPen(QColor("#D97757"), max(1.4, s * 0.115))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        r_in = s * 0.10
        r_out = s * 0.42
        for i in range(8):
            ang = math.radians(i * 45 + 11)
            r1 = r_out if i % 2 == 0 else r_out * 0.84
            p.drawLine(
                QPointF(c + r_in * math.cos(ang), c + r_in * math.sin(ang)),
                QPointF(c + r1 * math.cos(ang), c + r1 * math.sin(ang)),
            )
    elif fam == "gemini":
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#4285F4"))
        grad.setColorAt(0.55, QColor("#A855F7"))
        grad.setColorAt(1.0, QColor("#06B6D4"))
        r = s * 0.44
        ir = s * 0.14
        path = QPainterPath()
        path.moveTo(c, c - r)
        path.quadTo(c + ir * 0.4, c - ir * 0.4, c + r, c)
        path.quadTo(c + ir * 0.4, c + ir * 0.4, c, c + r)
        path.quadTo(c - ir * 0.4, c + ir * 0.4, c - r, c)
        path.quadTo(c - ir * 0.4, c - ir * 0.4, c, c - r)
        path.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(path)
    elif fam == "openai":
        pen = QPen(QColor("#10A37F"), max(1.3, s * 0.10))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        r = s * 0.23
        for i in range(6):
            ang = math.radians(i * 60)
            p.drawEllipse(QPointF(c + s * 0.15 * math.cos(ang), c + s * 0.15 * math.sin(ang)), r, r)
    elif fam == "muse":
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#F59E0B"))
        grad.setColorAt(0.55, QColor("#F97316"))
        grad.setColorAt(1.0, QColor("#EC4899"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawRoundedRect(QRectF(s * 0.12, s * 0.12, s * 0.76, s * 0.76), s * 0.24, s * 0.24)
        pen = QPen(QColor("#FFFFFF"), max(1.3, s * 0.105))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        mpath = QPainterPath()
        mpath.moveTo(s * 0.28, s * 0.68)
        mpath.lineTo(s * 0.28, s * 0.34)
        mpath.lineTo(c, s * 0.56)
        mpath.lineTo(s * 0.72, s * 0.34)
        mpath.lineTo(s * 0.72, s * 0.68)
        p.drawPath(mpath)
    elif fam == "inkling":
        grad = QLinearGradient(c, s * 0.08, c, s * 0.92)
        grad.setColorAt(0.0, QColor("#38BDF8"))
        grad.setColorAt(1.0, QColor("#0284C7"))
        drop = QPainterPath()
        drop.moveTo(c, s * 0.08)
        drop.cubicTo(s * 0.86, s * 0.46, s * 0.86, s * 0.90, c, s * 0.92)
        drop.cubicTo(s * 0.14, s * 0.90, s * 0.14, s * 0.46, c, s * 0.08)
        drop.closeSubpath()
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawPath(drop)
        inner = QColor("#1D1F26" if is_dark else "#FFFFFF")
        p.setBrush(inner)
        p.drawEllipse(QPointF(c, s * 0.62), s * 0.095, s * 0.095)
        pen = QPen(inner, max(1.0, s * 0.075))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.drawLine(QPointF(c, s * 0.22), QPointF(c, s * 0.54))
    elif fam == "deepseek":
        grad = QLinearGradient(0.0, 0.0, s, s)
        grad.setColorAt(0.0, QColor("#3B82F6"))
        grad.setColorAt(1.0, QColor("#1D4ED8"))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(QPointF(c, c), s * 0.43, s * 0.43)
        pen = QPen(QColor("#FFFFFF"), max(1.3, s * 0.10))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        wave = QPainterPath()
        wave.moveTo(s * 0.24, s * 0.56)
        wave.cubicTo(s * 0.38, s * 0.30, s * 0.60, s * 0.72, s * 0.76, s * 0.44)
        p.drawPath(wave)
    elif fam == "llama":
        pen = QPen(QColor("#0668E1"), max(1.4, s * 0.115))
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        inf = QPainterPath()
        inf.moveTo(c, c)
        inf.cubicTo(s * 0.34, s * 0.20, s * 0.10, s * 0.26, s * 0.14, c)
        inf.cubicTo(s * 0.18, s * 0.76, s * 0.36, s * 0.74, c, c)
        inf.cubicTo(s * 0.64, s * 0.26, s * 0.82, s * 0.24, s * 0.86, c)
        inf.cubicTo(s * 0.90, s * 0.74, s * 0.66, s * 0.80, c, c)
        p.drawPath(inf)
    else:
        col = QColor("#9CA3AF" if is_dark else "#64748B")
        pen = QPen(col, max(1.15, s * 0.085))
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(s * 0.24, s * 0.24, s * 0.52, s * 0.52), s * 0.10, s * 0.10)
        p.setBrush(col)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawRoundedRect(QRectF(s * 0.38, s * 0.38, s * 0.24, s * 0.24), s * 0.05, s * 0.05)
        p.setPen(pen)
        for offset in (0.38, 0.62):
            p.drawLine(QPointF(s * offset, s * 0.10), QPointF(s * offset, s * 0.23))
            p.drawLine(QPointF(s * offset, s * 0.77), QPointF(s * offset, s * 0.90))
            p.drawLine(QPointF(s * 0.10, s * offset), QPointF(s * 0.23, s * offset))
            p.drawLine(QPointF(s * 0.77, s * offset), QPointF(s * 0.90, s * offset))

    p.end()
    _MODEL_PIXMAP_CACHE[key] = pm
    return pm


def make_model_icon(
    model_name: str = "",
    model_id: str = "",
    provider_id: str = "",
    *,
    size: int = 15,
    is_dark: bool = True,
) -> QIcon:
    return QIcon(make_model_pixmap(model_name, model_id, provider_id, size=size, is_dark=is_dark))


def make_sparkle_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    c = s * 0.5
    r = s * 0.42
    ir = s * 0.14
    path = QPainterPath()
    path.moveTo(c, c - r)
    path.quadTo(c + ir * 0.4, c - ir * 0.4, c + r, c)
    path.quadTo(c + ir * 0.4, c + ir * 0.4, c, c + r)
    path.quadTo(c - ir * 0.4, c + ir * 0.4, c - r, c)
    path.quadTo(c - ir * 0.4, c - ir * 0.4, c, c - r)
    path.closeSubpath()
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_pin_icon(color: str, *, filled: bool = False, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    col = QColor(color)
    pen = QPen(col, 1.25)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    if filled:
        p.setBrush(col)
    p.drawPolygon(
        [
            QPointF(s * 0.56, s * 0.16),
            QPointF(s * 0.84, s * 0.44),
            QPointF(s * 0.62, s * 0.66),
            QPointF(s * 0.34, s * 0.38),
        ]
    )
    p.drawLine(QPointF(s * 0.46, s * 0.54), QPointF(s * 0.18, s * 0.82))
    p.end()
    return QIcon(pm)


def make_pencil_icon(color: str, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawPolygon(
        [
            QPointF(s * 0.20, s * 0.80),
            QPointF(s * 0.27, s * 0.58),
            QPointF(s * 0.68, s * 0.17),
            QPointF(s * 0.83, s * 0.32),
            QPointF(s * 0.42, s * 0.73),
        ]
    )
    p.end()
    return QIcon(pm)


def make_trash_icon(color: str, size: int = 13) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.drawLine(QPointF(s * 0.18, s * 0.29), QPointF(s * 0.82, s * 0.29))
    p.drawLine(QPointF(s * 0.39, s * 0.17), QPointF(s * 0.61, s * 0.17))
    p.drawRoundedRect(QRectF(s * 0.26, s * 0.30, s * 0.48, s * 0.54), 1.4, 1.4)
    p.end()
    return QIcon(pm)


def make_more_vert_icon(color: str, size: int = 15) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(color))
    cx = s * 0.50
    r = max(1.25, s * 0.095)
    for cy in (s * 0.22, s * 0.50, s * 0.78):
        p.drawEllipse(QPointF(cx, cy), r, r)
    p.end()
    return QIcon(pm)


def make_paperclip_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(s * 0.62, s * 0.28)
    path.lineTo(s * 0.32, s * 0.58)
    path.quadTo(s * 0.18, s * 0.72, s * 0.32, s * 0.84)
    path.quadTo(s * 0.44, s * 0.94, s * 0.58, s * 0.80)
    path.lineTo(s * 0.84, s * 0.52)
    path.quadTo(s * 0.94, s * 0.40, s * 0.80, s * 0.26)
    path.quadTo(s * 0.68, s * 0.14, s * 0.54, s * 0.28)
    path.lineTo(s * 0.30, s * 0.52)
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_folder_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(s * 0.14, s * 0.30)
    path.lineTo(s * 0.14, s * 0.80)
    path.lineTo(s * 0.86, s * 0.80)
    path.lineTo(s * 0.86, s * 0.36)
    path.lineTo(s * 0.52, s * 0.36)
    path.lineTo(s * 0.42, s * 0.24)
    path.lineTo(s * 0.14, s * 0.24)
    path.closeSubpath()
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_wave_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.3)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path = QPainterPath()
    path.moveTo(s * 0.12, s * 0.52)
    path.lineTo(s * 0.28, s * 0.52)
    path.lineTo(s * 0.40, s * 0.22)
    path.lineTo(s * 0.58, s * 0.82)
    path.lineTo(s * 0.72, s * 0.46)
    path.lineTo(s * 0.88, s * 0.46)
    p.drawPath(path)
    p.end()
    return QIcon(pm)


def make_target_icon(color: str, size: int = 14) -> QIcon:
    pm, p = _new_hidpi_pixmap(size)
    s = float(size)
    pen = QPen(QColor(color), 1.25)
    p.setPen(pen)
    p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.36, s * 0.36)
    p.drawEllipse(QPointF(s * 0.5, s * 0.5), s * 0.13, s * 0.13)
    p.end()
    return QIcon(pm)


def make_chevron_pixmap(
    direction: str = "right",
    color: str = "#8E929E",
    size: int = 16,
) -> QPixmap:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), max(1.85, size * 0.14))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    p.setBrush(Qt.BrushStyle.NoBrush)
    cx = size * 0.5
    cy = size * 0.5
    d = size * 0.27
    path = QPainterPath()
    if direction == "down":
        path.moveTo(cx - d * 1.15, cy - d * 0.52)
        path.lineTo(cx, cy + d * 0.68)
        path.lineTo(cx + d * 1.15, cy - d * 0.52)
    else:
        path.moveTo(cx - d * 0.48, cy - d * 1.15)
        path.lineTo(cx + d * 0.72, cy)
        path.lineTo(cx - d * 0.48, cy + d * 1.15)
    p.drawPath(path)
    p.end()
    return pm


def make_chevron_icon(
    direction: str = "right",
    color: str = "#8E929E",
    size: int = 16,
) -> QIcon:
    return QIcon(make_chevron_pixmap(direction, color, size))


class _FloatingPopover(QWidget):
    """Frameless rounded floating popup matching Antigravity's popover cards."""

    closed = Signal()

    def __init__(self, pal: dict[str, Any], parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pal = pal
        self._anchor_widget: QWidget | None = None
        self.setObjectName("AgPopoverHost")
        self.setWindowFlags(
            Qt.WindowType.Popup
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.NoDropShadowWindowHint
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAutoFillBackground(False)
        self.setStyleSheet(
            "QWidget#AgPopoverHost { background: transparent; border: none; }"
        )

        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(6)
        self._outer_lay = outer

        self.card = QFrame(self)
        self.card.setObjectName("AgPopoverCard")
        is_dark = bool(pal.get("is_dark", True))
        self._bg = str(pal.get("popup_bg", "#1D1F26" if is_dark else "#FFFFFF"))
        border = pal.get("border", "#30333F")
        self.card.setStyleSheet(
            f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        outer.addWidget(self.card, 0, Qt.AlignmentFlag.AlignTop)

        self.body = QVBoxLayout(self.card)
        self.body.setContentsMargins(6, 6, 6, 6)
        self.body.setSpacing(2)

    def _add_divider(self) -> None:
        div = QFrame(self.card)
        div.setFixedHeight(1)
        div.setStyleSheet(
            f"background-color: {self._pal.get('hairline', '#23252E')}; border: none;"
        )
        self.body.addWidget(div)

    def _add_section_header(self, text: str) -> None:
        lbl = QLabel(text, self.card)
        lbl.setStyleSheet(
            f"background: transparent; color: {self._pal.get('muted', '#8E929E')}; "
            "font-size: 11px; font-weight: 600; padding: 4px 8px 3px 8px;"
        )
        self.body.addWidget(lbl)

    def hideEvent(self, event) -> None:  # noqa: N802
        super().hideEvent(event)
        anchor = self._anchor_widget
        if anchor is not None:
            clear_widget_hover(anchor)

            def _recheck(w: QWidget = anchor) -> None:
                try:
                    if not w.rect().contains(w.mapFromGlobal(QCursor.pos())):
                        clear_widget_hover(w)
                except RuntimeError:
                    pass

            QTimer.singleShot(0, _recheck)
        self.closed.emit()

    def show_anchored(
        self,
        anchor: QWidget,
        *,
        above: bool = True,
        min_width: int = 260,
        max_height: int = 380,
    ) -> None:
        self._anchor_widget = anchor
        self.setMinimumWidth(max(min_width, anchor.width()))
        self.adjustSize()
        sz = self.sizeHint()
        w = max(min_width, sz.width())
        h = min(max_height, sz.height())
        self.resize(w, h)

        top_left = anchor.mapToGlobal(QPoint(0, 0))
        x = top_left.x()
        y = top_left.y() - h - 6 if above else top_left.y() + anchor.height() + 6

        screen = QApplication.screenAt(top_left) or QApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 8, min(x, avail.right() - w - 8))
            if y < avail.top() + 8:
                y = top_left.y() + anchor.height() + 6
            elif y + h > avail.bottom() - 8:
                y = max(avail.top() + 8, top_left.y() - h - 6)
        self.move(x, y)
        self.show()
        self.raise_()


class _HoverModelRow(QFrame):
    hovered = Signal(str)
    clicked = Signal(str)

    def __init__(self, model_key: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._model_key = model_key
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def enterEvent(self, event) -> None:  # noqa: N802
        self.hovered.emit(self._model_key)
        super().enterEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self._model_key)
        super().mousePressEvent(event)


class ModelPickerPopup(_FloatingPopover):
    """Cascading Model + Thinking effort double popover inside a single Qt.Popup."""

    model_selected = Signal(str)
    model_effort_selected = Signal(str, str)
    configure_requested = Signal()

    def __init__(
        self,
        models: list[ModelEndpoint],
        active_key: str,
        *,
        active_effort: str = "auto",
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        self._models_by_key: dict[str, ModelEndpoint] = {ep.key: ep for ep in models}
        self._active_key = str(active_key or "")
        self._active_effort = str(active_effort or "auto").strip().lower() or "auto"
        self._lang = lang
        self._ru = str(lang).lower().startswith("ru")
        self._hovered_key: str = ""
        self._row_widgets: dict[str, tuple[_HoverModelRow, QLabel]] = {}
        self._avail_bounds: QRect | None = None
        self._host_bounds: QRect | None = None
        self._card_screen_x: int = 0
        self._card_screen_y: int = 0
        self._main_w: int = 320
        self._max_height: int = 380

        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")
        accent = pal.get("accent", "#2E8BFF")
        border = pal.get("border", "#30333F")

        self._add_section_header("Модель" if self._ru else "Model")

        self._scroll = QScrollArea(self.card)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setStyleSheet(f"QScrollArea {{ background: {self._bg}; border: none; }}")
        self._scroll.viewport().setStyleSheet(f"background: {self._bg};")
        inner = QWidget(self._scroll)
        inner.setStyleSheet(f"background: {self._bg};")
        ilay = QVBoxLayout(inner)
        ilay.setContentsMargins(0, 0, 2, 0)
        ilay.setSpacing(2)

        for ep in models:
            is_active = ep.key == self._active_key
            row = _HoverModelRow(ep.key, inner)
            row.setStyleSheet(
                "QFrame { background: transparent; border: none; border-radius: 8px; } "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(9, 6, 10, 6)
            rlay.setSpacing(7)

            ic_lbl = QLabel(row)
            ic_lbl.setFixedSize(16, 16)
            ic_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            ic_lbl.setPixmap(
                make_model_pixmap(
                    ep.model_name,
                    ep.model_id,
                    ep.provider_id,
                    size=16,
                    is_dark=bool(pal.get("is_dark", True)),
                )
            )
            ic_lbl.setStyleSheet("background: transparent; border: none;")
            rlay.addWidget(ic_lbl, 0)

            name_lbl = QLabel(ep.model_name, row)
            name_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; "
                "font-size: 12px; font-weight: 600;"
            )
            rlay.addWidget(name_lbl, 0)

            if is_active:
                eff_inline = QLabel(format_effort_label(self._active_effort, lang), row)
                eff_inline.setStyleSheet(
                    f"background: transparent; border: none; color: {muted}; "
                    "font-size: 11.5px; font-weight: 500;"
                )
                rlay.addWidget(eff_inline, 0)

            meta_parts = [ep.provider_name]
            ctx = _fmt_ctx(ep.context_limit)
            if ctx:
                meta_parts.append(ctx)
            meta_lbl = QLabel(" · ".join(meta_parts), row)
            meta_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11px;"
            )
            rlay.addWidget(meta_lbl, 1)

            ind = QLabel(row)
            ind.setFixedSize(18, 18)
            ind.setAlignment(Qt.AlignmentFlag.AlignCenter)
            if is_active:
                ind.setText("✓")
                ind.setStyleSheet(
                    f"background: transparent; border: none; color: {accent}; "
                    "font-size: 13px; font-weight: 700;"
                )
            else:
                ind.setPixmap(make_chevron_pixmap("right", muted, size=16))
                ind.setStyleSheet("background: transparent; border: none;")
            rlay.addWidget(ind, 0)

            row.clicked.connect(self._on_model_row_clicked)
            ilay.addWidget(row)
            self._row_widgets[ep.key] = (row, ind)

        if not models:
            empty = QLabel(
                (
                    "Модели ещё не добавлены.\n"
                    "Подключите свой локальный сервер или API-ключ в настройках."
                )
                if self._ru
                else (
                    "No models added yet.\n"
                    "Connect your own local server or API key in Settings."
                ),
                inner,
            )
            empty.setWordWrap(True)
            empty.setStyleSheet(
                f"background: transparent; color: {muted}; padding: 8px; font-size: 11.5px;"
            )
            ilay.addWidget(empty)

        ilay.addStretch(1)
        self._scroll.setWidget(inner)
        row_h = min(240, max(62 if not models else 44, len(models) * 34 + 6))
        self._scroll.setFixedHeight(row_h)
        self.body.addWidget(self._scroll)

        self._add_divider()

        cfg_btn = QPushButton(
            "  Настроить провайдеры и модели…"
            if self._ru
            else "  Configure Providers && Models…",
            self.card,
        )
        cfg_btn.setIconSize(QSize(13, 13))
        cfg_btn.setIcon(make_gear_icon(muted, 13))
        cfg_btn.setFlat(True)
        cfg_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cfg_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {muted}; "
            "text-align: left; padding: 6px 8px; border-radius: 7px; font-size: 11.5px; } "
            f"QPushButton:hover {{ background: {pill_bg}; color: {fg}; }}"
        )
        cfg_btn.clicked.connect(self._on_cfg)
        self.body.addWidget(cfg_btn)

        self._effort_col = QWidget(self)
        self._effort_col.setStyleSheet("background: transparent; border: none;")
        self._effort_col_lay = QVBoxLayout(self._effort_col)
        self._effort_col_lay.setContentsMargins(0, 0, 0, 0)
        self._effort_col_lay.setSpacing(0)

        self._effort_top_pad = QWidget(self._effort_col)
        self._effort_top_pad.setFixedHeight(0)
        self._effort_top_pad.setStyleSheet("background: transparent;")
        self._effort_col_lay.addWidget(self._effort_top_pad)

        self._effort_card = QFrame(self._effort_col)
        self._effort_card.setObjectName("AgPopoverCard")
        self._effort_card.setFixedWidth(182)
        self._effort_card.setStyleSheet(
            f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        self._effort_lay = QVBoxLayout(self._effort_card)
        self._effort_lay.setContentsMargins(6, 6, 6, 6)
        self._effort_lay.setSpacing(2)
        self._effort_col_lay.addWidget(self._effort_card, 0, Qt.AlignmentFlag.AlignTop)
        self._effort_col_lay.addStretch(1)

        self._effort_side = "none"
        self.effort_placement = "none"
        self._effort_col.setVisible(False)

    def _clear_effort_card(self) -> None:
        while self._effort_lay.count():
            item = self._effort_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def preview_model_effort(self, model_key: str) -> None:
        ep = self._models_by_key.get(model_key)
        if ep is None:
            return
        self._hovered_key = ep.key
        fg = self._pal.get("text", "#ECEEF2")
        muted = self._pal.get("muted", "#8E929E")
        pill_bg = self._pal.get("pill_bg", "#23252E")
        accent = self._pal.get("accent", "#2E8BFF")

        for k, (rw, ind) in self._row_widgets.items():
            is_act = k == self._active_key
            is_sel = k == ep.key
            bg = pill_bg if is_sel else "transparent"
            rw.setStyleSheet(
                f"QFrame {{ background: {bg}; border: none; border-radius: 8px; }} "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
            if is_act:
                ind.setPixmap(QPixmap())
                ind.setText("✓")
                ind.setStyleSheet(
                    f"background: transparent; border: none; color: {accent}; "
                    "font-size: 13px; font-weight: 700;"
                )
            else:
                ind.setText("")
                ind.setPixmap(make_chevron_pixmap("right", fg if is_sel else muted, size=16))
                ind.setStyleSheet("background: transparent; border: none;")

        self._clear_effort_card()
        hdr = QLabel(
            "Уровень рассуждений" if self._ru else "Thinking effort",
            self._effort_card,
        )
        hdr.setStyleSheet(
            f"background: transparent; color: {muted}; "
            "font-size: 11px; font-weight: 600; padding: 4px 8px 3px 8px;"
        )
        self._effort_lay.addWidget(hdr)

        levels = ep.available_effort_levels()
        is_active_model = ep.key == self._active_key
        cur_eff = (
            self._active_effort
            if (is_active_model and self._active_effort in levels)
            else ""
        )
        for lvl in levels:
            is_cur = is_active_model and (lvl == cur_eff)
            erow = QFrame(self._effort_card)
            erow.setCursor(Qt.CursorShape.PointingHandCursor)
            erow.setStyleSheet(
                "QFrame { background: transparent; border: none; border-radius: 8px; } "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
            elay = QHBoxLayout(erow)
            elay.setContentsMargins(9, 5, 9, 5)
            elay.setSpacing(6)
            elbl = QLabel(format_effort_label(lvl, self._lang), erow)
            elbl.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; "
                "font-size: 12px; font-weight: 500;"
            )
            elay.addWidget(elbl, 1)
            echk = QLabel("✓" if is_cur else "", erow)
            echk.setStyleSheet(
                f"background: transparent; border: none; color: {accent}; "
                "font-size: 12px; font-weight: 700;"
            )
            elay.addWidget(echk, 0)

            def _pick_eff(event, mkey=ep.key, eff_val=lvl):
                if event.button() == Qt.MouseButton.LeftButton:
                    self._emit_selection(mkey, eff_val)

            erow.mousePressEvent = _pick_eff  # type: ignore[method-assign]
            self._effort_lay.addWidget(erow)

        self._effort_card.adjustSize()
        self._position_effort_card()

    def _position_effort_card(self) -> None:
        if not self._models_by_key or not self._hovered_key:
            self._outer_lay.removeWidget(self._effort_col)
            self._effort_col.setVisible(False)
            self._effort_side = "none"
            self.effort_placement = "none"
            return

        border = self._pal.get("border", "#30333F")
        accent = self._pal.get("accent", "#2E8BFF")

        if self._avail_bounds is None:
            self.effort_placement = "right"
            self._effort_side = "right"
            self._effort_card.setStyleSheet(
                f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
                f"border: 1px solid {border}; border-radius: 12px; }}"
            )
            self._outer_lay.removeWidget(self._effort_col)
            self._outer_lay.addWidget(self._effort_col, 0, Qt.AlignmentFlag.AlignTop)
            self._effort_col.setVisible(True)
            self._align_effort_vertical()
            return

        avail = self._avail_bounds
        host_rect = self._host_bounds
        main_w = self._main_w
        sub_w = self._effort_card.width()
        gap = 6
        cand_main_x = self._card_screen_x

        fits_right_screen = (cand_main_x + main_w + gap + sub_w) <= (avail.right() - 8)
        fits_left_screen = (cand_main_x - gap - sub_w) >= (avail.left() + 8)
        fits_right_win = (
            fits_right_screen
            and host_rect is not None
            and (cand_main_x + main_w + gap + sub_w) <= (host_rect.right() - 8)
        )
        fits_left_win = (
            fits_left_screen
            and host_rect is not None
            and (cand_main_x - gap - sub_w) >= (host_rect.left() + 8)
        )
        if fits_right_win:
            placement = "right"
        elif fits_left_win:
            placement = "left"
        elif fits_right_screen:
            placement = "right"
        elif fits_left_screen:
            placement = "left"
        elif (main_w + gap + sub_w) <= (avail.width() - 16):
            placement = "left" if cand_main_x > avail.center().x() else "right"
        else:
            placement = "overlap"

        self.effort_placement = placement
        if placement == "overlap":
            self._effort_card.setStyleSheet(
                f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
                f"border: 1.5px solid {accent}; border-radius: 12px; }}"
            )
        else:
            self._effort_card.setStyleSheet(
                f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
                f"border: 1px solid {border}; border-radius: 12px; }}"
            )

        self._outer_lay.removeWidget(self._effort_col)
        if placement == "right":
            self._outer_lay.addWidget(self._effort_col, 0, Qt.AlignmentFlag.AlignTop)
            self._effort_col.setVisible(True)
            self._effort_side = "right"
            total_w = main_w + gap + sub_w
            x = cand_main_x
        elif placement == "left":
            self._outer_lay.insertWidget(0, self._effort_col, 0, Qt.AlignmentFlag.AlignTop)
            self._effort_col.setVisible(True)
            self._effort_side = "left"
            total_w = main_w + gap + sub_w
            x = cand_main_x - gap - sub_w
        else:
            self._effort_col.setParent(self)
            self._effort_col.setVisible(True)
            self._effort_side = "overlap"
            total_w = main_w
            x = cand_main_x

        card_h = self.card.sizeHint().height()
        eff_h = self._effort_card.sizeHint().height()
        total_h = min(max(self._max_height, eff_h + 16), max(card_h, eff_h + 12))
        self.resize(total_w, total_h)

        x = max(avail.left() + 8, min(x, avail.right() - total_w - 8))
        y = max(avail.top() + 8, min(self._card_screen_y, avail.bottom() - total_h - 8))
        self.move(x, y)
        self._align_effort_vertical()
        self.raise_()

    def _align_effort_vertical(self) -> None:
        if not self._models_by_key or self.effort_placement == "none":
            return
        rw_pair = self._row_widgets.get(self._hovered_key)
        card_h = max(self.card.height(), self.card.sizeHint().height(), self.height())
        eff_h = max(60, self._effort_card.sizeHint().height())
        if rw_pair is not None and card_h > 0:
            row_y = rw_pair[0].mapTo(self.card, QPoint(0, 0)).y()
        else:
            row_y = 28
        if self.effort_placement == "overlap":
            self._effort_top_pad.setFixedHeight(0)
            sub_w = self._effort_card.width()
            top_y = max(6, min(row_y, max(6, self.height() - eff_h - 6)))
            ov_x = max(6, self.width() - sub_w - 6)
            self._effort_col.setGeometry(ov_x, top_y, sub_w, eff_h)
            self._effort_col.raise_()
            self._effort_col.show()
        else:
            max_pad = max(0, card_h - eff_h)
            self._effort_top_pad.setFixedHeight(max(0, min(row_y, max_pad)))

    def _emit_selection(self, model_key: str, effort: str) -> None:
        self.model_effort_selected.emit(model_key, effort)
        self.model_selected.emit(model_key)
        self.close()

    def _on_model_row_clicked(self, model_key: str) -> None:
        self.preview_model_effort(model_key)

    def show_anchored(
        self,
        anchor: QWidget,
        *,
        above: bool = True,
        min_width: int = 320,
        max_height: int = 380,
        bounds: QRect | None = None,
        window_bounds: QRect | None = None,
    ) -> None:
        self._anchor_widget = anchor
        self._max_height = int(max_height)
        top_left = anchor.mapToGlobal(QPoint(0, 0))
        if bounds is not None:
            avail = QRect(bounds)
        else:
            screen = QApplication.screenAt(top_left) or QApplication.primaryScreen()
            avail = (
                screen.availableGeometry()
                if screen is not None
                else QRect(0, 0, 1440, 900)
            )
        self._avail_bounds = avail

        host_rect = window_bounds
        if host_rect is None:
            win = anchor.window()
            if win is not None and win is not self and win.width() > 0:
                win_tl = win.mapToGlobal(QPoint(0, 0))
                host_rect = QRect(win_tl, win.size())
        self._host_bounds = host_rect

        max_card_w = max(220, min(420, avail.width() - 16))
        main_w = min(max_card_w, max(min_width, self.card.sizeHint().width()))
        self._main_w = main_w
        self.card.setFixedWidth(main_w)
        self._outer_lay.removeWidget(self._effort_col)
        self._effort_col.setVisible(False)
        self._effort_side = "none"
        self.effort_placement = "none"

        self.adjustSize()
        card_h = min(max_height, self.card.sizeHint().height())
        self.resize(main_w, card_h)

        x = max(avail.left() + 8, min(top_left.x(), avail.right() - main_w - 8))
        y = top_left.y() - card_h - 6 if above else top_left.y() + anchor.height() + 6
        if y < avail.top() + 8:
            y = top_left.y() + anchor.height() + 6
        elif y + card_h > avail.bottom() - 8:
            y = max(avail.top() + 8, top_left.y() - card_h - 6)

        self._card_screen_x = x
        self._card_screen_y = y
        self.move(x, y)
        self.show()
        self.raise_()
        if self._hovered_key:
            self._position_effort_card()

    def _on_cfg(self) -> None:
        self.close()
        self.configure_requested.emit()


_EFFORT_LABELS_EN: dict[str, tuple[str, str]] = {
    "auto": ("Auto", "Model default"),
    "none": ("Off", "No extended thinking"),
    "minimal": ("Minimal", "Lightest thinking"),
    "low": ("Low", "Fast reasoning"),
    "medium": ("Medium", "Balanced depth"),
    "high": ("High", "Deep reasoning"),
    "xhigh": ("XHigh", "Extended thinking"),
    "max": ("Max", "Maximum thinking"),
}

_EFFORT_LABELS_RU: dict[str, tuple[str, str]] = {
    "auto": ("Auto", "По умолчанию модели"),
    "none": ("Off", "Без рассуждений"),
    "minimal": ("Minimal", "Минимально"),
    "low": ("Low", "Быстро"),
    "medium": ("Medium", "Баланс"),
    "high": ("High", "Глубоко"),
    "xhigh": ("XHigh", "Макс. глубина"),
    "max": ("Max", "Максимальный бюджет"),
}


def format_effort_label(level: str, lang: str = "en") -> str:
    """Return canonical untranslated pill label for a reasoning effort level."""
    del lang  # Reasoning effort levels stay in canonical English across locales.
    key = str(level or "auto").strip().lower() or "auto"
    return _EFFORT_LABELS_EN[key][0] if key in _EFFORT_LABELS_EN else key.capitalize()


def format_effort_hint(level: str, lang: str = "en") -> str:
    key = str(level or "auto").strip().lower() or "auto"
    table = _EFFORT_LABELS_RU if str(lang).lower().startswith("ru") else _EFFORT_LABELS_EN
    return table[key][1] if key in table else ""


class EffortPickerPopup(_FloatingPopover):
    effort_selected = Signal(str)

    def __init__(
        self,
        levels: list[str],
        active_level: str,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        ru = str(lang).lower().startswith("ru")
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")
        accent = pal.get("accent", "#2E8BFF")
        cur = str(active_level or "auto").strip().lower() or "auto"

        self._add_section_header("Уровень рассуждений" if ru else "Reasoning Effort")

        for lvl in levels:
            key = str(lvl).strip().lower()
            is_active = key == cur
            row = QFrame(self.card)
            row.setCursor(Qt.CursorShape.PointingHandCursor)
            row_bg = pill_bg if is_active else "transparent"
            row.setStyleSheet(
                f"QFrame {{ background: {row_bg}; border: none; border-radius: 8px; }} "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(10, 6, 10, 6)
            rlay.setSpacing(8)

            name_lbl = QLabel(format_effort_label(key, lang), row)
            name_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; "
                "font-size: 12px; font-weight: 600;"
            )
            rlay.addWidget(name_lbl, 0)

            hint_lbl = QLabel(format_effort_hint(key, lang), row)
            hint_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11px;"
            )
            rlay.addWidget(hint_lbl, 1)

            chk = QLabel("✓" if is_active else "", row)
            chk.setStyleSheet(
                f"background: transparent; border: none; color: {accent}; "
                "font-size: 12px; font-weight: 700;"
            )
            rlay.addWidget(chk, 0)

            def _pick(event, val=key):
                if event.button() == Qt.MouseButton.LeftButton:
                    self.effort_selected.emit(val)
                    self.close()

            row.mousePressEvent = _pick  # type: ignore[method-assign]
            self.body.addWidget(row)


class ThreadPickerPopup(_FloatingPopover):
    thread_selected = Signal(str)
    new_thread_requested = Signal()
    pin_toggled = Signal(str, bool)
    rename_requested = Signal(str)
    export_md_requested = Signal(str)
    delete_requested = Signal(str)
    folder_action_requested = Signal(str, str)

    def __init__(
        self,
        threads: list[ChatThread],
        active_id: str,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        folder_label_fn: Any = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        self._ru = str(lang).lower().startswith("ru")
        self._active_id = str(active_id or "")
        self._threads_by_id: dict[str, ChatThread] = {t.id: t for t in threads}
        self._row_frames: dict[str, QFrame] = {}
        self._more_buttons: dict[str, QPushButton] = {}
        self._folder_label_fn = folder_label_fn
        self._menu_tid: str = ""
        self.menu_placement: str = "none"
        self._avail_bounds: QRect | None = None
        self._host_bounds: QRect | None = None
        self._card_screen_x: int = 0
        self._card_screen_y: int = 0
        self._main_w: int = 300
        self._max_height: int = 380

        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")
        border = pal.get("border", "#30333F")

        new_btn = QPushButton(
            "+  Новый диалог" if self._ru else "+  New Conversation", self.card
        )
        new_btn.setFlat(True)
        new_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        new_btn.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {fg}; "
            "text-align: left; padding: 7px 9px; border-radius: 8px; "
            "font-size: 12px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {pill_bg}; }}"
        )
        new_btn.clicked.connect(self._on_new)
        self.body.addWidget(new_btn)

        self._add_divider()

        scroll = QScrollArea(self.card)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet(f"QScrollArea {{ background: {self._bg}; border: none; }}")
        scroll.viewport().setStyleSheet(f"background: {self._bg};")
        inner = QWidget(scroll)
        inner.setStyleSheet(f"background: {self._bg};")
        ilay = QVBoxLayout(inner)
        ilay.setContentsMargins(0, 2, 0, 2)
        ilay.setSpacing(2)

        pinned = [t for t in threads if t.pinned]
        recent = [t for t in threads if not t.pinned]
        hov_bg = pal.get("hairline", "#2B2E37")
        more_qss = (
            "QPushButton { background: transparent; border: none; "
            "border-radius: 6px; padding: 0px; } "
            f"QPushButton:hover {{ background: {hov_bg}; }}"
        )

        def _add_group(title: str, items: list[ChatThread]) -> None:
            if not items:
                return
            if pinned:
                glbl = QLabel(title, inner)
                glbl.setStyleSheet(
                    f"background: transparent; color: {muted}; font-size: 10.5px; "
                    "font-weight: 600; padding: 4px 8px 2px 8px;"
                )
                ilay.addWidget(glbl)
            for t in items:
                is_cur = t.id == active_id
                row = QFrame(inner)
                row.setCursor(Qt.CursorShape.PointingHandCursor)
                row_bg = pill_bg if is_cur else "transparent"
                row.setStyleSheet(
                    f"QFrame {{ background: {row_bg}; border: none; border-radius: 8px; }} "
                    f"QFrame:hover {{ background: {pill_bg}; }}"
                )
                rlay = QHBoxLayout(row)
                rlay.setContentsMargins(9, 5, 6, 5)
                rlay.setSpacing(6)

                title_txt = t.title or "New Chat"
                if title_txt == "New Chat" and self._ru:
                    title_txt = "Новый диалог"
                tlbl = QLabel(title_txt, row)
                tlbl.setStyleSheet(
                    f"background: transparent; border: none; color: {fg}; "
                    f"font-size: 12px; font-weight: {'600' if is_cur else '400'};"
                )
                tlbl.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                rlay.addWidget(tlbl, 1)

                age = _short_age(t.updated_at, ru=self._ru)
                if age:
                    albl = QLabel(age, row)
                    albl.setStyleSheet(
                        f"background: transparent; border: none; color: {muted}; "
                        "font-size: 10.5px; padding-right: 2px;"
                    )
                    rlay.addWidget(albl, 0)

                btn_more = QPushButton("", row)
                btn_more.setObjectName("ThreadMoreButton")
                btn_more.setFlat(True)
                btn_more.setFixedSize(24, 24)
                btn_more.setIconSize(QSize(15, 15))
                btn_more.setCursor(Qt.CursorShape.PointingHandCursor)
                btn_more.setIcon(make_more_vert_icon(muted, size=15))
                btn_more.setToolTip("Действия с диалогом" if self._ru else "Conversation actions")
                btn_more.setStyleSheet(more_qss)
                btn_more.clicked.connect(lambda _=False, tid=t.id: self._toggle_thread_menu(tid))
                rlay.addWidget(btn_more, 0)

                def _select(event, tid=t.id):
                    if event.button() == Qt.MouseButton.RightButton:
                        self.open_thread_menu(tid)
                    elif event.button() == Qt.MouseButton.LeftButton:
                        self.thread_selected.emit(tid)
                        self.close()

                row.mousePressEvent = _select  # type: ignore[method-assign]
                ilay.addWidget(row)
                self._row_frames[t.id] = row
                self._more_buttons[t.id] = btn_more

        _add_group("Закреплённые" if self._ru else "Pinned", pinned)
        _add_group("Недавние" if self._ru else "Recent", recent)
        ilay.addStretch(1)
        scroll.setWidget(inner)
        est_h = len(threads) * 34 + (44 if pinned else 8)
        scroll.setFixedHeight(min(280, max(44, est_h)))
        self.body.addWidget(scroll)

        self._menu_col = QWidget(self)
        self._menu_col.setStyleSheet("background: transparent; border: none;")
        self._menu_col_lay = QVBoxLayout(self._menu_col)
        self._menu_col_lay.setContentsMargins(0, 0, 0, 0)
        self._menu_col_lay.setSpacing(0)

        self._menu_top_pad = QWidget(self._menu_col)
        self._menu_top_pad.setFixedHeight(0)
        self._menu_top_pad.setStyleSheet("background: transparent;")
        self._menu_col_lay.addWidget(self._menu_top_pad)

        self._menu_card = QFrame(self._menu_col)
        self._menu_card.setObjectName("AgPopoverCard")
        self._menu_card.setFixedWidth(226)
        self._menu_card.setStyleSheet(
            f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        self._menu_lay = QVBoxLayout(self._menu_card)
        self._menu_lay.setContentsMargins(6, 6, 6, 6)
        self._menu_lay.setSpacing(2)
        self._menu_col_lay.addWidget(self._menu_card, 0, Qt.AlignmentFlag.AlignTop)
        self._menu_col_lay.addStretch(1)
        self._menu_col.setVisible(False)

    def _clear_menu_card(self) -> None:
        while self._menu_lay.count():
            item = self._menu_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()

    def _toggle_thread_menu(self, tid: str) -> None:
        if self._menu_tid == tid and not self._menu_col.isHidden():
            self.close_thread_menu()
            return
        self.open_thread_menu(tid)

    def close_thread_menu(self) -> None:
        self._menu_tid = ""
        self.menu_placement = "none"
        self._outer_lay.removeWidget(self._menu_col)
        self._menu_col.setVisible(False)
        self._refresh_row_highlights()
        card_h = min(self._max_height, self.card.sizeHint().height())
        self.resize(self._main_w, card_h)
        if self._avail_bounds is not None:
            x = max(
                self._avail_bounds.left() + 8,
                min(self._card_screen_x, self._avail_bounds.right() - self._main_w - 8),
            )
            self.move(x, self._card_screen_y)

    def _refresh_row_highlights(self) -> None:
        pill_bg = self._pal.get("pill_bg", "#23252E")
        muted = self._pal.get("muted", "#8E929E")
        fg = self._pal.get("text", "#ECEEF2")
        for tid, row in self._row_frames.items():
            is_hi = tid == self._active_id or tid == self._menu_tid
            row.setStyleSheet(
                f"QFrame {{ background: {pill_bg if is_hi else 'transparent'}; "
                "border: none; border-radius: 8px; } "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
            btn = self._more_buttons.get(tid)
            if btn is not None:
                btn.setIcon(make_more_vert_icon(fg if tid == self._menu_tid else muted, size=15))

    def open_thread_menu(self, tid: str) -> None:
        thread = self._threads_by_id.get(tid)
        if thread is None:
            return
        self._menu_tid = tid
        self._refresh_row_highlights()
        self._clear_menu_card()

        fg = self._pal.get("text", "#ECEEF2")
        muted = self._pal.get("muted", "#8E929E")
        pill_bg = self._pal.get("pill_bg", "#23252E")
        accent = self._pal.get("accent", "#2E8BFF")
        err_col = self._pal.get("err_color", "#FF5A52")
        hairline = self._pal.get("hairline", "#23252E")
        border = self._pal.get("border", "#30333F")

        def _add_item(
            label: str,
            slot,
            *,
            icon: QIcon | None = None,
            text_color: str = fg,
        ) -> QPushButton:
            b = QPushButton(f"  {label}" if icon is not None else label, self._menu_card)
            b.setFlat(True)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            if icon is not None:
                b.setIconSize(QSize(13, 13))
                b.setIcon(icon)
            b.setStyleSheet(
                f"QPushButton {{ background: transparent; border: none; color: {text_color}; "
                "text-align: left; padding: 6px 9px; border-radius: 7px; "
                "font-size: 12px; font-weight: 500; } "
                f"QPushButton:hover {{ background: {pill_bg}; }}"
            )
            b.clicked.connect(slot)
            self._menu_lay.addWidget(b)
            return b

        def _add_sep() -> None:
            d = QFrame(self._menu_card)
            d.setFixedHeight(1)
            d.setStyleSheet(f"background-color: {hairline}; border: none;")
            self._menu_lay.addWidget(d)

        pin_lbl = (
            ("Открепить" if thread.pinned else "Закрепить")
            if self._ru
            else ("Unpin" if thread.pinned else "Pin")
        )
        _add_item(
            pin_lbl,
            lambda _=False, t_id=tid, want=not thread.pinned: self._on_pin(t_id, want),
            icon=make_pin_icon(accent if thread.pinned else muted, filled=thread.pinned, size=13),
        )
        _add_item(
            "Переименовать…" if self._ru else "Rename…",
            lambda _=False, t_id=tid: self._on_rename(t_id),
            icon=make_pencil_icon(muted, 13),
        )
        _add_item(
            "Скачать диалог (.md)…" if self._ru else "Export as Markdown (.md)…",
            lambda _=False, t_id=tid: self._on_export_md(t_id),
            icon=make_download_icon(muted, 13),
        )

        _add_sep()
        folder_sub = ""
        if callable(self._folder_label_fn):
            try:
                folder_sub = str(self._folder_label_fn(thread) or "").strip()
            except Exception:
                folder_sub = ""
        fhdr_txt = "Папка" if self._ru else "Folder"
        if folder_sub:
            if len(folder_sub) > 22:
                folder_sub = "…" + folder_sub[-21:]
            fhdr_txt = f"{fhdr_txt} · {folder_sub}"
        fhdr = QLabel(fhdr_txt, self._menu_card)
        fhdr.setStyleSheet(
            f"background: transparent; color: {muted}; font-size: 10.5px; "
            "font-weight: 600; padding: 4px 9px 2px 9px;"
        )
        self._menu_lay.addWidget(fhdr)

        _add_item(
            "Открыть папку" if self._ru else "Open Folder",
            lambda _=False, t_id=tid: self._on_folder(t_id, "open"),
            icon=make_folder_icon(muted, 13),
        )
        _add_item(
            "Новая папка проекта…" if self._ru else "New Project Folder…",
            lambda _=False, t_id=tid: self._on_folder(t_id, "new_project"),
        )
        _add_item(
            "Выбрать папку диалога…" if self._ru else "Choose Thread Folder…",
            lambda _=False, t_id=tid: self._on_folder(t_id, "choose_folder"),
        )
        _add_item(
            "Корневая папка проектов…" if self._ru else "Set Projects Root…",
            lambda _=False, t_id=tid: self._on_folder(t_id, "set_root"),
        )

        _add_sep()
        _add_item(
            "Удалить" if self._ru else "Delete",
            lambda _=False, t_id=tid: self._on_delete(t_id),
            icon=make_trash_icon(err_col, 13),
            text_color=err_col,
        )

        self._menu_card.adjustSize()

        avail = self._avail_bounds or QRect(0, 0, 1440, 900)
        host = self._host_bounds
        main_w = self._main_w
        sub_w = self._menu_card.width()
        gap = 6
        cand_x = self._card_screen_x

        fits_right_screen = (cand_x + main_w + gap + sub_w) <= (avail.right() - 8)
        fits_left_screen = (cand_x - gap - sub_w) >= (avail.left() + 8)
        fits_right_win = (
            fits_right_screen
            and host is not None
            and (cand_x + main_w + gap + sub_w) <= (host.right() - 8)
        )
        fits_left_win = (
            fits_left_screen
            and host is not None
            and (cand_x - gap - sub_w) >= (host.left() + 8)
        )
        if fits_right_win:
            placement = "right"
        elif fits_left_win:
            placement = "left"
        elif fits_right_screen:
            placement = "right"
        elif fits_left_screen:
            placement = "left"
        elif (main_w + gap + sub_w) <= (avail.width() - 16):
            placement = "left" if cand_x > avail.center().x() else "right"
        else:
            placement = "overlap"

        self.menu_placement = placement
        if placement == "overlap":
            self._menu_card.setStyleSheet(
                f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
                f"border: 1.5px solid {accent}; border-radius: 12px; }}"
            )
        else:
            self._menu_card.setStyleSheet(
                f"QFrame#AgPopoverCard {{ background-color: {self._bg}; "
                f"border: 1px solid {border}; border-radius: 12px; }}"
            )

        self._outer_lay.removeWidget(self._menu_col)
        if placement == "right":
            self._outer_lay.addWidget(self._menu_col, 0, Qt.AlignmentFlag.AlignTop)
            self._menu_col.setVisible(True)
            total_w = main_w + gap + sub_w
            x = cand_x
        elif placement == "left":
            self._outer_lay.insertWidget(0, self._menu_col, 0, Qt.AlignmentFlag.AlignTop)
            self._menu_col.setVisible(True)
            total_w = main_w + gap + sub_w
            x = cand_x - gap - sub_w
        else:
            self._menu_col.setParent(self)
            self._menu_col.setVisible(True)
            total_w = main_w
            x = cand_x

        card_h = self.card.sizeHint().height()
        menu_h = self._menu_card.sizeHint().height()
        total_h = min(max(self._max_height, menu_h + 16), max(card_h, menu_h + 12))
        self.resize(total_w, total_h)

        x = max(avail.left() + 8, min(x, avail.right() - total_w - 8))
        y = max(avail.top() + 8, min(self._card_screen_y, avail.bottom() - total_h - 8))
        self.move(x, y)

        row_frame = self._row_frames.get(tid)
        row_y = (
            row_frame.mapTo(self.card, QPoint(0, 0)).y()
            if (row_frame is not None and self.card.height() > 0)
            else 36
        )
        if placement == "overlap":
            self._menu_top_pad.setFixedHeight(0)
            top_y = max(6, min(row_y, max(6, self.height() - menu_h - 6)))
            ov_x = max(6, self.width() - sub_w - 6)
            self._menu_col.setGeometry(ov_x, top_y, sub_w, menu_h)
            self._menu_col.raise_()
            self._menu_col.show()
        else:
            max_pad = max(0, total_h - menu_h)
            self._menu_top_pad.setFixedHeight(max(0, min(row_y, max_pad)))
        self.raise_()

    def show_anchored(
        self,
        anchor: QWidget,
        *,
        above: bool = False,
        min_width: int = 300,
        max_height: int = 380,
        bounds: QRect | None = None,
        window_bounds: QRect | None = None,
    ) -> None:
        self._anchor_widget = anchor
        self._max_height = int(max_height)
        top_left = anchor.mapToGlobal(QPoint(0, 0))
        if bounds is not None:
            avail = QRect(bounds)
        else:
            screen = QApplication.screenAt(top_left) or QApplication.primaryScreen()
            avail = (
                screen.availableGeometry()
                if screen is not None
                else QRect(0, 0, 1440, 900)
            )
        self._avail_bounds = avail

        host_rect = window_bounds
        if host_rect is None:
            win = anchor.window()
            if win is not None and win is not self and win.width() > 0:
                win_tl = win.mapToGlobal(QPoint(0, 0))
                host_rect = QRect(win_tl, win.size())
        self._host_bounds = host_rect

        max_card_w = max(240, min(420, avail.width() - 16))
        main_w = min(max_card_w, max(min_width, anchor.width(), self.card.sizeHint().width()))
        self._main_w = main_w
        self.card.setFixedWidth(main_w)
        self._outer_lay.removeWidget(self._menu_col)
        self._menu_col.setVisible(False)

        self.adjustSize()
        h = min(max_height, self.card.sizeHint().height())
        self.resize(main_w, h)

        x = max(avail.left() + 8, min(top_left.x(), avail.right() - main_w - 8))
        y = top_left.y() - h - 6 if above else top_left.y() + anchor.height() + 6
        if y < avail.top() + 8:
            y = top_left.y() + anchor.height() + 6
        elif y + h > avail.bottom() - 8:
            y = max(avail.top() + 8, top_left.y() - h - 6)

        self._card_screen_x = x
        self._card_screen_y = y
        self.move(x, y)
        self.show()
        self.raise_()

    def _on_new(self) -> None:
        self.close()
        self.new_thread_requested.emit()

    def _on_pin(self, tid: str, pinned: bool) -> None:
        self.close()
        self.pin_toggled.emit(tid, pinned)

    def _on_rename(self, tid: str) -> None:
        self.close()
        self.rename_requested.emit(tid)

    def _on_export_md(self, tid: str) -> None:
        self.close()
        self.export_md_requested.emit(tid)

    def _on_folder(self, tid: str, action: str) -> None:
        self.close()
        self.folder_action_requested.emit(tid, action)

    def _on_delete(self, tid: str) -> None:
        self.close()
        self.delete_requested.emit(tid)


class AddContextPopup(_FloatingPopover):
    action_selected = Signal(str)

    def __init__(
        self,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(pal, parent)
        ru = str(lang).lower().startswith("ru")
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        pill_bg = pal.get("pill_bg", "#23252E")

        self._add_section_header("Добавить контекст" if ru else "Add Context")

        items = [
            ("files", make_paperclip_icon(fg, 14), "Файлы…" if ru else "Files"),
            ("folder", make_folder_icon(fg, 14), "Папка…" if ru else "Folder"),
            (
                "s2p",
                make_wave_icon(fg, 14),
                "Touchstone (.s2p / .s1p)" if ru else "Touchstone (.s2p / .s1p)",
            ),
            (
                "active_project",
                make_target_icon(fg, 14),
                "Текущий фильтр" if ru else "Active Filter Project",
            ),
        ]
        for action_key, icon, label in items:
            btn = QPushButton(f"  {label}", self.card)
            btn.setIconSize(QSize(14, 14))
            btn.setIcon(icon)
            btn.setFlat(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: transparent; border: none; color: {fg}; "
                "text-align: left; padding: 7px 10px; border-radius: 8px; "
                "font-size: 12px; font-weight: 500; } "
                f"QPushButton:hover {{ background: {pill_bg}; }}"
            )
            btn.clicked.connect(lambda _=False, k=action_key: self._pick(k))
            self.body.addWidget(btn)

        hint = QLabel(
            "Поддержка .fbench.json, .ftr, .s2p, .cir, .csv"
            if ru
            else "Supports .fbench.json, .ftr, .s2p, .cir, .csv",
            self.card,
        )
        hint.setStyleSheet(
            f"background: transparent; color: {muted}; font-size: 10px; padding: 4px 10px 2px 10px;"
        )
        self.body.addWidget(hint)

    def _pick(self, action_key: str) -> None:
        self.close()
        self.action_selected.emit(action_key)


def make_context_ring_icon(
    ratio: float,
    track_color: str,
    fill_color: str,
    size: int = 13,
) -> QIcon:
    dpr = 2
    px = size * dpr
    pm = QPixmap(px, px)
    pm.setDevicePixelRatio(float(dpr))
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pad = 2.0
    rect = QRectF(pad, pad, size - 2.0 * pad, size - 2.0 * pad)
    pen_bg = QPen(QColor(track_color), 1.8)
    pen_bg.setCapStyle(Qt.PenCapStyle.RoundCap)
    p.setPen(pen_bg)
    p.drawEllipse(rect)

    frac = max(0.0, min(1.0, float(ratio)))
    if frac > 0.005:
        pen_fg = QPen(QColor(fill_color), 1.9)
        pen_fg.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen_fg)
        span = -int(round(frac * 360.0 * 16.0))
        p.drawArc(rect, 90 * 16, span)
    p.end()
    return QIcon(pm)


class SlashCommandPalette(QFrame):
    """Non-focus-stealing inline slash-command menu anchored above the composer."""

    command_selected = Signal(str)

    def __init__(
        self,
        *,
        pal: dict[str, Any],
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("SlashCommandPalette")
        self._pal = pal
        self._ru = str(lang).lower().startswith("ru")
        self._commands: list[SlashCommandSpec] = []
        self._selected_idx: int = 0
        self._rows: list[QFrame] = []

        outer = QVBoxLayout(self)
        outer.setContentsMargins(6, 6, 6, 6)
        outer.setSpacing(2)

        self._scroll = QScrollArea(self)
        self._scroll.setWidgetResizable(True)
        self._scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._inner = QWidget(self._scroll)
        self._lay = QVBoxLayout(self._inner)
        self._lay.setContentsMargins(0, 0, 2, 0)
        self._lay.setSpacing(1)
        self._scroll.setWidget(self._inner)
        outer.addWidget(self._scroll)

        self._apply_card_style()
        self.setVisible(False)

    def set_theme(self, pal: dict[str, Any], lang: str) -> None:
        self._pal = pal
        self._ru = str(lang).lower().startswith("ru")
        self._apply_card_style()
        if self._commands:
            self.set_commands(self._commands)

    def _apply_card_style(self) -> None:
        is_dark = bool(self._pal.get("is_dark", True))
        bg = str(self._pal.get("popup_bg", "#1D1F26" if is_dark else "#FFFFFF"))
        border = str(self._pal.get("border", "#30333F" if is_dark else "#D8DCE5"))
        self.setStyleSheet(
            f"QFrame#SlashCommandPalette {{ background-color: {bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        self._scroll.setStyleSheet(f"QScrollArea {{ background: {bg}; border: none; }}")
        self._scroll.viewport().setStyleSheet(f"background: {bg};")
        self._inner.setStyleSheet(f"background: {bg};")

    def set_commands(self, commands: list[SlashCommandSpec]) -> None:
        self._commands = list(commands)
        self._selected_idx = 0 if self._commands else -1
        self._rows.clear()
        while self._lay.count():
            item = self._lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        if not self._commands:
            self.setVisible(False)
            return

        fg = str(self._pal.get("text", "#ECEEF2"))
        muted = str(self._pal.get("muted", "#8E929E"))
        accent = str(self._pal.get("accent", "#2E8BFF"))
        last_cat = ""
        row_h = 0

        for spec in self._commands:
            if spec.category != last_cat:
                last_cat = spec.category
                if spec.category == "workflow":
                    hdr = QLabel(
                        "Инженерные команды" if self._ru else "Filter Workflows",
                        self._inner,
                    )
                    hdr.setStyleSheet(
                        f"background: transparent; color: {muted}; font-size: 10px; "
                        "font-weight: 700; padding: 6px 8px 2px 8px;"
                    )
                    self._lay.addWidget(hdr)
                    row_h += 22

            row = QFrame(self._inner)
            row.setCursor(Qt.CursorShape.PointingHandCursor)
            rlay = QHBoxLayout(row)
            rlay.setContentsMargins(9, 5, 9, 5)
            rlay.setSpacing(10)

            cmd_lbl = QLabel(spec.slash_name, row)
            cmd_color = accent if spec.category == "workflow" else fg
            cmd_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {cmd_color}; "
                "font-size: 12px; font-weight: 600;"
            )
            rlay.addWidget(cmd_lbl, 0)

            desc_lbl = QLabel(spec.description(self._ru), row)
            desc_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11.5px;"
            )
            desc_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            rlay.addWidget(desc_lbl, 1)

            def _click(event, name=spec.name):
                if event.button() == Qt.MouseButton.LeftButton:
                    self.command_selected.emit(name)

            row.mousePressEvent = _click  # type: ignore[method-assign]
            self._lay.addWidget(row)
            self._rows.append(row)
            row_h += 29

        self._scroll.setFixedHeight(min(248, max(34, row_h + 4)))
        self._refresh_selection_styles()
        self.setVisible(True)

    def _refresh_selection_styles(self) -> None:
        is_dark = bool(self._pal.get("is_dark", True))
        pill_bg = str(self._pal.get("pill_bg", "#23252E" if is_dark else "#EEF1F6"))
        for idx, row in enumerate(self._rows):
            bg = pill_bg if idx == self._selected_idx else "transparent"
            row.setStyleSheet(
                f"QFrame {{ background: {bg}; border: none; border-radius: 7px; }} "
                f"QFrame:hover {{ background: {pill_bg}; }}"
            )
        if 0 <= self._selected_idx < len(self._rows):
            self._scroll.ensureWidgetVisible(self._rows[self._selected_idx], 0, 8)

    def move_selection(self, delta: int) -> None:
        if not self._commands:
            return
        self._selected_idx = (self._selected_idx + int(delta)) % len(self._commands)
        self._refresh_selection_styles()

    def selected_command(self) -> SlashCommandSpec | None:
        if 0 <= self._selected_idx < len(self._commands):
            return self._commands[self._selected_idx]
        return None
