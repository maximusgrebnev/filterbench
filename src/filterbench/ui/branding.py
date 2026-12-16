"""FilterBench vector logo renderer and Qt application icon factory.

Renders the FilterBench emblem directly with anti-aliased QPainter primitives
(matching ``assets/filterbench_icon.svg``) so the app icon and header badge
work crisply across macOS, Linux, Windows, Retina displays, and headless CI
without depending on optional QtSvg image-format plugins.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)

from ..runtime import ui_assets_dir

ASSETS_DIR = ui_assets_dir()
LOGO_SVG_PATH = ASSETS_DIR / "filterbench_icon.svg"
LOGO_PNG_PATH = ASSETS_DIR / "filterbench_icon.png"
LOGO_ICO_PATH = ASSETS_DIR / "filterbench_icon.ico"
LOGO_ICNS_PATH = ASSETS_DIR / "filterbench_icon.icns"


def render_logo_pixmap(size: int = 128, *, dpr: float = 1.0) -> QPixmap:
    """Render the FilterBench rounded RF-filter emblem at ``size`` logical px."""
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)

    # Draw in a normalized 256×256 coordinate frame
    s = float(size) / 256.0
    p.scale(s, s)

    # 1. Rounded app tile with subtle deep-slate -> midnight-blue gradient
    tile = QRectF(10.0, 10.0, 236.0, 236.0)
    bg = QLinearGradient(10.0, 10.0, 246.0, 246.0)
    bg.setColorAt(0.0, QColor("#0F172A"))
    bg.setColorAt(0.55, QColor("#0B132B"))
    bg.setColorAt(1.0, QColor("#172554"))

    rim = QLinearGradient(10.0, 10.0, 246.0, 246.0)
    rim.setColorAt(0.0, QColor(56, 189, 248, 200))
    rim.setColorAt(0.5, QColor(51, 65, 85, 175))
    rim.setColorAt(1.0, QColor(250, 204, 21, 185))

    p.setBrush(bg)
    p.setPen(QPen(rim, 5.5))
    p.drawRoundedRect(tile, 52.0, 52.0)

    # Clip inner graphics gently inside the rounded tile
    clip_path = QPainterPath()
    clip_path.addRoundedRect(QRectF(14.0, 14.0, 228.0, 228.0), 48.0, 48.0)
    p.setClipPath(clip_path)

    # 2. Subtle RF graticule
    if size >= 24:
        p.setPen(QPen(QColor(56, 189, 248, 36), 1.8))
        for y in (74.0, 120.0, 166.0):
            p.drawLine(QPointF(40.0, y), QPointF(216.0, y))
        for x in (88.0, 142.0, 190.0):
            p.drawLine(QPointF(x, 42.0), QPointF(x, 208.0))

        # Cutoff vertical dashed reference
        dash_pen = QPen(QColor(148, 163, 184, 115), 2.2, Qt.DashLine)
        p.setPen(dash_pen)
        p.drawLine(QPointF(142.0, 46.0), QPointF(142.0, 208.0))

    # 3. Primary S21 elliptic magnitude curve path
    s21_path = QPainterPath(QPointF(36.0, 82.0))
    s21_path.cubicTo(62.0, 75.0, 84.0, 87.0, 106.0, 80.0)
    s21_path.cubicTo(122.0, 75.0, 134.0, 79.0, 142.0, 96.0)
    s21_path.cubicTo(150.0, 118.0, 158.0, 176.0, 168.0, 194.0)
    s21_path.cubicTo(176.0, 206.0, 184.0, 166.0, 196.0, 168.0)
    s21_path.cubicTo(206.0, 170.0, 212.0, 184.0, 220.0, 192.0)

    # Soft cyan glow fill under passband/rolloff
    fill_path = QPainterPath(s21_path)
    fill_path.lineTo(220.0, 212.0)
    fill_path.lineTo(36.0, 212.0)
    fill_path.closeSubpath()
    glow = QLinearGradient(0.0, 76.0, 0.0, 210.0)
    glow.setColorAt(0.0, QColor(56, 189, 248, 84))
    glow.setColorAt(1.0, QColor(56, 189, 248, 0))
    p.setPen(Qt.NoPen)
    p.setBrush(glow)
    p.drawPath(fill_path)

    # 4. Emerald S11 return-loss curve
    s11_path = QPainterPath(QPointF(36.0, 148.0))
    s11_path.cubicTo(56.0, 144.0, 68.0, 158.0, 76.0, 196.0)
    s11_path.cubicTo(84.0, 156.0, 98.0, 144.0, 110.0, 156.0)
    s11_path.cubicTo(118.0, 164.0, 124.0, 198.0, 130.0, 156.0)
    s11_path.cubicTo(138.0, 110.0, 154.0, 84.0, 220.0, 82.0)
    s11_pen = QPen(QColor(52, 211, 153, 225), 6.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setBrush(Qt.NoBrush)
    p.setPen(s11_pen)
    p.drawPath(s11_path)

    # 5. Bold cyan-to-amber S21 trace
    s21_grad = QLinearGradient(36.0, 80.0, 220.0, 190.0)
    s21_grad.setColorAt(0.0, QColor("#38BDF8"))
    s21_grad.setColorAt(0.65, QColor("#7DD3FC"))
    s21_grad.setColorAt(1.0, QColor("#FACC15"))
    s21_pen = QPen(s21_grad, 12.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(s21_pen)
    p.drawPath(s21_path)

    # 6. Golden inductor coil emblem in upper-right corner
    coil_pen = QPen(QColor("#FACC15"), 5.2, Qt.SolidLine, Qt.RoundCap)
    p.setPen(coil_pen)
    for cx in (164.0, 180.0, 196.0):
        p.drawArc(QRectF(cx, 46.0, 16.0, 18.0), 0, 180 * 16)

    # 7. Cutoff (-3 dB) & transmission-zero highlight nodes
    p.setBrush(QColor("#0B1120"))
    p.setPen(QPen(QColor("#38BDF8"), 4.8))
    p.drawEllipse(QPointF(142.0, 96.0), 8.5, 8.5)

    p.setBrush(QColor("#FACC15"))
    p.setPen(QPen(QColor("#0B1120"), 3.2))
    p.drawEllipse(QPointF(168.0, 194.0), 8.0, 8.0)

    p.end()
    return pm


def create_app_icon() -> QIcon:
    """Create a multi-resolution QIcon for desktop/dock/window chrome."""
    icon = QIcon()
    for sz in (16, 24, 32, 48, 64, 128, 256):
        icon.addPixmap(render_logo_pixmap(sz))
    return icon
