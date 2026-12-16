"""FilterBench monochrome vector logo renderer and Qt application icon factory.

Renders the FilterBench monochrome RF-filter emblem directly with anti-aliased
QPainter primitives (matching ``assets/filterbench_icon.svg``) using macOS HIG
squircle proportions (~10% safe canvas margin) so it scales crisply across every
macOS Dock size (16 px to 1024 px Retina magnification), Windows Taskbar, Linux
desktops, and headless CI without depending on optional QtSvg plugins.
"""
from __future__ import annotations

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

# Full multi-resolution icon ladder (16 px toolbar/menu up to 1024 px Retina Dock)
APP_ICON_SIZES: tuple[int, ...] = (16, 24, 32, 48, 64, 128, 256, 512, 1024)


def render_logo_pixmap(size: int = 128, *, dpr: float = 1.0) -> QPixmap:
    """Render the monochrome FilterBench squircle emblem at ``size`` logical px."""
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)

    # Normalized 256×256 coordinate frame with Apple HIG ~10% safe Dock margin
    # (206×206 squircle centered at 128,128 -> matches native macOS Dock icons at any size)
    s = float(size) / 256.0
    p.scale(s, s)

    tile = QRectF(25.0, 25.0, 206.0, 206.0)
    tile_r = 46.0

    # 1. Monochrome obsidian / graphite squircle tile (OS Dock supplies soft native shadow)
    bg = QLinearGradient(25.0, 25.0, 231.0, 231.0)
    bg.setColorAt(0.0, QColor("#2C2C2E"))
    bg.setColorAt(0.5, QColor("#1C1C1E"))
    bg.setColorAt(1.0, QColor("#0E0E10"))

    rim = QLinearGradient(25.0, 25.0, 231.0, 231.0)
    rim.setColorAt(0.0, QColor(255, 255, 255, 88))
    rim.setColorAt(0.45, QColor(142, 142, 147, 56))
    rim.setColorAt(1.0, QColor(255, 255, 255, 42))

    p.setBrush(bg)
    p.setPen(QPen(rim, 3.2))
    p.drawRoundedRect(tile, tile_r, tile_r)

    # Clip inner graphics cleanly inside the squircle tile
    clip_path = QPainterPath()
    clip_path.addRoundedRect(tile.adjusted(2.0, 2.0, -2.0, -2.0), tile_r - 2.0, tile_r - 2.0)
    p.setClipPath(clip_path)

    # Subtle top-half glass specular sheen
    sheen = QLinearGradient(0.0, 25.0, 0.0, 132.0)
    sheen.setColorAt(0.0, QColor(255, 255, 255, 22))
    sheen.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.setPen(Qt.NoPen)
    p.setBrush(sheen)
    p.drawRect(QRectF(25.0, 25.0, 206.0, 108.0))

    # 2. Subtle monochrome RF graticule (omitted below 32 px for clean tiny-icon legibility)
    if size >= 32:
        p.setPen(QPen(QColor(255, 255, 255, 22), 1.6))
        for y in (82.0, 124.0, 166.0):
            p.drawLine(QPointF(48.0, y), QPointF(208.0, y))
        for x in (92.0, 140.0, 184.0):
            p.drawLine(QPointF(x, 52.0), QPointF(x, 202.0))

        # Cutoff vertical dashed reference
        dash_pen = QPen(QColor(209, 209, 214, 96), 2.0, Qt.DashLine)
        p.setPen(dash_pen)
        p.drawLine(QPointF(140.0, 56.0), QPointF(140.0, 202.0))

    # 3. Primary S21 elliptic magnitude response curve
    s21_path = QPainterPath(QPointF(46.0, 90.0))
    s21_path.cubicTo(68.0, 84.0, 88.0, 94.0, 108.0, 88.0)
    s21_path.cubicTo(122.0, 84.0, 133.0, 88.0, 140.0, 103.0)
    s21_path.cubicTo(148.0, 122.0, 154.0, 174.0, 164.0, 189.0)
    s21_path.cubicTo(171.0, 199.0, 178.0, 165.0, 189.0, 167.0)
    s21_path.cubicTo(198.0, 169.0, 203.0, 180.0, 210.0, 188.0)

    # Soft silver-white vertical area fill under passband/rolloff
    fill_path = QPainterPath(s21_path)
    fill_path.lineTo(210.0, 208.0)
    fill_path.lineTo(46.0, 208.0)
    fill_path.closeSubpath()
    glow = QLinearGradient(0.0, 84.0, 0.0, 204.0)
    glow.setColorAt(0.0, QColor(255, 255, 255, 42))
    glow.setColorAt(1.0, QColor(255, 255, 255, 0))
    p.setPen(Qt.NoPen)
    p.setBrush(glow)
    p.drawPath(fill_path)

    # 4. Secondary S11 return-loss curve (muted brushed silver)
    s11_path = QPainterPath(QPointF(46.0, 148.0))
    s11_path.cubicTo(64.0, 145.0, 75.0, 157.0, 82.0, 190.0)
    s11_path.cubicTo(89.0, 155.0, 101.0, 145.0, 112.0, 156.0)
    s11_path.cubicTo(119.0, 163.0, 124.0, 192.0, 130.0, 155.0)
    s11_path.cubicTo(137.0, 115.0, 152.0, 92.0, 210.0, 90.0)
    s11_w = 5.6 if size >= 32 else 7.2
    s11_pen = QPen(QColor(152, 152, 157, 205), s11_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setBrush(Qt.NoBrush)
    p.setPen(s11_pen)
    p.drawPath(s11_path)

    # 5. Bold pure-white -> platinum S21 trace (slightly bolder at tiny sizes for crispness)
    s21_grad = QLinearGradient(46.0, 88.0, 210.0, 188.0)
    s21_grad.setColorAt(0.0, QColor("#FFFFFF"))
    s21_grad.setColorAt(0.65, QColor("#F2F2F7"))
    s21_grad.setColorAt(1.0, QColor("#C7C7CC"))
    s21_w = 10.6 if size >= 32 else 13.5
    s21_pen = QPen(s21_grad, s21_w, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
    p.setPen(s21_pen)
    p.drawPath(s21_path)

    # 6. Monochrome silver inductor coil emblem in upper-right corner
    if size >= 24:
        coil_pen = QPen(QColor("#D1D1D6"), 4.6, Qt.SolidLine, Qt.RoundCap)
        p.setPen(coil_pen)
        for cx in (158.0, 172.0, 186.0):
            p.drawArc(QRectF(cx, 56.0, 14.0, 16.0), 0, 180 * 16)

    # 7. High-contrast monochrome cutoff (-3 dB) & transmission-zero nodes
    p.setBrush(QColor("#141416"))
    p.setPen(QPen(QColor("#FFFFFF"), 4.2))
    p.drawEllipse(QPointF(140.0, 103.0), 7.6, 7.6)

    p.setBrush(QColor("#FFFFFF"))
    p.setPen(QPen(QColor("#141416"), 2.8))
    p.drawEllipse(QPointF(164.0, 189.0), 7.0, 7.0)

    p.end()
    return pm


def create_app_icon() -> QIcon:
    """Create a multi-resolution monochrome QIcon scalable from 16 px to 1024 px Retina Dock."""
    icon = QIcon()
    for sz in APP_ICON_SIZES:
        icon.addPixmap(render_logo_pixmap(sz))
    return icon
