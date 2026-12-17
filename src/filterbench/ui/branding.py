"""FilterBench monochrome sculptural logo renderer and Qt application icon factory.

Loads the master 1024×1024 pure-monochrome sculptural squircle artwork
(``assets/filterbench_icon.png``, matching ``filterbench_icon.icns``,
``filterbench_icon.ico``, and ``filterbench_icon.svg``) with high-quality smooth
scaling across every macOS Dock size (16 px to 1024 px Retina magnification),
Windows Taskbar, Linux desktops, and headless CI.  Includes a matching
anti-aliased QPainter monochrome 4-ribbon fallback if the PNG asset is absent.
"""
from __future__ import annotations

import struct
import sys

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QIcon,
    QImage,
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

_CACHED_MASTER_IMAGE: QImage | None = None
_CACHED_MASTER_PATH: str | None = None


def _load_master_image() -> QImage | None:
    """Load and cache the master 1024×1024 monochrome icon PNG if present."""
    global _CACHED_MASTER_IMAGE, _CACHED_MASTER_PATH
    path_str = str(LOGO_PNG_PATH)
    if _CACHED_MASTER_PATH == path_str and _CACHED_MASTER_IMAGE is not None:
        return _CACHED_MASTER_IMAGE
    if LOGO_PNG_PATH.is_file():
        img = QImage(path_str)
        if not img.isNull():
            _CACHED_MASTER_IMAGE = img
            _CACHED_MASTER_PATH = path_str
            return img
    return None


def _render_vector_fallback(size: int, dpr: float) -> QPixmap:
    """Pure QPainter monochrome 4-ribbon sculptural fallback (matching SVG/PNG)."""
    px = max(16, int(round(size * dpr)))
    pm = QPixmap(px, px)
    pm.fill(Qt.transparent)
    pm.setDevicePixelRatio(dpr)

    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)
    p.setRenderHint(QPainter.SmoothPixmapTransform, True)

    s = float(size) / 256.0
    p.scale(s, s)

    tile = QRectF(25.0, 25.0, 206.0, 206.0)
    tile_r = 46.0

    bg = QLinearGradient(25.0, 25.0, 231.0, 231.0)
    bg.setColorAt(0.0, QColor("#2D2D2F"))
    bg.setColorAt(0.5, QColor("#1E1E20"))
    bg.setColorAt(1.0, QColor("#111113"))

    p.setBrush(bg)
    p.setPen(Qt.NoPen)
    p.drawRoundedRect(tile, tile_r, tile_r)

    clip_path = QPainterPath()
    clip_path.addRoundedRect(tile, tile_r, tile_r)
    p.setClipPath(clip_path)

    ribbons = (
        (112.0, 74.0, 56.0, 80.0, 156.0, "#F2F2F2", "#D6D6D6"),
        (132.0, 96.0, 80.0, 100.0, 176.0, "#DEDEDE", "#BDBDBD"),
        (152.0, 118.0, 104.0, 122.0, 195.0, "#C4C4C4", "#A2A2A2"),
        (172.0, 140.0, 128.0, 143.0, 212.0, "#A8A8A8", "#888888"),
    )
    for y_l, y_rise, y_pk, y_fall, y_r, c_hi, c_lo in ribbons:
        path = QPainterPath(QPointF(18.0, y_l))
        path.cubicTo(62.0, y_l, 88.0, y_l - 6.0, 115.0, y_rise)
        path.cubicTo(130.0, y_pk, 144.0, y_pk, 156.0, y_fall)
        path.cubicTo(174.0, y_fall + 32.0, 190.0, y_r - 4.0, 238.0, y_r)
        path.lineTo(238.0, y_r + 20.0)
        path.cubicTo(190.0, y_r + 16.0, 170.0, y_fall + 50.0, 150.0, y_fall + 20.0)
        path.cubicTo(140.0, y_pk + 24.0, 128.0, y_pk + 24.0, 114.0, y_rise + 22.0)
        path.cubicTo(86.0, y_l + 16.0, 62.0, y_l + 20.0, 18.0, y_l + 20.0)
        path.closeSubpath()

        g = QLinearGradient(25.0, y_pk, 231.0, y_r + 20.0)
        g.setColorAt(0.0, QColor(c_lo))
        g.setColorAt(0.5, QColor(c_hi))
        g.setColorAt(1.0, QColor(c_lo))
        p.setBrush(g)
        p.setPen(QPen(QColor(16, 16, 18, 170), 3.0))
        p.drawPath(path)

    p.setClipping(False)
    rim = QLinearGradient(25.0, 25.0, 231.0, 231.0)
    rim.setColorAt(0.0, QColor(255, 255, 255, 86))
    rim.setColorAt(0.5, QColor(180, 180, 180, 48))
    rim.setColorAt(1.0, QColor(255, 255, 255, 32))
    p.setBrush(Qt.NoBrush)
    p.setPen(QPen(rim, 3.0))
    p.drawRoundedRect(tile.adjusted(1.5, 1.5, -1.5, -1.5), tile_r - 1.5, tile_r - 1.5)

    p.end()
    return pm


def render_logo_pixmap(size: int = 128, *, dpr: float = 1.0) -> QPixmap:
    """Render the monochrome sculptural FilterBench squircle icon at ``size`` logical px."""
    px = max(16, int(round(size * dpr)))
    master = _load_master_image()
    if master is not None:
        scaled = (
            master
            if (master.width() == px and master.height() == px)
            else master.scaled(px, px, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )
        pm = QPixmap.fromImage(scaled)
        pm.setDevicePixelRatio(dpr)
        return pm
    return _render_vector_fallback(size, dpr)


def _load_ico_pixmaps() -> list[QPixmap]:
    """Read PNG-encoded frames directly from ``filterbench_icon.ico`` (no qico plugin needed)."""
    if not LOGO_ICO_PATH.is_file():
        return []
    try:
        raw = LOGO_ICO_PATH.read_bytes()
        if len(raw) < 6:
            return []
        reserved, ico_type, count = struct.unpack_from("<HHH", raw, 0)
        if reserved != 0 or ico_type != 1 or count == 0:
            return []
        pixmaps: list[QPixmap] = []
        for i in range(count):
            entry_off = 6 + 16 * i
            if entry_off + 16 > len(raw):
                break
            _w, _h, _cc, _r, _pl, _bpp, size, offset = struct.unpack_from("<BBBBHHII", raw, entry_off)
            if offset + size > len(raw):
                continue
            chunk = raw[offset : offset + size]
            if chunk[:8] != b"\x89PNG\r\n\x1a\n":
                continue
            img = QImage.fromData(chunk, "PNG")
            if not img.isNull():
                pixmaps.append(QPixmap.fromImage(img))
        return pixmaps
    except OSError:
        return []


def create_app_icon(*, platform: str | None = None) -> QIcon:
    """Create a multi-resolution monochrome QIcon tailored to the host platform.

    On Windows (``win32``), uses the full-bleed (~96% fill) multi-resolution
    ``filterbench_icon.ico`` frames so the running taskbar icon matches pinned
    Windows apps and the embedded ``.exe`` icon identically.  On macOS and
    other desktops, scales the Apple-HIG padded master PNG across 16–1024 px.
    """
    plat = sys.platform if platform is None else platform
    icon = QIcon()
    if plat == "win32":
        ico_pms = _load_ico_pixmaps()
        if ico_pms:
            for pm in ico_pms:
                icon.addPixmap(pm)
            return icon
    for sz in APP_ICON_SIZES:
        icon.addPixmap(render_logo_pixmap(sz))
    return icon
