"""High-DPI interactive QPainter circuit schematic canvas with clickable components."""
from __future__ import annotations

import math
from pathlib import Path

from PySide6.QtCore import QEvent, QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QBrush, QColor, QFont, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ..pdf_report import localize_bom_field, localize_engineering_phrase, localize_network_report
from ..schematic import SchematicDocument, Symbol, split_q_lines, to_svg
from .i18n import get_language, tr
from .theme import DARK_PALETTE


def _symbol_hit_rect(s: Symbol) -> QRectF:
    """Generous hit-test bounding box in schematic document coordinates."""
    x, y, sp = s.x, s.y, s.span
    if s.kind == "opamp_block":
        return QRectF(x - sp * 0.5 - 4.0, y - 48.0, sp + 8.0, 96.0)
    if s.orientation == "H":
        half_w = max(sp * 0.5 + 10.0, 38.0)
        return QRectF(x - half_w, y - 34.0, 2.0 * half_w, 54.0)
    # Vertical element (shunt L/C or vertical RL) + right-side label text
    half_h = max(sp * 0.5 + 8.0, 24.0)
    return QRectF(x - 18.0, y - half_h, 96.0, 2.0 * half_h)


class SchematicWidget(QWidget):
    """Renders a :class:`~filterbench.schematic.SchematicDocument` with clickable symbols."""

    MIN_ZOOM = 0.5
    MAX_ZOOM = 4.0
    BUTTON_STEP = 1.15

    symbol_clicked = Signal(object)
    zoom_changed = Signal(float)

    def __init__(self, palette: dict | None = None, parent=None):
        super().__init__(parent)
        self._doc: SchematicDocument | None = None
        self._pal = palette or DARK_PALETTE
        self._zoom = 1.0
        self._target_zoom = 1.0
        self._zoom_anim_timer = QTimer(self)
        self._zoom_anim_timer.setInterval(16)
        self._zoom_anim_timer.timeout.connect(self._step_zoom_animation)
        self._empty_message = "Run Design to synthesize and view the circuit schematic."
        self._hovered_symbol: Symbol | None = None
        self._press_pos: QPointF | None = None
        self._last_transform: tuple[float, float, float] = (1.0, 0.0, 0.0)
        self.setMinimumHeight(165)
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

    def set_palette(self, palette: dict) -> None:
        self._pal = palette
        self.update()

    def set_document(self, doc: SchematicDocument | None,
                     empty_message: str | None = None) -> None:
        self._doc = doc
        self._zoom_anim_timer.stop()
        self._zoom = 1.0
        self._target_zoom = 1.0
        self._hovered_symbol = None
        if empty_message is not None:
            self._empty_message = empty_message
        self.setCursor(Qt.ArrowCursor)
        self.zoom_changed.emit(self._zoom)
        self.update()

    @property
    def document(self) -> SchematicDocument | None:
        return self._doc

    @property
    def zoom(self) -> float:
        return self._zoom

    @property
    def target_zoom(self) -> float:
        return self._target_zoom

    def set_zoom(self, value: float, *, animate: bool = True) -> None:
        """Set schematic zoom factor smoothly within ``[MIN_ZOOM, MAX_ZOOM]``."""
        clamped = max(self.MIN_ZOOM, min(self.MAX_ZOOM, float(value)))
        self._target_zoom = clamped
        if not animate or abs(clamped - self._zoom) < 1e-4:
            self._zoom_anim_timer.stop()
            self._zoom = clamped
            self.zoom_changed.emit(self._zoom)
            self.update()
            return
        if not self._zoom_anim_timer.isActive():
            self._zoom_anim_timer.start()
        self.zoom_changed.emit(self._target_zoom)

    def _step_zoom_animation(self) -> None:
        diff = self._target_zoom - self._zoom
        if abs(diff) < 0.002:
            self._zoom = self._target_zoom
            self._zoom_anim_timer.stop()
        else:
            self._zoom += diff * 0.28
        self.update()

    def zoom_in(self, *, animate: bool = True) -> None:
        """Gently zoom in one step."""
        self.set_zoom(self._target_zoom * self.BUTTON_STEP, animate=animate)

    def zoom_out(self, *, animate: bool = True) -> None:
        """Gently zoom out one step."""
        self.set_zoom(self._target_zoom / self.BUTTON_STEP, animate=animate)

    def reset_zoom(self, *, animate: bool = True) -> None:
        """Reset schematic zoom to 100% (Fit)."""
        self.set_zoom(1.0, animate=animate)

    def _header_height(self) -> float:
        """Height reserved for the crisp unscaled top header strip in interactive view."""
        if self._doc is None:
            return 0.0
        has_title = any(a.role == "title" for a in self._doc.annotations)
        n_sub = sum(1 for a in self._doc.annotations if a.role == "subtitle")
        has_badge = bool(self._doc.badge)
        if not (has_title or n_sub or has_badge):
            return 0.0
        h = 10.0
        if has_title:
            h += 20.0
        h += min(n_sub, 2) * 15.0
        if has_badge:
            h += 16.0
        return h

    def _compute_transform(self) -> tuple[float, float, float]:
        if self._doc is None:
            return (1.0, 0.0, 0.0)
        doc = self._doc
        pad = 12.0
        hdr_h = self._header_height()
        avail_w = max(10.0, self.width() - 2 * pad)
        avail_h = max(10.0, self.height() - hdr_h - 24.0)
        body_top_doc = 64.0 if hdr_h > 0.0 else 0.0
        body_h_doc = max(1.0, doc.height - body_top_doc)
        fit_scale = min(avail_w / max(1.0, doc.width),
                        avail_h / body_h_doc)
        scale = fit_scale * self._zoom
        tx = (self.width() - doc.width * scale) * 0.5
        ty = hdr_h + (avail_h - body_h_doc * scale) * 0.5 - body_top_doc * scale
        return (scale, tx, ty)

    def symbol_at_doc_point(self, dx: float, dy: float) -> Symbol | None:
        """Return the editable Symbol whose hit box contains document point (dx, dy)."""
        if self._doc is None:
            return None
        pt = QPointF(dx, dy)
        # Prefer tightest match when tank branches sit close vertically
        best: tuple[float, Symbol] | None = None
        for sym in self._doc.symbols:
            if not sym.editable:
                continue
            r = _symbol_hit_rect(sym)
            if r.contains(pt):
                dist = (dx - sym.x) ** 2 + (dy - sym.y) ** 2
                if best is None or dist < best[0]:
                    best = (dist, sym)
        return best[1] if best is not None else None

    def click_refdes(self, refdes: str) -> bool:
        """Programmatically emit ``symbol_clicked`` for the editable symbol matching ``refdes``."""
        if self._doc is None:
            return False
        for sym in self._doc.symbols:
            if sym.editable and sym.refdes == refdes:
                self.symbol_clicked.emit(sym)
                return True
        return False

    def _widget_to_doc(self, pos: QPointF) -> tuple[float, float]:
        scale, tx, ty = self._compute_transform()
        if scale <= 0.0:
            return (0.0, 0.0)
        return ((pos.x() - tx) / scale, (pos.y() - ty) / scale)

    def mouseMoveEvent(self, event) -> None:
        if self._doc is None:
            return
        dx, dy = self._widget_to_doc(event.position())
        hit = self.symbol_at_doc_point(dx, dy)
        if hit is not self._hovered_symbol:
            self._hovered_symbol = hit
            if hit is not None:
                self.setCursor(Qt.PointingHandCursor)
                lang = get_language()
                hit_ref = (
                    localize_engineering_phrase(hit.refdes, lang)
                    if hit.kind == "opamp_block"
                    else hit.refdes
                )
                parts = [f"{hit_ref}: {hit.value_str}" if hit.value_str else hit_ref]
                bom_match = None
                if self._doc is not None and hit.element_index is not None:
                    for b in self._doc.bom:
                        if b.element_index == hit.element_index and b.sub_part == hit.sub_part:
                            bom_match = b
                            break
                if bom_match is not None:
                    if bom_match.qty > 1:
                        qty_lbl = "Кол-во" if lang == "ru" else "Qty"
                        parts.append(f"{qty_lbl} {bom_match.qty}")
                    if bom_match.ideal_value and bom_match.ideal_value != "—":
                        id_lbl = "Идеал" if lang == "ru" else "Ideal"
                        parts.append(f"{id_lbl} {bom_match.ideal_value}")
                    if bom_match.delta_status and bom_match.delta_status != "Exact":
                        parts.append(localize_bom_field(bom_match.delta_status, lang))
                    if bom_match.loss_q and bom_match.loss_q not in ("—", "Ideal"):
                        parts.append(localize_bom_field(bom_match.loss_q, lang))
                QToolTip.showText(
                    event.globalPosition().toPoint(),
                    " · ".join(parts) + " " + tr("(click to edit)", lang),
                    self,
                )
            else:
                self.setCursor(Qt.ArrowCursor)
                QToolTip.hideText()
            self.update()
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        if self._hovered_symbol is not None:
            self._hovered_symbol = None
            self.setCursor(Qt.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton:
            self._press_pos = event.position()
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and self._press_pos is not None:
            delta = event.position() - self._press_pos
            self._press_pos = None
            if (delta.x() ** 2 + delta.y() ** 2) <= 36.0 and self._doc is not None:
                dx, dy = self._widget_to_doc(event.position())
                hit = self.symbol_at_doc_point(dx, dy)
                if hit is not None:
                    self.symbol_clicked.emit(hit)
                    event.accept()
                    return
        super().mouseReleaseEvent(event)

    def event(self, ev) -> bool:
        if ev.type() == QEvent.NativeGesture:
            if getattr(ev, "gestureType", None) and ev.gestureType() == Qt.ZoomNativeGesture:
                # Gentle macOS trackpad pinch-to-zoom
                scale_delta = max(-0.15, min(0.15, float(ev.value()) * 0.55))
                self.set_zoom(self._target_zoom * (1.0 + scale_delta), animate=False)
                ev.accept()
                return True
        return super().event(ev)

    def wheelEvent(self, event) -> None:
        # Smooth, proportional zoom: prevents macOS trackpads / high-res mice
        # (which emit many tiny deltas) from jumping abruptly.
        px_y = event.pixelDelta().y()
        ang_y = event.angleDelta().y()
        if px_y != 0:
            step = max(-0.08, min(0.08, px_y * 0.0022))
            self.set_zoom(self._target_zoom * math.exp(step), animate=True)
        elif ang_y != 0:
            step = max(-0.10, min(0.10, (ang_y / 120.0) * 0.065))
            self.set_zoom(self._target_zoom * math.exp(step), animate=True)
        event.accept()

    def export_svg(self, path: str | Path, *, dark: bool | None = None) -> Path:
        if self._doc is None:
            raise ValueError("no schematic to export")
        if dark is None:
            dark = bool(self._pal.get("is_dark", self._pal.get("name") == "dark"))
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(to_svg(self._doc, dark=dark, lang=get_language()), encoding="utf-8")
        return p

    def export_png(self, path: str | Path, scale: float = 2.0) -> Path:
        if self._doc is None:
            raise ValueError("no schematic to export")
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        w = max(1, int(round(self._doc.width * scale)))
        h = max(1, int(round(self._doc.height * scale)))
        pix = QPixmap(w, h)
        pix.fill(QColor(self._pal["plot_bg"]))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        painter.scale(scale, scale)
        self._paint_doc(painter, self._doc, show_hover=False)
        painter.end()
        if not pix.save(str(p), "PNG"):
            raise OSError(f"Failed to write PNG image to {p}")
        return p

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setRenderHint(QPainter.TextAntialiasing, True)
        p.fillRect(self.rect(), QColor(self._pal["plot_bg"]))

        if self._doc is None:
            lang = get_language()
            p.setPen(QColor(self._pal["muted"]))
            f = QFont()
            f.setPointSize(11)
            p.setFont(f)
            empty_txt = localize_network_report(tr(self._empty_message, lang), lang)
            p.drawText(self.rect().adjusted(24, 16, -24, -16),
                       Qt.AlignCenter | Qt.TextWordWrap,
                       empty_txt)
            p.end()
            return

        scale, tx, ty = self._compute_transform()
        self._last_transform = (scale, tx, ty)
        hdr_h = self._header_height()
        p.save()
        if hdr_h > 0.0:
            p.setClipRect(QRectF(0.0, hdr_h, float(self.width()), max(0.0, float(self.height()) - hdr_h)))
        p.translate(tx, ty)
        p.scale(scale, scale)
        self._paint_doc(p, self._doc, show_hover=True, draw_header=False)
        p.restore()

        # Paint schematic title, subtitle & verification badge in readable clamped widget space
        if hdr_h > 0.0:
            self._paint_header_overlay(p, self._doc, scale)

        # Subtle interactive edit + zoom hint along bottom-right corner
        if any(s.editable for s in self._doc.symbols):
            p.setPen(QColor(self._pal["muted"]))
            hint_font = QFont("Helvetica", 8)
            p.setFont(hint_font)
            zoom_pct = int(round(self._zoom * 100.0))
            zoom_tag = f" ({zoom_pct}%)" if abs(self._zoom - 1.0) >= 0.01 else ""
            hint_txt = tr("Click any component to edit value / Q · Scroll or +/− to zoom")
            hint_full = f"{hint_txt}{zoom_tag}"
            elided_hint = p.fontMetrics().elidedText(
                hint_full, Qt.ElideRight, max(40, self.width() - 16)
            )
            p.drawText(
                QRectF(8, self.height() - 20, self.width() - 16, 16),
                Qt.AlignRight | Qt.AlignVCenter,
                elided_hint,
            )
        p.end()

    def _paint_header_overlay(self, p: QPainter, doc: SchematicDocument, scale: float) -> None:
        """Render title, subtitle & verify badge on dedicated full-width lines in Fit mode."""
        pal = self._pal
        inst = bool(pal.get("instrument_mode", False))
        lang = get_language()
        w = max(120.0, float(self.width()))
        full_w = max(80.0, w - 24.0)

        title_pt = max(10.5, min(12.5, 12.0 * scale))
        sub_pt = max(8.5, min(9.5, 9.0 * scale))
        badge_pt = max(8.5, min(9.5, 8.8 * scale))

        hdr_fam = "Menlo" if inst else "Helvetica"
        font_title = QFont(hdr_fam)
        font_title.setPointSizeF(title_pt)
        font_title.setWeight(QFont.DemiBold)
        font_sub = QFont(hdr_fam)
        font_sub.setPointSizeF(sub_pt)
        font_badge = QFont("Menlo")
        font_badge.setPointSizeF(badge_pt)
        font_badge.setBold(True)

        y_cur = 6.0
        for a in doc.annotations:
            if a.role == "title":
                t_txt = localize_engineering_phrase(a.text, lang)
                p.setFont(font_title)
                p.setPen(QColor(pal["text"]))
                elided_t = p.fontMetrics().elidedText(t_txt, Qt.ElideRight, int(full_w))
                p.drawText(QRectF(12.0, y_cur, full_w, 20.0), Qt.AlignLeft | Qt.AlignVCenter, elided_t)
                y_cur += 20.0
            elif a.role == "subtitle":
                s_txt = localize_engineering_phrase(a.text, lang)
                p.setFont(font_sub)
                p.setPen(QColor(pal["muted"]))
                elided_s = p.fontMetrics().elidedText(s_txt, Qt.ElideRight, int(full_w))
                p.drawText(QRectF(12.0, y_cur, full_w, 15.0), Qt.AlignLeft | Qt.AlignVCenter, elided_s)
                y_cur += 15.0

        if doc.badge:
            badge_txt = localize_engineering_phrase(doc.badge, lang)
            p.setFont(font_badge)
            p.setPen(QColor(pal["q_color"]))
            elided_b = p.fontMetrics().elidedText(badge_txt, Qt.ElideRight, int(full_w))
            p.drawText(QRectF(12.0, y_cur, full_w, 16.0), Qt.AlignLeft | Qt.AlignVCenter, elided_b)

    def _paint_doc(
        self,
        p: QPainter,
        doc: SchematicDocument,
        *,
        show_hover: bool = False,
        draw_header: bool = True,
    ) -> None:
        pal = self._pal
        inst = bool(pal.get("instrument_mode", False))
        wire_pen = QPen(QColor(pal["wire_color"]), 1.7, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        sym_pen = QPen(QColor(pal["sym_color"]), 2.0, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        text_col = QColor(pal["text"])
        muted_col = QColor(pal["muted"])
        q_col = QColor(pal["q_color"])
        freq_col = QColor(pal["freq_color"])
        box_bg = QColor(pal["card_bg"])

        hdr_fam = "Menlo" if inst else "Helvetica"
        font_title = QFont(hdr_fam, 12, QFont.DemiBold)
        font_sub = QFont(hdr_fam, 9)
        font_ref = QFont("Menlo", 8, QFont.Bold)
        font_val = QFont("Menlo", 9, QFont.Medium)
        font_q = QFont("Menlo", 8)
        font_freq = QFont("Menlo", 9, QFont.Bold)

        # Hover highlight halo behind hovered editable component
        if show_hover and self._hovered_symbol is not None:
            hr = _symbol_hit_rect(self._hovered_symbol)
            acc = QColor(pal["accent"])
            fill = QColor(acc)
            fill.setAlpha(42 if inst else 34)
            p.setBrush(QBrush(fill))
            p.setPen(QPen(acc, 1.4, Qt.SolidLine if inst else Qt.DashLine))
            if inst:
                p.drawRect(hr)
            else:
                p.drawRoundedRect(hr, 6.0, 6.0)

        # Wires (with subtle 589 nm sodium phosphor glow in instrument mode)
        if inst:
            glow_col = QColor(pal["wire_color"])
            glow_col.setAlpha(42)
            p.setPen(QPen(glow_col, 4.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            for w in doc.wires:
                p.drawLine(QPointF(w.x1, w.y1), QPointF(w.x2, w.y2))
        p.setPen(wire_pen)
        for w in doc.wires:
            p.drawLine(QPointF(w.x1, w.y1), QPointF(w.x2, w.y2))

        # Junction dots
        p.setBrush(QBrush(QColor(pal["wire_color"])))
        p.setPen(Qt.NoPen)
        for j in doc.junctions:
            p.drawEllipse(QPointF(j.x, j.y), 2.8, 2.8)

        # Symbols
        lang = get_language()
        for s in doc.symbols:
            x, y, sp = s.x, s.y, s.span
            h = sp * 0.5
            p.setBrush(Qt.NoBrush)

            if s.kind == "inductor":
                p.setPen(sym_pen)
                n_loops = 4
                step = sp / n_loops
                if s.orientation == "H":
                    for k in range(n_loops):
                        rx = x - h + k * step
                        p.drawArc(QRectF(rx, y - step * 0.55, step, step * 1.1), 0, 180 * 16)
                    q_lines = split_q_lines(s.q_str)
                    q_lh = 11.5
                    if q_lines:
                        p.setPen(q_col); p.setFont(font_q)
                        for qi, ql_txt in enumerate(q_lines):
                            qy = (y - 22.0) - (len(q_lines) - 1 - qi) * q_lh
                            p.drawText(QRectF(x - 78, qy, 156, 13), Qt.AlignCenter, ql_txt)
                        val_y = (y - 22.0) - (len(q_lines) - 1) * q_lh - 16.0
                    else:
                        val_y = y - 30.0
                    if s.value_str:
                        p.setPen(text_col); p.setFont(font_val)
                        p.drawText(QRectF(x - 78, val_y, 156, 15), Qt.AlignCenter, s.value_str)
                    p.setPen(muted_col); p.setFont(font_ref)
                    p.drawText(QRectF(x - 36, y + 3, 72, 14), Qt.AlignCenter, s.refdes)
                else:
                    for k in range(n_loops):
                        ry = y - h + k * step
                        p.drawArc(QRectF(x - step * 0.55, ry, step * 1.1, step), -90 * 16, 180 * 16)
                    p.setPen(muted_col); p.setFont(font_ref)
                    p.drawText(QRectF(x + 11, y - 20, 108, 13), Qt.AlignLeft | Qt.AlignVCenter, s.refdes)
                    if s.value_str:
                        p.setPen(text_col); p.setFont(font_val)
                        p.drawText(QRectF(x + 11, y - 7, 108, 14), Qt.AlignLeft | Qt.AlignVCenter, s.value_str)
                    q_lines = split_q_lines(s.q_str)
                    if q_lines:
                        p.setPen(q_col); p.setFont(font_q)
                        for qi, ql_txt in enumerate(q_lines):
                            p.drawText(QRectF(x + 11, y + 7 + qi * 11.5, 108, 13), Qt.AlignLeft | Qt.AlignVCenter, ql_txt)

            elif s.kind == "capacitor":
                if s.orientation == "H":
                    gap = 4.0
                    p.setPen(wire_pen)
                    p.drawLine(QPointF(x - h, y), QPointF(x - gap, y))
                    p.drawLine(QPointF(x + gap, y), QPointF(x + h, y))
                    p.setPen(QPen(QColor(pal["sym_color"]), 2.4, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(x - gap, y - 11), QPointF(x - gap, y + 11))
                    p.drawLine(QPointF(x + gap, y - 11), QPointF(x + gap, y + 11))
                    q_lines = split_q_lines(s.q_str)
                    q_lh = 11.5
                    if q_lines:
                        p.setPen(q_col); p.setFont(font_q)
                        for qi, ql_txt in enumerate(q_lines):
                            qy = (y - 23.0) - (len(q_lines) - 1 - qi) * q_lh
                            p.drawText(QRectF(x - 78, qy, 156, 13), Qt.AlignCenter, ql_txt)
                        val_y = (y - 23.0) - (len(q_lines) - 1) * q_lh - 16.0
                    else:
                        val_y = y - 31.0
                    if s.value_str:
                        p.setPen(text_col); p.setFont(font_val)
                        p.drawText(QRectF(x - 78, val_y, 156, 15), Qt.AlignCenter, s.value_str)
                    p.setPen(muted_col); p.setFont(font_ref)
                    p.drawText(QRectF(x - 36, y + 12, 72, 14), Qt.AlignCenter, s.refdes)
                else:
                    gap = 3.5
                    p.setPen(wire_pen)
                    p.drawLine(QPointF(x, y - h), QPointF(x, y - gap))
                    p.drawLine(QPointF(x, y + gap), QPointF(x, y + h))
                    p.setPen(QPen(QColor(pal["sym_color"]), 2.4, Qt.SolidLine, Qt.RoundCap))
                    p.drawLine(QPointF(x - 11, y - gap), QPointF(x + 11, y - gap))
                    p.drawLine(QPointF(x - 11, y + gap), QPointF(x + 11, y + gap))
                    p.setPen(muted_col); p.setFont(font_ref)
                    p.drawText(QRectF(x + 14, y - 20, 108, 13), Qt.AlignLeft | Qt.AlignVCenter, s.refdes)
                    if s.value_str:
                        p.setPen(text_col); p.setFont(font_val)
                        p.drawText(QRectF(x + 14, y - 7, 108, 14), Qt.AlignLeft | Qt.AlignVCenter, s.value_str)
                    q_lines = split_q_lines(s.q_str)
                    if q_lines:
                        p.setPen(q_col); p.setFont(font_q)
                        for qi, ql_txt in enumerate(q_lines):
                            p.drawText(QRectF(x + 14, y + 7 + qi * 11.5, 108, 13), Qt.AlignLeft | Qt.AlignVCenter, ql_txt)

            elif s.kind == "resistor":
                p.setPen(wire_pen)
                path = QPainterPath()
                n_zig = 6
                if s.orientation == "H":
                    path.moveTo(x - h, y)
                    dx = sp / (n_zig + 1)
                    for k in range(1, n_zig + 1):
                        path.lineTo(x - h + k * dx, y + (-6.0 if k % 2 else 6.0))
                    path.lineTo(x + h, y)
                    p.drawPath(path)
                    if s.value_str:
                        p.setPen(text_col); p.setFont(font_val)
                        p.drawText(QRectF(x - 52, y - 24, 104, 14), Qt.AlignCenter, s.value_str)
                    p.setPen(muted_col); p.setFont(font_ref)
                    p.drawText(QRectF(x - 30, y + 8, 60, 14), Qt.AlignCenter, s.refdes)
                else:
                    path.moveTo(x, y - h)
                    dy = sp / (n_zig + 1)
                    for k in range(1, n_zig + 1):
                        path.lineTo(x + (-6.0 if k % 2 else 6.0), y - h + k * dy)
                    path.lineTo(x, y + h)
                    p.drawPath(path)
                    p.setPen(muted_col); p.setFont(font_ref)
                    p.drawText(QRectF(x + 11, y - 14, 78, 14), Qt.AlignLeft | Qt.AlignVCenter, s.refdes)
                    if s.value_str:
                        p.setPen(text_col); p.setFont(font_val)
                        p.drawText(QRectF(x + 11, y, 78, 14), Qt.AlignLeft | Qt.AlignVCenter, s.value_str)

            elif s.kind in ("ac_source", "i_source"):
                p.setBrush(QBrush(box_bg))
                p.setPen(wire_pen)
                p.drawEllipse(QPointF(x, y), h, h)
                p.setBrush(Qt.NoBrush)
                p.setPen(sym_pen)
                if s.kind == "ac_source":
                    path = QPainterPath()
                    path.moveTo(x - 9, y)
                    path.quadTo(x - 4.5, y - 9, x, y)
                    path.quadTo(x + 4.5, y + 9, x + 9, y)
                    p.drawPath(path)
                else:
                    p.drawLine(QPointF(x, y + 9), QPointF(x, y - 9))
                    p.drawLine(QPointF(x - 5, y - 3), QPointF(x, y - 9))
                    p.drawLine(QPointF(x + 5, y - 3), QPointF(x, y - 9))

            elif s.kind == "ground":
                p.setPen(wire_pen)
                p.drawLine(QPointF(x - 12, y), QPointF(x + 12, y))
                p.drawLine(QPointF(x - 8, y + 4), QPointF(x + 8, y + 4))
                p.drawLine(QPointF(x - 4, y + 8), QPointF(x + 4, y + 8))

            elif s.kind == "port":
                p.setBrush(QBrush(QColor(pal["plot_bg"])))
                p.setPen(sym_pen)
                p.drawEllipse(QPointF(x, y), 4.0, 4.0)
                p.setPen(text_col); p.setFont(font_ref)
                p.drawText(QRectF(x - 24, y - 22, 48, 14), Qt.AlignCenter, s.refdes)

            elif s.kind == "opamp_block":
                bw, bh = sp, 88.0
                rect = QRectF(x - bw * 0.5, y - bh * 0.5, bw, bh)
                p.setBrush(QBrush(box_bg))
                p.setPen(QPen(QColor(pal["sym_color"]), 1.6))
                p.drawRoundedRect(rect, 8.0, 8.0)
                p.setPen(text_col); p.setFont(font_ref)
                op_ref = localize_engineering_phrase(s.refdes, lang)
                p.drawText(QRectF(x - bw * 0.48, y - 34, bw * 0.96, 18), Qt.AlignCenter, op_ref)
                if s.value_str:
                    p.setPen(text_col); p.setFont(font_val)
                    p.drawText(QRectF(x - bw * 0.48, y - 10, bw * 0.96, 18), Qt.AlignCenter, s.value_str)
                if s.extra_str:
                    p.setPen(q_col); p.setFont(font_q)
                    p.drawText(QRectF(x - bw * 0.48, y + 12, bw * 0.96, 20), Qt.AlignCenter, s.extra_str)

        # Annotations
        for a in doc.annotations:
            if not draw_header and a.role in ("title", "subtitle"):
                continue
            ann_txt = localize_engineering_phrase(a.text, lang) if a.role != "freq" else a.text
            if a.role == "title":
                p.setPen(text_col); p.setFont(font_title)
                p.drawText(QRectF(a.x, a.y - 16, doc.width - 40, 22),
                           Qt.AlignLeft | Qt.AlignVCenter, ann_txt)
            elif a.role == "freq":
                p.setPen(freq_col); p.setFont(font_freq)
                p.drawText(QRectF(a.x - 58, a.y - 11, 116, 18), Qt.AlignCenter, ann_txt)
            else:
                p.setPen(muted_col); p.setFont(font_sub)
                p.drawText(QRectF(a.x, a.y - 12, doc.width - 40, 18),
                           Qt.AlignLeft | Qt.AlignVCenter, ann_txt)

        if draw_header and doc.badge:
            hdr_ys = [a.y for a in doc.annotations if a.role in ("title", "subtitle")]
            by = (max(hdr_ys) + 4.0) if hdr_ys else 42.0
            p.setPen(q_col); p.setFont(font_ref)
            p.drawText(QRectF(20.0, by, doc.width - 40.0, 18),
                       Qt.AlignLeft | Qt.AlignVCenter, localize_engineering_phrase(doc.badge, lang))
