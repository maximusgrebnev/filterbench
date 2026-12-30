"""Antigravity-inspired internal AI Copilot panel for FilterBench.

Features:
- Seamless Light/Dark chat feed with right-aligned user pills & rich Markdown replies
- Cascading Model + Thinking Effort double popover (empty-by-default model registry)
- Adaptive compact composer bar (<360px / >=360px / >=440px with binary context ring)
- Conversation switcher with 3-dot (⋮) cascading menu (Pin, Rename, Folder, Delete)
- File/folder/Touchstone `.s2p`/`.fbench.json`/`.ftr` attachment chips
- Collapsible ``Worked for Xs · N steps`` work traces, inline ``fb_ask_user``
  clickable selection cards, and inline permission approval cards
"""

from __future__ import annotations

import contextlib
import html
import json
import math
import re
import shutil
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPoint, QRect, QSize, Qt, QThread, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QFontMetrics,
    QIcon,
    QPainter,
    QTextDocument,
)
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLayout,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..ai.client import (
    CopilotTurnResult,
    build_system_prompt,
    chat_completion_request,
    run_copilot_turn,
)
from ..ai.commands import (
    SlashCommandSpec,
    expand_workflow_command,
    filter_slash_commands,
    parse_slash_command,
)
from ..ai.config import (
    ChatThread,
    ParsedOpenCodeConfig,
    ThreadStore,
    format_thread_markdown,
    normalize_ai_effort,
    parse_opencode_config,
    resolve_ai_workspace_root,
    sanitize_english_folder_segment,
    thread_artifacts_dir,
)
from ..ai.context import (
    AUTO_COMPACT_THRESHOLD,
    CompactionResult,
    ContextUsage,
    compact_thread_messages,
    compute_context_usage,
    format_token_count,
)
from ..ai.permissions import (
    classify_endpoint_scope,
    default_ai_permissions,
    normalize_ai_permissions,
)
from ..ai.tools import MUTATING_TOOL_NAMES, OPENAI_TOOL_SCHEMAS, dispatch_tool
from .controls import clear_widget_hover, disable_wheel_scroll, make_disclosure_pixmap
from .copilot_popovers import (
    AddContextPopup,
    ModelPickerPopup,
    SlashCommandPalette,
    ThreadPickerPopup,
    format_effort_label,
    make_chevron_pixmap,
    make_context_ring_icon,
    make_copy_icon,
    make_download_icon,
    make_model_pixmap,
    make_pin_icon,
    make_send_arrow_icon,
    make_shield_icon,
    make_stop_icon,
)
from .theme import DARK_PALETTE, MONO_FONT_FAMILY

_QUICK_EN = [
    "Design 58 MHz Elliptic N=7 LPF (Q_L=130)",
    "Discrete Fit (E12/E24) for active filter",
    "50 Ω → 200 Ω Pi-match at 100 MHz",
    "Monte Carlo ±5% & ringing audit",
]
_QUICK_RU = [
    "ФНЧ Эллиптич. 58 MHz N=7 (Q_L=130)",
    "Подбор E12/E24 (Discrete Fit) для фильтра",
    "П-согласование 50 → 200 Ом на 100 MHz",
    "Аудит Монте-Карло ±5% и звона фильтра",
]
_PATH_KEYS = (
    "out_path",
    "project_path",
    "path",
    "output_path",
    "dest_path",
    "target_path",
    "saved_path",
    "applied_path",
)
_TEXT_EXTS = {
    ".txt", ".md", ".csv", ".json", ".s1p", ".s2p", ".cir", ".sp", ".net",
    ".ftr", ".tfr", ".py", ".yaml", ".yml", ".toml", ".ini",
}


def _extract_path(result: Any, fallback: str = "") -> str:
    if isinstance(result, dict):
        for k in _PATH_KEYS:
            v = result.get(k)
            if isinstance(v, str) and v:
                return v
    return fallback


def _fmt_freq_hz(val: float) -> str:
    av = abs(val)
    if av >= 1e9:
        return f"{val / 1e9:.3g} GHz"
    if av >= 1e6:
        return f"{val / 1e6:.3g} MHz"
    if av >= 1e3:
        return f"{val / 1e3:.3g} kHz"
    return f"{val:.3g} Hz"


def _fmt_duration(sec: float | None, *, ru: bool) -> str:
    if sec is None or sec <= 0:
        return ""
    if sec < 60.0:
        return f"{sec:.1f} с" if ru else f"{sec:.1f}s"
    mins = int(sec // 60)
    rem = int(sec % 60)
    if ru:
        return f"{mins}м {rem}с" if rem else f"{mins}м"
    return f"{mins}m {rem}s" if rem else f"{mins}m"


def _fmt_relative_ts(iso_ts: str | None, *, ru: bool) -> str:
    if not iso_ts:
        return ""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        delta = max(0.0, (datetime.now(UTC) - dt).total_seconds())
    except Exception:
        return ""
    if delta < 45:
        return "только что" if ru else "just now"
    if delta < 3600:
        m = int(delta // 60)
        return f"{m} мин назад" if ru else f"{m}m ago"
    if delta < 86400:
        h = int(delta // 3600)
        return f"{h} ч назад" if ru else f"{h}h ago"
    d = int(delta // 86400)
    return f"{d} д назад" if ru else f"{d}d ago"


def _truncate_summary(text: str, limit: int = 120) -> str:
    s = " ".join(str(text or "").split())
    if len(s) <= limit:
        return s
    cut = s[: max(1, limit - 1)]
    sp = cut.rfind(" ")
    if sp >= limit // 2:
        cut = cut[:sp]
    return cut.rstrip(" ,;:-(") + "…"


def _trace_summary(result: Any) -> str:
    if not isinstance(result, dict):
        return ""
    if result.get("ok") is False:
        err = str(result.get("error") or result.get("error_type") or "failed")
        return _truncate_summary(err.splitlines()[0], 120)
    if result.get("downloadable") and result.get("filename"):
        sz = result.get("size_bytes")
        sz_s = (
            f"{int(sz) / 1024.0:.1f} KB" if isinstance(sz, (int, float)) and sz >= 1024
            else (f"{int(sz)} B" if isinstance(sz, (int, float)) else "")
        )
        return f"{result['filename']} · {sz_s}" if sz_s else str(result["filename"])
    parts: list[str] = []
    if result.get("approx") and result.get("ftype"):
        ord_s = f" N={result['order']}" if result.get("order") is not None else ""
        fc_s = f" {_fmt_freq_hz(float(result['cutoff_hz']))}" if result.get("cutoff_hz") else ""
        parts.append(f"{result['approx']} {result['ftype']}{ord_s}{fc_s}")
    elif isinstance(result.get("params"), dict) and result["params"].get("approx"):
        p = result["params"]
        ord_s = f" N={p['order']}" if p.get("order") is not None else ""
        fc_s = f" {_fmt_freq_hz(float(p['cutoff_hz']))}" if p.get("cutoff_hz") else ""
        parts.append(f"{p['approx']} {p.get('ftype', '')}{ord_s}{fc_s}".strip())
        if result.get("n_elements") is not None:
            parts.append(f"{result['n_elements']} elems")
        if result.get("r_source_ohm") is not None:
            parts.append(f"R0={float(result['r_source_ohm']):g} Ω")
    m = result.get("metrics") if isinstance(result.get("metrics"), dict) else result
    if m.get("edge_loss_db") is not None:
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"IL {float(m['edge_loss_db']):.2f} dB")
    if m.get("worst_pb_s11_db") is not None:
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"S11 {float(m['worst_pb_s11_db']):.1f} dB")
    if m.get("stopband_min_attenuation_db") is not None:
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"SB ≥{float(m['stopband_min_attenuation_db']):.1f} dB")
    if result.get("step_overshoot_pct") is not None:
        with contextlib.suppress(TypeError, ValueError):
            parts.append(f"OS {float(result['step_overshoot_pct']):.1f}%")
    if result.get("ringing_severity"):
        parts.append(f"ringing {result['ringing_severity']}")
    if result.get("after_pb_delta_db") is not None:
        with contextlib.suppress(TypeError, ValueError):
            parts.append(
                f"ΔPB {float(result.get('before_pb_delta_db', 0)):.3f}→{float(result['after_pb_delta_db']):.3f} dB"
            )
    if result.get("yield_pct") is not None:
        parts.append(f"yield {result['yield_pct']}%")
    elif result.get("n_samples") is not None and result.get("tol_pct") is not None:
        parts.append(f"{result['n_samples']} trials ±{result['tol_pct']}%")
    if result.get("rms_pct") is not None:
        parts.append(f"GD RMS {result['rms_pct']}%")
    if result.get("verified_s11_db") is not None:
        parts.append(f"S11 {result['verified_s11_db']} dB")
    if result.get("best_zero_order") is not None:
        parts.append(f"best seq {tuple(result['best_zero_order'])}")
    if result.get("kind") and result.get("out_path"):
        parts.append(f"{result['kind']} -> {Path(str(result['out_path'])).name}")
    if isinstance(result.get("presets"), list):
        parts.append(f"{len(result['presets'])} presets")
    if isinstance(result.get("results"), list) and result.get("source"):
        parts.append(f"{len(result['results'])} results ({result['source']})")
    elif isinstance(result.get("entries"), list):
        parts.append(f"{len(result['entries'])} entries")
    if parts:
        return _truncate_summary(" · ".join(parts), 150)
    try:
        return _truncate_summary(json.dumps(result, ensure_ascii=False, default=str), 120)
    except Exception:
        return ""


def _inline_md(text: str, pal: dict[str, Any]) -> str:
    is_dark = bool(pal.get("is_dark", True))
    code_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F1F3F7"
    code_fg = pal.get("text", "#ECEEF2")
    escaped = html.escape(text)
    code_slots: list[str] = []

    def _stash_code(m: re.Match[str]) -> str:
        idx = len(code_slots)
        code_slots.append(
            f"<code style=\"background:{code_bg};color:{code_fg};"
            f"font-family: {MONO_FONT_FAMILY};"
            f'font-size:10.5px;padding:1px 4px;">{m.group(1)}</code>'
        )
        return f"\x00CODE{idx}\x00"

    escaped = re.sub(r"`([^`]+)`", _stash_code, escaped)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<i>\1</i>", escaped)
    for idx, snippet in enumerate(code_slots):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", snippet)
    return escaped


def _is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = [c.strip() for c in s.strip("|").split("|")]
    return bool(cells) and all(bool(re.fullmatch(r":?-{2,}:?", c)) for c in cells)


def _split_table_row(line: str) -> list[str]:
    return [c.strip() for c in line.strip().strip("|").split("|")]


def _markdown_to_html(md_text: str, pal: dict[str, Any]) -> str:
    is_dark = bool(pal.get("is_dark", True))
    fg = pal.get("text", "#ECEEF2")
    muted = pal.get("muted", "#8E929E")
    border = pal.get("border", "#30333F") if is_dark else "#DFE3EC"
    hdr_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F4F6FA"
    code_blk_bg = pal.get("card_bg", "#1C1E24") if is_dark else "#F7F8FB"

    lines = md_text.replace("\r\n", "\n").split("\n")
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()
        if not stripped:
            i += 1
            continue

        if stripped.startswith("```"):
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            if i < n:
                i += 1
            body = html.escape("\n".join(code_lines))
            out.append(
                f'<pre style="background:{code_blk_bg};color:{fg};'
                f"border:1px solid {border};padding:7px 9px;margin:5px 0;"
                f"font-family: {MONO_FONT_FAMILY};"
                f'font-size:10.5px;white-space:pre-wrap;">{body}</pre>'
            )
            continue

        if "|" in stripped and i + 1 < n and _is_table_sep(lines[i + 1]):
            headers = _split_table_row(line)
            i += 2
            rows: list[list[str]] = []
            while i < n and "|" in lines[i].strip() and lines[i].strip():
                rows.append(_split_table_row(lines[i]))
                i += 1
            tbl = [
                f'<table cellspacing="0" cellpadding="3" width="100%" '
                f'style="border-collapse:collapse;margin:6px 0;font-size:10.5px;'
                f'border:1px solid {border};">'
            ]
            tbl.append(f'<tr style="background:{hdr_bg};">')
            for h in headers:
                tbl.append(
                    f'<th align="left" style="color:{fg};font-weight:600;'
                    f'border-bottom:1px solid {border};border-right:1px solid {border};'
                    f'padding:3px 5px;">{_inline_md(h, pal)}</th>'
                )
            tbl.append("</tr>")
            for r in rows:
                tbl.append("<tr>")
                for col_idx in range(len(headers)):
                    cell = r[col_idx] if col_idx < len(r) else ""
                    tbl.append(
                        f'<td style="color:{fg};border-bottom:1px solid {border};'
                        f'border-right:1px solid {border};padding:3px 5px;">'
                        f"{_inline_md(cell, pal)}</td>"
                    )
                tbl.append("</tr>")
            tbl.append("</table>")
            out.append("".join(tbl))
            continue

        hm = re.match(r"^(#{1,4})\s+(.+)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            sz = {1: "14px", 2: "13px", 3: "12.5px", 4: "12px"}[lvl]
            out.append(
                f'<div style="color:{fg};font-size:{sz};font-weight:700;'
                f'margin:7px 0 3px 0;">{_inline_md(hm.group(2), pal)}</div>'
            )
            i += 1
            continue

        if re.fullmatch(r"[-*_]{3,}", stripped):
            out.append(f'<hr style="border:none;border-top:1px solid {border};margin:6px 0;"/>')
            i += 1
            continue

        if re.match(r"^[-*•]\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^\s*[-*•]\s+", lines[i]):
                item_txt = re.sub(r"^\s*[-*•]\s+", "", lines[i]).strip()
                items.append(f'<li style="margin:2.5px 0;">{_inline_md(item_txt, pal)}</li>')
                i += 1
            out.append(
                f'<ul style="margin:3px 0 5px 0;padding-left:16px;color:{fg};">'
                + "".join(items)
                + "</ul>"
            )
            continue

        if re.match(r"^\d+[.)]\s+", stripped):
            items = []
            while i < n and re.match(r"^\s*\d+[.)]\s+", lines[i]):
                item_txt = re.sub(r"^\s*\d+[.)]\s+", "", lines[i]).strip()
                items.append(f'<li style="margin:2.5px 0;">{_inline_md(item_txt, pal)}</li>')
                i += 1
            out.append(
                f'<ol style="margin:3px 0 5px 0;padding-left:18px;color:{fg};">'
                + "".join(items)
                + "</ol>"
            )
            continue

        if stripped.startswith(">"):
            q_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                q_lines.append(lines[i].strip().lstrip(">").strip())
                i += 1
            out.append(
                f'<div style="border-left:2px solid {border};padding-left:8px;'
                f'margin:4px 0;color:{muted};">'
                + "<br/>".join(_inline_md(q, pal) for q in q_lines)
                + "</div>"
            )
            continue

        para: list[str] = []
        while i < n:
            cur = lines[i].strip()
            if (
                not cur
                or cur.startswith("```")
                or cur.startswith("#")
                or cur.startswith(">")
                or re.match(r"^[-*•]\s+", cur)
                or re.match(r"^\d+[.)]\s+", cur)
                or ("|" in cur and i + 1 < n and _is_table_sep(lines[i + 1]))
            ):
                break
            para.append(_inline_md(cur, pal))
            i += 1
        if para:
            out.append(
                f'<p style="margin:2px 0 5px 0;color:{fg};">' + "<br/>".join(para) + "</p>"
            )

    return f'<div style="color:{fg};font-size:12.5px;line-height:1.48;">' + "".join(out) + "</div>"


def _format_attachments_for_prompt(attachments: list[dict[str, str]]) -> str:
    if not attachments:
        return ""
    blocks: list[str] = []
    for att in attachments:
        kind = att.get("kind", "file")
        raw_path = att.get("path", "")
        p = Path(raw_path)
        if kind == "folder" and p.is_dir():
            entries = sorted(c.name for c in p.iterdir())[:30]
            blocks.append(f"[Attached folder: {raw_path}]\nEntries: {', '.join(entries)}")
        elif p.is_file():
            entry = f"[Attached file: {raw_path}]"
            if p.suffix.lower() in _TEXT_EXTS and p.stat().st_size <= 24_000:
                with contextlib.suppress(OSError, UnicodeDecodeError):
                    snippet = p.read_text(encoding="utf-8", errors="replace")[:3500]
                    entry += f"\n```\n{snippet}\n```"
            blocks.append(entry)
        elif raw_path:
            blocks.append(f"[Attached context: {raw_path}]")
    return "\n\n".join(blocks)


class _AutoTextBrowser(QTextBrowser):
    def __init__(self, html_content: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setOpenExternalLinks(True)
        self.setReadOnly(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setMinimumWidth(0)
        self.document().setDocumentMargin(1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setStyleSheet("QTextBrowser { background: transparent; border: none; padding: 0px; }")
        self.setHtml(html_content)
        self._sync_height()

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(0, max(22, self.height()))

    def _sync_height(self) -> None:
        w = max(self.viewport().width(), self.width(), 220)
        doc: QTextDocument = self.document()
        doc.setTextWidth(float(w))
        extra_sb = 14 if doc.idealWidth() > float(w) + 2.0 else 0
        h = int(math.ceil(doc.size().height())) + 8 + extra_sb
        if h != self.height():
            self.setFixedHeight(max(22, h))

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_height()


class _ModelPickerButton(QPushButton):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__("", parent)
        self.setFlat(True)
        self.setFixedHeight(26)
        self.setMinimumWidth(56)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)

        self._full_name = ""
        self._effort_text = ""
        self._max_avail_w = 1000

        lay = QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 6, 0)
        lay.setSpacing(5)

        self._ic_lbl = QLabel(self)
        self._ic_lbl.setFixedSize(15, 15)
        self._ic_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ic_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._ic_lbl.setStyleSheet("background: transparent; border: none;")
        self._ic_lbl.setVisible(False)
        lay.addWidget(self._ic_lbl, 0)

        self._name_lbl = QLabel("", self)
        self._name_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._name_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        lay.addWidget(self._name_lbl, 0)

        self._eff_lbl = QLabel("", self)
        self._eff_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._eff_lbl.setVisible(False)
        lay.addWidget(self._eff_lbl, 0)

        self._chev_lbl = QLabel(self)
        self._chev_lbl.setFixedSize(16, 16)
        self._chev_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chev_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._chev_lbl.setStyleSheet("background: transparent; border: none;")
        self._chev_lbl.setPixmap(make_chevron_pixmap("down", "#8E929E", size=16))
        lay.addWidget(self._chev_lbl, 0)

    def apply_palette(self, pal: dict[str, Any]) -> None:
        fg = str(pal.get("text", "#ECEEF2"))
        muted = str(pal.get("muted", "#8E929E"))
        pill_bg = str(pal.get("pill_bg", "#23252E"))
        self.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {fg}; border: none; "
            "border-radius: 8px; padding: 0px; } "
            f"QPushButton:hover {{ background: {pill_bg}; }}"
        )
        self._name_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {fg}; "
            "font-size: 12px; font-weight: 500;"
        )
        self._eff_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {muted}; "
            "font-size: 11.5px; font-weight: 400;"
        )
        self._chev_lbl.setPixmap(make_chevron_pixmap("down", muted, size=16))

    def set_max_available_width(self, max_w: int) -> None:
        clamped = max(56, int(max_w))
        self._max_avail_w = clamped
        self.setMaximumWidth(clamped)
        self.sync_elide()

    def set_model_display(
        self, name: str, *, effort_label: str = "", pixmap=None
    ) -> None:
        self._full_name = str(name or "").strip()
        self._effort_text = str(effort_label or "").strip()
        if pixmap is not None and not pixmap.isNull():
            self._ic_lbl.setPixmap(pixmap)
            self._ic_lbl.setVisible(True)
        else:
            self._ic_lbl.clear()
            self._ic_lbl.setVisible(False)
        self.sync_elide()

    def _natural_width(self) -> int:
        pad = 16
        icon_w = 20 if not self._ic_lbl.isHidden() else 0
        chev_w = 19
        name_w = self._name_lbl.fontMetrics().horizontalAdvance(self._full_name) + 2
        eff_w = (
            self._eff_lbl.fontMetrics().horizontalAdvance(self._effort_text) + 7
            if self._effort_text
            else 0
        )
        return max(56, pad + icon_w + name_w + eff_w + chev_w)

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(min(self._natural_width(), self._max_avail_w), 26)

    def sync_elide(self) -> None:
        budget = max(56, self._max_avail_w)
        avail = max(40, budget - 14)
        icon_w = 20 if not self._ic_lbl.isHidden() else 0
        chev_w = 19
        show_eff = bool(self._effort_text) and avail >= 112
        eff_w = 0
        if show_eff:
            eff_w = self._eff_lbl.fontMetrics().horizontalAdvance(self._effort_text) + 7
            if avail - icon_w - chev_w - eff_w < 46:
                show_eff = False
                eff_w = 0
        self._eff_lbl.setText(self._effort_text if show_eff else "")
        self._eff_lbl.setVisible(show_eff)

        name_avail = max(36, avail - icon_w - chev_w - eff_w)
        elided = self._name_lbl.fontMetrics().elidedText(
            self._full_name, Qt.TextElideMode.ElideRight, name_avail
        )
        self._name_lbl.setText(elided)
        self.updateGeometry()

    def text(self) -> str:  # noqa: N802
        if self._effort_text:
            return f"{self._full_name}  {self._effort_text}  ▾"
        return f"{self._full_name}  ▾" if self._full_name else ""

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self.sync_elide()


class _DropdownPillButton(QPushButton):
    def __init__(
        self,
        *,
        chevron_size: int = 16,
        icon_size: int = 13,
        font_size: str = "12px",
        font_weight: str = "600",
        pad_h: int = 9,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__("", parent)
        self._full_text = ""
        self._chevron_size = int(chevron_size)
        self._icon_size = int(icon_size)
        self._font_size = font_size
        self._font_weight = font_weight
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(pad_h, 0, max(6, pad_h - 1), 0)
        lay.setSpacing(6)

        self._ic_lbl = QLabel(self)
        self._ic_lbl.setFixedSize(icon_size, icon_size)
        self._ic_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._ic_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._ic_lbl.setStyleSheet("background: transparent; border: none;")
        self._ic_lbl.setVisible(False)
        lay.addWidget(self._ic_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self._text_lbl = QLabel("", self)
        self._text_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._text_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self._text_lbl.setStyleSheet(
            f"background: transparent; border: none; font-size: {font_size}; "
            f"font-weight: {font_weight};"
        )
        lay.addWidget(self._text_lbl, 1, Qt.AlignmentFlag.AlignVCenter)

        self._chev_lbl = QLabel(self)
        self._chev_lbl.setFixedSize(chevron_size, chevron_size)
        self._chev_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chev_lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._chev_lbl.setStyleSheet("background: transparent; border: none;")
        self._chev_lbl.setPixmap(make_chevron_pixmap("down", "#8E929E", size=chevron_size))
        lay.addWidget(self._chev_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

    def apply_text_palette(self, text_color: str, chevron_color: str) -> None:
        self._text_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {text_color}; "
            f"font-size: {self._font_size}; font-weight: {self._font_weight};"
        )
        self._chev_lbl.setPixmap(
            make_chevron_pixmap("down", chevron_color, size=self._chevron_size)
        )

    def setText(self, text: str) -> None:  # noqa: N802
        self._full_text = str(text or "").rstrip(" ▾").strip()
        self._sync_elide()

    def text(self) -> str:  # noqa: N802
        return self._full_text

    def setIcon(self, icon: QIcon) -> None:  # noqa: N802
        if icon is None or icon.isNull():
            self._ic_lbl.clear()
            self._ic_lbl.setVisible(False)
        else:
            self._ic_lbl.setPixmap(icon.pixmap(QSize(self._icon_size, self._icon_size)))
            self._ic_lbl.setVisible(True)
        self._sync_elide()

    def _sync_elide(self) -> None:
        icon_w = (self._icon_size + 6) if not self._ic_lbl.isHidden() else 0
        avail = max(48, self.width() - 22 - icon_w - self._chevron_size)
        elided = self._text_lbl.fontMetrics().elidedText(
            self._full_text, Qt.TextElideMode.ElideRight, avail
        )
        self._text_lbl.setText(elided if self.width() > 60 else self._full_text)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_elide()


class _ClickableHeader(QFrame):
    clicked = Signal()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit()
        super().mousePressEvent(event)


class _ToolStepWidget(QFrame):
    def __init__(
        self,
        name: str,
        result: Any,
        *,
        ok: bool,
        pal: dict[str, Any],
        arguments: Any = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = False

        is_dark = bool(pal.get("is_dark", True))
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F1F3F7"
        card_bg = pal.get("card_bg", "#1C1E24") if is_dark else "#F8F9FC"
        hairline = pal.get("hairline", "#23252E") if is_dark else "#E5E8F0"
        bd_hov = pal.get("border", hairline)
        text_col = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        accent_col = pal.get("sync_fg", "#6EE78F") if ok else pal.get("err_color", "#FF5A52")
        mark = "✓" if ok else "✗"
        summary = _trace_summary(result)

        self.setStyleSheet("QFrame { background: transparent; border: none; }")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)

        rest_bg = "rgba(255, 255, 255, 0.04)" if is_dark else "#F7F8FB"
        self._hdr_bar = _ClickableHeader(self)
        self._hdr_bar.setCursor(Qt.CursorShape.PointingHandCursor)
        self._hdr_bar.setStyleSheet(
            f"QFrame {{ background: {rest_bg}; border: 1px solid {hairline}; "
            "border-radius: 7px; } "
            f"QFrame:hover {{ background: {pill_bg}; border-color: {bd_hov}; }}"
        )
        hdr_lay = QHBoxLayout(self._hdr_bar)
        hdr_lay.setContentsMargins(7, 5, 8, 5)
        hdr_lay.setSpacing(6)

        lbl_mark = QLabel(mark, self._hdr_bar)
        lbl_mark.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        lbl_mark.setStyleSheet(
            f"background: transparent; border: none; color: {accent_col}; "
            "font-weight: 700; font-size: 11px; padding-top: 1px;"
        )
        hdr_lay.addWidget(lbl_mark, 0)

        lbl_name = QLabel(name, self._hdr_bar)
        lbl_name.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        lbl_name.setStyleSheet(
            f"background: transparent; border: none; color: {text_col if ok else accent_col}; "
            f"font-family: {MONO_FONT_FAMILY}; font-weight: 600; font-size: 10.5px; padding-top: 1px;"
        )
        hdr_lay.addWidget(lbl_name, 0)

        lbl_sum = QLabel(summary, self._hdr_bar)
        lbl_sum.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        lbl_sum.setStyleSheet(
            f"background: transparent; border: none; color: {muted if ok else accent_col}; font-size: 10.5px;"
        )
        lbl_sum.setWordWrap(True)
        hdr_lay.addWidget(lbl_sum, 1)

        self._chev_color = muted
        self._chev_accent = str(pal.get("accent", "#2E8BFF"))
        self._chev = QLabel(self._hdr_bar)
        self._chev.setFixedSize(12, 12)
        self._chev.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._chev.setStyleSheet("background: transparent; border: none;")
        self._chev.setPixmap(make_disclosure_pixmap(False, color=muted, size=11))
        hdr_lay.addWidget(self._chev, 0, Qt.AlignmentFlag.AlignVCenter)

        self._hdr_bar.clicked.connect(self._toggle)
        lay.addWidget(self._hdr_bar)

        detail_lines: list[str] = []
        if arguments:
            with contextlib.suppress(Exception):
                args_str = (
                    json.dumps(arguments, indent=2, ensure_ascii=False)
                    if not isinstance(arguments, str)
                    else arguments
                )
                detail_lines.append(f"args:\n{args_str[:1200]}")
        with contextlib.suppress(Exception):
            res_str = json.dumps(result, indent=2, ensure_ascii=False, default=str)
            detail_lines.append(f"result:\n{res_str[:2200]}")

        self._detail = QLabel("\n\n".join(detail_lines), self)
        self._detail.setWordWrap(True)
        self._detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._detail.setStyleSheet(
            f"QLabel {{ background: {card_bg}; color: {text_col}; "
            f"border: 1px solid {hairline}; border-radius: 7px; "
            f"padding: 7px 9px; font-family: {MONO_FONT_FAMILY}; font-size: 10px; }}"
        )
        self._detail.setVisible(False)
        lay.addWidget(self._detail)

    def _toggle(self) -> None:
        self._expanded = not self._expanded
        self._detail.setVisible(self._expanded)
        col = self._chev_accent if self._expanded else self._chev_color
        self._chev.setPixmap(make_disclosure_pixmap(self._expanded, color=col, size=11))


class _WorkTraceGroupWidget(QWidget):
    def __init__(
        self,
        summary_text: str,
        *,
        pal: dict[str, Any],
        expanded: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._expanded = expanded
        self._pal = pal
        self._summary_text = summary_text

        self.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 2, 0, 2)
        lay.setSpacing(4)

        muted = pal.get("muted", "#8E929E")
        hairline = pal.get("hairline", "#23252E")

        self._toggle_btn = _ClickableHeader(self)
        self._toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._toggle_btn.setStyleSheet("background: transparent; border: none;")
        tlay = QHBoxLayout(self._toggle_btn)
        tlay.setContentsMargins(0, 2, 0, 2)
        tlay.setSpacing(6)
        self._toggle_lbl = QLabel("", self._toggle_btn)
        self._toggle_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {muted}; "
            "font-size: 11.5px; font-weight: 500;"
        )
        tlay.addWidget(self._toggle_lbl, 0)
        self._toggle_chev_color = muted
        self._toggle_chev_accent = str(pal.get("accent", "#2E8BFF"))
        self._toggle_chev = QLabel(self._toggle_btn)
        self._toggle_chev.setFixedSize(12, 12)
        self._toggle_chev.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._toggle_chev.setStyleSheet("background: transparent; border: none;")
        tlay.addWidget(self._toggle_chev, 0, Qt.AlignmentFlag.AlignVCenter)
        tlay.addStretch(1)
        self._toggle_btn.clicked.connect(self._toggle)
        lay.addWidget(self._toggle_btn)

        self._body = QFrame(self)
        self._body.setObjectName("WorkTraceBody")
        self._body.setStyleSheet(
            f"QFrame#WorkTraceBody {{ background: transparent; border: none; border-left: 1.5px solid {hairline}; }}"
        )
        self._body_lay = QVBoxLayout(self._body)
        self._body_lay.setContentsMargins(10, 2, 0, 4)
        self._body_lay.setSpacing(5)
        self._body.setVisible(self._expanded)
        lay.addWidget(self._body)
        self._sync_label()

    def _sync_label(self) -> None:
        self._toggle_lbl.setText(self._summary_text)
        col = self._toggle_chev_accent if self._expanded else self._toggle_chev_color
        self._toggle_chev.setPixmap(make_disclosure_pixmap(self._expanded, color=col, size=11))

    def set_summary(self, text: str) -> None:
        self._summary_text = text
        self._sync_label()

    def add_step(self, widget: QWidget) -> None:
        self._body_lay.addWidget(widget)

    def set_expanded(self, expanded: bool) -> None:
        self._expanded = bool(expanded)
        self._body.setVisible(self._expanded)
        self._sync_label()

    def _toggle(self) -> None:
        self.set_expanded(not self._expanded)


class _FlowLayout(QLayout):
    def __init__(
        self, parent: QWidget | None = None, *, h_spacing: int = 5, v_spacing: int = 5
    ) -> None:
        super().__init__(parent)
        self._items: list[Any] = []
        self._h_space = h_spacing
        self._v_space = v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self):  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, max(120, width), 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        max_h = 0
        max_w = 0
        for item in self._items:
            ms = item.minimumSize()
            max_h = max(max_h, ms.height())
            max_w = max(max_w, ms.width())
        m = self.contentsMargins()
        return QSize(
            min(max_w, 120) + m.left() + m.right(),
            max_h + m.top() + m.bottom(),
        )

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x = eff.x()
        y = eff.y()
        line_h = 0
        for item in self._items:
            w = item.widget()
            if w is not None and w.isHidden():
                continue
            sz = item.sizeHint()
            max_w = max(80, eff.width())
            if sz.width() > max_w:
                sz = QSize(max_w, sz.height())
            next_x = x + sz.width() + self._h_space
            if next_x - self._h_space > eff.right() + 1 and line_h > 0:
                x = eff.x()
                y += line_h + self._v_space
                next_x = x + sz.width() + self._h_space
                line_h = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), sz))
            x = next_x
            line_h = max(line_h, sz.height())
        return y + line_h - rect.y() + m.bottom()


class _ComposerResizeHandle(QWidget):
    drag_started = Signal()
    drag_moved = Signal(int)
    reset_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, pal: dict[str, Any] | None = None) -> None:
        super().__init__(parent)
        self._pal = pal or DARK_PALETTE
        self._hovered = False
        self._dragging = False
        self._press_y = 0.0
        self.setFixedHeight(10)
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setMouseTracking(True)

    def set_palette(self, pal: dict[str, Any]) -> None:
        self._pal = pal or DARK_PALETTE
        self.update()

    def enterEvent(self, event) -> None:  # noqa: N802
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._press_y = float(event.globalPosition().y())
            self.drag_started.emit()
            self.update()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._dragging:
            delta_up = int(round(self._press_y - float(event.globalPosition().y())))
            self.drag_moved.emit(delta_up)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if self._dragging and event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.reset_requested.emit()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setPen(Qt.PenStyle.NoPen)
        if self._dragging:
            col = QColor(self._pal.get("accent", "#2E8BFF"))
        elif self._hovered:
            col = QColor(self._pal.get("muted", "#8E929E"))
        else:
            col = QColor(self._pal.get("border", "#30333F"))
        p.setBrush(col)
        bar_w = 34.0
        bar_h = 3.0
        x = (float(self.width()) - bar_w) * 0.5
        y = (float(self.height()) - bar_h) * 0.5
        p.drawRoundedRect(int(round(x)), int(round(y)), int(bar_w), int(bar_h), 1.5, 1.5)
        p.end()


class _OptionChipButton(QPushButton):
    """Selection pill that reserves DemiBold (:checked) text width so macOS
    stylesheet weight transitions never clip the leading or trailing letters."""

    def __init__(self, text: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self._display_label = text.replace("&&", "&")

    def sizeHint(self) -> QSize:  # noqa: N802
        base = super().sizeHint()
        f = QFont(self.font())
        f.setPixelSize(11)
        f.setWeight(QFont.Weight.DemiBold)
        fm = QFontMetrics(f)
        txt_w = max(
            fm.horizontalAdvance(self._display_label),
            fm.boundingRect(self._display_label).width(),
        )
        min_w = txt_w + 34
        min_h = max(base.height(), fm.height() + 12)
        return QSize(max(base.width(), min_w), min_h)

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        sh = self.sizeHint()
        return QSize(min(sh.width(), 120), sh.height())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if self.width() > 0 and self.width() < self.sizeHint().width() - 2:
            self.setToolTip(self._display_label)
        elif self.toolTip():
            self.setToolTip("")


class _AskUserCardWidget(QFrame):
    submitted = Signal(str)

    def __init__(
        self,
        payload: dict[str, Any],
        *,
        pal: dict[str, Any],
        ru: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._payload = dict(payload)
        self._pal = pal
        self._ru = ru
        self._rows: list[dict[str, Any]] = []

        is_dark = bool(pal.get("is_dark", True))
        card_bg = pal.get("card_bg", "#1C1E24") if is_dark else "#F8F9FC"
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#FFFFFF"
        border = pal.get("border", "#30333F") if is_dark else "#D6DAE2"
        hairline = pal.get("hairline", "#23252E") if is_dark else "#E4E7EE"
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        accent = pal.get("accent", "#2E8BFF")
        accent_hov = pal.get("accent_hover", "#52A0FF")
        _ac = QColor(accent)
        checked_bg = (
            f"rgba({_ac.red()}, {_ac.green()}, {_ac.blue()}, "
            f"{'0.20' if is_dark else '0.12'})"
        )

        self.setObjectName("CopilotAskCard")
        self.setStyleSheet(
            f"QFrame#CopilotAskCard {{ background-color: {card_bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )

        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(9)

        title_txt = str(payload.get("title") or "").strip() or (
            "Выберите параметры" if ru else "Quick Selection"
        )
        lbl_hdr = QLabel(title_txt, self)
        lbl_hdr.setWordWrap(True)
        lbl_hdr.setStyleSheet(
            f"background: transparent; border: none; color: {fg}; font-size: 12px; font-weight: 700;"
        )
        lay.addWidget(lbl_hdr)

        intro_txt = str(payload.get("intro") or "").strip()
        if intro_txt:
            lbl_intro = QLabel(intro_txt, self)
            lbl_intro.setWordWrap(True)
            lbl_intro.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11px;"
            )
            lay.addWidget(lbl_intro)

        pill_qss = (
            f"QPushButton {{ background: {pill_bg}; color: {fg}; "
            f"border: 1px solid {hairline}; border-radius: 7px; "
            "padding: 4px 12px; font-size: 11px; font-weight: 500; } "
            f"QPushButton:hover {{ border-color: {border}; }} "
            f"QPushButton:checked {{ background: {checked_bg}; color: {fg}; "
            f"border: 1px solid {accent}; font-weight: 600; }}"
        )
        edit_qss = (
            f"QLineEdit {{ background: {pal.get('input_bg', pill_bg)}; color: {fg}; "
            f"border: 1px solid {hairline}; border-radius: 7px; padding: 3px 8px; font-size: 11px; }} "
            f"QLineEdit:focus {{ border-color: {accent}; }}"
        )

        questions = payload.get("questions") or []
        multi_q = len(questions) > 1
        for idx, q in enumerate(questions):
            if not isinstance(q, dict):
                continue
            q_label = str(q.get("question") or "").strip()
            if not q_label:
                continue
            q_multi = bool(q.get("multi_select", False))
            q_opts = [str(o).strip() for o in (q.get("options") or []) if str(o).strip()]
            q_allow_custom = bool(q.get("allow_custom", True))
            q_hint = str(q.get("hint") or "").strip()

            q_box = QWidget(self)
            q_box.setStyleSheet("background: transparent;")
            qlay = QVBoxLayout(q_box)
            qlay.setContentsMargins(0, 0, 0, 0)
            qlay.setSpacing(4)

            prefix = f"{idx + 1}. " if multi_q else ""
            suffix = ("  (можно несколько)" if ru else "  (multi)") if q_multi else ""
            lbl_q = QLabel(f"{prefix}{q_label}{suffix}", q_box)
            lbl_q.setWordWrap(True)
            lbl_q.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; font-size: 11.5px; font-weight: 600;"
            )
            qlay.addWidget(lbl_q)

            if q_hint:
                lbl_h = QLabel(q_hint, q_box)
                lbl_h.setWordWrap(True)
                lbl_h.setStyleSheet(
                    f"background: transparent; border: none; color: {muted}; font-size: 10.5px;"
                )
                qlay.addWidget(lbl_h)

            buttons: list[QPushButton] = []
            custom_btn: QPushButton | None = None
            custom_edit: QLineEdit | None = None

            if q_opts:
                flow_host = QWidget(q_box)
                flow_host.setStyleSheet("background: transparent;")
                sp_flow = QSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
                sp_flow.setHeightForWidth(True)
                flow_host.setSizePolicy(sp_flow)
                flay = _FlowLayout(flow_host, h_spacing=5, v_spacing=5)
                for opt in q_opts:
                    btn = _OptionChipButton(opt.replace("&", "&&"), flow_host)
                    btn.setCheckable(True)
                    btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    btn.setStyleSheet(pill_qss)
                    btn.setProperty("option_value", opt)
                    buttons.append(btn)
                    flay.addWidget(btn)
                if q_allow_custom:
                    custom_btn = _OptionChipButton("+ Свой вариант" if ru else "+ Custom", flow_host)
                    custom_btn.setCheckable(True)
                    custom_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                    custom_btn.setStyleSheet(pill_qss)
                    flay.addWidget(custom_btn)
                qlay.addWidget(flow_host)

            if q_allow_custom:
                custom_edit = QLineEdit(q_box)
                custom_edit.setPlaceholderText("Введите свой вариант…" if ru else "Enter custom value…")
                custom_edit.setStyleSheet(edit_qss)
                custom_edit.setFixedHeight(26)
                custom_edit.setVisible(not bool(q_opts))
                qlay.addWidget(custom_edit)

            if not q_multi and buttons:
                def _bind_exclusive(
                    b_list: list[QPushButton],
                    c_btn: QPushButton | None,
                    c_ed: QLineEdit | None,
                ) -> None:
                    for b_i in b_list:
                        def _on_toggled(
                            checked: bool,
                            src: QPushButton = b_i,
                            siblings: list[QPushButton] = b_list,
                            cb: QPushButton | None = c_btn,
                            ce: QLineEdit | None = c_ed,
                        ) -> None:
                            if not checked:
                                return
                            for sib in siblings:
                                if sib is not src and sib.isChecked():
                                    sib.blockSignals(True)
                                    sib.setChecked(False)
                                    sib.blockSignals(False)
                            if cb is not None and cb.isChecked():
                                cb.blockSignals(True)
                                cb.setChecked(False)
                                cb.blockSignals(False)
                                if ce is not None:
                                    ce.setVisible(False)
                        b_i.toggled.connect(_on_toggled)
                    if c_btn is not None and c_ed is not None:
                        def _on_custom_toggled(
                            checked: bool,
                            siblings: list[QPushButton] = b_list,
                            ce: QLineEdit = c_ed,
                        ) -> None:
                            ce.setVisible(checked)
                            if checked:
                                for sib in siblings:
                                    if sib.isChecked():
                                        sib.blockSignals(True)
                                        sib.setChecked(False)
                                        sib.blockSignals(False)
                                ce.setFocus()
                        c_btn.toggled.connect(_on_custom_toggled)

                _bind_exclusive(buttons, custom_btn, custom_edit)
            elif custom_btn is not None and custom_edit is not None:
                def _on_multi_custom(checked: bool, ce: QLineEdit = custom_edit) -> None:
                    ce.setVisible(checked)
                    if checked:
                        ce.setFocus()
                custom_btn.toggled.connect(_on_multi_custom)

            self._rows.append({"question": q_label, "buttons": buttons, "custom_edit": custom_edit})
            lay.addWidget(q_box)

        foot = QHBoxLayout()
        foot.setContentsMargins(0, 2, 0, 0)
        foot.setSpacing(6)

        default_summary = str(payload.get("default_summary") or "").strip()
        self.btn_use_defaults: QPushButton | None = None
        if default_summary:
            self.btn_use_defaults = QPushButton("По умолчанию" if ru else "Use Defaults", self)
            self.btn_use_defaults.setCursor(Qt.CursorShape.PointingHandCursor)
            self.btn_use_defaults.setFixedHeight(26)
            self.btn_use_defaults.setToolTip(default_summary)
            self.btn_use_defaults.setStyleSheet(
                f"QPushButton {{ background: transparent; color: {muted}; "
                f"border: 1px solid {border}; border-radius: 8px; "
                "padding: 2px 10px; font-size: 11px; font-weight: 600; } "
                f"QPushButton:hover {{ background: {pill_bg}; color: {fg}; }}"
            )
            self.btn_use_defaults.clicked.connect(self._submit_defaults)
            foot.addWidget(self.btn_use_defaults, 0)

        foot.addStretch(1)

        self.btn_submit = QPushButton("Отправить выбор" if ru else "Submit Selection", self)
        self.btn_submit.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_submit.setFixedHeight(26)
        self.btn_submit.setStyleSheet(
            f"QPushButton {{ background: {accent}; color: {pal.get('accent_fg', '#FFFFFF')}; "
            "border: none; border-radius: 8px; padding: 2px 12px; "
            "font-size: 11.5px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {accent_hov}; }}"
        )
        self.btn_submit.clicked.connect(self.submit)
        foot.addWidget(self.btn_submit, 0)
        lay.addLayout(foot)

    def select_option(self, question_idx: int, option_text: str) -> bool:
        if not (0 <= question_idx < len(self._rows)):
            return False
        target = option_text.strip().lower()
        for btn in self._rows[question_idx]["buttons"]:
            val = str(btn.property("option_value") or "").strip().lower()
            if val == target or target in val:
                btn.setChecked(True)
                return True
        return False

    def compile_answer(self) -> str:
        lines: list[str] = []
        for row in self._rows:
            picked = [
                str(b.property("option_value") or b.text())
                for b in row["buttons"]
                if b.isChecked()
            ]
            ed = row["custom_edit"]
            custom_val = ed.text().strip() if ed is not None and ed.isVisible() else ""
            if custom_val:
                picked.append(custom_val)
            if picked:
                lines.append(f"- {row['question']}: {', '.join(picked)}")
        if not lines:
            default_summary = str(self._payload.get("default_summary") or "").strip()
            if default_summary:
                return (
                    f"Используй параметры по умолчанию: {default_summary}"
                    if self._ru
                    else f"Use the suggested defaults: {default_summary}"
                )
            return ""
        return "\n".join(lines)

    def _submit_defaults(self) -> None:
        default_summary = str(self._payload.get("default_summary") or "").strip()
        if not default_summary:
            return
        msg = (
            f"Используй параметры по умолчанию: {default_summary}"
            if self._ru
            else f"Use the suggested defaults: {default_summary}"
        )
        self.setEnabled(False)
        self.submitted.emit(msg)

    def submit(self) -> bool:
        ans = self.compile_answer()
        if not ans:
            return False
        self.setEnabled(False)
        self.submitted.emit(ans)
        return True


class _PermissionCardWidget(QFrame):
    decided = Signal(str)

    def __init__(
        self,
        request: dict[str, Any],
        *,
        pal: dict[str, Any],
        ru: bool = False,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._request = dict(request)
        self._decided = False

        is_dark = bool(pal.get("is_dark", True))
        card_bg = pal.get("card_bg", "#1C1E24") if is_dark else "#F8F9FC"
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#FFFFFF"
        border = pal.get("border", "#30333F") if is_dark else "#D6DAE2"
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        accent = pal.get("accent", "#2E8BFF")
        accent_hov = pal.get("accent_hover", "#52A0FF")
        warn_col = pal.get("warn_fg", "#F59E0B")
        deny_fg = "#D97573" if is_dark else "#B84745"

        scope = str(request.get("scope") or "external_files")
        target = str(request.get("target") or "")
        detail = str(request.get("detail") or "")
        titles_en = {
            "workspace_write": "Thread Folder Write Permission",
            "external_files": "External File / Folder Permission",
            "local_network": "Local Network Access Permission",
            "internet": "Internet / External API Permission",
        }
        titles_ru = {
            "workspace_write": "Разрешение на запись в папку диалога",
            "external_files": "Доступ к внешнему файлу или папке",
            "local_network": "Доступ к локальной сети",
            "internet": "Доступ в интернет / внешнему API",
        }
        title = (titles_ru if ru else titles_en).get(
            scope, "Запрос разрешения" if ru else "Permission Request"
        )

        self.setObjectName("CopilotPermCard")
        self.setStyleSheet(
            f"QFrame#CopilotPermCard {{ background-color: {card_bg}; "
            f"border: 1px solid {border}; border-radius: 12px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        lay.setSpacing(7)

        hdr = QHBoxLayout()
        hdr.setContentsMargins(0, 0, 0, 0)
        hdr.setSpacing(6)
        ic_lbl = QLabel(self)
        ic_lbl.setStyleSheet("background: transparent; border: none;")
        ic_lbl.setPixmap(make_shield_icon(warn_col, 15).pixmap(QSize(15, 15), 2.0))
        hdr.addWidget(ic_lbl, 0, Qt.AlignmentFlag.AlignVCenter)
        t_lbl = QLabel(title, self)
        t_lbl.setWordWrap(True)
        t_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {fg}; font-size: 12px; font-weight: 700;"
        )
        hdr.addWidget(t_lbl, 1)
        lay.addLayout(hdr)

        if detail:
            d_lbl = QLabel(detail, self)
            d_lbl.setWordWrap(True)
            d_lbl.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 11px;"
            )
            lay.addWidget(d_lbl)

        if target:
            tgt_lbl = QLabel(target, self)
            tgt_lbl.setWordWrap(True)
            tgt_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            tgt_lbl.setStyleSheet(
                f"QLabel {{ background: {pill_bg}; color: {fg}; border: 1px solid {border}; "
                "border-radius: 6px; padding: 5px 8px; "
                f"font-family: {MONO_FONT_FAMILY}; font-size: 10.5px; }}"
            )
            lay.addWidget(tgt_lbl)

        self._btn_row = QWidget(self)
        self._btn_row.setStyleSheet("background: transparent;")
        blay = QHBoxLayout(self._btn_row)
        blay.setContentsMargins(0, 2, 0, 0)
        blay.setSpacing(6)

        self.btn_deny = QPushButton("Запретить" if ru else "Deny", self._btn_row)
        self.btn_deny.setFixedHeight(26)
        self.btn_deny.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_deny.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {deny_fg}; "
            f"border: 1px solid {border}; border-radius: 7px; "
            "padding: 2px 10px; font-size: 11px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {pill_bg}; border-color: {deny_fg}; }}"
        )
        self.btn_deny.clicked.connect(lambda _=False: self.choose("deny"))
        blay.addWidget(self.btn_deny)

        blay.addStretch(1)

        self.btn_always = QPushButton("Всегда разрешать" if ru else "Always Allow", self._btn_row)
        self.btn_always.setFixedHeight(26)
        self.btn_always.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_always.setStyleSheet(
            f"QPushButton {{ background: transparent; color: {fg}; "
            f"border: 1px solid {border}; border-radius: 7px; "
            "padding: 2px 10px; font-size: 11px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {pill_bg}; }}"
        )
        self.btn_always.clicked.connect(lambda _=False: self.choose("allow_always"))
        blay.addWidget(self.btn_always)

        self.btn_once = QPushButton("Разрешить" if ru else "Allow Once", self._btn_row)
        self.btn_once.setFixedHeight(26)
        self.btn_once.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_once.setStyleSheet(
            f"QPushButton {{ background: {accent}; color: {pal.get('accent_fg', '#FFFFFF')}; "
            "border: none; border-radius: 7px; padding: 2px 11px; "
            "font-size: 11px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {accent_hov}; }}"
        )
        self.btn_once.clicked.connect(lambda _=False: self.choose("allow_once"))
        blay.addWidget(self.btn_once)
        lay.addWidget(self._btn_row)

        self._outcome_lbl = QLabel("", self)
        self._outcome_lbl.setVisible(False)
        self._outcome_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {muted}; "
            "font-size: 11px; font-weight: 600;"
        )
        lay.addWidget(self._outcome_lbl)
        self._ru = ru

    def choose(self, verdict: str) -> None:
        if self._decided:
            return
        self._decided = True
        self._btn_row.setVisible(False)
        if verdict == "allow_once":
            txt = "✓ Разрешено один раз" if self._ru else "✓ Allowed once"
        elif verdict == "allow_always":
            txt = "✓ Разрешено всегда" if self._ru else "✓ Always allowed"
        elif verdict == "cancel":
            txt = "■ Отменено" if self._ru else "■ Cancelled"
        else:
            txt = "✕ Отклонено пользователем" if self._ru else "✕ Denied by user"
        self._outcome_lbl.setText(txt)
        self._outcome_lbl.setVisible(True)
        self.decided.emit(verdict)


class _CopilotWorker(QThread):
    event_received = Signal(dict)
    permission_requested = Signal(dict)
    turn_finished = Signal(object)

    def __init__(
        self,
        *,
        endpoint,
        history,
        user_text,
        max_steps,
        reasoning_effort="auto",
        lang,
        active_project_path,
        active_summary,
        artifacts_dir,
        permission_policy,
        session_grants,
        request_fn,
        parent=None,
    ):
        super().__init__(parent)
        self._endpoint = endpoint
        self._history = history
        self._user_text = user_text
        self._max_steps = max_steps
        self._reasoning_effort = normalize_ai_effort(reasoning_effort)
        self._lang = lang
        self._active_project_path = active_project_path
        self._active_summary = active_summary
        self._artifacts_dir = artifacts_dir
        self._permission_policy = dict(permission_policy) if permission_policy else None
        self._session_grants = session_grants
        self._request_fn = request_fn
        self._cancel_flag = False
        self._perm_event = threading.Event()
        self._perm_verdict = "deny"

    def _request_permission_sync(self, req: dict[str, Any]) -> str:
        if self._cancel_flag:
            return "cancel"
        self._perm_event.clear()
        self._perm_verdict = "deny"
        self.permission_requested.emit(dict(req))
        while not self._perm_event.wait(timeout=0.05):
            if self._cancel_flag:
                return "cancel"
        return "cancel" if self._cancel_flag else self._perm_verdict

    def resolve_permission(self, verdict: str) -> None:
        self._perm_verdict = str(verdict or "deny")
        self._perm_event.set()

    def run(self) -> None:  # noqa: N802
        try:
            result = run_copilot_turn(
                self._endpoint,
                self._history,
                self._user_text,
                tool_schemas=OPENAI_TOOL_SCHEMAS,
                tool_executor=dispatch_tool,
                active_project_path=self._active_project_path,
                active_summary=self._active_summary,
                artifacts_dir=self._artifacts_dir,
                interactive_ask=True,
                interactive_tools=True,
                permission_policy=self._permission_policy,
                session_grants=self._session_grants,
                permission_checker=self._request_permission_sync,
                lang=self._lang,
                max_steps=self._max_steps,
                reasoning_effort=self._reasoning_effort,
                cancel_check=lambda: self._cancel_flag,
                on_event=lambda ev: self.event_received.emit(dict(ev)),
                request_fn=self._request_fn,
            )
        except Exception as exc:  # noqa: BLE001
            result = CopilotTurnResult(error=str(exc) or exc.__class__.__name__)
        self.turn_finished.emit(result)


class _CompactWorker(QThread):
    compact_finished = Signal(object)

    def __init__(
        self,
        *,
        messages: list[dict[str, Any]],
        endpoint,
        request_fn,
        focus: str = "",
        lang: str = "en",
        parent=None,
    ):
        super().__init__(parent)
        self._messages = [dict(m) for m in messages]
        self._endpoint = endpoint
        self._request_fn = request_fn
        self._focus = focus
        self._lang = lang

    def run(self) -> None:  # noqa: N802
        try:
            res = compact_thread_messages(
                self._messages,
                endpoint=self._endpoint,
                request_fn=self._request_fn,
                focus=self._focus,
                lang=self._lang,
                auto=False,
            )
        except Exception as exc:  # noqa: BLE001
            res = CompactionResult(
                compacted=False,
                messages=self._messages,
                before_tokens=0,
                after_tokens=0,
                summarized_count=0,
                kept_count=len(self._messages),
                note=str(exc) or exc.__class__.__name__,
            )
        self.compact_finished.emit(res)


class CopilotPanelWidget(QWidget):
    document_mutated = Signal(str, str)
    turn_completed = Signal(bool)
    open_settings_requested = Signal()
    active_model_changed = Signal(str)
    effort_changed = Signal(str)
    workspace_dir_changed = Signal(str)
    permissions_changed = Signal(dict)

    def __init__(
        self,
        parent=None,
        *,
        palette=None,
        lang="en",
        thread_store=None,
        opencode_json="",
        active_model="",
        reasoning_effort="auto",
        max_steps=32,
        workspace_dir="",
        permissions=None,
        project_provider=None,
        request_fn=None,
    ):
        super().__init__(parent)
        self._palette: dict[str, Any] = palette or DARK_PALETTE
        self._lang = "ru" if str(lang).lower().startswith("ru") else "en"
        self.thread_store: ThreadStore = thread_store or ThreadStore()
        self._project_provider = project_provider
        self._request_fn = request_fn
        self._max_steps = max_steps
        self._workspace_dir = str(workspace_dir or "").strip()
        self._permissions: dict[str, str] = (
            normalize_ai_permissions(permissions)
            if permissions is not None
            else default_ai_permissions()
        )
        self._session_grants: set[tuple[str, str]] = set()
        self._active_perm_card: _PermissionCardWidget | None = None
        self._parsed: ParsedOpenCodeConfig = ParsedOpenCodeConfig()
        self._active_model = active_model or ""
        self._reasoning_effort: str = normalize_ai_effort(reasoning_effort)
        self._active_summary = ""
        self._active_project_path: str | None = None
        self._current_thread: ChatThread | None = None
        self._worker: _CopilotWorker | None = None
        self._compact_worker: _CompactWorker | None = None
        self._busy = False
        self._cancel_flag = False
        self._turn_mutated = False
        self._pending_mutated_doc: tuple[str, str] | None = None
        self._live_usage: ContextUsage | None = None
        self._slash_pinned_open = False
        self._pending_tool_args: dict[str, Any] = {}
        self._attachments: list[dict[str, str]] = []
        self._active_popup: QWidget | None = None
        self._live_trace_group: _WorkTraceGroupWidget | None = None
        self._live_tool_count: int = 0
        self._live_activity_lbl: QLabel | None = None
        self._active_ask_card: _AskUserCardWidget | None = None
        self._user_bubbles: list[tuple[QFrame, QLabel, str]] = []
        self._input_height: int = 52
        self._drag_start_height: int = 52

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 2, 0, 0)
        root.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setContentsMargins(0, 0, 0, 0)
        row1.setSpacing(4)

        self.btn_thread_picker = _DropdownPillButton(
            chevron_size=16,
            icon_size=13,
            font_size="12px",
            font_weight="600",
            pad_h=10,
            parent=self,
        )
        self.btn_thread_picker.setFixedHeight(28)
        self.btn_thread_picker.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        self.btn_thread_picker.clicked.connect(self._open_thread_popup)
        row1.addWidget(self.btn_thread_picker, 1)

        self.btn_new_thread = QPushButton("+", self)
        self.btn_new_thread.setObjectName("ToolButton")
        self.btn_new_thread.setFixedSize(26, 26)
        self.btn_new_thread.setStyleSheet(
            "QPushButton#ToolButton { padding: 0px; font-size: 14px; font-weight: 700; }"
        )
        self.btn_new_thread.clicked.connect(lambda: self.new_thread())
        row1.addWidget(self.btn_new_thread)
        root.addLayout(row1)

        self.context_lbl = QLabel(self)
        self.context_lbl.setObjectName("MutedLabel")
        self.context_lbl.setWordWrap(True)
        self.context_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        root.addWidget(self.context_lbl)

        self.chat_scroll = QScrollArea(self)
        self.chat_scroll.setWidgetResizable(True)
        self.chat_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.chat_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._chat_inner = QWidget(self.chat_scroll)
        self._chat_inner.setObjectName("CopilotFeedInner")
        self._chat_layout = QVBoxLayout(self._chat_inner)
        self._chat_layout.setContentsMargins(2, 8, 4, 10)
        self._chat_layout.setSpacing(10)
        self._chat_layout.addStretch(1)
        self.chat_scroll.setWidget(self._chat_inner)
        root.addWidget(self.chat_scroll, 1)

        self.status_lbl = QLabel(self)
        self.status_lbl.setObjectName("MutedLabel")
        self.status_lbl.setVisible(False)
        root.addWidget(self.status_lbl)

        self.slash_palette = SlashCommandPalette(
            pal=self._palette, lang=self._lang, parent=self
        )
        self.slash_palette.command_selected.connect(self._on_slash_command_picked)
        root.addWidget(self.slash_palette)

        self.composer_frame = QFrame(self)
        self.composer_frame.setObjectName("CopilotComposer")
        comp_lay = QVBoxLayout(self.composer_frame)
        comp_lay.setContentsMargins(10, 3, 10, 8)
        comp_lay.setSpacing(5)

        self.composer_resize_handle = _ComposerResizeHandle(
            self.composer_frame, pal=self._palette
        )
        self.composer_resize_handle.drag_started.connect(self._on_input_drag_start)
        self.composer_resize_handle.drag_moved.connect(self._on_input_drag_move)
        self.composer_resize_handle.reset_requested.connect(
            lambda: self.set_input_height(52)
        )
        comp_lay.addWidget(self.composer_resize_handle)

        self._attach_strip = QWidget(self.composer_frame)
        self._attach_strip.setStyleSheet("background: transparent;")
        self._attach_lay = QHBoxLayout(self._attach_strip)
        self._attach_lay.setContentsMargins(0, 0, 0, 2)
        self._attach_lay.setSpacing(5)
        self._attach_lay.addStretch(1)
        self._attach_strip.setVisible(False)
        comp_lay.addWidget(self._attach_strip)

        self.input_edit = QPlainTextEdit(self.composer_frame)
        self.input_edit.setFrameShape(QFrame.Shape.NoFrame)
        self.input_edit.setFixedHeight(self._input_height)
        self.input_edit.keyPressEvent = self._input_key_press  # type: ignore[method-assign]
        self.input_edit.textChanged.connect(self._on_input_text_changed)
        comp_lay.addWidget(self.input_edit)

        comp_foot = QHBoxLayout()
        comp_foot.setContentsMargins(0, 0, 0, 0)
        comp_foot.setSpacing(6)

        self.btn_add_context = QPushButton("+", self.composer_frame)
        self.btn_add_context.setFixedSize(26, 26)
        self.btn_add_context.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_add_context.clicked.connect(self._open_add_context_popup)
        comp_foot.addWidget(self.btn_add_context, 0)

        self.btn_slash_cmds = QPushButton("/", self.composer_frame)
        self.btn_slash_cmds.setFixedSize(26, 26)
        self.btn_slash_cmds.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_slash_cmds.clicked.connect(self._toggle_slash_palette)
        comp_foot.addWidget(self.btn_slash_cmds, 0)

        self.btn_model_picker = _ModelPickerButton(self.composer_frame)
        self.btn_model_picker.clicked.connect(self._open_model_popup)
        comp_foot.addWidget(self.btn_model_picker, 0)
        comp_foot.addStretch(1)

        self.btn_context_usage = QPushButton("", self.composer_frame)
        self.btn_context_usage.setObjectName("CopilotContextMeter")
        self.btn_context_usage.setFlat(True)
        self.btn_context_usage.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_context_usage.setIconSize(QSize(13, 13))
        self.btn_context_usage.setFixedHeight(24)
        comp_foot.addWidget(self.btn_context_usage, 0)

        self.btn_stop = QPushButton("", self.composer_frame)
        self.btn_stop.setObjectName("CopilotStopButton")
        self.btn_stop.setFixedSize(28, 28)
        self.btn_stop.setIconSize(QSize(12, 12))
        self.btn_stop.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_stop.clicked.connect(self.stop_generation)
        self.btn_stop.setVisible(False)
        self.btn_stop.setEnabled(False)
        comp_foot.addWidget(self.btn_stop, 0)

        self.btn_send = QPushButton(self.composer_frame)
        self.btn_send.setObjectName("PrimaryButton")
        self.btn_send.setFixedSize(28, 28)
        self.btn_send.setIconSize(QSize(14, 14))
        self.btn_send.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn_send.clicked.connect(lambda: self.send_message())
        comp_foot.addWidget(self.btn_send, 0)

        comp_lay.addLayout(comp_foot)
        root.addWidget(self.composer_frame)

        self._refresh_threads(select_id=None)
        if not self._current_thread:
            self._current_thread = self.thread_store.create_thread(model_key=self._active_model)
            self._refresh_threads(select_id=self._current_thread.id)
        self.apply_config(opencode_json or "", active_model=active_model, max_steps=max_steps)
        self._apply_chrome_styles()
        self.set_lang(self._lang)
        self._render_thread()
        disable_wheel_scroll(self)

    def _ru(self) -> bool:
        return self._lang == "ru"

    def _apply_chrome_styles(self) -> None:
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        card_bg = pal.get("card_bg", "#1C1E24") if is_dark else "#FFFFFF"
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F1F3F7"
        border = pal.get("border", "#30333F") if is_dark else "#D8DCE5"
        hairline = pal.get("hairline", "#23252E") if is_dark else "#E8EBF2"
        text_col = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        accent = pal.get("accent", "#2E8BFF")
        accent_hov = pal.get("accent_hover", "#52A0FF")

        self.chat_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self.chat_scroll.viewport().setStyleSheet("background: transparent;")
        self._chat_inner.setStyleSheet("QWidget#CopilotFeedInner { background: transparent; }")

        self.btn_thread_picker.setStyleSheet(
            f"QPushButton {{ background: {card_bg}; color: {text_col}; "
            f"border: 1px solid {hairline}; border-radius: 8px; padding: 0px; }} "
            f"QPushButton:hover {{ background: {pill_bg}; border-color: {border}; }}"
        )
        self.btn_thread_picker.apply_text_palette(text_col, muted)

        self.composer_frame.setStyleSheet(
            f"QFrame#CopilotComposer {{ background-color: {card_bg}; "
            f"border: 1px solid {border}; border-radius: 16px; }}"
        )
        self.composer_resize_handle.set_palette(pal)
        self.input_edit.setStyleSheet(
            f"QPlainTextEdit {{ background: transparent; border: none; "
            f"color: {text_col}; font-size: 12.5px; padding: 0px; }}"
        )
        self.btn_add_context.setStyleSheet(
            f"QPushButton {{ background: {pill_bg}; color: {text_col}; border: none; "
            "border-radius: 13px; padding: 0px; font-size: 15px; font-weight: 500; } "
            f"QPushButton:hover {{ background: {border}; }}"
        )
        self.btn_slash_cmds.setStyleSheet(
            f"QPushButton {{ background: {pill_bg}; color: {muted}; border: none; "
            "border-radius: 13px; padding: 0px; font-size: 12.5px; font-weight: 700; } "
            f"QPushButton:hover {{ background: {border}; color: {text_col}; }}"
        )
        self.slash_palette.set_theme(pal, self._lang)
        self.btn_model_picker.apply_palette(pal)
        stop_bg = "#35373F" if is_dark else "#E6E8EE"
        stop_hov = "#434650" if is_dark else "#D8DCE5"
        stop_sq = "#D95C5A" if is_dark else "#C8504E"
        self.btn_stop.setIcon(make_stop_icon(stop_sq, 12))
        self.btn_stop.setStyleSheet(
            f"QPushButton#CopilotStopButton {{ background-color: {stop_bg}; "
            "border: none; border-radius: 14px; padding: 0px; } "
            f"QPushButton#CopilotStopButton:hover {{ background-color: {stop_hov}; }}"
        )
        send_fg = pal.get("accent_fg", "#FFFFFF")
        self.btn_send.setIcon(make_send_arrow_icon(send_fg, 14))
        self.btn_send.setStyleSheet(
            f"QPushButton#PrimaryButton {{ background-color: {accent}; "
            f"color: {send_fg}; border: none; border-radius: 14px; padding: 0px; }} "
            f"QPushButton#PrimaryButton:hover {{ background-color: {accent_hov}; }}"
        )
        self.context_lbl.setStyleSheet(f"color: {muted}; font-size: 10.5px;")
        self._sync_model_picker_label()
        self._sync_thread_picker_label()
        self._sync_workspace_label()
        self._sync_context_usage_ui()
        self._update_composer_responsive_layout()

    def _sync_thread_picker_label(self) -> None:
        t = self._current_thread
        if t is None:
            title = "Новый диалог" if self._ru() else "New Chat"
            self.btn_thread_picker.setIcon(QIcon())
            self.btn_thread_picker.setText(title)
            return
        title = t.title or "New Chat"
        if title == "New Chat" and self._ru():
            title = "Новый диалог"
        if t.pinned:
            self.btn_thread_picker.setIcon(
                make_pin_icon(self._palette.get("accent", "#2E8BFF"), filled=True, size=13)
            )
        else:
            self.btn_thread_picker.setIcon(QIcon())
        self.btn_thread_picker.setText(title)

    def _sync_model_picker_label(self) -> None:
        ep = self._parsed.resolve_model(self._active_model)
        if ep is None:
            self.btn_model_picker.set_model_display(
                "Добавить модель…" if self._ru() else "Add Model…",
                effort_label="",
                pixmap=None,
            )
            self.btn_model_picker.setToolTip(
                "Настройте свой локальный сервер или API-ключ"
                if self._ru()
                else "Configure your own local server or API key"
            )
            return
        choices = ep.available_effort_levels()
        if self._reasoning_effort not in choices:
            self._reasoning_effort = "auto"
        eff_lbl = format_effort_label(self._reasoning_effort, self._lang)
        pm = make_model_pixmap(
            ep.model_name,
            ep.model_id,
            ep.provider_id,
            size=15,
            is_dark=bool(self._palette.get("is_dark", True)),
        )
        self.btn_model_picker.set_model_display(
            ep.model_name, effort_label=eff_lbl, pixmap=pm
        )
        eff_title = "Уровень рассуждений" if self._ru() else "Thinking effort"
        self.btn_model_picker.setToolTip(f"{ep.display_label} · {eff_title}: {eff_lbl}")
        self._update_composer_responsive_layout()

    def _active_effort_choices(self) -> list[str]:
        ep = self._parsed.resolve_model(self._active_model)
        if ep is not None:
            return ep.available_effort_levels()
        return ["auto", "none", "low", "medium", "high", "xhigh"]

    def _update_composer_responsive_layout(self) -> None:
        if not hasattr(self, "composer_frame"):
            return
        w = max(self.composer_frame.width(), self.width() - 16)
        show_slash = w >= 360
        show_ctx = w >= 440
        self.btn_slash_cmds.setVisible(show_slash)
        self.btn_context_usage.setVisible(show_ctx)
        used = 24 + 26 + 6 + 28 + 6
        if show_slash:
            used += 26 + 6
        if show_ctx:
            used += max(56, self.btn_context_usage.sizeHint().width()) + 6
        if not self.btn_stop.isHidden() and not self.btn_send.isHidden():
            used += 28 + 6
        self.btn_model_picker.set_max_available_width(max(64, w - used))

    def set_reasoning_effort(self, effort: str, *, emit_signal: bool = True) -> None:
        norm = normalize_ai_effort(effort)
        choices = self._active_effort_choices()
        if norm not in choices:
            norm = "auto"
        changed = norm != self._reasoning_effort
        self._reasoning_effort = norm
        self._sync_model_picker_label()
        if emit_signal and changed:
            self.effort_changed.emit(self._reasoning_effort)

    def _sync_workspace_label(self) -> None:
        folder = self.current_thread_artifacts_dir(create=False)
        if self._ru():
            tip = (
                f"Папка артефактов диалога:\n{folder}\n"
                "Управление папкой: меню «⋮» внутри списка диалогов."
            )
        else:
            tip = (
                f"Thread artifacts folder:\n{folder}\n"
                "Manage folder via the ⋮ menu inside the conversations dropdown."
            )
        self.btn_thread_picker.setToolTip(tip)

    def _folder_display_for_thread(self, thread: ChatThread) -> str:
        ws_root = resolve_ai_workspace_root(self._workspace_dir)
        existing = str(thread.artifacts_dir or "").strip()
        dest = (
            Path(existing).expanduser()
            if existing
            else thread_artifacts_dir(thread, ws_root, create=False)
        )
        return dest.name or str(dest)

    def _artifacts_dir_for_thread(self, thread: ChatThread, *, create: bool = False) -> Path:
        ws_root = resolve_ai_workspace_root(self._workspace_dir)
        existing = str(thread.artifacts_dir or "").strip()
        if existing:
            dest = Path(existing).expanduser()
            if create:
                dest.mkdir(parents=True, exist_ok=True)
            return dest
        dest = thread_artifacts_dir(thread, ws_root, create=create)
        if create:
            thread.artifacts_dir = str(dest)
            with contextlib.suppress(Exception):
                self.thread_store.save_thread(thread)
            if self._current_thread and self._current_thread.id == thread.id:
                self._current_thread.artifacts_dir = str(dest)
                self._sync_workspace_label()
        return dest

    def current_thread_artifacts_dir(
        self, *, create: bool = False, hint_title: str = ""
    ) -> Path:
        ws_root = resolve_ai_workspace_root(self._workspace_dir)
        thread = self._current_thread
        if thread is None:
            dest = ws_root / "thread_default"
            if create:
                dest.mkdir(parents=True, exist_ok=True)
            return dest
        existing = str(thread.artifacts_dir or "").strip()
        if existing:
            dest = Path(existing).expanduser()
            if create:
                dest.mkdir(parents=True, exist_ok=True)
            return dest
        if hint_title and thread.title == "New Chat":
            tmp_thread = ChatThread(id=thread.id, title=hint_title)
            dest = thread_artifacts_dir(tmp_thread, ws_root, create=create)
        else:
            dest = thread_artifacts_dir(thread, ws_root, create=create)
        if create:
            thread.artifacts_dir = str(dest)
            with contextlib.suppress(Exception):
                self.thread_store.save_thread(thread)
            self._sync_workspace_label()
        return dest

    def set_workspace_dir(self, path: str) -> None:
        self._workspace_dir = str(path or "").strip()
        self._sync_workspace_label()

    def set_permissions(self, permissions: dict[str, str] | None) -> None:
        self._permissions = normalize_ai_permissions(permissions)

    def _resolve_target_thread(self, tid: str | None) -> ChatThread | None:
        if tid:
            if self._current_thread is not None and self._current_thread.id == tid:
                return self._current_thread
            loaded = self.thread_store.load_thread(tid)
            if loaded is not None:
                return loaded
        return self._current_thread

    def _on_thread_folder_action(self, tid: str, action: str) -> None:
        target = self._resolve_target_thread(tid)
        if action == "open":
            folder = (
                self._artifacts_dir_for_thread(target, create=True)
                if target is not None
                else self.current_thread_artifacts_dir(create=True)
            )
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))
        elif action == "new_project":
            self._create_new_project_folder(tid=tid)
        elif action == "choose_folder":
            self._pick_thread_folder(tid=tid)
        elif action == "set_root":
            self._pick_workspace_root()

    def _create_new_project_folder(self, *, tid: str | None = None) -> None:
        ru = self._ru()
        ws_root = resolve_ai_workspace_root(self._workspace_dir)
        title = "Новая папка проекта ИИ" if ru else "New AI Project Folder"
        prompt = f"Имя новой папки в\n{ws_root}:" if ru else f"New project folder name inside\n{ws_root}:"
        raw_name, ok = QInputDialog.getText(self, title, prompt)
        if not ok:
            return
        cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "-", raw_name.strip()).strip(" .")
        if not cleaned:
            return
        dest = ws_root / cleaned
        try:
            dest.mkdir(parents=True, exist_ok=True)
        except OSError:
            return
        target = self._resolve_target_thread(tid)
        if target is not None:
            target.artifacts_dir = str(dest)
            with contextlib.suppress(Exception):
                self.thread_store.save_thread(target)
            if self._current_thread is not None and self._current_thread.id == target.id:
                self._current_thread.artifacts_dir = str(dest)
        self._sync_workspace_label()

    def _pick_thread_folder(self, *, tid: str | None = None) -> None:
        ru = self._ru()
        target = self._resolve_target_thread(tid)
        cur = (
            self._artifacts_dir_for_thread(target, create=False)
            if target is not None
            else self.current_thread_artifacts_dir(create=False)
        )
        start = str(cur if cur.exists() else cur.parent if cur.parent.exists() else Path.home())
        title = "Выбрать папку артефактов диалога" if ru else "Choose Thread Artifacts Folder"
        picked = QFileDialog.getExistingDirectory(self, title, start)
        if not picked:
            return
        dest = Path(picked).expanduser()
        with contextlib.suppress(OSError):
            dest.mkdir(parents=True, exist_ok=True)
        if target is not None:
            target.artifacts_dir = str(dest)
            with contextlib.suppress(Exception):
                self.thread_store.save_thread(target)
            if self._current_thread is not None and self._current_thread.id == target.id:
                self._current_thread.artifacts_dir = str(dest)
        self._sync_workspace_label()

    def _pick_workspace_root(self) -> None:
        ru = self._ru()
        ws_root = resolve_ai_workspace_root(self._workspace_dir)
        start = str(ws_root if ws_root.exists() else Path.home())
        title = "Выбрать корневую папку проектов ИИ" if ru else "Select AI Projects Root Folder"
        picked = QFileDialog.getExistingDirectory(self, title, start)
        if not picked:
            return
        dest = str(Path(picked).expanduser())
        self._workspace_dir = dest
        if (
            self._current_thread is not None
            and not self._current_thread.messages
            and not self._current_thread.artifacts_dir
        ):
            self._current_thread.artifacts_dir = ""
        self._sync_workspace_label()
        self.workspace_dir_changed.emit(dest)

    def _open_model_popup(self) -> None:
        popup = ModelPickerPopup(
            list(self._parsed.models),
            self._active_model,
            active_effort=self._reasoning_effort,
            pal=self._palette,
            lang=self._lang,
            parent=self,
        )
        popup.model_effort_selected.connect(self._select_model_and_effort)
        popup.configure_requested.connect(self.open_settings_requested.emit)
        self._active_popup = popup
        popup.show_anchored(self.btn_model_picker, above=True, min_width=320)

    def _select_model(self, key: str) -> None:
        if not key:
            return
        self._active_model = str(key)
        if self._current_thread:
            self._current_thread.model_key = self._active_model
        choices = self._active_effort_choices()
        if self._reasoning_effort not in choices:
            self._reasoning_effort = "auto"
            self.effort_changed.emit(self._reasoning_effort)
        self._sync_model_picker_label()
        clear_widget_hover(self.btn_model_picker)
        self._live_usage = None
        self._sync_context_usage_ui()
        self.active_model_changed.emit(self._active_model)

    def _select_model_and_effort(self, key: str, effort: str) -> None:
        if not key:
            return
        model_changed = str(key) != self._active_model
        self._active_model = str(key)
        if self._current_thread:
            self._current_thread.model_key = self._active_model
        norm_eff = normalize_ai_effort(effort)
        choices = self._active_effort_choices()
        if norm_eff not in choices:
            norm_eff = "auto"
        eff_changed = norm_eff != self._reasoning_effort
        self._reasoning_effort = norm_eff
        self._sync_model_picker_label()
        clear_widget_hover(self.btn_model_picker)
        self._live_usage = None
        self._sync_context_usage_ui()
        if model_changed:
            self.active_model_changed.emit(self._active_model)
        if eff_changed:
            self.effort_changed.emit(self._reasoning_effort)

    def _open_thread_popup(self) -> None:
        threads = self.thread_store.list_threads()
        cur_id = self._current_thread.id if self._current_thread else ""
        popup = ThreadPickerPopup(
            threads,
            cur_id,
            pal=self._palette,
            lang=self._lang,
            folder_label_fn=self._folder_display_for_thread,
            parent=self,
        )
        popup.thread_selected.connect(self._select_thread_by_id)
        popup.new_thread_requested.connect(self.new_thread)
        popup.pin_toggled.connect(self._on_pin_thread)
        popup.rename_requested.connect(self._on_rename_thread)
        popup.export_md_requested.connect(self._on_export_thread_md_by_id)
        popup.folder_action_requested.connect(self._on_thread_folder_action)
        popup.delete_requested.connect(self._on_delete_thread_by_id)
        self._active_popup = popup
        popup.show_anchored(self.btn_thread_picker, above=False, min_width=300)

    def _select_thread_by_id(self, tid: str) -> None:
        loaded = self.thread_store.load_thread(tid)
        if loaded is not None:
            self._current_thread = loaded
            self._live_usage = None
            self._sync_thread_picker_label()
            self._sync_workspace_label()
            self._sync_context_usage_ui()
            self._render_thread()

    def _on_pin_thread(self, tid: str, pinned: bool) -> None:
        updated = self.thread_store.set_pinned(tid, pinned)
        if updated and self._current_thread and self._current_thread.id == tid:
            self._current_thread = updated
        self._sync_thread_picker_label()

    def _on_rename_thread(self, tid: str) -> None:
        loaded = self.thread_store.load_thread(tid)
        if loaded is None:
            return
        dlg_title = "Переименовать диалог" if self._ru() else "Rename Conversation"
        dlg_lbl = "Новое название:" if self._ru() else "New title:"
        new_name, ok = QInputDialog.getText(self, dlg_title, dlg_lbl, text=loaded.title)
        if ok and new_name.strip():
            updated = self.thread_store.rename_thread(tid, new_name.strip())
            if updated and self._current_thread and self._current_thread.id == tid:
                self._current_thread = updated
            self._sync_thread_picker_label()
            self._sync_workspace_label()

    def _on_export_thread_md_by_id(self, tid: str) -> None:
        self.export_thread_markdown(thread_id=tid, dest_path=None)

    def _on_delete_thread_by_id(self, tid: str) -> None:
        self.thread_store.delete_thread(tid)
        if self._current_thread and self._current_thread.id == tid:
            self._current_thread = None
            self._live_usage = None
            threads = self.thread_store.list_threads()
            if threads:
                loaded = self.thread_store.load_thread(threads[0].id)
                self._current_thread = loaded or threads[0]
            else:
                self._current_thread = self.thread_store.create_thread(model_key=self._active_model)
            self._render_thread()
            self._sync_context_usage_ui()
        self._sync_thread_picker_label()
        self._sync_workspace_label()

    def _open_add_context_popup(self) -> None:
        popup = AddContextPopup(pal=self._palette, lang=self._lang, parent=self)
        popup.action_selected.connect(self._on_add_context_action)
        self._active_popup = popup
        popup.show_anchored(self.btn_add_context, above=True, min_width=230)

    def _on_add_context_action(self, action: str) -> None:
        if action == "files":
            title = "Прикрепить файлы" if self._ru() else "Attach Files"
            filt = (
                "Filter & Data Files (*.fbench.json *.ftr *.tfr *.s2p *.s1p *.cir *.sp "
                "*.csv *.json *.txt *.md);;All Files (*)"
            )
            paths, _ = QFileDialog.getOpenFileNames(self, title, str(Path.home()), filt)
            for p in paths:
                self.attach_file(p)
        elif action == "s2p":
            title = "Выбрать файл Touchstone (.s2p/.s1p)" if self._ru() else "Select Touchstone (.s2p/.s1p)"
            paths, _ = QFileDialog.getOpenFileNames(
                self, title, str(Path.home()), "Touchstone (*.s2p *.s1p);;All Files (*)"
            )
            for p in paths:
                self.attach_file(p)
        elif action == "folder":
            title = "Прикрепить папку" if self._ru() else "Attach Folder"
            folder = QFileDialog.getExistingDirectory(self, title, str(Path.home()))
            if folder:
                self.attach_folder(folder)
        elif action == "active_project":
            self.attach_active_project()

    def attach_file(self, path: str) -> None:
        raw = str(path or "").strip()
        if not raw or any(a["path"] == raw for a in self._attachments):
            return
        self._attachments.append({"kind": "file", "path": raw, "label": Path(raw).name})
        self._render_attachments()

    def attach_folder(self, path: str) -> None:
        raw = str(path or "").strip()
        if not raw or any(a["path"] == raw for a in self._attachments):
            return
        self._attachments.append({"kind": "folder", "path": raw, "label": Path(raw).name + "/"})
        self._render_attachments()

    def attach_active_project(self) -> None:
        path = self._active_project_path
        if self._project_provider:
            with contextlib.suppress(Exception):
                path, summary = self._project_provider()
                if summary:
                    self._active_summary = summary
                    self._update_context_lbl()
        if path:
            self.attach_file(path)

    def clear_attachments(self) -> None:
        self._attachments.clear()
        self._render_attachments()

    def _remove_attachment(self, path: str) -> None:
        self._attachments = [a for a in self._attachments if a["path"] != path]
        self._render_attachments()

    def _render_attachments(self) -> None:
        while self._attach_lay.count():
            item = self._attach_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        if not self._attachments:
            self._attach_strip.setVisible(False)
            return

        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F1F3F7"
        hairline = pal.get("hairline", "#23252E") if is_dark else "#DFE3EC"
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")

        for att in self._attachments:
            chip = QFrame(self._attach_strip)
            chip.setStyleSheet(
                f"QFrame {{ background: {pill_bg}; border: 1px solid {hairline}; border-radius: 7px; }}"
            )
            clay = QHBoxLayout(chip)
            clay.setContentsMargins(7, 2, 5, 2)
            clay.setSpacing(4)
            lbl = QLabel(att["label"], chip)
            lbl.setToolTip(att["path"])
            lbl.setStyleSheet(f"background: transparent; border: none; color: {fg}; font-size: 11px;")
            clay.addWidget(lbl)
            rm = QPushButton("×", chip)
            rm.setFlat(True)
            rm.setFixedSize(16, 16)
            rm.setCursor(Qt.CursorShape.PointingHandCursor)
            rm.setStyleSheet(
                f"QPushButton {{ background: transparent; border: none; color: {muted}; "
                f"padding: 0px; font-size: 12px; }} QPushButton:hover {{ color: {fg}; }}"
            )
            rm.clicked.connect(lambda _=False, p=att["path"]: self._remove_attachment(p))
            clay.addWidget(rm)
            self._attach_lay.addWidget(chip)
        self._attach_lay.addStretch(1)
        self._attach_strip.setVisible(True)

    def _refresh_threads(self, select_id: str | None = None):
        threads = self.thread_store.list_threads()
        cur = self._current_thread.id if self._current_thread else None
        target = select_id or cur
        chosen = next((t for t in threads if t.id == target), None)
        if chosen is None and threads:
            chosen = threads[0]
        if chosen is not None:
            loaded = self.thread_store.load_thread(chosen.id)
            self._current_thread = loaded or chosen
        self._live_usage = None
        self._sync_thread_picker_label()
        self._sync_workspace_label()
        self._sync_context_usage_ui()

    def _update_context_lbl(self):
        pal = self._palette
        if self._parsed.error:
            self.context_lbl.setText(f"⚠ {self._parsed.error}")
            self.context_lbl.setStyleSheet(f"color: {pal.get('err_color', '#FF5A52')}; font-size: 10.5px;")
            return
        if not self._parsed.models:
            self.context_lbl.setText(
                "⚠ No models configured — open Settings"
                if not self._ru()
                else "⚠ Нет моделей — откройте настройки"
            )
            self.context_lbl.setStyleSheet(f"color: {pal.get('warn_fg', '#FFD60A')}; font-size: 10.5px;")
            return
        txt = self._active_summary or (self._active_project_path or "")
        self.context_lbl.setText(f"● {txt}" if txt else "")
        self.context_lbl.setStyleSheet(f"color: {pal.get('muted', '#8E929E')}; font-size: 10.5px;")

    def _on_input_drag_start(self) -> None:
        self._drag_start_height = int(self._input_height)

    def _on_input_drag_move(self, delta_up: int) -> None:
        self.set_input_height(self._drag_start_height + int(delta_up))

    def set_input_height(self, px: int) -> int:
        clamped = max(42, min(280, int(px)))
        self._input_height = clamped
        self.input_edit.setFixedHeight(clamped)
        return clamped

    def _clear_chat(self):
        self._live_activity_lbl = None
        self._live_trace_group = None
        self._live_tool_count = 0
        self._active_ask_card = None
        self._active_perm_card = None
        self._user_bubbles.clear()
        while self._chat_layout.count():
            item = self._chat_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _ensure_trailing_stretch(self):
        n = self._chat_layout.count()
        if n == 0 or self._chat_layout.itemAt(n - 1).spacerItem() is None:
            self._chat_layout.addStretch(1)

    def _scroll_to_bottom(self):
        def _do_scroll():
            sb = self.chat_scroll.verticalScrollBar()
            if sb is not None:
                sb.setValue(sb.maximum())

        _do_scroll()
        QTimer.singleShot(0, _do_scroll)
        QTimer.singleShot(30, _do_scroll)

    def _add_card(self, widget: QWidget):
        insert_at = self._chat_layout.count()
        if insert_at > 0 and self._chat_layout.itemAt(insert_at - 1).spacerItem() is not None:
            insert_at -= 1
        if (
            self._live_activity_lbl is not None
            and insert_at > 0
            and self._chat_layout.itemAt(insert_at - 1).widget() is self._live_activity_lbl
        ):
            insert_at -= 1
        self._chat_layout.insertWidget(insert_at, widget)
        self._ensure_trailing_stretch()
        self._scroll_to_bottom()

    def _set_live_activity(self, text: str | None) -> None:
        if not text:
            if self._live_activity_lbl is not None:
                self._chat_layout.removeWidget(self._live_activity_lbl)
                self._live_activity_lbl.hide()
                self._live_activity_lbl.setParent(None)
                self._live_activity_lbl.deleteLater()
                self._live_activity_lbl = None
            return
        pal = self._palette
        if self._live_activity_lbl is None:
            lbl = QLabel(self._chat_inner)
            lbl.setWordWrap(True)
            lbl.setStyleSheet(
                f"color: {pal.get('muted', '#8E929E')}; font-size: 11.5px; "
                "font-style: italic; padding: 2px 2px;"
            )
            self._live_activity_lbl = lbl
            n = self._chat_layout.count()
            if n > 0 and self._chat_layout.itemAt(n - 1).spacerItem() is not None:
                self._chat_layout.insertWidget(n - 1, lbl)
            else:
                self._chat_layout.addWidget(lbl)
                self._chat_layout.addStretch(1)
        self._live_activity_lbl.setText(f"◌ {text}")
        self._scroll_to_bottom()

    def _format_work_header(self, n_tools: int, duration_s: float | None = None) -> str:
        dur = _fmt_duration(duration_s, ru=self._ru())
        if self._ru():
            step_lbl = f"шагов: {n_tools}"
            return f"Выполнено за {dur} · {step_lbl}" if dur else f"Выполнено ({step_lbl})"
        step_lbl = "1 step" if n_tools == 1 else f"{n_tools} steps"
        return f"Worked for {dur} · {step_lbl}" if dur else f"Worked · {step_lbl}"

    def _render_thread(self):
        self._clear_chat()
        msgs = self._current_thread.messages if self._current_thread else []
        if not msgs:
            self._show_empty_state()
            self._ensure_trailing_stretch()
            self._scroll_to_bottom()
            return

        args_by_id: dict[str, Any] = {}
        for m in msgs:
            if m.get("role") == "assistant" and isinstance(m.get("tool_calls"), list):
                for tc in m["tool_calls"]:
                    if not isinstance(tc, dict):
                        continue
                    cid = str(tc.get("id") or "")
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    raw_args = fn.get("arguments")
                    if cid and raw_args:
                        with contextlib.suppress(Exception):
                            args_by_id[cid] = (
                                json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            )

        work_items: list[tuple[str, Any]] = []
        mutated_names: list[str] = []
        download_files: list[str] = []

        def _flush_work(duration_s: float | None = None):
            if not work_items:
                return
            n_tools = sum(1 for kind, _ in work_items if kind == "tool")
            hdr = self._format_work_header(max(n_tools, len(work_items)), duration_s)
            grp = _WorkTraceGroupWidget(
                hdr, pal=self._palette, expanded=False, parent=self._chat_inner
            )
            for kind, payload in work_items:
                if kind == "narration":
                    grp.add_step(self._make_narration_label(str(payload)))
                elif kind == "tool":
                    tname, tres, tok, targs = payload
                    grp.add_step(
                        _ToolStepWidget(
                            tname,
                            tres,
                            ok=tok,
                            pal=self._palette,
                            arguments=targs,
                            parent=grp,
                        )
                    )
            self._add_card(grp)
            work_items.clear()

        last_user_idx = -1
        for idx_m, mm in enumerate(msgs):
            if mm.get("role") == "user":
                last_user_idx = idx_m

        for idx_m, m in enumerate(msgs):
            role = m.get("role")
            if role == "user" and m.get("_compacted"):
                _flush_work()
                mutated_names.clear()
                download_files.clear()
                self._add_compacted_card(m)
                continue
            if role == "user":
                _flush_work()
                mutated_names.clear()
                download_files.clear()
                disp = str(m.get("_display_text") or m.get("content") or "")
                raw_att = m.get("_attachments")
                att_labels = raw_att if isinstance(raw_att, list) else []
                self._add_user_card(disp, attachment_labels=[str(a) for a in att_labels])
            elif role == "assistant":
                txt = m.get("content")
                has_tools = bool(m.get("tool_calls"))
                only_ask_tool = has_tools and all(
                    isinstance(tc, dict)
                    and isinstance(tc.get("function"), dict)
                    and tc["function"].get("name") == "fb_ask_user"
                    for tc in (m.get("tool_calls") or [])
                )
                if has_tools and not only_ask_tool:
                    if isinstance(txt, str) and txt.strip():
                        work_items.append(("narration", txt.strip()))
                else:
                    dur = m.get("_duration_s")
                    ts = m.get("_ts")
                    _flush_work(float(dur) if isinstance(dur, (int, float)) else None)
                    if isinstance(txt, str) and txt.strip():
                        self._add_assistant_reply(
                            txt.strip(),
                            mutated_tools=list(mutated_names),
                            download_files=list(download_files),
                            iso_ts=str(ts) if isinstance(ts, str) else None,
                        )
                    mutated_names.clear()
                    download_files.clear()
                    ask_payload = m.get("_ask_card")
                    if (
                        isinstance(ask_payload, dict)
                        and not m.get("_ask_card_answered")
                        and idx_m > last_user_idx
                    ):
                        self._add_ask_user_card(ask_payload, m)
            elif role == "tool":
                tname = str(m.get("name") or "tool")
                if tname == "fb_ask_user":
                    dur = m.get("_duration_s")
                    _flush_work(float(dur) if isinstance(dur, (int, float)) else None)
                    ask_payload = m.get("_ask_card")
                    if isinstance(ask_payload, dict):
                        if not m.get("_ask_card_answered") and idx_m > last_user_idx:
                            self._add_ask_user_card(ask_payload, m)
                        elif not ask_payload.get("inferred"):
                            self._add_answered_ask_badge(ask_payload)
                    continue
                try:
                    res = json.loads(str(m.get("content") or "{}"))
                except Exception:
                    res = {"ok": False, "error": str(m.get("content") or "")}
                ok = res.get("ok") is True
                cid = str(m.get("tool_call_id") or "")
                work_items.append(("tool", (tname, res, ok, args_by_id.get(cid))))
                if ok and tname in MUTATING_TOOL_NAMES:
                    mutated_names.append(tname)
                if ok:
                    for dlp in self._extract_downloadable_paths(tname, res):
                        if dlp not in download_files:
                            download_files.append(dlp)

        _flush_work()
        self._ensure_trailing_stretch()
        self._scroll_to_bottom()

    def _show_empty_state(self):
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F4F6FA"
        hairline = pal.get("hairline", "#23252E") if is_dark else "#E5E8F0"
        fg = pal.get("text", "#ECEEF2")
        wrap = QWidget(self._chat_inner)
        wrap.setStyleSheet("background: transparent;")
        lay = QVBoxLayout(wrap)
        lay.setContentsMargins(4, 18, 4, 8)
        lay.setSpacing(8)
        title = QLabel(
            "What filter should we design?"
            if not self._ru()
            else "Какой фильтр спроектировать?"
        )
        title.setStyleSheet(
            f"color: {fg}; font-size: 14px; font-weight: 600; background: transparent;"
        )
        title.setWordWrap(True)
        lay.addWidget(title)
        sub = QLabel(
            "Ask Copilot to synthesize, optimize, match, equalize, or verify any LC, active, IIR, or FIR filter."
            if not self._ru()
            else "Попросите помощника синтезировать, оптимизировать, согласовать или проверить LC, активный, IIR или FIR фильтр."
        )
        sub.setStyleSheet(
            f"color: {pal.get('muted', '#8E929E')}; font-size: 11.5px; background: transparent;"
        )
        sub.setWordWrap(True)
        lay.addWidget(sub)
        for txt in _QUICK_RU if self._ru() else _QUICK_EN:
            chip = QFrame(wrap)
            chip.setObjectName("CopilotPromptChip")
            chip.setMinimumWidth(0)
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.setSizePolicy(
                QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Minimum
            )
            chip.setStyleSheet(
                f"QFrame#CopilotPromptChip {{ background: {pill_bg}; "
                f"border: 1px solid {hairline}; border-radius: 9px; }} "
                f"QFrame#CopilotPromptChip:hover {{ border-color: {pal.get('accent', '#2E8BFF')}; }}"
            )
            cl = QVBoxLayout(chip)
            cl.setContentsMargins(10, 6, 10, 6)
            cl.setSpacing(0)
            lbl_chip = QLabel(txt, chip)
            lbl_chip.setWordWrap(True)
            lbl_chip.setMinimumWidth(0)
            lbl_chip.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; "
                "font-size: 11.5px; font-weight: 500;"
            )
            cl.addWidget(lbl_chip)
            chip.mouseReleaseEvent = (  # type: ignore[method-assign]
                lambda ev, t=txt: self._quick_fill(t)
                if ev.button() == Qt.MouseButton.LeftButton
                else None
            )
            lay.addWidget(chip)
        self._add_card(wrap)

    def _quick_fill(self, text: str):
        self.input_edit.setPlainText(text)
        self.input_edit.setFocus()
        cursor = self.input_edit.textCursor()
        cursor.movePosition(cursor.MoveOperation.End)
        self.input_edit.setTextCursor(cursor)

    def _add_user_card(self, text: str, *, attachment_labels: list[str] | None = None):
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        if is_dark:
            pill_bg = pal.get("pill_bg", "#23252E")
            border = pal.get("border", "#30333F")
        elif pal.get("name") == "light_gray":
            pill_bg = "#FFFFFF"
            border = "#DCE0E8"
        else:
            pill_bg = "#F0F3F8"
            border = "#E2E6EE"
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")

        outer = QWidget(self._chat_inner)
        outer.setStyleSheet("background: transparent;")
        olay = QVBoxLayout(outer)
        olay.setContentsMargins(0, 2, 0, 2)
        olay.setSpacing(4)

        if attachment_labels:
            att_row = QHBoxLayout()
            att_row.setContentsMargins(42, 0, 0, 0)
            att_row.setSpacing(4)
            att_row.addStretch(1)
            for al in attachment_labels:
                chip = QLabel(f"📎 {al}", outer)
                chip.setStyleSheet(
                    f"background: {pill_bg}; color: {muted}; "
                    f"border: 1px solid {border}; border-radius: 6px; "
                    "padding: 2px 7px; font-size: 10.5px;"
                )
                att_row.addWidget(chip)
            olay.addLayout(att_row)

        row = QWidget(outer)
        row.setStyleSheet("background: transparent;")
        rlay = QHBoxLayout(row)
        rlay.setContentsMargins(20, 0, 0, 0)
        rlay.setSpacing(0)
        rlay.addStretch(1)

        bubble = QFrame(row)
        bubble.setStyleSheet(
            f"QFrame {{ background-color: {pill_bg}; "
            f"border: 1px solid {border}; border-radius: 15px; }}"
        )
        blay = QVBoxLayout(bubble)
        blay.setContentsMargins(13, 8, 13, 8)
        blay.setSpacing(0)

        lbl = QLabel(text, bubble)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {fg}; font-size: 12.5px; font-weight: 400; }}"
        )
        blay.addWidget(lbl)
        rlay.addWidget(bubble, 0, Qt.AlignmentFlag.AlignRight)
        olay.addWidget(row)
        self._user_bubbles.append((bubble, lbl, text))
        self._sync_single_user_bubble(bubble, lbl, text)
        self._add_card(outer)
        QTimer.singleShot(0, self._sync_user_bubble_widths)

    def _sync_single_user_bubble(self, bubble: QFrame, lbl: QLabel, text: str) -> None:
        raw_vp = self.chat_scroll.viewport().width()
        eff_w = min(raw_vp, self.width()) if (raw_vp > 0 and self.width() > 0) else max(raw_vp, self.width())
        vp_w = max(140, eff_w - 18)
        max_w = max(136, int(vp_w * 0.90))
        lines = text.splitlines() or [""]
        fm = lbl.fontMetrics()
        longest_px = max(fm.horizontalAdvance(ln) for ln in lines)
        natural_w = int(longest_px * 1.12) + 30
        if "\n" not in text and natural_w <= max_w:
            lbl.setWordWrap(False)
            lbl.setMinimumWidth(0)
            lbl.setMaximumWidth(16_777_215)
            bubble.setMinimumWidth(0)
            bubble.setMaximumWidth(max_w)
            lbl.adjustSize()
            bubble.adjustSize()
        else:
            lbl.setWordWrap(True)
            target_w = min(max_w, max(136, natural_w))
            inner_w = max(104, target_w - 24)
            lbl.setFixedWidth(inner_w)
            lbl.adjustSize()
            bubble.setMinimumWidth(target_w)
            bubble.setMaximumWidth(target_w)
            bubble.adjustSize()

    def _sync_user_bubble_widths(self) -> None:
        alive: list[tuple[QFrame, QLabel, str]] = []
        for bubble, lbl, text in self._user_bubbles:
            with contextlib.suppress(RuntimeError):
                self._sync_single_user_bubble(bubble, lbl, text)
                alive.append((bubble, lbl, text))
        self._user_bubbles = alive
        for br in self._chat_inner.findChildren(_AutoTextBrowser):
            with contextlib.suppress(RuntimeError):
                br._sync_height()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._sync_user_bubble_widths()
        self._update_composer_responsive_layout()
        QTimer.singleShot(0, self._sync_user_bubble_widths)

    def _make_narration_label(self, text: str) -> QLabel:
        muted = self._palette.get("muted", "#8E929E")
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {muted}; padding: 1px 0px; font-size: 11.5px; }}"
        )
        return lbl

    @staticmethod
    def _extract_downloadable_paths(tool_name: str, res: dict[str, Any]) -> list[str]:
        if not isinstance(res, dict) or res.get("ok") is not True:
            return []
        dl_exts = (
            ".md", ".markdown", ".txt", ".csv", ".tsv", ".s2p", ".s1p",
            ".cir", ".sp", ".net", ".pdf", ".svg", ".yaml", ".yml", ".log",
        )
        out: list[str] = []
        is_explicit = bool(res.get("downloadable")) or tool_name in (
            "fb_write_text_file",
            "fb_export_artifact",
        )
        for key in ("path", "out_path", "output_path", "dest_path"):
            val = res.get(key)
            if not isinstance(val, str) or not val.strip():
                continue
            p = Path(val.strip()).expanduser()
            if is_explicit or p.suffix.lower() in dl_exts:
                sp = str(p)
                if sp not in out:
                    out.append(sp)
        return out

    @staticmethod
    def _fmt_file_size(path: Path) -> str:
        try:
            n = path.stat().st_size
        except OSError:
            return ""
        if n < 1024:
            return f"{n} B"
        if n < 1024 * 1024:
            return f"{n / 1024.0:.1f} KB"
        return f"{n / (1024.0 * 1024.0):.1f} MB"

    def _save_file_as_dialog(self, src_path: Path, btn: QPushButton | None = None) -> Path | None:
        if not src_path.is_file():
            return None
        suf = src_path.suffix.lower()
        filt_map = {
            ".md": "Markdown (*.md);;All files (*)",
            ".markdown": "Markdown (*.md *.markdown);;All files (*)",
            ".txt": "Text (*.txt);;All files (*)",
            ".csv": "CSV (*.csv);;All files (*)",
            ".json": "JSON (*.json);;All files (*)",
            ".s2p": "Touchstone (*.s2p);;All files (*)",
            ".s1p": "Touchstone (*.s1p);;All files (*)",
            ".cir": "SPICE (*.cir);;All files (*)",
            ".pdf": "PDF (*.pdf);;All files (*)",
            ".svg": "SVG (*.svg);;All files (*)",
        }
        dlg_title = "Сохранить файл как" if self._ru() else "Save File As"
        default_dir = Path.home() / "Downloads"
        if not default_dir.is_dir():
            default_dir = src_path.parent
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            dlg_title,
            str(default_dir / src_path.name),
            filt_map.get(suf, "All files (*)"),
        )
        if not chosen:
            return None
        dest = Path(chosen)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.resolve(strict=False) != src_path.resolve(strict=False):
            shutil.copy2(src_path, dest)
        if btn is not None:
            orig = btn.text()
            btn.setText("✓")
            QTimer.singleShot(1400, lambda b=btn, t=orig: b.setText(t))
        return dest

    def _save_reply_markdown_dialog(
        self, md_text: str, btn: QPushButton | None = None, orig_icon: QIcon | None = None
    ) -> Path | None:
        folder = self.current_thread_artifacts_dir(create=True)
        slug = sanitize_english_folder_segment(
            self._current_thread.title if self._current_thread else "copilot",
            max_len=28,
        )
        default_name = f"{slug}_note.md"
        dlg_title = "Сохранить ответ как Markdown" if self._ru() else "Save Response as Markdown"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            dlg_title,
            str(folder / default_name),
            "Markdown (*.md);;Text (*.txt);;All files (*)",
        )
        if not chosen:
            return None
        dest = Path(chosen)
        if not dest.suffix:
            dest = dest.with_suffix(".md")
        dest.parent.mkdir(parents=True, exist_ok=True)
        body = md_text if md_text.endswith("\n") else (md_text + "\n")
        dest.write_text(body, encoding="utf-8")
        if btn is not None:
            btn.setIcon(QIcon())
            btn.setText("✓")
            QTimer.singleShot(
                1400,
                lambda b=btn, ic=orig_icon: (b.setText(""), b.setIcon(ic) if ic is not None else None),
            )
        return dest

    def _build_download_file_card(self, file_path: str, parent: QWidget) -> QFrame:
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        fg = pal.get("text", "#ECEEF2")
        muted = pal.get("muted", "#8E929E")
        accent = pal.get("accent", "#2E8BFF")
        pill_bg = pal.get("pill_bg", "#23252E") if is_dark else "#F4F6FA"
        border = pal.get("border", "#30333F") if is_dark else "#DCE1EA"
        p = Path(file_path).expanduser()

        card = QFrame(parent)
        card.setObjectName("CopilotDownloadCard")
        card.setStyleSheet(
            f"QFrame#CopilotDownloadCard {{ background: {pill_bg}; "
            f"border: 1px solid {border}; border-radius: 8px; }}"
        )
        clay = QHBoxLayout(card)
        clay.setContentsMargins(10, 6, 8, 6)
        clay.setSpacing(8)

        lbl_ic = QLabel(card)
        lbl_ic.setPixmap(make_download_icon(accent, 14).pixmap(QSize(14, 14)))
        lbl_ic.setStyleSheet("background: transparent; border: none;")
        clay.addWidget(lbl_ic, 0)

        meta_col = QVBoxLayout()
        meta_col.setContentsMargins(0, 0, 0, 0)
        meta_col.setSpacing(1)
        lbl_name = QLabel(p.name, card)
        lbl_name.setToolTip(str(p))
        lbl_name.setStyleSheet(
            f"background: transparent; border: none; color: {fg}; "
            f"font-family: {MONO_FONT_FAMILY}; font-size: 11px; font-weight: 600;"
        )
        meta_col.addWidget(lbl_name)
        sz = self._fmt_file_size(p)
        sub_txt = sz if sz else ("Файл создан" if self._ru() else "Generated file")
        lbl_sub = QLabel(sub_txt, card)
        lbl_sub.setStyleSheet(
            f"background: transparent; border: none; color: {muted}; font-size: 10px;"
        )
        meta_col.addWidget(lbl_sub)
        clay.addLayout(meta_col, 1)

        btn_style = (
            f"QPushButton {{ background: transparent; border: 1px solid {border}; "
            f"border-radius: 6px; color: {fg}; font-size: 11px; font-weight: 500; "
            "padding: 3px 8px; } "
            f"QPushButton:hover {{ border-color: {accent}; color: {accent}; }}"
        )
        btn_save = QPushButton("Скачать…" if self._ru() else "Save As…", card)
        btn_save.setObjectName("CopilotDownloadSaveBtn")
        btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save.setStyleSheet(btn_style)
        btn_save.setEnabled(p.is_file())
        btn_save.clicked.connect(lambda _=False, src=p, b=btn_save: self._save_file_as_dialog(src, b))
        clay.addWidget(btn_save, 0)

        btn_open = QPushButton("Открыть" if self._ru() else "Open", card)
        btn_open.setObjectName("CopilotDownloadOpenBtn")
        btn_open.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_open.setStyleSheet(btn_style)
        btn_open.setEnabled(p.is_file())
        btn_open.clicked.connect(
            lambda _=False, src=p: QDesktopServices.openUrl(QUrl.fromLocalFile(str(src)))
        )
        clay.addWidget(btn_open, 0)
        return card

    def _add_assistant_reply(
        self,
        text: str,
        *,
        mutated_tools: list[str] | None = None,
        download_files: list[str] | None = None,
        iso_ts: str | None = None,
    ):
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        muted = pal.get("muted", "#8E929E")
        fg = pal.get("text", "#ECEEF2")
        border = pal.get("border", "#30333F") if is_dark else "#E2E6EE"
        sync_fg = pal.get("sync_fg", "#6EE78F")

        wrap = QWidget(self._chat_inner)
        wrap.setStyleSheet("background: transparent;")
        wlay = QVBoxLayout(wrap)
        wlay.setContentsMargins(0, 0, 10, 4)
        wlay.setSpacing(6)

        browser = _AutoTextBrowser(_markdown_to_html(text, pal), wrap)
        wlay.addWidget(browser)

        if mutated_tools:
            unique_tools = list(dict.fromkeys(mutated_tools))
            n_ed = len(mutated_tools)
            chg_bar = QFrame(wrap)
            chg_bar.setMinimumHeight(28)
            chg_bar.setStyleSheet(
                f"QFrame {{ background: transparent; border: 1px solid {border}; border-radius: 8px; }}"
            )
            clay = QHBoxLayout(chg_bar)
            clay.setContentsMargins(10, 6, 10, 6)
            clay.setSpacing(8)
            ed_txt = (
                f"Изменений фильтра: {n_ed}"
                if self._ru()
                else ("1 filter update" if n_ed == 1 else f"{n_ed} filter updates")
            )
            lbl_ed = QLabel(ed_txt, chg_bar)
            lbl_ed.setStyleSheet(
                f"background: transparent; border: none; color: {fg}; font-size: 11px; font-weight: 600;"
            )
            clay.addWidget(lbl_ed, 0, Qt.AlignmentFlag.AlignTop)
            lbl_tags = QLabel(" · ".join(unique_tools[:3]), chg_bar)
            lbl_tags.setWordWrap(True)
            lbl_tags.setStyleSheet(
                f"background: transparent; border: none; color: {sync_fg}; "
                f"font-family: {MONO_FONT_FAMILY}; font-size: 10.5px;"
            )
            clay.addWidget(lbl_tags, 1)
            wlay.addWidget(chg_bar)

        if download_files:
            for dl_path in list(dict.fromkeys(download_files)):
                wlay.addWidget(self._build_download_file_card(dl_path, wrap))

        foot = QHBoxLayout()
        foot.setContentsMargins(0, 0, 0, 0)
        foot.setSpacing(6)

        copy_ic = make_copy_icon(muted, 13)
        btn_copy = QPushButton("", wrap)
        btn_copy.setIconSize(QSize(13, 13))
        btn_copy.setIcon(copy_ic)
        btn_copy.setFlat(True)
        btn_copy.setFixedSize(22, 20)
        btn_copy.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_copy.setToolTip("Копировать ответ" if self._ru() else "Copy response")
        btn_copy.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {muted}; "
            f"font-size: 11px; padding: 0px; }} QPushButton:hover {{ color: {fg}; }}"
        )

        def _copy_reply(_=False, b=btn_copy, ic=copy_ic, payload=text):
            cb = QApplication.clipboard()
            if cb is not None:
                cb.setText(payload)
            b.setIcon(QIcon())
            b.setText("✓")

            def _restore():
                b.setText("")
                b.setIcon(ic)

            QTimer.singleShot(1400, _restore)

        btn_copy.clicked.connect(_copy_reply)
        foot.addWidget(btn_copy, 0)

        dl_ic = make_download_icon(muted, 13)
        btn_save_md = QPushButton("", wrap)
        btn_save_md.setObjectName("CopilotReplySaveMdBtn")
        btn_save_md.setIconSize(QSize(13, 13))
        btn_save_md.setIcon(dl_ic)
        btn_save_md.setFlat(True)
        btn_save_md.setFixedSize(22, 20)
        btn_save_md.setCursor(Qt.CursorShape.PointingHandCursor)
        btn_save_md.setToolTip(
            "Скачать ответ как .md" if self._ru() else "Save response as .md"
        )
        btn_save_md.setStyleSheet(
            f"QPushButton {{ background: transparent; border: none; color: {muted}; "
            f"font-size: 11px; padding: 0px; }} QPushButton:hover {{ color: {fg}; }}"
        )
        btn_save_md.clicked.connect(
            lambda _=False, payload=text, b=btn_save_md, ic=dl_ic: self._save_reply_markdown_dialog(
                payload, b, ic
            )
        )
        foot.addWidget(btn_save_md, 0)

        rel = _fmt_relative_ts(iso_ts, ru=self._ru())
        if rel:
            lbl_ts = QLabel(rel, wrap)
            lbl_ts.setStyleSheet(
                f"background: transparent; border: none; color: {muted}; font-size: 10.5px;"
            )
            foot.addWidget(lbl_ts, 0)

        foot.addStretch(1)
        wlay.addLayout(foot)
        self._add_card(wrap)

    def _add_ask_user_card(self, payload: dict[str, Any], owner_msg: dict[str, Any]) -> None:
        card = _AskUserCardWidget(payload, pal=self._palette, ru=self._ru(), parent=self._chat_inner)

        def _on_submitted(answer_text: str, msg_ref: dict[str, Any] = owner_msg) -> None:
            msg_ref["_ask_card_answered"] = True
            if self._current_thread is not None:
                with contextlib.suppress(Exception):
                    self.thread_store.save_thread(self._current_thread)
            self.send_message(answer_text)

        card.submitted.connect(_on_submitted)
        self._active_ask_card = card
        self._add_card(card)

    def _add_answered_ask_badge(self, payload: dict[str, Any]) -> None:
        muted = self._palette.get("muted", "#8E929E")
        title = str(payload.get("title") or "").strip()
        base = "Выбор отправлен" if self._ru() else "Selection submitted"
        txt = f"✓ {title} · {base}" if title else f"✓ {base}"
        lbl = QLabel(txt, self._chat_inner)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            f"background: transparent; border: none; color: {muted}; font-size: 11px; padding: 1px 2px;"
        )
        self._add_card(lbl)

    def _add_max_steps_card(self, steps_limit: int) -> None:
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        card_bg = pal.get("card_bg", "#1C1E24") if is_dark else "#F8F9FC"
        border = pal.get("border", "#30333F") if is_dark else "#D6DAE2"
        fg = pal.get("text", "#ECEEF2")
        accent = pal.get("accent", "#2E8BFF")
        accent_hov = pal.get("accent_hover", "#52A0FF")

        card = QFrame(self._chat_inner)
        card.setObjectName("CopilotContinueCard")
        card.setStyleSheet(
            f"QFrame#CopilotContinueCard {{ background-color: {card_bg}; "
            f"border: 1px solid {border}; border-radius: 10px; }}"
        )
        lay = QHBoxLayout(card)
        lay.setContentsMargins(11, 8, 10, 8)
        lay.setSpacing(8)

        msg = (
            f"Достигнут лимит шагов ({steps_limit})."
            if self._ru()
            else f"Reached step limit ({steps_limit} steps)."
        )
        lbl = QLabel(msg, card)
        lbl.setWordWrap(True)
        lbl.setStyleSheet(
            f"background: transparent; border: none; color: {fg}; font-size: 11.5px; font-weight: 500;"
        )
        lay.addWidget(lbl, 1)

        btn_txt = f"Продолжить (+{steps_limit})" if self._ru() else f"Continue (+{steps_limit} steps)"
        btn = QPushButton(btn_txt, card)
        btn.setFixedHeight(26)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setStyleSheet(
            f"QPushButton {{ background: {accent}; color: {pal.get('accent_fg', '#FFFFFF')}; "
            "border: none; border-radius: 7px; padding: 2px 11px; font-size: 11px; font-weight: 600; } "
            f"QPushButton:hover {{ background: {accent_hov}; }}"
        )
        cont_prompt = (
            "Продолжай с того места, где остановился, и заверши задачу."
            if self._ru()
            else "Continue from where you left off and finish the task."
        )
        btn.clicked.connect(lambda _=False, p=cont_prompt: self.send_message(p))
        lay.addWidget(btn, 0)
        self._add_card(card)

    def _add_error_card(self, error_text: str):
        pal = self._palette
        fg = pal.get("err_color", "#FF5A52")
        is_dark = bool(pal.get("is_dark", True))
        bg = "rgba(255, 90, 82, 0.12)" if is_dark else "rgba(215, 0, 21, 0.08)"
        lbl = QLabel(f"⚠ {error_text}", self._chat_inner)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {fg}; "
            f"border: 1px solid {fg}; border-radius: 9px; padding: 7px 10px; font-size: 11.5px; }}"
        )
        self._add_card(lbl)

    def _make_info_badge(self, text: str, parent: QWidget) -> QLabel:
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        bg = pal.get("pill_bg", "#23252E") if is_dark else "#F1F3F7"
        bd = pal.get("border", "#30333F") if is_dark else "#D8DCE5"
        fg = pal.get("text", "#ECEEF2")
        lbl = QLabel(text, parent)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lbl.setStyleSheet(
            f"QLabel {{ background-color: {bg}; color: {fg}; "
            f"border: 1px solid {bd}; border-radius: 9px; padding: 6px 10px; font-size: 11.5px; }}"
        )
        return lbl

    def _add_info_card(self, text: str) -> None:
        self._add_card(self._make_info_badge(text, self._chat_inner))

    def _add_compacted_card(self, msg: dict[str, Any]) -> None:
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        bg = pal.get("pill_bg", "#23252E") if is_dark else "#F3F5FA"
        bd = pal.get("hairline", "#23252E") if is_dark else "#DFE3EC"
        muted = pal.get("muted", "#8E929E")
        fg = pal.get("text", "#ECEEF2")
        n_msgs = int(msg.get("_compacted_count") or 0)
        b_tok = int(msg.get("_tokens_before") or 0)
        a_tok = int(msg.get("_tokens_after") or 0)
        is_auto = bool(msg.get("_auto_compacted"))
        body = str(msg.get("_summary_body") or msg.get("content") or "").strip()

        if self._ru():
            prefix = "Автосжатие контекста" if is_auto else "Контекст сжат"
            meta = f"{n_msgs} сообщ." if n_msgs else ""
        else:
            prefix = "Auto-compacted context" if is_auto else "Context compacted"
            meta = f"{n_msgs} msgs" if n_msgs else ""
        tok_part = (
            f"{format_token_count(b_tok)} → {format_token_count(a_tok)}"
            if (b_tok > 0 and a_tok > 0)
            else ""
        )
        hdr_text = " · ".join(p for p in (prefix, meta, tok_part) if p)

        box = QFrame(self._chat_inner)
        box.setStyleSheet(f"QFrame {{ background-color: {bg}; border: 1px solid {bd}; border-radius: 9px; }}")
        blay = QVBoxLayout(box)
        blay.setContentsMargins(9, 5, 9, 6)
        blay.setSpacing(4)

        hdr_row = _ClickableHeader(box)
        hdr_row.setCursor(Qt.CursorShape.PointingHandCursor)
        hdr_row.setStyleSheet("background: transparent; border: none;")
        hlay = QHBoxLayout(hdr_row)
        hlay.setContentsMargins(0, 1, 0, 1)
        hlay.setSpacing(6)
        hdr_lbl = QLabel(f"⇄  {hdr_text}", hdr_row)
        hdr_lbl.setStyleSheet(
            f"background: transparent; border: none; color: {muted}; font-size: 11px; font-weight: 600;"
        )
        hlay.addWidget(hdr_lbl, 0)
        accent = str(pal.get("accent", "#2E8BFF"))
        hdr_chev = QLabel(hdr_row)
        hdr_chev.setFixedSize(12, 12)
        hdr_chev.setAlignment(Qt.AlignmentFlag.AlignCenter)
        hdr_chev.setStyleSheet("background: transparent; border: none;")
        hdr_chev.setPixmap(make_disclosure_pixmap(False, color=muted, size=11))
        hlay.addWidget(hdr_chev, 0, Qt.AlignmentFlag.AlignVCenter)
        hlay.addStretch(1)
        blay.addWidget(hdr_row)

        detail = QLabel(body, box)
        detail.setWordWrap(True)
        detail.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        detail.setStyleSheet(
            f"QLabel {{ background: transparent; border: none; color: {fg}; font-size: 11px; padding: 2px; }}"
        )
        detail.setVisible(False)
        blay.addWidget(detail)

        def _toggle() -> None:
            vis = not detail.isVisible()
            detail.setVisible(vis)
            hdr_chev.setPixmap(make_disclosure_pixmap(vis, color=accent if vis else muted, size=11))

        hdr_row.clicked.connect(_toggle)
        self._add_card(box)

    def current_context_usage(self) -> ContextUsage:
        if self._live_usage is not None:
            return self._live_usage
        ep = self._parsed.resolve_model(self._active_model)
        ctx_limit = int(ep.context_limit) if ep is not None else 32768
        msgs = self._current_thread.messages if self._current_thread else []
        rep_prompt = (
            int(self._current_thread.last_prompt_tokens)
            if self._current_thread and msgs
            else 0
        )
        sys_txt = build_system_prompt(
            active_project_path=self._active_project_path,
            active_summary=self._active_summary,
            lang=self._lang,
            interactive_ask=True,
            interactive_tools=True,
        )
        return compute_context_usage(
            msgs,
            context_limit=ctx_limit,
            system_prompt=sys_txt,
            tool_schemas=OPENAI_TOOL_SCHEMAS,
            reported_prompt_tokens=rep_prompt,
            threshold=AUTO_COMPACT_THRESHOLD,
        )

    def _sync_context_usage_ui(self) -> None:
        if not hasattr(self, "btn_context_usage"):
            return
        usage = self.current_context_usage()
        pal = self._palette
        is_dark = bool(pal.get("is_dark", True))
        muted = str(pal.get("muted", "#8E929E"))
        track = str(pal.get("border", "#30333F" if is_dark else "#D2D7E2"))
        if usage.ratio >= AUTO_COMPACT_THRESHOLD:
            fill = str(pal.get("err_color", "#FF5A52"))
            txt_col = fill
        elif usage.ratio >= 0.65:
            fill = str(pal.get("warn_fg", "#FFD60A"))
            txt_col = fill
        else:
            fill = str(pal.get("accent", "#2E8BFF"))
            txt_col = muted

        pct_str = f"{round(usage.percent)}%" if usage.percent >= 1.0 else (
            "<1%" if usage.used_tokens > 0 else "0%"
        )
        used_str = format_token_count(usage.used_tokens)
        self.btn_context_usage.setIcon(make_context_ring_icon(usage.ratio, track, fill, size=13))
        self.btn_context_usage.setText(f"{used_str} · {pct_str}")
        self.btn_context_usage.setStyleSheet(
            f"QPushButton#CopilotContextMeter {{ background: transparent; "
            f"color: {txt_col}; border: none; border-radius: 8px; "
            "padding: 2px 6px; font-size: 10.5px; font-weight: 600; }"
        )
        exact_note = (
            ("точно от сервера" if usage.is_exact else "оценка")
            if self._ru()
            else ("server exact" if usage.is_exact else "estimated")
        )
        comp_n = int(self._current_thread.compactions) if self._current_thread else 0
        chat_s = format_token_count(usage.chat_tokens)
        over_s = format_token_count(usage.overhead_tokens)
        if self._ru():
            tip = (
                f"Контекст: {usage.used_tokens:,} / {usage.context_limit:,} токенов "
                f"({usage.percent:.1f}%, {exact_note})\n"
                f"Диалог: {chat_s} · Система и инструменты: {over_s}\n"
                f"Автосжатие при {int(usage.auto_threshold * 100)}% · "
                "Используйте /compact для ручного сжатия"
            )
            if comp_n:
                tip += f"\nСжатий в диалоге: {comp_n}"
        else:
            tip = (
                f"Context used: {usage.used_tokens:,} / {usage.context_limit:,} tokens "
                f"({usage.percent:.1f}%, {exact_note})\n"
                f"Chat: {chat_s} · System & tools: {over_s}\n"
                f"Auto-compacts at {int(usage.auto_threshold * 100)}% · "
                "Use /compact to summarize manually"
            )
            if comp_n:
                tip += f"\nCompactions in thread: {comp_n}"
        self.btn_context_usage.setToolTip(tip)

    def _toggle_slash_palette(self) -> None:
        if self.slash_palette.isVisible():
            self._slash_pinned_open = False
            self.slash_palette.setVisible(False)
            return
        self._slash_pinned_open = True
        self.slash_palette.set_commands(filter_slash_commands(""))
        self.input_edit.setFocus()

    def _hide_slash_palette(self) -> None:
        self._slash_pinned_open = False
        if hasattr(self, "slash_palette"):
            self.slash_palette.setVisible(False)

    def _on_input_text_changed(self) -> None:
        txt = self.input_edit.toPlainText()
        if txt.startswith("/") and "\n" not in txt and " " not in txt:
            self.slash_palette.set_commands(filter_slash_commands(txt[1:]))
        elif not self._slash_pinned_open:
            self.slash_palette.setVisible(False)

    def _on_slash_command_picked(self, name: str, *, autocomplete_only: bool = False) -> None:
        self._hide_slash_palette()
        spec, _, _ = parse_slash_command(f"/{name}")
        if spec is None:
            return
        if autocomplete_only:
            self.input_edit.setPlainText(f"/{spec.name} ")
            self.input_edit.setFocus()
            cur = self.input_edit.textCursor()
            cur.movePosition(cur.MoveOperation.End)
            self.input_edit.setTextCursor(cur)
            return
        self.input_edit.clear()
        self.send_message(f"/{spec.name}")

    def _extract_active_freq_hz(self) -> float | None:
        if self._active_project_path:
            p = Path(self._active_project_path)
            if p.is_file():
                with contextlib.suppress(Exception):
                    raw = json.loads(p.read_text(encoding="utf-8"))
                    f = float(((raw.get("params") or {}).get("cutoff_hz")) or 0.0)
                    if f > 0.0:
                        return f
        m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(GHz|MHz|kHz|Hz)", self._active_summary or "", re.I)
        if m:
            mult = {"ghz": 1e9, "mhz": 1e6, "khz": 1e3, "hz": 1.0}.get(m.group(2).lower(), 1.0)
            with contextlib.suppress(ValueError):
                return float(m.group(1)) * mult
        return None

    def execute_slash_command(
        self, spec: SlashCommandSpec, args: str = "", *, raw_name: str = ""
    ) -> bool:
        self._hide_slash_palette()
        self.input_edit.clear()
        cmd = spec.name

        if cmd == "new":
            self.new_thread()
            return True
        if cmd == "undo":
            return self.undo_last_turn()
        if cmd == "compact":
            return self.compact_current_thread(focus=args)
        if cmd == "fork":
            return self.fork_current_thread() is not None
        if cmd == "export":
            return self.export_current_thread(dest_path=args or None) is not None
        if cmd == "cd":
            if args.strip():
                dest = Path(args.strip()).expanduser()
                with contextlib.suppress(OSError):
                    dest.mkdir(parents=True, exist_ok=True)
                if self._current_thread is not None:
                    self._current_thread.artifacts_dir = str(dest)
                    with contextlib.suppress(Exception):
                        self.thread_store.save_thread(self._current_thread)
                self._sync_workspace_label()
                self._add_info_card(
                    f"📁 Папка сессии: {dest}" if self._ru() else f"📁 Session folder: {dest}"
                )
            else:
                self._pick_thread_folder()
            return True
        if cmd == "open":
            if args.strip():
                target = Path(args.strip()).expanduser()
                if not target.exists():
                    self._add_error_card(
                        f"Файл не найден: {target}" if self._ru() else f"File not found: {target}"
                    )
                    return False
                if target.is_dir():
                    self.attach_folder(str(target))
                else:
                    self.attach_file(str(target))
                    if target.suffix.lower() in (".json", ".ftr", ".tfr"):
                        self.document_mutated.emit(str(target), f"Opened {target.name}")
                self._add_info_card(
                    f"📎 Открыто/прикреплено: {target.name}"
                    if self._ru()
                    else f"📎 Opened / attached: {target.name}"
                )
            else:
                self._on_add_context_action("files")
            return True
        if cmd == "model":
            q = args.strip().lower()
            if q:
                hit = next(
                    (
                        m
                        for m in self._parsed.models
                        if q in m.key.lower() or q in m.model_name.lower() or q in m.model_id.lower()
                    ),
                    None,
                )
                if hit is not None:
                    self._select_model(hit.key)
                    self._add_info_card(
                        f"Модель переключена: {hit.display_label}"
                        if self._ru()
                        else f"Model switched to {hit.display_label}"
                    )
                    return True
            self._open_model_popup()
            return True
        if cmd == "settings":
            self.open_settings_requested.emit()
            return True
        if cmd == "clear":
            return self.clear_current_thread()
        return False

    def undo_last_turn(self) -> bool:
        if not self._current_thread or not self._current_thread.messages:
            self._add_info_card("Нечего отменять." if self._ru() else "Nothing to undo.")
            return False
        msgs = self._current_thread.messages
        last_u = -1
        for i in range(len(msgs) - 1, -1, -1):
            if msgs[i].get("role") == "user" and not msgs[i].get("_compacted"):
                last_u = i
                break
        if last_u < 0:
            self._current_thread.messages.pop()
        else:
            del self._current_thread.messages[last_u:]
        self._current_thread.last_prompt_tokens = 0
        self._current_thread.updated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with contextlib.suppress(Exception):
            self.thread_store.save_thread(self._current_thread)
        self._live_usage = None
        self._sync_context_usage_ui()
        self._render_thread()
        return True

    def fork_current_thread(self) -> ChatThread | None:
        src = self._current_thread
        if src is None:
            return self.new_thread()
        base_title = src.title or "New Chat"
        fork_title = f"{base_title} (fork)"[:44]
        forked = self.thread_store.create_thread(
            title=fork_title, model_key=self._active_model or src.model_key
        )
        forked.messages = [dict(m) for m in src.messages]
        forked.last_prompt_tokens = int(src.last_prompt_tokens)
        forked.last_total_tokens = int(src.last_total_tokens)
        forked.compactions = int(src.compactions)
        with contextlib.suppress(Exception):
            self.thread_store.save_thread(forked)
        self._current_thread = forked
        self._refresh_threads(select_id=forked.id)
        self._render_thread()
        self._add_info_card(
            f"⑂ Создана ветка диалога: {forked.title}"
            if self._ru()
            else f"⑂ Forked into new session: {forked.title}"
        )
        return forked

    def export_thread_markdown(
        self,
        *,
        thread_id: str | None = None,
        dest_path: str | Path | None = None,
    ) -> Path | None:
        """Export a conversation thread as a downloadable Markdown (.md) file."""
        thread = (
            self.thread_store.load_thread(thread_id)
            if thread_id
            else self._current_thread
        )
        if thread is None:
            return None
        folder = thread_artifacts_dir(thread, self._workspace_dir, create=True)
        slug = sanitize_english_folder_segment(thread.title or "dialog", max_len=32)
        default_file = folder / f"{slug}_{thread.id[:8]}.md"
        if dest_path is None:
            dlg_title = (
                "Экспортировать диалог в Markdown"
                if self._ru()
                else "Export Conversation as Markdown"
            )
            chosen, _ = QFileDialog.getSaveFileName(
                self,
                dlg_title,
                str(default_file),
                "Markdown (*.md);;All files (*)",
            )
            if not chosen:
                return None
            out = Path(chosen)
        else:
            out = Path(str(dest_path).strip()).expanduser()
            if not out.is_absolute():
                out = folder / out
        if not out.suffix:
            out = out.with_suffix(".md")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(format_thread_markdown(thread, app_name="FilterBench"), encoding="utf-8")
        if self._current_thread is not None and thread.id == self._current_thread.id:
            self._add_card(self._build_download_file_card(str(out), self._chat_inner))
        return out

    def export_current_thread(self, dest_path: str | None = None) -> Path | None:
        thread = self._current_thread
        if thread is None:
            return None
        if dest_path and dest_path.strip():
            out = Path(dest_path.strip()).expanduser()
            if not out.is_absolute():
                out = self.current_thread_artifacts_dir(create=True) / out
        else:
            folder = self.current_thread_artifacts_dir(create=True)
            out = folder / f"dialog_{thread.id[:8]}.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.suffix.lower() == ".json":
            payload = thread.to_dict()
            payload["context_usage"] = {
                "used_tokens": self.current_context_usage().used_tokens,
                "context_limit": self.current_context_usage().context_limit,
                "percent": round(self.current_context_usage().percent, 2),
            }
            out.write_text(
                json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
            )
        else:
            if not out.suffix:
                out = out.with_suffix(".md")
            out.write_text(
                format_thread_markdown(thread, app_name="FilterBench"), encoding="utf-8"
            )
        self._add_card(self._build_download_file_card(str(out), self._chat_inner))
        return out

    def clear_current_thread(self) -> bool:
        if not self._current_thread:
            return False
        self._current_thread.messages.clear()
        self._current_thread.last_prompt_tokens = 0
        self._current_thread.last_total_tokens = 0
        self._current_thread.compactions = 0
        self._current_thread.updated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with contextlib.suppress(Exception):
            self.thread_store.save_thread(self._current_thread)
        self._live_usage = None
        self._sync_context_usage_ui()
        self._render_thread()
        return True

    def _show_compact_notice(self, text: str) -> None:
        self.status_lbl.setText(text)
        self.status_lbl.setVisible(True)
        QTimer.singleShot(4500, lambda: self.status_lbl.setVisible(False))

    def _effective_compact_request_fn(self, endpoint):
        if self._request_fn is not None:
            return self._request_fn
        if endpoint is None:
            return None
        scope = classify_endpoint_scope(endpoint.base_url)
        mode = self._permissions.get(scope, "ask")
        if mode == "auto" or (scope, endpoint.base_url) in self._session_grants:
            return chat_completion_request
        return None

    def compact_current_thread(self, *, focus: str = "", synchronous: bool = False) -> bool:
        if self._busy or not self._current_thread:
            return False
        msgs = list(self._current_thread.messages)
        if len(msgs) == 1 and msgs[0].get("_compacted"):
            self._show_compact_notice(
                "Уже сжато в одну сводку." if self._ru() else "Already compacted to a single summary."
            )
            return False
        if len(msgs) < 2:
            self._show_compact_notice(
                "Недостаточно сообщений для сжатия контекста."
                if self._ru()
                else "Not enough messages yet to compact context."
            )
            return False

        endpoint = self._parsed.resolve_model(self._active_model)
        eff_req_fn = self._effective_compact_request_fn(endpoint)
        if synchronous:
            res = compact_thread_messages(
                msgs, endpoint=endpoint, request_fn=eff_req_fn, focus=focus, lang=self._lang, auto=False
            )
            self._apply_compaction_result(res)
            return res.compacted

        self._busy = True
        self.btn_send.setEnabled(False)
        self._set_live_activity("Сжатие контекста…" if self._ru() else "Compacting context…")
        self._compact_worker = _CompactWorker(
            messages=msgs, endpoint=endpoint, request_fn=eff_req_fn, focus=focus, lang=self._lang, parent=self
        )
        self._compact_worker.compact_finished.connect(self._on_compact_finished)
        self._compact_worker.start()
        return True

    def _apply_compaction_result(self, res: CompactionResult) -> None:
        if not self._current_thread:
            return
        if not res.compacted:
            fallback = "Диалог уже компактен." if self._ru() else "Session is already compact."
            self._show_compact_notice(res.note or fallback)
            return
        self._current_thread.messages = list(res.messages)
        self._current_thread.last_prompt_tokens = 0
        self._current_thread.compactions = int(self._current_thread.compactions) + 1
        self._current_thread.updated_at = datetime.now(UTC).isoformat().replace("+00:00", "Z")
        with contextlib.suppress(Exception):
            self.thread_store.save_thread(self._current_thread)
        self._live_usage = None
        self._sync_context_usage_ui()
        self._render_thread()
        span = f"{format_token_count(res.before_tokens)} → {format_token_count(res.after_tokens)}"
        via = (
            ("моделью" if res.used_llm else "локально")
            if self._ru()
            else ("via model" if res.used_llm else "locally")
        )
        self._show_compact_notice(
            f"✓ Сжато {res.summarized_count} сообщ. ({span}, {via})"
            if self._ru()
            else f"✓ Compacted {res.summarized_count} msgs ({span}, {via})"
        )

    def _on_compact_finished(self, res: object) -> None:
        self._busy = False
        self.btn_send.setEnabled(True)
        self._set_live_activity(None)
        if isinstance(res, CompactionResult):
            self._apply_compaction_result(res)
        if self._compact_worker is not None:
            self._compact_worker.deleteLater()
            self._compact_worker = None

    def _input_key_press(self, event):
        key = event.key()
        if self.slash_palette.isVisible():
            if key == Qt.Key.Key_Up:
                event.accept()
                self.slash_palette.move_selection(-1)
                return
            if key == Qt.Key.Key_Down:
                event.accept()
                self.slash_palette.move_selection(1)
                return
            if key == Qt.Key.Key_Escape:
                event.accept()
                self._hide_slash_palette()
                return
            if key == Qt.Key.Key_Tab:
                sel = self.slash_palette.selected_command()
                if sel is not None:
                    event.accept()
                    self._on_slash_command_picked(sel.name, autocomplete_only=True)
                    return
            if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
                event.modifiers() & Qt.KeyboardModifier.ShiftModifier
            ):
                txt = self.input_edit.toPlainText().strip()
                sel = self.slash_palette.selected_command()
                if sel is not None and " " not in txt:
                    event.accept()
                    self._on_slash_command_picked(sel.name)
                    return
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and not (
            event.modifiers() & Qt.KeyboardModifier.ShiftModifier
        ):
            event.accept()
            self.send_message()
        else:
            QPlainTextEdit.keyPressEvent(self.input_edit, event)

    def apply_config(
        self,
        opencode_json: str,
        active_model: str = "",
        max_steps: int = 32,
        reasoning_effort: str | None = None,
    ) -> None:
        self._max_steps = max_steps
        if reasoning_effort is not None:
            self._reasoning_effort = normalize_ai_effort(reasoning_effort)
        raw_cfg = (opencode_json or "").strip()
        if not raw_cfg:
            self._parsed = ParsedOpenCodeConfig()
            self._active_model = ""
        else:
            self._parsed = parse_opencode_config(raw_cfg)
            target = active_model or self._active_model or self._parsed.default_model
            ep = self._parsed.resolve_model(target) or (
                self._parsed.models[0] if self._parsed.models else None
            )
            if ep is not None:
                self._active_model = ep.key
            elif active_model:
                self._active_model = active_model
            else:
                self._active_model = ""
        self._live_usage = None
        self._sync_model_picker_label()
        self._update_context_lbl()
        self._sync_context_usage_ui()
        self._update_composer_responsive_layout()

    def set_active_context(self, summary: str) -> None:
        self._active_summary = summary or ""
        self._update_context_lbl()

    def send_message(self, text: str | None = None) -> bool:
        if self._busy:
            return False
        raw_prompt = (text if text is not None else self.input_edit.toPlainText()).strip()
        self._hide_slash_palette()
        if not raw_prompt and not self._attachments:
            return False

        expanded_workflow_prompt: str | None = None
        if raw_prompt.startswith("/"):
            spec, raw_cmd, cmd_args = parse_slash_command(raw_prompt)
            if spec is None:
                self.input_edit.clear()
                self._add_info_card(
                    f"Неизвестная команда `/{raw_cmd}` — введите `/` для списка команд."
                    if self._ru()
                    else f"Unknown command `/{raw_cmd}` — type `/` to list commands."
                )
                return False
            if not spec.sends_to_llm:
                return self.execute_slash_command(spec, cmd_args, raw_name=raw_cmd)
            if self._project_provider:
                with contextlib.suppress(Exception):
                    p_path, p_sum = self._project_provider()
                    self._active_project_path = p_path
                    if p_sum:
                        self._active_summary = p_sum
                        self._update_context_lbl()
            expanded_workflow_prompt = expand_workflow_command(
                spec,
                cmd_args,
                active_project_path=self._active_project_path,
                active_freq_hz=self._extract_active_freq_hz(),
                raw_name=raw_cmd,
            )

        endpoint = self._parsed.resolve_model(self._active_model)
        if endpoint is None:
            self.status_lbl.setVisible(True)
            self.status_lbl.setText(
                "⚠ Добавьте свой локальный сервер или API-ключ в Настройках → ИИ"
                if self._ru()
                else "⚠ Add your own local server or API key in Settings → AI"
            )
            return False
        if not self._current_thread:
            self._current_thread = self.thread_store.create_thread(model_key=self._active_model)
            self._refresh_threads(select_id=self._current_thread.id)

        attached_snapshot = list(self._attachments)
        attached_labels = [a["label"] for a in attached_snapshot]
        att_block = _format_attachments_for_prompt(attached_snapshot)
        body_for_llm = (
            expanded_workflow_prompt if expanded_workflow_prompt is not None else raw_prompt
        )
        full_prompt = f"{att_block}\n\n{body_for_llm}".strip() if att_block else body_for_llm
        display_prompt = raw_prompt or (", ".join(attached_labels) if attached_labels else "")
        artifacts_dir = str(
            self.current_thread_artifacts_dir(create=True, hint_title=display_prompt[:44])
        )
        if self._project_provider:
            try:
                path, summary = self._project_provider()
            except Exception:
                path, summary = None, ""
            self._active_project_path = path
            if summary:
                self._active_summary = summary
                self._update_context_lbl()

        self._last_display_prompt = display_prompt
        self._last_attached_labels = attached_labels
        self.clear_attachments()

        for old_m in self._current_thread.messages:
            if isinstance(old_m, dict) and old_m.get("_ask_card"):
                old_m["_ask_card_answered"] = True
        history = [dict(m) for m in self._current_thread.messages]
        self._busy = True
        self._cancel_flag = False
        self._turn_mutated = False
        self._pending_mutated_doc = None
        self._pending_tool_args.clear()
        self._live_trace_group = None
        self._live_tool_count = 0
        self.btn_stop.setVisible(True)
        self.btn_stop.setEnabled(True)
        self.btn_send.setVisible(False)
        self.btn_send.setEnabled(False)
        self.input_edit.clear()
        self.status_lbl.setVisible(False)
        if not history:
            self._clear_chat()
        self._add_user_card(display_prompt, attachment_labels=attached_labels)
        self._set_live_activity("Thinking…" if not self._ru() else "Думаю…")
        self._worker = _CopilotWorker(
            endpoint=endpoint,
            history=history,
            user_text=full_prompt,
            max_steps=self._max_steps,
            reasoning_effort=self._reasoning_effort,
            lang=self._lang,
            active_project_path=self._active_project_path,
            active_summary=self._active_summary,
            artifacts_dir=artifacts_dir,
            permission_policy=dict(self._permissions),
            session_grants=self._session_grants,
            request_fn=self._request_fn,
            parent=self,
        )
        self._worker.event_received.connect(self._on_event)
        self._worker.permission_requested.connect(self._on_permission_requested)
        self._worker.turn_finished.connect(self._on_turn_finished)
        self._worker.start()
        return True

    def _on_permission_requested(self, req: dict) -> None:
        self._set_live_activity(
            "Ожидается разрешение пользователя…" if self._ru() else "Waiting for permission…"
        )
        grp = self._ensure_live_trace()
        grp.set_expanded(True)
        card = _PermissionCardWidget(req, pal=self._palette, ru=self._ru(), parent=grp)
        scope = str(req.get("scope") or "")

        def _on_decided(verdict: str, sc: str = scope) -> None:
            if verdict == "allow_always" and sc:
                self._permissions[sc] = "auto"
                self.permissions_changed.emit(dict(self._permissions))
            if self._active_perm_card is card:
                self._active_perm_card = None
            self._set_live_activity("Думаю…" if self._ru() else "Thinking…")
            if self._worker is not None:
                self._worker.resolve_permission(verdict)

        card.decided.connect(_on_decided)
        self._active_perm_card = card
        grp.add_step(card)
        self._scroll_to_bottom()

    def _ensure_live_trace(self) -> _WorkTraceGroupWidget:
        if self._live_trace_group is None:
            hdr = "Выполняется…" if self._ru() else "Working…"
            self._live_trace_group = _WorkTraceGroupWidget(
                hdr, pal=self._palette, expanded=True, parent=self._chat_inner
            )
            self._add_card(self._live_trace_group)
        return self._live_trace_group

    def _on_event(self, event: dict):
        etype = event.get("type")
        if etype == "status":
            txt = str(event.get("text") or "")
            if txt == "cancelled":
                self._set_live_activity("Stopping…" if not self._ru() else "Остановка…")
            elif txt == "compacting context":
                self._set_live_activity(
                    "Автосжатие контекста…" if self._ru() else "Auto-compacting context…"
                )
            elif txt == "requesting model response":
                self._set_live_activity("Thinking…" if not self._ru() else "Запрос к модели…")
            else:
                self._set_live_activity(txt)
        elif etype == "usage":
            used = int(event.get("used_tokens") or 0)
            lim = max(1024, int(event.get("context_limit") or 32768))
            pct = float(event.get("percent") or (100.0 * used / lim))
            self._live_usage = ContextUsage(
                used_tokens=used,
                context_limit=lim,
                ratio=float(used) / float(lim),
                percent=pct,
                is_exact=bool(event.get("exact")),
                needs_compact=(float(used) / float(lim)) >= AUTO_COMPACT_THRESHOLD,
            )
            self._sync_context_usage_ui()
        elif etype == "compacted":
            b_tok = int(event.get("before_tokens") or 0)
            a_tok = int(event.get("after_tokens") or 0)
            n_sum = int(event.get("summarized_count") or 0)
            span = f"{format_token_count(b_tok)} → {format_token_count(a_tok)}"
            note = (
                f"⇄ Автосжатие: {n_sum} сообщ. ({span})"
                if self._ru()
                else f"⇄ Auto-compacted {n_sum} msgs ({span})"
            )
            if self._live_trace_group is not None:
                self._live_trace_group.add_step(
                    self._make_info_badge(note, self._live_trace_group)
                )
                self._scroll_to_bottom()
            else:
                self._add_info_card(note)
        elif etype == "assistant":
            txt = str(event.get("text") or "").strip()
            if txt and event.get("has_tool_calls"):
                grp = self._ensure_live_trace()
                grp.add_step(self._make_narration_label(txt))
                self._scroll_to_bottom()
        elif etype == "tool_call":
            name = str(event.get("name") or "")
            self._pending_tool_args[name] = event.get("arguments")
            self._set_live_activity(
                f"Running {name}…" if not self._ru() else f"Выполняется {name}…"
            )
        elif etype == "tool_result":
            name = str(event.get("name") or "")
            result = event.get("result") or {}
            ok = bool(event.get("ok"))
            args = self._pending_tool_args.pop(name, None)
            grp = self._ensure_live_trace()
            self._live_tool_count += 1
            grp.set_summary(
                f"Выполняется ({self._live_tool_count})…"
                if self._ru()
                else f"Working · {self._live_tool_count} step(s)…"
            )
            grp.add_step(
                _ToolStepWidget(
                    name, result, ok=ok, pal=self._palette, arguments=args, parent=grp
                )
            )
            self._scroll_to_bottom()
            if ok and name in MUTATING_TOOL_NAMES:
                path = _extract_path(result, self._active_project_path or "")
                if path and Path(path).suffix.lower() in (".json", ".ftr", ".tfr"):
                    should_reload = True
                    if self._active_project_path and name != "fb_open_project":
                        with contextlib.suppress(OSError):
                            same_active = (
                                Path(path).expanduser().resolve()
                                == Path(self._active_project_path).expanduser().resolve()
                            )
                            is_scratch_cand = bool(
                                re.match(
                                    r"^(?:cand|tmp|test|compare|diag|alt)[0-9_.-]",
                                    Path(path).name.lower(),
                                )
                            )
                            if not same_active and is_scratch_cand:
                                should_reload = False
                    if should_reload:
                        self._turn_mutated = True
                        desc = f"AI Copilot: {name}"
                        if name == "fb_open_project" or not self._busy:
                            self._pending_mutated_doc = None
                            self.document_mutated.emit(path, desc)
                        else:
                            # Defer intermediate mutations until turn end so
                            # charts never blink/reflash during multi-step sweeps.
                            self._pending_mutated_doc = (path, desc)

    def _on_turn_finished(self, result: object):
        self._busy = False
        self._set_live_activity(None)
        self._live_trace_group = None
        self._live_tool_count = 0
        self.btn_stop.setVisible(False)
        self.btn_stop.setEnabled(False)
        self.btn_send.setVisible(True)
        self.btn_send.setEnabled(True)
        if isinstance(result, CopilotTurnResult) and self._current_thread:
            only_failed_user = bool(
                result.error
                and len(result.new_messages) == 1
                and result.new_messages[0].get("role") == "user"
            )
            if result.compacted_history is not None:
                self._current_thread.messages = [dict(m) for m in result.compacted_history]
                self._current_thread.compactions = int(self._current_thread.compactions) + 1
            if result.new_messages and not only_failed_user:
                now_iso = datetime.now(UTC).isoformat().replace("+00:00", "Z")
                if result.new_messages[0].get("role") == "user":
                    if getattr(self, "_last_display_prompt", ""):
                        result.new_messages[0]["_display_text"] = self._last_display_prompt
                    if getattr(self, "_last_attached_labels", None):
                        result.new_messages[0]["_attachments"] = list(self._last_attached_labels)
                for msg in reversed(result.new_messages):
                    if msg.get("role") == "assistant" and not msg.get("tool_calls"):
                        msg["_duration_s"] = round(float(result.duration_s), 1)
                        msg["_ts"] = now_iso
                        break
                if result.pending_questions and result.new_messages:
                    target_msg = result.new_messages[-1]
                    target_msg["_ask_card"] = dict(result.pending_questions)
                    target_msg["_ask_card_answered"] = False
                    if "_duration_s" not in target_msg:
                        target_msg["_duration_s"] = round(float(result.duration_s), 1)
                    if "_ts" not in target_msg:
                        target_msg["_ts"] = now_iso
                self._current_thread.messages.extend(result.new_messages)
                self._current_thread.updated_at = now_iso
                if result.prompt_tokens > 0:
                    self._current_thread.last_prompt_tokens = int(result.prompt_tokens)
                if result.total_tokens > 0:
                    self._current_thread.last_total_tokens = int(result.total_tokens)
                if self._current_thread.title == "New Chat":
                    base_title = getattr(self, "_last_display_prompt", "") or ""
                    if not base_title:
                        for m in result.new_messages:
                            if m.get("role") == "user" and isinstance(m.get("content"), str):
                                base_title = m["content"]
                                break
                    if base_title:
                        self._current_thread.title = base_title[:44]
                self._current_thread.model_key = self._active_model
                with contextlib.suppress(Exception):
                    self.thread_store.save_thread(self._current_thread)
                self._refresh_threads(select_id=self._current_thread.id)
            elif result.compacted_history is not None:
                with contextlib.suppress(Exception):
                    self.thread_store.save_thread(self._current_thread)
            self._live_usage = None
            self._sync_context_usage_ui()
            self._render_thread()
            if result.max_steps_reached:
                self._add_max_steps_card(self._max_steps)
            elif result.error:
                self._add_error_card(result.error)
            self.status_lbl.setVisible(False)
        if self._worker:
            self._worker.deleteLater()
            self._worker = None
        self._active_perm_card = None
        had_mut = bool(self._turn_mutated)
        self._turn_mutated = False
        pending_mut = self._pending_mutated_doc
        self._pending_mutated_doc = None
        if pending_mut is not None:
            self.document_mutated.emit(pending_mut[0], pending_mut[1])
        self.turn_completed.emit(had_mut)

    def stop_generation(self) -> None:
        self._cancel_flag = True
        if self._active_perm_card is not None:
            self._active_perm_card.choose("cancel")
        if self._worker:
            self._worker._cancel_flag = True
            self._worker.resolve_permission("cancel")

    def new_thread(self) -> ChatThread:
        thread = self.thread_store.create_thread(model_key=self._active_model)
        self._current_thread = thread
        self._live_usage = None
        self._refresh_threads(select_id=thread.id)
        self._render_thread()
        return self._current_thread or thread

    def delete_current_thread(self) -> None:
        if not self._current_thread:
            return
        self._on_delete_thread_by_id(self._current_thread.id)

    def set_lang(self, lang: str) -> None:
        self._lang = "ru" if str(lang).lower().startswith("ru") else "en"
        self.btn_new_thread.setToolTip("Новый диалог" if self._ru() else "New Chat Thread")
        self.btn_add_context.setToolTip(
            "Добавить файлы или контекст" if self._ru() else "Add files or context"
        )
        self.btn_slash_cmds.setToolTip(
            "Команды (введите / в поле ввода)" if self._ru() else "Slash commands (type /)"
        )
        self.input_edit.setPlaceholderText(
            "Спросите о фильтре или введите / для команд…"
            if self._ru()
            else "Ask about this filter or type / for commands…"
        )
        self.btn_send.setText("")
        self.btn_send.setToolTip("Отправить (Enter)" if self._ru() else "Send (Enter)")
        self.btn_stop.setText("")
        self.btn_stop.setToolTip("Остановить генерацию" if self._ru() else "Stop generation")
        self.composer_resize_handle.setToolTip(
            "Потяните вверх/вниз для изменения высоты поля ввода (двойной клик — сброс)"
            if self._ru()
            else "Drag up/down to resize input height (double-click to reset)"
        )
        self.slash_palette.set_theme(self._palette, self._lang)
        self._sync_thread_picker_label()
        self._sync_model_picker_label()
        self._sync_workspace_label()
        self._update_context_lbl()
        self._sync_context_usage_ui()
        self._update_composer_responsive_layout()
        self._render_thread()

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._palette = palette or DARK_PALETTE
        self._apply_chrome_styles()
        self._sync_thread_picker_label()
        self._sync_model_picker_label()
        self._sync_workspace_label()
        self._update_context_lbl()
        self._sync_context_usage_ui()
        self._update_composer_responsive_layout()
        self._render_attachments()
        self._render_thread()
        self.update()
