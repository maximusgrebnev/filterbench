"""UI-agnostic circuit schematic layout IR and standalone SVG exporter.

Translates FilterBench's verified network models (:class:`~filterbench.lc.LCLadder`,
:class:`~filterbench.singly_terminated.STLadder`,
:class:`~filterbench.singly_terminated.STBandLadder`, and
:class:`~filterbench.active_cascade.ActiveCascade`) into a deterministic 2-D
vector intermediate representation (:class:`SchematicDocument`).

Both the PySide6 :class:`~filterbench.ui.schematic_widget.SchematicWidget`
(via ``QPainter``) and standalone headless vector exports (:func:`to_svg`)
render directly from :class:`SchematicDocument`, keeping layout math pure
Python and thoroughly unit-testable without Qt.
"""
from __future__ import annotations

import html
import math
from dataclasses import dataclass, field

__all__ = [
    "Wire",
    "Junction",
    "Symbol",
    "Annotation",
    "BOMRow",
    "SchematicDocument",
    "format_si",
    "split_q_lines",
    "schematic_from_lc_ladder",
    "schematic_from_st_ladder",
    "schematic_from_active_cascade",
    "to_svg",
]


@dataclass(frozen=True)
class Wire:
    """Straight schematic wire segment between two layout coordinates."""
    x1: float
    y1: float
    x2: float
    y2: float


@dataclass(frozen=True)
class Junction:
    """Filled schematic connection dot."""
    x: float
    y: float


@dataclass(frozen=True)
class Symbol:
    """One placed circuit symbol in layout coordinates.

    ``kind`` is one of:
    ``"ac_source"``, ``"i_source"``, ``"resistor"``, ``"inductor"``,
    ``"capacitor"``, ``"ground"``, ``"opamp_block"``, ``"port"``.
    ``orientation`` is ``"H"`` (horizontal, centered at ``(x, y)``, default
    span ``span`` px) or ``"V"`` (vertical, centered at ``(x, y)``).
    """
    kind: str
    refdes: str
    x: float
    y: float
    orientation: str = "H"
    span: float = 54.0
    value_str: str = ""
    q_str: str = ""
    extra_str: str = ""
    element_index: int | None = None
    sub_part: str = ""
    raw_value: float | None = None
    unit: str = ""
    q_value: float | None = None
    editable: bool = False


@dataclass(frozen=True)
class Annotation:
    """Text annotation placed on the schematic canvas."""
    x: float
    y: float
    text: str
    role: str = "label"   # "title" | "subtitle" | "freq" | "badge" | "label"
    align: str = "center" # "left" | "center" | "right"


@dataclass(frozen=True)
class BOMRow:
    """One row of the schematic's Bill of Materials table."""
    refdes: str
    kind: str
    value: str
    loss_q: str = "Ideal"
    resonance: str = "—"
    element_index: int | None = None
    sub_part: str = ""
    raw_value: float | None = None
    unit: str = ""
    q_value: float | None = None
    editable: bool = False
    qty: int = 1
    ideal_value: str = "—"
    delta_status: str = "Exact"


@dataclass
class SchematicDocument:
    """Complete 2-D vector schematic document (UI-independent)."""
    title: str
    subtitle_lines: list[str]
    width: float
    height: float
    wires: list[Wire] = field(default_factory=list)
    junctions: list[Junction] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    annotations: list[Annotation] = field(default_factory=list)
    bom: list[BOMRow] = field(default_factory=list)
    badge: str = ""


def format_si(val: float, unit: str, sig: int = 4) -> str:
    """Format a positive engineering value with clean SI prefix."""
    if not math.isfinite(val):
        return f"∞ {unit}".strip()
    if val == 0.0:
        return f"0 {unit}".strip()
    av = abs(val)
    for scale, prefix in (
        (1e9, "G"),
        (1e6, "M"),
        (1e3, "k"),
        (1.0, ""),
        (1e-3, "m"),
        (1e-6, "µ"),
        (1e-9, "n"),
        (1e-12, "p"),
        (1e-15, "f"),
    ):
        if av >= scale * 0.9995:
            return f"{val / scale:.{sig}g} {prefix}{unit}"
    return f"{val:.{sig}e} {unit}"


def _q_text_ind(el) -> str:
    parts: list[str] = []
    if getattr(el, "q_coil", None) is not None:
        parts.append(f"Q={el.q_coil:g}")
    elif getattr(el, "r_series", 0.0) > 0.0:
        parts.append(f"Rs={format_si(el.r_series, 'Ω', 3)}")
    if getattr(el, "dcr_ohm", 0.0) > 0.0:
        parts.append(f"DCR={format_si(el.dcr_ohm, 'Ω', 3)}")
    if getattr(el, "srf_hz", None) is not None:
        parts.append(f"SRF={format_si(el.srf_hz, 'Hz', 3)}")
    return " · ".join(parts)


def _q_text_cap(el) -> str:
    parts: list[str] = []
    if getattr(el, "q_cap", None) is not None:
        parts.append(f"Q={el.q_cap:g}")
    elif getattr(el, "r_esr", 0.0) > 0.0:
        parts.append(f"ESR={format_si(el.r_esr, 'Ω', 3)}")
    if getattr(el, "esl_h", 0.0) > 0.0:
        parts.append(f"ESL={format_si(el.esl_h, 'H', 3)}")
    return " · ".join(parts)


def split_q_lines(q_str: str) -> list[str]:
    """Split a compound ``Q · DCR · SRF`` / ``Q · ESL`` label into compact stacked lines.

    Keeps each schematic annotation line short (~10–13 chars) so adjacent series
    and shunt components never overlap horizontally in Qt, SVG, or PDF renderers.
    """
    raw = str(q_str or "").strip()
    if not raw:
        return []
    parts = [p.strip() for p in raw.split("·") if p.strip()]
    return parts if parts else [raw]


def _build_lc_doc(
    elements,
    r_source: float,
    r_load: float,
    title: str,
    subtitle_lines: list[str],
    *,
    current_source: bool = False,
    balanced: bool = False,
    badge: str = "",
    sig: int = 4,
    ideal_elements=None,
    ideal_r_source: float | None = None,
    ideal_r_load: float | None = None,
    source_mode: str = "",
    series_l: str | None = None,
    series_c: str | None = None,
) -> SchematicDocument:
    """Shared layout engine for single-ended and balanced differential ladders."""
    sig = max(2, min(6, int(sig)))
    def _fsi(v: float, u: str) -> str:
        return format_si(v, u, sig)

    els = list(elements)
    id_els = None
    if ideal_elements is not None:
        cand_id = list(ideal_elements)
        if len(cand_id) == len(els) and all(a.kind == b.kind for a, b in zip(cand_id, els)):
            id_els = cand_id

    def _ideal_and_status(
        actual: float,
        ideal_val: float | None,
        unit: str,
        *,
        is_l: bool = False,
        is_r: bool = False,
    ) -> tuple[str, str]:
        if ideal_val is None or (not math.isfinite(ideal_val)) or ideal_val <= 0.0:
            if source_mode == "transform":
                return "—", "Transformed"
            return "—", "Exact"
        id_s = _fsi(ideal_val, unit)
        pct = 100.0 * (actual - ideal_val) / ideal_val
        is_exact = abs(pct) < 5e-4
        if source_mode == "fit" and not is_r:
            if is_l:
                tag = series_l or "Fit"
                return id_s, f"{pct:+.2f}% ({tag})"
            tag = f"Fit·{series_c}" if series_c else "Fit"
            return id_s, f"{pct:+.2f}% ({tag})"
        if source_mode == "snap" and not is_r:
            ser = series_l if is_l else series_c
            if ser:
                return id_s, f"{pct:+.2f}% ({ser})"
            return id_s, ("Exact" if is_exact else f"{pct:+.2f}%")
        if source_mode == "manual":
            return id_s, ("Exact" if is_exact else f"{pct:+.2f}% (Edited)")
        if source_mode == "transform":
            return id_s, ("Transformed" if is_exact else f"{pct:+.2f}% (Xform)")
        return id_s, ("Exact" if is_exact else f"{pct:+.2f}%")

    wires: list[Wire] = []
    junctions: list[Junction] = []
    symbols: list[Symbol] = []
    annotations: list[Annotation] = []
    bom: list[BOMRow] = []

    has_series_tank = any(e.kind == "LpCp_series" for e in els)
    max_series_q_lines = 0
    max_shunt_q_lines = 0
    max_tank_ind_q = 0
    max_tank_cap_q = 0
    for e in els:
        if e.kind in ("L_series", "C_series", "LpCp_series"):
            if e.kind == "L_series" or e.kind == "LpCp_series":
                ql_n = len(split_q_lines(_q_text_ind(e)))
                max_series_q_lines = max(max_series_q_lines, ql_n)
                if e.kind == "LpCp_series":
                    max_tank_ind_q = max(max_tank_ind_q, ql_n)
            if e.kind == "C_series" or e.kind == "LpCp_series":
                qc_n = len(split_q_lines(_q_text_cap(e)))
                max_series_q_lines = max(max_series_q_lines, qc_n)
                if e.kind == "LpCp_series":
                    max_tank_cap_q = max(max_tank_cap_q, qc_n)
        if e.kind in ("L_shunt", "C_shunt", "LsCs_shunt"):
            if e.kind == "L_shunt" or e.kind == "LsCs_shunt":
                max_shunt_q_lines = max(max_shunt_q_lines, len(split_q_lines(_q_text_ind(e))))
            if e.kind == "C_shunt" or e.kind == "LsCs_shunt":
                max_shunt_q_lines = max(max_shunt_q_lines, len(split_q_lines(_q_text_cap(e))))
    has_shunt_tank = any(e.kind == "LsCs_shunt" for e in els)
    s_pad = 16.0 if max_series_q_lines >= 2 else 0.0
    v_pad = 26.0 if max_shunt_q_lines >= 2 else 0.0

    # Dynamic parallel-tank half-height so lower-branch capacitor value + stacked
    # parasitic lines (Q / ESL) never collide with upper-branch inductor & refdes.
    tank_half = (28.0 + max_tank_cap_q * 7.0) if has_series_tank else 26.0

    # Vertical reference coordinates (extra headroom for multi-line parasitics & badge line)
    y_header = 24.0
    extra_top = (
        max(0, max_series_q_lines - 1) * 12.5
        + (16.0 if badge else 0.0)
        + ((max(0.0, tank_half - 26.0) + 12.0) if has_series_tank else 0.0)
    )
    y_top = 148.0 + extra_top          # main signal rail (+ in balanced mode)
    extra_shunt_h = max(0, max_shunt_q_lines - 1) * (18.0 if has_shunt_tank else 8.0)
    if balanced:
        if has_series_tank:
            min_bal_span = 2.0 * tank_half + 96.0 + max_tank_ind_q * 13.0
            y_bot = y_top + max(162.0 + extra_shunt_h, min_bal_span)
        else:
            min_bal_span = 118.0 + max_series_q_lines * 14.0
            y_bot = y_top + max(146.0 + extra_shunt_h, min_bal_span)
    else:
        y_bot = y_top + max(130.0, tank_half + 80.0 if has_series_tank else 130.0) + extra_shunt_h
    y_tank_top = y_top - tank_half
    y_tank_bot = y_top + tank_half
    y_bot_tank_top = y_bot - tank_half
    y_bot_tank_bot = y_bot + tank_half

    # Group elements into visual columns:
    # - Adjacent (L_series, C_series) or (C_series, L_series) from bandpass
    #   become a grouped series resonator with f0 annotation underneath.
    # - Adjacent (L_shunt, C_shunt) or (C_shunt, L_shunt) from bandpass
    #   become a grouped parallel shunt resonator with f0 annotation.
    groups: list[tuple[str, list[tuple[int, object]]]] = []
    i = 0
    while i < len(els):
        cur = els[i]
        if i + 1 < len(els):
            nxt = els[i + 1]
            if {cur.kind, nxt.kind} == {"L_series", "C_series"}:
                groups.append(("bp_series", [(i, cur), (i + 1, nxt)]))
                i += 2
                continue
            if {cur.kind, nxt.kind} == {"L_shunt", "C_shunt"}:
                groups.append(("bp_shunt", [(i, cur), (i + 1, nxt)]))
                i += 2
                continue
        groups.append((cur.kind, [(i, cur)]))
        i += 1

    # Start x after left margin + source block
    x_src = 54.0
    src_kind = "i_source" if current_source else "ac_source"
    src_ref = "IS" if current_source else ("Vdiff" if balanced else "VS")
    y_mid = 0.5 * (y_top + y_bot)
    symbols.append(Symbol(src_kind, src_ref, x_src, y_mid, "V", span=38.0))
    wires.append(Wire(x_src, y_top, x_src, y_mid - 19.0))
    wires.append(Wire(x_src, y_mid + 19.0, x_src, y_bot))
    if balanced:
        annotations.append(Annotation(x_src - 14.0, y_top + 4.0, "+", role="label"))
        annotations.append(Annotation(x_src - 14.0, y_bot + 4.0, "−", role="label"))

    x_cur = x_src
    # Optional source resistor R_S (splits as RSa/RSb = R_S/2 on both rails if balanced)
    if (not current_source) and math.isfinite(r_source) and r_source > 0.0:
        x_rs_mid = x_cur + 48.0
        x_rs_end = x_cur + 92.0 + (12.0 if max_series_q_lines >= 2 else 0.0)
        rs_rail = 0.5 * float(r_source) if balanced else float(r_source)
        wires.append(Wire(x_cur, y_top, x_rs_mid - 22.0, y_top))
        symbols.append(Symbol(
            "resistor", "RSa" if balanced else "RS", x_rs_mid, y_top, "H", span=44.0,
            value_str=_fsi(rs_rail, "Ω"),
            element_index=-1, sub_part="r_source",
            raw_value=rs_rail, unit="Ω", editable=True,
        ))
        wires.append(Wire(x_rs_mid + 22.0, y_top, x_rs_end, y_top))
        rs_id = (
            (0.5 * float(ideal_r_source) if balanced else float(ideal_r_source))
            if (ideal_r_source is not None and math.isfinite(ideal_r_source) and ideal_r_source > 0.0)
            else None
        )
        rs_id_s, rs_stat = _ideal_and_status(rs_rail, rs_id, "Ω", is_r=True)
        if balanced:
            wires.append(Wire(x_cur, y_bot, x_rs_mid - 22.0, y_bot))
            symbols.append(Symbol(
                "resistor", "RSb", x_rs_mid, y_bot, "H", span=44.0,
                value_str=_fsi(rs_rail, "Ω"),
                element_index=-1, sub_part="r_source",
                raw_value=rs_rail, unit="Ω", editable=True,
            ))
            wires.append(Wire(x_rs_mid + 22.0, y_bot, x_rs_end, y_bot))
            bom.append(BOMRow(
                "RSa / RSb", "Source R (bal ×2)", _fsi(rs_rail, "Ω"), "—", "—",
                element_index=-1, sub_part="r_source",
                raw_value=rs_rail, unit="Ω", editable=True,
                qty=2, ideal_value=rs_id_s, delta_status=rs_stat,
            ))
        else:
            bom.append(BOMRow(
                "RS", "Source R", _fsi(rs_rail, "Ω"), "—", "—",
                element_index=-1, sub_part="r_source",
                raw_value=rs_rail, unit="Ω", editable=True,
                qty=1, ideal_value=rs_id_s, delta_status=rs_stat,
            ))
        x_cur = x_rs_end
    else:
        wires.append(Wire(x_cur, y_top, x_cur + 36.0, y_top))
        if balanced:
            wires.append(Wire(x_cur, y_bot, x_cur + 36.0, y_bot))
        x_cur += 36.0

    # Place each element / resonator group along the ladder
    part_idx = 0
    l_idx = 0
    c_idx = 0
    for gkind, items in groups:
        if gkind == "LpCp_series":
            orig_i, el = items[0]
            l_idx += 1
            c_idx += 1
            part_idx += 1
            l_ref = f"L{part_idx}a" if balanced else f"L{part_idx}"
            c_ref = f"C{part_idx}a" if balanced else f"C{part_idx}"
            l_rail = 0.5 * float(el.value) if balanced else float(el.value)
            c_rail = 2.0 * float(el.value2) if balanced else float(el.value2)
            x_left = x_cur + 14.0
            x_right = x_left + 104.0 + s_pad
            x_mid = 0.5 * (x_left + x_right)
            wires.append(Wire(x_cur, y_top, x_left, y_top))
            junctions.append(Junction(x_left, y_top))
            junctions.append(Junction(x_right, y_top))
            wires.append(Wire(x_left, y_tank_top, x_left, y_tank_bot))
            wires.append(Wire(x_right, y_tank_top, x_right, y_tank_bot))
            ql = getattr(el, "q_coil", None)
            qc = getattr(el, "q_cap", None)
            # Upper branch: Inductor
            wires.append(Wire(x_left, y_tank_top, x_mid - 28.0, y_tank_top))
            symbols.append(Symbol(
                "inductor", l_ref, x_mid, y_tank_top, "H", span=56.0,
                value_str=_fsi(l_rail, "H"),
                q_str=_q_text_ind(el),
                element_index=orig_i, sub_part="tank_l",
                raw_value=l_rail, unit="H", q_value=ql, editable=True,
            ))
            wires.append(Wire(x_mid + 28.0, y_tank_top, x_right, y_tank_top))
            # Lower branch: Capacitor
            wires.append(Wire(x_left, y_tank_bot, x_mid - 8.0, y_tank_bot))
            symbols.append(Symbol(
                "capacitor", c_ref, x_mid, y_tank_bot, "H", span=16.0,
                value_str=_fsi(c_rail, "F"),
                q_str=_q_text_cap(el),
                element_index=orig_i, sub_part="tank_c",
                raw_value=c_rail, unit="F", q_value=qc, editable=True,
            ))
            wires.append(Wire(x_mid + 8.0, y_tank_bot, x_right, y_tank_bot))
            wires.append(Wire(x_right, y_top, x_right + 14.0, y_top))
            if balanced:
                # Mirrored tank on (−) rail
                wires.append(Wire(x_cur, y_bot, x_left, y_bot))
                junctions.append(Junction(x_left, y_bot))
                junctions.append(Junction(x_right, y_bot))
                wires.append(Wire(x_left, y_bot_tank_top, x_left, y_bot_tank_bot))
                wires.append(Wire(x_right, y_bot_tank_top, x_right, y_bot_tank_bot))
                wires.append(Wire(x_left, y_bot_tank_top, x_mid - 28.0, y_bot_tank_top))
                symbols.append(Symbol(
                    "inductor", f"L{part_idx}b", x_mid, y_bot_tank_top, "H", span=56.0,
                    value_str=_fsi(l_rail, "H"),
                    q_str=_q_text_ind(el),
                    element_index=orig_i, sub_part="tank_l",
                    raw_value=l_rail, unit="H", q_value=ql, editable=True,
                ))
                wires.append(Wire(x_mid + 28.0, y_bot_tank_top, x_right, y_bot_tank_top))
                wires.append(Wire(x_left, y_bot_tank_bot, x_mid - 8.0, y_bot_tank_bot))
                symbols.append(Symbol(
                    "capacitor", f"C{part_idx}b", x_mid, y_bot_tank_bot, "H", span=16.0,
                    value_str=_fsi(c_rail, "F"),
                    q_str=_q_text_cap(el),
                    element_index=orig_i, sub_part="tank_c",
                    raw_value=c_rail, unit="F", q_value=qc, editable=True,
                ))
                wires.append(Wire(x_mid + 8.0, y_bot_tank_bot, x_right, y_bot_tank_bot))
                wires.append(Wire(x_right, y_bot, x_right + 14.0, y_bot))
            f0 = el.resonates_at_hz
            f0_s = _fsi(f0, "Hz") if f0 else ""
            if f0_s:
                if balanced:
                    f0_y = 0.5 * (
                        (y_tank_bot + 26.0)
                        + (y_bot_tank_top - 32.0 - max_tank_ind_q * 11.5)
                    )
                else:
                    f0_y = y_tank_bot + 42.0
                annotations.append(Annotation(x_mid, f0_y, f0_s, role="freq"))
            x_cur = x_right + 14.0
            id_l_val = (0.5 * float(id_els[orig_i].value) if balanced else float(id_els[orig_i].value)) if id_els is not None else None
            id_c_val = (2.0 * float(id_els[orig_i].value2) if balanced else float(id_els[orig_i].value2)) if id_els is not None else None
            l_id_s, l_stat = _ideal_and_status(l_rail, id_l_val, "H", is_l=True)
            c_id_s, c_stat = _ideal_and_status(c_rail, id_c_val, "F", is_l=False)
            bom.append(BOMRow(
                f"L{part_idx}a / L{part_idx}b" if balanced else l_ref,
                "Tank L (bal ×2)" if balanced else "Tank L (series)",
                _fsi(l_rail, "H"),
                _q_text_ind(el) or "Ideal", f0_s or "—",
                element_index=orig_i, sub_part="tank_l",
                raw_value=l_rail, unit="H", q_value=ql, editable=True,
                qty=2 if balanced else 1, ideal_value=l_id_s, delta_status=l_stat,
            ))
            bom.append(BOMRow(
                f"C{part_idx}a / C{part_idx}b" if balanced else c_ref,
                "Tank C (bal ×2)" if balanced else "Tank C (series)",
                _fsi(c_rail, "F"),
                _q_text_cap(el) or "Ideal", f0_s or "—",
                element_index=orig_i, sub_part="tank_c",
                raw_value=c_rail, unit="F", q_value=qc, editable=True,
                qty=2 if balanced else 1, ideal_value=c_id_s, delta_status=c_stat,
            ))

        elif gkind == "LsCs_shunt":
            orig_i, el = items[0]
            part_idx += 1
            l_ref = f"L{part_idx}"
            c_ref = f"C{part_idx}"
            x_sh = x_cur + 28.0
            x_end_sh = x_sh + 76.0 + v_pad
            wires.append(Wire(x_cur, y_top, x_end_sh, y_top))
            if balanced:
                wires.append(Wire(x_cur, y_bot, x_end_sh, y_bot))
            junctions.append(Junction(x_sh, y_top))
            junctions.append(Junction(x_sh, y_bot))
            y_l = y_top + 38.0
            y_c = y_bot - (38.0 + (6.0 if max_shunt_q_lines >= 2 else 0.0))
            ql = getattr(el, "q_coil", None)
            qc = getattr(el, "q_cap", None)
            wires.append(Wire(x_sh, y_top, x_sh, y_l - 22.0))
            symbols.append(Symbol(
                "inductor", l_ref, x_sh, y_l, "V", span=44.0,
                value_str=_fsi(el.value, "H"),
                q_str=_q_text_ind(el),
                element_index=orig_i, sub_part="tank_l",
                raw_value=float(el.value), unit="H", q_value=ql, editable=True,
            ))
            wires.append(Wire(x_sh, y_l + 22.0, x_sh, y_c - 7.0))
            symbols.append(Symbol(
                "capacitor", c_ref, x_sh, y_c, "V", span=14.0,
                value_str=_fsi(el.value2, "F"),
                q_str=_q_text_cap(el),
                element_index=orig_i, sub_part="tank_c",
                raw_value=float(el.value2), unit="F", q_value=qc, editable=True,
            ))
            wires.append(Wire(x_sh, y_c + 7.0, x_sh, y_bot))
            f0 = el.resonates_at_hz
            f0_s = _fsi(f0, "Hz") if f0 else ""
            if f0_s:
                annotations.append(Annotation(x_sh, y_bot + (24.0 if balanced else 16.0), f0_s, role="freq"))
            x_cur = x_end_sh
            id_l_val = float(id_els[orig_i].value) if id_els is not None else None
            id_c_val = float(id_els[orig_i].value2) if id_els is not None else None
            l_id_s, l_stat = _ideal_and_status(float(el.value), id_l_val, "H", is_l=True)
            c_id_s, c_stat = _ideal_and_status(float(el.value2), id_c_val, "F", is_l=False)
            bom.append(BOMRow(
                l_ref, "Shunt SLC L (diff)" if balanced else "Shunt SLC L",
                _fsi(el.value, "H"),
                _q_text_ind(el) or "Ideal", f0_s or "—",
                element_index=orig_i, sub_part="tank_l",
                raw_value=float(el.value), unit="H", q_value=ql, editable=True,
                qty=1, ideal_value=l_id_s, delta_status=l_stat,
            ))
            bom.append(BOMRow(
                c_ref, "Shunt SLC C (diff)" if balanced else "Shunt SLC C",
                _fsi(el.value2, "F"),
                _q_text_cap(el) or "Ideal", f0_s or "—",
                element_index=orig_i, sub_part="tank_c",
                raw_value=float(el.value2), unit="F", q_value=qc, editable=True,
                qty=1, ideal_value=c_id_s, delta_status=c_stat,
            ))

        elif gkind == "bp_series":
            (idx_a, el_a), (idx_b, el_b) = items
            x_a = x_cur + 42.0 + s_pad * 0.5
            x_b = x_a + 82.0 + s_pad
            x_end = x_b + 44.0 + s_pad * 0.5
            wires.append(Wire(x_cur, y_top, x_a - (26.0 if el_a.kind == "L_series" else 8.0), y_top))
            if balanced:
                wires.append(Wire(x_cur, y_bot, x_a - (26.0 if el_a.kind == "L_series" else 8.0), y_bot))
            for xp, orig_i, el in ((x_a, idx_a, el_a), (x_b, idx_b, el_b)):
                part_idx += 1
                is_l = el.kind == "L_series"
                rail_val = (0.5 * float(el.value) if is_l else 2.0 * float(el.value)) if balanced else float(el.value)
                ref_top = f"{'L' if is_l else 'C'}{part_idx}{'a' if balanced else ''}"
                qv = getattr(el, "q_coil", None) if is_l else getattr(el, "q_cap", None)
                symbols.append(Symbol(
                    "inductor" if is_l else "capacitor", ref_top, xp, y_top, "H",
                    span=52.0 if is_l else 16.0,
                    value_str=_fsi(rail_val, "H" if is_l else "F"),
                    q_str=_q_text_ind(el) if is_l else _q_text_cap(el),
                    element_index=orig_i, sub_part="primary",
                    raw_value=rail_val, unit="H" if is_l else "F",
                    q_value=qv, editable=True,
                ))
                if balanced:
                    symbols.append(Symbol(
                        "inductor" if is_l else "capacitor", f"{'L' if is_l else 'C'}{part_idx}b", xp, y_bot, "H",
                        span=52.0 if is_l else 16.0,
                        value_str=_fsi(rail_val, "H" if is_l else "F"),
                        q_str=_q_text_ind(el) if is_l else _q_text_cap(el),
                        element_index=orig_i, sub_part="primary",
                        raw_value=rail_val, unit="H" if is_l else "F",
                        q_value=qv, editable=True,
                    ))
            wires.append(Wire(
                x_a + (26.0 if el_a.kind == "L_series" else 8.0), y_top,
                x_b - (26.0 if el_b.kind == "L_series" else 8.0), y_top,
            ))
            wires.append(Wire(x_b + (26.0 if el_b.kind == "L_series" else 8.0), y_top, x_end, y_top))
            if balanced:
                wires.append(Wire(
                    x_a + (26.0 if el_a.kind == "L_series" else 8.0), y_bot,
                    x_b - (26.0 if el_b.kind == "L_series" else 8.0), y_bot,
                ))
                wires.append(Wire(x_b + (26.0 if el_b.kind == "L_series" else 8.0), y_bot, x_end, y_bot))
            l_val = el_a.value if el_a.kind == "L_series" else el_b.value
            c_val = el_a.value if el_a.kind == "C_series" else el_b.value
            f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_val * c_val))
            f0_s = _fsi(f0, "Hz")
            annotations.append(Annotation(0.5 * (x_a + x_b), y_top + 28.0, f0_s, role="freq"))
            x_cur = x_end
            for offset, orig_i, el in ((part_idx - 1, idx_a, el_a), (part_idx, idx_b, el_b)):
                is_l = el.kind == "L_series"
                rail_val = (0.5 * float(el.value) if is_l else 2.0 * float(el.value)) if balanced else float(el.value)
                id_val = (
                    ((0.5 * float(id_els[orig_i].value) if is_l else 2.0 * float(id_els[orig_i].value)) if balanced else float(id_els[orig_i].value))
                    if id_els is not None else None
                )
                id_s, stat_s = _ideal_and_status(rail_val, id_val, "H" if is_l else "F", is_l=is_l)
                qv = getattr(el, "q_coil", None) if is_l else getattr(el, "q_cap", None)
                sym_ch = "L" if is_l else "C"
                bom.append(BOMRow(
                    f"{sym_ch}{offset}a / {sym_ch}{offset}b" if balanced else f"{sym_ch}{offset}",
                    ("Series L (BP, bal ×2)" if is_l else "Series C (BP, bal ×2)") if balanced else ("Series L (BP)" if is_l else "Series C (BP)"),
                    _fsi(rail_val, "H" if is_l else "F"),
                    (_q_text_ind(el) if is_l else _q_text_cap(el)) or "Ideal",
                    f0_s,
                    element_index=orig_i, sub_part="primary",
                    raw_value=rail_val, unit="H" if is_l else "F",
                    q_value=qv, editable=True,
                    qty=2 if balanced else 1, ideal_value=id_s, delta_status=stat_s,
                ))

        elif gkind == "bp_shunt":
            (idx_a, el_a), (idx_b, el_b) = items
            x_a = x_cur + 22.0
            x_b = x_a + 96.0 + v_pad
            x_end = x_b + 86.0 + v_pad
            wires.append(Wire(x_cur, y_top, x_end, y_top))
            if balanced:
                wires.append(Wire(x_cur, y_bot, x_end, y_bot))
            for xp, orig_i, el in ((x_a, idx_a, el_a), (x_b, idx_b, el_b)):
                part_idx += 1
                is_l = el.kind == "L_shunt"
                ref = f"{'L' if is_l else 'C'}{part_idx}"
                qv = getattr(el, "q_coil", None) if is_l else getattr(el, "q_cap", None)
                junctions.append(Junction(xp, y_top))
                junctions.append(Junction(xp, y_bot))
                half = 24.0 if is_l else 7.0
                wires.append(Wire(xp, y_top, xp, y_mid - half))
                symbols.append(Symbol(
                    "inductor" if is_l else "capacitor", ref, xp, y_mid, "V",
                    span=2.0 * half,
                    value_str=_fsi(el.value, "H" if is_l else "F"),
                    q_str=_q_text_ind(el) if is_l else _q_text_cap(el),
                    element_index=orig_i, sub_part="primary",
                    raw_value=float(el.value), unit="H" if is_l else "F",
                    q_value=qv, editable=True,
                ))
                wires.append(Wire(xp, y_mid + half, xp, y_bot))
            l_val = el_a.value if el_a.kind == "L_shunt" else el_b.value
            c_val = el_a.value if el_a.kind == "C_shunt" else el_b.value
            f0 = 1.0 / (2.0 * math.pi * math.sqrt(l_val * c_val))
            f0_s = _fsi(f0, "Hz")
            annotations.append(Annotation(0.5 * (x_a + x_b), y_bot + (24.0 if balanced else 16.0), f0_s, role="freq"))
            x_cur = x_end
            for offset, orig_i, el in ((part_idx - 1, idx_a, el_a), (part_idx, idx_b, el_b)):
                is_l = el.kind == "L_shunt"
                id_val = float(id_els[orig_i].value) if id_els is not None else None
                id_s, stat_s = _ideal_and_status(float(el.value), id_val, "H" if is_l else "F", is_l=is_l)
                qv = getattr(el, "q_coil", None) if is_l else getattr(el, "q_cap", None)
                bom.append(BOMRow(
                    f"{'L' if is_l else 'C'}{offset}",
                    ("Shunt L (BP, diff)" if is_l else "Shunt C (BP, diff)") if balanced else ("Shunt L (BP)" if is_l else "Shunt C (BP)"),
                    _fsi(el.value, "H" if is_l else "F"),
                    (_q_text_ind(el) if is_l else _q_text_cap(el)) or "Ideal",
                    f0_s,
                    element_index=orig_i, sub_part="primary",
                    raw_value=float(el.value), unit="H" if is_l else "F",
                    q_value=qv, editable=True,
                    qty=1, ideal_value=id_s, delta_status=stat_s,
                ))

        elif gkind in ("L_series", "C_series"):
            orig_i, el = items[0]
            part_idx += 1
            is_l = gkind == "L_series"
            sym_ch = "L" if is_l else "C"
            rail_val = (0.5 * float(el.value) if is_l else 2.0 * float(el.value)) if balanced else float(el.value)
            ref = f"{sym_ch}{part_idx}a" if balanced else f"{sym_ch}{part_idx}"
            qv = getattr(el, "q_coil", None) if is_l else getattr(el, "q_cap", None)
            x_mid = x_cur + 48.0 + s_pad * 0.5
            x_end = x_mid + 48.0 + s_pad * 0.5
            half = 26.0 if is_l else 8.0
            wires.append(Wire(x_cur, y_top, x_mid - half, y_top))
            symbols.append(Symbol(
                "inductor" if is_l else "capacitor", ref, x_mid, y_top, "H",
                span=2.0 * half,
                value_str=_fsi(rail_val, "H" if is_l else "F"),
                q_str=_q_text_ind(el) if is_l else _q_text_cap(el),
                element_index=orig_i, sub_part="primary",
                raw_value=rail_val, unit="H" if is_l else "F",
                q_value=qv, editable=True,
            ))
            wires.append(Wire(x_mid + half, y_top, x_end, y_top))
            if balanced:
                wires.append(Wire(x_cur, y_bot, x_mid - half, y_bot))
                symbols.append(Symbol(
                    "inductor" if is_l else "capacitor", f"{sym_ch}{part_idx}b", x_mid, y_bot, "H",
                    span=2.0 * half,
                    value_str=_fsi(rail_val, "H" if is_l else "F"),
                    q_str=_q_text_ind(el) if is_l else _q_text_cap(el),
                    element_index=orig_i, sub_part="primary",
                    raw_value=rail_val, unit="H" if is_l else "F",
                    q_value=qv, editable=True,
                ))
                wires.append(Wire(x_mid + half, y_bot, x_end, y_bot))
            x_cur = x_end
            id_val = (
                ((0.5 * float(id_els[orig_i].value) if is_l else 2.0 * float(id_els[orig_i].value)) if balanced else float(id_els[orig_i].value))
                if id_els is not None else None
            )
            id_s, stat_s = _ideal_and_status(rail_val, id_val, "H" if is_l else "F", is_l=is_l)
            bom.append(BOMRow(
                f"{sym_ch}{part_idx}a / {sym_ch}{part_idx}b" if balanced else ref,
                ("Series L (bal ×2)" if is_l else "Series C (bal ×2)") if balanced else ("Series Inductor" if is_l else "Series Capacitor"),
                _fsi(rail_val, "H" if is_l else "F"),
                (_q_text_ind(el) if is_l else _q_text_cap(el)) or "Ideal",
                "—",
                element_index=orig_i, sub_part="primary",
                raw_value=rail_val, unit="H" if is_l else "F",
                q_value=qv, editable=True,
                qty=2 if balanced else 1, ideal_value=id_s, delta_status=stat_s,
            ))

        elif gkind in ("C_shunt", "L_shunt"):
            orig_i, el = items[0]
            part_idx += 1
            is_l = gkind == "L_shunt"
            ref = f"{'L' if is_l else 'C'}{part_idx}"
            qv = getattr(el, "q_coil", None) if is_l else getattr(el, "q_cap", None)
            x_sh = x_cur + 22.0
            x_end = x_sh + 64.0 + v_pad
            wires.append(Wire(x_cur, y_top, x_end, y_top))
            if balanced:
                wires.append(Wire(x_cur, y_bot, x_end, y_bot))
            junctions.append(Junction(x_sh, y_top))
            junctions.append(Junction(x_sh, y_bot))
            half = 24.0 if is_l else 7.0
            wires.append(Wire(x_sh, y_top, x_sh, y_mid - half))
            symbols.append(Symbol(
                "inductor" if is_l else "capacitor", ref, x_sh, y_mid, "V",
                span=2.0 * half,
                value_str=_fsi(el.value, "H" if is_l else "F"),
                q_str=_q_text_ind(el) if is_l else _q_text_cap(el),
                element_index=orig_i, sub_part="primary",
                raw_value=float(el.value), unit="H" if is_l else "F",
                q_value=qv, editable=True,
            ))
            wires.append(Wire(x_sh, y_mid + half, x_sh, y_bot))
            x_cur = x_end
            id_val = float(id_els[orig_i].value) if id_els is not None else None
            id_s, stat_s = _ideal_and_status(float(el.value), id_val, "H" if is_l else "F", is_l=is_l)
            bom.append(BOMRow(
                ref,
                ("Shunt L (diff)" if is_l else "Shunt C (diff)") if balanced else ("Shunt Inductor" if is_l else "Shunt Capacitor"),
                _fsi(el.value, "H" if is_l else "F"),
                (_q_text_ind(el) if is_l else _q_text_cap(el)) or "Ideal",
                "—",
                element_index=orig_i, sub_part="primary",
                raw_value=float(el.value), unit="H" if is_l else "F",
                q_value=qv, editable=True,
                qty=1, ideal_value=id_s, delta_status=stat_s,
            ))

    # Load termination (vertical R_L or open output port)
    x_rl = x_cur + 24.0
    wires.append(Wire(x_cur, y_top, x_rl, y_top))
    if balanced:
        wires.append(Wire(x_cur, y_bot, x_rl, y_bot))
    if math.isfinite(r_load) and r_load > 0.0:
        wires.append(Wire(x_rl, y_top, x_rl, y_mid - 22.0))
        symbols.append(Symbol(
            "resistor", "RL", x_rl, y_mid, "V", span=44.0,
            value_str=_fsi(r_load, "Ω"),
            element_index=-2, sub_part="r_load",
            raw_value=float(r_load), unit="Ω", editable=True,
        ))
        wires.append(Wire(x_rl, y_mid + 22.0, x_rl, y_bot))
        rl_id = (
            float(ideal_r_load)
            if (ideal_r_load is not None and math.isfinite(ideal_r_load) and ideal_r_load > 0.0)
            else None
        )
        rl_id_s, rl_stat = _ideal_and_status(float(r_load), rl_id, "Ω", is_r=True)
        bom.append(BOMRow(
            "RL", "Load R (diff)" if balanced else "Load R",
            _fsi(r_load, "Ω"), "—", "—",
            element_index=-2, sub_part="r_load",
            raw_value=float(r_load), unit="Ω", editable=True,
            qty=1, ideal_value=rl_id_s, delta_status=rl_stat,
        ))
        x_end_all = x_rl + 88.0
    else:
        symbols.append(Symbol("port", "Vout+" if balanced else "Vout", x_rl, y_top, "H", span=10.0, value_str="Open"))
        symbols.append(Symbol("port", "Vout−" if balanced else "GND", x_rl, y_bot, "H", span=10.0))
        x_end_all = x_rl + 68.0

    # Bottom ground bus + ground glyph (single-ended only)
    if not balanced:
        wires.append(Wire(x_src, y_bot, x_rl, y_bot))
        x_gnd = x_src + 24.0
        junctions.append(Junction(x_gnd, y_bot))
        wires.append(Wire(x_gnd, y_bot, x_gnd, y_bot + 14.0))
        symbols.append(Symbol("ground", "", x_gnd, y_bot + 14.0, "V", span=14.0))

    # Title & subtitle annotations
    annotations.insert(0, Annotation(20.0, y_header, title, role="title", align="left"))
    for idx, line in enumerate(subtitle_lines):
        annotations.insert(
            1 + idx,
            Annotation(20.0, y_header + 19.0 + idx * 15.0, line, role="subtitle", align="left"),
        )

    width = max(560.0, x_end_all)
    height = (
        y_bot + (max(84.0, tank_half + 44.0) if has_series_tank else 62.0)
        if balanced
        else y_bot + 48.0
    )
    return SchematicDocument(
        title=title,
        subtitle_lines=subtitle_lines,
        width=width,
        height=height,
        wires=wires,
        junctions=junctions,
        symbols=symbols,
        annotations=annotations,
        bom=bom,
        badge=badge,
    )


def schematic_from_lc_ladder(
    ladder,
    approx_label: str = "",
    *,
    rp_db: float | None = None,
    rs_db: float | None = None,
    badge: str = "",
    sig: int = 4,
    ideal_ladder=None,
    source_mode: str = "",
    series_l: str | None = None,
    series_c: str | None = None,
) -> SchematicDocument:
    """Build a :class:`SchematicDocument` from a doubly-terminated :class:`LCLadder`."""
    sig = max(2, min(6, int(sig)))
    fam = f"{approx_label} " if approx_label else ""
    order_str = (
        f"Prototype N={ladder.order // 2} (Realized {ladder.order})"
        if ladder.is_band else f"Order {ladder.order}"
    )
    is_bal = bool(getattr(ladder, "balanced", False))
    bal_title = " (Balanced)" if is_bal else ""
    title = f"{order_str} {ladder.response.title()} {fam.strip()} LC Ladder{bal_title}".strip()
    subs: list[str] = []
    if ladder.is_band and ladder.band is not None:
        f1, f2 = ladder.band
        subs.append(
            f"f1 = {format_si(f1, 'Hz', sig)}   f2 = {format_si(f2, 'Hz', sig)}   "
            f"f0 = {format_si(ladder.cutoff_hz, 'Hz', sig)}   "
            f"BW = {format_si(f2 - f1, 'Hz', sig)}"
        )
    else:
        subs.append(
            f"Cutoff fc = {format_si(ladder.cutoff_hz, 'Hz', sig)}   "
            f"R_S = {format_si(ladder.r_source, 'Ω', sig)}   "
            f"R_L = {format_si(ladder.r_load, 'Ω', sig)}"
        )
    meta = []
    if is_bal:
        meta.append("Balanced Differential (Z/2 per rail)")
    if rp_db is not None and ("cheb" in fam.lower() or "ellip" in fam.lower()):
        meta.append(f"Rp = {rp_db:g} dB")
    if rs_db is not None and ("chebyshev ii" in fam.lower() or "chebyshev2" in fam.lower() or "ellip" in fam.lower()):
        meta.append(f"Rs = {rs_db:g} dB")
    q_tags = []
    for el in ladder.elements:
        if getattr(el, "q_coil", None) is not None and f"Q_L={el.q_coil:g}" not in q_tags:
            q_tags.append(f"Q_L={el.q_coil:g}")
        if getattr(el, "q_cap", None) is not None and f"Q_C={el.q_cap:g}" not in q_tags:
            q_tags.append(f"Q_C={el.q_cap:g}")
    if q_tags:
        meta.append("  ".join(q_tags))
    if meta:
        subs.append("   ".join(meta))

    return _build_lc_doc(
        ladder.elements,
        ladder.r_source,
        ladder.r_load,
        title,
        subs,
        current_source=False,
        balanced=is_bal,
        badge=badge,
        sig=sig,
        ideal_elements=ideal_ladder.elements if ideal_ladder is not None else None,
        ideal_r_source=ideal_ladder.r_source if ideal_ladder is not None else None,
        ideal_r_load=ideal_ladder.r_load if ideal_ladder is not None else None,
        source_mode=source_mode,
        series_l=series_l,
        series_c=series_c,
    )


def schematic_from_st_ladder(st_ladder, *, badge: str = "", sig: int = 4) -> SchematicDocument:
    """Build a :class:`SchematicDocument` from an :class:`STLadder` or :class:`STBandLadder`."""
    sig = max(2, min(6, int(sig)))
    side = st_ladder.side
    r0 = st_ladder.r0
    r_source = 0.0 if side == "load" else (math.inf if side == "current" else r0)
    r_load = math.inf if side == "source" else r0
    fam = getattr(st_ladder, "approx", "butterworth").capitalize()
    is_band = hasattr(st_ladder, "band")
    order_str = f"Prototype N={st_ladder.order}" if is_band else f"Order {st_ladder.order}"
    title = f"{order_str} {st_ladder.response.title()} {fam} Singly-Terminated ({side})"
    subs: list[str] = []
    if is_band:
        f1, f2 = st_ladder.band
        subs.append(f"f1 = {format_si(f1, 'Hz', sig)}   f2 = {format_si(f2, 'Hz', sig)}   R0 = {format_si(r0, 'Ω', sig)}")
    else:
        subs.append(f"fc = {format_si(st_ladder.cutoff_hz, 'Hz', sig)}   R0 = {format_si(r0, 'Ω', sig)}")
    return _build_lc_doc(
        st_ladder.elements,
        r_source,
        r_load,
        title,
        subs,
        current_source=(side == "current"),
        badge=badge,
        sig=sig,
    )


def schematic_from_active_cascade(
    cascade,
    title: str = "Active Op-Amp Cascade",
    *,
    badge: str = "",
    sig: int = 4,
    series_r: str | None = None,
    series_c: str | None = None,
) -> SchematicDocument:
    """Build a clean block/stage schematic for an :class:`ActiveCascade`."""
    from .active_cascade import BiquadStage, FirstOrderHP, GainStage, NotchSection
    from .topology import (
        AkerbergMossberg,
        FirstOrderRC,
        MFBBP,
        MFBLP,
        SallenKeyHP,
        SallenKeyLP,
        StateVariable,
        TowThomas,
    )

    sig = max(2, min(6, int(sig)))
    sig_s = max(2, sig - 1)
    def _fsi(v: float, u: str, n: int | None = None) -> str:
        return format_si(v, u, sig if n is None else n)

    wires: list[Wire] = []
    junctions: list[Junction] = []
    symbols: list[Symbol] = []
    annotations: list[Annotation] = []
    bom: list[BOMRow] = []

    y_mid = 185.0
    x_cur = 46.0
    symbols.append(Symbol("port", "Vin", x_cur, y_mid, "H", span=10.0))

    box_w = 188.0
    gap = 26.0
    for idx, st in enumerate(cascade.stages, start=1):
        x_left = x_cur + gap
        x_cx = x_left + 0.5 * box_w
        x_right = x_left + box_w
        wires.append(Wire(x_cur, y_mid, x_left, y_mid))

        if isinstance(st, SallenKeyLP):
            label = f"S{idx}: SK Low-Pass"
            val = f"f0={_fsi(st.omega0 / (2 * math.pi), 'Hz')}  Q={st.q:.{sig_s}g}"
            extra = f"R={_fsi(st.R1, 'Ω', sig_s)}  C={_fsi(st.C1, 'F', sig_s)}  K={st.K:.{sig_s}g}"
            stage_cap = float(st.C1)
            bom.append(BOMRow(f"U{idx}", "Sallen-Key LP (1 OA)",
                              f"R1={_fsi(st.R1, 'Ω')}, R2={_fsi(st.R2, 'Ω')}, C1={_fsi(st.C1, 'F')}, C2={_fsi(st.C2, 'F')}",
                              f"K={st.K:.{sig}g}", _fsi(st.omega0 / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, SallenKeyHP):
            label = f"S{idx}: SK High-Pass"
            val = f"f0={_fsi(st.omega0 / (2 * math.pi), 'Hz')}  Q={st.q:.{sig_s}g}"
            extra = f"R={_fsi(st.R1, 'Ω', sig_s)}  C={_fsi(st.C1, 'F', sig_s)}  K={st.K:.{sig_s}g}"
            stage_cap = float(st.C1)
            bom.append(BOMRow(f"U{idx}", "Sallen-Key HP (1 OA)",
                              f"R1={_fsi(st.R1, 'Ω')}, R2={_fsi(st.R2, 'Ω')}, C1={_fsi(st.C1, 'F')}, C2={_fsi(st.C2, 'F')}",
                              f"K={st.K:.{sig}g}", _fsi(st.omega0 / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, MFBLP):
            label = f"S{idx}: MFB Low-Pass"
            val = f"f0={_fsi(st.omega0 / (2 * math.pi), 'Hz')}  Q={st.q:.{sig_s}g}"
            extra = f"R1={_fsi(st.R1, 'Ω', sig_s)}  C1={_fsi(st.C1, 'F', sig_s)}"
            stage_cap = float(st.C1)
            bom.append(BOMRow(f"U{idx}", "MFB LP (1 OA)",
                              f"R1={_fsi(st.R1, 'Ω')}, R2={_fsi(st.R2, 'Ω')}, R3={_fsi(st.R3, 'Ω')}",
                              f"C1={_fsi(st.C1, 'F', sig_s)}, C2={_fsi(st.C2, 'F', sig_s)}",
                              _fsi(st.omega0 / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, BiquadStage):
            b = st.biquad
            out_u = st.output.upper()
            f0_s = _fsi(b.omega0 / (2 * math.pi), "Hz")
            val = f"f0={f0_s}  Q={b.q:.{sig_s}g}"
            if isinstance(b, TowThomas):
                label = f"S{idx}: Tow-Thomas {out_u}"
                extra = f"R1={_fsi(b.R1, 'Ω', sig_s)}  R3={_fsi(b.R3, 'Ω', sig_s)}"
                stage_cap = float(b.C1)
                bom.append(BOMRow(f"U{idx}", f"Tow-Thomas {out_u} (3 OA)",
                                  f"R1={_fsi(b.R1, 'Ω')}, R2={_fsi(b.R2, 'Ω')}, R3={_fsi(b.R3, 'Ω')}, R4={_fsi(b.R4, 'Ω')}",
                                  f"C1={_fsi(b.C1, 'F', sig_s)}, C2={_fsi(b.C2, 'F', sig_s)}", f0_s,
                                  element_index=idx - 1, sub_part="active_cap",
                                  raw_value=stage_cap, unit="F", editable=True))
            elif isinstance(b, AkerbergMossberg):
                label = f"S{idx}: Akerberg-M. {out_u}"
                extra = f"R={_fsi(b.R, 'Ω', sig_s)}  R1={_fsi(b.R1, 'Ω', sig_s)}"
                stage_cap = float(b.C1)
                bom.append(BOMRow(f"U{idx}", f"Akerberg-Mossberg {out_u} (3 OA)",
                                  f"R={_fsi(b.R, 'Ω')}, R1={_fsi(b.R1, 'Ω')}, R2={_fsi(b.R2, 'Ω')}, r={_fsi(b.r, 'Ω')}",
                                  f"C1={_fsi(b.C1, 'F', sig_s)}, C2={_fsi(b.C2, 'F', sig_s)}", f0_s,
                                  element_index=idx - 1, sub_part="active_cap",
                                  raw_value=stage_cap, unit="F", editable=True))
            elif isinstance(b, StateVariable):
                label = f"S{idx}: SVF {out_u}"
                extra = f"Rint={_fsi(b.Rint, 'Ω', sig_s)}  Rq={_fsi(b.Rq, 'Ω', sig_s)}"
                stage_cap = float(b.Cint)
                bom.append(BOMRow(f"U{idx}", f"State-Variable {out_u} (3 OA)",
                                  f"Rint={_fsi(b.Rint, 'Ω')}, Rf={_fsi(b.Rf, 'Ω')}, Rq={_fsi(b.Rq, 'Ω')}, Rb={_fsi(b.Rb, 'Ω')}",
                                  f"Cint={_fsi(b.Cint, 'F', sig_s)}", f0_s,
                                  element_index=idx - 1, sub_part="active_cap",
                                  raw_value=stage_cap, unit="F", editable=True))
            else:
                label = f"S{idx}: {st.kind_label}"
                extra = ""
                stage_cap = float(cascade.cap)
        elif isinstance(st, NotchSection):
            label = f"S{idx}: Active Notch"
            val = f"fz={_fsi(st.zero_omega / (2 * math.pi), 'Hz')}  Q={st.q:.{sig_s}g}"
            extra = f"Ra={_fsi(st.Ra, 'Ω', sig_s)}  Rb={_fsi(st.Rb, 'Ω', sig_s)}"
            stage_cap = float(st.lp.C1)
            bom.append(BOMRow(f"U{idx}", "Notch Summer (3 OA)",
                              f"SK R={_fsi(st.lp.R1, 'Ω')}, Ra={_fsi(st.Ra, 'Ω', sig_s)}, Rb={_fsi(st.Rb, 'Ω', sig_s)}",
                              f"K={st.lp.K:.{sig}g}", _fsi(st.zero_omega / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, MFBBP):
            label = f"S{idx}: MFB Band-Pass"
            val = f"f0={_fsi(st.omega0 / (2 * math.pi), 'Hz')}  Q={st.q:.{sig_s}g}"
            extra = f"R1={_fsi(st.R1, 'Ω', sig_s)}  R3={_fsi(st.R3, 'Ω', sig_s)}"
            stage_cap = float(st.C)
            bom.append(BOMRow(f"U{idx}", "MFB BP (1 OA)",
                              f"R1={_fsi(st.R1, 'Ω')}, R2={_fsi(st.R2, 'Ω')}, R3={_fsi(st.R3, 'Ω')}",
                              f"C={_fsi(st.C, 'F', sig_s)}", _fsi(st.omega0 / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, FirstOrderHP):
            label = f"S{idx}: 1st-Order CR HP"
            val = f"fc={_fsi(st.omega0 / (2 * math.pi), 'Hz')}"
            extra = f"R={_fsi(st.R, 'Ω', sig_s)}  C={_fsi(st.C, 'F', sig_s)}"
            stage_cap = float(st.C)
            bom.append(BOMRow(f"RC{idx}", "1st-Order CR HP",
                              f"R={_fsi(st.R, 'Ω')}, C={_fsi(st.C, 'F')}",
                              "Buffered", _fsi(st.omega0 / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, FirstOrderRC):
            label = f"S{idx}: 1st-Order RC LP"
            val = f"fc={_fsi(st.omega0 / (2 * math.pi), 'Hz')}"
            extra = f"R={_fsi(st.R, 'Ω', sig_s)}  C={_fsi(st.C, 'F', sig_s)}"
            stage_cap = float(st.C)
            bom.append(BOMRow(f"RC{idx}", "1st-Order RC LP",
                              f"R={_fsi(st.R, 'Ω')}, C={_fsi(st.C, 'F')}",
                              "Buffered", _fsi(st.omega0 / (2 * math.pi), "Hz"),
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        elif isinstance(st, GainStage):
            label = f"S{idx}: Gain ({st.mode})"
            val = f"G = {st.g:.{sig}g}"
            r_list = [f"{k}={_fsi(v, 'Ω', sig_s)}"
                      for k, v in (("Rin", st.Rin), ("Rf", st.Rf), ("Rg", st.Rg), ("Rg2", st.Rg2))
                      if v > 0.0]
            extra = "  ".join(r_list)
            stage_cap = float(cascade.cap)
            bom.append(BOMRow(f"U{idx}", f"Gain ({st.mode})", ", ".join(r_list) or "Unity",
                              f"G={st.g:.{sig}g}", "—",
                              element_index=idx - 1, sub_part="active_cap",
                              raw_value=stage_cap, unit="F", editable=True))
        else:
            label = f"S{idx}: {type(st).__name__}"
            val = ""
            extra = ""
            stage_cap = float(cascade.cap)

        symbols.append(Symbol(
            "opamp_block", label, x_cx, y_mid, "H", span=box_w,
            value_str=val, extra_str=extra,
            element_index=idx - 1, sub_part="active_cap",
            raw_value=stage_cap, unit="F", editable=True,
        ))
        x_cur = x_right

    x_out = x_cur + gap
    wires.append(Wire(x_cur, y_mid, x_out, y_mid))
    symbols.append(Symbol("port", "Vout", x_out, y_mid, "H", span=10.0))

    subtitle = [
        f"{len(cascade.stages)} stages   {cascade.opamp_count} op-amps   "
        f"Base C = {_fsi(cascade.cap, 'F', sig_s)}"
    ]
    annotations.append(Annotation(20.0, 26.0, title, role="title", align="left"))
    annotations.append(Annotation(20.0, 46.0, subtitle[0], role="subtitle", align="left"))

    if series_r or series_c:
        act_status = f"R:{series_r or 'Exact'} C:{series_c or 'Exact'}"
        bom = [
            BOMRow(
                r.refdes, r.kind, r.value, r.loss_q, r.resonance,
                element_index=r.element_index, sub_part=r.sub_part,
                raw_value=r.raw_value, unit=r.unit, q_value=r.q_value,
                editable=r.editable, qty=r.qty,
                ideal_value=r.ideal_value, delta_status=act_status,
            )
            for r in bom
        ]

    return SchematicDocument(
        title=title,
        subtitle_lines=subtitle,
        width=max(560.0, x_out + 60.0),
        height=300.0,
        wires=wires,
        junctions=junctions,
        symbols=symbols,
        annotations=annotations,
        bom=bom,
        badge=badge,
    )


def to_svg(doc: SchematicDocument, *, dark: bool = False, lang: str = "en") -> str:
    """Render *doc* as a standalone, crisp SVG 1.1 string."""
    _loc = None
    if str(lang or "en").strip().lower().startswith("ru"):
        from .pdf_report import localize_engineering_phrase as _loc
    def _tr_txt(s: str) -> str:
        return _loc(s, "ru") if _loc is not None else s
    bg = "#0F172A" if dark else "#FFFFFF"
    fg = "#E2E8F0" if dark else "#0F172A"
    wire_col = "#94A3B8" if dark else "#1E293B"
    sym_col = "#38BDF8" if dark else "#0369A1"
    freq_col = "#FACC15" if dark else "#B45309"
    sub_col = "#94A3B8" if dark else "#475569"
    q_col = "#34D399" if dark else "#047857"
    box_fill = "#1E293B" if dark else "#F8FAFC"

    esc = html.escape
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{doc.width:.0f}" '
        f'height="{doc.height:.0f}" viewBox="0 0 {doc.width:.0f} {doc.height:.0f}">',
        f'<rect width="100%" height="100%" fill="{bg}" rx="8"/>',
        '<style>'
        f'.title{{font:600 14px system-ui,-apple-system,sans-serif;fill:{fg}}}'
        f'.sub{{font:400 11px system-ui,-apple-system,sans-serif;fill:{sub_col}}}'
        f'.ref{{font:600 10px ui-monospace,Menlo,monospace;fill:{fg}}}'
        f'.val{{font:500 10.5px ui-monospace,Menlo,monospace;fill:{fg}}}'
        f'.q{{font:500 9.5px ui-monospace,Menlo,monospace;fill:{q_col}}}'
        f'.freq{{font:600 10px ui-monospace,Menlo,monospace;fill:{freq_col}}}'
        '</style>',
    ]

    for w in doc.wires:
        parts.append(
            f'<line x1="{w.x1:.1f}" y1="{w.y1:.1f}" x2="{w.x2:.1f}" y2="{w.y2:.1f}" '
            f'stroke="{wire_col}" stroke-width="1.6" stroke-linecap="round"/>'
        )

    for j in doc.junctions:
        parts.append(f'<circle cx="{j.x:.1f}" cy="{j.y:.1f}" r="2.8" fill="{wire_col}"/>')

    for s in doc.symbols:
        x, y, sp = s.x, s.y, s.span
        h = sp / 2.0
        if s.kind == "inductor":
            if s.orientation == "H":
                # 4 smooth semicircular coil loops
                step = sp / 4.0
                r = step / 2.0
                d = f"M {x - h:.1f} {y:.1f} " + " ".join(
                    f"A {r:.1f} {r:.1f} 0 0 1 {x - h + (k + 1) * step:.1f} {y:.1f}"
                    for k in range(4)
                )
                parts.append(f'<path d="{d}" fill="none" stroke="{sym_col}" stroke-width="1.9"/>')
                q_lines = split_q_lines(s.q_str)
                if q_lines:
                    q_lh = 10.5
                    for qi, ql_txt in enumerate(q_lines):
                        qy = (y - 12.0) - (len(q_lines) - 1 - qi) * q_lh
                        parts.append(f'<text x="{x:.1f}" y="{qy:.1f}" text-anchor="middle" class="q">{esc(ql_txt)}</text>')
                    val_y = (y - 12.0) - len(q_lines) * q_lh - 1.5
                else:
                    val_y = y - 22.0
                if s.value_str:
                    parts.append(f'<text x="{x:.1f}" y="{val_y:.1f}" text-anchor="middle" class="val">{esc(s.value_str)}</text>')
                parts.append(f'<text x="{x:.1f}" y="{y + 13:.1f}" text-anchor="middle" class="ref">{esc(s.refdes)}</text>')
            else:
                step = sp / 4.0
                r = step / 2.0
                d = f"M {x:.1f} {y - h:.1f} " + " ".join(
                    f"A {r:.1f} {r:.1f} 0 0 1 {x:.1f} {y - h + (k + 1) * step:.1f}"
                    for k in range(4)
                )
                parts.append(f'<path d="{d}" fill="none" stroke="{sym_col}" stroke-width="1.9"/>')
                parts.append(f'<text x="{x + 12:.1f}" y="{y - 8:.1f}" class="ref">{esc(s.refdes)}</text>')
                if s.value_str:
                    parts.append(f'<text x="{x + 12:.1f}" y="{y + 4:.1f}" class="val">{esc(s.value_str)}</text>')
                for qi, ql_txt in enumerate(split_q_lines(s.q_str)):
                    parts.append(f'<text x="{x + 12:.1f}" y="{y + 15 + qi * 10.5:.1f}" class="q">{esc(ql_txt)}</text>')

        elif s.kind == "capacitor":
            if s.orientation == "H":
                gap = 4.0
                parts.append(f'<line x1="{x - h:.1f}" y1="{y:.1f}" x2="{x - gap:.1f}" y2="{y:.1f}" stroke="{wire_col}" stroke-width="1.6"/>')
                parts.append(f'<line x1="{x + gap:.1f}" y1="{y:.1f}" x2="{x + h:.1f}" y2="{y:.1f}" stroke="{wire_col}" stroke-width="1.6"/>')
                parts.append(f'<line x1="{x - gap:.1f}" y1="{y - 11:.1f}" x2="{x - gap:.1f}" y2="{y + 11:.1f}" stroke="{sym_col}" stroke-width="2.2"/>')
                parts.append(f'<line x1="{x + gap:.1f}" y1="{y - 11:.1f}" x2="{x + gap:.1f}" y2="{y + 11:.1f}" stroke="{sym_col}" stroke-width="2.2"/>')
                q_lines = split_q_lines(s.q_str)
                if q_lines:
                    q_lh = 10.5
                    for qi, ql_txt in enumerate(q_lines):
                        qy = (y - 13.0) - (len(q_lines) - 1 - qi) * q_lh
                        parts.append(f'<text x="{x:.1f}" y="{qy:.1f}" text-anchor="middle" class="q">{esc(ql_txt)}</text>')
                    val_y = (y - 13.0) - len(q_lines) * q_lh - 1.5
                else:
                    val_y = y - 22.0
                if s.value_str:
                    parts.append(f'<text x="{x:.1f}" y="{val_y:.1f}" text-anchor="middle" class="val">{esc(s.value_str)}</text>')
                parts.append(f'<text x="{x:.1f}" y="{y + 22:.1f}" text-anchor="middle" class="ref">{esc(s.refdes)}</text>')
            else:
                gap = 3.5
                parts.append(f'<line x1="{x:.1f}" y1="{y - h:.1f}" x2="{x:.1f}" y2="{y - gap:.1f}" stroke="{wire_col}" stroke-width="1.6"/>')
                parts.append(f'<line x1="{x:.1f}" y1="{y + gap:.1f}" x2="{x:.1f}" y2="{y + h:.1f}" stroke="{wire_col}" stroke-width="1.6"/>')
                parts.append(f'<line x1="{x - 11:.1f}" y1="{y - gap:.1f}" x2="{x + 11:.1f}" y2="{y - gap:.1f}" stroke="{sym_col}" stroke-width="2.2"/>')
                parts.append(f'<line x1="{x - 11:.1f}" y1="{y + gap:.1f}" x2="{x + 11:.1f}" y2="{y + gap:.1f}" stroke="{sym_col}" stroke-width="2.2"/>')
                parts.append(f'<text x="{x + 14:.1f}" y="{y - 8:.1f}" class="ref">{esc(s.refdes)}</text>')
                if s.value_str:
                    parts.append(f'<text x="{x + 14:.1f}" y="{y + 4:.1f}" class="val">{esc(s.value_str)}</text>')
                for qi, ql_txt in enumerate(split_q_lines(s.q_str)):
                    parts.append(f'<text x="{x + 14:.1f}" y="{y + 15 + qi * 10.5:.1f}" class="q">{esc(ql_txt)}</text>')

        elif s.kind == "resistor":
            if s.orientation == "H":
                pts = [f"{x - h:.1f},{y:.1f}"]
                n_zig = 6
                dx = sp / (n_zig + 1)
                for k in range(1, n_zig + 1):
                    amp = -6.0 if k % 2 else 6.0
                    pts.append(f"{x - h + k * dx:.1f},{y + amp:.1f}")
                pts.append(f"{x + h:.1f},{y:.1f}")
                parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{wire_col}" stroke-width="1.7"/>')
                if s.value_str:
                    parts.append(f'<text x="{x:.1f}" y="{y - 12:.1f}" text-anchor="middle" class="val">{esc(s.value_str)}</text>')
                parts.append(f'<text x="{x:.1f}" y="{y + 16:.1f}" text-anchor="middle" class="ref">{esc(s.refdes)}</text>')
            else:
                pts = [f"{x:.1f},{y - h:.1f}"]
                n_zig = 6
                dy = sp / (n_zig + 1)
                for k in range(1, n_zig + 1):
                    amp = -6.0 if k % 2 else 6.0
                    pts.append(f"{x + amp:.1f},{y - h + k * dy:.1f}")
                pts.append(f"{x:.1f},{y + h:.1f}")
                parts.append(f'<polyline points="{" ".join(pts)}" fill="none" stroke="{wire_col}" stroke-width="1.7"/>')
                parts.append(f'<text x="{x + 12:.1f}" y="{y - 4:.1f}" class="ref">{esc(s.refdes)}</text>')
                if s.value_str:
                    parts.append(f'<text x="{x + 12:.1f}" y="{y + 9:.1f}" class="val">{esc(s.value_str)}</text>')

        elif s.kind in ("ac_source", "i_source"):
            r = h
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.1f}" fill="{box_fill}" stroke="{wire_col}" stroke-width="1.7"/>')
            if s.kind == "ac_source":
                parts.append(
                    f'<path d="M {x - 9:.1f} {y:.1f} Q {x - 4.5:.1f} {y - 9:.1f} {x:.1f} {y:.1f} '
                    f'T {x + 9:.1f} {y:.1f}" fill="none" stroke="{sym_col}" stroke-width="1.8"/>'
                )
            else:
                parts.append(f'<line x1="{x:.1f}" y1="{y + 9:.1f}" x2="{x:.1f}" y2="{y - 9:.1f}" stroke="{sym_col}" stroke-width="1.8"/>')
                parts.append(f'<polyline points="{x - 5:.1f},{y - 3:.1f} {x:.1f},{y - 9:.1f} {x + 5:.1f},{y - 3:.1f}" fill="none" stroke="{sym_col}" stroke-width="1.8"/>')

        elif s.kind == "ground":
            parts.append(f'<line x1="{x - 12:.1f}" y1="{y:.1f}" x2="{x + 12:.1f}" y2="{y:.1f}" stroke="{wire_col}" stroke-width="1.8"/>')
            parts.append(f'<line x1="{x - 8:.1f}" y1="{y + 4:.1f}" x2="{x + 8:.1f}" y2="{y + 4:.1f}" stroke="{wire_col}" stroke-width="1.6"/>')
            parts.append(f'<line x1="{x - 4:.1f}" y1="{y + 8:.1f}" x2="{x + 4:.1f}" y2="{y + 8:.1f}" stroke="{wire_col}" stroke-width="1.4"/>')

        elif s.kind == "port":
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{bg}" stroke="{sym_col}" stroke-width="1.8"/>')
            parts.append(f'<text x="{x:.1f}" y="{y - 10:.1f}" text-anchor="middle" class="ref">{esc(s.refdes)}</text>')

        elif s.kind == "opamp_block":
            bw, bh = sp, 88.0
            parts.append(
                f'<rect x="{x - bw/2:.1f}" y="{y - bh/2:.1f}" width="{bw:.1f}" height="{bh:.1f}" '
                f'rx="8" fill="{box_fill}" stroke="{sym_col}" stroke-width="1.6"/>'
            )
            parts.append(f'<text x="{x:.1f}" y="{y - 18:.1f}" text-anchor="middle" class="ref">{esc(_tr_txt(s.refdes))}</text>')
            if s.value_str:
                parts.append(f'<text x="{x:.1f}" y="{y + 4:.1f}" text-anchor="middle" class="val">{esc(s.value_str)}</text>')
            if s.extra_str:
                parts.append(f'<text x="{x:.1f}" y="{y + 22:.1f}" text-anchor="middle" class="q">{esc(s.extra_str)}</text>')

    for a in doc.annotations:
        cls = {"title": "title", "subtitle": "sub", "freq": "freq"}.get(a.role, "sub")
        anchor = {"left": "start", "center": "middle", "right": "end"}.get(a.align, "middle")
        ann_txt = a.text if a.role == "freq" else _tr_txt(a.text)
        parts.append(f'<text x="{a.x:.1f}" y="{a.y:.1f}" text-anchor="{anchor}" class="{cls}">{esc(ann_txt)}</text>')

    if doc.badge:
        hdr_ys = [a.y for a in doc.annotations if a.role in ("title", "subtitle")]
        by = (max(hdr_ys) + 15.0) if hdr_ys else 44.0
        parts.append(f'<text x="20.0" y="{by:.1f}" text-anchor="start" class="q">{esc(_tr_txt(doc.badge))}</text>')

    parts.append("</svg>")
    return "\n".join(parts)
