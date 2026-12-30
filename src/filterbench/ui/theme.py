"""Modern calibrated desktop IDE themes for FilterBench's PySide6 GUI.

Provides four calibrated base palettes paired with 8 curated color schemes
(including muted blues and monochrome graphite) plus custom Accent / Text /
Muted color overrides:
- ``dark``       — Midnight Dark (Antigravity flat studio dark)
- ``dark_gray``  — Graphite Dark (Neutral Studio Charcoal)
- ``light``      — Clean Light (Crisp Studio Light)
- ``light_gray`` — Studio Aluminum (Low-Glare Light Gray)
"""
from __future__ import annotations

import sys
from typing import Any

from ..runtime import ui_assets_dir

MONO_FONT_FAMILY: str = (
    "Menlo"
    if sys.platform == "darwin"
    else ("Consolas" if sys.platform == "win32" else "monospace")
)
UI_FONT_FAMILY: str = (
    '".AppleSystemUIFont"'
    if sys.platform == "darwin"
    else ('"Segoe UI"' if sys.platform == "win32" else "sans-serif")
)

_ASSETS_DIR = ui_assets_dir()


def _asset_url(name: str) -> str:
    return (ui_assets_dir() / name).as_posix()


DARK_PALETTE: dict[str, Any] = {
    "name": "dark",
    "label": "Dark",
    "is_dark": True,
    "window_bg": "#111216",
    "panel_bg": "#111216",
    "sidebar_bg": "#17181D",
    "toolbar_top": "#17181D",
    "toolbar_bot": "#17181D",
    "card_bg": "#1C1E24",
    "track_bg": "#1D1F26",
    "input_bg": "#1C1E24",
    "pill_bg": "#23252E",
    "border": "#30333F",
    "hairline": "#23252E",
    "text": "#ECEEF2",
    "muted": "#8E929E",
    "accent": "#2E8BFF",
    "accent_hover": "#52A0FF",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#3B3E4B",
    "scroll_hover": "#555A6B",
    "plot_bg": "#111216",
    "axes_bg": "#15161B",
    "grid": "#242731",
    "grid_major": "#3C4050",
    "spine": "#323644",
    "base_trace": "#5E9EFF",
    "s21_trace": "#FFD60A",       # Apple System Yellow
    "s11_trace": "#30D158",       # Apple System Green
    "phase_trace": "#FF453A",     # Apple System Red
    "gd_trace": "#BF5AF2",        # Apple System Purple
    "pole_color": "#FF453A",
    "zero_color": "#64D2FF",
    "marker_color": "#6E717D",
    "wire_color": "#D1D5E0",
    "sym_color": "#64D2FF",
    "freq_color": "#FFD60A",
    "q_color": "#30D158",
    "badge_bg": "#163826",
    "badge_fg": "#4CD964",
    "warn_bg": "rgba(255, 159, 10, 0.12)",
    "warn_fg": "#FFD60A",
    "warn_border": "rgba(255, 159, 10, 0.28)",
    "sync_bg": "rgba(48, 209, 88, 0.10)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.24)",
    "err_color": "#FF5A52",
    "table_bg": "#15171D",
    "table_alt_bg": "#191B22",
    "table_header_bg": "#1D2028",
    "table_grid": "#252834",
    "table_hover_bg": "#1D2028",
    "table_sel_bg": "#1C3252",
    "table_sel_inactive_bg": "#19263B",
    "table_sel_fg": "#ECEEF2",
    "popup_bg": "#1D1F26",
}

DARK_GRAY_PALETTE: dict[str, Any] = {
    "name": "dark_gray",
    "label": "Dark Gray",
    "is_dark": True,
    "window_bg": "#18181A",
    "panel_bg": "#18181A",
    "sidebar_bg": "#1F1F22",
    "toolbar_top": "#1F1F22",
    "toolbar_bot": "#1F1F22",
    "card_bg": "#252529",
    "track_bg": "#242428",
    "input_bg": "#242428",
    "pill_bg": "#2C2C31",
    "border": "#3B3B41",
    "hairline": "#2D2D33",
    "text": "#F0F0F4",
    "muted": "#9696A0",
    "accent": "#2E90FA",
    "accent_hover": "#53B1FD",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#4A4A52",
    "scroll_hover": "#666670",
    "plot_bg": "#18181A",
    "axes_bg": "#1C1C1F",
    "grid": "#2E2E34",
    "grid_major": "#46464F",
    "spine": "#3E3E46",
    "base_trace": "#60A5FA",
    "s21_trace": "#FFD60A",
    "s11_trace": "#30D158",
    "phase_trace": "#FF453A",
    "gd_trace": "#BF5AF2",
    "pole_color": "#FF453A",
    "zero_color": "#64D2FF",
    "marker_color": "#787880",
    "wire_color": "#D4D4D8",
    "sym_color": "#64D2FF",
    "freq_color": "#FFD60A",
    "q_color": "#30D158",
    "badge_bg": "#193625",
    "badge_fg": "#4CD964",
    "warn_bg": "rgba(255, 159, 10, 0.12)",
    "warn_fg": "#FFD60A",
    "warn_border": "rgba(255, 159, 10, 0.28)",
    "sync_bg": "rgba(48, 209, 88, 0.10)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.24)",
    "err_color": "#FF5A52",
    "table_bg": "#1D1D21",
    "table_alt_bg": "#212126",
    "table_header_bg": "#26262C",
    "table_grid": "#2F2F37",
    "table_hover_bg": "#25252B",
    "table_sel_bg": "#223651",
    "table_sel_inactive_bg": "#202B3C",
    "table_sel_fg": "#F0F0F4",
    "popup_bg": "#25252B",
}

LIGHT_PALETTE: dict[str, Any] = {
    "name": "light",
    "label": "Light",
    "is_dark": False,
    "window_bg": "#FFFFFF",
    "panel_bg": "#FFFFFF",
    "sidebar_bg": "#FBFCFE",
    "toolbar_top": "#F8F9FB",
    "toolbar_bot": "#F8F9FB",
    "card_bg": "#F4F5F8",
    "track_bg": "#ECEEF2",
    "input_bg": "#FFFFFF",
    "pill_bg": "#ECEEF3",
    "border": "#D6DAE2",
    "hairline": "#E6E8EE",
    "text": "#18191D",
    "muted": "#666B75",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#C2C7D0",
    "scroll_hover": "#969DA8",
    "plot_bg": "#FFFFFF",
    "axes_bg": "#FAFBFC",
    "grid": "#E2E5EC",
    "grid_major": "#B0B7C4",
    "spine": "#B4BBC6",
    "base_trace": "#93C5FD",
    "s21_trace": "#0055D4",
    "s11_trace": "#14804A",
    "phase_trace": "#D70015",
    "gd_trace": "#7D2AE8",
    "pole_color": "#D70015",
    "zero_color": "#007AFF",
    "marker_color": "#6E6E73",
    "wire_color": "#1D1D1F",
    "sym_color": "#0066CC",
    "freq_color": "#B25000",
    "q_color": "#14804A",
    "badge_bg": "#E3F7EB",
    "badge_fg": "#116B3A",
    "warn_bg": "rgba(217, 119, 6, 0.10)",
    "warn_fg": "#9A5B00",
    "warn_border": "rgba(217, 119, 6, 0.24)",
    "sync_bg": "rgba(20, 128, 74, 0.08)",
    "sync_fg": "#116B3A",
    "sync_border": "rgba(20, 128, 74, 0.22)",
    "err_color": "#D70015",
    "table_bg": "#FFFFFF",
    "table_alt_bg": "#F8F9FC",
    "table_header_bg": "#F1F3F7",
    "table_grid": "#E4E7EE",
    "table_hover_bg": "#F3F5F9",
    "table_sel_bg": "#DFEEFF",
    "table_sel_inactive_bg": "#EBF3FD",
    "table_sel_fg": "#18191D",
    "popup_bg": "#FFFFFF",
}

LIGHT_GRAY_PALETTE: dict[str, Any] = {
    "name": "light_gray",
    "label": "Light Gray",
    "is_dark": False,
    "window_bg": "#ECEEF2",
    "panel_bg": "#ECEEF2",
    "sidebar_bg": "#F4F6F9",
    "toolbar_top": "#E6E9EF",
    "toolbar_bot": "#E6E9EF",
    "card_bg": "#F4F5F8",
    "track_bg": "#D8DCE4",
    "input_bg": "#F8F9FB",
    "pill_bg": "#DDE1E8",
    "border": "#C1C6D0",
    "hairline": "#D1D5DE",
    "text": "#1D1D1F",
    "muted": "#52565E",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#A0A6B2",
    "scroll_hover": "#7B8290",
    "plot_bg": "#ECEEF2",
    "axes_bg": "#F7F8FA",
    "grid": "#C5CBD6",
    "grid_major": "#8C93A0",
    "spine": "#8C93A0",
    "base_trace": "#60A5FA",
    "s21_trace": "#004BB5",
    "s11_trace": "#0F7643",
    "phase_trace": "#C41224",
    "gd_trace": "#6D28D9",
    "pole_color": "#C41224",
    "zero_color": "#007AFF",
    "marker_color": "#626770",
    "wire_color": "#1F2329",
    "sym_color": "#005EC4",
    "freq_color": "#A64A00",
    "q_color": "#0F7643",
    "badge_bg": "#D6F2E2",
    "badge_fg": "#0B5D32",
    "warn_bg": "rgba(180, 83, 9, 0.12)",
    "warn_fg": "#8A4B00",
    "warn_border": "rgba(180, 83, 9, 0.30)",
    "sync_bg": "rgba(15, 118, 67, 0.10)",
    "sync_fg": "#0B5D32",
    "sync_border": "rgba(15, 118, 67, 0.26)",
    "err_color": "#C41224",
    "table_bg": "#F9FAFC",
    "table_alt_bg": "#F1F3F7",
    "table_header_bg": "#E3E6EE",
    "table_grid": "#D6DAE3",
    "table_hover_bg": "#EDF0F5",
    "table_sel_bg": "#D8E9FC",
    "table_sel_inactive_bg": "#E6EFFA",
    "table_sel_fg": "#1D1D1F",
    "popup_bg": "#FFFFFF",
}

SODIUM_AMBER_PALETTE: dict[str, Any] = {
    "name": "sodium_amber",
    "label": "Sodium Vapor",
    "is_dark": True,
    "instrument_mode": True,
    "window_bg": "#070401",
    "panel_bg": "#070401",
    "sidebar_bg": "#0B0702",
    "toolbar_top": "#0B0702",
    "toolbar_bot": "#0B0702",
    "card_bg": "#110A02",
    "track_bg": "#120B03",
    "input_bg": "#0E0802",
    "pill_bg": "#1B1104",
    "border": "#5A360B",
    "hairline": "#331E05",
    "text": "#FFB81C",
    "muted": "#9C6112",
    "accent": "#FFCC33",
    "accent_hover": "#FFE066",
    "accent_fg": "#070401",
    "scroll_handle": "#5A360B",
    "scroll_hover": "#9E6212",
    "plot_bg": "#070401",
    "axes_bg": "#0A0602",
    "grid": "#211303",
    "grid_major": "#3D2407",
    "spine": "#6E430E",
    "base_trace": "#8C520D",
    "s21_trace": "#FFD040",
    "s11_trace": "#D96B0C",
    "phase_trace": "#FF9A1A",
    "gd_trace": "#FFE98A",
    "pole_color": "#FF6A1A",
    "zero_color": "#FFE57F",
    "marker_color": "#9C6112",
    "wire_color": "#FFB81C",
    "sym_color": "#FFD44D",
    "freq_color": "#FFE98A",
    "q_color": "#B87314",
    "badge_bg": "#241604",
    "badge_fg": "#FFD040",
    "warn_bg": "rgba(255, 152, 0, 0.15)",
    "warn_fg": "#FFE066",
    "warn_border": "rgba(255, 184, 28, 0.45)",
    "sync_bg": "rgba(255, 184, 28, 0.10)",
    "sync_fg": "#FFD040",
    "sync_border": "rgba(255, 184, 28, 0.35)",
    "err_color": "#FF5714",
    "table_bg": "#0A0602",
    "table_alt_bg": "#0F0902",
    "table_header_bg": "#170E03",
    "table_grid": "#2E1B05",
    "table_hover_bg": "#1B1003",
    "table_sel_bg": "#4A2C08",
    "table_sel_inactive_bg": "#2B1904",
    "table_sel_fg": "#FFE066",
    "popup_bg": "#120B03",
}

THEMES: dict[str, dict[str, Any]] = {
    "dark": DARK_PALETTE,
    "dark_gray": DARK_GRAY_PALETTE,
    "sodium_amber": SODIUM_AMBER_PALETTE,
    "light": LIGHT_PALETTE,
    "light_gray": LIGHT_GRAY_PALETTE,
}

THEME_ORDER: tuple[str, ...] = ("dark", "dark_gray", "sodium_amber", "light", "light_gray")

COLOR_SCHEME_ORDER: tuple[str, ...] = (
    "default",
    "nordic_slate",
    "soft_cobalt",
    "graphite",
    "sage_teal",
    "forest_olive",
    "warm_amber",
    "soft_violet",
)

#: Curated UI-control (accent) and text color schemes calibrated for both Dark
#: and Light base themes, including muted / non-vivid blues and studio neutrals.
COLOR_SCHEMES: dict[str, dict[str, dict[str, str]]] = {
    "default": {
        "dark": {},
        "light": {},
    },
    "nordic_slate": {
        "dark": {
            "accent": "#5B82AC",
            "accent_hover": "#7298C0",
            "accent_fg": "#FFFFFF",
            "text": "#E3E7EE",
            "muted": "#8C95A4",
        },
        "light": {
            "accent": "#4A6E96",
            "accent_hover": "#3C5B7F",
            "accent_fg": "#FFFFFF",
            "text": "#222731",
            "muted": "#626B7A",
        },
    },
    "soft_cobalt": {
        "dark": {
            "accent": "#6488C4",
            "accent_hover": "#7B9ED6",
            "accent_fg": "#FFFFFF",
            "text": "#E7EAF2",
            "muted": "#8F97A8",
        },
        "light": {
            "accent": "#4F73AE",
            "accent_hover": "#3F6097",
            "accent_fg": "#FFFFFF",
            "text": "#1F242E",
            "muted": "#616978",
        },
    },
    "graphite": {
        "dark": {
            "accent": "#7C8594",
            "accent_hover": "#939CAB",
            "accent_fg": "#FFFFFF",
            "text": "#E9EBEF",
            "muted": "#9297A1",
        },
        "light": {
            "accent": "#525B6B",
            "accent_hover": "#3F4756",
            "accent_fg": "#FFFFFF",
            "text": "#1D2026",
            "muted": "#5F6570",
        },
    },
    "sage_teal": {
        "dark": {
            "accent": "#499892",
            "accent_hover": "#60AEA8",
            "accent_fg": "#FFFFFF",
            "text": "#E4ECEB",
            "muted": "#899998",
        },
        "light": {
            "accent": "#347D77",
            "accent_hover": "#286661",
            "accent_fg": "#FFFFFF",
            "text": "#1E2928",
            "muted": "#596B69",
        },
    },
    "forest_olive": {
        "dark": {
            "accent": "#539670",
            "accent_hover": "#6AAD86",
            "accent_fg": "#FFFFFF",
            "text": "#E6ECE8",
            "muted": "#8B9990",
        },
        "light": {
            "accent": "#3A7A56",
            "accent_hover": "#2D6345",
            "accent_fg": "#FFFFFF",
            "text": "#1E2822",
            "muted": "#5B6B61",
        },
    },
    "warm_amber": {
        "dark": {
            "accent": "#C28846",
            "accent_hover": "#D49C5C",
            "accent_fg": "#141311",
            "text": "#EFEAE2",
            "muted": "#A1988B",
        },
        "light": {
            "accent": "#9E6729",
            "accent_hover": "#82531E",
            "accent_fg": "#FFFFFF",
            "text": "#28231D",
            "muted": "#6C6358",
        },
    },
    "soft_violet": {
        "dark": {
            "accent": "#8278C4",
            "accent_hover": "#988FD6",
            "accent_fg": "#FFFFFF",
            "text": "#EAE8F2",
            "muted": "#9490A6",
        },
        "light": {
            "accent": "#675DAE",
            "accent_hover": "#544A94",
            "accent_fg": "#FFFFFF",
            "text": "#23212E",
            "muted": "#646075",
        },
    },
}

COLOR_SCHEME_LABELS: dict[str, str] = {
    "default": "System Blue (Default)",
    "nordic_slate": "Muted Steel Blue",
    "soft_cobalt": "Soft Cobalt",
    "graphite": "Monochrome Graphite",
    "sage_teal": "Muted Sage Teal",
    "forest_olive": "Soft Emerald",
    "warm_amber": "Warm Amber",
    "soft_violet": "Muted Lavender",
}


def _hex_to_rgb(
    hex_col: str, fallback: tuple[int, int, int] = (46, 139, 255)
) -> tuple[int, int, int]:
    s = str(hex_col or "").strip().lstrip("#")
    if len(s) == 3:
        s = "".join(ch * 2 for ch in s)
    if len(s) != 6:
        return fallback
    try:
        return int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)
    except ValueError:
        return fallback


def _rgb_to_hex(r: int, g: int, b: int) -> str:
    ri = max(0, min(255, int(round(r))))
    gi = max(0, min(255, int(round(g))))
    bi = max(0, min(255, int(round(b))))
    return f"#{ri:02X}{gi:02X}{bi:02X}"


def _blend_hex(fg: str, bg: str, alpha: float) -> str:
    a = max(0.0, min(1.0, float(alpha)))
    fr, fg_, fb = _hex_to_rgb(fg)
    br, bg_, bb = _hex_to_rgb(bg)
    return _rgb_to_hex(
        fr * a + br * (1.0 - a),
        fg_ * a + bg_ * (1.0 - a),
        fb * a + bb * (1.0 - a),
    )


def _rgba_str(hex_col: str, alpha: float) -> str:
    r, g, b = _hex_to_rgb(hex_col)
    return f"rgba({r}, {g}, {b}, {max(0.0, min(1.0, float(alpha))):.2f})"


def _adjust_accent_hover(hex_col: str, *, is_dark: bool) -> str:
    return _blend_hex("#FFFFFF" if is_dark else "#000000", hex_col, 0.18 if is_dark else 0.16)


def _contrast_fg(hex_col: str) -> str:
    """Return WCAG high-contrast foreground ('#FFFFFF' or '#14161A') on ``hex_col``."""
    r, g, b = _hex_to_rgb(hex_col)

    def _lin(ch: int) -> float:
        c = ch / 255.0
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    lum = 0.2126 * _lin(r) + 0.7152 * _lin(g) + 0.0722 * _lin(b)
    return "#14161A" if lum > 0.42 else "#FFFFFF"


def get_palette(name: str) -> dict[str, Any]:
    """Look up a base theme palette by key (defaults to DARK_PALETTE)."""
    return THEMES.get(name, DARK_PALETTE)


def resolve_palette(
    name: str,
    *,
    color_scheme: str = "default",
    accent_color: str = "",
    text_color: str = "",
    muted_text_color: str = "",
) -> dict[str, Any]:
    """Build a complete theme palette combining base theme, color scheme, and overrides."""
    base = THEMES.get(name, DARK_PALETTE)
    pal = dict(base)
    is_dark = bool(pal.get("is_dark", True))
    mode = "dark" if is_dark else "light"

    scheme_key = str(color_scheme or "default").strip().lower()
    if scheme_key not in COLOR_SCHEMES:
        scheme_key = "default"
    scheme_vals = COLOR_SCHEMES[scheme_key][mode]
    for k, v in scheme_vals.items():
        pal[k] = v

    accent_clean = str(accent_color or "").strip().upper()
    if len(accent_clean) == 7 and accent_clean.startswith("#"):
        pal["accent"] = accent_clean
        pal["accent_hover"] = _adjust_accent_hover(accent_clean, is_dark=is_dark)
        pal["accent_fg"] = _contrast_fg(accent_clean)

    # Keep table selection tint harmonious whenever accent changed from base default
    if scheme_key != "default" or (len(accent_clean) == 7 and accent_clean.startswith("#")):
        tbl_bg = str(pal.get("table_bg", "#15171D" if is_dark else "#FFFFFF"))
        pal["table_sel_bg"] = _blend_hex(
            pal["accent"], tbl_bg, 0.22 if is_dark else 0.15
        )
        pal["table_sel_inactive_bg"] = _blend_hex(
            pal["accent"], tbl_bg, 0.13 if is_dark else 0.09
        )

    text_clean = str(text_color or "").strip().upper()
    if len(text_clean) == 7 and text_clean.startswith("#"):
        pal["text"] = text_clean
        pal["table_sel_fg"] = text_clean
    elif "text" in scheme_vals:
        pal["table_sel_fg"] = scheme_vals["text"]

    muted_clean = str(muted_text_color or "").strip().upper()
    if len(muted_clean) == 7 and muted_clean.startswith("#"):
        pal["muted"] = muted_clean

    pal["color_scheme"] = scheme_key
    pal["custom_accent"] = accent_clean if len(accent_clean) == 7 else ""
    pal["custom_text"] = text_clean if len(text_clean) == 7 else ""
    pal["custom_muted"] = muted_clean if len(muted_clean) == 7 else ""
    return pal


def build_tooltip_qss(pal: dict[str, Any]) -> str:
    """Return unified EMFieldBench-style rounded QToolTip stylesheet for ``pal``."""
    popup_bg = pal.get("popup_bg", pal["card_bg"])
    inst = bool(pal.get("instrument_mode", False))
    rad = "2px" if inst else "7px"
    font_rule = f"    font-family: {MONO_FONT_FAMILY};\n" if inst else ""
    return (
        f"QToolTip {{\n"
        f"    background-color: {popup_bg};\n"
        f"    color: {pal['text']};\n"
        f"    border: 1px solid {pal['border']};\n"
        f"    border-radius: {rad};\n"
        f"    padding: 4px 9px;\n"
        f"{font_rule}"
        f"    font-size: 11.5px;\n"
        f"}}\n"
    )


def build_menu_qss(pal: dict[str, Any]) -> str:
    """Return standalone rounded QMenu stylesheet immune to parent QLabel/QWidget CSS cascade."""
    is_dark = bool(pal.get("is_dark", True))
    inst = bool(pal.get("instrument_mode", False))
    popup_bg = pal.get("popup_bg", pal["card_bg"])
    hairline = pal.get("hairline", pal["border"])
    accent_fg = pal.get("accent_fg", "#FFFFFF")
    dis_fg = (
        "rgba(255, 184, 28, 0.30)"
        if inst
        else ("rgba(242, 242, 247, 0.34)" if is_dark else "rgba(29, 29, 31, 0.35)")
    )
    menu_rad = "3px" if inst else "10px"
    item_rad = "2px" if inst else "6px"
    font_fam = MONO_FONT_FAMILY if inst else UI_FONT_FAMILY
    return (
        f"QMenu {{\n"
        f"    background-color: {popup_bg};\n"
        f"    color: {pal['text']};\n"
        f"    border: 1px solid {pal['border']};\n"
        f"    border-radius: {menu_rad};\n"
        f"    padding: 5px;\n"
        f"    font-family: {font_fam};\n"
        f"    font-size: 12px;\n"
        f"}}\n"
        f"QMenu::item {{\n"
        f"    background-color: transparent;\n"
        f"    color: {pal['text']};\n"
        f"    padding: 5px 22px 5px 12px;\n"
        f"    border-radius: {item_rad};\n"
        f"}}\n"
        f"QMenu::icon {{\n"
        f"    padding-left: 4px;\n"
        f"}}\n"
        f"QMenu::item:selected:enabled {{\n"
        f"    background-color: {pal['accent']};\n"
        f"    color: {accent_fg};\n"
        f"}}\n"
        f"QMenu::item:disabled {{\n"
        f"    color: {dis_fg};\n"
        f"    background-color: transparent;\n"
        f"}}\n"
        f"QMenu::separator {{\n"
        f"    height: 1px;\n"
        f"    background-color: {hairline};\n"
        f"    margin: 4px 8px;\n"
        f"}}\n"
    )


def build_qss(pal: dict[str, Any]) -> str:
    """Generate the calibrated flat Antigravity Qt6 stylesheet from a theme palette."""
    accent_fg = pal.get("accent_fg", "#FFFFFF")
    warn_bg = pal.get("warn_bg", "rgba(255, 159, 10, 0.12)")
    warn_fg = pal.get("warn_fg", "#FFD60A")
    warn_border = pal.get("warn_border", "rgba(255, 159, 10, 0.28)")
    sync_bg = pal.get("sync_bg", "rgba(48, 209, 88, 0.10)")
    sync_fg = pal.get("sync_fg", "#6EE78F")
    sync_border = pal.get("sync_border", "rgba(48, 209, 88, 0.24)")
    tb_top = pal.get("toolbar_top", pal["panel_bg"])
    sidebar_bg = pal.get("sidebar_bg", pal["panel_bg"])
    track_bg = pal.get("track_bg", pal["input_bg"])
    pill_bg = pal.get("pill_bg", pal["card_bg"])
    hairline = pal.get("hairline", pal["border"])
    scroll_h = pal.get("scroll_handle", pal["border"])
    scroll_hov = pal.get("scroll_hover", pal["muted"])
    is_dark = bool(pal.get("is_dark", True))
    inst = bool(pal.get("instrument_mode", False))
    ui_font = MONO_FONT_FAMILY if inst else UI_FONT_FAMILY
    subtle_surface = (
        "rgba(255, 184, 28, 0.05)"
        if inst
        else ("rgba(255, 255, 255, 0.03)" if is_dark else "rgba(15, 23, 42, 0.03)")
    )
    table_bg = pal.get("table_bg", pal["input_bg"])
    table_alt_bg = pal.get("table_alt_bg", subtle_surface)
    table_header_bg = pal.get("table_header_bg", pal["card_bg"])
    table_grid = pal.get("table_grid", hairline)
    table_hover_bg = pal.get(
        "table_hover_bg",
        "#1D2028" if is_dark else "#F3F5F9",
    )
    table_sel_bg = pal.get(
        "table_sel_bg",
        "#1C3252" if is_dark else "#DFEEFF",
    )
    table_sel_inactive_bg = pal.get(
        "table_sel_inactive_bg",
        "#19263B" if is_dark else "#EBF3FD",
    )
    table_sel_fg = pal.get("table_sel_fg", pal["text"])
    popup_bg = pal.get("popup_bg", pal["card_bg"])
    text_sel_bg = _blend_hex(
        pal["accent"],
        pal.get("card_bg", pal["window_bg"]) if is_dark else popup_bg,
        0.42 if is_dark else 0.24,
    )
    text_sel_fg = pal["text"]
    err_color = pal.get("err_color", "#FF5A52" if is_dark else "#D70015")
    err_bg = "rgba(255, 69, 58, 0.14)" if is_dark else "rgba(215, 0, 21, 0.09)"
    err_border = "rgba(255, 69, 58, 0.38)" if is_dark else "rgba(215, 0, 21, 0.28)"
    err_fg = "#FF7A72" if is_dark else "#B80012"
    err_field_bg = "rgba(255, 69, 58, 0.11)" if is_dark else "rgba(215, 0, 21, 0.06)"
    err_btn_bg = "rgba(255, 69, 58, 0.22)" if is_dark else "rgba(215, 0, 21, 0.11)"
    err_btn_hov = "rgba(255, 69, 58, 0.35)" if is_dark else "rgba(215, 0, 21, 0.20)"
    dis_bg = (
        "rgba(255, 184, 28, 0.04)"
        if inst
        else ("rgba(255, 255, 255, 0.04)" if is_dark else "rgba(0, 0, 0, 0.04)")
    )
    dis_fg = (
        "rgba(255, 184, 28, 0.32)"
        if inst
        else ("rgba(242, 242, 247, 0.34)" if is_dark else "rgba(29, 29, 31, 0.35)")
    )
    dis_bd = (
        "rgba(255, 184, 28, 0.14)"
        if inst
        else ("rgba(255, 255, 255, 0.07)" if is_dark else "rgba(0, 0, 0, 0.09)")
    )
    dis_chk_bg = "#3D2407" if inst else ("#4A4E5A" if is_dark else "#B6BCC7")
    suf = "sodium" if inst else ("dark" if is_dark else "light")
    up_svg = _asset_url(f"arrow_up_{suf}.svg")
    dn_svg = _asset_url(f"arrow_down_{suf}.svg")
    chv_svg = _asset_url(f"chevron_down_{suf}.svg")
    ud_svg = _asset_url(f"chevrons_updown_{suf}.svg")
    chk_svg = _asset_url(
        "check_dark.svg" if _contrast_fg(pal["accent"]) == "#14161A" else "check_white.svg"
    )
    base_qss = f"""
    QMainWindow, QDialog, QWidget {{
        background-color: {pal['window_bg']};
        color: {pal['text']};
        font-family: {ui_font};
        font-size: 12px;
    }}
    QLabel, QLineEdit, QPlainTextEdit, QTextEdit, QTextBrowser,
    QSpinBox, QDoubleSpinBox {{
        selection-background-color: {text_sel_bg};
        selection-color: {text_sel_fg};
    }}
    QWidget#RowWrap, QWidget#SidebarInner, QWidget#TabPage {{
        background-color: transparent;
    }}
    QFrame#ComboPopupContainer {{
        background-color: transparent;
        border: none;
    }}
    QMenuBar {{
        background-color: {tb_top};
        color: {pal['text']};
        border-bottom: 1px solid {hairline};
        padding: 2px 8px;
    }}
    QMenuBar::item {{
        background: transparent;
        padding: 4px 10px;
        border-radius: 6px;
    }}
    QMenuBar::item:selected {{
        background-color: {pill_bg};
        color: {pal['accent']};
    }}
    QMenu {{
        background-color: {popup_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 10px;
        padding: 5px;
    }}
    QMenu::item {{
        background-color: transparent;
        color: {pal['text']};
        padding: 5px 22px 5px 12px;
        border-radius: 6px;
    }}
    QMenu::icon {{
        padding-left: 4px;
    }}
    QMenu::item:selected:enabled {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}
    QMenu::item:disabled {{
        color: {dis_fg};
        background-color: transparent;
    }}
    QMenu::separator {{
        height: 1px;
        background-color: {hairline};
        margin: 4px 8px;
    }}

    /* Unified Flat Header Toolbar (Antigravity aesthetic) */
    QFrame#HeaderBar {{
        background-color: {sidebar_bg};
        border-bottom: 1px solid {hairline};
    }}
    QFrame#ActivityPill {{
        background-color: {subtle_surface};
        border: 1px solid {hairline};
        border-radius: 7px;
    }}
    QFrame#ActivityPill[pending="true"] {{
        background-color: {warn_bg};
        border: 1px solid {warn_border};
    }}
    QFrame#ActivityPill[state="error"] {{
        background-color: {err_bg};
        border: 1px solid {err_border};
    }}
    QFrame#SegTrack {{
        background-color: {track_bg};
        border: none;
        border-radius: 7px;
    }}
    QFrame#WorkPane {{
        background-color: {pal['panel_bg']};
        border: none;
        border-radius: 0px;
    }}
    QFrame#WorkPane[sidebar="true"], QFrame#RightSidePane, QWidget#LeftSidePane {{
        background-color: {sidebar_bg};
        border: none;
        border-radius: 0px;
    }}
    QFrame#OverlayBar, QFrame#BodeViewBar {{
        background-color: transparent;
        border: none;
        border-radius: 0px;
    }}
    QFrame#ChartSummaryZone {{
        background-color: {subtle_surface};
        border: none;
        border-left: 2px solid {pal['accent']};
        border-radius: 6px;
    }}
    QFrame#ChartSummaryZone[state="error"] {{
        background-color: {err_bg};
        border: 1px solid {err_border};
        border-left: 3px solid {err_color};
    }}
    QLabel#ChartSummaryLabel {{
        background-color: transparent;
        color: {pal['text']};
        font-size: 11.5px;
    }}
    QFrame#PendingBanner {{
        background-color: {sync_bg};
        border-bottom: 1px solid {sync_border};
    }}
    QFrame#PendingBanner[pending="true"] {{
        background-color: {warn_bg};
        border-bottom: 1px solid {warn_border};
    }}
    QFrame#PendingBanner[state="error"] {{
        background-color: {err_bg};
        border-bottom: 1px solid {err_border};
    }}
    QLabel#PendingLabel {{
        background-color: transparent;
        color: {sync_fg};
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#PendingLabel[pending="true"] {{
        color: {warn_fg};
    }}
    QLabel#PendingLabel[state="error"] {{
        color: {err_fg};
        font-weight: 600;
    }}
    QPushButton#BannerFixButton {{
        background-color: {err_btn_bg};
        color: {err_fg};
        border: 1px solid {err_border};
        border-radius: 5px;
        padding: 0px 9px;
        font-size: 10.5px;
        font-weight: 700;
    }}
    QPushButton#BannerFixButton:hover {{
        background-color: {err_btn_hov};
        border-color: {err_color};
        color: {pal['text'] if is_dark else err_fg};
    }}
    QFrame#ContextHelpCard {{
        background-color: transparent;
        border: none;
        border-radius: 0px;
    }}
    QFrame#HelpTipBox {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {hairline};
        border-radius: 0px;
    }}
    QFrame#ExampleCard {{
        background-color: {subtle_surface};
        border: 1px solid {hairline};
        border-radius: 8px;
    }}
    QScrollArea {{
        background-color: transparent;
        border: none;
    }}

    /* Sleek Overlay-Style Thin Pill Scrollbars */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 1px;
    }}
    QScrollBar::handle:vertical {{
        background: {scroll_h};
        border-radius: 4px;
        min-height: 28px;
    }}
    QScrollBar::handle:vertical:hover {{
        background: {scroll_hov};
    }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
    QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
    }}
    QScrollBar:horizontal {{
        background: transparent;
        height: 8px;
        margin: 1px 2px;
    }}
    QScrollBar::handle:horizontal {{
        background: {scroll_h};
        border-radius: 4px;
        min-width: 28px;
    }}
    QScrollBar::handle:horizontal:hover {{
        background: {scroll_hov};
    }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal,
    QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{
        background: transparent;
        width: 0px;
    }}

    /* Flat Section Dividers (zero nested boxes) */
    QGroupBox {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {hairline};
        border-radius: 0px;
        margin-top: 12px;
        padding: 12px 2px 4px 2px;
        font-weight: 600;
        color: {pal['text']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 0px;
        padding: 0 6px 0 0;
        color: {pal['muted']};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.5px;
    }}
    QLabel {{
        background-color: transparent;
        color: {pal['text']};
    }}
    QLabel:disabled {{
        color: {dis_fg};
    }}
    QLabel#MutedLabel {{
        color: {pal['muted']};
        font-size: 11px;
    }}
    QLabel#ActivityText {{
        background-color: transparent;
        color: {pal['text']};
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#PaneTitle {{
        font-size: 10.5px;
        font-weight: 700;
        color: {pal['muted']};
        letter-spacing: 0.6px;
    }}
    QLabel#ContextHelpTitle {{
        font-size: 11px;
        font-weight: 700;
        color: {pal['muted']};
    }}
    QLabel#BrandTitle {{
        font-size: 14px;
        font-weight: 700;
        color: {pal['text']};
        letter-spacing: -0.2px;
    }}
    QLabel#BrandBadge {{
        background-color: {pill_bg};
        color: {pal['muted']};
        border: 1px solid {hairline};
        border-radius: 5px;
        padding: 1px 6px;
        font-size: 10px;
        font-weight: 600;
    }}
    QLabel#VerifyBadge {{
        background-color: {pal['badge_bg']};
        color: {pal['badge_fg']};
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 10.5px;
        font-weight: 600;
    }}
    QLabel#VerifyBadge[pending="true"] {{
        background-color: {warn_bg};
        color: {warn_fg};
        border: 1px solid {warn_border};
    }}
    QLabel#VerifyBadge[state="error"] {{
        background-color: {err_bg};
        color: {err_fg};
        border: 1px solid {err_border};
    }}
    QLabel[invalid="true"] {{
        color: {err_fg};
        font-weight: 600;
    }}

    /* Inputs & Controls — crisp rounded fields, anti-clipping height & large vector arrows */
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 2px 8px;
        min-height: 18px;
    }}
    QSpinBox, QDoubleSpinBox, QComboBox {{
        padding-right: 25px;
    }}
    QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover, QLineEdit:hover {{
        border-color: {scroll_hov};
    }}
    QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QLineEdit:focus {{
        border: 1.5px solid {pal['accent']};
    }}
    QComboBox[invalid="true"], QSpinBox[invalid="true"],
    QDoubleSpinBox[invalid="true"], QLineEdit[invalid="true"] {{
        border: 1.5px solid {err_color};
        background-color: {err_field_bg};
    }}
    QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled, QLineEdit:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 24px;
        border: none;
        background: transparent;
        border-top-right-radius: 6px;
        border-bottom-right-radius: 6px;
    }}
    QComboBox::down-arrow {{
        image: url("{chv_svg}");
        width: 14px;
        height: 14px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 21px;
        border: none;
        border-left: 1px solid {hairline};
        border-top-right-radius: 6px;
        background: transparent;
        margin-top: 1px;
        margin-right: 1px;
    }}
    QSpinBox::down-button, QDoubleSpinBox::down-button {{
        subcontrol-origin: border;
        subcontrol-position: bottom right;
        width: 21px;
        border: none;
        border-left: 1px solid {hairline};
        border-bottom-right-radius: 6px;
        background: transparent;
        margin-bottom: 1px;
        margin-right: 1px;
    }}
    QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
    QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
        background-color: {pill_bg};
    }}
    QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
        image: url("{up_svg}");
        width: 11px;
        height: 7px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{dn_svg}");
        width: 11px;
        height: 7px;
    }}
    QComboBox QAbstractItemView, QListView#ComboPopupList {{
        background-color: {popup_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 9px;
        selection-background-color: {pal['accent']};
        selection-color: {accent_fg};
        padding: 4px;
        outline: 0px;
    }}
    QComboBox QAbstractItemView::item, QListView#ComboPopupList::item {{
        min-height: 24px;
        padding: 3px 10px;
        border-radius: 5px;
        border: none;
        outline: none;
    }}
    QComboBox QAbstractItemView::item:disabled,
    QListView#ComboPopupList::item:disabled {{
        color: {dis_fg};
        background-color: transparent;
    }}
    QComboBox QAbstractItemView::item:selected:enabled,
    QComboBox QAbstractItemView::item:hover:enabled,
    QListView#ComboPopupList::item:selected:enabled,
    QListView#ComboPopupList::item:hover:enabled {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: none;
        outline: none;
    }}
    QComboBox#UnitCombo {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 2px 20px 2px 6px;
        font-size: 11.5px;
        font-weight: 600;
        min-height: 18px;
    }}
    QComboBox#UnitCombo::drop-down {{
        width: 18px;
    }}
    QComboBox#UnitCombo::down-arrow {{
        image: url("{chv_svg}");
        width: 12px;
        height: 12px;
    }}
    QComboBox#UnitCombo:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QComboBox#UnitCombo:focus {{
        border: 1.5px solid {pal['accent']};
    }}
    QComboBox#UnitCombo:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox#UnitCombo[invalid="true"] {{
        border: 1.5px solid {err_color};
        background-color: {err_field_bg};
        color: {err_fg};
    }}
    QComboBox#PresetCombo {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 2px 26px 2px 9px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QComboBox#PresetCombo:enabled:hover {{
        border-color: {pal['accent']};
    }}
    QComboBox#PresetCombo:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QComboBox#PresetCombo::drop-down {{
        subcontrol-origin: border;
        subcontrol-position: center right;
        width: 24px;
    }}

    /* Settings Dialog (grouped cards + right-aligned up/down pickers) */
    QFrame#SettingsCard {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
    }}
    QFrame#SettingsDivider {{
        background-color: {hairline};
        max-height: 1px;
        min-height: 1px;
        border: none;
    }}
    QLabel#SettingsSectionTitle {{
        font-size: 12.5px;
        font-weight: 700;
        color: {pal['text']};
        padding-left: 2px;
    }}
    QLabel#SettingsTitle {{
        font-size: 12.5px;
        font-weight: 500;
        color: {pal['text']};
    }}
    QLabel#SettingsDesc {{
        font-size: 11px;
        color: {pal['muted']};
    }}
    QComboBox#SettingsCombo {{
        background-color: transparent;
        color: {pal['text']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 3px 26px 3px 8px;
        font-size: 12px;
        font-weight: 500;
    }}
    QComboBox#SettingsCombo:enabled:hover {{
        background-color: {pill_bg};
        border-color: {hairline};
    }}
    QComboBox#SettingsCombo:disabled {{
        background-color: transparent;
        color: {dis_fg};
        border-color: transparent;
    }}
    QComboBox#SettingsCombo::drop-down {{
        width: 20px;
        border: none;
        background: transparent;
    }}
    QComboBox#SettingsCombo::down-arrow {{
        image: url("{ud_svg}");
        width: 14px;
        height: 16px;
    }}
    QLineEdit#CliBar {{
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
        color: {pal['accent']};
        background-color: {pal['input_bg']};
        border: 1px solid {hairline};
        border-radius: 6px;
        padding: 3px 8px;
        min-height: 20px;
    }}
    QPlainTextEdit#LogConsole {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 8px;
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
        padding: 6px 8px;
    }}
    QTextBrowser {{
        background-color: {pal['panel_bg']};
        color: {pal['text']};
        border: none;
    }}
    QCheckBox {{
        background-color: transparent;
        color: {pal['text']};
        spacing: 6px;
        padding: 1px 4px 1px 2px;
        font-size: 11.5px;
    }}
    QCheckBox:disabled {{
        color: {dis_fg};
    }}
    QCheckBox::indicator {{
        width: 14px;
        height: 14px;
        border-radius: 4px;
        border: 1.5px solid {pal['border']};
        background-color: {pal['input_bg']};
    }}
    QCheckBox::indicator:hover {{
        border-color: {pal['accent']};
    }}
    QCheckBox::indicator:checked {{
        background-color: {pal['accent']};
        border-color: {pal['accent']};
        image: url("{chk_svg}");
    }}
    QCheckBox::indicator:disabled {{
        background-color: {dis_bg};
        border-color: {dis_bd};
    }}
    QCheckBox::indicator:checked:disabled {{
        background-color: {dis_chk_bg};
        border-color: {dis_chk_bg};
        image: url("{chk_svg}");
    }}

    /* Buttons: Clean Flat & Action Hierarchy (EMFieldBench parity) */
    QPushButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 5px 11px;
        font-weight: 600;
    }}
    QPushButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton::menu-indicator {{
        image: url("{chv_svg}");
        width: 12px;
        height: 12px;
        subcontrol-position: right center;
        subcontrol-origin: padding;
        right: 6px;
    }}
    QPushButton#PrimaryButton {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: 1px solid {pal['accent']};
        border-radius: 7px;
        padding: 5px 13px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:enabled:hover {{
        background-color: {pal['accent_hover']};
        border-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: {dis_bg};
        border-color: {dis_bd};
        color: {dis_fg};
    }}
    QPushButton#RunButton {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: none;
        border-radius: 7px;
        padding: 3px 10px;
        font-size: 12px;
        font-weight: 700;
    }}
    QPushButton#RunButton:enabled:hover {{
        background-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#RunButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border: 1px solid {dis_bd};
    }}
    QPushButton#ToolButton {{
        background-color: transparent;
        color: {pal['text']};
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 3px 8px;
        font-size: 11.5px;
        font-weight: 600;
    }}
    QPushButton#ToolButton:enabled:hover {{
        background-color: {pill_bg};
        border-color: {hairline};
        color: {pal['text']};
    }}
    QPushButton#ToolButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#ToolButton:checked:enabled:hover {{
        background-color: {pal['accent_hover']};
        color: {accent_fg};
        border-color: {pal['accent_hover']};
    }}
    QPushButton#ToolButton:disabled,
    QPushButton#ToolButton:checked:disabled {{
        background-color: transparent;
        color: {dis_fg};
        border-color: transparent;
    }}
    QPushButton#PaneActionButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 1px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#PaneActionButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PaneActionButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#PaneActionButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PaneMenuButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 1px 22px 1px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#PaneMenuButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PaneMenuButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PaneMenuButton::menu-indicator {{
        image: url("{chv_svg}");
        width: 12px;
        height: 12px;
        subcontrol-origin: padding;
        subcontrol-position: center right;
        right: 5px;
    }}
    QPushButton#ChipBtn {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 6px;
        padding: 2px 6px;
        font-size: 10.5px;
        font-weight: 600;
    }}
    QPushButton#ChipBtn:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#ChipBtn:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#PresetActionButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 0px;
        font-size: 14px;
        font-weight: 700;
    }}
    QPushButton#PresetActionButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PresetActionButton:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
    }}
    QPushButton#SegButton {{
        background-color: transparent;
        color: {pal['muted']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 2px 7px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#SegButton:enabled:hover {{
        color: {pal['text']};
        background-color: {pill_bg};
    }}
    QPushButton#SegButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#SegButton:disabled,
    QPushButton#SegButton:checked:disabled {{
        background-color: transparent;
        border-color: transparent;
        color: {dis_fg};
    }}

    /* Sliders */
    QSlider {{
        background-color: transparent;
        border: none;
        min-height: 22px;
    }}
    QSlider::groove:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {pill_bg};
        border: 1px solid {pal['border']};
    }}
    QSlider::sub-page:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {pal['accent']};
        border: 1px solid {pal['accent']};
    }}
    QSlider::add-page:horizontal {{
        height: 4px;
        border-radius: 2px;
        background-color: {pill_bg};
        border: 1px solid {pal['border']};
    }}
    QSlider::handle:horizontal {{
        width: 14px;
        height: 14px;
        margin: -6px 0;
        border-radius: 7px;
        background-color: {pal['accent']};
        border: 1px solid {pal['accent']};
    }}
    QSlider::handle:horizontal:hover {{
        background-color: {pal['accent_hover']};
        border-color: {pal['accent_hover']};
    }}

    /* Modern Flat Underline Document Tabs (zero nested tab boxes) */
    QTabWidget::pane {{
        background-color: transparent;
        border: none;
        border-top: 1px solid {hairline};
        border-radius: 0px;
        top: 0px;
    }}
    QTabBar {{
        background: transparent;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {pal['muted']};
        border: none;
        border-bottom: 2px solid transparent;
        border-radius: 0px;
        padding: 6px 9px;
        margin-right: 4px;
        margin-bottom: 0px;
        font-weight: 600;
        font-size: 11.5px;
    }}
    QTabBar::tab:hover:enabled {{
        color: {pal['text']};
        background-color: transparent;
    }}
    QTabBar::tab:selected {{
        background-color: transparent;
        color: {pal['text']};
        border-bottom: 2px solid {pal['accent']};
    }}
    QTabBar::tab:disabled {{
        color: {dis_fg};
        background-color: transparent;
        border: none;
    }}
    QTabWidget#CircuitTabs QTabBar::tab {{
        padding: 5px 8px;
        margin-right: 3px;
        font-size: 11.5px;
    }}

    /* Unified Antigravity Tables & Tree Tables */
    QTableWidget, QTableView, QTreeWidget, QTreeView {{
        background-color: {table_bg};
        alternate-background-color: {table_alt_bg};
        color: {pal['text']};
        gridline-color: {table_grid};
        border: 1px solid {hairline};
        border-radius: 7px;
        outline: 0px;
        selection-background-color: {table_sel_bg};
        selection-color: {table_sel_fg};
    }}
    QTableWidget, QTableView {{
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
    }}
    QTreeWidget, QTreeView {{
        font-size: 11.5px;
    }}
    QTableWidget::item, QTableView::item {{
        padding: 2px 6px;
        border: none;
    }}
    QTableWidget::item:hover, QTableView::item:hover {{
        background-color: {table_hover_bg};
    }}
    QTableWidget::item:selected:active, QTableView::item:selected:active {{
        background-color: {table_sel_bg};
        color: {table_sel_fg};
    }}
    QTableWidget::item:selected:!active, QTableView::item:selected:!active {{
        background-color: {table_sel_inactive_bg};
        color: {table_sel_fg};
    }}
    QTableWidget QLineEdit, QTableView QLineEdit {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1.5px solid {pal['accent']};
        border-radius: 0px;
        padding: 1px 5px;
        min-height: 18px;
    }}
    QTableWidget:disabled, QTableView:disabled {{
        background-color: {dis_bg};
        alternate-background-color: {dis_bg};
        color: {dis_fg};
        border-color: {dis_bd};
        gridline-color: {dis_bd};
    }}
    QHeaderView {{
        background-color: {table_header_bg};
        border: none;
    }}
    QHeaderView::section {{
        background-color: {table_header_bg};
        color: {pal['muted']};
        border: none;
        border-bottom: 1px solid {pal['border']};
        border-right: 1px solid {table_grid};
        padding: 5px 8px;
        font-weight: 600;
        font-size: 11px;
    }}
    QHeaderView::section:horizontal:last {{
        border-right: none;
    }}
    QHeaderView::section:vertical {{
        background-color: {table_header_bg};
        color: {pal['muted']};
        border: none;
        border-bottom: 1px solid {table_grid};
        border-right: 1px solid {pal['border']};
        padding: 2px 6px;
        font-weight: 500;
        font-size: 10.5px;
    }}
    QHeaderView::section:disabled {{
        background-color: {dis_bg};
        color: {dis_fg};
        border-bottom: 1px solid {dis_bd};
        border-right: 1px solid {dis_bd};
    }}
    QTableCornerButton::section {{
        background-color: {table_header_bg};
        border: none;
        border-bottom: 1px solid {pal['border']};
        border-right: 1px solid {pal['border']};
    }}

    /* Status Bar & 1px Hairline Splitters */
    QStatusBar {{
        background-color: {sidebar_bg};
        color: {pal['muted']};
        border-top: 1px solid {hairline};
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
    }}
    QSplitter::handle {{
        background-color: {hairline};
        height: 4px;
        width: 4px;
    }}
    QSplitter::handle:hover {{
        background-color: {pal['accent']};
        border-radius: 0px;
    }}
    QSplitter#HairlineSplitter::handle {{
        background-color: transparent;
        width: 6px;
        height: 6px;
    }}
    QSplitter#HairlineSplitter::handle:hover {{
        background-color: transparent;
    }}
    QToolTip {{
        background-color: {popup_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 4px 9px;
        font-size: 11.5px;
    }}
    QWidget#AgPopoverHost {{
        background: transparent;
        border: none;
    }}
    QPlainTextEdit#OpenCodeJsonEdit {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 8px;
        padding: 6px 8px;
        font-family: {MONO_FONT_FAMILY};
        font-size: 11px;
    }}
    QPlainTextEdit#OpenCodeJsonEdit:focus {{
        border-color: {pal['accent']};
    }}
    """
    if not inst:
        return base_qss
    return base_qss + f"""
    /* Sodium Vapor 589 nm Instrument HUD Overrides */
    QMainWindow, QDialog, QWidget {{
        font-size: 11px;
    }}
    QPushButton#SegButton {{
        font-size: 10px;
        padding: 1px 5px;
        border-radius: 2px;
    }}
    QFrame#SegTrack {{
        background-color: {track_bg};
        border: 1px solid {pal['border']};
        border-radius: 2px;
    }}
    QFrame#ActivityPill, QFrame#ChartSummaryZone, QFrame#ExampleCard,
    QFrame#SettingsCard, QPlainTextEdit#LogConsole, QPlainTextEdit#OpenCodeJsonEdit {{
        border: 1px solid {pal['border']};
        border-radius: 2px;
    }}
    QFrame#ChartSummaryZone {{
        border-left: 3px solid {pal['accent']};
    }}
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit, QComboBox#UnitCombo,
    QComboBox#PresetCombo, QLineEdit#CliBar, QPushButton, QPushButton#PrimaryButton,
    QPushButton#RunButton, QPushButton#ToolButton, QPushButton#PaneActionButton,
    QPushButton#SegButton, QLabel#BrandBadge, QLabel#VerifyBadge, QToolTip {{
        border-radius: 2px;
    }}
    QLabel#VerifyBadge {{
        border: 1px solid {pal['border']};
    }}
    QPushButton#ToolButton {{
        border: 1px solid {hairline};
    }}
    QPushButton#ToolButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QCheckBox::indicator {{
        border-radius: 1px;
    }}
    QMenu {{
        border-radius: 3px;
    }}
    QMenu::item, QComboBox QAbstractItemView::item, QListView#ComboPopupList::item {{
        border-radius: 1px;
    }}
    QComboBox QAbstractItemView, QListView#ComboPopupList {{
        border-radius: 3px;
    }}
    QTabBar::tab:selected {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-bottom: 2px solid {pal['accent']};
        border-radius: 2px 2px 0px 0px;
        font-weight: 700;
    }}
    QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
        border-radius: 1px;
    }}
    """
