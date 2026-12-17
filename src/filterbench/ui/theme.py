"""Modern calibrated desktop IDE themes for FilterBench's PySide6 GUI.

Provides four calibrated palettes:
- ``dark``       — Midnight Dark (System Blue #0A84FF)
- ``dark_gray``  — Graphite Dark (Neutral Studio Charcoal)
- ``light``      — Clean Light (System Blue #007AFF)
- ``light_gray`` — Studio Aluminum (Low-Glare Light Gray)
"""
from __future__ import annotations

from ..runtime import ui_assets_dir

_ASSETS_DIR = ui_assets_dir()


def _asset_url(name: str) -> str:
    return (ui_assets_dir() / name).as_posix()

DARK_PALETTE = {
    "name": "dark",
    "label": "Dark",
    "is_dark": True,
    "window_bg": "#141519",
    "panel_bg": "#1C1D22",
    "toolbar_top": "#262830",
    "toolbar_bot": "#1C1D23",
    "card_bg": "#23252C",
    "track_bg": "#16171C",
    "input_bg": "#17181D",
    "pill_bg": "#2A2D36",
    "border": "#333640",
    "hairline": "#2B2E37",
    "text": "#F5F5F7",
    "muted": "#9898A2",
    "accent": "#0A84FF",
    "accent_hover": "#409CFF",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#484B57",
    "scroll_hover": "#636776",
    "plot_bg": "#121318",
    "axes_bg": "#171920",
    "grid": "#262934",
    "spine": "#3A3E4C",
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
    "warn_bg": "rgba(255, 55, 95, 0.12)",
    "warn_fg": "#FF8DA6",
    "warn_border": "rgba(255, 55, 95, 0.28)",
    "sync_bg": "rgba(48, 209, 88, 0.12)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.26)",
    "err_color": "#FF453A",
}

DARK_GRAY_PALETTE = {
    "name": "dark_gray",
    "label": "Dark Gray",
    "is_dark": True,
    "window_bg": "#1A1A1A",
    "panel_bg": "#222224",
    "toolbar_top": "#2D2D30",
    "toolbar_bot": "#232326",
    "card_bg": "#2B2B2E",
    "track_bg": "#1C1C1E",
    "input_bg": "#1F1F21",
    "pill_bg": "#323236",
    "border": "#3E3E42",
    "hairline": "#323236",
    "text": "#F2F2F7",
    "muted": "#9E9EA6",
    "accent": "#2E90FA",
    "accent_hover": "#53B1FD",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#525258",
    "scroll_hover": "#6E6E76",
    "plot_bg": "#171719",
    "axes_bg": "#1E1E20",
    "grid": "#2E2E32",
    "spine": "#48484E",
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
    "warn_bg": "rgba(255, 55, 95, 0.12)",
    "warn_fg": "#FF8DA6",
    "warn_border": "rgba(255, 55, 95, 0.28)",
    "sync_bg": "rgba(48, 209, 88, 0.12)",
    "sync_fg": "#6EE78F",
    "sync_border": "rgba(48, 209, 88, 0.26)",
    "err_color": "#FF453A",
}

LIGHT_PALETTE = {
    "name": "light",
    "label": "Light",
    "is_dark": False,
    "window_bg": "#ECEEF2",
    "panel_bg": "#F5F6F8",
    "toolbar_top": "#FFFFFF",
    "toolbar_bot": "#F0F2F5",
    "card_bg": "#FFFFFF",
    "track_bg": "#E4E7EC",
    "input_bg": "#FFFFFF",
    "pill_bg": "#F0F2F6",
    "border": "#D1D5DC",
    "hairline": "#DFE2E8",
    "text": "#1D1D1F",
    "muted": "#6E6E73",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#B8BEC8",
    "scroll_hover": "#8E96A4",
    "plot_bg": "#FFFFFF",
    "axes_bg": "#F8F9FB",
    "grid": "#E5E8EE",
    "spine": "#A3AAB6",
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
    "warn_bg": "rgba(255, 45, 85, 0.09)",
    "warn_fg": "#B81D43",
    "warn_border": "rgba(255, 45, 85, 0.22)",
    "sync_bg": "rgba(20, 128, 74, 0.09)",
    "sync_fg": "#116B3A",
    "sync_border": "rgba(20, 128, 74, 0.22)",
    "err_color": "#D70015",
}

LIGHT_GRAY_PALETTE = {
    "name": "light_gray",
    "label": "Light Gray",
    "is_dark": False,
    "window_bg": "#D5D8DF",
    "panel_bg": "#E2E5EA",
    "toolbar_top": "#EEF0F4",
    "toolbar_bot": "#DFE2E8",
    "card_bg": "#ECEDF1",
    "track_bg": "#CFD3DC",
    "input_bg": "#F6F7F9",
    "pill_bg": "#E4E7ED",
    "border": "#BCC1CB",
    "hairline": "#C9CDD6",
    "text": "#1D1D1F",
    "muted": "#52565E",
    "accent": "#007AFF",
    "accent_hover": "#0062CC",
    "accent_fg": "#FFFFFF",
    "scroll_handle": "#A0A6B2",
    "scroll_hover": "#7B8290",
    "plot_bg": "#EEF0F4",
    "axes_bg": "#F7F8FA",
    "grid": "#D5D9E2",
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
    "warn_bg": "rgba(255, 45, 85, 0.10)",
    "warn_fg": "#B01A3F",
    "warn_border": "rgba(255, 45, 85, 0.24)",
    "sync_bg": "rgba(15, 118, 67, 0.10)",
    "sync_fg": "#0B5D32",
    "sync_border": "rgba(15, 118, 67, 0.24)",
    "err_color": "#C41224",
}

THEMES: dict[str, dict] = {
    "dark": DARK_PALETTE,
    "dark_gray": DARK_GRAY_PALETTE,
    "light": LIGHT_PALETTE,
    "light_gray": LIGHT_GRAY_PALETTE,
}

THEME_ORDER: tuple[str, ...] = ("dark", "dark_gray", "light", "light_gray")


def get_palette(name: str) -> dict:
    """Look up a theme palette by key (defaults to DARK_PALETTE)."""
    return THEMES.get(name, DARK_PALETTE)


def build_qss(pal: dict) -> str:
    """Generate the modern Qt6 stylesheet from a theme palette."""
    accent_fg = pal.get("accent_fg", "#FFFFFF")
    warn_bg = pal.get("warn_bg", "#3A280A")
    warn_fg = pal.get("warn_fg", "#FFD60A")
    warn_border = pal.get("warn_border", "#FF9F0A")
    sync_bg = pal.get("sync_bg", "rgba(48, 209, 88, 0.12)")
    sync_fg = pal.get("sync_fg", "#6EE78F")
    sync_border = pal.get("sync_border", "rgba(48, 209, 88, 0.26)")
    tb_top = pal.get("toolbar_top", pal["panel_bg"])
    tb_bot = pal.get("toolbar_bot", pal["panel_bg"])
    track_bg = pal.get("track_bg", pal["input_bg"])
    pill_bg = pal.get("pill_bg", pal["card_bg"])
    hairline = pal.get("hairline", pal["border"])
    scroll_h = pal.get("scroll_handle", pal["border"])
    scroll_hov = pal.get("scroll_hover", pal["muted"])
    is_dark = bool(pal.get("is_dark", True))
    err_color = pal.get("err_color", "#FF453A" if is_dark else "#D70015")
    err_bg = "rgba(255, 69, 58, 0.14)" if is_dark else "rgba(215, 0, 21, 0.09)"
    err_border = "rgba(255, 69, 58, 0.38)" if is_dark else "rgba(215, 0, 21, 0.28)"
    err_fg = "#FF7A72" if is_dark else "#B80012"
    err_field_bg = "rgba(255, 69, 58, 0.11)" if is_dark else "rgba(215, 0, 21, 0.06)"
    err_btn_bg = "rgba(255, 69, 58, 0.22)" if is_dark else "rgba(215, 0, 21, 0.11)"
    err_btn_hov = "rgba(255, 69, 58, 0.35)" if is_dark else "rgba(215, 0, 21, 0.20)"
    suf = "dark" if is_dark else "light"
    up_svg = _asset_url(f"arrow_up_{suf}.svg")
    dn_svg = _asset_url(f"arrow_down_{suf}.svg")
    chv_svg = _asset_url(f"chevron_down_{suf}.svg")
    ud_svg = _asset_url(f"chevrons_updown_{suf}.svg")
    return f"""
    QMainWindow, QDialog, QWidget {{
        background-color: {pal['window_bg']};
        color: {pal['text']};
        font-family: -apple-system, "SF Pro Text", BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
        font-size: 12px;
    }}
    QWidget#RowWrap, QWidget#SidebarInner {{
        background-color: transparent;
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
        background-color: {pal['card_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 10px;
        padding: 5px;
    }}
    QMenu::item {{
        background-color: transparent;
        padding: 5px 22px 5px 12px;
        border-radius: 6px;
    }}
    QMenu::item:selected {{
        background-color: {pal['accent']};
        color: {accent_fg};
    }}
    QMenu::separator {{
        height: 1px;
        background-color: {hairline};
        margin: 4px 8px;
    }}

    /* Unified Frosted Toolbar */
    QFrame#HeaderBar {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
                                    stop:0 {tb_top}, stop:1 {tb_bot});
        border-bottom: 1px solid {pal['border']};
    }}
    QFrame#ActivityPill {{
        background-color: {track_bg};
        border: 1px solid {pal['border']};
        border-radius: 8px;
    }}
    QFrame#ActivityPill[pending="true"] {{
        background-color: {pill_bg};
        border: 1px solid {pal['border']};
    }}
    QFrame#ActivityPill[state="error"] {{
        background-color: {err_bg};
        border: 1px solid {err_border};
    }}
    QFrame#SegTrack {{
        background-color: {track_bg};
        border: 1px solid {hairline};
        border-radius: 8px;
    }}
    QFrame#WorkPane, QFrame#RightSidePane {{
        background-color: {pal['panel_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
    }}
    QFrame#OverlayBar, QFrame#BodeViewBar {{
        background-color: {track_bg};
        border: 1px solid {hairline};
        border-radius: 8px;
    }}
    QFrame#ChartSummaryZone {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-left: 3px solid {pal['accent']};
        border-radius: 8px;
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
        font-weight: 500;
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
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#BannerFixButton:hover {{
        background-color: {err_btn_hov};
        border-color: {err_color};
        color: {pal['text'] if is_dark else err_fg};
    }}
    QFrame#ContextHelpCard {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
    }}
    QFrame#ExampleCard {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
    }}
    QScrollArea {{
        background-color: transparent;
        border: none;
    }}

    /* Sleek Overlay-Style Thin Pill Scrollbars */
    QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 2px 1px 2px 1px;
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
        margin: 1px 2px 1px 2px;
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

    /* Inspector Sections */
    QGroupBox {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 10px;
        margin-top: 16px;
        padding: 12px 10px 10px 10px;
        font-weight: 600;
        color: {pal['text']};
    }}
    QGroupBox::title {{
        subcontrol-origin: margin;
        subcontrol-position: top left;
        left: 10px;
        padding: 0 6px;
        color: {pal['muted']};
        font-size: 10.5px;
        font-weight: 700;
        letter-spacing: 0.6px;
    }}
    QLabel {{
        background-color: transparent;
        color: {pal['text']};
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

    /* Inputs & Controls — crisp rounded fields with zero overlapping Fusion borders */
    QComboBox, QSpinBox, QDoubleSpinBox, QLineEdit {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 3px 8px;
        min-height: 22px;
    }}
    QSpinBox, QDoubleSpinBox {{
        padding-right: 22px;
    }}
    QComboBox {{
        padding-right: 22px;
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
    QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
        color: {pal['muted']};
        opacity: 0.6;
    }}
    QComboBox::drop-down {{
        subcontrol-origin: padding;
        subcontrol-position: top right;
        width: 20px;
        border: none;
        background: transparent;
        border-top-right-radius: 6px;
        border-bottom-right-radius: 6px;
    }}
    QComboBox::down-arrow {{
        image: url("{chv_svg}");
        width: 10px;
        height: 10px;
    }}
    QSpinBox::up-button, QDoubleSpinBox::up-button {{
        subcontrol-origin: border;
        subcontrol-position: top right;
        width: 19px;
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
        width: 19px;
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
        width: 8px;
        height: 5px;
    }}
    QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
        image: url("{dn_svg}");
        width: 8px;
        height: 5px;
    }}
    QComboBox QAbstractItemView, QListView#ComboPopupList {{
        background-color: {pal['card_bg']};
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
    QComboBox QAbstractItemView::item:selected,
    QComboBox QAbstractItemView::item:selected:active,
    QComboBox QAbstractItemView::item:selected:!active,
    QComboBox QAbstractItemView::item:hover,
    QListView#ComboPopupList::item:selected,
    QListView#ComboPopupList::item:hover {{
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
        padding: 3px 16px 3px 6px;
        font-size: 11.5px;
        font-weight: 600;
        min-height: 22px;
    }}
    QComboBox#UnitCombo::drop-down {{
        width: 16px;
    }}
    QComboBox#UnitCombo:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QComboBox#UnitCombo:focus {{
        border: 1.5px solid {pal['accent']};
    }}
    QComboBox#UnitCombo[invalid="true"] {{
        border: 1.5px solid {err_color};
        background-color: {err_field_bg};
        color: {err_fg};
    }}
    QComboBox#PresetCombo {{
        min-height: 22px;
        max-height: 22px;
        padding: 2px 24px 2px 9px;
        font-size: 12px;
    }}
    QComboBox#PresetCombo:focus {{
        padding: 1.5px 23.5px 1.5px 8.5px;
    }}
    QComboBox#PresetCombo::drop-down {{
        subcontrol-origin: border;
        subcontrol-position: center right;
        width: 22px;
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
        padding: 3px 22px 3px 8px;
        font-size: 12px;
        font-weight: 500;
    }}
    QComboBox#SettingsCombo:hover {{
        background-color: {pill_bg};
        border-color: {hairline};
    }}
    QComboBox#SettingsCombo::drop-down {{
        width: 18px;
        border: none;
        background: transparent;
    }}
    QComboBox#SettingsCombo::down-arrow {{
        image: url("{ud_svg}");
        width: 11px;
        height: 13px;
    }}
    QLineEdit#CliBar {{
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
        color: {pal['accent']};
        background-color: {pal['input_bg']};
    }}
    QPlainTextEdit#LogConsole {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 8px;
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
        padding: 8px;
    }}
    QTextBrowser {{
        background-color: {pal['card_bg']};
        color: {pal['text']};
        border: none;
    }}
    QCheckBox {{
        background-color: transparent;
        color: {pal['text']};
        spacing: 5px;
        padding: 1px 2px;
    }}

    /* Buttons: Clean Pill & Elevated Style */
    QPushButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 7px;
        padding: 5px 11px;
        font-weight: 600;
    }}
    QPushButton:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton::menu-indicator {{
        subcontrol-position: right center;
        subcontrol-origin: padding;
        right: 8px;
    }}
    QPushButton#PrimaryButton {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: 1px solid {pal['accent']};
        border-radius: 8px;
        padding: 7px 14px;
        font-weight: 600;
    }}
    QPushButton#PrimaryButton:hover {{
        background-color: {pal['accent_hover']};
        border-color: {pal['accent_hover']};
        color: {accent_fg};
    }}
    QPushButton#PrimaryButton:disabled {{
        background-color: {"rgba(255, 255, 255, 0.04)" if is_dark else "rgba(0, 0, 0, 0.04)"};
        border-color: {"rgba(255, 255, 255, 0.08)" if is_dark else "rgba(0, 0, 0, 0.09)"};
        color: {pal['muted']};
    }}
    QPushButton#RunButton {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border: none;
        border-radius: 7px;
        padding: 2px 9px;
        font-size: 12px;
        font-weight: 700;
    }}
    QPushButton#RunButton:hover {{
        background-color: {pal['accent_hover']};
    }}
    QPushButton#ToolButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 7px;
        padding: 3px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#ToolButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#ToolButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#ToolButton:disabled {{
        background-color: {"rgba(255, 255, 255, 0.02)" if is_dark else "rgba(0, 0, 0, 0.02)"};
        color: {"rgba(242, 242, 247, 0.26)" if is_dark else "rgba(29, 29, 31, 0.26)"};
        border: 1px solid {"rgba(255, 255, 255, 0.06)" if is_dark else "rgba(0, 0, 0, 0.07)"};
    }}
    QPushButton#PresetActionButton {{
        background-color: {pill_bg};
        color: {pal['text']};
        border: 1px solid {hairline};
        border-radius: 7px;
        padding: 0px 0px 1px 0px;
        font-size: 14px;
        font-weight: 600;
    }}
    QPushButton#PresetActionButton:enabled:hover {{
        border-color: {pal['accent']};
        color: {pal['accent']};
    }}
    QPushButton#PresetActionButton:disabled {{
        background-color: {"rgba(255, 255, 255, 0.02)" if is_dark else "rgba(0, 0, 0, 0.02)"};
        color: {"rgba(242, 242, 247, 0.26)" if is_dark else "rgba(29, 29, 31, 0.26)"};
        border: 1px solid {"rgba(255, 255, 255, 0.06)" if is_dark else "rgba(0, 0, 0, 0.07)"};
    }}
    QPushButton:disabled {{
        color: {"rgba(242, 242, 247, 0.30)" if is_dark else "rgba(29, 29, 31, 0.30)"};
        border-color: {"rgba(255, 255, 255, 0.06)" if is_dark else "rgba(0, 0, 0, 0.07)"};
    }}
    QPushButton#SegButton {{
        background-color: transparent;
        color: {pal['muted']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#SegButton:hover {{
        color: {pal['text']};
        background-color: {pill_bg};
    }}
    QPushButton#SegButton:checked {{
        background-color: {pal['accent']};
        color: {accent_fg};
        border-color: {pal['accent']};
    }}
    QPushButton#SegButton:disabled {{
        background-color: transparent;
        border-color: transparent;
        color: {"rgba(242, 242, 247, 0.25)" if is_dark else "rgba(29, 29, 31, 0.28)"};
    }}

    /* Modern Flat Document Tabs */
    QTabWidget::pane {{
        background-color: {pal['card_bg']};
        border: 1px solid {hairline};
        border-radius: 8px;
        top: 2px;
    }}
    QTabBar {{
        background: transparent;
    }}
    QTabBar::tab {{
        background-color: transparent;
        color: {pal['muted']};
        border: 1px solid transparent;
        border-radius: 6px;
        padding: 4px 11px;
        margin-right: 3px;
        margin-bottom: 2px;
        font-weight: 600;
        font-size: 11.5px;
    }}
    QTabBar::tab:hover {{
        color: {pal['text']};
        background-color: {pill_bg};
    }}
    QTabBar::tab:selected {{
        background-color: {pal['card_bg']};
        color: {pal['accent']};
        border: 1px solid {hairline};
    }}
    QTabWidget#CircuitTabs QTabBar::tab {{
        padding: 4px 7px;
        margin-right: 2px;
        font-size: 11px;
    }}

    /* BOM Table */
    QTableWidget {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        gridline-color: {hairline};
        border: 1px solid {hairline};
        border-radius: 8px;
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
        selection-background-color: {pal['accent']};
        selection-color: {accent_fg};
    }}
    QHeaderView::section {{
        background-color: {pal['panel_bg']};
        color: {pal['muted']};
        border: none;
        border-bottom: 1px solid {hairline};
        border-right: 1px solid {hairline};
        padding: 4px 4px;
        font-weight: 600;
        font-size: 10.5px;
    }}

    /* Status Bar & 1px Hairline Splitters */
    QStatusBar {{
        background-color: {pal['panel_bg']};
        color: {pal['muted']};
        border-top: 1px solid {hairline};
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11px;
    }}
    QSplitter::handle {{
        background-color: transparent;
        height: 6px;
        width: 6px;
    }}
    QSplitter::handle:hover {{
        background-color: {pal['accent']};
        border-radius: 3px;
    }}
    """
