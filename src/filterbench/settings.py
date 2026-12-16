"""Persistent user application settings for FilterBench (~/.filterbench/settings.json).

Pure-Python, zero-Qt schema with atomic writes and safe defaults so preferences
persist across desktop launches and remain inspectable in headless tests.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

VALID_THEMES = ("dark", "dark_gray", "light", "light_gray")
VALID_LANGUAGES = ("en", "ru")
VALID_LAYOUTS = ("side_by_side", "stacked", "circuit_only", "charts_only")
VALID_BODE_VIEWS = ("all", "mag", "phase", "gd")
VALID_RINGING_BANDS = (0.01, 0.02, 0.05)
VALID_SPICE_GRIDS = (1001, 4001)
VALID_DEFAULT_R0 = (50.0, 75.0, 600.0, 1000.0)
VALID_DISPLAY_DIGITS = (3, 4, 5)


@dataclass
class AppSettings:
    """User preferences persisted in ``~/.filterbench/settings.json``."""

    # Appearance & Workspace
    language: str = "en"
    theme: str = "dark"
    default_layout: str = "side_by_side"
    show_left_pane: bool = True
    show_right_pane: bool = True

    # Synthesis & Real-World Defaults
    default_r0: float = 50.0
    constant_q_default: bool = True
    auto_synthesize: bool = False
    display_digits: int = 4

    # Charts & Filter Ringing
    default_bode_view: str = "all"
    show_derived_points: bool = True
    show_base_overlay: bool = True
    ringing_settle_band: float = 0.02

    # Exports & Filenames
    auto_save_project: bool = False
    timestamp_filenames: bool = True
    spice_verify_points: int = 4001
    last_export_dir: str = ""

    def normalized(self) -> AppSettings:
        """Return a sanitized copy with every field clamped to valid domains."""
        lang_raw = str(self.language or "en").strip().lower()
        language = lang_raw if lang_raw in VALID_LANGUAGES else "en"
        theme = self.theme if self.theme in VALID_THEMES else "dark"
        layout = self.default_layout if self.default_layout in VALID_LAYOUTS else "side_by_side"
        bode = self.default_bode_view if self.default_bode_view in VALID_BODE_VIEWS else "all"
        try:
            r0 = float(self.default_r0)
            if not (0.01 <= r0 <= 1e7):
                r0 = 50.0
        except (TypeError, ValueError):
            r0 = 50.0
        try:
            band = float(self.ringing_settle_band)
            if band not in VALID_RINGING_BANDS:
                band = 0.02
        except (TypeError, ValueError):
            band = 0.02
        try:
            grid = int(self.spice_verify_points)
            if grid not in VALID_SPICE_GRIDS:
                grid = 4001
        except (TypeError, ValueError):
            grid = 4001
        try:
            digits = int(self.display_digits)
            if digits not in VALID_DISPLAY_DIGITS:
                digits = 4
        except (TypeError, ValueError):
            digits = 4
        last_exp = str(self.last_export_dir or "").strip()
        return AppSettings(
            language=language,
            theme=theme,
            default_layout=layout,
            show_left_pane=bool(self.show_left_pane),
            show_right_pane=bool(self.show_right_pane),
            default_r0=r0,
            constant_q_default=bool(self.constant_q_default),
            auto_synthesize=bool(self.auto_synthesize),
            display_digits=digits,
            default_bode_view=bode,
            show_derived_points=bool(self.show_derived_points),
            show_base_overlay=bool(self.show_base_overlay),
            ringing_settle_band=band,
            auto_save_project=bool(self.auto_save_project),
            timestamp_filenames=bool(self.timestamp_filenames),
            spice_verify_points=grid,
            last_export_dir=last_exp,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self.normalized())

    @classmethod
    def from_dict(cls, raw: Any) -> AppSettings:
        if not isinstance(raw, dict):
            return cls()
        base = cls().to_dict()
        for k in base:
            if k in raw:
                base[k] = raw[k]
        return cls(**base).normalized()


def default_settings() -> AppSettings:
    """Return a fresh :class:`AppSettings` instance with factory defaults."""
    return AppSettings()


def default_settings_path() -> Path:
    """Default user settings location (portable folder when frozen, else ``~/.filterbench/settings.json``)."""
    from .runtime import portable_data_dir

    pdir = portable_data_dir()
    if pdir is not None:
        return pdir / "settings.json"
    return Path.home() / ".filterbench" / "settings.json"


def load_settings(path: str | Path | None = None) -> AppSettings:
    """Load settings from disk, gracefully returning defaults if missing/corrupt."""
    src = Path(path) if path is not None else default_settings_path()
    if not src.exists():
        return default_settings()
    try:
        raw = json.loads(src.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default_settings()
    return AppSettings.from_dict(raw)


def save_settings(settings: AppSettings, path: str | Path | None = None) -> Path:
    """Atomically persist ``settings`` to JSON."""
    dest = Path(path) if path is not None else default_settings_path()
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(settings.to_dict(), indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".fb_settings_", suffix=".tmp", dir=str(dest.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return dest
