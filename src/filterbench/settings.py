"""Persistent user application settings for FilterBench (~/.filterbench/settings.json).

Pure-Python, zero-Qt schema with atomic writes and safe defaults so preferences
persist across desktop launches and remain inspectable in headless tests.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

VALID_THEMES = ("dark", "dark_gray", "sodium_amber", "light", "light_gray")
VALID_COLOR_SCHEMES = (
    "default",
    "nordic_slate",
    "soft_cobalt",
    "graphite",
    "sage_teal",
    "forest_olive",
    "warm_amber",
    "soft_violet",
)
VALID_LANGUAGES = ("en", "ru")
VALID_LAYOUTS = ("side_by_side", "stacked", "circuit_only", "charts_only")
VALID_RIGHT_PANELS = ("help", "copilot")
VALID_BODE_VIEWS = ("all", "mag", "phase", "gd")
VALID_RINGING_BANDS = (0.01, 0.02, 0.05)
VALID_SPICE_GRIDS = (1001, 4001)
VALID_DEFAULT_R0 = (50.0, 75.0, 600.0, 1000.0)
VALID_DISPLAY_DIGITS = (3, 4, 5)
DEFAULT_AI_MAX_STEPS: int = 32
MAX_AI_MAX_STEPS: int = 99
AI_PERMISSION_SCOPES = (
    "workspace_write",
    "external_files",
    "local_network",
    "internet",
)
VALID_AI_PERMISSION_MODES = ("auto", "ask", "deny")
VALID_AI_EFFORT_LEVELS = (
    "auto",
    "none",
    "minimal",
    "low",
    "medium",
    "high",
    "xhigh",
    "max",
)

_HEX_COLOR_RE = re.compile(r"^#?(?:[0-9a-fA-F]{3}|[0-9a-fA-F]{6})$")


def default_ai_permissions() -> dict[str, str]:
    """Safe default AI Copilot permission policy.

    - ``workspace_write``: ``auto`` — writing designs/exports inside the active
      thread's own project folder requires no friction.
    - ``external_files``: ``ask`` — reading or writing paths outside the active
      thread folder prompts the user inline.
    - ``local_network``: ``auto`` — connecting to localhost / LAN servers
      (Ollama, LM Studio, llama.cpp, local OpenAI-compatible servers) works
      immediately.
    - ``internet``: ``ask`` — contacting public Internet LLM APIs or web tools
      prompts the user inline before sending data.
    """
    return {
        "workspace_write": "auto",
        "external_files": "ask",
        "local_network": "auto",
        "internet": "ask",
    }


def normalize_ai_permissions(raw: Any) -> dict[str, str]:
    """Normalize a permission policy mapping to valid scopes and modes."""
    base = default_ai_permissions()
    if isinstance(raw, dict):
        for scope in AI_PERMISSION_SCOPES:
            val = str(raw.get(scope, "")).strip().lower()
            if val in VALID_AI_PERMISSION_MODES:
                base[scope] = val
    return base


def normalize_ai_effort(value: Any) -> str:
    """Normalize a reasoning-effort key to one of :data:`VALID_AI_EFFORT_LEVELS`."""
    raw = str(value or "auto").strip().lower()
    if raw in VALID_AI_EFFORT_LEVELS:
        return raw
    if raw in ("off", "disabled", "0"):
        return "none"
    if raw in ("default", ""):
        return "auto"
    return "auto"


def default_ai_workspace_dir() -> Path:
    """Default root directory for persistent AI Copilot thread project folders."""
    from .runtime import portable_data_dir

    pdir = portable_data_dir()
    if pdir is not None:
        return pdir / "AI_Projects"
    docs = Path.home() / "Documents"
    if docs.is_dir():
        return docs / "FilterBench" / "AI_Projects"
    return Path.home() / "FilterBench" / "AI_Projects"


def normalize_color_scheme(value: Any) -> str:
    """Return a valid color scheme key (defaults to ``'default'``)."""
    raw = str(value or "default").strip().lower()
    return raw if raw in VALID_COLOR_SCHEMES else "default"


def normalize_hex_color(value: Any) -> str:
    """Return normalized ``#RRGGBB`` uppercase hex color, or ``''`` if empty/invalid."""
    s = str(value or "").strip()
    if not s or not _HEX_COLOR_RE.match(s):
        return ""
    h = s.lstrip("#").upper()
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return f"#{h}"


@dataclass
class AppSettings:
    """User preferences persisted in ``~/.filterbench/settings.json``."""

    # Appearance & Workspace
    language: str = "en"
    theme: str = "dark"
    color_scheme: str = "default"
    accent_color: str = ""
    text_color: str = ""
    muted_text_color: str = ""
    default_layout: str = "side_by_side"
    show_left_pane: bool = True
    show_right_pane: bool = True
    right_panel_mode: str = "copilot"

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

    # AI Copilot & MCP Connector (empty model list by default)
    ai_opencode_config: str = ""
    ai_active_model: str = ""
    ai_reasoning_effort: str = "auto"
    ai_max_steps: int = DEFAULT_AI_MAX_STEPS
    ai_workspace_dir: str = ""
    ai_permissions: dict[str, str] = field(default_factory=default_ai_permissions)

    def normalized(self) -> AppSettings:
        """Return a sanitized copy with every field clamped to valid domains."""
        lang_raw = str(self.language or "en").strip().lower()
        language = lang_raw if lang_raw in VALID_LANGUAGES else "en"
        theme = self.theme if self.theme in VALID_THEMES else "dark"
        color_scheme = normalize_color_scheme(self.color_scheme)
        accent_color = normalize_hex_color(self.accent_color)
        text_color = normalize_hex_color(self.text_color)
        muted_text_color = normalize_hex_color(self.muted_text_color)
        layout = self.default_layout if self.default_layout in VALID_LAYOUTS else "side_by_side"
        rp_raw = str(self.right_panel_mode or "copilot").strip().lower()
        right_panel_mode = rp_raw if rp_raw in VALID_RIGHT_PANELS else "copilot"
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
        ai_cfg = str(self.ai_opencode_config or "")
        ai_model = str(self.ai_active_model or "").strip()
        ai_effort = normalize_ai_effort(self.ai_reasoning_effort)
        try:
            ai_steps = int(self.ai_max_steps)
        except (TypeError, ValueError):
            ai_steps = DEFAULT_AI_MAX_STEPS
        ai_steps = max(1, min(MAX_AI_MAX_STEPS, ai_steps))
        ai_ws = str(self.ai_workspace_dir or "").strip()
        ai_perms = normalize_ai_permissions(self.ai_permissions)
        return AppSettings(
            language=language,
            theme=theme,
            color_scheme=color_scheme,
            accent_color=accent_color,
            text_color=text_color,
            muted_text_color=muted_text_color,
            default_layout=layout,
            show_left_pane=bool(self.show_left_pane),
            show_right_pane=bool(self.show_right_pane),
            right_panel_mode=right_panel_mode,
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
            ai_opencode_config=ai_cfg,
            ai_active_model=ai_model,
            ai_reasoning_effort=ai_effort,
            ai_max_steps=ai_steps,
            ai_workspace_dir=ai_ws,
            ai_permissions=ai_perms,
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
