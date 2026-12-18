"""Runtime environment, frozen-bundle asset resolution, and portable data paths.

Handles both standard Python installations and frozen PyInstaller bundles
(such as the standalone Windows Portable ``FilterBench.exe``):

- **Assets**: resolves ``filterbench/ui/assets`` from ``sys._MEIPASS`` when
  frozen so SVG icons and branding assets always load cleanly on Windows/macOS/Linux.
- **Portable data storage**: when running as a frozen executable (or when
  ``FILTERBENCH_PORTABLE=1`` is set), stores ``settings.json``, ``presets.json``,
  and Matplotlib's font cache in ``<exe_dir>/FilterBench_Data/`` so users can
  carry their entire FilterBench configuration on a USB drive or folder with
  zero registry writes. Falls back gracefully to OS user-data directories if the
  executable directory is read-only.
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

__all__ = [
    "is_frozen",
    "is_macos_app_bundle",
    "is_linux_appimage",
    "is_portable_mode",
    "executable_dir",
    "ui_assets_dir",
    "portable_data_dir",
    "ensure_utf8_stdio",
    "configure_portable_environment",
]


def is_frozen() -> bool:
    """Return ``True`` when running inside a PyInstaller frozen executable."""
    return bool(getattr(sys, "frozen", False))


def executable_dir() -> Path:
    """Directory containing the running executable (or CWD when unfrozen)."""
    if is_frozen():
        return Path(sys.executable).resolve().parent
    return Path.cwd().resolve()


def is_macos_app_bundle() -> bool:
    """Return ``True`` when running inside a macOS ``.app/Contents/MacOS`` bundle."""
    if not is_frozen() or sys.platform != "darwin":
        return False
    exe_dir = executable_dir()
    return (
        exe_dir.name == "MacOS"
        and exe_dir.parent.name == "Contents"
        and exe_dir.parent.parent.suffix == ".app"
    )


def is_linux_appimage() -> bool:
    """Return ``True`` when running inside a Linux AppImage mount."""
    if not sys.platform.startswith("linux"):
        return False
    return bool(os.environ.get("APPIMAGE") or os.environ.get("APPDIR"))


def is_portable_mode() -> bool:
    """Return ``True`` if FilterBench should store user data beside the app.

    Enabled automatically for standalone frozen executables (such as Windows
    portable ``FilterBench.exe`` or extracted Linux portable tarballs), or when
    ``FILTERBENCH_PORTABLE=1``. Disabled by default inside a macOS ``.app``
    bundle or a Linux ``.AppImage`` (read-only mount) so user settings and
    presets persist in the user's home/XDG config directory across upgrades.
    """
    env_flag = os.environ.get("FILTERBENCH_PORTABLE", "").strip().lower()
    if env_flag in ("0", "false", "no", "off"):
        return False
    if env_flag in ("1", "true", "yes", "on"):
        return True
    if is_macos_app_bundle() or is_linux_appimage():
        return False
    if is_frozen():
        return True
    return False


def _dir_is_writable(directory: Path) -> bool:
    """Safely probe whether ``directory`` can be created and written to."""
    try:
        directory.mkdir(parents=True, exist_ok=True)
        fd, probe = tempfile.mkstemp(prefix=".fb_write_check_", dir=str(directory))
        os.close(fd)
        os.unlink(probe)
        return True
    except OSError:
        return False


def _os_fallback_data_dir() -> Path:
    """Standard per-user fallback when the portable folder is read-only."""
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "FilterBench"
    elif sys.platform.startswith("linux"):
        xdg_cfg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        if xdg_cfg:
            return Path(xdg_cfg).expanduser() / "filterbench"
    return Path.home() / ".filterbench"


def portable_data_dir() -> Path | None:
    """Return the portable data directory when portable mode is active, else ``None``.

    Honors an explicit ``FILTERBENCH_DATA_DIR`` override first; otherwise uses
    ``<exe_dir>/FilterBench_Data`` (if writable) with an automatic fallback to
    ``%LOCALAPPDATA%\\FilterBench`` / ``~/.filterbench`` on read-only media.
    """
    explicit = os.environ.get("FILTERBENCH_DATA_DIR", "").strip()
    if explicit:
        return Path(explicit).expanduser().resolve()
    if not is_portable_mode():
        return None
    cand = executable_dir() / "FilterBench_Data"
    if _dir_is_writable(cand):
        return cand
    return _os_fallback_data_dir()


def ui_assets_dir() -> Path:
    """Resolve ``filterbench/ui/assets`` cleanly in source and frozen builds."""
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        cand = Path(meipass) / "filterbench" / "ui" / "assets"
        if cand.is_dir():
            return cand
        cand_flat = Path(meipass) / "assets"
        if cand_flat.is_dir():
            return cand_flat
    return Path(__file__).resolve().parent / "ui" / "assets"


def ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr for UTF-8 (with safe fallback) on legacy consoles.

    Prevents ``UnicodeEncodeError`` (e.g., ``'charmap' codec can't encode '\\u03a9'``)
    when printing engineering symbols (Ω, µ, ±, π, ✓) or Cyrillic text on
    Windows consoles/pipes configured with single-byte code pages (cp1252/cp437).
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        enc = (getattr(stream, "encoding", "") or "").lower().replace("_", "-")
        if enc in ("utf-8", "utf8"):
            continue
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            try:
                reconf(encoding="utf-8", errors="replace")
            except (OSError, ValueError):
                try:
                    reconf(errors="replace")
                except (OSError, ValueError):
                    pass


def configure_portable_environment() -> Path | None:
    """Keep Matplotlib's font cache inside the portable, macOS, or Linux XDG cache directory when frozen."""
    ensure_utf8_stdio()
    data_dir = portable_data_dir()
    if data_dir is not None and "MPLCONFIGDIR" not in os.environ:
        mpl_dir = data_dir / "mplconfig"
        try:
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)
        except OSError:
            pass
    elif is_macos_app_bundle() and "MPLCONFIGDIR" not in os.environ:
        mpl_dir = Path.home() / "Library" / "Caches" / "FilterBench" / "mplconfig"
        try:
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)
        except OSError:
            pass
    elif is_linux_appimage() and "MPLCONFIGDIR" not in os.environ:
        xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
        cache_base = Path(xdg_cache).expanduser() if xdg_cache else (Path.home() / ".cache")
        mpl_dir = cache_base / "filterbench" / "mplconfig"
        try:
            mpl_dir.mkdir(parents=True, exist_ok=True)
            os.environ["MPLCONFIGDIR"] = str(mpl_dir)
        except OSError:
            pass
    return data_dir
