#!/usr/bin/env bash
# Register FilterBench desktop launcher, monochrome icon, and .fbench.json/.ftr/.tfr
# MIME types for the current user (no root privileges required).
#
# Usage:
#   ./install_desktop_entry.sh [--uninstall]
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

XDG_DATA="${XDG_DATA_HOME:-$HOME/.local/share}"
APP_DIR="$XDG_DATA/applications"
ICON_PNG_DIR="$XDG_DATA/icons/hicolor/256x256/apps"
ICON_SVG_DIR="$XDG_DATA/icons/hicolor/scalable/apps"
MIME_DIR="$XDG_DATA/mime/packages"

DESKTOP_DST="$APP_DIR/org.filterbench.workbench.desktop"
ICON_PNG_DST="$ICON_PNG_DIR/org.filterbench.workbench.png"
ICON_SVG_DST="$ICON_SVG_DIR/org.filterbench.workbench.svg"
MIME_DST="$MIME_DIR/org.filterbench.workbench.xml"

if [[ "${1:-}" == "--uninstall" ]]; then
    rm -f "$DESKTOP_DST" "$ICON_PNG_DST" "$ICON_SVG_DST" "$MIME_DST"
    command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
    command -v update-mime-database >/dev/null 2>&1 && update-mime-database "$XDG_DATA/mime" >/dev/null 2>&1 || true
    command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$XDG_DATA/icons/hicolor" >/dev/null 2>&1 || true
    echo "Removed FilterBench desktop entry and icons from $XDG_DATA."
    exit 0
fi

# Locate FilterBench executable & icons (works inside extracted tarball OR repo packaging/linux/)
if [[ -x "$SCRIPT_DIR/FilterBench" ]]; then
    BUNDLE_ROOT="$SCRIPT_DIR"
    EXE_PATH="$BUNDLE_ROOT/FilterBench"
    ASSETS_DIR="$BUNDLE_ROOT/_internal/filterbench/ui/assets"
    DESKTOP_SRC="$BUNDLE_ROOT/org.filterbench.workbench.desktop"
    MIME_SRC="$BUNDLE_ROOT/org.filterbench.workbench.xml"
elif [[ -x "$SCRIPT_DIR/../FilterBench" ]]; then
    BUNDLE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
    EXE_PATH="$BUNDLE_ROOT/FilterBench"
    ASSETS_DIR="$BUNDLE_ROOT/_internal/filterbench/ui/assets"
    DESKTOP_SRC="$SCRIPT_DIR/org.filterbench.workbench.desktop"
    MIME_SRC="$SCRIPT_DIR/org.filterbench.workbench.xml"
else
    # Source checkout fallback (uses .venv/bin/filterbench-gui)
    REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
    EXE_PATH="$REPO_ROOT/.venv/bin/filterbench-gui"
    ASSETS_DIR="$REPO_ROOT/src/filterbench/ui/assets"
    DESKTOP_SRC="$SCRIPT_DIR/org.filterbench.workbench.desktop"
    MIME_SRC="$SCRIPT_DIR/org.filterbench.workbench.xml"
fi

if [[ ! -x "$EXE_PATH" ]]; then
    echo "error: FilterBench executable not found at $EXE_PATH" >&2
    exit 1
fi

mkdir -p "$APP_DIR" "$ICON_PNG_DIR" "$ICON_SVG_DIR" "$MIME_DIR"

# Install monochrome icons (256x256 PNG + scalable SVG)
if [[ -f "$ASSETS_DIR/filterbench_icon.png" ]]; then
    cp "$ASSETS_DIR/filterbench_icon.png" "$ICON_PNG_DST"
fi
if [[ -f "$ASSETS_DIR/filterbench_icon.svg" ]]; then
    cp "$ASSETS_DIR/filterbench_icon.svg" "$ICON_SVG_DST"
fi

# Install desktop launcher pointing to the exact executable path
sed "s|^Exec=.*|Exec=\"$EXE_PATH\" %F|" "$DESKTOP_SRC" > "$DESKTOP_DST"
chmod +x "$DESKTOP_DST"

# Register MIME associations (.fbench.json, .ftr, .tfr)
if [[ -f "$MIME_SRC" ]]; then
    cp "$MIME_SRC" "$MIME_DST"
fi

command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$APP_DIR" >/dev/null 2>&1 || true
command -v update-mime-database >/dev/null 2>&1 && update-mime-database "$XDG_DATA/mime" >/dev/null 2>&1 || true
command -v gtk-update-icon-cache >/dev/null 2>&1 && gtk-update-icon-cache -f -t "$XDG_DATA/icons/hicolor" >/dev/null 2>&1 || true

echo "Installed FilterBench desktop entry -> $DESKTOP_DST"
echo "Executable: $EXE_PATH"
