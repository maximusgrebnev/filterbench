#!/usr/bin/env bash
# Build native Linux FilterBench portable .tar.gz archive and/or .AppImage.
#
# Usage:
#   ./packaging/build_linux.sh [--mode both|tarball|appimage|onefile] [--skip-tests]
set -euo pipefail

MODE="both"
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode)
            MODE="${2:-}"
            shift 2
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--mode both|tarball|appimage|onefile] [--skip-tests]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

case "$MODE" in
    both|tarball|appimage|onefile) ;;
    *)
        echo "error: invalid --mode '$MODE' (expected both|tarball|appimage|onefile)" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ARCH="$(uname -m)"
echo "=== FilterBench Linux Build ==="
echo "Repo root : $REPO_ROOT"
echo "Arch      : $ARCH"
echo "Mode      : $MODE"

# 1. Sync Python environment (prefer uv)
if command -v uv >/dev/null 2>&1; then
    echo "[1/4] Syncing dependencies with uv..."
    uv sync --group gui --group dev --extra ai
    PY_EXE="$REPO_ROOT/.venv/bin/python"
else
    PY_EXE="$REPO_ROOT/.venv/bin/python"
    if [[ ! -x "$PY_EXE" ]]; then
        echo "error: .venv not found and uv is not installed." >&2
        exit 1
    fi
fi

VERSION="$("$PY_EXE" -c 'import filterbench; print(filterbench.__version__)')"
echo "Package version: v$VERSION"

ICON_PNG="$REPO_ROOT/src/filterbench/ui/assets/filterbench_icon.png"
ICON_SVG="$REPO_ROOT/src/filterbench/ui/assets/filterbench_icon.svg"
if [[ ! -f "$ICON_PNG" || ! -f "$ICON_SVG" ]]; then
    echo "error: monochrome icon assets missing in src/filterbench/ui/assets/" >&2
    exit 1
fi
echo "App icons      : $ICON_PNG, $ICON_SVG"

# 2. Smoke tests
if [[ "$SKIP_TESTS" -eq 0 ]]; then
    echo "[2/4] Running packaging & runtime smoke tests..."
    QT_QPA_PLATFORM=offscreen "$PY_EXE" -m pytest \
        tests/test_runtime_portable.py \
        tests/test_ftr_import.py \
        tests/test_eseries.py -q
fi

RELEASE_DIR="$REPO_ROOT/dist/release"
mkdir -p "$RELEASE_DIR"

# Optional standalone single-file ELF build
if [[ "$MODE" == "onefile" ]]; then
    echo "[3/4] Building standalone single-file Linux ELF..."
    export FILTERBENCH_BUNDLE_MODE="onefile"
    export FILTERBENCH_EXE_NAME="FilterBench-Portable-v${VERSION}-linux-${ARCH}"
    "$PY_EXE" -m PyInstaller --clean --noconfirm "$REPO_ROOT/packaging/filterbench_linux.spec"

    OUT_BIN="$REPO_ROOT/dist/${FILTERBENCH_EXE_NAME}"
    if [[ ! -x "$OUT_BIN" ]]; then
        echo "error: expected single-file binary not found: $OUT_BIN" >&2
        exit 1
    fi
    cp -f "$OUT_BIN" "$RELEASE_DIR/"
else
    # 3. Build fast-launch PyInstaller onedir bundle (used by both .tar.gz and .AppImage)
    echo "[3/4] Building Linux onedir bundle via PyInstaller..."
    export FILTERBENCH_BUNDLE_MODE="onedir"
    export FILTERBENCH_EXE_NAME="FilterBench"
    "$PY_EXE" -m PyInstaller --clean --noconfirm "$REPO_ROOT/packaging/filterbench_linux.spec"

    BUNDLE_DIR="$REPO_ROOT/dist/FilterBench"
    if [[ ! -x "$BUNDLE_DIR/FilterBench" ]]; then
        echo "error: expected executable not found: $BUNDLE_DIR/FilterBench" >&2
        exit 1
    fi

    # Copy Freedesktop desktop/MIME/installer files alongside executable
    cp -f "$REPO_ROOT/packaging/linux/org.filterbench.workbench.desktop" "$BUNDLE_DIR/"
    cp -f "$REPO_ROOT/packaging/linux/org.filterbench.workbench.xml" "$BUNDLE_DIR/"
    cp -f "$REPO_ROOT/packaging/linux/install_desktop_entry.sh" "$BUNDLE_DIR/"
    chmod +x "$BUNDLE_DIR/install_desktop_entry.sh"
    cp -f "$REPO_ROOT/LICENSE" "$REPO_ROOT/NOTICE" "$BUNDLE_DIR/"
    mkdir -p "$BUNDLE_DIR/FilterBench_Data"

    # 4a. Portable .tar.gz archive
    if [[ "$MODE" == "both" || "$MODE" == "tarball" ]]; then
        echo "[4/4] Packaging portable .tar.gz archive..."
        TAR_NAME="FilterBench-v${VERSION}-linux-${ARCH}.tar.gz"
        TAR_PATH="$RELEASE_DIR/$TAR_NAME"
        rm -f "$TAR_PATH"
        tar -C "$REPO_ROOT/dist" -czf "$TAR_PATH" "FilterBench"
        echo "Built portable tarball: $TAR_PATH"
    fi

    # 4b. AppImage bundle (requires appimagetool in PATH or $APPIMAGETOOL)
    if [[ "$MODE" == "both" || "$MODE" == "appimage" ]]; then
        TOOL="${APPIMAGETOOL:-$(command -v appimagetool || true)}"
        if [[ -z "$TOOL" ]]; then
            if [[ "$MODE" == "appimage" ]]; then
                echo "error: appimagetool not found in PATH (set APPIMAGETOOL or install appimagetool)." >&2
                exit 1
            fi
            echo "note: appimagetool not found — skipping .AppImage (portable .tar.gz built successfully)."
        else
            echo "[4/4] Building AppImage with $TOOL..."
            APPDIR="$(mktemp -d "${TMPDIR:-/tmp}/filterbench-appdir.XXXXXX")"
            trap 'rm -rf "$APPDIR"' EXIT

            mkdir -p \
                "$APPDIR/usr/lib/filterbench" \
                "$APPDIR/usr/share/applications" \
                "$APPDIR/usr/share/icons/hicolor/256x256/apps" \
                "$APPDIR/usr/share/icons/hicolor/scalable/apps" \
                "$APPDIR/usr/share/mime/packages"

            cp -a "$BUNDLE_DIR/." "$APPDIR/usr/lib/filterbench/"
            rm -rf "$APPDIR/usr/lib/filterbench/FilterBench_Data"

            cp -f "$REPO_ROOT/packaging/linux/org.filterbench.workbench.desktop" "$APPDIR/org.filterbench.workbench.desktop"
            cp -f "$REPO_ROOT/packaging/linux/org.filterbench.workbench.desktop" "$APPDIR/usr/share/applications/org.filterbench.workbench.desktop"
            cp -f "$REPO_ROOT/packaging/linux/org.filterbench.workbench.xml" "$APPDIR/usr/share/mime/packages/org.filterbench.workbench.xml"

            # Monochrome icons (AppImage root + hicolor 256px & scalable SVG)
            cp -f "$ICON_PNG" "$APPDIR/org.filterbench.workbench.png"
            cp -f "$ICON_PNG" "$APPDIR/.DirIcon"
            cp -f "$ICON_PNG" "$APPDIR/usr/share/icons/hicolor/256x256/apps/org.filterbench.workbench.png"
            cp -f "$ICON_SVG" "$APPDIR/usr/share/icons/hicolor/scalable/apps/org.filterbench.workbench.svg"

            cat > "$APPDIR/AppRun" <<'APPRUN_EOF'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "${0}")")"
export XDG_DATA_DIRS="${HERE}/usr/share:${XDG_DATA_DIRS:-/usr/local/share:/usr/share}"
exec "${HERE}/usr/lib/filterbench/FilterBench" "$@"
APPRUN_EOF
            chmod +x "$APPDIR/AppRun"
            # mktemp -d creates mode 0700; modern appimagetool enforces >=0755 across AppDir
            chmod 0755 "$APPDIR"
            chmod -R a+rX "$APPDIR"
            chmod a+rx "$APPDIR/AppRun"

            APPIMAGE_NAME="FilterBench-v${VERSION}-linux-${ARCH}.AppImage"
            APPIMAGE_PATH="$RELEASE_DIR/$APPIMAGE_NAME"
            rm -f "$APPIMAGE_PATH"

            ARCH="$ARCH" "$TOOL" --appimage-extract-and-run "$APPDIR" "$APPIMAGE_PATH" \
                || ARCH="$ARCH" "$TOOL" "$APPDIR" "$APPIMAGE_PATH"
            chmod +x "$APPIMAGE_PATH"
            echo "Built AppImage: $APPIMAGE_PATH"
        fi
    fi
fi

# Generate SHA-256 checksums for all Linux release artifacts
(
    cd "$RELEASE_DIR"
    shopt -s nullglob
    LINUX_FILES=(FilterBench-*-linux-* FilterBench-Portable-*-linux-*)
    if [[ ${#LINUX_FILES[@]} -gt 0 ]]; then
        if command -v sha256sum >/dev/null 2>&1; then
            sha256sum "${LINUX_FILES[@]}" > "SHA256SUMS-linux.txt"
        else
            shasum -a 256 "${LINUX_FILES[@]}" > "SHA256SUMS-linux.txt"
        fi
    fi
)

echo ""
echo "=== Build Complete ==="
ls -lh "$RELEASE_DIR"/*linux* 2>/dev/null || ls -lh "$RELEASE_DIR"
if [[ -f "$RELEASE_DIR/SHA256SUMS-linux.txt" ]]; then
    cat "$RELEASE_DIR/SHA256SUMS-linux.txt"
fi
