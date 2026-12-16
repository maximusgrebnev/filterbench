#!/usr/bin/env bash
# Build native macOS FilterBench.app and compressed drag-to-Applications .dmg.
#
# Usage:
#   ./packaging/build_macos_dmg.sh [--skip-tests]
set -euo pipefail

SKIP_TESTS=0
for arg in "$@"; do
    case "$arg" in
        --skip-tests) SKIP_TESTS=1 ;;
        -h|--help)
            echo "Usage: $0 [--skip-tests]"
            exit 0
            ;;
        *)
            echo "Unknown option: $arg" >&2
            exit 2
            ;;
    esac
done

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

ARCH="$(uname -m)"
echo "=== FilterBench macOS .app / .dmg Build ==="
echo "Repo root : $REPO_ROOT"
echo "Arch      : $ARCH"

# 1. Sync Python environment (prefer uv)
if command -v uv >/dev/null 2>&1; then
    echo "[1/4] Syncing dependencies with uv..."
    uv sync --group gui --group dev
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

# 2. Smoke tests
if [[ "$SKIP_TESTS" -eq 0 ]]; then
    echo "[2/4] Running packaging & runtime smoke tests..."
    QT_QPA_PLATFORM=offscreen "$PY_EXE" -m pytest tests/test_runtime_portable.py tests/test_eseries.py -q
fi

# 3. Build FilterBench.app via PyInstaller
echo "[3/4] Building FilterBench.app..."
export FILTERBENCH_VERSION="$VERSION"
"$PY_EXE" -m PyInstaller --clean --noconfirm "$REPO_ROOT/packaging/filterbench_macos.spec"

APP_BUNDLE="$REPO_ROOT/dist/FilterBench.app"
if [[ ! -d "$APP_BUNDLE" ]]; then
    echo "error: expected bundle not found: $APP_BUNDLE" >&2
    exit 1
fi

# Ad-hoc sign the bundle so Apple Silicon macOS executes cleanly without Mach-O signature errors
echo "Ad-hoc signing FilterBench.app..."
codesign --force --deep --sign - "$APP_BUNDLE"

# 4. Package drag-to-Applications .dmg
echo "[4/4] Creating compressed .dmg image..."
RELEASE_DIR="$REPO_ROOT/dist/release"
mkdir -p "$RELEASE_DIR"
DMG_NAME="FilterBench-v${VERSION}-macos-${ARCH}.dmg"
DMG_PATH="$RELEASE_DIR/$DMG_NAME"
rm -f "$DMG_PATH"

STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/filterbench-dmg.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

cp -R "$APP_BUNDLE" "$STAGE_DIR/FilterBench.app"
ln -s /Applications "$STAGE_DIR/Applications"

hdiutil create \
    -volname "FilterBench v${VERSION}" \
    -srcfolder "$STAGE_DIR" \
    -ov \
    -format UDZO \
    -imagekey zlib-level=9 \
    "$DMG_PATH"

# Generate SHA-256 checksums for all macOS release artifacts
(
    cd "$RELEASE_DIR"
    shasum -a 256 "$DMG_NAME" > "SHA256SUMS-macos.txt"
)

echo ""
echo "=== Build Complete ==="
ls -lh "$DMG_PATH"
cat "$RELEASE_DIR/SHA256SUMS-macos.txt"
