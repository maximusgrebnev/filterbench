#!/usr/bin/env bash
# Build native macOS FilterBench.app and compressed drag-to-Applications .dmg
# for Apple Silicon (arm64), Intel (x86_64 via native host or Rosetta 2), or both.
#
# Usage:
#   ./packaging/build_macos_dmg.sh [--arch arm64|x86_64|both] [--skip-tests]
set -euo pipefail

HOST_ARCH="$(uname -m)"
ARCH_MODE="$HOST_ARCH"
SKIP_TESTS=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            ARCH_MODE="${2:-}"
            shift 2
            ;;
        --skip-tests)
            SKIP_TESTS=1
            shift
            ;;
        -h|--help)
            echo "Usage: $0 [--arch arm64|x86_64|both] [--skip-tests]"
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;
    esac
done

case "$ARCH_MODE" in
    arm64)  TARGETS=(arm64) ;;
    x86_64) TARGETS=(x86_64) ;;
    both)   TARGETS=(arm64 x86_64) ;;
    *)
        echo "error: invalid --arch '$ARCH_MODE' (expected arm64|x86_64|both)" >&2
        exit 2
        ;;
esac

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

RELEASE_DIR="$REPO_ROOT/dist/release"
mkdir -p "$RELEASE_DIR"

echo "=== FilterBench macOS .app / .dmg Build ==="
echo "Repo root : $REPO_ROOT"
echo "Host arch : $HOST_ARCH"
echo "Targets   : ${TARGETS[*]}"

build_for_arch() {
    local TARGET_ARCH="$1"
    local VENV_DIR PY_EXE USE_ROSETTA=0

    run_target() {
        if [[ "$USE_ROSETTA" -eq 1 ]]; then
            arch -x86_64 "$@"
        else
            "$@"
        fi
    }

    echo ""
    echo "------------------------------------------------------------"
    echo "Building macOS target: $TARGET_ARCH"
    echo "------------------------------------------------------------"

    if [[ "$TARGET_ARCH" == "$HOST_ARCH" ]]; then
        VENV_DIR="$REPO_ROOT/.venv"
        if command -v uv >/dev/null 2>&1; then
            echo "[1/4] Syncing native ($TARGET_ARCH) dependencies with uv..."
            UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync --group gui --group dev --extra ai
        elif [[ ! -x "$VENV_DIR/bin/python" ]]; then
            echo "error: $VENV_DIR not found and uv is not installed." >&2
            exit 1
        fi
    elif [[ "$HOST_ARCH" == "arm64" && "$TARGET_ARCH" == "x86_64" ]]; then
        if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
            echo "error: Rosetta 2 is required to build x86_64 on Apple Silicon (run: softwareupdate --install-rosetta)." >&2
            exit 1
        fi
        if ! command -v uv >/dev/null 2>&1; then
            echo "error: uv is required to provision isolated x86_64 Python 3.12 environment." >&2
            exit 1
        fi
        VENV_DIR="$REPO_ROOT/.venv-x86_64"
        USE_ROSETTA=1
        echo "[1/4] Syncing isolated Intel (x86_64) dependencies via uv + Rosetta 2..."
        UV_PROJECT_ENVIRONMENT="$VENV_DIR" uv sync \
            --group gui --group dev --extra ai \
            --python cpython-3.12-macos-x86_64-none
    else
        echo "error: cannot build $TARGET_ARCH on host $HOST_ARCH." >&2
        exit 1
    fi

    PY_EXE="$VENV_DIR/bin/python"
    local PY_ARCH VERSION
    PY_ARCH="$(run_target "$PY_EXE" -c 'import platform; print(platform.machine())')"
    if [[ "$PY_ARCH" != "$TARGET_ARCH" ]]; then
        echo "error: expected Python arch '$TARGET_ARCH', got '$PY_ARCH' ($PY_EXE)" >&2
        exit 1
    fi
    VERSION="$(run_target "$PY_EXE" -c 'import filterbench; print(filterbench.__version__)')"
    echo "Python arch    : $PY_ARCH"
    echo "Package version: v$VERSION"

    # 2. Smoke tests
    if [[ "$SKIP_TESTS" -eq 0 ]]; then
        echo "[2/4] Running packaging & runtime smoke tests ($TARGET_ARCH)..."
        QT_QPA_PLATFORM=offscreen run_target "$PY_EXE" -m pytest \
            tests/test_runtime_portable.py tests/test_ftr_import.py tests/test_eseries.py -q
    fi

    # 3. Build FilterBench.app via PyInstaller in isolated per-arch work/dist dirs
    local WORK_DIR="$REPO_ROOT/build/filterbench_macos_${TARGET_ARCH}"
    local DIST_DIR="$REPO_ROOT/dist/macos-${TARGET_ARCH}"
    echo "[3/4] Building FilterBench.app ($TARGET_ARCH)..."
    FILTERBENCH_VERSION="$VERSION" \
    FILTERBENCH_TARGET_ARCH="$TARGET_ARCH" \
        run_target "$PY_EXE" -m PyInstaller \
            --clean --noconfirm \
            --workpath "$WORK_DIR" \
            --distpath "$DIST_DIR" \
            "$REPO_ROOT/packaging/filterbench_macos.spec"

    local APP_BUNDLE="$DIST_DIR/FilterBench.app"
    if [[ ! -d "$APP_BUNDLE" ]]; then
        echo "error: expected bundle not found: $APP_BUNDLE" >&2
        exit 1
    fi

    # Verify compiled binary Mach-O architecture
    local BIN_PATH="$APP_BUNDLE/Contents/MacOS/FilterBench"
    local BUILT_ARCHS
    BUILT_ARCHS="$(lipo -archs "$BIN_PATH")"
    echo "Mach-O archs   : $BUILT_ARCHS"
    if [[ "$BUILT_ARCHS" != *"$TARGET_ARCH"* ]]; then
        echo "error: binary $BIN_PATH does not contain expected arch $TARGET_ARCH (got: $BUILT_ARCHS)" >&2
        exit 1
    fi

    # Ad-hoc sign bundle so macOS executes cleanly without Mach-O signature errors
    echo "Ad-hoc signing FilterBench.app ($TARGET_ARCH)..."
    codesign --force --deep --sign - "$APP_BUNDLE"

    # Smoke-test the frozen CLI inside the signed bundle
    echo "Smoke-testing signed FilterBench binary ($TARGET_ARCH)..."
    QT_QPA_PLATFORM=offscreen run_target "$BIN_PATH" --version

    # Keep dist/FilterBench.app pointing to the host-arch bundle for convenience
    if [[ "$TARGET_ARCH" == "$HOST_ARCH" ]]; then
        rm -rf "$REPO_ROOT/dist/FilterBench.app"
        cp -R "$APP_BUNDLE" "$REPO_ROOT/dist/FilterBench.app"
    fi

    # 4. Package compressed drag-to-Applications .dmg
    echo "[4/4] Creating compressed .dmg image ($TARGET_ARCH)..."
    local DMG_NAME="FilterBench-v${VERSION}-macos-${TARGET_ARCH}.dmg"
    local DMG_PATH="$RELEASE_DIR/$DMG_NAME"
    rm -f "$DMG_PATH"

    local STAGE_DIR
    STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/filterbench-dmg-${TARGET_ARCH}.XXXXXX")"
    cp -R "$APP_BUNDLE" "$STAGE_DIR/FilterBench.app"
    ln -s /Applications "$STAGE_DIR/Applications"

    hdiutil create \
        -volname "FilterBench v${VERSION}" \
        -srcfolder "$STAGE_DIR" \
        -ov \
        -format UDZO \
        -imagekey zlib-level=9 \
        "$DMG_PATH"
    rm -rf "$STAGE_DIR"
    echo "Created: $DMG_PATH"
}

for tgt in "${TARGETS[@]}"; do
    build_for_arch "$tgt"
done

# Generate SHA-256 checksums for all macOS release .dmg artifacts
(
    cd "$RELEASE_DIR"
    shopt -s nullglob
    DMGS=(FilterBench-*-macos-*.dmg)
    if [[ ${#DMGS[@]} -gt 0 ]]; then
        shasum -a 256 "${DMGS[@]}" > "SHA256SUMS-macos.txt"
    fi
)

echo ""
echo "=== Build Complete ==="
ls -lh "$RELEASE_DIR"/*macos*.dmg
cat "$RELEASE_DIR/SHA256SUMS-macos.txt"
