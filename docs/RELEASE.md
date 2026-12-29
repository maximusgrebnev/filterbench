# FilterBench — Release Process & Packaging Guide

---

## 1. Versioning

- **Single source of truth:** `pyproject.toml → version` (read dynamically by
  `filterbench.__version__`, PyInstaller version info, and GitHub Actions
  workflows).
- **Release sequence:** Track A1 (`v0.2.0`) → Track A2 (`v0.2.1`) → Track A2b
  (`v0.2.1` DSP Workbench) → Track B (`v0.3.0`) → Track C (`v0.4.0`–`v0.5.0`) →
  `v1.0.0` (see [docs/ROADMAP.md](ROADMAP.md)).

---

## 2. Mandatory Pre-Release Verification Gates

Every release tag (`v*`) MUST pass the full sign-off contract in
[AGENTS.md](../AGENTS.md) §7 before publishing:

```bash
# 1. Full verification, oracle, audit, i18n & 34-preset workflow suite
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg .venv/bin/pytest -q

# 2. Targeted localization & RU leak check
QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg .venv/bin/pytest tests/test_i18n.py tests/test_all_presets_workflow.py -q

# 3. Headless CLI smoke check (zero GUI imports required)
MPLBACKEND=Agg .venv/bin/filterbench design \
  --approx elliptic --type lowpass --order 7 --cutoff 58e6 --rp 0.08 --rs 50 \
  --lc --r0 50 --no-plot-file
```

- Dual-surface docs sync (`README.md`, `CHANGELOG.md`, `docs/*.md`,
  `ui/docs_dialog.py`, `ui/i18n.py`, and right-panel context help) must already
  be updated before tagging.

---

## 3. Cross-Platform Desktop Artifacts & CI Workflows

All official release binaries are built in reproducible GitHub Actions workflows
triggered from tagged commits (`v*`) or manual dispatch:

| Platform | Script / Spec | GitHub Actions Workflow | Artifacts & Checksums |
|---|---|---|---|
| **Windows x64** | `packaging/build_windows_portable.ps1` (`filterbench_win_portable.spec`) | `.github/workflows/build-windows-portable.yml` | `FilterBench-Portable-v*-win64.exe`, `FilterBench-Portable-v*-win64.zip`, `SHA256SUMS.txt` |
| **macOS (arm64 + x86_64)** | `packaging/build_macos_dmg.sh` (`filterbench_macos.spec`) | `.github/workflows/build-macos.yml` | `FilterBench-v*-macos-arm64.dmg`, `FilterBench-v*-macos-x86_64.dmg`, `SHA256SUMS-macos.txt` (+ Homebrew Cask update) |
| **Linux x86_64** | `packaging/build_linux.sh` (`filterbench_linux.spec`) | `.github/workflows/build-linux.yml` | `FilterBench-v*-linux-x86_64.AppImage`, `FilterBench-v*-linux-x86_64.tar.gz`, `SHA256SUMS-linux.txt` |
| **Python Package** | `pyproject.toml` (`hatchling`) | Local / PyPI upload | sdist `.tar.gz` + headless wheel `.whl` (`PySide6` optional via `[gui]`) |

### Local Build Commands
- **Windows:** `.\packaging\build_windows_portable.ps1 -Mode both`
- **macOS:** `./packaging/build_macos_dmg.sh --arch both`
- **Linux:** `./packaging/build_linux.sh --mode both`

---

## 4. Code Signing, Checksums & Security

- **SHA-256 verification:** Every platform workflow generates and attaches
  `SHA256SUMS*.txt` to the GitHub Release.
- **Windows signing:** Governed by [CODE_SIGNING_POLICY.md](../CODE_SIGNING_POLICY.md)
  (SignPath Foundation policy — only public CI builds from tagged commits are
  eligible for signing, with explicit maintainer approval).
- **Vulnerability reporting:** See [SECURITY.md](../SECURITY.md).

---

## 5. Manual Release Steps (Never Automated)

1. Bump `version` in `pyproject.toml`, `packaging/version_info.txt`, and
   `README.md` download/artifact references; move `[Unreleased]` entries in
   [CHANGELOG.md](../CHANGELOG.md) under the new version + date.
2. Run the full verification gates in §2 and confirm a clean `git status -s`.
3. Create and push the release tag (`git tag v<version> && git push origin v<version>`).
4. Verify all three GitHub Actions build workflows finish green, confirm
   `SHA256SUMS*.txt` attachments, and publish the GitHub Release (plus Homebrew
   Cask bump if applicable).
