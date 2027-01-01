<p align="center">
  <a href="https://filterbench.org/">
    <img src="docs/github-header.png" alt="FilterBench — Electronic Filter Synthesis. Self-Verified Before Hardware." width="100%" />
  </a>
</p>

<p align="center">
  <a href="https://filterbench.org/"><strong>Website</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/maximusgrebnev/filterbench/releases/latest"><strong>Downloads (v0.2.2)</strong></a> &nbsp;·&nbsp;
  <a href="docs/README.md"><strong>Documentation</strong></a> &nbsp;·&nbsp;
  <a href="docs/ROADMAP.md"><strong>Roadmap (v0.2 → v1.0)</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/maximusgrebnev/filterbench/releases/latest/download/FilterBench_Overview_Brochure.pdf"><strong>Brochure PDF (EN)</strong></a> &nbsp;·&nbsp;
  <a href="https://github.com/maximusgrebnev/filterbench/releases/latest/download/FilterBench_Overview_Brochure_RU.pdf"><strong>PDF (RU)</strong></a> &nbsp;·&nbsp;
  <a href="LICENSE"><strong>Apache-2.0</strong></a>
</p>

# FilterBench

**Electronic Filter Synthesis & Analog/RF EDA Workbench** — open-source
desktop & CLI tool for passive LC ladders, active op-amp SPICE circuits, RF
impedance matching, and digital IIR/FIR signal processing.

> **Engineering contract:** every synthesized circuit is *self-verifying* —
> passive LC ladders (doubly- and singly-terminated) are re-analyzed through an
> ABCD cascade engine against their defining target; active cascades pass
> pole/zero/grid verification; exported active SPICE netlists are re-parsed and
> simulated via an internal linear-AC MNA solver before shipping.

## Capabilities

- **7 Analog Approximations:** Butterworth, Chebyshev I, Chebyshev II, Elliptic
  (Cauer), Bessel, Gaussian, and Legendre (Papoulis Class L) — across Lowpass,
  Highpass, Bandpass, Bandstop, and Asymmetrical Bandpass (LP·HP cascade), with
  auto-order synthesis and user transmission-zero notches.
- **Passive LC Synthesis:** Doubly-terminated (equal & unequal $R_S \neq R_L$
  via Darlington) and singly-terminated (load, source, open current source across
  5 families: Butterworth, Chebyshev I $\le 33$, Bessel $\le 21$, Gaussian $\le 19$,
  Legendre $\le 25$) LC ladders for LP/HP/BP/BS; Chebyshev I up to arbitrary
  order; Elliptic & Chebyshev II minimum-inductor ($\pi$) and minimum-capacitor
  (T) ladders (odd orders $N = 3..11$ via exact Darlington/Fujisawa zero-shifting);
  coupled-resonator shunt-C/series-C & equal-inductor Norton BP; balanced
  differential mode; finite inductor $Q_L$ & capacitor $Q_C$ loss + DCR/SRF/ESL
  parasitics; independent E-series (`E6`–`E96`) snapping & Discrete Fit; Norton,
  $\pi \leftrightarrow T$, element splitting & scaling transforms; S-parameters
  ($S_{11}, S_{21}$) & Monte Carlo yield analysis.
- **Active Op-Amp Synthesis:** Pole/zero-driven active cascade engine
  (even and odd orders across all 7 families — Sallen-Key LP/HP, MFB LP/BP,
  Notch Summer, Tow-Thomas, Akerberg-Mossberg, Twin-T, 1st-order RC/CR, Gain
  stages) + sensitivity/Monte Carlo + MNA-verified SPICE netlist export (CLI
  `--spice` and GUI export button).
- **RF & Delay Tools:** Lumped L/Pi/T impedance matching, Smith &
  polar charts, Touchstone `.s1p`/`.s2p` reader & writer, all-pass delay
  equalizers.
- **Digital Filters:** IIR (bilinear with prewarping, impulse-invariant,
  step-invariant, matched-z) and FIR (windowed-sinc: Rectangular, Hann,
  Hamming, Blackman, Kaiser).
- **Modern Desktop GUI (PySide6) + CLI:** Dark/light EDA workbench with full
  bilingual **EN / RU** interface, live vector schematics, 34 grouped built-in
  presets, ideal vs. real-world $S_{21}/S_{11}$ overlays, Bode, group delay,
  Smith, Polar, pole-zero/taps, and step/impulse/ringing plots, `.ftr`/`.tfr`
  import, `.fbench.json` project save/load, and printable multi-page vector PDF
  engineering dossiers.

## Quick start

```bash
# Install with uv (recommended for development)
uv sync --group gui --group dev

# Or install via pip with GUI extras
pip install "filterbench[gui]"

# CLI examples
# Passive LC ladder (odd-order N=7 elliptic RF lowpass with finite Q_L / Q_C)
uv run filterbench design --approx elliptic --type lowpass --order 7 --cutoff 58e6 --rp 0.08 --rs 50 --lc --r0 50 --lc-q 130 --lc-q-cap 300 --lc-q-const
# Active op-amp cascade (--components builds active biquad stages, supporting both even and odd orders)
uv run filterbench design --approx elliptic --type lowpass --order 6 --cutoff 1000 --components
# Singly-terminated passive LC ladder (load-terminated Butterworth)
uv run filterbench design --approx butterworth --type lowpass --order 3 --cutoff 1000 --lc --st load --r0 50
# Digital IIR & FIR filters
uv run filterbench iir --approx chebyshev2 --type bandstop --order 5 --cutoff 400 --cutoff2 2500 --fs 8000
uv run filterbench fir --taps 65 --cutoff 2000 --fs 48000 --window hamming
uv run filterbench gui             # launch desktop workbench
QT_QPA_PLATFORM=offscreen uv run pytest  # run verification suite (headless-safe)
```

## Architecture

```
src/filterbench/
  core/              # pure numpy/scipy synthesis & analysis (no GUI deps)
    spec.py          # FilterSpec input model
    prototype.py     # analog prototypes (7 families) + frequency transforms
    response.py      # frequency-response evaluation (mag / phase / group delay)
    tf.py            # transfer-function polynomials & formatting
    timedomain.py    # frequency-normalized step / impulse responses
    autoorder.py     # direct-verification minimum-order search
    gaussian_lp.py   # Gaussian prototype poles
    legendre_lp.py   # Legendre (Papoulis Class L) prototype poles
  lc.py              # passive LC data model, Butterworth ladders & ABCD/Q engine
  lc_chebyshev.py    # Chebyshev I recursion + Cauer + ABCD gate
  lc_elliptic.py     # Elliptic / Chebyshev II resonant-arm LC ladders (odd N=3..11)
  lc_band.py         # LP->BP/BS element & Foster-I resonant band transforms
  lc_coupled.py      # coupled-resonator shunt-C/series-C & equal-inductor Norton BP
  lc_transforms.py   # Norton, pi<->T, element split, impedance/freq scaling, balanced
  lc_tuning.py       # Discrete Fit E-series LC ladder optimizer
  singly_terminated.py # Cauer-I singly-terminated ladders (load/source/current)
  topology.py        # active biquads (SK, MFB, SVF, Twin-T, Tow-Thomas, AM)
  active_cascade.py  # pole/zero active cascade synthesis & 3-leg verifier
  allpass.py         # all-pass sections & delay equalizer synthesis
  matching.py        # L / Pi / T lumped impedance matching
  eseries.py         # IEC 60063 E6..E96 snapping & degradation report
  montecarlo.py      # sensitivity & Monte Carlo tolerance/yield engine
  digital.py         # IIR (bilinear/sampled) & FIR (windowed-sinc)
  exports.py         # Touchstone .s1p/.s2p & verified SPICE netlists
  ftr_import.py      # legacy .ftr / .tfr filter specification importer
  pdf_report.py      # bilingual EN/RU vector PDF dossier & log localization
  presets.py         # 34 grouped built-in EN/RU presets + custom presets
  project.py         # schema-validated .fbench.json workspace persistence
  settings.py        # persisted user preferences (theme, language, defaults)
  runtime.py         # frozen / portable data directory resolution
  spice_sim.py       # linear-AC MNA SPICE verifier (R/C/L/V/I/E/G)
  schematic.py       # UI-agnostic schematic IR for passive LC & active filters
  smith.py           # Smith chart conformal transforms & circles
  plotting.py        # matplotlib Bode / pole-zero / Smith / polar / time plots
  cli.py             # command-line interface (design/iir/fir/match/s2p/allpass/gui)
  ui/                # PySide6 bilingual EDA workbench (schematic + plots + exports)
tests/               # verification, oracle, audit & regression test suite
```

## Documentation

Browse the complete **[Documentation Bundle Index](docs/README.md)**:

- **Architecture & Data Flow:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — layered architecture diagrams, headless/GUI boundary, synthesis pipelines, data models, and packaging runtime.
- **Components & Modules Reference:** [docs/MODULES_REFERENCE.md](docs/MODULES_REFERENCE.md) — file-by-file catalog of all `core/`, engine, `ui/`, and `packaging/` modules and test mappings.
- **Mathematical Reference:** [docs/MATH_REFERENCE.md](docs/MATH_REFERENCE.md) — formulas, normalization conventions, LC/Darlington/ST/active/digital/RF math, and realizability theorems.
- **Complete CLI Reference:** [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md) — all 7 subcommands, every flag, mutual-exclusion rules, exit codes, and verified recipes.
- **Validation & Proof Methodology:** [docs/VALIDATION_AND_PROOF.md](docs/VALIDATION_AND_PROOF.md) — 6-layer verification pyramid, independent mathematical/SPICE/SciPy oracles, quantitative acceptance thresholds, and change-type sign-off matrix.
- **Agent & Contributor Engineering Guide:** [AGENTS.md](AGENTS.md) — rules for modifying modules, keeping CLI/GUI/EN-RU/exports synchronized, and proving correctness after every update.
- **Batch CLI & Production Guide:** [docs/BATCH_AND_PRODUCTION.md](docs/BATCH_AND_PRODUCTION.md) — headless execution, parallel shell & Python `ProcessPoolExecutor` batch pipelines, CI/CD quality gates, and throughput tuning.
- **File Formats & Interoperability:** [docs/FILE_FORMATS.md](docs/FILE_FORMATS.md) — `.fbench.json`, Touchstone `.s1p`/`.s2p`, MNA-verified SPICE netlists, `.ftr`/`.tfr` import, and CSV/SVG/PDF exports.
- **Dependencies & Release Process:** [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md) · [docs/RELEASE.md](docs/RELEASE.md) · [CHANGELOG.md](CHANGELOG.md) — license inventory, cross-platform packaging gates, and release history.
- **Strategic Roadmap (`v0.2` → `v1.0`) & Agent Plans:** [docs/ROADMAP.md](docs/ROADMAP.md) · [Track A2b Agent Plan](docs/plans/v0.2.1_track_a2b/README.md) — production-grade filter CAD scorecard, approved Track A1 → A2 → A2b → B → C → Distributed RF sequence, and audited implementation specs.
- **Feature Tracking & Engineering Verification Log:** [docs/FEATURE_TRACKING.md](docs/FEATURE_TRACKING.md) — shipped capability matrix, realizability theorems, and chronological verification log.
- **In-App Handbook:** Launch `filterbench gui` and press `F1` (or click **Docs**) for interactive worked examples, architecture & math guides, real-world component guides, and complete CLI recipes (EN & RU).

## Windows Portable `.exe`

FilterBench supports zero-install portable packaging for Windows 10/11 (x64):

- **Portable storage:** Frozen builds automatically store `settings.json`, custom `presets.json`, and Matplotlib's font cache inside `FilterBench_Data\` right beside `FilterBench.exe` (falling back to `%LOCALAPPDATA%\FilterBench` on read-only media) — no installer and no registry writes.
- **Build locally on Windows:** double-click [packaging/build_windows_portable.bat](packaging/build_windows_portable.bat) or run:
  ```powershell
  .\packaging\build_windows_portable.ps1 -Mode both
  ```
  Outputs both a single-file portable executable (`dist\release\FilterBench-Portable-v0.2.2-win64.exe`) and a fast-launch portable archive (`dist\release\FilterBench-Portable-v0.2.2-win64.zip`) with `SHA256SUMS.txt`.
- **Automated Cloud Build (from macOS/Linux):** trigger the GitHub Actions workflow [.github/workflows/build-windows-portable.yml](.github/workflows/build-windows-portable.yml) (`Run workflow` or push a `v*` tag) to build and smoke-test native Windows x64 binaries on `windows-latest`.

## macOS Application Bundle (`.app` / `.dmg` — Apple Silicon & Intel)

Install directly via Homebrew (installs both `/Applications/FilterBench.app` and the `filterbench` CLI):

```bash
brew install --cask --no-quarantine maximusgrebnev/tap/filterbench
```

Or build native macOS `.app` bundles and compressed drag-to-Applications `.dmg` installers directly on macOS (supports `arm64`, Intel `x86_64` natively or via Rosetta 2 on Apple Silicon, or `both`):

```bash
./packaging/build_macos_dmg.sh --arch both
```

Outputs `dist/release/FilterBench-v0.2.2-macos-arm64.dmg`, `dist/release/FilterBench-v0.2.2-macos-x86_64.dmg`, and `SHA256SUMS-macos.txt`. Inside a macOS `.app` bundle, settings and custom presets persist in `~/.filterbench/` across upgrades without modifying the signed `.app` bundle. Automated CI builds for both architectures run via [.github/workflows/build-macos.yml](.github/workflows/build-macos.yml).

## Linux (`.AppImage` & Portable `.tar.gz`)

FilterBench supports native Linux packaging (Ubuntu/Debian/Fedora/Arch, X11 & Wayland):

- **Build locally on Linux:**
  ```bash
  ./packaging/build_linux.sh --mode both
  ```
  Outputs a fast-launch portable archive (`dist/release/FilterBench-v0.2.2-linux-<arch>.tar.gz`) and, when `appimagetool` is installed (or `$APPIMAGETOOL` is set), a self-contained `dist/release/FilterBench-v0.2.2-linux-<arch>.AppImage` with `SHA256SUMS-linux.txt` (pass `--mode onefile` for a single standalone ELF binary).
- **Desktop launcher & file associations:** Extract the tarball and run `./install_desktop_entry.sh` (no `sudo` needed) to register the monochrome icon, application launcher, and `.fbench.json` / `.ftr` / `.tfr` MIME associations under `~/.local/share/`.
- **Data persistence:** Extracted portable tarballs store `settings.json`, `presets.json`, and Matplotlib caches inside `FilterBench_Data/` beside the binary; `.AppImage` builds store user data persistently under `~/.filterbench/` and `~/.cache/filterbench/` across upgrades.
- **Automated Cloud Build (from macOS/Windows):** trigger the GitHub Actions workflow [.github/workflows/build-linux.yml](.github/workflows/build-linux.yml) (`Run workflow` or push a `v*` tag) to build and smoke-test Linux x86_64 `.AppImage` and `.tar.gz` artifacts on `ubuntu-24.04`.

## First Launch & Verification Notes

- **Windows Defender SmartScreen:** Until Authenticode signing is active, Windows may display *"Unknown publisher"* on newly downloaded releases. Verify the binary against `SHA256SUMS.txt` from the [GitHub Release](https://github.com/maximusgrebnev/filterbench/releases/latest), then choose **More info → Run anyway**.
- **macOS Gatekeeper:** macOS `.dmg` builds are ad-hoc signed (not yet notarized). After dragging `FilterBench.app` to `/Applications`, clear the download quarantine attribute if prompted: `xattr -cr /Applications/FilterBench.app`.

## Code Signing Policy & Security

Free Windows code signing is provided by [SignPath.io](https://signpath.io/), certificate by [SignPath Foundation](https://signpath.org/) (application in progress). FilterBench runs 100% offline with zero telemetry. See [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md) and [SECURITY.md](SECURITY.md) for build provenance, team roles, privacy, and vulnerability reporting.

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and
[NOTICE](NOTICE). Third-party GUI bindings (`PySide6`) are dynamically linked
under LGPLv3.
