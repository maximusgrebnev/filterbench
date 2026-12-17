# FilterBench

**Multi-Domain Filter Synthesis, Analysis & Verification Suite** — open-source
desktop & CLI workbench for passive LC, active op-amp, RF matching, and digital
IIR/FIR filters.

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
- **Modern Desktop GUI (PySide6) + CLI:** Dark/light EDA workbench with live
  circuit schematics, ideal vs. real-world $S_{21}/S_{11}$ overlays, Bode,
  group delay, Smith, Polar, pole-zero, and time-domain plots.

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
uv run pytest                      # run verification suite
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
  lc_transforms.py   # Norton, pi<->T, element split, impedance/freq scaling
  singly_terminated.py # Cauer-I singly-terminated ladders (load/source/current)
  topology.py        # active biquads (SK, MFB, SVF, Twin-T, Tow-Thomas, AM)
  active_cascade.py  # pole/zero active cascade synthesis & 3-leg verifier
  allpass.py         # all-pass sections & delay equalizer synthesis
  matching.py        # L / Pi / T lumped impedance matching
  eseries.py         # IEC 60063 E6..E96 snapping & degradation report
  montecarlo.py      # sensitivity & Monte Carlo tolerance/yield engine
  digital.py         # IIR (bilinear/sampled) & FIR (windowed-sinc)
  exports.py         # Touchstone .s1p/.s2p & verified SPICE netlists
  spice_sim.py       # linear-AC MNA SPICE verifier (R/C/L/V/I/E/G)
  schematic.py       # UI-agnostic schematic IR for passive LC & active filters
  smith.py           # Smith chart conformal transforms & circles
  plotting.py        # matplotlib Bode / pole-zero / Smith / polar / time plots
  cli.py             # command-line interface (design/iir/fir/match/s2p/allpass/gui)
  ui/                # PySide6 modern EDA workbench (schematic + plots + exports)
tests/               # verification & regression test suite
```

## Documentation

- **Batch CLI & Production Guide:** [docs/BATCH_AND_PRODUCTION.md](docs/BATCH_AND_PRODUCTION.md) — headless execution, parallel shell & Python `ProcessPoolExecutor` batch pipelines, CI/CD quality gates, and throughput tuning.
- **In-App Handbook:** Launch `filterbench gui` and press `F1` (or click **Docs**) for interactive worked examples, real-world component guides, and Batch CLI recipes.

## Windows Portable `.exe`

FilterBench supports zero-install portable packaging for Windows 10/11 (x64):

- **Portable storage:** Frozen builds automatically store `settings.json`, custom `presets.json`, and Matplotlib's font cache inside `FilterBench_Data\` right beside `FilterBench.exe` (falling back to `%LOCALAPPDATA%\FilterBench` on read-only media) — no installer and no registry writes.
- **Build locally on Windows:** double-click [packaging/build_windows_portable.bat](packaging/build_windows_portable.bat) or run:
  ```powershell
  .\packaging\build_windows_portable.ps1 -Mode both
  ```
  Outputs both a single-file portable executable (`dist\release\FilterBench-Portable-v0.1.4-win64.exe`) and a fast-launch portable archive (`dist\release\FilterBench-Portable-v0.1.4-win64.zip`) with `SHA256SUMS.txt`.
- **Automated Cloud Build (from macOS/Linux):** trigger the GitHub Actions workflow [.github/workflows/build-windows-portable.yml](.github/workflows/build-windows-portable.yml) (`Run workflow` or push a `v*` tag) to build and smoke-test native Windows x64 binaries on `windows-latest`.

## macOS Application Bundle (`.app` / `.dmg` — Apple Silicon & Intel)

Build native macOS `.app` bundles and compressed drag-to-Applications `.dmg` installers directly on macOS (supports `arm64`, Intel `x86_64` natively or via Rosetta 2 on Apple Silicon, or `both`):

```bash
./packaging/build_macos_dmg.sh --arch both
```

Outputs `dist/release/FilterBench-v0.1.4-macos-arm64.dmg`, `dist/release/FilterBench-v0.1.4-macos-x86_64.dmg`, and `SHA256SUMS-macos.txt`. Inside a macOS `.app` bundle, settings and custom presets persist in `~/.filterbench/` across upgrades without modifying the signed `.app` bundle. Automated CI builds for both architectures run via [.github/workflows/build-macos.yml](.github/workflows/build-macos.yml).

## Linux (`.AppImage` & Portable `.tar.gz`)

FilterBench supports native Linux packaging (Ubuntu/Debian/Fedora/Arch, X11 & Wayland):

- **Build locally on Linux:**
  ```bash
  ./packaging/build_linux.sh --mode both
  ```
  Outputs a fast-launch portable archive (`dist/release/FilterBench-v0.1.4-linux-<arch>.tar.gz`) and, when `appimagetool` is installed (or `$APPIMAGETOOL` is set), a self-contained `dist/release/FilterBench-v0.1.4-linux-<arch>.AppImage` with `SHA256SUMS-linux.txt` (pass `--mode onefile` for a single standalone ELF binary).
- **Desktop launcher & file associations:** Extract the tarball and run `./install_desktop_entry.sh` (no `sudo` needed) to register the monochrome icon, application launcher, and `.fbench.json` / `.ftr` / `.tfr` MIME associations under `~/.local/share/`.
- **Data persistence:** Extracted portable tarballs store `settings.json`, `presets.json`, and Matplotlib caches inside `FilterBench_Data/` beside the binary; `.AppImage` builds store user data persistently under `~/.filterbench/` and `~/.cache/filterbench/` across upgrades.
- **Automated Cloud Build (from macOS/Windows):** trigger the GitHub Actions workflow [.github/workflows/build-linux.yml](.github/workflows/build-linux.yml) (`Run workflow` or push a `v*` tag) to build and smoke-test Linux x86_64 `.AppImage` and `.tar.gz` artifacts on `ubuntu-24.04`.

## License

Licensed under the **Apache License, Version 2.0** — see [LICENSE](LICENSE) and
[NOTICE](NOTICE). Third-party GUI bindings (`PySide6`) are dynamically linked
under LGPLv3.
