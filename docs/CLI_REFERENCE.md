# FilterBench — Complete CLI Execution Reference

Complete reference for the `filterbench` command-line interface (`src/filterbench/cli.py`), covering all **7 subcommands**, every flag, defaults, validation & mutual-exclusion rules, exit codes, and verified real-world recipes.

---

## 1. Global Usage, Environment & Exit Codes

```bash
filterbench [-h] [--version] {design,fir,iir,match,s2p,allpass,gui} ...
```

| Environment Variable | Recommended Value (Headless / Batch) | Effect |
|---|---|---|
| `MPLBACKEND` | `Agg` | Disables interactive Matplotlib GUI backends on servers/CI |
| `OMP_NUM_THREADS`, `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS`, `VECLIB_MAXIMUM_THREADS` | `1` | Prevents BLAS thread oversubscription in parallel batch pipelines |
| `QT_QPA_PLATFORM` | `offscreen` | Required only when running Qt GUI tests headlessly |

| Exit Code | Meaning |
|---|---|
| **`0`** | Synthesis, verification gates (ABCD / 3-leg active / MNA SPICE / passivity), and all requested exports succeeded |
| **`2`** | Argument parse error, orphan or mutually exclusive flag, non-finite/out-of-domain parameter, structural impossibility theorem refusal, or verification gate failure (`error: ...` printed to `stderr`) |

---

## 2. Subcommand: `filterbench design`

Analog filter synthesis, analysis, Passive LC (doubly- & singly-terminated, coupled-resonator, balanced, lossy/parasitic, discrete-fit, circuit transforms), Active Op-Amp cascades, Monte Carlo, and exports.

### 2.1 Core Specification & Output Flags

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--approx` | `butterworth`, `chebyshev1`, `chebyshev2`, `elliptic`, `bessel`, `gaussian`, `legendre` | `butterworth` | Analog approximation family |
| `--type` | `lowpass`, `highpass`, `bandpass`, `bandstop` | `lowpass` | Filter response type |
| `--order` | positive int or `auto` | `4` | Prototype order (or `auto` meeting `rp`/`rs`/`fstop`; refused for Bessel & Cheb-II) |
| `--asym` | flag | off | Frequency-asymmetrical bandpass LP·HP cascade (`--order` = LP leg, `--order-hi` = HP leg; incompatible with `--lc` and `--order auto`) |
| `--order-hi` | positive int | — | HP-leg order for `--asym` |
| `--cutoff` | float (Hz, **required**) | — | Cutoff frequency (LP/HP) or lower band edge $f_1$ (BP/BS) |
| `--cutoff2` | float (Hz) | — | Upper band edge $f_2$ (required for `bandpass` / `bandstop`) |
| `--rp` | float (dB) | `0.5` | Passband ripple (Chebyshev I / Elliptic / auto-order) |
| `--rs` | float (dB) | `40.0` | Stopband attenuation (Chebyshev II / Elliptic / auto-order) |
| `--fstop` | float (Hz) | — | Stopband edge (required for `--order auto`) |
| `--plot PATH` | file path | — | Write Bode/pole-zero PNG figure |
| `--csv PATH` | file path | — | Write frequency-response sweep CSV (`f_hz, mag_db, phase_deg, group_delay_s`) |
| `--time PATH` | file path | — | Write step/impulse response PNG figure |
| `--no-plot-file` | flag | off | Suppress default PNG plot generation (recommended for fast batch CLI) |

### 2.2 Passive LC Ladder Flags (require `--lc`)

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--lc` | flag | off | Synthesize a verified passive LC ladder (incompatible with `--asym` and active `--spice`) |
| `--r0` | float ($\Omega$, $> 0$) | `50.0` | Source (and default load) termination impedance |
| `--r-load` | float ($\Omega$, $> 0$) | `= --r0` | Independent load termination $R_L$ for unequal-termination Darlington / Elliptic / Coupled BP synthesis |
| `--lc-topology` | `pi`, `t` | `pi` | Dual ladder form (`pi` = shunt-first / min-L; `t` = series-first / min-C) |
| `--st` | `load`, `source`, `current` | — | Singly-terminated Cauer-I LC ladder (`load`: $R_S=0, R_L=R_0$; `source`: $R_S=R_0, R_L=\infty$; `current`: $R_S=\infty, R_L=R_0$). Incompatible with `--lc-coupled`, `--lc-balanced`, `--lc-dcr/srf/esl`, `--lc-fit/-c`, `--lc-zero-order`, `--lc-sequence-zeros`, `--lc-split/norton/pi-to-t/t-to-pi`, `--lc-s2p`, `--lc-mc` |
| `--lc-coupled` | `shunt-c`, `series-c`, `equal-l` | — | RF bandpass equal-inductor topologies (requires `bandpass` + `--lc`) |
| `--lc-target-l H` | float (H, $> 0$) | — | Target common inductor value for `--lc-coupled` (requires `--lc-end-coupled`) |
| `--lc-end-coupled` | flag | off | Add capacitive end-coupling inverters to `--lc-coupled` BP |
| `--lc-swap-end-lc` | flag | off | Swap end L/C placement on `--lc-coupled` BP |
| `--lc-balanced` | flag | off | Derive balanced differential LC ladder (splits series arms $Z/2$ across `+`/`−` rails) |
| `--lc-q` | float ($> 0$) | — | Finite inductor quality factor $Q_L$ |
| `--lc-q-cap` | float ($> 0$) | — | Finite capacitor quality factor $Q_C$ |
| `--lc-q-const` | flag | off | Use constant-Q RF loss model ($R_L(\omega)=\omega L/Q_L$) instead of fixed-$f_0$ ESR |
| `--lc-dcr OHM` | float ($\ge 0$) | — | Inductor winding DC resistance ($\Omega$) |
| `--lc-srf HZ` | float ($> 0$) | — | Inductor self-resonant frequency (Hz, modeled via parallel $C_{\text{par}}$) |
| `--lc-esl H` | float ($\ge 0$) | — | Capacitor equivalent series inductance (H) |
| `--lc-eseries` | `E6`, `E12`, `E24`, `E48`, `E96` | — | Round all LC elements to an IEC 60063 series & report degradation |
| `--lc-eseries-l` | `E6`..`E96` | — | Override E-series for inductors only |
| `--lc-eseries-c` | `E6`..`E96` | — | Override E-series for capacitors only |
| `--lc-fit` | flag | off | Run Discrete Fit optimizer: lock inductors to E-series (`--lc-eseries-l`/`--lc-eseries`, default `E12`) and optimize capacitors |
| `--lc-fit-c` | `E6`..`E96` | — | Optional discrete E-series for optimized capacitors under `--lc-fit` |
| `--lc-zero-order I,J,...` | comma-separated indices | — | Explicit zero-extraction tank permutation (odd-$N$ Elliptic / Cheb-II) |
| `--lc-sequence-zeros` | flag | off | Evaluate and rank all realizable tank permutations (odd-$N$ Elliptic / Cheb-II) |
| `--lc-split IDX:COUNT` | repeatable | — | Split pure element at 0-based `IDX` into `COUNT` equal arms |
| `--lc-norton IDX:N[:SIDE]` | repeatable | — | Apply Norton transform at series arm `IDX` with turns ratio `N` (`side=load\|source`) |
| `--lc-pi-to-t IDX` | repeatable | — | Convert 3-element same-family $\pi$ window starting at `IDX` to exact $T$ |
| `--lc-t-to-pi IDX` | repeatable | — | Convert 3-element same-family $T$ window starting at `IDX` to exact $\pi$ |
| `--lc-mc N` | int ($> 0$) | — | Run $N$-sample element-tolerance Monte Carlo analysis |
| `--lc-mc-tol` | float ($\%$) | `5.0` | Per-element tolerance percentage for `--lc-mc` |
| `--lc-seed` | int | — | RNG seed for reproducible `--lc-mc` results |
| `--lc-s2p PATH` | file path | — | Export Touchstone v1 `.s2p` (`HZ S RI`, requires equal $R_S \approx R_L$) |
| `--lc-spice PATH` | file path | — | Export passive LC SPICE netlist (`.cir`, includes loss, parasitics & balanced rails) |

**Unified LC Post-Processing Order:** Exact Synthesis (or `--lc-coupled`) → `--lc-zero-order` / `--lc-sequence-zeros` → Circuit Transforms (`--lc-split` / `--lc-norton` / `--lc-pi-to-t` / `--lc-t-to-pi`) → `--lc-balanced` → Finite Q (`--lc-q`/`--lc-q-cap`/`--lc-q-const`) & Parasitics (`--lc-dcr`/`--lc-srf`/`--lc-esl`) → E-Series (`--lc-eseries*`) or `--lc-fit` → `--lc-mc` → `--lc-s2p` & `--lc-spice`.

### 2.3 Active Op-Amp Flags (require `--components` or `--spice`)

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--components` | flag | off | Synthesize & verify per-stage active op-amp cascade |
| `--cap CAP` | float (F, $> 0$) | `10e-9` | Reference capacitor value for stage synthesis |
| `--active-topo` | `auto`, `mfb`, `tow_thomas`, `akerberg_mossberg`, `state_variable` | `auto` | 2nd-order biquad architecture (`auto` = Sallen-Key / MFB) |
| `--notch-hz F1,F2,...` | comma-separated Hz | — | Cascade user transmission-zero notch stages at $\pm j 2\pi f$ |
| `--notch-q` | float ($> 0.5$) | `10.0` | Pole $Q$ of `--notch-hz` notch stages |
| `--active-eseries-r` | `E6`..`E96` | — | Snap active resistors to IEC E-series and report degradation |
| `--active-eseries-c` | `E6`..`E96` | — | Snap active capacitors to IEC E-series and report degradation |
| `--spice PATH` | file path | — | Write active SPICE `.cir` netlist **and verify by MNA AC simulation** (4,001 pts $\le 10^{-10}$; incompatible with `--lc`/`--st`) |

---

## 3. Subcommand: `filterbench iir`

Digital IIR filter synthesis via s-to-z transformations.

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--approx` | 7 analog families | `butterworth` | Prototype approximation |
| `--type` | `lowpass`, `highpass`, `bandpass`, `bandstop` | `lowpass` | Response type |
| `--order` | int or `auto` | `4` | Prototype order |
| `--asym` / `--order-hi` | flag / int | off | Asymmetrical LP·HP digital cascade |
| `--cutoff` (**required**) | float (Hz, $< f_s/2$) | — | Digital cutoff or lower band edge |
| `--cutoff2` | float (Hz, $< f_s/2$) | — | Upper band edge (BP/BS) |
| `--rp` / `--rs` / `--fstop` | float | `0.5` / `40.0` / — | Passband ripple, stopband attenuation, stopband edge |
| `--fs` (**required**) | float (Hz, $> 0$) | — | Sample rate |
| `--method` | `bilinear`, `impulse-invariant`, `step-invariant`, `matched-z` | `bilinear` | s-to-z transform (sampled transforms enforce strict $(0, f_s/2)$ critical frequencies and distinct poles) |
| `--plot` / `--csv` / `--time` | file paths | — | Export PNG Bode, CSV sweep, or step/impulse PNG |

---

## 4. Subcommand: `filterbench fir`

Windowed-sinc linear-phase FIR filter synthesis.

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--taps` (**required**) | int ($> 0$) | — | Number of FIR taps (**must be odd** for `highpass` and `bandstop`) |
| `--type` | `lowpass`, `highpass`, `bandpass`, `bandstop` | `lowpass` | Response type |
| `--cutoff` (**required**) | float (Hz, $< f_s/2$) | — | Cutoff or lower edge |
| `--cutoff2` | float (Hz, $< f_s/2$) | — | Upper edge (BP/BS) |
| `--fs` (**required**) | float (Hz, $> 0$) | — | Sample rate |
| `--window` | `rectangular`, `hann`, `hamming`, `blackman`, `kaiser` | `hamming` | Window function |
| `--beta` | float ($\ge 0$) | `5.0` (Kaiser) | Kaiser $\beta$ parameter (**rejected on non-Kaiser windows**) |
| `--no-scale` | flag | off | Skip unity passband gain normalization |
| `--plot` / `--csv` / `--time` | file paths | — | Export PNG Bode, CSV sweep, or step/impulse PNG |

---

## 5. Subcommands: `match`, `s2p`, `allpass`, `gui`

### `filterbench match` — Lumped L / Pi / T Impedance Matching

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--rs` (**required**) | float ($\Omega$, $> 0$) | — | Source resistance |
| `--rl` (**required**) | float ($\Omega$, $> 0$) | — | Load resistance |
| `--f0` (**required**) | float (Hz, $> 0$) | — | Match frequency |
| `--topology` | `l`, `pi`, `t` | `l` | 2-element L or 3-element Pi / T network |
| `--q` | float ($> Q_{\min}$) | — | Loaded $Q$ for Pi / T (alternative to `--rv`) |
| `--rv` | float ($\Omega$) | — | Explicit virtual resistance for Pi / T |
| `--highpass` | flag | off | High-pass form (series C, shunt L) instead of low-pass |
| `--smith PNG` | file path | — | Write Smith chart trajectory PNG normalized to $R_S$ |

### `filterbench s2p` — Touchstone v1 `.s1p` / `.s2p` Inspector

```bash
filterbench s2p FILE [--at F1,F2,...]
```
Parses Touchstone v1 (`RI`/`MA`/`DB` × `HZ`/`KHZ`/`MHZ`/`GHZ`), prints frequency span, $R_0$, passivity & reciprocity metrics, and optionally interpolates complex $S$-parameters at `--at` frequencies (Hz).

### `filterbench allpass` — All-Pass Delay Equalizer Section

| Flag | Values / Type | Default | Description |
|---|---|---|---|
| `--f0` (**required**) | float (Hz, $> 0$) | — | Section resonance / design frequency |
| `--order` | `1`, `2` | `2` | 1st- or 2nd-order all-pass section |
| `--q` | float ($> 0$) | `1.0` | Pole $Q$ (2nd-order) |
| `--delay` | float (s, $> 0$) | — | Target group delay at $f_0$ (sets $Q = \tau \omega_0 / 4$; alternative to `--q`) |

### `filterbench gui` — Desktop Workbench

```bash
filterbench gui
```
Launches the PySide6 desktop workbench (requires `filterbench[gui]`).

---

## 6. Verified CLI Recipes

```bash
# 1. RF 7th-order Elliptic LPF (58 MHz) with Constant-Q, parasitics, E24 L/C & exports
filterbench design --approx elliptic --type lowpass --order 7 \
  --cutoff 58e6 --rp 0.08 --rs 50 --lc --r0 50 \
  --lc-q 130 --lc-q-cap 300 --lc-q-const --lc-dcr 0.01 --lc-srf 500e6 --lc-esl 50e-12 \
  --lc-eseries-l E24 --lc-eseries-c E24 --lc-s2p lpf58.s2p --lc-spice lpf58.cir --no-plot-file

# 2. Balanced Equal-Inductor Norton BP + Discrete Fit + Touchstone export
filterbench design --approx butterworth --type bandpass --order 3 \
  --cutoff 9.7e6 --cutoff2 11.7e6 --lc --r0 50 \
  --lc-coupled equal-l --lc-balanced --lc-fit --lc-eseries-l E24 \
  --lc-s2p bp_eq_l.s2p --no-plot-file

# 3. Unequal-termination (50 -> 200 ohm) Coupled Shunt-C RF Bandpass
filterbench design --approx chebyshev1 --type bandpass --order 3 \
  --cutoff 140e6 --cutoff2 150e6 --rp 0.1 --lc --r0 50 --r-load 200 \
  --lc-coupled shunt-c --lc-q 180 --lc-q-const --no-plot-file

# 4. Singly-Terminated Open-Current-Source Chebyshev-I N=5 LPF (1 MHz)
filterbench design --approx chebyshev1 --type lowpass --order 5 \
  --cutoff 1e6 --rp 0.5 --lc --st current --r0 50 --no-plot-file

# 5. Active Op-Amp Asymmetrical Bandpass (Tow-Thomas + 60/180 Hz notches + MNA-verified SPICE)
filterbench design --approx chebyshev2 --type bandpass --asym \
  --order 3 --order-hi 5 --cutoff 1000 --cutoff2 3000 --rs 40 \
  --components --active-topo tow_thomas --active-eseries-r E24 --active-eseries-c E12 \
  --notch-hz 60,180 --notch-q 8 --spice active_3x5.cir --no-plot-file

# 6. Digital IIR (step-invariant Bessel) & FIR (129-tap Kaiser decimation LPF)
filterbench iir --approx bessel --type lowpass --order 4 --cutoff 4000 --fs 48000 --method step-invariant
filterbench fir --type lowpass --taps 129 --cutoff 5500 --fs 48000 --window kaiser --beta 8.0

# 7. Lumped Pi Impedance Match (50 -> 200 ohm @ 145 MHz, Q=5) & 2nd-Order All-Pass
filterbench match --rs 50 --rl 200 --f0 145e6 --topology pi --q 5
filterbench allpass --f0 1000 --order 2 --delay 0.001
```
