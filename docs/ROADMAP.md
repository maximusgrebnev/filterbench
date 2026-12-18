# FilterBench Strategic Roadmap — Production-Grade Multi-Domain Filter CAD (`v0.2` → `v1.0`)

**Baseline:** FilterBench `v0.1.4` (2,388 passing verification tests, macOS `arm64`/`x86_64` + Windows + Linux, bilingual EN/RU GUI + CLI).  
**North Star:** Build **FilterBench 1.0** into a complete, standalone, open-source production filter CAD workbench spanning lumped passive LC, active op-amp, RF matching, digital IIR/FIR, and analytical distributed transmission-line synthesis — matching the breadth of enterprise commercial RF & filter CAD suites while surpassing legacy desktop tools on **mathematical self-verification, modern EDA interop, real-world DFM yield, VNA measurement correlation, and headless CLI/CI automation**.  
**Approved Execution Order:** **Track A (`v0.2.0`) → Track B (`v0.3.0`) → Track C (`v0.4.0`–`v0.5.0`) → Distributed RF & Intelligence (`v1.0.0`)**.

---

## 1. Current Production Maturity Scorecard (`v0.1.4`)

| Engineering Domain | Commercial CAD Readiness | Shipped & Verified Today | Key Remaining Gaps for `v1.0` |
|---|---:|---|---|
| **Analog Approximations** | ~80% | 7 families (Butterworth, Cheb I/II, Elliptic, Bessel, Gaussian, Legendre), LP/HP/BP/BS, asym-BP cascade, auto-order, user notches | Equiripple group-delay (linear phase), direct-equation asym-BP, multi-band, custom TF/G-value input |
| **Passive LC Ladders** | ~75% | Doubly-terminated (equal & unequal $R_S \neq R_L$), singly-terminated (5 families, up to $N=33$), odd elliptic/Cheb-II ($N=3..11$), coupled-resonator & equal-L Norton BP, balanced, $Q_L/Q_C$ + DCR/SRF/ESL, E-series + Discrete Fit, Norton/$\pi\leftrightarrow T$/split/scale | Even-order modified elliptic/Cheb-II (Class B/C), diplexers/triplexers, LC user notches, pre-distortion, complex loads, tubular/zig-zag/tapped BP, SMD component decks |
| **Distributed / Transmission-Line RF** | 0% | Planned for `v1.0.0` (analytical ABCD + microstrip/stripline geometry) | Richards/Kuroda transforms, stub/stepped-Z/coupled-line/combline/interdigital + Hammerstad–Jensen trace synthesis |
| **Active Op-Amp Filters** | ~65% | SK, MFB, Notch Summer, Tow-Thomas, Akerberg-Mossberg, SVF, Twin-T, RC/CR, Gain; 3-leg verifier + MNA-verified SPICE + active MC | Real op-amp GBW/$A_0$/$R_{\text{out}}$, noise & stage headroom/clipping, active E-series Discrete Fit, differential stages, FDNR/GIC & leapfrog, active all-pass circuits |
| **RF Matching & Measurement** | ~55% | Lumped L/Pi/T matching, Smith & Polar charts, Touchstone v1 `.s1p`/`.s2p` read/write, all-pass delay equalizers | Spec masks, `.s2p` measurement overlay & parasitic fitting, broadband multi-section & complex-load matching, Touchstone v2 ($R_S \neq R_L$) |
| **Digital IIR / FIR & DSP** | ~45% | IIR (bilinear, impulse/step-invariant, matched-z, SOS), FIR windowed-sinc (5 windows) | Parks–McClellan equiripple FIR, RC/RRC/CIC/half-band, fixed-point quantization (`Q15`/`Q31`), C/C++/CMSIS-DSP codegen, $\sin(x)/x$ comp |
| **Workbench UX, Docs & Automation** | **Best-in-Class** | Cross-platform macOS/Win/Linux, EN/RU, 4 themes, live vector schematics, interactive BOM, bilingual vector PDF dossiers, `.ftr`/`.tfr` import, scriptable CLI & CI batch | Simplified Chinese (`zh-CN`) localization, Obsidian Monochrome & Alabaster Editorial themes, live tuning sliders, visual spec masks, KiCad `.kicad_sch` & SPICE `.asc` native schematic exports |

---

## 2. Release Roadmap Overview (`A → B → C → v1.0`)

```mermaid
flowchart LR
    V014["v0.1.4 Baseline (2,388 tests)"] --> TrackA["Track A: v0.2.0 RF Hardware, EDA & UX"]
    TrackA --> TrackB["Track B: v0.3.0 Bench Tuning, Diplexers & Passive RF"]
    TrackB --> TrackC1["Track C1: v0.4.0 Precision Active & Non-Ideal Op-Amps"]
    TrackC1 --> TrackC2["Track C2: v0.5.0 Production DSP & Verified Codegen"]
    TrackC2 --> V10["v1.0.0 Distributed RF, VNA Fit & Yield DFM"]
```

---

## 3. Phased Execution Plan

Every feature below follows FilterBench's engineering contract in [AGENTS.md](../AGENTS.md) and [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md): **no formula ships without an independent numerical oracle** (ABCD, MNA SPICE, SciPy/nodal reference, or bit-exact DSP reference), plus synchronized CLI, GUI, localization (`EN`/`RU`, expanding to `zh-CN` in `v0.2.0`), PDF report, and documentation.

### Track A — `v0.2.0`: RF Hardware, EDA Interop & Global Workbench UX
*Highest immediate value per line of code; directly closes everyday RF/analog bench, EDA workflow, visual polish, and global adoption gaps.*

1. **Even-Order Elliptic & Chebyshev-II LC Ladders (Class B & Class C)**
   - Implement classic **Darlington/Zverev Möbius frequency-mapping transformations** (Class B: unequal terminations with zero at DC; Class C: equal terminations by mapping the lowest/highest finite transmission zero to $\infty$/$0$) so engineers get verified `N = 4, 6, 8, 10` elliptic and Cheb-II passive LC ladders instead of an odd-order-only restriction.
   - Keep Class A's honest structural theorem refusal when unmodified Class A is explicitly requested.
   - *Oracle:* Exact ABCD cascade verification against the transformed rational characteristic function ($\le 10^{-10}\text{ dB}$) + `spice_sim.py` MNA parity.
2. **Visual Specification Masks & Automated Pass/Fail Margin Engine**
   - Define passband ripple box, stopband attenuation floor, and arbitrary frequency-mask polygons (e.g., harmonic/EMI compliance masks) in `FilterSpec` & GUI.
   - Render shaded forbidden regions on Bode plots with live worst-case margin readout (`+4.2 dB PASS` / `-1.8 dB FAIL`).
   - Integrate directly with Monte Carlo (`montecarlo.py`) so **Yield %** is evaluated against the real engineering spec mask.
   - *Oracle:* Analytic corner evaluation + deterministic pass/fail boundary tests.
3. **Measured `.s2p` / CSV Overlay & Touchstone v2.0 Export**
   - Reuse existing `read_touchstone()` to drop a VNA measurement (`.s2p`/`.s1p`) or CSV curve onto Bode, Smith, Polar, and Group Delay charts alongside Ideal and Real-World simulated curves, with delta readout (`Measured - Model`).
   - Add **Touchstone v2.0** writer (`[Reference] R_S R_L`) to lift the v1.0 equal-$R_0$ export restriction for unequal-termination ladders.
   - *Oracle:* Round-trip Touchstone v1/v2 parse & interpolation identity checks.
4. **Native EDA Schematic Export: `.asc` & KiCad `.kicad_sch`**
   - Pure-Python text emitters (zero external deps) for both passive LC (single-ended & balanced) and active op-amp cascades — opening directly as editable schematics in desktop SPICE and KiCad EDA tools.
   - *Oracle:* Structural net connectivity parser + round-trip netlist cross-check against `spice_sim.py`.
5. **Simplified Chinese (`zh-CN`) Localization (Full-Stack)**
   - Complete `zh-CN` localization across `ui/i18n.py` (all controls, menus, verification badges, BOM tables, schematic titles/labels, engineering log output, 34 built-in presets, and the built-in User Guide), vector PDF engineering dossiers (CJK font registration/embedding in `pdf_report.py` across macOS/Windows/Linux with zero missing-glyph boxes), and the `filterbench.org` landing page (`EN / RU / 中文` with 0.00 px layout shift).
   - *Oracle:* Automated localization parity gate verifying 100% key coverage across `en`/`ru`/`zh_CN`, zero leaked untranslated fragments across all 34 presets in logs/BOM/schematics, and a `zh-CN` PDF generation smoke test checking embedded CJK font rendering.
6. **Obsidian Monochrome & Alabaster Editorial GUI Themes**
   - Two new calibrated themes in `ui/theme.py` inspired by the `filterbench.org` minimalist architectural aesthetic (bringing FilterBench to 6 selectable themes alongside Midnight Dark, Graphite Dark, Clean Light, and Studio Aluminum):
     - **Obsidian (`obsidian`):** Pure `#060709` / `#0B0D12` obsidian surfaces, crisp 1 px titanium hairlines (`rgba(255,255,255,0.11)`), sharp 2 px precision radii, monochrome white/silver active controls (zero decorative gradients or neon glows), monospace telemetry headers, and high-legibility dark-lab Bode/Smith/schematic palettes that keep $S_{21}$, $S_{11}$, phase, and group delay unambiguously distinct.
     - **Alabaster (`alabaster`):** Matching `#F3F4F2` warm-paper / `#FFFFFF` card / `#0A0C10` ink editorial light counterpart with crisp 1 px hairline grids for bright bench environments and presentations.
   - *Oracle:* Automated headless Qt theme sweep across all 6 palettes verifying QSS compilation, WCAG AA text/surface contrast ratios, and `plot_canvas` / `schematic_widget` trace-vs-background separability.

---

### Track B — `v0.3.0`: Interactive Bench, Diplexers & Advanced Passive RF
*Interactive trimmer tuning plus deep passive RF synthesis capabilities.*

1. **Interactive Bench Tuning Mode (Live Component Sliders)**
   - Docked tuning panel allowing live slider tweaks of individual `L`, `C`, `R` values (or trimmer caps, e.g., ±20%) with sub-20 ms redraw of $S_{21}$, $S_{11}$, Smith trajectory, and spec-mask margin, plus Undo/Apply/Reset.
   - Reuses the existing `manual_bom_edit` sync pipeline in `ui/main_window.py`.
2. **Complementary Diplexers & Contiguous Triplexers**
   - Build directly on FilterBench's existing `singly_terminated.py` (5 families up to $N=33$) for exact complementary LP+HP diplexers (parallel-voltage & series-current junctions) and guard-band BP/LP/HP multiplexers with optional annulling/matching networks.
   - Extend `schematic.py` and `pdf_report.py` for 3-port branched topologies (`Port 1 Common → Port 2 Low / Port 3 High`) and Touchstone `.s3p` export.
   - *Oracle:* 3-port MNA / nodal Y-matrix solver verifying lossless unitarity $|S_{11}|^2 + |S_{21}|^2 + |S_{31}|^2 = 1$, common-port return loss, and crossover symmetry.
3. **Finite-$Q$ Pre-Distortion for Lossy LC Ladders**
   - Shift prototype poles right by $\sigma_0$ (uniform loss $d = 1/Q_0$) prior to Darlington synthesis so inserting finite-$Q$ coils recovers the exact target passband shape (at the cost of predictable flat insertion loss).
   - *Oracle:* ABCD evaluation with real lossy elements recovers ideal shape after subtracting the flat loss floor.
4. **User-Placed Transmission Zeros (`--notch-hz`) in Passive LC Ladders**
   - Extend extracted-pole Fujisawa/Darlington synthesis (`lc_elliptic.py`) to accept arbitrary finite $j\omega$ stopband zeros on Butterworth/Chebyshev/Bessel/Legendre LC prototypes (e.g., killing a specific LO spur or 2nd harmonic without switching to full elliptic).
   - *Oracle:* ABCD cascade verification of exact notch frequencies + passband fidelity.
5. **Complex Reactive Terminations & Broadband Impedance Matching**
   - Support source/load models $R \parallel C$, $R + j\omega L$, series/parallel RLC, and imported `.s1p` terminations — via **parasitic absorption** (absorbing load $C$ or $L$ into end filter elements) and **Fano–Youla / multi-section Chebyshev broadband matching networks** in `matching.py`.
   - *Oracle:* Complex-port power-wave $S$-parameter ABCD check + Bode–Fano theoretical limit guard.
6. **Tubular (Min-Inductor) & Zig-Zag Bandpass + Tapped Resonators**
   - Add RF bandpass realizations: zig-zag elliptic BP (minimum coil count), tubular capacitive-coupled BP, and tapped-inductor / capacitive-divider port matching (matching 50 Ω ports into high-$Q$ high-$Z$ resonators).
   - *Oracle:* ABCD equivalence to target BP transfer function ($\le 10^{-10}\text{ dB}$).
7. **User-Importable Real SMD Component Decks (CSV / `.s2p` Libraries)**
   - Clean open format so engineers drop in standard vendor CSV or `.s2p` inductor/capacitor tables.
   - Wire into **Discrete Fit** (`lc_tuning.py`) so optimization selects real stock part numbers using their actual frequency-dependent $Q(f)$, DCR, and SRF.
   - *Oracle:* Exact BOM-to-part lookup + full ABCD sweep using measured component S-parameters.

---

### Track C1 — `v0.4.0`: Precision Analog & Non-Ideal Active Synthesis
*Turns the active filter workbench from ideal op-amps into PCB-ready analog engineering.*

1. **Real Op-Amp Non-Idealities in `spice_sim.py` MNA Engine**
   - Add finite DC open-loop gain $A_0$, gain-bandwidth product (`GBW`), dominant pole, and output impedance $R_{\text{out}}$ (plus a curated reference catalog of generic profiles: e.g., `1 MHz`, `10 MHz`, `50 MHz`, `200 MHz` rail-to-rail / precision audio / high-speed).
   - Show **Ideal vs. Finite-GBW Bode overlay**, automatic **Q-peaking & phase-margin warnings**, and optional **GBW pre-compensation** of stage $\omega_0, Q$.
   - *Oracle:* Symbolic 1-pole op-amp nodal equations cross-checked against `spice_sim.py` MNA output.
2. **Active Output Noise Analysis & Per-Stage Dynamic-Range / Headroom Optimization**
   - Compute frequency-dependent output noise spectral density ($\text{nV}/\sqrt{\text{Hz}}$) and total integrated RMS noise ($\mu\text{V}_{\text{rms}}$) from resistor thermal noise ($4kTR$) + op-amp $e_n, i_n$ propagated via MNA transfer functions.
   - Plot **per-stage internal peak voltage gain** vs. frequency and implement **Schaumann–Valkenburg optimal pole-zero pairing and stage ordering** (minimizing clipping and output noise simultaneously).
   - *Oracle:* Independent analytical noise integration on 1st/2nd-order Sallen-Key & MFB stages.
3. **Active Discrete Fit (E-Series R/C Optimizer) & Impedance-Range Scaling**
   - Extend `lc_tuning.py`-style discrete optimization to active stages: snap $C$ to E6/E12 and optimize E24/E96 $R$ values while enforcing practical PCB resistor bounds (`1 kΩ – 100 kΩ`).
   - *Oracle:* MNA re-verification of quantized active netlist vs. ideal transfer function.
4. **Active All-Pass Delay Equalizer Circuits + Advanced Topologies**
   - Convert `allpass.py` 1st/2nd-order delay equalizers into concrete op-amp circuits (single-op-amp 1st-order & Friend/Delyiannis 2nd-order all-pass) with MNA-verified SPICE & BOM.
   - Add **Fully-Differential Active Stages** (Diff Sallen-Key, Diff MFB — essential for differential SAR/ΣΔ ADC drivers) and **FDNR (Bruton GIC) / Leapfrog Active-LC** ladders (ultra-low sensitivity to resistor tolerance).
   - *Oracle:* Full differential/single-ended MNA SPICE check ($\le 10^{-10}$).

---

### Track C2 — `v0.5.0`: Production Digital DSP & Verified Embedded Codegen
*Brings digital filter synthesis up to full production DSP workbench standards for firmware teams.*

1. **Equiripple FIR (Parks–McClellan / Remez) & Multi-Band Arbitrary FIR**
   - Wire optimal minimax FIR (`scipy.signal.remez` + order estimator, weighted passband/stopband bands, differentiator & Hilbert transformer modes, multi-band pass/stop specifications).
   - *Oracle:* Alternation-theorem equiripple extremal verification + passband/stopband ripple bounds.
2. **Communications & Multirate DSP Filters**
   - **Raised Cosine (RC) & Root-Raised Cosine (RRC)** with roll-off $\alpha$ and symbol-rate ISI check.
   - **Half-Band FIR** (exact zero even taps), **CIC (Cascaded Integrator–Comb)** + **CIC Droop-Compensating FIR**, and **$\sin(x)/x$ DAC Aperture Compensation**.
   - **Equiripple Linear-Phase Analog & Digital Delay Filters** (Ulbrich–Piloty / Thiran fractional delay).
   - *Oracle:* Zero-ISI Nyquist sampling condition for RC/RRC; exact sinc-ratio verification for CIC.
3. **Fixed-Point / Finite-Precision Analysis**
   - Coefficient & accumulator quantization (`Q15`, `Q31`, custom bit-width $B$, `float32`), **L1/L2/L∞ SOS scaling**, DF-I vs. DF-II Transposed vs. Parallel form comparison, pole-drift visualization on the $z$-plane, and SQNR / overflow-margin estimation.
   - *Oracle:* Bit-exact integer fixed-point simulator compared against floating-point reference.
4. **Verified Embedded Code Generation**
   - Export clean, zero-dependency **C99 / C++17** (header-only), **CMSIS-DSP** (`arm_biquad_cascade_df2T_f32`/`q15`/`q31`, `arm_fir_f32`/`q15`), **Rust `no_std`**, and **Python/NumPy** modules — complete with coefficient comments, filter spec header, and self-test vector.
   - *Oracle:* Automated unit test compiling & executing generated C via system `cc` (when available) or bit-exact Python reference check verifying output matches `digital.py` to ULP tolerance.

---

### Phase 5 — `v1.0.0`: Distributed RF & Best-in-Class Differentiators
*Complete analytical RF coverage plus capabilities legacy desktop tools do not offer.*

1. **Distributed Transmission-Line Filters (Pure Analytical ABCD — No 3D EM Required)**
   - **Richards' Transformation & Kuroda Identities** for commensurate-line networks.
   - Topologies: **Stepped-Impedance LP**, **Open/Short Stub LP/HP/BP**, **Parallel Coupled-Line / Hairpin BP** ($Z_{0e}, Z_{0o}$), **Interdigital & Combline BP**.
   - Built-in **Microstrip / Stripline Substrate Calculator** (FR-4, low-loss PTFE/ceramic laminates, alumina; Hammerstad–Jensen synthesis for trace width $W$, gap $S$, length $L$, $\varepsilon_{\text{eff}}$, conductor/dielectric loss $\alpha_c, \alpha_d$) + DXF/SVG physical geometry preview.
   - *Oracle:* Exact commensurate-line ABCD matrix analysis including periodic spurious passbands ($3 f_0$, $5 f_0$) and dispersion.
2. **Closed-Loop VNA Measurement Fitting ("Model-to-Bench Calibration")**
   - Given a measured `.s2p` overlaid on a FilterBench LC design, run bounded nonlinear least-squares to extract **effective PCB pad capacitance, via inductance, real coil $Q_L$, and effective SRF** — explaining physically why a prototype deviates from simulation and what trimmer or BOM tweak fixes it.
3. **Yield-Centered DFM Optimization (Design Centering)**
   - Beyond nominal Discrete Fit: optimize standard E-series choices to maximize **Monte Carlo spec-mask yield %** under real component tolerances (1%/2%/5%), temperature coefficients (NP0/C0G vs. X7R), and worst-case corner envelopes (Extreme Value Analysis).
4. **Custom Transfer Functions, Arbitrary G-Values & Multi-Band Analog**
   - Direct entry of custom $s$/$z$ polynomials, pole-zero pairs, or normalized $g_k$ prototype tables feeding straight into FilterBench's synthesis, analysis, schematic, and PDF dossier stack.
5. **Public Python Optimization SDK & Headless Plugin Architecture**
   - Clean stable `filterbench.api` surface with typed schemas, JSON-RPC / CLI streaming mode, and custom topology/exporter plugin hooks.

---

## 4. Where FilterBench Sets a New Standard (Best-in-Class Differentiators)

| Axis | Legacy Commercial Filter CAD Suites | FilterBench 1.0 Target Position |
|---|---|---|
| **Mathematical Trust** | Closed-source black box; occasional silent accuracy drift at high order or unverified SPICE exports | **Self-verifying every run** (ABCD, 3-leg pole-zero, linear-AC MNA SPICE re-simulation, unitarity & passivity proofs) |
| **Platform & Licensing** | Windows-only, high-cost proprietary licenses, legacy desktop UI | **Open-source Apache-2.0**, native macOS (`arm64` + `x86_64`), Windows portable, Linux `.AppImage`, modern Obsidian/Alabaster/Dark/Light UI in EN/RU/zh-CN |
| **Bench Correlation** | Export `.s2p` only; manual external tuning | **Drop-in VNA `.s2p` overlay + inverse parasitic fitting + live tuning sliders** |
| **Modern EDA Flow** | Generic SPICE netlist text | **Native KiCad `.kicad_sch` + SPICE `.asc` + Touchstone v1/v2 (`.s1p`/`.s2p`/`.s3p`) + verified C/C++/CMSIS-DSP/Rust** |
| **Automation & CI/CD** | GUI-centric manual workflow | **First-class CLI, diffable `.fbench.json`, batch Python SDK, GitHub Actions regression gates** |
| **Deliverables** | Basic bitmap screenshots & text dumps | **Publication-grade bilingual vector PDF engineering dossiers** (specs, schematic, BOM, Bode/Smith/Time/Ringing, verification log) |
