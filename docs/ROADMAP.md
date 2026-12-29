# FilterBench Strategic Roadmap — Production-Grade Multi-Domain Filter CAD (`v0.2` → `v1.0`)

**Baseline:** FilterBench `v0.1.4` (2,388 passing verification tests, macOS `arm64`/`x86_64` + Windows + Linux, bilingual EN/RU GUI + CLI).  
**North Star:** Build **FilterBench 1.0** into a complete, standalone, open-source production filter CAD workbench spanning lumped passive LC, active op-amp, RF matching, digital IIR/FIR, and analytical distributed transmission-line synthesis — matching the breadth of enterprise commercial RF & filter CAD suites while surpassing legacy desktop tools on **mathematical self-verification, modern EDA interop, real-world DFM yield, VNA measurement correlation, and headless CLI/CI automation**.  
**Approved Execution Order:** **Track A1 (`v0.2.0`) → Track A2 (`v0.2.1`) → Track A2b (`v0.2.1`, DSP Workbench) → Track B (`v0.3.0`) → Track C (`v0.4.0`–`v0.5.0`) → Distributed RF & Intelligence (`v1.0.0`)**.

---

## 1. Current Production Maturity Scorecard (`v0.1.4`)

| Engineering Domain | Commercial CAD Readiness | Shipped & Verified Today | Key Remaining Gaps for `v1.0` |
|---|---:|---|---|
| **Analog Approximations** | ~80% | 7 families (Butterworth, Cheb I/II, Elliptic, Bessel, Gaussian, Legendre), LP/HP/BP/BS, asym-BP cascade, auto-order, user notches | Equiripple group-delay (linear phase), direct-equation asym-BP, multi-band, custom TF/G-value input |
| **Passive LC Ladders** | ~75% | Doubly-terminated (equal & unequal $R_S \neq R_L$), singly-terminated (5 families, up to $N=33$), odd elliptic/Cheb-II ($N=3..11$), coupled-resonator & equal-L Norton BP, balanced, $Q_L/Q_C$ + DCR/SRF/ESL, E-series + Discrete Fit, Norton/$\pi\leftrightarrow T$/split/scale | Even-order modified elliptic/Cheb-II (Class B/C), Specify-L rescaling & port swap, interactive visual ladder editor, diplexers/triplexers, LC user notches, pre-distortion, complex loads, tubular/zig-zag/tapped/L-coupled/mesh-C BP, RF coil/toroid helper, SMD component decks |
| **Distributed / Transmission-Line RF** | 0% | Planned for `v1.0.0` (analytical ABCD + microstrip/stripline geometry) | Richards/Kuroda transforms, stub/stepped-Z/coupled-line/combline/interdigital + Hammerstad–Jensen trace synthesis |
| **Active Op-Amp Filters** | ~65% | SK, MFB, Notch Summer, Tow-Thomas, Akerberg-Mossberg, SVF, Twin-T, RC/CR, Gain; 3-leg verifier + MNA-verified SPICE + active MC | Real op-amp GBW/$A_0$/$R_{\text{out}}$/Slew Rate, noise & stage headroom/clipping, active E-series Discrete Fit, differential stages, FDNR/GIC & leapfrog, active all-pass circuits |
| **RF Matching & Measurement** | ~55% | Lumped L/Pi/T matching, Smith & Polar charts, Touchstone v1 `.s1p`/`.s2p` read/write, all-pass delay equalizers | Spec masks, multi-overlay & `.s2p` overlay + parasitic fitting, zoomed Smith (`2×`/`4×`) + VSWR circles + `S22`, `VSWR`/`Zin`/phase-linearity plots, RF carrier tone-burst envelope & modulation response, broadband multi-section & complex-load matching, Touchstone v2 ($R_S \neq R_L$) |
| **Digital IIR / FIR & DSP** | ~45% | IIR (bilinear, impulse/step-invariant, matched-z, SOS), FIR windowed-sinc (5 windows) | Parks–McClellan equiripple FIR, RC/RRC/CIC/half-band, fixed-point quantization (`Q15`/`Q31`), C/C++/CMSIS-DSP codegen, $\sin(x)/x$ comp |
| **Workbench UX, Docs & Automation** | **Best-in-Class** | Cross-platform macOS/Win/Linux, EN/RU, 4 themes, live vector schematics, interactive BOM, bilingual vector PDF dossiers, `.ftr`/`.tfr` import, scriptable CLI & CI batch | Simplified Chinese (`zh-CN`) localization, Obsidian Monochrome & Alabaster Editorial themes, pinned markers & Tabulate view, normalized $g$-value table, live component & spec tuning, visual spec masks, KiCad `.kicad_sch` & SPICE `.asc` native schematic exports |

---

## 2. Release Roadmap Overview (`A → B → C → v1.0`)

```mermaid
flowchart LR
    V014["v0.1.4 Baseline (2,388 tests)"] --> TrackA1["Track A1: v0.2.0 RF Hardware, Masks & EDA"]
    TrackA1 --> TrackA2["Track A2: v0.2.1 zh-CN & Monochrome Themes"]
    TrackA2 --> TrackA2b["Track A2b: v0.2.1 DSP Workbench (EQ, CWT, Crossover)"]
    TrackA2b --> TrackB["Track B: v0.3.0 Bench Tuning, Diplexers & Passive RF"]
    TrackB --> TrackC1["Track C1: v0.4.0 Precision Active & Non-Ideal Op-Amps"]
    TrackC1 --> TrackC2["Track C2: v0.5.0 Production DSP & Verified Codegen"]
    TrackC2 --> V10["v1.0.0 Distributed RF, VNA Fit & Yield DFM"]
```

---

## 3. Phased Execution Plan

Every feature below follows FilterBench's engineering contract in [AGENTS.md](../AGENTS.md) and [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md): **no formula ships without an independent numerical oracle** (ABCD, MNA SPICE, SciPy/nodal reference, or bit-exact DSP reference), plus synchronized CLI, GUI, localization (`EN`/`RU`, expanding to `zh-CN` in `v0.2.1`), PDF report, and documentation.

### Track A1 — `v0.2.0`: RF Hardware, Spec Masks, Overlays & Native EDA Interop
*Highest immediate engineering value per line of code; focuses strictly on RF/analog hardware synthesis, measurement correlation, and EDA export without coupling CJK font/theme QA to the same release.*

1. **Even-Order Elliptic & Chebyshev-II LC Ladders (Class B & Class C)**
   - Implement classic **Darlington/Zverev Möbius frequency-mapping transformations** (Class B: unequal terminations with zero at DC; Class C: equal terminations by mapping the lowest/highest finite transmission zero to $\infty$/$0$) so engineers get verified `N = 4, 6, 8, 10` elliptic and Cheb-II passive LC ladders instead of an odd-order-only restriction.
   - Keep Class A's honest structural theorem refusal when unmodified Class A is explicitly requested.
   - *Oracle:* Exact ABCD cascade verification against the transformed rational characteristic function ($\le 10^{-10}\text{ dB}$) + `spice_sim.py` MNA parity.
2. **Visual Specification Masks, Monte Carlo Envelopes & Pass/Fail Margin Engine**
   - Define passband ripple box, stopband attenuation floor, and arbitrary frequency-mask polygons (e.g., harmonic/EMI compliance masks) in `FilterSpec` & GUI.
   - Render shaded forbidden regions on Bode plots with live worst-case margin readout (`+4.2 dB PASS` / `-1.8 dB FAIL`).
   - Integrate directly with Monte Carlo (`montecarlo.py`) to compute **Yield %** against the real engineering spec mask and render explicit **Upper/Lower Worst-Case Envelope** traces alongside the nominal curve and trial cloud.
   - *Oracle:* Analytic corner evaluation + deterministic pass/fail boundary tests.
3. **Multi-Overlay Stack, Measured `.s2p`/CSV Overlay, Zoomed Smith & Touchstone v2.0**
   - Upgrade single-slot `Pin Compare` into a persistent **Multi-Overlay Stack (up to 10 named curves)** combining internal cross-family/cross-order runs with dropped-in VNA `.s2p`/`.s1p` or 2-column CSV measurements (`Measured - Model` delta readout).
   - Upgrade the Smith chart with **`2×`/`4×` Zoom around $1+j0$**, configurable target **`VSWR` circles** (e.g., `1.1`, `1.5`, `2.0`), and an **`In (S11)` / `Out (S22)` port toggle** for asymmetric and unequal-$R$ ladders.
   - Add **Touchstone v2.0** writer (`[Reference] R_S R_L`) to lift the v1.0 equal-$R_0$ export restriction for unequal-termination ladders.
   - *Oracle:* Round-trip Touchstone v1/v2 & 2-column CSV parse checks + exact $S_{11}/S_{22}$ reciprocity verification.
4. **Native EDA Schematic Export: `.asc` & KiCad `.kicad_sch`**
   - Pure-Python text emitters (zero external deps) for both passive LC (single-ended & balanced) and active op-amp cascades — opening directly as editable schematics in desktop SPICE and KiCad EDA tools.
   - *Oracle:* Structural net connectivity parser + round-trip netlist cross-check against `spice_sim.py`.
5. **RF Inspection & Plot Upgrade (Pinned Markers, `VSWR`/`Zin`/Phase-Linearity, Tabulate & Live `Rp`↔`RL`↔`VSWR`)**
   - Show live bidirectional **Passband Ripple (`Rp`) ↔ Return Loss (dB) ↔ `VSWR`** readouts directly in the design panel (allowing entry by ripple, target RL, or target VSWR).
   - Add **user-pinned numbered markers (`M1`–`M8`)** synced across Bode, Smith, and Polar charts with a live 10-column readout table (`f`, `|S21|`, `∠S21`, `|S11|`, Delay, `VSWR`, `|Zin|`, `∠Zin`, `Re(Zin)`, `Im(Zin)`), plus a **Tabulate** sweep dialog and clean multi-column CSV / headerless 2-column ASCII export.
   - Add selectable **`VSWR`**, **Input Impedance (`|Zin|`, `∠Zin`, `Re/Im`)**, and **Phase-Linearity Deviation** plot modes, plus a 1-click **Normalized Prototype ($1\text{ rad/s}, 1\ \Omega$) Table** (`C(k)`, `L(k)`, and transmission-zero `ω(k)` values).
   - *Oracle:* Exact ABCD-derived $Z_{\text{in}}(j\omega)$, $\Gamma(j\omega)$, and $\text{VSWR} = (1+|\Gamma|)/(1-|\Gamma|)$ identity checks + round-trip ASCII export verification.
6. **Practical Ladder Rescaling ("Specify L") & End-to-End Port Swap**
   - Select any inductor (or capacitor) in a synthesized ladder, enter an on-hand standard value (e.g., `99.8 nH → 100 nH`), preview the exact impedance scale factor $k = L_{\text{target}} / L_{\text{orig}}$ and updated $L, C, R_S', R_L'$ across the network, and accept in one click.
   - Add 1-click **Swap End-to-End (Port Reversal)** to reverse source ↔ load ladder orientation (essential for unequal-$R$ and even-order networks).
   - *Oracle:* ABCD transfer-shape invariance after rescaling and exact reciprocity check ($S_{21}^{\text{rev}} = S_{21}$, $S_{11}^{\text{rev}} = S_{22}$) after port swap.

### Track A2 — `v0.2.1`: Global Localization (`zh-CN`) & Monochrome Architectural Themes
*Fast follow-on UX & international adoption release, isolating cross-platform CJK PDF font embedding and Qt theme QA from `v0.2.0`'s RF/EDA core.*

1. **Simplified Chinese (`zh-CN`) Localization (Full-Stack)**
   - Complete `zh-CN` localization across `ui/i18n.py` (all controls, menus, verification badges, BOM tables, schematic titles/labels, engineering log output, 34 built-in presets, and the built-in User Guide), vector PDF engineering dossiers (cross-platform CJK font registration/embedding in `pdf_report.py` across macOS/Windows/Linux with zero missing-glyph boxes), and the `filterbench.org` landing page (`EN / RU / 中文` with 0.00 px layout shift).
   - *Oracle:* Automated localization parity gate verifying 100% key coverage across `en`/`ru`/`zh_CN`, zero leaked untranslated fragments across all 34 presets in logs/BOM/schematics, and a `zh-CN` PDF generation smoke test checking embedded CJK font rendering.
2. **Obsidian Monochrome & Alabaster Editorial GUI Themes**
   - Two new calibrated themes in `ui/theme.py` inspired by the `filterbench.org` minimalist architectural aesthetic (bringing FilterBench to 6 selectable themes alongside Midnight Dark, Graphite Dark, Clean Light, and Studio Aluminum):
     - **Obsidian (`obsidian`):** Pure `#060709` / `#0B0D12` obsidian surfaces, crisp 1 px titanium hairlines (`rgba(255,255,255,0.11)`), sharp 2 px precision radii, monochrome white/silver active controls (zero decorative gradients or neon glows), monospace telemetry headers, and high-legibility dark-lab Bode/Smith/schematic palettes that keep $S_{21}$, $S_{11}$, phase, and group delay unambiguously distinct.
     - **Alabaster (`alabaster`):** Matching `#F3F4F2` warm-paper / `#FFFFFF` card / `#0A0C10` ink editorial light counterpart with crisp 1 px hairline grids for bright bench environments and presentations.
   - *Oracle:* Automated headless Qt theme sweep across all 6 palettes verifying QSS compilation, WCAG AA text/surface contrast ratios, and `plot_canvas` / `schematic_widget` trace-vs-background separability.

### Track A2b — `v0.2.1`: DSP Workbench — REW/miniDSP Interactive EQ, Ringing & Crossover Alignment (`FB-01`, `FB-02`)
*Sequenced inside `v0.2.1` after Track A2 localization plumbing and before Track B (if `zh-CN` slips, A2b ships independently as `v0.2.2` without renumbering). Master agent plan & audited specs: [docs/plans/v0.2.1_track_a2b/README.md](plans/v0.2.1_track_a2b/README.md).*

1. **FB-01 — Digital RBJ Biquad Slot Cards, Node Dragging, Auto-EQ & Ringing Views** ([Spec](plans/v0.2.1_track_a2b/specs/FB-01_Biquad_Cards_AutoEQ.md))
   - Headless modules `biquad.py` (RBJ Audio EQ Cookbook with exact $A = 10^{\text{gain\_dB}/40}$, constant-0 dB-peak Bandpass, SOS cascade + `DigitalFilter` conversion, `plain` & CMSIS-DSP `{b0, b1, b2, -a1, -a2}` export, headroom readout), `eq.py` (deterministic bounded `least_squares` Auto-EQ returning `ok=False` without mutating stages if `rms_err > flatness_db`), and `ringing.py` (STFT waterfall & NumPy-only Torrence–Compo Morlet CWT).
   - GUI: collapsible **EQ Stages** slot strip in `iir` mode, interactive node dragging on Bode (`X=f0`, `Y=gain`, `Shift=Q`, `Ctrl=fine`), `Fill Each Filter`, crosshair-synced legend strip, Auto-EQ dialog, and Waterfall / CWT chart tabs appended at indices 5 & 6 (`active_chart_tab` bound raised to `6`).
   - Persistence & CLI: additive optional `eq_chain` block in `.fbench.json` (whitelisted in `project.py`, omitted when `None`), plus `filterbench eq` and `filterbench autoeq`.
   - *Oracle:* Exact RBJ peak/Q/notch/all-pass identities (`≤ 1e-9 dB`), CMSIS sign round-trip, synthetic Auto-EQ convergence (`< 0.5 dB` RMS) + impossible-target refusal, damped-sinusoid STFT/CWT ridge bin, and `tests/test_i18n.py` parity.
2. **FB-02 — Vector Crossover Alignment, Minimum/Excess Phase, Trace Arithmetic & 4 Config Slots** ([Spec](plans/v0.2.1_track_a2b/specs/FB-02_Crossover_MinPhase.md))
   - Headless flat modules `crossover.py` (phase-aware complex vector sum/diff with `deg2rad`, 180° polarity invert, cancellation-dip readout, `allpass.py` delay equalizer suggestion at crossover $\omega_0$), `minphase.py` (**uniform linear frequency grid** real-cepstrum / periodic Hilbert decomposition from exact complex `eval_complex_response` — never log-grid FFT Hilbert — with DC anchor `f=0`, excess phase, and excess group delay), and `trace_math.py` (`trace_diff_db`, `trace_sum_complex`, `trace_diff_complex`, `trace_diff_mag`, `vector_sum_diff`).
   - GUI & CLI: Alignment drawer, `Total | Minimum | Excess` phase toggle, trace arithmetic bar, 4 in-memory top-bar Config Slots (`1–4` + `Copy A → B`), plus `filterbench align` and `filterbench minphase`.
   - *Oracle:* Identical-branch 180° cancellation (`< -60 dB`), Butterworth LP excess phase (`< 0.5°`), `allpass.py` `phi_min ≈ 0°`, non-minimum-phase recovery on Butterworth+all-pass / linear-phase FIR / pure delay (plus sign-flip tamper test).

---

### Track B — `v0.3.0`: Interactive Bench, Diplexers & Advanced Passive RF
*Interactive trimmer & spec tuning, visual topology editing, and deep passive RF synthesis capabilities.*

1. **Interactive Bench Tuning (Component Sliders + Spec Steppers) & Limit-Mask Optimizer**
   - Docked tuning panel combining:
     - **Component sliders:** live tweaks of individual `L`, `C`, `R` values (e.g., ±20% trimmer sweep) with sub-20 ms redraw of $S_{21}$, $S_{11}$, Smith trajectory, and spec-mask margin, plus Undo/Apply/Reset (reusing `manual_bom_edit`).
     - **Spec-space live steppers:** `Wider` / `Narrower`, `Lower fc` / `Raise fc`, and `Tune Passband Ripple Ap` controls with configurable `%` step size and live curve trails so engineers watch $S_{11}$ reflection zeros and skirt selectivity move in real time.
     - **Limit-mask component optimizer:** bounded Nelder–Mead / Powell optimizer (continuous or E-series) that adjusts user-selected `L`/`C` values to pull a lossy or quantized filter back inside Track A's shaded spec limits.
   - *Oracle:* Full ABCD re-evaluation after every tuning/optimization step + monotonic spec-mask violation reduction tests.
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
6. **Tubular (Min-Inductor), Zig-Zag, Coupled-L/Mesh-C Bandpass & Tapped Resonators**
   - Expand RF bandpass realizations: zig-zag elliptic BP (minimum coil count), tubular capacitive-coupled BP, **inductor-coupled BP** (nodal shunt-L & series-L), **mesh capacitor-coupled BP**, and tapped-inductor / capacitive-divider port matching (matching 50 Ω ports into high-$Q$ high-$Z$ resonators), plus optional classical image-parameter Constant-K / M-derived reference topologies.
   - *Oracle:* ABCD equivalence to target BP transfer function ($\le 10^{-10}\text{ dB}$).
7. **User-Importable Real SMD Component Decks (CSV / `.s2p` Libraries)**
   - Clean open format so engineers drop in standard vendor CSV or `.s2p` inductor/capacitor tables.
   - Wire into **Discrete Fit** (`lc_tuning.py`) so optimization selects real stock part numbers using their actual frequency-dependent $Q(f)$, DCR, and SRF.
   - *Oracle:* Exact BOM-to-part lookup + full ABCD sweep using measured component S-parameters.
8. **Interactive Visual Ladder Topology Editor (Scoped Linear 2-Port Cascade Strip)**
   - Click any stage on a live schematic strip to **Insert, Delete, or Swap** ordered series/shunt 2-port slots (`L`, `C`, `R`, `L||C`, `L+C`, arbitrary `jX`, coupled inductors $K$, ideal transformer — and later commensurate coax lines/stubs) with immediate ABCD re-analysis. Enables direct schematic modeling of PCB pad capacitances, via inductances, and custom spur traps.
   - *Scope guardrail:* Initial `v0.3.0` implementation is deliberately constrained to a **linear 2-port cascade strip** (series/shunt slots) so undo/redo stacks, schematic auto-layout, BOM sync, and SPICE/KiCad/`.asc` exporter parity remain deterministic and rock-solid before considering arbitrary nested sub-branches.
   - *Oracle:* General 2-port ABCD cascade engine cross-checked against `spice_sim.py` MNA across arbitrary user-assembled cascade strips + exporter round-trip tests.
9. **RF Carrier Tone-Burst Envelope & Baseband Modulation Response**
   - Simulate an amplitude-gated RF carrier tone burst through any bandpass/lowpass filter and plot the **demodulated envelope** (including **Normal vs. Delay-Equalized** comparison), plus **Baseband Modulation Passband Response** swept around an arbitrary carrier $f_{\text{carrier}}$ — giving RF/IF engineers true bandpass envelope-distortion visibility beyond baseband step response.
   - *Oracle:* Complex-baseband lowpass-equivalent analytic envelope cross-checked against direct time-domain FFT convolution.
10. **RF Inductor & Toroid Winding Calculator**
    - Launched directly from any BOM inductor row: Wheeler air-core solenoid turns/diameter/length and standard powdered-iron / ferrite toroid core ($A_L$) turn count $N = 100\sqrt{L/A_L}$, wire-gauge fit, and estimated unloaded $Q_L$.
    - *Oracle:* Exact formula verification against Wheeler and $A_L$ textbook benchmarks.

---

### Track C1 — `v0.4.0`: Precision Analog & Non-Ideal Active Synthesis
*Turns the active filter workbench from ideal op-amps into PCB-ready analog engineering.*

1. **Real Op-Amp Non-Idealities in `spice_sim.py` MNA Engine**
   - Add finite DC open-loop gain $A_0$, gain-bandwidth product (`GBW`), dominant pole, output impedance $R_{\text{out}}$, and **Slew Rate (`SR`, V/µs)** (plus a curated reference catalog of generic profiles: e.g., `1 MHz`, `10 MHz`, `50 MHz`, `200 MHz` rail-to-rail / precision audio / high-speed).
   - Show **Ideal vs. Finite-GBW Bode overlay**, automatic **Q-peaking & phase-margin warnings**, and optional **GBW pre-compensation** of stage $\omega_0, Q$.
   - *Oracle:* Symbolic 1-pole op-amp nodal equations cross-checked against `spice_sim.py` MNA output.
2. **Active Output Noise Analysis & Per-Stage Dynamic-Range / Slew-Rate Headroom Optimization**
   - Compute frequency-dependent output noise spectral density ($\text{nV}/\sqrt{\text{Hz}}$) and total integrated RMS noise ($\mu\text{V}_{\text{rms}}$) from resistor thermal noise ($4kTR$) + op-amp $e_n, i_n$ propagated via MNA transfer functions.
   - Plot **per-stage internal peak voltage gain** vs. frequency, check both **supply-rail clipping** and **large-signal slew-rate limiting** ($2\pi f \cdot V_{\text{stage,peak}}(f) \le \text{SR}$, reporting each stage's full-power bandwidth $f_{\text{FPBW}} = \text{SR}/(2\pi V_{\text{peak}})$), and implement **Schaumann–Valkenburg optimal pole-zero pairing and stage ordering** (minimizing rail/slew clipping and output noise simultaneously).
   - *Oracle:* Independent analytical noise integration and exact $f_{\text{FPBW}}$ / internal-node swing checks on 1st/2nd-order Sallen-Key & MFB stages.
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
   - *Identifiability guardrail:* Single-`.s2p` parasitic extraction can be under-determined (degeneracy between adjacent shunt $C$ and series $L$). Constrain the solver with **physical box bounds anchored to the user's nominal BOM**, allow **locking known/measured components**, and report **Jacobian conditioning / parameter confidence intervals** (warning explicitly when two adjacent parasitics are collinear).
   - *Oracle:* Synthetic ground-truth recovery tests verifying exact parasitic recovery within tolerance when identifiable and collinearity warnings when parameters are degenerate.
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

---

## 5. Key Engineering Risks & Architectural Guardrails

| Milestone | Risk | Architectural Guardrail |
|---|---|---|
| **Track A (`v0.2.0` / `v0.2.1`)** | Scope density combining Darlington Class B/C math, EDA exporters, and cross-platform CJK PDF font QA in one release | Split cleanly into **`v0.2.0`** (RF/Masks/Overlays/EDA core), **`v0.2.1` Track A2** (`zh-CN` localization + Obsidian/Alabaster themes), and **`v0.2.1` Track A2b** (DSP Workbench `FB-01`/`FB-02`) |
| **Track A2b (`FB-01` / `FB-02`)** | Conflating analog op-amp biquads with digital RBJ EQ biquads; CMSIS `-a1/-a2` sign mismatch; applying periodic FFT Hilbert to a log-spaced grid (~2,800° error) | Isolate digital RBJ EQ in `biquad.py` (`A = 10^(gain/40)`), explicitly document & round-trip CMSIS signs, compute `minphase.py` strictly via uniform linear-grid real-cepstrum Hilbert with Butterworth/all-pass/FIR oracles |
| **Track B (`v0.3.0`)** | Combinatorial state/routing/exporter explosion in an arbitrary schematic graph editor | Scope `v0.3.0` strictly to a **linear 2-port cascade strip** (ordered series/shunt slots) with guaranteed undo/redo, BOM sync, and `.asc`/`.kicad_sch`/SPICE parity |
| **Track C1 (`v0.4.0`)** | High-frequency large-signal active stages hitting slew-rate limiting before voltage-rail clipping | Include **Slew Rate (`SR`, V/µs)** alongside $A_0$, `GBW`, and $R_{\text{out}}$ in op-amp models and per-stage headroom / full-power-bandwidth checks |
| **Phase 5 (`v1.0.0`)** | Parameter non-uniqueness (degeneracy between adjacent shunt $C$ and series $L$) in single-`.s2p` VNA parasitic fitting | Anchor solver box bounds to the user's nominal BOM, support locking known/measured parts, and emit Jacobian conditioning / collinearity diagnostics |
