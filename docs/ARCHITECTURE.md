# FilterBench — System Architecture & Data Flow

This document describes the complete layered software architecture, core data models, synthesis & verification pipelines, GUI/CLI separation, and cross-platform packaging runtime of **FilterBench**.

---

## 1. Architectural Principles

1. **Strict Headless Core / Optional GUI Boundary:**
   - Every mathematical synthesis, circuit transformation, ABCD analysis, SPICE MNA simulation, Touchstone I/O, Monte Carlo, schematic layout IR, and vector PDF report engine depends **only** on `numpy`, `scipy`, and `matplotlib`.
   - `PySide6` is strictly isolated inside `src/filterbench/ui/` and installed only via the `[gui]` optional dependency group.
2. **Self-Verifying Pipelines:**
   - No circuit leaves a synthesis engine without re-analysis against its defining transfer target (ABCD for passive LC & singly-terminated, 3-leg algebraic/root/grid verification for active cascades, and disk-round-trip linear-AC MNA SPICE simulation for active `.cir` exports).
3. **Single Source of Truth for Specifications & Commands:**
   - The GUI builds `FilterSpec` from live widgets on every synthesis/export call (never trusting stale caches) and simultaneously renders the exact reproducible `filterbench` CLI command in the **Logs** tab (`CLI ↔ GUI parity`).
4. **UI-Agnostic Intermediate Representations:**
   - `schematic.py` produces a pure-Python `SchematicDocument` (`Wire`, `Junction`, `Symbol`, `Annotation`, `BOMRow`) consumed identically by three renderers: interactive Qt `SchematicWidget`, standalone SVG (`to_svg`), and printable multi-page vector PDF (`pdf_report.py`).

---

## 2. Layered System Architecture

```mermaid
flowchart TD
    subgraph L5["Layer 5 — Frontends, AI / MCP & Packaging"]
        CLI["cli.py (design / iir / fir / match / s2p / allpass / gui / mcp)"]
        AI["ai/ (Pure-Stdlib Copilot Kernel, 13 Tools, Permissions, Compaction) + mcp_server.py"]
        GUI["ui/ PySide6 Desktop Workbench + Internal AI Copilot (EN / RU)"]
        PKG["packaging/ + runtime.py (Win .exe / macOS .dmg / Linux .AppImage)"]
    end

    subgraph L4["Layer 4 — Verification, Visualization & I/O"]
        EXP["exports.py (.s2p / .cir) + spice_sim.py (MNA AC Solver)"]
        SCH["schematic.py (UI-Agnostic IR + SVG) + plotting.py (Matplotlib)"]
        PDF["pdf_report.py (EN/RU Vector PDF + Log Localization)"]
        IO["project.py (.fbench.json) + ftr_import.py (.ftr/.tfr) + presets.py + settings.py"]
    end

    subgraph L3["Layer 3 — Real-World Models, Transforms & Yield"]
        XF["lc_transforms.py (Norton / π↔T / Split / Scale)"]
        TUN["lc_tuning.py (Sequence Zeros / Discrete Fit) + eseries.py (E6..E96)"]
        MC["montecarlo.py (Sensitivity + Monte Carlo Yield)"]
    end

    subgraph L2["Layer 2 — Network & Digital Synthesis Engines"]
        LC["Passive LC: lc.py / lc_chebyshev.py / lc_elliptic.py / lc_band.py / lc_coupled.py"]
        ST["Singly-Terminated LC: singly_terminated.py (load / source / current)"]
        ACT["Active Op-Amp: active_cascade.py + topology.py"]
        DIG["Digital: digital.py (IIR bilinear/sampled + FIR windowed-sinc)"]
        RF["RF & Delay: matching.py (L/Pi/T) + allpass.py + smith.py"]
    end

    subgraph L1["Layer 1 — Pure Analog Math Core (src/filterbench/core/)"]
        CORE["spec.py -> prototype.py (7 Families) -> response.py / tf.py / timedomain.py / autoorder.py"]
    end

    L5 --> L4
    L5 --> L3
    L5 --> L2
    L4 --> L2
    L4 --> L3
    L3 --> L2
    L2 --> L1
```

---

## 3. End-to-End Synthesis & Verification Pipelines

### 3.1 Unified Passive LC Pipeline (CLI & GUI)

Both `cli.py` (`design --lc`) and `FilterBenchWindow` execute the same ordered pipeline so every real-world modifier, transform, and export composes consistently:

```mermaid
flowchart LR
    SPEC["FilterSpec + R_S / R_L"] --> SYNTH["Exact Synthesis\n(All-Pole / Elliptic / Coupled / ST)"]
    SYNTH --> GATE["ABCD Verification Gate\n(< 1e-10 dB vs Target)"]
    GATE --> ZORD["Zero Sequence\n(--lc-zero-order / --lc-sequence-zeros)"]
    ZORD --> XFORM["Circuit Transforms\n(Norton / π↔T / Split / Scale)"]
    XFORM --> BAL["Balanced Differential\n(to_balanced_ladder: Z/2 split)"]
    BAL --> LOSS["Loss & Parasitics\n(Q_L / Q_C, DCR / SRF / ESL)"]
    LOSS --> SNAP["Part Discretization\n(E-Series L/C or Discrete Fit)"]
    SNAP --> VER["Passivity & Analysis\n(|S11|²+|S21|² ≤ 1, MC, Plots)"]
    VER --> OUT["Exports\n(Touchstone .s2p / SPICE .cir / CSV / PDF)"]
```

- **Metadata preservation:** Every stage preserves `LCLadder.approx`, `LCLadder.balanced`, and per-element parasitic fields (`r_series`, `r_esr`, `dcr_ohm`, `srf_hz`, `esl_h`), scaling them cleanly across Norton, star-delta, split, impedance, and balanced transforms.
- **Float-ULP safety:** Round-trip Norton transforms (e.g., `equal_inductors_bandpass`) normalize ULP-close `r_load` back to `r_source`, and Touchstone/SPICE/describe checks use `math.isclose(..., rel_tol=1e-9, abs_tol=0.0)`.

### 3.2 Active Op-Amp Verify-Before-Ship Pipeline

```mermaid
flowchart LR
    SPEC["FilterSpec + Optional --notch-hz"] --> PROTO["design_prototype()\n(poles, zeros, gain)"]
    PROTO --> CASC["active_cascade()\n(Pair poles & zeros, ascending-Q order,\npractical divider ≤ 100 kΩ)"]
    CASC --> LEG3["3-Leg Algebraic Verify\n(Coeff Identity + Roots + 4001-pt Grid ≤ 1e-10)"]
    LEG3 --> ES["Optional Active E-Series\n(R / C independent snapping)"]
    ES --> EMIT["active_spice_netlist()\n(sig=17 float64 round-trip,\nE / G+E / buffered RC / TT for MFB)"]
    EMIT --> DISK["Write .cir to Disk\n-> Re-read from Disk"]
    DISK --> MNA["spice_sim.py MNA AC Solve\nvs cascade.transfer (4001 pts ≤ 1e-10)"]
    MNA --> SHIP["Ship Netlist or Refuse Loudly"]
```

### 3.3 Digital IIR & FIR Pipeline

```mermaid
flowchart LR
    subgraph IIR["Digital IIR (design_iir)"]
        ISPEC["FilterSpec + fs + method"] --> PRE["Bilinear: prewarp edges\nSampled: enforce (0, fs/2) & distinct poles"]
        PRE --> APROTO["Analog Prototype (z, p, k)"]
        APROTO --> S2Z["s-to-z Map\n(bilinear / impulse / step / matched-z)"]
        S2Z --> SOS["SOS Sectionizer\n(Custom degree-safe for sampled methods)"]
    end
    subgraph FIR["Digital FIR (design_fir)"]
        FSPEC["taps + type + fc + fs + window/beta"] --> T2["Type-II Nyquist Gate\n(HP / BS require odd taps)"]
        T2 --> SINC["Ideal Sinc Kernel × Window\n(+ optional passband unity scaling)"]
    end
```

---

## 4. Core Data Models

| Model | Module | Role & Key Fields |
|---|---|---|
| `FilterSpec` | `core/spec.py` | Immutable filter specification: `approx`, `filter_type`, `order`, `cutoff_hz`, `cutoff2_hz`, `rp_db`, `rs_db`, `fstop_hz`, `asym_order_hi`. |
| `Prototype` | `core/prototype.py` | Continuous-time zero-pole-gain representation: `zeros`, `poles`, `gain`, `spec`, realized order. |
| `FrequencyResponse` | `core/response.py` | Sweep arrays: `f_hz`, `h` (complex), `mag_db`, `phase_deg`, `group_delay_s`, plus `to_csv()`. |
| `TimeResponse` / `RingingMetrics` | `core/timedomain.py` | Step/impulse time vectors (`t`, `y`) plus ringing metrics (`first_lobe_pct`, `pre_ring_pct`, `ring_energy_ratio`, `ring_freq_hz`, `settle_time_s`, `settle_duration_s`, `settle_cycles`, `severity`). |
| `LCElement` / `LCLadder` | `lc.py` | Passive network element (`kind`, `value`, `value2`, `r_series`, `r_esr`, `q_coil`, `q_cap`, `q_freq_dependent`, `dcr_ohm`, `srf_hz`, `esl_h`) and container (`elements`, `r_source`, `r_load`, `cutoff_hz`, `order`, `response`, `band`, `balanced`, `approx`). |
| `STLadder` / `STBandLadder` | `singly_terminated.py` | Singly-terminated network with `side` (`"load"`, `"source"`, `"current"`), `transfer()` (voltage sides) and `transfer_zt()` (current transimpedance side). |
| `ActiveCascade` | `active_cascade.py` | Ordered sequence of active biquad, notch, 1st-order RC/CR, and gain stages with `transfer(s)`, `verify()`, `describe()`, and op-amp count. |
| `DigitalFilter` | `digital.py` | Discrete-time filter (`kind`: `"iir"` / `"fir"`, `fs`, `sos`, `taps`, `z`, `p`, `k`, `info`) with `analyze()`, `step_response()`, `impulse_response()`. |
| `SchematicDocument` | `schematic.py` | Vector layout IR (`width`, `height`, `wires`, `junctions`, `symbols`, `annotations`, `bom_rows`) decoupled from Qt/Matplotlib. |
| `FilterProject` | `project.py` | Schema-versioned `.fbench.json` workspace (`name`, `params`, `ui_state`, `notes`) with strict finite-number validation. |
| `PDFReportData` | `pdf_report.py` | Self-contained snapshot of specs, schematic, sweep curves, P-Z/taps, time response, BOM, network text, logs, and active `language` (`"en"` / `"ru"`). |

---

## 5. Desktop Workbench & Variant Architecture (`ui/`)

`FilterBenchWindow` (`src/filterbench/ui/main_window.py`) coordinates:
- **Left Inspector:** Domain selector (Analog / Digital IIR / Digital FIR), Approximation, Type, Order/Auto, Cutoff/Band/Notches, Topology (`LC π`, `LC T`, `Coupled Shunt-C/Series-C/Equal-L`, `Singly-Terminated`, `Active Op-Amp`), Real-World Loss/Parasitics/E-Series, and Quick Tool launchers.
- **Top Center Panel:** Interactive `SchematicWidget` (zoom/pan/click-to-edit), synchronized **BOM** table (`Copy CSV`), **TF** polynomial & pole-zero readout, and **Logs** tab (exact CLI command + localized diagnostics).
  - **Variant Switcher Bar:** Independently preserves up to 3 LC circuit variants (`ABCD Verified`, `Discrete Fit`, `LC Transformed`) across Q/parasitic edits until `Reset BOM` or base spec change.
- **Bottom / Right Charts (`PlotCanvas`):** Bode (`All`, `Mag`, `Phase`, `Delay`), Smith, Polar, P-Z / FIR Taps, and Time & Ringing (`All`, `Step`, `Impulse`) tabs with `FreeSpacePlacer` anti-overlap special-point callouts, cursor-centered wheel/button zoom (`−`/`+`/`Fit`), 4-way drag/keyboard pan, double-click/`R` reset, click-to-pin/unpin measurement callouts (`Clear Pins`), contextual `Export ▾` menu (HiDPI PNG, vector SVG, Clipboard copy, active-tab CSV, Pinned Points CSV), detachable multi-monitor `_DetachedChartWindow`, live snapped cursor tracking, Pin Compare, and measured Touchstone `.s2p`/`.s1p` overlay.
- **Appearance & IDE Chrome (`ui/theme.py`, `ui/controls.py`, `ui/settings_dialog.py`):** Flat borderless IDE chrome with 4 calibrated base themes (`dark`, `dark_gray`, `light`, `light_gray`), 8 calibrated Color Schemes (including muted Steel Blue, Soft Cobalt, and studio neutrals), custom Accent/Text/Muted color pickers with polarity auto-protection, 1 px `HairlineSplitter` dividers, borderless smooth `RoundedViewportDecorator` canvases, and unified Antigravity data tables (`polish_data_table`, `autofit_table_columns`).
- **Right Sidebar (Context Help & AI Copilot) + Integrated `DocsDialog`:** Toggleable right sidebar configured in **Settings → Workspace & Panels** (between Context Help and AI Copilot, with quick toggle via `Ctrl/Cmd+Shift+A` / `Shift+F1`). `CopilotPanelWidget` (`ui/copilot_panel.py`, `ui/copilot_popovers.py`, `ui/model_import_dialog.py`) connects to any user-configured OpenAI-compatible provider (empty-by-default model registry, cascading Model + Reasoning Effort popover, adaptive compact composer with binary 1024 context gauge, collapsible work traces, inline `fb_ask_user` & permission cards, and live workbench reload on `document_mutated`). One-click external MCP harness installers (`ai/mcp_install.py`) register `filterbench mcp` (stdio or streamable-HTTP on port `8766`) into OpenCode, Claude Code, Claude Desktop, Codex CLI, Antigravity, Cursor, DeepSeek Harness, and ZCode (Z.ai). Bilingual EN/RU live switching covers every panel and `DocsDialog` tab without restart.
- **Undo / Redo & Auto-Save:** Full snapshot stack covering parameter edits, preset loads, manual component tweaks, and BOM variants.

---

## 6. Runtime, Storage & Cross-Platform Packaging (`runtime.py` + `packaging/`)

| Distribution Target | Build Script / CI Workflow | Persistent User Data Location (`settings.json`, `presets.json`) |
|---|---|---|
| **Source / Dev (`uv` / `pip`)** | `pyproject.toml` (Hatchling) | `~/.filterbench/` |
| **Windows Portable (`.exe` / `.zip`)** | `packaging/build_windows_portable.ps1` (`.bat`) · `.github/workflows/build-windows-portable.yml` | `FilterBench_Data\` beside `FilterBench.exe` (fallback `%LOCALAPPDATA%\FilterBench`) |
| **macOS `.app` / `.dmg` (`arm64` & `x86_64`)** | `packaging/build_macos_dmg.sh` · `.github/workflows/build-macos.yml` | `~/.filterbench/` (never mutates signed `.app` bundle) |
| **Linux `.AppImage` & Portable `.tar.gz`** | `packaging/build_linux.sh` · `.github/workflows/build-linux.yml` | `.tar.gz`: `FilterBench_Data/` beside binary; `.AppImage`: `~/.filterbench/` & `~/.cache/filterbench/` |

---

## See Also

- [MODULES_REFERENCE.md](MODULES_REFERENCE.md) — Complete file-by-file module & API catalog
- [MATH_REFERENCE.md](MATH_REFERENCE.md) — Full mathematical derivations, equations & realizability theorems
- [CLI_REFERENCE.md](CLI_REFERENCE.md) — Complete CLI command & flag reference
- [VALIDATION_AND_PROOF.md](VALIDATION_AND_PROOF.md) — 6-layer verification & proof methodology
- [AGENTS.md](../AGENTS.md) — Contributor & agent modification contract
