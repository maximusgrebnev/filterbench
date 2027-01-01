# Changelog — FilterBench

All notable changes to **FilterBench** are documented here.
Versioning follows semantic `0.x` releases grounded in `pyproject.toml → version`
(see [docs/RELEASE.md](docs/RELEASE.md) and [docs/FEATURE_TRACKING.md](docs/FEATURE_TRACKING.md)
for the detailed engineering verification log).

---

## [0.2.2] — 2027-01-01

### Added
- **One-Click DeepSeek Harness & ZCode (Z.ai) MCP Installers (8 Clients Total):**
  - Extended `ai/mcp_install.py`, `mcp_server.py`, `ui/settings_dialog.py`, and bilingual `ui/i18n.py` with automatic detection, one-click installation, and clean removal for **DeepSeek Harness** (`~/.dsh/profiles/desktop/cordis.patch.yml` surgical stdlib YAML patcher) and **ZCode (Z.ai)** (`~/.zcode/cli/config.json` nested `mcp.servers` schema), bringing supported MCP clients to **8** (`opencode`, `claude_code`, `claude_desktop`, `codex`, `antigravity`, `cursor`, `deepseek_harness`, `zcode`).

---

## [0.2.1] — 2027-01-01

### Added
- **Sodium Vapor 589 nm Instrument Theme & Appearance Polish:**
  - Added dark amber **Sodium Vapor 589 nm** theme (`ui/theme.py`, `ui/plot_canvas.py`, `ui/schematic_widget.py`, `ui/controls.py`, sodium SVG arrows/chevrons) with full plot, schematic, and `accent_fg` button contrast harmonization.
  - Right-aligned Settings dropdown combos and set the factory default AI Copilot sidebar to the right pane.
- **AI Copilot UX & Agent Controls:**
  - Made the Thinking Effort picker click-to-open dynamically when selecting a model (keeping previously active model/effort rows unhighlighted with a clean checkmark).
  - Raised **Max Agent Tool Steps** default to `32` and upper cap to `99` with manual numeric input in `SettingsDialog`.
  - Kept mid-turn permission cards and auto-compaction badges chronologically inside the active trace group (auto-expanding on permission prompts) and reset the context-usage ring immediately when deleting the active thread.

### Fixed
- **Chart Stability & Option-Pill Layout:** Deferred mid-turn AI Copilot `document_mutated` emissions until turn completion to eliminate chart blinking, prevented option-pill first-letter clipping, removed redundant option-pill tooltips, and fixed narrow-pane chip wrapping (`ui/copilot_panel.py`).
- **Frozen MCP Runtime & Cross-Platform Packaging:**
  - Bundled the `mcp` extra, dispatched frozen `mcp` CLI subcommands, preserved `mcp` during `uv sync`, reported FilterBench server version on MCP initialize, and surfaced underlying transitive `ImportError` details (`mcp_server.py`, `packaging/`).
  - Constrained `cryptography<49` under `[tool.uv]` so macOS `x86_64` builds use statically-linked `universal2` wheels instead of runner-local Homebrew OpenSSL, and switched the Windows Portable MCP smoke test to redirected `System.Diagnostics.Process` stdio pipes.

---

## [0.2.0] — 2026-12-29

### Added
- **Built-In AI Copilot Sidebar & Local stdio MCP Server (`filterbench mcp` / `filterbench-mcp`):**
  - Added pure-headless AI tool layer (`ai/tools.py`, `ai/web_tools.py`, `ai/guides.py`, `ai/permissions.py`) exposing **13 unified filter engineering tools** (`fb_list_presets`, `fb_inspect_project`, `fb_design_analog`, `fb_design_digital`, `fb_load_preset`, `fb_analyze_sweep`, `fb_time_and_ringing`, `fb_export_artifact`, `fb_monte_carlo`, `fb_discrete_fit`, `fb_sequence_zeros`, `fb_impedance_match`, `fb_delay_equalizer`) plus permission-gated interactive tools (`fb_web_search`, `fb_web_fetch`, `fb_list_folder`, `fb_read_text_file`, `fb_write_text_file`, `fb_open_project`, `fb_ask_user`), 3 live MCP guide resources, and 6 workflow prompts.
  - Added OpenCode-compatible **AI Copilot** sidebar (`ui/copilot_panel.py`, `ui/copilot_popovers.py`, `ui/model_import_dialog.py`) with cascading Model + Thinking Effort selector, binary context-usage ring, 80% auto-compaction, 3-dot thread menu (`Pin`, `Rename`, `Folder`, `Export as Markdown`, `Delete`), downloadable `.md`/text file cards (`fb_write_text_file` & per-reply `Save as .md`), English ASCII-only AI workspace folders, and one-click external MCP harness installer (`ai/mcp_install.py`).
- **Interactive Charts, Appearance System & Antigravity UI/UX Parity:**
  - Added smooth wheel/button Zoom In / Out / Fit, 4-way pan, click-to-pin markers with CSV export, contextual PNG/SVG/Clipboard export menu, and multi-monitor chart Detach/Dock across all 5 chart tabs (`Bode`, `Smith`, `Polar`, `P-Z / Taps`, `Time & Ringing`).
  - Added dedicated **Appearance** settings (`ui/settings_dialog.py`, `ui/theme.py`): 8 calibrated studio color schemes + custom Accent / Text / Muted pickers, unified rounded tooltips, borderless seamless chart viewports, dedicated **Real-World Parts** inspector section, pinned BOM variant strip, and macOS Finder double-click (`QEvent.FileOpen`) project opening.
- **Vectorized Real-World Solver Acceleration:**
  - Vectorized ABCD / S-parameter sweeps (`lc.py`), Monte-Carlo tolerance yield (`montecarlo.py`), Discrete E-Series Fit (`lc_tuning.py`), and group-delay equalizer optimization (`allpass.py`) for multi-× faster interactive and AI-driven sweeps.

### Fixed
- Overhauled in-app and PDF schematic rendering (`schematic.py`, `ui/schematic_widget.py`, `pdf_report.py`): stacked multi-line parasitic labels (`Q`/`DCR`/`SRF`/`ESL`), clean `LpCp_series` parallel-LC tank clearance, split stacked Step & Impulse ringing plots, and zero printable-width clipping across all PDF pages.
- Fixed custom `fb_analyze_sweep` band-edge grid straddling, manual-order bandpass `fstop_hz` default leakage, `auto_order=True` order resolution in `fb_inspect_project` / `fb_sequence_zeros`, `apply_project()` missing `with_component_q`/`with_parasitics` imports for Discrete-Fit projects, and scratch candidate reload filtering (`cand40_*`/`cand45_*`).
- Fixed transparent right-click context menus on selectable `QLabel`s, Light-theme text selection highlight & dark-mode standard menu icon contrast (`theme.py`, `controls.py`), and clean word-boundary error header truncation in AI tool traces.

### Documentation & Planning
- Added **Track A2b (`v0.2.1` DSP Workbench)** to [docs/ROADMAP.md](docs/ROADMAP.md)
  and [docs/FEATURE_TRACKING.md](docs/FEATURE_TRACKING.md), with audited agent
  implementation specs in [docs/plans/v0.2.1_track_a2b/README.md](docs/plans/v0.2.1_track_a2b/README.md)
  (`FB-01` digital RBJ biquad cards / Auto-EQ / STFT waterfall & Morlet CWT;
  `FB-02` vector crossover alignment / uniform-grid real-cepstrum minimum phase /
  trace arithmetic / 4 config slots).
- Added [CHANGELOG.md](CHANGELOG.md), [docs/DEPENDENCIES.md](docs/DEPENDENCIES.md),
  [docs/FILE_FORMATS.md](docs/FILE_FORMATS.md), and [docs/RELEASE.md](docs/RELEASE.md)
  for full documentation parity across the suite.
- Renamed `FEATURE_PLAN.md` to [docs/FEATURE_TRACKING.md](docs/FEATURE_TRACKING.md)
  and split Track A into `v0.2.0` (Track A1 RF/Masks/EDA) and `v0.2.1` (Track A2
  `zh-CN`/themes + Track A2b DSP Workbench).
- Added [SECURITY.md](SECURITY.md), [CODE_SIGNING_POLICY.md](CODE_SIGNING_POLICY.md)
  (SignPath Foundation policy), Homebrew Cask install instructions, and
  `filterbench.org` monochrome landing page assets.

---

## [0.1.4] — 2026-12-18

### Added & Improved
- Complete bilingual **EN / RU** localization across GUI chrome, BOM tables,
  vector schematics, engineering logs, all 34 built-in presets, PDF dossiers,
  and all 5 chart canvases (`Bode`, `Smith`, `Polar`, `P-Z / Taps`,
  `Time & Ringing`), backed by automated 34-preset workflow & RU leak-scan suites
  (**2,388 passing tests**).
- Curve-aware chart callout plate allocator (`FreeSpacePlacer`) and
  `ChartSummaryZone` above charts, avoiding `S11` legend/callout overlaps.
- Chebyshev-II `-3 dB` passband grid refinement, SI DCR formatting, and
  complete documentation bundle (`ARCHITECTURE`, `MODULES_REFERENCE`,
  `MATH_REFERENCE`, `CLI_REFERENCE`, `BATCH_AND_PRODUCTION`,
  `VALIDATION_AND_PROOF`, `ROADMAP`).
- Cross-platform CI & packaging fixes: dynamic macOS arm64/x86_64 matrix,
  Linux AppDir `0755` permissions, full-bleed Windows taskbar `.ico`, and
  UTF-8 stdout reconfiguration on Windows consoles.

## [0.1.3] — 2026-12-17

### Added
- Independent unequal $R_S \neq R_L$ doubly-terminated LC synthesis via
  Darlington extraction, sculptural monochrome app icon (macOS HIG squircle up
  to 1024 px), and native Linux (`.AppImage`/`.tar.gz`) + macOS Intel `x86_64`
  packaging pipelines.

## [0.1.2] — 2026-12-16

### Added
- Legacy `.ftr` / `.tfr` FilterSolutions file import, strict EN/RU multi-page
  vector PDF dossiers, RU Circuit/BOM/Logs/TF localization, monochrome Windows
  portable `.exe` icon, and extended EN/RU in-app Documentation & Context Help.

## [0.1.0–0.1.1] — 2026-12-13 – 2026-12-15

### Added
- Core multi-domain filter synthesis & self-verification workbench:
  7 analog approximations (Butterworth, Chebyshev I/II, Elliptic, Bessel,
  Gaussian, Legendre), doubly- & singly-terminated passive LC ladders (including
  odd-order elliptic/Cheb-II Darlington/Fujisawa, coupled-resonator BP, Norton/
  $\pi\leftrightarrow T$/split/scale/balanced transforms, $Q_L/Q_C$/DCR/SRF/ESL,
  IEC E-series Discrete Fit, Monte Carlo), pole/zero active op-amp cascades with
  linear-AC MNA SPICE re-simulation verification, lumped L/Pi/T matching,
  all-pass delay equalizers, Touchstone v1 `.s1p`/`.s2p` read/write, digital
  IIR (bilinear + sampled transforms) & FIR (windowed-sinc), `.fbench.json`
  projects, 7-subcommand CLI, and PySide6 desktop workbench.
