# AGENTS.md — FilterBench Engineering, Modification & Verification Guide

This document defines the mandatory rules for **modifying code, updating features, and proving correctness** in **FilterBench**. It applies to all coding agents and human contributors.

For the full 6-layer mathematical, physical, CLI, GUI, and localization verification methodology, read **[docs/VALIDATION_AND_PROOF.md](docs/VALIDATION_AND_PROOF.md)**.

---

## 1. Core Engineering Contract (Non-Negotiable)

1. **Every synthesized network is self-verifying.** Never ship a formula, synthesis path, transform, or export without an independent numerical cross-check (e.g., ABCD re-analysis, SPICE linear-AC MNA simulation, SciPy reference, passivity/unitarity, or algebraic identity).
2. **Honest refusals over silent approximations.** If a specification is structurally impossible (e.g., even-order doubly-terminated lossless Elliptic/Chebyshev-II LC ladder, even-order singly-terminated Chebyshev-I, Nyquist violation) or hits a measured float64 conditioning wall, raise a clear error naming the theorem or measured limit — never silently alter the order, clip values, or emit an unverified circuit.
3. **Every verification gate must be proven non-decorative.** Pair positive verification tests with tamper / negative tests (e.g., +1% element perturbation, wrong termination, non-finite inputs) that MUST fail loudly.
4. **Precision is part of correctness.**
   - Use `np.all(np.isfinite(...))` explicitly (`NaN > tol` evaluates to `False` in Python/NumPy).
   - Compare floating-point port terminations (`r_source` vs `r_load`) with `math.isclose(..., rel_tol=1e-9, abs_tol=0.0)` to tolerate float64 ULP drift after round-trip Norton transforms.
   - Evaluate deep stopbands in the log domain and export verification SPICE netlists with `sig=17` (exact float64 round-trip).
5. **Documentation must always stay up to date — BOTH repository `.md` docs AND the wired in-app GUI Help.** Every feature, math/model change, CLI flag, topology, module, preset, export, or workflow update MUST update the affected Markdown docs (`README.md`, `docs/*.md`, `AGENTS.md`) **and** the wired bilingual GUI Help (`src/filterbench/ui/docs_dialog.py`, `src/filterbench/ui/i18n.py`, and right-panel context help in `src/filterbench/ui/main_window.py`) in the same change. Undocumented or stale docs count as an incomplete task.
6. **Never leave temporary files in the repository**, and **never `git commit` or push** unless explicitly requested by the user.

---

## 2. Development Environment & Commands

- **Python / Venv:** Python 3.12+ managed via `uv` (`.venv/bin/python`, `.venv/bin/pytest`, `.venv/bin/filterbench`).
- **Headless execution:** Always set `QT_QPA_PLATFORM=offscreen` for GUI tests and `MPLBACKEND=Agg` for headless CLI/plot runs.

```bash
# Fast targeted test run
QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_<module>.py -v

# 6-layer CLI, SPICE MNA, digital, preset-parity & RU-leak audit tests
QT_QPA_PLATFORM=offscreen .venv/bin/pytest tests/test_cli_audit.py tests/test_all_presets_workflow.py -v

# Full verification suite (must be 100% green before finishing)
QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q

# CLI smoke invocation (headless, no PNG written)
MPLBACKEND=Agg .venv/bin/filterbench design --approx butterworth --type lowpass --order 5 --cutoff 1e6 --lc --r0 50 --no-plot-file
```

---

## 3. Architecture & Module Ownership Map

Whenever you modify a module, check its coupled modules and run its primary tests:

| Domain | Source Modules (`src/filterbench/`) | Primary Test Suites (`tests/`) | Key Invariants |
|---|---|---|---|
| **Analog Core** | `core/spec.py`, `prototype.py`, `response.py`, `tf.py`, `timedomain.py`, `autoorder.py`, `gaussian_lp.py`, `legendre_lp.py` | `test_core.py`, `test_autoorder.py`, `test_gaussian_lp.py`, `test_legendre_lp.py`, `test_asym_band.py`, `test_readout.py` | Strict LHP poles, exact cutoff/DC edges, b/a ↔ zpk round-trip, `N` passes & `N-1` fails, ringing cycles == duration / T_ring |
| **Passive LC Synthesis** | `lc.py`, `lc_chebyshev.py`, `lc_elliptic.py`, `lc_band.py`, `lc_coupled.py`, `singly_terminated.py` | `test_lc.py`, `test_lc_chebyshev.py`, `test_lc_elliptic.py`, `test_lc_band.py`, `test_lc_coupled.py`, `test_lc_unequal.py`, `test_singly_terminated.py` | ABCD re-analysis `< 1e-10 dB`, passivity `|S11|²+|S21|² ≤ 1+1e-9`, `LCLadder.approx` preserved, SPICE MNA parity `< 1e-9 dB` |
| **LC Real-World & Transforms** | `lc_transforms.py`, `lc_tuning.py`, `eseries.py`, `montecarlo.py` | `test_lc_transforms.py`, `test_lc_tuning.py`, `test_eseries.py`, `test_montecarlo.py` | Norton / π↔T / split / balanced invariance `< 1e-10 dB`, parasitic fields (`dcr_ohm`, `srf_hz`, `esl_h`, `r_esr`, `r_series`) preserved & impedance-scaled |
| **Active Op-Amp** | `active_cascade.py`, `topology.py` | `test_active_cascade.py`, `test_topology.py`, `test_tow_thomas.py`, `test_akerberg_mossberg.py`, `test_mc_stage.py`, `test_spice_export.py` | 3-leg verification (coeff identity, roots, grid `≤ 1e-10`), SPICE MNA disk round-trip `≤ 1e-10`, ascending-Q stage order, practical divider scaling |
| **Digital IIR & FIR** | `digital.py` | `test_digital.py`, `test_cli_audit.py` | Stability `|p| < 1`, bilinear vs SciPy `< 1e-6 dB`, impulse/step-invariant `< 1e-12`, FIR vs `firwin` `< 1e-12`, Type-II Nyquist enforcement |
| **RF Matching & Delay** | `matching.py`, `allpass.py`, `smith.py` | `test_matching.py`, `test_allpass.py`, `test_delayeq.py`, `test_smith.py`, `test_polar.py` | `|Z_in(f0) - R_S| < 1e-10`, all-pass `||H| - 1| < 1e-12`, `τ(ω0) = 4Q/ω0` |
| **Exports, Imports & Reports** | `exports.py`, `spice_sim.py`, `ftr_import.py`, `project.py`, `pdf_report.py`, `schematic.py` | `test_exports.py`, `test_touchstone.py`, `test_spice_export.py`, `test_ftr_import.py`, `test_project.py`, `test_pdf_report.py`, `test_schematic.py` | Touchstone column-major `S11,S21,S12,S22`, strict schema validation, EN/RU PDF parity & log localization |
| **CLI** | `cli.py` | `test_cli_audit.py`, `test_audit_regressions.py`, `test_track1_quickwins.py` | Unified LC pipeline, orphan/incompatible flag rejection (`rc = 2`), finite/domain input checks, zero `nan`/`inf` leaks |
| **Desktop GUI & Presets** | `ui/main_window.py`, `plot_canvas.py`, `schematic_widget.py`, `tools_dialogs.py`, `docs_dialog.py`, `i18n.py`, `theme.py`, `presets.py`, `settings.py`, `runtime.py` | `test_gui.py`, `test_i18n.py`, `test_presets.py`, `test_settings.py`, `test_runtime_portable.py`, `test_all_presets_workflow.py` | CLI ↔ GUI parity across all 34 presets, full RU bench workflow, zero cross-preset state leakage, clean offscreen rendering |

---

## 4. Mandatory Workflow: Modify → Update → Prove

Follow the relevant playbook(s) for **every** change you make.

### 4.1 Modifying Math, Synthesis, or Transforms
1. **Derive & check invariants first:** Verify the exact mathematical definition, limiting cases (`Q → ∞`, `tol → 0`, `DCR/ESL → 0`, `SRF → ∞`, `R_S = R_L`), and parity/realizability theorems before editing.
2. **Preserve metadata & real-world fields:** Any function constructing a new `LCLadder` or `LCElement` MUST preserve `approx`, `balanced`, `r_series`, `r_esr`, `dcr_ohm`, `srf_hz`, and `esl_h` (with proper impedance scaling `L → k·L`, `C → C/k`, `R → k·R`, `ESL → k·ESL`, `SRF → SRF` invariant under impedance scaling).
3. **Cross-verify against an independent oracle:**
   - Passive LC → ABCD vs defining target **and** `spice_sim.py` MNA + passivity `|S11|² + |S21|² ≤ 1 + 1e-9`.
   - Active → `cascade.verify()` (3 legs) **and** `verify_active_spice()` disk round-trip.
   - Digital → `scipy.signal` (`firwin`, `butter`/`cheby1`/`cheby2`/`ellip`) or exact time-domain sample identity.
4. **Add tamper / negative tests:** Prove that a +1% element perturbation or invalid input fails the new verifier loudly.

### 4.2 Adding or Modifying CLI Flags / Subcommands (`src/filterbench/cli.py`)
1. **Keep one unified post-processing pipeline:** Never add an early `return 0` inside `cmd_design` that bypasses Q, parasitics, E-series, Discrete Fit, LC transforms, Monte Carlo, or exports (this was a real bug on `--lc-coupled`).
2. **Validate all inputs upfront:**
   - Reject `NaN`, `±inf`, negative resistances/parasitics, non-positive frequencies/Q/SRF, and invalid choices with `rc = 2` and a clear `error: ...` on `stderr`.
   - Update orphan-flag checks when `--lc` or `--components`/`--spice` is omitted.
   - Update mutual-exclusion checks (e.g., `--st` vs doubly-terminated-only flags, `--beta` on non-Kaiser FIR windows).
3. **Sync CLI ↔ GUI:** If the flag maps to a GUI control, update `MainWindow._build_cli_command()` in `src/filterbench/ui/main_window.py` and verify the generated command runs cleanly (`rc = 0`).
4. **Update CLI docs & tests:** Update [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md), `docs/BATCH_AND_PRODUCTION.md` (if batch-relevant), the wired GUI Help (`docs_dialog.py` & `i18n.py`, EN and RU), and add cases to `tests/test_cli_audit.py`.

### 4.3 Updating GUI Widgets, Presets, or Charts
1. **Cross-preset state isolation:** Whenever you add a new input widget or checkbox in `MainWindow`, you MUST also reset/apply it in `_apply_preset()` and include it in project save/load (`project.py`) and undo snapshots if applicable. Never let state from Preset A leak into Preset B.
2. **Presets (`src/filterbench/presets.py`):**
   - Every new built-in preset MUST have matching entries in **both** `BUILTIN_PRESETS` and `BUILTIN_PRESETS_RU`.
   - Every built-in preset MUST pass CLI ↔ GUI parity (`test_all_builtin_preset_cli_commands_succeed_cleanly` in `tests/test_cli_audit.py`) and GUI synthesis without errors.
3. **Bilingual EN / RU localization (Section 5 below):**
   - Translate every new UI label/tooltip in `src/filterbench/ui/i18n.py`.
   - Translate every new log/diagnostic/report line in `src/filterbench/pdf_report.py` (`localize_log_text` / PDF headings).
   - Update `src/filterbench/ui/docs_dialog.py` and `src/filterbench/ui/i18n.py` (both EN and RU tabs) plus `main_window.py` context help whenever user-visible behavior changes, and keep the matching `docs/*.md` files synchronized.
4. **Chart readability:** Keep special-point callouts away from trace curves and edges; check both Bode (All/Mag/Phase/Delay), Smith, Polar, P-Z/Taps, and Time & Ringing views.

### 4.4 Updating Exports, Imports, or File Formats
1. **Touchstone `.s2p`:** Maintain column-major 2-port order (`S11, S21, S12, S22`), reject non-finite resonance points, and use `math.isclose(r_source, r_load, rel_tol=1e-9)` with positive/finite checks.
2. **SPICE `.cir`:** Keep netlist comments pure ASCII (`ohm`, not `Ω`), preserve 6-digit default for human LC netlists and `sig=17` for MNA-verified active exports, and verify through `spice_sim.py`.
3. **PDF Reports (`pdf_report.py`):** Verify both `"en"` and `"ru"` exports produce strictly single-language output with zero English leaks in RU mode and zero Cyrillic leaks in EN mode.
4. **Project / Legacy Files (`project.py`, `ftr_import.py`):** Enforce strict finite-number & schema validation; keep backward compatibility for existing `.fbench.json` files.

### 4.5 Version Bump & Release Packaging Checklist
When asked to bump the version, update **all four** synchronized locations:
1. `pyproject.toml` → `version = "X.Y.Z"`
2. `src/filterbench/__init__.py` → fallback `__version__ = "X.Y.Z"`
3. `packaging/version_info.txt` → `filevers`, `prodvers`, `FileVersion`, `ProductVersion`
4. `README.md` → artifact filename examples (`vX.Y.Z`)

Check packaging scripts (`packaging/build_macos_dmg.sh`, `packaging/build_windows_portable.ps1`, `packaging/build_linux.sh`) and CI workflows (`.github/workflows/build-*.yml`) — they read version dynamically from `pyproject.toml`.

### 4.6 Keeping Documentation Synchronized (`.md` Bundle + Wired GUI Help)
Whenever code behavior, architecture, modules, math, CLI flags, presets, exports, or GUI controls change, update **both** documentation surfaces before finishing:

| What Changed | Update These `.md` Files | Update These Wired GUI Help Files |
|---|---|---|
| Architecture, pipelines, data models, or packaging | [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [README.md](README.md) | `ui/docs_dialog.py` (`_architecture_html`), `ui/i18n.py` (`docs_architecture_ru`) |
| Added, renamed, or reorganized modules / public APIs | [docs/MODULES_REFERENCE.md](docs/MODULES_REFERENCE.md), [README.md](README.md), [AGENTS.md](AGENTS.md) | `ui/docs_dialog.py` (`_architecture_html`), `ui/i18n.py` (`docs_architecture_ru`) |
| Formulas, topologies, realizability rules, or numerical limits | [docs/MATH_REFERENCE.md](docs/MATH_REFERENCE.md), [docs/FEATURE_TRACKING.md](docs/FEATURE_TRACKING.md) | `ui/docs_dialog.py` (`_math_html` / `_realworld_html`), `ui/i18n.py` (`docs_math_ru` / `docs_realworld_ru`), `ui/main_window.py` (`HELP` context entries) |
| CLI subcommands, flags, defaults, or exit rules | [docs/CLI_REFERENCE.md](docs/CLI_REFERENCE.md), [docs/BATCH_AND_PRODUCTION.md](docs/BATCH_AND_PRODUCTION.md) | `ui/docs_dialog.py` (`_cli_exports_html` / `_batch_production_html`), `ui/i18n.py` (`docs_cli_exports_ru` / `docs_batch_production_ru`) |
| GUI tools, shortcuts, charts, exports, or presets | [README.md](README.md), [docs/README.md](docs/README.md) | `ui/docs_dialog.py` (`_overview_html` / `_tools_html` / `Worked Examples`), `ui/i18n.py`, `ui/main_window.py` (Help menu & context help) |
| Verification methodology, tolerances, or sign-off gates | [docs/VALIDATION_AND_PROOF.md](docs/VALIDATION_AND_PROOF.md), [AGENTS.md](AGENTS.md) | `ui/docs_dialog.py` (`_architecture_html`), `ui/i18n.py` (`docs_architecture_ru`) |

Always verify after editing docs:
1. Every new or edited CLI/Python snippet in `.md` files and `docs_dialog.py` executes cleanly (`rc == 0`).
2. Every relative Markdown link and `#anchor` resolves cleanly.
3. Both EN and RU GUI Help tests pass (`tests/test_i18n.py` and `tests/test_gui.py`).

---

## 5. Localization (EN / RU) & Formatting Contract

| Must Translate to RU | Must Stay English / Standard Technical |
|---|---|
| All GUI labels, buttons, tabs, menus, tooltips, dialogs (`ui/i18n.py`) | SI units: `Hz`, `kHz`, `MHz`, `GHz`, `Ω`, `mΩ`, `kΩ`, `MΩ`, `dB`, `dB·Ω`, `nH`, `µH`, `mH`, `pF`, `nF`, `µF`, `ns`, `µs`, `ms`, `s` |
| Rendered app logs & CLI diagnostics shown in GUI (`pdf_report.py` `localize_log_text`) | IEC E-series names: `E6`, `E12`, `E24`, `E48`, `E96` |
| PDF report headings, tables, chart labels, legends (`pdf_report.py`) | Preset IDs, filenames, CLI flags (`--approx`, `--lc-q`), SPICE `.cir` netlist syntax & ASCII `ohm` comments |
| Built-in preset display titles/descriptions (`presets.py` `BUILTIN_PRESETS_RU`) | Proper names & standard acronyms when established (`SPICE`, `Touchstone`, `BOM`, `SRF`, `DCR`, `ESL`, `Q_L`, `Q_C`, `S21`, `S11`, `Optimum-L`) |
| In-app handbook (`ui/docs_dialog.py`) | Exact unit symbol in user-facing logs/UI: always use `Ω` (never `ohm` in GUI/CLI headers) |

After touching any log string or UI message, run the RU leak scan (see [docs/VALIDATION_AND_PROOF.md §2.6](docs/VALIDATION_AND_PROOF.md#layer-6--localization-enru--ui-visual-validation)).

---

## 6. Known Engineering Pitfalls (Do Not Reintroduce)

- **Float-ULP `r_source == r_load` failure:** Double Norton transforms (e.g., `equal_inductors_bandpass`) can produce `r_load = 50.000000000000014`. Never compare `r_source != r_load` directly; use `math.isclose(..., rel_tol=1e-9, abs_tol=0.0)` and snap ULP drift at synthesis output.
- **`np.poly` high-order instability:** Sequential root-to-polynomial convolution degrades rapidly above `N ≈ 15`. Use closed-form recursions, pairwise conjugate quadratics, or direct root-product evaluations for high orders.
- **`scipy.signal.zpk2sos` degree-short bug:** For sampled IIR transforms (`impulse-invariant`, `step-invariant`, `matched-z`) where `len(z) < len(p)`, SciPy's `zpk2sos` introduces a spurious `z` factor. Always keep FilterBench's own SOS sectionizer in `digital.py`.
- **Unbuffered passive stage chaining in SPICE:** Chaining 1st-order RC/CR stages directly loads the preceding stage (~43% error). Always isolate passive stages with unity VCVS buffers in `active_spice_netlist`.
- **`NaN > tol` silent pass:** Always check `np.all(np.isfinite(arr))` before threshold assertions.
- **Early returns bypassing post-processing:** Never return early inside `cli.py` LC synthesis branches before parasitics, E-series, transforms, Monte Carlo, and exports run.
- **Parasitic metadata drop in transforms:** Every LC transform (`norton_transform`, `pi_to_t`, `t_to_pi`, `split_element`, `scale_impedance`, `scale_frequency`, `to_balanced_ladder`) must copy/scale `dcr_ohm`, `srf_hz`, `esl_h`, `r_esr`, `r_series`, and `approx`.
- **Broken documentation examples:** Always execute every new or edited CLI/Python snippet in `README.md`, `docs/*.md`, and `docs_dialog.py` (e.g., never pass an even-order Chebyshev-I ladder to `--lc-s2p` because `R_L ≠ R_S`).
- **Chebyshev-II `cutoff_hz` is the $-R_s$ stopband edge, not the passband edge:** Any passband metric (`eseries._reverify`, `lc_tuning._passband_grid`) must locate the lossless $-3.01\text{ dB}$ passband edge(s) on Chebyshev-II ladders rather than probing up to `cutoff_hz`.

---

## 7. Sign-Off Gate Before Reporting Done

Before concluding any task, confirm **all** of the following:
1. Targeted unit & regression tests for every changed module pass (`0` failures).
2. Independent oracle / tamper tests exist for any new or modified calculation.
3. CLI ↔ GUI parity and RU localization leak check pass for any CLI/GUI/preset/log change.
4. Both repository `.md` docs (`README.md`, `docs/*.md`, `AGENTS.md`) **and** the wired bilingual GUI Help (`docs_dialog.py`, `i18n.py`, context help) are up to date, with all modified doc snippets and relative links verified.
5. Full test suite passes cleanly: `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q`.
6. `git status -s` contains only intended tracked/test/doc files — zero stray temp artifacts or unrequested commits.
