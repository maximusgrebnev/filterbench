# FilterBench — Components & Modules Reference

Complete module-by-module reference for every package, component, and test suite in **FilterBench** (`src/filterbench/`, `packaging/`, and `tests/`).

---

## 1. Pure Analog Math Core (`src/filterbench/core/`)

Zero GUI dependencies; relies only on `numpy` and `scipy`.

| Module | Purpose | Key Public API | Primary Tests |
|---|---|---|---|
| `core/spec.py` | Immutable filter specification & enums (`7` approximations × `4` filter types + asym-BP). | `FilterType`, `Approximation`, `FilterSpec` | `test_core.py`, `test_asym_band.py` |
| `core/prototype.py` | Continuous-time prototype pole/zero synthesis (`Butterworth`, `Chebyshev I`, `Chebyshev II`, `Elliptic`, `Bessel ≤ 26`, `Gaussian`, `Legendre`) and LP→HP/BP/BS/asym-BP frequency transforms. | `Prototype`, `design_prototype()`, `prototype_for_approx()` | `test_core.py`, `test_asym_band.py` |
| `core/gaussian_lp.py` | Truncated Maclaurin-series Gaussian prototype (`1/√M_n(ω²)`, strictly LHP roots, exact −3.01 dB cutoff rescaling). | `gaussian_M_coeffs()`, `gaussian_poles()`, `gaussian_minus3db()` | `test_gaussian_lp.py` |
| `core/legendre_lp.py` | Papoulis Optimum-L ("Monotonic Class L") prototype via Bond's integral polynomial construction (`L_n(1) = 1`, exact −3.01 dB at cutoff). | `legendre_L_coeffs()`, `legendre_poles()` | `test_legendre_lp.py` |
| `core/response.py` | Frequency-response sweep evaluation (magnitude dB, unwrapped phase deg, numerical group delay s) and CSV export. | `FrequencyResponse`, `analyze()`, `default_sweep()` | `test_core.py`, `test_readout.py` |
| `core/tf.py` | Guarded transfer-function polynomial extraction (`B(s)/A(s)` and `B(z⁻¹)/A(z⁻¹)`) with overflow protection. | `PolynomialOverflowError`, `transfer_function()`, `tf_from_sos()`, `format_poly()`, `format_poly_zinv()` | `test_readout.py` |
| `core/timedomain.py` | Frequency-normalized analog step/impulse responses, DC gain, and filter ringing analysis (1st lobe %, pre-ringing, energy ratio, `f_ring`, ±1%/2%/5% settling time & exact cycle count). | `TimeResponse`, `RingingMetrics`, `step_response()`, `impulse_response()`, `analyze_ringing()`, `dc_gain()` | `test_readout.py`, `test_audit_regressions.py` |
| `core/autoorder.py` | Direct-verification minimum-order search meeting `(Rp, Rs, fstop)` for Butterworth, Chebyshev I, Elliptic, Gaussian, and Legendre (honestly refuses Bessel & Chebyshev II). | `auto_order()`, `meets_spec()`, `MaxOrderError` | `test_autoorder.py` |

---

## 2. Passive LC Synthesis, Transforms & Real-World Engines (`src/filterbench/`)

| Module | Purpose | Key Public API | Primary Tests |
|---|---|---|---|
| `lc.py` | Passive LC data model (`LCElement`, `LCLadder`), doubly-terminated Butterworth LP/HP ladders, $2\times 2$ ABCD cascade evaluator, S-parameters, image impedances, finite `Q_L`/`Q_C` (Constant-Q RF & Fixed-$f_0$ ESR), and `DCR`/`SRF`/`ESL` parasitics. | `LCElement`, `LCLadder`, `butterworth_g()`, `lc_lowpass()`, `lc_highpass()`, `ladder_abcd()`, `ladder_transfer()`, `ladder_gt_db()`, `ladder_s_params()`, `ladder_image_impedances()`, `with_coil_q()`, `with_component_q()`, `with_parasitics()`, `verify_butterworth()` | `test_lc.py`, `test_audit_regressions.py` |
| `lc_chebyshev.py` | Doubly-terminated Chebyshev Type-I LP/HP ladders at arbitrary order (Bowick/LibreTexts recursion primary + Cauer extraction cross-check + per-order ABCD artifact gate; enforces even-order load mismatch theorem). | `LCSynthesisError`, `chebyshev_g()`, `chebyshev_lowpass()`, `chebyshev_highpass()`, `verify_chebyshev()`, `chebyshev_t_real()` | `test_lc_chebyshev.py` |
| `lc_elliptic.py` | Doubly-terminated Elliptic & Chebyshev-II resonant-arm LC ladders for odd orders `N = 3..11` (exact Darlington/Fujisawa zero-shifting extraction, min-L `π` & min-C `T` duals, unequal `R_S ≠ R_L`, arbitrary tank zero-order, and structural even-N impossibility refusal). | `StopbandLCError`, `StopbandTarget`, `elliptic_transmission_zeros()`, `stopband_target()`, `lc_pi3_closed()`, `lc_t3_closed()`, `stopband_lc_ladder()`, `verify_stopband_lc()`, `elliptic_lc_refusal()` | `test_lc_elliptic.py`, `test_lc_unequal.py` |
| `lc_band.py` | Exact LP→BP/BS element and Foster-I resonant-arm transformations across all families with log-domain ABCD verification and analytic bandstop center masking. | `BandTransformError`, `band_map_omega()`, `band_transform()`, `butterworth_bandpass()`, `butterworth_bandstop()`, `chebyshev_bandpass()`, `chebyshev_bandstop()`, `stopband_band_ladder()`, `verify_band()`, `verify_stopband_band()` | `test_lc_band.py` |
| `lc_coupled.py` | All-pole Darlington unequal-termination ladders (`Butterworth`, `Chebyshev I`, `Bessel`, `Gaussian`, `Legendre`), wideband Coupled-Resonator Shunt-C & Series-C BP (with optional end-coupling target `L` and swap end LC), Equal-Inductor Norton BP, and balanced differential `Z/2` rail splitting. | `CoupledResonatorResult`, `ALLPOLE_APPROXIMATIONS`, `chebyshev_even_min_r_ratio()`, `allpole_doubly_terminated_g()`, `allpole_lc_ladder()`, `coupled_shunt_c_bandpass()`, `coupled_series_c_bandpass()`, `equal_inductors_bandpass()`, `to_balanced_ladder()` | `test_lc_coupled.py`, `test_lc_unequal.py` |
| `singly_terminated.py` | Cauer-I singly-terminated ladders (`load`, `source`, and J-dual `current` transimpedance modes) across LP/HP/BP/BS for Butterworth, Chebyshev I (odd $\le 33$), Bessel ($\le 21$), Gaussian ($\le 19$), and Legendre ($\le 25$), with sorted factor-tree spectral factorization and DC theorem enforcement. | `STSynthesisError`, `STLadder`, `STBandLadder`, `st_lowpass()`, `st_highpass()`, `st_bandpass()`, `st_bandstop()`, `st_lowpass_g()`, `st_highpass_g()` | `test_singly_terminated.py` |
| `lc_transforms.py` | Exact S-parameter-preserving LC circuit transformations preserving and impedance-scaling all parasitic fields (`dcr_ohm`, `srf_hz`, `esl_h`, `r_esr`, `r_series`) and `approx`. | `NortonTransform`, `norton_transform()`, `pi_to_t()`, `t_to_pi()`, `split_element()`, `scale_impedance()`, `scale_frequency()` | `test_lc_transforms.py` |
| `lc_tuning.py` | RF LC ladder optimizers: `sequence_zeros_analyze` (ranks all `k!` zero-extraction orders for odd-N Elliptic/Cheb-II) and `discrete_fit_optimize` (locks E-series inductors and optimizes capacitors with passband `|S21|`, peak `|S11|` excess guard, and notch preservation). | `ZeroSequenceCandidate`, `SequenceZerosReport`, `DiscreteFitReport`, `sequence_zeros_analyze()`, `discrete_fit_optimize()` | `test_lc_tuning.py` |
| `eseries.py` | IEC 60063 preferred-value tables (`E6`, `E12`, `E24`, `E48`, `E96`), independent L/C ladder snapping, active R/C snapping, and re-verified degradation reports. | `E_SERIES`, `SERIES_TOLERANCE_PCT`, `nearest()`, `round_ladder()`, `round_active_cascade()`, `RoundingReport`, `ActiveRoundingReport`, `ElementRounding` | `test_eseries.py` |
| `montecarlo.py` | Central-difference element sensitivity (`dB / +1%` and Bode normalized sensitivity) and seeded non-linear Monte Carlo tolerance/yield simulation for both LC ladders and active op-amp stages. | `MonteCarloReport`, `monte_carlo_gt()`, `sensitivity()`, `stage_elements()`, `stage_sensitivity()`, `StageMonteCarloReport`, `monte_carlo_stage()` | `test_montecarlo.py`, `test_mc_stage.py` |

---

## 3. Active Op-Amp, Digital & RF Engines (`src/filterbench/`)

| Module | Purpose | Key Public API | Primary Tests |
|---|---|---|---|
| `topology.py` | Closed-form active & passive biquad/stage synthesis and nodal-verified transfer models: 1st-order RC, Sallen-Key LP/HP, MFB LP/BP, State-Variable (SVF), Tow-Thomas, Akerberg-Mossberg, Band-Stop Pair, and Passive Twin-T notch. | `FirstOrderRC`, `SallenKeyLP`, `SallenKeyHP`, `MFBLP`, `MFBBP`, `StateVariable`, `TowThomas`, `AkerbergMossberg`, `BandStopPair`, `TwinTNotch`, `sallen_key_lp()`, `mfb_bp()`, `tow_thomas()`, `akerberg_mossberg()`, `svf()`, `twin_t_notch()` | `test_topology.py`, `test_tow_thomas.py`, `test_akerberg_mossberg.py` |
| `active_cascade.py` | Pole/zero-driven active cascade synthesis supporting all 7 families, arbitrary transmission zeros, user `--notch-hz` stages, asym-BP, 5 biquad topologies, ascending-Q stage ordering, practical divider scaling (`≤ 100 kΩ` target + `> 200 kΩ` bench note), and 3-leg algebraic/root/grid verifier. | `ACTIVE_TOPOLOGIES`, `ActiveSynthesisError`, `BiquadStage`, `NotchSection`, `FirstOrderHP`, `GainStage`, `ActiveCascade`, `active_cascade()`, `user_notch_pz()` | `test_active_cascade.py`, `test_asym_band.py` |
| `digital.py` | Digital IIR synthesis (`bilinear` w/ prewarping, `impulse-invariant`, `step-invariant` ZOH, `matched-z`, custom degree-safe SOS sectionizer) and linear-phase windowed-sinc FIR (`rectangular`, `hann`, `hamming`, `blackman`, `kaiser`). | `DigitalFilter`, `design_iir()`, `design_fir()`, `bilinear_zpk()`, `impulse_invariance_zpk()`, `step_invariance_zpk()`, `matched_z_zpk()`, `DIGITAL_METHODS`, `prewarp()`, `window_taps()`, `WINDOWS` | `test_digital.py`, `test_cli_audit.py` |
| `matching.py` | Lumped L, Pi, and T impedance matching networks (low-pass & high-pass forms, virtual-resistance method, `Q > Q_min` enforcement, SI reactance formatting). | `MatchL`, `MatchPi`, `MatchT`, `l_match()`, `pi_match()`, `t_match()`, `match_q_min()` | `test_matching.py` |
| `allpass.py` | 1st/2nd-order all-pass delay sections (`τ(ω0) = 4Q/ω0`) and multi-start least-squares cascaded group-delay equalizer synthesis. | `AllPassSection`, `allpass_1st()`, `allpass_2nd()`, `allpass_2nd_for_delay()`, `allpass_cascade()`, `verify_allpass()`, `DelayEqualizerError`, `EqualizerReport`, `design_delay_equalizer()` | `test_allpass.py`, `test_delayeq.py` |
| `smith.py` | Conformal Smith-chart reflection transforms (`z ↔ Γ`) and exact constant-resistance / constant-reactance circle geometry. | `z_to_gamma()`, `gamma_to_z()`, `constant_r_circle()`, `constant_x_circle()` | `test_smith.py`, `test_polar.py` |

---

## 4. Verification, Exports, Reporting, Persistence & CLI (`src/filterbench/`)

| Module | Purpose | Key Public API | Primary Tests |
|---|---|---|---|
| `spice_sim.py` | Minimal linear-AC Modified Nodal Analysis (MNA) SPICE netlist parser & phasor solver (`R/C/L/V/I/E/G` + `.ac dec\|lin`; strict error reporting on unsupported devices or singular matrices). | `SpiceParseError`, `SpiceSingularError`, `SpiceVerificationError`, `Device`, `SpiceCircuit`, `parse_spice_netlist()` | `test_spice_export.py`, `test_cli_audit.py` |
| `exports.py` | Touchstone v1 `.s1p`/`.s2p` reader & column-major writer (`RI/MA/DB × HZ/KHZ/MHZ/GHZ`, float-ULP `R_S ≈ R_L` tolerance), passive LC SPICE writer (including DCR/SRF/ESL & balanced differential), and verify-before-ship active SPICE writer (`sig=17`). | `ladder_s_matrix()`, `write_touchstone_s2p()`, `write_spice_netlist()`, `TouchstoneData`, `read_touchstone()`, `interp_touchstone()`, `active_spice_netlist()`, `write_active_spice()`, `verify_active_spice()`, `timestamped_filename()` | `test_exports.py`, `test_touchstone.py`, `test_spice_export.py` |
| `schematic.py` | UI-agnostic vector schematic layout engine for passive LC (single-ended & balanced), singly-terminated, and active cascades, plus BOM extraction and EN/RU standalone SVG export. | `Wire`, `Junction`, `Symbol`, `Annotation`, `BOMRow`, `SchematicDocument`, `format_si()`, `schematic_from_lc_ladder()`, `schematic_from_st_ladder()`, `schematic_from_active_cascade()`, `to_svg(..., lang="en"|"ru")` | `test_schematic.py`, `test_all_presets_workflow.py` |
| `plotting.py` | Headless Matplotlib plotting routines (Bode, Pole-Zero, Digital, Time & Ringing, Smith, Polar), smart group-delay notch clipping (`apply_group_delay_ylim`), and `FreeSpacePlacer` anti-overlap label placement. | `plot_bode()`, `plot_pole_zero()`, `plot_design()`, `plot_digital()`, `plot_time_response()`, `plot_smith_chart()`, `plot_polar_response()`, `apply_group_delay_ylim()`, `FreeSpacePlacer` | `test_polar.py`, `test_smith.py`, `test_gui.py` |
| `pdf_report.py` | Multi-page printable vector PDF engineering dossier generator (EN / RU) and full Russian log/network/BOM phrase localization (`localize_log_text`, `localize_network_report`). | `PDFReportData`, `export_pdf_report()`, `localize_engineering_phrase()`, `localize_bom_field()`, `localize_network_report()`, `localize_log_text()` | `test_pdf_report.py`, `test_i18n.py`, `test_cli_audit.py` |
| `ftr_import.py` | Pure-Python parser for legacy plain-text `.ftr` / `.tfr` filter specification files. | `FTR_EXTENSIONS`, `FTRImportError`, `FTRImportResult`, `is_ftr_path()`, `parse_ftr_text()`, `load_ftr_file()` | `test_ftr_import.py` |
| `presets.py` | Library of **34 grouped built-in presets** (EN & RU translations) plus user custom preset persistence (`presets.json`). | `BUILTIN_PRESETS`, `BUILTIN_PRESETS_RU`, `localize_preset()`, `localize_preset_group()`, `all_presets()`, `grouped_presets()`, `save_user_preset()`, `delete_user_preset()` | `test_presets.py`, `test_cli_audit.py` |
| `project.py` | Strict schema-validated `.fbench.json` workspace persistence (`params`, `ui_state`, `notes`). | `ProjectFileError`, `FilterProject`, `default_params()`, `default_ui_state()`, `default_project()`, `validate_project_dict()`, `save_project()`, `load_project()` | `test_project.py` |
| `settings.py` | Persistent user settings (`~/.filterbench/settings.json` or portable `FilterBench_Data/settings.json`): language, theme, layout, R0, precision, ringing band, auto-save, timestamps. | `AppSettings`, `default_settings()`, `default_settings_path()`, `load_settings()`, `save_settings()` | `test_settings.py` |
| `runtime.py` | Frozen-bundle detection (PyInstaller Windows portable, macOS `.app`, Linux `.AppImage`/tarball), asset discovery, UTF-8 console stdio safety, and portable data/cache path wiring. | `is_frozen()`, `is_macos_app_bundle()`, `is_linux_appimage()`, `is_portable_mode()`, `executable_dir()`, `ui_assets_dir()`, `portable_data_dir()`, `ensure_utf8_stdio()`, `configure_portable_environment()` | `test_runtime_portable.py` |
| `cli.py` | Full command-line interface (`design`, `iir`, `fir`, `match`, `s2p`, `allpass`, `gui`) with unified LC post-processing, upfront input/orphan/mutual-exclusion validation, and exit-code contract (`0` / `2`). | `cmd_design()`, `cmd_iir()`, `cmd_fir()`, `cmd_match()`, `cmd_s2p()`, `cmd_allpass()`, `main()` | `test_cli_audit.py`, `test_audit_regressions.py`, `test_track1_quickwins.py` |

---

## 5. Desktop GUI Workbench (`src/filterbench/ui/`)

Requires `PySide6 >= 6.6`. Tested headlessly under `QT_QPA_PLATFORM=offscreen`.

| Module | Purpose | Key Classes / Functions | Primary Tests |
|---|---|---|---|
| `ui/main_window.py` | Primary RF/EDA workbench window: parameter inspector, real-time validation & one-click fixes, synthesis dispatch, variant manager (`ABCD` / `Discrete Fit` / `LC Transformed`), Undo/Redo, exports, CLI command mirror, context help, and live EN/RU & 4-theme switching. | `FilterBenchWindow`, `OrderConstraint`, `available_analog_topologies()`, `allowed_order_constraint()`, `allowed_fir_taps_constraint()`, `run()` | `test_gui.py`, `test_i18n.py`, `test_cli_audit.py` |
| `ui/plot_canvas.py` | Embedded Qt6 Matplotlib canvas for Bode (All/Mag/Phase/Delay), Smith, Polar, P-Z / FIR Taps, and Time & Ringing charts with snapped on-chart cursor tracking, special-point callouts, Pin Compare, and Touchstone overlay. | `PlotCanvas`, `freq_scale_unit()`, `delay_scale_unit()` | `test_gui.py`, `test_polar.py` |
| `ui/schematic_widget.py` | High-DPI `QPainter` interactive schematic canvas supporting pan, zoom, hover tooltips, and click-to-edit components synced with BOM. | `SchematicWidget` | `test_schematic.py`, `test_gui.py` |
| `ui/tools_dialogs.py` | Interactive engineering tool dialogs backed by core engines: Monte Carlo & Sensitivity, Impedance Matching, Delay Equalizer, Sequence Zeros, Discrete Fit, and LC Circuit Transforms. | `MonteCarloSensitivityDialog`, `ImpedanceMatchDialog`, `DelayEqualizerDialog`, `SequenceZerosDialog`, `DiscreteFitDialog`, `LCTransformsDialog` | `test_gui.py`, `test_i18n.py` |
| `ui/component_dialog.py` | Interactive component value/Q/E-series/termination editor dialog plus custom preset Save & Manage dialogs. | `ComponentEditResult`, `ComponentEditDialog`, `SavePresetDialog`, `ManagePresetsDialog` | `test_gui.py`, `test_i18n.py` |
| `ui/docs_dialog.py` | Multi-tab integrated Documentation & Worked Examples dialog (`F1`) with live theme/language switching and one-click preset loading. | `DocsDialog`, `DOCS_TAB_ORDER`, `WORKED_EXAMPLES` | `test_gui.py`, `test_i18n.py` |
| `ui/settings_dialog.py` | Grouped-card application Settings dialog (`Ctrl/Cmd+,`). | `SettingsDialog` | `test_settings.py`, `test_i18n.py` |
| `ui/i18n.py` | Complete EN ↔ RU translation catalog (`tr`, `tr_fmt`), context-help localization, and Russian HTML handbook pages (`docs_*_ru`). | `normalize_language()`, `get_language()`, `set_language()`, `tr()`, `tr_fmt()`, `docs_*_ru()` | `test_i18n.py` |
| `ui/theme.py` | Four calibrated desktop palettes (`dark`, `dark_gray`, `light`, `light_gray`) and unified Qt QSS builder. | `get_palette()`, `build_qss()` | `test_gui.py` |
| `ui/controls.py` | Custom high-polish Qt controls: `ToggleSwitch`, `BlueCheckBox`, `CleanComboBox`, `ToastNotification`, wheel-scroll guards, and vector icon factories. | `ToggleSwitch`, `BlueCheckBox`, `CleanComboBox`, `ToastNotification`, `disable_wheel_scroll()` | `test_gui.py`, `test_i18n.py` |
| `ui/branding.py` | Monochrome sculptural wave app icon factory (`icns`/`ico`/`png`/`svg` + dock/taskbar scaling). | `render_logo_pixmap()`, `create_app_icon()` | `test_gui.py` |
| `ui/__main__.py` | Module launcher (`python -m filterbench.ui`). | Calls `main_window.run()` | — |

---

## 6. Packaging & CI (`packaging/` & `.github/workflows/`)

| File | Purpose |
|---|---|
| `packaging/filterbench_entry.py` | Frozen PyInstaller entry point calling `configure_portable_environment()` before Qt/Matplotlib init. |
| `packaging/filterbench_win_portable.spec`, `build_windows_portable.ps1`, `.bat`, `version_info.txt` | Windows x64 portable `.exe` (onefile) & `.zip` (onedir) build + PE version metadata + SHA256 sums. |
| `packaging/filterbench_macos.spec`, `build_macos_dmg.sh` | macOS `.app` bundle & `.dmg` builder supporting native `arm64`, Intel `x86_64` (native or Rosetta 2), or `--arch both`. |
| `packaging/filterbench_linux.spec`, `build_linux.sh`, `packaging/linux/*` | Linux `.AppImage` & portable `.tar.gz` builder + `.desktop` launcher & MIME associations (`.fbench.json`, `.ftr`, `.tfr`). |
| `.github/workflows/build-{windows-portable,macos,linux}.yml` | Automated cloud release & smoke-test workflows for all three OS targets. |
