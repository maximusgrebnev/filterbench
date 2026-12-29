# FilterBench `v0.2.1` Track A2b — Agent Implementation Plan (`FB-01` & `FB-02`)

> **Audited & Synchronized:** 2026-12-24 against live FilterBench codebase
> (`v0.1.4`, **clean** git tree at `13f69d8`, 2,388 passing tests, 34 built-in
> presets, 7 CLI subcommands, 4 themes, EN/RU localization).
> **Governing documents:** [docs/ROADMAP.md](../../ROADMAP.md) · [docs/FEATURE_TRACKING.md](../../FEATURE_TRACKING.md) · [AGENTS.md](../../../AGENTS.md)

---

## 1. Verified Baseline State (2026-12-24)

- **Version & Env:** `0.1.4` (`pyproject.toml`), Python `>=3.12`, core deps
  `numpy`, `scipy`, `matplotlib`, optional `gui` extra (`pyside6`), test env
  `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q` (2,388 tests). Note: `ruff`
  is **not** installed/configured and `CHANGELOG.md` does **not** exist in this repo.
- **CLI (`src/filterbench/cli.py`, 7 subcommands):** `design`, `fir`, `iir`,
  `match`, `s2p`, `allpass`, `gui`.
- **Schema (`src/filterbench/project.py`):** `SCHEMA_VERSION = 1`,
  `ProjectFileError(ValueError)`, `VALID_DOMAINS = ("analog", "iir", "fir")`,
  `active_chart_tab` bounded `lo=0, hi=4`. **CRITICAL:** `validate_project_dict`
  rebuilds the dict from a fixed allowlist — any new field (`eq_chain`) MUST
  be explicitly whitelisted or it is silently stripped!
- **GUI & i18n contracts (`tests/test_i18n.py`, `tests/test_gui.py`):**
  - `win.tabs.tabText(4)` is pinned to `"Time && Ringing"` / `"Время и звон"` —
    append Waterfall & CWT tabs at **indices 5 and 6**!
  - `tests/test_i18n.py` enforces exact key parity `HELP_RU == HELP`,
    `HELP_TITLES_RU == HELP_TITLES`, `CHART_DESC_RU == CHART_DESC`,
    `ddlg.doc_tabs.count() == 8`, and literal CLI count `"Все 7 подкоманд CLI"`
    (update `7 → 9` in `FB-01`, `9 → 11` in `FB-02`).
  - `FilterBenchWindow.build_cli_command()` (note: not `MainWindow._build_cli_command()`).
- **Zero FB-01 / FB-02 code exists yet** (all current `biquad` hits in
  `topology.py` / `active_cascade.py` are analog op-amp circuits — never
  conflate them with digital RBJ EQ biquads!).

---

## 2. Critical Audit Corrections Applied to `FB-01` & `FB-02`

Every mathematical, algorithmic, and contract bug found in the 2026-12-24 audit
has been patched directly inside `specs/FB-01_Biquad_Cards_AutoEQ.md` and
`specs/FB-02_Crossover_MinPhase.md`:

1. **`FB-01` RBJ Gain Factor Bug:** Fixed `A = 10^(gain_db / 40)` (original
   `10^(gain/20)` gave **2× dB** gain on PK/Shelf!).
2. **`FB-01` LP/HP Oracle Bug:** For RBJ 2nd-order LP/HP, `|H(f0)| = Q` (`0 dB`
   at default `Q = 1.0`, `-10·log10(2) ≈ -3.0103 dB` at Butterworth
   `Q = 1/sqrt(2)`, not `-3.0` within `1e-9`).
3. **`FB-01` CMSIS-DSP Sign Convention:** Pinned `cmsis`/`arm` export to
   standard ARM `arm_biquad_cascade_df2T_f32` `{b0, b1, b2, -a1, -a2}`
   (negated denominator vs SciPy SOS).
4. **`FB-01` `DigitalFilter` Crash Guards:** Defined `EQChain`, made
   `cascade_sos([])` return unity pass-through `[[1,0,0,1,0,0]]`, populated
   `zeros`/`poles` via `sos2zpk` so `DigitalFilter.metrics()` doesn't crash on
   `poles=None`, and guarded `DigitalFilter.describe()` for EQ cascades.
5. **`FB-02` Hilbert Transform on Log Grid Bug (~2,814° error!):** Replaced
   `scipy.signal.hilbert` on a log grid with **uniform linear grid `[0, f_max]`
   real-cepstrum / periodic FFT Hilbert transform**, reconciling `f[0] == 0.0`
   DC anchoring and Nyquist-zero handling.
6. **`FB-02` False RHP-Zero Claim:** Elliptic / Chebyshev-II zeros lie on the
   `jω` axis / unit circle (NOT RHP) and hit `|H| = 0` notches. Replaced
   excess-phase oracles with **Butterworth + `allpass.py`**, **linear-phase
   FIR (`design_fir`)**, and **Butterworth + pure delay**.
7. **`FB-02` Complex `H(f)` & Flat Module Paths:** Specified `eval_complex_response`
   helper (since `FrequencyResponse` stores only real `-240 dB`-clamped dB/deg)
   and flat module paths `src/filterbench/{crossover,minphase,trace_math}.py`.

---

## 3. Execution Order & Phase Table

```text
FB-01 (Biquad Cards, Auto-EQ, Waterfall & CWT) ──▶ FB-02 (Crossover Alignment, Min-Phase, Trace Math, Slots 1–4)
```

| Phase | Spec | New Headless Modules | New CLI | New Test Suites | Effort |
|---|---|---|---|---|---|
| **FB-01** | [FB-01_Biquad_Cards_AutoEQ.md](specs/FB-01_Biquad_Cards_AutoEQ.md) | `biquad.py`, `eq.py`, `ringing.py` | `eq`, `autoeq` | `test_biquad_cards.py`, `test_autoeq.py`, `test_ringing.py` | 5–7 d |
| **FB-02** | [FB-02_Crossover_MinPhase.md](specs/FB-02_Crossover_MinPhase.md) | `crossover.py`, `minphase.py`, `trace_math.py` | `align`, `minphase` | `test_crossover.py`, `test_minphase.py`, `test_trace_math.py` | 4–5 d |

---

## 4. Mandatory Sign-Off Gate (Per `AGENTS.md` §7)

A phase is **done** only when ALL of these pass:

1. **Full test suite:** `QT_QPA_PLATFORM=offscreen MPLBACKEND=Agg .venv/bin/pytest -q` green (0 failures, including `tests/test_i18n.py` and `tests/test_all_presets_workflow.py`).
2. **Headless purity check:**
   ```bash
   rg -n "PySide6" src/filterbench/biquad.py src/filterbench/eq.py src/filterbench/ringing.py src/filterbench/crossover.py src/filterbench/minphase.py src/filterbench/trace_math.py
   ```
   Must return **no matches**.
3. **Independent numerical oracles + tamper tests** for every formula (RBJ gain/Q, CMSIS sign round-trip, Auto-EQ failure honesty, STFT/CWT peak bin, vector 180° cancellation, real-cepstrum Butterworth `< 0.5°` excess + all-pass `phi_min ≈ 0°` + sign-flip tamper).
4. **Backward compatibility:** v0.1.4 `.fbench.json` (without `eq_chain`) loads and saves cleanly; `eq_chain` omitted when `None`.
5. **Dual-surface documentation & EN/RU sync (`AGENTS.md` §1.5 & §4.6):**
   - `docs/CLI_REFERENCE.md`, `docs/MATH_REFERENCE.md` (FB-02), `docs/MODULES_REFERENCE.md`, `docs/ARCHITECTURE.md`, `docs/FEATURE_TRACKING.md`, `AGENTS.md` §3, `README.md`
   - `ui/docs_dialog.py`, `ui/i18n.py` (`UI_RU`, `HELP`/`HELP_RU`, `HELP_TITLES_RU`, `CHART_DESC_RU`, `docs_*_ru`), `pdf_report.py:localize_log_text`
   - Update CLI subcommand count in docs + `tests/test_i18n.py:189` (`7 → 9` in FB-01, `9 → 11` in FB-02).
