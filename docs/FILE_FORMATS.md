# FilterBench — File Formats & Interoperability Reference

Specification of every file format read or written by **FilterBench**
(`v0.1.4`), including strict validation rules and backward-compatibility
contracts.

---

## 1. Native Project File (`.fbench.json`)

Implemented in [src/filterbench/project.py](../src/filterbench/project.py)
(`SCHEMA_VERSION = 1`, `ProjectFileError(ValueError)`).

### Top-Level Structure

```json
{
  "schema_version": 1,
  "name": "7th-Order Elliptic RF Lowpass",
  "notes": "58 MHz harmonic LPF with finite Q",
  "params": {
    "domain": "analog",
    "approx": "elliptic",
    "ftype": "lowpass",
    "order": 7,
    "cutoff_hz": 58000000.0,
    "rp_db": 0.08,
    "rs_db": 50.0,
    "r0_ohm": 50.0,
    "rs_ohm": 50.0,
    "rl_ohm": 50.0
  },
  "ui_state": {
    "theme": "dark",
    "language": "en",
    "active_chart_tab": 0,
    "bode_view": "all"
  }
}
```

### Validation & Compatibility Rules
- **Strict domain validation:** `validate_project_dict()` enforces finite floats,
  integer bounds (`active_chart_tab` in `0..4`, expanding to `0..6` in Track
  A2b `FB-01`), and allowlisted enums (`VALID_DOMAINS = ("analog", "iir", "fir")`,
  `VALID_THEMES = ("dark", "dark_gray", "light", "light_gray")`,
  `VALID_BODE_VIEWS = ("all", "mag", "phase", "gd")`).
- **Allowlist rebuild:** `validate_project_dict()` rebuilds the dictionary from
  explicit allowlists — any new persisted block (such as Track A2b `FB-01`'s
  optional `eq_chain`) **must** be whitelisted in `project.py` and omitted on
  save when `None` so `v0.1.4` projects remain 100% forward/backward compatible.
- **Atomic writes:** Project saves and user settings (`settings.py`) write via
  temp file + `os.replace` so partial writes never corrupt user data.

---

## 2. Touchstone v1.0 (`.s1p` / `.s2p`)

Implemented in [src/filterbench/exports.py](../src/filterbench/exports.py) and
CLI `filterbench s2p`.

- **Writer:** Exports 2-port passive LC ladders in Touchstone v1.0 column-major
  order (`f  S11  S21  S12  S22`) with `# <HZ|KHZ|MHZ|GHZ> S <RI|MA|DB> R <R0>`
  header and metadata comments (`!`). Enforces equal port reference resistance
  ($R_S = R_L$); unequal terminations are honestly refused in Touchstone v1.0
  (Touchstone v2.0 `[Reference] R_S R_L` is planned for `v0.2.0` Track A1).
- **Reader:** Parses Touchstone v1.0 `.s1p` and `.s2p` (`RI`, `MA`, `DB` ×
  `HZ`, `KHZ`, `MHZ`, `GHZ`), verifying column-major 2-port ordering and
  honestly refusing Touchstone v2.0, `≥ 3`-port files, non-finite entries, or
  malformed records.

---

## 3. SPICE Netlists (`.cir` / `.net`)

Implemented in [src/filterbench/exports.py](../src/filterbench/exports.py) and
verified by [src/filterbench/spice_sim.py](../src/filterbench/spice_sim.py).

- **Passive LC ladders:** Exports standard SPICE `R`, `L`, `C`, `V` netlists
  (including finite-Q series resistance, coil DCR/SRF, capacitor ESL, and
  balanced differential rails), retro-verified through `spice_sim.py` linear-AC
  MNA to `≤ 1e-10` relative accuracy.
- **Active op-amp cascades:** Exports op-amp stage netlists (`R`, `C`, `L`,
  `V`, `I`, `E`, `G`) with explicit topology notes in header comments. Every
  emitted netlist is **re-parsed from disk and simulated across 4,001 points**
  by `spice_sim.py` (`|H_sim / H_ref − 1| ≤ 1e-10`) before being written.

---

## 4. Legacy FilterSolutions Import (`.ftr` / `.tfr`)

Implemented in [src/filterbench/ftr_import.py](../src/filterbench/ftr_import.py).

- Clean-room plain-text parser importing FilterSolutions `.ftr` / `.tfr`
  specification files into FilterBench's `FilterSpec` and project model.
- Reports unsupported or ignored fields explicitly rather than silently
  approximating them.

---

## 5. Tabular & Publication Exports (`.csv`, `.svg`, `.png`, `.pdf`)

- **Frequency-response CSV (`FrequencyResponse.to_csv`):** Columns
  `f_hz, mag_db, phase_deg, group_delay` with full float64 precision.
- **Vector Schematics (`.svg`, `.png`):** Generated from the UI-agnostic
  schematic IR (`schematic.py`) across passive LC (single-ended & balanced) and
  active op-amp cascades.
- **Bilingual Vector PDF Dossier (`.pdf`):** Multi-page engineering dossier
  (`pdf_report.py`) containing filter specifications, schematic, BOM table,
  Bode/Smith/Polar/P-Z/Time plots, and localized EN/RU verification logs.
