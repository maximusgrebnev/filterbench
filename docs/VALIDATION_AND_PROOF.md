# FilterBench — Methodology of Proof, Verification & Validation

This document specifies **how mathematical, physical, numerical, CLI, GUI, export, and localization correctness is proven** in FilterBench after every modification or release.

Whereas [AGENTS.md](../AGENTS.md) tells contributors *what rules to follow while editing*, this document defines *how to construct an ironclad proof that the result is correct*.

---

## 1. Core Proof Axioms

Every verification test or audit in FilterBench follows five axioms:

1. **Independent-Oracle Axiom:** Never verify an algorithm solely with its own helper equations. Cross-check against an independent formulation:
   - Passive LC ladders: ABCD cascade re-analysis **and** independent linear-AC MNA SPICE simulation (`spice_sim.py`).
   - Active cascades: Algebraic polynomial/root identity **and** independent disk-round-trip MNA SPICE simulation (`verify_active_spice`).
   - Analog & Digital filters: `scipy.signal` references where they exist, or defining mathematical identities (recurrences, Bond's anchors, Maclaurin expansions, ZOH/impulse sample equality) where SciPy has no equivalent.
2. **Physical-Law Axiom:** Every passive realization must obey physics across the full sweep:
   - **Passivity:** $|S_{11}(f)|^2 + |S_{21}(f)|^2 \le 1 + 10^{-9}$ (equality $= 1 \pm 10^{-9}$ when lossless).
   - **Reciprocity:** $S_{12}(f) = S_{21}(f)$.
   - **Causality / Stability:** All analog poles strictly in LHP ($\mathrm{Re}(p_k) < 0$); all digital IIR poles strictly inside the unit circle ($|p_k| < 1$).
   - **Limiting Continuity:** $Q \to \infty$, $\text{DCR/ESL} \to 0$, $\text{SRF} \to \infty$, and $\text{tol} \to 0\%$ must continuously recover the exact ideal baseline.
3. **Non-Decorative Gate Axiom (Tamper Testing):** A verification gate is only trusted once a companion *negative test* proves it catches real defects — e.g., perturbing one element by `+1%`, applying a resonance-preserving tamper (`L × 1.01, C ÷ 1.01`), forcing an invalid termination, or tampering an exported SPICE resistor MUST trigger a loud failure.
4. **Honest-Refusal Axiom:** Structural impossibilities (even-order doubly-terminated lossless Elliptic/Cheb-II LC ladders, even-order singly-terminated Chebyshev-I, Nyquist exceedance, repeated poles in sampled transforms) and measured float64 conditioning ceilings (`N > 33` ST Cheb-I, `N > 26` Bessel, `N > 21` ST Bessel, `N > 19` ST Gaussian, `N > 25` ST Legendre) MUST raise explicit exceptions citing the theorem or measured degradation curve — never silently clip or substitute another filter.
5. **Finite-Precision Hygiene Axiom:** Always assert `np.all(np.isfinite(...))` explicitly before numeric bounds (because `NaN > tol` evaluates to `False`), compute deep stopband checks in the log domain to avoid float64 overflow, and use `math.isclose(..., rel_tol=1e-9, abs_tol=0.0)` when checking round-tripped port impedances (`R_S` vs `R_L`).

---

## 2. The 6-Layer Validation Pyramid

To find both deep calculation errors and subtle CLI/GUI/localization regressions, FilterBench uses a **6-layer audit methodology**:

```
   ┌──────────────────────────────────────────────────────────┐
   │ Layer 6: Localization (EN/RU) & UI Visual Validation     │
   ├──────────────────────────────────────────────────────────┤
   │ Layer 5: CLI ↔ GUI Parity & Cross-Preset State Isolation │
   ├──────────────────────────────────────────────────────────┤
   │ Layer 4: Boundary, Extreme-Scale & Adversarial Fuzzing   │
   ├──────────────────────────────────────────────────────────┤
   │ Layer 3: Independent Mathematical & Physical Oracles     │
   ├──────────────────────────────────────────────────────────┤
   │ Layer 2: Combinatorial CLI & Parameter Matrix            │
   ├──────────────────────────────────────────────────────────┤
   │ Layer 1: Branch & Path Coverage Audit                    │
   └──────────────────────────────────────────────────────────┘
```

### Layer 1 — Branch & Path Coverage Audit

**Goal:** Expose dead branches, silent early-returns, and untested flag combinations before bugs hide in them.

**Method:** Use Python 3.12's built-in `sys.monitoring` (zero external dependencies) while executing pytest suites and CLI smoke runs to collect executed line sets across `cli.py` and modified engines. Inspect every uncovered branch:
- Is it an unreachable early-return that bypasses downstream transforms/exports?
- Is it an error/refusal path lacking a regression test?
- Is it a CLI subcommand (`fir`, `match`, `allpass`, `s2p`) or flag (`--lc-coupled`, `--lc-norton`, `--lc-mc`) with thin test coverage?

**Quick audit recipe (Python 3.12 stdlib `sys.monitoring`):**

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python - <<'PY'
import sys, pathlib, pytest

target = str(pathlib.Path("src/filterbench/cli.py").resolve())
executed = set()
tool_id = sys.monitoring.COVERAGE_ID
sys.monitoring.use_tool_id(tool_id, "cli_cov")
sys.monitoring.register_callback(
    tool_id, sys.monitoring.events.LINE,
    lambda code, line: executed.add(line) if code.co_filename == target else None,
)
sys.monitoring.set_events(tool_id, sys.monitoring.events.LINE)
rc = pytest.main(["tests/test_cli_audit.py", "tests/test_audit_regressions.py", "-q"])
sys.monitoring.set_events(tool_id, 0)
sys.monitoring.free_tool_id(tool_id)
print(f"pytest rc={rc}, cli.py executed lines={len(executed)}")
PY
```

---

### Layer 2 — Combinatorial CLI & Parameter Matrix

**Goal:** Catch interaction bugs where Feature A and Feature B each pass in isolation but break when combined (for example: `--lc-coupled equal-l` + `--lc-balanced` + `--lc-fit` + `--lc-s2p`).

**Method:** Run pairwise combinations across all 6 subcommands:

| Subcommand | Matrix Axes to Cross |
|---|---|
| `design` (LC) | `approx` (7 families) × `type` (LP/HP/BP/BS) × `{pi, t, --lc-coupled shunt-c/series-c/equal-l, --st load/source/current}` × `{equal R0, unequal --r-load}` × `{--lc-balanced}` × `{--lc-q/--lc-q-cap/--lc-q-const}` × `{--lc-dcr/--lc-srf/--lc-esl}` × `{--lc-eseries-l/c, --lc-fit}` × `{--lc-norton, --lc-pi-to-t, --lc-t-to-pi, --lc-split}` × `{--lc-s2p, --lc-spice, --csv, --lc-mc}` |
| `design` (Active) | `approx` (7 families) × `type` (LP/HP/BP/BS/asym-BP) × `--active-topo` (`auto`, `sallen_key`, `mfb`, `tow_thomas`, `akerberg_mossberg`, `state_variable`) × `--notch-hz` × `--active-eseries-r/c` × `--spice` |
| `iir` | `approx` (7 families) × `type` (LP/HP/BP/BS/asym-BP) × `--method` (`bilinear`, `impulse-invariant`, `step-invariant`, `matched-z`) × `--csv` |
| `fir` | `type` (LP/HP/BP/BS) × `--window` (`rect`, `hann`, `hamming`, `blackman`, `kaiser` + `--beta`) × odd/even taps × `--csv` |
| `match` | `{l, pi, t}` × `rs < rl` and `rs > rl` × `Q > Q_min` × `--smith` |
| `allpass` / `s2p` | 1st/2nd-order all-pass × delay equalizer; `.s2p` reader across `RI/MA/DB` × `HZ/KHZ/MHZ/GHZ` × `--at` |

**Assertions on every matrix cell:**
1. Valid cells exit `rc == 0`; structurally invalid cells exit `rc == 2` with a clear `error:` message (never an unhandled traceback).
2. Zero Python `RuntimeWarning`s (`warnings.simplefilter("error", RuntimeWarning)`).
3. Zero `nan` / `inf` tokens in stdout (`(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])`) or written CSV/Touchstone/SPICE files.
4. Output files (`.s2p`, `.cir`, `.csv`) exist, are non-empty, and re-parse cleanly.

---

### Layer 3 — Independent Mathematical & Physical Oracles

**Goal:** Prove every calculation matches independent physics, network theory, and reference libraries to strict numerical tolerances.

#### Quantitative Acceptance Table

| Domain / Verification Check | Independent Oracle | Required Tolerance | Reference Test Suite |
|---|---|---|---|
| **Analog Prototypes (BW, Cheb-I/II, Elliptic, Bessel)** | `scipy.signal` (`butter`, `cheby1`, `cheby2`, `ellip`, `bessel(norm='mag')`) | `< 1e-5 dB` (`< 1e-9 dB` LP/HP) | `test_core.py`, `test_asym_band.py` |
| **Legendre (Papoulis Class L)** | Bond's 17-digit $N=3$ anchor, $L_n(0)=0, L_n(1)=1$, $\|H\|^2 = 1/(1+L_n)$ | `< 1e-12` | `test_legendre_lp.py` |
| **Gaussian** | Maclaurin product identity $e^{-\omega^2} + O(\omega^{2n+2})$, HF asymptote $n!$, exact $-3.01\text{ dB}$ edge | `< 1e-8` | `test_gaussian_lp.py` |
| **Auto-Order Synthesis** | Direct dense-grid evaluation: `N` meets spec **and** `N - 1` fails | Exact integer `N` | `test_autoorder.py` |
| **Doubly-Terminated LC (BW, Cheb-I, Elliptic, Cheb-II, BP/BS, Unequal $R_S \neq R_L$)** | ABCD re-analysis vs defining $G_T(f)$ (log domain) | `< 1e-10 dB` (`≤ 1e-8 dB` high-order gate) | `test_lc*.py` |
| **Singly-Terminated LC (`load`, `source`, `current`)** | ABCD re-analysis + grid-free $H=1/P(s)$ + $J$-duality $Z_t = r_0 H$ | `< 1e-9 dB` (order-aware up to measured ceiling) | `test_singly_terminated.py` |
| **Passive LC ↔ SPICE MNA Cross-Check** | Export `.cir` (`sig=17`) → parse & solve via `spice_sim.py` MNA → compare $\|S_{21}\|$ vs `ladder_s_params` | `< 1e-9 dB` (`sig=17`); `< 1e-3 dB` (`sig=6`) | `test_spice_export.py`, `test_cli_audit.py` |
| **Passive Network Passivity & Unitarity** | $\max_f (\|S_{11}\|^2 + \|S_{21}\|^2)$ across full sweep | `≤ 1.0 + 1e-9` (lossless `= 1.0 ± 1e-9`) | `test_lc*.py`, `test_cli_audit.py` |
| **LC Transforms (Norton, π↔T, Split, Scaling, Balanced, Equal-L)** | Pre- vs post-transform $G_T(f)$ invariance + parasitic preservation/scaling | `< 1e-10 dB` (`< 1e-8 dB` equal-L) | `test_lc_transforms.py`, `test_lc_coupled.py` |
| **Finite-Q & Parasitics Limiting Laws** | $Q \to \infty$ recovers ideal; $\text{DCR/ESL} \to 0, \text{SRF} \to \infty$ recovers nominal; $Q\downarrow \implies \text{IL}\uparrow$ | `< 1e-6 dB` | `test_lc.py`, `test_lc_tuning.py` |
| **Discrete Fit & E-Series Snapping** | Independent recompute of snapped ladder + peak $\|S_{11}\|$ excess guard | Exact recompute match | `test_eseries.py`, `test_lc_tuning.py` |
| **Active Op-Amp Cascade (All 5 Topologies + Notches + Asym-BP)** | 3-leg verification (coeff identity, multiplicity-aware roots, 4,001-pt grid) | `≤ 1e-10` | `test_active_cascade.py`, `test_topology.py` |
| **Active SPICE Export** | Write `.cir` → **re-read from disk** → MNA solve (`spice_sim.py`) vs `cascade.transfer` (4,001 pts) | `≤ 1e-10` (hard refusal on failure) | `test_spice_export.py`, `test_cli_audit.py` |
| **Digital IIR (Bilinear)** | `scipy.signal` (`output='sos'`) + exact prewarped band edges + $\|p_k\| < 1$ | `< 1e-6 dB` | `test_digital.py` |
| **Digital IIR (`impulse-invariant` / `step-invariant`)** | Pointwise time-domain match: $h_d[n] = c \cdot h_a(nT)$ and $s_d[n] = s_a(nT)$ (`sosfilt`) | `< 1e-12` | `test_digital.py`, `test_cli_audit.py` |
| **Digital FIR (Windowed-Sinc)** | `scipy.signal.firwin` tap-by-tap comparison + symmetric linear phase | `< 1e-12` | `test_digital.py`, `test_cli_audit.py` |
| **Impedance Matching (L / Pi / T)** | Direct complex impedance evaluation $\|Z_{\text{in}}(f_0) - R_S\|$ | `< 1e-10 Ω` | `test_matching.py` |
| **All-Pass & Delay Equalizers** | Unit magnitude $\vert \vert H(j\omega)\vert - 1\vert$ + analytic $\tau(\omega_0) = 4Q/\omega_0$ | `< 1e-12` | `test_allpass.py`, `test_delayeq.py` |
| **Time Domain & Ringing Metrics** | Step final value = DC gain; `ringing_cycles == settle_duration / T_ring`; aperiodic 0% 1st lobe | `< 1e-4` (grid) / exact formula match | `test_readout.py`, `test_audit_regressions.py` |
| **Touchstone `.s2p` Export/Import** | Asymmetric even-$N$ ladder ($S_{11} \neq S_{22}$) write → read round-trip; column-major order | `< 1e-9` | `test_touchstone.py`, `test_exports.py` |

---

### Layer 4 — Boundary, Extreme-Scale & Adversarial Fuzzing

**Goal:** Guarantee graceful rejection (`rc = 2` or `ValueError`) and numerical resilience across pathological and extreme-scale inputs.

**Required fuzz dimensions:**
1. **Non-finite & invalid scalars:** `nan`, `inf`, `-inf`, `0`, `-1` on `--cutoff`, `--cutoff2`, `--r0`, `--r-load`, `--rp`, `--rs`, `--lc-q`, `--lc-q-cap`, `--lc-dcr`, `--lc-esl`, `--lc-srf`, `match` (`--rs`/`--rl`/`--f0`/`--q`), `allpass` (`--f0`/`--q`).
2. **Orphan flags:** Passing `--lc-*` without `--lc`, or `--active-*` without `--components`/`--spice`.
3. **Incompatible flag combinations:** `--st` combined with `--lc-coupled`, `--lc-balanced`, `--lc-dcr/srf/esl`, `--lc-fit`, `--lc-zero-order`, `--lc-split/norton/pi-to-t/t-to-pi`; `--beta` on non-Kaiser FIR windows; `--lc` on even-order Elliptic/Cheb-II or `--asym`.
4. **Extreme frequency & impedance scaling:** Audio (`10 Hz`, `600 Ω` / `10 kΩ`) through microwave (`10 GHz`, `50 Ω`), narrowband (`BW/f0 = 1%`) through wideband (`f2/f1 = 10`), unequal termination ratios (`R_L / R_S ∈ [0.1, 10]`).
5. **Float64 ULP boundary cases:** Round-trip Norton transforms returning `r_load = r_source + 1.4e-14` MUST succeed in Touchstone `.s2p` export and format cleanly as `R_S=R_L=50 Ω`.

All core cases are permanently pinned in `tests/test_cli_audit.py`.

---

### Layer 5 — CLI ↔ GUI Parity & Cross-Preset State Isolation

**Goal:** Prove that every design visible in the desktop workbench reproduces identically via the CLI command printed in the **Logs** tab, and switching between presets never leaks hidden widget states (e.g., `balanced`, `parasitics`, `coupled`, `singly-terminated`, `notches`, `unequal R_L`, `FIR taps`).

**Method (automated under `QT_QPA_PLATFORM=offscreen`):**
1. Instantiate `MainWindow`, iterate over **all built-in presets** (currently 34) in shuffled/reverse order to expose state leakage, plus custom multi-feature GUI configurations (balanced + parasitics + Discrete Fit + unequal `R_S ≠ R_L` + active notches + asym-BP + digital IIR/FIR).
2. Read the exact CLI command from `win.cli_cmd_edit.text()`.
3. Parse with `shlex.split` (stripping leading `filterbench`), append `--no-plot-file` on `design`, and invoke `filterbench.cli.main(argv)`.
4. Assert:
   - `rc == 0` for every preset and GUI state.
   - Zero `RuntimeWarning`s and zero `nan`/`inf` tokens in stdout/stderr.
   - Key synthesis outputs (realized order, element count, passband/cutoff metrics) match the GUI state.

Permanently enforced by `tests/test_cli_audit.py` and `tests/test_all_presets_workflow.py` (which also exercises Balanced + Parasitics + E-Series → Discrete Fit → LC Transform → Sequence Zeros across all 13 doubly-terminated LC presets and E-Series + SPICE MNA across all 7 active presets in RU mode).

---

### Layer 6 — Localization (EN/RU) & UI Visual Validation

**Goal:** Prevent English string leaks in Russian UI/logs/PDFs, Cyrillic leaks in English mode, and visual regressions (clipped axes, overlapping chart callouts, truncated widgets).

**Automated RU Leak Scan:**
1. Generate full GUI states and synthesis logs across all 34 built-in presets + all 5 active biquad topologies + complex states (coupled resonators, active E-series, auto-order bumps, Discrete Fit, unequal `R_S ≠ R_L`, singly-terminated, digital IIR/FIR).
2. Inspect every rendered Russian surface: schematic headers/subtitles/badges/op-amp stage boxes/empty messages, `to_svg(..., lang="ru")`, BOM table cells, verification/activity/summary banners, `H(s)/H(z)` view, Matplotlib charts, and logs passed through `localize_log_text(raw, "ru")` (`tests/test_all_presets_workflow.py`).
3. Scan for residual ASCII English prose words (excluding the explicit technical allowlist: SI units `Hz/kHz/MHz/GHz/dB/Ω/nH/µH/mH/pF/nF/µF/ns/µs/ms`, E-series `E6..E96`, RefDes, CLI flags, file extensions, and standard RF/EDA tokens like `SPICE`, `BOM`, `SRF`, `DCR`, `ESL`, `S21`, `S11`, `MFB`, `SVF`).
4. Verify both EN and RU PDF reports (`export_pdf_report(..., language="en" | "ru")`) render cleanly without overlapping text, English leaks in RU, Cyrillic leaks in EN, or missing glyphs.

**Quick RU leak-scan recipe:**

```bash
QT_QPA_PLATFORM=offscreen .venv/bin/python - <<'PY'
import re
from filterbench.pdf_report import localize_log_text

samples = [
    "Coupled Series-C: 3 identical coils L = 170.2 nH (natural L = 56.75 nH, realizable [57 nH .. 8.35 µH])",
    "Active E-series rounding (R=E24, C=E12):\n  max part deviation: 6.56 %",
    "Auto-order N=6 → N=7 (Odd N = 3..11 for passive LC (switch Topology to Active Op-Amp for even or higher N))",
]
ALLOW = {"Series", "C", "L", "nH", "µH", "R", "E24", "E12", "N", "LC", "Op", "Amp", "Optimum"}
for s in samples:
    ru = localize_log_text(s, "ru")
    leaks = [w for w in re.findall(r"[A-Za-z]{3,}", ru) if w not in ALLOW]
    print("LEAKS:", leaks, "|", ru.splitlines()[0])
    assert not leaks, f"Untranslated words: {leaks}"
print("RU leak check PASSED")
PY
```

---

## 3. Change-Type Verification Matrix

Use this table to determine the **minimum required proof layers** for any PR or update:

| Type of Change | Required Layers | Minimum Targeted Tests | Full Suite Required? |
|---|---|---|---|
| **Analog prototype / core math** | L1, L3 (SciPy + identities + tamper), L4 (bounds) | `test_core.py`, `test_autoorder.py`, `test_gaussian_lp.py`, `test_legendre_lp.py`, `test_readout.py` | Yes |
| **Passive LC synthesis / transforms / tuning** | L1, L2, L3 (ABCD + SPICE MNA + passivity + tamper), L4 (ULP + scale), L5 | `test_lc*.py`, `test_singly_terminated.py`, `test_spice_export.py`, `test_cli_audit.py` | Yes |
| **Active op-amp / topology** | L1, L3 (3-leg verify + SPICE MNA disk round-trip + tamper), L4, L5 | `test_active_cascade.py`, `test_topology.py`, `test_spice_export.py`, `test_cli_audit.py` | Yes |
| **Digital IIR / FIR** | L1, L2, L3 (SciPy + impulse/step exactness + `firwin`), L4 (Nyquist/beta), L5 | `test_digital.py`, `test_cli_audit.py` | Yes |
| **CLI flags / parser / error handling** | L1 (coverage), L2 (pairwise), L4 (fuzz + orphans), L5 (CLI↔GUI parity) | `test_cli_audit.py`, `test_audit_regressions.py` | Yes |
| **GUI widgets / presets / charts** | L5 (34-preset parity + state isolation), L6 (EN/RU leak + offscreen render) | `test_gui.py`, `test_presets.py`, `test_i18n.py`, `test_cli_audit.py`, `test_all_presets_workflow.py` | Yes |
| **Exports / Imports (`.s2p`, `.cir`, `.pdf`, `.ftr`, `.fbench.json`)** | L3 (round-trip + MNA + column-major), L4 (malformed inputs), L6 (PDF EN/RU) | `test_exports.py`, `test_touchstone.py`, `test_spice_export.py`, `test_pdf_report.py`, `test_ftr_import.py`, `test_project.py` | Yes |
| **Docs & examples (`README.md`, `docs/*.md`, `docs_dialog.py`)** | Execute **every** new/modified CLI & Python snippet + verify links | Run all doc snippets (`rc == 0`) + `test_gui.py` | Recommended |
| **Packaging / release version bump** | Version sync check (4 files) + portable runtime tests + smoke build | `test_runtime_portable.py` + `rg` version check across repo | Yes |

---

## 4. Standard Post-Change Proof Report Template

When finishing a non-trivial change, verify and report proof concisely using this structure:

```markdown
### Verification Proof
- **Scope:** <files/modules modified>
- **Mathematical / Physical Oracles:** <e.g., ABCD vs target ≤ X dB; SPICE MNA ≤ Y dB; passivity ≤ 1.0 + 1e-9; tamper test failed as expected>
- **CLI / Fuzz / Parity:** <e.g., 34/34 presets rc=0; orphan & NaN flags rc=2; 0 RuntimeWarnings>
- **Localization (EN / RU):** <e.g., 0 RU log leaks; EN/RU PDF verified>
- **Regression Suite:** `QT_QPA_PLATFORM=offscreen .venv/bin/pytest -q` → `<N> passed, 0 failed`
```
