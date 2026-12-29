# FB-01 — Biquad Slot Cards, Node Dragging, Auto-EQ & Ringing Views (FilterBench)

**Source note:** `Add REW_miniDSP Biquad Slot Ca.md` (FilterBench).
**Depends on:** nothing (uses `digital.py` SOS). **Unlocks:** FB-02
(shared plot/legend + persistence shape). **Effort:** 5–7 days. **Gate:** §9.

## 1. Goal

A miniDSP/REW-style digital-EQ workbench layer: horizontal biquad slot
cards with mini curves and steppers, draggable nodes on the main plot,
per-stage shaded fills, a target curve with bounded Auto-EQ, and
Waterfall + Morlet CWT ringing views. The verified synthesis core is
untouched — this is a **digital RBJ-cookbook layer over `DigitalFilter(sos)`**.

## 2. Verified anchors — do not conflate three "biquads"

| Name | Where | What it is |
|---|---|---|
| Analog biquads | `topology.py`, `active_cascade.py` | Op-amp circuits (SK, MFB, Tow-Thomas…) with R/C values + SPICE verification. |
| Digital SOS | `digital.py:DigitalFilter(sos=…)` | Second-order sections from analog prototypes (`design_iir`). `response()` evaluates mag/phase/GD. |
| **EQ biquads (new)** | `biquad.py` (this spec) | RBJ-cookbook digital EQ sections `(f0, gain, Q)` → `(b0,b1,b2,a1,a2)` at a given `fs`, cascaded as SOS. |

- UI: `ui/main_window.py` (huge — tabs `Bode, Smith, Polar, P-Z / Taps,
  Time && Ringing` at ~3410), `ui/plot_canvas.py:PlotCanvas`,
  `plotting.py` (`plot_bode`, `plot_digital`, …), `ui/i18n.py:tr()`
  (dict-based, `HELP`/`HELP_RU` parity test).
- `DigitalFilter.time_response()` already runs `sosfilt` — waterfall/CWT
  build on the impulse response from it.
- Project persistence: `project.py` `.fbench.json` — EQ state is an
  additive optional block (§4), never a schema break.

## 3. Core — `biquad.py` (headless, numpy/scipy only)

```python
@dataclass(frozen=True)
class EQStage:
    kind: str        # PK | LP | HP | Notch | Bandpass | LowShelf | HighShelf | AllPass
    f0_hz: float; gain_db: float = 0.0; q: float = 1.0
    bypass: bool = False

@dataclass(frozen=True)
class EQChain:
    fs: float
    stages: tuple[EQStage, ...]
    def to_digital_filter(self) -> DigitalFilter: ...

def stage_coeffs(stage: EQStage, fs: float) -> np.ndarray  # [b0,b1,b2,1,a1,a2], a0 normalized
def cascade_sos(stages: list[EQStage], fs: float) -> np.ndarray  # empty/all-bypassed -> [[1,0,0,1,0,0]]
def stage_response(stage, fs, f_hz) -> np.ndarray  # complex H(f) of one section
def total_response(stages, fs, f_hz) -> np.ndarray
def peak_gain_db(stages, fs) -> float
def headroom_db(stages, fs) -> float
def export_coeffs(stage, fs, fmt="plain") -> str  # plain | cmsis | arm
```

**Frozen definitions (Audit-Corrected):**
- **RBJ Audio EQ Cookbook formulas:**
  - **`A = 10 ** (gain_db / 40.0)`** (`sqrt(10^(gain_db/20))`) for `PK`,
    `LowShelf`, and `HighShelf` — because RBJ peak/shelf gain equals `A²`!
    *(Audit fix: `10^(gain/20)` would double the dB gain.)*
  - `w0 = 2π·f0/fs`, `α = sin(w0)/(2Q)`.
  - **`Bandpass` variant:** constant `0 dB` peak gain (`b0 = α, b1 = 0, b2 = −α`,
    normalized by `a0 = 1 + α`).
  - Shelves use `S = 1.0` slope (`α = sin(w0)/2 · sqrt((A + 1/A)(1/S − 1) + 2)`).
  - Require `0 < f0 < fs/2` strictly, `Q > 0`, finite gain — else `ValueError`.
    `AllPass` ignores `gain_db`.
- `headroom_db = −peak_gain_db` over a 4096-point log grid on
  `[max(10 Hz, fs/1000), fs/2]`; positive headroom means the cascade never
  exceeds 0 dBFS for a full-scale input.
- **`export_coeffs` sign convention (Audit Fix):**
  - `plain`: prints SciPy/FilterBench SOS convention `b0=… b1=… b2=… a1=… a2=…`
    (`sig=17` float64 round-trip precision) for `y[n] = b0 x[n] + … − a1 y[n−1] − a2 y[n−2]`.
  - `cmsis` / `arm`: prints standard ARM CMSIS-DSP `arm_biquad_cascade_df2T_f32`
    `float32_t` array **`{b0, b1, b2, -a1, -a2}`** (denominator signs negated
    per CMSIS convention, explicitly noted in the emitted comment header and
    round-trip verified).
- **Cascade ↔ `DigitalFilter` safety (Audit Fix):**
  - `cascade_sos([])` (or all stages bypassed) MUST return the unity
    pass-through SOS `np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])` so
    `DigitalFilter.response()` and `sosfilt()` never fail on an empty array.
  - `EQChain.to_digital_filter()` computes `zeros, poles, gain = scipy.signal.sos2zpk(sos)`
    and sets `info={"eq": ..., "cutoff_hz": active_f0_or_fs_quarter}` (and
    guards `DigitalFilter.describe()` for EQ cascades) so `DigitalFilter.metrics()`
    (`np.abs(self.poles) < 1.0`) and `describe()` never crash on `None`.

## 4. Persistence — additive `.fbench.json` block

```json
"eq_chain": {"fs": 48000, "stages": [{"kind": "PK", "f0_hz": 1000.0,
              "gain_db": -3.0, "q": 1.0, "bypass": false}]}
```
`project.py` (**Audit Fix — explicit allowlist**):
- Add optional `eq_chain: dict[str, Any] | None = None` to `FilterProject` and
  explicitly whitelist `"eq_chain"` inside `validate_project_dict` (otherwise
  its allowlist rebuild silently strips unknown keys!). Omit `"eq_chain"` on
  save when `None` for clean v0.1.4 compatibility; raise `ProjectFileError`
  on bad `kind`, `f0 <= 0`, `f0 >= fs/2`, `q <= 0`, or non-finite gain.
- Raise `ui_state.active_chart_tab` validation bound in `project.py:311` from
  `hi=4` to `hi=6` to cover the two new Waterfall/CWT tabs.

## 5. Auto-EQ — `eq.py` (headless)

```python
@dataclass
class TargetCurve:
    freqs_hz: np.ndarray
    gain_db: np.ndarray

@dataclass
class FitResult:
    ok: bool
    stages: list[EQStage]
    rms_err_db: float
    max_err_db: float
    cost: float
    n_evals: int
    clamps_hit: list[str]
    reason: str = ""

def fit_target(stages, target, fs, *, max_boost_db=6.0, flatness_db=0.5,
               f_min=None, f_max=None, max_iter=200) -> FitResult
```
Bounded `scipy.optimize.least_squares` over `(log f0, gain, log Q)` per
active stage, bounds from `max_boost_db` and `[f_min, f_max]` (default:
target range), residual = `total_response_dB − target` on the target grid
(log-spaced, ≤ 201 points). Bypassed stages are frozen.
- **Frozen acceptance criterion:** `ok = bool(res.success and stable and rms_err_db <= flatness_db)`.
  On `not ok`, return the **initial stages unmodified** with `reason` explaining
  why (never a partial/clamped "improvement"). Deterministic: fixed `x_scale`,
  no randomness.
- **Auto-EQ CSV target format:** 2-column comma-separated `f_hz,gain_db`
  (optional header row; comments `#` and blank lines ignored; strictly
  increasing positive finite `f_hz < fs/2`, finite `gain_db`; else `ValueError`).

## 6. Ringing — `ringing.py` (headless, numpy only)

```python
def waterfall(h, fs, *, window="hann", hop=128, nperseg=512) -> WaterfallData
#   STFT magnitude dB over time: (n_frames, n_bins), freqs_hz, times_s
def morlet_cwt(h, fs, *, scales=None, omega0=6.0) -> CWTData
#   Morlet ψ(t) = π^{-1/4} exp(iω0 t) exp(-t²/2); power |W|² (n_scales, n_t)
#   Frozen Torrence–Compo scale→freq relation:
#     fourier_factor = 4π / (ω0 + sqrt(2 + ω0²))
#     f_hz = fs / (scales * fourier_factor)
```
Inputs are impulse responses from `DigitalFilter.time_response("impulse")`
(note default impulse length is `n=1001`). Refuse empty/non-finite input or
`fs <= 0`; clamp `nperseg = min(nperseg, len(h))` (power-of-2 or exact length
when `len(h) < nperseg`, `hop = max(1, min(hop, nperseg // 2))`).

## 7. GUI

- **Slot strip** above the Bode tab (collapsible drawer active in **`iir`
  digital mode** — do NOT add a 4th domain to `project.py:VALID_DOMAINS`,
  keeping all 34 built-in presets and `FilterBenchWindow.build_cli_command()`
  intact): horizontal scroll of cards (colour-coded by kind, bypass toggle,
  kind selector, mini magnitude curve of the single stage, `+/−` steppers
  for `f0` (log steps ×1.1), gain (0.5 dB), Q (×1.25)). Header shows
  `Headroom: +X.X dB`. **Coefficient export** drawer: `export_coeffs`
  output (`plain` / `cmsis`) + Copy button.
- **Node dragging** on the main plot: coloured handles at each stage's
  `f0` peak (matplotlib artists with drag handlers in `plot_canvas.py`);
  drag X = `f0`, Y = gain; `Shift` = Q (vertical), `Ctrl` = fine (×0.1
  step). Recompute is headless (`total_response`) — no re-solve.
- **`Fill Each Filter`** toggle: translucent fill under each stage's
  individual curve; FilterBench-local bottom legend strip (`Measurement /
  Target / Predicted / Filters`) with per-trace visibility checkboxes and
  live crosshair-interpolated readout (`f_hz | Mag dB | Phase°`).
- **Auto-EQ:** target editor (load CSV / draw shelf points, `Match Range`
  bounds, `Max Boost`, `Flatness Target`) → run → show before/after
  residual; Apply writes the fitted stages through the normal edit path.
- **Waterfall / CWT tabs (Audit Fix — Tab Index Safety):** MUST be appended
  at **indices 5 and 6** (after `Time && Ringing` at index 4, which is pinned
  by `tests/test_i18n.py:95` and `tests/test_gui.py:1062`). Update
  `main_window.py:_on_tab_changed` `keys`, `CHART_DESC`/`CHART_DESC_RU`,
  and `project.py` `active_chart_tab` bound (`hi=6`).
- EN/RU via `ui/i18n.py` (`UI_RU`, `HELP`/`HELP_RU`, `HELP_TITLES_RU`,
  `CHART_DESC_RU`, `docs_*_ru`) + `pdf_report.py:localize_log_text`;
  4 shipped themes (`dark`, `dark_gray`, `light`, `light_gray`) only.

## 8. Tests

- `tests/test_biquad_cards.py`: RBJ oracle (with corrected `A = 10^(gain/40)`) —
  `PK` at `f0` gives exactly `gain_db` (`1e-10 dB`) and `0 dB` at DC/Nyquist;
  `LP`/`HP` at Butterworth `Q = 1/sqrt(2)` gives exact `-10·log10(2)` dB
  (`≈ -3.0103 dB`, within `1e-9`) and general `20·log10(Q)` dB at `f0`;
  `Notch` < −200 dB at `f0`; `AllPass` `|H| = 1` (`1e-12`) with non-zero phase;
  `plain` and `cmsis` (negated `-a1, -a2`) coeff exports round-trip to
  identical response; `EQChain.to_digital_filter()` passes `metrics()` and
  `describe()` (including empty/all-bypassed cascade).
  Headroom: single `+6 dB` PK ⇒ `headroom_db == -6.0 ± 0.01`.
  Tamper: `f0 >= fs/2`, `Q <= 0`, perturbed SOS sign fail loudly.
- `tests/test_autoeq.py`: synthetic target (one −4 dB PK notch at 1 kHz)
  fitted from a flat 1-stage start ⇒ residual RMS < 0.5 dB on the target
  grid; bounds respected (`max_boost_db` never exceeded); bypassed stage
  unchanged; impossible target (needs > max boost) ⇒ `ok=False`, input
  stages returned unchanged.
- `tests/test_ringing.py`: waterfall of a damped sinusoid peaks at the
  sinusoid bin; CWT ridge within one scale bin of the true frequency;
  empty input refuses. GUI offscreen: strip renders, drag moves `f0`,
  Auto-EQ dialog opens. `tests/test_i18n.py` green.

## 9. Acceptance

- [ ] §8 green; `.fbench.json` from v0.1.4 loads unchanged; `tests/test_i18n.py`
      and `tests/test_all_presets_workflow.py` green (update CLI count `"7" → "9"`
      in `ui/docs_dialog.py`, `ui/i18n.py`, and `tests/test_i18n.py:189`).
- [ ] Dual-surface docs sync (`AGENTS.md` §1.5 & §4.6): `docs/CLI_REFERENCE.md`,
      `docs/MODULES_REFERENCE.md`, `docs/ARCHITECTURE.md`,
      `docs/FEATURE_TRACKING.md`, `AGENTS.md` §3, `README.md`,
      `ui/docs_dialog.py`, `ui/i18n.py` (`HELP`/`CHART_DESC` RU mirrors),
      and `pdf_report.py:localize_log_text`.
- [ ] CLI added: `filterbench eq --fs 48000 --stage PK,1000,-3,1.0 …`
      (print coeffs + headroom), `filterbench autoeq --target FILE.csv
      --fs …` (print fitted stages + residual). No GUI-only numeric state.

## 10. Non-goals

No analog-LC EQ, no live microphone input, no FFT analyser (the
"Measurement" trace is an imported CSV target only in A2b).
