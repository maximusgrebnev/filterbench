# FB-02 — Vector Crossover Alignment, Minimum/Excess Phase & Trace Arithmetic (FilterBench)

**Source note:** `Add Vector Crossover Alignment T.md` (FilterBench).
**Depends on:** FB-01 (shared plot/legend infrastructure + SOS response).
**Effort:** 4–5 days. **Gate:** §7.

## 1. Goal

Phase-aware multi-branch analysis: align two branches (LP+HP crossover /
diplexer) by delay, phase, and polarity to kill cancellation dips; see
exactly how much of the phase is *forced* by the magnitude (minimum
phase) vs *excess* (delay / RHP zeros); compare traces arithmetically;
keep four instant config snapshots (1–4).

## 2. Verified anchors

- Response evaluation (**Audit Fix — Complex `H(f)`**):
  `core/response.py:FrequencyResponse` and `digital.py:DigitalFilter.response()`
  return only real `(w, f_hz, mag_db, phase_deg, group_delay)` with `-240 dB`
  clamping — **they do NOT store complex `H(f)`**. Add a shared headless
  helper `eval_complex_response(design, f_hz) -> np.ndarray` (evaluating exact
  complex `H(jω)` for `Prototype`/`LCLadder`/`ActiveCascade` or `H(e^{jω})`
  via `sosfreqz`/`freqz` for `DigitalFilter` without `-240 dB` clamping).
- All-pass delay equalizers already exist (`allpass.py`, CLI `allpass`,
  `τ(ω₀) = 4Q/ω₀` gate) — crossover alignment *suggests* an all-pass
  stage, it does not re-implement one.
- UI plot stack: `ui/plot_canvas.py` + `plotting.py` (Bode, P-Z, Smith…);
  top bar lives in `ui/main_window.py`; i18n via `ui/i18n.py:tr()`.
- **Module layout (Audit Fix):** place the three new headless modules flat
  under `src/filterbench/` (`crossover.py`, `minphase.py`, `trace_math.py`)
  to match `biquad.py`, `eq.py`, `ringing.py`, `allpass.py`, `matching.py`
  (FilterBench has no `analysis/` subpackage).

## 3. Core — `crossover.py`, `minphase.py`, `trace_math.py` (headless)

```python
# src/filterbench/crossover.py
@dataclass(frozen=True)
class BranchAlignment: delay_s: float = 0.0; phase_deg: float = 0.0; invert: bool = False
def vector_sum(h1, h2, f_hz, align: BranchAlignment) -> np.ndarray
#   H_sum(f) = H1(f) + H2(f) * exp(-j*(2π*f*delay_s + np.deg2rad(phase_deg))) * (-1 if invert else 1)
def vector_diff(h1, h2, f_hz, align) -> np.ndarray   # H1 − aligned H2
def cancellation_dip_db(h_sum) -> float               # min 20*log10(|H_sum|)

# src/filterbench/minphase.py
@dataclass
class PhaseDecomposition:
    f_hz: np.ndarray; phi_total_deg: np.ndarray; phi_min_deg: np.ndarray
    phi_excess_deg: np.ndarray; tau_excess_s: np.ndarray
    warnings: list[str]
def decompose_phase(f_hz, h_complex) -> PhaseDecomposition

# src/filterbench/trace_math.py
def trace_diff_db(a_db, b_db) -> np.ndarray                   # A − B (real dB)
def trace_sum_complex(a, b) -> np.ndarray                     # A + B (complex)
def trace_diff_complex(a, b) -> np.ndarray                    # A − B (complex)
def trace_diff_mag(a, b) -> np.ndarray                        # |A − B| (real magnitude)
def vector_sum_diff(a, b) -> tuple[np.ndarray, np.ndarray]    # (A + B, A − B)
```

**Frozen algorithms (Audit-Corrected):**
- `vector_sum`: `h1`, `h2` complex arrays on the **same** frequency grid
  (validate length + finiteness; no silent interpolation); convert `phase_deg`
  explicitly with `np.deg2rad(phase_deg)`. Polarity invert is exactly a 180°
  phase term (test `invert=True` ≡ `phase_deg=180` within `1e-12`).
- `decompose_phase` ⚠ **Audit Fix — Uniform Linear Grid Real-Cepstrum / Periodic
  Hilbert (NEVER run `scipy.signal.hilbert` on a log-spaced grid!):**
  - *Why:* `scipy.signal.hilbert` assumes a **uniform linear** grid; applying
    it to a log-spaced grid introduces ~2,800° of distortion!
  - **Frozen algorithm:**
    1. Validate `f_hz`: finite, strictly increasing, `f_hz[0] == 0.0` (DC
       anchor required — allow `f == 0`, refuse `f < 0` or missing DC!).
       Refuse `|H| == 0` at interior points (`0 < f < f_max`); if `|H(f_max)| == 0`
       (e.g. bilinear LP Butterworth at exact Nyquist `z = -1`), clamp/exclude
       only the exact Nyquist bin with a disclosed warning or refuse if
       interior zeros exist.
    2. Resample `ln|H(f)|` onto a **uniform linear** grid `[0, f_max]` of
       `M = max(2048, next_pow2(len(f_hz)))` bins, mirror symmetrically to
       length `2*(M - 1)` (`[ln|H[0]|, …, ln|H[M-1]|, ln|H[M-2]|, …, ln|H[1]|]`),
       compute the discrete real-cepstrum Hilbert transform (`c = irfft(ln_mag)`,
       causal window `w = [1, 2, …, 2, 1, 0, …, 0]`, `phi_min = imag(rfft(c * w))`),
       and interpolate `phi_min` back onto the caller's `f_hz`.
    3. Anchor `phi_min` and unwrapped `phi_total` at DC (`f = 0`), compute
       `phi_excess = phi_total − phi_min` (degrees) and
       `tau_excess = −(1 / 360) · d(phi_excess_deg)/df` via `np.gradient`.
    4. Emit warning when `len(f_hz) < 512` (coarse grid).
- `trace_math`: shape/finite validation everywhere; keep dB-domain diff,
  complex diff, and magnitude diff distinctly named.

## 4. GUI

- **Alignment drawer** (Tools / Bode options): pick Branch A and Branch B
  (two saved traces or two filter designs), sliders/steppers for
  `Δt` (µs/ms auto-scaled), `Δφ` (deg), **Polarity Invert Ø 180°**; live
  `H_sum` / `H_diff` plots + dip readout; **"Suggest All-Pass Delay
  Equalizer"** button that picks `ω0 = 2π·f_cross` (where `|H1| ≈ |H2|`),
  calls `allpass.py:allpass_2nd_for_delay(ω0, |delay|)` (applying the
  positive delay equalizer to the opposite branch when `delay < 0`, and
  refusing `delay == 0`), and offers to add it.
- **Phase view decomposition:** Phase tab gains a toggle
  `Total | Minimum | Excess` and an Excess Group Delay plot; highlights
  non-minimum-phase excess delay (all-pass equalizers, linear-phase FIR,
  and propagation delay). *(Audit fix: do NOT claim Elliptic/Cheb-II have
  RHP zeros — their stopband zeros lie on the `jω` axis / unit circle.)*
- **Trace arithmetic bar:** `A`, `B` pickers + `A − B` / `A + B` /
  `Vector Sum` / `Vector Diff` selector, result trace in a distinct
  colour; legend strip synced to the crosshair (FB-01 pattern).
- **Config slots 1–4:** top-bar buttons `1 | 2 | 3 | 4` snapshot the
  current design state (in-memory, FB-01 `eq_chain` + design params);
  clicking restores; `Copy Slot A → B` button. **Slots are not
  persisted** in `.fbench.json` in A2b (see roadmap §3) — state this in
  the UI tooltip/help.

## 5. CLI

```
filterbench align --a FILE.fbench.json --b FILE.fbench.json --delay-us 5 --phase-deg 90 [--invert] [--f-min HZ] [--f-max HZ] [--points 2048] [--json]
filterbench minphase --input FILE [--f-max HZ] [--points 2048] [--json]
```
`--input` is a `.fbench.json` (synthesized onto a uniform linear grid starting
at `f = 0` up to `--f-max`, defaulting to `fs/2` for digital or `10 * fc` for
analog, `--points` default `2048`) or a CSV of `f_hz, re, im`.
`align` evaluates both `.fbench.json` designs onto the shared frequency grid
(default union of `[0, max(f_max_a, f_max_b)]`, or explicit `--f-min/--f-max`).
Prints dip depth before/after alignment (align) and excess-phase RMS +
max `|tau_excess|` (minphase). Exit 2 on shape/DC/`|H|=0` refusals.

## 6. Tests

- `tests/test_crossover.py`: two identical branches, `delay=0, phase=180°`
  ⇒ `H_sum ≈ 0` (dip < −60 dB); `phase=0` ⇒ `|H_sum| = 2|H|`; invert ≡
  180° (1e-12); a known LP+HP pair at crossover ⇒ alignment reducing the
  dip by ≥ 10 dB when the fitted delay is applied (oracle: analytic
  Butterworth pair).
- `tests/test_minphase.py` (**Audit-Corrected Oracles**):
  - **Minimum-phase Butterworth LP** (uniform linear grid `[0, fs/2)` with
    ≥ 2048 pts, digital IIR or analog LP up to `10·fc`) ⇒
    `max|phi_excess| < 0.5°` across the passband/transition band!
  - **All-pass (`allpass.py`)** ⇒ `phi_min ≈ 0°` (`max < 0.5°`) and
    `phi_excess ≈ phi_total` (`< 0.5°`).
  - **Non-minimum-phase excess oracle (Audit Fix):** **Butterworth +
    `allpass_2nd`**, **linear-phase FIR (`design_fir`)**, or **Butterworth +
    pure delay `exp(-j 2π f τ)`** ⇒ recovers exact excess phase & group delay
    `tau_excess ≈ τ` (RMS excess phase > 5°; do NOT use Elliptic/Cheb-II,
    whose zeros lie on `jω`/unit circle and hit `|H| = 0`).
  - Tamper: flipping the sign of `ln|H|` fails the Butterworth oracle.
    Missing DC (`f[0] > 0`), negative `f`, and interior `|H| = 0` refuse.
- `tests/test_trace_math.py`: known arrays, dB vs complex distinction,
  shape mismatch refuses.
- GUI offscreen: alignment drawer opens, slot 1→2 round-trip restores the
  exact design parameters, phase toggle switches traces. `test_i18n.py`
  green.

## 7. Acceptance

- [ ] §6 green; min-phase tolerances are stated in the spec/tests, not
      "exact" anywhere in docs or help; `tests/test_i18n.py` green (update
      CLI count `"9" → "11"` in `ui/docs_dialog.py`, `ui/i18n.py`, and
      `tests/test_i18n.py:189`).
- [ ] Dual-surface docs sync (`AGENTS.md` §1.5 & §4.6): `docs/MATH_REFERENCE.md`
      (real-cepstrum Hilbert decomposition, vector-sum formula),
      `docs/CLI_REFERENCE.md`, `docs/MODULES_REFERENCE.md`,
      `docs/ARCHITECTURE.md`, `docs/FEATURE_TRACKING.md`, `AGENTS.md` §3,
      `ui/docs_dialog.py`, `ui/i18n.py` (`HELP`/`CHART_DESC` RU mirrors), and
      `pdf_report.py:localize_log_text`.
- [ ] No persistence change to `.fbench.json` (slots stay in-memory).

## 8. Non-goals

No multi-branch (N-way) summation in A2b (pairs only), no automatic
delay search (manual sliders + all-pass suggestion; auto-fit is a
v0.3.0 item), no acoustic measurement import.
