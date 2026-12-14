# FilterLab

Open-source filter design, analysis & visualization — an alternative to
commercial filter-synthesis suites. Design active (op-amp), passive, and
digital filters; inspect pole/zero maps and Bode/group-delay responses; and
export component values.

> **Status:** the synthesis core is complete and heavily verified — all five
> approximations (Butterworth, Chebyshev I/II, elliptic, Bessel) × all four
> response types, active-stage synthesis (Sallen-Key, MFB, state-variable),
> passive Butterworth LC ladders, digital IIR (bilinear) and FIR
> (windowed-sinc), a PySide6 GUI with tabbed charts, and a CLI. 252 tests,
> every formula cross-checked against scipy or its defining properties.
> See [`docs/FEATURE_PLAN.md`](docs/FEATURE_PLAN.md) for the gap analysis vs
> commercial tools and the prioritized roadmap. Packaging (macOS/Windows) is
> next.

## Goals

- Full approximation set: Butterworth, Chebyshev I/II, elliptic, Bessel.
- All response types: lowpass, highpass, bandpass, bandstop.
- Topology synthesis: Sallen-Key, multiple-feedback, state-variable, LC ladders.
- Digital: IIR via bilinear transform (prewarped), FIR windowed-sinc.
- Interactive visualization: Bode, group delay, pole-zero (s- and z-plane).
- Native desktop apps for macOS and Windows (PyInstaller), built reproducibly with `uv`.

## Quick start

```bash
uv sync --group gui              # create env + install deps (GUI extra)
uv run filterlab design --approx elliptic --type lowpass --order 6 --cutoff 1000 --components
uv run filterlab design --approx butterworth --type lowpass --order 5 --cutoff 1e6 --lc --r0 50
uv run filterlab design --approx butterworth --type lowpass --order 3 --cutoff 1000 --lc --st load --r0 50
uv run filterlab design --approx butterworth --type bandpass --order 3 --cutoff 900 --cutoff2 1100 --lc --st load --r0 50
uv run filterlab iir --approx chebyshev2 --type bandstop --order 5 --cutoff 400 --cutoff2 2500 --fs 8000
uv run filterlab fir --taps 65 --cutoff 2000 --fs 48000 --window hamming
uv run filterlab gui             # desktop app
uv run pytest                    # 1557-test verification suite
```

Every design is *self-verifying*: LC ladders are re-analyzed through an ABCD
cascade and must match the defining Butterworth transducer gain to ~1e-13 dB;
digital designs are cross-checked against `scipy.signal` and against their
defining properties (prewarp exactness, linear phase, stability).

## Architecture

```
src/filterlab/
  core/          # pure numpy/scipy synthesis & analysis (no GUI deps)
    spec.py        # FilterSpec input model
    prototype.py   # analog prototypes (5 approximations) + frequency transforms
    response.py    # frequency-response evaluation
  topology.py    # active stages (Sallen-Key, MFB, state-variable) + synthesis
  lc.py          # passive Butterworth LC ladders + ABCD verification engine
  digital.py     # IIR (bilinear+prewarp) and FIR (windowed-sinc) design
  plotting.py    # matplotlib Bode/pole-zero/z-plane figures
  cli.py         # command-line front end (design / fir / iir / gui)
  ui/            # PySide6 GUI (tabbed charts, context help, 3 domains)
docs/
  FEATURE_PLAN.md  # vendor-manual gap analysis + prioritized roadmap
tests/           # verification suite (core, topology, lc, digital, gui)
```

The `core` package is deliberately free of UI dependencies so it can be tested,
scripted, and reused by both the CLI and the GUI.

## Conventions worth knowing

- **Band edges** (documented in `spec.describe()` and the GUI help):
  Butterworth/Bessel −3 dB; Chebyshev I end-of-ripple; Chebyshev II the
  frequency where |H| first reaches −Rs (scipy convention); elliptic the
  passband edge where |H| = −Rp.
- **G_T** for LC ladders is a power ratio → `10·log10`.
- **Digital cutoffs** are prewarped: the realized digital filter hits the
  requested frequency exactly.

## License

TBD (recommend MIT or Apache-2.0 — see README notes).