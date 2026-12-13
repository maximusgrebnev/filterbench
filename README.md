# FilterLab

Open-source filter design, analysis & visualization — an alternative to
commercial filter-synthesis suites. Design active (op-amp), passive, and
digital filters; inspect pole/zero maps and Bode/group-delay responses; and
export component values.

> **Status:** early development. The synthesis core (Butterworth, Chebyshev I,
> Bessel; lowpass/highpass) is implemented and unit-tested. Chebyshev II,
> elliptic, bandpass/bandstop refinement, passive-LC and digital filters, the
> Qt GUI, and macOS/Windows packaging are in progress.

## Goals

- Full approximation set: Butterworth, Chebyshev I/II, elliptic, Bessel.
- All response types: lowpass, highpass, bandpass, bandstop.
- Topology synthesis: Sallen-Key, multiple-feedback, state-variable, LC ladders.
- Interactive visualization: Bode, group delay, pole-zero, sensitivity, Monte-Carlo.
- Native desktop apps for macOS and Windows (PyInstaller), built reproducibly with `uv`.

## Quick start

```bash
uv sync                     # create env + install deps
uv run filterlab design --approx butterworth --type lowpass --order 5 --cutoff 1000
uv run pytest               # run the verification suite
```

## Architecture

```
src/filterlab/
  core/          # pure numpy/scipy synthesis & analysis (no GUI deps)
    spec.py        # FilterSpec input model
    prototype.py   # analog prototype synthesis + frequency transforms
    response.py    # frequency-response evaluation
  plotting.py    # matplotlib Bode/pole-zero figures
  cli.py         # command-line front end
  ui/            # PySide6 GUI (in progress)
```

The `core` package is deliberately free of UI dependencies so it can be tested,
scripted, and reused by both the CLI and the GUI.

## License

TBD (recommend MIT or Apache-2.0 — see README notes).