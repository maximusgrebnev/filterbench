"""Integrated multi-tab Documentation & Interactive Examples dialog for FilterBench."""
from __future__ import annotations

import html
from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..presets import (
    BUILTIN_PRESETS,
    grouped_presets,
    localize_preset,
    localize_preset_group,
)
from .controls import CleanComboBox, disable_wheel_scroll
from .i18n import (
    docs_architecture_ru,
    docs_batch_production_ru,
    docs_cli_exports_ru,
    docs_math_ru,
    docs_overview_ru,
    docs_realworld_ru,
    docs_tools_ru,
    get_language,
    normalize_language,
    tr,
    tr_fmt,
)
from .theme import DARK_PALETTE, build_qss

# Backwards-compatible aliases
WORKED_EXAMPLES: list[dict[str, Any]] = BUILTIN_PRESETS
EXAMPLES_BY_KEY: dict[str, dict[str, Any]] = {ex["key"]: ex for ex in BUILTIN_PRESETS}
DOCS_TAB_ORDER = ("overview", "math", "realworld", "tools", "examples", "cli_exports", "batch", "architecture")


def _html_shell(pal: dict[str, Any], body_html: str) -> str:
    """Wrap documentation HTML in a palette-aware stylesheet."""
    return f"""
    <html>
    <head>
    <style>
      body {{
        background-color: {pal['card_bg']};
        color: {pal['text']};
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, sans-serif;
        font-size: 13px;
        line-height: 1.55;
        margin: 12px 16px;
      }}
      h2 {{
        color: {pal['accent']};
        font-size: 16px;
        margin-top: 14px;
        margin-bottom: 6px;
        border-bottom: 1px solid {pal['border']};
        padding-bottom: 4px;
      }}
      h3 {{
        color: {pal['text']};
        font-size: 13.5px;
        margin-top: 12px;
        margin-bottom: 4px;
      }}
      p {{ margin: 6px 0 8px 0; }}
      ul {{ margin: 4px 0 10px 18px; padding: 0; }}
      li {{ margin-bottom: 4px; }}
      code {{
        background-color: {pal.get('pill_bg', pal['panel_bg'])};
        color: {pal['text']};
        border: 1px solid {pal.get('hairline', pal['border'])};
        font-family: "SF Mono", ui-monospace, Menlo, Consolas, monospace;
        font-size: 11.5px;
        padding: 1px 5px;
        border-radius: 4px;
      }}
      pre {{
        background-color: {pal['input_bg']};
        color: {pal['text']};
        border: 1px solid {pal['border']};
        border-radius: 6px;
        padding: 10px 12px;
        font-family: ui-monospace, Menlo, Consolas, monospace;
        font-size: 11.5px;
        white-space: pre-wrap;
      }}
      table {{
        border-collapse: collapse;
        width: 100%;
        margin: 8px 0 12px 0;
        font-size: 12px;
      }}
      th {{
        background-color: {pal['panel_bg']};
        color: {pal['accent']};
        text-align: left;
        padding: 6px 8px;
        border: 1px solid {pal['border']};
      }}
      td {{
        padding: 6px 8px;
        border: 1px solid {pal['border']};
        vertical-align: top;
      }}
      .callout {{
        background-color: {pal['panel_bg']};
        border-left: 3px solid {pal['accent']};
        padding: 8px 12px;
        margin: 10px 0;
        border-radius: 4px;
      }}
    </style>
    </head>
    <body>{body_html}</body>
    </html>
    """


def _overview_html() -> str:
    return """
    <h2>Welcome to FilterBench</h2>
    <p>
      <b>FilterBench</b> is a verification-first multi-domain filter design workbench covering
      <b>Passive LC ladders</b>, <b>Singly-Terminated LC networks</b>, <b>Active Op-Amp cascades</b>,
      and <b>Digital IIR / FIR</b> filters. Every synthesized circuit is independently verified
      via ABCD chain-matrix evaluation or linear-AC MNA SPICE simulation before export.
    </p>

    <h2>Modern IDE Layout &amp; Controls</h2>
    <ul>
      <li><b>IDE Left &amp; Right Sidebar Toggles</b>: Use the top-left <b>Left Sidebar</b>
          (<code>Ctrl/Cmd+B</code>) and top-right <b>Right Context Help</b> (<code>Shift+F1</code>)
          toolbar buttons to show or hide sidebars. All splitter dividers are freely draggable.</li>
      <li><b>Settings (<code>Ctrl/Cmd+,</code>)</b>: Open <b>Settings</b> from the top
          menu bar or toolbar gear icon to customize <b>Interface Language (EN / RU)</b>, color theme,
          default layout, reference impedance <code>R0</code>, component display precision (3/4/5 digits),
          ringing settling band (1% / 2% / 5%), auto-synthesize, auto-save, and filename timestamping.</li>
      <li><b>Live EN / RU Interface &amp; Help Localization</b>: Switch instantaneously between English
          and Russian via <b>Settings → Language</b> without restarting. Preset names, SI units,
          E-series (<code>E6</code>–<code>E96</code>), CLI commands, and export filenames remain in English.</li>
      <li><b>Themes, 8 Calibrated Color Schemes &amp; Custom Colors</b>: Switch anytime between
          <b>Dark</b>, <b>Dark Gray</b>, <b>Light</b>, and <b>Light Gray</b> base themes, choose
          among 8 calibrated Color Schemes (including muted Steel Blue, Soft Cobalt, and Graphite),
          or customize Accent, Primary Text, and Muted Text colors in <b>Settings → Appearance</b>.</li>
      <li><b>Sync, Validation &amp; One-Click Fixes</b>: The top status strip shows green when synced,
          amber when parameters have changed (press <code>▶</code> or <code>Ctrl/Cmd+Return</code>),
          and highlights invalid fields in red with a recommended value and one-click fix button.</li>
      <li><b>Undo / Revert, Auto-Save &amp; Custom Presets</b>: Step back/forward through parameter,
          preset, or manual part edits (<code>Ctrl/Cmd+Z</code> / <code>Shift+Z</code>). Enable
          <b>Auto-Save</b> in Settings to automatically update already-saved <code>.fbench.json</code>
          projects. Click <b>+</b> / <b>−</b> next to the preset selector to save or remove custom presets.</li>
      <li><b>Interactive Schematic, BOM &amp; Transfer Function (TF)</b>: Click any component on the
          <b>Schematic</b> — or double-click any row in <b>BOM</b> — to tune values or Q live. Switch to
          the <b>TF</b> tab for symbolic <code>H(s)</code> / <code>H(z)</code> polynomials and pole-zero tables.</li>
      <li><b>Interactive Charts, Zoom/Pan, Click-to-Pin, Export &amp; Detach</b>: Across all 5 chart tabs,
          scroll or use <code>−</code> / <code>+</code> / <code>Fit</code> to zoom (log-aware on Bode,
          isotropic on Smith/P-Z, radial on Polar), drag or press arrow keys to pan, double-click or press
          <code>R</code> to reset, <b>click any curve</b> to pin/unpin up to 6 measurement callouts
          (<code>Clear Pins</code> / right-click / <code>Esc</code>), use the contextual <b>Export ▾</b> menu
          (HiDPI PNG, vector SVG, Copy to Clipboard, active-tab CSV, and Pinned Points CSV), or click
          <b>Detach</b> to pop Charts out to a second monitor. On <b>Bode</b>, click <code>All</code>,
          <code>Mag</code>, <code>Phase</code>, or <code>Delay</code> — and on <b>Time &amp; Ringing</b>,
          click <code>All</code>, <code>Step</code>, or <code>Impulse</code> — to expand any curve to 100% height.</li>
      <li><b>Printable PDF Reports &amp; Batch CLI</b>: Press <code>Ctrl/Cmd+P</code> to export
          a complete multi-page vector PDF dossier strictly in the active interface language
          (English or Russian, keeping SI units, E-series, RefDes, and CLI commands standard), or
          see the <b>Batch &amp; Production</b> tab for automated multi-core production synthesis.</li>
      <li><b>Legacy Filter Import (<code>.ftr</code> / <code>.tfr</code>)</b>: Use
          <b>File → Import Filter File (.ftr / .tfr)…</b> (<code>Ctrl/Cmd+Shift+I</code>) or pick a
          <code>.ftr</code> / <code>.tfr</code> file directly in <b>Open Project…</b> to import
          approximation, frequencies, ripple, stopband attenuation, R0, Q_L/Q_C, and topology.</li>
      <li><b>AI Copilot &amp; MCP Server</b>: Switch the right sidebar to <b>AI Copilot</b>
          (<code>Ctrl/Cmd+Shift+A</code>) for interactive filter synthesis, Discrete Fit, Monte Carlo,
          and impedance matching powered by your own OpenAI-compatible endpoint (with thinking effort
          control, scoped permissions, and automatic context compaction), or install
          <code>filterbench mcp</code> into external AI harnesses in one click from <b>Settings</b>.</li>
    </ul>

    <h2>Keyboard Shortcuts</h2>
    <table>
      <tr><th>Shortcut</th><th>Action</th></tr>
      <tr><td><code>Ctrl / Cmd + ,</code></td><td>Open FilterBench Settings</td></tr>
      <tr><td><code>Ctrl / Cmd + Shift + A</code></td><td>Toggle AI Copilot sidebar</td></tr>
      <tr><td><code>Ctrl / Cmd + Z / Shift + Z</code></td><td>Undo / Revert and Redo design changes</td></tr>
      <tr><td><code>Ctrl / Cmd + Return</code></td><td>Synthesize &amp; Analyze current parameters</td></tr>
      <tr><td><code>Ctrl / Cmd + B</code></td><td>Toggle Left Inspector sidebar</td></tr>
      <tr><td><code>Shift + F1</code></td><td>Toggle Right Context Help sidebar</td></tr>
      <tr><td><code>F1</code></td><td>Open integrated Documentation</td></tr>
      <tr><td><code>Ctrl / Cmd + P</code></td><td>Export printable multi-page PDF engineering report</td></tr>
      <tr><td><code>Ctrl / Cmd + Shift + I</code></td><td>Import legacy filter file (<code>.ftr</code> / <code>.tfr</code>)</td></tr>
      <tr><td><code>Ctrl / Cmd + N / O / S</code></td><td>New / Open / Save <code>.fbench.json</code> workspace</td></tr>
      <tr><td><code>Ctrl / Cmd + Shift + S</code></td><td>Save project workspace as…</td></tr>
    </table>
    """


def _math_html() -> str:
    return """
    <h2>Analog Approximation Families</h2>
    <table>
      <tr><th>Family</th><th>Passband</th><th>Stopband</th><th>Best Used For</th></tr>
      <tr><td><b>Butterworth</b></td><td>Maximally flat (−3.01 dB at f_c)</td><td>Monotonic 20N dB/dec</td><td>General-purpose flat magnitude</td></tr>
      <tr><td><b>Chebyshev I</b></td><td>Equiripple (Rp dB)</td><td>Monotonic, steeper than Butterworth</td><td>Tighter skirt without finite zeros</td></tr>
      <tr><td><b>Chebyshev II</b></td><td>Maximally flat</td><td>Equiripple (Rs dB), finite zeros</td><td>Flat passband + deep stopband notches</td></tr>
      <tr><td><b>Elliptic (Cauer)</b></td><td>Equiripple (Rp dB)</td><td>Equiripple (Rs dB), finite zeros</td><td>Sharpest possible transition for order N</td></tr>
      <tr><td><b>Bessel</b></td><td>Maximally flat group delay</td><td>Gentle monotonic roll-off</td><td>Pulse &amp; waveform fidelity (minimal overshoot)</td></tr>
      <tr><td><b>Gaussian</b></td><td>Monotonic Gaussian shape</td><td>Gentle monotonic roll-off</td><td>Minimal step ringing &amp; time-domain overshoot</td></tr>
      <tr><td><b>Legendre (Optimum-L)</b></td><td>Monotonic</td><td>Steepest all-pole monotonic roll-off</td><td>No ripple allowed, sharper than Butterworth</td></tr>
    </table>

    <h2>Passive LC Ladder Topologies</h2>
    <ul>
      <li><b>Classical Doubly-Terminated LC (All Orders)</b>: Minimum-Inductor (π) and Minimum-Capacitor (T)
          topologies for Low-Pass, High-Pass, Band-Pass, and Band-Stop. Even-order Chebyshev I obeys the
          exact DC mismatch theorem (<code>R_L ≠ R_S</code>).</li>
      <li><b>Coupled-Resonator Band-Pass (Shunt-C / Series-C / Equal Inductors)</b>: Exact
          all-identical-inductor RF bandpass synthesis using Orchard–Temes / Capacitive T-Norton
          synthesis (accurate across both narrowband and wideband fractional bandwidths). Enable
          <b>End Coupled (C)</b> to insert input/output capacitive inverters and pick any custom
          standard inductor value <code>Coil L</code> (or check <b>Swap End LC</b> to swap end shunt/series roles).</li>
      <li><b>Elliptic &amp; Chebyshev II (Odd Orders N = 3..11)</b>: Exact algebraic Darlington/Fujisawa
          zero-shifting extraction producing classic series parallel-LC tank (Min-Inductor π) or
          shunt series-LC trap (Min-Capacitor T) ladders with exact finite transmission-zero
          resonance annotations. Use <b>Sequence Zeros…</b> to optimize tank ordering.</li>
      <li><b>Balanced (Differential Z/2) LC Mode</b>: Symmetrically splits every series arm
          (<code>L/2</code>, <code>2·C</code>, <code>R_S/2</code>) across the <b>+</b> and <b>−</b>
          differential rails while shunt arms and <code>R_L</code> bridge across the rails, keeping
          <code>S_dd21</code> / <code>S_dd11</code> identical and exporting a differential SPICE netlist.</li>
      <li><b>Singly-Terminated LC (Load / Source / Current)</b>: Cauer-I continued-fraction extraction
          supporting Butterworth, odd-order Chebyshev I, Bessel, Gaussian, and Legendre networks.</li>
    </ul>

    <h2>Active Op-Amp Cascades, Biquads &amp; Asymmetrical Band-Pass</h2>
    <ul>
      <li><b>Five Verified Biquad Architectures</b>: Choose <b>Sallen-Key / Auto</b>, <b>MFB (Inverting)</b>,
          <b>Tow-Thomas (3 OA)</b>, <b>Akerberg-Mossberg (3 OA)</b>, or <b>State-Variable SVF (3 OA)</b>
          for 2nd-order stages, with independent <b>Res E-Ser</b> and <b>Cap E-Ser</b> snapping.</li>
      <li><b>User Transmission Zeros (Tx Zeros)</b>: Enter comma-separated notch frequencies
          (e.g., <code>60 Hz, 180 Hz</code>) and <b>Notch Q</b> to cascade extra biquad notch sections
          onto any active filter.</li>
      <li><b>Asymmetrical Band-Pass</b>: Independent LP (order <code>N</code>) · HP (order <code>N_hi</code>)
          cascade for unequal lower and upper stopband skirt steepness.</li>
    </ul>

    <h2>Digital IIR &amp; FIR Filters</h2>
    <ul>
      <li><b>Digital IIR</b>: Maps any analog prototype to the z-plane via <b>bilinear</b> (frequency-prewarped),
          <b>impulse-invariant</b> (<code>T·h_a(nT)</code>), <b>step-invariant</b> (ZOH), or <b>matched-z</b>.</li>
      <li><b>Digital FIR</b>: Exact linear-phase windowed-sinc filters with Rectangular, Hann, Hamming,
          Blackman, or Kaiser (tunable <code>β</code>) windows. High-Pass and Band-Stop FIR require an odd tap count.</li>
    </ul>

    <h2>Core Mathematical Formulas &amp; Realizability Theorems</h2>
    <ul>
      <li><b>Frequency Transformations</b>: <code>ω_0 = √(ω_1·ω_2)</code>, bandwidth <code>B = ω_2 − ω_1</code>;
          BP maps <code>s_n = (s² + ω_0²)/(B·s)</code>, BS maps <code>s_n = B·s/(s² + ω_0²)</code>.</li>
      <li><b>ABCD Cascade &amp; Passivity</b>: <code>G_T = |S21|² = 4·(R_S/R_L)·|H|²</code>; every passive
          network enforces <code>|S11|² + |S21|² ≤ 1 + 1e-9</code> and reciprocity <code>S12 = S21</code>.</li>
      <li><b>Unequal Ports &amp; Parity Theorems</b>: Even-order Chebyshev I requires
          <code>R_L/R_S = (√(1+ε²) + ε)²</code>; Darlington synthesis solves arbitrary <code>R_S ≠ R_L</code> via
          <code>|S11|² = 1 − η|H|²</code>, <code>η = 4 R_S R_L / (R_S + R_L)²</code>. Even-order doubly-terminated
          lossless Elliptic and Chebyshev II LC chains are structurally impossible
          (<code>S21(0) / S21(∞) ∉ {0, 1}</code>) — honestly refused with active/digital guidance.</li>
      <li><b>Singly-Terminated Ceilings (Cauer-I)</b>: <code>current</code> mode is the exact J-dual of
          <code>load</code> (<code>Z_t = R_0·H</code>). Verified conditioning caps: Chebyshev I odd
          <code>N ≤ 33</code>, Bessel <code>N ≤ 21</code> (core <code>≤ 26</code>), Gaussian <code>N ≤ 19</code>,
          Legendre <code>N ≤ 25</code>.</li>
      <li><b>Active Cascade Practicality</b>: Stages are ordered by ascending pole <code>Q</code> to preserve
          op-amp dynamic headroom; attenuation dividers auto-scale <code>Rg2</code> to keep <code>Rg ≤ 100 kΩ</code>
          where practical (warning above <code>200 kΩ</code>).</li>
      <li><b>Digital Prewarping &amp; FIR Rules</b>: Bilinear prewarps edges by
          <code>Ω = 2·f_s·tan(π·f/f_s)</code>; impulse- and step-invariant transforms require all critical
          frequencies strictly inside <code>(0, f_s/2)</code> and use FilterBench's degree-safe SOS sectionizer.</li>
    </ul>
    <p>Full mathematical derivations and theorems: <code>docs/MATH_REFERENCE.md</code>.</p>
    """


def _realworld_html() -> str:
    return """
    <h2>Real-World Component Q &amp; Parasitics (SRF / DCR / ESL)</h2>
    <ul>
      <li><b>Independent Source R_S &amp; Load R_L Terminations</b>: By default, the <b>= R_S</b> toggle
        keeps <code>R_L = R_S</code> automatically. Toggle it OFF (or pass <code>--r-load</code> in the CLI)
        to synthesize exact unequal-termination (<code>R_S ≠ R_L</code>) passive LC ladders across all-pole
        Darlington families (Butterworth, Chebyshev I, Bessel, Gaussian, Legendre), odd-order Elliptic &amp;
        Chebyshev-II zero-shifting chains, and zero-mismatch-loss Coupled-Resonator Shunt-C / Series-C Bandpass
        topologies.</li>
      <li><b>Constant-Q RF Model (checked, recommended for RF/VHF)</b>:
        <code>R_L(ω) = ω·L / Q_L</code> and <code>G_C(ω) = ω·C / Q_C</code>.
        Maintains constant Q across the frequency sweep.</li>
      <li><b>Fixed-f0 Linear ESR Model (unchecked, SPICE-exact)</b>:
        Evaluates constant parasitic resistors <code>R_s = ω_0·L / Q_L</code> and
        <code>R_p = Q_C / (ω_0·C)</code> at <code>f_0</code>, matching linear AC SPICE directly.</li>
      <li><b>Parasitics (SRF / DCR / ESL)</b>: Toggle <b>Parasitics</b> to model inductor winding DC
        resistance (<b>Coil DCR</b>), inductor self-resonant frequency (<b>Coil SRF</b>, modeled as
        parallel winding capacitance <code>C_par = 1/((2π·SRF)²·L)</code>), and capacitor lead
        inductance (<b>Cap ESL</b>, capturing realistic UHF stopband flyback).</li>
      <li><b>Independent L / C E-Series Snapping</b>: Snap inductors (<b>Inds E-Ser</b>) and capacitors
        (<b>Caps E-Ser</b>) independently to IEC 60063 series (<code>E6</code>, <code>E12</code>,
        <code>E24</code>, <code>E48</code>, <code>E96</code>) or leave either component kind
        <b>Exact (Ideal)</b>.</li>
    </ul>

    <h2>Per-Component Editing &amp; Persistent BOM / Schematic Variants</h2>
    <p>
      Click any component directly on the <b>Schematic</b> (or double-click its row in <b>BOM</b>) to
      tune its exact SI value, snap it to <code>E12</code>/<code>E24</code>/<code>E96</code>, adjust
      individual or global <code>Q_L</code>/<code>Q_C</code>, or sync <code>RS</code>/<code>RL</code>.
    </p>
    <ul>
      <li><b>Variant Switcher Bar</b> (visible on Schematic &amp; BOM): Switch instantaneously between
          <b>ABCD Verified</b> (synthesized baseline), <b>Discrete Fit</b> (optimized E-series BOM), and
          <b>LC Transformed</b> (Norton / π↔T / Split / Scale result). Variants persist when you tweak Q
          or parasitics and press Synthesize — click <b>Reset BOM</b> (with confirmation) to clear them.</li>
      <li><b>BOM Table &amp; CSV Copy</b>: Displays <code>RefDes</code>, <code>Element</code>,
          <code>Value</code>, <code>Q / Loss</code>, <code>Resonance</code>, <code>Qty</code>,
          <code>Ideal</code>, and <code>Δ / Status</code> (showing exact % delta from ideal). Click
          <b>Copy CSV</b> to paste straight into spreadsheets.</li>
    </ul>

    <h2>Filter Ringing (Impulse Response)</h2>
    <p>
      <b>Filter ringing</b> is the filter's oscillatory response <code>h(t)</code> to an impulse
      signal. Steep frequency-domain transitions store reactive energy near cutoff, causing damped
      oscillations after the main peak (and symmetric <b>pre-ringing</b> before the peak in
      linear-phase FIR filters due to the Gibbs phenomenon):
    </p>
    <ul>
      <li><b>Gaussian / 1st-Order RC</b>: <code>0%</code> ringing (aperiodic, monotonic decay).</li>
      <li><b>Bessel</b>: minimal ringing (<code>&lt; 3%</code> first lobe) with maximally flat group delay.</li>
      <li><b>Butterworth</b>: moderate ringing (<code>~15–20%</code> first lobe), balanced time/frequency tradeoff.</li>
      <li><b>Chebyshev I / Elliptic</b>: pronounced ringing (<code>25–50%+</code> first lobe, multi-cycle decay) traded for brick-wall selectivity.</li>
      <li><b>Windowed-Sinc FIR</b>: symmetric pre-ringing and post-ringing; wider windows (Kaiser/Blackman) suppress ringing lobes compared to Rectangular.</li>
    </ul>
    <p>
      Inspect the <b>Time &amp; Ringing</b> tab for the shaded ±1%/±2%/±5% settling band, 1st ringing lobe
      percentage, pre-ringing marker, ringing frequency <code>f_ring</code>, and settling time.
    </p>

    <h2>Chart Controls, Custom Span, Compare &amp; Touchstone Overlay</h2>
    <ul>
      <li><b>Derived Special Points &amp; On-Chart Tracking</b>: Toggle <b>Points</b> to show or hide
          <code>fc</code>, notches (<code>fz1..fz3</code>), deepest <code>S11</code> match, Smith
          <code>Best Match (VSWR)</code>, dominant pole <code>Q_max</code>, peak group delay, and
          step overshoot / 10–90% rise time. Hover inside any chart for snapped on-chart cursor readouts.</li>
      <li><b>Custom Sweep Span &amp; Linear Axis</b>: Uncheck <b>Auto Span</b> to enter custom
          <b>Min</b> / <b>Max</b> sweep limits with inline SI units, or check <b>Lin Freq</b> for a linear frequency axis.</li>
      <li><b>Pin Compare (Filter-vs-Filter)</b>: Click <b>Pin Compare</b> (or <b>Tools → Pin Current Design</b>)
          to freeze the current traces as a dashed cyan reference across Bode, Smith, Polar, and Time charts
          while exploring alternative orders, families, or Q values.</li>
      <li><b>Measured Touchstone Overlay (<code>.s2p</code> / <code>.s1p</code>)</b>: Use
          <b>File / Tools → Import / Overlay Touchstone</b> to plot VNA measurements directly on Bode and
          Smith charts with automatic passivity (<code>σ_max(S)</code>) and reciprocity checks.</li>
    </ul>
    """


def _tools_html() -> str:
    return """
    <h2>Interactive RF &amp; Analog Engineering Tools</h2>
    <p>
      Access FilterBench's verified optimization, transformation, and tolerance-analysis engines from
      the <b>Tools</b> menu or the Left Inspector action buttons.
    </p>

    <h3>1. Discrete Fit Optimizer (Lock Coils, Re-Tune Capacitors)</h3>
    <p>
      Naive E-series rounding of inductors and capacitors often degrades passband return loss and shifts
      elliptic stopband notches. <b>Discrete Fit Optimizer</b> locks every inductor to a standard
      IEC 60063 series (<code>E6</code>–<code>E96</code>) and optimizes capacitor values (continuous
      or discrete <code>E6</code>–<code>E96</code>) to recover passband flatness (<code>|ΔS21|</code>),
      worst-case passband <code>|S11|</code>, and notch frequencies. Click <b>Apply Fitted Parts to
      Workbench</b> to store the result as the <b>Discrete Fit</b> Schematic &amp; BOM variant.
    </p>

    <h3>2. LC Circuit Transforms (Norton / π↔T / Split / Scale)</h3>
    <p>
      Apply exact, S-parameter-preserving circuit transformations to any doubly-terminated LC ladder
      with live ABCD identity verification (<code>max |ΔS21| &lt; 1e-12 dB</code>) and step-by-step Undo/Reset:
    </p>
    <ul>
      <li><b>Norton Transform</b>: Inserts an equivalent ideal transformer (turns ratio <code>n</code>,
          Load or Source side) absorbed into an adjacent series/shunt same-family L or C pair to scale
          internal impedance or match <code>R_S ≠ R_L</code>.</li>
      <li><b>Star-Delta (<code>π → T</code> and <code>T → π</code>)</b>: Converts 3-element same-family
          L or C subnetworks to eliminate impractical extreme component values.</li>
      <li><b>Split Element</b>: Splits any pure series or shunt inductor or capacitor into <code>2..8</code>
          equal series/parallel parts (e.g., realizing a non-standard value from two standard parts).</li>
      <li><b>Scale Impedance / Scale Frequency</b>: Scales all elements by factor <code>k</code>
          (<code>R, L × k; C / k</code> or shifting cutoff &amp; resonances by <code>k</code>).</li>
    </ul>
    <p>
      Click <b>Apply to Workbench</b> to store the transformed network as the <b>LC Transformed</b>
      Schematic &amp; BOM variant.
    </p>

    <h3>3. Sequence Zeros Optimizer (Elliptic / Chebyshev II)</h3>
    <p>
      For odd-order (<code>N = 3, 5, 7, 9, 11</code>) finite-zero LC ladders, evaluates all realizable
      <code>k!</code> extraction orderings of the stopband notch tanks and ranks them by:
      <b>Combined L×C Spread</b>, <b>Min Inductor Spread</b>, <b>Min Capacitor Spread</b>, or
      <b>Min Passband Edge Loss (Q)</b>. Apply the best ordering directly to the workbench.
    </p>

    <h3>4. Monte Carlo Yield &amp; Element Sensitivity</h3>
    <p>
      Runs randomized component-tolerance trials (<b>Uniform ±tol</b> or <b>Gaussian 3σ=tol</b>) for
      both <b>Passive LC ladders</b> (Min–Max &amp; p05–p95 magnitude envelopes plus probe table) and
      <b>Active Op-Amp stages</b> (yield histogram of stage <code>f_0</code> / <code>Q</code>). The
      <b>Element Sensitivity</b> tab ranks which parts have the highest <code>dB / +1%</code> or
      normalized Bode sensitivity <code>∂(ln y)/∂(ln x)</code> so you know where tight-tolerance parts matter most.
    </p>

    <h3>5. Impedance Matching (L / Pi / T Networks)</h3>
    <p>
      Synthesizes Low-Pass and High-Pass <b>L-Match</b>, <b>Pi-Match</b>, and <b>T-Match</b> networks
      between arbitrary <code>R_S</code> and <code>R_L</code> at frequency <code>f_0</code>, enforcing
      <code>Q &gt; Q_min</code> for Pi/T networks, plotting the live Smith Chart impedance trajectory
      and return loss, and verifying <code>Z_in(f_0) = R_S</code>.
    </p>

    <h3>6. Delay Equalizer (All-Pass Group-Delay Flattening)</h3>
    <p>
      Designs a cascaded 1–8 section 2nd-order <b>All-Pass</b> equalizer over a user-defined passband
      <code>[f1, f2]</code> to flatten group delay within a target <b>Max RMS %</b> flatness,
      plotting before/after group delay and listing each section's <code>f_0</code>, pole <code>Q</code>,
      and delay share.
    </p>
    """


def _cli_exports_html() -> str:
    return """
    <h2>All 7 CLI Subcommands &amp; Exit Codes</h2>
    <table>
      <tr><th>Subcommand</th><th>Scope</th><th>Key Flags</th></tr>
      <tr><td><code>filterbench design</code></td><td>Analog prototypes, Passive LC, ST, Coupled BP, Active Op-Amp</td><td><code>--lc</code>, <code>--r0</code>, <code>--r-load</code>, <code>--st</code>, <code>--lc-coupled</code>, <code>--lc-balanced</code>, <code>--lc-q</code>, <code>--lc-dcr/srf/esl</code>, <code>--lc-fit</code>, <code>--lc-norton/split/pi-to-t</code>, <code>--lc-mc</code>, <code>--components</code>, <code>--spice</code>, <code>--lc-s2p</code></td></tr>
      <tr><td><code>filterbench iir</code></td><td>Digital IIR (s-to-z transforms)</td><td><code>--fs</code>, <code>--method {bilinear, impulse-invariant, step-invariant, matched-z}</code>, <code>--asym</code>, <code>--csv</code></td></tr>
      <tr><td><code>filterbench fir</code></td><td>Linear-phase windowed-sinc FIR</td><td><code>--taps</code>, <code>--fs</code>, <code>--window</code>, <code>--beta</code> (Kaiser only), <code>--no-scale</code></td></tr>
      <tr><td><code>filterbench match</code></td><td>Lumped L / Pi / T impedance matching</td><td><code>--rs</code>, <code>--rl</code>, <code>--f0</code>, <code>--topology {l,pi,t}</code>, <code>--q</code> / <code>--rv</code>, <code>--highpass</code>, <code>--smith</code></td></tr>
      <tr><td><code>filterbench s2p</code></td><td>Touchstone v1 inspection &amp; interpolation</td><td><code>FILE</code>, <code>--at F1,F2,...</code></td></tr>
      <tr><td><code>filterbench allpass</code></td><td>All-pass delay equalizer sections</td><td><code>--f0</code>, <code>--order {1,2}</code>, <code>--q</code> / <code>--delay</code></td></tr>
      <tr><td><code>filterbench gui</code></td><td>Launch PySide6 desktop workbench</td><td>—</td></tr>
      <tr><td><code>filterbench mcp</code></td><td>Headless MCP server (13 tools) &amp; harness installer</td><td><code>--transport</code>, <code>--port</code>, <code>--status</code>, <code>--install</code>, <code>--remove</code></td></tr>
    </table>
    <p>
      <b>Unified LC Pipeline Order:</b> synthesis / <code>--lc-coupled</code> → zero ordering →
      transforms (<code>split</code> / <code>norton</code> / <code>pi-to-t</code> / <code>t-to-pi</code>) →
      <code>--lc-balanced</code> → <code>Q_L/Q_C</code> &amp; parasitics → E-series / <code>--lc-fit</code> →
      Monte Carlo → <code>.s2p</code> / <code>.cir</code> exports. Exit code <code>0</code> = all verification
      gates passed; <code>2</code> = invalid/orphan/incompatible flag or theorem refusal.
      Full specification: <code>docs/CLI_REFERENCE.md</code>.
    </p>

    <h2>Equivalent CLI Commands</h2>
    <p>
      Every synthesis automatically records its exact reproducible <code>filterbench</code> CLI
      command in the <b>Logs</b> tab:
    </p>
<pre># 7th-order 58 MHz RF Elliptic LC ladder with finite Q_L, Q_C &amp; parasitics
filterbench design --approx elliptic --type lowpass --order 7 \
  --cutoff 58e6 --rp 0.08 --rs 50 --lc --r0 50 \
  --lc-q 130 --lc-q-cap 300 --lc-q-const --lc-srf 500e6 --lc-esl 0.5e-9 \
  --lc-s2p ellip7.s2p --lc-spice ellip7.cir

# Unequal-port (50 -> 200 ohm) Coupled Shunt-C BP &amp; Balanced Equal-L BP + Discrete Fit
filterbench design --approx chebyshev1 --type bandpass --order 3 \
  --cutoff 140e6 --cutoff2 150e6 --rp 0.1 --lc --r0 50 --r-load 200 \
  --lc-coupled shunt-c --lc-q 180 --lc-q-const --no-plot-file
filterbench design --approx butterworth --type bandpass --order 3 \
  --cutoff 9.7e6 --cutoff2 11.7e6 --lc --r0 50 \
  --lc-coupled equal-l --lc-balanced --lc-fit --lc-eseries-l E24 --lc-s2p bp_eq_l.s2p --no-plot-file

# Singly-terminated open-current-source Chebyshev-I N=5 LPF (1 MHz)
filterbench design --approx chebyshev1 --type lowpass --order 5 \
  --cutoff 1e6 --rp 0.5 --lc --st current --r0 50 --no-plot-file

# Active op-amp cascade (Tow-Thomas + user notch + E24/E12 + verified SPICE)
filterbench design --approx chebyshev2 --type bandpass --asym \
  --order 3 --order-hi 5 --cutoff 1000 --cutoff2 3000 --rs 40 \
  --components --active-topo tow_thomas --active-eseries-r E24 --active-eseries-c E12 \
  --notch-hz 60,180 --notch-q 8 --spice active_3x5.cir

# Digital IIR &amp; FIR, Impedance Match, Touchstone Inspect &amp; All-Pass
filterbench iir --approx elliptic --type lowpass --order 5 --cutoff 8000 --fs 48000 --rp 0.3 --rs 60
filterbench fir --type bandpass --taps 99 --cutoff 3000 --cutoff2 9000 --fs 48000 --window kaiser --beta 6.5
filterbench match --rs 50 --rl 200 --f0 145e6 --topology pi --q 5
filterbench s2p ellip7.s2p --at 10e6,58e6,70.57e6
filterbench allpass --f0 1000 --order 2 --delay 0.001</pre>

    <h2>SPICE Netlist Export &amp; Model Disclosures</h2>
    <ul>
      <li>Active SPICE exports (<code>.cir</code>) are re-parsed and verified by FilterBench's built-in MNA AC solver over 4,001 points.</li>
      <li>Ideal op-amps are modeled as VCVS (<code>E</code> sources); inverting gain blocks as <code>G+E</code> pairs.</li>
      <li>Passive 1st-order RC/CR stages are isolated by unity buffers (<code>E=1</code>).</li>
      <li>MFB band-pass sections export as their mathematically identical 3-op-amp <b>Tow-Thomas</b> equivalent block.</li>
      <li>Passive LC SPICE exports include explicit inductor <code>R_s</code> and capacitor ESR resistors.</li>
    </ul>

    <h2>Other Supported Export Formats</h2>
    <p>
      All GUI exports automatically stamp the local date and time (<code>_YYYYMMDD_HHMMSS</code>)
      into default filenames (for <code>.pdf</code>, <code>.cir</code>, <code>.s2p</code>,
      <code>.csv</code>, <code>.svg</code>, <code>.png</code>, <code>.fbench.json</code>, and
      <code>.txt</code> logs) so repeated iterations never overwrite earlier baselines, and
      automatically remember your last chosen export folder.
    </p>
    <ul>
      <li><b>Printable Vector PDF (<code>.pdf</code>)</b>: Multi-page white-paper dossier generated strictly in the active interface language (EN or RU) containing Specs, Vector Schematic, BOM, Bode, Smith, Polar, Pole-Zero/Taps, Time Domain, and paginated App Logs.</li>
      <li><b>Legacy Filter Import (<code>.ftr</code> / <code>.tfr</code>)</b>: Import plain-text filter specifications (approximation, LP/HP/BP/BS frequencies, ripple, stopband attenuation, impedance R0, Q_L/Q_C, topology) via <b>File → Import Filter File (.ftr / .tfr)…</b> or <b>Open Project…</b>.</li>
      <li><b>Touchstone <code>.s2p</code></b>: IEEE/EIA Touchstone v1 (Hz, S, RI) for VNA / ADS / Qucs / scikit-rf workflows.</li>
      <li><b>CSV / SVG / PNG / <code>.fbench.json</code></b>: Sweeps, vector schematics, and versioned project workspaces.</li>
    </ul>

    <h2>AI Copilot &amp; MCP Server (<code>filterbench mcp</code>)</h2>
    <p>
      FilterBench ships an integrated <b>AI Copilot</b> right-sidebar panel (<code>Ctrl/Cmd+Shift+A</code>)
      plus a headless <b>Model Context Protocol (MCP)</b> server for OpenCode, Claude Code, Claude Desktop,
      Codex CLI, Antigravity, and Cursor. It exposes 13 verified tools (<code>fb_design_analog</code>,
      <code>fb_design_digital</code>, <code>fb_analyze_sweep</code>, <code>fb_time_and_ringing</code>,
      <code>fb_discrete_fit</code>, <code>fb_monte_carlo</code>, <code>fb_sequence_zeros</code>,
      <code>fb_impedance_match</code>, <code>fb_delay_equalizer</code>, <code>fb_export_artifact</code>,
      and more), engineering methodology resources, and 6 workflow prompts.
    </p>
<pre># Install optional MCP extra and inspect / register external harnesses
pip install "filterbench[ai]"
filterbench mcp --status
filterbench mcp --install claude_code

# Run streamable-HTTP MCP server (default port 8766)
filterbench mcp --transport streamable-http --host 127.0.0.1 --port 8766</pre>
    """


def _batch_production_html() -> str:
    return """
    <h2>Production &amp; Batch CLI Architecture</h2>
    <p>
      FilterBench's core synthesis, ABCD verification, SPICE MNA simulation, Touchstone I/O,
      Monte Carlo, and PDF report engines run completely <b>headlessly without PySide6</b>.
      See the standalone repository guide at <code>docs/BATCH_AND_PRODUCTION.md</code> for
      full shell, Python, and GitHub Actions CI templates.
    </p>

    <h2>1. Headless Runtime &amp; Throughput Tuning</h2>
<pre># Minimal production install (no GUI extras required)
pip install filterbench

# Headless non-interactive backend + single-threaded BLAS per worker
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1</pre>
    <div class="callout">
      <b>Performance Tip:</b> Always pass <code>--no-plot-file</code> on CLI batch runs when PNGs
      are unnecessary. Synthesis + ABCD verification runs in <b>2–15 ms per filter</b> (even for
      7th–11th order Elliptic Darlington ladders), scaling linearly across CPU cores.
    </div>

    <h2>2. Parallel Shell Batch Pipeline (CSV + <code>xargs -P</code>)</h2>
<pre>tail -n +2 specs.csv | MPLBACKEND=Agg OMP_NUM_THREADS=1 xargs -P 8 -I {} bash -c '
  IFS="," read -r id approx ftype order fc f2 rp rs r0 ql qc eser &lt;&lt;&lt; "$1"
  args=(design --approx "$approx" --type "$ftype" --order "$order"
        --cutoff "$fc" --rp "$rp" --rs "$rs" --lc --r0 "$r0"
        --lc-s2p "out/${id}.s2p" --lc-spice "out/${id}.cir"
        --csv "out/${id}.csv" --no-plot-file)
  [[ -n "$f2" ]]   &amp;&amp; args+=(--cutoff2 "$f2")
  [[ -n "$ql" ]]   &amp;&amp; args+=(--lc-q "$ql" --lc-q-const)
  [[ -n "$qc" ]]   &amp;&amp; args+=(--lc-q-cap "$qc")
  [[ -n "$eser" ]] &amp;&amp; args+=(--lc-eseries "$eser")
  filterbench "${args[@]}" &gt; "out/${id}.log" 2&gt;&amp;1 || exit 1
' _ {}</pre>

    <h2>3. Python Production Batch Runner (<code>ProcessPoolExecutor</code>)</h2>
    <p>
      For 100s–10,000s of filter corners, BOM sweeps, or printable PDF dossier generation, call
      FilterBench's Python API directly inside <code>concurrent.futures.ProcessPoolExecutor</code>:
    </p>
<pre>from concurrent.futures import ProcessPoolExecutor
import numpy as np
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.lc import with_component_q, ladder_s_params
from filterbench.eseries import round_ladder
from filterbench.montecarlo import monte_carlo_gt
from filterbench.exports import write_touchstone_s2p, write_spice_netlist

def run_job(job):
    lad = stopband_lc_ladder(job["order"], job["approx"], job["ftype"],
                             job["r0"], job["fc"], job["rp"], job["rs"])
    lad_s, rep = round_ladder(lad, series_l="E24", series_c="E24")
    lad_q = with_component_q(lad_s, q_coil=job["ql"], q_cap=job["qc"], freq_dependent=True)
    f = np.geomspace(job["fc"] / 12, job["fc"] * 10, 1400)
    s11, s21 = ladder_s_params(lad_q, f)
    assert np.max(np.abs(s11)**2 + np.abs(s21)**2) &lt;= 1.0 + 1e-9
    mc = monte_carlo_gt(lad_q, np.array([0.8*job["fc"], job["fc"], 1.5*job["fc"]]),
                        tol_pct=2.0, n=1000, seed=42)
    write_touchstone_s2p(lad_q, f, f"out/{job['id']}.s2p")
    write_spice_netlist(lad_q, f"out/{job['id']}.cir")
    return {"id": job["id"], "max_delta_pct": rep.max_abs_deviation_pct}

with ProcessPoolExecutor() as pool:
    manifest = list(pool.map(run_job, jobs))</pre>

    <h2>4. Production Quality Gates</h2>
    <table>
      <tr><th>Quality Gate</th><th>API / CLI Flag</th><th>Target Threshold</th></tr>
      <tr><td><b>Passive LC Accuracy</b></td><td>ABCD verification (<code>verify_butterworth</code> / <code>verify_chebyshev</code> / <code>verify_band</code>)</td><td>&lt; 1e-10 dB (ideal)</td></tr>
      <tr><td><b>Passivity Invariant</b></td><td><code>max(|S11|² + |S21|²)</code> across sweep</td><td>≤ 1.0 + 1e-9</td></tr>
      <tr><td><b>Active SPICE Gate</b></td><td><code>write_active_spice(..., n_grid=4001)</code> / <code>--spice</code></td><td>≤ 1e-10 (hard fail)</td></tr>
      <tr><td><b>Tolerance &amp; Determinism</b></td><td><code>--lc-mc 2000 --lc-mc-tol 2 --lc-seed 42</code> + Git-pinned <code>.fbench.json</code></td><td>Reproducible CI pass</td></tr>
    </table>
    """


def _architecture_html() -> str:
    return """
    <h2>Layered System Architecture</h2>
    <p>
      FilterBench's entire synthesis, ABCD analysis, MNA SPICE simulation, Touchstone I/O,
      Monte Carlo, schematic layout IR, and vector PDF reporting stack is <b>completely headless</b>
      (requiring only <code>numpy</code>, <code>scipy</code>, and <code>matplotlib</code>).
      The PySide6 desktop workbench is strictly isolated under <code>src/filterbench/ui/</code>.
    </p>
    <table>
      <tr><th>Layer</th><th>Modules (<code>src/filterbench/</code>)</th><th>Responsibility</th></tr>
      <tr><td><b>1. Core Math</b></td><td><code>core/spec.py</code>, <code>prototype.py</code>, <code>gaussian_lp.py</code>, <code>legendre_lp.py</code>, <code>response.py</code>, <code>tf.py</code>, <code>timedomain.py</code>, <code>autoorder.py</code></td><td>7 analog approximations, frequency maps, H(s)/H(z) polynomials, step/impulse/ringing, direct auto-order</td></tr>
      <tr><td><b>2. Synthesis &amp; DSP</b></td><td><code>lc.py</code>, <code>lc_chebyshev.py</code>, <code>lc_elliptic.py</code>, <code>lc_band.py</code>, <code>lc_coupled.py</code>, <code>singly_terminated.py</code>, <code>topology.py</code>, <code>active_cascade.py</code>, <code>digital.py</code>, <code>matching.py</code>, <code>allpass.py</code>, <code>smith.py</code></td><td>Doubly/singly-terminated &amp; coupled LC, 5 active biquad topologies, digital IIR/FIR, L/Pi/T matching, all-pass equalizers</td></tr>
      <tr><td><b>3. Real-World &amp; Tuning</b></td><td><code>lc_transforms.py</code>, <code>lc_tuning.py</code>, <code>eseries.py</code>, <code>montecarlo.py</code></td><td>Norton, π↔T, split, scaling, Sequence Zeros, Discrete Fit, IEC E6–E96 snapping, sensitivity &amp; Monte Carlo</td></tr>
      <tr><td><b>4. Verification &amp; I/O</b></td><td><code>spice_sim.py</code>, <code>exports.py</code>, <code>schematic.py</code>, <code>plotting.py</code>, <code>pdf_report.py</code>, <code>project.py</code>, <code>ftr_import.py</code>, <code>presets.py</code>, <code>settings.py</code>, <code>runtime.py</code></td><td>Linear-AC MNA SPICE solver, Touchstone v1, UI-agnostic schematic IR + SVG, EN/RU PDF, 34 presets, portable runtime</td></tr>
      <tr><td><b>5. Frontends</b></td><td><code>cli.py</code> and <code>ui/</code> (<code>main_window.py</code>, <code>plot_canvas.py</code>, <code>schematic_widget.py</code>, <code>tools_dialogs.py</code>, <code>docs_dialog.py</code>, <code>i18n.py</code>, <code>theme.py</code>)</td><td>7-subcommand CLI and PySide6 EDA workbench (4 themes, live EN/RU, BOM variants, Pin Compare)</td></tr>
    </table>

    <h2>6-Layer Verification &amp; Proof Methodology</h2>
    <p>
      Every calculation and update in FilterBench is proven using independent mathematical,
      physical, and behavioral oracles rather than trusting self-checks alone:
    </p>
    <ul>
      <li><b>Layer 1 — Branch Coverage Audit</b>: Python 3.12 <code>sys.monitoring</code> coverage audits expose untested flags and dead early-return paths.</li>
      <li><b>Layer 2 — Combinatorial CLI Matrix</b>: Pairwise combinations across all 7 subcommands (<code>--lc-coupled</code>, <code>--lc-balanced</code>, <code>Q</code>/parasitics, <code>--lc-fit</code>, transforms, exports) with zero <code>RuntimeWarning</code>s and zero <code>nan/inf</code> leaks.</li>
      <li><b>Layer 3 — Independent Physics &amp; Math Oracles</b>: Passive LC verified via ABCD (<code>&lt; 1e-10 dB</code>), SPICE MNA (<code>&lt; 1e-9 dB</code>), and passivity <code>|S11|²+|S21|² ≤ 1+1e-9</code>; active cascades via 3-leg identity + disk-round-trip SPICE MNA (<code>≤ 1e-10</code>); digital IIR/FIR via SciPy &amp; sample-exact time responses (<code>&lt; 1e-12</code>); matching &amp; all-pass (<code>&lt; 1e-10</code>); companion +1% tamper tests prove every gate fails loudly.</li>
      <li><b>Layer 4 — Boundary &amp; Adversarial Fuzzing</b>: Clean <code>rc = 2</code> refusals on <code>NaN/inf</code>, negatives, orphan/incompatible flags, Hz–GHz scaling, and float64 ULP-tolerant <code>R_S ≈ R_L</code> exports.</li>
      <li><b>Layer 5 — CLI ↔ GUI Parity &amp; State Isolation</b>: Automated offscreen execution of all 34 built-in presets and complex GUI states verifying every generated CLI command succeeds (<code>rc = 0</code>) with zero cross-preset state leakage.</li>
      <li><b>Layer 6 — EN/RU Localization &amp; Visual Checks</b>: Automated English-leak scanning across all 34 presets and 5 active topologies (schematic titles/subtitles/stage boxes, SVG, BOM, banners, TF, charts, logs, and RU PDFs) plus offscreen Qt visual verification (<code>QT_QPA_PLATFORM=offscreen</code>).</li>
    </ul>

    <h2>Standalone Repository Documentation Bundle (<code>docs/</code>)</h2>
    <table>
      <tr><th>File</th><th>Scope</th></tr>
      <tr><td><code>docs/README.md</code></td><td>Complete documentation bundle index &amp; reading order by role</td></tr>
      <tr><td><code>docs/ARCHITECTURE.md</code></td><td>Layered architecture diagrams, synthesis pipelines, data models &amp; packaging</td></tr>
      <tr><td><code>docs/MODULES_REFERENCE.md</code></td><td>Module-by-module API catalog across <code>core/</code>, <code>filterbench/</code>, <code>ui/</code> &amp; tests</td></tr>
      <tr><td><code>docs/MATH_REFERENCE.md</code></td><td>All mathematical equations, normalization conventions &amp; realizability theorems</td></tr>
      <tr><td><code>docs/CLI_REFERENCE.md</code></td><td>Complete flag-by-flag specification for all 7 CLI subcommands &amp; verified recipes</td></tr>
      <tr><td><code>docs/VALIDATION_AND_PROOF.md</code></td><td>6-layer proof methodology, quantitative acceptance tolerances &amp; sign-off matrix</td></tr>
      <tr><td><code>docs/BATCH_AND_PRODUCTION.md</code></td><td>Headless batch CLI, Python <code>ProcessPoolExecutor</code> &amp; CI templates</td></tr>
      <tr><td><code>docs/ROADMAP.md</code></td><td>Strategic roadmap (<code>v0.2</code> → <code>v1.0</code>): production filter CAD milestones &amp; Track A → B → C plan</td></tr>
      <tr><td><code>AGENTS.md</code></td><td>Contributor &amp; AI agent rules for modifying code and proving correctness</td></tr>
    </table>
    """


class DocsDialog(QDialog):
    """Integrated multi-tab FilterBench Documentation & Interactive Examples dialog."""

    example_requested = Signal(str)
    preset_delete_requested = Signal(str)

    def __init__(
        self,
        palette: dict[str, Any] | None = None,
        parent: QWidget | None = None,
        *,
        user_presets_path: str | Path | None = None,
        language: str | None = None,
    ):
        super().__init__(parent)
        self._pal = palette or DARK_PALETTE
        self._user_presets_path = user_presets_path
        self._language = normalize_language(get_language() if language is None else language)
        self.setWindowTitle(
            tr_fmt("FilterBench v{ver} — Documentation & Examples", self._language, ver=__version__)
        )
        self.resize(1060, 720)
        self._tab_indices: dict[str, int] = {}
        self._browsers: dict[str, QTextBrowser] = {}
        self._example_buttons: dict[str, QPushButton] = {}
        self._delete_buttons: dict[str, QPushButton] = {}
        self._build_ui()
        disable_wheel_scroll(self)
        self.apply_palette(self._pal)
        self.apply_language(self._language)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        banner = QFrame(self)
        banner.setObjectName("HeaderBar")
        blay = QHBoxLayout(banner)
        blay.setContentsMargins(12, 10, 12, 10)
        blay.setSpacing(12)

        title_col = QVBoxLayout()
        title_col.setSpacing(2)
        self._lbl_banner_main = QLabel("FilterBench Documentation & Workbench Guide", banner)
        self._lbl_banner_main.setObjectName("BrandTitle")
        self._lbl_banner_sub = QLabel(
            f"v{__version__} · Apache-2.0 Open-Source RF, Analog & Digital Filter Synthesis Suite",
            banner,
        )
        self._lbl_banner_sub.setObjectName("MutedLabel")
        title_col.addWidget(self._lbl_banner_main)
        title_col.addWidget(self._lbl_banner_sub)
        blay.addLayout(title_col, 1)
        lay.addWidget(banner)

        self.doc_tabs = QTabWidget(self)
        self._add_html_tab("overview", "Overview")
        self._add_html_tab("math", "Topologies")
        self._add_html_tab("realworld", "Real-World && Charts")
        self._add_html_tab("tools", "Tools && Tuning")
        self._add_examples_tab()
        self._add_html_tab("cli_exports", "CLI && Exports")
        self._add_html_tab("batch", "Batch && Production")
        self._add_html_tab("architecture", "Architecture")
        lay.addWidget(self.doc_tabs, 1)

        foot = QHBoxLayout()
        foot.addStretch(1)
        self._btn_close = QPushButton("Close", self)
        self._btn_close.clicked.connect(self.accept)
        foot.addWidget(self._btn_close)
        lay.addLayout(foot)

    def _add_html_tab(self, key: str, label: str) -> None:
        browser = QTextBrowser(self.doc_tabs)
        browser.setOpenExternalLinks(True)
        browser.setFrameShape(QFrame.NoFrame)
        idx = self.doc_tabs.addTab(browser, label)
        self._tab_indices[key] = idx
        self._browsers[key] = browser

    def _add_examples_tab(self) -> None:
        tab = QWidget(self.doc_tabs)
        outer = QVBoxLayout(tab)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(8)

        filter_row = QHBoxLayout()
        self._lbl_ex_cat = QLabel(tr("Category:", self._language), tab)
        self._lbl_ex_cat.setObjectName("MutedLabel")
        filter_row.addWidget(self._lbl_ex_cat)

        self.cb_ex_filter = CleanComboBox(tab)
        self.cb_ex_filter.addItem(tr("All Categories", self._language), None)
        for grp, _items in grouped_presets(self._user_presets_path):
            self.cb_ex_filter.addItem(localize_preset_group(grp, self._language), grp)
        self.cb_ex_filter.currentIndexChanged.connect(self._rebuild_example_cards)
        filter_row.addWidget(self.cb_ex_filter)
        filter_row.addStretch(1)
        outer.addLayout(filter_row)

        self._ex_scroll = QScrollArea(tab)
        self._ex_scroll.setWidgetResizable(True)
        self._ex_scroll.setFrameShape(QFrame.NoFrame)
        outer.addWidget(self._ex_scroll, 1)

        self._rebuild_example_cards()
        idx = self.doc_tabs.addTab(tab, "Worked Examples")
        self._tab_indices["examples"] = idx

    def _rebuild_example_cards(self) -> None:
        selected_group = self.cb_ex_filter.currentData()
        container = QWidget(self._ex_scroll)
        vlay = QVBoxLayout(container)
        vlay.setContentsMargins(4, 4, 10, 8)
        vlay.setSpacing(10)

        self._example_buttons = {}
        self._delete_buttons = {}
        lang = self._language
        for grp_name, items in grouped_presets(self._user_presets_path):
            if selected_group is not None and grp_name != selected_group:
                continue
            hdr = QLabel(localize_preset_group(grp_name, lang).upper(), container)
            hdr.setObjectName("PaneTitle")
            vlay.addWidget(hdr)

            for ex in items:
                ex_loc = localize_preset(ex, lang)
                card = QFrame(container)
                card.setObjectName("ExampleCard")
                clay = QVBoxLayout(card)
                clay.setContentsMargins(12, 10, 12, 10)
                clay.setSpacing(5)

                head = QHBoxLayout()
                lbl_t = QLabel(f"<b>{html.escape(ex_loc['title'])}</b>", card)
                lbl_t.setWordWrap(True)
                lbl_b = QLabel(ex_loc.get("badge", "Preset"), card)
                lbl_b.setObjectName("BrandBadge")
                head.addWidget(lbl_t, 1)
                head.addWidget(lbl_b)
                clay.addLayout(head)

                if ex_loc.get("summary"):
                    lbl_s = QLabel(ex_loc["summary"], card)
                    lbl_s.setWordWrap(True)
                    clay.addWidget(lbl_s)

                if ex_loc.get("specs"):
                    specs_lbl = tr("Specs:", lang)
                    lbl_sp = QLabel(f"<b>{html.escape(specs_lbl)}</b> {html.escape(ex_loc['specs'])}", card)
                    lbl_sp.setObjectName("MutedLabel")
                    lbl_sp.setWordWrap(True)
                    clay.addWidget(lbl_sp)

                if ex.get("cli"):
                    lbl_cli = QLabel(f"<code>{html.escape(ex['cli'])}</code>", card)
                    lbl_cli.setTextInteractionFlags(Qt.TextSelectableByMouse)
                    lbl_cli.setWordWrap(True)
                    clay.addWidget(lbl_cli)

                act_row = QHBoxLayout()
                act_row.addStretch(1)
                ex_key = ex["key"]
                if ex.get("is_user"):
                    btn_del = QPushButton(tr("Remove", self._language), card)
                    btn_del.setObjectName("ToolButton")
                    btn_del.setToolTip(
                        tr_fmt(
                            "Remove custom preset '{title}' (built-in presets are kept)",
                            self._language,
                            title=ex["title"],
                        )
                    )
                    btn_del.clicked.connect(
                        lambda _chk=False, k=ex_key: self.preset_delete_requested.emit(k)
                    )
                    act_row.addWidget(btn_del)
                    self._delete_buttons[ex_key] = btn_del
                btn_load = QPushButton(tr("Load into Workbench", self._language), card)
                btn_load.setObjectName("PrimaryButton")
                btn_load.clicked.connect(lambda _chk=False, k=ex_key: self._on_load_example(k))
                act_row.addWidget(btn_load)
                clay.addLayout(act_row)

                self._example_buttons[ex_key] = btn_load
                vlay.addWidget(card)

        vlay.addStretch(1)
        self._ex_scroll.setWidget(container)

    def refresh_examples(self) -> None:
        """Refresh the category filter and example cards after user presets change."""
        cur = self.cb_ex_filter.currentData()
        self.cb_ex_filter.blockSignals(True)
        self.cb_ex_filter.clear()
        self.cb_ex_filter.addItem(tr("All Categories", self._language), None)
        for grp, _items in grouped_presets(self._user_presets_path):
            self.cb_ex_filter.addItem(localize_preset_group(grp, self._language), grp)
        idx = self.cb_ex_filter.findData(cur)
        self.cb_ex_filter.setCurrentIndex(max(0, idx))
        self.cb_ex_filter.blockSignals(False)
        self._rebuild_example_cards()

    def _on_load_example(self, key: str) -> None:
        self.example_requested.emit(key)
        self.accept()

    def _render_html_tabs(self) -> None:
        pal = self._pal
        if self._language == "ru":
            self._browsers["overview"].setHtml(_html_shell(pal, docs_overview_ru()))
            self._browsers["math"].setHtml(_html_shell(pal, docs_math_ru()))
            self._browsers["realworld"].setHtml(_html_shell(pal, docs_realworld_ru()))
            self._browsers["tools"].setHtml(_html_shell(pal, docs_tools_ru()))
            self._browsers["cli_exports"].setHtml(_html_shell(pal, docs_cli_exports_ru()))
            self._browsers["batch"].setHtml(_html_shell(pal, docs_batch_production_ru()))
            self._browsers["architecture"].setHtml(_html_shell(pal, docs_architecture_ru()))
        else:
            self._browsers["overview"].setHtml(_html_shell(pal, _overview_html()))
            self._browsers["math"].setHtml(_html_shell(pal, _math_html()))
            self._browsers["realworld"].setHtml(_html_shell(pal, _realworld_html()))
            self._browsers["tools"].setHtml(_html_shell(pal, _tools_html()))
            self._browsers["cli_exports"].setHtml(_html_shell(pal, _cli_exports_html()))
            self._browsers["batch"].setHtml(_html_shell(pal, _batch_production_html()))
            self._browsers["architecture"].setHtml(_html_shell(pal, _architecture_html()))

    def apply_language(self, lang: str) -> None:
        """Translate window title, banner, tab headers, HTML docs, and Worked Examples UI."""
        self._language = normalize_language(lang)
        self.setWindowTitle(
            tr_fmt("FilterBench v{ver} — Documentation & Examples", self._language, ver=__version__)
        )
        self._lbl_banner_main.setText(tr("FilterBench Documentation & Workbench Guide", self._language))
        self._lbl_banner_sub.setText(
            tr_fmt(
                "v{ver} · Apache-2.0 Open-Source RF, Analog & Digital Filter Synthesis Suite",
                self._language,
                ver=__version__,
            )
        )
        tab_labels = {
            "overview": "Overview",
            "math": "Topologies",
            "realworld": "Real-World && Charts",
            "tools": "Tools && Tuning",
            "examples": "Worked Examples",
            "cli_exports": "CLI && Exports",
            "batch": "Batch && Production",
            "architecture": "Architecture",
        }
        for key, en_lbl in tab_labels.items():
            idx = self._tab_indices.get(key)
            if idx is not None:
                self.doc_tabs.setTabText(idx, tr(en_lbl, self._language))
        self._lbl_ex_cat.setText(tr("Category:", self._language))
        self._btn_close.setText(tr("Close", self._language))
        self._render_html_tabs()
        self.refresh_examples()

    def apply_palette(self, pal: dict[str, Any]) -> None:
        """Apply the active theme palette to the dialog and HTML tabs."""
        self._pal = pal
        self.setStyleSheet(build_qss(pal))
        self._render_html_tabs()

    def show_tab(self, tab_key: str) -> None:
        """Switch directly to a named documentation tab."""
        idx = self._tab_indices.get(tab_key)
        if idx is not None:
            self.doc_tabs.setCurrentIndex(idx)
