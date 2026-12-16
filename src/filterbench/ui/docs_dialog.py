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
from ..presets import BUILTIN_PRESETS, grouped_presets
from .controls import CleanComboBox, disable_wheel_scroll
from .i18n import (
    docs_batch_production_ru,
    docs_cli_exports_ru,
    docs_math_ru,
    docs_overview_ru,
    docs_realworld_ru,
    get_language,
    normalize_language,
    tr,
    tr_fmt,
)
from .theme import DARK_PALETTE, build_qss

# Backwards-compatible aliases
WORKED_EXAMPLES: list[dict[str, Any]] = BUILTIN_PRESETS
EXAMPLES_BY_KEY: dict[str, dict[str, Any]] = {ex["key"]: ex for ex in BUILTIN_PRESETS}
DOCS_TAB_ORDER = ("overview", "math", "realworld", "examples", "cli_exports", "batch")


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
      <li><b>Xcode-Style Settings (<code>Ctrl/Cmd+,</code>)</b>: Open <b>Settings</b> from the top
          menu bar or toolbar gear icon to customize theme, default layout, impedance, ringing settling
          band (1% / 2% / 5%), auto-synthesize mode, and filename timestamping.</li>
      <li><b>Four Calibrated Themes</b>: Switch anytime between <b>Dark (Xcode)</b>,
          <b>Dark Gray</b>, <b>Light (Xcode)</b>, and <b>Light Gray</b>.</li>
      <li><b>Interactive Schematic &amp; BOM Editing</b>: Click any inductor, capacitor, resistor,
          or active stage directly on the <b>Circuit Schematic</b> — or double-click any row in the
          <b>BOM</b> table — to edit values or Q with live Left Panel, BOM, and plot synchronization.</li>
      <li><b>Derived Special Points &amp; In-Chart Cursor Tracking</b>: Charts automatically plot
          derived engineering markers (cutoff <code>fc</code>, transmission-zero notches, deepest
          <code>S11</code> match, peak group delay, dominant pole Q, step overshoot &amp; rise time).
          Hover anywhere inside a chart to track snapped values in a floating on-chart readout.</li>
      <li><b>Full-Pane Bode Inspection</b>: On the <b>Bode</b> tab, click
          <code>All</code>, <code>Mag</code>, <code>Phase</code>, or <code>Delay</code>
          to inspect any individual Bode plot at 100% pane height.</li>
      <li><b>Printable PDF Reports &amp; Batch CLI</b>: Press <code>Ctrl/Cmd+P</code> to export
          a complete multi-page vector PDF dossier, or see the <b>Batch &amp; Production</b> tab
          for automated multi-core production synthesis.</li>
    </ul>

    <h2>Keyboard Shortcuts</h2>
    <table>
      <tr><th>Shortcut</th><th>Action</th></tr>
      <tr><td><code>Ctrl / Cmd + ,</code></td><td>Open FilterBench Settings</td></tr>
      <tr><td><code>Ctrl / Cmd + Z / Shift + Z</code></td><td>Undo / Revert and Redo design changes</td></tr>
      <tr><td><code>Ctrl / Cmd + Return</code></td><td>Synthesize &amp; Analyze current parameters</td></tr>
      <tr><td><code>Ctrl / Cmd + B</code></td><td>Toggle Left Inspector sidebar</td></tr>
      <tr><td><code>Shift + F1</code></td><td>Toggle Right Context Help sidebar</td></tr>
      <tr><td><code>F1</code></td><td>Open integrated Documentation</td></tr>
      <tr><td><code>Ctrl / Cmd + P</code></td><td>Export printable multi-page PDF engineering report</td></tr>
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
      <li><b>Butterworth &amp; Chebyshev I (All Orders)</b>: Doubly-terminated Minimum-Inductor (π) and
          Minimum-Capacitor (T) topologies for LP, HP, BP, and BS. Even-order Chebyshev-I obeys the
          exact DC mismatch theorem (<code>R_L ≠ R_S</code>).</li>
      <li><b>Elliptic &amp; Chebyshev II (Odd Orders N = 3..11)</b>: Exact algebraic Darlington/Fujisawa
          zero-shifting extraction producing classic series parallel-LC tank (Min-Inductor π) or
          shunt series-LC trap (Min-Capacitor T) ladders with exact finite transmission-zero
          resonance annotations.</li>
      <li><b>Singly-Terminated LC (Load / Source / Current)</b>: Cauer-I continued-fraction extraction
          supporting Butterworth, odd-order Chebyshev-I, Bessel, Gaussian, and Legendre networks.</li>
    </ul>

    <h2>Active Op-Amp Cascades &amp; Asymmetrical Bandpass</h2>
    <p>
      Any analog prototype (including finite-zero Elliptic/Cheb-II, high-order Bessel, and
      <b>Asymmetrical LP·HP Bandpass</b> cascades with independent LP order N and HP order N_hi)
      synthesizes into a verified cascade of 1st-order RC/CR, Sallen-Key, MFB, and biquad Notch stages.
    </p>
    """


def _realworld_html() -> str:
    return """
    <h2>Real-World Component Q Modeling</h2>
    <ul>
      <li><b>Constant-Q RF Model (checked, recommended for RF/VHF)</b>:
        <code>R_L(ω) = ω·L / Q_L</code> and <code>G_C(ω) = ω·C / Q_C</code>.
        Maintains constant Q across the frequency sweep, matching commercial RF EDA suites.</li>
      <li><b>Fixed-f0 Linear ESR Model (unchecked, SPICE-exact)</b>:
        Evaluates constant parasitic resistors <code>R_s = ω_0·L / Q_L</code> and
        <code>R_p = Q_C / (ω_0·C)</code> at <code>f_0</code>, matching linear AC SPICE directly.</li>
    </ul>

    <h2>Per-Component Tuning (Click Schematic or BOM)</h2>
    <p>
      Click any component directly on the <b>Circuit Schematic</b> (or double-click its row in
      <b>BOM</b>) to tune its exact SI value, snap it to E12/E24/E96, adjust its individual or
      global <code>Q_L</code>/<code>Q_C</code>, or change <code>RS</code>/<code>RL</code>.
      The real-world curve updates immediately against the ideal <b>Base</b> overlay.
    </p>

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
      Inspect the <b>Time &amp; Ringing</b> tab for the shaded ±2% settling band, 1st ringing lobe
      percentage, pre-ringing marker, ringing frequency <code>f_ring</code>, and 2% settling time.
    </p>

    <h2>Derived Special Points &amp; On-Chart Tracking</h2>
    <p>
      Toggle <b>Points</b> in the chart overlay bar to display or hide derived engineering markers:
      cutoff corners (<code>fc</code>), synthesized tank/zero notches (<code>fz1..fz3</code>),
      deepest <code>S11</code> return-loss match, Smith <code>Best Match (VSWR)</code>, dominant
      pole <code>Q_max</code> / <code>max |z|</code>, peak group delay, and step overshoot &amp;
      10%–90% rise time. Hover inside any chart for live snap-to-trace cursor tracking directly
      within the chart pane.
    </p>
    """


def _cli_exports_html() -> str:
    return """
    <h2>Equivalent CLI Commands</h2>
    <p>
      Every synthesis automatically records its exact reproducible <code>filterbench</code> CLI
      command in the <b>Logs</b> tab:
    </p>
<pre># 7th-order 58 MHz RF Elliptic LC ladder with finite Q_L and Q_C
filterbench design --approx elliptic --type lowpass --order 7 \
  --cutoff 58e6 --rp 0.08 --rs 50 --lc --r0 50 \
  --lc-q 130 --lc-q-cap 300 --lc-q-const --lc-s2p ellip7.s2p

# Active op-amp cascade with simulation-verified SPICE netlist
filterbench design --approx chebyshev2 --type bandpass --asym \
  --order 3 --order-hi 5 --cutoff 1000 --cutoff2 3000 --rs 40 \
  --components --spice active_3x5.cir

# Digital IIR &amp; FIR
filterbench iir --approx elliptic --type lowpass --order 5 --cutoff 8000 --fs 48000 --rp 0.3 --rs 60
filterbench fir --type bandpass --taps 99 --cutoff 3000 --cutoff2 9000 --fs 48000 --window kaiser --beta 6.5</pre>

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
      <code>.txt</code> logs) so repeated iterations never overwrite earlier baselines.
    </p>
    <ul>
      <li><b>Printable Vector PDF (<code>.pdf</code>)</b>: Multi-page white-paper dossier containing Specs, Vector Schematic, BOM, Bode, Smith, Polar, Pole-Zero/Taps, Time Domain, and paginated App Logs.</li>
      <li><b>Touchstone <code>.s2p</code></b>: IEEE/EIA Touchstone v1 (Hz, S, RI) for VNA / ADS / Qucs / scikit-rf workflows.</li>
      <li><b>CSV / SVG / PNG / <code>.fbench.json</code></b>: Sweeps, vector schematics, and versioned project workspaces.</li>
    </ul>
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
        self.resize(900, 670)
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
        self._add_examples_tab()
        self._add_html_tab("cli_exports", "CLI && Exports")
        self._add_html_tab("batch", "Batch && Production")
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
            self.cb_ex_filter.addItem(grp, grp)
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
        for grp_name, items in grouped_presets(self._user_presets_path):
            if selected_group is not None and grp_name != selected_group:
                continue
            hdr = QLabel(grp_name.upper(), container)
            hdr.setObjectName("PaneTitle")
            vlay.addWidget(hdr)

            for ex in items:
                card = QFrame(container)
                card.setObjectName("ExampleCard")
                clay = QVBoxLayout(card)
                clay.setContentsMargins(12, 10, 12, 10)
                clay.setSpacing(5)

                head = QHBoxLayout()
                lbl_t = QLabel(f"<b>{html.escape(ex['title'])}</b>", card)
                lbl_t.setWordWrap(True)
                lbl_b = QLabel(ex.get("badge", "Preset"), card)
                lbl_b.setObjectName("BrandBadge")
                head.addWidget(lbl_t, 1)
                head.addWidget(lbl_b)
                clay.addLayout(head)

                if ex.get("summary"):
                    lbl_s = QLabel(ex["summary"], card)
                    lbl_s.setWordWrap(True)
                    clay.addWidget(lbl_s)

                if ex.get("specs"):
                    specs_lbl = tr("Specs:", self._language)
                    lbl_sp = QLabel(f"<b>{html.escape(specs_lbl)}</b> {html.escape(ex['specs'])}", card)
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
            self.cb_ex_filter.addItem(grp, grp)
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
            self._browsers["cli_exports"].setHtml(_html_shell(pal, docs_cli_exports_ru()))
            self._browsers["batch"].setHtml(_html_shell(pal, docs_batch_production_ru()))
        else:
            self._browsers["overview"].setHtml(_html_shell(pal, _overview_html()))
            self._browsers["math"].setHtml(_html_shell(pal, _math_html()))
            self._browsers["realworld"].setHtml(_html_shell(pal, _realworld_html()))
            self._browsers["cli_exports"].setHtml(_html_shell(pal, _cli_exports_html()))
            self._browsers["batch"].setHtml(_html_shell(pal, _batch_production_html()))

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
            "examples": "Worked Examples",
            "cli_exports": "CLI && Exports",
            "batch": "Batch && Production",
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
