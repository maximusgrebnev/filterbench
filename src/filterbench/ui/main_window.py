"""Modern RF/EDA PySide6 desktop workbench for FilterBench.

Combines an IDE-style 3-pane layout (toggleable Left Inspector, Center
Circuit/BOM/Logs + Charts workbench, toggleable Right Context Help sidebar),
four calibrated themes (Dark Navy, Dark Gray, Light, Light Gray), grouped
built-in and custom user presets, pending-synthesis change detection,
interactive click-to-edit schematic & BOM components with live plot/panel
sync, full-pane Bode sub-chart inspection, integrated tabbed documentation,
and JSON project workspace persistence (.fbench.json).
"""
from __future__ import annotations

import csv
import datetime
import html
import math
import os
import re
import sys
import tempfile
from dataclasses import dataclass, replace as _dc_replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PySide6.QtCore import QEvent, QItemSelectionModel, QLocale, QObject, QSize, QStandardPaths, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QCloseEvent,
    QColor,
    QFont,
    QFontMetrics,
    QKeySequence,
    QPainter,
    QShortcut,
    QStandardItem,
    QStandardItemModel,
    QValidator,
)
from PySide6.QtWidgets import (
    QAbstractItemView,
    QAbstractSpinBox,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..core import (
    Approximation,
    FilterSpec,
    FilterType,
    MaxOrderError,
    PolynomialOverflowError,
    RingingMetrics,
    TimeResponse,
    analyze,
    analyze_ringing,
    auto_order,
    design_prototype,
    impulse_response,
    step_response,
    tf_from_sos,
    transfer_function,
)
from ..core.tf import format_poly, format_poly_zinv
from ..digital import DIGITAL_METHODS, WINDOWS, design_fir, design_iir
from ..exports import timestamped_filename
from ..ftr_import import FTR_EXTENSIONS, FTRImportError, is_ftr_path, load_ftr_file
from ..lc import with_component_q, with_parasitics
from ..pdf_report import (
    PDFReportData,
    export_pdf_report,
    localize_bom_field,
    localize_engineering_phrase,
    localize_log_text,
    localize_network_report,
)
from ..presets import (
    all_presets,
    delete_user_preset,
    grouped_presets,
    is_builtin_preset,
    localize_preset,
    localize_preset_group,
    save_user_preset,
)
from ..project import (
    PROJECT_EXTENSION,
    FilterProject,
    ProjectFileError,
    default_params,
    default_project,
    load_project,
    save_project,
)
from ..schematic import (
    BOMRow,
    SchematicDocument,
    Symbol,
    format_si,
    schematic_from_active_cascade,
    schematic_from_lc_ladder,
    schematic_from_st_ladder,
)
from ..settings import (
    VALID_LANGUAGES,
    AppSettings,
    default_settings,
    default_settings_path,
    load_settings,
    save_settings,
)
from ..ai.config import ThreadStore
from .branding import create_app_icon
from .component_dialog import (
    ComponentEditDialog,
    ComponentEditResult,
    ManagePresetsDialog,
    SavePresetDialog,
)
from .copilot_panel import CopilotPanelWidget
from .controls import (
    BlueCheckBox,
    CleanComboBox,
    HairlineSplitter,
    RoundedViewportDecorator,
    ToastNotification,
    ToggleSwitch,
    autofit_table_columns,
    disable_wheel_scroll,
    install_global_popup_polish,
    install_rounded_viewport,
    make_gear_icon,
    make_sidebar_icon,
    make_undo_icon,
    polish_data_table,
    polish_menu_popup,
    set_global_menu_qss,
    set_global_tooltip_qss,
    sync_app_theme_palette,
)
from .docs_dialog import DocsDialog
from .i18n import (
    CHART_DESC_RU,
    HELP_RU,
    HELP_TITLES_RU,
    LANGUAGE_LABELS,
    TIPS_HTML_EN,
    TIPS_HTML_RU,
    get_language,
    normalize_language,
    set_language as set_global_language,
    tr,
    tr_fmt,
)
from .plot_canvas import PlotCanvas
from .schematic_widget import SchematicWidget
from .settings_dialog import SettingsDialog
from .tools_dialogs import (
    DelayEqualizerDialog,
    DiscreteFitDialog,
    ImpedanceMatchDialog,
    LCTransformsDialog,
    MonteCarloSensitivityDialog,
    SequenceZerosDialog,
)
from ..active_cascade import ACTIVE_TOPOLOGIES, ACTIVE_TOPOLOGY_LABELS
from .theme import (
    DARK_PALETTE,
    LIGHT_PALETTE,
    THEME_ORDER,
    THEMES,
    _contrast_fg,
    build_menu_qss,
    build_qss,
    build_tooltip_qss,
    get_palette,
    resolve_palette,
)

# Backwards-compatible alias
HelpDialog = DocsDialog


# ---------------------------------------------------------------------------
# Contextual help texts (keys pinned by tests/test_gui.py)
# ---------------------------------------------------------------------------

HELP: dict[str, str] = {
    "domain": (
        "<b>Domain</b><br>"
        "• <b>Analog</b>: continuous-time s-domain prototype with live Passive LC "
        "ladder or Active Op-Amp cascade synthesis &amp; schematic.<br>"
        "• <b>Digital IIR</b>: analog prototype mapped to the z-plane (bilinear "
        "prewarped, impulse-invariant, step-invariant, or matched-z).<br>"
        "• <b>Digital FIR</b>: linear-phase windowed-sinc FIR filter."
    ),
    "approx": (
        "<b>Approximation family</b><br>"
        "• <b>Butterworth</b>: maximally flat passband, −3.01 dB at cutoff.<br>"
        "• <b>Chebyshev I</b>: equiripple passband (Rp dB), steeper roll-off.<br>"
        "• <b>Chebyshev II</b>: flat passband, equiripple stopband (Rs dB).<br>"
        "• <b>Elliptic (Cauer)</b>: sharpest transition; odd orders 3..11 "
        "synthesize exact Resonant LC Tank ladders via Darlington extraction.<br>"
        "• <b>Bessel</b>: maximally flat group delay.<br>"
        "• <b>Gaussian</b>: minimal step overshoot.<br>"
        "• <b>Legendre (Optimum-L)</b>: steepest monotonic all-pole roll-off."
    ),
    "type": (
        "<b>Response type</b>: Low-Pass, High-Pass, Band-Pass, or Band-Stop."
    ),
    "order": (
        "<b>Order N</b>: prototype order (1..64), automatically filtered to valid "
        "orders for the active topology (e.g. odd N = 3..11 for Elliptic / "
        "Chebyshev-II passive LC; switch Topology to Active Op-Amp for even or "
        "higher N). Check <b>Auto</b> to compute the minimum order meeting Rp, Rs, and f_stop."
    ),
    "asym": (
        "<b>Asymmetrical Band-Pass</b>: independent LP (order N) · HP "
        "(order N_hi) cascade for unequal upper/lower skirts."
    ),
    "order_hi": (
        "<b>HP-leg order</b>: high-pass leg order for an asymmetrical bandpass cascade."
    ),
    "cutoff": (
        "<b>Cutoff / lower edge</b>: −3 dB (or −Rp / −Rs) corner frequency. "
        "Choose SI units inline (<b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "cutoff2": (
        "<b>Upper band edge</b>: upper passband or stopband edge for band filters "
        "(<b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "rp": (
        "<b>Passband ripple Rp (dB)</b>: ripple depth for Chebyshev I &amp; Elliptic."
    ),
    "rs": (
        "<b>Stopband attenuation Rs (dB)</b>: stopband floor for Chebyshev II, "
        "Elliptic, and auto-order calculations."
    ),
    "fstop": (
        "<b>Stopband edge</b>: target stopband frequency used when Auto order is checked "
        "(<b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "fs": (
        "<b>Sample rate fs</b>: digital sampling frequency (Nyquist = fs/2; "
        "selectable <b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "method": (
        "<b>s-to-z transform</b>: bilinear (prewarped, exact edges), "
        "impulse-invariant (T-scaled h_d[n]=T·h_a(nT)), step-invariant (ZOH), "
        "or matched-z (gain matched at Nyquist-bounded peak anchor)."
    ),
    "taps": (
        "<b>FIR taps</b>: impulse response length (odd required for HP / BS)."
    ),
    "window": (
        "<b>FIR window</b>: rectangular, Hann, Hamming, Blackman, or Kaiser."
    ),
    "beta": (
        "<b>Kaiser β</b>: sidelobe/mainlobe tradeoff parameter for the Kaiser window."
    ),
    "analog_mode": (
        "<b>Analog Topology</b>: choose doubly-terminated Passive LC (Min-Inductor π or "
        "Min-Capacitor T), RF Bandpass <b>Coupled Resonator (Shunt-C / Series-C)</b> or "
        "<b>Equal Inductors (Norton)</b>, Singly-Terminated LC (Load / Source / Current), "
        "or an Active Op-Amp Cascade."
    ),
    "balanced": (
        "<b>Balanced (Differential) LC Mode</b><br>"
        "Splits every series arm symmetrically as <code>Z/2</code> across the <b>+</b> and <b>−</b> "
        "signal rails (<code>L/2</code>, <code>2·C</code>, <code>R_S/2</code>) while shunt arms and "
        "<code>R_L</code> bridge differentially across the rails. Differential S-parameters "
        "(<code>S_dd21</code>, <code>S_dd11</code>) remain identical, and SPICE export emits "
        "a verified balanced differential netlist."
    ),
    "coupled_l": (
        "<b>Coupled-Resonator Parameters</b><br>"
        "• <b>Coupled Shunt-C</b>: identical-inductor series LC resonators coupled by shunt-C K-inverters.<br>"
        "• <b>Coupled Series-C</b>: identical-inductor parallel shunt LC tanks coupled by series-C J-inverters.<br>"
        "• <b>End Coupled</b>: adds capacitive input/output impedance inverters so you can pick a custom "
        "standard inductor value <b>Inductor L</b> (uncheck <b>Auto</b> to specify L in nH/µH/mH)."
    ),
    "parasitics": (
        "<b>Real-World Parasitics (SRF / DCR / ESL)</b><br>"
        "• <b>Coil DCR</b>: DC copper winding resistance in series with every inductor.<br>"
        "• <b>Coil SRF</b>: inductor self-resonant frequency, modeled as passive parallel winding "
        "capacitance <code>C_par = 1 / ((2π·SRF)²·L)</code>.<br>"
        "• <b>Cap ESL</b>: capacitor equivalent series inductance producing realistic UHF stopband flyback."
    ),
    "discrete_fit": (
        "<b>Discrete Fit Optimizer</b><br>"
        "Locks standard IEC 60063 E-series inductors (E6–E96) and re-tunes capacitors "
        "(continuous or discrete E-series) to recover passband flatness, return loss, and stopband notch frequencies."
    ),
    "seq_zeros": (
        "<b>Sequence Zeros (Elliptic / Chebyshev-II)</b><br>"
        "Evaluates all realizable permutations of finite transmission-zero tanks (<code>k!</code> orderings) "
        "to minimize inductor/capacitor value spread or finite-Q passband insertion loss."
    ),
    "lc_transforms": (
        "<b>LC Circuit Transforms (Norton / π↔T / Split / Scale)</b><br>"
        "Applies exact S-parameter-preserving circuit transformations to any doubly-terminated LC ladder "
        "with live ABCD identity verification and step-by-step Undo/Reset:<br>"
        "• <b>Norton Transform</b>: inserts an equivalent transformer (turns ratio <code>n</code>) to scale internal impedance.<br>"
        "• <b>Star-Delta (π↔T)</b>: converts 3-element same-family L or C windows.<br>"
        "• <b>Split Element</b>: splits any pure inductor or capacitor into 2..8 equal parts.<br>"
        "• <b>Scale Impedance / Frequency</b>: scales the network by factor <code>k</code>."
    ),
    "monte_carlo": (
        "<b>Monte Carlo Yield &amp; Element Sensitivity</b><br>"
        "Runs randomized tolerance trials (Uniform ±tol or Gaussian 3σ=tol) for Passive LC ladders "
        "(Min–Max &amp; p05–p95 magnitude envelopes) and Active Op-Amp stages, plus per-element "
        "sensitivity ranking to pinpoint tolerance-critical parts."
    ),
    "imatch": (
        "<b>Impedance Matching (L / Pi / T Networks)</b><br>"
        "Synthesizes Low-Pass and High-Pass L, Pi, and T networks between arbitrary <code>R_S</code> "
        "and <code>R_L</code> at frequency <code>f_0</code>, enforcing <code>Q &gt; Q_min</code>, "
        "plotting live Smith Chart impedance trajectories, and verifying <code>Z_in(f_0)</code>."
    ),
    "delay_eq": (
        "<b>Delay Equalizer (All-Pass)</b><br>"
        "Synthesizes 1–8 cascaded 2nd-order all-pass equalizer sections over passband <code>[f1, f2]</code> "
        "to flatten group delay within a target Max RMS %."
    ),
    "bom_variants": (
        "<b>Schematic &amp; BOM Variants (ABCD / Discrete Fit / LC Transformed)</b><br>"
        "Switch between the synthesized <b>ABCD Verified</b> baseline, optimized <b>Discrete Fit</b> parts, "
        "and <b>LC Transformed</b> networks. Stored variants persist when tweaking Q or parasitics; "
        "click <b>Reset BOM</b> to clear them."
    ),
    "compare": (
        "<b>Filter Compare &amp; Measured Touchstone Overlay (.s2p / .s1p)</b><br>"
        "• <b>Pin Compare</b>: freezes the current design as a dashed reference overlay across Bode, "
        "Smith, Polar, and Time charts.<br>"
        "• <b>Import Touchstone</b>: overlays measured VNA <code>.s2p</code>/<code>.s1p</code> files "
        "with automatic passivity (<code>σ_max(S)</code>) and reciprocity checks."
    ),
    "span": (
        "<b>Chart Frequency Span</b><br>"
        "When <b>Auto Span</b> is checked, frequency limits fit automatically around the filter band. "
        "Uncheck it to set exact <b>Min</b> and <b>Max</b> sweep limits with inline SI units."
    ),
    "tf": (
        "<b>Transfer Function H(s) / H(z) &amp; Pole-Zero Table</b><br>"
        "Shows symbolic numerator/denominator polynomials, gain, and the complete pole/zero table "
        "(frequency, Q factor, and |z| radius). Click <b>Copy TF</b> to copy to clipboard."
    ),
    "active_topo": (
        "<b>Active 2nd-Order Biquad Architecture</b><br>"
        "Choose <b>Sallen-Key / Auto</b>, <b>MFB (Inverting)</b>, <b>Tow-Thomas (3 OA)</b>, "
        "<b>Akerberg-Mossberg (3 OA)</b>, or <b>State-Variable SVF (3 OA)</b>, with independent "
        "resistor (Res E-Ser) and capacitor (Cap E-Ser) E-series snapping."
    ),
    "notches": (
        "<b>User Transmission Zeros (Tx Zeros)</b><br>"
        "Cascades extra biquad notch sections onto any active filter at comma-separated frequencies "
        "(e.g., <code>60 Hz, 180 Hz</code>) using the specified <b>Notch Q</b>."
    ),
    "r0": (
        "<b>Source Impedance R_S</b>: generator / input termination impedance for passive LC ladders "
        "(selectable <b>mΩ, Ω, kΩ, MΩ</b> — typically 50 Ω RF, 75 Ω video, 600 Ω audio, or kΩ high-Z). "
        "When <b>Load R_L (= R_S)</b> is switched ON, changing R_S automatically keeps R_L equal to R_S."
    ),
    "r_load": (
        "<b>Load Impedance R_L</b>: output termination impedance for doubly-terminated passive LC ladders. "
        "Toggle <b>= R_S</b> ON (default) to follow Source R_S automatically, or switch it OFF to synthesize "
        "exact unequal-termination ladders (<b>R_S ≠ R_L</b>) across all-pole Darlington, Elliptic / Chebyshev-II "
        "zero-shifting, and zero-loss Coupled-Resonator Bandpass topologies."
    ),
    "ql": (
        "<b>Inductor Quality Factor Q_L</b>: models finite coil winding/core loss. "
        "Rounds passband corners and raises stopband notch floors."
    ),
    "qc": (
        "<b>Capacitor Quality Factor Q_C</b>: models finite dielectric dissipation factor (tan δ = 1/Q_C)."
    ),
    "q_const": (
        "<b>Constant-Q RF Model</b>: when checked, uses frequency-dependent R_L(ω)=ωL/Q_L and "
        "G_C(ω)=ωC/Q_C across the sweep. Uncheck for fixed-f0 linear-AC SPICE ESR."
    ),
    "eseries_l": (
        "<b>Inductor E-Series</b>: snap synthesized inductor values to IEC 60063 standard decades "
        "(E6–E96) independently of capacitors."
    ),
    "eseries_c": (
        "<b>Capacitor E-Series</b>: snap synthesized capacitor values to IEC 60063 standard decades "
        "(E6–E96) independently of inductors."
    ),
    "cap_nf": (
        "<b>Active Base Capacitance</b>: anchor capacitor value used to size resistors in "
        "Sallen-Key, MFB, and Notch op-amp stages (selectable <b>pF, nF, µF, mF</b>)."
    ),
    "preset": (
        "<b>Grouped Presets</b>: load from built-in RF, Active, IIR, and FIR designs grouped "
        "by domain/type, click <b>+</b> to save your current configuration as a custom preset (marked ★), "
        "or click <b>−</b> (or <b>File → Manage Custom Presets…</b>) to remove user-added presets. "
        "Built-in presets are protected and always kept."
    ),
    "layout": (
        "<b>Workbench Layout &amp; IDE Panes</b>: switch between Split (Circuit | Charts), Stack "
        "(Circuit / Charts), Circuit Full, or Charts Full. Use the Left Sidebar (<b>Ctrl/Cmd+B</b>) "
        "and Right Context Help (<b>Shift+F1</b>) toolbar buttons to toggle sidebars."
    ),
    "theme": (
        "<b>Visual Theme &amp; Color Schemes</b>: switch between Dark, Dark Gray, Light, and "
        "Light Gray base themes, pick from 8 calibrated Color Schemes (including muted non-vivid "
        "blues and studio neutrals), or fine-tune custom Accent / Primary / Secondary text colors "
        "in <b>Settings → Appearance</b>."
    ),
    "bode_view": (
        "<b>Interactive Charts, Zoom, Pin Points &amp; Export</b>: switch Bode between stacked All "
        "or full-pane Magnitude / Phase / Group Delay, and switch Time &amp; Ringing between stacked "
        "All or full-pane Step / Impulse. Scroll or use <b>− / + / Fit</b> to zoom, "
        "drag to pan, double-click (or press <b>R</b>) to reset, <b>click any trace</b> to pin/unpin "
        "annotated measurement markers (right-click or <b>Esc</b> clears), use <b>Export ▾</b> to save "
        "PNG/SVG/CSV or copy to clipboard, and click <b>Detach</b> for a separate multi-monitor chart window."
    ),
    "edit_parts": (
        "<b>Interactive Schematic &amp; BOM Editing</b>: click any inductor, capacitor, resistor, "
        "or active stage directly on the schematic — or double-click any BOM row — to edit its "
        "exact SI value, E-series snap, or Q factor with live Left Panel, BOM, and plot updates."
    ),
    "project": (
        "<b>Project Workspaces (.fbench.json)</b>: save and restore complete workbench sessions "
        "(specs, real-world parts, layout, theme, sidebars, and Bode mode) or reset with New."
    ),
    "logs": (
        "<b>App Logs &amp; CLI Output</b>: shows timestamped synthesis reports, verification metrics, "
        "component edits, Monte Carlo results, and the exact reproducible <code>filterbench</code> CLI command."
    ),
    "batch": (
        "<b>Batch CLI &amp; Production Mode</b>: run FilterBench headlessly across hundreds of filter "
        "specs using shell <code>xargs -P</code> or Python <code>ProcessPoolExecutor</code> with "
        "<code>MPLBACKEND=Agg</code>, <code>OMP_NUM_THREADS=1</code>, and <code>--no-plot-file</code>, "
        "enforcing ABCD, passivity, Monte Carlo, and MNA SPICE quality gates. "
        "See <b>Docs → Batch &amp; Production</b> and <code>docs/BATCH_AND_PRODUCTION.md</code>."
    ),
    "export": (
        "<b>SPICE Netlist Export (simulation-verified)</b><br>"
        "Exports a linear-AC SPICE netlist (.cir) compatible with ngspice/LTspice "
        "and verifies it by re-parsing and simulating through FilterBench's built-in "
        "MNA AC solver before shipping. All GUI exports automatically include a "
        "<code>YYYYMMDD_HHMMSS</code> date/time stamp in the default filename.<br><br>"
        "<b>Active cascade model disclosures:</b><br>"
        "• Ideal op-amps are emitted as VCVS (E sources); inverting gain blocks as G+E pairs.<br>"
        "• Passive 1st-order RC/CR stages are isolated by unity buffers (E=1).<br>"
        "• MFB band-pass sections export as their mathematically identical 3-op-amp "
        "Tow-Thomas equivalent block.<br>"
        "• Passive LC exports include explicit inductor R_s and capacitor ESR loss resistors."
    ),
    "ringing": (
        "<b>Filter Ringing (Impulse Response)</b><br>"
        "Filter ringing is the filter's damped oscillatory response <code>h(t)</code> to a unit "
        "impulse signal. Open the <b>Time &amp; Ringing</b> chart tab to view the impulse waveform, "
        "±2% settling band, 1st ringing lobe (% of peak), linear-phase FIR pre-ringing, ringing "
        "frequency <code>f_ring</code>, and 2% settling time.<br><br>"
        "• <b>Gaussian / 1st-order RC</b>: 0% ringing (aperiodic).<br>"
        "• <b>Bessel</b>: minimal ringing (&lt; 3%), flat group delay.<br>"
        "• <b>Butterworth</b>: moderate ringing (~15–20%).<br>"
        "• <b>Chebyshev / Elliptic</b>: strong ringing traded for sharp stopband roll-off."
    ),
    "ai_copilot": (
        "<b>AI Copilot &amp; MCP Connector</b><br>"
        "Use the right-sidebar <b>AI Copilot</b> tab (or <code>Ctrl/Cmd+Shift+A</code>) to "
        "design, sweep, optimize, run Monte Carlo yield analysis, match impedances, equalize "
        "group delay, and export verified Touchstone/SPICE files via any OpenAI-compatible "
        "model (Ollama, LM Studio, OpenRouter, OpenAI, DeepSeek, Z.AI).<br><br>"
        "• <b>Bring Your Own Model</b>: FilterBench bundles no hosted AI models — add your "
        "URL/API key in <b>Settings → AI Copilot &amp; MCP Connector</b>.<br>"
        "• <b>External AI Harnesses</b>: Connect OpenCode, Claude Code, Claude Desktop, "
        "Codex CLI, Antigravity, or Cursor in one click via <code>filterbench mcp</code>."
    ),
}

HELP_TITLES: dict[str, str] = {
    "domain": "Filter Domain",
    "approx": "Approximation Family",
    "type": "Response Type",
    "order": "Filter Order (N)",
    "asym": "Asymmetrical Cascade",
    "order_hi": "HP-Leg Order",
    "cutoff": "Cutoff / Lower Edge",
    "cutoff2": "Upper Band Edge",
    "rp": "Passband Ripple (Rp)",
    "rs": "Stopband Attenuation (Rs)",
    "fstop": "Stopband Edge (f_stop)",
    "fs": "Sample Rate (f_s)",
    "method": "IIR s-to-z Transform",
    "taps": "FIR Tap Count",
    "window": "FIR Window",
    "beta": "Kaiser β Parameter",
    "analog_mode": "Analog Circuit Topology",
    "balanced": "Balanced Differential Mode",
    "coupled_l": "Coupled-Resonator Inductance",
    "parasitics": "Parasitic SRF / DCR / ESL",
    "discrete_fit": "Discrete Fit Optimizer",
    "seq_zeros": "Sequence Zeros Optimizer",
    "lc_transforms": "LC Circuit Transforms",
    "monte_carlo": "Monte Carlo & Sensitivity",
    "imatch": "Impedance Matching (L/Pi/T)",
    "delay_eq": "Delay Equalizer (All-Pass)",
    "bom_variants": "Schematic & BOM Variants",
    "compare": "Compare & Touchstone Overlay",
    "span": "Chart Frequency Span",
    "tf": "Transfer Function H(s)/H(z)",
    "active_topo": "Active Biquad Architecture",
    "notches": "User Transmission Zeros",
    "r0": "Source Impedance (R_S)",
    "r_load": "Load Impedance (R_L)",
    "ql": "Inductor Q_L",
    "qc": "Capacitor Q_C",
    "q_const": "Loss Model (Constant-Q vs ESR)",
    "eseries_l": "Inductor E-Series",
    "eseries_c": "Capacitor E-Series",
    "cap_nf": "Active Base Capacitor",
    "preset": "Grouped Presets",
    "layout": "IDE Layout & Panes",
    "theme": "Color Themes",
    "bode_view": "Full-Pane Bode View",
    "edit_parts": "Schematic & BOM Editing",
    "project": "Project Workspace",
    "logs": "App Logs & CLI Sync",
    "batch": "Batch CLI & Production",
    "export": "Verified SPICE & Exports",
    "ringing": "Filter Ringing (Impulse)",
    "ai_copilot": "AI Copilot & MCP",
}

HELP_DOCS_TAB: dict[str, str] = {
    "domain": "overview",
    "approx": "math",
    "type": "math",
    "order": "math",
    "asym": "math",
    "order_hi": "math",
    "cutoff": "overview",
    "cutoff2": "overview",
    "rp": "math",
    "rs": "math",
    "fstop": "math",
    "fs": "overview",
    "method": "cli_exports",
    "taps": "examples",
    "window": "examples",
    "beta": "examples",
    "analog_mode": "math",
    "balanced": "realworld",
    "coupled_l": "math",
    "parasitics": "realworld",
    "discrete_fit": "tools",
    "seq_zeros": "tools",
    "lc_transforms": "tools",
    "monte_carlo": "tools",
    "imatch": "tools",
    "delay_eq": "tools",
    "bom_variants": "realworld",
    "compare": "realworld",
    "span": "realworld",
    "tf": "overview",
    "active_topo": "math",
    "notches": "math",
    "r0": "realworld",
    "r_load": "realworld",
    "ql": "realworld",
    "qc": "realworld",
    "q_const": "realworld",
    "eseries_l": "realworld",
    "eseries_c": "realworld",
    "cap_nf": "math",
    "preset": "examples",
    "layout": "overview",
    "theme": "overview",
    "bode_view": "realworld",
    "edit_parts": "realworld",
    "project": "overview",
    "logs": "cli_exports",
    "batch": "batch",
    "export": "cli_exports",
    "ringing": "realworld",
    "ai_copilot": "cli_exports",
}

CHART_DESC = {
    "bode": (
        "S21 / |H(f)| transmission, S11 return loss, ideal Base overlay, and derived synthesis markers. "
        "Scroll to zoom · Drag to pan · Click to pin point · Double-click to reset."
    ),
    "smith": (
        "Smith chart of input reflection coefficient S11 (normalized to R0) with constant-r/x arcs. "
        "Scroll to zoom · Drag to pan · Click to pin point · Double-click to reset."
    ),
    "polar": (
        "Polar trajectory of H(jω): radius = |H(jω)|, angle = phase. "
        "Scroll to zoom · Click to pin point · Double-click to reset."
    ),
    "pz": (
        "s-plane (analog, ωc circle) or z-plane (digital IIR, unit circle) pole-zero map, or FIR taps. "
        "Scroll to zoom · Drag to pan · Click to pin point · Double-click to reset."
    ),
    "time": (
        "Unit step (overshoot, 10–90% rise time) and Impulse / Filter Ringing response. "
        "Scroll to zoom · Drag to pan · Click to pin point · Double-click to reset."
    ),
}

_BOM_HEADERS_EN: tuple[str, ...] = (
    "RefDes", "Element", "Value", "Q / Loss", "Resonance", "Qty", "Ideal", "Δ / Status"
)


def _format_log_count(n: int, lang: str) -> str:
    if lang == "ru":
        mod100 = n % 100
        mod10 = n % 10
        if 11 <= mod100 <= 14:
            noun = "записей"
        elif mod10 == 1:
            noun = "запись"
        elif 2 <= mod10 <= 4:
            noun = "записи"
        else:
            noun = "записей"
        return f"{n} {noun}"
    noun = "entry" if n == 1 else "entries"
    return f"{n} {noun}"


_APPROX_CHART_EN: dict[str, str] = {
    "butterworth": "Butterworth",
    "chebyshev1": "Chebyshev I",
    "chebyshev2": "Chebyshev II",
    "elliptic": "Elliptic",
    "bessel": "Bessel",
    "gaussian": "Gaussian",
    "legendre": "Legendre",
}

_APPROX_CHART_RU: dict[str, str] = {
    "butterworth": "Баттерворт",
    "chebyshev1": "Чебышёв I",
    "chebyshev2": "Чебышёв II",
    "elliptic": "Эллиптич.",
    "bessel": "Бессель",
    "gaussian": "Гаусс",
    "legendre": "Лежандр",
}

_APPROX_SUMMARY_RU: dict[str, str] = {
    "butterworth": "Баттерворт",
    "chebyshev1": "Чебышёв I",
    "chebyshev2": "Чебышёв II",
    "elliptic": "Эллиптический",
    "bessel": "Бессель",
    "gaussian": "Гауссов",
    "legendre": "Лежандр",
}

_FTYPE_CHART_EN: dict[str, str] = {
    "lowpass": "Lowpass",
    "highpass": "Highpass",
    "bandpass": "BP",
    "bandstop": "BS",
}

_FTYPE_CHART_RU: dict[str, str] = {
    "lowpass": "ФНЧ",
    "highpass": "ФВЧ",
    "bandpass": "ПФ",
    "bandstop": "РФ",
}

_IIR_METHOD_RU: dict[str, str] = {
    "bilinear": "билинейн., предыскаж.",
    "impulse-invariant": "инвар. ИХ",
    "impulse_invariant": "инвар. ИХ",
    "step-invariant": "инвар. ПХ (ZOH)",
    "step_invariant": "инвар. ПХ (ZOH)",
    "matched-z": "matched-z",
    "matched_z": "matched-z",
}


def _format_freq_range(f1: float, f2: float) -> str:
    """Compact SI frequency range — e.g. ``37.6–55.4 MHz`` when both share a unit."""
    s1 = format_si(f1, "Hz")
    s2 = format_si(f2, "Hz")
    p1 = s1.rsplit(" ", 1)
    p2 = s2.rsplit(" ", 1)
    if len(p1) == 2 and len(p2) == 2 and p1[1] == p2[1]:
        return f"{p1[0]}–{p2[0]} {p2[1]}"
    return f"{s1}–{s2}"


def _build_analog_freq_grid(
    proto,
    spec: FilterSpec,
    *,
    custom_span: tuple[float, float] | None = None,
    log_freq: bool = True,
    is_lc_s_params: bool = False,
    n_base: int = 1400,
    extra_notches: list[float] | None = None,
) -> np.ndarray:
    """Build a dense analog frequency sweep with exact cutoff & transmission-zero anchors.

    Prevents coarse-grid aliasing on steep high-order filters (e.g. N=15 Chebyshev-I)
    and narrow active/elliptic notches while keeping adjacent sample spacing wide
    enough (>= 3e-4 relative) for clean finite-difference group delay.
    """
    anchors: list[float] = []
    if spec.cutoff_hz and math.isfinite(spec.cutoff_hz) and spec.cutoff_hz > 0.0:
        anchors.append(float(spec.cutoff_hz))
    if (
        spec.is_band
        and spec.cutoff2_hz
        and math.isfinite(spec.cutoff2_hz)
        and spec.cutoff2_hz > 0.0
    ):
        anchors.append(float(spec.cutoff2_hz))

    notch_hz: list[float] = []
    if extra_notches:
        for f0 in extra_notches:
            if f0 and math.isfinite(f0) and f0 > 0.0:
                notch_hz.append(float(f0))
    if proto is not None and len(proto.zeros):
        for z in proto.zeros:
            if abs(z.real) < 1e-4 * max(1.0, abs(z.imag)) and z.imag > 0.0:
                notch_hz.append(float(z.imag / (2.0 * math.pi)))

    if custom_span is not None:
        f_lo, f_hi = float(custom_span[0]), float(custom_span[1])
    elif is_lc_s_params:
        if spec.is_band and spec.cutoff2_hz:
            f_lo = float(spec.cutoff_hz) / 4.0
            f_hi = float(spec.cutoff2_hz) * 4.0
        else:
            f_lo = float(spec.cutoff_hz) / 12.0
            f_hi = float(spec.cutoff_hz) * 10.0
    else:
        if spec.is_band and spec.cutoff2_hz:
            f_lo = float(spec.cutoff_hz) / 8.0
            f_hi = float(spec.cutoff2_hz) * 8.0
        else:
            f_lo = float(spec.cutoff_hz) / 15.0
            f_hi = float(spec.cutoff_hz) * 15.0
        if notch_hz:
            f_lo = min(f_lo, min(notch_hz) * 0.35)
            f_hi = max(f_hi, max(notch_hz) * 3.0)

    f_lo = max(f_lo, 1e-6)
    f_hi = max(f_hi, f_lo * 1.01)

    base = (
        np.geomspace(f_lo, f_hi, n_base)
        if log_freq
        else np.linspace(f_lo, f_hi, n_base)
    )

    injected: list[float] = []
    for fa in anchors:
        if f_lo <= fa <= f_hi:
            injected.append(fa)
            for mult in (0.992, 0.997, 0.999, 1.001, 1.003, 1.008):
                fm = fa * mult
                if f_lo < fm < f_hi:
                    injected.append(fm)
    for fn in notch_hz:
        if f_lo <= fn <= f_hi:
            injected.append(fn)
            for mult in (0.97, 0.985, 0.993, 0.997, 0.999, 1.001, 1.003, 1.007, 1.015, 1.03):
                fm = fn * mult
                if f_lo < fm < f_hi:
                    injected.append(fm)

    if not injected:
        return base

    exact_set = [f for f in (anchors + notch_hz) if f_lo <= f <= f_hi]
    kept_inj: list[float] = []
    for f in exact_set:
        if not any(abs(f - k) <= 1e-6 * max(f, k) for k in kept_inj):
            kept_inj.append(f)
    for f in sorted(injected):
        fv = float(f)
        if not any(abs(fv - k) <= 3e-4 * max(fv, k) for k in kept_inj):
            kept_inj.append(fv)
    kept_arr = np.sort(np.asarray(kept_inj, dtype=float))

    idx = np.searchsorted(kept_arr, base)
    keep_mask = np.ones(len(base), dtype=bool)
    left_ok = idx > 0
    if np.any(left_ok):
        dl = np.abs(base[left_ok] - kept_arr[idx[left_ok] - 1]) / np.maximum(base[left_ok], 1e-12)
        keep_mask[left_ok] &= dl > 3e-4
    right_ok = idx < len(kept_arr)
    if np.any(right_ok):
        dr = np.abs(base[right_ok] - kept_arr[idx[right_ok]]) / np.maximum(base[right_ok], 1e-12)
        keep_mask[right_ok] &= dr > 3e-4

    return np.sort(np.concatenate([base[keep_mask], kept_arr]))


def _format_short_chart_desc(spec: FilterSpec, lang: str) -> str:
    """Concise localized filter description suitable for Matplotlib chart titles."""
    freq_tag = (
        _format_freq_range(spec.cutoff_hz, spec.cutoff2_hz)
        if (spec.is_band and spec.cutoff2_hz)
        else format_si(spec.cutoff_hz, "Hz")
    )
    ord_tag = (
        f"N={spec.order}+{spec.order_hi}"
        if (spec.asymmetric and spec.order_hi)
        else f"N={spec.order}"
    )
    if lang == "ru":
        ap = _APPROX_CHART_RU.get(spec.approx.value, spec.approx.value.title())
        ft = _FTYPE_CHART_RU.get(spec.ftype.value, spec.ftype.value.title())
    else:
        ap = _APPROX_CHART_EN.get(spec.approx.value, spec.approx.value.title())
        ft = _FTYPE_CHART_EN.get(spec.ftype.value, spec.ftype.value.title())
    return f"{ap} {ft} {ord_tag} ({freq_tag})"


def _format_spec_summary_ru(spec: FilterSpec) -> str:
    """Readable Russian summary line for the chart summary card."""
    ap = _APPROX_SUMMARY_RU.get(spec.approx.value, spec.approx.value.title())
    if spec.asymmetric:
        base = (
            f"{ap} асим. ПФ N={spec.order}+{spec.order_hi} (каскад ФНЧ·ФВЧ) · "
            f"f = {format_si(spec.cutoff_hz, 'Hz')}–{format_si(spec.cutoff2_hz or spec.cutoff_hz, 'Hz')}"
        )
        if spec.approx is Approximation.CHEBYSHEV1:
            base += f" · Rp = {spec.rp_db:g} dB/звено"
        elif spec.approx is Approximation.CHEBYSHEV2:
            base += f" · Rs = {spec.rs_db:g} dB (край = −Rs)"
        elif spec.approx is Approximation.ELLIPTIC:
            base += f" · Rp = {spec.rp_db:g} dB/звено · Rs = {spec.rs_db:g} dB"
        return base

    ft = _FTYPE_CHART_RU.get(spec.ftype.value, spec.ftype.value.title())
    ord_str = "N=авто" if spec.order is None else f"N={spec.order}"
    if spec.is_band and spec.cutoff2_hz:
        freq_str = f"f = {_format_freq_range(spec.cutoff_hz, spec.cutoff2_hz)}"
    else:
        freq_str = f"fc = {format_si(spec.cutoff_hz, 'Hz')}"
    parts = [f"{ap} {ft} {ord_str}", freq_str]
    if spec.approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
        parts.append(f"Rp = {spec.rp_db:g} dB")
    if spec.approx is Approximation.CHEBYSHEV2:
        parts.append(f"Rs = {spec.rs_db:g} dB (на срезе)")
    elif spec.approx is Approximation.ELLIPTIC:
        if spec.fstop_hz:
            parts.append(f"Rs = {spec.rs_db:g} dB @ {format_si(spec.fstop_hz, 'Hz')}")
        else:
            parts.append(f"Rs = {spec.rs_db:g} dB")
    return " · ".join(parts)


def _format_digital_summary_ru(dig) -> str:
    """Readable Russian summary line for IIR/FIR digital filters."""
    ft = _FTYPE_CHART_RU.get(dig.ftype.value if dig.ftype else "lowpass", "ФНЧ")
    fs_str = format_si(float(dig.fs), "Hz")
    if dig.info.get("cutoff2_hz"):
        edge_str = f"полоса {format_si(float(dig.info['cutoff_hz']), 'Hz')}–{format_si(float(dig.info['cutoff2_hz']), 'Hz')}"
    else:
        edge_str = f"срез {format_si(float(dig.info.get('cutoff_hz', 0.0)), 'Hz')}"
    if dig.kind == "fir":
        return f"FIR {ft} ({dig.order} отводов, окно {dig.window}) · fs = {fs_str} · {edge_str}"
    ap = _APPROX_SUMMARY_RU.get(dig.approx.value if dig.approx else "", "IIR")
    method = dig.info.get("method", "bilinear")
    m_ru = _IIR_METHOD_RU.get(method, method)
    return f"IIR {ap} {ft} N={dig.order} · fs = {fs_str} ({m_ru}) · {edge_str}"


def _format_digital_short_ru(dig) -> str:
    """Concise Russian chart title for digital IIR/FIR filters."""
    ft = _FTYPE_CHART_RU.get(dig.ftype.value if dig.ftype else "lowpass", "ФНЧ")
    fs_str = format_si(float(dig.fs), "Hz")
    if dig.kind == "fir":
        return f"FIR {ft} ({dig.order} отв., {dig.window}, fs={fs_str})"
    ap = _APPROX_CHART_RU.get(dig.approx.value if dig.approx else "", "IIR")
    return f"IIR {ap} {ft} N={dig.order} (fs={fs_str})"


def default_documents_dir() -> Path:
    """Return the user's Documents folder (e.g. ``~/Documents``), falling back to ``~``."""
    loc = QStandardPaths.writableLocation(QStandardPaths.DocumentsLocation)
    if loc:
        p = Path(loc)
        if p.exists() and p.is_dir():
            return p
    fallback = Path.home() / "Documents"
    if fallback.exists() and fallback.is_dir():
        return fallback
    return Path.home()


def _default_spice_name(
    spec: FilterSpec,
    realized_order: int,
    *,
    timestamp: bool = False,
    now: datetime.datetime | None = None,
) -> str:
    """Default SPICE export filename for an analog FilterSpec."""
    if spec.asymmetric and spec.order_hi is not None:
        ord_tag = f"{spec.order}x{spec.order_hi}"
    else:
        ord_tag = str(realized_order)
    stem = f"filterbench_{spec.approx.value}_{spec.ftype.value}_{ord_tag}"
    if timestamp:
        return timestamped_filename(stem, ".cir", now=now)
    return f"{stem}.cir"


# ---------------------------------------------------------------------------
# macOS-friendly non-truncating widgets
# ---------------------------------------------------------------------------

_PRESET_ROLE_IS_USER = Qt.UserRole + 1
_PRESET_ROLE_LABEL = Qt.UserRole + 2
_PRESET_ROLE_IS_ITEM = Qt.UserRole + 3
_PRESET_ROLE_IS_LAST = Qt.UserRole + 4


def _parse_notch_freqs(text: str) -> list[float]:
    """Parse comma/semicolon-separated user notch frequencies with optional SI units."""
    raw = str(text or "").strip()
    if not raw:
        return []
    unit_mult = {
        "": 1.0,
        "hz": 1.0,
        "mhz": 1e6,
        "khz": 1e3,
        "k": 1e3,
        "m": 1e6,
        "ghz": 1e9,
        "g": 1e9,
    }
    out: list[float] = []
    for tok in re.split(r"[,;]+", raw):
        s = tok.strip()
        if not s:
            continue
        m = re.fullmatch(r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([a-zA-Z]*)", s)
        if not m:
            raise ValueError(f"Invalid notch frequency {s!r} (examples: '60 Hz', '5 kHz', '10.7 MHz')")
        val = float(m.group(1))
        unit = m.group(2)
        if unit == "mHz":
            mult = 1e-3
        elif unit.lower() in unit_mult:
            mult = unit_mult[unit.lower()]
        else:
            raise ValueError(f"Unknown frequency unit {unit!r} in {s!r}")
        hz = val * mult
        if not (math.isfinite(hz) and hz > 0.0):
            raise ValueError(f"Notch frequency must be positive and finite (got {s!r})")
        out.append(hz)
    return out


def available_analog_topologies(
    approx: Approximation,
    ftype: FilterType,
    *,
    asymmetric: bool = False,
) -> list[tuple[str, str]]:
    """Return valid ``(label, mode_key)`` analog topologies for ``(approx, ftype, asymmetric)``.

    Dynamic topology list so only physically realizable, supported topologies
    appear for the active Approximation × Band Class.
    """
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    is_hp = ftype is FilterType.HIGHPASS
    if asymmetric and ftype is FilterType.BANDPASS:
        return [("Active Op-Amp Cascade", "active")]

    if approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2):
        if is_band:
            return [
                ("Classical LC (Shunt-1st π)", "lc_pi"),
                ("Classical LC (Series-1st T)", "lc_t"),
                ("Active Op-Amp Cascade", "active"),
            ]
        if is_hp:
            return [
                ("LC — Min Inductor (T)", "lc_t"),
                ("LC — Min Capacitor (π)", "lc_pi"),
                ("Active Op-Amp Cascade", "active"),
            ]
        return [
            ("LC — Min Inductor (π)", "lc_pi"),
            ("LC — Min Capacitor (T)", "lc_t"),
            ("Active Op-Amp Cascade", "active"),
        ]

    # All-pole families (Butterworth, Chebyshev-I, Bessel, Gaussian, Legendre)
    if ftype is FilterType.BANDPASS:
        lc_opts = [
            ("Classical LC (Shunt-1st π)", "lc_pi"),
            ("Classical LC (Series-1st T)", "lc_t"),
            ("Coupled — Shunt C", "lc_coupled_shunt_c"),
            ("Coupled — Series C", "lc_coupled_series_c"),
            ("Equal Inductors (BP)", "lc_equal_l"),
        ]
    elif is_band:
        lc_opts = [
            ("Classical LC (Shunt-1st π)", "lc_pi"),
            ("Classical LC (Series-1st T)", "lc_t"),
        ]
    elif is_hp:
        lc_opts = [
            ("LC — Min Inductor (T)", "lc_t"),
            ("LC — Min Capacitor (π)", "lc_pi"),
        ]
    else:
        lc_opts = [
            ("LC — Min Inductor (π)", "lc_pi"),
            ("LC — Min Capacitor (T)", "lc_t"),
        ]
    return [
        *lc_opts,
        ("Singly-Term LC (Load)", "st_load"),
        ("Singly-Term LC (Source)", "st_source"),
        ("Singly-Term LC (Current)", "st_current"),
        ("Active Op-Amp Cascade", "active"),
    ]


@dataclass(frozen=True)
class OrderConstraint:
    """Valid integer range and parity rule for a spinbox (Filter Order N or FIR Taps)."""

    minimum: int = 1
    maximum: int = 64
    parity: str | None = None  # None ("any") | "odd" | "even"
    hint_en: str = ""
    hint_ru: str = ""

    def allows(self, value: int) -> bool:
        if value < self.minimum or value > self.maximum:
            return False
        if self.parity == "odd":
            return value % 2 == 1
        if self.parity == "even":
            return value % 2 == 0
        return True

    def nearest(self, value: int, *, prefer_up: bool = True) -> int:
        clamped = max(self.minimum, min(self.maximum, int(value)))
        if self.allows(clamped):
            return clamped
        up = clamped + 1
        down = clamped - 1
        up_ok = self.allows(up)
        down_ok = self.allows(down)
        if prefer_up:
            if up_ok:
                return up
            if down_ok:
                return down
        else:
            if down_ok:
                return down
            if up_ok:
                return up
        # Fallback scan (defensive if min/max itself has opposite parity)
        for delta in range(1, max(1, self.maximum - self.minimum + 2)):
            for cand in ((clamped + delta, clamped - delta) if prefer_up else (clamped - delta, clamped + delta)):
                if self.allows(cand):
                    return cand
        return self.minimum

    def ceil_valid(self, value: int) -> int | None:
        """Smallest allowed integer >= ``value``, or ``None`` if above ``maximum``."""
        start = max(self.minimum, int(value))
        for cand in range(start, self.maximum + 1):
            if self.allows(cand):
                return cand
        return None

    def next_valid(self, current: int, direction: int) -> int | None:
        """Next strictly greater (direction > 0) or smaller (direction < 0) allowed integer."""
        if direction > 0:
            start = max(self.minimum, int(current) + 1)
            for cand in range(start, self.maximum + 1):
                if self.allows(cand):
                    return cand
            return None
        if direction < 0:
            start = min(self.maximum, int(current) - 1)
            for cand in range(start, self.minimum - 1, -1):
                if self.allows(cand):
                    return cand
            return None
        return current if self.allows(current) else None

    def step(self, current: int, steps: int) -> int:
        """Advance ``steps`` valid increments from ``current``."""
        if steps == 0:
            return self.nearest(current)
        direction = 1 if steps > 0 else -1
        val = int(current)
        for _ in range(abs(steps)):
            nxt = self.next_valid(val, direction)
            if nxt is None:
                return self.nearest(val, prefer_up=(direction > 0))
            val = nxt
        return val

    def hint(self, language: str = "en") -> str:
        return self.hint_ru if language == "ru" else self.hint_en


def allowed_order_constraint(
    domain: str,
    approx: Approximation,
    ftype: FilterType,
    analog_mode: str | None,
    *,
    asymmetric: bool = False,
) -> OrderConstraint:
    """Return the realizable Order (N) constraint for the active spec & topology."""
    if domain != "analog" or asymmetric or analog_mode == "active" or not analog_mode:
        return OrderConstraint(1, 64)

    mode = str(analog_mode)
    if mode in ("lc_pi", "lc_t"):
        if approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2):
            return OrderConstraint(
                3,
                11,
                parity="odd",
                hint_en="Odd N = 3..11 for passive LC (switch Topology to Active Op-Amp for even or higher N)",
                hint_ru="Нечётный N = 3..11 для пассивного LC (для чётных или больших N выберите «Активный каскад на ОУ»)",
            )
        if approx is Approximation.BESSEL:
            return OrderConstraint(
                1,
                11,
                hint_en="N = 1..11 for doubly-terminated Bessel LC (switch to Active Op-Amp or Singly-Term LC for higher N)",
                hint_ru="N = 1..11 для классического LC Бесселя (для больших N выберите ОУ или односторонний LC)",
            )
        if approx is Approximation.GAUSSIAN:
            return OrderConstraint(
                1,
                10,
                hint_en="N = 1..10 for doubly-terminated Gaussian LC (switch to Active Op-Amp or Singly-Term LC for higher N)",
                hint_ru="N = 1..10 для классического LC Гаусса (для больших N выберите ОУ или односторонний LC)",
            )
        if approx is Approximation.LEGENDRE:
            return OrderConstraint(
                1,
                14,
                hint_en="N = 1..14 for doubly-terminated Legendre LC (switch to Active Op-Amp or Singly-Term LC for higher N)",
                hint_ru="N = 1..14 для классического LC Лежандра (для больших N выберите ОУ или односторонний LC)",
            )
        return OrderConstraint(1, 64)

    if mode in ("lc_coupled_shunt_c", "lc_coupled_series_c", "lc_equal_l"):
        if approx is Approximation.BESSEL:
            return OrderConstraint(
                2,
                11,
                hint_en="N = 2..11 for coupled / equal-L Bessel bandpass",
                hint_ru="N = 2..11 для ПФ Бесселя со связ. резонаторами / равными L",
            )
        if approx is Approximation.GAUSSIAN:
            return OrderConstraint(
                2,
                10,
                hint_en="N = 2..10 for coupled / equal-L Gaussian bandpass",
                hint_ru="N = 2..10 для ПФ Гаусса со связ. резонаторами / равными L",
            )
        if approx is Approximation.LEGENDRE:
            return OrderConstraint(
                2,
                14,
                hint_en="N = 2..14 for coupled / equal-L Legendre bandpass",
                hint_ru="N = 2..14 для ПФ Лежандра со связ. резонаторами / равными L",
            )
        return OrderConstraint(
            2,
            64,
            hint_en="N ≥ 2 required for coupled-resonator / equal-L bandpass",
            hint_ru="Для связанных резонаторов / равных L требуется N ≥ 2",
        )

    if mode.startswith("st_"):
        if approx is Approximation.CHEBYSHEV1:
            return OrderConstraint(
                1,
                33,
                parity="odd",
                hint_en="Odd N = 1..33 for singly-terminated Chebyshev I (DC theorem; use classical LC or Active for even N)",
                hint_ru="Нечётный N = 1..33 для одностороннего LC Чебышёва I (теорема по DC; для чётных N выберите LC или ОУ)",
            )
        if approx is Approximation.BESSEL:
            return OrderConstraint(
                1,
                26,
                hint_en="N = 1..26 for singly-terminated Bessel LC",
                hint_ru="N = 1..26 для одностороннего LC Бесселя",
            )
        if approx is Approximation.GAUSSIAN:
            return OrderConstraint(
                1,
                25,
                hint_en="N = 1..25 for singly-terminated Gaussian LC",
                hint_ru="N = 1..25 для одностороннего LC Гаусса",
            )
        if approx is Approximation.LEGENDRE:
            return OrderConstraint(
                1,
                25,
                hint_en="N = 1..25 for singly-terminated Legendre LC",
                hint_ru="N = 1..25 для одностороннего LC Лежандра",
            )
        return OrderConstraint(1, 64)

    return OrderConstraint(1, 64)


def allowed_fir_taps_constraint(ftype: FilterType) -> OrderConstraint:
    """Return the realizable FIR tap-count constraint for ``ftype``."""
    if ftype in (FilterType.HIGHPASS, FilterType.BANDSTOP):
        return OrderConstraint(
            3,
            2001,
            parity="odd",
            hint_en="Odd tap count (3..2001) required for Highpass / Bandstop FIR",
            hint_ru="Для ФВЧ и РФ FIR требуется нечётное число отводов (3..2001)",
        )
    return OrderConstraint(3, 2001)


class _PresetItemDelegate(QStyledItemDelegate):
    """Aligns all preset names vertically in the popup and shifts custom ★ to the right."""

    def __init__(self, parent: QWidget | None = None, palette: dict[str, Any] | None = None):
        super().__init__(parent)
        self._pal: dict[str, Any] = palette or DARK_PALETTE

    def set_palette(self, palette: dict[str, Any]) -> None:
        self._pal = palette

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index) -> None:
        is_item = bool(index.data(_PRESET_ROLE_IS_ITEM))
        is_user = bool(index.data(_PRESET_ROLE_IS_USER))
        is_last = bool(index.data(_PRESET_ROLE_IS_LAST))
        if not is_item:
            super().paint(painter, option, index)
            return

        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        clean_label = str(index.data(_PRESET_ROLE_LABEL) or opt.text)
        # Render every preset item (built-in AND custom) at the exact same popup indent
        opt.text = f"   {clean_label}"
        style = opt.widget.style() if opt.widget is not None else QApplication.style()
        style.drawControl(QStyle.CE_ItemViewItem, opt, painter, opt.widget)

        selected = bool(opt.state & (QStyle.State_Selected | QStyle.State_MouseOver))
        if is_last:
            # Subtle checkmark in the reserved left gutter for the last applied preset
            painter.save()
            chk_color = (
                QColor("#FFFFFF")
                if selected
                else QColor(self._pal.get("accent", "#0A84FF"))
            )
            chk_font = QFont(opt.font)
            chk_font.setBold(True)
            painter.setPen(chk_color)
            painter.setFont(chk_font)
            chk_rect = opt.rect.adjusted(6, 0, 0, 0)
            painter.drawText(chk_rect, Qt.AlignLeft | Qt.AlignVCenter, "✓")
            painter.restore()

        if is_user:
            # Paint the favorite star cleanly shifted to the right edge of the row
            painter.save()
            star_color = (
                QColor("#FFFFFF")
                if selected
                else QColor("#FF9F0A" if self._pal.get("is_dark", True) else "#D97706")
            )
            painter.setPen(star_color)
            painter.setFont(opt.font)
            star_rect = opt.rect.adjusted(0, 0, -12, 0)
            painter.drawText(star_rect, Qt.AlignRight | Qt.AlignVCenter, "★")
            painter.restore()


class _AutoPopupComboBox(CleanComboBox):
    """CleanComboBox that expands across form columns and never clips its popup items."""

    def __init__(self, parent: QWidget | None = None, *, min_chars: int = 8):
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.setMinimumContentsLength(min_chars)
        self.setMinimumWidth(110)

    def required_popup_width(self) -> int:
        fm = QFontMetrics(self.view().font())
        max_w = 0
        for i in range(self.count()):
            max_w = max(max_w, fm.horizontalAdvance(self.itemText(i)))
        return max(self.width(), max_w + 56)


class _PresetComboBox(_AutoPopupComboBox):
    """Preset combobox that positions the popup cursor & scroll directly on the last applied preset."""

    def __init__(self, parent: QWidget | None = None, *, min_chars: int = 24):
        super().__init__(parent, min_chars=min_chars)
        self._last_applied_key: str | None = None

    def last_applied_key(self) -> str | None:
        return self._last_applied_key

    def set_last_applied_key(self, key: str | None) -> None:
        self._last_applied_key = str(key) if key else None
        model = self.model()
        if model is None:
            return
        for row in range(model.rowCount()):
            idx = model.index(row, self.modelColumn(), self.rootModelIndex())
            row_key = idx.data(Qt.UserRole)
            is_last = bool(self._last_applied_key and row_key == self._last_applied_key)
            model.setData(idx, is_last, _PRESET_ROLE_IS_LAST)

    def _target_popup_row(self) -> int:
        cur = self.currentIndex()
        if cur > 0 and self.itemData(cur) is not None:
            return cur
        if self._last_applied_key is not None:
            idx = self.findData(self._last_applied_key)
            if idx >= 0:
                return idx
        return cur

    def _focus_popup_on_target(self) -> None:
        view = self.view()
        model = self.model()
        if view is None or model is None:
            return
        row = self._target_popup_row()
        if row < 0 or row >= model.rowCount():
            return
        midx = model.index(row, self.modelColumn(), self.rootModelIndex())
        if not midx.isValid():
            return
        view.setCurrentIndex(midx)
        sel = view.selectionModel()
        if sel is not None:
            sel.setCurrentIndex(
                midx,
                QItemSelectionModel.ClearAndSelect | QItemSelectionModel.Rows,
            )
        view.scrollTo(midx, QAbstractItemView.PositionAtCenter)

    def showPopup(self) -> None:
        super().showPopup()
        self._focus_popup_on_target()
        QTimer.singleShot(
            0,
            lambda: self._focus_popup_on_target() if self.view().isVisible() else None,
        )


class _CleanDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox with dot/comma decimal input, trimmed trailing zeros, and scroll-wheel guard."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(78)

    def commit_pending_edit(self) -> None:
        """Commit/snap uncommitted typed text without overriding programmatic ``setValue``."""
        le = self.lineEdit()
        if le is not None and le.text().strip() != str(self.value()):
            self.interpretText()

    def wheelEvent(self, event) -> None:
        event.ignore()

    def validate(self, text: str, pos: int):
        # Accept both '.' and ',' decimal separators (e.g. RU/EU keyboard layouts)
        return super().validate(text.replace(",", "."), pos)

    def valueFromText(self, text: str) -> float:
        return super().valueFromText(text.replace(",", "."))

    def textFromValue(self, value: float) -> str:
        text = f"{value:.{self.decimals()}f}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text


class _FilteredIntSpinBox(QSpinBox):
    """QSpinBox enforcing dynamic range & parity constraints on stepping and user editing."""

    valueSnapped = Signal(int, int)

    def __init__(self, parent: QWidget | None = None):
        self._constraint: OrderConstraint = OrderConstraint(1, 64)
        super().__init__(parent)
        self.setLocale(QLocale.c())
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMinimumWidth(78)
        self.setRange(1, 64)

    def constraint(self) -> OrderConstraint:
        return self._constraint

    def set_constraint(
        self,
        constraint: OrderConstraint,
        *,
        snap_current: bool = True,
    ) -> tuple[int, int] | None:
        """Apply ``constraint``; returns ``(old, new)`` if the current value was adjusted."""
        self._constraint = constraint
        old_val = int(self.value())
        step = 2 if constraint.parity in ("odd", "even") else 1
        self.blockSignals(True)
        try:
            self.setRange(constraint.minimum, constraint.maximum)
            self.setSingleStep(step)
            if snap_current:
                target = constraint.nearest(old_val)
            else:
                target = max(constraint.minimum, min(constraint.maximum, old_val))
            if self.value() != target:
                self.setValue(target)
        finally:
            self.blockSignals(False)
        return (old_val, target) if target != old_val else None

    def _active_int_for_step(self) -> int:
        le = self.lineEdit()
        if le is not None:
            txt = le.text().strip()
            if txt.isdigit():
                return int(txt)
        return int(self.value())

    def stepBy(self, steps: int) -> None:
        if steps == 0:
            return
        cur = self._active_int_for_step()
        nxt = self._constraint.step(cur, steps)
        self.setValue(nxt)
        le = self.lineEdit()
        if le is not None:
            le.setText(str(nxt))
            le.selectAll()

    def stepEnabled(self):
        cur = self._active_int_for_step()
        flags = QAbstractSpinBox.StepNone
        if self._constraint.next_valid(cur, +1) is not None:
            flags |= QAbstractSpinBox.StepUpEnabled
        if self._constraint.next_valid(cur, -1) is not None:
            flags |= QAbstractSpinBox.StepDownEnabled
        return flags

    def validate(self, text: str, pos: int):
        s = text.strip()
        if s == "":
            return (QValidator.Intermediate, text, pos)
        if not s.isdigit():
            return (QValidator.Invalid, text, pos)
        val = int(s)
        if self._constraint.allows(val):
            return (QValidator.Acceptable, text, pos)
        max_digits = max(2, len(str(self._constraint.maximum)))
        if len(s) <= max_digits:
            return (QValidator.Intermediate, text, pos)
        return (QValidator.Invalid, text, pos)

    def fixup(self, text: str) -> str:
        s = text.strip()
        raw = int(s) if s.isdigit() else int(self.value())
        snapped = self._constraint.nearest(raw)
        if snapped != raw:
            self.valueSnapped.emit(raw, snapped)
        return str(snapped)

    def commit_pending_edit(self) -> None:
        """Commit/snap uncommitted typed text without overriding programmatic ``setValue``."""
        le = self.lineEdit()
        if le is not None and le.text().strip() != str(self.value()):
            self.interpretText()

    def wheelEvent(self, event) -> None:
        event.ignore()


FREQ_UNITS: tuple[tuple[str, float], ...] = (
    ("mHz", 1e-3),
    ("Hz", 1.0),
    ("kHz", 1e3),
    ("MHz", 1e6),
    ("GHz", 1e9),
)
OHM_UNITS: tuple[tuple[str, float], ...] = (
    ("mΩ", 1e-3),
    ("Ω", 1.0),
    ("kΩ", 1e3),
    ("MΩ", 1e6),
)
# Base unit is nF so .value() / .setValue() match the canonical cap_nf parameter schema.
CAP_NF_UNITS: tuple[tuple[str, float], ...] = (
    ("pF", 1e-3),
    ("nF", 1.0),
    ("µF", 1e3),
    ("mF", 1e6),
)
IND_UNITS: tuple[tuple[str, float], ...] = (
    ("pH", 1e-12),
    ("nH", 1e-9),
    ("µH", 1e-6),
    ("mH", 1e-3),
    ("H", 1.0),
)


class _UnitSpinBox(QWidget):
    """Numeric spinbox paired with an inline SI unit selector (Hz/kHz/MHz/GHz, mΩ/Ω/kΩ/MΩ, pF/nF/µF/mF).

    - ``value()`` always returns the physical quantity in the widget's canonical
      base unit (Hz for frequencies, Ω for impedance, nF for active base cap).
    - ``setValue(base_val)`` accepts canonical base units and auto-selects the
      most readable SI unit (e.g. ``58e6`` -> ``58`` ``[MHz]``, ``48000`` -> ``48`` ``[kHz]``).
    - Changing the unit dropdown interactively multiplies the displayed number by
      the selected unit and emits ``valueChanged(base_value)``.
    - Programmatic ``set_unit(label, preserve_value=True)`` rescales the displayed
      number without changing the physical quantity.
    """

    valueChanged = Signal(float)

    def __init__(
        self,
        units: tuple[tuple[str, float], ...],
        *,
        min_base: float,
        max_base: float,
        default_base: float,
        decimals: int = 6,
        parent: QWidget | None = None,
    ):
        super().__init__(parent)
        self.setObjectName("RowWrap")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)

        self._units = list(units)
        self._min_base = float(min_base)
        self._max_base = float(max_base)
        self._internal = False
        self._last_base = float(default_base)

        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        self.spin = _CleanDoubleSpinBox(self)
        self.spin.setDecimals(decimals)
        self.spin.setStepType(QAbstractSpinBox.AdaptiveDecimalStepType)
        self.spin.setMinimumWidth(74)

        self.unit_combo = CleanComboBox(self, min_popup_width=78)
        self.unit_combo.setObjectName("UnitCombo")
        self.unit_combo.setFixedWidth(76)
        for lbl, scale in self._units:
            self.unit_combo.addItem(lbl, float(scale))

        lay.addWidget(self.spin, 1)
        lay.addWidget(self.unit_combo, 0)
        self.setFocusProxy(self.spin)

        self.spin.valueChanged.connect(self._on_spin_changed)
        self.unit_combo.currentIndexChanged.connect(self._on_unit_changed)

        self.setValue(default_base)

    def _best_unit_index(self, base_val: float) -> int:
        av = abs(base_val)
        best = 0
        for idx, (_lbl, sc) in enumerate(self._units):
            if av >= sc * (1.0 - 1e-12):
                best = idx
        return best

    def _update_spin_range(self, scale: float) -> None:
        self.spin.setRange(self._min_base / scale, self._max_base / scale)

    def unit(self) -> str:
        """Currently selected SI unit label (e.g. 'MHz', 'kΩ', 'nF')."""
        return str(self.unit_combo.currentText())

    def unit_scale(self) -> float:
        """Multiplier from displayed spin value to canonical base unit."""
        data = self.unit_combo.currentData()
        return float(data) if data is not None else 1.0

    def available_units(self) -> list[str]:
        """All selectable SI unit labels for this control."""
        return [lbl for lbl, _sc in self._units]

    def display_value(self) -> float:
        """Displayed numeric value in the currently selected SI unit."""
        return float(self.spin.value())

    def value(self) -> float:
        """Physical quantity in canonical base units (Hz, Ω, or nF)."""
        return float(self.spin.value()) * self.unit_scale()

    def setValue(self, base_value: float, *, auto_unit: bool = True) -> None:
        """Set physical value in canonical base units, auto-picking a clean SI unit."""
        clamped = max(self._min_base, min(self._max_base, float(base_value)))
        prev = self._last_base
        idx = self._best_unit_index(clamped) if auto_unit else self.unit_combo.currentIndex()
        scale = self._units[idx][1]
        self._internal = True
        try:
            self.unit_combo.setCurrentIndex(idx)
            self._update_spin_range(scale)
            self.spin.setValue(clamped / scale)
            self._last_base = self.value()
        finally:
            self._internal = False
        if abs(self._last_base - prev) > 1e-15 * max(1.0, abs(prev), abs(self._last_base)):
            self.valueChanged.emit(self._last_base)

    def set_unit(self, label: str, *, preserve_value: bool = False) -> bool:
        """Select a unit by label (e.g. 'MHz', 'kΩ', 'pF').

        When ``preserve_value`` is False (default, matching interactive selection),
        the displayed number is retained and multiplied by the new unit scale,
        emitting ``valueChanged``. When True, the displayed number is converted
        so the physical base value stays unchanged.
        """
        idx = self.unit_combo.findText(label)
        if idx < 0:
            return False
        if not preserve_value:
            self.unit_combo.setCurrentIndex(idx)
            return True
        raw = self.value()
        scale = self._units[idx][1]
        self._internal = True
        try:
            self.unit_combo.setCurrentIndex(idx)
            self._update_spin_range(scale)
            self.spin.setValue(raw / scale)
            self._last_base = self.value()
        finally:
            self._internal = False
        return True

    def textFromValue(self, value: float) -> str:
        """Delegate clean number formatting to the inner _CleanDoubleSpinBox."""
        return self.spin.textFromValue(value)

    def _on_spin_changed(self, _val: float) -> None:
        if self._internal:
            return
        cur = self.value()
        self._last_base = cur
        self.valueChanged.emit(cur)

    def _on_unit_changed(self, _idx: int) -> None:
        if self._internal:
            return
        disp = self.spin.value()
        scale = self.unit_scale()
        self._internal = True
        try:
            self._update_spin_range(scale)
            clamped_disp = max(self.spin.minimum(), min(self.spin.maximum(), disp))
            self.spin.setValue(clamped_disp)
            cur = self.value()
            prev = self._last_base
            self._last_base = cur
        finally:
            self._internal = False
        if abs(cur - prev) > 1e-15 * max(1.0, abs(prev), abs(cur)):
            self.valueChanged.emit(cur)


@dataclass(frozen=True)
class _ParamIssue:
    """Actionable parameter validation issue with a recommended fix."""

    field_key: str
    field_label: str
    message: str
    recommendation: str
    fix_label: str
    apply_fix: Callable[[], None]
    extra_keys: tuple[str, ...] = ()


def _nice_freq_in_range(
    val: float,
    *,
    lo: float | None = None,
    hi: float | None = None,
    avoid: float | None = None,
) -> float:
    """Round *val* to clean significant digits while staying strictly inside ``(lo, hi)``."""
    if not (math.isfinite(val) and val > 0.0):
        return 1000.0

    def _valid(cand: float) -> bool:
        if not (math.isfinite(cand) and cand > 0.0):
            return False
        if lo is not None and not (cand > lo):
            return False
        if hi is not None and not (cand < hi):
            return False
        if avoid is not None and abs(cand - avoid) <= 1e-3 * max(abs(avoid), 1.0):
            return False
        return True

    for sig in (3, 4, 5):
        cand = float(f"{val:.{sig}g}")
        if _valid(cand):
            return cand
    return val


# ---------------------------------------------------------------------------
# Detachable Multi-Monitor Charts Window
# ---------------------------------------------------------------------------

class _DetachedChartWindow(QWidget):
    """Independent top-level Charts & Analysis window for multi-monitor workflows.

    Closing this window smoothly re-docks the Charts panel back into FilterBenchWindow.
    """

    def __init__(self, owner: "FilterBenchWindow") -> None:
        super().__init__(None, Qt.Window)
        self._owner = owner
        self._closing_programmatically = False
        self.setObjectName("DetachedChartWindow")
        self.setWindowIcon(owner.windowIcon())
        self.setWindowTitle(tr("FilterBench — Charts & Analysis", owner._language))
        self.lay = QVBoxLayout(self)
        self.lay.setContentsMargins(6, 6, 6, 6)
        self.lay.setSpacing(0)

        sc_fs = QShortcut(QKeySequence("F11"), self)
        sc_fs.activated.connect(self._toggle_fullscreen)
        sc_esc = QShortcut(QKeySequence("Escape"), self)
        sc_esc.activated.connect(self._exit_fullscreen_or_clear)
        sc_synth = QShortcut(QKeySequence("Ctrl+Return"), self)
        sc_synth.activated.connect(self._owner.on_design)
        self.resize(980, 740)

    def _toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self.showFullScreen()

    def _exit_fullscreen_or_clear(self) -> None:
        if self.isFullScreen():
            self.showNormal()
        else:
            self._owner._active_chart_canvas().clear_pins()

    def closeEvent(self, event: QCloseEvent) -> None:
        if not self._closing_programmatically:
            self._owner.set_chart_detached(False)
        event.accept()


class _ChartControlBar(QFrame):
    """Single-row on-chart control bar that wraps cleanly to 2 rows only when squeezed narrow."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BodeViewBar")
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)

        self._outer = QVBoxLayout(self)
        self._outer.setContentsMargins(2, 1, 2, 1)
        self._outer.setSpacing(2)

        self._row1 = QHBoxLayout()
        self._row1.setContentsMargins(0, 0, 0, 0)
        self._row1.setSpacing(5)
        self._outer.addLayout(self._row1)

        self._row2_host = QWidget(self)
        self._row2_host.setObjectName("TransparentHost")
        self._row2 = QHBoxLayout(self._row2_host)
        self._row2.setContentsMargins(0, 0, 0, 0)
        self._row2.setSpacing(5)
        self._row2_host.setVisible(False)
        self._outer.addWidget(self._row2_host)

        self._view_widgets: list[QWidget] = []
        self._compare_widget: QWidget | None = None
        self._right_widgets: list[QWidget] = []
        self._wrapped: bool | None = None

    def set_groups(
        self,
        view_widgets: list[QWidget],
        compare_widget: QWidget,
        right_widgets: list[QWidget],
    ) -> None:
        self._view_widgets = list(view_widgets)
        self._compare_widget = compare_widget
        self._right_widgets = list(right_widgets)
        for w in (*self._view_widgets, compare_widget, *self._right_widgets):
            w.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.relayout(force=True)

    @staticmethod
    def _clear_layout(lay: QHBoxLayout) -> None:
        while lay.count():
            item = lay.takeAt(0)
            if item.widget() is None and item.spacerItem() is not None:
                del item

    def _needed_single_row_width(self) -> int:
        vis = [
            w for w in (*self._view_widgets, self._compare_widget, *self._right_widgets)
            if w is not None and not w.isHidden()
        ]
        if not vis:
            return 0
        total = 0
        for w in vis:
            w.ensurePolished()
            lay = w.layout()
            if lay is not None:
                lay.invalidate()
                lay.activate()
                lw = max(lay.sizeHint().width(), lay.minimumSize().width())
            else:
                lw = 0
            total += max(w.sizeHint().width(), w.minimumSizeHint().width(), lw)
        return total + 5 * max(0, len(vis) - 1) + 24

    def relayout(self, *, force: bool = False) -> None:
        if self._compare_widget is None:
            return
        has_view = any(not w.isHidden() for w in self._view_widgets)
        avail = self.width()
        need_wrap = has_view and avail > 100 and avail < self._needed_single_row_width()
        if not force and need_wrap == self._wrapped:
            return
        self._wrapped = need_wrap
        self._clear_layout(self._row1)
        self._clear_layout(self._row2)

        if not need_wrap:
            for w in self._view_widgets:
                w.setParent(self)
                self._row1.addWidget(w)
            self._row1.addStretch(1)
            for w in self._right_widgets:
                w.setParent(self)
                self._row1.addWidget(w)
                w.show()
            self._compare_widget.setParent(self)
            self._row1.addWidget(self._compare_widget)
            self._compare_widget.show()
            self._row2_host.setVisible(False)
        else:
            for w in self._view_widgets:
                w.setParent(self)
                self._row1.addWidget(w)
            self._row1.addStretch(1)
            self._row2_host.setVisible(True)
            self._row2.addStretch(1)
            for w in self._right_widgets:
                w.setParent(self._row2_host)
                self._row2.addWidget(w)
                w.show()
            self._compare_widget.setParent(self._row2_host)
            self._row2.addWidget(self._compare_widget)
            self._compare_widget.show()
        self._outer.invalidate()
        self._outer.activate()
        self.setFixedHeight(max(24, self._outer.sizeHint().height()))
        self.updateGeometry()
        pw = self.parentWidget()
        if pw is not None and pw.layout() is not None:
            pw.layout().activate()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self.relayout()


# ---------------------------------------------------------------------------
# Main Workbench Window
# ---------------------------------------------------------------------------

class FilterBenchWindow(QMainWindow):
    """Modern FilterBench RF & Analog/Digital Filter Design Workbench."""

    def __init__(
        self,
        *,
        user_presets_path: str | Path | None = None,
        settings_path: str | Path | None = None,
        prompt_on_close: bool | None = None,
    ):
        super().__init__()
        install_global_popup_polish()
        self.setWindowIcon(create_app_icon())
        self.resize(1440, 900)

        self._settings_path: Path | None = Path(settings_path) if settings_path is not None else None
        self._settings: AppSettings = (
            load_settings(self._settings_path) if self._settings_path is not None else default_settings()
        )
        self._language: str = normalize_language(self._settings.language)
        set_global_language(self._language)
        self._i18n_menus: list[tuple[QMenu, str]] = []
        self._i18n_actions: list[tuple[QAction, str]] = []
        self._i18n_groupboxes: list[tuple[QGroupBox, str]] = []
        self._i18n_texts: list[tuple[Any, str]] = []
        self._i18n_tabs: list[tuple[QTabWidget, int, str]] = []
        self._i18n_placeholders: list[tuple[QLineEdit, str]] = []
        self._i18n_combos: list[tuple[QComboBox, list[str]]] = []
        self._i18n_tips: list[tuple[QWidget, str]] = []
        self._pal: dict[str, Any] = self._resolve_settings_palette(self._settings)
        self._user_presets_path: Path | None = Path(user_presets_path) if user_presets_path is not None else None
        self._presets_by_key: dict[str, dict[str, Any]] = {}
        self._themed_toggles: list[BlueCheckBox | ToggleSwitch] = []
        self._hairline_splitters: list[HairlineSplitter] = []
        self._rounded_viewports: list[RoundedViewportDecorator] = []
        self._prompt_on_close: bool = (
            bool(prompt_on_close)
            if prompt_on_close is not None
            else (os.environ.get("PYTEST_CURRENT_TEST") is None)
        )
        self._undo_stack: list[dict[str, Any]] = []
        self._redo_stack: list[dict[str, Any]] = []
        self._current_snapshot: dict[str, Any] | None = None
        self._restoring_history: bool = False

        self._last_state: dict[str, Any] | None = None
        self._last_error_info: tuple[str, _ParamIssue | None] | None = None
        self._last_lc_ideal = None
        self._last_lc_real = None
        self._last_st = None
        self._last_cascade = None
        self._last_cascade_ideal = None
        self._last_proto = None
        self._last_spec: FilterSpec | None = None
        self._last_resp = None
        self._last_dig = None
        self._last_doc: SchematicDocument | None = None
        self._last_ringing: RingingMetrics | None = None
        self._last_approx_label: str = "Butterworth"
        self._last_plot_data: dict[str, Any] = {}
        self._touchstone_overlay: dict[str, Any] | None = None
        self._compare_overlay: dict[str, Any] | None = None
        self._zero_order: tuple[int, ...] | None = None
        self._lc_bom_meta: dict[str, Any] = {
            "source_mode": "",
            "series_l": None,
            "series_c": None,
            "badge": "",
        }
        self._lc_variants: dict[str, dict[str, Any]] = {}
        self._lc_base_clean: dict[str, Any] | None = None
        self._active_lc_variant: str = "base"
        self._lc_variants_spec_key: tuple[Any, ...] | None = None
        self._lc_has_manual_edit: bool = False

        self._layout_mode: str = "side_by_side"
        self._prev_split_layout: str = "side_by_side"
        self._chart_detached: bool = False
        self._chart_window: _DetachedChartWindow | None = None
        self._pre_detach_layout: str = "side_by_side"
        self._bode_view: str = "all"
        self._time_view: str = "all"
        self._context_topic: str = "domain"
        self._right_panel_mode: str = "help"

        self._project_path: Path | None = None
        self._project_name: str = "Untitled Project"
        self._project_notes: str = ""
        self._project_dirty: bool = False
        self._pending_synthesis: bool = False
        self._loading_state: bool = False
        self._log_entries: int = 0
        self._raw_log_blocks: list[str] = []
        self._last_tf_args: tuple[str, Any, Any] | None = None
        self._raw_verify_badge: str = ""
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(700)
        self._autosave_timer.timeout.connect(self._perform_autosave)

        self.rows: dict[str, QWidget] = {}
        self._row_forms: dict[str, tuple[QFormLayout, QWidget]] = {}
        self._help_widgets: dict[QWidget, str] = {}
        self._active_param_issue: _ParamIssue | None = None
        self._last_net_issue: _ParamIssue | None = None
        self._invalid_widgets: list[QWidget] = []
        self._saved_invalid_tooltips: dict[QWidget, str] = {}
        self._docs_dialog: DocsDialog | None = None
        self._settings_dialog: SettingsDialog | None = None

        self._build_menu_bar()
        self._build_ui()
        self._capture_i18n_sources()
        self._populate_presets_combo()
        self._apply_initial_settings()
        self._sync_visibility()
        self.show_context_help("domain")
        self._update_window_title()
        self.on_design()
        self._project_dirty = False
        self._set_pending_synthesis(False)
        self._current_snapshot = self._capture_snapshot("Initial Design")
        self._sync_undo_ui()
        if self._language != "en":
            self._retranslate_ui()
        self._update_window_title()

    @staticmethod
    def _resolve_settings_palette(
        s: AppSettings, *, theme_override: str | None = None
    ) -> dict[str, Any]:
        return resolve_palette(
            theme_override if theme_override is not None else s.theme,
            color_scheme=getattr(s, "color_scheme", "default"),
            accent_color=getattr(s, "accent_color", ""),
            text_color=getattr(s, "text_color", ""),
            muted_text_color=getattr(s, "muted_text_color", ""),
        )

    def _apply_initial_settings(self) -> None:
        s = self._settings
        self._language = normalize_language(s.language)
        set_global_language(self._language)
        self._loading_state = True
        try:
            self.sp_r0.setValue(s.default_r0)
            self.ck_rl_follow.setChecked(True)
            self.sp_rl.setEnabled(False)
            self.sp_rl.setValue(s.default_r0)
            self.ck_q_const.setChecked(s.constant_q_default)
            self.ck_markers.setChecked(s.show_derived_points)
            self.ck_base.setChecked(s.show_base_overlay)
            self.btn_toggle_left.setChecked(s.show_left_pane)
            self.btn_context_help.setChecked(s.show_right_pane)
            self.set_right_panel_mode(
                getattr(s, "right_panel_mode", "help"),
                show_pane=s.show_right_pane,
                persist=False,
            )
            self._apply_theme(self._resolve_settings_palette(s))
            self._set_layout_mode(s.default_layout, mark_dirty=False)
            self._set_bode_view(s.default_bode_view, redraw=False, mark_dirty=False)
            self._set_time_view("all", redraw=False, mark_dirty=False)
            self._sync_settings_menu_checks()
        finally:
            self._loading_state = False

    # ------------------------------------------------------------------
    # Menu Bar (Native Shortcuts for Project, Presets, Theme, IDE Panes, Help)
    # ------------------------------------------------------------------

    def _build_menu_bar(self) -> None:
        mb = self.menuBar()

        # File Menu
        m_file = mb.addMenu("&File")
        act_new = QAction("&New Project", self)
        act_new.setShortcut(QKeySequence.New)
        act_new.triggered.connect(self.new_project)
        m_file.addAction(act_new)

        act_open = QAction("&Open Project…", self)
        act_open.setShortcut(QKeySequence.Open)
        act_open.triggered.connect(lambda: self.open_project())
        m_file.addAction(act_open)

        act_imp_ftr = QAction("Import Filter File (.ftr / .tfr)…", self)
        act_imp_ftr.setShortcut(QKeySequence("Ctrl+Shift+I"))
        act_imp_ftr.triggered.connect(lambda: self.import_ftr_file())
        m_file.addAction(act_imp_ftr)

        act_save = QAction("&Save Project", self)
        act_save.setShortcut(QKeySequence.Save)
        act_save.triggered.connect(lambda: self.save_project_file())
        m_file.addAction(act_save)

        act_save_as = QAction("Save Project &As…", self)
        act_save_as.setShortcut(QKeySequence.SaveAs)
        act_save_as.triggered.connect(self.save_project_as)
        m_file.addAction(act_save_as)

        m_file.addSeparator()
        act_save_pre = QAction("Save Current as Custom &Preset…", self)
        act_save_pre.triggered.connect(self._on_add_preset)
        m_file.addAction(act_save_pre)

        self.act_del_preset = QAction("Remove Selected Custom Preset…", self)
        self.act_del_preset.setEnabled(False)
        self.act_del_preset.triggered.connect(self._on_delete_current_preset)
        m_file.addAction(self.act_del_preset)

        act_manage_pre = QAction("Manage Custom Presets…", self)
        act_manage_pre.triggered.connect(self._on_manage_presets)
        m_file.addAction(act_manage_pre)

        m_file.addSeparator()
        act_synth = QAction("Synthesize && Analyze", self)
        act_synth.setShortcut(QKeySequence("Ctrl+Return"))
        act_synth.triggered.connect(self.on_design)
        m_file.addAction(act_synth)

        m_file.addSeparator()
        act_pdf = QAction("Export Printable &PDF Report (.pdf)…", self)
        act_pdf.setShortcut(QKeySequence.Print)
        act_pdf.triggered.connect(self._on_export_pdf)
        m_file.addAction(act_pdf)
        act_sp = QAction("Export Verified Active SPICE (.cir)…", self)
        act_sp.triggered.connect(self._on_export_spice)
        m_file.addAction(act_sp)
        act_lc = QAction("Export Passive LC SPICE (.cir)…", self)
        act_lc.triggered.connect(self._on_export_lc_spice)
        m_file.addAction(act_lc)
        act_s2p = QAction("Export Touchstone (.s2p)…", self)
        act_s2p.triggered.connect(self._on_export_s2p)
        m_file.addAction(act_s2p)
        act_csv = QAction("Export Frequency Response (.csv)…", self)
        act_csv.triggered.connect(self._on_export_csv)
        m_file.addAction(act_csv)
        act_svg = QAction("Export Schematic (.svg)…", self)
        act_svg.triggered.connect(self._on_export_svg)
        m_file.addAction(act_svg)
        act_png = QAction("Export Schematic (.png)…", self)
        act_png.triggered.connect(self._on_export_png)
        m_file.addAction(act_png)

        m_file.addSeparator()
        act_imp_s2p = QAction("Import / Overlay Touchstone (.s2p / .s1p)…", self)
        act_imp_s2p.triggered.connect(lambda: self.import_touchstone_overlay())
        m_file.addAction(act_imp_s2p)

        self.act_clear_s2p = QAction("Clear Touchstone Overlay", self)
        self.act_clear_s2p.setEnabled(False)
        self.act_clear_s2p.triggered.connect(self.clear_touchstone_overlay)
        m_file.addAction(self.act_clear_s2p)

        m_file.addSeparator()
        act_prefs = QAction("Settings…", self)
        act_prefs.setShortcut(QKeySequence.Preferences)
        act_prefs.setMenuRole(QAction.PreferencesRole)
        act_prefs.triggered.connect(self.open_settings)
        m_file.addAction(act_prefs)

        act_quit = QAction("&Quit", self)
        act_quit.setShortcut(QKeySequence.Quit)
        act_quit.setMenuRole(QAction.QuitRole)
        act_quit.triggered.connect(self.close)
        m_file.addAction(act_quit)

        # Edit Menu (Undo / Revert & Redo)
        m_edit = mb.addMenu("&Edit")
        self.act_undo = QAction("&Undo / Revert", self)
        self.act_undo.setShortcut(QKeySequence.Undo)
        self.act_undo.setEnabled(False)
        self.act_undo.triggered.connect(self.undo)
        m_edit.addAction(self.act_undo)

        self.act_redo = QAction("&Redo", self)
        self.act_redo.setShortcut(QKeySequence.Redo)
        self.act_redo.setEnabled(False)
        self.act_redo.triggered.connect(self.redo)
        m_edit.addAction(self.act_redo)

        # View Menu
        m_view = mb.addMenu("&View")

        act_left = QAction("Toggle Left Inspector Pane", self)
        act_left.setShortcut(QKeySequence("Ctrl+B"))
        act_left.triggered.connect(self._toggle_left_pane)
        m_view.addAction(act_left)

        act_ctx = QAction("Toggle Right Context Help Pane", self)
        act_ctx.setShortcut(QKeySequence("Shift+F1"))
        act_ctx.triggered.connect(self._toggle_context_help)
        m_view.addAction(act_ctx)

        self.act_ai_copilot = QAction("Toggle AI Copilot", self)
        self.act_ai_copilot.setShortcut(QKeySequence("Ctrl+Shift+A"))
        self.act_ai_copilot.triggered.connect(self._toggle_ai_copilot)
        m_view.addAction(self.act_ai_copilot)

        m_view.addSeparator()
        for key, label in (
            ("side_by_side", "Layout: Side-by-Side (Circuit | Charts)"),
            ("stacked", "Layout: Stacked (Circuit / Charts)"),
            ("circuit_only", "Layout: Circuit / Logs Full"),
            ("charts_only", "Layout: Charts Full"),
        ):
            act = QAction(label, self)
            act.triggered.connect(lambda _c=False, k=key: self._set_layout_mode(k))
            m_view.addAction(act)

        m_view.addSeparator()
        for key, label in (
            ("all", "Bode View: All (Split)"),
            ("mag", "Bode View: Magnitude Full-Pane"),
            ("phase", "Bode View: Phase Full-Pane"),
            ("gd", "Bode View: Group Delay Full-Pane"),
        ):
            act = QAction(label, self)
            act.triggered.connect(lambda _c=False, k=key: self._set_bode_view(k))
            m_view.addAction(act)

        m_view.addSeparator()
        for key, label in (
            ("all", "Time View: All (Split)"),
            ("step", "Time View: Step Response Full-Pane"),
            ("impulse", "Time View: Impulse / Ringing Full-Pane"),
        ):
            act = QAction(label, self)
            act.triggered.connect(lambda _c=False, k=key: self._set_time_view(k))
            m_view.addAction(act)

        m_view.addSeparator()
        m_theme = m_view.addMenu("Theme")
        for tkey in THEME_ORDER:
            act_t = QAction(THEMES[tkey]["label"], self)
            act_t.triggered.connect(lambda _c=False, k=tkey: self.set_theme(k))
            m_theme.addAction(act_t)

        # Tools Menu (surfaces verified Impedance Matching, Delay Equalizer, Monte Carlo/Sensitivity & .s2p Overlay)
        self.menu_tools = mb.addMenu("&Tools")
        act_mc_tool = QAction("Monte Carlo && Element Sensitivity…", self)
        act_mc_tool.triggered.connect(self._on_monte_carlo)
        self.menu_tools.addAction(act_mc_tool)

        act_imatch = QAction("Impedance Matching (L / Pi / T)…", self)
        act_imatch.triggered.connect(self._on_open_impedance_match)
        self.menu_tools.addAction(act_imatch)

        act_deq = QAction("Delay Equalizer (All-Pass)…", self)
        act_deq.triggered.connect(self._on_open_delay_equalizer)
        self.menu_tools.addAction(act_deq)

        self.menu_tools.addSeparator()
        act_fit = QAction("Discrete Fit Optimizer (Lock Coils, Tune Caps)…", self)
        act_fit.triggered.connect(self._on_open_discrete_fit)
        self.menu_tools.addAction(act_fit)

        act_sz = QAction("Sequence Zeros (Elliptic / Cheb-II)…", self)
        act_sz.triggered.connect(self._on_open_sequence_zeros)
        self.menu_tools.addAction(act_sz)

        act_xform = QAction("LC Circuit Transforms (Norton / π↔T / Split / Scale)…", self)
        act_xform.triggered.connect(self._on_open_lc_transforms)
        self.menu_tools.addAction(act_xform)

        self.menu_tools.addSeparator()
        act_pin_cmp = QAction("Pin Current Design for Chart Compare", self)
        act_pin_cmp.triggered.connect(self.pin_compare_overlay)
        self.menu_tools.addAction(act_pin_cmp)

        self.act_clear_compare = QAction("Clear Compare Overlay", self)
        self.act_clear_compare.setEnabled(False)
        self.act_clear_compare.triggered.connect(self.clear_compare_overlay)
        self.menu_tools.addAction(self.act_clear_compare)

        self.menu_tools.addSeparator()
        act_tools_s2p = QAction("Import / Overlay Touchstone (.s2p / .s1p)…", self)
        act_tools_s2p.triggered.connect(lambda: self.import_touchstone_overlay())
        self.menu_tools.addAction(act_tools_s2p)
        self.menu_tools.addAction(self.act_clear_s2p)

        # Settings Menu (always accessible in top menu bar alongside native macOS Settings… ⌘,)
        self.menu_settings = mb.addMenu("&Settings")
        self.act_open_settings = QAction("Preferences / Settings…", self)
        self.act_open_settings.setShortcut(QKeySequence("Ctrl+,"))
        self.act_open_settings.setMenuRole(QAction.NoRole)
        self.act_open_settings.triggered.connect(self.open_settings)
        self.menu_settings.addAction(self.act_open_settings)
        self.menu_settings.addSeparator()

        m_lang = self.menu_settings.addMenu("Language")
        self._language_actions: dict[str, QAction] = {}
        for lcode in VALID_LANGUAGES:
            act_l = QAction(LANGUAGE_LABELS[lcode], self)
            act_l.setCheckable(True)
            act_l.triggered.connect(lambda _c=False, lc=lcode: self.set_language(lc))
            m_lang.addAction(act_l)
            self._language_actions[lcode] = act_l
        self.menu_settings.addSeparator()

        self.act_auto_synth = QAction("Auto-Synthesize on Parameter Change", self)
        self.act_auto_synth.setCheckable(True)
        self.act_auto_synth.toggled.connect(self._on_menu_auto_synth_toggled)
        self.menu_settings.addAction(self.act_auto_synth)

        self.act_auto_save = QAction("Auto-Save Project After First Save", self)
        self.act_auto_save.setCheckable(True)
        self.act_auto_save.toggled.connect(self._on_menu_auto_save_toggled)
        self.menu_settings.addAction(self.act_auto_save)

        self.act_ts_names = QAction("Append Date && Time to Export Filenames", self)
        self.act_ts_names.setCheckable(True)
        self.act_ts_names.setChecked(True)
        self.act_ts_names.toggled.connect(self._on_menu_timestamp_toggled)
        self.menu_settings.addAction(self.act_ts_names)

        m_ring = self.menu_settings.addMenu("Ringing Settling Band")
        self._ring_band_actions: dict[float, QAction] = {}
        for bval, blbl in ((0.01, "±1% of Peak (Strict)"), (0.02, "±2% of Peak (Standard)"), (0.05, "±5% of Peak (Fast)")):
            act_rb = QAction(blbl, self)
            act_rb.setCheckable(True)
            act_rb.triggered.connect(lambda _c=False, b=bval: self._set_ringing_band(b))
            m_ring.addAction(act_rb)
            self._ring_band_actions[bval] = act_rb

        m_dig = self.menu_settings.addMenu("Display Precision")
        self._display_digit_actions: dict[int, QAction] = {}
        for dval, dlbl in ((3, "3 Significant Digits"), (4, "4 Significant Digits (Default)"), (5, "5 Significant Digits")):
            act_dg = QAction(dlbl, self)
            act_dg.setCheckable(True)
            act_dg.triggered.connect(lambda _c=False, d=dval: self._set_display_digits(d))
            m_dig.addAction(act_dg)
            self._display_digit_actions[dval] = act_dg

        # Help Menu
        m_help = mb.addMenu("&Help")
        act_about = QAction("About FilterBench", self)
        act_about.setMenuRole(QAction.AboutRole)
        act_about.triggered.connect(self._show_about)
        m_help.addAction(act_about)

        act_docs = QAction("Documentation && Quick Start", self)
        act_docs.setShortcut(QKeySequence.HelpContents)
        act_docs.triggered.connect(lambda: self._show_docs("overview"))
        m_help.addAction(act_docs)

        act_tools_doc = QAction("Engineering Tools && Tuning…", self)
        act_tools_doc.triggered.connect(lambda: self._show_docs("tools"))
        m_help.addAction(act_tools_doc)

        act_ex = QAction("Worked Examples…", self)
        act_ex.triggered.connect(lambda: self._show_docs("examples"))
        m_help.addAction(act_ex)

        act_spice_doc = QAction("CLI && SPICE Model Disclosures…", self)
        act_spice_doc.triggered.connect(lambda: self._show_docs("cli_exports"))
        m_help.addAction(act_spice_doc)

        act_batch_doc = QAction("Batch CLI && Production Guide…", self)
        act_batch_doc.triggered.connect(lambda: self._show_docs("batch"))
        m_help.addAction(act_batch_doc)

        act_arch_doc = QAction("Architecture, Modules && Validation…", self)
        act_arch_doc.triggered.connect(lambda: self._show_docs("architecture"))
        m_help.addAction(act_arch_doc)

        if sys.platform != "darwin" or not mb.isNativeMenuBar():
            for sub_m in mb.findChildren(QMenu):
                polish_menu_popup(sub_m)

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------

    def _configure_form(self, form: QFormLayout) -> None:
        form.setFieldGrowthPolicy(QFormLayout.ExpandingFieldsGrow)
        form.setRowWrapPolicy(QFormLayout.DontWrapRows)
        form.setFormAlignment(Qt.AlignLeft | Qt.AlignTop)
        form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        form.setContentsMargins(6, 4, 6, 4)
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(6)

    def _build_ui(self) -> None:
        root = QWidget(self)
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        # --- Top Unified Toolbar --------------------------------------------
        header = QFrame(self)
        header.setObjectName("HeaderBar")
        header.setFixedHeight(48)
        hlay = QHBoxLayout(header)
        hlay.setContentsMargins(10, 6, 10, 6)
        hlay.setSpacing(6)

        lbl_brand = QLabel("FilterBench", header)
        lbl_brand.setObjectName("BrandTitle")
        lbl_brand.setToolTip(f"FilterBench v{__version__}")
        hlay.addWidget(lbl_brand)

        # Play / Synthesize trigger right in the toolbar
        self.btn_run_toolbar = QPushButton("▶", header)
        self.btn_run_toolbar.setObjectName("RunButton")
        self.btn_run_toolbar.setFixedSize(30, 28)
        self.btn_run_toolbar.setToolTip("Synthesize & Analyze (Ctrl+Return)")
        self.btn_run_toolbar.clicked.connect(self.on_design)
        hlay.addWidget(self.btn_run_toolbar)

        # Project workspace buttons
        hlay.addSpacing(2)
        self.btn_new_proj = QPushButton("New", header)
        self.btn_new_proj.setObjectName("ToolButton")
        self.btn_new_proj.setFixedHeight(28)
        self.btn_new_proj.clicked.connect(self.new_project)
        self._register_help(self.btn_new_proj, "project")
        hlay.addWidget(self.btn_new_proj)

        self.btn_open_proj = QPushButton("Open", header)
        self.btn_open_proj.setObjectName("ToolButton")
        self.btn_open_proj.setFixedHeight(28)
        self.btn_open_proj.clicked.connect(lambda: self.open_project())
        self._register_help(self.btn_open_proj, "project")
        hlay.addWidget(self.btn_open_proj)

        self.btn_save_proj = QPushButton("Save", header)
        self.btn_save_proj.setObjectName("ToolButton")
        self.btn_save_proj.setFixedHeight(28)
        self.btn_save_proj.clicked.connect(lambda: self.save_project_file())
        self._register_help(self.btn_save_proj, "project")
        hlay.addWidget(self.btn_save_proj)

        # Undo / Revert & Redo buttons
        hlay.addSpacing(2)
        self.btn_undo = QPushButton("", header)
        self.btn_undo.setObjectName("ToolButton")
        self.btn_undo.setFixedSize(28, 28)
        self.btn_undo.setIconSize(QSize(15, 15))
        self.btn_undo.setEnabled(False)
        self.btn_undo.setToolTip("Undo / Revert Last Change (Cmd/Ctrl+Z)")
        self.btn_undo.clicked.connect(self.undo)
        hlay.addWidget(self.btn_undo)

        self.btn_redo = QPushButton("", header)
        self.btn_redo.setObjectName("ToolButton")
        self.btn_redo.setFixedSize(28, 28)
        self.btn_redo.setIconSize(QSize(15, 15))
        self.btn_redo.setEnabled(False)
        self.btn_redo.setToolTip("Redo (Cmd/Ctrl+Shift+Z)")
        self.btn_redo.clicked.connect(self.redo)
        hlay.addWidget(self.btn_redo)

        # Grouped Scheme / Presets selector + Add / Remove Custom Preset buttons
        hlay.addSpacing(2)
        self.cb_preset = _PresetComboBox(header, min_chars=29)
        self.cb_preset.setObjectName("PresetCombo")
        self.cb_preset.setMinimumWidth(285)
        self.cb_preset.setMaximumWidth(315)
        self.cb_preset.setFixedHeight(28)
        self._preset_delegate = _PresetItemDelegate(self.cb_preset.view(), palette=self._pal)
        self.cb_preset.view().setItemDelegate(self._preset_delegate)
        self.cb_preset.currentIndexChanged.connect(self._apply_preset)
        self._register_help(self.cb_preset, "preset")
        hlay.addWidget(self.cb_preset, 0, Qt.AlignVCenter)

        self.btn_add_preset = QPushButton("+", header)
        self.btn_add_preset.setObjectName("PresetActionButton")
        self.btn_add_preset.setFixedSize(28, 28)
        self.btn_add_preset.setToolTip("Save current design as a new custom preset")
        self.btn_add_preset.clicked.connect(self._on_add_preset)
        self._register_help(self.btn_add_preset, "preset")
        hlay.addWidget(self.btn_add_preset, 0, Qt.AlignVCenter)

        self.btn_del_preset = QPushButton("−", header)
        self.btn_del_preset.setObjectName("PresetActionButton")
        self.btn_del_preset.setFixedSize(28, 28)
        self.btn_del_preset.setEnabled(False)
        self.btn_del_preset.setToolTip(
            "Select a custom user preset to remove (built-in presets are protected)"
        )
        self.btn_del_preset.clicked.connect(self._on_delete_current_preset)
        self._register_help(self.btn_del_preset, "preset")
        hlay.addWidget(self.btn_del_preset, 0, Qt.AlignVCenter)

        # Center Activity / Build-Status Pill
        self.activity_pill = QFrame(header)
        self.activity_pill.setObjectName("ActivityPill")
        self.activity_pill.setFixedHeight(28)
        self.activity_pill.setMinimumWidth(140)
        act_lay = QHBoxLayout(self.activity_pill)
        act_lay.setContentsMargins(10, 2, 10, 2)
        act_lay.setSpacing(6)
        self.lbl_activity = QLabel(f"FilterBench v{__version__} · Ready", self.activity_pill)
        self.lbl_activity.setObjectName("ActivityText")
        self.lbl_activity.setAlignment(Qt.AlignCenter)
        act_lay.addWidget(self.lbl_activity, 1)
        hlay.addWidget(self.activity_pill, 1)

        # Layout switcher pills inside recessed SegTrack
        seg_lay_track = QFrame(header)
        seg_lay_track.setObjectName("SegTrack")
        seg_lay_track.setFixedHeight(28)
        slt = QHBoxLayout(seg_lay_track)
        slt.setContentsMargins(2, 2, 2, 2)
        slt.setSpacing(2)

        self._layout_group = QButtonGroup(self)
        self._layout_group.setExclusive(True)
        self._layout_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("side_by_side", "Split", "Side-by-Side: Circuit/BOM/Logs | Charts"),
            ("stacked", "Stack", "Stacked: Wide Circuit/BOM/Logs above Charts"),
            ("circuit_only", "Circuit", "Maximize Circuit Schematic / BOM / App Logs"),
            ("charts_only", "Charts", "Maximize Charts panel"),
        ):
            btn = QPushButton(label, seg_lay_track)
            btn.setObjectName("SegButton")
            btn.setCheckable(True)
            btn.setFixedHeight(22)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, k=key: self._set_layout_mode(k))
            self._register_help(btn, "layout")
            self._layout_group.addButton(btn)
            self._layout_buttons[key] = btn
            slt.addWidget(btn)
        hlay.addWidget(seg_lay_track)

        self.btn_help = QPushButton("Docs", header)
        self.btn_help.setObjectName("ToolButton")
        self.btn_help.setFixedHeight(28)
        self.btn_help.setToolTip("Open integrated Documentation & Worked Examples (F1)")
        self.btn_help.clicked.connect(self._show_help)
        hlay.addWidget(self.btn_help)

        # Left & Right Sidebar toggles + Settings gear on the right (matching EMFieldBench)
        self.btn_toggle_left = QPushButton("", header)
        self.btn_toggle_left.setObjectName("ToolButton")
        self.btn_toggle_left.setCheckable(True)
        self.btn_toggle_left.setChecked(True)
        self.btn_toggle_left.setFixedSize(30, 28)
        self.btn_toggle_left.setIconSize(QSize(16, 16))
        self.btn_toggle_left.setToolTip("Show / Hide Left Inspector Pane (Ctrl+B)")
        self.btn_toggle_left.toggled.connect(self._on_left_pane_toggled)
        self._register_help(self.btn_toggle_left, "layout")
        hlay.addWidget(self.btn_toggle_left)

        self.btn_context_help = QPushButton("", header)
        self.btn_context_help.setObjectName("ToolButton")
        self.btn_context_help.setCheckable(True)
        self.btn_context_help.setChecked(True)
        self.btn_context_help.setFixedSize(30, 28)
        self.btn_context_help.setIconSize(QSize(16, 16))
        self.btn_context_help.setToolTip("Show / Hide Right Context Help Pane (Shift+F1)")
        self.btn_context_help.toggled.connect(self._on_context_help_toggled)
        self._register_help(self.btn_context_help, "layout")
        self.btn_toggle_right = self.btn_context_help
        hlay.addWidget(self.btn_context_help)

        self.btn_settings = QPushButton("", header)
        self.btn_settings.setObjectName("ToolButton")
        self.btn_settings.setFixedSize(30, 28)
        self.btn_settings.setIconSize(QSize(15, 15))
        self.btn_settings.setToolTip("Open FilterBench Settings (Cmd/Ctrl+,)")
        self.btn_settings.clicked.connect(self.open_settings)
        hlay.addWidget(self.btn_settings)

        outer.addWidget(header)

        # --- Always-Visible Sync / Pending / Validation Strip (zero GUI shift) ----
        self.pending_banner = QFrame(self)
        self.pending_banner.setObjectName("PendingBanner")
        self.pending_banner.setFixedHeight(26)
        pblay = QHBoxLayout(self.pending_banner)
        pblay.setContentsMargins(12, 0, 10, 0)
        pblay.setSpacing(8)
        self.lbl_pending = QLabel(
            "✓ Synced — schematic, BOM & charts match current parameters.",
            self.pending_banner,
        )
        self.lbl_pending.setObjectName("PendingLabel")
        pblay.addWidget(self.lbl_pending, 1)
        self.btn_apply_fix = QPushButton("", self.pending_banner)
        self.btn_apply_fix.setObjectName("BannerFixButton")
        self.btn_apply_fix.setFixedHeight(20)
        self.btn_apply_fix.setVisible(False)
        self.btn_apply_fix.clicked.connect(self._on_apply_param_fix)
        pblay.addWidget(self.btn_apply_fix, 0)
        outer.addWidget(self.pending_banner)

        # --- Main 3-Pane IDE Horizontal Splitter (edge-to-edge 1px hairline) ---
        # Pane 0: Left Inspector | Pane 1: Center Workbench | Pane 2: Right Context Help
        body_wrap = QWidget(self)
        body_lay = QVBoxLayout(body_wrap)
        body_lay.setContentsMargins(0, 0, 0, 0)
        body_lay.setSpacing(0)
        outer.addWidget(body_wrap, 1)

        self.main_splitter = HairlineSplitter(Qt.Horizontal, body_wrap, palette=self._pal)
        self._hairline_splitters.append(self.main_splitter)
        body_lay.addWidget(self.main_splitter, 1)

        # ---- Pane 0: Resizable Left Inspector ----
        self.left_pane = QWidget(self.main_splitter)
        self.left_pane.setObjectName("LeftSidePane")
        self.left_pane.setAttribute(Qt.WA_StyledBackground, True)
        self.left_pane.setMinimumWidth(348)
        lp_lay = QVBoxLayout(self.left_pane)
        lp_lay.setContentsMargins(8, 6, 4, 6)
        lp_lay.setSpacing(0)

        self.inspector_scroll = QScrollArea(self.left_pane)
        self.inspector_scroll.setWidgetResizable(True)
        self.inspector_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        sidebar = QWidget()
        sidebar.setObjectName("SidebarInner")
        slay = QVBoxLayout(sidebar)
        slay.setContentsMargins(2, 0, 6, 6)
        slay.setSpacing(6)
        self.inspector_scroll.setWidget(sidebar)
        lp_lay.addWidget(self.inspector_scroll, 1)

        # Card 1: Filter Specification
        gb_spec = QGroupBox("FILTER SPECIFICATION", sidebar)
        form_spec = QFormLayout(gb_spec)
        self._configure_form(form_spec)

        self.cb_domain = _AutoPopupComboBox()
        self.cb_domain.addItem("Analog (LC / Active)", "analog")
        self.cb_domain.addItem("Digital IIR", "iir")
        self.cb_domain.addItem("Digital FIR (Windowed-Sinc)", "fir")
        self._add_row(form_spec, "domain", "Domain", self.cb_domain)

        _approx_labels = {
            Approximation.BUTTERWORTH: "Butterworth",
            Approximation.CHEBYSHEV1: "Chebyshev I",
            Approximation.CHEBYSHEV2: "Chebyshev II",
            Approximation.ELLIPTIC: "Elliptic (Cauer)",
            Approximation.BESSEL: "Bessel",
            Approximation.GAUSSIAN: "Gaussian",
            Approximation.LEGENDRE: "Legendre",
        }
        self.cb_approx = _AutoPopupComboBox()
        for a in Approximation:
            self.cb_approx.addItem(_approx_labels.get(a, a.value.title()), a)
        self._add_row(form_spec, "approx", "Approx", self.cb_approx)

        self.cb_type = _AutoPopupComboBox()
        for ft in FilterType:
            self.cb_type.addItem(ft.value.title(), ft)
        self._add_row(form_spec, "type", "Response", self.cb_type)

        ord_row = QWidget()
        ord_row.setObjectName("RowWrap")
        ord_row.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        oh = QHBoxLayout(ord_row)
        oh.setContentsMargins(0, 0, 0, 0)
        oh.setSpacing(8)
        self.sp_order = _FilteredIntSpinBox()
        self.sp_order.setRange(1, 64)
        self.sp_order.setValue(4)
        self.ck_auto_order = ToggleSwitch("Auto", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_auto_order)
        oh.addWidget(self.sp_order, 1)
        oh.addWidget(self.ck_auto_order)
        self._add_row(form_spec, "order", "Order (N)", ord_row)
        self._register_help(self.sp_order, "order")
        self._register_help(self.ck_auto_order, "order")

        self.ck_asym = ToggleSwitch("Asym LP·HP cascade", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_asym)
        self._add_row(form_spec, "asym", "Cascade", self.ck_asym)

        self.sp_order_hi = QSpinBox()
        self.sp_order_hi.setLocale(QLocale.c())
        self.sp_order_hi.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.sp_order_hi.setMinimumWidth(78)
        self.sp_order_hi.setRange(1, 32)
        self.sp_order_hi.setValue(4)
        self._add_row(form_spec, "order_hi", "HP Order", self.sp_order_hi)

        self.sp_cutoff = self._freq_spin(1000.0)
        self._add_row(form_spec, "cutoff", "Cutoff f_c", self.sp_cutoff)

        self.sp_cutoff2 = self._freq_spin(3000.0)
        self._add_row(form_spec, "cutoff2", "Upper f_2", self.sp_cutoff2)

        self.sp_rp = _CleanDoubleSpinBox()
        self.sp_rp.setRange(0.001, 20.0)
        self.sp_rp.setDecimals(3)
        self.sp_rp.setSingleStep(0.05)
        self.sp_rp.setValue(0.5)
        self.sp_rp.setSuffix(" dB")
        self._add_row(form_spec, "rp", "Ripple Rp", self.sp_rp)

        self.sp_rs = _CleanDoubleSpinBox()
        self.sp_rs.setRange(1.0, 200.0)
        self.sp_rs.setDecimals(2)
        self.sp_rs.setSingleStep(5.0)
        self.sp_rs.setValue(40.0)
        self.sp_rs.setSuffix(" dB")
        self._add_row(form_spec, "rs", "Stop Rs", self.sp_rs)

        self.sp_fstop = self._freq_spin(2500.0)
        self._add_row(form_spec, "fstop", "Stop f_stop", self.sp_fstop)

        slay.addWidget(gb_spec)

        # Card 2: Analog Circuit Topology & Terminations
        self.gb_analog = QGroupBox("ANALOG CIRCUIT", sidebar)
        form_an = QFormLayout(self.gb_analog)
        self._configure_form(form_an)
        self._form_an = form_an

        self.cb_analog_mode = _AutoPopupComboBox()
        self.cb_analog_mode.addItem("LC — Min Inductor (π)", "lc_pi")
        self.cb_analog_mode.addItem("LC — Min Capacitor (T)", "lc_t")
        self.cb_analog_mode.addItem("Singly-Term LC (Load)", "st_load")
        self.cb_analog_mode.addItem("Singly-Term LC (Source)", "st_source")
        self.cb_analog_mode.addItem("Singly-Term LC (Current)", "st_current")
        self.cb_analog_mode.addItem("Active Op-Amp Cascade", "active")
        form_an.addRow("Topology", self.cb_analog_mode)
        self._register_help(self.cb_analog_mode, "analog_mode")

        self.sp_r0 = _UnitSpinBox(
            OHM_UNITS, min_base=1e-4, max_base=1e7, default_base=50.0, decimals=6
        )
        self._r0_row = self.sp_r0
        form_an.addRow("Source R_S", self.sp_r0)
        self._register_help(self.sp_r0, "r0")

        rl_box = QWidget()
        rl_box.setObjectName("RowWrap")
        rl_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        rll = QVBoxLayout(rl_box)
        rll.setContentsMargins(0, 0, 0, 0)
        rll.setSpacing(5)
        self.ck_rl_follow = ToggleSwitch("= R_S", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_rl_follow)
        self.ck_rl_follow.setChecked(True)
        self.sp_rl = _UnitSpinBox(
            OHM_UNITS, min_base=1e-4, max_base=1e7, default_base=50.0, decimals=6
        )
        self.sp_rl.setEnabled(False)
        rll.addWidget(self.ck_rl_follow, 0, Qt.AlignLeft)
        rll.addWidget(self.sp_rl)
        self._rl_row = rl_box
        form_an.addRow("Load R_L", rl_box)
        self._register_help(self.ck_rl_follow, "r_load")
        self._register_help(self.sp_rl, "r_load")

        self.ck_balanced = ToggleSwitch("Balanced (Diff Z/2)", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_balanced)
        self.ck_balanced.setChecked(False)
        self.ck_balanced.setToolTip(
            "Split series arms symmetrically (L/2, 2·C, R_S/2) across + and − differential rails"
        )
        form_an.addRow("", self.ck_balanced)
        self._register_help(self.ck_balanced, "balanced")

        # Coupled-Resonator specific controls (visible only in Coupled Shunt-C / Series-C BP)
        self.ck_end_coupled = ToggleSwitch("End Coupled (C)", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_end_coupled)
        self.ck_end_coupled.setChecked(False)
        self.ck_end_coupled.setToolTip(
            "Add input/output capacitive inverters to enable arbitrary realizable resonator inductance L"
        )
        form_an.addRow("", self.ck_end_coupled)
        self._register_help(self.ck_end_coupled, "coupled_l")

        cpl_l_box = QWidget()
        cpl_l_box.setObjectName("RowWrap")
        cpl_l_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        cll = QHBoxLayout(cpl_l_box)
        cll.setContentsMargins(0, 0, 0, 0)
        cll.setSpacing(6)
        self.ck_coupled_auto_l = ToggleSwitch("Auto", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_coupled_auto_l)
        self.ck_coupled_auto_l.setChecked(True)
        self.sp_coupled_l = _UnitSpinBox(
            IND_UNITS, min_base=1e-12, max_base=1e3, default_base=10e-6, decimals=3
        )
        self.sp_coupled_l.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_coupled_l.spin.setStyleSheet("padding: 3px 6px;")
        self.sp_coupled_l.spin.setMinimumWidth(52)
        self.sp_coupled_l.unit_combo.setFixedWidth(72)
        self.sp_coupled_l.setEnabled(False)
        cll.addWidget(self.ck_coupled_auto_l)
        cll.addWidget(self.sp_coupled_l, 1)
        self._coupled_l_row = cpl_l_box
        form_an.addRow("Coil L", cpl_l_box)
        self._register_help(self.ck_coupled_auto_l, "coupled_l")
        self._register_help(self.sp_coupled_l, "coupled_l")

        self.ck_swap_end_lc = ToggleSwitch("Swap End LC", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_swap_end_lc)
        self.ck_swap_end_lc.setChecked(False)
        form_an.addRow("", self.ck_swap_end_lc)
        self._register_help(self.ck_swap_end_lc, "coupled_l")

        # LC Topology Transform tools (exact S-preserving zero sequencing & Norton / π↔T)
        circ_tools_box = QWidget()
        circ_tools_box.setObjectName("RowWrap")
        circ_tools_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        ctlay = QVBoxLayout(circ_tools_box)
        ctlay.setContentsMargins(0, 4, 0, 0)
        ctlay.setSpacing(6)

        self.btn_seq_zeros = QPushButton("Sequence Zeros…", circ_tools_box)
        self.btn_seq_zeros.setObjectName("PaneActionButton")
        self.btn_seq_zeros.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_seq_zeros.setToolTip("Rank & choose optimal tank zero ordering for odd-N Elliptic / Chebyshev-II LC ladders")
        self.btn_seq_zeros.clicked.connect(self._on_open_sequence_zeros)
        self._register_help(self.btn_seq_zeros, "seq_zeros")
        ctlay.addWidget(self.btn_seq_zeros)

        self.btn_lc_transforms = QPushButton("LC Transforms (Norton / π↔T)…", circ_tools_box)
        self.btn_lc_transforms.setObjectName("PaneActionButton")
        self.btn_lc_transforms.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_lc_transforms.setToolTip("Apply exact S-parameter-preserving Norton, star-delta (π↔T), element split, or scaling transforms")
        self.btn_lc_transforms.clicked.connect(self._on_open_lc_transforms)
        self._register_help(self.btn_lc_transforms, "lc_transforms")
        ctlay.addWidget(self.btn_lc_transforms)

        self._circuit_tools_row = circ_tools_box
        form_an.addRow(circ_tools_box)

        self.cb_active_stage_topo = _AutoPopupComboBox()
        for key in ACTIVE_TOPOLOGIES:
            self.cb_active_stage_topo.addItem(ACTIVE_TOPOLOGY_LABELS[key], key)
        self.cb_active_stage_topo.setToolTip(
            "Select the 2nd-order op-amp biquad architecture (Sallen-Key, MFB, Tow-Thomas, Akerberg-Mossberg, or State-Variable SVF)"
        )
        form_an.addRow("Biquad Stage", self.cb_active_stage_topo)
        self._register_help(self.cb_active_stage_topo, "active_topo")

        self.sp_cap_nf = _UnitSpinBox(
            CAP_NF_UNITS, min_base=1e-3, max_base=1e7, default_base=10.0, decimals=6
        )
        form_an.addRow("Base Cap", self.sp_cap_nf)
        self._register_help(self.sp_cap_nf, "cap_nf")

        self.ed_notches = QLineEdit()
        self.ed_notches.setPlaceholderText("e.g., 60 Hz, 180 Hz")
        self.ed_notches.setToolTip(
            "Optional comma-separated user transmission-zero notch frequencies "
            "(supports Hz, kHz, MHz, GHz suffixes)"
        )
        form_an.addRow("Tx Zeros", self.ed_notches)
        self._register_help(self.ed_notches, "notches")

        self.sp_notch_q = _CleanDoubleSpinBox()
        self.sp_notch_q.setRange(0.25, 1000.0)
        self.sp_notch_q.setDecimals(2)
        self.sp_notch_q.setValue(5.0)
        self.sp_notch_q.setToolTip("Pole Q for each user-placed transmission-zero notch section")
        form_an.addRow("Notch Q", self.sp_notch_q)
        self._register_help(self.sp_notch_q, "notches")

        slay.addWidget(self.gb_analog)

        # Card 2b: Real-World Parts (Q, Constant-Q RF loss, E-series, SRF/DCR/ESL parasitics & Discrete Fit)
        self.gb_real_parts = QGroupBox("REAL-WORLD PARTS", sidebar)
        form_real = QFormLayout(self.gb_real_parts)
        self._configure_form(form_real)
        self._form_real = form_real

        # Inductor Q_L (transparent RowWrap + fixed checkbox prevents overlap on macOS)
        ql_box = QWidget()
        ql_box.setObjectName("RowWrap")
        ql_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        qll = QHBoxLayout(ql_box)
        qll.setContentsMargins(0, 0, 0, 0)
        qll.setSpacing(8)
        self.ck_ql = ToggleSwitch("Finite", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_ql)
        self.sp_ql = _CleanDoubleSpinBox()
        self.sp_ql.setRange(1.0, 100000.0)
        self.sp_ql.setDecimals(1)
        self.sp_ql.setValue(130.0)
        self.sp_ql.setEnabled(False)
        qll.addWidget(self.ck_ql)
        qll.addWidget(self.sp_ql, 1)
        self._ql_row = ql_box
        form_real.addRow("Inductor Q", ql_box)
        self._register_help(self.ck_ql, "ql")
        self._register_help(self.sp_ql, "ql")

        # Capacitor Q_C
        qc_box = QWidget()
        qc_box.setObjectName("RowWrap")
        qc_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        qcl = QHBoxLayout(qc_box)
        qcl.setContentsMargins(0, 0, 0, 0)
        qcl.setSpacing(8)
        self.ck_qc = ToggleSwitch("Finite", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_qc)
        self.sp_qc = _CleanDoubleSpinBox()
        self.sp_qc.setRange(1.0, 100000.0)
        self.sp_qc.setDecimals(1)
        self.sp_qc.setValue(300.0)
        self.sp_qc.setEnabled(False)
        qcl.addWidget(self.ck_qc)
        qcl.addWidget(self.sp_qc, 1)
        self._qc_row = qc_box
        form_real.addRow("Cap Q", qc_box)
        self._register_help(self.ck_qc, "qc")
        self._register_help(self.sp_qc, "qc")

        self.ck_q_const = ToggleSwitch("Constant-Q RF model", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_q_const)
        self.ck_q_const.setChecked(True)
        form_real.addRow("", self.ck_q_const)
        self._register_help(self.ck_q_const, "q_const")

        self.cb_eseries_l = _AutoPopupComboBox()
        self.cb_eseries_c = _AutoPopupComboBox()
        for cb in (self.cb_eseries_l, self.cb_eseries_c):
            cb.addItem("Exact (Ideal)", None)
            for ser in ("E6", "E12", "E24", "E48", "E96"):
                cb.addItem(ser, ser)
        form_real.addRow("Inds E-Ser", self.cb_eseries_l)
        form_real.addRow("Caps E-Ser", self.cb_eseries_c)
        self._register_help(self.cb_eseries_l, "eseries_l")
        self._register_help(self.cb_eseries_c, "eseries_c")

        self.cb_active_eseries_r = _AutoPopupComboBox()
        self.cb_active_eseries_c = _AutoPopupComboBox()
        for cb in (self.cb_active_eseries_r, self.cb_active_eseries_c):
            cb.addItem("Exact (Ideal)", None)
            for ser in ("E6", "E12", "E24", "E48", "E96"):
                cb.addItem(ser, ser)
        form_real.addRow("Res E-Ser", self.cb_active_eseries_r)
        form_real.addRow("Cap E-Ser", self.cb_active_eseries_c)
        self._register_help(self.cb_active_eseries_r, "eseries_l")
        self._register_help(self.cb_active_eseries_c, "eseries_c")

        # Real-World Parasitics (SRF / DCR / ESL) — compact collapsible toggle
        self.ck_parasitics = ToggleSwitch("Parasitics (SRF/DCR/ESL)", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_parasitics)
        self.ck_parasitics.setChecked(False)
        self.ck_parasitics.setToolTip("Model coil DC resistance (DCR), inductor SRF, and capacitor ESL")
        form_real.addRow("", self.ck_parasitics)
        self._register_help(self.ck_parasitics, "parasitics")

        self.sp_dcr = _UnitSpinBox(
            OHM_UNITS, min_base=0.0, max_base=1e6, default_base=0.0, decimals=3
        )
        self.sp_dcr.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_dcr.spin.setStyleSheet("padding: 3px 6px;")
        self.sp_dcr.unit_combo.setFixedWidth(72)
        form_real.addRow("Coil DCR", self.sp_dcr)
        self._register_help(self.sp_dcr, "parasitics")

        srf_box = QWidget()
        srf_box.setObjectName("RowWrap")
        srf_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        srfl = QHBoxLayout(srf_box)
        srfl.setContentsMargins(0, 0, 0, 0)
        srfl.setSpacing(6)
        self.ck_srf = ToggleSwitch("", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_srf)
        self.sp_srf = _UnitSpinBox(
            FREQ_UNITS, min_base=1.0, max_base=1e12, default_base=500e6, decimals=3
        )
        self.sp_srf.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_srf.spin.setStyleSheet("padding: 3px 6px;")
        self.sp_srf.spin.setMinimumWidth(52)
        self.sp_srf.unit_combo.setFixedWidth(76)
        self.sp_srf.setEnabled(False)
        srfl.addWidget(self.ck_srf)
        srfl.addWidget(self.sp_srf, 1)
        self._srf_row = srf_box
        form_real.addRow("Coil SRF", srf_box)
        self._register_help(self.ck_srf, "parasitics")
        self._register_help(self.sp_srf, "parasitics")

        esl_box = QWidget()
        esl_box.setObjectName("RowWrap")
        esl_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        esll = QHBoxLayout(esl_box)
        esll.setContentsMargins(0, 0, 0, 0)
        esll.setSpacing(6)
        self.ck_esl = ToggleSwitch("", palette=self._pal, compact=True)
        self._themed_toggles.append(self.ck_esl)
        self.sp_esl = _UnitSpinBox(
            IND_UNITS, min_base=0.0, max_base=1.0, default_base=0.5e-9, decimals=3
        )
        self.sp_esl.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_esl.spin.setStyleSheet("padding: 3px 6px;")
        self.sp_esl.spin.setMinimumWidth(52)
        self.sp_esl.unit_combo.setFixedWidth(72)
        self.sp_esl.setEnabled(False)
        esll.addWidget(self.ck_esl)
        esll.addWidget(self.sp_esl, 1)
        self._esl_row = esl_box
        form_real.addRow("Cap ESL", esl_box)
        self._register_help(self.ck_esl, "parasitics")
        self._register_help(self.sp_esl, "parasitics")

        # E-series Discrete Fit Optimizer (real-world part tuning)
        tune_box = QWidget()
        tune_box.setObjectName("RowWrap")
        tune_box.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        tvlay = QVBoxLayout(tune_box)
        tvlay.setContentsMargins(0, 4, 0, 0)
        tvlay.setSpacing(6)

        self.btn_discrete_fit = QPushButton("Discrete Fit Optimizer…", tune_box)
        self.btn_discrete_fit.setObjectName("PaneActionButton")
        self.btn_discrete_fit.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.btn_discrete_fit.setToolTip("Lock E-series inductors and re-tune capacitors to recover passband, S11 & notches")
        self.btn_discrete_fit.clicked.connect(self._on_open_discrete_fit)
        self._register_help(self.btn_discrete_fit, "discrete_fit")
        tvlay.addWidget(self.btn_discrete_fit)

        self._tune_row = tune_box
        form_real.addRow(tune_box)

        slay.addWidget(self.gb_real_parts)

        # Card 3: Digital Settings
        self.gb_digital = QGroupBox("DIGITAL PARAMETERS", sidebar)
        form_dig = QFormLayout(self.gb_digital)
        self._configure_form(form_dig)

        self.sp_fs = self._freq_spin(48000.0)
        self._add_row(form_dig, "fs", "Sample f_s", self.sp_fs)

        self.cb_method = _AutoPopupComboBox()
        for m in DIGITAL_METHODS:
            self.cb_method.addItem(m, m)
        self._add_row(form_dig, "method", "Transform", self.cb_method)

        self.sp_taps = _FilteredIntSpinBox()
        self.sp_taps.set_constraint(OrderConstraint(3, 2001), snap_current=False)
        self.sp_taps.setValue(65)
        self._add_row(form_dig, "taps", "FIR Taps", self.sp_taps)

        self.cb_window = _AutoPopupComboBox()
        for w in WINDOWS:
            self.cb_window.addItem(w.title(), w)
        self.cb_window.setCurrentIndex(list(WINDOWS).index("hamming"))
        self._add_row(form_dig, "window", "Window", self.cb_window)

        self.sp_beta = _CleanDoubleSpinBox()
        self.sp_beta.setRange(0.0, 30.0)
        self.sp_beta.setDecimals(2)
        self.sp_beta.setValue(5.0)
        self._add_row(form_dig, "beta", "Kaiser β", self.sp_beta)

        slay.addWidget(self.gb_digital)

        # Card 4: Actions & Export
        act_card = QGroupBox("ACTIONS && EXPORT", sidebar)
        av = QVBoxLayout(act_card)
        av.setSpacing(7)

        self.btn_design = QPushButton("Synthesize && Analyze")
        self.btn_design.setObjectName("PrimaryButton")
        self.btn_design.clicked.connect(self.on_design)
        av.addWidget(self.btn_design)

        row_exports = QHBoxLayout()
        row_exports.setSpacing(6)
        self.btn_pdf_panel = QPushButton("Export PDF…")
        self.btn_pdf_panel.setToolTip("Export complete printable PDF report with Schematic, BOM, Charts & Logs (Cmd/Ctrl+P)")
        self._register_help(self.btn_pdf_panel, "export")
        self.btn_pdf_panel.clicked.connect(self._on_export_pdf)
        row_exports.addWidget(self.btn_pdf_panel)

        self.btn_spice = QPushButton("Export SPICE…")
        self._register_help(self.btn_spice, "export")
        self.btn_spice.clicked.connect(self._on_export_spice)
        row_exports.addWidget(self.btn_spice)
        av.addLayout(row_exports)

        row_tools = QHBoxLayout()
        row_tools.setSpacing(6)
        self.btn_mc = QPushButton("Monte Carlo")
        self.btn_mc.clicked.connect(self._on_monte_carlo)
        self._register_help(self.btn_mc, "monte_carlo")
        row_tools.addWidget(self.btn_mc)

        self.btn_export_more = QPushButton("More Exports…")
        exp_menu = polish_menu_popup(QMenu(self))
        self._export_more_menu = exp_menu
        act_pdf_m = QAction("Printable PDF Engineering Report (.pdf)…", self)
        act_pdf_m.triggered.connect(self._on_export_pdf)
        exp_menu.addAction(act_pdf_m)
        exp_menu.addSeparator()
        act_lc_cir = QAction("Passive LC SPICE Netlist (.cir)…", self)
        act_lc_cir.triggered.connect(self._on_export_lc_spice)
        exp_menu.addAction(act_lc_cir)
        act_s2p = QAction("Touchstone S-Parameters (.s2p)…", self)
        act_s2p.triggered.connect(self._on_export_s2p)
        exp_menu.addAction(act_s2p)
        act_csv = QAction("Frequency Response (.csv)…", self)
        act_csv.triggered.connect(self._on_export_csv)
        exp_menu.addAction(act_csv)
        exp_menu.addSeparator()
        act_svg = QAction("Schematic Vector (.svg)…", self)
        act_svg.triggered.connect(self._on_export_svg)
        exp_menu.addAction(act_svg)
        act_png = QAction("Schematic Image (.png)…", self)
        act_png.triggered.connect(self._on_export_png)
        exp_menu.addAction(act_png)
        self.btn_export_more.setMenu(exp_menu)
        self._register_help(self.btn_export_more, "export")
        row_tools.addWidget(self.btn_export_more)
        av.addLayout(row_tools)

        slay.addWidget(act_card)
        slay.addStretch(1)
        self.main_splitter.addWidget(self.left_pane)

        # ---- Pane 1: Center Workbench Splitter (Circuit/BOM/Logs | Charts) ----
        self.work_splitter = HairlineSplitter(Qt.Horizontal, self.main_splitter, palette=self._pal)
        self._hairline_splitters.append(self.work_splitter)
        self.splitter = self.work_splitter  # backwards-compatible alias

        # Panel A: Schematic / BOM / App Logs
        self.circuit_panel = QFrame(self.work_splitter)
        self.circuit_panel.setObjectName("WorkPane")
        self.circuit_panel.setMinimumWidth(260)
        self.top_pane = self.circuit_panel  # backwards-compatible alias
        tlay = QVBoxLayout(self.circuit_panel)
        tlay.setContentsMargins(10, 8, 10, 8)
        tlay.setSpacing(6)

        top_bar = QHBoxLayout()
        top_bar.setContentsMargins(2, 0, 2, 0)
        top_bar.setSpacing(6)
        lbl_circ = QLabel("CIRCUIT", self.circuit_panel)
        lbl_circ.setObjectName("PaneTitle")
        top_bar.addWidget(lbl_circ)
        top_bar.addStretch(1)

        # Schematic-only controls (hidden automatically when BOM or Logs tab is active)
        self.schematic_toolbar = QWidget(self.circuit_panel)
        self.schematic_toolbar.setObjectName("RowWrap")
        st_lay = QHBoxLayout(self.schematic_toolbar)
        st_lay.setContentsMargins(0, 0, 0, 0)
        st_lay.setSpacing(4)

        self.btn_zoom_out = QPushButton("−", self.schematic_toolbar)
        self.btn_zoom_out.setObjectName("PaneActionButton")
        self.btn_zoom_out.setFixedSize(24, 24)
        self.btn_zoom_out.setStyleSheet("padding: 0px;")
        self.btn_zoom_out.setToolTip("Zoom out schematic")
        self.btn_zoom_out.clicked.connect(lambda: self.schematic_view.zoom_out())
        st_lay.addWidget(self.btn_zoom_out)

        self.btn_zoom_in = QPushButton("+", self.schematic_toolbar)
        self.btn_zoom_in.setObjectName("PaneActionButton")
        self.btn_zoom_in.setFixedSize(24, 24)
        self.btn_zoom_in.setStyleSheet("padding: 0px;")
        self.btn_zoom_in.setToolTip("Zoom in schematic")
        self.btn_zoom_in.clicked.connect(lambda: self.schematic_view.zoom_in())
        st_lay.addWidget(self.btn_zoom_in)

        self.btn_fit = QPushButton("Fit", self.schematic_toolbar)
        self.btn_fit.setObjectName("PaneActionButton")
        self.btn_fit.setMinimumWidth(46)
        self.btn_fit.setFixedHeight(24)
        self.btn_fit.setToolTip("Reset schematic zoom to fit (100%)")
        self.btn_fit.clicked.connect(lambda: self.schematic_view.reset_zoom())
        st_lay.addWidget(self.btn_fit)

        self.btn_svg_quick = QPushButton("SVG", self.schematic_toolbar)
        self.btn_svg_quick.setObjectName("PaneActionButton")
        self.btn_svg_quick.setMinimumWidth(42)
        self.btn_svg_quick.setFixedHeight(24)
        self.btn_svg_quick.setToolTip("Export schematic as vector SVG")
        self.btn_svg_quick.clicked.connect(self._on_export_svg)
        st_lay.addWidget(self.btn_svg_quick)

        top_bar.addWidget(self.schematic_toolbar)

        self.btn_max_circuit = QPushButton("⤢", self.circuit_panel)
        self.btn_max_circuit.setObjectName("PaneActionButton")
        self.btn_max_circuit.setFixedSize(26, 24)
        self.btn_max_circuit.setStyleSheet("padding: 0px;")
        self.btn_max_circuit.setToolTip("Expand / restore Circuit & Logs panel")
        self.btn_max_circuit.clicked.connect(lambda: self._toggle_panel_maximize("circuit_only"))
        top_bar.addWidget(self.btn_max_circuit)
        tlay.addLayout(top_bar)

        # Full-width Verification Status Pill (spans one crisp line without narrow multi-line wrapping)
        verify_row = QHBoxLayout()
        verify_row.setContentsMargins(2, 0, 2, 0)
        verify_row.setSpacing(6)
        self.lbl_verify = QLabel("Ready", self.circuit_panel)
        self.lbl_verify.setObjectName("VerifyBadge")
        self.lbl_verify.setWordWrap(True)
        self.lbl_verify.setTextInteractionFlags(Qt.TextSelectableByMouse)
        verify_row.addWidget(self.lbl_verify, 1)
        tlay.addLayout(verify_row)

        # Shared LC Realization Variant Switcher (stays pinned above circuit_tabs across all 4 tabs so tab positions never shift)
        self.bom_variant_bar = QWidget(self.circuit_panel)
        self.bom_variant_bar.setObjectName("RowWrap")
        bv_lay = QHBoxLayout(self.bom_variant_bar)
        bv_lay.setContentsMargins(2, 0, 2, 0)
        bv_lay.setSpacing(4)

        seg_bom = QFrame(self.bom_variant_bar)
        seg_bom.setObjectName("SegTrack")
        sb_lay = QHBoxLayout(seg_bom)
        sb_lay.setContentsMargins(2, 2, 2, 2)
        sb_lay.setSpacing(1)

        self.btn_var_base = QPushButton("ABCD Verified", seg_bom)
        self.btn_var_fit = QPushButton("Discrete Fit", seg_bom)
        self.btn_var_xform = QPushButton("LC Transformed", seg_bom)
        self._bom_var_buttons: dict[str, QPushButton] = {
            "base": self.btn_var_base,
            "fit": self.btn_var_fit,
            "transform": self.btn_var_xform,
        }
        for vkey, vbtn in self._bom_var_buttons.items():
            vbtn.setObjectName("SegButton")
            vbtn.setCheckable(True)
            vbtn.setFixedHeight(22)
            vbtn.setStyleSheet("padding: 1px 6px;")
            vbtn.clicked.connect(lambda _ck=False, k=vkey: self.switch_lc_variant(k))
            self._register_help(vbtn, "bom_variants")
            sb_lay.addWidget(vbtn)
        bv_lay.addWidget(seg_bom, 0)
        bv_lay.addStretch(1)

        self.btn_reset_bom = QPushButton("Reset BOM", self.bom_variant_bar)
        self.btn_reset_bom.setObjectName("PaneActionButton")
        self.btn_reset_bom.setFixedHeight(24)
        self.btn_reset_bom.setToolTip(
            "Clear stored Discrete Fit / LC Transformed schematic & BOM variants and revert to ABCD Verified"
        )
        self.btn_reset_bom.clicked.connect(lambda: self.reset_bom_variants(confirm=True))
        self._register_help(self.btn_reset_bom, "bom_variants")
        bv_lay.addWidget(self.btn_reset_bom, 0)
        self.bom_variant_bar.setVisible(False)
        tlay.addWidget(self.bom_variant_bar)

        self.circuit_tabs = QTabWidget(self.circuit_panel)
        self.circuit_tabs.setObjectName("CircuitTabs")
        self.circuit_tabs.currentChanged.connect(self._update_circuit_tab_controls)
        self.schematic_view = SchematicWidget(self._pal, self.circuit_tabs)
        self.schematic_view.symbol_clicked.connect(self._on_schematic_symbol_clicked)
        self._rounded_viewports.append(
            install_rounded_viewport(self.schematic_view, palette=self._pal, show_border=False)
        )
        self._register_help(self.schematic_view, "edit_parts")
        self.circuit_tabs.addTab(self.schematic_view, "Schematic")

        # Tab 2: Editable Components (BOM) with Edit Selected toolbar
        self.bom_tab = QWidget(self.circuit_tabs)
        bom_tab = self.bom_tab
        bom_lay = QVBoxLayout(bom_tab)
        bom_lay.setContentsMargins(0, 8, 0, 2)
        bom_lay.setSpacing(6)

        bom_bar = QHBoxLayout()
        bom_bar.setSpacing(6)
        lbl_bhint = QLabel("Double-click any row to edit value / Q (syncs schematic, plots & left panel)", bom_tab)
        lbl_bhint.setObjectName("MutedLabel")
        lbl_bhint.setWordWrap(True)
        bom_bar.addWidget(lbl_bhint, 1)

        self.btn_copy_bom = QPushButton("Copy CSV", bom_tab)
        self.btn_copy_bom.setObjectName("PaneActionButton")
        self.btn_copy_bom.setFixedHeight(24)
        self.btn_copy_bom.setToolTip("Copy Bill of Materials table as CSV to clipboard")
        self.btn_copy_bom.clicked.connect(self._on_copy_bom_csv)
        bom_bar.addWidget(self.btn_copy_bom)

        self.btn_edit_bom = QPushButton("Edit Selected…", bom_tab)
        self.btn_edit_bom.setObjectName("PaneActionButton")
        self.btn_edit_bom.setFixedHeight(24)
        self.btn_edit_bom.clicked.connect(self._on_edit_selected_bom)
        bom_bar.addWidget(self.btn_edit_bom)
        bom_lay.addLayout(bom_bar)

        self.bom_table = QTableWidget(0, 8, bom_tab)
        self.bom_table.setHorizontalHeaderLabels(
            ["RefDes", "Element", "Value", "Q / Loss", "Resonance", "Qty", "Ideal", "Δ / Status"]
        )
        polish_data_table(
            self.bom_table,
            row_height=26,
            alternating=True,
            show_vertical_header=False,
        )
        hdr_bom = self.bom_table.horizontalHeader()
        hdr_bom.setSectionResizeMode(QHeaderView.Interactive)
        hdr_bom.setStretchLastSection(True)
        hdr_bom.setMinimumSectionSize(44)
        self.bom_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.bom_table.setSelectionMode(QTableWidget.SingleSelection)
        self.bom_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.bom_table.cellDoubleClicked.connect(self._on_bom_row_activated)
        self._register_help(self.bom_table, "edit_parts")
        bom_lay.addWidget(self.bom_table, 1)
        self.circuit_tabs.addTab(bom_tab, "BOM")

        # Tab 3: App Logs & Equivalent CLI Output
        self.logs_tab = QWidget(self.circuit_tabs)
        log_lay = QVBoxLayout(self.logs_tab)
        log_lay.setContentsMargins(0, 8, 0, 2)
        log_lay.setSpacing(6)

        cli_row = QHBoxLayout()
        cli_row.setSpacing(6)
        lbl_cli = QLabel("CLI:", self.logs_tab)
        lbl_cli.setObjectName("MutedLabel")
        cli_row.addWidget(lbl_cli)

        self.cli_cmd_edit = QLineEdit(self.logs_tab)
        self.cli_cmd_edit.setObjectName("CliBar")
        self.cli_cmd_edit.setReadOnly(True)
        self.cli_cmd_edit.setPlaceholderText("Equivalent filterbench CLI command")
        self._register_help(self.cli_cmd_edit, "logs")
        cli_row.addWidget(self.cli_cmd_edit, 1)

        btn_copy_cli = QPushButton("Copy CLI", self.logs_tab)
        btn_copy_cli.setObjectName("PaneActionButton")
        btn_copy_cli.setFixedHeight(24)
        btn_copy_cli.clicked.connect(self._copy_cli_command)
        self.btn_copy_cli = btn_copy_cli
        cli_row.addWidget(btn_copy_cli)
        log_lay.addLayout(cli_row)

        log_bar = QHBoxLayout()
        log_bar.setSpacing(6)
        self.lbl_log_count = QLabel("0 entries", self.logs_tab)
        self.lbl_log_count.setObjectName("MutedLabel")
        log_bar.addWidget(self.lbl_log_count)
        log_bar.addStretch(1)

        btn_copy_log = QPushButton("Copy Log", self.logs_tab)
        btn_copy_log.setObjectName("PaneActionButton")
        btn_copy_log.setFixedHeight(24)
        btn_copy_log.clicked.connect(self._copy_logs)
        self.btn_copy_log = btn_copy_log
        log_bar.addWidget(btn_copy_log)

        btn_save_log = QPushButton("Save Log…", self.logs_tab)
        btn_save_log.setObjectName("PaneActionButton")
        btn_save_log.setFixedHeight(24)
        btn_save_log.clicked.connect(self._save_logs)
        log_bar.addWidget(btn_save_log)

        btn_clear_log = QPushButton("Clear", self.logs_tab)
        btn_clear_log.setObjectName("PaneActionButton")
        btn_clear_log.setFixedHeight(24)
        btn_clear_log.clicked.connect(self._clear_logs)
        log_bar.addWidget(btn_clear_log)
        log_lay.addLayout(log_bar)

        self.log_view = QPlainTextEdit(self.logs_tab)
        self.log_view.setObjectName("LogConsole")
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self._register_help(self.log_view, "logs")
        log_lay.addWidget(self.log_view, 1)

        self.circuit_tabs.addTab(self.logs_tab, "Logs")

        # Tab 4: Transfer Function H(s) / H(z) & Pole-Zero Readout (core/tf.py)
        self.tf_tab = QWidget(self.circuit_tabs)
        tf_lay = QVBoxLayout(self.tf_tab)
        tf_lay.setContentsMargins(0, 8, 0, 2)
        tf_lay.setSpacing(6)

        tf_bar = QHBoxLayout()
        tf_bar.setSpacing(6)
        self.lbl_tf_title = QLabel("Transfer Function H(s) / H(z) & Pole-Zero Table", self.tf_tab)
        self.lbl_tf_title.setObjectName("MutedLabel")
        self.lbl_tf_title.setWordWrap(True)
        tf_bar.addWidget(self.lbl_tf_title, 1)

        btn_copy_tf = QPushButton("Copy TF", self.tf_tab)
        btn_copy_tf.setObjectName("PaneActionButton")
        btn_copy_tf.setFixedHeight(24)
        btn_copy_tf.clicked.connect(self._copy_tf)
        self.btn_copy_tf = btn_copy_tf
        tf_bar.addWidget(btn_copy_tf)
        tf_lay.addLayout(tf_bar)

        self.tf_view = QPlainTextEdit(self.tf_tab)
        self.tf_view.setObjectName("LogConsole")
        self.tf_view.setReadOnly(True)
        self.tf_view.setLineWrapMode(QPlainTextEdit.WidgetWidth)
        self._register_help(self.tf_view, "tf")
        tf_lay.addWidget(self.tf_view, 1)

        self.circuit_tabs.addTab(self.tf_tab, "TF")
        tlay.addWidget(self.circuit_tabs, 1)

        self.work_splitter.addWidget(self.circuit_panel)

        # Panel B: Dedicated Charts Panel
        self.chart_panel = QFrame(self.work_splitter)
        self.chart_panel.setObjectName("WorkPane")
        self.chart_panel.setMinimumWidth(310)
        blay = QVBoxLayout(self.chart_panel)
        blay.setContentsMargins(10, 8, 10, 8)
        blay.setSpacing(5)

        chart_head = QHBoxLayout()
        chart_head.setContentsMargins(2, 0, 2, 0)
        chart_head.setSpacing(6)
        lbl_ch = QLabel("CHARTS & ANALYSIS", self.chart_panel)
        lbl_ch.setObjectName("PaneTitle")
        chart_head.addWidget(lbl_ch)
        chart_head.addStretch(1)

        self.btn_export_chart = QPushButton("Export", self.chart_panel)
        self.btn_export_chart.setObjectName("PaneMenuButton")
        self.btn_export_chart.setFixedHeight(24)
        self.btn_export_chart.setToolTip("Export active chart image (PNG/SVG), copy to clipboard, or export chart data")
        self._chart_export_menu = polish_menu_popup(QMenu(self.btn_export_chart))
        self.btn_export_chart.setMenu(self._chart_export_menu)
        chart_head.addWidget(self.btn_export_chart)

        self.btn_detach_charts = QPushButton("Detach", self.chart_panel)
        self.btn_detach_charts.setObjectName("PaneActionButton")
        self.btn_detach_charts.setCheckable(True)
        self.btn_detach_charts.setFixedHeight(24)
        self.btn_detach_charts.setToolTip("Detach Charts panel into a separate window for multi-monitor workflows")
        self.btn_detach_charts.clicked.connect(lambda _c=False: self.toggle_chart_detached())
        chart_head.addWidget(self.btn_detach_charts)

        self.btn_max_charts = QPushButton("⤢", self.chart_panel)
        self.btn_max_charts.setObjectName("PaneActionButton")
        self.btn_max_charts.setFixedSize(26, 24)
        self.btn_max_charts.setStyleSheet("padding: 0px;")
        self.btn_max_charts.setToolTip("Expand / restore Charts panel")
        self.btn_max_charts.clicked.connect(lambda: self._toggle_panel_maximize("charts_only"))
        chart_head.addWidget(self.btn_max_charts)
        blay.addLayout(chart_head)

        overlay_bar = QFrame(self.chart_panel)
        overlay_bar.setObjectName("OverlayBar")
        olay = QHBoxLayout(overlay_bar)
        olay.setContentsMargins(2, 2, 2, 2)
        olay.setSpacing(8)

        self.ck_base = BlueCheckBox("Base", palette=self._pal)
        self.ck_base.setToolTip("Show ideal lossless Base reference overlay")
        self.ck_base.setChecked(True)
        self.ck_s21 = BlueCheckBox("S21", palette=self._pal)
        self.ck_s21.setToolTip("Show S21 / |H(f)| transmission curve")
        self.ck_s21.setChecked(True)
        self.ck_s11 = BlueCheckBox("S11", palette=self._pal)
        self.ck_s11.setToolTip("Show S11 input return loss curve")
        self.ck_s11.setChecked(True)
        self.ck_lin_freq = BlueCheckBox("Lin Freq", palette=self._pal)
        self.ck_lin_freq.setToolTip("Switch frequency axis between logarithmic and linear")
        self.ck_lin_freq.setChecked(False)
        self.ck_gd = BlueCheckBox("Delay", palette=self._pal)
        self.ck_gd.setToolTip("Include Group Delay subplot in All (Split) Bode view")
        self.ck_gd.setChecked(True)
        self.ck_markers = BlueCheckBox("Points", palette=self._pal)
        self.ck_markers.setToolTip("Show derived synthesis & analysis special points on charts")
        self.ck_markers.setChecked(True)
        for ck in (self.ck_base, self.ck_s21, self.ck_s11, self.ck_lin_freq, self.ck_gd, self.ck_markers):
            self._themed_toggles.append(ck)
            ck.toggled.connect(self._on_overlay_toggled)
            olay.addWidget(ck)
        olay.addStretch(1)
        blay.addWidget(overlay_bar)

        # Compact Plot Frequency Span bar (Auto Span / Min Freq / Max Freq)
        span_bar = QFrame(self.chart_panel)
        span_bar.setObjectName("OverlayBar")
        sp_lay = QHBoxLayout(span_bar)
        sp_lay.setContentsMargins(2, 2, 2, 2)
        sp_lay.setSpacing(6)

        self.ck_auto_span = BlueCheckBox("Auto Span", palette=self._pal)
        self.ck_auto_span.setChecked(True)
        self.ck_auto_span.setToolTip("Automatically fit sweep span around filter cutoff / band edges")
        self._themed_toggles.append(self.ck_auto_span)
        self.ck_auto_span.toggled.connect(self._on_span_changed)
        self._register_help(self.ck_auto_span, "span")
        sp_lay.addWidget(self.ck_auto_span)

        lbl_fmin = QLabel("Min:", span_bar)
        lbl_fmin.setObjectName("MutedLabel")
        sp_lay.addWidget(lbl_fmin)
        self.sp_fmin = _UnitSpinBox(
            FREQ_UNITS, min_base=1e-3, max_base=1e12, default_base=100.0, decimals=3
        )
        self.sp_fmin.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_fmin.spin.setStyleSheet("padding: 3px 6px;")
        self.sp_fmin.spin.setMinimumWidth(52)
        self.sp_fmin.unit_combo.setFixedWidth(68)
        self.sp_fmin.setMaximumWidth(128)
        self.sp_fmin.setEnabled(False)
        self.sp_fmin.valueChanged.connect(self._on_span_changed)
        self._register_help(self.sp_fmin, "span")
        sp_lay.addWidget(self.sp_fmin)

        lbl_fmax = QLabel("Max:", span_bar)
        lbl_fmax.setObjectName("MutedLabel")
        sp_lay.addWidget(lbl_fmax)
        self.sp_fmax = _UnitSpinBox(
            FREQ_UNITS, min_base=1e-3, max_base=1e12, default_base=20000.0, decimals=3
        )
        self.sp_fmax.spin.setButtonSymbols(QAbstractSpinBox.NoButtons)
        self.sp_fmax.spin.setStyleSheet("padding: 3px 6px;")
        self.sp_fmax.spin.setMinimumWidth(52)
        self.sp_fmax.unit_combo.setFixedWidth(68)
        self.sp_fmax.setMaximumWidth(128)
        self.sp_fmax.setEnabled(False)
        self.sp_fmax.valueChanged.connect(self._on_span_changed)
        self._register_help(self.sp_fmax, "span")
        sp_lay.addWidget(self.sp_fmax)

        sp_lay.addStretch(1)
        blay.addWidget(span_bar)

        # Conditional Touchstone (.s2p/.s1p) overlay banner (hidden until imported)
        self.s2p_chip = QFrame(self.chart_panel)
        self.s2p_chip.setObjectName("OverlayBar")
        s2p_lay = QHBoxLayout(self.s2p_chip)
        s2p_lay.setContentsMargins(8, 3, 6, 3)
        s2p_lay.setSpacing(6)
        self.lbl_s2p_overlay = QLabel("", self.s2p_chip)
        self.lbl_s2p_overlay.setObjectName("VerifyBadge")
        s2p_lay.addWidget(self.lbl_s2p_overlay, 1)
        self.btn_clear_s2p = QPushButton("Clear ✕", self.s2p_chip)
        self.btn_clear_s2p.setObjectName("PaneActionButton")
        self.btn_clear_s2p.setFixedHeight(22)
        self.btn_clear_s2p.setToolTip("Clear Touchstone .s2p overlay")
        self.btn_clear_s2p.clicked.connect(self.clear_touchstone_overlay)
        s2p_lay.addWidget(self.btn_clear_s2p, 0)
        self.s2p_chip.setVisible(False)
        blay.addWidget(self.s2p_chip)

        # Conditional Filter-vs-Filter Compare overlay banner (hidden until pinned)
        self.compare_chip = QFrame(self.chart_panel)
        self.compare_chip.setObjectName("OverlayBar")
        cmp_lay = QHBoxLayout(self.compare_chip)
        cmp_lay.setContentsMargins(2, 2, 2, 2)
        cmp_lay.setSpacing(6)
        self.lbl_compare_overlay = QLabel("", self.compare_chip)
        self.lbl_compare_overlay.setObjectName("VerifyBadge")
        cmp_lay.addWidget(self.lbl_compare_overlay, 1)
        self.btn_clear_compare = QPushButton("Clear ✕", self.compare_chip)
        self.btn_clear_compare.setObjectName("PaneActionButton")
        self.btn_clear_compare.setFixedHeight(22)
        self.btn_clear_compare.setToolTip("Clear pinned Filter-vs-Filter comparison overlay")
        self.btn_clear_compare.clicked.connect(self.clear_compare_overlay)
        cmp_lay.addWidget(self.btn_clear_compare, 0)
        self.compare_chip.setVisible(False)
        blay.addWidget(self.compare_chip)

        blay.addSpacing(2)
        self.info_zone = QFrame(self.chart_panel)
        self.info_zone.setObjectName("ChartSummaryZone")
        self.info_zone.setProperty("state", "normal")
        iz_lay = QVBoxLayout(self.info_zone)
        iz_lay.setContentsMargins(10, 7, 10, 7)
        iz_lay.setSpacing(2)
        self.lbl_info = QLabel(tr("Ready.", self._language), self.info_zone)
        self.lbl_info.setObjectName("ChartSummaryLabel")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setTextFormat(Qt.RichText)
        self.lbl_info.setTextInteractionFlags(Qt.TextSelectableByMouse)
        iz_lay.addWidget(self.lbl_info)
        blay.addWidget(self.info_zone)
        blay.addSpacing(2)

        self.tabs = QTabWidget(self.chart_panel)
        self.canvases: dict[str, PlotCanvas] = {
            "bode": PlotCanvas(self._pal, language=self._language),
            "smith": PlotCanvas(self._pal, language=self._language),
            "polar": PlotCanvas(self._pal, language=self._language),
            "pz": PlotCanvas(self._pal, language=self._language),
            "time": PlotCanvas(self._pal, language=self._language),
        }
        for _cv in self.canvases.values():
            self._rounded_viewports.append(
                install_rounded_viewport(_cv, palette=self._pal, show_border=False)
            )
            _cv.pins_changed.connect(lambda _n: self._sync_chart_toolbar_state())
            _cv.view_changed.connect(lambda _z: self._sync_chart_toolbar_state())

        # Shared single-row on-chart control bar (adapts cleanly if squeezed narrow)
        self._chart_ctrl_widget = _ChartControlBar(self.tabs)

        # Bode subplot view switcher (shown on Bode tab only)
        self._bode_seg = QFrame(self._chart_ctrl_widget)
        self._bode_seg.setObjectName("SegTrack")
        bs_lay = QHBoxLayout(self._bode_seg)
        bs_lay.setContentsMargins(2, 2, 2, 2)
        bs_lay.setSpacing(2)

        self._bode_group = QButtonGroup(self)
        self._bode_group.setExclusive(True)
        self._bode_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("all", "All", "Show Magnitude, Phase, and Group Delay stacked together"),
            ("mag", "Mag", "Show Magnitude (S21 / S11 / Base) at full pane height"),
            ("phase", "Phase", "Show unwrapped Phase at full pane height"),
            ("gd", "Delay", "Show Group Delay at full pane height"),
        ):
            btn = QPushButton(label, self._bode_seg)
            btn.setObjectName("SegButton")
            btn.setCheckable(True)
            btn.setFixedHeight(22)
            btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, k=key: self._set_bode_view(k))
            self._register_help(btn, "bode_view")
            self._bode_group.addButton(btn)
            self._bode_buttons[key] = btn
            bs_lay.addWidget(btn)

        # Time & Ringing subplot view switcher (shown on Time & Ringing tab only)
        self._time_seg = QFrame(self._chart_ctrl_widget)
        self._time_seg.setObjectName("SegTrack")
        ts_lay = QHBoxLayout(self._time_seg)
        ts_lay.setContentsMargins(2, 2, 2, 2)
        ts_lay.setSpacing(2)

        self._time_group = QButtonGroup(self)
        self._time_group.setExclusive(True)
        self._time_buttons: dict[str, QPushButton] = {}
        for key, label, tip in (
            ("all", "All", "Show Step Response and Impulse / Ringing stacked together"),
            ("step", "Step", "Show Step Response at full pane height"),
            ("impulse", "Impulse", "Show Impulse / Filter Ringing at full pane height"),
        ):
            btn = QPushButton(label, self._time_seg)
            btn.setObjectName("SegButton")
            btn.setCheckable(True)
            btn.setFixedHeight(22)
            btn.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c=False, k=key: self._set_time_view(k))
            self._register_help(btn, "bode_view")
            self._time_group.addButton(btn)
            self._time_buttons[key] = btn
            ts_lay.addWidget(btn)
        self._time_seg.setVisible(False)

        self.ck_clip_gd = BlueCheckBox("Clip GD", palette=self._pal)
        self.ck_clip_gd.setParent(self._chart_ctrl_widget)
        self.ck_clip_gd.setChecked(True)
        self.ck_clip_gd.setToolTip(
            "Clip deep negative finite-Q group-delay spikes at transmission zeros so the passband stays readable "
            "(uncheck to inspect full negative spikes)"
        )
        self._themed_toggles.append(self.ck_clip_gd)
        self.ck_clip_gd.toggled.connect(self._on_overlay_toggled)

        self.btn_pin_compare = QPushButton("Pin Compare", self._chart_ctrl_widget)
        self.btn_pin_compare.setObjectName("PaneActionButton")
        self.btn_pin_compare.setFixedHeight(22)
        self.btn_pin_compare.setToolTip("Pin current filter response as a dashed reference overlay to compare against other designs")
        self.btn_pin_compare.clicked.connect(self.pin_compare_overlay)
        self._register_help(self.btn_pin_compare, "compare")

        self.btn_chart_clear_pins = QPushButton("Clear Pins", self._chart_ctrl_widget)
        self.btn_chart_clear_pins.setObjectName("ToolButton")
        self.btn_chart_clear_pins.setFixedHeight(22)
        self.btn_chart_clear_pins.setEnabled(False)
        self.btn_chart_clear_pins.setToolTip("Clear all pinned points on the active chart (Esc / Right-click)")
        self.btn_chart_clear_pins.clicked.connect(lambda: self._active_chart_canvas().clear_pins())

        self.btn_chart_zoom_out = QPushButton("−", self._chart_ctrl_widget)
        self.btn_chart_zoom_out.setObjectName("PaneActionButton")
        self.btn_chart_zoom_out.setFixedSize(22, 22)
        self.btn_chart_zoom_out.setStyleSheet("padding: 0px;")
        self.btn_chart_zoom_out.setToolTip("Zoom out active chart (-)")
        self.btn_chart_zoom_out.clicked.connect(lambda: self._active_chart_canvas().zoom_out())

        self.btn_chart_zoom_in = QPushButton("+", self._chart_ctrl_widget)
        self.btn_chart_zoom_in.setObjectName("PaneActionButton")
        self.btn_chart_zoom_in.setFixedSize(22, 22)
        self.btn_chart_zoom_in.setStyleSheet("padding: 0px;")
        self.btn_chart_zoom_in.setToolTip("Zoom in active chart (+)")
        self.btn_chart_zoom_in.clicked.connect(lambda: self._active_chart_canvas().zoom_in())

        self.btn_chart_fit = QPushButton("Fit", self._chart_ctrl_widget)
        self.btn_chart_fit.setObjectName("PaneActionButton")
        self.btn_chart_fit.setMinimumWidth(38)
        self.btn_chart_fit.setFixedHeight(22)
        self.btn_chart_fit.setToolTip("Reset chart zoom and pan (R / Double-click)")
        self.btn_chart_fit.clicked.connect(lambda: self._active_chart_canvas().reset_view())

        self._chart_ctrl_widget.set_groups(
            view_widgets=[self._bode_seg, self._time_seg, self.ck_clip_gd],
            compare_widget=self.btn_pin_compare,
            right_widgets=[
                self.btn_chart_clear_pins,
                self.btn_chart_zoom_out,
                self.btn_chart_zoom_in,
                self.btn_chart_fit,
            ],
        )

        self._chart_ctrl_hosts: dict[str, QVBoxLayout] = {}

        def _wrap_chart_tab(tab_key: str, canvas: PlotCanvas) -> QWidget:
            page = QWidget(self.tabs)
            play = QVBoxLayout(page)
            play.setContentsMargins(0, 3, 0, 0)
            play.setSpacing(2)
            slot = QVBoxLayout()
            slot.setContentsMargins(0, 0, 0, 0)
            slot.setSpacing(0)
            self._chart_ctrl_hosts[tab_key] = slot
            play.addLayout(slot)
            play.addWidget(canvas, 1)
            return page

        self.tabs.addTab(_wrap_chart_tab("bode", self.canvases["bode"]), "Bode")
        self.tabs.addTab(_wrap_chart_tab("smith", self.canvases["smith"]), "Smith")
        self.tabs.addTab(_wrap_chart_tab("polar", self.canvases["polar"]), "Polar")
        self.tabs.addTab(_wrap_chart_tab("pz", self.canvases["pz"]), "P-Z / Taps")
        self.tabs.addTab(_wrap_chart_tab("time", self.canvases["time"]), "Time && Ringing")
        self._mount_chart_controls("bode")
        # Live cursor tracking renders directly inside each chart window (not bottom status bar)
        self.tabs.currentChanged.connect(self._on_tab_changed)
        blay.addWidget(self.tabs, 1)

        self.lbl_chart_desc = QLabel(CHART_DESC["bode"])
        self.lbl_chart_desc.setObjectName("MutedLabel")
        self.lbl_chart_desc.setWordWrap(True)
        blay.addWidget(self.lbl_chart_desc)

        self.work_splitter.addWidget(self.chart_panel)
        self.main_splitter.addWidget(self.work_splitter)

        # ---- Pane 2: Right-Side IDE Sidebar (Context Help | AI Copilot) ----
        self.right_pane = QFrame(self.main_splitter)
        self.right_pane.setObjectName("RightSidePane")
        self.right_pane.setMinimumWidth(236)
        rp_lay = QVBoxLayout(self.right_pane)
        rp_lay.setContentsMargins(10, 8, 10, 8)
        rp_lay.setSpacing(8)

        rp_head = QHBoxLayout()
        rp_head.setSpacing(6)
        self.lbl_rp_title = QLabel("CONTEXT HELP", self.right_pane)
        self.lbl_rp_title.setObjectName("PaneTitle")
        rp_head.addWidget(self.lbl_rp_title, 1)

        btn_rp_hide = QPushButton("×", self.right_pane)
        btn_rp_hide.setObjectName("ToolButton")
        btn_rp_hide.setFixedSize(22, 22)
        btn_rp_hide.setStyleSheet("padding: 0px;")
        btn_rp_hide.setToolTip("Hide Right Context Help Pane (Shift+F1)")
        btn_rp_hide.clicked.connect(lambda: self.btn_context_help.setChecked(False))
        rp_head.addWidget(btn_rp_hide)
        rp_lay.addLayout(rp_head)

        self.right_stack = QStackedWidget(self.right_pane)
        self.right_stack.setContentsMargins(0, 0, 0, 0)

        # Page 0: Context Help
        self._right_help_page = QWidget(self.right_stack)
        self._right_help_page.setObjectName("RowWrap")
        help_page_lay = QVBoxLayout(self._right_help_page)
        help_page_lay.setContentsMargins(0, 0, 0, 0)
        help_page_lay.setSpacing(8)

        self.context_help_card = QFrame(self._right_help_page)
        self.context_help_card.setObjectName("ContextHelpCard")
        ch_lay = QVBoxLayout(self.context_help_card)
        ch_lay.setContentsMargins(0, 2, 0, 2)
        ch_lay.setSpacing(8)

        ctx_scroll = QScrollArea(self.context_help_card)
        ctx_scroll.setWidgetResizable(True)
        ctx_scroll.setFrameShape(QFrame.NoFrame)
        ctx_inner = QWidget(ctx_scroll)
        ctx_inner.setObjectName("RowWrap")
        ctx_inner_lay = QVBoxLayout(ctx_inner)
        ctx_inner_lay.setContentsMargins(0, 2, 2, 2)
        ctx_inner_lay.setSpacing(6)

        self.lbl_ctx_title = QLabel("CONTEXT HELP · Filter Domain", ctx_inner)
        self.lbl_ctx_title.setObjectName("ContextHelpTitle")
        self.lbl_ctx_title.setWordWrap(True)
        self.lbl_ctx_title.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        self.lbl_ctx_title.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        ctx_inner_lay.addWidget(self.lbl_ctx_title)

        self.lbl_context_help = QLabel(ctx_inner)
        self.lbl_context_help.setWordWrap(True)
        self.lbl_context_help.setTextFormat(Qt.RichText)
        self.lbl_context_help.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        ctx_inner_lay.addWidget(self.lbl_context_help)
        ctx_inner_lay.addStretch(1)
        ctx_scroll.setWidget(ctx_inner)
        ch_lay.addWidget(ctx_scroll, 1)

        self.btn_ctx_docs = QPushButton("Open in Documentation →", self.context_help_card)
        self.btn_ctx_docs.setObjectName("PaneActionButton")
        self.btn_ctx_docs.setFixedHeight(26)
        self.btn_ctx_docs.clicked.connect(self._open_context_in_docs)
        ch_lay.addWidget(self.btn_ctx_docs)
        help_page_lay.addWidget(self.context_help_card, 1)

        # Quick-topic reference pills in right sidebar (compact non-clipping ChipBtn grid)
        topics_box = QGroupBox("QUICK TOPICS", self._right_help_page)
        tgrid = QGridLayout(topics_box)
        tgrid.setContentsMargins(0, 4, 0, 2)
        tgrid.setSpacing(5)
        quick_topics = [
            ("analog_mode", "Topologies"),
            ("lc_transforms", "LC Transforms"),
            ("discrete_fit", "Discrete Fit"),
            ("monte_carlo", "MC / Sens"),
            ("parasitics", "Parasitics"),
            ("eseries_l", "E-Series"),
            ("bom_variants", "BOM Modes"),
            ("ringing", "Ringing"),
            ("edit_parts", "Edit Parts"),
            ("compare", "Compare/s2p"),
            ("batch", "Batch CLI"),
            ("ai_copilot", "AI Copilot"),
        ]
        for idx, (tkey, tlabel) in enumerate(quick_topics):
            tb = QPushButton(tlabel, topics_box)
            tb.setObjectName("ChipBtn")
            tb.setFixedHeight(24)
            tb.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            tb.clicked.connect(lambda _c=False, k=tkey: self.show_context_help(k))
            tgrid.addWidget(tb, idx // 2, idx % 2)
        help_page_lay.addWidget(topics_box)

        tip_box = QFrame(self._right_help_page)
        tip_box.setObjectName("HelpTipBox")
        tip_lay = QVBoxLayout(tip_box)
        tip_lay.setContentsMargins(0, 8, 0, 2)
        lbl_tip = QLabel(TIPS_HTML_EN, tip_box)
        self.lbl_tip = lbl_tip
        lbl_tip.setObjectName("MutedLabel")
        lbl_tip.setWordWrap(True)
        lbl_tip.setTextFormat(Qt.RichText)
        tip_lay.addWidget(lbl_tip)
        help_page_lay.addWidget(tip_box)
        self.right_stack.addWidget(self._right_help_page)

        # Page 1: Internal AI Copilot Panel
        if self._settings_path is not None and self._settings_path != default_settings_path():
            _tstore = ThreadStore(self._settings_path.parent / "ai_threads")
        elif self._settings_path is None and os.environ.get("PYTEST_CURRENT_TEST"):
            _tstore = ThreadStore(Path(tempfile.mkdtemp(prefix="fb_ai_threads_")))
        else:
            _tstore = ThreadStore()
        self.copilot_panel = CopilotPanelWidget(
            self.right_stack,
            palette=self._pal,
            lang=self._language,
            thread_store=_tstore,
            opencode_json=self._settings.ai_opencode_config,
            active_model=self._settings.ai_active_model,
            reasoning_effort=self._settings.ai_reasoning_effort,
            max_steps=self._settings.ai_max_steps,
            workspace_dir=self._settings.ai_workspace_dir,
            permissions=self._settings.ai_permissions,
            project_provider=self._copilot_project_provider,
        )
        self.copilot_panel.document_mutated.connect(self._on_copilot_document_mutated)
        self.copilot_panel.open_settings_requested.connect(
            lambda: self.open_settings(scroll_to_ai=True)
        )
        self.copilot_panel.active_model_changed.connect(self._on_copilot_model_changed)
        self.copilot_panel.effort_changed.connect(self._on_copilot_effort_changed)
        self.copilot_panel.workspace_dir_changed.connect(self._on_copilot_workspace_changed)
        self.copilot_panel.permissions_changed.connect(self._on_copilot_permissions_changed)
        self.right_stack.addWidget(self.copilot_panel)

        rp_lay.addWidget(self.right_stack, 1)

        self.main_splitter.addWidget(self.right_pane)
        self.main_splitter.setStretchFactor(0, 0)
        self.main_splitter.setStretchFactor(1, 1)
        self.main_splitter.setStretchFactor(2, 0)
        self.main_splitter.setSizes([354, 842, 244])
        self.work_splitter.setSizes([390, 466])

        # Status bar (stays empty at startup; updated on cursor/export/project I/O)
        self.statusBar().showMessage("")

        # Floating auto-hiding toast confirmation pill (for Save / PDF Export / etc.)
        self.toast = ToastNotification(self, palette=self._pal)

        # Visibility signals
        self.cb_domain.currentIndexChanged.connect(self._sync_visibility)
        self.cb_approx.currentIndexChanged.connect(self._sync_visibility)
        self.cb_type.currentIndexChanged.connect(self._sync_visibility)
        self.cb_window.currentIndexChanged.connect(self._sync_visibility)
        self.cb_analog_mode.currentIndexChanged.connect(self._sync_visibility)
        self.ck_auto_order.toggled.connect(self._sync_visibility)
        self.sp_order.valueChanged.connect(self._sync_visibility)
        self.sp_order.valueSnapped.connect(self._on_order_snapped)
        self.sp_taps.valueSnapped.connect(self._on_taps_snapped)
        self.ck_asym.toggled.connect(self._sync_visibility)
        self.ck_ql.toggled.connect(lambda on: self.sp_ql.setEnabled(on))
        self.ck_qc.toggled.connect(lambda on: self.sp_qc.setEnabled(on))
        self.ck_rl_follow.toggled.connect(self._on_rl_follow_toggled)
        self.sp_r0.valueChanged.connect(self._on_r0_value_changed)
        self.ck_end_coupled.toggled.connect(self._sync_visibility)
        self.ck_coupled_auto_l.toggled.connect(self._sync_visibility)
        self.ck_parasitics.toggled.connect(self._sync_visibility)
        self.ck_srf.toggled.connect(lambda on: self.sp_srf.setEnabled(on))
        self.ck_esl.toggled.connect(lambda on: self.sp_esl.setEnabled(on))

        # Parameter-change tracking (marks project dirty AND flags Pending Synthesis!)
        for cb in (
            self.cb_domain, self.cb_approx, self.cb_type, self.cb_analog_mode,
            self.cb_eseries_l, self.cb_eseries_c, self.cb_active_stage_topo,
            self.cb_active_eseries_r, self.cb_active_eseries_c,
            self.cb_method, self.cb_window,
        ):
            cb.currentIndexChanged.connect(self._on_param_edited)
        for sp in (
            self.sp_order, self.sp_order_hi, self.sp_cutoff, self.sp_cutoff2,
            self.sp_rp, self.sp_rs, self.sp_fstop, self.sp_r0, self.sp_rl, self.sp_ql,
            self.sp_qc, self.sp_coupled_l, self.sp_dcr, self.sp_srf, self.sp_esl,
            self.sp_cap_nf, self.sp_notch_q, self.sp_fs, self.sp_taps, self.sp_beta,
        ):
            sp.valueChanged.connect(self._on_param_edited)
        self.ed_notches.textChanged.connect(self._on_param_edited)
        for ck in (
            self.ck_auto_order, self.ck_asym, self.ck_rl_follow, self.ck_ql, self.ck_qc, self.ck_q_const,
            self.ck_balanced, self.ck_end_coupled, self.ck_coupled_auto_l, self.ck_swap_end_lc,
            self.ck_parasitics, self.ck_srf, self.ck_esl,
        ):
            ck.toggled.connect(self._on_param_edited)

        # Block mouse-wheel / trackpad scroll from changing field values so panels scroll cleanly
        disable_wheel_scroll(self)

    def _on_r0_value_changed(self, val: float) -> None:
        if self.ck_rl_follow.isChecked():
            self.sp_rl.blockSignals(True)
            try:
                self.sp_rl.setValue(float(val))
            finally:
                self.sp_rl.blockSignals(False)

    def _on_rl_follow_toggled(self, linked: bool) -> None:
        self.sp_rl.setEnabled(not linked)
        if linked:
            self.sp_rl.blockSignals(True)
            try:
                self.sp_rl.setValue(float(self.sp_r0.value()))
            finally:
                self.sp_rl.blockSignals(False)

    def _effective_r_load(self) -> float | None:
        """Return explicit load impedance ``R_L`` when unlinked, or ``None`` when following ``R_S``."""
        if self.ck_rl_follow.isChecked():
            return None
        return float(self.sp_rl.value())

    def _freq_spin(self, default: float) -> _UnitSpinBox:
        return _UnitSpinBox(
            FREQ_UNITS, min_base=1e-3, max_base=1e12, default_base=default, decimals=6
        )

    def _register_help(self, widget: QWidget, key: str) -> None:
        """Bind ``widget`` hover/focus to the Right Context Help sidebar (EMFieldBench layout).

        Long explanatory HTML essays live exclusively in the Context Help sidebar
        and ``whatsThis`` — popup tooltips stay compact, single-line, and never
        clobber interactive canvas/element tooltips.
        """
        tip = HELP.get(key, "")
        targets: list[QWidget] = [widget]
        if isinstance(widget, _UnitSpinBox):
            targets.extend([widget.spin, widget.unit_combo])
            le = widget.spin.lineEdit()
            if le is not None:
                targets.append(le)
        elif hasattr(widget, "lineEdit") and callable(widget.lineEdit):
            le = widget.lineEdit()
            if le is not None:
                targets.append(le)
        for t in targets:
            if tip:
                t.setWhatsThis(tip)
            self._help_widgets[t] = key
            t.installEventFilter(self)

    def _add_row(self, form: QFormLayout, key: str, label: str, widget: QWidget) -> None:
        self._register_help(widget, key)
        form.addRow(label, widget)
        self.rows[key] = widget
        self._row_forms[key] = (form, widget)

    def _set_row_visible(self, key: str, visible: bool) -> None:
        form, widget = self._row_forms[key]
        form.setRowVisible(widget, visible)

    # ------------------------------------------------------------------
    # Pending-Synthesis Change Detection
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Undo / Revert & Redo History Stack
    # ------------------------------------------------------------------

    def _capture_snapshot(self, label: str = "Edit") -> dict[str, Any]:
        src_mode = str(self._lc_bom_meta.get("source_mode") or "")
        is_custom_lc = (
            self._last_lc_real is not None
            and (
                self.lbl_verify.text().startswith("✎")
                or src_mode in ("manual", "fit", "transform")
            )
        )
        is_manual_st = (
            self._last_st is not None
            and self.lbl_verify.text().startswith("✎")
        )
        return {
            "label": label,
            "params": dict(self.export_project().params),
            "manual_lc": (
                _dc_replace(self._last_lc_real, elements=list(self._last_lc_real.elements))
                if is_custom_lc
                else None
            ),
            "lc_bom_meta": dict(self._lc_bom_meta) if is_custom_lc else None,
            "verify_label": self.lbl_verify.text() if is_custom_lc else "",
            "active_lc_variant": self._active_lc_variant,
            "manual_st": (
                _dc_replace(self._last_st, elements=list(self._last_st.elements))
                if is_manual_st
                else None
            ),
        }

    def _record_undo_step(self, label: str = "Edit") -> None:
        if self._restoring_history or self._current_snapshot is None:
            return
        new_snap = self._capture_snapshot(label)
        cur = self._current_snapshot
        same = (
            new_snap["params"] == cur["params"]
            and new_snap["manual_lc"] == cur["manual_lc"]
            and new_snap.get("lc_bom_meta") == cur.get("lc_bom_meta")
            and new_snap["manual_st"] == cur["manual_st"]
        )
        if same:
            return
        self._undo_stack.append(cur)
        if len(self._undo_stack) > 50:
            self._undo_stack.pop(0)
        self._redo_stack.clear()
        self._current_snapshot = new_snap
        self._sync_undo_ui()

    def _sync_undo_ui(self) -> None:
        can_undo = bool(self._undo_stack)
        can_redo = bool(self._redo_stack)
        self.btn_undo.setEnabled(can_undo)
        self.btn_redo.setEnabled(can_redo)
        self.act_undo.setEnabled(can_undo)
        self.act_redo.setEnabled(can_redo)
        if can_undo:
            last_lbl = self._current_snapshot["label"] if self._current_snapshot else "Last Change"
            self.act_undo.setText(tr_fmt("&Undo {label}", self._language, label=last_lbl))
            self.btn_undo.setToolTip(
                tr_fmt("Undo / Revert: {label} (Cmd/Ctrl+Z)", self._language, label=last_lbl)
            )
        else:
            self.act_undo.setText(tr("&Undo / Revert", self._language))
            self.btn_undo.setToolTip(tr("Undo / Revert Last Change (Cmd/Ctrl+Z)", self._language))
        if can_redo:
            nxt_lbl = self._redo_stack[-1]["label"]
            self.act_redo.setText(tr_fmt("&Redo {label}", self._language, label=nxt_lbl))
            self.btn_redo.setToolTip(
                tr_fmt("Redo: {label} (Cmd/Ctrl+Shift+Z)", self._language, label=nxt_lbl)
            )
        else:
            self.act_redo.setText(tr("&Redo", self._language))
            self.btn_redo.setToolTip(tr("Redo (Cmd/Ctrl+Shift+Z)", self._language))
        self._refresh_chrome_icons()

    def _restore_snapshot(self, snap: dict[str, Any]) -> None:
        self._restoring_history = True
        self._loading_state = True
        try:
            self._apply_params_dict(snap["params"])
            self.cb_preset.blockSignals(True)
            self.cb_preset.setCurrentIndex(0)
            self.cb_preset.blockSignals(False)
            self._update_preset_actions()
            self._sync_visibility()
        finally:
            self._loading_state = False

        try:
            self._active_lc_variant = "base"
            self.on_design()
            if snap.get("manual_lc") is not None and self._last_lc_real is not None:
                self._last_lc_real = _dc_replace(
                    snap["manual_lc"], elements=list(snap["manual_lc"].elements)
                )
                meta = dict(snap.get("lc_bom_meta") or {
                    "source_mode": "manual", "series_l": None, "series_c": None, "badge": "✎ Manual Tune",
                })
                self._lc_bom_meta = meta
                badge = str(meta.get("badge") or "✎ Manual Tune")
                v_lbl = str(snap.get("verify_label") or badge)
                v_key = str(snap.get("active_lc_variant") or ("fit" if meta.get("source_mode") == "fit" else ("transform" if meta.get("source_mode") == "transform" else "base")))
                if v_key in ("fit", "transform"):
                    self._store_lc_variant(
                        v_key,
                        self._last_lc_real,
                        meta=meta,
                        verify_label=v_lbl,
                        tooltip=badge,
                        activate=False,
                    )
                    self._active_lc_variant = v_key
                spec = self._last_spec
                doc = schematic_from_lc_ladder(
                    self._last_lc_real,
                    approx_label=self._last_approx_label,
                    rp_db=spec.rp_db if spec else None,
                    rs_db=spec.rs_db if spec else None,
                    badge=badge,
                    sig=self._settings.display_digits,
                    ideal_ladder=self._last_lc_ideal,
                    source_mode=str(meta.get("source_mode") or "manual"),
                    series_l=meta.get("series_l"),
                    series_c=meta.get("series_c"),
                )
                self._last_doc = doc
                self.schematic_view.set_document(doc)
                self._populate_bom(doc)
                self._raw_verify_badge = v_lbl
                self.lbl_verify.setText(localize_engineering_phrase(v_lbl, self._language))
                self.lbl_verify.setToolTip(localize_engineering_phrase(badge, self._language))
                self._sync_bom_variant_ui()
                self._update_activity_pill()
                self._update_info_label_analog()
                self._redraw_plots()
            elif snap.get("manual_st") is not None and self._last_st is not None:
                self._last_st = _dc_replace(
                    snap["manual_st"], elements=list(snap["manual_st"].elements)
                )
                badge = "✎ Manual Tune (ST)"
                doc = schematic_from_st_ladder(self._last_st, badge=badge, sig=self._settings.display_digits)
                self._last_doc = doc
                self.schematic_view.set_document(doc)
                self._populate_bom(doc)
                self._raw_verify_badge = badge
                self.lbl_verify.setText(localize_engineering_phrase(badge, self._language))
            self._set_pending_synthesis(False)
            self._current_snapshot = self._capture_snapshot(snap.get("label", "Edit"))
        finally:
            self._restoring_history = False
        self._sync_undo_ui()

    def undo(self) -> bool:
        """Revert to the previous design state (parameters, preset, or tuned component)."""
        if not self._undo_stack:
            return False
        reverted_lbl = self._current_snapshot["label"] if self._current_snapshot else "Edit"
        if self._current_snapshot is not None:
            self._redo_stack.append(self._current_snapshot)
        prev = self._undo_stack.pop()
        self._restore_snapshot(prev)
        self._mark_dirty()
        self._append_log("UNDO", f"Reverted '{reverted_lbl}'")
        return True

    def redo(self) -> bool:
        """Re-apply the most recently undone design state."""
        if not self._redo_stack:
            return False
        if self._current_snapshot is not None:
            self._undo_stack.append(self._current_snapshot)
        nxt = self._redo_stack.pop()
        self._restore_snapshot(nxt)
        self._mark_dirty()
        self._append_log("REDO", f"Re-applied '{nxt.get('label', 'Edit')}'")
        return True

    def _on_param_edited(self) -> None:
        if self._loading_state or self._restoring_history:
            return
        self._mark_dirty()
        if self._settings.auto_synthesize:
            self.on_design()
        else:
            self._set_pending_synthesis(True)
        self._record_undo_step("Parameter Change")

    def _repolish_widget(self, w: QWidget) -> None:
        w.style().unpolish(w)
        w.style().polish(w)
        w.update()

    def _field_highlight_targets(self, field_key: str) -> list[QWidget]:
        """Return concrete input widget(s) and form row QLabel to highlight for *field_key*."""
        targets: list[QWidget] = []
        form: QFormLayout | None = None
        row_widget: QWidget | None = None

        if field_key in self._row_forms:
            form, row_widget = self._row_forms[field_key]
        elif field_key == "notches":
            form, row_widget = self._form_an, self.ed_notches
        elif field_key == "coupled_l":
            form, row_widget = self._form_an, self._coupled_l_row
        elif field_key == "r0":
            form, row_widget = self._form_an, self._r0_row
        elif field_key == "r_load":
            form, row_widget = self._form_an, self._rl_row

        if form is not None and row_widget is not None:
            lbl = form.labelForField(row_widget)
            if isinstance(lbl, QWidget):
                targets.append(lbl)

        if field_key == "order":
            if self.sp_order.isEnabled():
                targets.append(self.sp_order)
        elif field_key == "coupled_l":
            targets.extend([self.sp_coupled_l.spin, self.sp_coupled_l.unit_combo])
        elif field_key == "r_load":
            targets.extend([self.sp_rl.spin, self.sp_rl.unit_combo])
        elif isinstance(row_widget, _UnitSpinBox):
            targets.extend([row_widget.spin, row_widget.unit_combo])
        elif row_widget is not None:
            targets.append(row_widget)

        return targets

    def _clear_param_highlights(self) -> None:
        for w in self._invalid_widgets:
            w.setProperty("invalid", "false")
            if w in self._saved_invalid_tooltips:
                w.setToolTip(self._saved_invalid_tooltips[w])
            self._repolish_widget(w)
        self._invalid_widgets.clear()
        self._saved_invalid_tooltips.clear()
        self._active_param_issue = None
        self.btn_apply_fix.setVisible(False)
        for w in (self.pending_banner, self.lbl_pending, self.lbl_verify, self.activity_pill):
            if w.property("state") == "error":
                w.setProperty("state", "pending" if self._pending_synthesis else "synced")
                self._repolish_widget(w)

    def _apply_param_issue(
        self, issue: _ParamIssue | None, *, from_design_error: bool = False
    ) -> None:
        self._clear_param_highlights()
        if issue is None:
            return
        self._active_param_issue = issue
        lang = self._language
        tip = tr_fmt(
            "Invalid {field}: {msg}. Recommended: {rec}.",
            lang,
            field=issue.field_label,
            msg=issue.message,
            rec=issue.recommendation,
        )
        seen: set[int] = set()
        for key in (issue.field_key, *issue.extra_keys):
            for w in self._field_highlight_targets(key):
                if id(w) in seen:
                    continue
                seen.add(id(w))
                self._saved_invalid_tooltips[w] = w.toolTip()
                w.setProperty("invalid", "true")
                w.setToolTip(tip)
                self._repolish_widget(w)
                self._invalid_widgets.append(w)

        banner_txt = tr_fmt(
            "✗ {field}: {msg}  ·  Recommended: {rec}",
            lang,
            field=issue.field_label,
            msg=issue.message,
            rec=issue.recommendation,
        )
        self.lbl_pending.setText(banner_txt)
        self.lbl_pending.setToolTip(banner_txt)
        self.btn_apply_fix.setText(issue.fix_label)
        self.btn_apply_fix.setToolTip(
            tr_fmt(
                "Set {field} to {rec} and synthesize",
                lang,
                field=issue.field_label,
                rec=issue.recommendation,
            )
        )
        self.btn_apply_fix.setVisible(True)
        for w in (self.pending_banner, self.lbl_pending, self.lbl_verify, self.activity_pill):
            w.setProperty("state", "error")
            self._repolish_widget(w)
        if not from_design_error:
            self.lbl_verify.setText(tr_fmt("✗ Check {field}", lang, field=issue.field_label))
        self.lbl_activity.setText(
            tr_fmt("✗ Check {field} · Rec: {rec}", lang, field=issue.field_label, rec=issue.recommendation)
        )

    def _on_apply_param_fix(self) -> None:
        issue = self._active_param_issue
        if issue is None:
            return
        self._loading_state = True
        try:
            issue.apply_fix()
            self._sync_visibility()
        finally:
            self._loading_state = False

        self._mark_dirty()
        next_issue = self._validate_current_params()
        if next_issue is not None:
            self._set_pending_synthesis(True)
            self._append_log(
                "FIX",
                f"Applied recommended {issue.field_label} = {issue.recommendation}; "
                f"next check: {next_issue.field_label}",
            )
            return

        self.on_design()
        self._record_undo_step(f"Fix {issue.field_label}")
        self._append_log(
            "FIX",
            f"Applied recommended {issue.field_label} -> {issue.recommendation}",
        )
        self.show_toast(f"Applied {issue.field_label} · {issue.recommendation}")

    def _validate_current_params(self) -> _ParamIssue | None:
        """Check current GUI controls and return the first actionable issue + recommendation."""
        domain = self.cb_domain.currentData()
        ftype = self._current_ftype()
        approx = self._current_approx()
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
        is_digital = domain in ("iir", "fir")
        f1 = float(self.sp_cutoff.value())
        f2 = float(self.sp_cutoff2.value())
        fs = float(self.sp_fs.value())
        nyq = 0.5 * fs

        # 1. Digital FIR: Highpass / Bandstop require an odd tap count
        if domain == "fir" and ftype in (FilterType.HIGHPASS, FilterType.BANDSTOP):
            taps = int(self.sp_taps.value())
            if taps % 2 == 0:
                rec_taps = taps + 1 if taps < self.sp_taps.maximum() else taps - 1
                return _ParamIssue(
                    field_key="taps",
                    field_label="FIR Taps",
                    message=f"{ftype.value.title()} FIR requires an odd tap count (got {taps})",
                    recommendation=f"{rec_taps} taps",
                    fix_label=f"Use {rec_taps} taps",
                    apply_fix=lambda v=rec_taps: self.sp_taps.setValue(v),
                )

        # 2. Digital Nyquist bound on Cutoff / Upper f_2
        if is_digital:
            f_hi = max(f1, f2) if is_band else f1
            if f_hi >= nyq:
                mult = 10.0 if (domain == "iir" and self.cb_method.currentData() == "impulse-invariant") else 4.0
                rec_fs = _nice_freq_in_range(min(1e12, f_hi * mult), lo=2.0 * f_hi)
                if rec_fs > 2.0 * f_hi:
                    rec_str = format_si(rec_fs, "Hz", 4)
                    return _ParamIssue(
                        field_key="fs",
                        field_label="Sample f_s",
                        message=(
                            f"must exceed 2×{format_si(f_hi, 'Hz', 4)} "
                            f"(current Nyquist = {format_si(nyq, 'Hz', 4)})"
                        ),
                        recommendation=rec_str,
                        fix_label=f"Use {rec_str}",
                        apply_fix=lambda v=rec_fs: self.sp_fs.setValue(v),
                    )
                rec_fc = _nice_freq_in_range(0.25 * fs, lo=1e-3, hi=nyq)
                rec_str = format_si(rec_fc, "Hz", 4)
                return _ParamIssue(
                    field_key="cutoff",
                    field_label="Cutoff f_c",
                    message=f"must be below Nyquist ({format_si(nyq, 'Hz', 4)})",
                    recommendation=rec_str,
                    fix_label=f"Use {rec_str}",
                    apply_fix=lambda v=rec_fc: self.sp_cutoff.setValue(v),
                )

        # 3. Bandpass / Bandstop inverted band edges (Upper f_2 <= Cutoff f_c)
        if is_band and f2 <= f1:
            if is_digital and f1 < nyq:
                raw_f2 = min(f1 * 2.0, 0.5 * (f1 + nyq))
                rec_f2 = _nice_freq_in_range(raw_f2, lo=f1, hi=nyq)
            else:
                rec_f2 = _nice_freq_in_range(min(1e12, max(f1 * 2.0, f1 + 1.0)), lo=f1)
            rec_str = format_si(rec_f2, "Hz", 4)
            return _ParamIssue(
                field_key="cutoff2",
                field_label="Upper f_2",
                message=f"must be greater than Cutoff f_c ({format_si(f1, 'Hz', 4)})",
                recommendation=rec_str,
                fix_label=f"Use {rec_str}",
                apply_fix=lambda v=rec_f2: self.sp_cutoff2.setValue(v),
            )

        # 4. Non-FIR checks: Auto-order family, Rs > Rp, Stop f_stop region
        if domain != "fir":
            asym = (ftype is FilterType.BANDPASS) and self.ck_asym.isChecked()
            auto = (not asym) and self.ck_auto_order.isChecked()
            rp = float(self.sp_rp.value())
            rs = float(self.sp_rs.value())

            if auto and approx in (Approximation.BESSEL, Approximation.CHEBYSHEV2):
                ap_name = "Bessel" if approx is Approximation.BESSEL else "Chebyshev II"
                cur_n = int(self.sp_order.value())
                return _ParamIssue(
                    field_key="order",
                    field_label="Order (N) · Auto",
                    message=f"auto-order is not supported for {ap_name}",
                    recommendation=f"disable Auto (manual N={cur_n})",
                    fix_label="Use Manual Order",
                    apply_fix=lambda: self.ck_auto_order.setChecked(False),
                    extra_keys=("approx",),
                )

            need_rs_gt_rp = (
                approx is Approximation.ELLIPTIC
                or (auto and approx is Approximation.CHEBYSHEV1)
            )
            if need_rs_gt_rp and rs <= rp:
                rec_rs = min(200.0, max(40.0, float(math.ceil(rp + 20.0))))
                return _ParamIssue(
                    field_key="rs",
                    field_label="Stop Rs",
                    message=f"must exceed Ripple Rp ({rp:g} dB)",
                    recommendation=f"{rec_rs:g} dB",
                    fix_label=f"Use {rec_rs:g} dB",
                    apply_fix=lambda v=rec_rs: self.sp_rs.setValue(v),
                )

            if auto:
                fstop = float(self.sp_fstop.value())
                f1_s = format_si(f1, "Hz", 4)
                f2_s = format_si(f2, "Hz", 4)

                if ftype is FilterType.LOWPASS and fstop <= f1:
                    raw = min(f1 * 1.5, 0.5 * (f1 + nyq)) if is_digital else min(1e12, f1 * 1.5)
                    rec = _nice_freq_in_range(raw, lo=f1, hi=nyq if is_digital else None)
                    rec_s = format_si(rec, "Hz", 4)
                    return _ParamIssue(
                        field_key="fstop",
                        field_label="Stop f_stop",
                        message=f"lowpass auto-order needs Stop f_stop > {f1_s}",
                        recommendation=rec_s,
                        fix_label=f"Use {rec_s}",
                        apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
                    )

                if ftype is FilterType.HIGHPASS and fstop >= f1:
                    rec = _nice_freq_in_range(max(1e-3, f1 * 0.6), lo=1e-3, hi=f1)
                    rec_s = format_si(rec, "Hz", 4)
                    return _ParamIssue(
                        field_key="fstop",
                        field_label="Stop f_stop",
                        message=f"highpass auto-order needs Stop f_stop < {f1_s}",
                        recommendation=rec_s,
                        fix_label=f"Use {rec_s}",
                        apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
                    )

                if ftype is FilterType.BANDPASS and (f1 <= fstop <= f2):
                    if is_digital:
                        if f2 < nyq * 0.92:
                            raw = min(f2 * 1.5, 0.5 * (f2 + nyq))
                            rec = _nice_freq_in_range(raw, lo=f2, hi=nyq)
                        else:
                            rec = _nice_freq_in_range(max(1e-3, f1 * 0.6), lo=1e-3, hi=f1)
                    else:
                        rec = _nice_freq_in_range(min(1e12, f2 * 1.5), lo=f2)
                    rec_s = format_si(rec, "Hz", 4)
                    return _ParamIssue(
                        field_key="fstop",
                        field_label="Stop f_stop",
                        message=f"bandpass auto-order needs Stop f_stop outside [{f1_s}, {f2_s}]",
                        recommendation=rec_s,
                        fix_label=f"Use {rec_s}",
                        apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
                    )

                if ftype is FilterType.BANDSTOP:
                    f0 = math.sqrt(f1 * f2)
                    raw_bs = f1 * ((f2 / f1) ** 0.30)
                    rec = _nice_freq_in_range(raw_bs, lo=f1, hi=f2, avoid=f0)
                    rec_s = format_si(rec, "Hz", 4)
                    if not (f1 < fstop < f2):
                        return _ParamIssue(
                            field_key="fstop",
                            field_label="Stop f_stop",
                            message=f"must be inside rejection band ({f1_s}, {f2_s})",
                            recommendation=rec_s,
                            fix_label=f"Use {rec_s}",
                            apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
                        )
                    if abs(fstop - f0) <= 1e-6 * max(f0, 1.0):
                        return _ParamIssue(
                            field_key="fstop",
                            field_label="Stop f_stop",
                            message="sits on the center notch pole (∞ dB); offset inside rejection band",
                            recommendation=rec_s,
                            fix_label=f"Use {rec_s}",
                            apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
                        )

                if is_digital and fstop >= nyq:
                    if ftype is FilterType.LOWPASS:
                        rec = _nice_freq_in_range(0.5 * (f1 + nyq), lo=f1, hi=nyq)
                    elif ftype is FilterType.BANDPASS:
                        rec = _nice_freq_in_range(0.5 * (f2 + nyq), lo=f2, hi=nyq)
                    else:
                        rec = _nice_freq_in_range(0.4 * fs, lo=1e-3, hi=nyq)
                    rec_s = format_si(rec, "Hz", 4)
                    return _ParamIssue(
                        field_key="fstop",
                        field_label="Stop f_stop",
                        message=f"must be below Nyquist ({format_si(nyq, 'Hz', 4)})",
                        recommendation=rec_s,
                        fix_label=f"Use {rec_s}",
                        apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
                    )

        # 5. Active op-amp optional Tx Zeros syntax
        if domain == "analog" and self.cb_analog_mode.currentData() == "active":
            raw_notches = self.ed_notches.text().strip()
            if raw_notches:
                try:
                    _parse_notch_freqs(raw_notches)
                except ValueError:
                    ex_f = format_si(f1 * 2.0, "Hz", 3)
                    return _ParamIssue(
                        field_key="notches",
                        field_label="Tx Zeros",
                        message="invalid frequency syntax (use comma-separated values like 60 Hz, 180 Hz)",
                        recommendation=f"e.g. {ex_f} (or clear)",
                        fix_label="Clear Tx Zeros",
                        apply_fix=lambda: self.ed_notches.setText(""),
                    )

        # 6. Analog topology order constraint safety net (e.g. programmatic setValue)
        mode = self.cb_analog_mode.currentData()
        if (
            domain == "analog"
            and not self.ck_auto_order.isChecked()
            and not ((ftype is FilterType.BANDPASS) and self.ck_asym.isChecked())
        ):
            ord_c = allowed_order_constraint(domain, approx, ftype, mode, asymmetric=False)
            cur_n = int(self.sp_order.value())
            if not ord_c.allows(cur_n):
                rec_n = ord_c.nearest(cur_n)
                lang = self._language
                hint = ord_c.hint(lang) or f"N = {ord_c.minimum}..{ord_c.maximum}"
                return _ParamIssue(
                    field_key="order",
                    field_label=tr("Order (N)", lang),
                    message=hint,
                    recommendation=f"N={rec_n}",
                    fix_label=tr_fmt("Use N={n}", lang, n=rec_n),
                    apply_fix=lambda v=rec_n: self.sp_order.setValue(v),
                )

        # 7. Even-order Chebyshev-I classical LC unequal termination realizability bound
        if (
            domain == "analog"
            and mode in ("lc_pi", "lc_t")
            and approx is Approximation.CHEBYSHEV1
            and not self.ck_auto_order.isChecked()
            and not ((ftype is FilterType.BANDPASS) and self.ck_asym.isChecked())
            and int(self.sp_order.value()) % 2 == 0
            and not self.ck_rl_follow.isChecked()
        ):
            from ..lc_coupled import chebyshev_even_min_r_ratio
            r_s = float(self.sp_r0.value())
            r_l = float(self.sp_rl.value())
            rp = float(self.sp_rp.value())
            r_crit = chebyshev_even_min_r_ratio(rp)
            r_big = max(r_l / r_s, r_s / r_l)
            if r_big < r_crit * (1.0 - 1e-6):
                hi_rl = r_s * r_crit * 1.005
                lo_rl = r_s / r_crit * 0.995
                rec_rl = lo_rl if r_l < r_s else hi_rl
                rec_s = format_si(rec_rl, "Ω", 4)
                return _ParamIssue(
                    field_key="r_load",
                    field_label=tr("Load R_L", self._language),
                    message=(
                        f"even Chebyshev-I N={int(self.sp_order.value())} (Rp={rp:g} dB) "
                        f"requires R_L ≤ {format_si(r_s / r_crit, 'Ω', 3)} or ≥ {format_si(r_s * r_crit, 'Ω', 3)}"
                    ),
                    recommendation=rec_s,
                    fix_label=f"Use {rec_s}",
                    apply_fix=lambda v=rec_rl: self.sp_rl.setValue(v),
                )

        return None

    def _diagnose_exception(self, exc: Exception) -> _ParamIssue | None:
        """Fallback parameter diagnosis when synthesis fails at runtime."""
        msg = str(exc)
        low = msg.lower()
        domain = self.cb_domain.currentData()
        ftype = self._current_ftype()
        f1 = float(self.sp_cutoff.value())
        f2 = float(self.sp_cutoff2.value())
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)

        if isinstance(exc, MaxOrderError):
            if "gain" in low or "representable" in low:
                rec_rs = max(20.0, round(float(self.sp_rs.value()) - 15.0, 1))
                return _ParamIssue(
                    field_key="rs",
                    field_label="Stop Rs",
                    message="spec requires an order whose gain overflows float64; relax Stop Rs or use manual order",
                    recommendation=f"{rec_rs:g} dB",
                    fix_label=f"Use {rec_rs:g} dB",
                    apply_fix=lambda v=rec_rs: self.sp_rs.setValue(v),
                )
            if ftype is FilterType.LOWPASS:
                rec = _nice_freq_in_range(max(self.sp_fstop.value() * 1.5, f1 * 2.0), lo=f1)
            elif ftype is FilterType.HIGHPASS:
                rec = _nice_freq_in_range(min(self.sp_fstop.value() * 0.6, f1 * 0.5), lo=1e-3, hi=f1)
            elif ftype is FilterType.BANDPASS:
                rec = _nice_freq_in_range(max(self.sp_fstop.value() * 1.5, f2 * 2.0), lo=f2)
            else:
                f0 = math.sqrt(f1 * f2)
                rec = _nice_freq_in_range(f1 * ((f2 / f1) ** 0.42), lo=f1, hi=f2, avoid=f0)
            rec_s = format_si(rec, "Hz", 4)
            return _ParamIssue(
                field_key="fstop",
                field_label="Stop f_stop",
                message="transition band is too sharp for order ≤ 64; widen Stop f_stop",
                recommendation=rec_s,
                fix_label=f"Use {rec_s}",
                apply_fix=lambda v=rec: self.sp_fstop.setValue(v),
            )

        if domain == "iir" and ("aliases" in low or "nyquist" in low):
            f_hi = max(f1, f2) if is_band else f1
            rec_fs = _nice_freq_in_range(min(1e12, max(self.sp_fs.value() * 2.0, f_hi * 10.0)), lo=2.0 * f_hi)
            rec_s = format_si(rec_fs, "Hz", 4)
            return _ParamIssue(
                field_key="fs",
                field_label="Sample f_s",
                message="too low for this digital transform (aliasing near Nyquist)",
                recommendation=rec_s,
                fix_label=f"Use {rec_s}",
                apply_fix=lambda v=rec_fs: self.sp_fs.setValue(v),
            )

        if domain == "iir" and ("strictly proper" in low or "highpass" in low or "bandstop" in low or "impulse" in low):
            return _ParamIssue(
                field_key="method",
                field_label="Transform",
                message="sampled transform does not support this response shape",
                recommendation="bilinear",
                fix_label="Use bilinear",
                apply_fix=lambda: self.cb_method.setCurrentIndex(max(0, self.cb_method.findData("bilinear"))),
            )

        if "rs_db > rp_db" in low:
            rec_rs = min(200.0, max(40.0, float(math.ceil(self.sp_rp.value() + 20.0))))
            return _ParamIssue(
                field_key="rs",
                field_label="Stop Rs",
                message=f"must exceed Ripple Rp ({self.sp_rp.value():g} dB)",
                recommendation=f"{rec_rs:g} dB",
                fix_label=f"Use {rec_rs:g} dB",
                apply_fix=lambda v=rec_rs: self.sp_rs.setValue(v),
            )

        if "odd number of taps" in low:
            rec_t = int(self.sp_taps.value()) + 1
            return _ParamIssue(
                field_key="taps",
                field_label="FIR Taps",
                message="must be an odd integer for this response",
                recommendation=f"{rec_t} taps",
                fix_label=f"Use {rec_t} taps",
                apply_fix=lambda v=rec_t: self.sp_taps.setValue(v),
            )

        if "order" in low and domain != "fir":
            rec_n = max(2, min(12, int(self.sp_order.value()) // 2 or 4))
            return _ParamIssue(
                field_key="order",
                field_label="Order (N)",
                message="exceeds numerical stability limit for this configuration",
                recommendation=f"N={rec_n}",
                fix_label=f"Use N={rec_n}",
                apply_fix=lambda v=rec_n: self.sp_order.setValue(v),
            )

        return None

    def _set_pending_synthesis(self, pending: bool) -> None:
        self._pending_synthesis = pending
        lang = self._language
        self.btn_design.setText(
            tr("Synthesize && Analyze ●", lang) if pending else tr("Synthesize && Analyze", lang)
        )
        self.lbl_pending.setText(
            tr(
                "● Parameters changed — press ▶ or Synthesize & Analyze (Ctrl+Return) to update schematic, BOM & charts.",
                lang,
            )
            if pending
            else tr("✓ Synced — schematic, BOM & charts match current parameters.", lang)
        )
        self.lbl_pending.setToolTip("")
        for w in (
            self.pending_banner,
            self.lbl_pending,
            self.btn_design,
            self.btn_run_toolbar,
            self.lbl_verify,
            self.activity_pill,
        ):
            w.setProperty("pending", "true" if pending else "false")
            w.setProperty("state", "pending" if pending else "synced")
            self._repolish_widget(w)
        if pending:
            self.lbl_verify.setText(tr("● Pending", lang))
            self.lbl_activity.setText(tr("● Parameters modified · Press ▶ to synthesize", lang))
            issue = self._validate_current_params()
            self._apply_param_issue(issue, from_design_error=False)
        else:
            self._clear_param_highlights()
            self._update_activity_pill()

    def _update_activity_pill(self) -> None:
        if self._active_param_issue is not None:
            iss = self._active_param_issue
            self.lbl_activity.setText(
                tr_fmt("✗ Check {field} · Rec: {rec}", self._language, field=iss.field_label, rec=iss.recommendation)
            )
            return
        badge = self.lbl_verify.text()
        badge_pill = badge.split(" (", 1)[0]
        if self._language == "ru":
            badge_pill = badge_pill.replace(" проверено", "").replace(" проверен", "")
        if self._last_spec is not None:
            if self._language == "ru":
                _short_ap = {
                    Approximation.BUTTERWORTH: "Батт.",
                    Approximation.CHEBYSHEV1: "Чеб. I",
                    Approximation.CHEBYSHEV2: "Чеб. II",
                    Approximation.ELLIPTIC: "Эллипт.",
                    Approximation.BESSEL: "Бесс.",
                    Approximation.GAUSSIAN: "Гаусс",
                    Approximation.LEGENDRE: "Леж.",
                }
                _short_ft = {
                    FilterType.LOWPASS: "ФНЧ",
                    FilterType.HIGHPASS: "ФВЧ",
                    FilterType.BANDPASS: "ПФ",
                    FilterType.BANDSTOP: "РФ",
                }
            else:
                _short_ap = {
                    Approximation.BUTTERWORTH: "BW",
                    Approximation.CHEBYSHEV1: "Cheb-I",
                    Approximation.CHEBYSHEV2: "Cheb-II",
                    Approximation.ELLIPTIC: "Elliptic",
                    Approximation.BESSEL: "Bessel",
                    Approximation.GAUSSIAN: "Gauss",
                    Approximation.LEGENDRE: "Legendre",
                }
                _short_ft = {
                    FilterType.LOWPASS: "LP",
                    FilterType.HIGHPASS: "HP",
                    FilterType.BANDPASS: "BP",
                    FilterType.BANDSTOP: "BS",
                }
            ap_s = _short_ap.get(self._last_spec.approx, self._last_spec.approx.value.title())
            ft_s = _short_ft.get(self._last_spec.ftype, self._last_spec.ftype.value.upper())
            fc = format_si(self._last_spec.cutoff_hz, "Hz", 3)
            tag = f"{ap_s} {ft_s} N={self._last_spec.order} · {fc}"
        elif self._last_dig is not None:
            dig = self._last_dig
            if dig.kind == "fir":
                ft_map = (
                    {
                        FilterType.LOWPASS: "ФНЧ",
                        FilterType.HIGHPASS: "ФВЧ",
                        FilterType.BANDPASS: "ПФ",
                        FilterType.BANDSTOP: "РФ",
                    }
                    if self._language == "ru"
                    else {
                        FilterType.LOWPASS: "LP",
                        FilterType.HIGHPASS: "HP",
                        FilterType.BANDPASS: "BP",
                        FilterType.BANDSTOP: "BS",
                    }
                )
                ft_s = ft_map.get(dig.ftype, "") if dig.ftype is not None else ""
                ntaps = len(dig.taps) if dig.taps is not None else dig.order
                fc1 = dig.info.get("cutoff_hz")
                fc2 = dig.info.get("cutoff2_hz")
                if fc1 and fc2:
                    fc_s = _format_freq_range(float(fc1), float(fc2))
                elif fc1:
                    fc_s = format_si(float(fc1), "Hz", 3)
                else:
                    fc_s = format_si(dig.fs, "Hz", 3)
                if self._language == "ru":
                    tag = f"FIR {ft_s} {ntaps} отв. · {fc_s}"
                else:
                    tag = f"FIR {ft_s} {ntaps} taps · {fc_s}"
            else:
                tag = dig.describe()[:32]
        else:
            tag = f"FilterBench v{__version__}"
        self.lbl_activity.setText(f"{tag} · {badge_pill}")

    # ------------------------------------------------------------------
    # IDE Sidebar Toggles & Interactive Context Help
    # ------------------------------------------------------------------

    def eventFilter(self, obj, event) -> bool:
        if obj in self._help_widgets and event.type() in (QEvent.FocusIn, QEvent.Enter):
            self.show_context_help(self._help_widgets[obj])
        return super().eventFilter(obj, event)

    def show_context_help(self, key: str) -> None:
        """Update the Right Context Help sidebar to explain parameter/feature ``key``."""
        if key not in HELP:
            return
        self._context_topic = key
        if self._language == "ru":
            title = HELP_TITLES_RU.get(key, HELP_TITLES.get(key, key.title()))
            body = HELP_RU.get(key, HELP[key])
            prefix = tr("CONTEXT HELP", "ru")
        else:
            title = HELP_TITLES.get(key, key.title())
            body = HELP[key]
            prefix = "CONTEXT HELP"
        self.lbl_ctx_title.setText(f"{prefix} · {title}")
        self.lbl_ctx_title.updateGeometry()
        self.lbl_context_help.setText(body)

    def _refresh_chrome_icons(self) -> None:
        left_col = self._pal["accent_fg"] if self.btn_toggle_left.isChecked() else self._pal["text"]
        right_col = self._pal["accent_fg"] if self.btn_context_help.isChecked() else self._pal["text"]
        undo_col = self._pal["text"] if self.btn_undo.isEnabled() else self._pal["muted"]
        redo_col = self._pal["text"] if self.btn_redo.isEnabled() else self._pal["muted"]
        self.btn_toggle_left.setIcon(make_sidebar_icon("left", left_col, 16))
        self.btn_context_help.setIcon(make_sidebar_icon("right", right_col, 16))
        self.btn_settings.setIcon(make_gear_icon(self._pal["text"], 15))
        self.btn_undo.setIcon(make_undo_icon(undo_col, 15, redo=False))
        self.btn_redo.setIcon(make_undo_icon(redo_col, 15, redo=True))

    def _on_left_pane_toggled(self, visible: bool) -> None:
        self.left_pane.setVisible(visible)
        self._refresh_chrome_icons()
        self._mark_dirty()

    def _toggle_left_pane(self) -> None:
        self.btn_toggle_left.setChecked(not self.btn_toggle_left.isChecked())

    def _on_context_help_toggled(self, visible: bool) -> None:
        self.right_pane.setVisible(visible)
        self.context_help_card.setVisible(visible)
        self._refresh_chrome_icons()
        self._mark_dirty()

    def _toggle_context_help(self) -> None:
        if self.btn_context_help.isChecked() and self._right_panel_mode != "help":
            self.set_right_panel_mode("help", show_pane=True, persist=False)
            return
        self.btn_context_help.setChecked(not self.btn_context_help.isChecked())

    def _update_right_pane_title(self) -> None:
        if not hasattr(self, "lbl_rp_title"):
            return
        key = "AI COPILOT" if self._right_panel_mode == "copilot" else "CONTEXT HELP"
        self.lbl_rp_title.setText(tr(key, self._language))

    def _ensure_copilot_pane_width(self) -> None:
        if self._right_panel_mode != "copilot" or not self.btn_context_help.isChecked():
            return
        sizes = self.main_splitter.sizes()
        if len(sizes) == 3 and sizes[2] < 340 and sum(sizes) >= 900:
            target_w = min(380, max(340, int(sum(sizes) * 0.27)))
            delta = target_w - sizes[2]
            if sizes[1] - delta >= 380:
                self.main_splitter.setSizes([sizes[0], sizes[1] - delta, target_w])

    def set_right_panel_mode(
        self, mode: str, *, show_pane: bool = True, persist: bool = False
    ) -> None:
        """Switch right sidebar between ``'help'`` (Context Help) and ``'copilot'`` (AI Copilot)."""
        norm = "copilot" if str(mode or "").strip().lower() == "copilot" else "help"
        self._right_panel_mode = norm
        if hasattr(self, "right_stack"):
            self.right_stack.setCurrentIndex(1 if norm == "copilot" else 0)
        self._update_right_pane_title()
        if show_pane and not self.btn_context_help.isChecked():
            self.btn_context_help.setChecked(True)
        if norm == "copilot" and self.btn_context_help.isChecked():
            self._ensure_copilot_pane_width()
            QTimer.singleShot(0, self._ensure_copilot_pane_width)
        self._refresh_chrome_icons()
        if persist and self._settings.right_panel_mode != norm:
            self._settings = _dc_replace(self._settings, right_panel_mode=norm).normalized()
            if self._settings_path is not None:
                try:
                    save_settings(self._settings, self._settings_path)
                except OSError:
                    pass
            if self._settings_dialog is not None and not self._settings_dialog._loading:
                self._settings_dialog.load_from_settings(self._settings)

    def _on_copilot_toolbar_clicked(self) -> None:
        if self.btn_context_help.isChecked() and self._right_panel_mode == "copilot":
            self.btn_context_help.setChecked(False)
            return
        self.set_right_panel_mode("copilot", show_pane=True, persist=False)
        if hasattr(self, "copilot_panel"):
            self.copilot_panel.input_edit.setFocus()

    def _toggle_ai_copilot(self) -> None:
        self._on_copilot_toolbar_clicked()

    def _copilot_active_summary(self) -> str:
        """Return a concise single-line summary of the active workbench filter for Copilot."""
        parts: list[str] = []
        if self._project_path is not None:
            parts.append(self._project_path.name)
        st = self._last_state
        if isinstance(st, dict):
            dom = str(st.get("domain") or "")
            if dom == "analog" and self._last_spec is not None:
                sp = self._last_spec
                fc_str = format_si(sp.cutoff_hz, "Hz", 3)
                if sp.cutoff2_hz:
                    fc_str = f"{fc_str}–{format_si(sp.cutoff2_hz, 'Hz', 3)}"
                r0_val = float(self.sp_r0.value())
                parts.append(
                    f"{sp.approx.value.title()} {sp.ftype.value.upper()} N={sp.order} · {fc_str} · R0={r0_val:g} Ω"
                )
            elif dom in ("iir", "fir") and st.get("dig") is not None:
                parts.append(st["dig"].describe())
        return " · ".join(parts)

    def _update_copilot_context(self) -> None:
        if hasattr(self, "copilot_panel"):
            self.copilot_panel.set_active_context(self._copilot_active_summary())

    def _copilot_project_provider(self) -> tuple[str | None, str]:
        """Provide the active project path (snapshotting unsaved edits into thread folder) + summary."""
        summary = self._copilot_active_summary()
        if (
            self._project_path is not None
            and not self._project_dirty
            and self._project_path.exists()
        ):
            return str(self._project_path), summary
        try:
            proj = self.export_project()
            art_dir = self.copilot_panel.current_thread_artifacts_dir(create=True)
            snap_path = art_dir / f"active_filter{PROJECT_EXTENSION}"
            saved = save_project(proj, snap_path)
            return str(saved), summary
        except Exception:
            return (str(self._project_path) if self._project_path else None), summary

    def _on_copilot_document_mutated(self, path_str: str, reason: str) -> None:
        """Reload a filter project created/updated by AI Copilot directly into the workbench."""
        p = Path(path_str)
        if not p.exists() or not p.is_file():
            return
        if is_ftr_path(p):
            self.import_ftr_file(p)
            return
        if not (p.name.endswith(PROJECT_EXTENSION) or p.suffix.lower() == ".json"):
            return
        try:
            proj = load_project(p)
        except ProjectFileError:
            return
        # Preserve active UI chrome (theme, layout, open Copilot sidebar)
        proj.ui_state["theme"] = self._pal["name"]
        proj.ui_state["layout"] = self._layout_mode
        proj.ui_state["left_pane_visible"] = self.btn_toggle_left.isChecked()
        proj.ui_state["context_help_visible"] = self.btn_context_help.isChecked()
        self.apply_project(proj, path=p)
        self._record_undo_step(f"AI: {reason or p.name}")
        self._append_log("AI", f"Copilot loaded filter project '{proj.name}' from {p}")
        self.show_toast(tr_fmt("AI updated filter · {name}", self._language, name=p.name))

    def _on_copilot_model_changed(self, model_key: str) -> None:
        if model_key != self._settings.ai_active_model:
            self.apply_settings(_dc_replace(self._settings, ai_active_model=model_key))

    def _on_copilot_effort_changed(self, effort: str) -> None:
        if effort != self._settings.ai_reasoning_effort:
            self.apply_settings(_dc_replace(self._settings, ai_reasoning_effort=effort))

    def _on_copilot_workspace_changed(self, path_str: str) -> None:
        if path_str != self._settings.ai_workspace_dir:
            self.apply_settings(_dc_replace(self._settings, ai_workspace_dir=path_str))

    def _on_copilot_permissions_changed(self, perms: dict) -> None:
        self.apply_settings(_dc_replace(self._settings, ai_permissions=dict(perms)))

    def _open_context_in_docs(self) -> None:
        tab_key = HELP_DOCS_TAB.get(self._context_topic, "overview")
        self._show_docs(tab_key)

    # ------------------------------------------------------------------
    # Grouped Presets & Custom User Presets
    # ------------------------------------------------------------------

    def _populate_presets_combo(self, select_key: str | None = None) -> None:
        """Populate ``cb_preset`` with non-selectable category headers + grouped presets."""
        self.cb_preset.blockSignals(True)
        try:
            model = QStandardItemModel(self.cb_preset)
            first = QStandardItem(tr("Custom / Manual", self._language))
            first.setData(None, Qt.UserRole)
            model.appendRow(first)

            self._presets_by_key = {}
            hdr_font = QFont()
            hdr_font.setBold(True)
            hdr_color = QColor(self._pal["accent"])

            lang = self._language
            for grp_name, items in grouped_presets(self._user_presets_path):
                grp_disp = localize_preset_group(grp_name, lang)
                hdr = QStandardItem(f"── {grp_disp} ──")
                hdr.setFlags(Qt.NoItemFlags)
                hdr.setFont(hdr_font)
                hdr.setForeground(hdr_color)
                hdr.setData(None, Qt.UserRole)
                model.appendRow(hdr)
                for ex in items:
                    self._presets_by_key[ex["key"]] = ex
                    ex_loc = localize_preset(ex, lang)
                    is_user = bool(ex.get("is_user"))
                    clean_label = str(ex_loc.get("preset_label", ex_loc["title"]))
                    # Keep closed combobox text flush-left (zero wasted indent);
                    # _PresetItemDelegate applies uniform left indent + right-aligned ★ in the popup.
                    display_text = f"{clean_label} ★" if is_user else clean_label
                    it = QStandardItem(display_text)
                    it.setData(ex["key"], Qt.UserRole)
                    it.setData(is_user, _PRESET_ROLE_IS_USER)
                    it.setData(clean_label, _PRESET_ROLE_LABEL)
                    it.setData(True, _PRESET_ROLE_IS_ITEM)
                    role_note = tr(
                        "Custom user preset — click − to remove"
                        if is_user
                        else "Built-in preset (protected)",
                        lang,
                    )
                    it.setToolTip(f"{ex_loc.get('title', '')} ({role_note})")
                    model.appendRow(it)

            self.cb_preset.setModel(model)
            self.cb_preset.set_last_applied_key(self.cb_preset.last_applied_key())
            if select_key is not None:
                idx = self.cb_preset.findData(select_key)
                self.cb_preset.setCurrentIndex(max(0, idx))
            else:
                self.cb_preset.setCurrentIndex(0)
        finally:
            self.cb_preset.blockSignals(False)
        self._update_preset_actions()

    def _update_preset_actions(self) -> None:
        """Enable preset removal controls only when a user-added preset is selected."""
        key = self.cb_preset.currentData()
        ex = self._presets_by_key.get(key) if key else None
        is_user = bool(ex and ex.get("is_user") and not is_builtin_preset(str(key)))
        if hasattr(self, "btn_del_preset"):
            self.btn_del_preset.setEnabled(is_user)
            if is_user and ex is not None:
                self.btn_del_preset.setToolTip(
                    tr_fmt("Remove custom preset '{title}'", self._language, title=ex["title"])
                )
            elif ex is not None:
                self.btn_del_preset.setToolTip(
                    tr("Built-in presets are protected and cannot be removed", self._language)
                )
            else:
                self.btn_del_preset.setToolTip(
                    tr(
                        "Select a custom user preset to remove (built-in presets are protected)",
                        self._language,
                    )
                )
        if hasattr(self, "act_del_preset"):
            self.act_del_preset.setEnabled(is_user)

    def _infer_preset_group(self) -> str:
        domain = self.cb_domain.currentData()
        if domain == "fir":
            return "Digital · FIR"
        if domain == "iir":
            return "Digital · IIR"
        if self.cb_analog_mode.currentData() == "active":
            return "Analog · Active Op-Amp"
        if self._current_ftype() in (FilterType.BANDPASS, FilterType.BANDSTOP):
            return "Analog · Passive LC (BP / BS)"
        return "Analog · Passive LC (LP / HP)"

    def add_custom_preset(self, name: str, group: str, notes: str = "") -> dict[str, Any]:
        """Save the current workbench parameters as a custom user preset."""
        proj = self.export_project()
        cli = self.build_cli_command()
        spec_summary = (
            self._last_spec.describe()
            if self._last_spec is not None
            else (self._last_dig.describe() if self._last_dig is not None else "")
        )
        entry = save_user_preset(
            name=name,
            group=group,
            params=proj.params,
            summary=notes,
            specs=spec_summary,
            cli=cli,
            path=self._user_presets_path,
        )
        self.cb_preset.set_last_applied_key(entry["key"])
        self._populate_presets_combo(select_key=entry["key"])
        if self._docs_dialog is not None:
            self._docs_dialog.refresh_examples()
        self._append_log("PRESET", f"Saved custom preset '{entry['title']}' in [{entry['group']}]")
        self.statusBar().showMessage(f"Saved preset '{entry['title']}'")
        self.show_toast(tr_fmt("Preset saved · {title}", self._language, title=entry["title"]))
        return entry

    def _on_add_preset(self) -> None:
        default_name = (
            f"{self._current_approx().value.title()} N={self.sp_order.value()} "
            f"{format_si(self.sp_cutoff.value(), 'Hz', 3)}"
            if self.cb_domain.currentData() != "fir"
            else f"FIR {self.sp_taps.value()}-Tap {self._current_ftype().value.title()}"
        )
        dlg = SavePresetDialog(
            default_name=default_name,
            default_group=self._infer_preset_group(),
            palette=self._pal,
            parent=self,
        )
        if dlg.exec() == SavePresetDialog.Accepted:
            name, grp, notes = dlg.values()
            try:
                self.add_custom_preset(name, grp, notes)
            except ValueError as exc:
                self._set_error(str(exc))

    def remove_custom_preset(self, key: str) -> bool:
        """Remove a user-added preset by key without touching built-in presets."""
        if not key or is_builtin_preset(key):
            return False
        ex = self._presets_by_key.get(key)
        if ex is None or not ex.get("is_user"):
            return False
        if not delete_user_preset(key, path=self._user_presets_path):
            return False
        cur_key = self.cb_preset.currentData()
        keep_key = None if cur_key == key else cur_key
        if self.cb_preset.last_applied_key() == key:
            self.cb_preset.set_last_applied_key(None)
        self._populate_presets_combo(select_key=keep_key)
        if self._docs_dialog is not None:
            self._docs_dialog.refresh_examples()
        self._append_log("PRESET", f"Removed custom preset '{ex['title']}'")
        self.statusBar().showMessage(f"Removed custom preset '{ex['title']}'")
        self.show_toast(tr_fmt("Preset removed · {title}", self._language, title=ex["title"]))
        return True

    def _confirm_and_remove_preset(self, key: str | None) -> bool:
        ex = self._presets_by_key.get(str(key)) if key else None
        lang = self._language
        if not ex or not ex.get("is_user") or is_builtin_preset(str(key)):
            QMessageBox.information(
                self,
                tr("Remove Custom Preset", lang),
                tr(
                    "Select a custom user-saved preset first. Built-in presets are protected and cannot be removed.",
                    lang,
                ),
            )
            return False
        box = QMessageBox(self)
        box.setWindowTitle(tr("Remove Custom Preset", lang))
        box.setIcon(QMessageBox.Question)
        box.setText(tr_fmt("Remove custom preset “{title}”?", lang, title=ex["title"]))
        box.setInformativeText(
            tr(
                "Built-in FilterBench presets are always kept. This only removes your saved custom preset.",
                lang,
            )
        )
        btn_remove = box.addButton(tr("Remove", lang), QMessageBox.DestructiveRole)
        btn_cancel = box.addButton(QMessageBox.Cancel)
        box.setDefaultButton(btn_cancel)
        box.exec()
        if box.clickedButton() is not btn_remove:
            return False
        return self.remove_custom_preset(str(key))

    def _on_delete_current_preset(self) -> None:
        self._confirm_and_remove_preset(self.cb_preset.currentData())

    def _on_manage_presets(self) -> None:
        dlg = ManagePresetsDialog(
            user_presets_path=self._user_presets_path,
            palette=self._pal,
            parent=self,
        )

        def _handle_remove(key: str) -> None:
            if self._confirm_and_remove_preset(key):
                dlg.refresh()

        dlg.remove_requested.connect(_handle_remove)
        dlg.exec()

    # ------------------------------------------------------------------
    # Interactive Schematic & BOM Component Editing (Full Workbench Sync)
    # ------------------------------------------------------------------

    def _on_schematic_symbol_clicked(self, sym: Symbol) -> None:
        self.show_context_help("edit_parts")
        self.edit_component_by_refdes(sym.refdes)

    def _on_bom_row_activated(self, row: int, _col: int) -> None:
        item = self.bom_table.item(row, 0)
        if item is not None:
            self.show_context_help("edit_parts")
            self.edit_component_by_refdes(item.text())

    def _on_edit_selected_bom(self) -> None:
        row = self.bom_table.currentRow()
        if row < 0 and self.bom_table.rowCount() > 0:
            row = 0
        if row >= 0:
            self._on_bom_row_activated(row, 0)

    def _find_bom_row(self, refdes: str) -> BOMRow | None:
        if self._last_doc is None:
            return None
        for b in self._last_doc.bom:
            if b.refdes == refdes:
                return b
        # Also allow matching schematic opamp block labels (e.g., "S1: SK Low-Pass" -> U1/RC1)
        for sym in self._last_doc.symbols:
            if sym.refdes == refdes and sym.element_index is not None:
                for b in self._last_doc.bom:
                    if b.element_index == sym.element_index and b.sub_part == sym.sub_part:
                        return b
        return None

    def _on_copy_bom_csv(self) -> None:
        if self._last_doc is None or not self._last_doc.bom:
            return
        import csv as _csv
        import io as _io

        lang = self._language
        buf = _io.StringIO()
        w = _csv.writer(buf)
        if lang == "ru":
            w.writerow([tr(h, lang) for h in _BOM_HEADERS_EN])
        else:
            w.writerow(["RefDes", "Element", "Value", "Q / Loss", "Resonance", "Qty", "Ideal", "Delta / Status"])
        for r in self._last_doc.bom:
            val_txt = localize_bom_field(r.value, lang) if r.value == "Unity" else r.value
            w.writerow([
                r.refdes,
                localize_bom_field(r.kind, lang),
                val_txt,
                localize_bom_field(r.loss_q, lang),
                r.resonance,
                r.qty,
                r.ideal_value,
                localize_bom_field(r.delta_status, lang),
            ])
        QApplication.clipboard().setText(buf.getvalue())
        self.show_toast(tr("Copied BOM CSV to clipboard", lang))

    def _ideal_value_for_bom(self, row: BOMRow) -> float | None:
        lad = self._last_lc_ideal
        if lad is None:
            return None
        is_bal = bool(getattr(lad, "balanced", False))
        if row.sub_part == "r_source":
            return (0.5 * float(lad.r_source)) if is_bal else float(lad.r_source)
        if row.sub_part == "r_load":
            return float(lad.r_load)
        if row.element_index is not None and 0 <= row.element_index < len(lad.elements):
            el = lad.elements[row.element_index]
            if row.sub_part == "tank_c":
                mul = 2.0 if (is_bal and el.kind == "LpCp_series") else 1.0
                return float(el.value2) * mul
            if row.sub_part == "tank_l":
                mul = 0.5 if (is_bal and el.kind == "LpCp_series") else 1.0
                return float(el.value) * mul
            is_l = el.kind.startswith("L")
            mul = (0.5 if is_l else 2.0) if (is_bal and el.kind.endswith("_series")) else 1.0
            return float(el.value) * mul
        return None

    def edit_component_by_refdes(self, refdes: str) -> bool:
        """Open the ComponentEditDialog for ``refdes`` and apply changes if accepted."""
        row = self._find_bom_row(refdes)
        if row is None or not row.editable or row.raw_value is None:
            return False

        is_lc = self._last_lc_real is not None
        is_st = self._last_st is not None
        is_active = self._last_cascade is not None

        allow_q = is_lc and row.sub_part in ("primary", "tank_l", "tank_c")
        allow_sync_r0 = (is_lc or is_st) and row.sub_part in ("r_source", "r_load")
        default_sync = False
        if is_lc and self._last_lc_real is not None:
            default_sync = abs(self._last_lc_real.r_source - self._last_lc_real.r_load) <= 1e-9
        elif is_st:
            default_sync = True

        extra_hint = ""
        row_kind_loc = localize_bom_field(row.kind, self._language)
        if is_active and row.sub_part == "active_cap":
            extra_hint = tr(
                "Editing the stage capacitor updates Active Base Cap in the Left Panel and "
                "re-scales all stage resistors while preserving exact prototype poles & zeros.",
                self._language,
            )
            base_cap_lbl = "Базовый конденсатор" if self._language == "ru" else "Base Capacitor"
            kind_lbl = f"{row_kind_loc} — {base_cap_lbl}"
        else:
            kind_lbl = row_kind_loc

        q_lbl = tr("Inductor Q_L" if row.unit == "H" else "Capacitor Q_C", self._language)
        dlg = ComponentEditDialog(
            refdes=row.refdes,
            kind_label=kind_lbl,
            current_value=row.raw_value,
            unit=row.unit,
            ideal_value=self._ideal_value_for_bom(row),
            allow_q=allow_q,
            current_q=row.q_value,
            q_label=q_lbl,
            allow_apply_all_q=allow_q,
            allow_sync_r0=allow_sync_r0,
            default_sync_r0=default_sync,
            extra_hint=extra_hint,
            palette=self._pal,
            parent=self,
        )
        if dlg.exec() != ComponentEditDialog.Accepted:
            return False
        return self.apply_component_edit(row.refdes, dlg.result_data())

    def apply_component_edit(self, refdes: str, edit: ComponentEditResult) -> bool:
        """Apply a :class:`ComponentEditResult` to the active circuit, syncing Schematic, BOM, Left Panel & Plots."""
        row = self._find_bom_row(refdes)
        if row is None or not row.editable or edit.value <= 0.0 or not math.isfinite(edit.value):
            return False

        # --- Case 1: Active Op-Amp Cascade (sync Active Base C on Left Panel) ---
        if self._last_cascade is not None and row.sub_part == "active_cap":
            old_val = row.raw_value or (self.sp_cap_nf.value() * 1e-9)
            self._loading_state = True
            try:
                self.sp_cap_nf.setValue(edit.value * 1e9)
            finally:
                self._loading_state = False
            self.on_design()
            self._mark_dirty()
            self._append_log(
                "EDIT",
                f"{row.refdes} Base C: {format_si(old_val, 'F', 4)} -> {format_si(edit.value, 'F', 4)} (synced Left Panel & BOM)",
            )
            self._record_undo_step(f"Edit {row.refdes}")
            return True

        # --- Case 2: Doubly-Terminated Passive LC Ladder ---
        if self._last_lc_real is not None:
            lad = self._last_lc_real
            old_str = format_si(row.raw_value or edit.value, row.unit, 4)
            new_str = format_si(edit.value, row.unit, 4)
            w0 = 2.0 * math.pi * lad.cutoff_hz
            q_const = self.ck_q_const.isChecked()
            new_els = list(lad.elements)
            r_s = lad.r_source
            r_l = lad.r_load

            def _update_el_q(el, *, set_ql=..., set_qc=...):
                ql = el.q_coil if set_ql is ... else set_ql
                qc = el.q_cap if set_qc is ... else set_qc
                has_l = el.kind.startswith("L")
                has_c = el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
                c_val = el.value2 if el.kind in ("LpCp_series", "LsCs_shunt") else el.value
                rs_el = 0.0
                esr_el = 0.0
                if has_l and ql is not None and not q_const:
                    rs_el = (w0 * el.value) / ql
                if has_c and qc is not None and not q_const:
                    esr_el = 1.0 / (w0 * c_val * qc)
                return _dc_replace(
                    el,
                    q_coil=ql if has_l else None,
                    q_cap=qc if has_c else None,
                    r_series=rs_el,
                    r_esr=esr_el,
                    q_freq_dependent=q_const if ((ql is not None) or (qc is not None)) else False,
                )

            is_bal_lad = bool(getattr(lad, "balanced", False))
            self._loading_state = True
            try:
                if row.sub_part == "r_source":
                    r_s = 2.0 * edit.value if is_bal_lad else edit.value
                    self.sp_r0.setValue(r_s)
                    if edit.sync_r0:
                        r_l = r_s
                        self.ck_rl_follow.setChecked(True)
                        self.sp_rl.setEnabled(False)
                        self.sp_rl.setValue(r_s)
                    elif abs(r_s - r_l) > 1e-9 * max(r_s, r_l):
                        self.ck_rl_follow.setChecked(False)
                        self.sp_rl.setEnabled(True)
                        self.sp_rl.setValue(r_l)
                elif row.sub_part == "r_load":
                    r_l = edit.value
                    if edit.sync_r0:
                        r_s = edit.value
                        self.sp_r0.setValue(edit.value)
                        self.ck_rl_follow.setChecked(True)
                        self.sp_rl.setEnabled(False)
                        self.sp_rl.setValue(edit.value)
                    else:
                        self.ck_rl_follow.setChecked(False)
                        self.sp_rl.setEnabled(True)
                        self.sp_rl.setValue(r_l)
                elif row.element_index is not None and 0 <= row.element_index < len(new_els):
                    el = new_els[row.element_index]
                    if row.sub_part == "tank_c":
                        val_c = (0.5 * edit.value) if (is_bal_lad and el.kind == "LpCp_series") else edit.value
                        el = _dc_replace(el, value2=val_c)
                        el = _update_el_q(el, set_qc=edit.q_value)
                    elif row.sub_part == "tank_l":
                        val_l = (2.0 * edit.value) if (is_bal_lad and el.kind == "LpCp_series") else edit.value
                        el = _dc_replace(el, value=val_l)
                        el = _update_el_q(el, set_ql=edit.q_value)
                    else:
                        if is_bal_lad and el.kind == "L_series":
                            val_p = 2.0 * edit.value
                        elif is_bal_lad and el.kind == "C_series":
                            val_p = 0.5 * edit.value
                        else:
                            val_p = edit.value
                        el = _dc_replace(el, value=val_p)
                        if row.unit == "H":
                            el = _update_el_q(el, set_ql=edit.q_value)
                        else:
                            el = _update_el_q(el, set_qc=edit.q_value)
                    new_els[row.element_index] = el

                    # Sync Left Panel E-series (clear E-series lock when hand-tuned)
                    if row.unit == "H" and self.cb_eseries_l.currentData() is not None:
                        self.cb_eseries_l.setCurrentIndex(0)
                    elif row.unit == "F" and self.cb_eseries_c.currentData() is not None:
                        self.cb_eseries_c.setCurrentIndex(0)

                    # Optional Apply-Q-to-all & sync Left Panel Q_L / Q_C
                    if edit.apply_all_q:
                        if row.unit == "H":
                            new_els = [_update_el_q(e, set_ql=edit.q_value) for e in new_els]
                            self.ck_ql.setChecked(edit.q_value is not None)
                            self.sp_ql.setEnabled(edit.q_value is not None)
                            if edit.q_value is not None:
                                self.sp_ql.setValue(edit.q_value)
                        elif row.unit == "F":
                            new_els = [_update_el_q(e, set_qc=edit.q_value) for e in new_els]
                            self.ck_qc.setChecked(edit.q_value is not None)
                            self.sp_qc.setEnabled(edit.q_value is not None)
                            if edit.q_value is not None:
                                self.sp_qc.setValue(edit.q_value)
            finally:
                self._loading_state = False

            self._last_lc_real = _dc_replace(lad, elements=new_els, r_source=r_s, r_load=r_l)
            badge = "✎ Manual Tune"
            self._lc_has_manual_edit = True
            self._lc_bom_meta = {
                "source_mode": "manual",
                "series_l": None,
                "series_c": None,
                "badge": badge,
            }
            if self._active_lc_variant in self._lc_variants:
                self._store_lc_variant(
                    self._active_lc_variant,
                    self._last_lc_real,
                    meta=self._lc_bom_meta,
                    verify_label=badge,
                    tooltip=badge,
                    activate=False,
                )
            spec = self._last_spec
            doc = schematic_from_lc_ladder(
                self._last_lc_real,
                approx_label=self._last_approx_label,
                rp_db=spec.rp_db if spec else None,
                rs_db=spec.rs_db if spec else None,
                badge=badge,
                sig=self._settings.display_digits,
                ideal_ladder=self._last_lc_ideal,
                source_mode="manual",
            )
            self._last_doc = doc
            self.schematic_view.set_document(doc)
            self._populate_bom(doc)
            self._set_pending_synthesis(False)
            self._raw_verify_badge = badge
            self.lbl_verify.setText(localize_engineering_phrase(badge, self._language))
            self._sync_bom_variant_ui()
            self._update_activity_pill()
            self._update_info_label_analog()
            self._redraw_plots()
            self._mark_dirty()

            q_msg = f" (Q={edit.q_value:g})" if edit.q_value is not None else ""
            self._append_log(
                "EDIT",
                f"{row.refdes}: {old_str} -> {new_str}{q_msg} — Schematic, BOM, Left Panel & Plots updated",
            )
            self._record_undo_step(f"Edit {row.refdes}")
            return True

        # --- Case 3: Singly-Terminated LC Ladder ---
        if self._last_st is not None:
            st = self._last_st
            old_str = format_si(row.raw_value or edit.value, row.unit, 4)
            new_str = format_si(edit.value, row.unit, 4)
            new_els = list(st.elements)
            new_r0 = st.r0

            self._loading_state = True
            try:
                if row.sub_part in ("r_source", "r_load"):
                    new_r0 = edit.value
                    if edit.sync_r0:
                        self.sp_r0.setValue(edit.value)
                elif row.element_index is not None and 0 <= row.element_index < len(new_els):
                    el = new_els[row.element_index]
                    if row.sub_part == "tank_c":
                        new_els[row.element_index] = _dc_replace(el, value2=edit.value)
                    else:
                        new_els[row.element_index] = _dc_replace(el, value=edit.value)
            finally:
                self._loading_state = False

            self._last_st = _dc_replace(st, elements=new_els, r0=new_r0)
            badge = "✎ Manual Tune (ST)"
            doc = schematic_from_st_ladder(self._last_st, badge=badge, sig=self._settings.display_digits)
            self._last_doc = doc
            self.schematic_view.set_document(doc)
            self._populate_bom(doc)
            self._set_pending_synthesis(False)
            self._raw_verify_badge = badge
            self.lbl_verify.setText(localize_engineering_phrase(badge, self._language))
            self._mark_dirty()
            self._append_log("EDIT", f"{row.refdes}: {old_str} -> {new_str} (Singly-Terminated LC updated)")
            self._record_undo_step(f"Edit {row.refdes}")
            return True

        return False

    # ------------------------------------------------------------------
    # Layout & Bode Full-Pane View Controls
    # ------------------------------------------------------------------

    def _set_layout_mode(self, mode: str, *, mark_dirty: bool = True) -> None:
        if mode not in ("side_by_side", "stacked", "circuit_only", "charts_only"):
            mode = "side_by_side"
        if self._chart_detached and mode in ("side_by_side", "stacked", "charts_only"):
            self.set_chart_detached(False, restore_layout=False)
        self._layout_mode = mode
        if mode in ("side_by_side", "stacked"):
            self._prev_split_layout = mode

        if mode in self._layout_buttons:
            self._layout_buttons[mode].setChecked(True)

        if mode == "side_by_side":
            self.work_splitter.setOrientation(Qt.Horizontal)
            self.circuit_panel.setVisible(True)
            self.chart_panel.setVisible(True)
            self.work_splitter.setSizes([410, 460])
        elif mode == "stacked":
            self.work_splitter.setOrientation(Qt.Vertical)
            self.circuit_panel.setVisible(True)
            self.chart_panel.setVisible(True)
            self.work_splitter.setSizes([235, 595])
        elif mode == "circuit_only":
            self.circuit_panel.setVisible(True)
            if not self._chart_detached:
                self.chart_panel.setVisible(False)
        elif mode == "charts_only":
            self.circuit_panel.setVisible(False)
            self.chart_panel.setVisible(True)

        self.btn_max_circuit.setText("↙" if mode == "circuit_only" else "⤢")
        self.btn_max_charts.setText("↙" if mode == "charts_only" else "⤢")
        if mark_dirty:
            self._mark_dirty()

    def _toggle_panel_maximize(self, target_mode: str) -> None:
        if target_mode == "charts_only" and self._chart_detached and self._chart_window is not None:
            self._chart_window._toggle_fullscreen()
            return
        if self._layout_mode == target_mode:
            self._set_layout_mode(self._prev_split_layout)
        else:
            self._set_layout_mode(target_mode)

    def toggle_chart_detached(self) -> None:
        """Detach the Charts panel into a separate window or re-dock it back into the workbench."""
        self.set_chart_detached(not self._chart_detached)

    def set_chart_detached(self, detached: bool, *, restore_layout: bool = True) -> None:
        """Move ``self.chart_panel`` to/from a top-level multi-monitor window cleanly."""
        detached = bool(detached)
        if detached == self._chart_detached:
            if detached and self._chart_window is not None:
                self._chart_window.raise_()
                self._chart_window.activateWindow()
            return

        if detached:
            self._pre_detach_layout = (
                "side_by_side" if self._layout_mode == "charts_only" else self._layout_mode
            )
            if self._chart_window is None:
                cw = _DetachedChartWindow(self)
                cw.setStyleSheet(build_qss(self._pal))
                self._chart_window = cw
            else:
                cw = self._chart_window
                cw.setStyleSheet(build_qss(self._pal))
                cw.setWindowTitle(tr("FilterBench — Charts & Analysis", self._language))
            self._chart_detached = True
            self.chart_panel.setParent(cw)
            cw.lay.addWidget(self.chart_panel)
            self.chart_panel.setVisible(True)
            self.circuit_panel.setVisible(True)
            cw.show()
            cw.raise_()
            cw.activateWindow()
        else:
            self._chart_detached = False
            cw = self._chart_window
            if cw is not None:
                cw.lay.removeWidget(self.chart_panel)
                cw._closing_programmatically = True
                try:
                    cw.hide()
                finally:
                    cw._closing_programmatically = False
            self.work_splitter.addWidget(self.chart_panel)
            self.chart_panel.setVisible(True)
            if restore_layout:
                self._set_layout_mode(self._pre_detach_layout, mark_dirty=False)
        self._sync_chart_toolbar_state()

    def _set_bode_view(self, view_mode: str, *, redraw: bool = True, mark_dirty: bool = True) -> None:
        if view_mode not in ("all", "mag", "phase", "gd"):
            view_mode = "all"
        self._bode_view = view_mode
        if view_mode in self._bode_buttons:
            self._bode_buttons[view_mode].setChecked(True)
        if mark_dirty:
            self._mark_dirty()
        if redraw and self._last_state is not None:
            self._redraw_plots()

    def _set_time_view(self, view_mode: str, *, redraw: bool = True, mark_dirty: bool = True) -> None:
        if view_mode not in ("all", "step", "impulse"):
            view_mode = "all"
        self._time_view = view_mode
        if view_mode in self._time_buttons:
            self._time_buttons[view_mode].setChecked(True)
        if mark_dirty:
            self._mark_dirty()
        if redraw and self._last_state is not None:
            self._redraw_plots()

    def _on_overlay_toggled(self) -> None:
        self._mark_dirty()
        self._redraw_plots()

    # ------------------------------------------------------------------
    # App Logs & Reproducible CLI Generator
    # ------------------------------------------------------------------

    def build_cli_command(self) -> str:
        """Build the equivalent runnable ``filterbench`` CLI command for current controls."""
        domain = self.cb_domain.currentData()
        ftype = self._current_ftype().value
        fc = f"{self.sp_cutoff.value():g}"
        f2 = f"{self.sp_cutoff2.value():g}"
        is_band = ftype in ("bandpass", "bandstop")

        if domain == "fir":
            parts = [
                "filterbench", "fir",
                "--type", ftype,
                "--taps", str(self.sp_taps.value()),
                "--cutoff", fc,
            ]
            if is_band:
                parts += ["--cutoff2", f2]
            parts += ["--fs", f"{self.sp_fs.value():g}", "--window", str(self.cb_window.currentData())]
            if self.cb_window.currentData() == "kaiser":
                parts += ["--beta", f"{self.sp_beta.value():g}"]
            return " ".join(parts)

        approx = self._current_approx().value
        asym = (ftype == "bandpass") and self.ck_asym.isChecked()
        auto = (not asym) and self.ck_auto_order.isChecked()
        cmd = "iir" if domain == "iir" else "design"
        parts = ["filterbench", cmd, "--approx", approx, "--type", ftype]
        if asym:
            parts += ["--asym", "--order", str(self.sp_order.value()), "--order-hi", str(self.sp_order_hi.value())]
        elif auto:
            parts += ["--order", "auto", "--fstop", f"{self.sp_fstop.value():g}"]
        else:
            parts += ["--order", str(self.sp_order.value())]
        parts += ["--cutoff", fc]
        if is_band:
            parts += ["--cutoff2", f2]
        if approx in ("chebyshev1", "elliptic"):
            parts += ["--rp", f"{self.sp_rp.value():g}"]
        if approx in ("chebyshev2", "elliptic") or auto:
            parts += ["--rs", f"{self.sp_rs.value():g}"]

        if domain == "iir":
            parts += ["--fs", f"{self.sp_fs.value():g}", "--method", str(self.cb_method.currentData())]
            return " ".join(parts)

        mode = self.cb_analog_mode.currentData()
        if mode == "active":
            parts += ["--components", "--cap", f"{self.sp_cap_nf.value() * 1e-9:g}"]
            act_topo = self.cb_active_stage_topo.currentData()
            if act_topo and act_topo != "auto":
                parts += ["--active-topo", str(act_topo)]
            if self.cb_active_eseries_r.currentData():
                parts += ["--active-eseries-r", str(self.cb_active_eseries_r.currentData())]
            if self.cb_active_eseries_c.currentData():
                parts += ["--active-eseries-c", str(self.cb_active_eseries_c.currentData())]
            try:
                notches = _parse_notch_freqs(self.ed_notches.text())
                if notches:
                    parts += [
                        "--notch-hz", ",".join(f"{f:g}" for f in notches),
                        "--notch-q", f"{self.sp_notch_q.value():g}",
                    ]
            except ValueError:
                pass
        elif isinstance(mode, str) and mode.startswith("st_"):
            parts += ["--lc", "--st", mode.split("_", 1)[1], "--r0", f"{self.sp_r0.value():g}"]
        else:
            parts += ["--lc", "--r0", f"{self.sp_r0.value():g}"]
            r_l_cli = self._effective_r_load()
            if r_l_cli is not None and abs(r_l_cli - self.sp_r0.value()) > 1e-9 * max(self.sp_r0.value(), r_l_cli):
                parts += ["--r-load", f"{r_l_cli:g}"]
            if mode == "lc_coupled_shunt_c":
                parts += ["--lc-coupled", "shunt-c"]
                if self.ck_end_coupled.isChecked():
                    parts += ["--lc-end-coupled"]
                    if not self.ck_coupled_auto_l.isChecked():
                        parts += ["--lc-target-l", f"{self.sp_coupled_l.value():g}"]
                if self.ck_swap_end_lc.isChecked():
                    parts += ["--lc-swap-end-lc"]
            elif mode == "lc_coupled_series_c":
                parts += ["--lc-coupled", "series-c"]
                if self.ck_end_coupled.isChecked():
                    parts += ["--lc-end-coupled"]
                    if not self.ck_coupled_auto_l.isChecked():
                        parts += ["--lc-target-l", f"{self.sp_coupled_l.value():g}"]
                if self.ck_swap_end_lc.isChecked():
                    parts += ["--lc-swap-end-lc"]
            elif mode == "lc_equal_l":
                parts += ["--lc-coupled", "equal-l"]
            elif mode in ("lc_pi", "lc_t"):
                eff_topo = "t" if mode == "lc_t" else "pi"
                # Even-N unequal-termination ladders force series-first when R_S < R_L
                # and shunt-first when R_S > R_L for passive realizability.
                if (
                    r_l_cli is not None
                    and abs(r_l_cli - self.sp_r0.value()) > 1e-9 * max(self.sp_r0.value(), r_l_cli)
                    and not self.ck_auto_order.isChecked()
                    and self.sp_order.value() % 2 == 0
                ):
                    eff_topo = "t" if r_l_cli > self.sp_r0.value() else "pi"
                parts += ["--lc-topology", eff_topo]
            if self.ck_balanced.isChecked():
                parts += ["--lc-balanced"]
            if self.ck_ql.isChecked():
                parts += ["--lc-q", f"{self.sp_ql.value():g}"]
            if self.ck_qc.isChecked():
                parts += ["--lc-q-cap", f"{self.sp_qc.value():g}"]
            if (self.ck_ql.isChecked() or self.ck_qc.isChecked()) and self.ck_q_const.isChecked():
                parts += ["--lc-q-const"]
            if self.ck_parasitics.isChecked():
                if self.sp_dcr.value() > 0.0:
                    parts += ["--lc-dcr", f"{self.sp_dcr.value():g}"]
                if self.ck_srf.isChecked():
                    parts += ["--lc-srf", f"{self.sp_srf.value():g}"]
                if self.ck_esl.isChecked() and self.sp_esl.value() > 0.0:
                    parts += ["--lc-esl", f"{self.sp_esl.value():g}"]
            if self._zero_order is not None and approx in ("elliptic", "chebyshev2"):
                parts += ["--lc-zero-order", ",".join(str(i) for i in self._zero_order)]
            ser_l = self.cb_eseries_l.currentData()
            ser_c = self.cb_eseries_c.currentData()
            if ser_l is not None and ser_l == ser_c:
                parts += ["--lc-eseries", str(ser_l)]
            else:
                if ser_l is not None:
                    parts += ["--lc-eseries-l", str(ser_l)]
                if ser_c is not None:
                    parts += ["--lc-eseries-c", str(ser_c)]
        return " ".join(parts)

    def _append_log(self, category: str, summary: str, details: str | None = None) -> None:
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        lines = [f"[{ts}] [{category}] {summary}"]
        if details:
            for ln in details.rstrip().splitlines():
                lines.append(f"    {ln}")
        lines.append("")
        raw_block = "\n".join(lines)
        self._raw_log_blocks.append(raw_block)
        self.log_view.appendPlainText(localize_log_text(raw_block, self._language))
        self._log_entries += 1
        self.lbl_log_count.setText(_format_log_count(self._log_entries, self._language))

    def _refresh_logs_view(self) -> None:
        """Re-render all stored application log entries in ``self._language``."""
        if not self._raw_log_blocks:
            return
        rendered = "\n".join(localize_log_text(b, self._language) for b in self._raw_log_blocks)
        self.log_view.setPlainText(rendered)
        self.lbl_log_count.setText(_format_log_count(self._log_entries, self._language))

    def _copy_cli_command(self) -> None:
        QApplication.clipboard().setText(self.cli_cmd_edit.text())
        msg = tr("Copied CLI command to clipboard.", self._language)
        self.statusBar().showMessage(msg)
        self.show_toast(msg.rstrip("."))

    def _copy_logs(self) -> None:
        QApplication.clipboard().setText(self.log_view.toPlainText())
        msg = tr("Copied App Logs to clipboard.", self._language)
        self.statusBar().showMessage(msg)
        self.show_toast(msg.rstrip("."))

    def _copy_tf(self) -> None:
        QApplication.clipboard().setText(self.tf_view.toPlainText())
        msg = tr("Copied Transfer Function to clipboard.", self._language)
        self.statusBar().showMessage(msg)
        self.show_toast(msg.rstrip("."))

    def _current_export_stem(self, suffix: str = "") -> str:
        """Build a descriptive filename stem for the active design."""
        if self._last_spec is not None:
            s = self._last_spec
            if s.asymmetric and s.order_hi is not None:
                ord_tag = f"{s.order}x{s.order_hi}"
            else:
                ord_tag = str(len(self._last_proto.poles) if self._last_proto is not None else s.order)
            base = f"filterbench_{s.approx.value}_{s.ftype.value}_{ord_tag}"
        elif self._last_dig is not None:
            base = f"filterbench_{self._last_dig.kind}"
        else:
            base = "filterbench"
        return f"{base}_{suffix}" if suffix else base

    def _default_export_filename(
        self,
        ext: str,
        *,
        suffix: str = "",
        now: datetime.datetime | None = None,
    ) -> str:
        """Default date/time-stamped export filename ``<stem>_YYYYMMDD_HHMMSS<ext>``."""
        stem = self._current_export_stem(suffix)
        if self._settings.timestamp_filenames:
            return timestamped_filename(stem, ext, now=now)
        clean_ext = ext if (not ext or ext.startswith(".")) else f".{ext}"
        return f"{stem}{clean_ext}"

    def _default_save_dir(self, *, for_export: bool = False) -> Path:
        """Default directory suggested by Open/Save/Export dialogs.

        For exports, prefers the last user-chosen export folder (persisted in
        ``AppSettings.last_export_dir``) when it still exists, falling back to
        the active project folder or the user's Documents folder.
        """
        if for_export:
            raw = str(getattr(self._settings, "last_export_dir", "") or "").strip()
            if raw:
                cand = Path(raw).expanduser()
                if cand.is_dir():
                    return cand
        if self._project_path is not None and self._project_path.parent.is_dir():
            return self._project_path.parent
        return default_documents_dir()

    def _remember_export_dir(self, file_path: str | Path) -> None:
        """Persist the parent folder of an exported document for subsequent exports."""
        try:
            folder = Path(file_path).expanduser().resolve().parent
        except OSError:
            return
        if not folder.is_dir():
            return
        folder_str = str(folder)
        if self._settings.last_export_dir == folder_str:
            return
        self._settings = _dc_replace(self._settings, last_export_dir=folder_str).normalized()
        if self._settings_path is not None:
            try:
                save_settings(self._settings, self._settings_path)
            except OSError:
                pass

    def _default_export_path(
        self,
        ext: str,
        *,
        suffix: str = "",
        filename: str | None = None,
        now: datetime.datetime | None = None,
        for_export: bool = True,
    ) -> str:
        """Default full save path ``<default_save_dir>/<filename>`` for Save/Export dialogs."""
        fname = (
            filename
            if filename is not None
            else self._default_export_filename(ext, suffix=suffix, now=now)
        )
        return str(self._default_save_dir(for_export=for_export) / fname)

    def _save_logs(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Save App Logs", self._language), self._default_export_path(".txt", suffix="log"),
            "Text Logs (*.txt *.log);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = Path(chosen)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(self.log_view.toPlainText(), encoding="utf-8")
            self._remember_export_dir(dest)
            self.statusBar().showMessage(f"Saved App Logs -> {dest}")
            self.show_toast(tr_fmt("Logs saved · {name}", self._language, name=dest.name))
        except OSError as exc:
            self._set_error(f"Failed to save logs: {exc}")
            self._append_log("ERROR", f"Failed to save logs: {exc}")

    def _clear_logs(self) -> None:
        self.log_view.clear()
        self._raw_log_blocks.clear()
        self._log_entries = 0
        self.lbl_log_count.setText(_format_log_count(0, self._language))

    # ------------------------------------------------------------------
    # Project Workspace Persistence (New / Open / Save / Save As)
    # ------------------------------------------------------------------

    def _mark_dirty(self) -> None:
        if self._loading_state:
            return
        if not self._project_dirty:
            self._project_dirty = True
            self._update_window_title()
        if self._settings.auto_save_project and self._project_path is not None:
            self._autosave_timer.start()

    def _perform_autosave(self) -> bool:
        """Silently auto-save the current workspace if Auto-Save is on and a project file exists."""
        self._autosave_timer.stop()
        if (
            not self._settings.auto_save_project
            or self._project_path is None
            or not self._project_dirty
        ):
            return False
        proj = self.export_project()
        try:
            saved = save_project(proj, self._project_path)
        except (ProjectFileError, OSError) as exc:
            self._append_log("ERROR", f"Auto-save failed for {self._project_path}: {exc}")
            return False
        self._project_path = saved
        self._project_dirty = False
        self._update_window_title()
        self._append_log("AUTO-SAVE", f"Auto-saved workspace '{proj.name}' -> {saved}")
        self.statusBar().showMessage(f"Auto-saved · {saved.name}")
        return True

    def _update_circuit_tab_controls(self, _index: int = -1) -> None:
        """Show schematic zoom/Fit/SVG buttons on Schematic tab while keeping variant bar pinned."""
        if hasattr(self, "schematic_toolbar") and hasattr(self, "circuit_tabs"):
            cur_w = self.circuit_tabs.currentWidget()
            is_schematic = cur_w is self.schematic_view
            self.schematic_toolbar.setVisible(is_schematic)
            if hasattr(self, "bom_variant_bar"):
                has_lc = self._last_lc_real is not None and ("base" in self._lc_variants)
                self.bom_variant_bar.setVisible(has_lc)

    def _update_window_title(self) -> None:
        star = "*" if self._project_dirty else ""
        if self._project_path:
            label = self._project_path.name
        elif self._project_name == "Untitled Project":
            label = tr("Untitled Project", self._language)
        else:
            label = self._project_name
        self.setWindowTitle(f"FilterBench v{__version__} — {label}{star}")

    def export_project(self) -> FilterProject:
        """Capture the full current GUI workspace into a FilterProject instance."""
        return FilterProject(
            name=self._project_name,
            notes=self._project_notes,
            params={
                "domain": str(self.cb_domain.currentData()),
                "approx": self._current_approx().value,
                "ftype": self._current_ftype().value,
                "order": int(self.sp_order.value()),
                "auto_order": bool(self.ck_auto_order.isChecked()),
                "asymmetric": bool(self.ck_asym.isChecked()),
                "order_hi": int(self.sp_order_hi.value()),
                "cutoff_hz": float(self.sp_cutoff.value()),
                "cutoff2_hz": float(self.sp_cutoff2.value()),
                "rp_db": float(self.sp_rp.value()),
                "rs_db": float(self.sp_rs.value()),
                "fstop_hz": float(self.sp_fstop.value()),
                "analog_mode": str(self.cb_analog_mode.currentData()),
                "r0": float(self.sp_r0.value()),
                "r_load": float(self.sp_r0.value() if self.ck_rl_follow.isChecked() else self.sp_rl.value()),
                "r_load_linked": bool(self.ck_rl_follow.isChecked()),
                "use_ql": bool(self.ck_ql.isChecked()),
                "ql": float(self.sp_ql.value()),
                "use_qc": bool(self.ck_qc.isChecked()),
                "qc": float(self.sp_qc.value()),
                "q_const": bool(self.ck_q_const.isChecked()),
                "eseries_l": self.cb_eseries_l.currentData(),
                "eseries_c": self.cb_eseries_c.currentData(),
                "balanced": bool(self.ck_balanced.isChecked()),
                "coupled_auto_l": bool(self.ck_coupled_auto_l.isChecked()),
                "coupled_l_h": float(self.sp_coupled_l.value()),
                "end_coupled": bool(self.ck_end_coupled.isChecked()),
                "swap_end_lc": bool(self.ck_swap_end_lc.isChecked()),
                "use_parasitics": bool(self.ck_parasitics.isChecked()),
                "dcr_ohm": float(self.sp_dcr.value()),
                "use_srf": bool(self.ck_srf.isChecked()),
                "srf_hz": float(self.sp_srf.value()),
                "use_esl": bool(self.ck_esl.isChecked()),
                "esl_h": float(self.sp_esl.value()),
                "zero_order": (
                    ",".join(str(i) for i in self._zero_order)
                    if self._zero_order is not None
                    else ""
                ),
                "fitted_elements": (
                    [
                        {
                            "kind": el.kind,
                            "value": float(el.value),
                            "value2": float(el.value2),
                        }
                        for el in self._last_lc_real.elements
                    ]
                    if (self._active_lc_variant == "fit" and self._last_lc_real is not None)
                    else None
                ),
                "cap_nf": float(self.sp_cap_nf.value()),
                "active_stage_topo": str(self.cb_active_stage_topo.currentData() or "auto"),
                "active_eseries_r": self.cb_active_eseries_r.currentData(),
                "active_eseries_c": self.cb_active_eseries_c.currentData(),
                "notch_hz": self.ed_notches.text().strip(),
                "notch_q": float(self.sp_notch_q.value()),
                "fs_hz": float(self.sp_fs.value()),
                "iir_method": str(self.cb_method.currentData()),
                "fir_taps": int(self.sp_taps.value()),
                "fir_window": str(self.cb_window.currentData()),
                "kaiser_beta": float(self.sp_beta.value()),
            },
            ui_state={
                "theme": self._pal["name"],
                "layout": self._layout_mode,
                "bode_view": self._bode_view,
                "time_view": self._time_view,
                "show_base": bool(self.ck_base.isChecked()),
                "show_s21": bool(self.ck_s21.isChecked()),
                "show_s11": bool(self.ck_s11.isChecked()),
                "lin_freq": bool(self.ck_lin_freq.isChecked()),
                "show_gd": bool(self.ck_gd.isChecked()),
                "show_markers": bool(self.ck_markers.isChecked()),
                "active_chart_tab": int(self.tabs.currentIndex()),
                "active_circuit_tab": int(self.circuit_tabs.currentIndex()),
                "left_pane_visible": bool(self.btn_toggle_left.isChecked()),
                "context_help_visible": bool(self.btn_context_help.isChecked()),
            },
        )

    def _apply_params_dict(self, p: dict[str, Any]) -> None:
        if "domain" in p:
            idx = self.cb_domain.findData(p["domain"])
            if idx >= 0:
                self.cb_domain.setCurrentIndex(idx)
        if "approx" in p:
            idx = self.cb_approx.findData(Approximation(p["approx"]))
            if idx >= 0:
                self.cb_approx.setCurrentIndex(idx)
        if "ftype" in p:
            idx = list(FilterType).index(FilterType(p["ftype"]))
            self.cb_type.setCurrentIndex(idx)
        if "auto_order" in p:
            self.ck_auto_order.setChecked(bool(p["auto_order"]))
        if "asymmetric" in p:
            self.ck_asym.setChecked(bool(p["asymmetric"]))
        self._refresh_topology_options(preferred_mode=p.get("analog_mode"))
        if "analog_mode" in p:
            idx = self.cb_analog_mode.findData(p["analog_mode"])
            if idx >= 0:
                self.cb_analog_mode.setCurrentIndex(idx)
        self._sync_order_constraints(notify=False, snap_current=False)
        if "order" in p:
            self.sp_order.setValue(int(p["order"]))
        if "order_hi" in p:
            self.sp_order_hi.setValue(int(p["order_hi"]))
        if "cutoff_hz" in p:
            self.sp_cutoff.setValue(float(p["cutoff_hz"]))
        if "cutoff2_hz" in p:
            self.sp_cutoff2.setValue(float(p["cutoff2_hz"]))
        if "rp_db" in p:
            self.sp_rp.setValue(float(p["rp_db"]))
        if "rs_db" in p:
            self.sp_rs.setValue(float(p["rs_db"]))
        if "fstop_hz" in p:
            self.sp_fstop.setValue(float(p["fstop_hz"]))
        if "r0" in p:
            self.sp_r0.setValue(float(p["r0"]))
        r0_cur = float(self.sp_r0.value())
        if "r_load_linked" in p:
            rl_linked = bool(p["r_load_linked"])
        elif "r_load" in p and p["r_load"] is not None:
            rl_val_in = float(p["r_load"])
            rl_linked = abs(rl_val_in - r0_cur) <= 1e-9 * max(r0_cur, rl_val_in)
        else:
            rl_linked = True
        self.ck_rl_follow.setChecked(rl_linked)
        self.sp_rl.setEnabled(not rl_linked)
        self.sp_rl.setValue(r0_cur if rl_linked else float(p.get("r_load", r0_cur)))
        if "use_ql" in p:
            self.ck_ql.setChecked(bool(p["use_ql"]))
        if "ql" in p:
            self.sp_ql.setValue(float(p["ql"]))
        if "use_qc" in p:
            self.ck_qc.setChecked(bool(p["use_qc"]))
        if "qc" in p:
            self.sp_qc.setValue(float(p["qc"]))
        if "q_const" in p:
            self.ck_q_const.setChecked(bool(p["q_const"]))
        if "eseries_l" in p:
            idx = self.cb_eseries_l.findData(p["eseries_l"])
            self.cb_eseries_l.setCurrentIndex(max(0, idx))
        if "eseries_c" in p:
            idx = self.cb_eseries_c.findData(p["eseries_c"])
            self.cb_eseries_c.setCurrentIndex(max(0, idx))
        if "balanced" in p:
            self.ck_balanced.setChecked(bool(p["balanced"]))
        if "coupled_auto_l" in p:
            self.ck_coupled_auto_l.setChecked(bool(p["coupled_auto_l"]))
        if "coupled_l_h" in p:
            self.sp_coupled_l.setValue(float(p["coupled_l_h"]))
        if "end_coupled" in p:
            self.ck_end_coupled.setChecked(bool(p["end_coupled"]))
        if "swap_end_lc" in p:
            self.ck_swap_end_lc.setChecked(bool(p["swap_end_lc"]))
        if "use_parasitics" in p:
            self.ck_parasitics.setChecked(bool(p["use_parasitics"]))
        if "dcr_ohm" in p:
            self.sp_dcr.setValue(float(p["dcr_ohm"]))
        if "use_srf" in p:
            self.ck_srf.setChecked(bool(p["use_srf"]))
            self.sp_srf.setEnabled(bool(p["use_srf"]))
        if "srf_hz" in p:
            self.sp_srf.setValue(float(p["srf_hz"]))
        if "use_esl" in p:
            self.ck_esl.setChecked(bool(p["use_esl"]))
            self.sp_esl.setEnabled(bool(p["use_esl"]))
        if "esl_h" in p:
            self.sp_esl.setValue(float(p["esl_h"]))
        if "zero_order" in p:
            raw_z = str(p["zero_order"] or "").strip()
            self._zero_order = (
                tuple(int(t.strip()) for t in raw_z.split(",") if t.strip())
                if raw_z else None
            )
        else:
            self._zero_order = None
        if "cap_nf" in p:
            self.sp_cap_nf.setValue(float(p["cap_nf"]))
        if "active_stage_topo" in p:
            idx = self.cb_active_stage_topo.findData(p["active_stage_topo"])
            self.cb_active_stage_topo.setCurrentIndex(max(0, idx))
        if "active_eseries_r" in p:
            idx = self.cb_active_eseries_r.findData(p["active_eseries_r"])
            self.cb_active_eseries_r.setCurrentIndex(max(0, idx))
        if "active_eseries_c" in p:
            idx = self.cb_active_eseries_c.findData(p["active_eseries_c"])
            self.cb_active_eseries_c.setCurrentIndex(max(0, idx))
        if "notch_hz" in p:
            self.ed_notches.setText(str(p["notch_hz"] or ""))
        if "notch_q" in p:
            self.sp_notch_q.setValue(float(p["notch_q"]))
        if "fs_hz" in p:
            self.sp_fs.setValue(float(p["fs_hz"]))
        if "iir_method" in p:
            idx = self.cb_method.findData(p["iir_method"])
            if idx >= 0:
                self.cb_method.setCurrentIndex(idx)
        if "fir_taps" in p:
            self.sp_taps.setValue(int(p["fir_taps"]))
        if "fir_window" in p:
            idx = self.cb_window.findData(p["fir_window"])
            if idx >= 0:
                self.cb_window.setCurrentIndex(idx)
        if "kaiser_beta" in p:
            self.sp_beta.setValue(float(p["kaiser_beta"]))

    def apply_project(self, project: FilterProject, *, path: Path | None = None) -> None:
        """Restore a complete FilterProject into the GUI and synthesize."""
        self._autosave_timer.stop()
        self._loading_state = True
        try:
            self._project_name = project.name
            self._project_notes = project.notes
            self._project_path = path

            self.cb_preset.blockSignals(True)
            self.cb_preset.setCurrentIndex(0)
            self.cb_preset.set_last_applied_key(None)
            self.cb_preset.blockSignals(False)
            self._update_preset_actions()

            self._apply_params_dict(project.params)

            ui = project.ui_state
            self.ck_base.setChecked(bool(ui.get("show_base", True)))
            self.ck_s21.setChecked(bool(ui.get("show_s21", True)))
            self.ck_s11.setChecked(bool(ui.get("show_s11", True)))
            self.ck_lin_freq.setChecked(bool(ui.get("lin_freq", False)))
            self.ck_gd.setChecked(bool(ui.get("show_gd", True)))
            self.ck_markers.setChecked(bool(ui.get("show_markers", True)))
            self._set_bode_view(str(ui.get("bode_view", "all")), redraw=False, mark_dirty=False)
            self._set_time_view(str(ui.get("time_view", "all")), redraw=False, mark_dirty=False)
            self._set_layout_mode(str(ui.get("layout", "side_by_side")), mark_dirty=False)
            self.btn_toggle_left.setChecked(bool(ui.get("left_pane_visible", True)))
            self.btn_context_help.setChecked(bool(ui.get("context_help_visible", True)))
            self.tabs.setCurrentIndex(int(ui.get("active_chart_tab", 0)))
            self.circuit_tabs.setCurrentIndex(int(ui.get("active_circuit_tab", 0)))

            # Preserve the user's active application Color Theme from Settings
            # rather than letting a loaded project's ui_state["theme"] (e.g.
            # headless AI/MCP default "dark") hijack the workbench theme.
            self._sync_visibility()
        finally:
            self._loading_state = False

        self._project_dirty = False
        self._update_window_title()
        self._clear_lc_variants()
        self.on_design()
        fitted_els = project.params.get("fitted_elements")
        if (
            isinstance(fitted_els, list)
            and self._last_lc_ideal is not None
            and len(fitted_els) == len(self._last_lc_ideal.elements)
            and all(
                isinstance(r, dict) and str(r.get("kind") or "") == el.kind
                for r, el in zip(fitted_els, self._last_lc_ideal.elements)
            )
        ):
            p = project.params
            fitted_lad = _dc_replace(
                self._last_lc_ideal,
                elements=[
                    _dc_replace(
                        el,
                        value=float(r["value"]),
                        value2=float(r.get("value2", 0.0) or 0.0),
                    )
                    for el, r in zip(self._last_lc_ideal.elements, fitted_els)
                ],
            )
            q_coil = float(p["ql"]) if p.get("use_ql") else None
            q_cap = float(p["qc"]) if p.get("use_qc") else None
            if q_coil is not None or q_cap is not None:
                fitted_lad = with_component_q(
                    fitted_lad,
                    q_coil=q_coil,
                    q_cap=q_cap,
                    freq_dependent=bool(p.get("q_const", True)),
                )
            if p.get("use_parasitics"):
                dcr = float(p.get("dcr_ohm", 0.0))
                srf = float(p["srf_hz"]) if p.get("use_srf") else None
                esl = float(p["esl_h"]) if p.get("use_esl") else 0.0
                if dcr > 0.0 or srf is not None or esl > 0.0:
                    fitted_lad = with_parasitics(fitted_lad, dcr_ohm=dcr, srf_hz=srf, esl_h=esl)
            ser_l = str(p.get("eseries_l") or "exact")
            ser_c = p.get("eseries_c")
            badge_s = f"✓ Discrete Fit (L={ser_l}, C={ser_c or 'Opt'})"
            self._store_lc_variant(
                "fit",
                fitted_lad,
                meta={"source_mode": "fit", "series_l": ser_l, "series_c": ser_c, "badge": badge_s},
                verify_label="✓ Discrete Fit",
                tooltip=badge_s,
                activate=True,
            )
            self.switch_lc_variant("fit", show_toast_msg=False)
            self._project_dirty = False
            self._update_window_title()

    def new_project(self) -> None:
        """Reset workspace to a clean default project."""
        proj = default_project()
        proj.params["r0"] = self._settings.default_r0
        proj.params["r_load"] = self._settings.default_r0
        proj.params["r_load_linked"] = True
        proj.params["q_const"] = self._settings.constant_q_default
        proj.ui_state["theme"] = self._pal["name"]
        proj.ui_state["layout"] = self._layout_mode
        proj.ui_state["left_pane_visible"] = self.btn_toggle_left.isChecked()
        proj.ui_state["context_help_visible"] = self.btn_context_help.isChecked()
        self.apply_project(proj, path=None)
        self._record_undo_step("New Project")
        self._append_log("PROJECT", "Created new project workspace (default Butterworth N=4 LP).")

    def open_project(self, path: str | Path | None = None) -> bool:
        """Load a saved ``.fbench.json`` workspace or import a legacy ``.ftr`` / ``.tfr`` file."""
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                tr("Open FilterBench Project", self._language),
                str(self._default_save_dir()),
                f"FilterBench Projects (*{PROJECT_EXTENSION} *.json);;Filter Files (*.ftr *.tfr);;All Files (*)",
            )
            if not chosen:
                return False
            path = Path(chosen)
        else:
            path = Path(path)

        if is_ftr_path(path):
            return self.import_ftr_file(path)

        try:
            proj = load_project(path)
        except ProjectFileError as exc:
            self._set_error(f"Project load failed: {exc}")
            self._append_log("ERROR", f"Failed to open project {path}: {exc}")
            return False

        self.apply_project(proj, path=path)
        self._record_undo_step(f"Open {proj.name}")
        self._append_log("PROJECT", f"Opened workspace '{proj.name}' from {path}")
        self.statusBar().showMessage(f"Opened project -> {path}")
        return True

    def import_ftr_file(self, path: str | Path | None = None) -> bool:
        """Import a legacy plain-text ``.ftr`` / ``.tfr`` filter design into the workbench."""
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                tr("Import Filter File (.ftr / .tfr)", self._language),
                str(self._default_save_dir(for_export=True)),
                "Filter Files (*.ftr *.tfr);;All Files (*)",
            )
            if not chosen:
                return False
            path = Path(chosen)
        else:
            path = Path(path)

        try:
            res = load_ftr_file(path)
        except FTRImportError as exc:
            self._set_error(f"Filter import failed: {exc}")
            self._append_log("ERROR", f"Failed to import filter file {path}: {exc}")
            return False

        # Preserve user's active theme and IDE pane layout instead of overwriting with defaults
        proj = res.project
        proj.ui_state["theme"] = self._pal["name"]
        proj.ui_state["layout"] = self._layout_mode
        proj.ui_state["left_pane_visible"] = self.btn_toggle_left.isChecked()
        proj.ui_state["context_help_visible"] = self.btn_context_help.isChecked()

        self.apply_project(proj, path=None)
        self._project_name = res.source_name
        self._project_dirty = True
        self._update_window_title()
        self._remember_export_dir(path)

        self._record_undo_step(f"Import {res.source_name}")
        detail_lines = [f"Source: {path}", f"Parsed: {res.summary}"]
        if res.reference_elements:
            detail_lines.append(f"Embedded reference elements: {len(res.reference_elements)}")
        if res.warnings:
            detail_lines.append("Warnings: " + " | ".join(res.warnings))
        self._append_log(
            "IMPORT",
            f"Imported filter file '{path.name}' -> {res.summary}",
            details="\n".join(detail_lines),
        )
        self.statusBar().showMessage(f"Imported filter -> {path.name} ({res.summary})")
        self.show_toast(tr_fmt("Imported filter · {name}", self._language, name=path.name))
        return True

    def save_project_file(self, path: str | Path | None = None) -> Path | None:
        """Save the current workspace to ``path`` or current project path."""
        target = Path(path) if path is not None else self._project_path
        if target is None:
            return self.save_project_as()
        proj = self.export_project()
        if proj.name == "Untitled Project":
            stem = target.name
            if stem.endswith(PROJECT_EXTENSION):
                stem = stem[: -len(PROJECT_EXTENSION)]
            elif target.suffix == ".json":
                stem = target.stem
            proj.name = stem or "FilterBench Project"
            self._project_name = proj.name
        try:
            saved = save_project(proj, target)
        except (ProjectFileError, OSError) as exc:
            self._set_error(f"Project save failed: {exc}")
            self._append_log("ERROR", f"Failed to save project {target}: {exc}")
            return None

        self._autosave_timer.stop()
        self._project_path = saved
        self._project_dirty = False
        self._update_window_title()
        self._append_log("PROJECT", f"Saved workspace '{proj.name}' -> {saved}")
        self.statusBar().showMessage(f"Saved project -> {saved}")
        self.show_toast(tr_fmt("Project saved · {name}", self._language, name=saved.name))
        return saved

    def save_project_as(self) -> Path | None:
        """Prompt for a destination filename (with date/time stamp) and save the workspace."""
        if self._project_path is not None:
            raw_stem = self._project_path.name
            if raw_stem.endswith(PROJECT_EXTENSION):
                raw_stem = raw_stem[: -len(PROJECT_EXTENSION)]
            else:
                raw_stem = self._project_path.stem
            fname = (
                timestamped_filename(raw_stem, PROJECT_EXTENSION)
                if self._settings.timestamp_filenames
                else f"{raw_stem}{PROJECT_EXTENSION}"
            )
            default_name = str(self._project_path.parent / fname)
        else:
            default_name = self._default_export_path(
                PROJECT_EXTENSION, suffix="project", for_export=False
            )
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Save FilterBench Project As", self._language),
            default_name,
            f"FilterBench Projects (*{PROJECT_EXTENSION});;JSON Files (*.json);;All Files (*)",
        )
        if not chosen:
            return None
        dest = Path(chosen)
        if not dest.name.endswith((".json", PROJECT_EXTENSION)):
            dest = dest.with_name(dest.name + PROJECT_EXTENSION)
        return self.save_project_file(dest)

    # ------------------------------------------------------------------
    # Theme Switching (Dark Navy / Dark Gray / Light / Light Gray) & Docs
    # ------------------------------------------------------------------

    def _apply_theme(self, pal: dict[str, Any]) -> None:
        self._pal = pal
        sync_app_theme_palette(pal)
        self.setStyleSheet(build_qss(pal))
        set_global_tooltip_qss(build_tooltip_qss(pal))
        is_dark = bool(pal.get("is_dark", True))
        set_global_menu_qss(
            build_menu_qss(pal),
            fg=str(pal["text"]),
            sel_fg=str(pal.get("accent_fg", "#FFFFFF")),
            dis_fg="#6B7080" if is_dark else "#9EA4B0",
        )
        self.schematic_view.set_palette(pal)
        for c in self.canvases.values():
            c.set_palette(pal)
        for tog in self._themed_toggles:
            tog.set_palette(pal)
        for sp in self._hairline_splitters:
            sp.set_palette(pal)
        for rv in self._rounded_viewports:
            rv.set_palette(pal)
        self.toast.set_palette(pal)
        if hasattr(self, "copilot_panel"):
            self.copilot_panel.set_palette(pal)
        if hasattr(self, "_preset_delegate"):
            self._preset_delegate.set_palette(pal)
        self._refresh_chrome_icons()
        if self._docs_dialog is not None:
            self._docs_dialog.apply_palette(pal)
        if self._settings_dialog is not None:
            self._settings_dialog.apply_palette(pal)
        if self._chart_window is not None:
            self._chart_window.setStyleSheet(build_qss(pal))
        # Refresh preset group header accent colors
        cur_pre = self.cb_preset.currentData()
        self._populate_presets_combo(select_key=cur_pre)
        self._refresh_info_label()
        if self._last_state is not None:
            self._redraw_plots()

    # ------------------------------------------------------------------
    # Interface Localization (EN / RU Live Switching)
    # ------------------------------------------------------------------

    def _capture_i18n_sources(self) -> None:
        """Snapshot canonical English texts/tooltips right after UI construction."""
        self._i18n_menus.clear()
        self._i18n_actions.clear()
        self._i18n_groupboxes.clear()
        self._i18n_texts.clear()
        self._i18n_tabs.clear()
        self._i18n_placeholders.clear()
        self._i18n_combos.clear()
        self._i18n_tips.clear()

        lang_act_ids = {id(a) for a in self._language_actions.values()}
        skip_act_ids = {id(self.act_undo), id(self.act_redo), *lang_act_ids}
        seen_menus: set[int] = set()
        seen_acts: set[int] = set()

        def _walk_menu(menu: QMenu) -> None:
            if id(menu) in seen_menus:
                return
            seen_menus.add(id(menu))
            if menu.title():
                self._i18n_menus.append((menu, menu.title()))
            for act in menu.actions():
                sub = act.menu()
                if sub is not None:
                    _walk_menu(sub)
                elif not act.isSeparator() and id(act) not in skip_act_ids and id(act) not in seen_acts:
                    seen_acts.add(id(act))
                    if act.text():
                        self._i18n_actions.append((act, act.text()))

        for act in self.menuBar().actions():
            sub = act.menu()
            if sub is not None:
                _walk_menu(sub)
        if hasattr(self, "_export_more_menu"):
            _walk_menu(self._export_more_menu)

        def _in_copilot(w: QWidget) -> bool:
            return hasattr(self, "copilot_panel") and (
                w is self.copilot_panel or self.copilot_panel.isAncestorOf(w)
            )

        for gb in self.findChildren(QGroupBox):
            if _in_copilot(gb):
                continue
            if gb.title():
                self._i18n_groupboxes.append((gb, gb.title()))

        dynamic_label_ids = {
            id(self.lbl_activity),
            id(self.lbl_pending),
            id(self.lbl_verify),
            id(self.lbl_info),
            id(self.lbl_log_count),
            id(self.lbl_chart_desc),
            id(self.lbl_rp_title),
            id(self.lbl_ctx_title),
            id(self.lbl_context_help),
            id(self.lbl_tip),
            id(self.lbl_s2p_overlay),
            id(self.lbl_compare_overlay),
        }
        for lbl in self.findChildren(QLabel):
            if _in_copilot(lbl) or id(lbl) in dynamic_label_ids:
                continue
            txt = lbl.text()
            if txt and txt not in ("FilterBench", "CLI:"):
                self._i18n_texts.append((lbl, txt))

        dynamic_btn_ids = {
            id(self.btn_design),
            id(self.btn_apply_fix),
            id(self.btn_max_circuit),
            id(self.btn_max_charts),
            id(self.btn_var_base),
            id(self.btn_export_chart),
            id(self.btn_detach_charts),
            id(self.btn_chart_clear_pins),
        }
        icon_only_texts = {"", "▶", "+", "−", "×", "⤢", "↙", "SVG"}
        for btn in self.findChildren(QPushButton):
            if _in_copilot(btn) or id(btn) in dynamic_btn_ids:
                continue
            txt = btn.text()
            if txt and txt not in icon_only_texts:
                self._i18n_texts.append((btn, txt))

        for tog in self._themed_toggles:
            txt = tog.text()
            if txt:
                self._i18n_texts.append((tog, txt))

        for tw in (self.circuit_tabs, self.tabs):
            for idx in range(tw.count()):
                self._i18n_tabs.append((tw, idx, tw.tabText(idx)))

        for le in (self.ed_notches, self.cli_cmd_edit):
            ph = le.placeholderText()
            if ph:
                self._i18n_placeholders.append((le, ph))

        # Static comboboxes whose labels should translate (NEVER cb_preset, NEVER _UnitSpinBox units!)
        # E-series entries ("E6".."E96") are absent from UI_RU and stay strictly English.
        static_combos = (
            self.cb_domain,
            self.cb_approx,
            self.cb_type,
            self.cb_eseries_l,
            self.cb_eseries_c,
            self.cb_active_stage_topo,
            self.cb_active_eseries_r,
            self.cb_active_eseries_c,
            self.cb_method,
            self.cb_window,
        )
        for cb in static_combos:
            items_en = [cb.itemText(i) for i in range(cb.count())]
            self._i18n_combos.append((cb, items_en))

        skip_tip_ids = {
            id(self.btn_undo),
            id(self.btn_redo),
            id(self.btn_del_preset),
            id(self.btn_var_base),
            id(self.btn_var_fit),
            id(self.btn_var_xform),
            id(self.lbl_pending),
            id(self.lbl_verify),
            id(self.lbl_s2p_overlay),
            id(self.lbl_compare_overlay),
            id(self.btn_apply_fix),
            *{id(w) for w in self._help_widgets},
        }
        for w in self.findChildren(QWidget):
            if _in_copilot(w) or id(w) in skip_tip_ids:
                continue
            tip = w.toolTip()
            if tip and not tip.startswith("FilterBench v"):
                self._i18n_tips.append((w, tip))

    def set_language(self, lang: str, *, persist: bool = True) -> None:
        """Switch the live interface, Context Help, and Documentation between ``'en'`` and ``'ru'``."""
        norm = normalize_language(lang)
        self._language = norm
        set_global_language(norm)
        if self._settings.language != norm:
            self._settings = _dc_replace(self._settings, language=norm).normalized()
            if persist and self._settings_path is not None:
                try:
                    save_settings(self._settings, self._settings_path)
                except OSError:
                    pass
        self._retranslate_ui()
        self._sync_settings_menu_checks()
        if self._settings_dialog is not None and not self._settings_dialog._loading:
            self._settings_dialog.load_from_settings(self._settings)

    def _retranslate_ui(self) -> None:
        """Apply ``self._language`` live across menus, panels, BOM, charts, help, and open dialogs."""
        lang = self._language
        for menu, raw in self._i18n_menus:
            menu.setTitle(tr(raw, lang))
        for act, raw in self._i18n_actions:
            act.setText(tr(raw, lang))
        for gb, raw in self._i18n_groupboxes:
            gb.setTitle(tr(raw, lang))
        for widget, raw in self._i18n_texts:
            widget.setText(tr(raw, lang))
        for tw, idx, raw in self._i18n_tabs:
            tw.setTabText(idx, tr(raw, lang))
        for le, raw in self._i18n_placeholders:
            le.setPlaceholderText(tr(raw, lang))
        for cb, items_en in self._i18n_combos:
            cb.blockSignals(True)
            try:
                cur_data = cb.currentData()
                for i, raw in enumerate(items_en):
                    if i < cb.count():
                        cb.setItemText(i, tr(raw, lang))
                pos = cb.findData(cur_data)
                if pos >= 0:
                    cb.setCurrentIndex(pos)
            finally:
                cb.blockSignals(False)
        for w, raw_tip in self._i18n_tips:
            w.setToolTip(tr(raw_tip, lang))

        # Update Context Help whatsThis text on registered widgets (keeping compact tooltips intact)
        help_map = HELP_RU if lang == "ru" else HELP
        for target, key in self._help_widgets.items():
            tip = help_map.get(key, HELP.get(key, ""))
            if tip:
                target.setWhatsThis(tip)

        # Dynamic controls (preserving current selections & keeping presets/units/E-series EN)
        self._refresh_topology_options()
        self._sync_order_constraints(notify=False, snap_current=False)
        cur_pre = self.cb_preset.currentData()
        self._populate_presets_combo(select_key=cur_pre)
        self.bom_table.setHorizontalHeaderLabels([tr(h, lang) for h in _BOM_HEADERS_EN])
        self.lbl_tip.setText(TIPS_HTML_RU if lang == "ru" else TIPS_HTML_EN)
        self.show_context_help(self._context_topic)
        self._on_tab_changed(self.tabs.currentIndex())
        self._set_pending_synthesis(self._pending_synthesis)
        if not self._pending_synthesis and self._raw_verify_badge:
            loc_badge = localize_engineering_phrase(self._raw_verify_badge, lang)
            self.lbl_verify.setText(loc_badge)
            self.lbl_verify.setToolTip(loc_badge)
        self._sync_undo_ui()
        self._sync_bom_variant_ui()
        self._sync_chart_toolbar_state()
        if self._chart_window is not None:
            self._chart_window.setWindowTitle(tr("FilterBench — Charts & Analysis", lang))
        self._update_preset_actions()
        self._update_window_title()
        self._populate_bom(self._last_doc)
        self._refresh_logs_view()
        self._refresh_tf_view()
        self.lbl_log_count.setText(_format_log_count(self._log_entries, lang))
        self.schematic_view.update()
        for c in self.canvases.values():
            c.set_language(lang)
        self._refresh_info_label()
        if self._last_state is not None:
            self._redraw_plots()

        if self._docs_dialog is not None:
            self._docs_dialog.apply_language(lang)
        self._update_right_pane_title()
        if hasattr(self, "copilot_panel"):
            self.copilot_panel.set_lang(lang)
            self._update_copilot_context()

    # ------------------------------------------------------------------
    # Application Settings (Grouped-Card Dialog + Persistent Preferences)
    # ------------------------------------------------------------------

    def _sync_settings_menu_checks(self) -> None:
        for lcode, act in self._language_actions.items():
            act.blockSignals(True)
            act.setChecked(self._language == lcode)
            act.blockSignals(False)
        self.act_auto_synth.blockSignals(True)
        self.act_auto_synth.setChecked(self._settings.auto_synthesize)
        self.act_auto_synth.blockSignals(False)
        self.act_auto_save.blockSignals(True)
        self.act_auto_save.setChecked(self._settings.auto_save_project)
        self.act_auto_save.blockSignals(False)
        self.act_ts_names.blockSignals(True)
        self.act_ts_names.setChecked(self._settings.timestamp_filenames)
        self.act_ts_names.blockSignals(False)
        for bval, act in self._ring_band_actions.items():
            act.blockSignals(True)
            act.setChecked(abs(self._settings.ringing_settle_band - bval) < 1e-9)
            act.blockSignals(False)
        for dval, act in self._display_digit_actions.items():
            act.blockSignals(True)
            act.setChecked(int(self._settings.display_digits) == dval)
            act.blockSignals(False)

    def _rebuild_current_schematic(self) -> None:
        """Rebuild the currently displayed schematic & BOM using active display precision."""
        sig = self._settings.display_digits
        spec = self._last_spec
        badge = self._last_doc.badge if self._last_doc is not None else self.lbl_verify.text()
        if self._last_lc_real is not None:
            meta = self._lc_bom_meta
            doc = schematic_from_lc_ladder(
                self._last_lc_real,
                approx_label=self._last_approx_label,
                rp_db=spec.rp_db if spec else None,
                rs_db=spec.rs_db if spec else None,
                badge=badge,
                sig=sig,
                ideal_ladder=self._last_lc_ideal,
                source_mode=str(meta.get("source_mode") or ""),
                series_l=meta.get("series_l"),
                series_c=meta.get("series_c"),
            )
        elif self._last_st is not None:
            doc = schematic_from_st_ladder(self._last_st, badge=badge, sig=sig)
        elif self._last_cascade is not None:
            title = self._last_doc.title if self._last_doc is not None else "Active Op-Amp Cascade"
            doc = schematic_from_active_cascade(
                self._last_cascade,
                title=title,
                badge=badge,
                sig=sig,
                series_r=self.cb_active_eseries_r.currentData(),
                series_c=self.cb_active_eseries_c.currentData(),
            )
        else:
            return
        self._last_doc = doc
        self.schematic_view.set_document(doc)
        self._populate_bom(doc)

    def apply_settings(self, settings: AppSettings, *, persist: bool = True) -> None:
        """Apply updated :class:`AppSettings` live to the workbench and optionally save to disk."""
        prev = self._settings
        s = settings.normalized()
        self._settings = s
        if persist and self._settings_path is not None:
            try:
                save_settings(s, self._settings_path)
            except OSError:
                pass

        self._loading_state = True
        need_redraw = False
        lang_changed = (s.language != prev.language) or (s.language != self._language)
        try:
            new_pal = self._resolve_settings_palette(s)
            if new_pal != self._pal:
                self._apply_theme(new_pal)
            if lang_changed:
                self._language = normalize_language(s.language)
                set_global_language(self._language)
            if s.default_layout != prev.default_layout and s.default_layout != self._layout_mode:
                self._set_layout_mode(s.default_layout, mark_dirty=False)
            if s.default_bode_view != prev.default_bode_view and s.default_bode_view != self._bode_view:
                self._set_bode_view(s.default_bode_view, redraw=False, mark_dirty=False)
                need_redraw = True
            if s.show_left_pane != prev.show_left_pane:
                self.btn_toggle_left.setChecked(s.show_left_pane)
            if s.show_right_pane != prev.show_right_pane:
                self.btn_context_help.setChecked(s.show_right_pane)
            if s.right_panel_mode != prev.right_panel_mode:
                self.set_right_panel_mode(
                    s.right_panel_mode, show_pane=s.show_right_pane, persist=False
                )
            if hasattr(self, "copilot_panel"):
                if (
                    s.ai_opencode_config != prev.ai_opencode_config
                    or s.ai_active_model != prev.ai_active_model
                    or s.ai_max_steps != prev.ai_max_steps
                    or s.ai_reasoning_effort != prev.ai_reasoning_effort
                ):
                    self.copilot_panel.apply_config(
                        s.ai_opencode_config,
                        active_model=s.ai_active_model,
                        max_steps=s.ai_max_steps,
                        reasoning_effort=s.ai_reasoning_effort,
                    )
                if s.ai_workspace_dir != prev.ai_workspace_dir:
                    self.copilot_panel.set_workspace_dir(s.ai_workspace_dir)
                if s.ai_permissions != prev.ai_permissions:
                    self.copilot_panel.set_permissions(s.ai_permissions)
            if s.show_derived_points != prev.show_derived_points:
                self.ck_markers.setChecked(s.show_derived_points)
                need_redraw = True
            if s.show_base_overlay != prev.show_base_overlay:
                self.ck_base.setChecked(s.show_base_overlay)
                need_redraw = True
            if abs(s.ringing_settle_band - prev.ringing_settle_band) > 1e-9:
                need_redraw = True
            self._sync_settings_menu_checks()
        finally:
            self._loading_state = False

        if lang_changed:
            self._retranslate_ui()
        if self._settings_dialog is not None and not self._settings_dialog._loading:
            self._settings_dialog.load_from_settings(s)
        if s.auto_save_project:
            if self._project_path is not None and self._project_dirty:
                self._perform_autosave()
        else:
            self._autosave_timer.stop()
        if need_redraw and self._last_state is not None:
            self._redraw_plots()
        if s.display_digits != prev.display_digits:
            self._rebuild_current_schematic()

    def open_settings(self, *, scroll_to_ai: bool = False) -> None:
        """Open the FilterBench Settings dialog."""
        if self._settings_dialog is None:
            self._settings_dialog = SettingsDialog(self._settings, self._pal, self)
            self._settings_dialog.settings_changed.connect(self.apply_settings)
        else:
            self._settings_dialog.apply_palette(self._pal)
            self._settings_dialog.load_from_settings(self._settings)
            self._settings_dialog.refresh_mcp_harnesses(self._language)
        if scroll_to_ai:
            self._settings_dialog.scroll_to_ai_section()
        self._settings_dialog.exec()

    def _on_menu_auto_synth_toggled(self, enabled: bool) -> None:
        self.apply_settings(_dc_replace(self._settings, auto_synthesize=enabled))

    def _on_menu_auto_save_toggled(self, enabled: bool) -> None:
        self.apply_settings(_dc_replace(self._settings, auto_save_project=enabled))

    def _on_menu_timestamp_toggled(self, enabled: bool) -> None:
        self.apply_settings(_dc_replace(self._settings, timestamp_filenames=enabled))

    def _set_ringing_band(self, band: float) -> None:
        self.apply_settings(_dc_replace(self._settings, ringing_settle_band=band))

    def _set_display_digits(self, digits: int) -> None:
        self.apply_settings(_dc_replace(self._settings, display_digits=int(digits)))

    def _show_about(self) -> None:
        if self._language == "ru":
            body = tr_fmt("About FilterBench Body", "ru", ver=__version__)
        else:
            body = (
                f"<b>FilterBench v{__version__}</b><br><br>"
                "Verification-first RF, Analog &amp; Digital Filter Design Workbench.<br>"
                "Darlington LC Synthesis · Active Op-Amp Cascades · Linear-AC SPICE MNA · "
                "Digital IIR/FIR · Printable Vector PDF Dossiers.<br><br>"
                "Licensed under Apache-2.0."
            )
        QMessageBox.about(self, tr("About FilterBench", self._language), body)

    def set_theme(self, theme_name: str) -> None:
        """Switch to any of the four supported themes ('dark', 'dark_gray', 'light', 'light_gray')."""
        base_pal = get_palette(theme_name)
        is_dark = bool(base_pal.get("is_dark", True))
        txt_ov = self._settings.text_color
        mut_ov = self._settings.muted_text_color
        if txt_ov and (is_dark != (_contrast_fg(txt_ov) == "#14161A")):
            txt_ov = ""
        if mut_ov and (is_dark != (_contrast_fg(mut_ov) == "#14161A")):
            mut_ov = ""
        self._settings = _dc_replace(
            self._settings,
            theme=base_pal["name"],
            text_color=txt_ov,
            muted_text_color=mut_ov,
        ).normalized()
        pal = self._resolve_settings_palette(self._settings)
        self._apply_theme(pal)
        if self._settings_path is not None:
            try:
                save_settings(self._settings, self._settings_path)
            except OSError:
                pass
        self._mark_dirty()

    def _toggle_theme(self) -> None:
        """Toggle between dark and light polarity (preserving existing tests & quick toggle)."""
        cur = self._pal["name"]
        nxt = {"dark": "light", "light": "dark", "dark_gray": "light_gray", "light_gray": "dark_gray"}.get(cur, "light")
        self.set_theme(nxt)

    def _load_example(self, key: str) -> None:
        """Load any built-in or user preset by key into the live workbench."""
        ex = self._presets_by_key.get(key)
        if ex is None:
            for item in all_presets(self._user_presets_path):
                if item["key"] == key:
                    ex = item
                    break
        if ex is None:
            return
        self._loading_state = True
        try:
            raw_params = dict(ex["params"])
            merged = default_params()
            if "r_load" in raw_params and "r_load_linked" not in raw_params:
                merged.pop("r_load_linked", None)
            merged.update(raw_params)
            self._apply_params_dict(merged)
            self.cb_preset.blockSignals(True)
            idx = self.cb_preset.findData(key)
            if idx >= 0:
                self.cb_preset.setCurrentIndex(idx)
            self.cb_preset.set_last_applied_key(str(key))
            self.cb_preset.blockSignals(False)
            self._update_preset_actions()
            self._sync_visibility()
        finally:
            self._loading_state = False
        self._mark_dirty()
        self._append_log("PRESET", f"Loaded preset: {ex['title']}")
        self._clear_lc_variants()
        self.on_design()
        self._record_undo_step(f"Preset: {ex['title']}")

    def _apply_preset(self) -> None:
        if self._loading_state:
            return
        key = self.cb_preset.currentData()
        if key is None:
            self._update_preset_actions()
            return
        self._load_example(str(key))

    def _show_docs(self, tab_key: str = "overview") -> None:
        if self._docs_dialog is None:
            self._docs_dialog = DocsDialog(
                self._pal,
                self,
                user_presets_path=self._user_presets_path,
                language=self._language,
            )
            self._docs_dialog.example_requested.connect(self._load_example)
            self._docs_dialog.preset_delete_requested.connect(self._confirm_and_remove_preset)
        else:
            self._docs_dialog.apply_palette(self._pal)
            self._docs_dialog.apply_language(self._language)
            self._docs_dialog.refresh_examples()
        self._docs_dialog.show_tab(tab_key)
        self._docs_dialog.exec()

    def _show_help(self) -> None:
        self._show_docs("overview")

    # ------------------------------------------------------------------
    # Visibility Management (zero orphan labels via QFormLayout.setRowVisible)
    # ------------------------------------------------------------------

    def _current_approx(self) -> Approximation:
        return Approximation(self.cb_approx.currentData())

    def _current_ftype(self) -> FilterType:
        return FilterType(self.cb_type.currentData())

    def _refresh_topology_options(self, *, preferred_mode: str | None = None) -> None:
        """Dynamically populate ``cb_analog_mode`` with valid topologies for the current spec."""
        approx = self._current_approx()
        ftype = self._current_ftype()
        asym = (ftype is FilterType.BANDPASS) and self.ck_asym.isChecked()
        raw_options = available_analog_topologies(approx, ftype, asymmetric=asym)
        options = [(tr(lbl, self._language), key) for lbl, key in raw_options]

        cur_mode = preferred_mode if preferred_mode is not None else self.cb_analog_mode.currentData()
        existing = [
            (self.cb_analog_mode.itemText(i), self.cb_analog_mode.itemData(i))
            for i in range(self.cb_analog_mode.count())
        ]
        if existing != options:
            self.cb_analog_mode.blockSignals(True)
            try:
                self.cb_analog_mode.clear()
                for lbl, key in options:
                    self.cb_analog_mode.addItem(lbl, key)
                idx = self.cb_analog_mode.findData(cur_mode)
                self.cb_analog_mode.setCurrentIndex(idx if idx >= 0 else 0)
            finally:
                self.cb_analog_mode.blockSignals(False)

    def _on_order_snapped(self, requested: int, snapped: int) -> None:
        if self._loading_state or not self.isVisible():
            return
        lang = self._language
        hint = self.sp_order.constraint().hint(lang)
        if hint:
            msg = tr_fmt(
                "Order adjusted {old} → {new} · {hint}",
                lang,
                old=requested,
                new=snapped,
                hint=hint,
            )
        else:
            msg = tr_fmt("Order adjusted {old} → {new}", lang, old=requested, new=snapped)
        self.show_toast(msg, kind="info", duration_ms=3600)

    def _on_taps_snapped(self, requested: int, snapped: int) -> None:
        if self._loading_state or not self.isVisible():
            return
        lang = self._language
        hint = self.sp_taps.constraint().hint(lang)
        if hint:
            msg = tr_fmt(
                "FIR taps adjusted {old} → {new} · {hint}",
                lang,
                old=requested,
                new=snapped,
                hint=hint,
            )
        else:
            msg = tr_fmt("FIR taps adjusted {old} → {new}", lang, old=requested, new=snapped)
        self.show_toast(msg, kind="info", duration_ms=3400)

    def _sync_order_constraints(
        self,
        *,
        notify: bool = False,
        snap_current: bool = True,
    ) -> None:
        """Apply realizable range & parity filters to ``sp_order`` and ``sp_taps``."""
        domain = str(self.cb_domain.currentData() or "analog")
        approx = self._current_approx()
        ftype = self._current_ftype()
        asym = (ftype is FilterType.BANDPASS) and self.ck_asym.isChecked()
        auto = (not asym) and self.ck_auto_order.isChecked()
        mode = self.cb_analog_mode.currentData() if domain == "analog" else None
        lang = self._language
        help_map = HELP_RU if lang == "ru" else HELP

        title_map = HELP_TITLES_RU if lang == "ru" else HELP_TITLES
        ord_c = allowed_order_constraint(domain, approx, ftype, mode, asymmetric=asym)
        snapped_ord = self.sp_order.set_constraint(
            ord_c,
            snap_current=snap_current and (domain != "fir"),
        )
        base_ord_tip = title_map.get("order", HELP_TITLES.get("order", "Filter Order (N)"))
        ord_hint = ord_c.hint(lang)
        if ord_hint:
            self.sp_order.setToolTip(f"{base_ord_tip} · {ord_hint}")
        else:
            self.sp_order.setToolTip(base_ord_tip)
        if (
            notify
            and snapped_ord is not None
            and domain != "fir"
            and not auto
            and not self._loading_state
            and self.isVisible()
        ):
            self._on_order_snapped(snapped_ord[0], snapped_ord[1])

        tap_c = allowed_fir_taps_constraint(ftype)
        snapped_taps = self.sp_taps.set_constraint(
            tap_c,
            snap_current=snap_current and (domain == "fir"),
        )
        base_tap_tip = title_map.get("taps", HELP_TITLES.get("taps", "FIR Tap Count"))
        tap_hint = tap_c.hint(lang)
        if tap_hint:
            self.sp_taps.setToolTip(f"{base_tap_tip} · {tap_hint}")
        else:
            self.sp_taps.setToolTip(base_tap_tip)
        if (
            notify
            and snapped_taps is not None
            and domain == "fir"
            and not self._loading_state
            and self.isVisible()
        ):
            self._on_taps_snapped(snapped_taps[0], snapped_taps[1])

    def _sync_visibility(self) -> None:
        domain = self.cb_domain.currentData()
        approx = self._current_approx()
        ftype = self._current_ftype()
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
        is_bp = ftype == FilterType.BANDPASS
        is_fir = domain == "fir"
        is_iir = domain == "iir"
        is_analog = domain == "analog"

        self._set_row_visible("approx", not is_fir)
        self._set_row_visible("order", not is_fir)
        show_asym = (not is_fir) and is_bp
        self._set_row_visible("asym", show_asym)
        asym_active = show_asym and self.ck_asym.isChecked()
        self._set_row_visible("order_hi", asym_active)

        if asym_active:
            if self.ck_auto_order.isChecked():
                self.ck_auto_order.setChecked(False)
            self.ck_auto_order.setEnabled(False)
        else:
            self.ck_auto_order.setEnabled(not is_fir)
        self.sp_order.setEnabled((not is_fir) and (not self.ck_auto_order.isChecked()))

        self._set_row_visible("cutoff2", is_band)
        need_rp = (not is_fir) and approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC)
        need_rs = (not is_fir) and (
            approx in (Approximation.CHEBYSHEV2, Approximation.ELLIPTIC)
            or self.ck_auto_order.isChecked()
        )
        self._set_row_visible("rp", need_rp)
        self._set_row_visible("rs", need_rs)
        self._set_row_visible("fstop", (not is_fir) and self.ck_auto_order.isChecked())

        self.gb_digital.setVisible(not is_analog)
        self._set_row_visible("fs", not is_analog)
        self._set_row_visible("method", is_iir)
        self._set_row_visible("taps", is_fir)
        self._set_row_visible("window", is_fir)
        self._set_row_visible("beta", is_fir and self.cb_window.currentData() == "kaiser")

        self.gb_analog.setVisible(is_analog)
        if is_analog:
            self._refresh_topology_options()
        self._sync_order_constraints(notify=not self._loading_state, snap_current=not self._loading_state)
        if is_analog:
            mode = self.cb_analog_mode.currentData()
            is_active = mode == "active"
            is_st = isinstance(mode, str) and mode.startswith("st_")
            is_coupled = mode in ("lc_coupled_shunt_c", "lc_coupled_series_c")
            is_dt_lc = (not is_active) and (not is_st)
            self.gb_real_parts.setVisible(is_dt_lc or is_active)
            # Card 2: Analog Circuit topology & port impedances
            self._form_an.setRowVisible(self._r0_row, not is_active)
            self._form_an.setRowVisible(self._rl_row, is_dt_lc)
            self._form_an.setRowVisible(self.ck_balanced, is_dt_lc)
            self._form_an.setRowVisible(self.ck_end_coupled, is_coupled)
            self._form_an.setRowVisible(self._coupled_l_row, is_coupled)
            self._form_an.setRowVisible(self.ck_swap_end_lc, is_coupled)
            self._form_an.setRowVisible(self._circuit_tools_row, is_dt_lc)
            self._form_an.setRowVisible(self.cb_active_stage_topo, is_active)
            self._form_an.setRowVisible(self.sp_cap_nf, is_active)
            self._form_an.setRowVisible(self.ed_notches, is_active)
            self._form_an.setRowVisible(self.sp_notch_q, is_active)
            # Card 2b: Real-World Parts (Q, E-series, parasitics, Discrete Fit)
            self._form_real.setRowVisible(self._ql_row, is_dt_lc)
            self._form_real.setRowVisible(self._qc_row, is_dt_lc)
            self._form_real.setRowVisible(self.ck_q_const, is_dt_lc)
            self._form_real.setRowVisible(self.cb_eseries_l, is_dt_lc)
            self._form_real.setRowVisible(self.cb_eseries_c, is_dt_lc)
            self._form_real.setRowVisible(self.cb_active_eseries_r, is_active)
            self._form_real.setRowVisible(self.cb_active_eseries_c, is_active)
            self._form_real.setRowVisible(self.ck_parasitics, is_dt_lc)
            show_par = is_dt_lc and self.ck_parasitics.isChecked()
            self._form_real.setRowVisible(self.sp_dcr, show_par)
            self._form_real.setRowVisible(self._srf_row, show_par)
            self._form_real.setRowVisible(self._esl_row, show_par)
            self._form_real.setRowVisible(self._tune_row, is_dt_lc)
            can_seq = (
                is_dt_lc
                and approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2)
                and (not self.ck_auto_order.isChecked())
                and self.sp_order.value() >= 5
                and (self.sp_order.value() % 2 == 1)
            )
            self.btn_seq_zeros.setEnabled(can_seq)
            if is_coupled:
                end_on = self.ck_end_coupled.isChecked()
                self.ck_coupled_auto_l.setEnabled(end_on)
                if not end_on and not self.ck_coupled_auto_l.isChecked():
                    self.ck_coupled_auto_l.blockSignals(True)
                    self.ck_coupled_auto_l.setChecked(True)
                    self.ck_coupled_auto_l.blockSignals(False)
                self.sp_coupled_l.setEnabled(end_on and (not self.ck_coupled_auto_l.isChecked()))
            self.btn_mc.setEnabled(not is_st)
        else:
            self.gb_real_parts.setVisible(False)
            self.btn_mc.setEnabled(False)

    # ------------------------------------------------------------------
    # Spec Construction & Synthesis
    # ------------------------------------------------------------------

    def _build_spec(self) -> FilterSpec:
        ftype = self._current_ftype()
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
        asym = (ftype == FilterType.BANDPASS) and self.ck_asym.isChecked()
        auto = (not asym) and self.ck_auto_order.isChecked()
        return FilterSpec(
            approx=self._current_approx(),
            ftype=ftype,
            order=None if auto else self.sp_order.value(),
            cutoff_hz=self.sp_cutoff.value(),
            cutoff2_hz=self.sp_cutoff2.value() if is_band else None,
            rp_db=self.sp_rp.value(),
            rs_db=self.sp_rs.value(),
            fstop_hz=self.sp_fstop.value() if auto else None,
            asymmetric=asym,
            order_hi=self.sp_order_hi.value() if asym else None,
        )

    def _set_summary_html(self, primary_html: str, meta_parts: list[str] | None = None) -> None:
        """Render clean two-line summary content inside ``self.info_zone``."""
        self._last_error_info = None
        if self.info_zone.property("state") != "normal":
            self.info_zone.setProperty("state", "normal")
            self._repolish_widget(self.info_zone)
        muted = self._pal["muted"]
        body = f"<div style='line-height:138%;'><b style='font-size:12px;'>{primary_html}</b>"
        if meta_parts:
            meta = " &nbsp;·&nbsp; ".join(meta_parts)
            body += f"<br><span style='color:{muted}; font-size:11px;'>{meta}</span>"
        body += "</div>"
        self.lbl_info.setText(body)

    def _set_error(self, msg: str, issue: _ParamIssue | None = None) -> None:
        self._last_error_info = (str(msg), issue)
        self.info_zone.setProperty("state", "error")
        self._repolish_widget(self.info_zone)
        lang = self._language
        safe = html.escape(str(msg))
        err_head = "Ошибка:" if lang == "ru" else "Error:"
        text = f"<div style='line-height:138%;'><span style='color:red'><b>{err_head}</b> {safe}</span>"
        if issue is not None:
            chk_lbl = "Проверьте" if lang == "ru" else "Check"
            rec_lbl = "Рекомендация:" if lang == "ru" else "Recommended:"
            text += (
                f"<br><span style='color:{html.escape(self._pal['accent'])}'>"
                f"<b>{chk_lbl} {html.escape(tr(issue.field_label, lang))}:</b> "
                f"{html.escape(issue.message)} · "
                f"<b>{rec_lbl} {html.escape(issue.recommendation)}</b></span>"
            )
        text += "</div>"
        self.lbl_info.setText(text)
        self.lbl_verify.setText("✗ Ошибка" if lang == "ru" else "✗ Error")

    def _populate_bom(self, doc: SchematicDocument | None) -> None:
        self.bom_table.setRowCount(0)
        if doc is None:
            return
        lang = self._language
        self.bom_table.setRowCount(len(doc.bom))
        for r, row in enumerate(doc.bom):
            val_txt = localize_bom_field(row.value, lang) if row.value == "Unity" else row.value
            cols = (
                row.refdes,
                localize_bom_field(row.kind, lang),
                val_txt,
                localize_bom_field(row.loss_q, lang),
                row.resonance,
                str(row.qty),
                row.ideal_value,
                localize_bom_field(row.delta_status, lang),
            )
            for c, val in enumerate(cols):
                item = QTableWidgetItem(val)
                item.setTextAlignment(
                    Qt.AlignCenter if c in (0, 3, 4, 5, 7) else Qt.AlignLeft | Qt.AlignVCenter
                )
                if row.editable:
                    item.setToolTip(tr_fmt("Double-click to edit {refdes}", lang, refdes=row.refdes))
                self.bom_table.setItem(r, c, item)
        autofit_table_columns(
            self.bom_table,
            min_col_w=46,
            cell_pad=18,
            header_pad=22,
            stretch_last=True,
        )

    def _update_info_label_analog(self) -> None:
        spec = self._last_spec
        proto = self._last_proto
        if spec is None or proto is None:
            return
        lang = self._language
        is_ru = lang == "ru"
        primary = html.escape(_format_spec_summary_ru(spec) if is_ru else spec.describe())
        meta_parts = [
            f"{'Реализ. порядок' if is_ru else 'realized order'}: {len(proto.poles)}",
            f"{'Ку' if is_ru else 'gain'}: {proto.gain:.4g}",
        ]
        if self._last_lc_real is not None:
            q_tags = []
            has_ind = any(el.kind.startswith("L") for el in self._last_lc_real.elements)
            has_cap = any(
                el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
                for el in self._last_lc_real.elements
            )
            if abs(self._last_lc_real.r_source - self._last_lc_real.r_load) > 1e-6 * max(
                self._last_lc_real.r_source, self._last_lc_real.r_load
            ):
                q_tags.append(
                    f"R_S={format_si(self._last_lc_real.r_source, 'Ω', 3)} → "
                    f"R_L={format_si(self._last_lc_real.r_load, 'Ω', 3)}"
                )
            if getattr(self._last_lc_real, "balanced", False):
                q_tags.append("Балансная" if is_ru else "Balanced")
            if self.ck_ql.isChecked() and has_ind:
                q_tags.append(f"Q_L={self.sp_ql.value():g}")
            if self.ck_qc.isChecked() and has_cap:
                q_tags.append(f"Q_C={self.sp_qc.value():g}")
            if self.ck_parasitics.isChecked():
                if has_ind and self.sp_dcr.value() > 0.0:
                    q_tags.append(f"DCR={format_si(self.sp_dcr.value(), 'Ω', 3)}")
                if has_ind and self.ck_srf.isChecked():
                    q_tags.append(f"SRF={format_si(self.sp_srf.value(), 'Hz', 3)}")
                if has_cap and self.ck_esl.isChecked() and self.sp_esl.value() > 0.0:
                    q_tags.append(f"ESL={format_si(self.sp_esl.value(), 'H', 3)}")
            if has_ind and self.cb_eseries_l.currentData():
                q_tags.append(f"L:{self.cb_eseries_l.currentData()}")
            if has_cap and self.cb_eseries_c.currentData():
                q_tags.append(f"C:{self.cb_eseries_c.currentData()}")
            if q_tags:
                pfx = "Реальные детали: " if is_ru else "Real-world: "
                meta_parts.append(pfx + ", ".join(q_tags))
        elif self._last_cascade is not None:
            topo_en = ACTIVE_TOPOLOGY_LABELS.get(self._last_cascade.stage_topology, "Active")
            act_tags = [tr(topo_en, lang)]
            if self.cb_active_eseries_r.currentData():
                act_tags.append(f"R:{self.cb_active_eseries_r.currentData()}")
            if self.cb_active_eseries_c.currentData():
                act_tags.append(f"C:{self.cb_active_eseries_c.currentData()}")
            pfx = "Активный: " if is_ru else "Active: "
            meta_parts.append(pfx + ", ".join(act_tags))
        self._set_summary_html(primary, meta_parts)

    def _update_info_label_digital(self, dig) -> None:
        lang = self._language
        is_ru = lang == "ru"
        m = dig.metrics()
        primary = html.escape(_format_digital_summary_ru(dig) if is_ru else dig.describe())
        if dig.kind == "fir":
            meta = [
                f"задержка: {m['group_delay_samples']:g} отсч. (лин. фаза)"
                if is_ru
                else f"delay: {m['group_delay_samples']:g} samples (linear phase)"
            ]
        else:
            st_val = ("Да" if m["poles_inside_unit_circle"] else "Нет") if is_ru else str(m["poles_inside_unit_circle"])
            meta = [
                f"{'секций' if is_ru else 'sections'}: {m['sections']}",
                f"{'устойчив' if is_ru else 'stable'}: {st_val}",
            ]
            if dig.info.get("gain_anchor_hz") is not None:
                anc = f"{dig.info['gain_anchor_hz']:.4g} Hz"
                meta.append(f"{'опора Ку' if is_ru else 'gain anchor'}: {anc}")
        self._set_summary_html(primary, meta)

    def _refresh_info_label(self) -> None:
        """Re-render ``self.info_zone`` / ``self.lbl_info`` for the current language and theme."""
        if self._last_error_info is not None:
            msg, issue = self._last_error_info
            self._set_error(msg, issue=issue)
            return
        st = self._last_state
        if st is None:
            self._set_summary_html(html.escape(tr("Ready.", self._language)))
            return
        if st.get("domain") == "analog":
            self._update_info_label_analog()
        elif st.get("dig") is not None:
            self._update_info_label_digital(st["dig"])

    def _synthesize_analog_network(self, spec: FilterSpec, proto) -> str:
        from ..active_cascade import ActiveSynthesisError, active_cascade
        from ..eseries import round_ladder
        from ..lc import lc_highpass, lc_lowpass, verify_butterworth, with_component_q, with_parasitics
        from ..lc_band import (
            band_transform,
            butterworth_bandpass,
            butterworth_bandstop,
            chebyshev_bandpass,
            chebyshev_bandstop,
            stopband_band_ladder,
            verify_band,
            verify_stopband_band,
        )
        from ..lc_chebyshev import chebyshev_highpass, chebyshev_lowpass, verify_chebyshev
        from ..lc_coupled import (
            ALLPOLE_APPROXIMATIONS,
            allpole_lc_ladder,
            coupled_series_c_bandpass,
            coupled_shunt_c_bandpass,
            equal_inductors_bandpass,
            to_balanced_ladder,
        )
        from ..lc_elliptic import StopbandLCError, stopband_lc_ladder
        from ..singly_terminated import (
            STSynthesisError,
            st_bandpass,
            st_bandstop,
            st_highpass,
            st_lowpass,
        )

        self._last_lc_ideal = None
        self._last_lc_real = None
        self._last_st = None
        self._last_cascade = None
        self._last_cascade_ideal = None
        self._last_doc = None

        mode = self.cb_analog_mode.currentData()
        r0 = self.sp_r0.value()
        r_load_req = self._effective_r_load()
        unequal_req = (
            r_load_req is not None
            and abs(r_load_req - r0) > 1e-12 * max(r0, r_load_req)
        )
        sig = self._settings.display_digits

        if mode == "active":
            self._clear_lc_variants()
            from ..eseries import round_active_cascade
            try:
                cap = self.sp_cap_nf.value() * 1e-9
                stage_topo = str(self.cb_active_stage_topo.currentData() or "auto")
                casc_ideal = active_cascade(
                    proto.poles, proto.zeros, proto.gain,
                    cap=cap, stage_topology=stage_topo,
                )
                m = casc_ideal.verify()
                self._last_cascade_ideal = casc_ideal
                ser_r = self.cb_active_eseries_r.currentData()
                ser_c = self.cb_active_eseries_c.currentData()
                extra_rep = ""
                if ser_r is not None or ser_c is not None:
                    casc, r_rep = round_active_cascade(
                        casc_ideal, series_r=ser_r, series_c=ser_c
                    )
                    badge = f"✓ {ser_r or 'Exact'}/{ser_c or 'Exact'} (Δ={r_rep.max_mag_delta_db:.2f} dB)"
                    extra_rep = "\n" + r_rep.describe()
                else:
                    casc = casc_ideal
                    badge = f"✓ Cascade Verified (identity: {m['identity']:.1e})"
                self._last_cascade = casc
                topo_lbl = ACTIVE_TOPOLOGY_LABELS.get(stage_topo, stage_topo)
                doc = schematic_from_active_cascade(
                    casc,
                    title=f"Active {topo_lbl} — {spec.describe()}",
                    badge=badge,
                    sig=sig,
                    series_r=ser_r,
                    series_c=ser_c,
                )
                self._last_doc = doc
                self.schematic_view.set_document(doc)
                self._populate_bom(doc)
                self.lbl_verify.setText(badge)
                self.lbl_verify.setToolTip(badge)
                return f"Verification: {badge}{extra_rep}\n{casc.describe()}"
            except (ActiveSynthesisError, ValueError, NotImplementedError) as exc:
                self.schematic_view.set_document(None, empty_message=f"Active cascade unavailable: {exc}")
                self._populate_bom(None)
                self.lbl_verify.setText("Prototype Only")
                return f"Active cascade unavailable: {exc}"

        if isinstance(mode, str) and mode.startswith("st_"):
            self._clear_lc_variants()
            side = mode.split("_", 1)[1]
            if spec.asymmetric:
                self.schematic_view.set_document(
                    None, empty_message="Singly-terminated LC ladders apply to symmetric filters only."
                )
                self._populate_bom(None)
                self.lbl_verify.setText("Prototype Only")
                return "Singly-terminated LC skipped (asymmetrical bandpass)."
            try:
                approx = spec.approx.value
                rp = spec.rp_db if approx == "chebyshev1" else None
                if spec.ftype is FilterType.LOWPASS:
                    st = st_lowpass(spec.order, r0, spec.cutoff_hz, side, approx=approx, rp_db=rp)
                elif spec.ftype is FilterType.HIGHPASS:
                    st = st_highpass(spec.order, r0, spec.cutoff_hz, side, approx=approx, rp_db=rp)
                elif spec.ftype is FilterType.BANDPASS:
                    st = st_bandpass(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, side, approx=approx, rp_db=rp)
                else:
                    st = st_bandstop(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, side, approx=approx, rp_db=rp)
                self._last_st = st
                st_err = st.verify()
                if side == "current":
                    badge = f"✓ ST-Current Verified (|Z_t|, {st_err:.1e} dB·Ω)"
                else:
                    badge = f"✓ ST-{side.title()} Verified (|H|, {st_err:.1e} dB)"
                doc = schematic_from_st_ladder(st, badge=badge, sig=sig)
                self._last_doc = doc
                self.schematic_view.set_document(doc)
                self._populate_bom(doc)
                self.lbl_verify.setText(badge)
                self.lbl_verify.setToolTip(badge)
                return f"Verification: {badge}\n{st.describe()}"
            except (STSynthesisError, ValueError, NotImplementedError) as exc:
                self.schematic_view.set_document(None, empty_message=f"Singly-terminated LC unavailable: {exc}")
                self._populate_bom(None)
                self.lbl_verify.setText("Prototype Only")
                return f"Singly-terminated LC unavailable: {exc}"

        if spec.asymmetric:
            self.schematic_view.set_document(
                None,
                empty_message=(
                    "Asymmetrical LP·HP bandpass is an active/digital construction. "
                    "Switch Topology to 'Active Op-Amp Cascade' to view its schematic."
                ),
            )
            self._populate_bom(None)
            self.lbl_verify.setText("Prototype Only (Asym BP)")
            return "Prototype only (asymmetrical bandpass requires Active Op-Amp topology)."

        topo = "t" if mode == "lc_t" else "pi"
        _approx_display = {
            Approximation.BUTTERWORTH: "Butterworth",
            Approximation.CHEBYSHEV1: "Chebyshev I",
            Approximation.CHEBYSHEV2: "Chebyshev II",
            Approximation.ELLIPTIC: "Elliptic",
            Approximation.BESSEL: "Bessel",
            Approximation.GAUSSIAN: "Gaussian",
            Approximation.LEGENDRE: "Legendre",
        }
        approx_label = _approx_display.get(spec.approx, spec.approx.value.title())
        self._last_approx_label = approx_label
        is_balanced = bool(self.ck_balanced.isChecked())
        def _lc_proto_err_db(ladder_obj) -> float:
            """Max |ΔG_T| (dB) between lossless LC ladder and exact analog prototype."""
            from ..lc import ladder_gt_db

            if spec.is_band and spec.cutoff2_hz:
                f_v = np.geomspace(spec.cutoff_hz / 6.0, spec.cutoff2_hz * 6.0, 260)
            else:
                f_v = np.geomspace(spec.cutoff_hz / 10.0, spec.cutoff_hz * 10.0, 260)
            ref_db = analyze(proto, w=2.0 * math.pi * f_v).mag_db
            got_db = ladder_gt_db(ladder_obj, f_v)
            g0 = (
                4.0 * ladder_obj.r_source * ladder_obj.r_load
                / ((ladder_obj.r_source + ladder_obj.r_load) ** 2)
            )
            t_dc = 1.0
            if spec.approx is Approximation.CHEBYSHEV1 and (spec.order or 0) % 2 == 0:
                t_dc = 10.0 ** (-spec.rp_db / 10.0)
            shift_db = 10.0 * math.log10(max(g0 / t_dc, 1e-30))
            mask = np.isfinite(ref_db) & np.isfinite(got_db) & (ref_db > -100.0)
            for el in ladder_obj.elements:
                fz_e = getattr(el, "resonates_at_hz", None)
                if fz_e and math.isfinite(fz_e) and fz_e > 0:
                    mask &= np.abs(f_v - fz_e) > 3e-3 * fz_e
            if spec.ftype is FilterType.BANDSTOP and spec.cutoff2_hz:
                f0_bs = math.sqrt(spec.cutoff_hz * spec.cutoff2_hz)
                mask &= np.abs(f_v - f0_bs) > 3e-3 * f0_bs
            if not np.any(mask):
                return 0.0
            return float(np.max(np.abs(got_db[mask] - (ref_db[mask] + shift_db))))

        def _with_post_mods_suffix(label: str, mods: list[str]) -> str:
            """Annotate verification badge when finite Q, E-series, or parasitics follow ideal check."""
            if not mods:
                return label
            if len(mods) == 1:
                mod_str = mods[0]
            elif len(mods) == 2:
                mod_str = f"{mods[0]} & {mods[1]}"
            else:
                mod_str = f"{', '.join(mods[:-1])} & {mods[-1]}"
            if "(" in label and ")" in label:
                head, rest = label.split("(", 1)
                inner, tail = rest.split(")", 1)
                return f"{head}(ideal: {inner}, then {mod_str} applied){tail}"
            return f"{label} (ideal, then {mod_str} applied)"

        try:
            lad = None
            ver_str = ""
            extra_notes: list[str] = []
            if mode in ("lc_coupled_shunt_c", "lc_coupled_series_c", "lc_equal_l"):
                if spec.ftype is not FilterType.BANDPASS or spec.cutoff2_hz is None:
                    raise ValueError("Coupled-resonator and Equal-Inductor topologies apply to Bandpass filters only.")
                if spec.approx not in ALLPOLE_APPROXIMATIONS:
                    raise ValueError(f"{approx_label} does not support coupled-resonator / equal-inductor BP.")
                if mode == "lc_equal_l":
                    res = equal_inductors_bandpass(
                        spec.approx, spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz,
                        r_load=r_load_req, rp_db=spec.rp_db, balanced=is_balanced,
                    )
                    lad = res.ladder
                    ver_str = f"✓ Norton Verified ({res.max_error_db:.1e} dB)"
                    if is_balanced:
                        l_full = format_si(res.resonator_l_h, "H", 3)
                        l_half = format_si(0.5 * res.resonator_l_h, "H", 3)
                        extra_notes.append(
                            f"Equal-Inductor Norton BP: {l_full} shunt coils; "
                            f"{l_half} per rail in series arm ({l_full} total)"
                        )
                    else:
                        extra_notes.append(
                            f"Equal-Inductor Norton BP: all {spec.order} coils = {format_si(res.resonator_l_h, 'H', 4)}"
                        )
                    approx_label = f"{approx_label} Equal-L"
                else:
                    end_c = bool(self.ck_end_coupled.isChecked())
                    swap_lc = bool(self.ck_swap_end_lc.isChecked())
                    use_auto_l = (not end_c) or self.ck_coupled_auto_l.isChecked()
                    target_l = None if use_auto_l else float(self.sp_coupled_l.value())
                    ctor = coupled_shunt_c_bandpass if mode == "lc_coupled_shunt_c" else coupled_series_c_bandpass
                    res = ctor(
                        spec.approx, spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz,
                        r_load=r_load_req, rp_db=spec.rp_db, target_l_h=target_l,
                        end_coupled=end_c, swap_end_lc=swap_lc, balanced=is_balanced,
                    )
                    lad = res.ladder
                    # Keep spinbox synced with synthesized common inductance when Auto is on
                    if use_auto_l:
                        self.sp_coupled_l.blockSignals(True)
                        try:
                            self.sp_coupled_l.setValue(res.resonator_l_h)
                        finally:
                            self.sp_coupled_l.blockSignals(False)
                    tag = "Coupled Shunt-C" if mode == "lc_coupled_shunt_c" else "Coupled Series-C"
                    err_c = res.max_error_db if res.max_error_db is not None else _lc_proto_err_db(lad)
                    ver_str = f"✓ {tag} Verified ({err_c:.1e} dB)"
                    extra_notes.append(
                        f"{tag}: {spec.order} identical coils L = {format_si(res.resonator_l_h, 'H', 4)} "
                        f"(natural L = {format_si(res.natural_l_h, 'H', 4)}"
                        + (f", realizable [{format_si(res.l_bounds_h[0], 'H', 3)} .. {format_si(res.l_bounds_h[1], 'H', 3)}]" if end_c else "")
                        + ")"
                    )
                    approx_label = f"{approx_label} {tag}"
                self._last_approx_label = approx_label
            elif spec.approx is Approximation.BUTTERWORTH:
                if unequal_req:
                    lad = allpole_lc_ladder(
                        spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                        r_load=r_load_req, cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
                        topology=topo, balanced=is_balanced,
                    )
                    err_d = _lc_proto_err_db(lad)
                    ver_str = f"✓ Darlington Verified ({err_d:.1e} dB)"
                elif spec.ftype is FilterType.LOWPASS:
                    lad = lc_lowpass(spec.order, r0, spec.cutoff_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 20, spec.cutoff_hz * 20, 400)
                    ver_str = f"✓ ABCD Verified ({verify_butterworth(lad, f_v):.1e} dB)"
                elif spec.ftype is FilterType.HIGHPASS:
                    lad = lc_highpass(spec.order, r0, spec.cutoff_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 20, spec.cutoff_hz * 20, 400)
                    ver_str = f"✓ ABCD Verified ({verify_butterworth(lad, f_v):.1e} dB)"
                elif spec.ftype is FilterType.BANDPASS:
                    lad = butterworth_bandpass(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 10, spec.cutoff2_hz * 10, 400)
                    ver_str = f"✓ ABCD Verified ({verify_band(lad, f_v, 'butterworth'):.1e} dB)"
                else:
                    lad = butterworth_bandstop(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 10, spec.cutoff2_hz * 10, 400)
                    ver_str = f"✓ ABCD Verified ({verify_band(lad, f_v, 'butterworth'):.1e} dB)"
            elif spec.approx is Approximation.CHEBYSHEV1:
                if r_load_req is not None:
                    lad = allpole_lc_ladder(
                        spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                        r_load=r_load_req, cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
                        rp_db=spec.rp_db, topology=topo, balanced=is_balanced,
                    )
                    err_d = _lc_proto_err_db(lad)
                    ver_str = f"✓ Darlington Verified ({err_d:.1e} dB)"
                elif spec.ftype is FilterType.LOWPASS:
                    lad = chebyshev_lowpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 20, spec.cutoff_hz * 20, 400)
                    ver_str = f"✓ ABCD Verified ({verify_chebyshev(lad, f_v, spec.rp_db):.1e} dB)"
                elif spec.ftype is FilterType.HIGHPASS:
                    lad = chebyshev_highpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 20, spec.cutoff_hz * 20, 400)
                    ver_str = f"✓ ABCD Verified ({verify_chebyshev(lad, f_v, spec.rp_db):.1e} dB)"
                elif spec.ftype is FilterType.BANDPASS:
                    lad = chebyshev_bandpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 10, spec.cutoff2_hz * 10, 400)
                    ver_str = f"✓ ABCD Verified ({verify_band(lad, f_v, 'chebyshev1', spec.rp_db):.1e} dB)"
                else:
                    lad = chebyshev_bandstop(spec.order, r0, spec.rp_db, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
                    f_v = np.geomspace(spec.cutoff_hz / 10, spec.cutoff2_hz * 10, 400)
                    ver_str = f"✓ ABCD Verified ({verify_band(lad, f_v, 'chebyshev1', spec.rp_db):.1e} dB)"
            elif spec.approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2):
                lib = "elliptic" if spec.approx is Approximation.ELLIPTIC else "chebyshev2"
                k_tanks = (spec.order - 1) // 2
                z_ord = (
                    self._zero_order
                    if (
                        self._zero_order is not None
                        and spec.order % 2 == 1
                        and len(self._zero_order) == k_tanks
                        and set(self._zero_order) == set(range(k_tanks))
                    )
                    else None
                )
                if spec.is_band:
                    if z_ord is not None:
                        p_lad = stopband_lc_ladder(
                            spec.order, approx_label, "lowpass", r0, 1.0 / (2.0 * math.pi),
                            spec.rp_db, spec.rs_db, topology=topo, zero_order=z_ord,
                            r_load=r_load_req,
                        )
                        lad = band_transform(p_lad, spec.cutoff_hz, spec.cutoff2_hz, spec.ftype.value)
                    else:
                        lad = stopband_band_ladder(
                            spec.order, lib, r0, spec.cutoff_hz, spec.cutoff2_hz,
                            spec.ftype.value, spec.rp_db, spec.rs_db, topology=topo,
                            r_load=r_load_req,
                        )
                    f_v = np.geomspace(spec.cutoff_hz / 10, spec.cutoff2_hz * 10, 500)
                    ver_str = f"✓ ABCD Verified ({verify_stopband_band(lad, f_v, lib, spec.rp_db, spec.rs_db):.1e} dB)"
                else:
                    lad = stopband_lc_ladder(
                        spec.order, approx_label, spec.ftype.value, r0,
                        spec.cutoff_hz, spec.rp_db, spec.rs_db, topology=topo,
                        zero_order=z_ord, r_load=r_load_req,
                    )
                    err_sb = _lc_proto_err_db(lad)
                    ver_str = (
                        f"✓ ABCD Verified ({err_sb:.1e} dB) · seq{z_ord}"
                        if z_ord is not None
                        else f"✓ ABCD Verified ({err_sb:.1e} dB)"
                    )
            elif spec.approx in (Approximation.BESSEL, Approximation.GAUSSIAN, Approximation.LEGENDRE):
                lad = allpole_lc_ladder(
                    spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                    r_load=r_load_req, cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
                    topology=topo, balanced=is_balanced,
                )
                err_d = _lc_proto_err_db(lad)
                ver_str = f"✓ Darlington Verified ({approx_label}, {err_d:.1e} dB)"
            else:
                self.schematic_view.set_document(
                    None,
                    empty_message=(
                        f"{approx_label} doubly-terminated LC ladders are not implemented. "
                        "Select 'Singly-Term LC' or 'Active Op-Amp Cascade' to synthesize & view its schematic."
                    ),
                )
                self._populate_bom(None)
                self.lbl_verify.setText("Prototype Only")
                return f"Doubly-terminated LC not implemented for {approx_label}; prototype analyzed."

            # Explain forced port orientation for even-order ladders with unequal terminations
            if (
                unequal_req
                and mode in ("lc_pi", "lc_t")
                and (spec.order or 0) % 2 == 0
                and lad is not None
                and lad.elements
            ):
                first_is_shunt = "shunt" in lad.elements[0].kind
                if r_load_req > r0 and not first_is_shunt and topo == "pi":
                    extra_notes.append(
                        f"Orientation note: even N={spec.order} with R_S < R_L "
                        f"({format_si(r0, 'Ω', 3)} < {format_si(r_load_req, 'Ω', 3)}) "
                        "forces series-first (T / L-section) for passive realizability"
                    )
                elif r_load_req < r0 and first_is_shunt and topo == "t":
                    extra_notes.append(
                        f"Orientation note: even N={spec.order} with R_S > R_L "
                        f"({format_si(r0, 'Ω', 3)} > {format_si(r_load_req, 'Ω', 3)}) "
                        "forces shunt-first (π / L-section) for passive realizability"
                    )

            if is_balanced and not lad.balanced:
                lad = to_balanced_ladder(lad, True)
            if is_balanced:
                extra_notes.append("Balanced Differential mode: series arms split Z/2 across + and − rails")

            self._last_lc_ideal = lad
            real_lad = lad

            has_ind = any(el.kind.startswith("L") for el in real_lad.elements)
            has_cap = any(
                el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
                for el in real_lad.elements
            )
            post_mods: list[str] = []

            ser_l = self.cb_eseries_l.currentData()
            ser_c = self.cb_eseries_c.currentData()
            eff_ser_l = ser_l if has_ind else None
            eff_ser_c = ser_c if has_cap else None
            if eff_ser_l is not None or eff_ser_c is not None:
                real_lad, rep = round_ladder(
                    real_lad,
                    series_l=eff_ser_l or "exact",
                    series_c=eff_ser_c or "exact",
                )
                es_note_parts: list[str] = []
                if has_ind:
                    es_note_parts.append(f"L={eff_ser_l or 'Exact'}")
                if has_cap:
                    es_note_parts.append(f"C={eff_ser_c or 'Exact'}")
                extra_notes.append(
                    f"E-series snapping ({', '.join(es_note_parts)}): "
                    f"max Δ = {rep.max_abs_deviation_pct:.2f}%, "
                    f"passband Δ = {rep.passband_max_delta_db:.3f} dB"
                )
                if eff_ser_l is not None and eff_ser_c is not None and eff_ser_l == eff_ser_c:
                    es_mod_lbl = f"E-series {eff_ser_l}"
                else:
                    mod_parts: list[str] = []
                    if eff_ser_l is not None:
                        mod_parts.append(f"L={eff_ser_l}")
                    if eff_ser_c is not None:
                        mod_parts.append(f"C={eff_ser_c}")
                    es_mod_lbl = f"E-series {', '.join(mod_parts)}"
            else:
                es_mod_lbl = ""

            lossless_base = real_lad
            loss_cfg = self._current_parasitic_kwargs()
            q_l = loss_cfg["q_coil"] if has_ind else None
            q_c = loss_cfg["q_cap"] if has_cap else None
            if q_l is not None or q_c is not None:
                model_lbl = "Constant-Q RF" if loss_cfg["q_const"] else "Fixed-f0 ESR"
                real_lad = with_component_q(
                    real_lad, q_coil=q_l, q_cap=q_c,
                    freq_dependent=loss_cfg["q_const"],
                )
                q_parts: list[str] = []
                if has_ind:
                    q_parts.append(f"Q_L={q_l:g}" if q_l is not None else "Q_L=inf")
                if has_cap:
                    q_parts.append(f"Q_C={q_c:g}" if q_c is not None else "Q_C=inf")
                extra_notes.append(f"Loss model: {model_lbl} ({', '.join(q_parts)})")
                post_mods.append("Q")

            if es_mod_lbl:
                post_mods.append(es_mod_lbl)

            if self.ck_parasitics.isChecked():
                dcr_v = float(loss_cfg["dcr_ohm"]) if has_ind else 0.0
                srf_v = loss_cfg["srf_hz"] if has_ind else None
                esl_v = float(loss_cfg["esl_h"]) if has_cap else 0.0
                if dcr_v > 0.0 or srf_v is not None or esl_v > 0.0:
                    real_lad = with_parasitics(real_lad, dcr_ohm=dcr_v, srf_hz=srf_v, esl_h=esl_v)
                    par_parts: list[str] = []
                    if has_ind:
                        par_parts.append(f"DCR={format_si(dcr_v, 'Ω', 3)}")
                        par_parts.append(f"SRF={format_si(srf_v, 'Hz', 3) if srf_v else '∞'}")
                    if has_cap:
                        par_parts.append(f"ESL={format_si(esl_v, 'H', 3)}")
                    extra_notes.append("Parasitics: " + ", ".join(par_parts))
                    if has_ind and srf_v is not None:
                        f_op_hi = (
                            float(spec.cutoff2_hz)
                            if (spec.is_band and spec.cutoff2_hz)
                            else float(spec.cutoff_hz)
                        )
                        if srf_v <= f_op_hi:
                            extra_notes.append(
                                f"Warning: inductor SRF ({format_si(srf_v, 'Hz', 3)}) is below operating "
                                f"edge ({format_si(f_op_hi, 'Hz', 3)}) — inductors behave capacitively above SRF"
                            )
                        elif srf_v <= 1.5 * f_op_hi:
                            extra_notes.append(
                                f"Warning: inductor SRF ({format_si(srf_v, 'Hz', 3)}) is close to operating "
                                f"edge ({format_si(f_op_hi, 'Hz', 3)}) — self-resonance will significantly shift response"
                            )
                    has_tank = any(
                        el.kind in ("LpCp_series", "LsCs_shunt")
                        for el in real_lad.elements
                    )
                    if has_tank and (esl_v > 0.0 or srf_v is not None):
                        par_tag = (
                            "ESL/SRF"
                            if (esl_v > 0.0 and srf_v is not None)
                            else ("ESL" if esl_v > 0.0 else "SRF")
                        )
                        extra_notes.append(
                            f"Note: printed tank f0 values are bare 1/(2π√LC); "
                            f"plotted fz notches include {par_tag} parasitics"
                        )
                    post_mods.append("parasitics")

            if post_mods:
                ver_str = _with_post_mods_suffix(ver_str, post_mods)

            src_mode = "snap" if (ser_l is not None or ser_c is not None) else ""
            base_meta = {
                "source_mode": src_mode,
                "series_l": ser_l,
                "series_c": ser_c,
                "badge": ver_str,
            }
            spec_key = self._current_lc_spec_key(spec, mode, r0, is_balanced)
            same_structural_spec = (
                self._lc_variants_spec_key is not None
                and self._lc_variants_spec_key == spec_key
            )
            self._lc_variants_spec_key = spec_key

            base_entry = {
                "ladder": real_lad,
                "lossless_ladder": lossless_base,
                "loss_cfg": dict(loss_cfg),
                "meta": dict(base_meta),
                "verify_label": ver_str,
                "tooltip": ver_str,
            }
            self._lc_variants["base"] = base_entry
            self._lc_base_clean = dict(base_entry)

            # Refresh loss/parasitics on stored custom variants ONLY if loss settings changed
            for vkey in ("fit", "transform"):
                if vkey in self._lc_variants:
                    ventry = self._lc_variants[vkey]
                    if ventry.get("loss_cfg") != loss_cfg:
                        ventry["ladder"] = self._apply_lc_loss_cfg(ventry["lossless_ladder"], loss_cfg)
                        ventry["loss_cfg"] = dict(loss_cfg)

            # Preserve active Discrete Fit / LC Transformed BOM across Synthesize & Analyze!
            keep_custom = (
                same_structural_spec
                and self._active_lc_variant in ("fit", "transform")
                and self._active_lc_variant in self._lc_variants
            )
            if keep_custom:
                active_entry = self._lc_variants[self._active_lc_variant]
                active_lad = active_entry["ladder"]
                active_meta = dict(active_entry["meta"])
                active_vlabel = str(active_entry["verify_label"])
                active_tip = str(active_entry["tooltip"])
                v_disp = "Discrete Fit" if self._active_lc_variant == "fit" else "LC Transformed"
                base_en = self._base_variant_label("en")
                extra_notes.append(
                    f"Preserved stored {v_disp} BOM (use BOM panel to switch to {base_en} or Reset BOM)"
                )
            else:
                if (
                    (not same_structural_spec)
                    and ("fit" in self._lc_variants or "transform" in self._lc_variants)
                ):
                    base_en = self._base_variant_label("en")
                    extra_notes.append(
                        f"Synthesized new {base_en} baseline (previous Discrete Fit / LC Transformed BOMs remain stored until Reset BOM)"
                    )
                self._active_lc_variant = "base"
                active_lad = real_lad
                active_meta = dict(base_meta)
                active_vlabel = ver_str
                active_tip = ver_str

            self._last_lc_real = active_lad
            self._lc_bom_meta = active_meta
            doc = schematic_from_lc_ladder(
                active_lad, approx_label=approx_label,
                rp_db=spec.rp_db, rs_db=spec.rs_db, badge=str(active_meta.get("badge") or ver_str),
                sig=sig,
                ideal_ladder=lad,
                source_mode=str(active_meta.get("source_mode") or ""),
                series_l=active_meta.get("series_l"),
                series_c=active_meta.get("series_c"),
            )
            self._last_doc = doc
            self.schematic_view.set_document(doc)
            self._populate_bom(doc)
            self.lbl_verify.setText(active_vlabel)
            self.lbl_verify.setToolTip(active_tip)
            self._sync_bom_variant_ui()
            report = [f"Verification: {active_tip}"] + extra_notes + [active_lad.describe(approx=approx_label)]
            return "\n".join(report)
        except (StopbandLCError, ValueError, RuntimeError, NotImplementedError) as exc:
            if (
                mode in ("lc_coupled_shunt_c", "lc_coupled_series_c")
                and self.ck_end_coupled.isChecked()
                and (not self.ck_coupled_auto_l.isChecked())
                and ("realizable" in str(exc).lower() or "target_l" in str(exc).lower())
            ):
                self._last_net_issue = _ParamIssue(
                    field_key="coupled_l",
                    field_label="Coil L",
                    message=str(exc),
                    recommendation="Auto L (within realizable bounds)",
                    fix_label="Use Auto L",
                    apply_fix=lambda: self.ck_coupled_auto_l.setChecked(True),
                )
            self.schematic_view.set_document(None, empty_message=f"LC synthesis unavailable: {exc}")
            self._populate_bom(None)
            self.lbl_verify.setText("Prototype Only")
            return f"LC synthesis unavailable: {exc}"

    def on_design(self) -> None:
        """Synthesize the current specification and refresh schematic, logs & plots."""
        # Commit/snap any in-progress typed text in filtered spinboxes (e.g. Ctrl+Return while focused)
        self.sp_order.commit_pending_edit()
        self.sp_taps.commit_pending_edit()
        domain = self.cb_domain.currentData()
        cli_cmd = self.build_cli_command()
        self.cli_cmd_edit.setText(cli_cmd)
        self.cli_cmd_edit.setCursorPosition(0)
        self._last_net_issue = None
        self._set_pending_synthesis(False)
        try:
            if domain == "analog":
                spec = self._build_spec()
                auto_bump_note = ""
                if spec.order is None:
                    raw_n = auto_order(spec)
                    ord_c = allowed_order_constraint(
                        "analog",
                        spec.approx,
                        spec.ftype,
                        self.cb_analog_mode.currentData(),
                        asymmetric=spec.asymmetric,
                    )
                    if not ord_c.allows(raw_n):
                        bumped = ord_c.ceil_valid(raw_n)
                        if bumped is not None:
                            auto_bump_note = (
                                f"Auto-order N={raw_n} → N={bumped} "
                                f"({ord_c.hint('en')})\n"
                            )
                            raw_n = bumped
                    spec.order = raw_n
                proto = design_prototype(spec)
                if self.cb_analog_mode.currentData() == "active":
                    notch_list = _parse_notch_freqs(self.ed_notches.text())
                    if notch_list:
                        from ..active_cascade import user_notch_pz
                        poles = np.asarray(proto.poles, dtype=complex)
                        zeros = np.asarray(proto.zeros, dtype=complex)
                        nq = float(self.sp_notch_q.value())
                        for f_n in notch_list:
                            pz, zz = user_notch_pz(2.0 * math.pi * f_n, nq)
                            poles = np.concatenate([poles, pz])
                            zeros = np.concatenate([zeros, zz])
                        proto = _dc_replace(proto, poles=poles, zeros=zeros)
                f_grid_init = _build_analog_freq_grid(proto, spec)
                resp = analyze(proto, w=2.0 * np.pi * f_grid_init)
                self._last_spec = spec
                self._last_proto = proto
                self._last_resp = resp
                self._last_dig = None
                net_report = self._synthesize_analog_network(spec, proto)
                self._update_info_label_analog()
                self._update_tf_view("analog", proto=proto)
                self._last_state = {"domain": "analog", "spec": spec, "proto": proto, "resp": resp}
                self._append_log(
                    "SYNTH",
                    f"{spec.describe()} (realized order {len(proto.poles)})",
                    details=f"$ {cli_cmd}\n{auto_bump_note}{net_report}",
                )

            elif domain == "iir":
                spec = self._build_spec()
                dig = design_iir(spec, self.sp_fs.value(), method=self.cb_method.currentData())
                resp = dig.response()
                self._last_spec = spec
                self._last_proto = None
                self._last_dig = dig
                self._last_resp = resp
                self._last_lc_ideal = self._last_lc_real = self._last_st = self._last_cascade = None
                self._clear_lc_variants()
                self._last_doc = None
                self.schematic_view.set_document(
                    None,
                    empty_message=(
                        f"{dig.describe()}\n"
                        "Digital IIR filter — inspect z-plane poles/zeros in Charts and CLI output in App Logs."
                    ),
                )
                self._populate_bom(None)
                m = dig.metrics()
                self.lbl_verify.setText("✓ Stable IIR" if m["poles_inside_unit_circle"] else "⚠ Check Poles")
                self._update_info_label_digital(dig)
                self._update_tf_view("iir", dig=dig)
                self._last_state = {"domain": "iir", "dig": dig, "resp": resp}
                self._append_log(
                    "IIR",
                    f"{dig.describe()} · sections={m['sections']} · stable={m['poles_inside_unit_circle']}",
                    details=f"$ {cli_cmd}",
                )

            else:  # FIR
                ftype = self._current_ftype()
                is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
                win_name = self.cb_window.currentData()
                dig = design_fir(
                    numtaps=self.sp_taps.value(),
                    cutoff_hz=self.sp_cutoff.value(),
                    fs=self.sp_fs.value(),
                    window=win_name,
                    beta=self.sp_beta.value() if win_name == "kaiser" else None,
                    ftype=ftype,
                    cutoff2_hz=self.sp_cutoff2.value() if is_band else None,
                )
                resp = dig.response()
                self._last_spec = None
                self._last_proto = None
                self._last_dig = dig
                self._last_resp = resp
                self._last_lc_ideal = self._last_lc_real = self._last_st = self._last_cascade = None
                self._clear_lc_variants()
                self._last_doc = None
                self.schematic_view.set_document(
                    None,
                    empty_message=(
                        f"{dig.describe()}\n"
                        "Digital FIR filter — inspect impulse taps in Charts and CLI output in App Logs."
                    ),
                )
                self._populate_bom(None)
                m = dig.metrics()
                self.lbl_verify.setText(f"✓ Linear Phase ({m['group_delay_samples']:g} smp)")
                self._update_info_label_digital(dig)
                self._update_tf_view("fir", dig=dig)
                self._last_state = {"domain": "fir", "dig": dig, "resp": resp}
                self._append_log(
                    "FIR",
                    f"{dig.describe()} · delay={m['group_delay_samples']:g} samples",
                    details=f"$ {cli_cmd}",
                )

            self._raw_verify_badge = self.lbl_verify.text()
            if self._language == "ru":
                loc_badge = localize_engineering_phrase(self._raw_verify_badge, "ru")
                self.lbl_verify.setText(loc_badge)
                self.lbl_verify.setToolTip(loc_badge)
            self._redraw_plots()
            if self._last_ringing is not None:
                self._append_log("RINGING", self._last_ringing.short_summary(), details=self._last_ringing.describe())
            if self._last_net_issue is not None:
                self._apply_param_issue(self._last_net_issue, from_design_error=False)
            self._update_activity_pill()
            self._update_copilot_context()

        except (ValueError, NotImplementedError, MaxOrderError, OverflowError, RuntimeError) as exc:
            issue = self._validate_current_params() or self._diagnose_exception(exc)
            self._set_error(str(exc), issue=issue)
            self._apply_param_issue(issue, from_design_error=True)
            self._update_activity_pill()
            rec_log = (
                f" | Check {issue.field_label} -> recommended: {issue.recommendation}"
                if issue is not None
                else ""
            )
            self._append_log("ERROR", f"Synthesis failed: {exc}{rec_log}", details=f"$ {cli_cmd}")

    def _on_span_changed(self) -> None:
        if self._loading_state:
            return
        auto = self.ck_auto_span.isChecked()
        self.sp_fmin.setEnabled(not auto)
        self.sp_fmax.setEnabled(not auto)
        if self._last_state is not None:
            self._redraw_plots()

    def _sync_span_spinboxes(self, f_lo: float, f_hi: float) -> None:
        if not self.ck_auto_span.isChecked():
            return
        if not (math.isfinite(f_lo) and math.isfinite(f_hi) and f_hi > f_lo > 0.0):
            return
        self.sp_fmin.blockSignals(True)
        self.sp_fmax.blockSignals(True)
        try:
            self.sp_fmin.setValue(f_lo)
            self.sp_fmax.setValue(f_hi)
        finally:
            self.sp_fmin.blockSignals(False)
            self.sp_fmax.blockSignals(False)

    def _refresh_tf_view(self) -> None:
        """Re-render the Transfer Function tab in ``self._language``."""
        if self._last_tf_args is not None:
            domain, proto, dig = self._last_tf_args
            self._update_tf_view(domain, proto=proto, dig=dig)

    def _update_tf_view(self, domain: str, *, proto=None, dig=None) -> None:
        """Render exact H(s) / H(z) polynomials, SOS sections, and pole/zero listings."""
        self._last_tf_args = (domain, proto, dig)
        is_ru = self._language == "ru"
        lines: list[str] = []
        if domain == "analog" and proto is not None:
            if is_ru:
                lines.append(f"Непрерывная аналоговая передаточная функция H(s) — Порядок {len(proto.poles)}")
                lines.append(f"Коэффициент усиления k = {proto.gain:.8g}")
            else:
                lines.append(f"Continuous-Time Analog Transfer Function H(s) — Order {len(proto.poles)}")
                lines.append(f"Gain k = {proto.gain:.8g}")
            lines.append("")
            try:
                b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
                lines.append("Числитель b(s):" if is_ru else "Numerator b(s):")
                lines.append(f"  {format_poly(b, var='s')}")
                lines.append("")
                lines.append("Знаменатель a(s):" if is_ru else "Denominator a(s):")
                lines.append(f"  {format_poly(a, var='s')}")
            except (PolynomialOverflowError, ValueError) as exc:
                lines.append(
                    f"Полиномы b(s)/a(s) недоступны: {exc}" if is_ru else f"Polynomial b(s)/a(s) unavailable: {exc}"
                )
            lines.append("")
            lines.append(f"Полюсы ({len(proto.poles)}):" if is_ru else f"Poles ({len(proto.poles)}):")
            for idx, p in enumerate(proto.poles, start=1):
                w0 = abs(p)
                f0 = w0 / (2.0 * math.pi)
                q_txt = f"  Q = {w0 / (-2.0 * p.real):.4g}" if p.real < -1e-12 else ""
                lines.append(
                    f"  p{idx}: {p.real:+.6g} {p.imag:+.6g}j rad/s   (f0 = {format_si(f0, 'Hz', 4)}{q_txt})"
                )
            lines.append("")
            lines.append(f"Нули ({len(proto.zeros)}):" if is_ru else f"Zeros ({len(proto.zeros)}):")
            if len(proto.zeros):
                for idx, z in enumerate(proto.zeros, start=1):
                    f0 = abs(z) / (2.0 * math.pi)
                    lines.append(f"  z{idx}: {z.real:+.6g} {z.imag:+.6g}j rad/s   (f = {format_si(f0, 'Hz', 4)})")
            else:
                lines.append("  (нет — всеполюсный прототип)" if is_ru else "  (none — all-pole prototype)")
        elif domain == "iir" and dig is not None:
            desc = localize_network_report(dig.describe(), self._language)
            if is_ru:
                lines.append(f"Дискретная IIR передаточная функция H(z) — {desc}")
            else:
                lines.append(f"Discrete-Time IIR Transfer Function H(z) — {desc}")
            lines.append("")
            try:
                b, a = tf_from_sos(dig.sos)
                lines.append("Числитель B(z⁻¹):" if is_ru else "Numerator B(z⁻¹):")
                lines.append(f"  {format_poly_zinv(b)}")
                lines.append("")
                lines.append("Знаменатель A(z⁻¹):" if is_ru else "Denominator A(z⁻¹):")
                lines.append(f"  {format_poly_zinv(a)}")
            except (PolynomialOverflowError, ValueError) as exc:
                lines.append(
                    f"Развёрнутые B(z)/A(z) недоступны: {exc}" if is_ru else f"Expanded B(z)/A(z) unavailable: {exc}"
                )
            lines.append("")
            if is_ru:
                lines.append(f"Звенья 2-го порядка (SOS, {len(dig.sos)} каск. — [b0, b1, b2, a0, a1, a2]):")
            else:
                lines.append(f"Second-Order Sections (SOS, {len(dig.sos)} sections — [b0, b1, b2, a0, a1, a2]):")
            for idx, row in enumerate(dig.sos, start=1):
                vals = ", ".join(f"{float(v):+.8g}" for v in row)
                lines.append(f"  SOS{idx}: [{vals}]")
        elif domain == "fir" and dig is not None:
            taps = np.asarray(dig.taps, dtype=float)
            desc = localize_network_report(dig.describe(), self._language)
            if is_ru:
                lines.append(f"Дискретная FIR передаточная функция H(z) — {desc}")
                lines.append(f"Отводы: {len(taps)} · Сумма(h) = {float(np.sum(taps)):.8g} · Энергия = {float(np.sum(taps**2)):.8g}")
            else:
                lines.append(f"Discrete-Time FIR Transfer Function H(z) — {desc}")
                lines.append(f"Taps: {len(taps)} · Sum(h) = {float(np.sum(taps)):.8g} · Energy = {float(np.sum(taps**2)):.8g}")
            lines.append("")
            if len(taps) <= 33:
                lines.append("H(z⁻¹) =")
                lines.append(f"  {format_poly_zinv(taps)}")
            else:
                lines.append("Первые 32 отвода h[0..31]:" if is_ru else "First 32 taps h[0..31]:")
                for i in range(0, 32, 4):
                    chunk = "  ".join(f"h[{k:2d}]={taps[k]:+.6e}" for k in range(i, min(32, i + 4)))
                    lines.append(f"  {chunk}")
                if is_ru:
                    lines.append(f"  … (ещё {len(taps) - 32} симметричных отводов)")
                else:
                    lines.append(f"  … ({len(taps) - 32} additional symmetric taps)")
        self.tf_view.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------
    # Plot Rendering (Base vs Real-World Overlays + Full-Pane Bode View)
    # ------------------------------------------------------------------

    def _redraw_plots(self) -> None:
        st = self._last_state
        if st is None:
            return
        domain = st["domain"]
        show_base = self.ck_base.isChecked()
        show_s21 = self.ck_s21.isChecked()
        show_s11 = self.ck_s11.isChecked()
        log_freq = not self.ck_lin_freq.isChecked()
        show_gd = self.ck_gd.isChecked()
        show_markers = self.ck_markers.isChecked()

        lang = self._language
        is_ru = lang == "ru"
        for c in self.canvases.values():
            c.set_language(lang)

        ov = self._touchstone_overlay
        ov_f = ov["f_hz"] if ov is not None else None
        ov_s21 = ov["s21_db"] if ov is not None else None
        ov_s11 = ov["s11_db"] if ov is not None else None
        ov_s11_c = ov["s11_complex"] if ov is not None else None
        ov_lbl = ov["name"] if ov is not None else ("Измерено .s2p" if is_ru else "Measured .s2p")

        custom_span: tuple[float, float] | None = None
        if not self.ck_auto_span.isChecked():
            f_lo_u = float(self.sp_fmin.value())
            f_hi_u = float(self.sp_fmax.value())
            if f_hi_u > f_lo_u > 0.0:
                custom_span = (f_lo_u, f_hi_u)

        if domain == "analog":
            spec: FilterSpec = st["spec"]
            proto = st["proto"]
            resp = st["resp"]
            if custom_span is not None or not log_freq:
                f_grid = _build_analog_freq_grid(
                    proto,
                    spec,
                    custom_span=custom_span,
                    log_freq=log_freq,
                    is_lc_s_params=False,
                    n_base=1400,
                )
                resp = analyze(proto, w=2.0 * np.pi * f_grid)
            f_hz = resp.f_hz

            s21_db = resp.mag_db
            phase_deg = resp.phase_deg
            gd_s = resp.group_delay
            s11_db = None
            base_s21_db = None
            base_s11_db = None
            base_phase_deg = None
            base_gd_s = None
            s11_c = None
            base_s11_c = None
            short_desc = _format_short_chart_desc(spec, lang)
            plot_title = f"{'Аналог.' if is_ru else 'Analog'} · {short_desc}"

            if self._last_lc_real is not None and self._last_lc_ideal is not None:
                from ..lc import ladder_s_params
                lc_notches: list[float] = []
                for el in self._last_lc_real.elements:
                    f0_el = getattr(el, "resonates_at_hz", None)
                    if f0_el and math.isfinite(f0_el) and f0_el > 0:
                        lc_notches.append(float(f0_el))
                f_hz = _build_analog_freq_grid(
                    proto,
                    spec,
                    custom_span=custom_span,
                    log_freq=log_freq,
                    is_lc_s_params=True,
                    n_base=1400,
                    extra_notches=lc_notches,
                )
                s11_id, s21_id = ladder_s_params(self._last_lc_ideal, f_hz)
                s11_rl, s21_rl = ladder_s_params(self._last_lc_real, f_hz)
                with np.errstate(divide="ignore", invalid="ignore"):
                    base_s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_id), 1e-12))
                    base_s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_id), 1e-12))
                    s21_db = 20.0 * np.log10(np.maximum(np.abs(s21_rl), 1e-12))
                    s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_rl), 1e-12))
                w = 2.0 * np.pi * f_hz
                phase_rad = np.unwrap(np.angle(s21_rl))
                phase_deg = np.degrees(phase_rad)
                base_phase_rad = np.unwrap(np.angle(s21_id))
                base_phase_deg = np.degrees(base_phase_rad)
                with np.errstate(divide="ignore", invalid="ignore"):
                    gd_s = -np.gradient(phase_rad, w)
                    base_gd_s = -np.gradient(base_phase_rad, w)
                gd_s = np.where(np.isfinite(gd_s), gd_s, 0.0)
                base_gd_s = np.where(np.isfinite(base_gd_s), base_gd_s, 0.0)
                s11_c = s11_rl
                base_s11_c = s11_id
                plot_title = f"{'LC S-парам.' if is_ru else 'LC S-Params'} · {short_desc}"
            elif (
                self._last_cascade is not None
                and self._last_cascade_ideal is not None
                and self._last_cascade is not self._last_cascade_ideal
            ):
                base_s21_db = resp.mag_db
                base_phase_deg = resp.phase_deg
                base_gd_s = resp.group_delay
                w = 2.0 * np.pi * f_hz
                h_real = self._last_cascade.transfer(1j * w)
                with np.errstate(divide="ignore", invalid="ignore"):
                    s21_db = 20.0 * np.log10(np.maximum(np.abs(h_real), 1e-12))
                phase_rad = np.unwrap(np.angle(h_real))
                phase_deg = np.degrees(phase_rad)
                with np.errstate(divide="ignore", invalid="ignore"):
                    gd_s = -np.gradient(phase_rad, w)
                gd_s = np.where(np.isfinite(gd_s), gd_s, 0.0)
                plot_title = f"{'Активный (ряд E)' if is_ru else 'Active (E-Series)'} · {short_desc}"

            if len(f_hz) >= 2:
                self._sync_span_spinboxes(float(f_hz[0]), float(f_hz[-1]))

            # Collect derived transmission-zero / tank notch frequencies
            notch_freqs: list[float] = []
            if self._last_lc_real is not None:
                for el in self._last_lc_real.elements:
                    f0_el = getattr(el, "resonates_at_hz", None)
                    if f0_el and math.isfinite(f0_el) and f0_el > 0:
                        notch_freqs.append(float(f0_el))
            if not notch_freqs and len(proto.zeros):
                for z in proto.zeros:
                    if abs(z.real) < 1e-4 * max(1.0, abs(z.imag)) and z.imag > 0:
                        notch_freqs.append(float(z.imag / (2.0 * math.pi)))

            active_key = self._active_chart_key()

            def _dispatch_plot(key: str, fn) -> None:
                if key == active_key:
                    fn()
                else:
                    self.canvases[key].schedule_deferred_render(fn)

            _dispatch_plot("bode", lambda: self.canvases["bode"].plot_response(
                f_hz, s21_db, phase_deg, gd_s,
                title=plot_title,
                cutoff_hz=spec.cutoff_hz,
                cutoff2_hz=spec.cutoff2_hz,
                log_freq=log_freq,
                base_f_hz=f_hz,
                base_s21_db=base_s21_db,
                base_s11_db=base_s11_db,
                base_phase_deg=base_phase_deg,
                base_gd_s=base_gd_s,
                s11_db=s11_db,
                show_base=show_base,
                show_s21=show_s21,
                show_s11=show_s11,
                show_gd=show_gd,
                show_markers=show_markers,
                notch_freqs_hz=notch_freqs,
                view_mode=self._bode_view,
                overlay_f_hz=ov_f,
                overlay_s21_db=ov_s21,
                overlay_s11_db=ov_s11,
                overlay_label=ov_lbl,
                compare_overlay=self._compare_overlay,
                ftype=spec.ftype.value,
                clip_negative_notch=self.ck_clip_gd.isChecked(),
            ))
            smith_r0 = self._last_lc_real.r_source if self._last_lc_real is not None else self.sp_r0.value()
            smith_pfx = "Диаграмма Смита" if is_ru else "Smith Chart"
            if (
                self._last_lc_real is not None
                and abs(self._last_lc_real.r_source - self._last_lc_real.r_load)
                > 1e-6 * max(self._last_lc_real.r_source, self._last_lc_real.r_load)
            ):
                smith_title = (
                    f"{smith_pfx} (R_S = {format_si(self._last_lc_real.r_source, 'Ω', 3)}, "
                    f"R_L = {format_si(self._last_lc_real.r_load, 'Ω', 3)})"
                )
            else:
                smith_title = f"{smith_pfx} (R0 = {format_si(smith_r0, 'Ω', 3)})"
            _dispatch_plot("smith", lambda: self.canvases["smith"].plot_smith(
                s11_c, base_s11=base_s11_c, f_hz=f_hz,
                cutoff_hz=spec.cutoff_hz, r0=smith_r0,
                show_base=show_base, show_markers=show_markers,
                title=smith_title,
                overlay_s11=ov_s11_c,
                overlay_label=ov_lbl,
                compare_overlay=self._compare_overlay,
            ))
            _dispatch_plot("polar", lambda: self.canvases["polar"].plot_polar(
                f_hz, s21_db, phase_deg,
                cutoff_hz=spec.cutoff_hz, show_markers=show_markers,
                title=f"{'Полярная' if is_ru else 'Polar'} · {short_desc}",
                compare_overlay=self._compare_overlay,
            ))
            _dispatch_plot("pz", lambda: self.canvases["pz"].plot_pz(
                proto.poles, proto.zeros, domain="s",
                cutoff_hz=spec.cutoff_hz, show_markers=show_markers,
                title=f"{'Полюсы/нули s-плоскости' if is_ru else 's-Plane Pole-Zero'} (N = {len(proto.poles)})",
            ))
            step_t = step_y = imp_t = imp_y = None
            self._last_ringing = None
            settle_band = self._settings.ringing_settle_band
            try:
                tr_s = step_response(proto, points=1200)
                tr_i = impulse_response(proto, points=1200)
                step_t, step_y, imp_t, imp_y = tr_s.t, tr_s.y, tr_i.t, tr_i.y
                try:
                    if len(tr_i.t) >= 2 and np.all(np.isfinite(tr_i.t)) and np.all(np.isfinite(tr_i.y)):
                        self._last_ringing = analyze_ringing(tr_i, settle_band=settle_band)
                except ValueError:
                    self._last_ringing = None
                self.canvases["time"]._last_ringing = self._last_ringing
                _dispatch_plot("time", lambda: self.canvases["time"].plot_time(
                    tr_s.t, tr_s.y, tr_i.t, tr_i.y,
                    show_markers=show_markers,
                    ringing_settle_band=settle_band,
                    title=f"{'Время и звон' if is_ru else 'Time & Filter Ringing'} · {short_desc}",
                    compare_overlay=self._compare_overlay,
                    view_mode=self._time_view,
                ))
            except Exception:
                self.canvases["time"]._last_ringing = None
                _dispatch_plot("time", lambda: self.canvases["time"].plot_time(
                    np.array([0.0, 1.0]), np.array([0.0, 0.0]),
                    show_markers=False,
                    title="Временная характеристика недоступна" if is_ru else "Time-Domain Response unavailable",
                    view_mode="step",
                ))

            self._last_plot_data = {
                "title": short_desc,
                "f_hz": f_hz,
                "s21_db": s21_db,
                "phase_deg": phase_deg,
                "group_delay_s": gd_s,
                "s11_db": s11_db,
                "base_s21_db": base_s21_db,
                "base_s11_db": base_s11_db,
                "base_phase_deg": base_phase_deg,
                "base_gd_s": base_gd_s,
                "s11_complex": s11_c,
                "base_s11_complex": base_s11_c,
                "cutoff_hz": spec.cutoff_hz,
                "cutoff2_hz": spec.cutoff2_hz,
                "log_freq": log_freq,
                "poles": proto.poles,
                "zeros": proto.zeros,
                "pz_domain": "s",
                "fir_taps": None,
                "fir_window": "",
                "step_t": step_t,
                "step_y": step_y,
                "imp_t": imp_t,
                "imp_y": imp_y,
                "notch_freqs_hz": notch_freqs,
            }

        else:  # Digital IIR or FIR
            dig = st["dig"]
            resp = st["resp"]
            f_dig = resp.f_hz
            mag_dig = resp.mag_db
            ph_dig = resp.phase_deg
            gd_dig = resp.group_delay
            if custom_span is not None:
                f_lo_d = max(0.0, custom_span[0])
                f_hi_d = min(float(dig.fs) * 0.5, custom_span[1])
                if f_hi_d > f_lo_d:
                    mask = (f_dig >= f_lo_d) & (f_dig <= f_hi_d)
                    if np.count_nonzero(mask) >= 4:
                        f_dig = f_dig[mask]
                        mag_dig = mag_dig[mask]
                        ph_dig = ph_dig[mask]
                        gd_dig = gd_dig[mask]
            elif len(f_dig) >= 2:
                self._sync_span_spinboxes(max(1e-3, float(f_dig[0])), float(f_dig[-1]))

            dig_notches: list[float] = []
            if dig.kind == "iir" and len(dig.zeros):
                fs = float(dig.fs)
                for z in dig.zeros:
                    if abs(abs(z) - 1.0) < 1e-3 and z.imag > 1e-5:
                        dig_notches.append(float(abs(np.angle(z)) * fs / (2.0 * math.pi)))
            dig_title = _format_digital_short_ru(dig) if is_ru else dig.describe()
            active_key = self._active_chart_key()

            def _dispatch_dig(key: str, fn) -> None:
                if key == active_key:
                    fn()
                else:
                    self.canvases[key].schedule_deferred_render(fn)

            _dispatch_dig("bode", lambda: self.canvases["bode"].plot_response(
                f_dig, mag_dig, ph_dig, gd_dig,
                title=dig_title,
                cutoff_hz=dig.info.get("cutoff_hz"),
                cutoff2_hz=dig.info.get("cutoff2_hz"),
                log_freq=False,
                show_base=False,
                show_s21=show_s21,
                show_s11=False,
                show_gd=show_gd,
                show_markers=show_markers,
                notch_freqs_hz=dig_notches,
                view_mode=self._bode_view,
                overlay_f_hz=ov_f,
                overlay_s21_db=ov_s21,
                overlay_s11_db=ov_s11,
                overlay_label=ov_lbl,
                compare_overlay=self._compare_overlay,
                ftype=dig.ftype.value if dig.ftype else None,
                clip_negative_notch=self.ck_clip_gd.isChecked(),
            ))
            _dispatch_dig("smith", lambda: self.canvases["smith"].plot_smith(
                None,
                title="Диаграмма Смита (только пассивн. LC)" if is_ru else "Smith Chart (Passive LC Only)",
                overlay_s11=ov_s11_c, overlay_label=ov_lbl,
                compare_overlay=self._compare_overlay,
            ))
            _dispatch_dig("polar", lambda: self.canvases["polar"].plot_polar(
                resp.f_hz, resp.mag_db, resp.phase_deg,
                cutoff_hz=dig.info.get("cutoff_hz"),
                show_markers=show_markers,
                title=f"{'Полярная' if is_ru else 'Polar'} · {dig_title}",
                compare_overlay=self._compare_overlay,
            ))
            if dig.kind == "fir":
                _dispatch_dig("pz", lambda: self.canvases["pz"].plot_fir_taps(
                    dig.taps, dig.window, show_markers=show_markers,
                ))
            else:
                _dispatch_dig("pz", lambda: self.canvases["pz"].plot_pz(
                    dig.poles, dig.zeros, domain="z",
                    show_markers=show_markers,
                    title=f"{'Полюсы/нули z-плоскости' if is_ru else 'z-Plane Pole-Zero Map'} (N = {dig.order})",
                ))
            tr_s = dig.time_response("step", n=256)
            tr_i = dig.time_response("impulse", n=256)
            settle_band = self._settings.ringing_settle_band
            self._last_ringing = None
            try:
                if len(tr_i.t) >= 2 and np.all(np.isfinite(tr_i.t)) and np.all(np.isfinite(tr_i.y)):
                    self._last_ringing = analyze_ringing(tr_i, settle_band=settle_band)
            except ValueError:
                self._last_ringing = None
            self.canvases["time"]._last_ringing = self._last_ringing
            _dispatch_dig("time", lambda: self.canvases["time"].plot_time(
                tr_s.t, tr_s.y, tr_i.t, tr_i.y,
                show_markers=show_markers,
                ringing_settle_band=settle_band,
                title=f"{'Цифр. время и звон' if is_ru else 'Digital Time & Filter Ringing'} · {dig_title}",
                compare_overlay=self._compare_overlay,
                view_mode=self._time_view,
            ))
            self._last_plot_data = {
                "title": dig.describe(),
                "f_hz": resp.f_hz,
                "s21_db": resp.mag_db,
                "phase_deg": resp.phase_deg,
                "group_delay_s": resp.group_delay,
                "s11_db": None,
                "base_s21_db": None,
                "base_s11_db": None,
                "base_phase_deg": None,
                "base_gd_s": None,
                "s11_complex": None,
                "base_s11_complex": None,
                "cutoff_hz": dig.info.get("cutoff_hz"),
                "cutoff2_hz": dig.info.get("cutoff2_hz"),
                "log_freq": False,
                "poles": None if dig.kind == "fir" else dig.poles,
                "zeros": None if dig.kind == "fir" else dig.zeros,
                "pz_domain": "z",
                "fir_taps": dig.taps if dig.kind == "fir" else None,
                "fir_window": dig.window if dig.kind == "fir" else "",
                "step_t": tr_s.t,
                "step_y": tr_s.y,
                "imp_t": tr_i.t,
                "imp_y": tr_i.y,
                "notch_freqs_hz": dig_notches,
            }

        self._sync_chart_toolbar_state()

    def _active_chart_key(self) -> str:
        keys = ("bode", "smith", "polar", "pz", "time")
        idx = self.tabs.currentIndex() if hasattr(self, "tabs") else 0
        return keys[idx] if 0 <= idx < len(keys) else "bode"

    def _active_chart_canvas(self) -> PlotCanvas:
        return self.canvases[self._active_chart_key()]

    def _sync_chart_toolbar_state(self) -> None:
        """Keep chart Zoom/Fit/Clear Pins/Export/Detach controls in sync with active canvas & language."""
        if not hasattr(self, "btn_chart_clear_pins"):
            return
        lang = self._language
        canvas = self._active_chart_canvas()
        n_pins = canvas.pin_count()
        self.btn_chart_clear_pins.setEnabled(n_pins > 0)
        if n_pins > 0:
            self.btn_chart_clear_pins.setText(tr_fmt("Clear Pins ({n})", lang, n=n_pins))
        else:
            self.btn_chart_clear_pins.setText(tr("Clear Pins", lang))

        self.btn_export_chart.setText(tr("Export", lang))
        self.btn_detach_charts.blockSignals(True)
        self.btn_detach_charts.setChecked(self._chart_detached)
        self.btn_detach_charts.blockSignals(False)
        self.btn_detach_charts.setText(tr("Dock", lang) if self._chart_detached else tr("Detach", lang))
        self.btn_detach_charts.setToolTip(
            tr(
                "Dock Charts panel back into the main workbench window"
                if self._chart_detached
                else "Detach Charts panel into a separate window for multi-monitor workflows",
                lang,
            )
        )
        self._sync_chart_export_menu()
        if hasattr(self, "_chart_ctrl_widget"):
            self._chart_ctrl_widget.relayout(force=True)

    def _sync_chart_export_menu(self) -> None:
        """Rebuild the contextual Export ▾ dropdown for the currently active chart tab."""
        menu = getattr(self, "_chart_export_menu", None)
        if menu is None:
            return
        menu.clear()
        lang = self._language
        key = self._active_chart_key()
        canvas = self.canvases[key]
        pd = self._last_plot_data or {}

        act_png = QAction(tr("Save Chart Image (.png)…", lang), menu)
        act_png.triggered.connect(self._on_export_chart_png)
        menu.addAction(act_png)

        act_svg = QAction(tr("Save Chart Vector (.svg)…", lang), menu)
        act_svg.triggered.connect(self._on_export_chart_svg)
        menu.addAction(act_svg)

        act_copy = QAction(tr("Copy Chart Image", lang), menu)
        act_copy.triggered.connect(self._on_copy_chart_image)
        menu.addAction(act_copy)

        menu.addSeparator()

        if key in ("bode", "smith", "polar"):
            act_csv = QAction(tr("Export Frequency Response (.csv)…", lang), menu)
            act_csv.setEnabled(bool(self._last_resp is not None or pd.get("f_hz") is not None))
            act_csv.triggered.connect(self._on_export_csv)
            menu.addAction(act_csv)

            act_s2p = QAction(tr("Export Touchstone (.s2p)…", lang), menu)
            act_s2p.setEnabled(self._last_lc_real is not None)
            act_s2p.triggered.connect(self._on_export_s2p)
            menu.addAction(act_s2p)
        elif key == "pz":
            is_fir = pd.get("fir_taps") is not None
            lbl_pz = tr("Export FIR Taps (.csv)…", lang) if is_fir else tr("Export Poles & Zeros (.csv)…", lang)
            act_pz = QAction(lbl_pz, menu)
            act_pz.setEnabled(bool(is_fir or pd.get("poles") is not None or pd.get("zeros") is not None))
            act_pz.triggered.connect(self._on_export_pz_or_taps_csv)
            menu.addAction(act_pz)
        elif key == "time":
            act_tm = QAction(tr("Export Time Response (.csv)…", lang), menu)
            act_tm.setEnabled(pd.get("step_t") is not None)
            act_tm.triggered.connect(self._on_export_time_csv)
            menu.addAction(act_tm)

        act_pins = QAction(tr("Export Pinned Points (.csv)…", lang), menu)
        act_pins.setEnabled(canvas.pin_count() > 0)
        act_pins.triggered.connect(self._on_export_pins_csv)
        menu.addAction(act_pins)

    def export_active_chart_png(self, path: str | Path, *, dpi: int = 220) -> Path:
        """Save the active chart tab directly as a HiDPI PNG."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return self._active_chart_canvas().export_png(dest, dpi=dpi)

    def export_active_chart_svg(self, path: str | Path) -> Path:
        """Save the active chart tab directly as a vector SVG."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return self._active_chart_canvas().export_svg(dest)

    def export_active_pins_csv(self, path: str | Path) -> Path:
        """Save the active chart's pinned points as UTF-8 CSV."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        return self._active_chart_canvas().export_pins_csv(dest)

    def export_pz_or_taps_csv(self, path: str | Path) -> Path:
        """Save active poles & zeros (s/z-plane) or FIR impulse taps to CSV."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd = self._last_plot_data or {}
        taps = pd.get("fir_taps")
        with dest.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            if taps is not None:
                w.writerow(["tap_n", "h_n"])
                for idx_t, val in enumerate(np.asarray(taps, dtype=float)):
                    w.writerow([idx_t, f"{float(val):.12g}"])
            else:
                dom = str(pd.get("pz_domain", "s"))
                w.writerow(["kind", "domain", "real", "imag", "magnitude"])
                for kind_lbl, arr in (("pole", pd.get("poles")), ("zero", pd.get("zeros"))):
                    if arr is None:
                        continue
                    for c in np.asarray(arr, dtype=complex):
                        w.writerow([
                            kind_lbl,
                            dom,
                            f"{float(c.real):.12g}",
                            f"{float(c.imag):.12g}",
                            f"{abs(c):.12g}",
                        ])
        return dest

    def export_time_csv(self, path: str | Path) -> Path:
        """Save active step & impulse time-domain response curves to CSV."""
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pd = self._last_plot_data or {}
        st = np.asarray(pd.get("step_t", []), dtype=float)
        sy = np.asarray(pd.get("step_y", []), dtype=float)
        it = pd.get("imp_t")
        iy = pd.get("imp_y")
        has_imp = it is not None and iy is not None and len(it) == len(st)
        with dest.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            if has_imp:
                iy_arr = np.asarray(iy, dtype=float)
                w.writerow(["t_s", "step_response", "impulse_response"])
                for k in range(len(st)):
                    w.writerow([f"{st[k]:.12g}", f"{sy[k]:.12g}", f"{iy_arr[k]:.12g}"])
            else:
                w.writerow(["t_s", "step_response"])
                for k in range(len(st)):
                    w.writerow([f"{st[k]:.12g}", f"{sy[k]:.12g}"])
        return dest

    def _on_export_chart_png(self) -> None:
        key = self._active_chart_key()
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Save Chart PNG", self._language),
            self._default_export_path(".png", suffix=f"chart_{key}"),
            "PNG Images (*.png);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = self.export_active_chart_png(chosen)
            self._remember_export_dir(dest)
            self._append_log("EXPORT", f"Chart PNG ({key}) -> {dest}")
            self._notify_saved(tr_fmt("Chart PNG exported · {name}", self._language, name=dest.name))
        except Exception as exc:
            QMessageBox.critical(self, tr("Save Chart PNG", self._language), str(exc))

    def _on_export_chart_svg(self) -> None:
        key = self._active_chart_key()
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Save Chart SVG", self._language),
            self._default_export_path(".svg", suffix=f"chart_{key}"),
            "SVG Vector (*.svg);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = self.export_active_chart_svg(chosen)
            self._remember_export_dir(dest)
            self._append_log("EXPORT", f"Chart SVG ({key}) -> {dest}")
            self._notify_saved(tr_fmt("Chart SVG exported · {name}", self._language, name=dest.name))
        except Exception as exc:
            QMessageBox.critical(self, tr("Save Chart SVG", self._language), str(exc))

    def _on_copy_chart_image(self) -> None:
        if self._active_chart_canvas().copy_image_to_clipboard():
            self._notify_saved(tr("Copied chart image to clipboard", self._language), kind="info")

    def _on_export_pins_csv(self) -> None:
        key = self._active_chart_key()
        if self.canvases[key].pin_count() == 0:
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Export Pinned Points CSV", self._language),
            self._default_export_path(".csv", suffix=f"pins_{key}"),
            "CSV Files (*.csv);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = self.export_active_pins_csv(chosen)
            self._remember_export_dir(dest)
            self._append_log("EXPORT", f"Pinned points CSV ({key}) -> {dest}")
            self._notify_saved(tr_fmt("Pinned points exported · {name}", self._language, name=dest.name))
        except Exception as exc:
            QMessageBox.critical(self, tr("Export Pinned Points CSV", self._language), str(exc))

    def _on_export_pz_or_taps_csv(self) -> None:
        pd = self._last_plot_data or {}
        is_fir = pd.get("fir_taps") is not None
        title = tr("Export FIR Taps CSV" if is_fir else "Export Poles & Zeros CSV", self._language)
        suffix = "fir_taps" if is_fir else "poles_zeros"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            title,
            self._default_export_path(".csv", suffix=suffix),
            "CSV Files (*.csv);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = self.export_pz_or_taps_csv(chosen)
            self._remember_export_dir(dest)
            self._append_log("EXPORT", f"{suffix} CSV -> {dest}")
            msg_key = "FIR taps exported · {name}" if is_fir else "Poles & zeros exported · {name}"
            self._notify_saved(tr_fmt(msg_key, self._language, name=dest.name))
        except Exception as exc:
            QMessageBox.critical(self, title, str(exc))

    def _on_export_time_csv(self) -> None:
        pd = self._last_plot_data or {}
        if pd.get("step_t") is None:
            return
        title = tr("Export Time Response CSV", self._language)
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            title,
            self._default_export_path(".csv", suffix="time_response"),
            "CSV Files (*.csv);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = self.export_time_csv(chosen)
            self._remember_export_dir(dest)
            self._append_log("EXPORT", f"Time response CSV -> {dest}")
            self._notify_saved(tr_fmt("Time response exported · {name}", self._language, name=dest.name))
        except Exception as exc:
            QMessageBox.critical(self, title, str(exc))

    def _mount_chart_controls(self, key: str) -> None:
        """Mount the unified single-row chart control bar atop the active chart."""
        hosts = getattr(self, "_chart_ctrl_hosts", None)
        ctrl = getattr(self, "_chart_ctrl_widget", None)
        if not hosts or ctrl is None or key not in hosts:
            return
        if hasattr(self, "_bode_seg"):
            self._bode_seg.setVisible(key == "bode")
        if hasattr(self, "ck_clip_gd"):
            self.ck_clip_gd.setVisible(key == "bode")
        if hasattr(self, "_time_seg"):
            self._time_seg.setVisible(key == "time")
        target_lay = hosts[key]
        if target_lay.indexOf(ctrl) < 0:
            target_lay.addWidget(ctrl)
        ctrl.setVisible(True)
        ctrl.relayout(force=True)

    def _on_tab_changed(self, idx: int) -> None:
        keys = ("bode", "smith", "polar", "pz", "time")
        if 0 <= idx < len(keys):
            key = keys[idx]
            desc_map = CHART_DESC_RU if self._language == "ru" else CHART_DESC
            self.lbl_chart_desc.setText(desc_map[key])
            self._mount_chart_controls(key)
            self.canvases[key].flush_deferred_render()
        self._sync_chart_toolbar_state()

    def _on_cursor_moved(self, text: str) -> None:
        self.statusBar().showMessage(text)

    # ------------------------------------------------------------------
    # Phase-1 Engineering Tools (Monte Carlo/Sensitivity, Impedance Matching, Delay EQ, .s2p Overlay)
    # ------------------------------------------------------------------

    def _on_monte_carlo(self) -> None:
        if self._last_lc_real is None and self._last_cascade is None:
            QMessageBox.information(
                self,
                tr("Monte Carlo & Sensitivity", self._language),
                tr(
                    "Synthesize a doubly-terminated Passive LC ladder or Active Op-Amp Cascade first.",
                    self._language,
                ),
            )
            return
        dlg = MonteCarloSensitivityDialog(
            ladder=self._last_lc_real,
            cascade=self._last_cascade,
            palette=self._pal,
            parent=self,
        )
        if dlg._last_summary:
            self._append_log("MONTE CARLO", "Tolerance & Sensitivity Analysis", details=dlg._last_summary)
        dlg.exec()

    def _on_open_impedance_match(self) -> None:
        rs = float(self.sp_r0.value())
        r_l_cur = self._effective_r_load()
        if r_l_cur is not None and abs(r_l_cur - rs) > 1e-6 * max(rs, r_l_cur):
            rl = r_l_cur
        else:
            rl = 200.0 if abs(rs - 50.0) < 1e-6 else rs * 2.0
        f0 = float(self.sp_cutoff.value())
        if self._current_ftype() in (FilterType.BANDPASS, FilterType.BANDSTOP):
            f2 = float(self.sp_cutoff2.value())
            if f2 > f0 > 0.0:
                f0 = math.sqrt(f0 * f2)
        dlg = ImpedanceMatchDialog(
            default_rs=rs,
            default_rl=rl,
            default_f0_hz=max(1.0, f0),
            palette=self._pal,
            parent=self,
        )
        dlg.exec()
        if dlg.last_network is not None:
            self._append_log("MATCH", dlg.last_network.describe())

    def _on_open_delay_equalizer(self) -> None:
        if self._last_proto is None or self._last_spec is None:
            QMessageBox.information(
                self,
                tr("Delay Equalizer (All-Pass)", self._language),
                tr(
                    "Synthesize an Analog filter first to equalize its passband group delay.",
                    self._language,
                ),
            )
            return
        spec = self._last_spec
        if spec.ftype is FilterType.LOWPASS:
            f1, f2 = spec.cutoff_hz * 0.1, spec.cutoff_hz * 0.85
        elif spec.ftype is FilterType.HIGHPASS:
            f1, f2 = spec.cutoff_hz * 1.15, spec.cutoff_hz * 5.0
        elif spec.ftype is FilterType.BANDPASS and spec.cutoff2_hz:
            span = spec.cutoff2_hz - spec.cutoff_hz
            f1, f2 = spec.cutoff_hz + 0.05 * span, spec.cutoff2_hz - 0.05 * span
        else:
            f1, f2 = spec.cutoff_hz * 0.1, spec.cutoff_hz * 0.75
        dlg = DelayEqualizerDialog(
            proto=self._last_proto,
            default_f1_hz=max(1e-3, f1),
            default_f2_hz=max(f1 * 1.1, f2),
            filter_title=(
                _format_spec_summary_ru(spec) if self._language == "ru" else spec.describe()
            ),
            palette=self._pal,
            parent=self,
        )
        dlg.exec()
        if dlg.last_report is not None:
            self._append_log("DELAY EQ", f"RMS {dlg.last_report.rms_pct:.3f}%", details=dlg.last_report.describe())

    def _current_parasitic_kwargs(self) -> dict[str, Any]:
        q_l = self.sp_ql.value() if self.ck_ql.isChecked() else None
        q_c = self.sp_qc.value() if self.ck_qc.isChecked() else None
        par_on = self.ck_parasitics.isChecked()
        return dict(
            q_coil=q_l,
            q_cap=q_c,
            q_const=self.ck_q_const.isChecked(),
            dcr_ohm=float(self.sp_dcr.value()) if par_on else 0.0,
            srf_hz=float(self.sp_srf.value()) if (par_on and self.ck_srf.isChecked()) else None,
            esl_h=float(self.sp_esl.value()) if (par_on and self.ck_esl.isChecked()) else 0.0,
        )

    def _current_lc_spec_key(
        self, spec: FilterSpec, mode: Any, r0: float, is_balanced: bool
    ) -> tuple[Any, ...]:
        return (
            spec.approx.value,
            spec.ftype.value,
            int(spec.order or 0),
            round(float(spec.cutoff_hz), 9),
            round(float(spec.cutoff2_hz), 9) if spec.cutoff2_hz is not None else None,
            round(float(spec.rp_db), 6),
            round(float(spec.rs_db), 6),
            round(float(r0), 6),
            str(mode),
            bool(is_balanced),
            bool(self.ck_end_coupled.isChecked()),
            bool(self.ck_coupled_auto_l.isChecked()),
            round(float(self.sp_coupled_l.value()), 15) if not self.ck_coupled_auto_l.isChecked() else None,
            bool(self.ck_swap_end_lc.isChecked()),
            self._zero_order,
        )

    @staticmethod
    def _strip_lc_loss(ladder):
        from ..lc import LCElement
        clean_els = [LCElement(e.kind, e.value, 0.0, e.value2) for e in ladder.elements]
        return _dc_replace(ladder, elements=clean_els)

    @staticmethod
    def _apply_lc_loss_cfg(lossless_ladder, loss_cfg: dict[str, Any]):
        from ..lc import with_component_q, with_parasitics
        lad = lossless_ladder
        ql = loss_cfg.get("q_coil")
        qc = loss_cfg.get("q_cap")
        if ql is not None or qc is not None:
            lad = with_component_q(
                lad, q_coil=ql, q_cap=qc, freq_dependent=bool(loss_cfg.get("q_const", True))
            )
        dcr_v = float(loss_cfg.get("dcr_ohm") or 0.0)
        srf_v = loss_cfg.get("srf_hz")
        esl_v = float(loss_cfg.get("esl_h") or 0.0)
        if dcr_v > 0.0 or srf_v is not None or esl_v > 0.0:
            lad = with_parasitics(lad, dcr_ohm=dcr_v, srf_hz=srf_v, esl_h=esl_v)
        return lad

    def _clear_lc_variants(self) -> None:
        self._lc_variants.clear()
        self._lc_base_clean = None
        self._active_lc_variant = "base"
        self._lc_variants_spec_key = None
        self._lc_has_manual_edit = False
        self._sync_bom_variant_ui()

    def _base_variant_label(self, lang: str | None = None) -> str:
        """Return localized segmented-button label matching the active baseline verifier."""
        active_lang = self._language if lang is None else lang
        base_ver = str(self._lc_variants.get("base", {}).get("verify_label") or "")
        if "Darlington" in base_ver:
            raw = "Darlington Verified"
        elif "Norton" in base_ver:
            raw = "Norton Verified"
        elif "Coupled" in base_ver:
            raw = "Coupled LC"
        else:
            raw = "ABCD Verified"
        return tr(raw, active_lang)

    def _sync_bom_variant_ui(self) -> None:
        has_lc = self._last_lc_real is not None and ("base" in self._lc_variants)
        self.bom_variant_bar.setVisible(has_lc)
        if not has_lc:
            return
        has_fit = "fit" in self._lc_variants
        has_xform = "transform" in self._lc_variants
        lang = self._language
        self.btn_var_base.setText(self._base_variant_label(lang))
        self.btn_var_base.setEnabled(True)
        self.btn_var_fit.setEnabled(has_fit)
        self.btn_var_xform.setEnabled(has_xform)

        base_tip = str(self._lc_variants["base"].get("tooltip") or "")
        self.btn_var_base.setToolTip(
            localize_engineering_phrase(base_tip, lang)
            if base_tip
            else tr("Synthesized ABCD Verified LC ladder", lang)
        )
        self.btn_var_fit.setToolTip(
            str(self._lc_variants["fit"].get("tooltip") or tr("Stored Discrete Fit BOM", lang))
            if has_fit
            else tr("Run 'Discrete Fit…' to create and store a Discrete Fit BOM variant", lang)
        )
        self.btn_var_xform.setToolTip(
            str(self._lc_variants["transform"].get("tooltip") or tr("Stored LC Transformed BOM", lang))
            if has_xform
            else tr("Run 'LC Transforms…' (Split / Norton / π↔T / Scale) to store an LC Transformed BOM variant", lang)
        )

        for vkey, vbtn in self._bom_var_buttons.items():
            vbtn.blockSignals(True)
            vbtn.setChecked(vkey == self._active_lc_variant and vbtn.isEnabled())
            vbtn.blockSignals(False)

        can_reset = has_fit or has_xform or self._lc_has_manual_edit
        self.btn_reset_bom.setEnabled(can_reset)

    def _store_lc_variant(
        self,
        key: str,
        ladder,
        *,
        meta: dict[str, Any],
        verify_label: str,
        tooltip: str,
        activate: bool = True,
    ) -> None:
        loss_cfg = self._current_parasitic_kwargs()
        self._lc_variants[key] = {
            "ladder": ladder,
            "lossless_ladder": self._strip_lc_loss(ladder),
            "loss_cfg": dict(loss_cfg),
            "meta": dict(meta),
            "verify_label": verify_label,
            "tooltip": tooltip,
        }
        if activate:
            self._active_lc_variant = key
        self._sync_bom_variant_ui()

    def switch_lc_variant(self, key: str, *, show_toast_msg: bool = True) -> bool:
        """Switch active LC realization between ``base``, ``fit``, and ``transform``."""
        if key not in self._lc_variants:
            self._sync_bom_variant_ui()
            return False
        self._active_lc_variant = key
        var = self._lc_variants[key]
        self._last_lc_real = var["ladder"]
        self._lc_bom_meta = dict(var["meta"])
        spec = self._last_spec
        badge = str(self._lc_bom_meta.get("badge") or var["tooltip"])
        doc = schematic_from_lc_ladder(
            self._last_lc_real,
            approx_label=self._last_approx_label,
            rp_db=spec.rp_db if spec else None,
            rs_db=spec.rs_db if spec else None,
            badge=badge,
            sig=self._settings.display_digits,
            ideal_ladder=self._last_lc_ideal,
            source_mode=str(self._lc_bom_meta.get("source_mode") or ""),
            series_l=self._lc_bom_meta.get("series_l"),
            series_c=self._lc_bom_meta.get("series_c"),
        )
        self._last_doc = doc
        self.schematic_view.set_document(doc)
        self._populate_bom(doc)
        self._raw_verify_badge = str(var["verify_label"])
        self.lbl_verify.setText(localize_engineering_phrase(self._raw_verify_badge, self._language))
        self.lbl_verify.setToolTip(str(var["tooltip"]))
        self._set_pending_synthesis(False)
        self._sync_bom_variant_ui()
        self._update_activity_pill()
        self._update_info_label_analog()
        self._redraw_plots()
        if show_toast_msg:
            lang = self._language
            names = {
                "base": self._base_variant_label(lang),
                "fit": tr("Discrete Fit", lang),
                "transform": tr("LC Transformed", lang),
            }
            self.show_toast(tr_fmt("BOM switched to {name}", lang, name=names.get(key, key)))
        return True

    def reset_bom_variants(self, *, confirm: bool = True) -> bool:
        """Clear stored Discrete Fit / LC Transformed BOM variants after confirmation."""
        lang = self._language
        stored: list[str] = []
        if "fit" in self._lc_variants:
            stored.append(tr("Discrete Fit", lang))
        if "transform" in self._lc_variants:
            stored.append(tr("LC Transformed", lang))
        if self._lc_has_manual_edit:
            stored.append(tr("Manual Edits", lang))
        if not stored:
            return False
        base_lbl = self._base_variant_label(lang)
        base_en = self._base_variant_label("en")
        if confirm:
            ans = QMessageBox.question(
                self,
                tr("Reset BOM", lang),
                tr_fmt(
                    "Reset stored BOM variants ({items}) and revert to the synthesized {base} circuit?",
                    lang,
                    items=", ".join(stored),
                    base=base_lbl,
                ),
                QMessageBox.Yes | QMessageBox.Cancel,
                QMessageBox.Cancel,
            )
            if ans != QMessageBox.Yes:
                return False

        self._lc_variants.pop("fit", None)
        self._lc_variants.pop("transform", None)
        self._lc_has_manual_edit = False
        if self._lc_base_clean is not None:
            self._lc_variants["base"] = dict(self._lc_base_clean)
        self._active_lc_variant = "base"
        if "base" in self._lc_variants:
            self.switch_lc_variant("base", show_toast_msg=False)
        else:
            self.on_design()
        self._mark_dirty()
        self._record_undo_step("Reset BOM")
        self._append_log("BOM", f"Reset BOM ({', '.join(stored)}) → {base_en}")
        self.show_toast(tr_fmt("BOM reset to {base}", lang, base=base_lbl))
        return True

    def apply_discrete_fit_ladder(
        self,
        ladder,
        *,
        series_l: str,
        series_c: str | None = None,
        report_desc: str = "",
        badge: str | None = None,
    ) -> None:
        """Store and activate a Discrete Fit LC ladder as the ``fit`` BOM variant."""
        badge_s = badge or f"✓ Discrete Fit (L={series_l}, C={series_c or 'Opt'})"
        meta = {
            "source_mode": "fit",
            "series_l": series_l,
            "series_c": series_c,
            "badge": badge_s,
        }
        self._store_lc_variant(
            "fit",
            ladder,
            meta=meta,
            verify_label="✓ Discrete Fit",
            tooltip=badge_s,
            activate=True,
        )
        self.switch_lc_variant("fit", show_toast_msg=False)
        self._mark_dirty()
        self._record_undo_step("Discrete Fit")
        if report_desc:
            self._append_log("FIT", badge_s, details=report_desc)
        self.show_toast(f"Applied {badge_s}")

    def apply_lc_transform_ladder(
        self,
        ladder,
        *,
        badge: str = "✓ LC Transformed",
        tooltip: str = "Exact S-parameter circuit transform applied",
    ) -> None:
        """Store and activate a transformed LC ladder as the ``transform`` BOM variant."""
        meta = {
            "source_mode": "transform",
            "series_l": None,
            "series_c": None,
            "badge": badge,
        }
        self._store_lc_variant(
            "transform",
            ladder,
            meta=meta,
            verify_label=badge,
            tooltip=tooltip,
            activate=True,
        )
        self.switch_lc_variant("transform", show_toast_msg=False)
        self._mark_dirty()
        self._record_undo_step("LC Transform")
        self._append_log("TRANSFORM", badge, details=ladder.describe(approx=self._last_approx_label))
        self.show_toast(tr("Applied LC circuit transform", self._language))

    def _on_open_discrete_fit(self) -> None:
        if self._last_lc_ideal is None:
            QMessageBox.information(
                self,
                tr("Discrete Fit Optimizer", self._language),
                tr(
                    "Synthesize a doubly-terminated Passive LC filter first to run Discrete Fit optimization.",
                    self._language,
                ),
            )
            return
        ser_l = self.cb_eseries_l.currentData() or "E12"
        ser_c = self.cb_eseries_c.currentData()
        dlg = DiscreteFitDialog(
            ideal_ladder=self._last_lc_ideal,
            default_series_l=str(ser_l),
            default_series_c=ser_c,
            sig=self._settings.display_digits,
            **self._current_parasitic_kwargs(),
            palette=self._pal,
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted and dlg.applied_ladder is not None:
            rep = dlg.last_report
            self.apply_discrete_fit_ladder(
                dlg.applied_ladder,
                series_l=rep.series_l if rep is not None else str(ser_l),
                series_c=rep.series_c if rep is not None else ser_c,
                report_desc=rep.describe() if rep is not None else "",
            )

    def _on_open_sequence_zeros(self) -> None:
        spec = self._last_spec
        if (
            spec is None
            or spec.approx not in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2)
            or spec.order is None
            or spec.order < 3
            or spec.order % 2 == 0
        ):
            QMessageBox.information(
                self,
                tr("Sequence Zeros", self._language),
                tr(
                    "Sequence Zeros applies to odd-order (N = 3, 5, 7, 9, 11) Elliptic and Chebyshev-II LC ladders.",
                    self._language,
                ),
            )
            return
        mode = self.cb_analog_mode.currentData()
        topo = "t" if mode == "lc_t" else "pi"
        dlg = SequenceZerosDialog(
            order=spec.order,
            approx=spec.approx.value,
            ftype=spec.ftype.value,
            r0=self.sp_r0.value(),
            r_load=self._effective_r_load(),
            fc_hz=spec.cutoff_hz,
            cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
            rp_db=spec.rp_db,
            rs_db=spec.rs_db,
            topology=topo,
            balanced=bool(self.ck_balanced.isChecked()),
            **self._current_parasitic_kwargs(),
            palette=self._pal,
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted and dlg.selected_zero_order is not None:
            self._zero_order = dlg.selected_zero_order
            self.on_design()
            self._mark_dirty()
            self._record_undo_step(f"Zero Seq {self._zero_order}")
            self.show_toast(
                f"Применён порядок нулей {self._zero_order}"
                if self._language == "ru"
                else f"Applied zero sequence {self._zero_order}"
            )

    def _on_open_lc_transforms(self) -> None:
        if self._last_lc_real is None:
            QMessageBox.information(
                self,
                tr("LC Circuit Transforms", self._language),
                tr(
                    "Synthesize a doubly-terminated Passive LC filter first to run Norton, π↔T, split, or scaling transforms.",
                    self._language,
                ),
            )
            return
        dlg = LCTransformsDialog(
            self._last_lc_real,
            sig=self._settings.display_digits,
            approx_label=self._last_approx_label,
            palette=self._pal,
            parent=self,
        )
        if dlg.exec() == QDialog.Accepted and dlg.applied_ladder is not None:
            self.apply_lc_transform_ladder(dlg.applied_ladder)

    def pin_compare_overlay(self) -> bool:
        """Pin the currently synthesized filter's response as a live comparison overlay."""
        pd = self._last_plot_data
        if not pd or pd.get("f_hz") is None or pd.get("s21_db") is None:
            return False

        def _cp(arr):
            return np.array(arr, copy=True) if arr is not None else None

        lbl = str(pd.get("title") or "Pinned Filter")
        self._compare_overlay = {
            "label": lbl,
            "f_hz": _cp(pd.get("f_hz")),
            "s21_db": _cp(pd.get("s21_db")),
            "s11_db": _cp(pd.get("s11_db")),
            "s11_complex": _cp(pd.get("s11_complex")),
            "phase_deg": _cp(pd.get("phase_deg")),
            "group_delay_s": _cp(pd.get("group_delay_s")),
            "step_t": _cp(pd.get("step_t")),
            "step_y": _cp(pd.get("step_y")),
            "imp_t": _cp(pd.get("imp_t")),
            "imp_y": _cp(pd.get("imp_y")),
        }
        self.lbl_compare_overlay.setText(f"Compare Ref: {lbl}")
        self.lbl_compare_overlay.setToolTip(
            f"Pinned comparison snapshot ({lbl}) — overlaid as dashed cyan trace on Bode, Smith, Polar & Time charts"
        )
        self.compare_chip.setVisible(True)
        self.act_clear_compare.setEnabled(True)
        self._redraw_plots()
        self._append_log("COMPARE", f"Pinned reference overlay: {lbl}")
        self.show_toast(tr_fmt("Pinned compare ref · {lbl}", self._language, lbl=lbl))
        return True

    def clear_compare_overlay(self) -> None:
        """Remove any pinned Filter-vs-Filter comparison overlay."""
        self._compare_overlay = None
        self.compare_chip.setVisible(False)
        self.act_clear_compare.setEnabled(False)
        self._redraw_plots()
        self.statusBar().showMessage("Cleared compare overlay.")

    def import_touchstone_overlay(self, path: str | Path | None = None) -> bool:
        """Import a Touchstone v1 .s2p/.s1p file and overlay measured S21/S11 onto Bode & Smith."""
        if path is None:
            chosen, _ = QFileDialog.getOpenFileName(
                self,
                tr("Import / Overlay Touchstone S-Parameters", self._language),
                str(self._default_save_dir(for_export=True)),
                "Touchstone Files (*.s2p *.s1p);;All Files (*)",
            )
            if not chosen:
                return False
            path = Path(chosen)
        else:
            path = Path(path)

        from ..exports import read_touchstone
        try:
            td = read_touchstone(path)
        except (ValueError, OSError) as exc:
            self._set_error(f"Touchstone import failed: {exc}")
            self._append_log("ERROR", f"Touchstone import failed ({path}): {exc}")
            return False

        n_ports = td.s.shape[1]
        s11_c = td.s[:, 0, 0]
        with np.errstate(divide="ignore", invalid="ignore"):
            s11_db = 20.0 * np.log10(np.maximum(np.abs(s11_c), 1e-12))
            s21_db = (
                20.0 * np.log10(np.maximum(np.abs(td.s[:, 1, 0]), 1e-12))
                if n_ports >= 2
                else None
            )
        sv = np.linalg.svd(td.s, compute_uv=False)
        max_sv = float(np.max(sv))
        passive = max_sv <= 1.0 + 1e-6
        recip_str = ""
        if n_ports >= 2:
            recip = float(np.max(np.abs(td.s[:, 1, 0] - td.s[:, 0, 1])))
            recip_str = f" · max |S21-S12|={recip:.2e}"
        detail = (
            f"{td.summary()} · σ_max(S)={max_sv:.6f} "
            f"({'passive' if passive else 'active/non-passive'}){recip_str}"
        )
        self._touchstone_overlay = {
            "path": str(path),
            "name": path.name,
            "f_hz": td.f_hz,
            "s21_db": s21_db,
            "s11_db": s11_db,
            "s11_complex": s11_c,
            "r_ref": td.r_ref,
            "summary": detail,
            "passive": passive,
        }
        state_tag = "passive" if passive else "non-passive"
        self.lbl_s2p_overlay.setText(
            f"Overlay: {path.name} · {state_tag} (σ_max={max_sv:.3f})"
        )
        self.lbl_s2p_overlay.setToolTip(detail)
        self.s2p_chip.setVisible(True)
        self.act_clear_s2p.setEnabled(True)
        self._append_log("S2P", f"Overlaid {path.name}", details=detail)
        self.statusBar().showMessage(f"Overlaid Touchstone -> {path.name} ({detail})")
        self.show_toast(tr_fmt("Touchstone overlaid · {name}", self._language, name=path.name))
        self._redraw_plots()
        return True

    def clear_touchstone_overlay(self) -> None:
        """Remove any active Touchstone .s2p/.s1p measured-data overlay."""
        self._touchstone_overlay = None
        self.s2p_chip.setVisible(False)
        self.act_clear_s2p.setEnabled(False)
        self._redraw_plots()
        self.statusBar().showMessage("Cleared Touchstone overlay.")

    # ------------------------------------------------------------------
    # Exports (Active Verified SPICE, Passive LC SPICE, .s2p, CSV, SVG, PNG)
    # ------------------------------------------------------------------

    def _export_spice(self, path: str | Path, *, n_grid: int | None = None) -> dict:
        """Build & simulation-verify the active op-amp SPICE netlist for the current form."""
        from ..active_cascade import active_cascade, user_notch_pz
        from ..eseries import round_active_cascade
        from ..exports import write_active_spice

        if self.cb_domain.currentData() != "analog":
            raise ValueError("SPICE export applies to analog designs only.")
        spec = self._build_spec()
        if spec.order is None:
            spec.order = auto_order(spec)
        proto = design_prototype(spec)
        stage_topo = "auto"
        ser_r = ser_c = None
        if self.cb_analog_mode.currentData() == "active":
            stage_topo = str(self.cb_active_stage_topo.currentData() or "auto")
            ser_r = self.cb_active_eseries_r.currentData()
            ser_c = self.cb_active_eseries_c.currentData()
            notch_list = _parse_notch_freqs(self.ed_notches.text())
            if notch_list:
                poles = np.asarray(proto.poles, dtype=complex)
                zeros = np.asarray(proto.zeros, dtype=complex)
                nq = float(self.sp_notch_q.value())
                for f_n in notch_list:
                    pz, zz = user_notch_pz(2.0 * math.pi * f_n, nq)
                    poles = np.concatenate([poles, pz])
                    zeros = np.concatenate([zeros, zz])
                proto = _dc_replace(proto, poles=poles, zeros=zeros)
        casc = active_cascade(
            proto.poles, proto.zeros, proto.gain,
            cap=self.sp_cap_nf.value() * 1e-9,
            stage_topology=stage_topo,
        )
        if ser_r is not None or ser_c is not None:
            casc, _rep = round_active_cascade(casc, series_r=ser_r, series_c=ser_c)
        grid = self._settings.spice_verify_points if n_grid is None else int(n_grid)
        return write_active_spice(casc, path, n_grid=grid)

    def _on_export_spice(self) -> None:
        if self.cb_domain.currentData() != "analog":
            self._set_error("SPICE export applies to analog designs only.")
            return
        try:
            spec = self._build_spec()
            if spec.order is None:
                spec.order = auto_order(spec)
            proto = design_prototype(spec)
        except (ValueError, NotImplementedError, MaxOrderError, OverflowError, RuntimeError) as exc:
            self._set_error(str(exc))
            return

        default_name = _default_spice_name(
            spec, len(proto.poles), timestamp=self._settings.timestamp_filenames
        )
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Export Verified SPICE Netlist", self._language),
            self._default_export_path(".cir", filename=default_name),
            "SPICE Netlists (*.cir *.sp *.net);;All Files (*)",
        )
        if not chosen:
            return
        try:
            m = self._export_spice(chosen)
            self._remember_export_dir(m["path"])
            msg = (
                f"Wrote {m['path']} — verified by simulation: "
                f"max |H_sim/H_ref - 1| = {m['deviation']:.2e} over {m['n_grid']} pts"
            )
            self.statusBar().showMessage(msg)
            self._append_log("EXPORT", msg)
            self.show_toast(tr_fmt("Verified SPICE exported · {name}", self._language, name=Path(m["path"]).name))
        except Exception as exc:
            msg = f"SPICE export failed: {exc} — do not use this netlist."
            self.statusBar().showMessage(msg)
            self._append_log("ERROR", msg)

    def _on_export_lc_spice(self) -> None:
        lad = self._last_lc_real
        if lad is None and self._last_st is not None:
            st = self._last_st
            if st.side == "current":
                self._set_error(
                    "Passive LC SPICE export currently supports doubly-terminated and "
                    "voltage-driven singly-terminated (Load / Source) ladders."
                )
                return
            from ..lc import LCLadder
            r_s = 0.0 if st.side == "load" else float(st.r0)
            r_l = float(st.r0) if st.side == "load" else math.inf
            band = getattr(st, "band", None)
            fc = getattr(st, "cutoff_hz", None) or (math.sqrt(band[0] * band[1]) if band else 1.0)
            lad = LCLadder(
                elements=list(st.elements),
                r_source=r_s,
                r_load=r_l,
                cutoff_hz=float(fc),
                order=int(st.order),
                response=str(st.response),
                band=band,
            )
        if lad is None:
            self._set_error("Synthesize a Passive LC ladder before exporting LC SPICE.")
            return
        from ..exports import write_spice_netlist
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Export Passive LC SPICE Netlist", self._language),
            self._default_export_path(".cir", suffix="lc"),
            "SPICE Netlists (*.cir *.sp);;All Files (*)",
        )
        if not chosen:
            return
        try:
            p = write_spice_netlist(lad, chosen)
            self._remember_export_dir(p)
            self.statusBar().showMessage(f"Wrote Passive LC SPICE netlist -> {p}")
            self._append_log("EXPORT", f"Wrote Passive LC SPICE netlist -> {p}")
            self.show_toast(tr_fmt("LC SPICE exported · {name}", self._language, name=p.name))
        except (ValueError, OSError) as exc:
            self._set_error(f"LC SPICE export failed: {exc}")
            self._append_log("ERROR", f"LC SPICE export failed: {exc}")

    def _on_export_s2p(self) -> None:
        if self._last_lc_real is None:
            self._set_error("Synthesize a Passive LC ladder before exporting Touchstone .s2p.")
            return
        from ..exports import ladder_s_matrix, write_touchstone_s2p
        lad = self._last_lc_real
        if not (
            math.isfinite(lad.r_source)
            and math.isfinite(lad.r_load)
            and lad.r_source > 0.0
            and lad.r_load > 0.0
            and math.isclose(lad.r_source, lad.r_load, rel_tol=1e-9, abs_tol=0.0)
        ):
            self._set_error(f"Touchstone v1 requires R_S == R_L (got {lad.r_source:g} vs {lad.r_load:g}).")
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Export Touchstone .s2p", self._language),
            self._default_export_path(".s2p"),
            "Touchstone (*.s2p);;All Files (*)",
        )
        if not chosen:
            return
        f_lo = lad.band[0] / 10.0 if lad.is_band else lad.cutoff_hz / 100.0
        f_hi = lad.band[1] * 10.0 if lad.is_band else lad.cutoff_hz * 100.0
        f = np.geomspace(f_lo, f_hi, 401)
        # Drop exact bandstop/tank notch frequencies where lossless impedance diverges
        notch_pts: list[float] = []
        if lad.response == "bandstop" and lad.cutoff_hz > 0.0:
            notch_pts.append(float(lad.cutoff_hz))
        for el in lad.elements:
            if el.value > 0.0 and el.value2 > 0.0:
                notch_pts.append(1.0 / (2.0 * math.pi * math.sqrt(el.value * el.value2)))
        for fz in notch_pts:
            f = f[np.abs(f - fz) > 1e-9 * fz]
        smat_chk = ladder_s_matrix(lad, f)
        ok = np.all(np.isfinite(smat_chk), axis=(1, 2))
        f = f[ok]
        try:
            p = write_touchstone_s2p(lad, f, chosen)
            self._remember_export_dir(p)
            self.statusBar().showMessage(f"Wrote Touchstone .s2p -> {p} ({len(f)} pts)")
            self._append_log("EXPORT", f"Wrote Touchstone .s2p -> {p} ({len(f)} pts)")
            self.show_toast(tr_fmt("Touchstone exported · {name}", self._language, name=p.name))
        except (ValueError, OSError) as exc:
            self._set_error(str(exc))
            self._append_log("ERROR", f"Touchstone export failed: {exc}")

    def _on_export_csv(self) -> None:
        if self._last_resp is None and not self._last_plot_data:
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Export Frequency Response CSV", self._language),
            self._default_export_path(".csv", suffix="response"),
            "CSV Files (*.csv);;All Files (*)",
        )
        if not chosen:
            return
        try:
            dest = Path(chosen)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pd = self._last_plot_data
            if (
                (self._last_lc_real is not None or self._last_st is not None)
                and pd.get("f_hz") is not None
                and pd.get("s21_db") is not None
                and pd.get("phase_deg") is not None
                and pd.get("group_delay_s") is not None
            ):
                cols = [
                    np.asarray(pd["f_hz"], dtype=float),
                    np.asarray(pd["s21_db"], dtype=float),
                    np.asarray(pd["phase_deg"], dtype=float),
                    np.asarray(pd["group_delay_s"], dtype=float),
                ]
                header = "f_hz,mag_db,phase_deg,group_delay_s"
                if pd.get("s11_db") is not None:
                    cols.append(np.asarray(pd["s11_db"], dtype=float))
                    header += ",s11_db"
                np.savetxt(dest, np.column_stack(cols), delimiter=",", fmt="%.10e",
                           header=header, comments="")
            elif self._last_resp is not None:
                self._last_resp.to_csv(dest)
            else:
                raise ValueError("No synthesized frequency response available to export.")
            self._remember_export_dir(dest)
            self.statusBar().showMessage(f"Wrote response CSV -> {dest}")
            self._append_log("EXPORT", f"Wrote response CSV -> {dest}")
            self.show_toast(tr_fmt("CSV exported · {name}", self._language, name=dest.name))
        except (ValueError, OSError) as exc:
            self._set_error(f"CSV export failed: {exc}")
            self._append_log("ERROR", f"CSV export failed: {exc}")

    def _on_export_svg(self) -> None:
        if self._last_doc is None:
            self._set_error("No schematic available to export.")
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Export Schematic SVG", self._language),
            self._default_export_path(".svg", suffix="schematic"),
            "SVG Vector (*.svg);;All Files (*)",
        )
        if not chosen:
            return
        try:
            p = self.schematic_view.export_svg(chosen)
            self._remember_export_dir(p)
            self.statusBar().showMessage(f"Wrote schematic SVG -> {p}")
            self._append_log("EXPORT", f"Wrote schematic SVG -> {p}")
            self.show_toast(tr_fmt("Schematic SVG exported · {name}", self._language, name=p.name))
        except (ValueError, OSError) as exc:
            self._set_error(f"SVG export failed: {exc}")
            self._append_log("ERROR", f"SVG export failed: {exc}")

    def _on_export_png(self) -> None:
        if self._last_doc is None:
            self._set_error("No schematic available to export.")
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self, tr("Export Schematic PNG", self._language),
            self._default_export_path(".png", suffix="schematic"),
            "PNG Image (*.png);;All Files (*)",
        )
        if not chosen:
            return
        try:
            p = self.schematic_view.export_png(chosen)
            self._remember_export_dir(p)
            self.statusBar().showMessage(f"Wrote schematic PNG -> {p}")
            self._append_log("EXPORT", f"Wrote schematic PNG -> {p}")
            self.show_toast(tr_fmt("Schematic PNG exported · {name}", self._language, name=p.name))
        except (ValueError, OSError) as exc:
            self._set_error(f"PNG export failed: {exc}")
            self._append_log("ERROR", f"PNG export failed: {exc}")

    def build_pdf_report_data(self, language: str | None = None) -> PDFReportData:
        """Assemble all live workbench data (specs, schematic, BOM, plots, logs) for PDF export.

        The generated report is strictly single-language (``"en"`` or ``"ru"``):
        every heading, specification key/value, BOM header/element label, chart
        label, footer, and metadata field uses ``language`` (defaulting to the
        active UI language), while SI units, E-series names, RefDes, and CLI
        commands remain canonical English.
        """
        lang = "ru" if str(language or self._language).strip().lower().startswith("ru") else "en"
        is_ru = lang == "ru"

        def _k(en: str, ru: str) -> str:
            return ru if is_ru else en

        domain = str(self.cb_domain.currentData())
        ftype = self._current_ftype()
        approx = self._current_approx()
        pd = self._last_plot_data

        domain_labels = {
            "analog": _k("Analog (LC / Active)", "Аналоговый (LC / Активный)"),
            "iir": _k("Digital IIR", "Цифровой IIR"),
            "fir": _k("Digital FIR (Windowed-Sinc)", "Цифровой FIR (Оконный)"),
        }
        ftype_labels = {
            FilterType.LOWPASS: _k("Lowpass", "ФНЧ"),
            FilterType.HIGHPASS: _k("Highpass", "ФВЧ"),
            FilterType.BANDPASS: _k("Bandpass", "Полосовой (ПФ)"),
            FilterType.BANDSTOP: _k("Bandstop", "Режекторный (РФ)"),
        }
        approx_labels = {
            Approximation.BUTTERWORTH: _k("Butterworth", "Баттерворт"),
            Approximation.CHEBYSHEV1: _k("Chebyshev I", "Чебышёв I"),
            Approximation.CHEBYSHEV2: _k("Chebyshev II", "Чебышёв II"),
            Approximation.ELLIPTIC: _k("Elliptic (Cauer)", "Эллиптический (Кауэр)"),
            Approximation.BESSEL: _k("Bessel", "Бессель"),
            Approximation.GAUSSIAN: _k("Gaussian", "Гауссов"),
            Approximation.LEGENDRE: _k("Legendre", "Лежандр"),
        }
        topo_labels = {
            "lc_pi": _k("LC — Min Inductor (π)", "LC — Мин. индуктивностей (π)"),
            "lc_t": _k("LC — Min Capacitor (T)", "LC — Мин. конденсаторов (T)"),
            "lc_coupled_shunt_c": _k("LC — Coupled Shunt-C", "LC — Связ. Шунт C"),
            "lc_coupled_series_c": _k("LC — Coupled Series-C", "LC — Связ. Послед. C"),
            "lc_equal_l": _k("LC — Equal Inductors", "LC — Равные индуктивности"),
            "st_load": _k("Singly-Term LC (Load)", "Одност. нагрузка (выход)"),
            "st_source": _k("Singly-Term LC (Source)", "Одност. нагрузка (вход)"),
            "st_current": _k("Singly-Term LC (Current)", "Одност. нагрузка (ток)"),
            "active": _k("Active Op-Amp Cascade", "Активный каскад ОУ"),
        }
        win_labels = {
            "rectangular": _k("Rectangular", "Прямоугольное"),
            "hann": _k("Hann", "Ханна"),
            "hamming": _k("Hamming", "Хэмминга"),
            "blackman": _k("Blackman", "Блэкмана"),
            "blackmanharris": _k("Blackman-Harris", "Блэкмана-Харриса"),
            "kaiser": _k("Kaiser", "Кайзера"),
        }
        method_labels = {
            "bilinear": _k("Bilinear", "Билинейное"),
            "impulse_invariance": _k("Impulse Invariance", "Инвариантность ИХ"),
            "matched_z": _k("Matched-Z", "Согласованное Z"),
        }

        spec_rows: list[tuple[str, str]] = [
            (_k("Domain", "Область"), domain_labels.get(domain, domain.upper())),
            (_k("Response", "Тип АЧХ"), ftype_labels.get(ftype, ftype.value.title())),
        ]
        if domain != "fir":
            spec_rows.append((
                _k("Approximation", "Аппроксимация"),
                approx_labels.get(approx, approx.value.title()),
            ))
            if self._last_spec is not None and self._last_spec.asymmetric and self._last_spec.order_hi:
                spec_rows.append((
                    _k("Order", "Порядок"),
                    f"{_k('Asym', 'Асимм.')} {self._last_spec.order} + {self._last_spec.order_hi}",
                ))
            else:
                spec_rows.append((
                    _k("Order (N)", "Порядок (N)"),
                    str(self._last_spec.order if self._last_spec else self.sp_order.value()),
                ))
            spec_rows.append((
                _k("Cutoff f_c", "Частота среза f_c"),
                format_si(self.sp_cutoff.value(), "Hz", 4),
            ))
            if ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
                spec_rows.append((
                    _k("Upper Edge f_2", "Верх. граница f_2"),
                    format_si(self.sp_cutoff2.value(), "Hz", 4),
                ))
            if approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
                spec_rows.append((
                    _k("Passband Rp", "Пульсации Rp"),
                    f"{self.sp_rp.value():g} dB",
                ))
            if approx in (Approximation.CHEBYSHEV2, Approximation.ELLIPTIC):
                spec_rows.append((
                    _k("Stopband Rs", "Заграждение Rs"),
                    f"{self.sp_rs.value():g} dB",
                ))
        else:
            spec_rows.append((_k("FIR Taps", "Отводы FIR"), str(self.sp_taps.value())))
            w_key = str(self.cb_window.currentData() or "hamming")
            win_txt = win_labels.get(w_key, w_key.title())
            if w_key == "kaiser":
                win_txt += f" (β={self.sp_beta.value():g})"
            spec_rows.append((_k("Window", "Окно"), win_txt))
            spec_rows.append((
                _k("Cutoff f_c", "Частота среза f_c"),
                format_si(self.sp_cutoff.value(), "Hz", 4),
            ))
            if ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
                spec_rows.append((
                    _k("Upper Edge f_2", "Верх. граница f_2"),
                    format_si(self.sp_cutoff2.value(), "Hz", 4),
                ))

        if domain == "analog":
            amode = str(self.cb_analog_mode.currentData() or "lc_pi")
            spec_rows.append((
                _k("Topology", "Топология"),
                topo_labels.get(amode, amode),
            ))
            if amode == "active":
                bkey = str(self.cb_active_stage_topo.currentData() or "auto")
                biquad_en = ACTIVE_TOPOLOGY_LABELS.get(bkey, bkey)
                spec_rows.append((
                    _k("Biquad Stage", "Биквад-каскад"),
                    tr(biquad_en, lang),
                ))
                spec_rows.append((
                    _k("Active Base C", "Базовый C"),
                    format_si(self.sp_cap_nf.value() * 1e-9, "F", 4),
                ))
                exact_lbl = _k("Exact", "Точно")
                spec_rows.append((
                    _k("E-Series (R / C)", "Ряд E (R / C)"),
                    f"{self.cb_active_eseries_r.currentData() or exact_lbl} / {self.cb_active_eseries_c.currentData() or exact_lbl}",
                ))
            else:
                rs_pdf = float(self._last_lc_real.r_source) if self._last_lc_real is not None else float(self.sp_r0.value())
                rl_pdf = (
                    float(self._last_lc_real.r_load)
                    if self._last_lc_real is not None
                    else float(self.sp_r0.value() if self.ck_rl_follow.isChecked() else self.sp_rl.value())
                )
                if abs(rl_pdf - rs_pdf) > 1e-6 * max(rs_pdf, rl_pdf) and not amode.startswith("st_"):
                    spec_rows.append((
                        _k("Source R_S", "Источник R_S"),
                        format_si(rs_pdf, "Ω", 4),
                    ))
                    spec_rows.append((
                        _k("Load R_L", "Нагрузка R_L"),
                        format_si(rl_pdf, "Ω", 4),
                    ))
                else:
                    spec_rows.append((
                        _k("Impedance R0", "Импеданс R0"),
                        format_si(rs_pdf, "Ω", 4),
                    ))
                ideal_lbl = _k("Ideal (∞)", "Идеал (∞)")
                has_ind = True if self._last_lc_real is None else any(
                    el.kind.startswith("L") for el in self._last_lc_real.elements
                )
                has_cap = True if self._last_lc_real is None else any(
                    el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
                    for el in self._last_lc_real.elements
                )
                ql_txt = f"{self.sp_ql.value():g}" if self.ck_ql.isChecked() else ideal_lbl
                qc_txt = f"{self.sp_qc.value():g}" if self.ck_qc.isChecked() else ideal_lbl
                if has_ind:
                    spec_rows.append((_k("Inductor Q_L", "Добротность Q_L"), ql_txt))
                if has_cap:
                    spec_rows.append((_k("Capacitor Q_C", "Добротность Q_C"), qc_txt))
                spec_rows.append((
                    _k("Loss Model", "Модель потерь"),
                    _k("Constant-Q RF", "Пост. Q (ВЧ)") if self.ck_q_const.isChecked() else _k("Fixed-f0 ESR", "Фикс. f0 ESR"),
                ))
                meta = self._lc_bom_meta
                exact_lbl = _k("Exact", "Точно")
                if meta.get("source_mode") == "fit":
                    es_txt = (
                        f"{_k('Discrete Fit', 'Подбор E')} "
                        f"(L={meta.get('series_l') or exact_lbl} / C={meta.get('series_c') or _k('Opt', 'Опт.')})"
                    )
                elif meta.get("source_mode") == "transform":
                    es_txt = _k("LC Transformed", "LC трансформ.")
                elif meta.get("source_mode") == "manual":
                    es_txt = _k("Manual Tune", "Ручная подстр.")
                else:
                    es_txt = f"{self.cb_eseries_l.currentData() or exact_lbl} / {self.cb_eseries_c.currentData() or exact_lbl}"
                spec_rows.append((_k("E-Series (L / C)", "Ряд E (L / C)"), es_txt))
        else:
            spec_rows.append((
                _k("Sample Rate f_s", "Частота дискр. f_s"),
                format_si(self.sp_fs.value(), "Hz", 4),
            ))
            if domain == "iir":
                m_key = str(self.cb_method.currentData() or "bilinear")
                spec_rows.append((
                    _k("Transform", "Преобразование"),
                    method_labels.get(m_key, m_key),
                ))

        if self._last_ringing is not None:
            r = self._last_ringing
            if is_ru:
                sev_ru = {
                    "None (Aperiodic)": "Нет (апериодический)",
                    "Minimal": "Минимальный",
                    "Low": "Низкий",
                    "Moderate": "Умеренный",
                    "High": "Высокий",
                    "Severe": "Сильный",
                }.get(r.severity, r.severity)
                ring_txt = f"{sev_ru} · 1-й лепесток {r.ringing_ratio_pct:.1f}% · {r.ringing_energy_pct:.1f}% энергии"
                if r.settling_time_s is not None and r.settling_time_s > 0.0:
                    ring_txt += f" · устан. {format_si(r.settling_time_s, 's', 3)}"
            else:
                ring_txt = r.short_summary()
            spec_rows.append((_k("Filter Ringing", "Звон фильтра"), ring_txt))

        net_details = ""
        if self._last_lc_real is not None:
            net_details = self._last_lc_real.describe(approx=self._last_approx_label)
        elif self._last_st is not None:
            net_details = self._last_st.describe()
        elif self._last_cascade is not None:
            net_details = self._last_cascade.describe()
        elif self._last_dig is not None:
            net_details = self._last_dig.describe()

        if self._project_path is not None:
            fname = self._project_path.name
            if fname.lower().endswith(PROJECT_EXTENSION):
                raw_proj = fname[: -len(PROJECT_EXTENSION)]
            else:
                raw_proj = self._project_path.stem
        else:
            raw_proj = self._project_name
        if raw_proj == "Untitled Project":
            proj_name = _k("Untitled Project", "Безымянный проект")
        else:
            proj_name = raw_proj

        raw_title = pd.get("title") or (self._last_spec.describe() if self._last_spec else _k("FilterBench Design", "Проект FilterBench"))

        raw_badge = self._raw_verify_badge if (not self._pending_synthesis and self._raw_verify_badge) else self.lbl_verify.text()
        if not is_ru and raw_badge == tr("● Pending", "ru"):
            raw_badge = "● Pending"
        elif is_ru and raw_badge == "● Pending":
            raw_badge = tr("● Pending", "ru")

        return PDFReportData(
            project_name=proj_name,
            title=str(raw_title),
            domain=domain,
            verify_badge=raw_badge,
            cli_command=self.build_cli_command(),
            spec_summary=spec_rows,
            schematic=self._last_doc,
            f_hz=pd.get("f_hz"),
            s21_db=pd.get("s21_db"),
            phase_deg=pd.get("phase_deg"),
            group_delay_s=pd.get("group_delay_s"),
            s11_db=pd.get("s11_db"),
            base_s21_db=pd.get("base_s21_db"),
            base_s11_db=pd.get("base_s11_db"),
            base_phase_deg=pd.get("base_phase_deg"),
            base_gd_s=pd.get("base_gd_s"),
            s11_complex=pd.get("s11_complex"),
            base_s11_complex=pd.get("base_s11_complex"),
            cutoff_hz=pd.get("cutoff_hz"),
            cutoff2_hz=pd.get("cutoff2_hz"),
            log_freq=bool(pd.get("log_freq", True)),
            r0=float(self.sp_r0.value()),
            notch_freqs_hz=list(pd.get("notch_freqs_hz") or []),
            poles=pd.get("poles"),
            zeros=pd.get("zeros"),
            pz_domain=str(pd.get("pz_domain", "s")),
            fir_taps=pd.get("fir_taps"),
            fir_window=str(pd.get("fir_window", "")),
            step_t=pd.get("step_t"),
            step_y=pd.get("step_y"),
            imp_t=pd.get("imp_t"),
            imp_y=pd.get("imp_y"),
            network_details=net_details,
            logs_text="\n".join(self._raw_log_blocks) if self._raw_log_blocks else self.log_view.toPlainText(),
            language=lang,
        )

    def export_pdf(self, path: str | Path, *, language: str | None = None) -> Path:
        """Export a complete printable multi-page PDF engineering report to ``path``."""
        if self._last_state is None:
            raise ValueError("Synthesize a filter before exporting a PDF report.")
        data = self.build_pdf_report_data(language=language)
        return export_pdf_report(data, path)

    def _on_export_pdf(self) -> None:
        if self._last_state is None:
            self._set_error("Synthesize a filter before exporting a PDF report.")
            return
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            tr("Export Printable PDF Engineering Report", self._language),
            self._default_export_path(".pdf", suffix="report"),
            "PDF Document (*.pdf);;All Files (*)",
        )
        if not chosen:
            return
        try:
            p = self.export_pdf(chosen)
            self._remember_export_dir(p)
            self.statusBar().showMessage(f"Wrote printable PDF report -> {p}")
            self._append_log("EXPORT", f"Wrote printable PDF engineering report -> {p}")
            self.show_toast(tr_fmt("PDF report exported · {name}", self._language, name=p.name))
        except (ValueError, OSError, RuntimeError) as exc:
            self._set_error(f"PDF export failed: {exc}")
            self._append_log("ERROR", f"PDF export failed: {exc}")

    def show_toast(self, message: str, *, kind: str = "success", duration_ms: int = 2800) -> None:
        """Display a brief auto-hiding toast confirmation pill inside the window."""
        self.toast.show_message(message, kind=kind, duration_ms=duration_ms)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if hasattr(self, "toast") and self.toast.isVisible():
            self.toast.reposition()


    def _ask_save_before_close(self) -> QMessageBox.StandardButton:
        """Prompt user to Save, Don't Save, or Cancel when closing an unsaved workspace."""
        lang = self._language
        proj_label = (
            self._project_path.name
            if self._project_path
            else (tr("Untitled Project", lang) if self._project_name == "Untitled Project" else self._project_name)
        )
        box = QMessageBox(self)
        box.setWindowTitle(tr("Unsaved Project Changes", lang))
        box.setIcon(QMessageBox.Question)
        box.setText(tr_fmt("Do you want to save changes to “{name}” before closing?", lang, name=proj_label))
        box.setInformativeText(
            tr("Your workspace has unsaved modifications. If you don't save, your changes will be lost.", lang)
        )
        box.setStandardButtons(QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel)
        box.setDefaultButton(QMessageBox.Save)
        return QMessageBox.StandardButton(box.exec())

    def closeEvent(self, event: QCloseEvent) -> None:
        """Flush auto-save for saved projects, or prompt before closing unsaved changes."""
        if hasattr(self, "copilot_panel"):
            self.copilot_panel.stop_generation()
        if self._settings.auto_save_project and self._project_path is not None and self._project_dirty:
            self._perform_autosave()
        if not self._project_dirty or not self._prompt_on_close:
            if self._chart_window is not None:
                self._chart_window._closing_programmatically = True
                self._chart_window.close()
            event.accept()
            return
        choice = self._ask_save_before_close()
        if choice == QMessageBox.Save:
            if self.save_project_file() is not None:
                if self._chart_window is not None:
                    self._chart_window._closing_programmatically = True
                    self._chart_window.close()
                event.accept()
            else:
                event.ignore()
        elif choice == QMessageBox.Discard:
            if self._chart_window is not None:
                self._chart_window._closing_programmatically = True
                self._chart_window.close()
            event.accept()
        else:
            event.ignore()


def _is_supported_open_file(path: Path) -> bool:
    """Return True when ``path`` is an existing FilterBench project or legacy filter file."""
    if not path.is_file():
        return False
    name_l = path.name.lower()
    suf_l = path.suffix.lower()
    return (
        name_l.endswith(PROJECT_EXTENSION)
        or suf_l in (".json", ".fbench")
        or suf_l in FTR_EXTENSIONS
    )


class _FileOpenEventFilter(QObject):
    """Handle macOS Finder 'Open With' / double-click ``QEvent.FileOpen`` events."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._window: FilterBenchWindow | None = None
        self._pending: list[Path] = []

    def attach(self, window: FilterBenchWindow) -> None:
        self._window = window
        while self._pending:
            p = self._pending.pop(0)
            self._open_in_window(p)

    def _open_in_window(self, path: Path) -> bool:
        if self._window is None or not _is_supported_open_file(path):
            return False
        ok = self._window.open_project(path)
        if ok:
            if self._window.isMinimized():
                self._window.showNormal()
            self._window.raise_()
            self._window.activateWindow()
        return ok

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802
        if event.type() == QEvent.FileOpen:
            raw_file = getattr(event, "file", None)
            file_path = str(raw_file() if callable(raw_file) else "").strip()
            if file_path:
                p = Path(file_path).expanduser()
                if _is_supported_open_file(p):
                    if self._window is None:
                        self._pending.append(p)
                    else:
                        self._open_in_window(p)
                    event.accept()
                    return True
        return super().eventFilter(obj, event)


def run(argv: list[str] | None = None) -> int:
    """Launch the FilterBench desktop GUI (optionally opening a ``.fbench.json`` project)."""
    from ..runtime import configure_portable_environment

    configure_portable_environment()
    if sys.platform == "win32":
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                f"FilterBench.Workbench.{__version__}"
            )
        except Exception:
            pass

    args = list(sys.argv if argv is None else argv)
    app = QApplication.instance() or QApplication(args)
    # Use Qt's cross-platform Fusion style so dark/gray/light QSS renders crisply
    # across macOS, Windows, and Linux without native clipping on spinbox/checkbox controls.
    app.setStyle("Fusion")
    install_global_popup_polish(app)
    file_open_filter = _FileOpenEventFilter(app)
    app.installEventFilter(file_open_filter)
    app._fb_file_open_filter = file_open_filter
    app.setApplicationName("FilterBench")
    app.setApplicationDisplayName("FilterBench")
    app.setOrganizationName("FilterBench")
    if sys.platform.startswith("linux") and hasattr(app, "setDesktopFileName"):
        app.setDesktopFileName("org.filterbench.workbench")
    app.setWindowIcon(create_app_icon())
    win = FilterBenchWindow(settings_path=default_settings_path())
    win.show()
    # Flush any macOS Finder QEvent.FileOpen delivered during startup before win existed
    file_open_filter.attach(win)
    # Support dragging/opening a .fbench.json or .ftr/.tfr file passed via argv
    for cand in args[1:]:
        if cand.startswith("-"):
            continue
        p = Path(cand).expanduser()
        if _is_supported_open_file(p):
            win.open_project(p)
            break
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run())
