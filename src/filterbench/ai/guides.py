"""FilterBench AI engineering guides, methodology instructions, and MCP prompts.

Pure-stdlib, headless module (zero PySide6 / matplotlib imports).
"""

from __future__ import annotations

from collections.abc import Callable

__all__ = [
    "FILTER_METHODOLOGY_INSTRUCTIONS",
    "MCP_GUIDE_RESOURCES",
    "MCP_WORKFLOW_PROMPTS",
    "design_filter",
    "optimize_discrete",
    "design_match",
    "equalize_delay",
    "run_montecarlo",
    "audit_filter",
]

FILTER_METHODOLOGY_INSTRUCTIONS = """\
RF / Analog / Digital Filter Engineering Methodology:
1. Domain, Topology Compatibility & Approximation Selection:
   - `lc_pi` & `lc_t` (standard doubly-terminated LC ladders) support ALL filter
     types (`lowpass`, `highpass`, `bandpass`, `bandstop`) and ALL families:
     `butterworth` (maximally flat), `chebyshev1` (Rp ripple), `elliptic` /
     `chebyshev2` (steepest stopband with finite transmission-zero notches, odd
     N=3..11 for exact Darlington/Fujisawa extraction), and `bessel` / `gaussian` /
     `legendre` (linear-phase / pulse fidelity).
   - Coupled-resonator topologies (`lc_coupled_shunt_c`, `lc_coupled_series_c`,
     `lc_equal_l`) support ALL-POLE BANDPASS ONLY (`butterworth`, `chebyshev1`,
     `bessel`, `gaussian`, `legendre`) — NEVER `elliptic` or `chebyshev2`.
   - For narrowband passive bandpass filters (FBW < 25%) with realistic coil DCR:
     - For Elliptic / Chebyshev II, prefer `lc_t` (high-reactance series inductors ->
       much lower DCR loss) over `lc_pi` (tiny shunt inductors -> severe DCR loss).
     - For all-pole families (`butterworth`, `chebyshev1`, `legendre`, `bessel`),
       ALWAYS compare `lc_coupled_shunt_c` (in addition to `lc_t`) — coupled
       resonators avoid extreme L/C ratios and typically cut midband loss by 3–5 dB!
   - `auto_order_mode=true` with `fstop_hz` computes minimum order for LP, HP,
     BP, and BS ONLY for `butterworth`, `chebyshev1`, `elliptic`, `gaussian`,
     and `legendre` (auto-bumps even N to nearest odd N for passive Elliptic
     LC). NEVER set `auto_order_mode=true` for `chebyshev2` or `bessel` — always
     pass an explicit `order` for those two families.
   - Chebyshev II convention: for `chebyshev2`, `cutoff_hz` (and `cutoff2_hz`
     for BP/BS) are the **-Rs stopband edge(s)**, NOT the passband edge(s). To
     compare Chebyshev II fairly on a bandpass `[f1, f2]` with stopband edge
     `f_sb_hi` (`f0 = sqrt(f1*f2)`, `f_sb_lo = f0² / f_sb_hi`), pass
     `cutoff_hz=f_sb_lo`, `cutoff2_hz=f_sb_hi`, explicit odd `order` (3/5/7),
     and verify actual passband `[f1, f2]` S21/VSWR with `fb_analyze_sweep`
     probes. For narrowband finite-Q LC filters, also test smaller `rp_db`
     (e.g. `0.1–0.2 dB`) on Elliptic / Chebyshev I — lower Rp lowers resonator
     loaded Q, often cutting edge loss and VSWR dramatically at the same order!
   - Active Op-Amp (`active`): audio / baseband filters (Hz to ~100 kHz) using
     verified Sallen-Key / MFB / Tow-Thomas / Akerberg-Mossberg / State-Variable
     biquads; every SPICE export is re-simulated via MNA to verify exact response.
   - Digital (`iir` / `fir`): IIR via bilinear (prewarped edges) or sampled
     transforms; windowed-sinc FIR for strictly linear phase.
2. Real-World Verification Before Sign-Off:
   - Always inspect finite coil Q (`use_ql`/`ql`), capacitor Q (`use_qc`/`qc`),
     and parasitic DCR/SRF/ESL when designing VHF/UHF passive LC filters.
   - For odd-order Elliptic/Chebyshev-II LC filters, check `fb_sequence_zeros`
     to minimize L/C spread and finite-Q corner loss.
   - When targeting standard IEC 60063 parts (E12/E24/E48/E96), use
     `fb_discrete_fit` (locks E-series inductors and re-tunes capacitors) rather
     than naive blind rounding.
   - Check manufacturing tolerance sensitivity via `fb_monte_carlo` and time-domain
     overshoot/ringing via `fb_time_and_ringing`.
3. Never Fabricate Component Values or Metrics:
   - Always call the FilterBench headless tools (`fb_*`) to synthesize, analyze,
     optimize, match, equalize, and export; report exact tool-returned numbers.
4. English ASCII-Only Folder & File Names:
   - Always use concise English ASCII-only names (`[a-z0-9_-]`) for any newly
     created project folders and artifact filenames (e.g.
     `elliptic_bp_58mhz/active_filter.fbench.json`), even when conversing with
     the user in another language. Never create Cyrillic or non-ASCII folders.
"""

_GUIDE_METHODOLOGY = f"""# FilterBench Engineering Methodology

{FILTER_METHODOLOGY_INSTRUCTIONS}
"""

_GUIDE_RF_LC = """# Passive RF LC Synthesis & Real-World Tuning

1. **Synthesize** with `fb_design_analog` (choose `lc_pi`, `lc_t`,
   `lc_coupled_shunt_c`, `lc_coupled_series_c`, `lc_equal_l`, or singly-terminated
   `st_load`/`st_source`/`st_current`).
2. **Analyze** across the band with `fb_analyze_sweep` (S21, S11, VSWR, group delay,
   passband insertion loss, and stopband attenuation).
3. **Zero Sequencing** (odd-N Elliptic / Chebyshev II): run `fb_sequence_zeros` to
   rank every realizable transmission-zero tank permutation by component spread or
   finite-Q insertion loss.
4. **Discrete E-Series Recovery**: run `fb_discrete_fit` to snap inductors to E12/E24
   and re-optimize capacitors to restore passband S21, S11, and notch frequencies.
5. **Yield & Export**: verify tolerances with `fb_monte_carlo` and export verified
   Touchstone `.s2p` or SPICE `.cir` with `fb_export_artifact`.
"""

_GUIDE_ACTIVE_DIGITAL = """# Active Op-Amp, Digital IIR/FIR & Delay Equalization

1. **Active Op-Amp Cascades**: call `fb_design_analog` with `analog_mode="active"`
   and `active_stage_topo` (`auto`, `mfb`, `tow_thomas`, `akerberg_mossberg`,
   `state_variable`). Optionally snap R/C to E24/E96 and export verified SPICE via
   `fb_export_artifact(kind="spice")`.
2. **Digital Filters**: call `fb_design_digital` (`domain="iir"` or `"fir"`) with
   `fs_hz`, cutoff(s), order or tap count, and window/digitization method.
3. **Time & Ringing**: evaluate step overshoot, rise time, impulse ringing lobe %,
   and settling time with `fb_time_and_ringing`.
4. **Delay Equalization**: flatten passband group delay of analog prototypes using
   `fb_delay_equalizer` (all-pass 2nd-order cascade optimization).
"""


def _read_methodology() -> str:
    return _GUIDE_METHODOLOGY


def _read_rf_lc() -> str:
    return _GUIDE_RF_LC


def _read_active_digital() -> str:
    return _GUIDE_ACTIVE_DIGITAL


MCP_GUIDE_RESOURCES: tuple[tuple[str, str, str, str, Callable[[], str]], ...] = (
    (
        "filterbench://guides/methodology",
        "methodology",
        "FilterBench Engineering Methodology",
        "Domain selection, real-world Q/E-series/Monte-Carlo workflow, and honesty rules.",
        _read_methodology,
    ),
    (
        "filterbench://guides/rf-lc-workflow",
        "rf_lc_workflow",
        "RF Passive LC Workflow",
        "Synthesis, zero sequencing, Discrete Fit E-series recovery, Monte-Carlo, and s2p/SPICE export.",
        _read_rf_lc,
    ),
    (
        "filterbench://guides/active-and-digital",
        "active_and_digital",
        "Active Op-Amp, Digital IIR/FIR & Delay Equalization",
        "Active biquad cascades, verified SPICE export, digital IIR/FIR, ringing, and group-delay equalization.",
        _read_active_digital,
    ),
)


def design_filter(
    project_path: str = "",
    *,
    domain: str = "analog",
    approx: str = "elliptic",
    ftype: str = "lowpass",
    cutoff_hz: float = 50e6,
) -> str:
    """Guided prompt to synthesize and verify a new filter from engineering specs."""
    target = f" into `{project_path}`" if project_path else ""
    return (
        f"Synthesize and verify a {domain} {approx} {ftype} filter around "
        f"{cutoff_hz:g} Hz{target}.\n"
        "1. Inspect the active project with `fb_inspect_project` if present.\n"
        "2. Synthesize with `fb_design_analog` (or `fb_design_digital`), including "
        "realistic Q_L/Q_C for RF passive LC ladders.\n"
        "3. Run `fb_analyze_sweep` and `fb_time_and_ringing` and report exact "
        "passband IL, worst S11, -3 dB corner(s), stopband rejection, BOM, and "
        "step overshoot."
    )


def optimize_discrete(
    project_path: str = "",
    *,
    series_l: str = "E12",
    series_c: str = "E24",
) -> str:
    """Guided prompt to run Sequence Zeros (if eligible) + Discrete E-Series Fit."""
    p = project_path or "<active_project>"
    return (
        f"Optimize `{p}` for real-world off-the-shelf components "
        f"(L={series_l}, C={series_c}):\n"
        "1. Inspect the filter with `fb_inspect_project`.\n"
        "2. If it is an odd-order Elliptic or Chebyshev-II LC ladder, run "
        "`fb_sequence_zeros` to check if a better tank permutation reduces L/C spread "
        "or finite-Q edge loss.\n"
        "3. Run `fb_discrete_fit` locking inductors to the requested E-series and "
        "re-tuning capacitors, and compare before vs. after passband delta, worst S11, "
        "and notch accuracy."
    )


def design_match(
    rs_ohm: float = 50.0,
    rl_ohm: float = 200.0,
    f0_hz: float = 100e6,
    topology: str = "pi",
) -> str:
    """Guided prompt to synthesize an L / Pi / T lumped impedance matching network."""
    return (
        f"Design a lumped {topology.upper()}-match network transforming "
        f"R_S = {rs_ohm:g} Ω to R_L = {rl_ohm:g} Ω at f0 = {f0_hz:g} Hz.\n"
        "1. Call `fb_impedance_match` (compare low-pass harmonic-shorting vs. high-pass "
        "DC-blocking forms if helpful).\n"
        "2. Report exact L/C values, section Q, verified Z_in(f0), and return-loss bandwidth."
    )


def equalize_delay(
    project_path: str = "",
    *,
    n_sections: int = 2,
) -> str:
    """Guided prompt to flatten passband group delay with an all-pass equalizer."""
    p = project_path or "<active_project>"
    return (
        f"Design a {n_sections}-section 2nd-order all-pass group-delay equalizer for `{p}`:\n"
        "1. Call `fb_inspect_project` to confirm the analog passband edge(s).\n"
        "2. Call `fb_delay_equalizer` across the usable passband.\n"
        "3. Report each section's (f0, Q), target constant delay, RMS flatness %, "
        "and before vs. after delay ripple."
    )


def run_montecarlo(
    project_path: str = "",
    *,
    tol_pct: float = 5.0,
    n_samples: int = 500,
) -> str:
    """Guided prompt to run element-tolerance Monte-Carlo yield & sensitivity analysis."""
    p = project_path or "<active_project>"
    return (
        f"Run a ±{tol_pct:g}% Monte-Carlo yield and sensitivity check ({n_samples} trials) "
        f"on `{p}`:\n"
        "1. Call `fb_inspect_project` and `fb_monte_carlo`.\n"
        "2. Report 5th/95th percentile insertion-loss bands, worst-case stopband, "
        "most sensitive elements, and practical tolerance recommendations."
    )


def audit_filter(project_path: str = "") -> str:
    """Guided prompt to perform a full engineering audit of the active filter."""
    p = project_path or "<active_project>"
    return (
        f"Perform a comprehensive engineering audit of `{p}`:\n"
        "1. Call `fb_inspect_project`, `fb_analyze_sweep`, and `fb_time_and_ringing`.\n"
        "2. If passive LC, also evaluate ±5% sensitivity with `fb_monte_carlo`.\n"
        "3. Summarize BOM, passband IL & return loss, stopband rejection, ringing/overshoot, "
        "and concrete next improvements (Q, E-series fit, zero ordering, or delay equalization)."
    )


MCP_WORKFLOW_PROMPTS: tuple[Callable[..., str], ...] = (
    design_filter,
    optimize_discrete,
    design_match,
    equalize_delay,
    run_montecarlo,
    audit_filter,
)
