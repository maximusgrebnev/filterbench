"""Command-line front end for FilterBench.

Examples
--------
    filterbench design --approx butterworth --type lowpass --order 5 --cutoff 1000
    filterbench design --approx chebyshev1 --type highpass --order 4 --cutoff 2000 --rp 0.5
    filterbench design --approx bessel --type bandpass --order 2 --cutoff 500 --cutoff2 2000 --plot out.png
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import replace as _dc_replace
from pathlib import Path

import numpy as np

from .core import (
    Approximation,
    FilterSpec,
    FilterType,
    MaxOrderError,
    PolynomialOverflowError,
    analyze,
    analyze_ringing,
    design_prototype,
    impulse_response,
    step_response,
    transfer_function,
    tf_from_sos,
)
from .core.tf import format_poly, format_poly_zinv
from .digital import DIGITAL_METHODS, WINDOWS
from .active_cascade import ActiveSynthesisError, active_cascade, user_notch_pz


def _build_parser() -> argparse.ArgumentParser:
    from . import __version__
    p = argparse.ArgumentParser(prog="filterbench", description="Filter design & analysis")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("design", help="design a filter and report/plot it")
    d.add_argument("--approx", default="butterworth",
                   choices=[a.value for a in Approximation])
    d.add_argument("--type", default="lowpass",
                   choices=[f.value for f in FilterType])
    d.add_argument("--order", default="4",
                   help="filter order, or 'auto' (minimum order meeting "
                        "Rp/Rs/fstop; not defined for Bessel/Chebyshev II)")
    d.add_argument("--asym", action="store_true",
                   help="frequency-asymmetrical bandpass: LP·HP cascade "
                        "(--order = LP-leg order, --order-hi = HP-leg "
                        "order; all families — legs share rp_db/rs_db; "
                        "cheb1/elliptic composite ripple worst case 2·Rp, "
                        "cheb2 band edges are the -Rs points)")
    d.add_argument("--order-hi", default=None,
                   help="HP-leg order for --asym (positive integer)")
    d.add_argument("--cutoff", type=float, required=True, help="cutoff / lower edge (Hz)")
    d.add_argument("--cutoff2", type=float, default=None, help="upper edge (band filters)")
    d.add_argument("--rp", type=float, default=0.5, help="passband ripple (dB)")
    d.add_argument("--rs", type=float, default=40.0, help="stopband attenuation (dB)")
    d.add_argument("--fstop", type=float, default=None, help="stopband edge (Hz)")
    d.add_argument("--plot", type=Path, default=None, help="output PNG path")
    d.add_argument("--csv", type=Path, default=None,
                    help="write the response sweep (f, mag, phase, delay) to CSV")
    d.add_argument("--time", type=Path, default=None,
                    help="write a step/impulse response figure")
    d.add_argument("--no-plot-file", action="store_true", help="print only, no figure")
    d.add_argument("--components", action="store_true",
                   help="emit per-stage component values (active cascade: "
                        "Sallen-Key / notch / MFB stages, verified against "
                        "the prototype's exact poles and zeros)")
    d.add_argument("--cap", type=float, default=10e-9,
                   help="capacitor value (F) used for stage synthesis (default 10 nF)")
    d.add_argument("--spice", default=None, metavar="PATH", type=Path,
                   help="write an SPICE netlist of the active op-amp cascade "
                        "and verify it by simulation (re-parsed, solved with "
                        "the linear-AC MNA engine, compared against the "
                        "cascade transfer function before shipping; model: "
                        "ideal op-amps as E sources, inverting blocks as "
                        "G+E, passive stages buffered, MFB slots as equivalent "
                        "Tow-Thomas blocks).  Incompatible with --lc/--st")
    d.add_argument("--notch-hz", default=None, metavar="F1,F2,...",
                   help="insert transmission-zero notch stages at these "
                        "frequencies (Hz) — exact zeros at ±j·2πf, hosted by "
                        "a Sallen-Key pair at pole Q = --notch-q; works with "
                        "--components on any approximation")
    d.add_argument("--notch-q", type=float, default=10.0,
                   help="pole Q of the --notch-hz stages (default 10; must "
                        "be > 0.5 — higher Q = deeper, narrower notch with "
                        "less passband intrusion)")
    d.add_argument("--lc", action="store_true",
                   help="emit a passive LC ladder (Butterworth / Chebyshev I "
                        "all orders; Elliptic / Chebyshev II odd orders 3..11; "
                        "LP/HP/BP/BS)")
    d.add_argument("--st", default=None, choices=["load", "source", "current"],
                   help="singly-terminated LC ladder (Butterworth; Chebyshev-"
                         "I odd order <= 33 — even order is impossible: the "
                         "DC theorem; Bessel <= 26, Gaussian <= 25, Legendre "
                         "<= 25; all LP/HP/BP/BS): "
                         "'load' = R_S 0 + R_L = --r0; "
                         "'source' = R_S = --r0 + open load (R_L = inf); "
                         "'current' = R_S inf + R_L = --r0. "
                         "Requires --lc.")
    d.add_argument("--r0", type=float, default=50.0,
                   help="source (and default load) impedance in ohms for the LC ladder (default 50)")
    d.add_argument("--r-load", type=float, default=None,
                   help="independent load impedance R_L in ohms for unequal-termination "
                        "doubly-terminated LC synthesis (defaults to --r0)")
    d.add_argument("--lc-q", type=float, default=None,
                    help="finite inductor Q_L for LC ladder analysis")
    d.add_argument("--lc-q-cap", type=float, default=None,
                    help="finite capacitor Q_C for LC ladder analysis")
    d.add_argument("--lc-q-const", action="store_true",
                    help="use frequency-dependent constant-Q model (RF mode: "
                         "R_L(w) = wL/Q_L, G_C(w) = wC/Q_C) instead of fixed-f0 ESR")
    d.add_argument("--lc-eseries", default=None,
                    choices=["E6", "E12", "E24", "E48", "E96"],
                    help="round LC ladder elements to an IEC 60063 series "
                         "and report the re-verified degradation")
    d.add_argument("--lc-eseries-l", default=None,
                    choices=["E6", "E12", "E24", "E48", "E96"],
                    help="round LC inductors to an IEC 60063 series "
                         "(overrides --lc-eseries for L)")
    d.add_argument("--lc-eseries-c", default=None,
                    choices=["E6", "E12", "E24", "E48", "E96"],
                    help="round LC capacitors to an IEC 60063 series "
                         "(overrides --lc-eseries for C)")
    d.add_argument("--lc-mc", type=int, default=None, metavar="N",
                    help="run an N-sample element-tolerance Monte-Carlo on "
                         "the LC ladder")
    d.add_argument("--lc-mc-tol", type=float, default=5.0,
                    help="per-element tolerance %% for --lc-mc (default 5)")
    d.add_argument("--lc-seed", type=int, default=None,
                    help="RNG seed for --lc-mc (reproducible reports)")
    d.add_argument("--lc-s2p", default=None, metavar="PATH",
                    help="write the ladder's Touchstone .s2p file here "
                         "(equal R_S=R_L required; Hz, S, RI)")
    d.add_argument("--lc-spice", default=None, metavar="PATH",
                    help="write an ngspice/LTspice netlist with an .ac "
                         "sweep of the ladder here")
    d.add_argument("--lc-topology", default=None, choices=["pi", "t"],
                    help="LC ladder dual form: 'pi' (shunt-first) or 't' (series-first)")
    d.add_argument("--lc-coupled", default=None,
                    choices=["shunt-c", "series-c", "equal-l"],
                    help="RF bandpass equal-inductor topology: 'shunt-c' (K-inverter "
                         "series resonators), 'series-c' (J-inverter shunt resonators), "
                         "or 'equal-l' (exact Norton equal-inductor BP). Requires --lc.")
    d.add_argument("--lc-target-l", type=float, default=None, metavar="H",
                    help="target common resonator inductance (H) for --lc-coupled "
                         "(requires --lc-end-coupled)")
    d.add_argument("--lc-end-coupled", action="store_true",
                    help="add capacitive end-coupling inverters to --lc-coupled BP")
    d.add_argument("--lc-swap-end-lc", action="store_true",
                    help="swap end L/C placement on --lc-coupled BP")
    d.add_argument("--lc-balanced", action="store_true",
                    help="derive balanced differential LC ladder (splits series arms Z/2 "
                         "across + and - rails; identical differential S-parameters)")
    d.add_argument("--lc-dcr", type=float, default=0.0, metavar="OHM",
                    help="inductor DC winding resistance DCR (ohms) for parasitic LC analysis")
    d.add_argument("--lc-srf", type=float, default=None, metavar="HZ",
                    help="inductor self-resonant frequency SRF (Hz) for parasitic C_par modelling")
    d.add_argument("--lc-esl", type=float, default=0.0, metavar="H",
                    help="capacitor equivalent series inductance ESL (H) for UHF stopband modelling")
    d.add_argument("--lc-zero-order", default=None, metavar="I,J,...",
                    help="explicit transmission-zero tank permutation for odd-N Elliptic/Cheb-II LC")
    d.add_argument("--lc-sequence-zeros", action="store_true",
                    help="evaluate and rank all realizable transmission-zero permutations (odd-N Elliptic/Cheb-II)")
    d.add_argument("--lc-fit", action="store_true",
                    help="run Discrete Fit optimizer: lock E-series inductors (--lc-eseries, default E12) "
                         "and optimize capacitors to recover passband/return-loss/notches")
    d.add_argument("--lc-fit-c", default=None, choices=["E6", "E12", "E24", "E48", "E96"],
                    help="optional discrete E-series for optimized capacitors under --lc-fit")
    d.add_argument("--lc-split", default=None, metavar="IDX:COUNT",
                    help="split pure LC element at 0-based IDX into COUNT equal arms (exact S-identity)")
    d.add_argument("--lc-norton", default=None, metavar="IDX:N[:SIDE]",
                    help="apply Norton transformer equivalence at series arm IDX with turns ratio N (side=load|source)")
    d.add_argument("--lc-pi-to-t", type=int, default=None, metavar="IDX",
                    help="convert a 3-element same-family pi window starting at IDX into its exact T equivalent")
    d.add_argument("--lc-t-to-pi", type=int, default=None, metavar="IDX",
                    help="convert a 3-element same-family T window starting at IDX into its exact pi equivalent")
    d.add_argument("--active-topo", default="auto",
                    choices=["auto", "mfb", "tow_thomas", "akerberg_mossberg", "state_variable"],
                    help="2nd-order active biquad topology for --components / --spice (default auto)")
    d.add_argument("--active-eseries-r", default=None, choices=["E6", "E12", "E24", "E48", "E96"],
                    help="snap active-cascade resistors to IEC E-series and report degradation")
    d.add_argument("--active-eseries-c", default=None, choices=["E6", "E12", "E24", "E48", "E96"],
                    help="snap active-cascade capacitors to IEC E-series and report degradation")

    fi = sub.add_parser("fir", help="design a windowed-sinc FIR filter")
    fi.add_argument("--taps", type=int, required=True, help="number of taps (odd for HP/BS)")
    fi.add_argument("--type", default="lowpass", choices=[f.value for f in FilterType])
    fi.add_argument("--cutoff", type=float, required=True, help="cutoff / lower edge (Hz)")
    fi.add_argument("--cutoff2", type=float, default=None, help="upper edge (band filters)")
    fi.add_argument("--fs", type=float, required=True, help="sample rate (Hz)")
    fi.add_argument("--window", default="hamming", choices=list(WINDOWS))
    fi.add_argument("--beta", type=float, default=None, help="Kaiser beta (kaiser window only)")
    fi.add_argument("--no-scale", action="store_true",
                   help="do not normalize the passband gain to unity")
    fi.add_argument("--plot", type=Path, default=None, help="output PNG path")
    fi.add_argument("--csv", type=Path, default=None,
                    help="write the response sweep to CSV")
    fi.add_argument("--time", type=Path, default=None,
                    help="write a step/impulse response figure")

    ii = sub.add_parser("iir",
                        help="design a digital IIR filter (s-to-z transform)")
    ii.add_argument("--approx", default="butterworth",
                    choices=[a.value for a in Approximation])
    ii.add_argument("--type", default="lowpass", choices=[f.value for f in FilterType])
    ii.add_argument("--order", default="4",
                    help="filter order, or 'auto' (minimum order meeting "
                         "Rp/Rs/fstop)")
    ii.add_argument("--asym", action="store_true",
                    help="frequency-asymmetrical bandpass: LP·HP cascade "
                         "(--order = LP leg, --order-hi = HP leg)")
    ii.add_argument("--order-hi", default=None,
                    help="HP-leg order for --asym (positive integer)")
    ii.add_argument("--cutoff", type=float, required=True,
                    help="digital cutoff / lower edge (Hz, must be < fs/2)")
    ii.add_argument("--cutoff2", type=float, default=None, help="upper edge (band filters)")
    ii.add_argument("--rp", type=float, default=0.5, help="passband ripple (dB)")
    ii.add_argument("--rs", type=float, default=40.0, help="stopband attenuation (dB)")
    ii.add_argument("--fstop", type=float, default=None,
                    help="stopband edge (Hz), required for --order auto")
    ii.add_argument("--fs", type=float, required=True, help="sample rate (Hz)")
    ii.add_argument("--method", default="bilinear",
                    choices=list(DIGITAL_METHODS),
                    help="s-to-z transform: bilinear (default — edges are "
                         "prewarped onto the unit circle) or a sampled "
                         "transform (impulse-invariant / step-invariant / "
                         "matched-z — no prewarping; every critical "
                         "frequency must lie strictly inside (0, fs/2))")
    ii.add_argument("--plot", type=Path, default=None, help="output PNG path")
    ii.add_argument("--csv", type=Path, default=None,
                    help="write the response sweep to CSV")
    ii.add_argument("--time", type=Path, default=None,
                    help="write a step/impulse response figure")

    mt = sub.add_parser("match", help="lumped L / Pi / T impedance matching")
    mt.add_argument("--rs", type=float, required=True,
                    help="source resistance (ohm)")
    mt.add_argument("--rl", type=float, required=True,
                    help="load resistance (ohm)")
    mt.add_argument("--f0", type=float, required=True,
                    help="design / match frequency (Hz)")
    mt.add_argument("--topology", default="l", choices=["l", "pi", "t"],
                    help="matching network: l (2-element), pi / t (3-element)")
    mt.add_argument("--q", type=float, default=None,
                    help="design Q for pi/t (sets the virtual resistance; "
                         "must exceed the inherent L-match Q_min)")
    mt.add_argument("--rv", type=float, default=None,
                    help="virtual resistance (ohm) for pi/t, instead of --q")
    mt.add_argument("--highpass", action="store_true",
                    help="high-pass form (series C, shunt L) instead of low-pass")
    mt.add_argument("--smith", type=str, default=None, metavar="PNG",
                    help="also write a Smith chart of the Z_in(f) sweep "
                         "(normalized to R_S) to this PNG path")

    sp = sub.add_parser("s2p",
                        help="inspect a Touchstone v1 .s1p/.s2p file")
    sp.add_argument("file", help="path to the .s1p/.s2p file")
    sp.add_argument("--at", type=str, default=None, metavar="F1,F2,...",
                    help="probe interpolated S at these frequencies (Hz)")

    ap = sub.add_parser("allpass",
                        help="all-pass section / group delay (delay-equalizer block)")
    ap.add_argument("--f0", type=float, required=True,
                    help="resonance / design frequency (Hz)")
    ap.add_argument("--order", type=int, default=2, choices=[1, 2],
                    help="section order (default 2)")
    ap.add_argument("--q", type=float, default=None,
                    help="pole Q for a 2nd-order section")
    ap.add_argument("--delay", type=float, default=None,
                    help="target group delay (s) at f0 for a 2nd-order section "
                         "(sets Q = delay·w0/4; alternative to --q)")

    sub.add_parser("gui", help="launch the desktop GUI")
    sub.add_parser(
        "mcp",
        add_help=False,
        help="run the headless MCP server or manage external AI harness registration",
    )
    return p


def _print_components(
    proto,
    cap: float,
    *,
    stage_topology: str = "auto",
    eseries_r: str | None = None,
    eseries_c: str | None = None,
) -> None:
    """Print the verified active cascade (stages + component values)."""
    from .eseries import round_active_cascade

    try:
        casc = active_cascade(
            proto.poles, proto.zeros, proto.gain, cap=cap,
            stage_topology=stage_topology,
        )
    except ActiveSynthesisError as e:
        print(f"  component synthesis: {e}")
        return
    except (ValueError, NotImplementedError) as e:
        print(f"  component synthesis: {e}")
        return
    print(f"  stages (active cascade [{stage_topology}], C = {cap * 1e9:g} nF):")
    print(casc.describe())
    m = casc.verify()
    print(f"  verified: coefficient identity {m['identity']:.1e}, "
          f"pole match {m['poles']:.1e}, zero match {m['zeros']:.1e}, "
          f"response grid {m['grid']:.1e} over {m['n_grid']} points")
    if eseries_r is not None or eseries_c is not None:
        rnd, rep = round_active_cascade(casc, series_r=eseries_r, series_c=eseries_c)
        print()
        print("  " + rep.describe().replace("\n", "\n  "))
        print("  snapped stages:")
        print(rnd.describe())


def _export_active_spice(proto, args) -> int:
    """Build the verified active cascade, write the SPICE netlist to
    ``args.spice``, and verify it by simulation (the writer re-parses the
    file from disk, solves it, and compares against the cascade transfer
    before the export counts as shipped).  Returns the process exit code.
    """
    from .active_cascade import ActiveSynthesisError, active_cascade
    from .eseries import round_active_cascade
    from .exports import write_active_spice
    from .spice_sim import (SpiceParseError, SpiceSingularError,
                            SpiceVerificationError)
    try:
        casc = active_cascade(
            proto.poles, proto.zeros, proto.gain,
            cap=args.cap, stage_topology=getattr(args, "active_topo", "auto"),
        )
        ser_r = getattr(args, "active_eseries_r", None)
        ser_c = getattr(args, "active_eseries_c", None)
        if ser_r is not None or ser_c is not None:
            casc, _rep = round_active_cascade(casc, series_r=ser_r, series_c=ser_c)
    except (ActiveSynthesisError, ValueError, NotImplementedError) as e:
        print(f"error: spice export: {e}", file=sys.stderr)
        return 2
    try:
        m = write_active_spice(casc, args.spice)
    except (SpiceParseError, SpiceSingularError) as e:
        print(f"error: the simulator rejected the written netlist: {e}",
              file=sys.stderr)
        return 1
    except SpiceVerificationError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"  wrote SPICE netlist -> {args.spice}")
    print(f"  verified by simulation: max |H_sim/H_ref - 1| = "
          f"{m['deviation']:.3e} over {m['n_grid']} points "
          f"(tol {m['tol']:.0e}, worst at {m['f_worst']:.6g} Hz)")
    return 0


def _print_finite_q(lad, spec: FilterSpec, q: float | None, f,
                    q_cap: float | None = None,
                    freq_dependent: bool = False) -> None:
    """Finite-Q analysis block (inductor Q_L and/or capacitor Q_C)."""
    from .lc import ladder_gt_db, ladder_s_params, with_component_q
    lossy = with_component_q(lad, q_coil=q, q_cap=q_cap,
                             freq_dependent=freq_dependent)
    if lad.is_band:
        ref = lad.cutoff_hz
        f_probe = lad.band[0]
        edge = f"f1 = {f_probe:g} Hz"
    else:
        ref = spec.cutoff_hz
        f_probe = ref
        edge = f"fc = {ref:g} Hz"
    has_ind = any(el.kind.startswith("L") for el in lad.elements)
    has_cap = any(
        el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
        for el in lad.elements
    )
    q_parts = []
    if q is not None and has_ind:
        q_parts.append(f"Q_L = {q:g}")
    if q_cap is not None and has_cap:
        q_parts.append(f"Q_C = {q_cap:g}")
    if not q_parts:
        return
    mode_tag = "constant-Q RF model" if freq_dependent else f"at {ref:g} Hz"
    print(f"  finite-Q analysis ({', '.join(q_parts)}, {mode_tag}):")
    if not freq_dependent:
        for el in lossy.elements:
            if el.r_series != 0.0:
                print(f"    {el.kind}: R_s = {el.r_series:,.6g} Ω")
            if el.r_esr != 0.0:
                print(f"    {el.kind}: R_esr = {el.r_esr:,.6g} Ω")
    ideal = float(ladder_gt_db(lad, np.array([f_probe]))[0])
    gt = float(ladder_gt_db(lossy, np.array([f_probe]))[0])
    print(f"    G_T({edge}) = {gt:.3f} dB  (ideal {ideal:.3f} dB → "
          f"insertion loss {ideal - gt:.3f} dB)")
    s11, s21 = ladder_s_params(lossy, f)
    pmax = float(np.max(np.abs(s11) ** 2 + np.abs(s21) ** 2))
    print(f"    passivity check: max(|S11|^2 + |S21|^2) = {pmax:.6f} "
          f"({'ok' if pmax <= 1.0 + 1e-9 else 'VIOLATED'})")


def _print_eseries(
    lad,
    eseries: str | None = None,
    *,
    series_l: str | None = None,
    series_c: str | None = None,
) -> None:
    from .eseries import round_ladder
    eff_l = series_l or eseries
    eff_c = series_c or eseries
    if eff_l is not None and eff_l == eff_c:
        rounded, report = round_ladder(lad, eff_l)
    else:
        rounded, report = round_ladder(
            lad,
            series_l=eff_l or "exact",
            series_c=eff_c or "exact",
        )
    print()
    print(report.describe())


def _print_mc(lad, spec: FilterSpec, mc: int, mc_tol: float,
              mc_seed: int | None) -> None:
    from .montecarlo import monte_carlo_gt
    if lad.is_band:
        f1, f2 = lad.band
        probes = [f1 / 2.0, f1]
        if lad.response == "bandpass":
            probes.append(lad.cutoff_hz)   # band center: in-band, never a pole
        probes += [f2, 2.0 * f2]
        f_probe = np.array(probes)
    else:
        fc = spec.cutoff_hz
        f_probe = np.array([0.2 * fc, fc, 2.0 * fc, 10.0 * fc])
    rep = monte_carlo_gt(lad, f_probe, tol_pct=mc_tol, n=mc, seed=mc_seed)
    print()
    print(rep.describe())


def _print_exports(lad, spec: FilterSpec, s2p: str | None,
                   spice: str | None) -> None:
    from .exports import write_spice_netlist, write_touchstone_s2p
    if s2p is not None:
        if lad.is_band:
            f_sweep = np.geomspace(lad.band[0] / 100.0,
                                   lad.band[1] * 100.0, 401)
            if lad.response == "bandstop":
                # exact resonance at f0 is a pole of the nominal ladder —
                # drop points at it (the writer refuses non-finite S anyway)
                f0 = lad.cutoff_hz
                f_sweep = f_sweep[np.abs(f_sweep - f0) > 1e-9 * f0]
        else:
            f_sweep = np.geomspace(spec.cutoff_hz / 1000.0,
                                   spec.cutoff_hz * 1000.0, 401)
        p = write_touchstone_s2p(lad, f_sweep, s2p)
        print(f"\nwrote {p} ({len(f_sweep)} points, {f_sweep[0]:g} Hz .. "
              f"{f_sweep[-1]:g} Hz)")
    if spice is not None:
        p = write_spice_netlist(lad, spice)
        print(f"wrote {p} (SPICE netlist with .ac sweep)")


def _stopband_lc(spec: FilterSpec, r0: float, *, topology: str = "pi",
                 zero_order: tuple[int, ...] | None = None,
                 r_load: float | None = None,
                 balanced: bool = False):
    """Synthesize and print the odd-n (order 3 / 5 / 7 / 9 / 11) stopband-zero LC ladder
    (elliptic / Chebyshev-II — canonical Cauer resonant LC tank form),
    self-verified by ABCD re-analysis; or print the honest refusal.

    Returns ``(ladder, freqs)`` on success so the caller can fall through to
    the finite-Q / E-series / MC / export block, ``None`` on refusal.
    """
    from .lc_elliptic import (StopbandLCError, stopband_lc_ladder,
                              stopband_target, verify_stopband_lc)
    approx = ("Chebyshev II" if spec.approx is Approximation.CHEBYSHEV2
              else "Elliptic")
    f = np.logspace(np.log10(spec.cutoff_hz / 100),
                    np.log10(spec.cutoff_hz * 100), 2000)
    try:
        lad = stopband_lc_ladder(spec.order, approx, spec.ftype.value, r0,
                                 spec.cutoff_hz, spec.rp_db, spec.rs_db,
                                 topology=topology, zero_order=zero_order,
                                 r_load=r_load)
    except StopbandLCError as exc:
        print(f"  LC ladder: {exc}")
        return None
    if balanced:
        from .lc_coupled import to_balanced_ladder
        lad = to_balanced_ladder(lad, True)
    print(lad.describe(approx=approx))
    tgt = stopband_target(spec.order, approx, spec.rp_db, spec.rs_db)
    wc = 2.0 * math.pi * spec.cutoff_hz
    err, dc = verify_stopband_lc(lad, f, tgt, wc, spec.ftype.value)
    print(f"  verified: ABCD re-analysis matches the {approx} stopband "
          f"target |gain·N_R/D_T|² to {err:.1e} (S21(0) = {dc:.12g})")
    if spec.ftype is FilterType.LOWPASS:
        fz = tgt.wz * spec.cutoff_hz          # zero at ω = w_z·ω_c
    else:
        fz = spec.cutoff_hz / tgt.wz          # HP: ω = ω_c / w_z
    zs = ", ".join(f"{x:.6g}" for x in fz)
    print(f"  note: tuned tank arms resonate at the transmission zeros "
          f"({zs} Hz) — \"Resonant LC Tank\" topology (π gate); the T dual "
          "is available from the library API (topology='t').")
    return lad, f


def _stopband_band_lc(spec: FilterSpec, r0: float, *, topology: str = "pi",
                      r_load: float | None = None,
                      balanced: bool = False):
    """Synthesize and print the odd-n (order 3 / 5) elliptic / Chebyshev-II
    **band** ladder — the LP→BP/BS transform of the stopband-zero π/T
    ladder — self-verified by ABCD re-analysis against the defining band
    spec; or print the honest refusal.

    Returns ``(ladder, freqs)`` on success so the caller can fall through to
    the finite-Q / E-series / MC / export block, ``None`` on refusal.
    """
    from .lc_band import stopband_band_ladder, verify_stopband_band
    from .lc_elliptic import StopbandLCError
    if spec.approx is Approximation.CHEBYSHEV2:
        approx, lib = "Chebyshev II", "chebyshev2"
    else:
        approx, lib = "Elliptic", "elliptic"
    f1, f2 = spec.cutoff_hz, spec.cutoff2_hz
    f = np.logspace(np.log10(f1 / 100), np.log10(f2 * 100), 3000)
    try:
        lad = stopband_band_ladder(spec.order, lib, r0, f1, f2,
                                   spec.ftype.value, spec.rp_db, spec.rs_db,
                                   topology=topology, r_load=r_load)
    except StopbandLCError as exc:
        print(f"  LC ladder: {exc}")
        return None
    if balanced:
        from .lc_coupled import to_balanced_ladder
        lad = to_balanced_ladder(lad, True)
    print(lad.describe(approx=approx))
    err = verify_stopband_band(lad, f, lib, spec.rp_db, spec.rs_db)
    edge_db = -spec.rp_db if spec.approx is Approximation.ELLIPTIC \
        else -spec.rs_db
    print(f"  verified: ABCD re-analysis matches the {approx} band spec "
          f"|gain·N_R/D_T|²(Omega) to {err:.1e} dB (band edges f1/f2 at "
          f"{edge_db:g} dB — the first minus points)")
    f0 = math.sqrt(f1 * f2)
    res_hz = sorted(1.0 / math.sqrt(el.value * el.value2) / (2.0 * math.pi)
                    for el in lad.elements
                    if el.kind in ("LpCp_series", "LsCs_shunt"))
    # bandstop's plain-arm composites ring at f0 by design; the zero
    # images never land there (strict interlacing) — list only those.
    img_hz = [x for x in res_hz if abs(x / f0 - 1.0) > 1e-6]
    zs = ", ".join(f"{x:.6g}" for x in img_hz)
    print(f"  note: the Foster resonator pairs ring at the band images of "
          f"the transmission zeros ({zs} Hz) — \"Resonant LC Tank\" topology "
          f"(π gate); the T dual is available from the library API "
          f"(topology='t').")
    return lad, f


def _print_st_lc(spec: FilterSpec, r0: float, side: str) -> None:
    """Print a singly-terminated Butterworth / Chebyshev-I / Bessel /
    Gaussian / Legendre LP/HP/BP/BS ladder, self-verified.

    The verified metric is |H| = |V_out/V_src| (voltage-driven sides) or the
    transimpedance |Z_t| = |V_out/I_src| in dB-ohm (side="current") —
    S-parameters and transducer gain are undefined for this termination (the
    CLI already refused the G_T/S-based tools together with --st).  Band
    ladders are the band transform of the ST lowpass prototype (classical
    diplexer leg construction); the spec is |H|² = 1/|P(Omega)|² at the mapped
    frequency — P = B_N (Butterworth), the Chebyshev-I spectral factor
    (1+eps²·T_N²), or the Bessel/Gaussian/Legendre spectral factor
    (root-product evaluation).  Chebyshev-I (all four responses) verifies
    against 1/(1+eps²·T_N(·)²) — LP: T_N(w/wc), HP: T_N(wc/w), bands:
    T_N(Omega) — odd order ≤ 33; the DC theorem refuses even orders
    (cmd_design gates every family's ceiling with rc 2 beforehand).
    """
    from .lc_band import BandTransformError
    from .singly_terminated import (_family_label, STSynthesisError,
                                    st_bandpass, st_bandstop, st_highpass,
                                    st_lowpass)
    approx = spec.approx.value  # str Enum — the family name, gated upstream
    rp = spec.rp_db if approx == "chebyshev1" else None
    try:
        if spec.ftype is FilterType.LOWPASS:
            lad = st_lowpass(spec.order, r0, spec.cutoff_hz, side,
                             approx=approx, rp_db=rp)
        elif spec.ftype is FilterType.HIGHPASS:
            lad = st_highpass(spec.order, r0, spec.cutoff_hz, side,
                              approx=approx, rp_db=rp)
        elif spec.ftype is FilterType.BANDPASS:
            lad = st_bandpass(spec.order, r0, spec.cutoff_hz,
                              spec.cutoff2_hz, side,
                              approx=approx, rp_db=rp)
        elif spec.ftype is FilterType.BANDSTOP:
            lad = st_bandstop(spec.order, r0, spec.cutoff_hz,
                              spec.cutoff2_hz, side,
                              approx=approx, rp_db=rp)
        else:
            print("  LC ladder: cannot get here (unsupported --st type)")
            return
    except (STSynthesisError, BandTransformError, ValueError) as e:
        print(f"  singly-terminated synthesis: {e}")
        return
    print(lad.describe())
    if spec.is_band:
        f1, f2 = spec.cutoff_hz, spec.cutoff2_hz
        f = np.geomspace(f1 / 100, f2 * 100, 2000)
        err = lad.verify(f)
        edge = lad.transfer_db(np.array([f1, f2]))
        omega = ("Omega = (f^2-f0^2)/(B*f)" if spec.ftype is FilterType.BANDPASS
                 else "Omega = B*f/(f0^2-f^2)")
        if approx == "chebyshev1":
            if side == "current":
                print(f"  verified: ABCD re-analysis matches the "
                      f"Chebyshev-I band transimpedance |Z_t|^2 = "
                      f"r0^2/(1+eps^2·T_N(Omega)^2) with {omega} to "
                      f"{err:.1e} dB-ohm over f1/100..f2*100 (band edges: "
                      f"{edge[0]:.3f} / {edge[1]:.3f} dB-ohm = "
                      f"20·log10(r0) − {spec.rp_db:g})")
            else:
                print(f"  verified: ABCD re-analysis matches the "
                      f"Chebyshev-I band target 1/(1+eps^2·T_N(Omega)^2) "
                      f"with {omega} to {err:.1e} dB over f1/100..f2*100 "
                      f"(band edges: {edge[0]:.3f} / {edge[1]:.3f} dB = "
                      f"−{spec.rp_db:g})")
        elif approx == "butterworth" and side == "current":
            print(f"  verified: ABCD re-analysis matches the Butterworth "
                  f"band transimpedance |Z_t|^2 = r0^2/(1+|Omega|^2N) with "
                  f"{omega} to {err:.1e} dB-ohm over f1/100..f2*100 (band "
                  f"edges: {edge[0]:.3f} / {edge[1]:.3f} dB-ohm)")
        elif approx == "butterworth":
            print(f"  verified: ABCD re-analysis matches the Butterworth "
                  f"band target |H|^2 = 1/(1+|Omega|^2N) with {omega} to "
                  f"{err:.1e} dB over f1/100..f2*100 (band edges: "
                  f"{edge[0]:.3f} / {edge[1]:.3f} dB)")
        else:
            fam = _family_label(approx, rp)
            if side == "current":
                print(f"  verified: ABCD re-analysis matches the "
                      f"{fam} band transimpedance |Z_t|^2 = "
                      f"r0^2/|P(j·Omega)|^2 (P the {fam} spectral factor, "
                      f"root-product evaluation) with {omega} to "
                      f"{err:.1e} dB-ohm over f1/100..f2*100 (band edges: "
                      f"{edge[0]:.3f} / {edge[1]:.3f} dB-ohm)")
            else:
                print(f"  verified: ABCD re-analysis matches the "
                      f"{fam} band target |H|^2 = 1/|P(j·Omega)|^2 (P the "
                      f"{fam} spectral factor, root-product evaluation) "
                      f"with {omega} to {err:.1e} dB over f1/100..f2*100 "
                      f"(band edges: {edge[0]:.3f} / {edge[1]:.3f} dB)")
    else:
        f = np.logspace(np.log10(spec.cutoff_hz / 100),
                        np.log10(spec.cutoff_hz * 100), 2000)
        err = lad.verify(f)
        at_fc = lad.transfer_db(np.array([spec.cutoff_hz]))[0]
        if approx == "chebyshev1":
            tn = ("T_N(f/fc)" if spec.ftype is FilterType.LOWPASS
                  else "T_N(fc/f)")
            if side == "current":
                print(f"  verified: ABCD re-analysis matches the "
                      f"Chebyshev-I transimpedance |Z_t|^2 = "
                      f"r0^2/(1+eps^2·{tn}^2) to {err:.1e} dB-ohm over "
                      f"four decades (|Z_t(fc)| = {at_fc:.3f} dB-ohm = "
                      f"20·log10(r0) − {spec.rp_db:g})")
            else:
                print(f"  verified: ABCD re-analysis matches the "
                      f"Chebyshev-I target 1/(1+eps^2·{tn}^2) to "
                      f"{err:.1e} dB over four decades (|H(fc)| = "
                      f"{at_fc:.3f} dB = −{spec.rp_db:g} at the band "
                      f"edge)")
        elif approx == "butterworth" and side == "current":
            x = ("f/fc" if spec.ftype is FilterType.LOWPASS else "fc/f")
            print(f"  verified: ABCD re-analysis matches the Butterworth "
                  f"transimpedance |Z_t|^2 = r0^2/(1+({x})^2N) target to "
                  f"{err:.1e} dB-ohm over four decades "
                  f"(|Z_t(fc)| = {at_fc:.3f} dB-ohm = 20·log10(r0) − 3.010)")
        elif approx == "butterworth":
            x = ("f/fc" if spec.ftype is FilterType.LOWPASS else "fc/f")
            print(f"  verified: ABCD re-analysis matches the Butterworth "
                  f"|H|^2 = 1/(1+({x})^2N) target to {err:.1e} dB over four "
                  f"decades (|H(fc)| = {at_fc:.3f} dB)")
        else:
            fam = _family_label(approx, rp)
            x = ("f/fc" if spec.ftype is FilterType.LOWPASS else "fc/f")
            if side == "current":
                print(f"  verified: ABCD re-analysis matches the "
                      f"{fam} transimpedance |Z_t|^2 = "
                      f"r0^2/|P(j·{x})|^2 (P the {fam} spectral factor, "
                      f"root-product evaluation) to {err:.1e} dB-ohm over "
                      f"four decades (|Z_t(fc)| = {at_fc:.3f} dB-ohm)")
            else:
                print(f"  verified: ABCD re-analysis matches the "
                      f"{fam} target |H|^2 = 1/|P(j·{x})|^2 (P the {fam} "
                      f"spectral factor, root-product evaluation) to "
                      f"{err:.1e} dB over four decades (|H(fc)| = "
                      f"{at_fc:.3f} dB)")


def _print_lc(spec: FilterSpec, r0: float, q: float | None = None,
              eseries: str | None = None, mc: int | None = None,
              mc_tol: float = 5.0, mc_seed: int | None = None,
              s2p: str | None = None, spice: str | None = None,
              st: str | None = None, q_cap: float | None = None,
              q_const: bool = False, topology: str | None = None,
              coupled: str | None = None, target_l: float | None = None,
              end_coupled: bool = False, swap_end_lc: bool = False,
              balanced: bool = False, dcr_ohm: float = 0.0,
              srf_hz: float | None = None, esl_h: float = 0.0,
              zero_order_raw: str | None = None,
              sequence_zeros: bool = False, fit: bool = False,
              fit_c: str | None = None,
              lc_split: str | None = None,
              lc_norton: str | None = None,
              lc_pi_to_t: int | None = None,
              lc_t_to_pi: int | None = None,
              r_load: float | None = None,
              eseries_l: str | None = None,
              eseries_c: str | None = None) -> None:
    """Print a passive LC ladder (Butterworth / Chebyshev I / Bessel / Gaussian /
    Legendre / Elliptic / Chebyshev II, LP/HP/BP/BS, classical / coupled-resonator /
    equal-inductor / balanced differential), self-verified by ABCD re-analysis."""
    from .lc_coupled import (
        ALLPOLE_APPROXIMATIONS,
        allpole_lc_ladder,
        coupled_series_c_bandpass,
        coupled_shunt_c_bandpass,
        equal_inductors_bandpass,
        to_balanced_ladder,
    )
    if spec.asymmetric:
        print("  LC ladder: frequency-asymmetrical bandpass (LP·HP cascade) "
              "has no LC chain synthesis in FilterBench (asymmetrical LC "
              "designs require parametric / Tx-line synthesis, which is "
              "out of scope); the cascade is an active / digital "
              "construction.  --lc applies to frequency-symmetric designs only.")
        return
    if st is not None:
        _print_st_lc(spec, r0, st)
        return

    topo_eff = topology if topology is not None else "t"
    unequal_req = r_load is not None and abs(float(r_load) - float(r0)) > 1e-12 * max(float(r0), float(r_load))
    if coupled is not None:
        if spec.ftype is not FilterType.BANDPASS or spec.cutoff2_hz is None:
            raise ValueError("--lc-coupled applies to bandpass filters (--type bandpass --cutoff2 ...) only.")
        if spec.approx not in ALLPOLE_APPROXIMATIONS:
            raise ValueError(
                f"--lc-coupled supports all-pole families (Butterworth, Chebyshev-I, "
                f"Bessel, Gaussian, Legendre); got {spec.approx.value!r}."
            )
        f1, f2 = spec.cutoff_hz, spec.cutoff2_hz
        f = np.logspace(np.log10(f1 / 100), np.log10(f2 * 100), 3000)
        if coupled == "shunt-c":
            res = coupled_shunt_c_bandpass(
                spec.approx, spec.order, r0, f1, f2,
                r_load=r_load, rp_db=spec.rp_db, target_l_h=target_l,
                end_coupled=end_coupled, swap_end_lc=swap_end_lc, balanced=balanced,
            )
        elif coupled == "series-c":
            res = coupled_series_c_bandpass(
                spec.approx, spec.order, r0, f1, f2,
                r_load=r_load, rp_db=spec.rp_db, target_l_h=target_l,
                end_coupled=end_coupled, swap_end_lc=swap_end_lc, balanced=balanced,
            )
        else:
            res = equal_inductors_bandpass(
                spec.approx, spec.order, r0, f1, f2,
                r_load=r_load, rp_db=spec.rp_db, balanced=balanced,
            )
        lad = res.ladder
        print(res.describe(approx=spec.approx.value.title()))
        if coupled == "equal-l" and balanced:
            from .schematic import format_si
            l_full = format_si(res.resonator_l_h, "H", 3)
            l_half = format_si(0.5 * res.resonator_l_h, "H", 3)
            print(
                f"  Equal-Inductor Norton BP: {l_full} shunt coils; "
                f"{l_half} per rail in series arm ({l_full} total)"
            )
            print(f"  common inductor L = {res.resonator_l_h:.6g} H "
                  f"(natural L = {res.natural_l_h:.6g} H)")
        else:
            print(f"  common inductor L = {res.resonator_l_h:.6g} H "
                  f"(natural L = {res.natural_l_h:.6g} H)")
        if res.max_error_db is not None:
            if res.coupling_kind == "equal_l":
                print(f"  verified: exact Norton identity matches classical BP to {res.max_error_db:.2e} dB")
            else:
                print(
                    f"  verified: exact wideband Darlington + T-Norton synthesis "
                    f"matches target passband to {res.max_error_db:.2e} dB"
                )
    elif spec.is_band:
        from .lc_band import (butterworth_bandpass, butterworth_bandstop,
                              chebyshev_bandpass, chebyshev_bandstop,
                              verify_band)
        f1, f2 = spec.cutoff_hz, spec.cutoff2_hz
        f = np.logspace(np.log10(f1 / 100), np.log10(f2 * 100), 3000)
        if spec.approx is Approximation.CHEBYSHEV1:
            if r_load is not None:
                lad = allpole_lc_ladder(
                    spec.approx, spec.ftype, spec.order, r0, f1,
                    r_load=r_load, cutoff2_hz=f2, rp_db=spec.rp_db,
                    topology=topo_eff, balanced=balanced,
                )
            else:
                ctor = (chebyshev_bandpass if spec.ftype is FilterType.BANDPASS
                        else chebyshev_bandstop)
                lad = to_balanced_ladder(ctor(spec.order, r0, spec.rp_db, f1, f2, topology=topo_eff), balanced)
            print(lad.describe(approx="Chebyshev"))
            err = verify_band(lad, f, "chebyshev1", spec.rp_db, tol_db=1e-4 if r_load is not None else 1e-8)
            print(f"  verified: ABCD re-analysis matches the Chebyshev band "
                  f"spec 1/(1+eps^2·C_N^2(Omega)) to {err:.1e} dB")
            if spec.order % 2 == 0 and r_load is None:
                print(f"  note: even prototype order — the equiripple response "
                      f"has its passband minimum at Omega=0, which the mapping "
                      f"sends to the band center: G_T(f0) = -{spec.rp_db:g} dB "
                      f"requires R_L = {lad.r_load:.6g} Ω (not R_S = {r0:g} Ω); "
                      f"see the lc_band docstring.")
        elif spec.approx is Approximation.BUTTERWORTH:
            if unequal_req:
                lad = allpole_lc_ladder(
                    spec.approx, spec.ftype, spec.order, r0, f1,
                    r_load=r_load, cutoff2_hz=f2, topology=topo_eff, balanced=balanced,
                )
            else:
                ctor = (butterworth_bandpass if spec.ftype is FilterType.BANDPASS
                        else butterworth_bandstop)
                lad = to_balanced_ladder(ctor(spec.order, r0, f1, f2, topology=topo_eff), balanced)
            print(lad.describe())
            err = verify_band(lad, f, "butterworth", tol_db=1e-4 if unequal_req else 1e-8)
            print(f"  verified: ABCD re-analysis matches the Butterworth band "
                  f"spec 1/(1+|Omega|^2N) to {err:.1e} dB (band edges at "
                  f"-3.01 dB)")
        elif spec.approx in (Approximation.BESSEL, Approximation.GAUSSIAN, Approximation.LEGENDRE):
            lad = allpole_lc_ladder(
                spec.approx, spec.ftype, spec.order, r0, f1, r_load=r_load, cutoff2_hz=f2,
                topology=topo_eff, balanced=balanced,
            )
            print(lad.describe(approx=spec.approx.value.title()))
            print(f"  verified: Darlington spectral factorization + Cauer-I {spec.approx.value} band ladder")
        else:
            sb_topo = topology if topology is not None else "pi"
            result = _stopband_band_lc(spec, r0, topology=sb_topo, r_load=r_load, balanced=balanced)
            if result is None:
                return
            lad, f = result
    elif spec.approx is Approximation.CHEBYSHEV1:
        from .lc_chebyshev import (chebyshev_highpass, chebyshev_lowpass,
                                   verify_chebyshev)
        f = np.logspace(np.log10(spec.cutoff_hz / 100),
                        np.log10(spec.cutoff_hz * 100), 2000)
        if r_load is not None:
            lad = allpole_lc_ladder(
                spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                r_load=r_load, rp_db=spec.rp_db, topology=topo_eff, balanced=balanced,
            )
            print(lad.describe(approx="Chebyshev"))
            print(f"  verified: unequal-termination Darlington Chebyshev-I LC ladder "
                  f"(R_S = {lad.r_source:g} Ω, R_L = {lad.r_load:g} Ω)")
        else:
            if spec.ftype is FilterType.LOWPASS:
                lad = to_balanced_ladder(chebyshev_lowpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, topology=topo_eff), balanced)
            elif spec.ftype is FilterType.HIGHPASS:
                lad = to_balanced_ladder(chebyshev_highpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, topology=topo_eff), balanced)
            else:
                print("  LC ladder: cannot get here (band specs took the branch "
                      "above)")
                return
            print(lad.describe(approx="Chebyshev"))
            err = verify_chebyshev(lad, f, spec.rp_db)
            print(f"  verified: ABCD re-analysis matches the Chebyshev spec "
                  f"1/(1+eps^2·C_N^2) to {err:.1e} dB")
            if spec.order % 2 == 0:
                print(f"  note: even order — the equiripple response has its "
                      f"passband minimum at DC, which a lossless ladder can only "
                      f"deliver with R_L = {lad.r_load:.6g} Ω "
                      f"(not R_S = {r0:g} Ω); see the synthesis docstring.")
    elif spec.approx is Approximation.BUTTERWORTH:
        from .lc import lc_highpass, lc_lowpass, verify_butterworth
        f = np.logspace(np.log10(spec.cutoff_hz / 100),
                        np.log10(spec.cutoff_hz * 100), 2000)
        if unequal_req:
            lad = allpole_lc_ladder(
                spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                r_load=r_load, topology=topo_eff, balanced=balanced,
            )
            print(lad.describe())
            print(f"  verified: unequal-termination Darlington Butterworth LC ladder "
                  f"(R_S = {lad.r_source:g} Ω, R_L = {lad.r_load:g} Ω)")
        else:
            if spec.ftype is FilterType.LOWPASS:
                lad = to_balanced_ladder(lc_lowpass(spec.order, r0, spec.cutoff_hz, topology=topo_eff), balanced)
            elif spec.ftype is FilterType.HIGHPASS:
                lad = to_balanced_ladder(lc_highpass(spec.order, r0, spec.cutoff_hz, topology=topo_eff), balanced)
            else:
                print("  LC ladder: cannot get here (band specs took the branch "
                      "above)")
                return
            print(lad.describe())
            err = verify_butterworth(lad, f)
            print(f"  verified: ABCD re-analysis matches Butterworth G_T to "
                  f"{err:.1e} dB (G_T(fc) = -3.01 dB)")
    elif spec.approx in (Approximation.BESSEL, Approximation.GAUSSIAN, Approximation.LEGENDRE):
        f = np.logspace(np.log10(spec.cutoff_hz / 100),
                        np.log10(spec.cutoff_hz * 100), 2000)
        lad = allpole_lc_ladder(
            spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
            r_load=r_load, topology=topo_eff, balanced=balanced,
        )
        print(lad.describe(approx=spec.approx.value.title()))
        print(f"  verified: Darlington spectral factorization + Cauer-I {spec.approx.value} LC ladder")
    else:
        z_ord = None
        if zero_order_raw:
            z_ord = tuple(int(tok.strip()) for tok in zero_order_raw.split(",") if tok.strip())
        sb_topo = topology if topology is not None else "pi"
        result = _stopband_lc(spec, r0, topology=sb_topo, zero_order=z_ord, r_load=r_load, balanced=balanced)
        if result is None:
            return
        lad, f = result

    if sequence_zeros and spec.approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2):
        from .lc_tuning import sequence_zeros_analyze
        sz_rep = sequence_zeros_analyze(
            spec.order, spec.approx.value, spec.ftype.value, r0, spec.cutoff_hz,
            r_load=r_load,
            cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
            rp_db=spec.rp_db, rs_db=spec.rs_db,
            topology=topology if topology is not None else "pi",
            balanced=balanced, q_coil=q, q_cap=q_cap, q_const=q_const,
            dcr_ohm=dcr_ohm, srf_hz=srf_hz, esl_h=esl_h,
        )
        print()
        print(sz_rep.describe())

    if lc_norton is not None or lc_pi_to_t is not None or lc_t_to_pi is not None or lc_split is not None:
        from .lc_transforms import norton_transform, pi_to_t, split_element, t_to_pi
        xf_approx = lad.approx or spec.approx.value.title()
        if lc_norton is not None:
            parts = [tok.strip() for tok in lc_norton.split(":")]
            if len(parts) not in (2, 3):
                raise ValueError("--lc-norton expects IDX:N or IDX:N:SIDE (load|source)")
            side_str = parts[2] if len(parts) == 3 else "load"
            nt = norton_transform(
                lad, int(parts[0]), float(parts[1]),
                side=side_str,
            )
            lad = nt.ladder
            print(f"\n  Norton transform applied (index={parts[0]}, n={parts[1]}, side={side_str}):")
            print(lad.describe(approx=xf_approx))
        if lc_pi_to_t is not None:
            lad = pi_to_t(lad, int(lc_pi_to_t))
            print(f"\n  Star-delta pi->T transform applied at index={lc_pi_to_t}:")
            print(lad.describe(approx=xf_approx))
        if lc_t_to_pi is not None:
            lad = t_to_pi(lad, int(lc_t_to_pi))
            print(f"\n  Star-delta T->pi transform applied at index={lc_t_to_pi}:")
            print(lad.describe(approx=xf_approx))
        if lc_split is not None:
            parts = [tok.strip() for tok in lc_split.split(":")]
            if len(parts) != 2:
                raise ValueError("--lc-split expects IDX:COUNT (e.g. 0:2)")
            lad = split_element(lad, int(parts[0]), int(parts[1]))
            print(f"\n  Element split applied (index={parts[0]}, count={parts[1]}):")
            print(lad.describe(approx=xf_approx))

    eff_eseries_l = eseries_l or eseries
    eff_eseries_c = eseries_c or eseries
    export_lad = lad
    if fit:
        from .lc_tuning import discrete_fit_optimize
        fit_rep = discrete_fit_optimize(
            lad,
            series_l=eff_eseries_l or "E12",
            series_c=fit_c or eseries_c,
            q_coil=q, q_cap=q_cap, q_const=q_const,
            dcr_ohm=dcr_ohm, srf_hz=srf_hz, esl_h=esl_h,
        )
        print()
        print(fit_rep.describe())
        export_lad = fit_rep.fitted_ladder
    else:
        if q is not None or q_cap is not None:
            _print_finite_q(lad, spec, q, f, q_cap=q_cap, freq_dependent=q_const)
            from .lc import with_component_q
            export_lad = with_component_q(export_lad, q_coil=q, q_cap=q_cap, freq_dependent=q_const)
        if dcr_ohm > 0.0 or srf_hz is not None or esl_h > 0.0:
            from .lc import with_parasitics
            export_lad = with_parasitics(export_lad, dcr_ohm=dcr_ohm, srf_hz=srf_hz, esl_h=esl_h)
            print(f"\n  parasitics applied: DCR={dcr_ohm:g} Ω, "
                  f"SRF={srf_hz if srf_hz is not None else 'inf'} Hz, ESL={esl_h:g} H")
            if srf_hz is not None:
                f_op_hi = float(spec.cutoff2_hz) if (spec.is_band and spec.cutoff2_hz) else float(spec.cutoff_hz)
                if srf_hz <= f_op_hi:
                    print(
                        f"  Warning: inductor SRF ({srf_hz:g} Hz) is below operating edge "
                        f"({f_op_hi:g} Hz) — inductors behave capacitively above SRF"
                    )
                elif srf_hz <= 1.5 * f_op_hi:
                    print(
                        f"  Warning: inductor SRF ({srf_hz:g} Hz) is close to operating edge "
                        f"({f_op_hi:g} Hz) — self-resonance will significantly shift response"
                    )
        if eff_eseries_l is not None or eff_eseries_c is not None:
            _print_eseries(lad, series_l=eff_eseries_l, series_c=eff_eseries_c)
    if mc is not None:
        _print_mc(export_lad, spec, mc, mc_tol, mc_seed)
    if s2p is not None or spice is not None:
        _print_exports(export_lad, spec, s2p, spice)


def _parse_notch_hz(raw: str | None) -> list[float] | None:
    """Parse ``--notch-hz 'F1,F2,...'`` (Hz, positive, finite).

    Returns None when the flag is absent; raises ValueError (the caller
    turns it into an exit-2 CLI error) on any malformed field.
    """
    if raw is None:
        return None
    out: list[float] = []
    for tok in raw.split(","):
        tok = tok.strip()
        if not tok:
            raise ValueError("--notch-hz has an empty field "
                             f"(got {raw!r})")
        try:
            f = float(tok)
        except ValueError:
            raise ValueError(
                f"--notch-hz field {tok!r} is not a number") from None
        if not (f > 0.0 and math.isfinite(f)):
            raise ValueError(
                f"--notch-hz frequencies must be positive and finite "
                f"(got {f} Hz)")
        out.append(f)
    if not out:
        raise ValueError("--notch-hz lists no frequencies")
    return out


def cmd_design(args: argparse.Namespace) -> int:
    raw_order = str(args.order).strip().lower()
    if raw_order == "auto":
        order = None
    else:
        try:
            order = int(raw_order)
        except ValueError:
            print(f"error: --order must be an integer or 'auto', got {args.order!r}",
                  file=sys.stderr)
            return 2
    try:
        order_hi = None if args.order_hi is None else int(args.order_hi)
    except ValueError:
        print(f"error: --order-hi must be an integer, got {args.order_hi!r}",
              file=sys.stderr)
        return 2
    if order_hi is not None and not args.asym:
        print("error: --order-hi requires --asym", file=sys.stderr)
        return 2
    try:
        notch_hz = _parse_notch_hz(args.notch_hz)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if notch_hz is not None:
        if not (args.components or args.spice is not None):
            print("error: --notch-hz places user notch stages in the active "
                  "cascade — use it together with --components or --spice",
                  file=sys.stderr)
            return 2
        if not (args.notch_q > 0.5 and math.isfinite(args.notch_q)):
            print(f"error: --notch-q must be > 0.5 (Sallen-Key limit; got "
                  f"{args.notch_q})", file=sys.stderr)
            return 2
    if not args.lc:
        orphan_lc = [flag for flag, on in (
            ("--r-load", args.r_load is not None),
            ("--lc-topology", args.lc_topology is not None),
            ("--lc-coupled", args.lc_coupled is not None),
            ("--lc-target-l", args.lc_target_l is not None),
            ("--lc-end-coupled", args.lc_end_coupled),
            ("--lc-swap-end-lc", args.lc_swap_end_lc),
            ("--lc-balanced", args.lc_balanced),
            ("--lc-q", args.lc_q is not None),
            ("--lc-q-cap", args.lc_q_cap is not None),
            ("--lc-q-const", args.lc_q_const),
            ("--lc-dcr", args.lc_dcr != 0.0),
            ("--lc-srf", args.lc_srf is not None),
            ("--lc-esl", args.lc_esl != 0.0),
            ("--lc-zero-order", args.lc_zero_order is not None),
            ("--lc-sequence-zeros", args.lc_sequence_zeros),
            ("--lc-eseries", args.lc_eseries is not None),
            ("--lc-eseries-l", args.lc_eseries_l is not None),
            ("--lc-eseries-c", args.lc_eseries_c is not None),
            ("--lc-fit", args.lc_fit),
            ("--lc-fit-c", args.lc_fit_c is not None),
            ("--lc-split", args.lc_split is not None),
            ("--lc-norton", args.lc_norton is not None),
            ("--lc-pi-to-t", args.lc_pi_to_t is not None),
            ("--lc-t-to-pi", args.lc_t_to_pi is not None),
            ("--lc-mc", args.lc_mc is not None),
            ("--lc-s2p", args.lc_s2p is not None),
            ("--lc-spice", args.lc_spice is not None),
        ) if on]
        if orphan_lc:
            print("error: " + ", ".join(orphan_lc) + " require --lc",
                  file=sys.stderr)
            return 2
    if not (args.components or args.spice is not None):
        orphan_act = [flag for flag, on in (
            ("--active-topo", args.active_topo != "auto"),
            ("--active-eseries-r", args.active_eseries_r is not None),
            ("--active-eseries-c", args.active_eseries_c is not None),
        ) if on]
        if orphan_act:
            print("error: " + ", ".join(orphan_act) + " require --components or --spice",
                  file=sys.stderr)
            return 2
    if args.r_load is not None and not (math.isfinite(args.r_load) and args.r_load > 0.0):
        print(f"error: --r-load must be positive and finite (got {args.r_load!r})",
              file=sys.stderr)
        return 2
    if not (math.isfinite(args.lc_dcr) and args.lc_dcr >= 0.0):
        print(f"error: --lc-dcr must be finite and non-negative (got {args.lc_dcr!r})",
              file=sys.stderr)
        return 2
    if args.lc_srf is not None and not (math.isfinite(args.lc_srf) and args.lc_srf > 0.0):
        print(f"error: --lc-srf must be positive and finite (got {args.lc_srf!r})",
              file=sys.stderr)
        return 2
    if not (math.isfinite(args.lc_esl) and args.lc_esl >= 0.0):
        print(f"error: --lc-esl must be finite and non-negative (got {args.lc_esl!r})",
              file=sys.stderr)
        return 2
    if args.st is not None:
        if not args.lc:
            print("error: --st selects the LC ladder's terminations — use "
                  "it together with --lc", file=sys.stderr)
            return 2
        if args.r_load is not None:
            print("error: --r-load applies to doubly-terminated LC ladders, not --st",
                  file=sys.stderr)
            return 2
        blocked = [flag for flag, on in (
            ("--lc-coupled", args.lc_coupled is not None),
            ("--lc-balanced", args.lc_balanced),
            ("--lc-q", args.lc_q is not None),
            ("--lc-q-cap", args.lc_q_cap is not None),
            ("--lc-dcr", args.lc_dcr != 0.0),
            ("--lc-srf", args.lc_srf is not None),
            ("--lc-esl", args.lc_esl != 0.0),
            ("--lc-eseries", args.lc_eseries is not None),
            ("--lc-eseries-l", args.lc_eseries_l is not None),
            ("--lc-eseries-c", args.lc_eseries_c is not None),
            ("--lc-fit", args.lc_fit),
            ("--lc-fit-c", args.lc_fit_c is not None),
            ("--lc-zero-order", args.lc_zero_order is not None),
            ("--lc-sequence-zeros", args.lc_sequence_zeros),
            ("--lc-split", args.lc_split is not None),
            ("--lc-norton", args.lc_norton is not None),
            ("--lc-pi-to-t", args.lc_pi_to_t is not None),
            ("--lc-t-to-pi", args.lc_t_to_pi is not None),
            ("--lc-mc", args.lc_mc is not None),
            ("--lc-s2p", args.lc_s2p is not None),
            ("--lc-spice", args.lc_spice is not None),
        ) if on]
        if blocked:
            metric = ("|Z_t| = |V_out/I_src| (dB-ohm)"
                      if args.st == "current" else "|H| = |V_out/V_src|")
            print("error: " + ", ".join(blocked) + " analyze transducer "
                  "gain / S-parameters, which are not defined for "
                  "singly-terminated ladders (no finite matched reference "
                  "impedance at the open/shorted port); the verified metric "
                  f"is {metric}.  ST variants of those tools "
                  "are roadmap.", file=sys.stderr)
            return 2
    if args.spice is not None:
        blocked = [flag for flag, on in (("--lc", args.lc),
                                         ("--st", args.st is not None))
                   if on]
        if blocked:
            print("error: " + " and ".join(blocked) + " select the passive "
                  "LC ladder path; --spice exports the active op-amp cascade "
                  "(the --components machinery) — pick one export path",
                  file=sys.stderr)
            return 2
    try:
        spec = FilterSpec(
            approx=Approximation(args.approx),
            ftype=FilterType(args.type),
            order=order,
            cutoff_hz=args.cutoff,
            cutoff2_hz=args.cutoff2,
            rp_db=args.rp,
            rs_db=args.rs,
            fstop_hz=args.fstop,
            asymmetric=args.asym,
            order_hi=order_hi,
        )
    except (ValueError, NotImplementedError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if order is None:
        # Resolve the auto order once, here at the CLI layer (the core never
        # mutates the spec).  auto_order returns the *prototype* order — for
        # band filters that is exactly what the LC band constructors want;
        # the realized order (2x for bands) is reported on the Prototype.
        from .core.autoorder import auto_order
        try:
            spec.order = auto_order(spec)
        except (NotImplementedError, MaxOrderError, ValueError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if args.st is not None:
        # family validation + every family's measured ceiling (even-order
        # Chebyshev-I — the DC theorem; the Bessel/Gaussian/Legendre Cauer
        # walls; the core Legendre branch-cut regime) surfaces as a clean
        # CLI error here too, with the full theorem text (LP/HP/bands
        # alike — for band specs spec.order is the PROTOTYPE order, the
        # family argument).  rp_db is Chebyshev's ripple only: the spec's
        # default 0.5 is meaningless for the other families, so it is
        # passed only where it applies.
        from .singly_terminated import _check_st_family
        approx = spec.approx.value  # str Enum — gated to the ST families
        try:
            _check_st_family(approx, spec.order,
                             spec.rp_db if approx == "chebyshev1" else None)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    try:
        proto = design_prototype(spec)
    except NotImplementedError as e:
        print(f"not implemented yet: {e}", file=sys.stderr)
        return 3
    except (MaxOrderError, OverflowError, ValueError, RuntimeError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    if notch_hz is not None:
        # User-placed transmission zeros: append each notch's pole pair
        # (at the notch frequency, pole Q = --notch-q) and its zero pair
        # to the prototype.  Keeping the prototype gain makes the extended
        # response exactly H_base(s) · Π (s²+ωz²)/(s²+(ωz/Q)s+ωz²) — a
        # unity-scaled notch factor per user frequency.  Everything
        # downstream (poles/zeros printout, transfer function, response,
        # components, exports) sees the extended design.
        try:
            poles = np.asarray(proto.poles, complex)
            zeros = np.asarray(proto.zeros, complex)
            for f in notch_hz:
                pz, zz = user_notch_pz(2.0 * math.pi * f, args.notch_q)
                poles = np.concatenate([poles, pz])
                zeros = np.concatenate([zeros, zz])
            proto = _dc_replace(proto, poles=poles, zeros=zeros)
            print("  user notches: "
                  + ", ".join(f"{f:g} Hz" for f in notch_hz)
                  + f" (pole Q = {args.notch_q:g}) — exact zeros added")
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    resp = analyze(proto)

    print(f"Design: {spec.describe()}")
    print(f"  order (realized): {len(proto.poles)}")
    print(f"  gain: {proto.gain:.6g}")
    print("  poles (rad/s):")
    # Print each conjugate pair once (upper-half-plane member + real poles).
    shown = [p for p in proto.poles if p.imag >= -1e-9 * max(1.0, abs(p.real))]
    for p in sorted(shown, key=lambda z: (round(abs(z.imag), 9), z.real)):
        if abs(p.imag) <= 1e-9 * max(1.0, abs(p.real)):
            print(f"    {p.real: .6g}")
        else:
            print(f"    {p.real: .6g} ± {abs(p.imag):.6g}j")
    if len(proto.zeros):
        print("  zeros (rad/s):")
        for z in sorted(proto.zeros, key=lambda z: (round(z.imag, 9), z.real)):
            print(f"    {z.real: .6g} {z.imag:+.6g}j")

    try:
        b, a = transfer_function(proto.zeros, proto.poles, proto.gain)
        print("  transfer function  H(s) = B(s)/A(s):")
        print(f"    B(s) = {format_poly(b)}")
        print(f"    A(s) = {format_poly(a)}")
    except PolynomialOverflowError as e:
        print(f"  transfer function: {e}")

    # A few useful readouts (exact single-point evaluation, not sweep interp).
    wc = spec.omega_c()
    if spec.ftype is FilterType.LOWPASS:
        m = analyze(proto, w=np.array([wc])).mag_db[0]
        print(f"  magnitude at cutoff: {m:.3f} dB")

    if args.components:
        _print_components(
            proto, args.cap,
            stage_topology=args.active_topo,
            eseries_r=args.active_eseries_r,
            eseries_c=args.active_eseries_c,
        )

    if args.spice is not None:
        rc = _export_active_spice(proto, args)
        if rc:
            return rc

    if args.lc:
        try:
            _print_lc(spec, args.r0, q=args.lc_q, eseries=args.lc_eseries,
                      mc=args.lc_mc, mc_tol=args.lc_mc_tol, mc_seed=args.lc_seed,
                      s2p=args.lc_s2p, spice=args.lc_spice, st=args.st,
                      q_cap=args.lc_q_cap, q_const=args.lc_q_const,
                      topology=args.lc_topology, coupled=args.lc_coupled,
                      target_l=args.lc_target_l, end_coupled=args.lc_end_coupled,
                      swap_end_lc=args.lc_swap_end_lc, balanced=args.lc_balanced,
                      dcr_ohm=args.lc_dcr, srf_hz=args.lc_srf, esl_h=args.lc_esl,
                      zero_order_raw=args.lc_zero_order,
                      sequence_zeros=args.lc_sequence_zeros,
                      fit=args.lc_fit, fit_c=args.lc_fit_c,
                      lc_split=args.lc_split, lc_norton=args.lc_norton,
                      lc_pi_to_t=args.lc_pi_to_t, lc_t_to_pi=args.lc_t_to_pi,
                      r_load=args.r_load,
                      eseries_l=args.lc_eseries_l,
                      eseries_c=args.lc_eseries_c)
        except (ValueError, RuntimeError, OSError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2

    if args.csv:
        try:
            resp.to_csv(args.csv)
            print(f"  wrote response CSV -> {args.csv}")
        except OSError as e:
            print(f"error: could not write CSV {args.csv}: {e}", file=sys.stderr)
            return 1

    if args.time:
        from .plotting import plot_time_response
        try:
            tr_s = step_response(proto)
            tr_i = impulse_response(proto)
            print("  " + analyze_ringing(tr_i).short_summary())
            fig = plot_time_response(
                tr_s, tr_i,
                title=f"{spec.describe()} — step / impulse",
                out_path=args.time)
        except (ValueError, PolynomialOverflowError, OSError) as e:
            print(f"error: time-domain plot failed: {e}", file=sys.stderr)
            return 2
        print(f"  wrote time-domain figure -> {args.time}")
        import matplotlib.pyplot as plt
        plt.close(fig)

    if args.plot and not args.no_plot_file:
        from .plotting import plot_design
        try:
            fig = plot_design(proto, resp, cutoff_hz=spec.cutoff_hz,
                              cutoff2_hz=spec.cutoff2_hz, out_path=args.plot)
        except (ValueError, OSError) as e:
            print(f"error: plot failed: {e}", file=sys.stderr)
            return 1
        print(f"  wrote figure -> {args.plot}")
        import matplotlib.pyplot as plt
        plt.close(fig)

    return 0


def _fmt_taps(h: np.ndarray) -> str:
    """Compact fixed-ish printing of FIR taps."""
    return ", ".join(f"{v:+.3e}" for v in h)


def cmd_fir(args: argparse.Namespace) -> int:
    from .digital import design_fir

    if args.beta is not None and args.window != "kaiser":
        print(
            f"error: --beta applies only to --window kaiser (got --window {args.window!r})",
            file=sys.stderr,
        )
        return 2
    try:
        dig = design_fir(
            numtaps=args.taps, cutoff_hz=args.cutoff, fs=args.fs,
            window=args.window, beta=args.beta,
            ftype=FilterType(args.type), cutoff2_hz=args.cutoff2,
            scale=not args.no_scale,
        )
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"Design: {dig.describe()}")
    m = dig.metrics()
    print(f"  group delay: {m['group_delay_samples']:g} samples "
          f"({m['group_delay_samples'] / args.fs * 1e3:.4f} ms, linear phase)")
    print("  taps:")
    print(f"    [{_fmt_taps(dig.taps)}]")
    # Quick spec readout: gain at DC / Nyquist and a far-out stopband level.
    nyq = args.fs / 2.0
    probe = [0.0]
    if args.type == "bandpass" and args.cutoff2 is not None:
        probe.append(0.5 * (args.cutoff + args.cutoff2))
    probe.append(nyq * 0.999)
    r = dig.response(np.array(probe))
    for f, g in zip(r.f_hz, r.mag_db):
        print(f"  |H({f:g} Hz)| = {g:.2f} dB")

    if args.csv:
        rr = dig.response()
        rr.to_csv(args.csv)
        print(f"  wrote response CSV -> {args.csv}")

    if args.time:
        from .plotting import plot_time_response
        tr_s = dig.time_response("step")
        tr_i = dig.time_response("impulse")
        print("  " + analyze_ringing(tr_i).short_summary())
        fig = plot_time_response(
            tr_s, tr_i,
            title=f"{dig.describe()} — step / impulse",
            out_path=args.time)
        print(f"  wrote time-domain figure -> {args.time}")
        import matplotlib.pyplot as plt
        plt.close(fig)

    if args.plot:
        from .plotting import plot_digital
        fig = plot_digital(dig, out_path=args.plot)
        print(f"  wrote figure -> {args.plot}")
        import matplotlib.pyplot as plt
        plt.close(fig)
    return 0


def cmd_iir(args: argparse.Namespace) -> int:
    from .digital import design_iir

    raw_order = str(args.order).strip().lower()
    if raw_order == "auto":
        order = None
    else:
        try:
            order = int(raw_order)
        except ValueError:
            print(f"error: --order must be an integer or 'auto', got {args.order!r}",
                  file=sys.stderr)
            return 2
    try:
        order_hi = None if args.order_hi is None else int(args.order_hi)
    except ValueError:
        print(f"error: --order-hi must be an integer, got {args.order_hi!r}",
              file=sys.stderr)
        return 2
    if order_hi is not None and not args.asym:
        print("error: --order-hi requires --asym", file=sys.stderr)
        return 2
    try:
        spec = FilterSpec(
            approx=Approximation(args.approx),
            ftype=FilterType(args.type),
            order=order,
            cutoff_hz=args.cutoff,
            cutoff2_hz=args.cutoff2,
            rp_db=args.rp,
            rs_db=args.rs,
            fstop_hz=args.fstop,
            asymmetric=args.asym,
            order_hi=order_hi,
        )
        dig = design_iir(spec, args.fs, method=args.method)
    except (ValueError, NotImplementedError, MaxOrderError, OverflowError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(f"Design: {dig.describe()}")
    m = dig.metrics()
    print(f"  sections: {m['sections']}, stable: "
          f"{m['poles_inside_unit_circle']}")
    print("  SOS (b0 b1 b2 / 1 a1 a2 per row):")
    for row in dig.sos:
        print("    " + "  ".join(f"{v: .6e}" for v in row))
    try:
        b, a = tf_from_sos(dig.sos)
        print("  overall H(z) in z⁻¹:")
        print(f"    B(z⁻¹) = {format_poly_zinv(b)}")
        print(f"    A(z⁻¹) = {format_poly_zinv(a)}")
    except PolynomialOverflowError as e:
        print(f"  overall H(z): {e}")
    # Exact -Rp / band-edge readout at the digital cutoff.
    r = dig.response(np.array([args.cutoff]))
    print(f"  |H({args.cutoff:g} Hz)| = {r.mag_db[0]:.3f} dB")
    anchor = dig.info.get("gain_anchor_hz")
    if anchor is not None:
        # matched-z: the digital gain equals the analog maximum at this
        # (analog) frequency — disclose where the anchor sits
        print(f"  matched-z gain anchor: analog max gain matched at "
              f"{anchor:.6g} Hz")

    if args.csv:
        rr = dig.response()
        rr.to_csv(args.csv)
        print(f"  wrote response CSV -> {args.csv}")

    if args.time:
        from .plotting import plot_time_response
        tr_s = dig.time_response("step")
        tr_i = dig.time_response("impulse")
        print("  " + analyze_ringing(tr_i).short_summary())
        fig = plot_time_response(
            tr_s, tr_i,
            title=f"{dig.describe()} — step / impulse",
            out_path=args.time)
        print(f"  wrote time-domain figure -> {args.time}")
        import matplotlib.pyplot as plt
        plt.close(fig)

    if args.plot:
        from .plotting import plot_digital
        fig = plot_digital(dig, out_path=args.plot)
        print(f"  wrote figure -> {args.plot}")
        import matplotlib.pyplot as plt
        plt.close(fig)
    return 0


def cmd_match(args: argparse.Namespace) -> int:
    from .matching import l_match, match_q_min, pi_match, t_match

    rs, rl, f0 = args.rs, args.rl, args.f0
    if not (math.isfinite(rs) and rs > 0 and math.isfinite(rl) and rl > 0 and math.isfinite(f0) and f0 > 0):
        print("error: --rs, --rl and --f0 must be positive and finite", file=sys.stderr)
        return 2
    w0 = 2.0 * np.pi * f0
    lowpass = not args.highpass
    topo = args.topology

    if topo == "l" and (args.q is not None or args.rv is not None):
        print("error: --q and --rv apply to --topology pi/t only (L-match has fixed Q_min)",
              file=sys.stderr)
        return 2
    try:
        if topo == "l":
            m = l_match(rs, rl, w0, lowpass=lowpass)
        elif topo == "pi":
            m = pi_match(rs, rl, w0, rv=args.rv, q=args.q, lowpass=lowpass)
        else:
            m = t_match(rs, rl, w0, rv=args.rv, q=args.q, lowpass=lowpass)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(m.describe())
    z = m.z_in(w0)
    resid = abs(z - rs)
    qmin = match_q_min(rs, rl)
    ratio = max(rs, rl) / min(rs, rl)
    print(f"  verified: Z_in(f0) = {z.real:.6f} {z.imag:+.1e}j Ω  "
          f"(target R_S = {rs:g} Ω),  |Z_in - R_S| = {resid:.2e}")
    print(f"  inherent L-match Q_min = sqrt(R_hi/R_lo - 1) = {qmin:.4f} "
          f"(R_hi:R_lo = {ratio:g}:1)")
    if topo == "l":
        print("  note: the 2-element L-match has no free Q; use --topology pi "
              "or t with --q/--rv to trade bandwidth for harmonic rejection.")
    else:
        print("  note: lossless + reciprocal, so the load port simultaneously "
              "sees R_L looking back (both ports matched).")
    if args.smith:
        f = np.logspace(np.log10(f0) - 1, np.log10(f0) + 1, 401)
        z_sweep = m.z_in(2.0 * np.pi * f)
        from .plotting import plot_smith_chart
        fig = plot_smith_chart(
            z_sweep, z0=rs, freqs=f, out_path=args.smith,
            title=(f"{topo.upper()}-match Z_in sweep, R_S = {rs:g} Ω "
                   f"(f0 = {f0:g} Hz at centre)"))
        import matplotlib.pyplot as _plt
        _plt.close(fig)
        print(f"  Smith chart of the Z_in(f) sweep (±1 decade, normalized to "
              f"R_S) written to {args.smith}")
    return 0


def cmd_s2p(args: argparse.Namespace) -> int:
    from .exports import interp_touchstone, read_touchstone

    try:
        data = read_touchstone(args.file)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(data.summary())
    s = data.s
    p = s.shape[1]
    if p == 2:
        rec = float(np.max(np.abs(s[:, 0, 1] - s[:, 1, 0])))
        svals = np.linalg.svd(s, compute_uv=False)
        max_sv2 = float(np.max(svals ** 2))
        col1_power = np.abs(s[:, 0, 0]) ** 2 + np.abs(s[:, 1, 0]) ** 2
        lossless_dev = float(np.max(np.abs(col1_power - 1.0)))
        passive = bool(max_sv2 <= 1.0 + 1e-9)
        print(f"  reciprocity: max |S12 - S21| = {rec:.3e}")
        print(f"  passivity:   max sigma_max(S)^2 = {max_sv2:.6f} "
              f"(max |S11|^2+|S21|^2 = {float(np.max(col1_power)):.6f})"
              f"  ({'passive' if passive else 'NON-passive'}, lossless deviation "
              f"{lossless_dev:.3e})")
    probe_f = data.f_hz[[0, len(data.f_hz) // 2, -1]]
    if args.at:
        try:
            probe_f = np.array([float(t) for t in args.at.split(",")])
        except ValueError:
            print("error: --at expects comma-separated numbers (Hz)",
                  file=sys.stderr)
            return 2
        try:
            probe = interp_touchstone(data, probe_f)
        except ValueError as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    else:
        probe = s[[0, len(s) // 2, -1]]
    if p == 2:
        print("  probe (f [Hz], S11 dB, S21 dB, S22 dB):")
    else:
        print("  probe (f [Hz], S11 dB):")
    for f_i, m in zip(probe_f, probe):
        row = f"    {f_i: .6g}  {20 * np.log10(max(abs(m[0, 0]), 1e-15)): .4f}"
        if p == 2:
            row += (f"  {20 * np.log10(max(abs(m[1, 0]), 1e-15)): .4f}"
                    f"  {20 * np.log10(max(abs(m[1, 1]), 1e-15)): .4f}")
        print(row)
    return 0


def cmd_allpass(args: argparse.Namespace) -> int:
    from .allpass import (allpass_1st, allpass_2nd, allpass_2nd_for_delay,
                          verify_allpass)

    f0 = args.f0
    if not (math.isfinite(f0) and f0 > 0):
        print("error: --f0 must be positive and finite", file=sys.stderr)
        return 2
    w0 = 2.0 * np.pi * f0

    try:
        if args.order == 1:
            if args.q is not None or args.delay is not None:
                print("error: --q/--delay apply to a 2nd-order section only",
                      file=sys.stderr)
                return 2
            sec = allpass_1st(w0)
        else:
            if (args.q is None) == (args.delay is None):
                print("error: a 2nd-order section needs exactly one of "
                      "--q or --delay", file=sys.stderr)
                return 2
            sec = (allpass_2nd_for_delay(w0, args.delay)
                   if args.delay is not None else allpass_2nd(w0, args.q))
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2

    print(sec.describe())
    print(f"  poles (rad/s): {np.array2string(sec.poles, precision=6)}")
    print(f"  zeros (rad/s): {np.array2string(sec.zeros, precision=6)}")
    w = np.logspace(np.log10(w0) - 3, np.log10(w0) + 3, 20001)
    dev = verify_allpass(sec, w)
    tau0 = sec.group_delay(np.array([w0]))[0]
    print(f"  verified: |H(jw)| = 1 to {dev:.1e} over 6 decades; "
          f"group delay tau(f0) = {tau0:.6e} s")
    if args.order == 1:
        print(f"  tau(0) = {sec.group_delay(np.array([0.0]))[0]:.6e} s "
              f"(= 2/w0);  tau(w) = 2·w0/(w^2 + w0^2)")
    else:
        print(f"  tau(w0) = 4·Q/w0 = {4 * sec.q / w0:.6e} s "
              "(design rule: Q = delay·w0/4)")
    print("  note: |H| = 1 everywhere — cascading with a filter shapes its "
          "group delay without touching magnitude (delay equalization).")
    return 0


def main(argv: list[str] | None = None) -> int:
    from .runtime import ensure_utf8_stdio

    ensure_utf8_stdio()
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "mcp":
        from .mcp_server import main as mcp_main

        return mcp_main(raw_argv[1:])
    args = _build_parser().parse_args(raw_argv)
    if args.cmd == "design":
        return cmd_design(args)
    if args.cmd == "fir":
        return cmd_fir(args)
    if args.cmd == "iir":
        return cmd_iir(args)
    if args.cmd == "match":
        return cmd_match(args)
    if args.cmd == "s2p":
        return cmd_s2p(args)
    if args.cmd == "allpass":
        return cmd_allpass(args)
    if args.cmd == "gui":
        try:
            from .ui import run
        except ModuleNotFoundError as e:
            print(f"error: GUI requires PySide6 ({e}). "
                  "Install with: pip install 'filterbench[gui]' or uv sync --group gui",
                  file=sys.stderr)
            return 1
        return run()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())