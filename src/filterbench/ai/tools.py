"""Headless FilterBench engineering tools for AI Copilot and MCP Server.

Pure headless module: zero PySide6 / matplotlib imports. Wraps FilterBench's
verified synthesis, ABCD/S-parameter analysis, ringing, Monte-Carlo, Discrete
Fit, Sequence Zeros, impedance matching, delay equalizer, and verified SPICE/
Touchstone export engines with structured JSON-safe outputs.
"""

from __future__ import annotations

import csv
import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np

from ..active_cascade import ACTIVE_TOPOLOGIES, active_cascade, user_notch_pz
from ..allpass import design_delay_equalizer
from ..core import (
    Approximation,
    FilterSpec,
    FilterType,
    analyze,
    analyze_ringing,
    auto_order,
    design_prototype,
    impulse_response,
    step_response,
)
from ..digital import DIGITAL_METHODS, WINDOWS, DigitalFilter, design_fir, design_iir
from ..eseries import round_active_cascade, round_ladder
from ..exports import write_active_spice, write_spice_netlist, write_touchstone_s2p
from ..lc import (
    LCLadder,
    ladder_gt_db,
    ladder_s_params,
    lc_highpass,
    lc_lowpass,
    with_component_q,
    with_parasitics,
)
from ..lc_band import (
    band_transform,
    butterworth_bandpass,
    butterworth_bandstop,
    chebyshev_bandpass,
    chebyshev_bandstop,
    stopband_band_ladder,
)
from ..lc_chebyshev import chebyshev_highpass, chebyshev_lowpass
from ..lc_coupled import (
    ALLPOLE_APPROXIMATIONS,
    allpole_lc_ladder,
    coupled_series_c_bandpass,
    coupled_shunt_c_bandpass,
    equal_inductors_bandpass,
    to_balanced_ladder,
)
from ..lc_elliptic import stopband_lc_ladder
from ..lc_tuning import discrete_fit_optimize, sequence_zeros_analyze
from ..matching import l_match, match_q_min, pi_match, t_match
from ..montecarlo import monte_carlo_gt, sensitivity
from ..presets import all_presets
from ..project import (
    FilterProject,
    default_params,
    default_project,
    load_project,
    save_project,
    validate_project_dict,
)
from ..singly_terminated import st_bandpass, st_bandstop, st_highpass, st_lowpass
from .config import sanitize_english_folder_segment

__all__ = [
    "REQUIRED_TOOL_NAMES",
    "EXTENDED_TOOL_NAMES",
    "ALL_TOOL_NAMES",
    "MUTATING_TOOL_NAMES",
    "OPENAI_TOOL_SCHEMAS",
    "fb_list_presets",
    "fb_inspect_project",
    "fb_design_analog",
    "fb_design_digital",
    "fb_load_preset",
    "fb_analyze_sweep",
    "fb_time_and_ringing",
    "fb_export_artifact",
    "fb_monte_carlo",
    "fb_discrete_fit",
    "fb_sequence_zeros",
    "fb_impedance_match",
    "fb_delay_equalizer",
    "dispatch_tool",
]

REQUIRED_TOOL_NAMES: tuple[str, ...] = (
    "fb_list_presets",
    "fb_inspect_project",
    "fb_design_analog",
    "fb_design_digital",
    "fb_load_preset",
    "fb_analyze_sweep",
    "fb_time_and_ringing",
    "fb_export_artifact",
)

EXTENDED_TOOL_NAMES: tuple[str, ...] = (
    "fb_monte_carlo",
    "fb_discrete_fit",
    "fb_sequence_zeros",
    "fb_impedance_match",
    "fb_delay_equalizer",
)

ALL_TOOL_NAMES: tuple[str, ...] = REQUIRED_TOOL_NAMES + EXTENDED_TOOL_NAMES

MUTATING_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "fb_design_analog",
        "fb_design_digital",
        "fb_load_preset",
        "fb_discrete_fit",
        "fb_sequence_zeros",
        "fb_export_artifact",
    }
)


# ---------------------------------------------------------------------------
# Internal synthesis helpers (mirrors main_window.py headless pipeline)
# ---------------------------------------------------------------------------


def _normalize_new_output_path(path: str | Path) -> Path:
    """Enforce English ASCII-only names on newly created folders (MCP & Copilot).

    Existing ancestor directories are never altered; only new directory segments
    that do not exist yet on disk (and non-ASCII filename stems) are converted
    to clean English ASCII slugs.
    """
    p = Path(path).expanduser()
    # Walk up to the deepest already-existing directory
    existing = p.parent
    new_dirs: list[str] = []
    while existing != existing.parent and not existing.exists():
        new_dirs.append(existing.name)
        existing = existing.parent
    new_dirs.reverse()
    cur = existing
    for seg in new_dirs:
        cur = cur / sanitize_english_folder_segment(seg)
    fname = p.name
    if fname and not fname.isascii():
        # Preserve compound suffixes such as ".fbench.json"
        if fname.lower().endswith(".fbench.json"):
            stem = fname[: -len(".fbench.json")]
            fname = f"{sanitize_english_folder_segment(stem)}.fbench.json"
        else:
            stem, suf = Path(fname).stem, Path(fname).suffix
            fname = f"{sanitize_english_folder_segment(stem)}{suf}"
    return cur / fname


def _parse_zero_order(raw: Any, order: int) -> tuple[int, ...] | None:
    if not raw:
        return None
    if isinstance(raw, (list, tuple)):
        vals = [int(x) for x in raw]
    else:
        parts = [p.strip() for p in str(raw).replace("(", "").replace(")", "").split(",") if p.strip()]
        if not parts:
            return None
        vals = [int(p) for p in parts]
    k = (order - 1) // 2
    if order % 2 == 1 and len(vals) == k and set(vals) == set(range(k)):
        return tuple(vals)
    return None


def _parse_notch_hz(raw: Any) -> list[float]:
    if not raw:
        return []
    if isinstance(raw, (list, tuple)):
        out = [float(x) for x in raw if float(x) > 0]
        return out
    parts = [p.strip() for p in str(raw).split(",") if p.strip()]
    out = []
    for p in parts:
        val = float(p)
        if math.isfinite(val) and val > 0:
            out.append(val)
    return out


def _spec_from_params(params: dict[str, Any]) -> FilterSpec:
    approx = Approximation(params["approx"])
    ftype = FilterType(params["ftype"])
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    cutoff = float(params["cutoff_hz"])
    cutoff2 = float(params["cutoff2_hz"]) if is_band else None
    order = int(params["order"])
    rp = float(params["rp_db"])
    rs = float(params["rs_db"])
    fstop = float(params["fstop_hz"]) if params.get("auto_order") else None
    asym = bool(params.get("asymmetric", False)) and ftype is FilterType.BANDPASS
    order_hi = int(params["order_hi"]) if asym else None

    if params.get("auto_order") and fstop is not None:
        probe_spec = FilterSpec(
            approx=approx,
            ftype=ftype,
            order=None,
            cutoff_hz=cutoff,
            cutoff2_hz=cutoff2,
            rp_db=rp,
            rs_db=rs,
            fstop_hz=fstop,
            asymmetric=asym,
            order_hi=order_hi,
        )
        raw_n = int(auto_order(probe_spec))
        mode = str(params.get("analog_mode") or "lc_pi")
        if (
            str(params.get("domain") or "analog") == "analog"
            and approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2)
            and mode in ("lc_pi", "lc_t")
        ):
            if raw_n < 3:
                raw_n = 3
            elif raw_n % 2 == 0:
                raw_n += 1
            if raw_n > 11:
                raise ValueError(
                    f"Auto-order N={raw_n} exceeds passive LC {approx.value} limit (odd N=3..11). "
                    "Use analog_mode='active' or relax Rs/fstop."
                )
        order = raw_n

    return FilterSpec(
        approx=approx,
        ftype=ftype,
        order=order,
        cutoff_hz=cutoff,
        cutoff2_hz=cutoff2,
        rp_db=rp,
        rs_db=rs,
        fstop_hz=fstop,
        asymmetric=asym,
        order_hi=order_hi,
    )


def _synthesize_from_params(params: dict[str, Any]) -> dict[str, Any]:
    """Synthesize a validated FilterProject params dict into core objects."""
    domain = str(params["domain"])
    if domain == "fir":
        ftype = FilterType(params["ftype"])
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
        df = design_fir(
            numtaps=int(params["fir_taps"]),
            cutoff_hz=float(params["cutoff_hz"]),
            fs=float(params["fs_hz"]),
            window=str(params["fir_window"]),
            beta=float(params["kaiser_beta"]) if params["fir_window"] == "kaiser" else None,
            ftype=ftype,
            cutoff2_hz=float(params["cutoff2_hz"]) if is_band else None,
            scale=True,
        )
        return {"domain": "fir", "digital": df}

    spec = _spec_from_params(params)

    if domain == "iir":
        df = design_iir(spec, fs=float(params["fs_hz"]), method=str(params["iir_method"]))
        return {"domain": "iir", "spec": spec, "digital": df}

    # Analog domain
    proto = design_prototype(spec)
    notch_list = _parse_notch_hz(params.get("notch_hz"))
    if notch_list and params.get("analog_mode") == "active":
        poles = np.asarray(proto.poles, dtype=complex)
        zeros = np.asarray(proto.zeros, dtype=complex)
        nq = float(params.get("notch_q", 5.0))
        for f_n in notch_list:
            pz, zz = user_notch_pz(2.0 * math.pi * f_n, nq)
            poles = np.concatenate([poles, pz])
            zeros = np.concatenate([zeros, zz])
        proto = dataclasses.replace(proto, zeros=zeros, poles=poles)

    mode = str(params["analog_mode"])
    r0 = float(params["r0"])
    r_load_linked = bool(params.get("r_load_linked", True))
    r_load_val = r0 if r_load_linked else float(params.get("r_load", r0))
    r_load_req = None if math.isclose(r_load_val, r0, rel_tol=1e-9) else r_load_val
    is_balanced = bool(params.get("balanced", False))

    result: dict[str, Any] = {
        "domain": "analog",
        "spec": spec,
        "proto": proto,
        "analog_mode": mode,
        "ideal_ladder": None,
        "real_ladder": None,
        "st_ladder": None,
        "active_cascade": None,
        "notes": [],
    }

    if mode == "active":
        cap_f = float(params.get("cap_nf", 10.0)) * 1e-9
        topo = str(params.get("active_stage_topo", "auto"))
        casc = active_cascade(proto.poles, proto.zeros, proto.gain, cap=cap_f, stage_topology=topo)
        ser_r = params.get("active_eseries_r")
        ser_c = params.get("active_eseries_c")
        if ser_r is not None or ser_c is not None:
            casc, rep = round_active_cascade(casc, series_r=ser_r, series_c=ser_c)
            result["notes"].append(f"Active E-series rounding: max Δ = {rep.max_abs_deviation_pct:.2f}%")
        result["active_cascade"] = casc
        return result

    if mode in ("st_load", "st_source", "st_current"):
        side = mode.removeprefix("st_")
        ap_name = spec.approx.value
        rp_arg = spec.rp_db if spec.approx is Approximation.CHEBYSHEV1 else None
        if spec.ftype is FilterType.LOWPASS:
            st_lad = st_lowpass(spec.order, r0, spec.cutoff_hz, side, approx=ap_name, rp_db=rp_arg)
        elif spec.ftype is FilterType.HIGHPASS:
            st_lad = st_highpass(spec.order, r0, spec.cutoff_hz, side, approx=ap_name, rp_db=rp_arg)
        elif spec.ftype is FilterType.BANDPASS:
            st_lad = st_bandpass(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, side, approx=ap_name, rp_db=rp_arg)
        else:
            st_lad = st_bandstop(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, side, approx=ap_name, rp_db=rp_arg)
        result["st_ladder"] = st_lad
        return result

    # Doubly-terminated passive LC modes
    topo = "t" if mode == "lc_t" else "pi"
    lad: LCLadder | None = None
    if mode in ("lc_coupled_shunt_c", "lc_coupled_series_c", "lc_equal_l"):
        if spec.ftype is not FilterType.BANDPASS or spec.cutoff2_hz is None:
            raise ValueError("Coupled-resonator and Equal-Inductor topologies apply to Bandpass filters only.")
        if spec.approx not in ALLPOLE_APPROXIMATIONS:
            raise ValueError(f"{spec.approx.value} does not support coupled-resonator / equal-inductor BP.")
        if mode == "lc_equal_l":
            res = equal_inductors_bandpass(
                spec.approx, spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz,
                r_load=r_load_req, rp_db=spec.rp_db, balanced=is_balanced,
            )
            lad = res.ladder
            result["notes"].append(f"Equal-L Norton BP: L={res.resonator_l_h:.4e} H, err={res.max_error_db:.2e} dB")
        else:
            end_c = bool(params.get("end_coupled", False))
            swap_lc = bool(params.get("swap_end_lc", False))
            use_auto_l = (not end_c) or bool(params.get("coupled_auto_l", True))
            target_l = None if use_auto_l else float(params.get("coupled_l_h", 10e-6))
            ctor = coupled_shunt_c_bandpass if mode == "lc_coupled_shunt_c" else coupled_series_c_bandpass
            res = ctor(
                spec.approx, spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz,
                r_load=r_load_req, rp_db=spec.rp_db, target_l_h=target_l,
                end_coupled=end_c, swap_end_lc=swap_lc, balanced=is_balanced,
            )
            lad = res.ladder
            result["notes"].append(f"Coupled BP: L={res.resonator_l_h:.4e} H")
    elif spec.approx is Approximation.BUTTERWORTH:
        if r_load_req is not None:
            lad = allpole_lc_ladder(
                spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                r_load=r_load_req, cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
                topology=topo, balanced=is_balanced,
            )
        elif spec.ftype is FilterType.LOWPASS:
            lad = lc_lowpass(spec.order, r0, spec.cutoff_hz, topology=topo)
        elif spec.ftype is FilterType.HIGHPASS:
            lad = lc_highpass(spec.order, r0, spec.cutoff_hz, topology=topo)
        elif spec.ftype is FilterType.BANDPASS:
            lad = butterworth_bandpass(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
        else:
            lad = butterworth_bandstop(spec.order, r0, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
    elif spec.approx is Approximation.CHEBYSHEV1:
        if r_load_req is not None:
            lad = allpole_lc_ladder(
                spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
                r_load=r_load_req, cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
                rp_db=spec.rp_db, topology=topo, balanced=is_balanced,
            )
        elif spec.ftype is FilterType.LOWPASS:
            lad = chebyshev_lowpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, topology=topo)
        elif spec.ftype is FilterType.HIGHPASS:
            lad = chebyshev_highpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, topology=topo)
        elif spec.ftype is FilterType.BANDPASS:
            lad = chebyshev_bandpass(spec.order, r0, spec.rp_db, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
        else:
            lad = chebyshev_bandstop(spec.order, r0, spec.rp_db, spec.cutoff_hz, spec.cutoff2_hz, topology=topo)
    elif spec.approx in (Approximation.ELLIPTIC, Approximation.CHEBYSHEV2):
        lib = "elliptic" if spec.approx is Approximation.ELLIPTIC else "chebyshev2"
        z_ord = _parse_zero_order(params.get("zero_order"), spec.order)
        if spec.is_band:
            if z_ord is not None:
                p_lad = stopband_lc_ladder(
                    spec.order, lib, "lowpass", r0, 1.0 / (2.0 * math.pi),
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
        else:
            lad = stopband_lc_ladder(
                spec.order, lib, spec.ftype.value, r0, spec.cutoff_hz,
                spec.rp_db, spec.rs_db, topology=topo, zero_order=z_ord,
                r_load=r_load_req,
            )
    elif spec.approx in (Approximation.BESSEL, Approximation.GAUSSIAN, Approximation.LEGENDRE):
        lad = allpole_lc_ladder(
            spec.approx, spec.ftype, spec.order, r0, spec.cutoff_hz,
            r_load=r_load_req, cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
            topology=topo, balanced=is_balanced,
        )

    if lad is not None:
        if is_balanced and not lad.balanced:
            lad = to_balanced_ladder(lad, True)
        result["ideal_ladder"] = lad
        real_lad = lad

        ser_l = params.get("eseries_l")
        ser_c = params.get("eseries_c")
        fitted_override = _apply_fitted_elements(real_lad, params.get("fitted_elements"))
        if fitted_override is not None:
            real_lad = fitted_override
            result["notes"].append(
                f"Discrete Fit overrides applied (L={ser_l or 'exact'}, C={ser_c or 'exact'})"
            )
        elif ser_l is not None or ser_c is not None:
            real_lad, rep = round_ladder(
                real_lad,
                series_l=ser_l or "exact",
                series_c=ser_c or "exact",
            )
            result["notes"].append(
                f"E-series snapping (L={ser_l or 'exact'}, C={ser_c or 'exact'}): "
                f"max Δ={rep.max_abs_deviation_pct:.2f}%, passband Δ={rep.passband_max_delta_db:.3f} dB"
            )

        q_coil = float(params["ql"]) if params.get("use_ql") else None
        q_cap = float(params["qc"]) if params.get("use_qc") else None
        if q_coil is not None or q_cap is not None:
            real_lad = with_component_q(
                real_lad,
                q_coil=q_coil,
                q_cap=q_cap,
                freq_dependent=bool(params.get("q_const", True)),
            )

        if params.get("use_parasitics"):
            dcr = float(params.get("dcr_ohm", 0.0))
            srf = float(params["srf_hz"]) if params.get("use_srf") else None
            esl = float(params["esl_h"]) if params.get("use_esl") else 0.0
            if dcr > 0.0 or srf is not None or esl > 0.0:
                real_lad = with_parasitics(real_lad, dcr_ohm=dcr, srf_hz=srf, esl_h=esl)

        result["real_ladder"] = real_lad

    return result


def _apply_fitted_elements(
    lad: LCLadder,
    fitted: Any,
) -> LCLadder | None:
    """Apply persisted Discrete Fit element overrides when kinds & length match."""
    if not isinstance(fitted, list) or len(fitted) != len(lad.elements):
        return None
    new_els = []
    for el, row in zip(lad.elements, fitted):
        if not isinstance(row, dict) or str(row.get("kind") or "") != el.kind:
            return None
        v1 = float(row["value"])
        v2 = float(row.get("value2", 0.0) or 0.0)
        new_els.append(dataclasses.replace(el, value=v1, value2=v2))
    return dataclasses.replace(lad, elements=new_els)


def _ladder_group_delay_s(f_grid: np.ndarray, s21: np.ndarray) -> np.ndarray:
    """Compute realized group delay -d(arg S21)/d(2*pi*f) directly from complex S21."""
    if len(f_grid) < 2:
        return np.zeros(len(f_grid), dtype=float)
    phase_rad = np.unwrap(np.angle(s21))
    with np.errstate(divide="ignore", invalid="ignore"):
        gd = -np.gradient(phase_rad, 2.0 * math.pi * f_grid)
    return np.where(np.isfinite(gd), gd, 0.0)


def _ladder_probe_gd_s(lad: LCLadder, f_hz: float) -> float:
    """Compute realized passive-LC group delay at a single probe frequency."""
    df_step = max(1e-9, abs(f_hz) * 1e-5)
    f_lo = max(1e-9, f_hz - df_step)
    f_hi = f_hz + df_step
    if f_hi <= f_lo:
        return 0.0
    _, s21 = ladder_s_params(lad, np.array([f_lo, f_hi], dtype=float))
    if abs(s21[0]) < 1e-15 or abs(s21[1]) < 1e-15:
        return 0.0
    dphi = float(np.angle(s21[1] * np.conj(s21[0])))
    return float(-dphi / (2.0 * math.pi * (f_hi - f_lo)))


def _digital_eval_complex(df: DigitalFilter, f_hz: np.ndarray) -> np.ndarray:
    """Evaluate complex frequency response H(e^{j*2*pi*f/fs}) for IIR or FIR."""
    w = 2.0 * np.pi * np.asarray(f_hz, dtype=float) / float(df.fs)
    z = np.exp(1j * w)
    if df.kind == "fir":
        taps = np.asarray(df.taps, dtype=float)
        # Horner / Vandermonde evaluation on short probe arrays avoids scipy import overhead
        k = np.arange(len(taps), dtype=float)
        return np.exp(-1j * np.outer(w, k)) @ taps
    h_eval = np.ones(len(z), dtype=complex)
    for row in np.atleast_2d(df.sos):
        b, a = row[0:3], row[3:6]
        h_eval *= (b[0] + b[1] * z ** -1 + b[2] * z ** -2) / (
            a[0] + a[1] * z ** -1 + a[2] * z ** -2
        )
    return h_eval


def _digital_probe_gd_s(df: DigitalFilter, f_hz: float) -> float:
    """Compute alias-free digital group delay (seconds) at a single probe frequency."""
    fs = float(df.fs)
    if df.kind == "fir" and df.taps is not None and len(df.taps) >= 1:
        taps = np.asarray(df.taps, dtype=float)
        if np.allclose(taps, taps[::-1], atol=1e-12, rtol=1e-9) or np.allclose(
            taps, -taps[::-1], atol=1e-12, rtol=1e-9
        ):
            return float((len(taps) - 1) / (2.0 * fs))
    nyq = 0.5 * fs
    df_step = min(max(1e-6 * fs, 1e-5 * abs(f_hz)), 1e-3 * fs)
    f_lo = max(0.0, f_hz - df_step)
    f_hi = min(nyq, f_hz + df_step)
    if f_hi <= f_lo:
        return 0.0
    h = _digital_eval_complex(df, np.array([f_lo, f_hi], dtype=float))
    if abs(h[0]) < 1e-15 or abs(h[1]) < 1e-15:
        return 0.0
    dphi = float(np.angle(h[1] * np.conj(h[0])))
    return float(-dphi / (2.0 * math.pi * (f_hi - f_lo)))


def _ladder_bom(lad: LCLadder) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for idx, el in enumerate(lad.elements, start=1):
        row: dict[str, Any] = {
            "index": idx,
            "kind": el.kind,
            "value": float(el.value),
        }
        if el.value2:
            row["value2"] = float(el.value2)
        if el.resonates_at_hz is not None:
            row["resonates_at_hz"] = float(el.resonates_at_hz)
        rows.append(row)
    return rows


def _default_freq_grid(params: dict[str, Any], n_points: int = 401) -> np.ndarray:
    domain = params["domain"]
    n = max(32, min(4001, int(n_points)))
    if domain in ("iir", "fir"):
        fs = float(params["fs_hz"])
        grid = np.linspace(max(1e-3, fs * 1e-4), fs * 0.499, n)
        if params["ftype"] in ("bandpass", "bandstop"):
            f1 = float(params["cutoff_hz"])
            f2 = float(params["cutoff2_hz"])
            f0 = math.sqrt(max(f1 * f2, 1e-12))
            extra = np.array([x for x in (f1, f0, f2) if 0.0 < x < fs * 0.5], dtype=float)
            if len(extra):
                grid = np.unique(np.concatenate([grid, extra]))
        return grid
    fc = float(params["cutoff_hz"])
    is_band = params["ftype"] in ("bandpass", "bandstop")
    extra_notches = (
        _parse_notch_hz(params.get("notch_hz"))
        if params.get("analog_mode") == "active"
        else []
    )
    if is_band:
        f1 = fc
        f2 = float(params["cutoff2_hz"])
        f0 = math.sqrt(max(f1 * f2, 1e-12))
        bw = max(f2 - f1, f0 * 1e-4)
        lo_skirt = max(1e-3, f1 - 0.5 * bw)
        hi_skirt = f2 + 0.5 * bw
        f_lo = max(1e-3, min(f1 / 5.0, lo_skirt * 0.5))
        f_hi = max(f2 * 5.0, hi_skirt * 2.0)
        n_band = max(81, n // 3)
        n_skirt = max(24, n // 6)
        n_stop = max(32, (n - n_band - 2 * n_skirt) // 2)
        zones = [
            np.geomspace(f_lo, max(f_lo * 1.01, lo_skirt), n_stop),
            np.linspace(lo_skirt, f1, n_skirt),
            np.linspace(f1, f2, n_band),
            np.linspace(f2, hi_skirt, n_skirt),
            np.geomspace(hi_skirt, max(hi_skirt * 1.01, f_hi), n_stop),
            np.array([f1, f0, f2], dtype=float),
        ]
        fstop = params.get("fstop_hz") if params.get("auto_order") else None
        if fstop is not None and float(fstop) > 0:
            fs_v = float(fstop)
            mirror = (f0 * f0) / fs_v
            zones.append(np.array([fs_v, mirror], dtype=float))
        if extra_notches:
            zones.append(np.array(extra_notches, dtype=float))
        return np.unique(np.concatenate(zones))
    grid = np.geomspace(max(1e-3, fc / 20.0), fc * 20.0, n)
    extras: list[float] = [fc]
    fstop = params.get("fstop_hz") if params.get("auto_order") else None
    if fstop is not None and float(fstop) > 0:
        extras.append(float(fstop))
    if extra_notches:
        extras.extend(extra_notches)
    return np.unique(np.concatenate([grid, np.array(extras, dtype=float)]))


def _augment_sweep_grid(
    f_grid: np.ndarray,
    params: dict[str, Any],
    probe_freqs_hz: list[float] | None = None,
) -> np.ndarray:
    """Inject exact critical band/cutoff/probe frequencies inside a custom sweep range.

    Prevents coarse log/linear user sweeps from straddling passband edges and
    reporting inconsistent ``edge_loss_db``, ``edge_f2_s21_db``, and probe S21.
    """
    if len(f_grid) == 0:
        return f_grid
    f_lo = float(f_grid[0])
    f_hi = float(f_grid[-1])
    zones: list[np.ndarray] = [f_grid]
    pts: list[float] = []

    fc = float(params.get("cutoff_hz") or 0.0)
    if f_lo <= fc <= f_hi:
        pts.append(fc)

    is_band = str(params.get("ftype") or "") in ("bandpass", "bandstop")
    if is_band and params.get("cutoff2_hz") is not None:
        f2 = float(params["cutoff2_hz"])
        f0 = math.sqrt(max(fc * f2, 1e-12))
        for x in (f2, f0):
            if f_lo <= x <= f_hi:
                pts.append(x)
        # Ensure dense sampling across the passband/stopband interior even on wide log sweeps
        pb_lo = max(f_lo, min(fc, f2))
        pb_hi = min(f_hi, max(fc, f2))
        if pb_hi > pb_lo:
            zones.append(np.linspace(pb_lo, pb_hi, 41))
        if params.get("auto_order") and params.get("fstop_hz"):
            fs_v = float(params["fstop_hz"])
            if fs_v > 0:
                mirror = (f0 * f0) / fs_v
                for x in (fs_v, mirror):
                    if f_lo <= x <= f_hi:
                        pts.append(x)
    elif params.get("auto_order") and params.get("fstop_hz"):
        fs_v = float(params["fstop_hz"])
        if f_lo <= fs_v <= f_hi:
            pts.append(fs_v)

    if params.get("analog_mode") == "active":
        for fn in _parse_notch_hz(params.get("notch_hz")):
            if f_lo <= fn <= f_hi:
                pts.append(fn)

    if probe_freqs_hz:
        for pf in probe_freqs_hz:
            try:
                fv = float(pf)
            except (TypeError, ValueError):
                continue
            if f_lo <= fv <= f_hi:
                pts.append(fv)

    if pts:
        zones.append(np.array(pts, dtype=float))
    return np.unique(np.concatenate(zones))


def _summarize_sweep(
    f_hz: np.ndarray,
    mag_db: np.ndarray,
    params: dict[str, Any],
    *,
    s11_db: np.ndarray | None = None,
    group_delay_s: np.ndarray | None = None,
) -> dict[str, Any]:
    fc = float(params["cutoff_hz"])
    ftype = str(params["ftype"])
    approx = str(params.get("approx") or "").lower()
    f2 = float(params["cutoff2_hz"]) if ftype in ("bandpass", "bandstop") else None
    use_auto_fstop = bool(params.get("auto_order"))
    fstop_raw = params.get("fstop_hz") if use_auto_fstop else None
    fstop_val = float(fstop_raw) if (fstop_raw is not None and float(fstop_raw) > 0) else None
    srf_raw = params.get("srf_hz") if params.get("use_srf") else None
    srf_val = float(srf_raw) if (srf_raw is not None and float(srf_raw) > 0) else None
    srf_cap = 0.8 * srf_val if srf_val is not None else None
    finite = np.isfinite(mag_db)

    # Chebyshev II uses cutoff_hz as the -Rs stopband edge, so locate the true -3 dB passband region
    # and apply the same interior passband margin as lc_tuning._passband_grid.
    is_cheb2 = approx == "chebyshev2" and str(params.get("domain") or "analog") != "fir"
    cheb2_3db_edges: list[float] | None = None

    if ftype == "lowpass":
        if is_cheb2:
            sb_mask = f_hz >= fc
            if srf_cap is not None and srf_cap > fc * 1.05:
                sb_mask = sb_mask & (f_hz <= srf_cap)
            pb_cand = (f_hz < fc) & finite & (mag_db >= -3.05)
            if np.any(pb_cand):
                pb_edge = float(np.max(f_hz[pb_cand]))
                cheb2_3db_edges = [pb_edge]
                inner = pb_cand & (f_hz <= pb_edge * 0.88)
                pb_mask = inner if np.any(inner) else pb_cand
            else:
                pb_mask = f_hz <= fc * 0.5
        else:
            pb_mask = f_hz <= fc * 0.98
            sb_edge = fstop_val if (fstop_val is not None and fstop_val > fc) else (fc * 2.0)
            sb_mask = f_hz >= sb_edge
            if srf_cap is not None and srf_cap > sb_edge * 1.05:
                sb_mask = sb_mask & (f_hz <= srf_cap)
    elif ftype == "highpass":
        if is_cheb2:
            sb_mask = f_hz <= fc
            pb_cand = (f_hz > fc) & finite & (mag_db >= -3.05)
            if np.any(pb_cand):
                pb_edge = float(np.min(f_hz[pb_cand]))
                cheb2_3db_edges = [pb_edge]
                inner = pb_cand & (f_hz >= pb_edge * 1.12)
                pb_mask = inner if np.any(inner) else pb_cand
            else:
                pb_mask = f_hz >= fc * 2.0
        else:
            pb_mask = f_hz >= fc * 1.02
            sb_edge = fstop_val if (fstop_val is not None and fstop_val < fc) else (fc * 0.5)
            sb_mask = f_hz <= sb_edge
    elif ftype == "bandpass" and f2 is not None:
        f0 = math.sqrt(max(fc * f2, 1e-12))
        if is_cheb2:
            hi_mask = f_hz >= f2
            if srf_cap is not None and srf_cap > f2 * 1.05:
                hi_mask = hi_mask & (f_hz <= srf_cap)
            sb_mask = (f_hz <= fc) | hi_mask
            pb_cand = (f_hz > fc) & (f_hz < f2) & finite & (mag_db >= -3.05)
            if np.any(pb_cand):
                pb_lo = float(np.min(f_hz[pb_cand]))
                pb_hi = float(np.max(f_hz[pb_cand]))
                cheb2_3db_edges = [pb_lo, pb_hi]
                bw_pb = pb_hi - pb_lo
                inner = pb_cand & (f_hz >= pb_lo + 0.08 * bw_pb) & (f_hz <= pb_hi - 0.08 * bw_pb)
                pb_mask = inner if np.any(inner) else pb_cand
            else:
                pb_mask = (f_hz >= f0 * 0.95) & (f_hz <= f0 * 1.05)
        else:
            pb_mask = (f_hz >= fc) & (f_hz <= f2)
            if fstop_val is not None and (fstop_val < fc or fstop_val > f2):
                mirror = (f0 * f0) / fstop_val
                f_lo_sb = min(fstop_val, mirror)
                f_hi_sb = max(fstop_val, mirror)
            else:
                f_lo_sb = fc * 0.6
                f_hi_sb = f2 * 1.6
            hi_mask = f_hz >= f_hi_sb
            if srf_cap is not None and srf_cap > f_hi_sb * 1.05:
                hi_mask = hi_mask & (f_hz <= srf_cap)
            sb_mask = (f_hz <= f_lo_sb) | hi_mask
    elif ftype == "bandstop" and f2 is not None:
        f0 = math.sqrt(max(fc * f2, 1e-12))
        bw = f2 - fc
        if is_cheb2:
            sb_cand = (f_hz >= fc) & (f_hz <= f2)
            sb_mask = sb_cand if np.any(sb_cand) else ((f_hz >= f0 - 0.15 * bw) & (f_hz <= f0 + 0.15 * bw))
            lo_cand = (f_hz < fc) & finite & (mag_db >= -3.05)
            hi_cand = (f_hz > f2) & finite & (mag_db >= -3.05)
            pb_parts = np.zeros_like(f_hz, dtype=bool)
            edges: list[float] = []
            if np.any(lo_cand):
                pb_lo = float(np.max(f_hz[lo_cand]))
                edges.append(pb_lo)
                lo_inner = lo_cand & (f_hz <= pb_lo * 0.90)
                pb_parts |= lo_inner if np.any(lo_inner) else lo_cand
            if np.any(hi_cand):
                pb_hi = float(np.min(f_hz[hi_cand]))
                edges.append(pb_hi)
                hi_inner = hi_cand & (f_hz >= pb_hi / 0.90)
                pb_parts |= hi_inner if np.any(hi_inner) else hi_cand
            if edges:
                cheb2_3db_edges = edges
            pb_mask = pb_parts if np.any(pb_parts) else ((f_hz <= fc * 0.85) | (f_hz >= f2 * 1.15))
        else:
            pb_mask = (f_hz <= fc * 0.85) | (f_hz >= f2 * 1.15)
            sb_mask = (f_hz >= f0 - 0.15 * bw) & (f_hz <= f0 + 0.15 * bw)
    else:
        pb_mask = np.ones_like(f_hz, dtype=bool)
        sb_mask = np.zeros_like(f_hz, dtype=bool)

    # Exclude user-placed in-band active notches from passband ripple / GD aggregates
    # and report their exact attenuation separately.
    user_notches = (
        _parse_notch_hz(params.get("notch_hz"))
        if params.get("analog_mode") == "active"
        else []
    )
    notch_q = max(0.25, float(params.get("notch_q", 5.0) or 5.0))
    if user_notches and len(f_hz):
        notch_excl = np.zeros_like(f_hz, dtype=bool)
        rel_hw = min(0.25, max(0.03, 2.0 / max(notch_q, 1.0)))
        for f_n in user_notches:
            notch_excl |= np.abs(f_hz - f_n) <= f_n * rel_hw
        cleaned_pb = pb_mask & ~notch_excl
        if np.any(cleaned_pb & finite):
            pb_mask = cleaned_pb

    pb_vals = mag_db[pb_mask & finite]
    sb_vals = mag_db[sb_mask & finite]

    metrics: dict[str, Any] = {
        "n_points": int(len(f_hz)),
        "f_start_hz": float(f_hz[0]),
        "f_stop_hz": float(f_hz[-1]),
    }
    if cheb2_3db_edges is not None:
        metrics["cheb2_3db_edge_hz"] = (
            round(cheb2_3db_edges[0], 4)
            if len(cheb2_3db_edges) == 1
            else [round(x, 4) for x in cheb2_3db_edges]
        )
    if len(pb_vals):
        metrics["passband_max_db"] = round(float(np.max(pb_vals)), 4)
        metrics["passband_min_db"] = round(float(np.min(pb_vals)), 4)
        metrics["passband_ripple_db"] = round(float(np.max(pb_vals) - np.min(pb_vals)), 4)
        metrics["edge_loss_db"] = round(float(-np.min(pb_vals)), 4)
    if user_notches and len(f_hz):
        notch_map: dict[str, float] = {}
        for f_n in user_notches:
            idx_n = int(np.argmin(np.abs(f_hz - f_n)))
            if finite[idx_n]:
                notch_map[f"{f_n:g}"] = round(float(mag_db[idx_n]), 2)
        if notch_map:
            metrics["user_notches_db"] = notch_map
    if ftype == "bandpass" and f2 is not None and len(f_hz):
        f0 = math.sqrt(max(fc * f2, 1e-12))
        idx_c = int(np.argmin(np.abs(f_hz - f0)))
        idx_1 = int(np.argmin(np.abs(f_hz - fc)))
        idx_2 = int(np.argmin(np.abs(f_hz - f2)))
        if finite[idx_c]:
            metrics["center_s21_db"] = round(float(mag_db[idx_c]), 4)
        if finite[idx_1]:
            metrics["edge_f1_s21_db"] = round(float(mag_db[idx_1]), 4)
        if finite[idx_2]:
            metrics["edge_f2_s21_db"] = round(float(mag_db[idx_2]), 4)
    if ftype == "bandstop" and f2 is not None and len(f_hz):
        f0 = math.sqrt(max(fc * f2, 1e-12))
        idx_c = int(np.argmin(np.abs(f_hz - f0)))
        if finite[idx_c]:
            metrics["notch_center_attenuation_db"] = round(float(-mag_db[idx_c]), 4)
        in_band = mag_db[(f_hz >= fc) & (f_hz <= f2) & finite]
        if len(in_band):
            metrics["notch_max_attenuation_db"] = round(float(-np.min(in_band)), 4)
    if len(sb_vals):
        metrics["stopband_max_db"] = round(float(np.max(sb_vals)), 4)
        metrics["stopband_min_attenuation_db"] = round(float(-np.max(sb_vals)), 4)
    if srf_cap is not None:
        hf_vals = mag_db[(f_hz > srf_cap) & finite]
        if len(hf_vals):
            metrics["srf_high_freq_max_db"] = round(float(np.max(hf_vals)), 4)
    if s11_db is not None:
        s11_pb = s11_db[pb_mask & np.isfinite(s11_db)]
        if len(s11_pb):
            worst_s11 = float(np.max(s11_pb))
            gamma = min(0.999999, 10.0 ** (worst_s11 / 20.0))
            metrics["worst_pb_s11_db"] = round(worst_s11, 3)
            metrics["worst_pb_vswr"] = round((1.0 + gamma) / (1.0 - gamma), 4)
    if group_delay_s is not None:
        gd_mask = pb_mask & np.isfinite(group_delay_s) & (np.abs(group_delay_s) < 1e3) & (mag_db > -60.0)
        gd_pb = group_delay_s[gd_mask]
        if len(gd_pb):
            metrics["passband_gd_mean_s"] = float(np.mean(gd_pb))
            metrics["passband_gd_peak_to_peak_s"] = float(np.max(gd_pb) - np.min(gd_pb))
    return metrics


def _error_dict(exc: Exception) -> dict[str, Any]:
    return {"ok": False, "error": str(exc), "error_type": type(exc).__name__}


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------


def fb_list_presets(domain: str = "", query: str = "") -> dict[str, Any]:
    """List built-in and custom FilterBench filter presets."""
    try:
        items = all_presets()
        dom = str(domain or "").strip().lower()
        q = str(query or "").strip().lower()
        out: list[dict[str, Any]] = []
        for it in items:
            p = it.get("params") or {}
            if dom and str(p.get("domain", "")).lower() != dom:
                continue
            if q:
                blob = " ".join(
                    str(it.get(k, ""))
                    for k in ("key", "group", "preset_label", "title", "specs", "summary")
                ).lower()
                if q not in blob:
                    continue
            out.append(
                {
                    "key": it["key"],
                    "group": it["group"],
                    "label": it["preset_label"],
                    "title": it["title"],
                    "domain": p.get("domain"),
                    "approx": p.get("approx"),
                    "ftype": p.get("ftype"),
                    "order": p.get("order"),
                    "cutoff_hz": p.get("cutoff_hz"),
                    "analog_mode": p.get("analog_mode"),
                    "specs": it.get("specs", ""),
                }
            )
        return {"ok": True, "count": len(out), "presets": out}
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_inspect_project(project_path: str) -> dict[str, Any]:
    """Inspect a saved FilterBench `.fbench.json` project and synthesize its BOM."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        eff_params = dict(proj.params)
        if syn.get("spec") is not None:
            eff_params["order"] = int(syn["spec"].order)
        out: dict[str, Any] = {
            "ok": True,
            "path": str(Path(project_path).expanduser()),
            "name": proj.name,
            "notes": proj.notes,
            "params": eff_params,
            "domain": syn["domain"],
            "synthesis_notes": syn.get("notes", []),
        }
        if syn.get("spec") is not None:
            out["effective_order"] = int(syn["spec"].order)
        if syn["domain"] == "analog":
            if syn["real_ladder"] is not None:
                lad: LCLadder = syn["real_ladder"]
                out["topology"] = f"{proj.params['analog_mode']} ({lad.response})"
                out["r_source_ohm"] = float(lad.r_source)
                out["r_load_ohm"] = float(lad.r_load)
                out["balanced"] = bool(lad.balanced)
                out["bom"] = _ladder_bom(lad)
                out["n_elements"] = len(lad.elements)
            elif syn["st_ladder"] is not None:
                st = syn["st_ladder"]
                out["topology"] = proj.params["analog_mode"]
                out["bom"] = [
                    {"index": i + 1, "kind": el.kind, "value": float(el.value)}
                    for i, el in enumerate(st.elements)
                ]
                out["n_elements"] = len(st.elements)
            elif syn["active_cascade"] is not None:
                casc = syn["active_cascade"]
                out["topology"] = f"active ({proj.params.get('active_stage_topo', 'auto')})"
                out["stages_description"] = casc.describe()
                out["n_stages"] = len(casc.stages)
                out["verified"] = casc.verify()
        else:
            df: DigitalFilter = syn["digital"]
            out["digital_description"] = df.describe()
            out["digital_metrics"] = df.metrics()
        return out
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_design_analog(
    project_path: str,
    *,
    approx: str = "butterworth",
    ftype: str = "lowpass",
    order: int = 5,
    cutoff_hz: float = 10e6,
    cutoff2_hz: float | None = None,
    rp_db: float = 0.5,
    rs_db: float = 40.0,
    fstop_hz: float | None = None,
    auto_order_mode: bool = False,
    analog_mode: str = "lc_pi",
    r0: float = 50.0,
    r_load: float | None = None,
    ql: float | None = None,
    qc: float | None = None,
    q_const: bool = True,
    eseries_l: str | None = None,
    eseries_c: str | None = None,
    balanced: bool = False,
    end_coupled: bool = False,
    target_l_h: float | None = None,
    dcr_ohm: float = 0.0,
    srf_hz: float | None = None,
    esl_h: float = 0.0,
    zero_order: str = "",
    cap_nf: float = 10.0,
    active_stage_topo: str = "auto",
    active_eseries_r: str | None = None,
    active_eseries_c: str | None = None,
    notch_hz: str = "",
    notch_q: float = 5.0,
    name: str = "",
) -> dict[str, Any]:
    """Synthesize an analog (passive LC / coupled / singly-terminated / active) filter and save `.fbench.json`."""
    try:
        p = default_params()
        p["domain"] = "analog"
        p["approx"] = str(approx).strip().lower()
        p["ftype"] = str(ftype).strip().lower()
        p["order"] = int(order)
        p["auto_order"] = bool(auto_order_mode)
        p["cutoff_hz"] = float(cutoff_hz)
        if cutoff2_hz is not None:
            p["cutoff2_hz"] = float(cutoff2_hz)
        elif p["ftype"] in ("bandpass", "bandstop"):
            p["cutoff2_hz"] = float(cutoff_hz) * 1.5
        p["rp_db"] = float(rp_db)
        p["rs_db"] = float(rs_db)
        if fstop_hz is not None:
            p["fstop_hz"] = float(fstop_hz)
        p["analog_mode"] = str(analog_mode).strip().lower()
        p["r0"] = float(r0)
        if r_load is not None and not math.isclose(float(r_load), float(r0), rel_tol=1e-9):
            p["r_load"] = float(r_load)
            p["r_load_linked"] = False
        else:
            p["r_load"] = float(r0)
            p["r_load_linked"] = True
        p["use_ql"] = ql is not None and float(ql) > 0
        if p["use_ql"]:
            p["ql"] = float(ql)
        p["use_qc"] = qc is not None and float(qc) > 0
        if p["use_qc"]:
            p["qc"] = float(qc)
        p["q_const"] = bool(q_const)
        p["eseries_l"] = eseries_l or None
        p["eseries_c"] = eseries_c or None
        p["balanced"] = bool(balanced)
        p["end_coupled"] = bool(end_coupled)
        if target_l_h is not None:
            p["coupled_auto_l"] = False
            p["coupled_l_h"] = float(target_l_h)
        use_par = (dcr_ohm > 0.0) or (srf_hz is not None) or (esl_h > 0.0)
        p["use_parasitics"] = use_par
        p["dcr_ohm"] = float(dcr_ohm)
        p["use_srf"] = srf_hz is not None
        if srf_hz is not None:
            p["srf_hz"] = float(srf_hz)
        p["use_esl"] = esl_h > 0.0
        p["esl_h"] = float(esl_h)
        p["zero_order"] = str(zero_order or "")
        p["cap_nf"] = float(cap_nf)
        p["active_stage_topo"] = str(active_stage_topo or "auto")
        p["active_eseries_r"] = active_eseries_r or None
        p["active_eseries_c"] = active_eseries_c or None
        p["notch_hz"] = str(notch_hz or "")
        p["notch_q"] = float(notch_q)

        proj_name = name.strip() or f"{p['approx'].title()} {p['ftype'].title()} N={p['order']}"
        validated = validate_project_dict({"schema_version": 1, "name": proj_name, "params": p})
        proj = FilterProject.from_dict(validated)
        syn = _synthesize_from_params(proj.params)
        if proj.params["auto_order"]:
            proj.params["order"] = int(syn["spec"].order)
        saved = save_project(proj, _normalize_new_output_path(project_path))

        f_grid = _default_freq_grid(proj.params, n_points=301)
        s11_db = None
        gd_s = None
        if syn["real_ladder"] is not None:
            s11, s21 = ladder_s_params(syn["real_ladder"], f_grid)
            mag_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
            s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
            gd_s = _ladder_group_delay_s(f_grid, s21)
        else:
            resp = analyze(syn["proto"], w=2.0 * math.pi * f_grid)
            mag_db = resp.mag_db
            gd_s = resp.group_delay

        out: dict[str, Any] = {
            "ok": True,
            "path": str(saved),
            "name": proj.name,
            "domain": "analog",
            "approx": proj.params["approx"],
            "ftype": proj.params["ftype"],
            "order": proj.params["order"],
            "cutoff_hz": proj.params["cutoff_hz"],
            "analog_mode": proj.params["analog_mode"],
            "metrics": _summarize_sweep(f_grid, mag_db, proj.params, s11_db=s11_db, group_delay_s=gd_s),
            "notes": syn.get("notes", []),
        }
        if syn["real_ladder"] is not None:
            out["bom"] = _ladder_bom(syn["real_ladder"])
        elif syn["st_ladder"] is not None:
            out["bom"] = [
                {"index": i + 1, "kind": el.kind, "value": float(el.value)}
                for i, el in enumerate(syn["st_ladder"].elements)
            ]
        elif syn["active_cascade"] is not None:
            out["stages_description"] = syn["active_cascade"].describe()
            out["verified"] = syn["active_cascade"].verify()
        return out
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_design_digital(
    project_path: str,
    *,
    domain: str = "iir",
    ftype: str = "lowpass",
    cutoff_hz: float = 1000.0,
    fs_hz: float = 48000.0,
    cutoff2_hz: float | None = None,
    approx: str = "butterworth",
    order: int = 4,
    rp_db: float = 0.5,
    rs_db: float = 40.0,
    iir_method: str = "bilinear",
    fir_taps: int = 65,
    fir_window: str = "hamming",
    kaiser_beta: float = 5.0,
    name: str = "",
) -> dict[str, Any]:
    """Synthesize a digital IIR or windowed-sinc FIR filter and save `.fbench.json`."""
    try:
        dom = str(domain or "iir").strip().lower()
        if dom not in ("iir", "fir"):
            raise ValueError(f"domain must be 'iir' or 'fir', got {domain!r}")
        p = default_params()
        p["domain"] = dom
        p["ftype"] = str(ftype).strip().lower()
        p["cutoff_hz"] = float(cutoff_hz)
        p["fs_hz"] = float(fs_hz)
        if cutoff2_hz is not None:
            p["cutoff2_hz"] = float(cutoff2_hz)
        elif p["ftype"] in ("bandpass", "bandstop"):
            p["cutoff2_hz"] = min(float(fs_hz) * 0.45, float(cutoff_hz) * 2.0)
        p["approx"] = str(approx).strip().lower()
        p["order"] = int(order)
        p["rp_db"] = float(rp_db)
        p["rs_db"] = float(rs_db)
        p["iir_method"] = str(iir_method).strip().lower()
        p["fir_taps"] = int(fir_taps)
        p["fir_window"] = str(fir_window).strip().lower()
        p["kaiser_beta"] = float(kaiser_beta)

        proj_name = name.strip() or (
            f"FIR {p['ftype'].title()} ({p['fir_taps']} taps)"
            if dom == "fir"
            else f"IIR {p['approx'].title()} {p['ftype'].title()} N={p['order']}"
        )
        validated = validate_project_dict({"schema_version": 1, "name": proj_name, "params": p})
        proj = FilterProject.from_dict(validated)
        syn = _synthesize_from_params(proj.params)
        df: DigitalFilter = syn["digital"]
        saved = save_project(proj, _normalize_new_output_path(project_path))

        resp = df.response(points=401)
        return {
            "ok": True,
            "path": str(saved),
            "name": proj.name,
            "domain": dom,
            "ftype": proj.params["ftype"],
            "fs_hz": proj.params["fs_hz"],
            "cutoff_hz": proj.params["cutoff_hz"],
            "description": df.describe(),
            "digital_metrics": df.metrics(),
            "metrics": _summarize_sweep(resp.f_hz, resp.mag_db, proj.params, group_delay_s=resp.group_delay),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_load_preset(preset_key: str, project_path: str) -> dict[str, Any]:
    """Load a built-in or user FilterBench preset by key/label and save `.fbench.json`."""
    try:
        key_q = str(preset_key or "").strip().lower()
        if not key_q:
            raise ValueError("preset_key must be non-empty")
        match = None
        for item in all_presets():
            if (
                item["key"].lower() == key_q
                or item["preset_label"].lower() == key_q
                or item["title"].lower() == key_q
            ):
                match = item
                break
        if match is None:
            for item in all_presets():
                if key_q in item["key"].lower() or key_q in item["title"].lower():
                    match = item
                    break
        if match is None:
            raise ValueError(f"Preset {preset_key!r} not found. Call fb_list_presets to inspect keys.")
        merged = default_params()
        merged.update(match["params"])
        proj = FilterProject.from_dict(
            {
                "schema_version": 1,
                "name": match["title"],
                "notes": match.get("summary", ""),
                "params": merged,
            }
        )
        syn = _synthesize_from_params(proj.params)
        saved = save_project(proj, _normalize_new_output_path(project_path))
        out: dict[str, Any] = {
            "ok": True,
            "preset_key": match["key"],
            "title": match["title"],
            "specs": match.get("specs", ""),
            "path": str(saved),
            "domain": syn["domain"],
            "approx": proj.params["approx"],
            "ftype": proj.params["ftype"],
            "order": proj.params["order"],
            "cutoff_hz": proj.params["cutoff_hz"],
        }
        if syn.get("real_ladder") is not None:
            out["bom"] = _ladder_bom(syn["real_ladder"])
        return out
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_analyze_sweep(
    project_path: str,
    *,
    f_start_hz: float | None = None,
    f_stop_hz: float | None = None,
    n_points: int = 401,
    probe_freqs_hz: list[float] | None = None,
) -> dict[str, Any]:
    """Run a frequency sweep on a FilterBench project and return verified S21/S11/GD metrics."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        n = max(16, min(4001, int(n_points or 401)))
        if f_start_hz is not None and f_stop_hz is not None and f_stop_hz > f_start_hz > 0:
            if syn["domain"] in ("iir", "fir"):
                f_grid = np.linspace(float(f_start_hz), float(f_stop_hz), n)
            else:
                f_grid = np.geomspace(float(f_start_hz), float(f_stop_hz), n)
            f_grid = _augment_sweep_grid(f_grid, proj.params, probe_freqs_hz)
        else:
            f_grid = _default_freq_grid(proj.params, n_points=n)

        s11_db = None
        if syn["domain"] in ("iir", "fir"):
            df: DigitalFilter = syn["digital"]
            resp = df.response(f_hz=f_grid)
            mag_db = resp.mag_db
            phase_deg = resp.phase_deg
            gd_s = resp.group_delay
        elif syn["real_ladder"] is not None:
            s11, s21 = ladder_s_params(syn["real_ladder"], f_grid)
            mag_db = 20.0 * np.log10(np.maximum(np.abs(s21), 1e-15))
            s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
            phase_deg = np.degrees(np.unwrap(np.angle(s21)))
            gd_s = _ladder_group_delay_s(f_grid, s21)
        else:
            resp = analyze(syn["proto"], w=2.0 * math.pi * f_grid)
            mag_db = resp.mag_db
            phase_deg = resp.phase_deg
            gd_s = resp.group_delay

        probes: list[dict[str, Any]] = []
        if probe_freqs_hz:
            pf = np.asarray([float(x) for x in probe_freqs_hz if float(x) > 0], dtype=float)
            if len(pf):
                if syn["domain"] in ("iir", "fir"):
                    df_probe: DigitalFilter = syn["digital"]
                    pr = df_probe.response(f_hz=pf)
                    for i, f_val in enumerate(pf):
                        probes.append(
                            {
                                "freq_hz": float(f_val),
                                "s21_db": round(float(pr.mag_db[i]), 4),
                                "phase_deg": round(float(pr.phase_deg[i]), 2),
                                "group_delay_s": _digital_probe_gd_s(df_probe, float(f_val)),
                            }
                        )
                elif syn["real_ladder"] is not None:
                    lad_probe: LCLadder = syn["real_ladder"]
                    ps11, ps21 = ladder_s_params(lad_probe, pf)
                    for i, f_val in enumerate(pf):
                        s21_v = float(20.0 * np.log10(max(abs(ps21[i]), 1e-15)))
                        s11_v = float(20.0 * np.log10(max(abs(ps11[i]), 1e-15)))
                        g = min(0.999999, float(abs(ps11[i])))
                        probes.append(
                            {
                                "freq_hz": float(f_val),
                                "s21_db": round(s21_v, 4),
                                "s11_db": round(s11_v, 3),
                                "vswr": round((1.0 + g) / (1.0 - g), 4),
                                "phase_deg": round(float(np.degrees(np.angle(ps21[i]))), 2),
                                "group_delay_s": _ladder_probe_gd_s(lad_probe, float(f_val)),
                            }
                        )
                else:
                    pr = analyze(syn["proto"], w=2.0 * math.pi * pf)
                    for i, f_val in enumerate(pf):
                        probes.append(
                            {
                                "freq_hz": float(f_val),
                                "s21_db": round(float(pr.mag_db[i]), 4),
                                "phase_deg": round(float(pr.phase_deg[i]), 2),
                                "group_delay_s": float(pr.group_delay[i]),
                            }
                        )

        summary = _summarize_sweep(f_grid, mag_db, proj.params, s11_db=s11_db, group_delay_s=gd_s)
        return {
            "ok": True,
            "path": str(Path(project_path).expanduser()),
            "domain": syn["domain"],
            **summary,
            "probes": probes,
            "phase_span_deg": round(float(phase_deg[-1] - phase_deg[0]), 2),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_time_and_ringing(project_path: str, *, settle_band: float = 0.02) -> dict[str, Any]:
    """Compute step overshoot, rise time, and impulse ringing metrics."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        sb = float(settle_band)
        if syn["domain"] in ("iir", "fir"):
            df: DigitalFilter = syn["digital"]
            st = df.time_response("step", n=512)
            imp = df.time_response("impulse", n=512)
        else:
            st = step_response(syn["proto"], points=1001)
            imp = impulse_response(syn["proto"], points=1001)
        rm = analyze_ringing(imp, settle_band=sb)
        y_final = float(st.y[-1]) if len(st.y) else 1.0
        y_peak = float(np.max(st.y)) if len(st.y) else 0.0
        y_peak_abs = float(np.max(np.abs(st.y))) if len(st.y) else 0.0
        ftype_str = str(proj.params.get("ftype") or "lowpass").lower()
        dc_passing = ftype_str in ("lowpass", "bandstop") and (
            abs(y_final) >= 0.05 * max(y_peak_abs, 1e-12)
        )
        overshoot_pct: float | None = (
            round(max(0.0, (y_peak - y_final) / abs(y_final) * 100.0), 3)
            if dc_passing
            else None
        )
        return {
            "ok": True,
            "path": str(Path(project_path).expanduser()),
            "ftype": ftype_str,
            "step_peak": round(y_peak, 5),
            "step_peak_abs": round(y_peak_abs, 5),
            "step_final": round(y_final, 5),
            "step_overshoot_pct": overshoot_pct,
            "ringing_severity": rm.severity,
            "ringing_ratio_pct": round(float(rm.ringing_ratio_pct), 3),
            "pre_ringing_pct": round(float(rm.pre_ringing_pct), 3),
            "ringing_energy_pct": round(float(rm.ringing_energy_pct), 3),
            "ringing_freq_hz": float(rm.ringing_freq_hz) if rm.ringing_freq_hz is not None else None,
            "settling_time_s": float(rm.settling_time_s) if rm.settling_time_s is not None else None,
            "ringing_cycles": float(rm.ringing_cycles) if rm.ringing_cycles is not None else None,
            "settle_band": sb,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_monte_carlo(
    project_path: str,
    *,
    tol_pct: float = 5.0,
    n_samples: int = 400,
    distribution: str = "uniform",
    seed: int = 42,
    limits: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run vectorized Monte-Carlo tolerance yield & first-order sensitivity on a passive LC ladder."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        lad: LCLadder | None = syn.get("real_ladder")
        if lad is None:
            raise ValueError("Monte-Carlo LC yield requires a doubly-terminated passive LC project.")
        fc = float(proj.params["cutoff_hz"])
        is_band = proj.params["ftype"] in ("bandpass", "bandstop")
        if is_band:
            f1 = fc
            f2 = float(proj.params["cutoff2_hz"])
            f0 = math.sqrt(f1 * f2)
            f_probe = np.array([f1 * 0.7, f1, f0, f2, f2 * 1.4], dtype=float)
        else:
            f_probe = np.array([fc * 0.5, fc * 0.9, fc, fc * 1.5, fc * 2.0], dtype=float)

        lim_tuples = None
        if limits:
            lim_tuples = [
                (
                    float(item["freq_hz"]),
                    float(item["min_db"]) if item.get("min_db") is not None else None,
                    float(item["max_db"]) if item.get("max_db") is not None else None,
                )
                for item in limits
                if isinstance(item, dict) and item.get("freq_hz") is not None
            ]

        n_clamped = max(10, min(10000, int(n_samples or 400)))
        rep = monte_carlo_gt(
            lad,
            f_probe,
            tol_pct=float(tol_pct),
            n=n_clamped,
            seed=int(seed),
            distribution=str(distribution or "uniform").strip().lower(),
            limits=lim_tuples,
        )
        sens = sensitivity(lad, np.array([fc], dtype=float))
        sens_per_pct = [round(float(sens[i, 0]) * 0.01, 5) for i in range(sens.shape[0])]
        bands = [
            {
                "freq_hz": float(f),
                "mean_db": round(float(m), 3),
                "p05_db": round(float(lo), 3),
                "p95_db": round(float(hi), 3),
                "min_db": round(float(mn), 3),
                "max_db": round(float(mx), 3),
            }
            for f, m, lo, hi, mn, mx in zip(
                rep.f_hz, rep.gt_mean_db, rep.gt_p05_db, rep.gt_p95_db, rep.gt_min_db, rep.gt_max_db
            )
        ]
        return {
            "ok": True,
            "path": str(Path(project_path).expanduser()),
            "n_samples": rep.n_samples,
            "tol_pct": rep.tol_pct,
            "distribution": rep.distribution,
            "yield_pct": round(100.0 * rep.yield_frac, 2) if rep.yield_frac is not None else None,
            "bands": bands,
            "sensitivity_db_per_1pct_at_fc": sens_per_pct,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_discrete_fit(
    project_path: str,
    *,
    series_l: str = "E12",
    series_c: str | None = "E24",
    apply_out_path: str | None = None,
) -> dict[str, Any]:
    """Lock E-series inductors and optimize capacitors to recover passband/return-loss/notches."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        ideal_lad: LCLadder | None = syn.get("ideal_ladder")
        if ideal_lad is None:
            raise ValueError("Discrete Fit requires a doubly-terminated passive LC project.")
        p = proj.params
        rep = discrete_fit_optimize(
            ideal_lad,
            series_l=str(series_l or "E12"),
            series_c=series_c or None,
            q_coil=float(p["ql"]) if p.get("use_ql") else None,
            q_cap=float(p["qc"]) if p.get("use_qc") else None,
            q_const=bool(p.get("q_const", True)),
            dcr_ohm=float(p.get("dcr_ohm", 0.0)) if p.get("use_parasitics") else 0.0,
            srf_hz=float(p["srf_hz"]) if (p.get("use_parasitics") and p.get("use_srf")) else None,
            esl_h=float(p["esl_h"]) if (p.get("use_parasitics") and p.get("use_esl")) else 0.0,
        )
        fitted_elems = [
            {
                "kind": el.kind,
                "value": float(el.value),
                "value2": float(el.value2),
            }
            for el in rep.fitted_ladder.elements
        ]
        f_grid = _default_freq_grid(proj.params, n_points=301)
        s11_ft, s21_ft = ladder_s_params(rep.fitted_ladder, f_grid)
        fitted_metrics = _summarize_sweep(
            f_grid,
            20.0 * np.log10(np.maximum(np.abs(s21_ft), 1e-15)),
            proj.params,
            s11_db=20.0 * np.log10(np.maximum(np.abs(s11_ft), 1e-15)),
            group_delay_s=_ladder_group_delay_s(f_grid, s21_ft),
        )
        saved_path = None
        if apply_out_path:
            proj.params["eseries_l"] = series_l if series_l != "exact" else None
            proj.params["eseries_c"] = series_c if (series_c and series_c != "exact") else None
            proj.params["fitted_elements"] = fitted_elems
            saved_path = str(save_project(proj, _normalize_new_output_path(apply_out_path)))
        return {
            "ok": True,
            "path": saved_path or str(Path(project_path).expanduser()),
            "series_l": rep.series_l,
            "series_c": rep.series_c,
            "before_pb_delta_db": round(float(rep.before_pb_delta_db), 4),
            "after_pb_delta_db": round(float(rep.after_pb_delta_db), 4),
            "before_worst_s11_db": round(float(rep.before_worst_s11_db), 3),
            "after_worst_s11_db": round(float(rep.after_worst_s11_db), 3),
            "before_notch_err_pct": round(float(rep.before_notch_err_pct), 4),
            "after_notch_err_pct": round(float(rep.after_notch_err_pct), 4),
            "fitted_metrics": fitted_metrics,
            "fitted_bom": _ladder_bom(rep.fitted_ladder),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_sequence_zeros(
    project_path: str,
    *,
    score_by: str = "spread",
    apply_best: bool = False,
    apply_out_path: str | None = None,
) -> dict[str, Any]:
    """Evaluate and rank all realizable transmission-zero tank permutations (odd-N Elliptic/Cheb-II)."""
    try:
        proj = load_project(project_path)
        p = proj.params
        if p["domain"] != "analog" or p["approx"] not in ("elliptic", "chebyshev2"):
            raise ValueError("Sequence Zeros applies to odd-order Elliptic or Chebyshev-II LC ladders.")
        spec = _spec_from_params(p)
        eff_order = int(spec.order)
        r0 = float(p["r0"])
        r_load = None if p.get("r_load_linked", True) else float(p.get("r_load", r0))
        topo = "t" if p.get("analog_mode") == "lc_t" else "pi"
        use_par = bool(p.get("use_parasitics", False))
        rep = sequence_zeros_analyze(
            n=eff_order,
            approx=str(p["approx"]),
            ftype=str(p["ftype"]),
            r0=r0,
            fc_hz=float(p["cutoff_hz"]),
            r_load=r_load,
            cutoff2_hz=float(p["cutoff2_hz"]) if p["ftype"] in ("bandpass", "bandstop") else None,
            rp_db=float(p["rp_db"]),
            rs_db=float(p["rs_db"]),
            topology=topo,
            balanced=bool(p.get("balanced", False)),
            q_coil=float(p["ql"]) if p.get("use_ql") else None,
            q_cap=float(p["qc"]) if p.get("use_qc") else None,
            q_const=bool(p.get("q_const", True)),
            dcr_ohm=float(p.get("dcr_ohm", 0.0)) if use_par else 0.0,
            srf_hz=float(p["srf_hz"]) if (use_par and p.get("use_srf")) else None,
            esl_h=float(p["esl_h"]) if (use_par and p.get("use_esl")) else 0.0,
            score_by=str(score_by or "spread"),
        )
        saved_path = None
        if apply_best or apply_out_path:
            best_seq = ",".join(str(i) for i in rep.best.zero_order)
            proj.params["order"] = eff_order
            proj.params["zero_order"] = best_seq
            proj.params["fitted_elements"] = None
            dest = _normalize_new_output_path(apply_out_path) if apply_out_path else Path(project_path).expanduser()
            saved_path = str(save_project(proj, dest))
        top_rows = [
            {
                "rank": idx + 1,
                "zero_order": list(c.zero_order),
                "l_spread": round(float(c.l_spread), 3),
                "c_spread": round(float(c.c_spread), 3),
                "edge_loss_db": round(float(c.edge_loss_db), 3),
                "worst_pb_s11_db": round(float(c.worst_pb_s11_db), 2),
                "notch_freqs_hz": [float(x) for x in c.notch_freqs_hz],
            }
            for idx, c in enumerate(rep.candidates[:8])
        ]
        return {
            "ok": True,
            "path": saved_path or str(Path(project_path).expanduser()),
            "order": eff_order,
            "n_total_perms": rep.n_total_perms,
            "n_realizable": len(rep.candidates),
            "score_by": rep.score_by,
            "best_zero_order": list(rep.best.zero_order),
            "candidates": top_rows,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_impedance_match(
    rs_ohm: float,
    rl_ohm: float,
    f0_hz: float,
    *,
    topology: str = "l",
    q: float | None = None,
    rv_ohm: float | None = None,
    highpass: bool = False,
) -> dict[str, Any]:
    """Design a verified lumped L / Pi / T impedance matching network."""
    try:
        rs = float(rs_ohm)
        rl = float(rl_ohm)
        f0 = float(f0_hz)
        w0 = 2.0 * math.pi * f0
        topo = str(topology or "l").strip().lower()
        lp = not bool(highpass)
        qmin = float(match_q_min(rs, rl)) if not math.isclose(rs, rl, rel_tol=1e-9) else 0.0

        if topo == "l":
            net = l_match(rs, rl, w0, lowpass=lp)
            comps = {
                "series_L_h": net.series_L,
                "series_C_f": net.series_C,
                "shunt_L_h": net.shunt_L,
                "shunt_C_f": net.shunt_C,
                "shunt_on": "load" if net.shunt_on_load else "source",
                "q": float(net.q),
            }
        elif topo == "pi":
            q_eff = q if (q is not None or rv_ohm is not None) else max(qmin + 1.5, 2.0)
            net = pi_match(rs, rl, w0, rv=rv_ohm, q=q_eff if rv_ohm is None else None, lowpass=lp)
            comps = {
                "series_L_h": net.series_L,
                "series_C_f": net.series_C,
                "shunt_source_L_h": net.shunt_source_L,
                "shunt_source_C_f": net.shunt_source_C,
                "shunt_load_L_h": net.shunt_load_L,
                "shunt_load_C_f": net.shunt_load_C,
                "rv_ohm": float(net.rv),
                "qa": float(net.qa),
                "qb": float(net.qb),
            }
        elif topo == "t":
            q_eff = q if (q is not None or rv_ohm is not None) else max(qmin + 1.5, 2.0)
            net = t_match(rs, rl, w0, rv=rv_ohm, q=q_eff if rv_ohm is None else None, lowpass=lp)
            comps = {
                "series_source_L_h": net.series_source_L,
                "series_source_C_f": net.series_source_C,
                "series_load_L_h": net.series_load_L,
                "series_load_C_f": net.series_load_C,
                "shunt_center_L_h": net.shunt_center_L,
                "shunt_center_C_f": net.shunt_center_C,
                "rv_ohm": float(net.rv),
                "qa": float(net.qa),
                "qb": float(net.qb),
            }
        else:
            raise ValueError(f"Unknown topology {topology!r}; expected 'l', 'pi', or 't'")

        zin = complex(net.z_in(w0))
        gamma = abs((zin - rs) / (zin + rs))
        s11_db = float(20.0 * math.log10(max(gamma, 1e-12)))
        return {
            "ok": True,
            "topology": topo,
            "form": "lowpass" if lp else "highpass",
            "rs_ohm": rs,
            "rl_ohm": rl,
            "f0_hz": f0,
            "q_min": round(qmin, 4),
            "description": net.describe(),
            "components": {k: v for k, v in comps.items() if v is not None},
            "verified_zin_ohm": {"re": round(zin.real, 6), "im": round(zin.imag, 6)},
            "verified_s11_db": round(s11_db, 2),
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_delay_equalizer(
    project_path: str,
    *,
    f_low_hz: float | None = None,
    f_high_hz: float | None = None,
    n_sections: int = 2,
    max_rms_pct: float = 15.0,
) -> dict[str, Any]:
    """Design a 2nd-order all-pass cascade delay equalizer for an analog filter."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        if syn["domain"] != "analog":
            raise ValueError("All-pass delay equalizer applies to analog prototypes.")
        p = proj.params
        fc = float(p["cutoff_hz"])
        if f_low_hz is not None and f_high_hz is not None:
            f1, f2 = float(f_low_hz), float(f_high_hz)
        elif p["ftype"] == "bandpass":
            f1_b = fc
            f2_b = float(p["cutoff2_hz"])
            bw = f2_b - f1_b
            f1, f2 = f1_b + 0.1 * bw, f2_b - 0.1 * bw
        elif p["ftype"] == "highpass":
            f1, f2 = fc * 1.15, fc * 3.0
        else:
            f1, f2 = fc * 0.05, fc * 0.85

        rep = design_delay_equalizer(
            syn["proto"],
            (f1, f2),
            n_sections=max(1, min(6, int(n_sections or 2))),
            max_rms_pct=float(max_rms_pct),
        )
        sections = [
            {
                "index": i + 1,
                "f0_hz": float(w0 / (2.0 * math.pi)),
                "q": round(float(qv), 5),
                "delay_share_pct": round(float(sh) * 100.0, 2),
            }
            for i, (w0, qv, sh) in enumerate(zip(rep.omega0s, rep.qs, rep.delay_shares))
        ]
        return {
            "ok": True,
            "path": str(Path(project_path).expanduser()),
            "band_hz": [f1, f2],
            "n_sections": len(sections),
            "target_delay_s": float(rep.target_delay),
            "rms_residual_s": float(rep.rms_residual),
            "max_residual_s": float(rep.max_residual),
            "rms_pct": round(float(rep.rms_pct), 4),
            "sections": sections,
        }
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


def fb_export_artifact(
    project_path: str,
    kind: str,
    out_path: str,
    *,
    n_points: int = 401,
) -> dict[str, Any]:
    """Export Touchstone `.s2p`, SPICE `.cir` (LC or verified active), or response `.csv`."""
    try:
        proj = load_project(project_path)
        syn = _synthesize_from_params(proj.params)
        k = str(kind or "").strip().lower()
        dest = _normalize_new_output_path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if k in ("s2p", "touchstone"):
            lad: LCLadder | None = syn.get("real_ladder")
            if lad is None:
                raise ValueError("Touchstone .s2p export requires a passive LC ladder project.")
            f_grid = _default_freq_grid(proj.params, n_points=n_points)
            written = write_touchstone_s2p(lad, f_grid, dest)
            return {"ok": True, "kind": "s2p", "out_path": str(written), "n_points": int(len(f_grid))}

        if k in ("spice", "cir", "netlist"):
            if syn.get("real_ladder") is not None:
                written = write_spice_netlist(syn["real_ladder"], dest)
                return {"ok": True, "kind": "spice_lc", "out_path": str(written)}
            if syn.get("st_ladder") is not None:
                st = syn["st_ladder"]
                if st.side == "current":
                    raise ValueError(
                        "Passive LC SPICE export currently supports doubly-terminated and "
                        "voltage-driven singly-terminated (st_load / st_source) ladders."
                    )
                r_s = 0.0 if st.side == "load" else float(st.r0)
                r_l = float(st.r0) if st.side == "load" else math.inf
                band = getattr(st, "band", None)
                fc_st = getattr(st, "cutoff_hz", None) or (
                    math.sqrt(band[0] * band[1]) if band else 1.0
                )
                st_as_lc = LCLadder(
                    elements=list(st.elements),
                    r_source=r_s,
                    r_load=r_l,
                    cutoff_hz=float(fc_st),
                    order=int(st.order),
                    response=str(st.response),
                    band=band,
                )
                written = write_spice_netlist(st_as_lc, dest)
                return {"ok": True, "kind": "spice_st", "out_path": str(written)}
            if syn.get("active_cascade") is not None:
                metrics = write_active_spice(syn["active_cascade"], dest)
                return {
                    "ok": True,
                    "kind": "spice_active",
                    "out_path": str(dest),
                    "verified_deviation": float(metrics["deviation"]),
                    "n_grid": int(metrics["n_grid"]),
                }
            raise ValueError("SPICE export requires a passive LC or active op-amp project.")

        if k == "csv":
            f_grid = _default_freq_grid(proj.params, n_points=n_points)
            if syn["domain"] in ("iir", "fir"):
                resp = syn["digital"].response(f_hz=f_grid)
                s11_db = None
            elif syn.get("real_ladder") is not None:
                s11, s21 = ladder_s_params(syn["real_ladder"], f_grid)
                resp = analyze(syn["proto"], w=2.0 * math.pi * f_grid)
                resp = type(resp)(
                    w=resp.w,
                    f_hz=f_grid,
                    mag_db=20.0 * np.log10(np.maximum(np.abs(s21), 1e-15)),
                    phase_deg=np.degrees(np.unwrap(np.angle(s21))),
                    group_delay=_ladder_group_delay_s(f_grid, s21),
                )
                s11_db = 20.0 * np.log10(np.maximum(np.abs(s11), 1e-15))
            else:
                resp = analyze(syn["proto"], w=2.0 * math.pi * f_grid)
                s11_db = None

            with dest.open("w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                if s11_db is not None:
                    w.writerow(["freq_hz", "s21_db", "s11_db", "phase_deg", "group_delay_s"])
                    for f, m, r, ph, gd in zip(resp.f_hz, resp.mag_db, s11_db, resp.phase_deg, resp.group_delay):
                        w.writerow([f"{f:.8g}", f"{m:.6f}", f"{r:.6f}", f"{ph:.4f}", f"{gd:.8e}"])
                else:
                    w.writerow(["freq_hz", "mag_db", "phase_deg", "group_delay_s"])
                    for f, m, ph, gd in zip(resp.f_hz, resp.mag_db, resp.phase_deg, resp.group_delay):
                        w.writerow([f"{f:.8g}", f"{m:.6f}", f"{ph:.4f}", f"{gd:.8e}"])
            return {"ok": True, "kind": "csv", "out_path": str(dest), "n_points": int(len(f_grid))}

        raise ValueError(f"Unsupported export kind {kind!r}; expected 's2p', 'spice', or 'csv'.")
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)


# ---------------------------------------------------------------------------
# OpenAI Function-Calling Tool Schemas & Dispatcher
# ---------------------------------------------------------------------------


OPENAI_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "fb_list_presets",
            "description": "List built-in and custom FilterBench filter presets (optional domain or search query).",
            "parameters": {
                "type": "object",
                "properties": {
                    "domain": {"type": "string", "enum": ["", "analog", "iir", "fir"]},
                    "query": {"type": "string", "description": "Optional substring filter."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_inspect_project",
            "description": "Inspect a FilterBench `.fbench.json` project: parameters, synthesized BOM/stages/taps, and notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string", "description": "Path to `.fbench.json` project."},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_design_analog",
            "description": (
                "Synthesize an analog filter (passive LC pi/T, coupled-resonator BP, equal-L BP, "
                "singly-terminated LC, or active op-amp cascade), evaluate its sweep, and save `.fbench.json`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string", "description": "Output `.fbench.json` path (default: active_project_path)."},
                    "approx": {"type": "string", "enum": [a.value for a in Approximation]},
                    "ftype": {"type": "string", "enum": [f.value for f in FilterType]},
                    "order": {"type": "integer", "minimum": 1, "maximum": 32},
                    "cutoff_hz": {
                        "type": "number",
                        "description": (
                            "Cutoff / lower passband edge in Hz. IMPORTANT: for `chebyshev2`, "
                            "`cutoff_hz` (and `cutoff2_hz` for BP/BS) are the -Rs STOPBAND edge(s), "
                            "NOT the passband edges."
                        ),
                    },
                    "cutoff2_hz": {
                        "type": "number",
                        "description": (
                            "Upper edge in Hz (required for bandpass/bandstop; for `chebyshev2`, "
                            "this is the upper -Rs stopband edge)."
                        ),
                    },
                    "rp_db": {"type": "number", "description": "Passband ripple in dB (Chebyshev I / Elliptic)."},
                    "rs_db": {"type": "number", "description": "Stopband attenuation in dB (Chebyshev II / Elliptic)."},
                    "fstop_hz": {"type": "number", "description": "Stopband edge in Hz when auto_order_mode=true."},
                    "auto_order_mode": {
                        "type": "boolean",
                        "description": (
                            "Compute minimum order from (cutoff, fstop_hz, rs_db). Supported ONLY for "
                            "`butterworth`, `chebyshev1`, `elliptic`, `gaussian`, `legendre` — NEVER "
                            "set true for `chebyshev2` or `bessel` (always pass explicit `order`)."
                        ),
                    },
                    "analog_mode": {
                        "type": "string",
                        "enum": [
                            "lc_pi", "lc_t", "lc_coupled_shunt_c", "lc_coupled_series_c",
                            "lc_equal_l", "st_load", "st_source", "st_current", "active",
                        ],
                        "description": (
                            "Topology: lc_pi and lc_t support ALL types (LP/HP/BP/BS) and ALL families "
                            "(Elliptic/Cheb-II require odd N=3..11; for narrowband BP with DCR prefer lc_t over lc_pi). "
                            "lc_coupled_shunt_c / lc_coupled_series_c / lc_equal_l support all-pole BP ONLY "
                            "(Butterworth/Cheb-I/Bessel/Gaussian/Legendre — NEVER Elliptic or Cheb-II)."
                        ),
                    },
                    "r0": {"type": "number", "description": "Source impedance R_S in Ohms (default 50)."},
                    "r_load": {"type": "number", "description": "Optional independent load resistance R_L in Ohms."},
                    "ql": {"type": "number", "description": "Optional finite inductor quality factor Q_L."},
                    "qc": {"type": "number", "description": "Optional finite capacitor quality factor Q_C."},
                    "q_const": {"type": "boolean", "description": "Use constant-Q RF loss model (default true)."},
                    "eseries_l": {"type": "string", "enum": ["E6", "E12", "E24", "E48", "E96"]},
                    "eseries_c": {"type": "string", "enum": ["E6", "E12", "E24", "E48", "E96"]},
                    "balanced": {"type": "boolean"},
                    "end_coupled": {"type": "boolean"},
                    "target_l_h": {"type": "number"},
                    "dcr_ohm": {"type": "number"},
                    "srf_hz": {"type": "number"},
                    "esl_h": {"type": "number"},
                    "zero_order": {"type": "string", "description": "Comma-separated tank permutation e.g. '1,0,2'."},
                    "cap_nf": {"type": "number", "description": "Base capacitor in nF for active cascade."},
                    "active_stage_topo": {"type": "string", "enum": list(ACTIVE_TOPOLOGIES)},
                    "active_eseries_r": {"type": "string", "enum": ["E6", "E12", "E24", "E48", "E96"]},
                    "active_eseries_c": {"type": "string", "enum": ["E6", "E12", "E24", "E48", "E96"]},
                    "notch_hz": {"type": "string", "description": "Comma-separated extra notch frequencies in Hz (active mode)."},
                    "notch_q": {"type": "number"},
                    "name": {"type": "string"},
                },
                "required": ["project_path", "cutoff_hz"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_design_digital",
            "description": "Synthesize a digital IIR (bilinear/sampled) or windowed-sinc FIR filter and save `.fbench.json`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "domain": {"type": "string", "enum": ["iir", "fir"]},
                    "ftype": {"type": "string", "enum": [f.value for f in FilterType]},
                    "cutoff_hz": {"type": "number"},
                    "fs_hz": {"type": "number", "description": "Sample rate in Hz."},
                    "cutoff2_hz": {"type": "number"},
                    "approx": {"type": "string", "enum": [a.value for a in Approximation]},
                    "order": {"type": "integer"},
                    "rp_db": {"type": "number"},
                    "rs_db": {"type": "number"},
                    "iir_method": {"type": "string", "enum": list(DIGITAL_METHODS)},
                    "fir_taps": {"type": "integer"},
                    "fir_window": {"type": "string", "enum": list(WINDOWS)},
                    "kaiser_beta": {"type": "number"},
                    "name": {"type": "string"},
                },
                "required": ["project_path", "cutoff_hz", "fs_hz"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_load_preset",
            "description": "Load a built-in or user FilterBench preset by key into a `.fbench.json` project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "preset_key": {"type": "string", "description": "Preset key from fb_list_presets."},
                    "project_path": {"type": "string", "description": "Destination `.fbench.json` path."},
                },
                "required": ["preset_key", "project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_analyze_sweep",
            "description": "Evaluate S21/magnitude, S11/VSWR, phase, and group delay across frequency plus optional probe points.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "f_start_hz": {"type": "number"},
                    "f_stop_hz": {"type": "number"},
                    "n_points": {"type": "integer"},
                    "probe_freqs_hz": {"type": "array", "items": {"type": "number"}},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_time_and_ringing",
            "description": "Analyze step overshoot and impulse ringing metrics (1st lobe %, pre-ringing, ringing freq, settling time).",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "settle_band": {"type": "number", "description": "Settling band fraction (0.01, 0.02, or 0.05)."},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_monte_carlo",
            "description": "Run vectorized Monte-Carlo tolerance yield & first-order sensitivity on a passive LC ladder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "tol_pct": {"type": "number", "description": "Per-element tolerance % (default 5.0)."},
                    "n_samples": {"type": "integer", "description": "Number of Monte-Carlo trials (default 400)."},
                    "distribution": {"type": "string", "enum": ["uniform", "gaussian"]},
                    "seed": {"type": "integer"},
                    "limits": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "freq_hz": {"type": "number"},
                                "min_db": {"type": "number"},
                                "max_db": {"type": "number"},
                            },
                            "required": ["freq_hz"],
                        },
                    },
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_discrete_fit",
            "description": "Lock IEC E-series inductors and re-optimize capacitors on a passive LC ladder to recover S21/S11/notches.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "series_l": {"type": "string", "enum": ["E6", "E12", "E24", "E48", "E96", "exact"]},
                    "series_c": {"type": "string", "enum": ["E6", "E12", "E24", "E48", "E96", "exact"]},
                    "apply_out_path": {"type": "string", "description": "Optional path to save updated E-series settings."},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_sequence_zeros",
            "description": "Rank all realizable transmission-zero tank permutations for odd-N Elliptic/Cheb-II LC ladders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "score_by": {"type": "string", "enum": ["spread", "l_spread", "c_spread", "loss"]},
                    "apply_best": {"type": "boolean"},
                    "apply_out_path": {"type": "string"},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_impedance_match",
            "description": "Design a verified lumped L, Pi, or T impedance matching network between R_S and R_L at f0.",
            "parameters": {
                "type": "object",
                "properties": {
                    "rs_ohm": {"type": "number"},
                    "rl_ohm": {"type": "number"},
                    "f0_hz": {"type": "number"},
                    "topology": {"type": "string", "enum": ["l", "pi", "t"]},
                    "q": {"type": "number"},
                    "rv_ohm": {"type": "number"},
                    "highpass": {"type": "boolean"},
                },
                "required": ["rs_ohm", "rl_ohm", "f0_hz"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_delay_equalizer",
            "description": "Design an all-pass 2nd-order cascade group-delay equalizer for an analog filter project.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "f_low_hz": {"type": "number"},
                    "f_high_hz": {"type": "number"},
                    "n_sections": {"type": "integer", "minimum": 1, "maximum": 6},
                    "max_rms_pct": {"type": "number"},
                },
                "required": ["project_path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fb_export_artifact",
            "description": "Export Touchstone `.s2p`, SPICE `.cir` (LC or verified active MNA), or frequency sweep `.csv`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "project_path": {"type": "string"},
                    "kind": {"type": "string", "enum": ["s2p", "spice", "csv"]},
                    "out_path": {"type": "string"},
                    "n_points": {"type": "integer"},
                },
                "required": ["project_path", "kind", "out_path"],
            },
        },
    },
]

_TOOL_DISPATCH = {
    "fb_list_presets": fb_list_presets,
    "fb_inspect_project": fb_inspect_project,
    "fb_design_analog": fb_design_analog,
    "fb_design_digital": fb_design_digital,
    "fb_load_preset": fb_load_preset,
    "fb_analyze_sweep": fb_analyze_sweep,
    "fb_time_and_ringing": fb_time_and_ringing,
    "fb_monte_carlo": fb_monte_carlo,
    "fb_discrete_fit": fb_discrete_fit,
    "fb_sequence_zeros": fb_sequence_zeros,
    "fb_impedance_match": fb_impedance_match,
    "fb_delay_equalizer": fb_delay_equalizer,
    "fb_export_artifact": fb_export_artifact,
}


def dispatch_tool(name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute a FilterBench headless tool by name safely."""
    fn = _TOOL_DISPATCH.get(str(name or "").strip())
    if fn is None:
        return {"ok": False, "error": f"unknown tool {name!r}", "error_type": "KeyError"}
    try:
        return fn(**dict(arguments or {}))
    except TypeError as exc:
        return {"ok": False, "error": f"invalid arguments for {name}: {exc}", "error_type": "TypeError"}
    except Exception as exc:  # noqa: BLE001
        return _error_dict(exc)
