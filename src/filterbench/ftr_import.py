"""Pure-Python importer for legacy plain-text ``.ftr`` / ``.tfr`` filter files.

Parses classic ``key=value`` filter design files (lowpass, highpass, bandpass,
bandstop; passive LC, coupled-resonator, singly-terminated, active, and digital
IIR/FIR) into a validated :class:`~filterbench.project.FilterProject` ready for
synthesis, ABCD verification, schematic rendering, and PDF/SPICE export.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .core import Approximation, FilterType
from .project import FilterProject, default_params, default_ui_state, validate_project_dict

__all__ = [
    "FTR_EXTENSIONS",
    "FTRImportError",
    "FTRImportResult",
    "is_ftr_path",
    "parse_ftr_text",
    "load_ftr_file",
]

FTR_EXTENSIONS = (".ftr", ".tfr")


class FTRImportError(ValueError):
    """Raised when a ``.ftr`` / ``.tfr`` file cannot be parsed as a filter design."""


@dataclass
class FTRImportResult:
    """Result of importing a legacy ``.ftr`` / ``.tfr`` filter design file."""

    project: FilterProject
    source_name: str = ""
    warnings: list[str] = field(default_factory=list)
    summary: str = ""
    plot_fmin_hz: float | None = None
    plot_fmax_hz: float | None = None
    reference_elements: list[dict[str, Any]] = field(default_factory=list)


# 0-based approximation codes used by ``Basic_QType`` / ``ciritype`` (and 1-based ``FilterType``)
_APPROX_BY_ZERO_INDEX: dict[int, Approximation] = {
    0: Approximation.GAUSSIAN,
    1: Approximation.BESSEL,
    2: Approximation.BUTTERWORTH,
    3: Approximation.CHEBYSHEV1,
    4: Approximation.CHEBYSHEV2,
    5: Approximation.LEGENDRE,
    6: Approximation.ELLIPTIC,
}

_FTYPE_BY_CLASS: dict[int, FilterType] = {
    0: FilterType.LOWPASS,
    1: FilterType.HIGHPASS,
    2: FilterType.BANDPASS,
    3: FilterType.BANDSTOP,
}

# Case-sensitive SI prefix multipliers (note lowercase 'm' = milli, uppercase 'M' = mega)
_SI_PREFIX: dict[str, float] = {
    "f": 1e-15,
    "p": 1e-12,
    "n": 1e-9,
    "u": 1e-6,
    "µ": 1e-6,
    "μ": 1e-6,
    "m": 1e-3,
    "k": 1e3,
    "K": 1e3,
    "M": 1e6,
    "G": 1e9,
    "T": 1e12,
}

_NUM_UNIT_RE = re.compile(
    r"^\s*([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)\s*([A-Za-zµμΩ%]*)\s*$"
)


def is_ftr_path(path: str | Path) -> bool:
    """Return True if ``path`` has a ``.ftr`` or ``.tfr`` suffix."""
    return Path(path).suffix.lower() in FTR_EXTENSIONS


def _parse_ftr_number(raw: str | None, *, allow_inf: bool = True) -> float | None:
    """Parse a legacy numeric string with optional SI prefix and unit.

    Examples: ``"39MHz"`` -> ``39e6``, ``"18 MHz"`` -> ``18e6``,
    ``"3.9 M"`` -> ``3.9e6``, ``"50 Ohms"`` -> ``50.0``, ``"10 KOhms"`` -> ``1e4``,
    ``".08 dB"`` -> ``0.08``, ``"Inf"`` -> ``None``.
    """
    if raw is None:
        return None
    s = str(raw).strip()
    if not s or s == ".":
        return None
    low = s.lower()
    if low in ("inf", "+inf", "-inf", "∞", "infinity", "none", "ideal"):
        return None if allow_inf else float("inf")

    m = _NUM_UNIT_RE.match(s)
    if not m:
        return None
    val = float(m.group(1))
    if not math.isfinite(val):
        return None
    unit_raw = m.group(2)
    if not unit_raw:
        return val

    # Plain base units without SI prefix
    u_low = unit_raw.lower()
    if u_low in ("hz", "ohm", "ohms", "ω", "db", "f", "h", "s", "%"):
        return val

    # Special case: bare "m" could mean milli (as in "3.9 M" vs "5 m") — check prefix + remainder
    prefix = unit_raw[0]
    rest = unit_raw[1:].lower()
    if prefix in _SI_PREFIX and rest in ("", "hz", "ohm", "ohms", "ω", "f", "h", "s", "m"):
        return val * _SI_PREFIX[prefix]

    return val


def _parse_int(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        return int(float(s))
    except ValueError:
        return None


def _parse_key_values(text: str) -> tuple[dict[str, str], dict[str, str]]:
    """Parse ``key=value`` lines into ``(first_seen, last_seen)`` dictionaries.

    Top-level filter specifications appear before the ``CIR1=`` circuit dump;
    keeping first-seen values ensures top-level header settings are never
    clobbered by later duplicate keys while still allowing explicit lookups of
    circuit block keys like ``cirbw1`` or ``cirtyp[1]``.
    """
    first: dict[str, str] = {}
    last: dict[str, str] = {}
    for line in text.splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        if not k:
            continue
        v = v.strip()
        if k not in first:
            first[k] = v
        last[k] = v
    return first, last


def _extract_reference_elements(kv: dict[str, str]) -> list[dict[str, Any]]:
    """Extract embedded ``CIR1`` passive LC elements for verification/logging."""
    n_el = _parse_int(kv.get("CIR1"))
    if not n_el or n_el <= 0 or n_el > 128:
        return []
    elems: list[dict[str, Any]] = []
    for idx in range(1, n_el + 1):
        typ = _parse_int(kv.get(f"cirtyp[{idx}]"))
        ori = _parse_int(kv.get(f"cirori[{idx}]")) or 0  # 0=shunt, 1=series
        if typ is None:
            continue
        branch = "series" if ori == 1 else "shunt"
        if typ == 2:  # Capacitor
            val = _parse_ftr_number(kv.get(f"cirsiz[{idx}]"))
            if val is not None and val > 0:
                elems.append({"index": idx, "kind": f"C_{branch}", "value": val})
        elif typ == 3:  # Inductor
            val = _parse_ftr_number(kv.get(f"cirsiz[{idx}]"))
            if val is not None and val > 0:
                elems.append({"index": idx, "kind": f"L_{branch}", "value": val})
        elif typ in (4, 5):  # LC tank (4=series LC, 5=parallel LC)
            lv = _parse_ftr_number(kv.get(f"cirtl[{idx}]"))
            cv = _parse_ftr_number(kv.get(f"cirtc[{idx}]"))
            if lv is not None and cv is not None and lv > 0 and cv > 0:
                kind = "LpCp_series" if (typ == 5 and ori == 1) else "LsCs_shunt"
                elems.append({"index": idx, "kind": kind, "value": lv, "value2": cv})
    return elems


def _resolve_approximation(kv: dict[str, str], warnings: list[str]) -> Approximation:
    """Resolve FilterBench :class:`Approximation` from legacy numeric codes."""
    code_zero: int | None = None
    if kv.get("lbasicpanel") == "1" and "Basic_QType" in kv:
        code_zero = _parse_int(kv.get("Basic_QType"))
    if code_zero is None and "FilterType" in kv:
        ft = _parse_int(kv.get("FilterType"))
        if ft is not None and ft >= 1:
            code_zero = ft - 1
    if code_zero is None and "ciritype" in kv:
        code_zero = _parse_int(kv.get("ciritype"))

    if code_zero is None:
        warnings.append("Approximation type missing; defaulted to Butterworth.")
        return Approximation.BUTTERWORTH

    if code_zero in _APPROX_BY_ZERO_INDEX:
        approx = _APPROX_BY_ZERO_INDEX[code_zero]
        # Disambiguate Gaussian vs Bessel if explicit flags are present
        if code_zero == 0 and kv.get("besequi") == "1":
            return Approximation.BESSEL
        if code_zero == 1 and kv.get("gausTrans") == "1":
            return Approximation.GAUSSIAN
        return approx

    warnings.append(
        f"Unsupported approximation code ({code_zero}); mapped to Butterworth."
    )
    return Approximation.BUTTERWORTH


def _resolve_ftype(kv: dict[str, str], warnings: list[str]) -> FilterType:
    """Resolve lowpass / highpass / bandpass / bandstop response class."""
    fcls = _parse_int(kv.get("FilterClass"))
    if fcls in _FTYPE_BY_CLASS:
        return _FTYPE_BY_CLASS[fcls]
    if kv.get("cirlopas") == "1":
        return FilterType.LOWPASS
    if kv.get("cirhipas") == "1":
        return FilterType.HIGHPASS
    if kv.get("cirbpass") == "1":
        return FilterType.BANDPASS
    if kv.get("cirbstop") == "1":
        return FilterType.BANDSTOP
    warnings.append("Filter response class missing; defaulted to Lowpass.")
    return FilterType.LOWPASS


def _resolve_analog_mode(
    kv: dict[str, str],
    ftype: FilterType,
    approx: Approximation,
    warnings: list[str],
) -> str:
    """Resolve FilterBench ``analog_mode`` topology string."""
    if kv.get("active") == "1" and kv.get("passive") != "1":
        return "active"

    if kv.get("transline") == "1" and kv.get("passive") != "1":
        warnings.append(
            "Distributed transmission-line implementation is not supported; imported as lumped Passive LC."
        )

    topo_txt = (kv.get("Basic_ToposelectText") or "").strip().lower()
    fshunt = kv.get("Fshunt") == "1"
    fseries = kv.get("Fseries") == "1"

    if topo_txt:
        if "coupled resonator shunt c" in topo_txt:
            if ftype == FilterType.BANDPASS and approx in (
                Approximation.BUTTERWORTH,
                Approximation.CHEBYSHEV1,
                Approximation.BESSEL,
                Approximation.GAUSSIAN,
                Approximation.LEGENDRE,
            ):
                return "lc_coupled_shunt_c"
            warnings.append(
                f"Topology '{kv.get('Basic_ToposelectText')}' applies to all-pole Bandpass; mapped to classical LC."
            )
        elif "coupled resonator series c" in topo_txt:
            if ftype == FilterType.BANDPASS and approx in (
                Approximation.BUTTERWORTH,
                Approximation.CHEBYSHEV1,
                Approximation.BESSEL,
                Approximation.GAUSSIAN,
                Approximation.LEGENDRE,
            ):
                return "lc_coupled_series_c"
            warnings.append(
                f"Topology '{kv.get('Basic_ToposelectText')}' applies to all-pole Bandpass; mapped to classical LC."
            )
        elif "equal inductor" in topo_txt:
            if ftype == FilterType.BANDPASS:
                return "lc_equal_l"
            warnings.append(
                "Equal-Inductors topology applies to Bandpass; mapped to classical LC."
            )
        elif "singly terminated at load" in topo_txt:
            return "st_load"
        elif "singly terminated at source" in topo_txt:
            return "st_source"
        elif "minimum inductor" in topo_txt:
            # For LP: shunt-C-first (pi) minimizes inductors; for HP: series-C-first (t) minimizes inductors.
            return "lc_t" if ftype == FilterType.HIGHPASS else "lc_pi"
        elif "minimum capacitor" in topo_txt:
            return "lc_pi" if ftype == FilterType.HIGHPASS else "lc_t"
        elif "classical" in topo_txt:
            return "lc_pi" if fshunt else ("lc_t" if fseries else "lc_pi")
        else:
            fallback = "lc_pi" if fshunt else ("lc_t" if fseries else "lc_pi")
            warnings.append(
                f"Legacy topology '{kv.get('Basic_ToposelectText')}' mapped to closest supported LC ladder ({fallback})."
            )
            return fallback

    if kv.get("EqualInd") == "1" and ftype == FilterType.BANDPASS:
        return "lc_equal_l"
    if fshunt:
        return "lc_pi"
    if fseries:
        return "lc_t"
    return "lc_pi"


def _resolve_frequencies(
    kv: dict[str, str],
    ftype: FilterType,
    warnings: list[str],
) -> tuple[float, float, float]:
    """Return ``(cutoff_hz, cutoff2_hz, fstop_hz)`` in Hz."""
    is_basic = kv.get("lbasicpanel") == "1"
    f1_txt = kv.get("F1val")
    f2_txt = kv.get("F2val")

    if ftype == FilterType.LOWPASS:
        fc = _parse_ftr_number(kv.get("Basic_LowPassRequire[1]") if is_basic else None)
        if fc is None or fc <= 0:
            fc = _parse_ftr_number(f1_txt)
        if fc is None or fc <= 0:
            wc = _parse_ftr_number(kv.get("circutfr"))
            if wc and wc > 0:
                fc = wc / (2.0 * math.pi)
        if fc is None or fc <= 0:
            fc = 1e6
            warnings.append("Cutoff frequency missing; defaulted to 1 MHz.")

        fstop = _parse_ftr_number(kv.get("Basic_LowPassRequire[2]") if is_basic else None)
        if fstop is None or fstop <= fc:
            ws = _parse_ftr_number(kv.get("stopfreq"))
            if ws and ws / (2.0 * math.pi) > fc:
                fstop = ws / (2.0 * math.pi)
        if fstop is None or fstop <= fc:
            fstop = fc * 1.5
        return fc, max(fc * 2.0, fstop), fstop

    if ftype == FilterType.HIGHPASS:
        fc = _parse_ftr_number(kv.get("Basic_HighPassRequire[1]") if is_basic else None)
        if fc is None or fc <= 0:
            fc = _parse_ftr_number(f1_txt)
        if fc is None or fc <= 0:
            wc = _parse_ftr_number(kv.get("circutfr"))
            if wc and wc > 0:
                fc = wc / (2.0 * math.pi)
        if fc is None or fc <= 0:
            fc = 1e6
            warnings.append("Cutoff frequency missing; defaulted to 1 MHz.")

        fstop = _parse_ftr_number(kv.get("Basic_HighPassRequire[2]") if is_basic else None)
        if fstop is None or fstop <= 0 or fstop >= fc:
            fstop = fc * 0.5
        return fc, fc * 2.0, fstop

    # Bandpass or Bandstop: F1val is center frequency f0, F2val is bandwidth BW.
    # Exact geometric band edges: f1 = sqrt(f0^2 + (BW/2)^2) - BW/2, f2 = f1 + BW.
    req_prefix = "Basic_BandPassRequire" if ftype == FilterType.BANDPASS else "Basic_BandStopRequire"
    f0 = _parse_ftr_number(kv.get(f"{req_prefix}[1]") if is_basic else None)
    if f0 is None or f0 <= 0:
        f0 = _parse_ftr_number(f1_txt)
    bw = _parse_ftr_number(kv.get(f"{req_prefix}[2]") if is_basic else None)
    if bw is None or bw <= 0:
        bw = _parse_ftr_number(f2_txt)

    bw1_rad = _parse_ftr_number(kv.get("cirbw1")) or _parse_ftr_number(kv.get("cir_basbw1"))
    bw2_rad = _parse_ftr_number(kv.get("cirbw2")) or _parse_ftr_number(kv.get("cir_basbw2"))
    cir_f1 = (bw1_rad / (2.0 * math.pi)) if (bw1_rad and bw1_rad > 0) else None
    cir_f2 = (bw2_rad / (2.0 * math.pi)) if (bw2_rad and bw2_rad > 0) else None

    if f0 and f0 > 0 and bw and bw > 0:
        half_bw = 0.5 * bw
        f1 = math.sqrt(f0 * f0 + half_bw * half_bw) - half_bw
        f2 = f1 + bw
        # Prefer exact embedded cirbw1/cirbw2 if consistent with f0 & bw (within 1%)
        if (
            cir_f1 is not None
            and cir_f2 is not None
            and 0 < cir_f1 < cir_f2
            and abs(math.sqrt(cir_f1 * cir_f2) - f0) / f0 < 0.01
            and abs((cir_f2 - cir_f1) - bw) / bw < 0.01
        ):
            f1, f2 = cir_f1, cir_f2
    elif cir_f1 is not None and cir_f2 is not None and 0 < cir_f1 < cir_f2:
        f1, f2 = cir_f1, cir_f2
    else:
        f1, f2 = 1e6, 2e6
        warnings.append("Band edges missing; defaulted to 1 MHz – 2 MHz.")

    # Compute valid fstop_hz (outside band for BP, strictly inside rejection band for BS)
    sbw = _parse_ftr_number(kv.get(f"{req_prefix}[3]") if is_basic else None)
    if ftype == FilterType.BANDPASS:
        if sbw and sbw > (f2 - f1):
            f0_eff = math.sqrt(f1 * f2)
            fstop = math.sqrt(f0_eff * f0_eff + (0.5 * sbw) ** 2) + 0.5 * sbw
        else:
            fstop = f2 * 1.5
    else:
        fstop = math.sqrt(f1 * f2)

    return f1, f2, fstop


def parse_ftr_text(text: str, *, name: str = "") -> FTRImportResult:
    """Parse raw text of a legacy ``.ftr`` / ``.tfr`` filter design file."""
    if not isinstance(text, str) or not text.strip():
        raise FTRImportError("Filter file is empty.")

    kv_first, kv_last = _parse_key_values(text)
    if not kv_first:
        raise FTRImportError("No key=value records found in filter file.")

    # Verify recognizable filter header / key structure
    has_sig = (
        "LegacyFTR" in kv_first
        or ("FilterType" in kv_first and "FilterClass" in kv_first)
        or ("Basic_QType" in kv_first and "Basic_BasOrd" in kv_first)
        or ("ciritype" in kv_first and "cirnorder" in kv_first)
    )
    if not has_sig:
        raise FTRImportError(
            "Unrecognized filter file format (missing FilterType/FilterClass/Order fields)."
        )

    # Merge header keys (first-seen priority) with circuit keys only where header lacks them
    kv = dict(kv_last)
    kv.update(kv_first)

    warnings: list[str] = []
    params = default_params()
    ui_state = default_ui_state()

    is_digital = kv.get("digital") == "1" or kv.get("AnalogorDigital") == "1"
    is_fir = is_digital and kv.get("IIRFIR") == "1"
    if is_fir:
        params["domain"] = "fir"
    elif is_digital:
        params["domain"] = "iir"
    else:
        params["domain"] = "analog"

    approx = _resolve_approximation(kv, warnings)
    ftype = _resolve_ftype(kv, warnings)
    params["approx"] = approx.value
    params["ftype"] = ftype.value

    # Order
    is_basic = kv.get("lbasicpanel") == "1"
    order = _parse_int(kv.get("Basic_BasOrd") if is_basic else None)
    if order is None or order <= 0:
        order = _parse_int(kv.get("Order"))
    if order is None or order <= 0:
        order = _parse_int(kv.get("cirnorder"))
    if order is None or order <= 0:
        order = 4
        warnings.append("Filter order missing; defaulted to N=4.")
    params["order"] = max(1, min(32, int(order)))

    # Frequencies
    f1_hz, f2_hz, fstop_hz = _resolve_frequencies(kv, ftype, warnings)
    params["cutoff_hz"] = max(1e-6, min(1e12, float(f1_hz)))
    params["cutoff2_hz"] = max(1e-6, min(1e12, float(f2_hz)))
    params["fstop_hz"] = max(1e-6, min(1e12, float(fstop_hz)))

    # Passband ripple Rp (dB)
    rp = _parse_ftr_number(kv.get("Basic_requirements[1]") if is_basic else None)
    if rp is None or rp <= 0:
        rp = _parse_ftr_number(kv.get("Ripple"))
    if rp is None or rp <= 0:
        cdb = _parse_ftr_number(kv.get("cirdbrip"))
        if cdb is not None and abs(cdb) > 0:
            rp = abs(cdb)
    if rp is not None and rp > 0:
        params["rp_db"] = max(1e-4, min(20.0, float(rp)))

    # Stopband attenuation Rs (dB)
    rs = _parse_ftr_number(kv.get("Basic_requirements[2]") if is_basic else None)
    if rs is None or rs <= 0:
        rs = _parse_ftr_number(kv.get("F3val"))
    if rs is None or rs <= 0:
        rs = _parse_ftr_number(kv.get("cirstopdb")) or _parse_ftr_number(kv.get("stopdb"))
    if rs is not None and rs > 0:
        params["rs_db"] = max(0.5, min(200.0, float(rs)))

    # Source R_S and Load R_L impedances
    r_gen = _parse_ftr_number(kv.get("GenResis"))
    if r_gen is None or r_gen <= 0:
        r_gen = _parse_ftr_number(kv.get("Basic_requirements[3]")) or _parse_ftr_number(kv.get("cirrg"))
    r_load = _parse_ftr_number(kv.get("LoadResis")) or _parse_ftr_number(kv.get("cirrl"))
    if r_gen is not None and r_gen > 0:
        params["r0"] = max(0.01, min(1e7, float(r_gen)))
    if r_load is not None and r_load > 0:
        r_load_clamped = max(0.01, min(1e7, float(r_load)))
        is_equal_rl = abs(r_load_clamped - params["r0"]) <= 1e-3 * max(params["r0"], r_load_clamped)
        params["r_load"] = params["r0"] if is_equal_rl else r_load_clamped
        params["r_load_linked"] = is_equal_rl
    else:
        params["r_load"] = params["r0"]
        params["r_load_linked"] = True

    # Finite inductor/capacitor Q
    q_l = _parse_ftr_number(kv.get("Basic_requirements[4]") if is_basic else None)
    if q_l is None:
        q_l = _parse_ftr_number(kv.get("Lqdef"))
    if q_l is None:
        cq = _parse_ftr_number(kv.get("cirqind"))
        if cq is not None and cq > 0:
            q_l = cq
    if q_l is not None and q_l >= 1.0:
        params["use_ql"] = True
        params["ql"] = max(1.0, min(1e6, float(q_l)))
    else:
        params["use_ql"] = False

    q_c = _parse_ftr_number(kv.get("Basic_requirements[5]") if is_basic else None)
    if q_c is None:
        q_c = _parse_ftr_number(kv.get("Cqdef"))
    if q_c is None:
        cq = _parse_ftr_number(kv.get("cirqcap"))
        if cq is not None and cq > 0:
            q_c = cq
    if q_c is not None and q_c >= 1.0:
        params["use_qc"] = True
        params["qc"] = max(1.0, min(1e6, float(q_c)))
    else:
        params["use_qc"] = False

    params["q_const"] = True

    # Topology / analog mode
    if params["domain"] == "analog":
        params["analog_mode"] = _resolve_analog_mode(kv, ftype, approx, warnings)
    else:
        fs = _parse_ftr_number(kv.get("SampFreq"))
        if fs is None or fs <= 0:
            fs = max(params["cutoff2_hz"], params["cutoff_hz"]) * 10.0
            warnings.append("Sample rate missing; inferred from cutoff frequency.")
        params["fs_hz"] = max(1e-3, min(1e12, float(fs)))
        if params["domain"] == "fir":
            taps = _parse_int(kv.get("Basic_FIRtaps") if is_basic else None) or _parse_int(kv.get("FIRtaps")) or 65
            taps = max(3, min(2001, int(taps)))
            if ftype in (FilterType.HIGHPASS, FilterType.BANDSTOP) and taps % 2 == 0:
                taps = min(2001, taps + 1)
            params["fir_taps"] = taps
        else:
            dig_t = _parse_int(kv.get("DigType")) or 0
            params["iir_method"] = {0: "bilinear", 1: "impulse_invariance", 2: "matched_z"}.get(
                dig_t, "bilinear"
            )

    # Optional plot frequency bounds & linear/log preference
    fmin = _parse_ftr_number(kv.get("MinBasicFreq") if is_basic else None) or _parse_ftr_number(kv.get("MinFreq"))
    fmax = _parse_ftr_number(kv.get("MaxBasicFreq") if is_basic else None) or _parse_ftr_number(kv.get("MaxFreq"))
    plot_fmin = fmin if (fmin and fmax and 0 < fmin < fmax) else None
    plot_fmax = fmax if (fmin and fmax and 0 < fmin < fmax) else None
    if kv.get("Logdef") == "0":
        ui_state["lin_freq"] = True

    ref_elements = _extract_reference_elements(kv)
    proj_name = name.strip() or "Imported Filter"
    notes_lines = [f"Imported from legacy filter file: {proj_name}"]
    if ref_elements:
        notes_lines.append(f"Embedded reference elements: {len(ref_elements)}")
    if warnings:
        notes_lines.append("Import notes: " + "; ".join(warnings))

    raw_dict = {
        "schema_version": 1,
        "app": "FilterBench",
        "name": proj_name,
        "notes": "\n".join(notes_lines),
        "params": params,
        "ui_state": ui_state,
    }
    validated = validate_project_dict(raw_dict)
    project = FilterProject.from_dict(validated)

    # Concise summary string
    if ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
        f_desc = f"{params['cutoff_hz'] / 1e6:.4g}–{params['cutoff2_hz'] / 1e6:.4g} MHz" if params["cutoff_hz"] >= 1e5 else f"{params['cutoff_hz']:.4g}–{params['cutoff2_hz']:.4g} Hz"
    else:
        f_desc = f"{params['cutoff_hz'] / 1e6:.4g} MHz" if params["cutoff_hz"] >= 1e5 else f"{params['cutoff_hz']:.4g} Hz"
    if params["r_load_linked"] or abs(params["r_load"] - params["r0"]) <= 1e-9 * max(params["r0"], params["r_load"]):
        r_desc = f"R0={params['r0']:g} Ω"
    else:
        r_desc = f"R_S={params['r0']:g} Ω, R_L={params['r_load']:g} Ω"
    summary = (
        f"{approx.value.title()} {ftype.value.title()} N={params['order']} "
        f"({f_desc}, {r_desc}, mode={params['analog_mode']})"
    )

    return FTRImportResult(
        project=project,
        source_name=proj_name,
        warnings=warnings,
        summary=summary,
        plot_fmin_hz=plot_fmin,
        plot_fmax_hz=plot_fmax,
        reference_elements=ref_elements,
    )


def load_ftr_file(path: str | Path) -> FTRImportResult:
    """Read and parse a ``.ftr`` / ``.tfr`` filter design file from disk."""
    p = Path(path)
    if not p.is_file():
        raise FTRImportError(f"Filter file not found: {p}")
    try:
        raw_bytes = p.read_bytes()
    except OSError as exc:
        raise FTRImportError(f"Cannot read filter file {p}: {exc}") from exc
    if b"\x00" in raw_bytes[:4096]:
        raise FTRImportError(f"File '{p.name}' appears to be binary, not a plain-text .ftr/.tfr file.")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        text = raw_bytes.decode("latin-1")
    return parse_ftr_text(text, name=p.stem)
