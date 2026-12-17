"""File-format I/O: Touchstone .s2p export/import and SPICE netlists.

Touchstone (v1.0 syntax, universally readable):

    ! comment
    # HZ S RI R 50
    f  Re(S11) Im(S11) Re(S21) Im(S21) Re(S12) Im(S12) Re(S22) Im(S22)

The 2-port data order is the documented Touchstone quirk: **column-major —
S11, S21, S12, S22** ("21" precedes "12"), unlike the row-major order every
larger n-port uses.  A transposing writer would silently swap S21/S12; the
test-suite pins the order with an *asymmetric* (even-order) ladder where
S11 ≠ S22, so a transpose cannot hide.  The reader (:func:`read_touchstone`)
mirrors the same order and accepts all three v1 notations (RI, MA, DB) and
all four frequency units (HZ/KHZ/MHZ/GHZ); v2 keyword files and >=3-port
files are refused honestly rather than mis-parsed.

SPICE netlist: source → termination → element chain → load, with an `.ac`
sweep line ready for ngspice/LTspice.  Element values use SPICE engineering
suffixes (MEG/K//M/U/N/P/F — note SPICE's M is milli, hence MEG for 1e6).

Both directions cover the passive LC ladders (the class FilterBench synthesizes
as true 2-port networks).  Active op-amp cascades export too
(:func:`active_spice_netlist` / :func:`write_active_spice`): ideal op-amps
as E sources, inverting gain blocks as G+E pairs, passive stages behind
unity buffers, and MFB band-pass sections as their exactly-equivalent
Tow-Thomas blocks.  Every written netlist is simulated back through
:mod:`filterbench.spice_sim` and compared against the cascade's transfer
function before it ships — the export is a measurement, not a label.
"""
from __future__ import annotations

import datetime
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .lc import LCLadder, ladder_abcd
from .spice_sim import (SpiceParseError, SpiceSingularError,
                        SpiceVerificationError, parse_spice_netlist)

__all__ = ["ladder_s_matrix", "write_touchstone_s2p", "write_spice_netlist",
           "TouchstoneData", "read_touchstone", "interp_touchstone",
           "active_spice_netlist", "write_active_spice",
           "verify_active_spice", "timestamp_tag", "timestamped_filename"]


def timestamp_tag(now: datetime.datetime | None = None) -> str:
    """Return a filesystem-safe local date/time stamp ``YYYYMMDD_HHMMSS``."""
    return (now or datetime.datetime.now()).strftime("%Y%m%d_%H%M%S")


def timestamped_filename(
    stem: str,
    ext: str,
    *,
    now: datetime.datetime | None = None,
) -> str:
    """Build ``<stem>_YYYYMMDD_HHMMSS<ext>`` for generated FilterBench files.

    Avoids duplicating a timestamp if ``stem`` already ends with ``_YYYYMMDD_HHMMSS``.
    """
    clean_stem = re.sub(r"[^A-Za-z0-9._-]+", "_", stem.strip()).strip("_") or "filterbench"
    clean_ext = ext if (not ext or ext.startswith(".")) else f".{ext}"
    if re.search(r"_\d{8}_\d{6}$", clean_stem):
        return f"{clean_stem}{clean_ext}"
    return f"{clean_stem}_{timestamp_tag(now)}{clean_ext}"


def ladder_s_matrix(ladder: LCLadder, f_hz) -> np.ndarray:
    """Complex S-matrix (shape ``(n_freq, 2, 2)``) of the terminated ladder.

    Port 1 = source side (referenced to R_S), port 2 = load side (referenced
    to R_L).  For the reciprocal ladder S12 = S21 exactly; for a lossless
    ladder |S11|² + |S21|² = 1 (checked in the tests).
    """
    f_hz = np.asarray(f_hz, dtype=float)
    s = 2j * np.pi * f_hz
    total = ladder_abcd(ladder, s)
    a, b = total[..., 0, 0], total[..., 0, 1]
    c, d = total[..., 1, 0], total[..., 1, 1]
    rs, rl = ladder.r_source, ladder.r_load

    # Exact resonances make these divisions singular (see ladder_transfer);
    # non-finite results there are expected — write_touchstone_s2p raises on
    # them rather than writing nan.
    with np.errstate(divide="ignore", invalid="ignore"):
        # port-1 input impedance with port 2 loaded by R_L
        z_in1 = (a * rl + b) / (c * rl + d)
        s11 = (z_in1 - rs) / (z_in1 + rs)

        # forward transmission: power-wave S21 with G_T = |S21|²
        h = 1.0 / ((a + rs * c) + (b + rs * d) / rl)
        s21 = 2.0 * np.sqrt(rs / rl) * h

        # port-2 input impedance with port 1 loaded by R_S (reverse the
        # network: reciprocal ABCD reverses to [[D, B], [C, A]])
        z_in2 = (d * rs + b) / (c * rs + a)
        s22 = (z_in2 - rl) / (z_in2 + rl)

    smat = np.zeros(f_hz.shape + (2, 2), dtype=complex)
    smat[..., 0, 0] = s11
    smat[..., 0, 1] = s21            # S12 = S21 (reciprocity)
    smat[..., 1, 0] = s21
    smat[..., 1, 1] = s22
    return smat


def write_touchstone_s2p(ladder: LCLadder, f_hz, path: str | Path,
                         comment: str = "FilterBench LC ladder S-parameters",
                         ) -> Path:
    """Write a Touchstone v1.0 ``.s2p`` (Hz, real/imaginary, single R).

    Raises ValueError when R_S ≠ R_L: v1.0 allows only one reference
    resistance, and silently picking one would mis-reference the other port.
    """
    if not (
        math.isfinite(ladder.r_source)
        and math.isfinite(ladder.r_load)
        and ladder.r_source > 0.0
        and ladder.r_load > 0.0
        and math.isclose(ladder.r_source, ladder.r_load, rel_tol=1e-9, abs_tol=0.0)
    ):
        raise ValueError(
            f"Touchstone v1.0 supports a single reference resistance; got "
            f"R_S={ladder.r_source:g} ≠ R_L={ladder.r_load:g}. Use equally "
            "terminated ladders for .s2p export.")
    f_hz = np.asarray(f_hz, dtype=float)
    if f_hz.ndim != 1 or len(f_hz) < 1:
        raise ValueError("f_hz must be a 1-D sweep")
    if not np.all(np.isfinite(f_hz)) or bool(np.any(f_hz < 0.0)):
        raise ValueError("Touchstone frequencies must be finite and non-negative")
    if len(f_hz) > 1 and not np.all(np.diff(f_hz) > 0):
        raise ValueError("Touchstone requires strictly increasing frequencies")
    smat = ladder_s_matrix(ladder, f_hz)
    if not np.all(np.isfinite(smat)):
        bad = np.nonzero(~np.all(np.isfinite(smat), axis=(1, 2)))[0]
        raise ValueError(
            f"S-parameters are non-finite at {len(bad)} sweep point(s), "
            f"first at f = {f_hz[bad[0]]:g} Hz — the sweep hits a network "
            "resonance (e.g. the exact geometric center of a bandstop "
            "notch, where the nominal ladder's tank impedance diverges). "
            "Drop that frequency from the sweep; the neighbors carry the "
            "notch depth.")

    path = Path(path)
    r0 = ladder.r_source
    comment_lines = [f"! {ln}" for ln in str(comment).splitlines()] or ["! FilterBench"]
    lines = [*comment_lines,
             f"# HZ S RI R {r0:g}",
             "! freq ReS11 ImS11 ReS21 ImS21 ReS12 ImS12 ReS22 ImS22"]
    for f, m in zip(f_hz, smat):
        # column-major 2-port order: S11, S21, S12, S22 (S21 = m[1,0] comes
        # before S12 = m[0,1]; equal here by reciprocity, but the slots must
        # be spec-correct for any matrix)
        vals = (m[0, 0], m[1, 0], m[0, 1], m[1, 1])
        row = [f"{f:.10e}"]
        for v in vals:
            row.append(f"{v.real: .10e}")
            row.append(f"{v.imag: .10e}")
        lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# SPICE engineering suffixes.  M is milli in SPICE — 1e6 must be written MEG.
# Lowercase for sub-unit suffixes (m/u/n/p/f) keeps netlists human-readable
# ("4.9m" never reads as mega); SPICE is case-insensitive, K/MEG stay
# uppercase by convention.
_SPICE_SCALES = ((1e12, "T"), (1e9, "G"), (1e6, "MEG"), (1e3, "K"),
                 (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"),
                 (1e-12, "p"), (1e-15, "f"))


def _spice_value(v: float, sig: int = 6) -> str:
    """Format *v* (positive, SI units) with a SPICE engineering suffix.

    ``sig`` is the mantissa's significant digits: 6 (the default) keeps
    the human-readable LC-ladder netlists compact; the active-cascade
    exporter passes 17, which round-trips a float64 exactly, so simulated
    element values match the in-memory ones to the last ulp.
    """
    if v <= 0 or not np.isfinite(v):
        raise ValueError("SPICE element values must be positive and finite")
    if v >= 1e15:
        # Beyond tera: plain scientific notation (never emit "1e+06T")
        return f"{v:.{sig}e}"
    for scale, suffix in _SPICE_SCALES:
        if v >= scale:
            return f"{v / scale:.{sig}g}{suffix}"
    # below femto: plain scientific notation
    return f"{v:.{sig}e}"


def write_spice_netlist(ladder: LCLadder, path: str | Path,
                        ac_decades: int = 100,
                        f_lo_ratio: float = 0.01,
                        f_hi_ratio: float = 100.0,
                        sig: int = 6) -> Path:
    """Write a SPICE netlist of the ladder with an ``.ac`` sweep line.

    Emits finite inductor ``r_series`` and capacitor ``r_esr`` as explicit
    series loss resistors so lossy ladders simulate identically to the
    in-memory ABCD model.  Also handles shorted sources (``r_source == 0``)
    and open loads (``r_load == inf``) cleanly.
    """
    path = Path(path)
    els = ladder.elements
    same_term = (
        ladder.r_source == ladder.r_load
        or math.isclose(ladder.r_source, ladder.r_load, rel_tol=1e-9, abs_tol=0.0)
    )
    term = (f"R_S=R_L={ladder.r_source:g} ohm"
            if same_term else
            f"R_S={ladder.r_source:g}, R_L={ladder.r_load:g} ohm")
    is_bal = bool(getattr(ladder, "balanced", False))
    bal_tag = " [Balanced Differential]" if is_bal else ""
    if ladder.is_band:
        f1, f2 = ladder.band
        head = (f"* FilterBench: {ladder.response} LC ladder{bal_tag}, "
                f"N={ladder.order}, f1={f1:g} Hz, f2={f2:g} Hz, "
                f"f0={ladder.cutoff_hz:g} Hz, {term}")
    else:
        head = (f"* FilterBench: {ladder.response} LC ladder{bal_tag}, "
                f"N={ladder.order}, fc={ladder.cutoff_hz:g} Hz, {term}")

    def _c_par(l_val: float, srf: float | None) -> float:
        if srf is None:
            return 0.0
        w_srf = 2.0 * math.pi * srf
        return 1.0 / (w_srf * w_srf * l_val)

    def _emit_ind(tag: str, a: str, b: str, l_val: float, r_tot: float, c_par: float, out_lines: list[str]) -> None:
        if r_tot > 0.0:
            lm = f"il{tag}_r"
            out_lines.append(f"L{tag} {a} {lm} {_spice_value(l_val, sig)}")
            out_lines.append(f"RLs{tag} {lm} {b} {_spice_value(r_tot, sig)}")
        else:
            out_lines.append(f"L{tag} {a} {b} {_spice_value(l_val, sig)}")
        if c_par > 0.0:
            out_lines.append(f"Cpar{tag} {a} {b} {_spice_value(c_par, sig)}")

    def _emit_cap(tag: str, a: str, b: str, c_val: float, r_esr: float, esl: float, out_lines: list[str]) -> None:
        cur_n = a
        if r_esr > 0.0 and esl > 0.0:
            n_r = f"ic{tag}_r"
            n_l = f"ic{tag}_l"
            out_lines.append(f"C{tag} {cur_n} {n_r} {_spice_value(c_val, sig)}")
            out_lines.append(f"RCs{tag} {n_r} {n_l} {_spice_value(r_esr, sig)}")
            out_lines.append(f"Lesl{tag} {n_l} {b} {_spice_value(esl, sig)}")
        elif r_esr > 0.0:
            n_r = f"ic{tag}_r"
            out_lines.append(f"C{tag} {cur_n} {n_r} {_spice_value(c_val, sig)}")
            out_lines.append(f"RCs{tag} {n_r} {b} {_spice_value(r_esr, sig)}")
        elif esl > 0.0:
            n_l = f"ic{tag}_l"
            out_lines.append(f"C{tag} {cur_n} {n_l} {_spice_value(c_val, sig)}")
            out_lines.append(f"Lesl{tag} {n_l} {b} {_spice_value(esl, sig)}")
        else:
            out_lines.append(f"C{tag} {cur_n} {b} {_spice_value(c_val, sig)}")

    if is_bal:
        # Differential excitation: V(inp) - V(inn) = 1.0 AC with clean ground center-tap.
        lines = [head, "VSp inp 0 AC 0.5", "VSn inn 0 AC -0.5"]
        if ladder.r_source > 0.0 and math.isfinite(ladder.r_source):
            rs_half = 0.5 * ladder.r_source
            lines.append(f"RSa inp p1 {rs_half:.{sig}g}")
            lines.append(f"RSb inn m1 {rs_half:.{sig}g}")
            prev_p, prev_m = "p1", "m1"
            node = 1
        else:
            prev_p, prev_m = "inp", "inn"
            node = 0
        for k, el in enumerate(els, start=1):
            r_l_tot = el.r_series + el.dcr_ohm
            rs_c = el.r_esr
            cpar_el = _c_par(el.value, el.srf_hz) if el.kind.startswith("L") else 0.0
            esl_el = el.esl_h
            if el.kind == "LpCp_series":
                node += 1
                nxt_p, nxt_m = f"p{node}", f"m{node}"
                l_rail, c_rail = 0.5 * el.value, 2.0 * el.value2
                for side_tag, p0, p1 in (("a", prev_p, nxt_p), ("b", prev_m, nxt_m)):
                    _emit_ind(f"{k}{side_tag}", p0, p1, l_rail, 0.5 * r_l_tot, 2.0 * cpar_el, lines)
                    _emit_cap(f"{k}{side_tag}", p0, p1, c_rail, 0.5 * rs_c, 0.5 * esl_el, lines)
                prev_p, prev_m = nxt_p, nxt_m
            elif el.kind == "LsCs_shunt":
                node += 1
                mx = f"d{node}"
                _emit_ind(f"{k}", prev_p, mx, el.value, r_l_tot, cpar_el, lines)
                _emit_cap(f"{k}", mx, prev_m, el.value2, rs_c, esl_el, lines)
            elif el.kind.endswith("series"):
                node += 1
                nxt_p, nxt_m = f"p{node}", f"m{node}"
                if el.kind == "L_series":
                    for side_tag, p0, p1 in (("a", prev_p, nxt_p), ("b", prev_m, nxt_m)):
                        _emit_ind(f"{k}{side_tag}", p0, p1, 0.5 * el.value, 0.5 * r_l_tot, 2.0 * cpar_el, lines)
                else:
                    for side_tag, p0, p1 in (("a", prev_p, nxt_p), ("b", prev_m, nxt_m)):
                        _emit_cap(f"{k}{side_tag}", p0, p1, 2.0 * el.value, 0.5 * rs_c, 0.5 * esl_el, lines)
                prev_p, prev_m = nxt_p, nxt_m
            else:  # differential shunt between prev_p and prev_m
                if el.kind == "L_shunt":
                    _emit_ind(f"{k}", prev_p, prev_m, el.value, r_l_tot, cpar_el, lines)
                else:
                    _emit_cap(f"{k}", prev_p, prev_m, el.value, rs_c, esl_el, lines)
        if math.isfinite(ladder.r_load) and ladder.r_load > 0.0:
            lines.append(f"RL {prev_p} {prev_m} {ladder.r_load:.{sig}g}")
        f_lo = ladder.cutoff_hz * f_lo_ratio
        f_hi = ladder.cutoff_hz * f_hi_ratio
        lines.append(f".ac dec {ac_decades} {f_lo:.6g} {f_hi:.6g}")
        lines.append(f".print ac vm({prev_p},{prev_m}) vp({prev_p},{prev_m})")
        lines.append(".end")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    lines = [head, "VS in 0 AC 1"]
    if ladder.r_source > 0.0 and math.isfinite(ladder.r_source):
        lines.append(f"RS in n1 {ladder.r_source:.{sig}g}")
        prev = "n1"
        node = 1
    else:
        prev = "in"
        node = 0
    for k, el in enumerate(els, start=1):
        r_l_tot = el.r_series + el.dcr_ohm
        rs_c = el.r_esr
        cpar_el = _c_par(el.value, el.srf_hz) if el.kind.startswith("L") else 0.0
        esl_el = el.esl_h
        if el.kind == "LpCp_series":
            node += 1
            nxt = f"n{node}"
            _emit_ind(f"{k}", prev, nxt, el.value, r_l_tot, cpar_el, lines)
            _emit_cap(f"{k}", prev, nxt, el.value2, rs_c, esl_el, lines)
            prev = nxt
        elif el.kind == "LsCs_shunt":
            node += 1
            mx = f"n{node}"
            _emit_ind(f"{k}", prev, mx, el.value, r_l_tot, cpar_el, lines)
            _emit_cap(f"{k}", mx, "0", el.value2, rs_c, esl_el, lines)
        elif el.kind.endswith("series"):
            node += 1
            nxt = f"n{node}"
            if el.kind == "L_series":
                _emit_ind(f"{k}", prev, nxt, el.value, r_l_tot, cpar_el, lines)
            else:
                _emit_cap(f"{k}", prev, nxt, el.value, rs_c, esl_el, lines)
            prev = nxt
        else:                                    # shunt
            if el.kind == "L_shunt":
                _emit_ind(f"{k}", prev, "0", el.value, r_l_tot, cpar_el, lines)
            else:
                _emit_cap(f"{k}", prev, "0", el.value, rs_c, esl_el, lines)
    if math.isfinite(ladder.r_load) and ladder.r_load > 0.0:
        lines.append(f"RL {prev} 0 {ladder.r_load:.{sig}g}")
    f_lo = ladder.cutoff_hz * f_lo_ratio
    f_hi = ladder.cutoff_hz * f_hi_ratio
    lines.append(f".ac dec {ac_decades} {f_lo:.6g} {f_hi:.6g}")
    lines.append(f".print ac vm({prev}) vp({prev})")
    lines.append(".end")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Active-stage SPICE export (op-amp cascade -> simulation-verified netlist)
# ---------------------------------------------------------------------------

# The model disclosures, as netlist comment lines.  Everything here is a
# *modeling choice* the reader is entitled to know about; nothing is hidden
# in a macromodel's guts.
_ACTIVE_MODEL_NOTES = (
    "* Model (disclosed in full — nothing hidden in macromodel guts):",
    "* - ideal op-amps are E sources (VCVS).  Inverting gain blocks are G+E",
    "*   pairs: a VCCS whose control draws zero input current (exactly the",
    "*   ideal op-amp input), plus a resistor and a unity E buffer.",
    "*   Current direction for I/G: positive current flows from n+ through",
    "*   the source to n- (ngspice manual 4.1 / 4.2.1 convention).",
    "* - passive CR/RC stages drive a unity-gain E buffer: the cascade's",
    "*   product contract assumes every stage is driven by an ideal source.",
    "*   Left raw, adjacent passive stages load each other (measured: two",
    "*   chained CR-HP sections at the engine's own values deviate up to",
    "*   43% from the verified product, Q 0.43 -> 31).",
    "* - MFB band-pass stages export as an equivalent Tow-Thomas block",
    "*   (3 op-amps): identical s-domain polynomial (verified to <=2e-16",
    "*   against the MFB stage polynomial).  The physical 1-op-amp MFB",
    "*   needs an s-dependent nullor constraint (virtual ground that sinks",
    "*   zero input current) which static R/C/E/G sources cannot express",
    "*   exactly, so the equivalent block carries the export.",
)


def _v(v: float) -> str:
    """Full-precision SPICE value (17 significant digits round-trip f64)."""
    return _spice_value(v, 17)


def _feature_span(cascade, lo_ratio: float = 0.01,
                  hi_ratio: float = 100.0) -> tuple[float, float]:
    """Sweep span in Hz, mirroring :meth:`ActiveCascade.verify`'s grid
    convention: the prototype's nonzero feature frequencies (|poles|,
    |zeros|) scaled by *lo_ratio* .. *hi_ratio*.  Both the written ``.ac``
    line and the verification grid use this one span."""
    feats = [abs(v) for v in np.concatenate(
        [np.abs(np.asarray(cascade.poles, complex)),
         np.abs(np.asarray(cascade.zeros, complex))]) if abs(v) > 0]
    if feats:
        w_lo, w_hi = min(feats) * lo_ratio, max(feats) * hi_ratio
    else:
        w_lo, w_hi = 1e-2, 1e2
    return w_lo / (2 * math.pi), w_hi / (2 * math.pi)


def _emit_sk_lp(st, k: int, vin: str, lines: list[str]) -> str:
    """Sallen-Key LP: Vin--R1--A--R2--B(V+); C1 A->Vout, C2 B->0, Vout=K·V(B).

    Nodal check (equal to :meth:`SallenKeyLP.h` exactly): node B gives
    V_A = V_B·(1+sR2C2); KCL at A then yields
    V_out/V_in = K / (s²R1R2C1C2 + s(R1C1(1−K)+R1C2+R2C2) + 1).
    """
    a, b, o = f"a{k}", f"b{k}", f"o{k}"
    lines += [
        f"R1{k} {vin} {a} {_v(st.R1)}",
        f"R2{k} {a} {b} {_v(st.R2)}",
        f"C1{k} {a} {o} {_v(st.C1)}",
        f"C2{k} {b} 0 {_v(st.C2)}",
        f"E{k} {o} 0 {b} 0 {_v(st.K)}",
    ]
    return o


def _emit_sk_hp(st, k: int, vin: str, lines: list[str]) -> str:
    """Sallen-Key HP (LP dual): Vin--C1--A--C2--B(V+); R1 A->Vout, R2 B->0.

    KCL at B: V_A = V_B·(1+1/(sR2C2)); KCL at A then yields
    V_out/V_in = K·R1R2C1C2·s² / (s²R1R2C1C2 + s(R1C1+R1C2+R2C2(1−K))+1).
    """
    a, b, o = f"a{k}", f"b{k}", f"o{k}"
    lines += [
        f"C1{k} {vin} {a} {_v(st.C1)}",
        f"C2{k} {a} {b} {_v(st.C2)}",
        f"R1{k} {a} {o} {_v(st.R1)}",
        f"R2{k} {b} 0 {_v(st.R2)}",
        f"E{k} {o} 0 {b} 0 {_v(st.K)}",
    ]
    return o


def _emit_first_order_hp(st, k: int, vin: str, lines: list[str]) -> str:
    """Passive CR high-pass + disclosed unity buffer (isolation)."""
    n, o = f"n{k}", f"o{k}"
    lines += [
        f"Cp{k} {vin} {n} {_v(st.C)}",
        f"Rp{k} {n} 0 {_v(st.R)}",
        f"Eb{k} {o} 0 {n} 0 1",
    ]
    return o


def _emit_first_order_rc(st, k: int, vin: str, lines: list[str]) -> str:
    """Passive RC low-pass + disclosed unity buffer (isolation)."""
    n, o = f"n{k}", f"o{k}"
    lines += [
        f"Rp{k} {vin} {n} {_v(st.R)}",
        f"Cp{k} {n} 0 {_v(st.C)}",
        f"Eb{k} {o} 0 {n} 0 1",
    ]
    return o


def _emit_notch(st, k: int, vin: str, lines: list[str]) -> str:
    """Notch section: SK-LP leg + SK-HP leg + G+E inverting summer.

    Summer KCL at ``sm``: V(ol)/Ra + V(oh)/Rb + V(sm)/Rf = 0, so
    V(o) = −Rf·(V(ol)/Ra + V(oh)/Rb), which with the two SK legs equals
    :meth:`NotchSection.h` exactly: −K(Rf/Ra + Rf·a0·s²/Rb)/D(s).
    """
    lp, hp = st.lp, st.hp
    al, bl, ol = f"al{k}", f"bl{k}", f"ol{k}"
    ah, bh, oh = f"ah{k}", f"bh{k}", f"oh{k}"
    sm, o = f"sm{k}", f"o{k}"
    lines += [
        f"Rl1{k} {vin} {al} {_v(lp.R1)}",
        f"Rl2{k} {al} {bl} {_v(lp.R2)}",
        f"Cl1{k} {al} {ol} {_v(lp.C1)}",
        f"Cl2{k} {bl} 0 {_v(lp.C2)}",
        f"Elp{k} {ol} 0 {bl} 0 {_v(lp.K)}",
        f"Ch1{k} {vin} {ah} {_v(hp.C1)}",
        f"Ch2{k} {ah} {bh} {_v(hp.C2)}",
        f"Rh1{k} {ah} {oh} {_v(hp.R1)}",
        f"Rh2{k} {bh} 0 {_v(hp.R2)}",
        f"Ehp{k} {oh} 0 {bh} 0 {_v(hp.K)}",
        f"Ga{k} {sm} 0 {ol} 0 {_v(1.0 / st.Ra)}",
        f"Gb{k} {sm} 0 {oh} 0 {_v(1.0 / st.Rb)}",
        f"Rf{k} {sm} 0 {_v(st.Rf)}",
        f"Es{k} {o} 0 {sm} 0 1",
    ]
    return o


def _emit_tow_thomas(tt, output: str, k: int, vin: str, lines: list[str]) -> str:
    """Emit a physical Tow-Thomas 3-op-amp biquad returning the requested output node."""
    sa, sb, sc = f"sa{k}", f"sb{k}", f"sc{k}"
    v1, v2, v3 = f"v1{k}", f"v2{k}", f"v3{k}"
    lines += [
        f"Gt1{k} {sa} 0 {vin} 0 {_v(1.0 / tt.R1)}",
        f"Gt2{k} {sa} 0 {v3} 0 {_v(1.0 / tt.R2)}",
        f"Rt3{k} {sa} 0 {_v(tt.R3)}",
        f"Ct1{k} {sa} 0 {_v(tt.C1)}",
        f"Et1{k} {v1} 0 {sa} 0 1",
        f"Gt4{k} {sb} 0 {v1} 0 {_v(1.0 / tt.R4)}",
        f"Ct2{k} {sb} 0 {_v(tt.C2)}",
        f"Et2{k} {v2} 0 {sb} 0 1",
        f"Gt5{k} {sc} 0 {v2} 0 {_v(1.0 / tt.R5)}",
        f"Rt6{k} {sc} 0 {_v(tt.R6)}",
        f"Et3{k} {v3} 0 {sc} 0 1",
    ]
    if output == "bp":
        return v1
    if output == "lp":
        return v3
    raise ValueError(f"Tow-Thomas SPICE emitter does not support output {output!r}")


def _emit_akerberg_mossberg(am, output: str, k: int, vin: str, lines: list[str]) -> str:
    """Emit a physical Akerberg-Mossberg 3-op-amp biquad (Raut & Swamy Fig. 8.29)."""
    sa, sb, sc = f"sa{k}", f"sb{k}", f"sc{k}"
    v1, v2, v3 = f"v1{k}", f"v2{k}", f"v3{k}"
    lines += [
        f"Gam1{k} {sa} 0 {vin} 0 {_v(1.0 / am.R)}",
        f"Gam2{k} {sa} 0 {v3} 0 {_v(1.0 / am.R2)}",
        f"Ram1{k} {sa} 0 {_v(am.R1)}",
        f"Cam1{k} {sa} 0 {_v(am.C1)}",
        f"Eam1{k} {v1} 0 {sa} 0 1",
        f"Gamr{k} {sb} 0 {v1} 0 {_v(1.0 / am.r)}",
        f"Cam2{k} {sb} 0 {_v(am.C2)}",
        f"Eam2{k} {v2} 0 {sb} 0 1",
        f"Gamr2{k} {sc} 0 {v2} 0 {_v(1.0 / am.r2)}",
        f"Ramr1{k} {sc} 0 {_v(am.r1)}",
        f"Eam3{k} {v3} 0 {sc} 0 1",
    ]
    if output == "bp":
        return v1
    if output == "lp":
        return v3
    raise ValueError(f"Akerberg-Mossberg SPICE emitter does not support output {output!r}")


def _emit_svf(sv, output: str, k: int, vin: str, lines: list[str]) -> str:
    """Emit a physical 3-op-amp State-Variable Filter (KHN) returning lp/bp/hp node.

    Summer KCL at ``sh``: V_hp = -(Rf/Rin)·Vin + (Rf/Rq)·V_bp - (Rf/Rb)·V_lp,
    Integrator 1: V_bp = -V_hp/(s·Rint·Cint), Integrator 2: V_lp = -V_bp/(s·Rint·Cint).
    Reproduces ``LP = -a/D``, ``BP = +a·tau·s/D``, ``HP = -a·tau^2·s^2/D`` exactly.
    """
    sh, sb, sl = f"sh{k}", f"sb{k}", f"sl{k}"
    vhp, vbp, vlp = f"vhp{k}", f"vbp{k}", f"vlp{k}"
    lines += [
        f"Gsvin{k} {sh} 0 {vin} 0 {_v(1.0 / sv.Rin)}",
        f"Gsvq{k} {sh} 0 0 {vbp} {_v(1.0 / sv.Rq)}",
        f"Gsvb{k} {sh} 0 {vlp} 0 {_v(1.0 / sv.Rb)}",
        f"Rsvf{k} {sh} 0 {_v(sv.Rf)}",
        f"Esvh{k} {vhp} 0 {sh} 0 1",
        f"Gsvi1{k} {sb} 0 {vhp} 0 {_v(1.0 / sv.Rint)}",
        f"Csv1{k} {sb} 0 {_v(sv.Cint)}",
        f"Esvb{k} {vbp} 0 {sb} 0 1",
        f"Gsvi2{k} {sl} 0 {vbp} 0 {_v(1.0 / sv.Rint)}",
        f"Csv2{k} {sl} 0 {_v(sv.Cint)}",
        f"Esvl{k} {vlp} 0 {sl} 0 1",
    ]
    if output == "lp":
        return vlp
    if output == "bp":
        return vbp
    if output == "hp":
        return vhp
    raise ValueError(f"SVF SPICE emitter does not support output {output!r}")


def _emit_mfb_lp_tt(m, k: int, vin: str, lines: list[str]) -> str:
    """MFB low-pass as its equivalent Tow-Thomas LP block (exact s-polynomial)."""
    from .topology import tow_thomas
    dc_gain = m.R2 / m.R1
    tt = tow_thomas(m.omega0, m.q, bp_gain=m.q, lp_gain=dc_gain, cap=m.C1)
    return _emit_tow_thomas(tt, "lp", k, vin, lines)


def _emit_mfb_tt(m, k: int, vin: str, lines: list[str]) -> str:
    """MFB band-pass as its equivalent Tow-Thomas block (3 op-amps)."""
    from .topology import tow_thomas
    tt = tow_thomas(m.omega0, m.q, bp_gain=abs(m.centre_gain),
                    cap=m.C, lp_gain=1.0)
    return _emit_tow_thomas(tt, "bp", k, vin, lines)


def _emit_gain_stage(st, k: int, vin: str, lines: list[str]) -> str:
    """The closing gain stage -> ``vout``.

    Gains come from :func:`filterbench.active_cascade._stage_poly` — the
    *hardware* formulas (−Rf/Rin, Rg2/(Rg+Rg2), 1+Rf/Rg), never the
    derived ``g`` attribute, so the netlist realizes exactly what the
    cascade verification checks.  Inverting uses real Rin/Rf elements via
    G+E; the divider uses real resistors into a unity buffer; the
    non-inverting mode is a single E at its hardware gain (the Rf/Rg
    network it stands for is disclosed in the stage comment).
    """
    from .active_cascade import _stage_poly
    g_hw = float(_stage_poly(st)[0][0])
    if st.mode == "inverting":
        s = f"s{k}"
        lines += [
            f"Gi{k} {s} 0 {vin} 0 {_v(1.0 / st.Rin)}",
            f"Rfi{k} {s} 0 {_v(st.Rf)}",
            f"Eg{k} vout 0 {s} 0 1",
        ]
    elif st.mode == "divider":
        m = f"m{k}"
        lines += [
            f"Rg1{k} {vin} {m} {_v(st.Rg)}",
            f"Rg2{k} {m} 0 {_v(st.Rg2)}",
            f"Eg{k} vout 0 {m} 0 1",
        ]
    else:                                        # noninverting
        lines += [f"Eg{k} vout 0 {vin} 0 {_v(g_hw)}"]
    return "vout"


def active_spice_netlist(cascade, ac_decades: int = 100,
                         lo_ratio: float = 0.01,
                         hi_ratio: float = 100.0) -> str:
    """SPICE netlist (string) of a verified :class:`ActiveCascade`.

    Layout: ``VS in 0 AC 1`` drives stage 1; each stage's output node feeds
    the next; the final gain stage outputs ``vout``.  Node and device names
    carry the 1-based stage index (unique across the cascade).  Every stage
    is preceded by a ``*`` comment carrying its :meth:`describe` line.  The
    ``.ac dec`` line spans the same feature-frequency range the verifier
    uses (:func:`_feature_span`); ``.print``/``.end`` close it.

    The netlist is emitted for the restricted linear-AC device set
    (R/C/L/V/I/E/G) that :mod:`filterbench.spice_sim` — and ngspice/LTspice
    ``.ac`` — both accept; the model disclosures live in
    :data:`_ACTIVE_MODEL_NOTES` and are written into the header.
    """
    from .active_cascade import (BiquadStage, FirstOrderHP, GainStage, NotchSection,
                                 SallenKeyHP, SallenKeyLP)
    from .topology import (AkerbergMossberg, FirstOrderRC, MFBBP, MFBLP,
                           StateVariable, TowThomas)

    desc = [ln.strip() for ln in cascade.describe().splitlines()
            if ln.strip()]
    stage_notes = [ln for ln in desc if ln.startswith("stage ")]
    totals = desc[-1] if desc and not desc[-1].startswith("stage ") else ""

    f_lo, f_hi = _feature_span(cascade, lo_ratio, hi_ratio)
    lines = [
        "* FilterBench active-cascade SPICE export — simulated and verified",
        "* against the cascade transfer function before shipping",
        "* (filterbench.spice_sim; tolerance reported by write_active_spice).",
        f"* {len(cascade.stages)} stages, {cascade.opamp_count} op-amps, "
        f"C = {cascade.cap * 1e9:g} nF.",
        *_ACTIVE_MODEL_NOTES,
        "VS in 0 AC 1",
    ]
    vin = "in"
    for k, st in enumerate(cascade.stages, start=1):
        note = stage_notes[k - 1] if k - 1 < len(stage_notes) \
            else type(st).__name__
        if isinstance(st, (MFBLP, MFBBP)):
            note += ("  [exported as equivalent Tow-Thomas block — see "
                     "header notes]")
        lines.append(f"* {note}")
        if isinstance(st, NotchSection):
            vin = _emit_notch(st, k, vin, lines)
        elif isinstance(st, SallenKeyLP):
            vin = _emit_sk_lp(st, k, vin, lines)
        elif isinstance(st, SallenKeyHP):
            vin = _emit_sk_hp(st, k, vin, lines)
        elif isinstance(st, MFBLP):
            vin = _emit_mfb_lp_tt(st, k, vin, lines)
        elif isinstance(st, MFBBP):
            vin = _emit_mfb_tt(st, k, vin, lines)
        elif isinstance(st, BiquadStage):
            if isinstance(st.biquad, TowThomas):
                vin = _emit_tow_thomas(st.biquad, st.output, k, vin, lines)
            elif isinstance(st.biquad, AkerbergMossberg):
                vin = _emit_akerberg_mossberg(st.biquad, st.output, k, vin, lines)
            elif isinstance(st.biquad, StateVariable):
                vin = _emit_svf(st.biquad, st.output, k, vin, lines)
            else:
                raise ValueError(
                    f"stage {k}: unknown biquad {type(st.biquad).__name__}"
                )
        elif isinstance(st, FirstOrderHP):
            vin = _emit_first_order_hp(st, k, vin, lines)
        elif isinstance(st, FirstOrderRC):
            vin = _emit_first_order_rc(st, k, vin, lines)
        elif isinstance(st, GainStage):
            vin = _emit_gain_stage(st, k, vin, lines)
        else:
            raise ValueError(
                f"stage {k}: unknown stage type {type(st).__name__} — "
                "cannot export a netlist for it")
    if totals:
        lines.append(f"* {totals}")
    lines.append(f".ac dec {ac_decades} {f_lo:.6g} {f_hi:.6g}")
    lines.append(".print ac vm(vout) vp(vout)")
    lines.append(".end")
    return "\n".join(lines) + "\n"


def verify_active_spice(cascade, text: str, *, tol: float = 1e-10,
                        n_grid: int = 4001) -> dict:
    """Simulate netlist *text* and compare ``V(vout)`` against the cascade.

    The grid mirrors :meth:`ActiveCascade.verify`'s third leg: feature
    frequencies (|poles|, |zeros|) spanned by ``lo_ratio``..``hi_ratio``
    (defaults 1e-2 .. 1e2, the same factors), log-spaced, in Hz.  Points
    where the target is within 1e-6 of its peak are masked — deep-notch
    neighborhoods are float-cancellation noise on both sides and carry no
    comparison signal (the coefficient-identity leg pins the zeros).

    Raises :class:`SpiceVerificationError` when the max complex deviation
    ``max |H_sim/H_ref − 1|`` exceeds *tol*; :class:`SpiceParseError` /
    :class:`SpiceSingularError` for bad or ill-posed netlists.  Returns the
    measured metrics dict.
    """
    circ = parse_spice_netlist(text)
    if "in" not in circ.nodes or "vout" not in circ.nodes:
        raise SpiceVerificationError(
            "netlist has no 'in'/'vout' nodes — not a FilterBench active "
            "cascade export?")
    f_lo, f_hi = _feature_span(cascade)
    f = np.logspace(math.log10(f_lo), math.log10(f_hi), n_grid)
    res = circ.ac(f)
    h_sim = res["vout"] / res["in"]
    h_ref = cascade.transfer(1j * 2 * np.pi * f)
    peak = float(np.abs(h_ref).max())
    mask = ((np.abs(h_ref) < 1e-6 * peak) | ~np.isfinite(h_ref)
            | ~np.isfinite(h_sim))
    idx = np.nonzero(~mask)[0]
    if idx.size == 0:
        raise SpiceVerificationError(
            "verification grid is entirely masked — no comparison signal")
    ratio = np.abs(h_sim[idx] / h_ref[idx] - 1.0)
    j = int(np.argmax(ratio))
    dev = float(ratio[j])
    f_worst = float(f[idx[j]])
    if not dev <= tol:
        raise SpiceVerificationError(
            f"simulated netlist deviates from the cascade transfer "
            f"function: max |H_sim/H_ref - 1| = {dev:.3e} > tol {tol:.1e} "
            f"(worst at f = {f_worst:g} Hz) — refusing to ship")
    return {"deviation": dev, "n_grid": int(idx.size), "tol": tol,
            "f_worst": f_worst, "n_points": int(f.size)}


def write_active_spice(cascade, path: str | Path, *, verify: bool = True,
                       tol: float = 1e-10, n_grid: int = 4001,
                       ac_decades: int = 100,
                       lo_ratio: float = 0.01,
                       hi_ratio: float = 100.0) -> dict:
    """Write a SPICE netlist of *cascade* to *path*, verified by simulation.

    Writes atomically via a sibling temporary file, **re-reads it from disk**,
    simulates and compares ``V(vout)`` against :meth:`ActiveCascade.transfer`,
    and promotes to *path* only after verification succeeds (unlinking the
    temp file on failure so an unverified netlist never lands at *path*).
    """
    text = active_spice_netlist(cascade, ac_decades=ac_decades,
                                lo_ratio=lo_ratio, hi_ratio=hi_ratio)
    path = Path(path)
    out = {"path": path, "verified": False, "deviation": None,
           "n_grid": 0, "tol": tol, "f_worst": None}
    fd, tmp_name = tempfile.mkstemp(prefix=".filterbench_", suffix=".tmp",
                                    dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if verify:
            written = tmp_path.read_text(encoding="utf-8")
            m = verify_active_spice(cascade, written, tol=tol, n_grid=n_grid)
            out.update(verified=True, deviation=m["deviation"],
                       n_grid=m["n_grid"], f_worst=m["f_worst"])
        os.replace(tmp_path, path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return out


# ---------------------------------------------------------------------------
# Touchstone import (v1)
# ---------------------------------------------------------------------------

_FREQ_UNITS = {"HZ": 1.0, "KHZ": 1e3, "MHZ": 1e6, "GHZ": 1e9}

# 2-port data order per the Touchstone v1 spec (column-major): the pairs are
# (S11, S21, S12, S22); 1-port is just (S11).  Verified against the
# Agilent/Keysight Touchstone Format doc and independent format references.
_PORT_ORDERS = {1: [(0, 0)], 2: [(0, 0), (1, 0), (0, 1), (1, 1)]}


@dataclass
class TouchstoneData:
    """A parsed Touchstone v1 network file.

    ``s`` has shape ``(n_freq, P, P)`` with P the port count; ``f_hz`` is the
    frequency sweep in Hz; ``r_ref`` the single reference resistance;
    ``comments`` the ``!`` comment lines (informational).
    """

    f_hz: np.ndarray
    s: np.ndarray
    r_ref: float
    comments: list[str] = field(default_factory=list)

    def summary(self) -> str:
        p = self.s.shape[1]
        lo, hi = self.f_hz[0], self.f_hz[-1]
        return (f"Touchstone v1: {p}-port, R = {self.r_ref:g} ohm, "
                f"{len(self.f_hz)} points, {lo:g} Hz .. {hi:g} Hz")


def read_touchstone(path: str | Path, *,
                    max_bytes: int = 50 * 1024 * 1024) -> TouchstoneData:
    """Parse a Touchstone **v1** ``.s1p`` / ``.s2p`` file.

    Handles all three v1 notations (RI = real/imag, MA = magnitude/degrees,
    DB = 20·log10(magnitude)/degrees), all four frequency units (HZ/KHZ/MHZ/
    GHZ), ``!`` comments anywhere (including trailing on data lines), and the
    column-major 2-port data order (S11, S21, S12, S22).
    """
    path = Path(path)
    if path.stat().st_size > max_bytes:
        raise ValueError(
            f"{path.name}: file size exceeds {max_bytes // (1024 * 1024)} MiB limit")
    try:
        raw_lines = path.read_text(encoding="utf-8").splitlines()
    except UnicodeDecodeError as e:
        raise ValueError(f"{path.name}: not valid text — not a Touchstone "
                         f"file ({e})") from e

    comments: list[str] = []
    option: list[str] | None = None
    data: list[tuple[int, str]] = []
    for lineno, raw in enumerate(raw_lines, start=1):
        if raw.lstrip().startswith("!"):
            comments.append(raw.lstrip()[1:].strip())
            continue
        line = raw.split("!")[0].strip()          # drop trailing comments
        if not line:
            continue
        if line.startswith("#"):
            if option is not None:
                raise ValueError(f"line {lineno}: duplicate option line")
            option = line[1:].split()
            continue
        if line.startswith("["):
            raise ValueError(
                f"line {lineno}: Touchstone v2 keyword file detected; this "
                "reader implements v1 only")
        data.append((lineno, line))

    if option is None:
        raise ValueError(f"{path.name}: no option line ('# ...') found")
    if len(option) < 4:
        raise ValueError(f"{path.name}: malformed option line: {' '.join(option)}")
    unit = option[0].upper()
    if unit not in _FREQ_UNITS:
        raise ValueError(f"{path.name}: unknown frequency unit {option[0]!r} "
                         f"(expected HZ/KHZ/MHZ/GHZ)")
    ptype = option[1].upper()
    if ptype != "S":
        raise ValueError(f"{path.name}: parameter type {option[1]!r} is not "
                         "S; only S-parameter files are supported")
    fmt = option[2].upper()
    if fmt not in ("RI", "MA", "DB"):
        raise ValueError(f"{path.name}: unknown data format {option[2]!r} "
                         "(expected RI/MA/DB)")
    # reference resistance: 'R 50' (two tokens) or 'R50' (one token)
    r_ref = None
    rest = option[3:]
    for i, tok in enumerate(rest):
        up = tok.upper()
        if up == "R":
            if i + 1 < len(rest):
                r_ref = float(rest[i + 1])
            break
        if up.startswith("R"):
            r_ref = float(tok[1:])
            break
    if r_ref is None:
        raise ValueError(f"{path.name}: option line carries no reference "
                         "resistance R")
    if not (math.isfinite(r_ref) and r_ref > 0.0):
        raise ValueError(f"{path.name}: reference resistance must be positive and finite")

    if not data:
        raise ValueError(f"{path.name}: file contains no data lines")

    # port count from the column count of the first data line, cross-checked
    # against the file extension
    first_tokens = data[0][1].split()
    n_cols = len(first_tokens)
    if (n_cols - 1) % 2 != 0:
        raise ValueError(f"line {data[0][0]}: odd column count {n_cols}")
    n_params = (n_cols - 1) // 2
    n_port_sq = int(round(np.sqrt(n_params)))
    if n_port_sq * n_port_sq != n_params:
        raise ValueError(f"line {data[0][0]}: {n_params} parameters is not a "
                         "perfect square (not a square S-matrix)")
    n_port = n_port_sq
    if n_port not in _PORT_ORDERS:
        raise ValueError(
            f"{n_port}-port files use row-major wrapped layout (v1 spec); "
            "this reader supports 1- and 2-port files only")
    ext_m = re.fullmatch(r"\.s(\d+)p", path.suffix.lower())
    if ext_m is not None:
        ext_port = int(ext_m.group(1))
        if ext_port != n_port:
            raise ValueError(f"{path.name}: extension says {ext_port}-port but "
                             f"data has {n_port} ports")

    freqs = np.empty(len(data))
    smat = np.empty((len(data), n_port, n_port), dtype=complex)
    for row, (lineno, line) in enumerate(data):
        toks = line.split()
        if len(toks) != n_cols:
            raise ValueError(f"line {lineno}: expected {n_cols} columns, "
                             f"got {len(toks)}")
        f_val = float(toks[0]) * _FREQ_UNITS[unit]
        if not (math.isfinite(f_val) and f_val >= 0.0):
            raise ValueError(f"line {lineno}: frequency must be finite and non-negative")
        freqs[row] = f_val
        vals = toks[1:]
        for k, (i, j) in enumerate(_PORT_ORDERS[n_port]):
            re_tok, im_tok = vals[2 * k], vals[2 * k + 1]
            a, b = float(re_tok), float(im_tok)
            if not (math.isfinite(a) and math.isfinite(b)):
                raise ValueError(f"line {lineno}: non-finite S-parameter values")
            if fmt == "RI":
                smat[row, i, j] = a + 1j * b
            elif fmt == "MA":
                smat[row, i, j] = a * np.exp(1j * np.radians(b))
            else:                                    # DB
                if a > 6160.0:
                    raise ValueError(
                        f"line {lineno}: dB magnitude {a:g} overflows float64")
                smat[row, i, j] = (10.0 ** (a / 20.0)) * np.exp(1j * np.radians(b))
        if not np.all(np.isfinite(smat[row])):
            raise ValueError(f"line {lineno}: non-finite S-parameter values")

    if len(freqs) > 1 and not np.all(np.diff(freqs) > 0):
        raise ValueError(f"{path.name}: frequencies are not strictly increasing")

    return TouchstoneData(f_hz=freqs, s=smat, r_ref=r_ref, comments=comments)


def interp_touchstone(data: TouchstoneData, f_target_hz) -> np.ndarray:
    """Linearly interpolate the S-matrix at ``f_target_hz`` (complex, per
    component).  Raises ``ValueError`` outside the file's sweep rather than
    extrapolating or clamping."""
    f_target = np.atleast_1d(np.asarray(f_target_hz, dtype=float))
    if not np.all(np.isfinite(f_target)):
        raise ValueError("interpolation frequencies must be finite")
    if np.any(f_target < data.f_hz[0]) or np.any(f_target > data.f_hz[-1]):
        raise ValueError("interpolation frequency outside the file's sweep "
                         f"[{data.f_hz[0]:g}, {data.f_hz[-1]:g}] Hz")
    out = np.empty(f_target.shape + data.s.shape[1:], dtype=complex)
    for i in range(data.s.shape[1]):
        for j in range(data.s.shape[2]):
            re = np.interp(f_target, data.f_hz, data.s[:, i, j].real)
            im = np.interp(f_target, data.f_hz, data.s[:, i, j].imag)
            out[..., i, j] = re + 1j * im
    return out
