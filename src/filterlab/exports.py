"""File-format exports: Touchstone .s2p and SPICE netlists.

Touchstone (v1.0 syntax, universally readable):

    ! comment
    # HZ S RI R 50
    f  Re(S11) Im(S11) Re(S21) Im(S21) Re(S12) Im(S12) Re(S22) Im(S22)

The 2-port data order is the documented Touchstone quirk: **column-major —
S11, S21, S12, S22** ("21" precedes "12"), unlike the row-major order every
larger n-port uses.  A transposing writer would silently swap S21/S12; the
test-suite pins the order with an *asymmetric* (even-order) ladder where
S11 ≠ S22, so a transpose cannot hide.

SPICE netlist: source → termination → element chain → load, with an `.ac`
sweep line ready for ngspice/LTspice.  Element values use SPICE engineering
suffixes (MEG/K//M/U/N/P/F — note SPICE's M is milli, hence MEG for 1e6).

Both exports cover the passive LC ladders (the class FilterLab synthesizes
as true 2-port networks).  Active-stage SPICE export needs op-amp
macromodels and stays on the roadmap — not stubbed here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .lc import LCLadder, ladder_abcd

__all__ = ["ladder_s_matrix", "write_touchstone_s2p", "write_spice_netlist"]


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
                         comment: str = "FilterLab LC ladder S-parameters",
                         ) -> Path:
    """Write a Touchstone v1.0 ``.s2p`` (Hz, real/imaginary, single R).

    Raises ValueError when R_S ≠ R_L: v1.0 allows only one reference
    resistance, and silently picking one would mis-reference the other port.
    """
    if ladder.r_source != ladder.r_load:
        raise ValueError(
            f"Touchstone v1.0 supports a single reference resistance; got "
            f"R_S={ladder.r_source:g} ≠ R_L={ladder.r_load:g}. Use equally "
            "terminated ladders for .s2p export.")
    f_hz = np.asarray(f_hz, dtype=float)
    if f_hz.ndim != 1 or len(f_hz) < 1:
        raise ValueError("f_hz must be a 1-D sweep")
    if not np.all(np.diff(f_hz) > 0):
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
    lines = [f"! {comment}",
             f"# HZ S RI R {r0:g}",
             "! freq ReS11 ImS11 ReS21 ImS21 ReS12 ImS12 ReS22 ImS22"]
    for f, m in zip(f_hz, smat):
        # column-major 2-port order: S11, S21, S12, S22
        vals = (m[0, 0], m[0, 1], m[1, 0], m[1, 1])
        row = [f"{f:.10e}"]
        for v in vals:
            row.append(f"{v.real: .10e}")
            row.append(f"{v.imag: .10e}")
        lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n")
    return path


# SPICE engineering suffixes.  M is milli in SPICE — 1e6 must be written MEG.
# Lowercase for sub-unit suffixes (m/u/n/p/f) keeps netlists human-readable
# ("4.9m" never reads as mega); SPICE is case-insensitive, K/MEG stay
# uppercase by convention.
_SPICE_SCALES = ((1e12, "T"), (1e9, "G"), (1e6, "MEG"), (1e3, "K"),
                 (1.0, ""), (1e-3, "m"), (1e-6, "u"), (1e-9, "n"),
                 (1e-12, "p"), (1e-15, "f"))


def _spice_value(v: float) -> str:
    """Format *v* (positive, SI units) with a SPICE engineering suffix."""
    if v <= 0 or not np.isfinite(v):
        raise ValueError("SPICE element values must be positive and finite")
    for scale, suffix in _SPICE_SCALES:
        if v >= scale:
            return f"{v / scale:.6g}{suffix}"
    # below femto: plain scientific notation
    return f"{v:.6e}"


def write_spice_netlist(ladder: LCLadder, path: str | Path,
                        ac_decades: int = 4,
                        f_lo_ratio: float = 0.01,
                        f_hi_ratio: float = 100.0) -> Path:
    """Write an SPICE netlist of the ladder with an ``.ac`` sweep line.

    Topology: ``VS in 0 AC 1`` → ``RS in n1 R_S`` → element chain
    n1—n2—…→ nN → ``RL nN 0 R_L``.  Series elements bridge two nodes,
    shunt elements go node→0.  Works for lowpass (L series / C shunt),
    highpass (C series / L shunt) and band ladders alike: a bandpass
    series branch is two series elements (L, C), a bandstop tank is L and
    C bridging the same node pair, and a bandstop series-resonant shunt
    arm gets an intermediate node (L then C to ground).  Element names
    follow the ladder index (L1, C2, L3, …); composite parts share the
    index (L1/C1 for tank 1).
    """
    path = Path(path)
    els = ladder.elements
    term = (f"R_S=R_L={ladder.r_source:g} ohm"
            if ladder.r_source == ladder.r_load else
            f"R_S={ladder.r_source:g}, R_L={ladder.r_load:g} ohm")
    if ladder.is_band:
        f1, f2 = ladder.band
        head = (f"* FilterLab: {ladder.response} LC ladder, "
                f"N={ladder.order}, f1={f1:g} Hz, f2={f2:g} Hz, "
                f"f0={ladder.cutoff_hz:g} Hz, {term}")
    else:
        head = (f"* FilterLab: {ladder.response} LC ladder, "
                f"N={ladder.order}, fc={ladder.cutoff_hz:g} Hz, {term}")
    lines = [head,
             f"VS in 0 AC 1",
             f"RS in n1 {ladder.r_source:.6g}"]
    prev = "n1"
    node = 1
    for k, el in enumerate(els, start=1):
        if el.kind == "LpCp_series":
            # Parallel tank as series arm: L and C bridge the same node pair
            node += 1
            nxt = f"n{node}"
            lines.append(f"L{k} {prev} {nxt} {_spice_value(el.value)}")
            lines.append(f"C{k} {prev} {nxt} {_spice_value(el.value2)}")
            prev = nxt
        elif el.kind == "LsCs_shunt":
            # Series branch as shunt arm: L then C to ground, mid node
            node += 1
            mx = f"n{node}"
            lines.append(f"L{k} {prev} {mx} {_spice_value(el.value)}")
            lines.append(f"C{k} {mx} 0 {_spice_value(el.value2)}")
        elif el.kind.endswith("series"):
            node += 1
            nxt = f"n{node}"
            lines.append(f"{el.kind[0]}{k} {prev} {nxt} "
                         f"{_spice_value(el.value)}")
            prev = nxt
        else:                                    # shunt
            lines.append(f"{el.kind[0]}{k} {prev} 0 "
                         f"{_spice_value(el.value)}")
    lines.append(f"RL {prev} 0 {ladder.r_load:.6g}")
    f_lo = ladder.cutoff_hz * f_lo_ratio
    f_hi = ladder.cutoff_hz * f_hi_ratio
    lines.append(f".ac dec {ac_decades} {f_lo:.6g} {f_hi:.6g}")
    lines.append(f".print ac vm({prev}) vp({prev})")
    lines.append(".end")
    path.write_text("\n".join(lines) + "\n")
    return path
