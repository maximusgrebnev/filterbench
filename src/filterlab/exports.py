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

Both directions cover the passive LC ladders (the class FilterLab synthesizes
as true 2-port networks).  Active-stage SPICE export needs op-amp
macromodels and stays on the roadmap — not stubbed here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .lc import LCLadder, ladder_abcd

__all__ = ["ladder_s_matrix", "write_touchstone_s2p", "write_spice_netlist",
           "TouchstoneData", "read_touchstone", "interp_touchstone"]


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
        # column-major 2-port order: S11, S21, S12, S22 (S21 = m[1,0] comes
        # before S12 = m[0,1]; equal here by reciprocity, but the slots must
        # be spec-correct for any matrix)
        vals = (m[0, 0], m[1, 0], m[0, 1], m[1, 1])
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


def read_touchstone(path: str | Path) -> TouchstoneData:
    """Parse a Touchstone **v1** ``.s1p`` / ``.s2p`` file.

    Handles all three v1 notations (RI = real/imag, MA = magnitude/degrees,
    DB = 20·log10(magnitude)/degrees), all four frequency units (HZ/KHZ/MHZ/
    GHZ), ``!`` comments anywhere (including trailing on data lines), and the
    column-major 2-port data order (S11, S21, S12, S22).

    Raises ``ValueError`` (never a silent mis-parse) for: v2 keyword files,
    >=3-port files (row-major wrapping, out of scope), non-S parameter types,
    missing/duplicate option line, missing R, wrong column count, non-finite
    values, non-increasing frequencies, or an extension/port-count mismatch.
    """
    path = Path(path)
    try:
        raw_lines = path.read_text().splitlines()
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
    if not (r_ref > 0):
        raise ValueError(f"{path.name}: reference resistance must be positive")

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
    ext = path.suffix.lower()
    if ext in (".s1p", ".s2p", ".s3p", ".s4p"):
        ext_port = int(ext[2])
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
        freqs[row] = float(toks[0]) * _FREQ_UNITS[unit]
        vals = toks[1:]
        for k, (i, j) in enumerate(_PORT_ORDERS[n_port]):
            re_tok, im_tok = vals[2 * k], vals[2 * k + 1]
            a, b = float(re_tok), float(im_tok)
            if fmt == "RI":
                smat[row, i, j] = a + 1j * b
            elif fmt == "MA":
                smat[row, i, j] = a * np.exp(1j * np.radians(b))
            else:                                    # DB
                smat[row, i, j] = 10.0 ** (a / 20.0) * np.exp(1j * np.radians(b))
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
