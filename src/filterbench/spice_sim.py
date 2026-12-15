"""Minimal linear-AC SPICE netlist simulator (MNA, phasor domain).

Why this module exists
----------------------
FilterBench's exporters write SPICE netlists (passive LC ladders, active
op-amp cascades), and the project rule is *never ship unverified*: an
exported netlist must be checked by simulating it, not by eyeballing the
text.  This module is the verifier — a small, honest linear AC engine that

* parses the restricted netlist subset FilterBench emits (plus the same
  subset in hand-written files),
* solves modified nodal analysis (MNA) in the phasor domain at each
  requested frequency with ``numpy.linalg.solve``,
* refuses everything else loudly.

Supported device set (the universal linear-AC five, plus the two
controlled sources the active exporter needs):

    R  C  L  V  I  E  G

Everything else — nonlinear/semiconductor devices (Q/M/D/J/T/W/…),
subcircuit instantiations (X), behavioral sources (B), the dependent
sources F/H, and every analysis besides ``.ac`` (``.tran``, ``.dc``,
``.options``, ``.model``, ``.measure``, …) — raises
:class:`SpiceParseError` with the offending line.  No silent drops.

Current-direction convention (cited, not guessed)
-------------------------------------------------
The one genuinely dialect-sensitive corner of SPICE is which way positive
current flows through a source.  This module implements the convention
stated by the ngspice manual (§4.1, §4.2.1 — and the SPICE3 tradition it
mirrors), quoted here so the contract is auditable:

* independent current source ``I1 n+ n- VAL``: *"a current source of
  positive value forces current to flow out of the n+ node, through the
  source, and into the n- node."*
* VCCS ``G1 n+ n- c+ c- VAL``: *"current flow is from the positive node,
  through the source, to the negative node"* — i.e. the current
  ``VAL·(V(c+) − V(c−))`` leaves ``n+`` and enters ``n−``.
* VCVS ``E1 n+ n- c+ c- VAL``: ``V(n+) − V(n−) = VAL·(V(c+) − V(c−))``
  (a voltage constraint — polarity is unambiguous across dialects).
* independent voltage source ``V1 n+ n- AC mag [phase]``:
  ``V(n+) − V(n−) = mag·e^{j·phase}``; in an ``.ac`` analysis a source
  with no ``AC`` value contributes zero (DC sources are AC shorts).

LTspice and ngspice both accept the space-separated linear forms used
here (``E1 out 0 ctrl+ ctrl- gain``); the brace/behavioral spelling
(``VALUE={...}``) is *not* parsed — rewrite it in the linear form rather
than have it silently mis-read.

Frequency sweeps
----------------
``.ac dec <pts/decade> <f1> <f2>`` and ``.ac lin <n> <f1> <f2>`` are
parsed into a default grid via :meth:`SpiceCircuit.sweep_freqs` using
FilterBench's documented convention (endpoint-inclusive geometric / linear
grids — ngspice's own dec grid can differ by a point or two at the ends;
the simulator solves *exactly* the frequencies it is given, so
verification grids stay fully under our control).  ``.print`` / ``.save``
lines are accepted and ignored (callers query nodes programmatically);
``.end`` stops parsing.

Usage
-----
    circ = parse_spice_netlist(text)
    res = circ.ac(np.geomspace(1e2, 1e5, 4001))   # {node: complex phasor}
    h = res["out"] / res["in"]
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

__all__ = ["SpiceParseError", "SpiceSingularError", "SpiceVerificationError",
           "Device", "SpiceCircuit", "parse_spice_netlist"]


class SpiceParseError(ValueError):
    """The netlist is not in the supported subset — with the offending line.

    Raised for unsupported devices (semiconductors, subcircuits,
    behavioral/F/H sources), unsupported analyses (``.tran``, ``.dc``,
    …), malformed element lines, brace/behavioral ``VALUE={...}``
    spellings, and non-finite or degenerate element values.
    """


class SpiceSingularError(ValueError):
    """The MNA system is singular at some sweep frequency.

    Physically this means an ill-posed circuit (e.g. two ideal voltage
    sources of different values in parallel, or a current source feeding
    a node with no path to anywhere).  The frequency is named in the
    message; the error is never papered over with a pseudo-inverse.
    """


class SpiceVerificationError(ValueError):
    """A simulated netlist deviates from its analytic reference beyond tol.

    Raised by the export verifier (:func:`filterbench.exports.verify_active_spice`)
    when the measured complex transfer deviation exceeds the tolerance —
    the export is a measurement, not a label.
    """


# ---------------------------------------------------------------------------
# value parsing — SPICE engineering suffixes
# ---------------------------------------------------------------------------

# Order matters: MEG before the single letters (M is milli in SPICE, and a
# trailing "G" must not win over "MEG").  Case-insensitive; F is FEMTO here
# (a bare farad value carries no suffix).
_VALUE_SCALES = (("MEG", 1e6), ("T", 1e12), ("G", 1e9), ("K", 1e3),
                 ("M", 1e-3), ("U", 1e-6), ("N", 1e-9), ("P", 1e-12),
                 ("F", 1e-15))


def _parse_value(tok: str, what: str, lineno: int) -> float:
    """Parse one SPICE value token (engineering suffix, optional sign)."""
    t = tok.strip().upper()
    if not t:
        raise SpiceParseError(f"line {lineno}: {what}: empty value token")
    val: float | None = None
    for suf, scale in _VALUE_SCALES:
        if t.endswith(suf):
            num = t[: -len(suf)]
            if num:
                try:
                    val = float(num) * scale
                    break
                except ValueError:
                    break
            # bare scale letter ("K" alone) is not a value — fall through
            break
    if val is None:
        try:
            val = float(tok)
        except ValueError:
            raise SpiceParseError(
                f"line {lineno}: {what}: {tok!r} is not a number "
                "(SPICE engineering suffixes T/G/MEG/K/M/U/N/P/F, case-insensitive)"
            ) from None
    if not math.isfinite(val):
        raise SpiceParseError(
            f"line {lineno}: {what}: value {tok!r} is not finite")
    return val


# ---------------------------------------------------------------------------
# circuit representation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Device:
    """One parsed element, nodes resolved to indices (0 = ground).

    ``params``:  R/C/L → ``(value,)``;  V/I → ``(phasor,)`` (complex, the
    AC contribution);  E → ``(gain, ctrl_pos, ctrl_neg)``;
    G → ``(gm, ctrl_pos, ctrl_neg)``.
    """
    kind: str            # "R" "C" "L" "V" "I" "E" "G"
    name: str
    npos: int
    nneg: int
    params: tuple = field(default=())

    @property
    def ctrl(self) -> tuple[int, int] | None:
        return (self.params[1], self.params[2]) if self.kind in ("E", "G") \
            else None


@dataclass
class SpiceCircuit:
    """A parsed netlist: node table, device list, optional .ac sweep."""
    nodes: dict[str, int]                 # name → index; "0" → 0 (ground)
    devices: list[Device]
    ac_sweep: tuple[str, int, float, float] | None = None   # (kind, n, f1, f2)

    # -- queries -------------------------------------------------------------

    @property
    def node_names(self) -> list[str]:
        """Node names ordered by index (ground first)."""
        return [n for n, _ in sorted(self.nodes.items(), key=lambda kv: kv[1])]

    def summary(self) -> str:
        counts: dict[str, int] = {}
        for d in self.devices:
            counts[d.kind] = counts.get(d.kind, 0) + 1
        dev = ", ".join(f"{k}={v}" for k, v in sorted(counts.items()))
        nnz = sum(1 for i in self.nodes.values() if i > 0)
        sweep = (f", .ac {self.ac_sweep[0]} {self.ac_sweep[1]} "
                 f"{self.ac_sweep[2]:g} {self.ac_sweep[3]:g}"
                 if self.ac_sweep else ", no .ac line")
        return (f"{nnz} node(s), {len(self.devices)} device(s)"
                f" ({dev or 'none'}){sweep}")

    def sweep_freqs(self, *, max_points: int = 1_000_000) -> np.ndarray:
        """The default grid from the parsed ``.ac`` line (raises if absent).

        Grid convention (FilterBench's, documented — not a byte-exact
        reproduction of ngspice's internal dec grid): endpoint-inclusive
        geometric (``dec``) or linear (``lin``) interpolation between f1
        and f2 with ``max(2, round(points · decades))`` points.
        """
        if self.ac_sweep is None:
            raise ValueError("netlist has no .ac line — pass frequencies "
                             "explicitly to .ac()")
        kind, n, f1, f2 = self.ac_sweep
        if kind == "dec":
            decades = math.log10(f2 / f1)
            npts = max(2, int(round(n * decades)))
            if npts > max_points:
                raise ValueError(
                    f".ac dec sweep requests {npts} points (> {max_points} cap)")
            return f1 * (f2 / f1) ** (np.arange(npts) / (npts - 1))
        npts = max(2, int(n))
        if npts > max_points:
            raise ValueError(
                f".ac lin sweep requests {npts} points (> {max_points} cap)")
        return np.linspace(f1, f2, npts)

    # -- analysis --------------------------------------------------------------

    def ac(self, freqs_hz, *, max_nodes: int = 5000) -> dict[str, np.ndarray]:
        """Solve the phasor MNA system at each frequency.

        Returns ``{node_name: complex phasor array}`` for every non-ground
        node.  Raises :class:`SpiceSingularError` naming the first
        frequency at which the system is singular, and ``ValueError`` for
        invalid sweeps (non-finite, non-positive, empty).
        """
        f = np.atleast_1d(np.asarray(freqs_hz, dtype=float))
        if f.ndim != 1 or f.size == 0:
            raise ValueError("frequency sweep must be a non-empty 1-D array")
        if not np.all(np.isfinite(f)) or bool(np.any(f <= 0.0)):
            raise ValueError("AC frequencies must be positive and finite")

        node_idx = {n: i for n, i in self.nodes.items() if i > 0}
        names = [n for n, _ in sorted(self.nodes.items(),
                                      key=lambda kv: kv[1]) if _ > 0]
        n_node = len(node_idx)
        v_devs = [d for d in self.devices if d.kind == "V"]
        e_devs = [d for d in self.devices if d.kind == "E"]
        n_unk = n_node + len(v_devs) + len(e_devs)
        if n_unk > max_nodes:
            raise ValueError(
                f"MNA system size {n_unk} exceeds cap ({max_nodes})")
        if n_unk == 0:
            return {n: np.ones(f.size, dtype=complex) for n in names}

        def col(node: int) -> int | None:
            """Matrix column for a node (None = ground, V(0) ≡ 0)."""
            return node - 1 if node > 0 else None

        out = {n: np.empty(f.size, dtype=complex) for n in names}
        # positional columns: V device j -> voltage unknown n_node + j,
        # E device j -> n_node + nV + j (constraint rows follow the same
        # layout).  Counters, not list.index(): two field-identical devices
        # would collide under equality-based lookup.
        v_col: dict[int, int] = {}
        e_col: dict[int, int] = {}
        vj = ej = 0
        for dpos, d in enumerate(self.devices):
            if d.kind == "V":
                v_col[dpos] = n_node + vj
                vj += 1
            elif d.kind == "E":
                e_col[dpos] = n_node + len(v_devs) + ej
                ej += 1

        for k, freq in enumerate(f):
            s = 1j * 2.0 * math.pi * freq
            m = np.zeros((n_unk, n_unk), dtype=complex)
            rhs = np.zeros(n_unk, dtype=complex)

            for dpos, d in enumerate(self.devices):
                a, b = col(d.npos), col(d.nneg)
                if d.kind in ("R", "C", "L"):
                    val = d.params[0]
                    y = (1.0 / val if d.kind == "R"
                         else s * val if d.kind == "C" else 1.0 / (s * val))
                    if a is not None:
                        m[a, a] += y
                    if b is not None:
                        m[b, b] += y
                    if a is not None and b is not None:
                        m[a, b] -= y
                        m[b, a] -= y
                elif d.kind in ("V", "I"):
                    phasor = d.params[0]
                    if d.kind == "V":
                        c_unk = v_col[dpos]
                        row = c_unk
                        # unknown branch current i: leaves n+ through the
                        # source, enters n- ; constraint V(a) - V(b) = Vs
                        if a is not None:
                            m[a, c_unk] += 1.0
                        if b is not None:
                            m[b, c_unk] -= 1.0
                        if a is not None:
                            m[row, a] += 1.0
                        if b is not None:
                            m[row, b] -= 1.0
                        rhs[row] = phasor
                    else:
                        # independent current: forces phasor out of n+ and
                        # into n- (ngspice manual §4.1 convention)
                        if a is not None:
                            rhs[a] -= phasor
                        if b is not None:
                            rhs[b] += phasor
                elif d.kind == "E":
                    gain, cpos, cneg = d.params
                    c_unk = e_col[dpos]
                    row = c_unk
                    if a is not None:
                        m[a, c_unk] += 1.0
                    if b is not None:
                        m[b, c_unk] -= 1.0
                    # constraint: V(a) - V(b) - gain*(V(c+) - V(c-)) = 0
                    if a is not None:
                        m[row, a] += 1.0
                    if b is not None:
                        m[row, b] -= 1.0
                    cc, cd = col(cpos), col(cneg)
                    if cc is not None:
                        m[row, cc] -= gain
                    if cd is not None:
                        m[row, cd] += gain
                elif d.kind == "G":
                    gm, cpos, cneg = d.params
                    # current I = gm*(V(c+) - V(c-)) flows n+ -> n- through
                    # the source (ngspice manual §4.2.1 convention)
                    cc, cd = col(cpos), col(cneg)
                    terms = []
                    if cc is not None:
                        terms.append((cc, gm))
                    if cd is not None:
                        terms.append((cd, -gm))
                    if a is not None:
                        for c_, coef in terms:
                            m[a, c_] += coef
                    if b is not None:
                        for c_, coef in terms:
                            m[b, c_] -= coef

            try:
                x = np.linalg.solve(m, rhs)
            except np.linalg.LinAlgError:
                raise SpiceSingularError(
                    f"MNA system singular at f = {freq:g} Hz — the circuit "
                    "is ill-posed at this frequency (e.g. ideal voltage "
                    "sources in parallel with conflicting values, or a "
                    "current source with no return path)") from None
            for n in names:
                out[n][k] = x[node_idx[n] - 1]
        return out


# ---------------------------------------------------------------------------
# parser
# ---------------------------------------------------------------------------

_SUPPORTED_DEVICES = "R C L V I E G"
_UNSUPPORTED_DIRECTIVES = (".TRAN", ".DC", ".OPTIONS", ".MODEL", ".SUBCKT",
                           ".ENDS", ".CONTROL", ".ENDC", ".MEAS", ".LIB",
                           ".INCLUDE", ".PARAM", ".TF", ".NOISE", ".FOURIER",
                           ".GLOBAL", ".WIDTH", ".SAVEBIAS", ".IC", ".NODESET")
# .PRINT/.SAVE are accepted-and-ignored (see module docstring); they are
# listed separately so the generic rejection message stays accurate.
_IGNORED_DIRECTIVES = (".PRINT", ".SAVE")


def _node_index(nodes: dict[str, int], tok: str) -> int:
    """Resolve a node token to its index (creating it on first use).

    Indices are contiguous 1..N (0 = ground, pre-seeded): the first
    non-ground node gets ``len(nodes)`` *before* insertion, which equals
    1 when only the ground entry is present.
    """
    name = tok.lower()
    if name == "0":
        return 0
    if name not in nodes:
        nodes[name] = len(nodes)
    return nodes[name]


def parse_spice_netlist(text: str) -> SpiceCircuit:
    """Parse a netlist in the supported subset (see module docstring).

    Node and device names are case-insensitive (SPICE semantics); node
    "0" is ground.  Comments: ``*`` or ``$`` at the start of a line (no
    inline comments — the exporter never emits them, and supporting them
    would mean guessing where a value ends).  Parsing stops at ``.end``.
    """
    nodes: dict[str, int] = {"0": 0}
    devices: list[Device] = []
    seen_names: set[str] = set()
    sweep = None
    for lineno, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("*") or line.startswith("$"):
            continue
        head = line.split()[0]
        hu = head.upper()
        if hu.startswith("."):
            if hu == ".END":
                break
            if hu in _IGNORED_DIRECTIVES:
                continue
            if hu == ".AC":
                toks = line.split()
                if len(toks) != 5:
                    raise SpiceParseError(
                        f"line {lineno}: .ac expects exactly 4 arguments "
                        f"(kind, points, f1, f2; got: {line!r})")
                kind = toks[1].lower()
                if kind not in ("dec", "lin"):
                    raise SpiceParseError(
                        f"line {lineno}: .ac {toks[1]!r} not supported — "
                        "this simulator implements .ac dec and .ac lin only")
                try:
                    npts = int(toks[2])
                    # frequencies carry engineering suffixes too ("100k")
                    f1 = _parse_value(toks[3], ".ac f1", lineno)
                    f2 = _parse_value(toks[4], ".ac f2", lineno)
                except ValueError:
                    raise SpiceParseError(
                        f"line {lineno}: malformed .ac line: {line!r}"
                    ) from None
                if npts < 1 or not (f1 > 0.0) or not (f2 > f1):
                    raise SpiceParseError(
                        f"line {lineno}: .ac requires points >= 1 and "
                        f"0 < f1 < f2 (got {line!r})")
                if sweep is not None:
                    raise SpiceParseError(
                        f"line {lineno}: duplicate .ac line")
                sweep = (kind, npts, f1, f2)
                continue
            raise SpiceParseError(
                f"line {lineno}: directive {head} is not supported — this "
                "is a linear AC (.ac) simulator covering the device set "
                + _SUPPORTED_DEVICES)

        toks = line.split()
        name = toks[0]
        name_key = name.upper()
        if name_key in seen_names:
            raise SpiceParseError(
                f"line {lineno}: duplicate device name {name!r}")
        seen_names.add(name_key)
        dev = hu[0]
        if dev not in ("R", "C", "L", "V", "I", "E", "G"):
            raise SpiceParseError(
                f"line {lineno}: device {name!r} (type {dev!r}) is not "
                "supported — this simulator covers the linear AC device "
                "set " + _SUPPORTED_DEVICES + "; no silent drops")
        rest = toks[1:]
        if dev in ("R", "C", "L"):
            if len(rest) != 3:
                raise SpiceParseError(
                    f"line {lineno}: {dev} element needs 'name n+ n- value' "
                    f"(got {line!r})")
            a = _node_index(nodes, rest[0])
            b = _node_index(nodes, rest[1])
            val = _parse_value(rest[2], f"{dev} value", lineno)
            if dev == "R" and val == 0.0:
                raise SpiceParseError(
                    f"line {lineno}: R = 0 is a short — connect the nodes "
                    "directly instead")
            if dev in ("C", "L") and not val > 0.0:
                raise SpiceParseError(
                    f"line {lineno}: {dev} = {val:g} is degenerate — this "
                    "simulator requires positive C and L")
            devices.append(Device(dev, name, a, b, (val,)))
        elif dev in ("V", "I"):
            if len(rest) < 2:
                raise SpiceParseError(
                    f"line {lineno}: {dev} element needs 'name n+ n- ...' "
                    f"(got {line!r})")
            a = _node_index(nodes, rest[0])
            b = _node_index(nodes, rest[1])
            phasor = 0.0 + 0.0j          # no AC value => AC short/open at 0
            seen_ac = False
            seen_dc = False
            j = 2
            while j < len(rest):
                kw = rest[j].upper()
                if kw == "DC":
                    if seen_dc:
                        raise SpiceParseError(
                            f"line {lineno}: duplicate DC clause in {dev} element")
                    if j + 1 >= len(rest):
                        raise SpiceParseError(
                            f"line {lineno}: {dev} DC needs a value "
                            f"(got {line!r})")
                    _parse_value(rest[j + 1], "DC value", lineno)  # ignored
                    seen_dc = True
                    j += 2
                elif kw == "AC":
                    if seen_ac:
                        raise SpiceParseError(
                            f"line {lineno}: duplicate AC clause in {dev} element")
                    if j + 1 >= len(rest):
                        raise SpiceParseError(
                            f"line {lineno}: {dev} AC needs a magnitude "
                            f"(got {line!r})")
                    mag = _parse_value(rest[j + 1], "AC magnitude", lineno)
                    phase = 0.0
                    if j + 2 < len(rest) and rest[j + 2].upper() not in ("DC", "AC"):
                        try:
                            phase_val = float(rest[j + 2])
                        except ValueError:
                            phase_val = None
                        if phase_val is not None:
                            if not math.isfinite(phase_val):
                                raise SpiceParseError(
                                    f"line {lineno}: AC phase {rest[j + 2]!r} is not finite")
                            phase = phase_val
                            j += 1
                    phasor = mag * np.exp(1j * np.radians(phase))
                    seen_ac = True
                    j += 2
                else:
                    raise SpiceParseError(
                        f"line {lineno}: unexpected token {rest[j]!r} in "
                        f"{dev} element (expected DC/AC clauses)")
            devices.append(Device(dev, name, a, b, (phasor,)))
        else:                              # E / G — linear controlled sources
            # brace/behavioral spellings (LTspice's VALUE={...}) tokenize
            # unpredictably — catch them before anything else, never parse
            if any("=" in t or "{" in t for t in rest):
                raise SpiceParseError(
                    f"line {lineno}: brace/behavioral VALUE={{...}} syntax "
                    "is not parsed — use the linear space-separated form: "
                    "name n+ n- c+ c- value")
            if len(rest) != 5:
                raise SpiceParseError(
                    f"line {lineno}: {dev} element needs 'name n+ n- c+ c- "
                    f"value' (got {line!r})")
            a = _node_index(nodes, rest[0])
            b = _node_index(nodes, rest[1])
            c = _node_index(nodes, rest[2])
            dd = _node_index(nodes, rest[3])
            val = _parse_value(rest[4], f"{dev} value", lineno)
            if not math.isfinite(val):
                raise SpiceParseError(
                    f"line {lineno}: {dev} value {val} is not finite")
            devices.append(Device(dev, name, a, b, (val, c, dd)))
    return SpiceCircuit(nodes=nodes, devices=devices, ac_sweep=sweep)