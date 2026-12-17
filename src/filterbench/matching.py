"""Lumped impedance matching: L, Pi and T networks.

Given a real source resistance ``R_S`` and a real load resistance ``R_L`` at a
design frequency ``w0``, a lossless reactive network can make the impedance
looking into the network (from the source terminals, terminated by ``R_L``)
exactly ``R_S`` — a *conjugate* (here purely real) match, so the source delivers
maximum power.  Because the network is lossless and reciprocal, the load then
sees ``R_L`` looking back; both ports are simultaneously matched.

This module is the lumped-element analogue of the LC-ladder machinery in
:mod:`filterbench.lc`; like everything here it is *derived and verified*: every
synthesis is checked by reconstructing ``Z_in(w0)`` from the returned component
values and confirming ``Z_in == R_S`` (see ``*_z_in`` helpers and the test
suite).

The virtual-resistance method
-----------------------------
An L / Pi / T match is built from one or two **L-sections** meeting at a
*virtual* resistance ``R_v``.  The single rule that fixes every orientation is

    the shunt arm of an L-section sits across the LARGER resistance,
    the series arm on the smaller side,

with section ``Q = sqrt(R_hi/R_lo - 1)``, series reactance ``Q·R_lo`` and shunt
reactance ``R_hi/Q`` (all magnitudes at ``w0``).  This is verified exhaustively:
of the four (low/high-pass × shunt-first/series-first) L variants, exactly the
two that put the shunt across the larger resistance reproduce ``Z_in = R_S``.

The Pi and T differ in *where* the shared element sits, which forces opposite
virtual-resistance orientations:

* **Pi** — shunts at the two ports, one shared series arm.  Each section steps
  DOWN from its port to ``R_v``, so the shunt (at the port) is on the high side:
  ``R_v < min(R_S, R_L)``.
      Q_A = sqrt(R_L/R_v - 1)   (load section)
      Q_B = sqrt(R_S/R_v - 1)   (source section)
      shunt across R_S: X = R_S/Q_B ;  shunt across R_L: X = R_L/Q_A
      shared series:    X = R_v·(Q_A + Q_B)

* **T** — a single shunt at the CENTER node, two series arms at the ports.  Each
  section steps UP from its port to ``R_v``, so the shunt (at the center) is on
  the high side: ``R_v > max(R_S, R_L)``.
      Q_A = sqrt(R_v/R_L - 1) ;  Q_B = sqrt(R_v/R_S - 1)
      series at port 1: X = Q_B·R_S ;  series at port 2: X = Q_A·R_L
      center shunt: the two section shunts (R_v/Q_B and R_v/Q_A) both land on the
      center node, so they are in PARALLEL:  1/X = (Q_A + Q_B)/R_v.

Low-pass / high-pass
--------------------
For each network the reactance *magnitudes* are fixed by the match; the
low-pass/high-pass choice only swaps the element TYPE (L <-> C):

    low-pass : series inductor, shunt capacitor(s)
    high-pass: series capacitor, shunt inductor(s)

Both match at ``w0``; the low-pass form shorts harmonics (the usual choice for
output matching), the high-pass form blocks DC.

The design Q
------------
Each L-section has ``Q = sqrt(R_hi/R_lo - 1)``.  For the Pi the controlling
(dominant) section is the one on the larger resistance, ``Q = sqrt(R_hi/R_v - 1)``
with ``R_hi = max(R_S, R_L)``; for the T it is the one on the smaller resistance,
``Q = sqrt(R_v/R_lo - 1)`` with ``R_lo = min(R_S, R_L)``.  Inverting:

    Pi : R_v = R_hi / (1 + Q^2)        (requires Q > Q_min)
    T  : R_v = R_lo · (1 + Q^2)        (requires Q > Q_min)

where ``Q_min = sqrt(R_hi/R_lo - 1)`` is the inherent Q of the equivalent L-match
(the smallest Q the pair of resistances admits).  ``Q`` here is this *section /
design* Q that sets ``R_v``; it is not asserted to be a half-power bandwidth Q
(a matching network's match-maintenance bandwidth depends on the chosen
return-loss/VSWR threshold, not a single universal number).

Single-element matching is impossible
-------------------------------------
Two DISTINCT real resistances cannot be matched by a single reactive element at
any frequency:

* series element: ``Z_in = R_L + jX(w)``; ``Z_in == R_S`` (real) needs
  ``X = 0`` (so ``w = 0`` or ``inf``) *and* ``R_L = R_S``.
* shunt element: ``Z_in = (jX·R_L)/(jX + R_L)`` has ``Im(Z_in) = X·R_L^2/(X^2 +
  R_L^2) != 0`` unless ``X = 0``.

So a non-trivial match needs at least two elements (the L-network); the Pi/T add
a third to free the design Q.  ``R_S == R_L`` needs no network at all.  This is
verified numerically in the test suite (a brute-force sweep finds no single
element + frequency that makes ``Z_in`` real and equal to ``R_S``).
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    "MatchL",
    "MatchPi",
    "MatchT",
    "l_match",
    "pi_match",
    "t_match",
    "match_q_min",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _fmt_si_reactance(val: float, unit: str) -> str:
    """Format inductance (H) or capacitance (F) cleanly with SI prefix."""
    a = abs(val)
    if a == 0.0:
        return f"0 {unit}"
    for mul, pfx in (
        (1.0, ""),
        (1e3, "m"),
        (1e6, "µ"),
        (1e9, "n"),
        (1e12, "p"),
        (1e15, "f"),
    ):
        if a * mul >= 1.0:
            return f"{val * mul:,.6g} {pfx}{unit}"
    return f"{val * 1e15:,.6g} f{unit}"


def _check_port(rs: float, rl: float, w0: float) -> None:
    if not (math.isfinite(rs) and rs > 0.0 and math.isfinite(rl) and rl > 0.0):
        raise ValueError("R_S and R_L must be positive and finite")
    if not (math.isfinite(w0) and w0 > 0.0):
        raise ValueError("omega0 must be positive and finite")


def _z_L(reactance_at_w0: float, omega0: float, w) -> np.ndarray:
    """Impedance of an inductor whose reactance at ``omega0`` is ``reactance_at_w0``."""
    return 1j * reactance_at_w0 * (np.asarray(w, dtype=float) / omega0)


def _y_C(reactance_at_w0: float, omega0: float, w) -> np.ndarray:
    """Admittance of a capacitor whose reactance magnitude at ``omega0`` is ``reactance_at_w0``."""
    return 1j * (np.asarray(w, dtype=float) / (omega0 * reactance_at_w0))


def _z_C(reactance_at_w0: float, omega0: float, w) -> np.ndarray:
    """Impedance of a capacitor whose reactance MAGNITUDE at ``omega0`` is
    ``reactance_at_w0`` (so C = 1/(omega0·reactance_at_w0))."""
    w_arr = np.asarray(w, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w_arr == 0.0, complex(0.0, -math.inf),
                        -1j * reactance_at_w0 * (omega0 / w_arr))


def _y_L(reactance_at_w0: float, omega0: float, w) -> np.ndarray:
    """Admittance of an inductor whose reactance at ``omega0`` is ``reactance_at_w0``."""
    w_arr = np.asarray(w, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(w_arr == 0.0, complex(0.0, -math.inf),
                        -1j * (omega0 / (reactance_at_w0 * w_arr)))


def _par_y(y_shunt, z_branch) -> np.ndarray:
    """Parallel combination of shunt admittance ``y_shunt`` and branch impedance ``z_branch``."""
    y_shunt = np.asarray(y_shunt, dtype=complex)
    z_branch = np.asarray(z_branch, dtype=complex)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Shorted shunt (y = +-inf) -> Z = 0; open branch (z = +-inf) -> 1/y_shunt.
        y_b = np.where(np.isinf(z_branch), 0.0 + 0.0j, 1.0 / z_branch)
        res = np.where(np.isinf(y_shunt), 0.0 + 0.0j, 1.0 / (y_shunt + y_b))
    return res


def match_q_min(rs: float, rl: float) -> float:
    """Inherent Q of the resistance pair: ``sqrt(R_hi/R_lo - 1)``.

    This is the Q of the simplest (2-element L) match and the lower bound on the
    design Q for Pi/T networks (which need Q > Q_min to exist)."""
    if not (math.isfinite(rs) and rs > 0.0 and math.isfinite(rl) and rl > 0.0):
        raise ValueError("R_S and R_L must be positive and finite")
    rhi, rlo = max(rs, rl), min(rs, rl)
    return float(np.sqrt(rhi / rlo - 1.0))


# ---------------------------------------------------------------------------
# L-match (two elements)
# ---------------------------------------------------------------------------

@dataclass
class MatchL:
    """Two-element L-match.  ``xs``/``xp`` are the series/shunt reactance
    MAGNITUDES at ``omega0`` (ohms); the element type follows from ``lowpass``.

    ``shunt_on_load`` says which port the shunt arm sits across (always the
    larger resistance): True -> across ``R_L`` (source -> series -> shunt||R_L);
    False -> across ``R_S`` (source -> shunt || (series -> R_L)).
    """

    rs: float
    rl: float
    omega0: float
    q: float
    xs: float
    xp: float
    lowpass: bool
    shunt_on_load: bool

    @property
    def series_L(self) -> float | None:
        return self.xs / self.omega0 if self.lowpass else None

    @property
    def series_C(self) -> float | None:
        return None if self.lowpass else 1.0 / (self.omega0 * self.xs)

    @property
    def shunt_L(self) -> float | None:
        return None if self.lowpass else self.xp / self.omega0

    @property
    def shunt_C(self) -> float | None:
        return 1.0 / (self.omega0 * self.xp) if self.lowpass else None

    def z_in(self, w) -> np.ndarray:
        """Input impedance seen from the source at frequency ``w`` (rad/s)."""
        scalar = np.ndim(w) == 0
        if self.lowpass:
            zs = _z_L(self.xs, self.omega0, w)
            yp = _y_C(self.xp, self.omega0, w)
        else:
            zs = _z_C(self.xs, self.omega0, w)
            yp = _y_L(self.xp, self.omega0, w)
        if self.shunt_on_load:
            out = zs + _par_y(yp, self.rl)
        else:
            out = _par_y(yp, zs + self.rl)
        return complex(out) if scalar else out

    def describe(self) -> str:
        kind = "low-pass" if self.lowpass else "high-pass"
        side = "R_L" if self.shunt_on_load else "R_S"
        if self.lowpass:
            comp = (f"series L = {_fmt_si_reactance(self.series_L or 0.0, 'H')}, "
                    f"shunt C = {_fmt_si_reactance(self.shunt_C or 0.0, 'F')} across {side}")
        else:
            comp = (f"series C = {_fmt_si_reactance(self.series_C or 0.0, 'F')}, "
                    f"shunt L = {_fmt_si_reactance(self.shunt_L or 0.0, 'H')} across {side}")
        return (f"L-match ({kind}), Q = {self.q:.4f}: {comp} "
                f"at f0 = {self.omega0 / (2 * np.pi):,.6g} Hz")


def l_match(rs: float, rl: float, w0: float, lowpass: bool = True) -> MatchL:
    """Design the 2-element L-match between ``rs`` and ``rl`` at ``w0`` (rad/s).

    The shunt arm is placed automatically across the larger resistance.  Raise
    ``ValueError`` if ``rs == rl`` (no matching network needed)."""
    _check_port(rs, rl, w0)
    if np.isclose(rs, rl, rtol=0, atol=0):
        raise ValueError(
            "R_S == R_L: the ports are already matched, no network needed "
            "(a single element cannot match distinct resistances anyway)")
    rhi, rlo = max(rs, rl), min(rs, rl)
    q = float(np.sqrt(rhi / rlo - 1.0))
    xs = q * rlo
    xp = rhi / q
    return MatchL(rs=rs, rl=rl, omega0=w0, q=q, xs=xs, xp=xp,
                  lowpass=lowpass, shunt_on_load=bool(rl >= rs))


# ---------------------------------------------------------------------------
# Pi-match (three elements)
# ---------------------------------------------------------------------------

@dataclass
class MatchPi:
    """Three-element Pi match: shunt at each port, shared series arm.

    ``xs`` is the shared series reactance, ``xp_source``/``xp_load`` the shunt
    reactance magnitudes across ``R_S``/``R_L`` at ``omega0``.  ``rv`` is the
    virtual resistance (``rv < min(R_S, R_L)``); ``qa``/``qb`` the section Qs."""

    rs: float
    rl: float
    omega0: float
    rv: float
    qa: float
    qb: float
    xs: float
    xp_source: float
    xp_load: float
    lowpass: bool

    @property
    def series_L(self) -> float | None:
        return self.xs / self.omega0 if self.lowpass else None

    @property
    def series_C(self) -> float | None:
        return None if self.lowpass else 1.0 / (self.omega0 * self.xs)

    @property
    def shunt_source_L(self) -> float | None:
        return None if self.lowpass else self.xp_source / self.omega0

    @property
    def shunt_source_C(self) -> float | None:
        return 1.0 / (self.omega0 * self.xp_source) if self.lowpass else None

    @property
    def shunt_load_L(self) -> float | None:
        return None if self.lowpass else self.xp_load / self.omega0

    @property
    def shunt_load_C(self) -> float | None:
        return 1.0 / (self.omega0 * self.xp_load) if self.lowpass else None

    def z_in(self, w) -> np.ndarray:
        scalar = np.ndim(w) == 0
        if self.lowpass:
            zs = _z_L(self.xs, self.omega0, w)
            yp1 = _y_C(self.xp_source, self.omega0, w)
            yp2 = _y_C(self.xp_load, self.omega0, w)
        else:
            zs = _z_C(self.xs, self.omega0, w)
            yp1 = _y_L(self.xp_source, self.omega0, w)
            yp2 = _y_L(self.xp_load, self.omega0, w)
        out = _par_y(yp1, zs + _par_y(yp2, self.rl))
        return complex(out) if scalar else out

    def describe(self) -> str:
        kind = "low-pass" if self.lowpass else "high-pass"
        if self.lowpass:
            comp = (f"series L = {_fmt_si_reactance(self.series_L or 0.0, 'H')}, "
                    f"shunt C = {_fmt_si_reactance(self.shunt_source_C or 0.0, 'F')} (source side), "
                    f"shunt C = {_fmt_si_reactance(self.shunt_load_C or 0.0, 'F')} (load side)")
        else:
            comp = (f"series C = {_fmt_si_reactance(self.series_C or 0.0, 'F')}, "
                    f"shunt L = {_fmt_si_reactance(self.shunt_source_L or 0.0, 'H')} (source side), "
                    f"shunt L = {_fmt_si_reactance(self.shunt_load_L or 0.0, 'H')} (load side)")
        return (f"Pi-match ({kind}), R_v = {self.rv:,.6g} Ω, "
                f"Q_A = {self.qa:.4f}, Q_B = {self.qb:.4f}: {comp} "
                f"at f0 = {self.omega0 / (2 * np.pi):,.6g} Hz")


def pi_match(rs: float, rl: float, w0: float,
             rv: float | None = None, q: float | None = None,
             lowpass: bool = True) -> MatchPi:
    """Design the 3-element Pi match.  Give exactly one of ``rv`` (virtual
    resistance, must satisfy ``0 < rv < min(R_S, R_L)``) or ``q`` (design Q,
    ``R_v = R_hi / (1 + Q^2)`` inversion, must exceed ``match_q_min``)."""
    _check_port(rs, rl, w0)
    if (rv is None) == (q is None):
        raise ValueError("pi_match needs exactly one of rv or q")
    rhi = max(rs, rl)
    if rv is None:
        qmin = match_q_min(rs, rl)
        if not (math.isfinite(q) and q > qmin):
            raise ValueError(
                f"Pi design Q must be finite and exceed Q_min = {qmin:.4f} "
                f"(got Q={q}); raise Q above Q_min or use an L-match")
        rv = rhi / (1.0 + q * q)
    if not (math.isfinite(rv) and 0.0 < rv < min(rs, rl)):
        raise ValueError(
            f"Pi requires 0 < R_v < min(R_S, R_L) = {min(rs, rl):,.6g} "
            f"(got R_v={rv:,.6g})")
    qa = float(np.sqrt(rl / rv - 1.0))
    qb = float(np.sqrt(rs / rv - 1.0))
    xs = rv * (qa + qb)
    xp_source = rs / qb
    xp_load = rl / qa
    return MatchPi(rs=rs, rl=rl, omega0=w0, rv=rv, qa=qa, qb=qb,
                   xs=xs, xp_source=xp_source, xp_load=xp_load, lowpass=lowpass)


# ---------------------------------------------------------------------------
# T-match (three elements)
# ---------------------------------------------------------------------------

@dataclass
class MatchT:
    """Three-element T match: series arm at each port, shunt at the center.

    ``xs_source``/``xs_load`` are the port series reactance magnitudes, ``xp``
    the center shunt reactance magnitude at ``omega0``.  ``rv`` is the virtual
    resistance (``rv > max(R_S, R_L)``)."""

    rs: float
    rl: float
    omega0: float
    rv: float
    qa: float
    qb: float
    xs_source: float
    xs_load: float
    xp: float
    lowpass: bool

    @property
    def series_source_L(self) -> float | None:
        return self.xs_source / self.omega0 if self.lowpass else None

    @property
    def series_source_C(self) -> float | None:
        return None if self.lowpass else 1.0 / (self.omega0 * self.xs_source)

    @property
    def series_load_L(self) -> float | None:
        return self.xs_load / self.omega0 if self.lowpass else None

    @property
    def series_load_C(self) -> float | None:
        return None if self.lowpass else 1.0 / (self.omega0 * self.xs_load)

    @property
    def shunt_L(self) -> float | None:
        return None if self.lowpass else self.xp / self.omega0

    @property
    def shunt_C(self) -> float | None:
        return 1.0 / (self.omega0 * self.xp) if self.lowpass else None

    def z_in(self, w) -> np.ndarray:
        scalar = np.ndim(w) == 0
        if self.lowpass:
            zs1 = _z_L(self.xs_source, self.omega0, w)
            zs2 = _z_L(self.xs_load, self.omega0, w)
            yp = _y_C(self.xp, self.omega0, w)
        else:
            zs1 = _z_C(self.xs_source, self.omega0, w)
            zs2 = _z_C(self.xs_load, self.omega0, w)
            yp = _y_L(self.xp, self.omega0, w)
        out = zs1 + _par_y(yp, zs2 + self.rl)
        return complex(out) if scalar else out

    def describe(self) -> str:
        kind = "low-pass" if self.lowpass else "high-pass"
        if self.lowpass:
            comp = (f"series L = {_fmt_si_reactance(self.series_source_L or 0.0, 'H')} (source side), "
                    f"shunt C = {_fmt_si_reactance(self.shunt_C or 0.0, 'F')} (center), "
                    f"series L = {_fmt_si_reactance(self.series_load_L or 0.0, 'H')} (load side)")
        else:
            comp = (f"series C = {_fmt_si_reactance(self.series_source_C or 0.0, 'F')} (source side), "
                    f"shunt L = {_fmt_si_reactance(self.shunt_L or 0.0, 'H')} (center), "
                    f"series C = {_fmt_si_reactance(self.series_load_C or 0.0, 'F')} (load side)")
        return (f"T-match ({kind}), R_v = {self.rv:,.6g} Ω, "
                f"Q_A = {self.qa:.4f}, Q_B = {self.qb:.4f}: {comp} "
                f"at f0 = {self.omega0 / (2 * np.pi):,.6g} Hz")


def t_match(rs: float, rl: float, w0: float,
            rv: float | None = None, q: float | None = None,
            lowpass: bool = True) -> MatchT:
    """Design the 3-element T match.  Give exactly one of ``rv`` (virtual
    resistance, must satisfy ``rv > max(R_S, R_L)``) or ``q`` (design Q,
    ``R_v = R_lo·(1+Q^2)`` inversion, must exceed ``match_q_min``)."""
    _check_port(rs, rl, w0)
    if (rv is None) == (q is None):
        raise ValueError("t_match needs exactly one of rv or q")
    rlo = min(rs, rl)
    if rv is None:
        qmin = match_q_min(rs, rl)
        if not (math.isfinite(q) and q > qmin):
            raise ValueError(
                f"T design Q must be finite and exceed Q_min = {qmin:.4f} "
                f"(got Q={q}); raise Q above Q_min or use an L-match")
        rv = rlo * (1.0 + q * q)
    if not (math.isfinite(rv) and rv > max(rs, rl)):
        raise ValueError(
            f"T requires R_v > max(R_S, R_L) = {max(rs, rl):,.6g} "
            f"(got R_v={rv:,.6g})")
    qa = float(np.sqrt(rv / rl - 1.0))
    qb = float(np.sqrt(rv / rs - 1.0))
    xs_source = qb * rs
    xs_load = qa * rl
    xp = rv / (qa + qb)
    return MatchT(rs=rs, rl=rl, omega0=w0, rv=rv, qa=qa, qb=qb,
                  xs_source=xs_source, xs_load=xs_load, xp=xp, lowpass=lowpass)