"""Singly-terminated Butterworth LC ladders (R_S = 0 or R_L = ∞).

Commercial Filter CAD manual, "Singly and Doubly Terminated Filters": doubly
terminated filters have a finite nonzero termination at both ends; singly
terminated filters have a finite nonzero termination at one end and an open
or shorted termination at the other.  This module synthesizes the two
voltage-driven singly-terminated Butterworth lowpass / highpass ladders:

  side="load"    R_S = 0 (ideal voltage source — the manual's "Source Res 0
                 / Voltage source" entry), R_L = r0 finite.  The shorted
                 source absorbs any shunt element at the input, so the
                 ladder must START with a series element.

  side="source"  R_S = r0 finite, R_L = ∞ (open load — the manual's
                 "Load Res Inf" entry, "useful for designs with ... no
                 loads or with reactive loads that may be absorbed by the
                 last synthesized element").  The open load absorbs any
                 series element at the output, so the ladder must END with
                 a shunt element (odd order therefore starts with a shunt).

Transfer definition.  For singly-terminated filters S-parameters and the
transducer gain are NOT defined — there is no matched reference impedance;
the manual says exactly this ("S parameters are not available because S
parameters are not defined for singly terminated filters").  The meaningful
quantity is the voltage transfer H = V_out / V_src, and the Butterworth
target is

    |H(jw)|^2 = 1 / (1 + (w/wc)^(2N))                 (lowpass)
    |H(jw)|^2 = (w/wc)^(2N) / (1 + (w/wc)^(2N))       (highpass, dual)

Derivation (Cauer method I).  With the element-chain ABCD = [[A, B], [C, D]]
(thevenin-source form H = 1/[(A + R_S·C) + (B + R_S·D)/R_L]):

    side="load":    H = 1 / (A + B/r0)    →   A + B = B_N(s)   (normalized)
    side="source":  H = 1 / (A + r0·C)    →   A + C = B_N(s)   (normalized)

where B_N(s) is the N-th order Butterworth polynomial (B_N(0) = 1).  That
the denominator polynomial *is* B_N follows from |P(jw)|^2 = 1 + w^(2N)
having the unique polynomial solution P = ±B_N (P·P⁻ spectral factorization),
the sign fixed by P(0) = 1.  Two structural facts make the synthesis exact:

  1. Parity.  Induction over the chain (series Z = s·L, shunt Y = s·C) shows
     A and D contain only even powers of s while B and C contain only odd
     powers — so the coefficient match splits cleanly into
     A = even part of B_N and B (resp. C) = odd part of B_N.

  2. Driving-point immittances.  With the source shorted, the impedance seen
     from the load port is Z_out = B/A; with the load open, the impedance
     seen from the source is Z_in = A/C.  Each is a positive-real LC
     function whose Cauer continued-fraction expansion

         Z = q₁ + 1/(q₂ + 1/(q₃ + ...)),    qₖ = gₖ·s

     reads off the element g-values directly (quotients alternate
     series-Z / shunt-Y; every quotient of an LC reactance function is a
     pure positive multiple of s).  Z_out = odd/even and Z_in = even/odd are
     exact reciprocals of one another, which is why the two solutions are
     ladder mirrors: g_source(n) == reverse(g_load(n)) for every n.

Endpoint identities (exact, verified for N = 1..14 to 1e-12): the element
nearest the termination is g = sin(π/2N), and the input-end element is
g = N·sin(π/2N) — mirrored on the source side.  The interior g-values have
no simpler closed form; they come out of the continued fraction exactly.

Highpass ladders are the element-wise duals of the lowpass solutions
(series L ↔ series C = 1/(g·r0·wc), shunt C ↔ shunt L = r0/(g·wc)), whose
transfer is the complementary Butterworth response.

Verification chain (every synthesis re-analyzes itself before returning):
  * the Cauer quotients reconstruct A + B (load) / A + C (source) = B_N;
  * ABCD re-analysis through the shared ladder machinery matches the
    defining Butterworth |H|² over four decades.  Measured worst |Δ|:
    ≤ 2e-12 dB for N ≤ 14, 5.5e-11 dB at N = 20, 2.6e-10 dB at N = 24,
    3.1e-8 dB at N = 30 — the growth tracks the B_N coefficient scale
    (max |coef| ≈ 5e6 at N = 30), which is inherent to representing the
    Butterworth polynomial in double precision (its coefficients are
    algebraic irrationals — no exact rational recurrence exists).  The
    default verification tolerance is therefore order-aware: a strict
    1e-9 dB up to N = 20, scaling by max|coef|/1e4 beyond; the *measured*
    error is always reported, so fidelity is never masked;
  * the endpoint identities and the mirror theorem are pinned by tests;
  * N ≤ 3 closed forms are hand-derived and pinned: N=1 g=[1]; N=2 load
    [√2, 1/√2] / source [1/√2, √2]; N=3 load [3/2, 4/3, 1/2] / source
    [1/2, 4/3, 3/2] (normalized).

Scope: Butterworth only (the synthesis targets B_N(s); other families are
roadmap — not stubbed with unverified formulas).  Band (BP/BS) singly-
terminated ladders need resonant-arm synthesis and are roadmap; finite-Q /
E-series / Monte-Carlo analysis rides on the transducer gain, which is
undefined here, and the CLI refuses those tools together with --st rather
than printing meaningless numbers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .lc import LCElement, LCLadder, _si, ladder_transfer

__all__ = [
    "STSynthesisError",
    "STLadder",
    "st_lowpass",
    "st_highpass",
    "st_lowpass_g",
    "st_highpass_g",
]

_SIDES = ("load", "source")
_SERIES_KINDS = ("L_series", "C_series")
_SHUNT_KINDS = ("C_shunt", "L_shunt")


class STSynthesisError(ValueError):
    """A singly-terminated ladder could not be synthesized or self-verified."""


def _check_order_side(n: int, side: str) -> None:
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError(f"order must be a positive integer (got {n!r})")
    if side not in _SIDES:
        raise ValueError(f"side must be 'load' or 'source' (got {side!r})")


def _check_scale(r0: float, fc: float) -> None:
    if not (r0 > 0.0 and math.isfinite(r0)):
        raise ValueError(f"r0 must be positive and finite (got {r0!r})")
    if not (fc > 0.0 and math.isfinite(fc)):
        raise ValueError(f"cutoff must be positive and finite (got {fc!r})")


def _butterworth_poly(n: int) -> np.ndarray:
    """B_N(s), ascending coefficients (B_N(0) = 1, monic in s^N).

    Roots are the N left-half-plane Butterworth poles
    exp(j·pi·(2k+N−1)/(2N)), k = 1..N — their angles lie strictly inside
    (pi/2, 3pi/2), so every root has a negative real part by construction.
    """
    k = np.arange(1, n + 1)
    angles = np.pi * (2 * k + n - 1) / (2 * n)
    roots = np.exp(1j * angles)
    return np.poly(roots).real[::-1]


def _trim(p: np.ndarray) -> np.ndarray:
    """Drop high-order coefficients that are noise relative to the scale.

    Relative (not absolute) so the same code is safe for the O(1)
    coefficients of small-N Butterworth polynomials and the large-coefficient
    polynomials of high order alike.
    """
    p = np.asarray(p, dtype=float)
    scale = float(np.max(np.abs(p))) if p.size else 0.0
    tol = 1e-12 * scale
    i = len(p) - 1
    while i > 0 and abs(p[i]) <= tol:
        i -= 1
    return p[: i + 1]


def _polydiv(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial division a/b (ascending coefficients) -> (q, r), a = q·b + r.

    Requires deg(a) >= deg(b) after trimming.  Noise-level remainders break
    the loop early so float dust from the B_N root product can never
    masquerade as an extra ladder element.
    """
    a = _trim(np.asarray(a, dtype=float))
    b = _trim(np.asarray(b, dtype=float))
    if len(a) < len(b):
        raise STSynthesisError(
            "internal: polynomial division called with deg(a) < deg(b)")
    q = np.zeros(max(len(a) - len(b) + 1, 1))
    r = a.copy()
    b_scale = abs(float(b[-1]))
    for _ in range(len(a) + 2):
        rt = _trim(r)
        if len(rt) < len(b):
            break
        if len(rt) == 1 and abs(rt[0]) <= 1e-11 * max(b_scale, 1e-300):
            break  # remainder is noise: the ladder is exhausted
        shift = len(rt) - len(b)
        c = rt[-1] / b[-1]
        q[shift] += c
        r = _trim(r - c * np.pad(b, (shift, 0)))
    else:
        raise STSynthesisError("internal: polynomial division did not "
                               "terminate")
    return q, _trim(r)


def _butterworth_coef_scale(n: int) -> float:
    """max |coefficient| of B_N — the precision-limiting scale of the
    double-precision Butterworth polynomial."""
    return float(np.max(np.abs(_butterworth_poly(n))))


def _default_tol_db(n: int) -> float:
    """Order-aware verification tolerance.

    Strict 1e-9 dB up to N = 20 (measured fidelity ≤ 5.5e-11 dB there);
    beyond, scaled by max|B_N coef|/1e4 — the coefficient growth is what
    limits re-analysis fidelity, not the synthesis itself.  A genuine
    synthesis bug (wrong denormalization, wrong structure) errs by
    O(0.1..100) dB and is caught at every order with wide margin.
    """
    scale = _butterworth_coef_scale(n)
    return 1e-9 * max(1.0, scale / 1e4)


def _cauer_g_values(n: int, side: str) -> tuple[list[float], list[str]]:
    """Cauer method-I continued fraction -> (g-values, kinds), input->output.

    Normalized (R = 1 ohm, wc = 1 rad/s).  The load side expands
    Z_out = odd(B_N)/even(B_N) — the impedance seen from the load port with
    the source shorted — whose quotients come out load-end first, so the
    result is reversed at the end.  The source side expands
    Z_in = even(B_N)/odd(B_N) — seen from the source with the load open —
    already in input->output order.  When deg(num) < deg(den) the expansion
    starts by inverting (F(∞) = 0): the ladder for that immittance then
    begins with a shunt element, which is exactly the structural rule for
    each side (load: start series; source: end shunt).
    """
    bn = _butterworth_poly(n)
    even = np.zeros(n + 1)
    even[0::2] = bn[0::2]
    odd = np.zeros(n + 1)
    odd[1::2] = bn[1::2]
    if side == "load":
        num, den = odd, even
        reverse = True
    else:
        num, den = even, odd
        reverse = False
    a, b = num, den
    if len(_trim(a)) < len(_trim(b)):
        a, b = b, a          # F(∞) = 0 → invert: first element is shunt
        kind = "shunt"
    else:
        kind = "series"
    gvals: list[float] = []
    kinds: list[str] = []
    for _ in range(2 * n + 4):
        q, r = _polydiv(a, b)
        qt = _trim(q)
        if (len(qt) != 2 or qt[1] <= 0.0
                or abs(qt[0]) > 1e-9 * qt[1]):
            raise STSynthesisError(
                f"Cauer quotient is not a positive reactance (n={n}, "
                f"side={side}, quotient={q!r}) — the Butterworth split did "
                f"not produce a positive-element ladder")
        gvals.append(float(qt[1]))
        kinds.append(kind)
        rb = _trim(r)
        bb = _trim(b)
        if np.max(np.abs(rb)) <= 1e-11 * max(abs(float(bb[-1])), 1e-300):
            break  # remainder is noise: all n elements extracted
        a, b = b, r
        kind = "shunt" if kind == "series" else "series"
    else:
        raise STSynthesisError(
            f"Cauer continued fraction did not terminate (n={n}, "
            f"side={side})")
    if len(gvals) != n:
        raise STSynthesisError(
            f"Cauer expansion produced {len(gvals)} elements for order {n} "
            f"(side={side}) — internal inconsistency")
    if reverse:
        gvals.reverse()
        kinds.reverse()
    return gvals, kinds


def _lp_elements(gvals: list[float], kinds: list[str],
                 r0: float, wc: float) -> list[LCElement]:
    """Denormalize lowpass g-values: series L = g·r0/wc, shunt C = g/(r0·wc)."""
    return [LCElement("L_series" if k == "series" else "C_shunt",
                      float(g) * r0 / wc if k == "series"
                      else float(g) / (r0 * wc))
            for k, g in zip(kinds, gvals)]


def _hp_elements(gvals: list[float], kinds: list[str],
                 r0: float, wc: float) -> list[LCElement]:
    """Denormalize highpass (dual): series C = 1/(g·r0·wc), shunt L = r0/(g·wc)."""
    return [LCElement("C_series" if k == "series" else "L_shunt",
                      1.0 / (float(g) * r0 * wc) if k == "series"
                      else r0 / (float(g) * wc))
            for k, g in zip(kinds, gvals)]


@dataclass(frozen=True)
class STLadder:
    """Singly-terminated Butterworth LC ladder.

    ``side`` is "load" (R_S = 0 ideal voltage source, R_L = r0) or "source"
    (R_S = r0, R_L = ∞ open load).  ``order`` is the element count = realized
    pole order (LP/HP — no band doubling exists here).  ``response`` is
    "lowpass" or "highpass".

    Only the element-chain analysis is meaningful on this class: transducer
    gain and S-parameters are undefined for singly-terminated filters (see
    the module docstring).  :meth:`transfer` / :meth:`transfer_db` give the
    voltage transfer H = V_out / V_src; :meth:`verify` re-analyzes the
    network against the defining Butterworth target.
    """

    elements: list[LCElement]
    side: str
    r0: float
    cutoff_hz: float
    order: int
    response: str  # "lowpass" | "highpass"

    def __post_init__(self):
        if self.side not in _SIDES:
            raise ValueError(
                f"side must be 'load' or 'source' (got {self.side!r})")
        if self.response not in ("lowpass", "highpass"):
            raise ValueError(
                "response must be 'lowpass' or 'highpass' — singly-terminated "
                f"band ladders are roadmap (got {self.response!r})")
        _check_scale(self.r0, self.cutoff_hz)
        if self.order != len(self.elements) or self.order < 1:
            raise ValueError(
                f"order {self.order} must equal the element count "
                f"{len(self.elements)} (>= 1)")
        series = [el.kind in _SERIES_KINDS for el in self.elements]
        shunt = [el.kind in _SHUNT_KINDS for el in self.elements]
        if not all(s != h for s, h in zip(series, shunt)):
            raise ValueError(
                "elements must be pure series/shunt reactances (no resonant "
                "composites in singly-terminated Butterworth ladders)")
        for a, b in zip(series, series[1:]):
            if a == b:
                raise ValueError("series/shunt elements must alternate")
        if self.side == "load" and not series[0]:
            raise ValueError(
                "load-side ladder must start with a series element — an "
                "input shunt is absorbed by the shorted (ideal voltage) source")
        if self.side == "source" and not shunt[-1]:
            raise ValueError(
                "source-side ladder must end with a shunt element — an "
                "output series element is absorbed by the open load")
        want_series = ("L_series" if self.response == "lowpass"
                       else "C_series")
        want_shunt = ("C_shunt" if self.response == "lowpass"
                      else "L_shunt")
        for el, s in zip(self.elements, series):
            want = want_series if s else want_shunt
            if el.kind != want:
                raise ValueError(
                    f"{self.response} element mismatch: {el.kind} != {want}")
            if not (el.value > 0.0 and math.isfinite(el.value)):
                raise ValueError(
                    f"element values must be positive and finite "
                    f"(got {el.value!r})")

    @property
    def cutoff_rad(self) -> float:
        return 2.0 * math.pi * self.cutoff_hz

    @property
    def r_source(self) -> float:
        """0.0 (load side — ideal voltage source) or r0 (source side)."""
        return 0.0 if self.side == "load" else self.r0

    @property
    def r_load(self) -> float:
        """r0 (load side) or ∞ (source side — open load)."""
        return self.r0 if self.side == "load" else math.inf

    def to_ladder(self) -> LCLadder:
        """Bridge to the shared ABCD machinery.

        NOTE: only the element-chain analysis (``ladder_abcd`` /
        ``ladder_transfer``) is meaningful on the result — ``ladder_gt_db``
        and ``ladder_s_params`` assume a matched reference impedance and are
        undefined for this termination.
        """
        return LCLadder(list(self.elements), self.r_source, self.r_load,
                        self.cutoff_hz, self.order, self.response)

    def transfer(self, s) -> np.ndarray:
        """H(s) = V_out / V_src — the only transfer meaningful here.

        Load side: 1/(A + B/r0);  source side: 1/(A + r0·C).  Both are the
        IEEE limits of the shared thevenin-form ``ladder_transfer``.
        """
        return ladder_transfer(self.to_ladder(), s)

    def transfer_db(self, f_hz) -> np.ndarray:
        """20·log10|H| in dB.  For highpass, f = 0 is the honest −∞ limit
        (element impedances diverge); keep sweeps strictly above 0."""
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        with np.errstate(divide="ignore", invalid="ignore"):
            mag = np.abs(self.transfer(2j * np.pi * f))
            return 20.0 * np.log10(mag)

    def describe(self) -> str:
        if self.side == "load":
            term = (f"R_S = 0 (shorted — ideal voltage source), "
                    f"R_L = {self.r0:g} ohm — singly terminated at the load")
        else:
            term = (f"R_S = {self.r0:g} ohm, R_L = inf (open load) — "
                    f"singly terminated at the source")
        head = (f"Butterworth {self.response} LC ladder "
                f"(singly-terminated), N={self.order}, "
                f"fc={self.cutoff_hz:g} Hz\n  {term}")
        lines = [head]
        for i, el in enumerate(self.elements, start=1):
            unit = "H" if el.kind.startswith("L") else "F"
            pos = "series" if "series" in el.kind else "shunt"
            lines.append(f"  {el.kind[0]}{i} = {_si(el.value, unit)}"
                         f"  ({pos})")
        lines.append("  note: S-parameters / transducer gain are undefined "
                     "for singly-terminated ladders; the verified metric is "
                     "|H| = |V_out/V_src|")
        return "\n".join(lines)

    def verify(self, f_hz=None, tol_db: float | None = None) -> float:
        """Re-analyze the network; compare |H|² to the Butterworth target.

        Default grid: four decades around fc (2001 points).  ``tol_db``
        None selects the order-aware default (:func:`_default_tol_db`);
        an explicit value is honored exactly.  Returns the max |Δ| in dB;
        raises :class:`STSynthesisError` above the tolerance — a wrong
        g-formula or denormalization fails loudly instead of printing bad
        coils.
        """
        if tol_db is None:
            tol_db = _default_tol_db(self.order)
        if f_hz is None:
            f_hz = np.logspace(math.log10(self.cutoff_hz / 100.0),
                               math.log10(self.cutoff_hz * 100.0), 2001)
        f = np.atleast_1d(np.asarray(f_hz, dtype=float))
        if np.any(f <= 0.0) or np.any(~np.isfinite(f)):
            raise ValueError("verify frequencies must be positive and finite")
        wn = (2.0 * np.pi * f) / self.cutoff_rad
        if self.response == "lowpass":
            target_db = -10.0 * np.log10(1.0 + wn ** (2 * self.order))
        else:
            target_db = -10.0 * np.log10(1.0 + wn ** (-2 * self.order))
        got_db = self.transfer_db(f)
        err = float(np.max(np.abs(got_db - target_db)))
        if not math.isfinite(err) or err > tol_db:
            raise STSynthesisError(
                f"singly-terminated ladder verification failed: max |Δ| = "
                f"{err:.3e} dB > {tol_db:.1e} dB (N={self.order}, "
                f"side={self.side}, {self.response})")
        return err


def st_lowpass_g(n: int, side: str) -> np.ndarray:
    """Normalized g-values of the singly-terminated Butterworth lowpass.

    R = 1 ohm, wc = 1 rad/s, input->output order.  Denormalize: series
    L_k = g_k·r0/wc, shunt C_k = g_k/(r0·wc).  Endpoint identities (exact):
    the element nearest the termination has g = sin(π/2N), the input-end
    element g = N·sin(π/2N) — mirrored on the source side.
    """
    _check_order_side(n, side)
    gvals, _ = _cauer_g_values(n, side)
    return np.array(gvals)


def st_highpass_g(n: int, side: str) -> np.ndarray:
    """Normalized g-values of the singly-terminated Butterworth highpass.

    Same Cauer solution as the lowpass (the dual map is applied at
    denormalization): series C_k = 1/(g_k·r0·wc), shunt L_k = r0/(g_k·wc).
    """
    _check_order_side(n, side)
    gvals, _ = _cauer_g_values(n, side)
    return np.array(gvals)


def st_lowpass(n: int, r0: float, fc: float, side: str) -> STLadder:
    """Synthesize (and self-verify) a singly-terminated Butterworth lowpass.

    ``side`` "load": R_S = 0 (ideal voltage source), R_L = r0.
    ``side`` "source": R_S = r0, R_L = ∞ (open load).
    """
    _check_order_side(n, side)
    _check_scale(r0, fc)
    gvals, kinds = _cauer_g_values(n, side)
    wc = 2.0 * math.pi * fc
    lad = STLadder(_lp_elements(gvals, kinds, r0, wc), side, float(r0),
                   float(fc), int(n), "lowpass")
    lad.verify()
    return lad


def st_highpass(n: int, r0: float, fc: float, side: str) -> STLadder:
    """Synthesize (and self-verify) a singly-terminated Butterworth highpass
    (element-wise dual of :func:`st_lowpass`)."""
    _check_order_side(n, side)
    _check_scale(r0, fc)
    gvals, kinds = _cauer_g_values(n, side)
    wc = 2.0 * math.pi * fc
    lad = STLadder(_hp_elements(gvals, kinds, r0, wc), side, float(r0),
                   float(fc), int(n), "highpass")
    lad.verify()
    return lad