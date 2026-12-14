"""Passive LC ladder synthesis (Butterworth, doubly terminated).

A lossless LC ladder between a source resistance R_S and a load resistance
R_L realizes the Butterworth transducer gain

    G_T(w) = 1 / (1 + (w/wc)^(2N))

exactly — no active stages, no op-amps.  Element values come from the classic
closed-form g-values of the maximally-flat ladder (Zverev / van Valkenburg):

    g_k = 2·sin((2k-1)·pi / (2N)),   k = 1..N,   R_S = R_L = 1 (normalized)

denormalized by an impedance level R0 [ohm] and a cutoff wc [rad/s]:

    lowpass   (series L / shunt C alternating, odd k = series):
        series L_k = g_k · R0 / wc          [H]
        shunt  C_k = g_k / (R0 · wc)        [F]
    highpass  (dual: series C / shunt L, odd k = series):
        series C_k = 1 / (g_k · R0 · wc)    [F]
        shunt  L_k = R0 / (g_k · wc)        [H]

Every ladder built here is verified by re-analyzing the network: the ABCD
matrix cascade is evaluated and the transducer gain G_T = 4·(R_S/R_L)·|H|²
must reproduce 1/(1+(w/wc)^(2N)) — see tests/test_lc.py.  If a g-formula were
wrong the check fails loudly instead of printing bad coils.

Status: the g-value engines live in their own modules — Butterworth here,
Chebyshev Type-I in :mod:`filterlab.lc_chebyshev`, bandpass/bandstop via the
classic lowpass-prototype transformations in :mod:`filterlab.lc_band`.
Chebyshev Type-II / elliptic LC ladders need transmission-zero extraction
and are on the roadmap — deliberately *not* stubbed with unverified formulas.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "LCElement",
    "LCLadder",
    "butterworth_g",
    "lc_lowpass",
    "lc_highpass",
    "ladder_abcd",
    "ladder_transfer",
    "ladder_gt_db",
    "ladder_s_params",
    "ladder_image_impedances",
    "with_coil_q",
    "verify_butterworth",
]

# Engineering SI prefixes (descending), for readable element values.
_PREFIXES = [("p", 1e-12), ("n", 1e-9), ("µ", 1e-6), ("m", 1e-3),
             ("", 1.0), ("k", 1e3), ("M", 1e6)]


def _si(value: float, unit: str) -> str:
    """Format *value* in *unit* ('H' or 'F') with an engineering prefix."""
    av = abs(value)
    if av == 0.0:
        return f"0 {unit}"
    pfx, scale = "", 1.0
    for p, s in _PREFIXES:
        if av >= s:
            pfx, scale = p, s
    return f"{value / scale:.6g} {pfx}{unit}"


@dataclass(frozen=True)
class LCElement:
    """One ladder element.

    ``kind`` is one of ``"L_series"``, ``"C_shunt"``, ``"C_series"``,
    ``"L_shunt"``, or the two resonant composites used by bandstop ladders
    (``"LpCp_series"`` — a parallel LC tank as a *series arm*, and
    ``"LsCs_shunt"`` — a series LC as a *shunt arm*).  ``value`` is in
    henries (or farads for C-only kinds); ``value2`` is the farad value of
    the capacitor inside a composite kind, zero otherwise.

    ``r_series`` is an optional series resistance (ohms) modelling coil loss
    (finite Q).  Only inductors carry it — for composites it is the loss of
    the tank's inductor — capacitor ESR is neglected here (usually
    negligible below RF; documented limitation, not silently wrong).
    """

    kind: str
    value: float
    r_series: float = 0.0
    value2: float = 0.0

    def __post_init__(self):
        if self.r_series != 0.0 and not self.kind.startswith("L"):
            raise ValueError(
                f"r_series (coil loss) is only defined for inductors, got "
                f"kind {self.kind!r}")
        if self.r_series < 0.0:
            raise ValueError("r_series must be non-negative (passivity)")
        if self.kind in ("LpCp_series", "LsCs_shunt"):
            if self.value <= 0.0 or self.value2 <= 0.0:
                raise ValueError(
                    f"{self.kind} needs positive L (value) and C (value2)")
        elif self.value2 != 0.0:
            raise ValueError(
                f"value2 is only defined for resonant composite kinds, "
                f"got kind {self.kind!r}")

    @property
    def resonates_at_hz(self) -> float | None:
        """Resonant frequency of a composite kind, else None."""
        if self.kind in ("LpCp_series", "LsCs_shunt"):
            return float(1.0 / (2.0 * np.pi * np.sqrt(self.value * self.value2)))
        return None

    def describe(self) -> str:
        if self.kind == "LpCp_series":
            f0 = self.resonates_at_hz
            base = (f"L||C = {_si(self.value, 'H')} || {_si(self.value2, 'F')}"
                    f"  (series resonator, f0 = {_si(f0, 'Hz')})")
        elif self.kind == "LsCs_shunt":
            f0 = self.resonates_at_hz
            base = (f"L-C = {_si(self.value, 'H')} + {_si(self.value2, 'F')}"
                    f"  (shunt resonator, f0 = {_si(f0, 'Hz')})")
        else:
            unit = "H" if self.kind.startswith("L") else "F"
            sym = self.kind[0]
            pos = "series" if "series" in self.kind else "shunt"
            base = f"{sym} = {_si(self.value, unit)}  ({pos})"
        if self.r_series != 0.0:
            base += f", R_s = {self.r_series:,.6g} ohm"
        return base


@dataclass
class LCLadder:
    """Passive LC ladder: lowpass / highpass / bandpass / bandstop.

    ``cutoff_hz`` is the -3 dB (or band-edge) frequency for LP/HP; for band
    responses it is the geometric center sqrt(f1·f2), with the two edges in
    ``band = (f1, f2)``.  ``order`` is the realized pole count (for band
    ladders that is twice the lowpass prototype order — the same convention
    as :class:`filterlab.core.spec.FilterSpec.order`, which stores the
    *prototype* order for band filters).
    """

    elements: list[LCElement]
    r_source: float
    r_load: float
    cutoff_hz: float
    order: int
    response: str  # "lowpass" | "highpass" | "bandpass" | "bandstop"
    band: tuple[float, float] | None = None  # (f1, f2) Hz, band responses

    @property
    def cutoff_rad(self) -> float:
        return 2.0 * np.pi * self.cutoff_hz

    @property
    def is_band(self) -> bool:
        return self.response in ("bandpass", "bandstop")

    def describe(self, approx: str = "Butterworth") -> str:
        term = (f"R_S=R_L={self.r_source:g} ohm"
                if self.r_source == self.r_load else
                f"R_S={self.r_source:g}, R_L={self.r_load:g} ohm")
        if self.is_band:
            f1, f2 = self.band
            head = (f"{approx} {self.response} LC ladder, "
                    f"prototype N={self.order // 2} (realized order "
                    f"{self.order}), f1={f1:g} Hz, f2={f2:g} Hz, "
                    f"f0={self.cutoff_hz:g} Hz, {term}:")
        else:
            head = (f"{approx} {self.response} LC ladder, N={self.order}, "
                    f"fc={self.cutoff_hz:g} Hz, {term}:")
        lines = [head]
        for el in self.elements:
            lines.append(f"  {el.describe()}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# g-values and ladder construction
# ---------------------------------------------------------------------------

def butterworth_g(n: int) -> np.ndarray:
    """Closed-form element values of the N-th order Butterworth ladder.

    g_k = 2·sin((2k-1)·pi/(2N)) for a doubly-terminated (R_S = R_L) ladder.
    Reproduces the classic tables: N=3 -> [1, 2, 1]; N=5 -> [.618, 1.618, 2, ...].
    """
    if n < 1:
        raise ValueError("order must be >= 1")
    k = np.arange(1, n + 1)
    return 2.0 * np.sin((2 * k - 1) * np.pi / (2 * n))


def lc_lowpass(n: int, r0: float, fc: float) -> LCLadder:
    """Butterworth LC lowpass ladder: series L / shunt C, odd k = series L."""
    if r0 <= 0 or fc <= 0:
        raise ValueError("r0 and fc must be positive")
    g = butterworth_g(n)
    wc = 2.0 * np.pi * fc
    els: list[LCElement] = []
    for k, gk in enumerate(g, start=1):
        if k % 2:  # odd -> series inductor
            els.append(LCElement("L_series", float(gk) * r0 / wc))
        else:      # even -> shunt capacitor
            els.append(LCElement("C_shunt", float(gk) / (r0 * wc)))
    return LCLadder(els, r0, r0, fc, n, "lowpass")


def lc_highpass(n: int, r0: float, fc: float) -> LCLadder:
    """Butterworth LC highpass ladder (dual): series C / shunt L."""
    if r0 <= 0 or fc <= 0:
        raise ValueError("r0 and fc must be positive")
    g = butterworth_g(n)
    wc = 2.0 * np.pi * fc
    els: list[LCElement] = []
    for k, gk in enumerate(g, start=1):
        if k % 2:  # odd -> series capacitor
            els.append(LCElement("C_series", 1.0 / (float(gk) * r0 * wc)))
        else:      # even -> shunt inductor
            els.append(LCElement("L_shunt", r0 / (float(gk) * wc)))
    return LCLadder(els, r0, r0, fc, n, "highpass")


# ---------------------------------------------------------------------------
# Network analysis (ABCD cascade) — the verification engine
# ---------------------------------------------------------------------------

def _element_abcd(el: LCElement, s) -> np.ndarray:
    """ABCD matrix of one element at complex frequency ``s`` (scalar or array).

    Series elements contribute a series impedance (top-right); shunt elements
    a shunt admittance (bottom-left).  Inductors may carry a series resistance
    ``r_series`` (finite-Q coil model: Z = R_s + sL).  Returns shape
    ``s.shape + (2, 2)``.
    """
    s = np.asarray(s, dtype=complex)
    m = np.zeros(s.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = 1.0
    m[..., 1, 1] = 1.0
    if el.kind == "L_series":
        m[..., 0, 1] = el.r_series + s * el.value
    elif el.kind == "C_series":
        m[..., 0, 1] = 1.0 / (s * el.value)
    elif el.kind == "C_shunt":
        m[..., 1, 0] = s * el.value
    elif el.kind == "L_shunt":
        m[..., 1, 0] = 1.0 / (el.r_series + s * el.value)
    elif el.kind == "LpCp_series":
        # Parallel LC tank as a series arm: Z = (R_s + sL) || 1/(sC)
        #                          = (R_s + sL) / (1 + sC·(R_s + sL))
        # At an exact resonance the denominator vanishes: the divergence is
        # structural (a tank *is* an open at f0), so numpy's warnings are
        # suppressed here — callers treat non-finite results as singular.
        zl = el.r_series + s * el.value
        with np.errstate(divide="ignore", invalid="ignore"):
            m[..., 0, 1] = zl / (1.0 + s * el.value2 * zl)
    elif el.kind == "LsCs_shunt":
        # Series LC as a shunt arm: Y = 1 / (R_s + sL + 1/(sC))
        #                          = sC / (1 + sC·(R_s + sL))
        with np.errstate(divide="ignore", invalid="ignore"):
            m[..., 1, 0] = (s * el.value2
                            / (1.0 + s * el.value2
                               * (el.r_series + s * el.value)))
    else:
        raise ValueError(f"unknown element kind {el.kind}")
    return m


def ladder_abcd(ladder: LCLadder, s) -> np.ndarray:
    """Total cascade ABCD matrix of the ladder (shape ``s.shape + (2, 2)``)."""
    s = np.asarray(s, dtype=complex)
    total = np.broadcast_to(np.eye(2, dtype=complex), s.shape + (2, 2)).copy()
    for el in ladder.elements:
        total = total @ _element_abcd(el, s)
    return total


def ladder_transfer(ladder: LCLadder, s) -> np.ndarray:
    """Voltage transfer H(s) = V_out / V_th of the terminated ladder.

    With the cascade ABCD = [[A, B], [C, D]] and load R_L:
    V_th = V_out·[(A + R_S·C) + (B + R_S·D)/R_L], hence
    H = 1 / [(A + R_S·C) + (B + R_S·D)/R_L].
    """
    total = ladder_abcd(ladder, s)
    a, b = total[..., 0, 0], total[..., 0, 1]
    c, d = total[..., 1, 0], total[..., 1, 1]
    rs, rl = ladder.r_source, ladder.r_load
    denom = (a + rs * c) + (b + rs * d) / rl
    # At an exact resonance (e.g. the geometric center of a bandstop
    # ladder) the ABCD entries diverge and H → 0: non-finite/zero-denominator
    # arithmetic here is the *expected* mathematical singularity, not a bug.
    # Consumers (verify_band, the Touchstone finiteness guard) mask or raise
    # on it; numpy's warnings would only be noise.
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1.0 / denom


def ladder_s_params(ladder: LCLadder, f_hz) -> tuple[np.ndarray, np.ndarray]:
    """(S11, S21) complex reflection/transmission at frequencies *f_hz* (Hz).

    Conventions (real terminations, port 2 loaded with R_L):

    * ``S11 = (Z_in − R_S)/(Z_in + R_S)`` — input reflection referenced to
      the source impedance, Z_in = (A·R_L + B)/(C·R_L + D).
    * ``S21 = 2·sqrt(R_S/R_L)·H`` — power-wave transmission, so the
      transducer gain is exactly ``G_T = |S21|²`` (power ratio → dB via
      10·log10).  For a lossless ladder |S11|² + |S21|² = 1 (unitarity),
      which the test-suite checks to ~1e-12.
    """
    f_hz = np.asarray(f_hz, dtype=float)
    s = 2j * np.pi * f_hz
    total = ladder_abcd(ladder, s)
    a, b = total[..., 0, 0], total[..., 0, 1]
    c, d = total[..., 1, 0], total[..., 1, 1]
    rs, rl = ladder.r_source, ladder.r_load
    # Exact resonances make these divisions singular (see ladder_transfer);
    # non-finite results there are expected, callers handle them.
    with np.errstate(divide="ignore", invalid="ignore"):
        z_in = (a * rl + b) / (c * rl + d)
        s11 = (z_in - rs) / (z_in + rs)
        h = 1.0 / ((a + rs * c) + (b + rs * d) / rl)
        s21 = 2.0 * np.sqrt(rs / rl) * h
    return s11, s21


def ladder_image_impedances(ladder: LCLadder, f_hz):
    """Image impedances (Z01, Z02) from the cascade ABCD, per port.

    For ABCD = [[A, B], [C, D]] (reciprocal):

        Z01 = sqrt(A·B / (C·D)),   Z02 = sqrt(B·D / (A·C))

    Z01 is the input impedance when port 2 is terminated in Z02 (and vice
    versa) — the defining fixed-point property, checked in the tests.  The
    principal square root is used; for passive ladders below resonance both
    come out with positive real part.  Requires C·D ≠ 0 and A·C ≠ 0 (a lone
    series or shunt element is degenerate — raises).
    """
    f_hz = np.asarray(f_hz, dtype=float)
    s = 2j * np.pi * f_hz
    total = ladder_abcd(ladder, s)
    a, b = total[..., 0, 0], total[..., 0, 1]
    c, d = total[..., 1, 0], total[..., 1, 1]
    if np.any(c * d == 0) or np.any(a * c == 0):
        raise ValueError(
            "image impedances are degenerate for this ladder (needs at "
            "least one series and one shunt element)")
    z01 = np.sqrt(a * b / (c * d))
    z02 = np.sqrt(b * d / (a * c))
    return z01, z02


def with_coil_q(ladder: LCLadder, q: float, at_hz: float | None = None) -> LCLadder:
    """Return a copy of *ladder* with finite coil Q as series resistance.

    Each inductor gets  R_s = ω_ref·L / Q  with ω_ref = 2π·``at_hz``
    (default: the ladder cutoff — for band ladders the geometric center
    f0, which is exactly where every resonator sits, so the Q reference
    is the resonator's own operating point).  This is the classic
    constant-resistance approximation of frequency-dependent coil loss,
    evaluated at the band edge where Q matters most.  Q → ∞ reproduces
    the lossless ladder exactly (verified in the tests); capacitors are
    untouched (ESR neglected — see :class:`LCElement`).  For composite
    resonant kinds the loss lands on the tank inductor.
    """
    if q <= 0:
        raise ValueError("q must be positive")
    at_hz = ladder.cutoff_hz if at_hz is None else at_hz
    w_ref = 2.0 * np.pi * at_hz
    els = []
    for el in ladder.elements:
        if el.kind.startswith("L"):
            els.append(LCElement(el.kind, el.value,
                                 r_series=w_ref * el.value / q,
                                 value2=el.value2))
        else:
            els.append(el)
    return LCLadder(els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    band=ladder.band)


def ladder_gt_db(ladder: LCLadder, f_hz) -> np.ndarray:
    """Transducer gain G_T = 4·(R_S/R_L)·|H|² in dB, for frequencies in Hz.

    G_T is a *power* ratio → 10·log10 (not 20·log10).
    """
    f_hz = np.asarray(f_hz, dtype=float)
    s = 2j * np.pi * f_hz
    h = ladder_transfer(ladder, s)
    gt = 4.0 * (ladder.r_source / ladder.r_load) * np.abs(h) ** 2
    return 10.0 * np.log10(np.maximum(gt, 1e-300))


def butterworth_target_db(ladder: LCLadder, f_hz) -> np.ndarray:
    """The defining Butterworth transducer gain in dB (target for checks)."""
    f_hz = np.asarray(f_hz, dtype=float)
    x = (f_hz / ladder.cutoff_hz) ** (2 * ladder.order)
    if ladder.response == "highpass":
        x = 1.0 / x
    return -10.0 * np.log10(1.0 + x)


def verify_butterworth(ladder: LCLadder, f_hz, tol: float = 1e-9) -> float:
    """Max |G_T - target| (dB) over the sweep; raises if above *tol*."""
    got = ladder_gt_db(ladder, f_hz)
    want = butterworth_target_db(ladder, f_hz)
    err = float(np.max(np.abs(got - want)))
    if err > tol:
        raise AssertionError(
            f"LC ladder verification failed: max G_T error {err:.3e} dB > {tol:g}"
        )
    return err