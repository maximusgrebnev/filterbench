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
Chebyshev Type-I in :mod:`filterbench.lc_chebyshev`, bandpass/bandstop via the
classic lowpass-prototype transformations in :mod:`filterbench.lc_band`.
Chebyshev Type-II / elliptic LC ladders need transmission-zero extraction
and are on the roadmap — deliberately *not* stubbed with unverified formulas.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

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
    "with_component_q",
    "with_parasitics",
    "verify_butterworth",
]

# Engineering SI prefixes (ascending), for readable element values.
_PREFIXES = [("f", 1e-15), ("p", 1e-12), ("n", 1e-9), ("µ", 1e-6), ("m", 1e-3),
             ("", 1.0), ("k", 1e3), ("M", 1e6), ("G", 1e9)]

_VALID_ELEMENT_KINDS = frozenset({
    "L_series", "C_shunt", "C_series", "L_shunt",
    "LpCp_series", "LsCs_shunt",
})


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
    r_esr: float = 0.0
    q_coil: float | None = None
    q_cap: float | None = None
    q_freq_dependent: bool = False
    dcr_ohm: float = 0.0
    srf_hz: float | None = None
    esl_h: float = 0.0

    def __post_init__(self):
        if self.kind not in _VALID_ELEMENT_KINDS:
            raise ValueError(
                f"unknown element kind {self.kind!r}; expected one of "
                f"{sorted(_VALID_ELEMENT_KINDS)}")
        if not (math.isfinite(self.value) and self.value > 0.0):
            raise ValueError(
                f"{self.kind} needs positive finite value (got {self.value})")
        if not (math.isfinite(self.r_series) and self.r_series >= 0.0):
            raise ValueError("r_series must be finite and non-negative (passivity)")
        if self.r_series != 0.0 and not self.kind.startswith("L"):
            raise ValueError(
                f"r_series (coil loss) is only defined for inductors, got "
                f"kind {self.kind!r}")
        if not (math.isfinite(self.r_esr) and self.r_esr >= 0.0):
            raise ValueError("r_esr must be finite and non-negative (passivity)")
        has_cap = self.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
        if self.r_esr != 0.0 and not has_cap:
            raise ValueError(
                f"r_esr (capacitor loss) is only defined for capacitor-bearing "
                f"elements, got kind {self.kind!r}")
        if self.q_coil is not None:
            if not (math.isfinite(self.q_coil) and self.q_coil > 0.0):
                raise ValueError("q_coil must be positive and finite")
            if not self.kind.startswith("L"):
                raise ValueError("q_coil is only defined for inductors")
        if self.q_cap is not None:
            if not (math.isfinite(self.q_cap) and self.q_cap > 0.0):
                raise ValueError("q_cap must be positive and finite")
            if not has_cap:
                raise ValueError("q_cap is only defined for capacitor-bearing elements")
        if not (math.isfinite(self.dcr_ohm) and self.dcr_ohm >= 0.0):
            raise ValueError("dcr_ohm must be finite and non-negative (passivity)")
        if self.dcr_ohm != 0.0 and not self.kind.startswith("L"):
            raise ValueError("dcr_ohm is only defined for inductors")
        if self.srf_hz is not None:
            if not (math.isfinite(self.srf_hz) and self.srf_hz > 0.0):
                raise ValueError("srf_hz must be positive and finite")
            if not self.kind.startswith("L"):
                raise ValueError("srf_hz is only defined for inductors")
        if not (math.isfinite(self.esl_h) and self.esl_h >= 0.0):
            raise ValueError("esl_h must be finite and non-negative (passivity)")
        if self.esl_h != 0.0 and not has_cap:
            raise ValueError("esl_h is only defined for capacitor-bearing elements")
        if self.kind in ("LpCp_series", "LsCs_shunt"):
            if not (math.isfinite(self.value2) and self.value2 > 0.0):
                raise ValueError(
                    f"{self.kind} needs positive finite L (value) and C (value2)")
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

    def describe(self, *, balanced: bool = False) -> str:
        is_bal_series = balanced and self.kind in ("LpCp_series", "L_series", "C_series")
        if self.kind == "LpCp_series":
            f0 = self.resonates_at_hz
            l_v = 0.5 * self.value if is_bal_series else self.value
            c_v = 2.0 * self.value2 if is_bal_series else self.value2
            pos_tag = "series resonator ×2 rails" if is_bal_series else "series resonator"
            base = (f"L||C = {_si(l_v, 'H')} || {_si(c_v, 'F')}"
                    f"  ({pos_tag}, f0 = {_si(f0, 'Hz')})")
        elif self.kind == "LsCs_shunt":
            f0 = self.resonates_at_hz
            base = (f"L-C = {_si(self.value, 'H')} + {_si(self.value2, 'F')}"
                    f"  (shunt resonator, f0 = {_si(f0, 'Hz')})")
        else:
            unit = "H" if self.kind.startswith("L") else "F"
            sym = self.kind[0]
            if is_bal_series:
                disp_v = 0.5 * self.value if self.kind == "L_series" else 2.0 * self.value
                pos = "series ×2 rails"
            else:
                disp_v = self.value
                pos = "series" if "series" in self.kind else "shunt"
            base = f"{sym} = {_si(disp_v, unit)}  ({pos})"
        z_scale = 0.5 if is_bal_series else 1.0
        if self.r_series != 0.0:
            base += f", R_s = {self.r_series * z_scale:,.6g} Ω"
        if self.r_esr != 0.0:
            base += f", ESR = {self.r_esr * z_scale:,.6g} Ω"
        if self.q_coil is not None and self.q_freq_dependent:
            base += f", Q_L = {self.q_coil:g}"
        if self.q_cap is not None and self.q_freq_dependent:
            base += f", Q_C = {self.q_cap:g}"
        if self.dcr_ohm != 0.0:
            base += f", DCR = {_si(self.dcr_ohm * z_scale, 'Ω')}"
        if self.srf_hz is not None:
            base += f", SRF = {_si(self.srf_hz, 'Hz')}"
        if self.esl_h != 0.0:
            base += f", ESL = {_si(self.esl_h * z_scale, 'H')}"
        return base


@dataclass
class LCLadder:
    """Passive LC ladder: lowpass / highpass / bandpass / bandstop.

    ``cutoff_hz`` is the -3 dB (or band-edge) frequency for LP/HP; for band
    responses it is the geometric center sqrt(f1·f2), with the two edges in
    ``band = (f1, f2)``.  ``order`` is the realized pole count (for band
    ladders that is twice the lowpass prototype order — the same convention
    as :class:`filterbench.core.spec.FilterSpec.order`, which stores the
    *prototype* order for band filters).
    """

    elements: list[LCElement]
    r_source: float
    r_load: float
    cutoff_hz: float
    order: int
    response: str  # "lowpass" | "highpass" | "bandpass" | "bandstop"
    band: tuple[float, float] | None = None  # (f1, f2) Hz, band responses
    balanced: bool = False  # True = differential split-series topology
    approx: str | None = None  # optional approximation label (e.g. "Elliptic", "Chebyshev")

    @property
    def cutoff_rad(self) -> float:
        return 2.0 * np.pi * self.cutoff_hz

    @property
    def is_band(self) -> bool:
        return self.response in ("bandpass", "bandstop")

    def describe(self, approx: str | None = None) -> str:
        ap_lbl = approx if approx is not None else (self.approx or "Butterworth")
        same_term = (
            self.r_source == self.r_load
            or math.isclose(self.r_source, self.r_load, rel_tol=1e-9, abs_tol=0.0)
        )
        term = (f"R_S=R_L={self.r_source:g} Ω"
                if same_term else
                f"R_S={self.r_source:g}, R_L={self.r_load:g} Ω")
        bal_tag = " [Balanced Differential]" if self.balanced else ""
        if self.is_band:
            if self.band is None:
                raise ValueError("band ladder is missing band=(f1, f2)")
            f1, f2 = self.band
            head = (f"{ap_lbl} {self.response} LC ladder{bal_tag}, "
                    f"prototype N={self.order // 2} (realized order "
                    f"{self.order}), f1={f1:g} Hz, f2={f2:g} Hz, "
                    f"f0={self.cutoff_hz:g} Hz, {term}:")
        else:
            head = (f"{ap_lbl} {self.response} LC ladder{bal_tag}, N={self.order}, "
                    f"fc={self.cutoff_hz:g} Hz, {term}:")
        lines = [head]
        for el in self.elements:
            lines.append(f"  {el.describe(balanced=self.balanced)}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# g-values and ladder construction
# ---------------------------------------------------------------------------

def butterworth_g(n: int) -> np.ndarray:
    """Closed-form element values of the N-th order Butterworth ladder.

    g_k = 2·sin((2k-1)·pi/(2N)) for a doubly-terminated (R_S = R_L) ladder.
    Reproduces the classic tables: N=3 -> [1, 2, 1]; N=5 -> [.618, 1.618, 2, ...].
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("order must be a positive integer")
    n = int(n)
    k = np.arange(1, n + 1)
    return 2.0 * np.sin((2 * k - 1) * np.pi / (2 * n))


def lc_lowpass(n: int, r0: float, fc: float, *, topology: str = "t") -> LCLadder:
    """Butterworth LC lowpass ladder.

    ``topology="t"`` (default, series-first): odd k = ``L_series``, even k = ``C_shunt``
    (minimum capacitors for odd N).
    ``topology="pi"`` (exact impedance dual, shunt-first): odd k = ``C_shunt``,
    even k = ``L_series`` (minimum inductors for odd N).
    """
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc) and fc > 0.0):
        raise ValueError("r0 and fc must be positive and finite")
    if topology not in ("t", "pi"):
        raise ValueError(f"topology must be 't' or 'pi' (got {topology!r})")
    g = butterworth_g(n)
    wc = 2.0 * np.pi * fc
    els: list[LCElement] = []
    shunt_first = (topology == "pi")
    for k, gk in enumerate(g, start=1):
        is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
        if is_shunt:
            els.append(LCElement("C_shunt", float(gk) / (r0 * wc)))
        else:
            els.append(LCElement("L_series", float(gk) * r0 / wc))
    return LCLadder(els, float(r0), float(r0), float(fc), int(n), "lowpass", approx="Butterworth")


def lc_highpass(n: int, r0: float, fc: float, *, topology: str = "t") -> LCLadder:
    """Butterworth LC highpass ladder (LP→HP frequency-inversion dual).

    ``topology="t"`` (default, series-first): odd k = ``C_series``, even k = ``L_shunt``
    (minimum inductors for odd N).
    ``topology="pi"`` (shunt-first): odd k = ``L_shunt``, even k = ``C_series``
    (minimum capacitors for odd N).
    """
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc) and fc > 0.0):
        raise ValueError("r0 and fc must be positive and finite")
    if topology not in ("t", "pi"):
        raise ValueError(f"topology must be 't' or 'pi' (got {topology!r})")
    g = butterworth_g(n)
    wc = 2.0 * np.pi * fc
    els: list[LCElement] = []
    shunt_first = (topology == "pi")
    for k, gk in enumerate(g, start=1):
        is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
        if is_shunt:
            els.append(LCElement("L_shunt", r0 / (float(gk) * wc)))
        else:
            els.append(LCElement("C_series", 1.0 / (float(gk) * r0 * wc)))
    return LCLadder(els, float(r0), float(r0), float(fc), int(n), "highpass", approx="Butterworth")


# ---------------------------------------------------------------------------
# Network analysis (ABCD cascade) — the verification engine
# ---------------------------------------------------------------------------

def _inductor_z(L: float | np.ndarray, el: LCElement, s: np.ndarray,
                abs_s: np.ndarray | None = None) -> np.ndarray:
    """Impedance of an inductor branch including optional R_s, DCR, constant-Q, and SRF C_par."""
    r = el.r_series + el.dcr_ohm
    if el.q_freq_dependent and el.q_coil is not None:
        mag_s = np.abs(s) if abs_s is None else abs_s
        z = r + (mag_s * L / el.q_coil) + s * L
    else:
        z = r + s * L
    if el.srf_hz is not None:
        w_srf = 2.0 * math.pi * el.srf_hz
        c_par = 1.0 / (w_srf * w_srf * L)
        return z / (1.0 + s * c_par * z)
    return z


def _capacitor_y(C: float | np.ndarray, el: LCElement, s: np.ndarray,
                 abs_s: np.ndarray | None = None) -> np.ndarray:
    """Admittance of a capacitor branch including optional ESR, constant-Q, and series ESL."""
    if el.q_freq_dependent and el.q_cap is not None:
        mag_s = np.abs(s) if abs_s is None else abs_s
        y = s * C + (mag_s * C / el.q_cap)
        y_core = y / (1.0 + y * el.r_esr) if el.r_esr != 0.0 else y
    elif el.r_esr != 0.0:
        y_core = (s * C) / (1.0 + s * C * el.r_esr)
    else:
        y_core = s * C
    if el.esl_h != 0.0:
        return y_core / (1.0 + s * el.esl_h * y_core)
    return y_core


def _element_zy(el: LCElement, s: np.ndarray,
                abs_s: np.ndarray | None = None,
                v1: float | np.ndarray | None = None,
                v2: float | np.ndarray | None = None) -> tuple[bool, np.ndarray]:
    """Return ``(is_series, Z_or_Y)`` for one LC element at complex frequency ``s``."""
    val1 = el.value if v1 is None else v1
    val2 = el.value2 if v2 is None else v2
    kind = el.kind
    if kind == "L_series":
        return True, _inductor_z(val1, el, s, abs_s)
    if kind == "C_series":
        return True, 1.0 / _capacitor_y(val1, el, s, abs_s)
    if kind == "C_shunt":
        return False, _capacitor_y(val1, el, s, abs_s)
    if kind == "L_shunt":
        return False, 1.0 / _inductor_z(val1, el, s, abs_s)
    if kind == "LpCp_series":
        zl = _inductor_z(val1, el, s, abs_s)
        yc = _capacitor_y(val2, el, s, abs_s)
        return True, zl / (1.0 + yc * zl)
    if kind == "LsCs_shunt":
        zl = _inductor_z(val1, el, s, abs_s)
        yc = _capacitor_y(val2, el, s, abs_s)
        return False, yc / (1.0 + yc * zl)
    raise ValueError(f"unknown element kind {kind}")


def _element_abcd(el: LCElement, s) -> np.ndarray:
    """ABCD matrix of one element at complex frequency ``s`` (scalar or array).

    Supports ideal L/C, constant series resistance (``r_series`` for coils,
    ``r_esr`` for capacitors), and frequency-dependent constant-Q models
    (``q_coil``, ``q_cap`` with ``q_freq_dependent=True``).
    """
    s = np.asarray(s, dtype=complex)
    m = np.zeros(s.shape + (2, 2), dtype=complex)
    m[..., 0, 0] = 1.0
    m[..., 1, 1] = 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        is_ser, zy = _element_zy(el, s)
        if is_ser:
            m[..., 0, 1] = zy
        else:
            m[..., 1, 0] = zy
    return m


def _ladder_abcd_parts(ladder: LCLadder, s) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute cascade ABCD scalars/arrays ``(A, B, C, D)`` using in-place 2-FMA series/shunt updates."""
    s = np.asarray(s, dtype=complex)
    a = np.ones(s.shape, dtype=complex)
    b = np.zeros(s.shape, dtype=complex)
    c = np.zeros(s.shape, dtype=complex)
    d = np.ones(s.shape, dtype=complex)
    abs_s = np.abs(s) if any(el.q_freq_dependent for el in ladder.elements) else None
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for el in ladder.elements:
            is_ser, zy = _element_zy(el, s, abs_s)
            if is_ser:
                b += a * zy
                d += c * zy
            else:
                a += b * zy
                c += d * zy
    return a, b, c, d


def ladder_abcd(ladder: LCLadder, s) -> np.ndarray:
    """Total cascade ABCD matrix of the ladder (shape ``s.shape + (2, 2)``)."""
    a, b, c, d = _ladder_abcd_parts(ladder, s)
    total = np.empty(a.shape + (2, 2), dtype=complex)
    total[..., 0, 0] = a
    total[..., 0, 1] = b
    total[..., 1, 0] = c
    total[..., 1, 1] = d
    return total


def ladder_transfer(ladder: LCLadder, s) -> np.ndarray:
    """Voltage transfer H(s) = V_out / V_th of the terminated ladder.

    With the cascade ABCD = [[A, B], [C, D]] and load R_L:
    V_th = V_out·[(A + R_S·C) + (B + R_S·D)/R_L], hence
    H = 1 / [(A + R_S·C) + (B + R_S·D)/R_L].
    """
    a, b, c, d = _ladder_abcd_parts(ladder, s)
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
    a, b, c, d = _ladder_abcd_parts(ladder, s)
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

    Handles quarter-wave symmetric passband points (A = D = 0, where
    Z01 = Z02 = sqrt(B / C)) cleanly, and guarantees consistent branch
    signs via Z01 * Z02 = B / C.  Raises ``ValueError`` only for genuinely
    degenerate single-branch ladders (B == 0 or C == 0).
    """
    f_hz = np.asarray(f_hz, dtype=float)
    s = 2j * np.pi * f_hz
    total = ladder_abcd(ladder, s)
    a, b = total[..., 0, 0], total[..., 0, 1]
    c, d = total[..., 1, 0], total[..., 1, 1]
    if np.all(b == 0) or np.all(c == 0):
        raise ValueError(
            "image impedances are degenerate for this ladder (needs at "
            "least one series and one shunt element)")
    sym_zero = (np.abs(a) < 1e-14) & (np.abs(d) < 1e-14)
    if np.any(((c * d == 0) | (a * c == 0)) & ~sym_zero):
        raise ValueError(
            "image impedances are singular at a port resonance (A=0 xor D=0)")
    with np.errstate(divide="ignore", invalid="ignore"):
        z01 = np.where(sym_zero, np.sqrt(b / c), np.sqrt(a * b / (c * d)))
        z02 = np.where(sym_zero, z01,
                       np.where(np.abs(z01) == 0.0, np.sqrt(b * d / (a * c)),
                                b / (c * z01)))
    return z01, z02


def with_component_q(ladder: LCLadder, *,
                     q_coil: float | None = None,
                     q_cap: float | None = None,
                     at_hz: float | None = None,
                     freq_dependent: bool = False) -> LCLadder:
    """Return a copy of *ladder* with finite inductor Q_L and/or capacitor Q_C.

    When ``freq_dependent=False`` (default — linear-SPICE compatible):
    * Each inductor receives constant ``R_s = w_ref * L / Q_L``.
    * Each capacitor receives constant ``R_esr = 1 / (w_ref * C * Q_C)``.
    When ``freq_dependent=True`` (RF constant-Q model):
    * Inductor impedance uses ``R_s(w) = |w| * L / Q_L``.
    * Capacitor admittance uses ``G_p(w) = |w| * C / Q_C``.
    In both modes ``q_coil`` and ``q_cap`` metadata are stored on the element
    for schematic annotations and passivity holds at every frequency.
    """
    if q_coil is not None and not (math.isfinite(q_coil) and q_coil > 0.0):
        raise ValueError("q_coil must be positive and finite")
    if q_cap is not None and not (math.isfinite(q_cap) and q_cap > 0.0):
        raise ValueError("q_cap must be positive and finite")
    at_hz = ladder.cutoff_hz if at_hz is None else at_hz
    if not (math.isfinite(at_hz) and at_hz > 0.0):
        raise ValueError("at_hz must be positive and finite")
    w_ref = 2.0 * math.pi * at_hz
    els: list[LCElement] = []
    for el in ladder.elements:
        has_l = el.kind.startswith("L")
        has_c = el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
        c_val = el.value2 if el.kind in ("LpCp_series", "LsCs_shunt") else el.value
        r_s = el.r_series
        r_esr = el.r_esr
        ql = el.q_coil
        qc = el.q_cap
        if has_l and q_coil is not None:
            ql = float(q_coil)
            r_s = 0.0 if freq_dependent else (w_ref * el.value / ql)
        if has_c and q_cap is not None:
            qc = float(q_cap)
            r_esr = 0.0 if freq_dependent else (1.0 / (w_ref * c_val * qc))
        els.append(LCElement(
            el.kind, el.value,
            r_series=r_s,
            value2=el.value2,
            r_esr=r_esr,
            q_coil=ql,
            q_cap=qc,
            q_freq_dependent=freq_dependent if (q_coil is not None or q_cap is not None) else el.q_freq_dependent,
            dcr_ohm=el.dcr_ohm,
            srf_hz=el.srf_hz,
            esl_h=el.esl_h,
        ))
    return LCLadder(els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    band=ladder.band, balanced=ladder.balanced,
                    approx=ladder.approx)


def with_parasitics(
    ladder: LCLadder,
    *,
    dcr_ohm: float = 0.0,
    srf_hz: float | None = None,
    esl_h: float = 0.0,
) -> LCLadder:
    """Return a copy of *ladder* with real-world parasitic SRF, DCR, and ESL.

    * ``dcr_ohm``: inductor DC winding resistance (Ω) in series with every coil.
    * ``srf_hz``: inductor self-resonant frequency (Hz), modelled as passive
      parallel winding capacitance ``C_par = 1 / ((2π·SRF)²·L)`` across every coil.
    * ``esl_h``: capacitor equivalent series inductance (H) in series with every
      capacitor (produces realistic UHF stopband flyback above cap SRF).
    """
    if not (math.isfinite(dcr_ohm) and dcr_ohm >= 0.0):
        raise ValueError("dcr_ohm must be finite and non-negative")
    if srf_hz is not None and not (math.isfinite(srf_hz) and srf_hz > 0.0):
        raise ValueError("srf_hz must be positive and finite")
    if not (math.isfinite(esl_h) and esl_h >= 0.0):
        raise ValueError("esl_h must be finite and non-negative")
    els: list[LCElement] = []
    for el in ladder.elements:
        has_l = el.kind.startswith("L")
        has_c = el.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt")
        els.append(LCElement(
            el.kind,
            el.value,
            r_series=el.r_series,
            value2=el.value2,
            r_esr=el.r_esr,
            q_coil=el.q_coil,
            q_cap=el.q_cap,
            q_freq_dependent=el.q_freq_dependent,
            dcr_ohm=float(dcr_ohm) if has_l else 0.0,
            srf_hz=float(srf_hz) if (has_l and srf_hz is not None) else None,
            esl_h=float(esl_h) if has_c else 0.0,
        ))
    return LCLadder(
        els,
        ladder.r_source,
        ladder.r_load,
        ladder.cutoff_hz,
        ladder.order,
        ladder.response,
        band=ladder.band,
        balanced=ladder.balanced,
        approx=ladder.approx,
    )


def with_coil_q(ladder: LCLadder, q: float, at_hz: float | None = None) -> LCLadder:
    """Return a copy of *ladder* with finite coil Q as constant series resistance
    ``R_s = w_ref * L / Q`` evaluated at ``at_hz`` (default: cutoff / f0)."""
    if not (math.isfinite(q) and q > 0.0):
        raise ValueError("q must be positive and finite")
    return with_component_q(ladder, q_coil=q, at_hz=at_hz, freq_dependent=False)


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
    if ladder.response not in ("lowpass", "highpass"):
        raise ValueError(
            f"butterworth_target_db covers lowpass/highpass only (got {ladder.response!r})")
    f_hz = np.asarray(f_hz, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        ratio = f_hz / ladder.cutoff_hz
        if ladder.response == "highpass":
            ratio = 1.0 / ratio
        x = ratio ** (2 * ladder.order)
        return -10.0 * np.log10(1.0 + x)


def verify_butterworth(ladder: LCLadder, f_hz, tol: float = 1e-9) -> float:
    """Max |G_T - target| (dB) over the sweep; raises if non-finite or above *tol*."""
    f_arr = np.atleast_1d(np.asarray(f_hz, dtype=float))
    if np.any(~np.isfinite(f_arr)) or np.any(f_arr <= 0.0):
        raise ValueError("verify_butterworth frequencies must be positive and finite")
    got = ladder_gt_db(ladder, f_arr)
    want = butterworth_target_db(ladder, f_arr)
    err = float(np.max(np.abs(got - want)))
    if not math.isfinite(err) or err > tol:
        raise AssertionError(
            f"LC ladder verification failed: max G_T error {err:.3e} dB > {tol:g}"
        )
    return err