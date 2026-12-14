"""Active / passive topology synthesis: map a prototype's pole pairs to real
component values for standard filter topologies.

A high-order filter is built by cascading 1st-order and 2nd-order stages.  For
each 2nd-order section we are given a target ``(omega0, Q)`` (extracted from a
conjugate pole pair) and we solve for the passive components + op-amp gain of a
chosen topology.

Topologies implemented
----------------------
* ``first_order_rc``   — passive RC low-pass (1st order).
* ``sallen_key_lp``    — Sallen-Key low-pass, equal-R/equal-C variant with an
                         op-amp gain K (Q = 1/(3-K)); covers Q in (0.5, ~inf).
* ``twin_t_notch``     — passive twin-T RC notch (band-stop).  Two T-sections
                         in parallel; balanced for a transmission zero at
                         w0 = 1/(R C).  Fixed Q = 1/4 (the raw network is
                         3rd-order and reduces to 2nd-order by a pole-zero
                         cancellation — see the section docstring).

Every routine is accompanied by a ``*_poles`` helper that reconstructs the
section's pole locations from the returned component values, so the synthesis
can be verified against the target in tests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "FirstOrderRC",
    "SallenKeyLP",
    "SallenKeyHP",
    "MFBLP",
    "MFBBP",
    "StateVariable",
    "BandStopPair",
    "TwinTNotch",
    "first_order_rc",
    "sallen_key_lp",
    "sallen_key_hp",
    "mfb_lp",
    "mfb_bp",
    "svf",
    "svf_poles",
    "bandstop_pair",
    "twin_t_notch",
    "twin_t_notch_poles",
    "twin_t_notch_zeros",
    "twin_t_notch_transfer",
    "sallen_key_lp_poles",
    "sallen_key_hp_poles",
    "mfb_lp_poles",
    "mfb_bp_poles",
    "pole_pair_to_omega0_q",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def pole_pair_to_omega0_q(pole: complex) -> tuple[float, float]:
    """Extract (omega0, Q) from one member of a complex-conjugate pole pair.

    For a pole  p = -sigma ± j·omega_d  of a 2nd-order section
    s^2 + (w0/Q)s + w0^2, we have w0 = |p| and Q = |p| / (2·sigma).
    """
    p = complex(pole)
    w0 = abs(p)
    sigma = -p.real  # positive decay rate
    if sigma <= 0:
        raise ValueError("pole not in LHP")
    q = w0 / (2.0 * sigma)
    return w0, q


@dataclass
class FirstOrderRC:
    """Passive RC low-pass:  H(s) = 1 / (R*C*s + 1)."""

    R: float
    C: float

    @property
    def omega0(self) -> float:
        return 1.0 / (self.R * self.C)


@dataclass
class SallenKeyLP:
    """Sallen-Key low-pass section (equal R, equal C, op-amp gain K).

    Transfer function:
        H(s) = K / (s^2·R1·R2·C1·C2 + s·(R1·C1·(1-K) + R1·C2 + R2·C2) + 1)
    With R1=R2=R and C1=C2=C this reduces to Q = 1/(3-K), w0 = 1/(R·C).
    The stage's DC (passband) gain is K.
    """

    R1: float
    R2: float
    C1: float
    C2: float
    K: float

    @property
    def omega0(self) -> float:
        return 1.0 / np.sqrt(self.R1 * self.R2 * self.C1 * self.C2)

    @property
    def q(self) -> float:
        a0 = self.R1 * self.R2 * self.C1 * self.C2
        a1 = self.R1 * self.C1 * (1 - self.K) + self.R1 * self.C2 + self.R2 * self.C2
        a2 = 1.0
        return float(np.sqrt(a0 * a2) / a1)


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def first_order_rc(omega0: float, C: float = 10e-9) -> FirstOrderRC:
    """Design a 1st-order RC low-pass for ``omega0`` (rad/s) with cap ``C`` (F)."""
    if omega0 <= 0 or C <= 0:
        raise ValueError("omega0 and C must be positive")
    R = 1.0 / (omega0 * C)
    return FirstOrderRC(R=R, C=C)


def sallen_key_lp(omega0: float, q: float, C: float = 10e-9) -> SallenKeyLP:
    """Design an equal-R/equal-C Sallen-Key low-pass for (omega0, Q).

    Returns R1=R2=R, C1=C2=C and the required op-amp gain K = 3 - 1/Q.
    Valid for Q > 0.5 (K > 1).  For Q <= 0.5 use a unity-gain section with
    unequal components (not implemented yet) or a different topology.
    """
    if omega0 <= 0 or C <= 0:
        raise ValueError("omega0 and C must be positive")
    if q <= 0.5:
        raise ValueError(
            f"equal-R/equal-C Sallen-Key needs Q > 0.5 (got Q={q}); "
            "use a unity-gain/unequal-C variant or MFB (todo)."
        )
    K = 3.0 - 1.0 / q
    if K >= 3.0:
        raise ValueError(f"Q={q} too high for stable Sallen-Key (K=3-1/Q >= 3)")
    R = 1.0 / (omega0 * C)
    return SallenKeyLP(R1=R, R2=R, C1=C, C2=C, K=K)


# ---------------------------------------------------------------------------
# Verification helpers (reconstruct poles from component values)
# ---------------------------------------------------------------------------

def sallen_key_lp_poles(sk: SallenKeyLP) -> np.ndarray:
    """Poles of the Sallen-Key section built from its component values."""
    a0 = sk.R1 * sk.R2 * sk.C1 * sk.C2
    a1 = sk.R1 * sk.C1 * (1 - sk.K) + sk.R1 * sk.C2 + sk.R2 * sk.C2
    a2 = 1.0
    return np.roots([a0, a1, a2])


# ---------------------------------------------------------------------------
# Sallen-Key high-pass (dual of the low-pass: series C, shunt R)
# ---------------------------------------------------------------------------

@dataclass
class SallenKeyHP:
    """Sallen-Key high-pass section (equal R, equal C, op-amp gain K).

    Transfer function:
        H(s) = K·s² / (s²·R1·R2·C1·C2 + s·(R1·C1·(1-K) + R1·C2 + R2·C2) + 1)
    The two zeros at the origin block DC.  With equal R/C, as in the LP,
    w0 = 1/(R·C) and Q = 1/(3-K).
    """

    R1: float
    R2: float
    C1: float
    C2: float
    K: float

    @property
    def omega0(self) -> float:
        return 1.0 / np.sqrt(self.R1 * self.R2 * self.C1 * self.C2)

    @property
    def q(self) -> float:
        a0 = self.R1 * self.R2 * self.C1 * self.C2
        a1 = self.R1 * self.C1 * (1 - self.K) + self.R1 * self.C2 + self.R2 * self.C2
        a2 = 1.0
        return float(np.sqrt(a0 * a2) / a1)


def sallen_key_hp(omega0: float, q: float, C: float = 10e-9) -> SallenKeyHP:
    """Design an equal-R/equal-C Sallen-Key high-pass for (omega0, Q).

    Identical component equations to the low-pass (it is the dual topology):
    R = 1/(omega0·C), K = 3 - 1/Q.  Valid for Q > 0.5.
    """
    if omega0 <= 0 or C <= 0:
        raise ValueError("omega0 and C must be positive")
    if q <= 0.5:
        raise ValueError(f"Sallen-Key HP needs Q > 0.5 (got Q={q})")
    K = 3.0 - 1.0 / q
    if K >= 3.0:
        raise ValueError(f"Q={q} too high for stable Sallen-Key (K >= 3)")
    R = 1.0 / (omega0 * C)
    return SallenKeyHP(R1=R, R2=R, C1=C, C2=C, K=K)


def sallen_key_hp_poles(sk: SallenKeyHP) -> np.ndarray:
    """Poles of the Sallen-Key HP section (same denominator as the LP)."""
    a0 = sk.R1 * sk.R2 * sk.C1 * sk.C2
    a1 = sk.R1 * sk.C1 * (1 - sk.K) + sk.R1 * sk.C2 + sk.R2 * sk.C2
    a2 = 1.0
    return np.roots([a0, a1, a2])


# ---------------------------------------------------------------------------
# Multiple-feedback (MFB) sections — inverting, good for high Q / high gain
# ---------------------------------------------------------------------------

@dataclass
class MFBLP:
    """Inverting MFB low-pass (TI SLOA049 convention).

    R1: Vin->node A;  R3: node A->inverting input;  R2: Vout->node A;
    C1: Vout->inverting input (feedback);  C2: node A->ground.

        H(s) = K / (s^2·R2·R3·C1·C2 + s·(R3·C1 + R2·C1 + R2·R3·C1/R1) + 1)
        K = -R2/R1,  w0 = 1/sqrt(R2·R3·C1·C2)
    """

    R1: float
    R2: float
    R3: float
    C1: float
    C2: float
    K: float  # negative (inverting)

    @property
    def omega0(self) -> float:
        return 1.0 / np.sqrt(self.R2 * self.R3 * self.C1 * self.C2)

    @property
    def q(self) -> float:
        return float(np.sqrt(self.R2 * self.R3 * self.C1 * self.C2) /
                     (self.R3 * self.C1 + self.R2 * self.C1 +
                      self.R2 * self.R3 * self.C1 / self.R1))


def mfb_lp(omega0: float, q: float, gain: float, C1: float = 10e-9,
           C2: float | None = None) -> MFBLP:
    """Synthesize an MFB low-pass for (omega0, Q) with passband gain magnitude.

    ``gain`` is |K| (the stage inverts, so K = -gain).  Choose C1 and C2 with
    C2 >= 4·(1+gain)·Q²·C1 so a real solution exists; C2 is auto-sized if None.
    """
    if omega0 <= 0 or q <= 0 or C1 <= 0 or gain <= 0:
        raise ValueError("omega0, q, C1, gain must be positive")
    if C2 is None:
        # Margin above the minimum real-solution ratio so disc > 0 robustly.
        C2 = 4.0 * (1.0 + gain) * q * q * C1 * 1.25
    A = 1.0 + gain
    B = 1.0 / (omega0 * q * C1)
    P = 1.0 / (omega0**2 * C1 * C2)
    raw = B * B - 4.0 * A * P
    if raw < 0:
        raise ValueError(f"C2={C2:g} too small (need C2 >= 4(1+gain)Q^2 C1)")
    disc = max(raw, 0.0)
    R3 = (B + np.sqrt(disc)) / (2.0 * A)
    R2 = B - R3 * A
    R1 = R2 / gain
    if min(R1, R2, R3) <= 0:
        raise ValueError("non-positive resistor solution")
    return MFBLP(R1=R1, R2=R2, R3=R3, C1=C1, C2=C2, K=-gain)


def mfb_lp_poles(m: MFBLP) -> np.ndarray:
    a2 = m.R2 * m.R3 * m.C1 * m.C2
    a1 = m.R3 * m.C1 + m.R2 * m.C1 + m.R2 * m.R3 * m.C1 / m.R1
    a0 = 1.0
    return np.roots([a2, a1, a0])


@dataclass
class MFBBP:
    """Inverting MFB band-pass with C1 = C2 = C.

        H(s) = -(s/(R1·C)) / (s^2 + s·(2/(R3·C)) + (1/R1+1/R2)/(R3·C^2))
        w0 = sqrt((1/R1+1/R2)/(R3·C^2)),  Q = w0·R3·C/2,  centre gain = -R3/(2·R1)
    """

    R1: float
    R2: float
    R3: float
    C: float

    @property
    def omega0(self) -> float:
        return float(np.sqrt((1 / self.R1 + 1 / self.R2) / (self.R3 * self.C**2)))

    @property
    def q(self) -> float:
        return self.omega0 * self.R3 * self.C / 2.0

    @property
    def centre_gain(self) -> float:
        return -self.R3 / (2.0 * self.R1)


def mfb_bp(omega0: float, q: float, gain: float, C: float = 10e-9) -> MFBBP:
    """Synthesize an MFB band-pass for (omega0, Q) with centre gain magnitude."""
    if omega0 <= 0 or q <= 0 or C <= 0 or gain <= 0:
        raise ValueError("omega0, q, C, gain must be positive")
    R3 = 2.0 * q / (omega0 * C)
    R1 = R3 / (2.0 * gain)
    inv_R2 = omega0**2 * R3 * C**2 - 1.0 / R1
    if inv_R2 <= 0:
        raise ValueError("no positive R2 solution for these specs")
    R2 = 1.0 / inv_R2
    return MFBBP(R1=R1, R2=R2, R3=R3, C=C)


def mfb_bp_poles(m: MFBBP) -> np.ndarray:
    a2 = 1.0
    a1 = 2.0 / (m.R3 * m.C)
    a0 = (1 / m.R1 + 1 / m.R2) / (m.R3 * m.C**2)
    return np.roots([a2, a1, a0])


# ---------------------------------------------------------------------------
# State-variable filter (universal: LP + BP + HP from one block)
# ---------------------------------------------------------------------------

@dataclass
class StateVariable:
    """Classic state-variable (two integrators + summer) 2nd-order block.

    Integrators:  tau = Rint·Cint.
    Summer gains (dimensionless):  a = Rf/Rin (input), b = Rf/Rb (LP fbk),
    c = Rf/Rq (BP fbk, provides damping).

    Denominator:  tau^2 s^2 + c·tau·s + b
        omega0 = sqrt(b)/tau,  Q = sqrt(b)/c
    Outputs:  LP = -a·Vin/D,  BP = a·tau·s·Vin/D,  HP = -a·tau^2 s^2·Vin/D.
    """

    Rint: float
    Cint: float
    Rf: float
    Rin: float
    Rb: float
    Rq: float

    @property
    def tau(self) -> float:
        return self.Rint * self.Cint

    @property
    def a(self) -> float:
        return self.Rf / self.Rin

    @property
    def b(self) -> float:
        return self.Rf / self.Rb

    @property
    def c(self) -> float:
        return self.Rf / self.Rq

    @property
    def omega0(self) -> float:
        return float(np.sqrt(self.b) / self.tau)

    @property
    def q(self) -> float:
        return float(np.sqrt(self.b) / self.c)


def svf(omega0: float, q: float, gain: float = 1.0, Rint: float = 10e3,
        Cint: float = 10e-9, Rf: float = 100e3) -> StateVariable:
    """Synthesize a state-variable block for (omega0, Q) with LP passband gain.

    ``gain`` sets the low-pass passband magnitude (a/b).  Integrator tau is set
    by Rint·Cint; the summer feedback resistors Rb/Rq/Rin follow from b, c, a.
    """
    if omega0 <= 0 or q <= 0 or Rint <= 0 or Cint <= 0 or Rf <= 0:
        raise ValueError("all values must be positive")
    tau = Rint * Cint
    b = (omega0 * tau) ** 2
    c = omega0 * tau / q
    a = gain * b
    if min(b, c, a) <= 0:
        raise ValueError("non-positive summer gains")
    return StateVariable(Rint=Rint, Cint=Cint, Rf=Rf,
                         Rin=Rf / a, Rb=Rf / b, Rq=Rf / c)


def svf_poles(s: StateVariable) -> np.ndarray:
    a2 = s.tau**2
    a1 = s.c * s.tau
    a0 = s.b
    return np.roots([a2, a1, a0])


# ---------------------------------------------------------------------------
# Band-stop as a parallel low-pass + high-pass sum
# ---------------------------------------------------------------------------

@dataclass
class BandStopPair:
    """Band-stop realized as SK-lowpass + SK-highpass summed (equal gains).

    H(s) = K·(s^2 + w0^2) / D(s)  ->  notch zeros at ±j·w0.
    Both sections share the same R/C/K (identical w0 & Q equations).
    """

    section: SallenKeyLP

    @property
    def omega0(self) -> float:
        return self.section.omega0

    @property
    def q(self) -> float:
        return self.section.q


def bandstop_pair(omega0: float, q: float, C: float = 10e-9) -> BandStopPair:
    """Band-stop stages: use these R/C/K in BOTH a Sallen-Key LP and HP section
    and sum the two outputs.  Requires Q > 0.5 (same limit as Sallen-Key)."""
    return BandStopPair(section=sallen_key_lp(omega0, q, C=C))


# ---------------------------------------------------------------------------
# Passive twin-T notch (band-stop) — fixed Q = 1/4
# ---------------------------------------------------------------------------

@dataclass
class TwinTNotch:
    """Passive twin-T RC notch (band-stop), balanced configuration.

    Two T-sections in parallel between Vin and Vout (output open, into a
    high-impedance buffer):

        low-pass  T:  Vin --R1-- (A) --R2-- Vout ;  C3 from A to ground
        high-pass T:  Vin --C1-- (B) --C2-- Vout ;  R3 from B to ground

    Balanced values (notch at w0 = 1/(R C)):
        R1 = R2 = R,   R3 = R/2,   C1 = C2 = C,   C3 = 2C.

    Transfer function.  The raw network holds three capacitors, so its
    input-output transfer function is *third* order.  Under the balance
    above the numerator and denominator share the factor (s + w0) — a
    **pole-zero cancellation** — that reduces H(s) to the classic
    second-order notch

        H(s) = (s^2 + w0^2) / (s^2 + 4·w0·s + w0^2),   w0 = 1/(R·C),

    i.e. transmission zeros at s = +-j·w0 (the deep notch) and a pair of
    *real* (overdamped) poles.  Matching the denominator to
    s^2 + (w0/Q)·s + w0^2 gives 4·w0 = w0/Q  =>  **Q = 1/4**.

    The fixed, low Q = 1/4 is intrinsic to the *passive* twin-T (a wide,
    shallow notch).  The classic Q-enhancement is positive feedback: drive
    the shunt-element reference from a divider off Vout instead of ground
    (Q = (1 + R5/R4)/4 per Zumbahlen, ADI MT-225).  **That formula is cited
    but NOT verified in FilterLab**: a first-principles nodal derivation of
    the buffered-bootstrapped variant gives H(s) = (s²+w0²)/(s²+(4−2k)w0·s+w0²)
    with Q = 1/(4−2k) ≤ 1/2 for feedback fraction k ∈ [0,1), and the
    unbuffered-divider nodal system moves the zeros off the jω axis — neither
    reproduces the MT-225 ratio, so the classic circuit's exact connectivity
    is needed before any formula is synthesized here.  Left open, not stubbed.
    For an arbitrary-Q notch see :func:`bandstop_pair` (active, Q-controllable).

    Contrast with the lossless-LC theorem (:mod:`filterlab.lc_elliptic`): a
    passive *RC* network is lossy, so it *can* place a transmission zero at a
    finite frequency (the notch here at +-j·w0); a lossless LC *chain* cannot
    (its S21 vanishes only at w = 0 or w = inf).  The twin-T is a concrete
    instance of exactly that distinction.
    """

    R1: float   # low-pass T series R (Vin -> A)
    R2: float   # low-pass T series R (A -> Vout)
    R3: float   # high-pass T shunt R (B -> ground)
    C1: float   # high-pass T series C (Vin -> B)
    C2: float   # high-pass T series C (B -> Vout)
    C3: float   # low-pass T shunt C (A -> ground)

    @property
    def omega0(self) -> float:
        """Notch frequency w0 = 1/(R·C); exact for the balanced twin-T
        (R1 = R2, C1 = C2), where it equals 1/sqrt(R1·R2·C1·C2)."""
        return float(1.0 / np.sqrt(self.R1 * self.R2 * self.C1 * self.C2))

    @property
    def q(self) -> float:
        """Pole Q of the passive balanced twin-T — fixed at 1/4."""
        return 0.25


def twin_t_notch(omega0: float, C: float = 10e-9) -> TwinTNotch:
    """Synthesize a balanced passive twin-T notch at ``omega0`` (rad/s).

    Pick the high-pass-T series capacitance ``C``; the rest follows from the
    balanced ratios:  R = 1/(omega0·C),  R1 = R2 = R,  R3 = R/2,
    C1 = C2 = C,  C3 = 2C.  The notch Q is fixed at 1/4 (passive twin-T);
    see :class:`TwinTNotch` for the topology and the Q-enhancement note.
    """
    if omega0 <= 0 or C <= 0:
        raise ValueError("omega0 and C must be positive")
    R = 1.0 / (omega0 * C)
    return TwinTNotch(R1=R, R2=R, R3=R / 2.0, C1=C, C2=C, C3=2.0 * C)


def _det3_poly(m):
    """Determinant of a 3x3 matrix whose entries are descending-coefficient
    polynomials (numpy ``polymul``/``polyadd`` convention)."""
    mul, add = np.polymul, np.polyadd
    a, b, c = m[0]
    d, e, f = m[1]
    g, h, i = m[2]
    return add(add(mul(a, add(mul(e, i), -mul(f, h))),
                   -mul(b, add(mul(d, i), -mul(f, g)))),
               mul(c, add(mul(d, h), -mul(e, g))))


def _twin_t_num_den(tt: TwinTNotch) -> tuple[np.ndarray, np.ndarray]:
    """Numerator / denominator (descending) of the raw twin-T H(s) = Vout/Vin.

    Cramer's rule on the 3-node KCL system (nodes A, B, Vout; Vin = 1),
    output open-circuit:

        (1)  V_A·(1/R1 + 1/R2 + s·C3)             − Vout·(1/R2)      = 1/R1
        (2)                − V_B·(s·C1 + s·C2 + 1/R3) + Vout·(s·C2)  = −s·C1
        (3)  V_A·(1/R2)  +  V_B·(s·C2)  − Vout·(1/R2 + s·C2)         = 0

    The result is third order; when balanced it carries the common factor
    (s + w0) in both num and den (the pole-zero cancellation).
    """
    mul, add = np.polymul, np.polyadd
    s = np.array([1.0, 0.0])                       # the polynomial 's'
    k = lambda x: np.array([float(x)])             # constant polynomial
    R1, R2, R3 = tt.R1, tt.R2, tt.R3
    C1, C2, C3 = tt.C1, tt.C2, tt.C3
    A = [
        [add(k(1 / R1 + 1 / R2), mul(k(C3), s)), k(0.0), k(-1 / R2)],
        [k(0.0),
         add(k(-1 / R3), mul(k(-(C1 + C2)), s)),
         mul(k(C2), s)],
        [k(1 / R2), mul(k(C2), s), add(k(-1 / R2), mul(k(-C2), s))],
    ]
    b = [k(1 / R1), mul(k(-C1), s), k(0.0)]
    A3 = [[A[0][0], A[0][1], b[0]],
          [A[1][0], A[1][1], b[1]],
          [A[2][0], A[2][1], b[2]]]
    return _det3_poly(A3), _det3_poly(A)


def twin_t_notch_transfer(tt: TwinTNotch, w) -> np.ndarray:
    """H(j·w) of the twin-T (complex), evaluated from its component values.

    Uses the raw third-order num/den; the internal pole-zero cancellation
    does not affect the j·w-axis values, so this is exactly the measured
    response (notch at w0, unity passband gain).
    """
    num, den = _twin_t_num_den(tt)
    s = 1j * np.asarray(w, dtype=float)
    return np.polyval(num, s) / np.polyval(den, s)


def twin_t_notch_zeros(tt: TwinTNotch) -> np.ndarray:
    """Zeros of the raw twin-T transfer function (third order): the +-j·w0
    notch pair plus one real zero at -w0 that cancels a pole."""
    num, _ = _twin_t_num_den(tt)
    return np.roots(num)


def twin_t_notch_poles(tt: TwinTNotch) -> np.ndarray:
    """Poles of the raw twin-T transfer function (third order): the effective
    second-order pair plus one real pole at -w0 cancelled by a numerator zero."""
    _, den = _twin_t_num_den(tt)
    return np.roots(den)