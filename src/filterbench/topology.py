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
* ``tow_thomas``       — Tow-Thomas (Thomas) biquad: band-pass + two
                         low-pass outputs from a lossy-integrator loop;
                         nodal-equation-verified closed forms, R3 sets Q,
                         R1 sets BP gain (see the class docstring).
* ``akerberg_mossberg`` — Akerberg-Mossberg biquad (1974): band-pass +
                          inverting low-pass from a lossy-integrator loop
                          whose second integration is a matched Miller pair;
                          nodal-equation-verified closed forms anchored to
                          Raut & Swamy eqs. 8.37a/b (see the class docstring).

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
    "TowThomas",
    "AkerbergMossberg",
    "BandStopPair",
    "TwinTNotch",
    "first_order_rc",
    "sallen_key_lp",
    "sallen_key_hp",
    "mfb_lp",
    "mfb_bp",
    "svf",
    "svf_poles",
    "tow_thomas",
    "tow_thomas_poles",
    "akerberg_mossberg",
    "akerberg_mossberg_poles",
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

    Topology:  Vin --R1-- node A --R2-- node B (= V+);  C1: A -> Vout;
    C2: B -> ground;  op-amp Vout = K·V+.

    Transfer function (nodal-verified in the test suite — the 3x3 complex
    linear system is solved numerically and compared against this form):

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

    def h(self, s):
        """H(s) = K / D(s) — DC gain K, rolls off as 1/s²."""
        a0 = self.R1 * self.R2 * self.C1 * self.C2
        a1 = self.R1 * self.C1 * (1 - self.K) + self.R1 * self.C2 + self.R2 * self.C2
        return self.K / (a0 * s**2 + a1 * s + 1.0)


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

def _sk_hp_a1(R1: float, R2: float, C1: float, C2: float, K: float) -> float:
    """Linear-term coefficient a1 of Sallen-Key HP denominator D(s) = a0·s² + a1·s + 1.

    Circuit: Vin --C1-- A --C2-- B (= V+); R1: A -> Vout; R2: B -> ground; Vout = K·V+.
    KCL at B and A gives a1 = R1·C1 + R1·C2 + R2·C2·(1 − K).
    """
    return R1 * C1 + R1 * C2 + R2 * C2 * (1.0 - K)


@dataclass
class SallenKeyHP:
    """Sallen-Key high-pass section (series C1/C2, feedback R1, shunt R2, gain K).

    Topology:  Vin --C1-- node A --C2-- node B (= V+);  R1: A -> Vout;
    R2: B -> ground;  op-amp Vout = K·V+.

    Transfer function (nodal-verified in the test suite):

        D(s) = s²·R1·R2·C1·C2 + s·(R1·C1 + R1·C2 + R2·C2·(1-K)) + 1
        H(s) = K·R1·R2·C1·C2·s² / D(s)

    With equal R/C, w0 = 1/(R·C) and Q = 1/(3-K).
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
        a1 = _sk_hp_a1(self.R1, self.R2, self.C1, self.C2, self.K)
        a2 = 1.0
        return float(np.sqrt(a0 * a2) / a1)

    def h(self, s):
        """H(s) = K·R1R2C1C2·s² / D(s) — HF gain -> K, two zeros at s = 0."""
        a0 = self.R1 * self.R2 * self.C1 * self.C2
        a1 = _sk_hp_a1(self.R1, self.R2, self.C1, self.C2, self.K)
        return self.K * a0 * s**2 / (a0 * s**2 + a1 * s + 1.0)


def sallen_key_hp(omega0: float, q: float, C: float = 10e-9) -> SallenKeyHP:
    """Design an equal-R/equal-C Sallen-Key high-pass for (omega0, Q).

    Identical component equations to the low-pass (it is the dual topology):
    R = 1/(omega0·C), K = 3 - 1/Q.  Valid for Q > 0.5.
    """
    if not (np.isfinite(omega0) and omega0 > 0 and np.isfinite(C) and C > 0):
        raise ValueError("omega0 and C must be positive and finite")
    if not (np.isfinite(q) and q > 0.5):
        raise ValueError(f"Sallen-Key HP needs finite Q > 0.5 (got Q={q})")
    K = 3.0 - 1.0 / q
    if K >= 3.0:
        raise ValueError(f"Q={q} too high for stable Sallen-Key (K >= 3)")
    R = 1.0 / (omega0 * C)
    return SallenKeyHP(R1=R, R2=R, C1=C, C2=C, K=K)


def sallen_key_hp_poles(sk: SallenKeyHP) -> np.ndarray:
    """Poles of the Sallen-Key HP section from its component values."""
    a0 = sk.R1 * sk.R2 * sk.C1 * sk.C2
    a1 = _sk_hp_a1(sk.R1, sk.R2, sk.C1, sk.C2, sk.K)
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
    if not (np.isfinite(omega0) and omega0 > 0 and np.isfinite(q) and q > 0
            and np.isfinite(C1) and C1 > 0 and np.isfinite(gain) and gain > 0):
        raise ValueError("omega0, q, C1, gain must be positive and finite")
    if C2 is None:
        # Margin above the minimum real-solution ratio so disc > 0 robustly.
        C2 = 4.0 * (1.0 + gain) * q * q * C1 * 1.25
    elif not (np.isfinite(C2) and C2 > 0):
        raise ValueError(f"C2 must be positive and finite (got {C2})")
    A = 1.0 + gain
    B = 1.0 / (omega0 * q * C1)
    P = 1.0 / (omega0**2 * C1 * C2)
    raw = B * B - 4.0 * A * P
    if raw < 0:
        raise ValueError(f"C2={C2:g} too small (need C2 >= 4(1+gain)Q^2 C1)")
    disc = max(raw, 0.0)
    R3 = (B + np.sqrt(disc)) / (2.0 * A)
    # Vieta formula R2 = P / R3 avoids catastrophic cancellation when 4*A*P << B^2
    R2 = P / R3
    R1 = R2 / gain
    if min(R1, R2, R3) <= 0 or not all(np.isfinite(x) for x in (R1, R2, R3)):
        raise ValueError("non-positive resistor solution")
    return MFBLP(R1=float(R1), R2=float(R2), R3=float(R3),
                 C1=float(C1), C2=float(C2), K=-float(gain))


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

    Physical circuit (derived; nodal-verified in the test suite — one
    ideal inverting op-amp):

        R1: Vin -> node A;    C1: A -> inverting input;    R2: A -> ground;
        C2: Vout -> A;        R3: Vout -> inverting input.

    The inverting input is a virtual ground (V = 0) that sinks zero input
    current.  KCL there and at node A (the 2x2 complex system the test
    suite solves numerically, Vin = 1):

        s·C·V_A + V_out/R3 = 0                             (virtual ground)
        V_A·(1/R1 + 2·s·C + 1/R2) - V_out·s·C = Vin/R1     (node A)

    Eliminating V_A (the virtual-ground row gives V_A = -V_out/(s·C·R3);
    substituting and dividing through by C^2·R3) reproduces exactly the
    H(s) above: numerator -s/(R1·C), denominator
    s^2 + 2/(R3·C)·s + (1/R1+1/R2)/(R3·C^2).

    SPICE export note: the virtual-ground / zero-input-current pair is an
    s-dependent nullor constraint — static R/C/E/G sources cannot express
    it exactly (a pinned node sinks arbitrary current; a floating KCL row
    leaves V_out undetermined).  :func:`filterbench.exports.active_spice_netlist`
    therefore emits an equivalent Tow-Thomas block in the MFB slot: three
    op-amps, identical s-polynomial (verified to <=2e-16; R1 identical,
    bandwidth, w0^2 and centre gain all match under
    ``tow_thomas(w0, q, |centre_gain|, C)``).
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
# Tow-Thomas (Thomas) biquad: BP + two LP outputs from one loop
# ---------------------------------------------------------------------------

@dataclass
class TowThomas:
    """Tow-Thomas biquad (J. Tow 1968; L. C. Thomas, "The Biquad", 1971 —
    the circuit carries both names; see ADI MT-205).

    Three ideal op-amps, every inverting input at virtual ground:

    * **A1** — inverting *lossy* summing integrator.  Its summing node
      receives ``Vin`` through ``R1`` and ``V3`` through ``R2``; the feedback
      is ``R3`` in parallel with ``C1``.  Output ``V1`` is the **band-pass**.
    * **A2** — inverting lossless integrator: ``V1`` enters through ``R4``,
      feedback ``C2``.  Output ``V2`` is a **low-pass** (non-inverting).
    * **A3** — inverting amplifier: ``V2`` enters through ``R5``, feedback
      ``R6``.  Output ``V3`` is the **inverting low-pass**, fed back to A1's
      summing node through ``R2`` — the loop that sets omega0.

    Nodal equations (ideal op-amps; the test suite solves these numerically
    as a 3x3 complex linear system and checks them against the closed forms
    below, so the algebra is verified against the circuit, not just itself):

        V1·(1/R3 + s·C1) = −(Vin/R1 + V3/R2)
        V2 = −V1/(s·R4·C2)
        V3 = −(R6/R5)·V2

    Solution (band-pass / low-pass numerators match the published Tow-Thomas
    forms −s/(R1·C1) and −R6/(R1·R4·R5·C1·C2); the D(s) coefficients are for
    the connectivity documented above):

        D(s) = s^2 + s/(R3·C1) + R6/(R2·R4·R5·C1·C2)
        H_BP  = V1/Vin = −(s/(R1·C1)) / D(s)
        H_LP2 = V2/Vin =   (1/(R1·R4·C1·C2)) / D(s)
        H_LP  = V3/Vin = −(R6/(R1·R4·R5·C1·C2)) / D(s)

        omega0^2 = R6/(R2·R4·R5·C1·C2),    Q = omega0·R3·C1

    Gains:  H_LP(0) = −R2/R1,  H_LP2(0) = +R2·R5/(R1·R6) — the two low-pass
    outputs are 180° apart ("in phase" / "out of phase", as in MT-205);
    H_BP(j·omega0) = −Q/(omega0·R1·C1);  the band-pass −3 dB bandwidth is
    exactly omega0/Q = 1/(R3·C1).

    Tuning (exact dependencies in this form; MT-205 prescribes the same
    *sequential* procedure — frequency, then Q, then gain — because the knobs
    are not fully orthogonal): R3 trims Q with omega0 and both low-pass gains
    untouched, but the band-pass centre gain rides along (−R3/R1) — re-trim
    R1 to hold it; R1 scales *both* gain families (∝ 1/R1) leaving omega0/Q
    untouched; R4 and R2 set omega0 with a Q ∝ 1/√ coupling — re-trim R3
    after; uniform C1 = C2 scaling moves omega0 alone (Q is C-invariant);
    with R5 = R6 the inverter ratio cancels from every transfer function.
    A plain Tow-Thomas has **no high-pass output** (MT-205: adding one costs
    a fourth op-amp); for HP use :class:`SallenKeyHP` or :class:`StateVariable`.
    """

    R1: float
    R2: float
    R3: float
    R4: float
    R5: float
    R6: float
    C1: float
    C2: float

    @property
    def omega0(self) -> float:
        return float(np.sqrt(
            self.R6 / (self.R2 * self.R4 * self.R5 * self.C1 * self.C2)))

    @property
    def q(self) -> float:
        return self.omega0 * self.R3 * self.C1

    @property
    def bandwidth(self) -> float:
        """Band-pass −3 dB bandwidth, omega0/Q = 1/(R3·C1)."""
        return 1.0 / (self.R3 * self.C1)

    @property
    def centre_gain(self) -> float:
        """H_BP(j·omega0) — real and inverting."""
        return -self.q / (self.omega0 * self.R1 * self.C1)

    def _d(self, s):
        return s**2 + s / (self.R3 * self.C1) + self.omega0**2

    def h_bp(self, s):
        return -(s / (self.R1 * self.C1)) / self._d(s)

    def h_lp2(self, s):
        return (1.0 / (self.R1 * self.R4 * self.C1 * self.C2)) / self._d(s)

    def h_lp(self, s):
        return -(self.R6 / (self.R1 * self.R4 * self.R5 * self.C1 * self.C2)) / self._d(s)


def tow_thomas(omega0: float, q: float, bp_gain: float = 1.0,
               lp_gain: float = 1.0, cap: float = 10e-9,
               r_fb: float = 10e3) -> TowThomas:
    """Synthesize a Tow-Thomas biquad for (omega0, Q).

    ``bp_gain`` is the band-pass centre magnitude |H_BP(j·omega0)|;
    ``lp_gain`` the DC magnitude of *both* low-pass outputs.  C1 = C2 =
    ``cap`` and R5 = R6 = ``r_fb``: with R5 = R6 the inverter ratio cancels
    from every transfer function (MT-205 leaves R5 as a free design choice;
    in the ideal model it only scales A3's own operating point).

    Design equations (inverting the section's closed forms):
        R1 = Q/(omega0·cap·bp_gain),   R3 = Q/(omega0·cap),
        R2 = lp_gain·R1,               R4 = 1/(omega0^2·R2·cap^2).
    """
    if (omega0 <= 0 or q <= 0 or cap <= 0 or bp_gain <= 0 or lp_gain <= 0
            or r_fb <= 0):
        raise ValueError("omega0, q, cap, bp_gain, lp_gain, r_fb must be "
                         "positive")
    R1 = q / (omega0 * cap * bp_gain)
    R3 = q / (omega0 * cap)
    R2 = lp_gain * R1
    R4 = 1.0 / (omega0**2 * R2 * cap**2)
    return TowThomas(R1=R1, R2=R2, R3=R3, R4=R4, R5=r_fb, R6=r_fb,
                     C1=cap, C2=cap)


def tow_thomas_poles(tt: TowThomas) -> np.ndarray:
    return np.roots([1.0, 1.0 / (tt.R3 * tt.C1), tt.omega0**2])


# ---------------------------------------------------------------------------
# Akerberg-Mossberg biquad (Miller-integrator loop)
# ---------------------------------------------------------------------------

@dataclass
class AkerbergMossberg:
    """Akerberg-Mossberg biquad (D. Akerberg & K. Mossberg, IEEE Trans. CAS-21
    pp. 75-78, 1974 — the canonical LP+BP form drawn in Raut & Swamy,
    "Modern Analog Filter Analysis and Design", Fig. 8.29; element names and
    closed forms follow that figure and its eqs. 8.37a/b).

    Three ideal op-amps.  A2 and A3 form the *Miller integrator* pair: a
    matched inverting integrator followed by an inverting amplifier whose
    outputs are equal and opposite when ``r1 = r2`` — the pairing that lets
    op-amp imperfection errors cancel (the topology's raison d'etre; it shows
    up only in finite-gain analysis, which is out of scope for the ideal
    model used throughout this module).  Every element has one terminal at a
    virtual-ground node:

    * **A1** — inverting *lossy* summing integrator.  Its summing node
      receives ``Vi`` through ``R`` and ``Vo2`` through ``R2``; the feedback
      is ``R1`` in parallel with ``C1``.  Output ``Vo1`` is the **band-pass**.
    * **A2** — inverting lossless integrator: ``Vo1`` enters through ``r``,
      feedback ``C2``.  Output is the internal **low-pass** node, exposed
      here as :meth:`h_lp2` (180 degrees from ``h_lp``).
    * **A3** — inverting amplifier: ``Vo2i`` enters through ``r2``, feedback
      ``r1``.  Output ``Vo2`` is the **inverting low-pass**, fed back to A1's
      summing node through ``R2`` — the loop that sets omega0.

    Nodal equations (the test suite solves these numerically as a 3x3 complex
    linear system and checks them against the closed forms below, so the
    algebra is verified against the circuit, not just itself):

        Vo1·(1/R1 + s·C1) = −(Vi/R + Vo2/R2)
        Vo2i·s·C2         = −Vo1/r
        Vo2·(1/r1)        = −Vo2i·(1/r2)

    Solution (the published eqs. 8.37a/b — anchored in the tests, which also
    check the equal-element design against Carter SLOA058 / TI SNAA287 and
    the Biolkova ICT00 numeric example):

        D(s) = s^2 + s/(R1·C1) + r1/(C1·C2·r·r2·R2)
        H_BP  = Vo1/Vi = −(s/(R·C1)) / D(s)
        H_LP  = Vo2/Vi = −(r1/(C1·C2·R·r·r2)) / D(s)
        H_LP2 = Vo2i/Vi =  (1/(R·r·C1·C2)) / D(s)

        omega0^2 = r1/(C1·C2·r·r2·R2),    Q = omega0·R1·C1

    Gains:  H_BP(j·omega0) = −R1/R (inverting, like Tow-Thomas);
    H_LP(0) = −R2/R (inverting);  H_LP2(0) = +R2·r2/(R·r1), equal to +R2/R
    when the Miller pair is matched (r1 = r2) — the two low-pass outputs are
    180 degrees apart, exactly as in Tow-Thomas.  The band-pass −3 dB
    bandwidth is exactly omega0/Q = 1/(R1·C1).

    Tuning (exact dependencies in this form): R1 trims Q with omega0 and both
    low-pass gains untouched, but the band-pass centre gain (−R1/R) rides
    along — re-trim R to hold it; R scales *both* gain families (∝ 1/R)
    leaving omega0/Q untouched; R2 sets the LP gain but rides omega0
    (∝ 1/√R2) and Q (∝ 1/√R2) — the same non-orthogonality Tow-Thomas has;
    r1 moves omega0 and Q together (∝ √r1 each); uniform C1 = C2 scaling
    moves omega0 alone (Q is C-invariant).

    In the ideal-op-amp model this topology is Tow-Thomas relabelled
    (R↔R1_TT, R1↔R3_TT, R2↔R2_TT, r↔R4_TT, r2↔R5_TT, r1↔R6_TT); the Miller
    pair's error-cancellation advantage requires finite op-amp gain modelling
    and is **not** claimed here (documented limitation, not silently wrong).
    The 1974 canonical form has no high-pass output; feed-forward input
    networks add HP/notch variants (TI SNAA287 Fig. 1, Carter SLOA058
    Figs. 27-30) — deferred, connectivity not pinned from public sources.
    """

    R: float
    R1: float
    R2: float
    r: float
    r1: float
    r2: float
    C1: float
    C2: float

    @property
    def omega0(self) -> float:
        return float(np.sqrt(
            self.r1 / (self.C1 * self.C2 * self.r * self.r2 * self.R2)))

    @property
    def q(self) -> float:
        return self.omega0 * self.R1 * self.C1

    @property
    def bandwidth(self) -> float:
        """Band-pass −3 dB bandwidth, omega0/Q = 1/(R1·C1)."""
        return 1.0 / (self.R1 * self.C1)

    @property
    def centre_gain(self) -> float:
        """H_BP(j·omega0) — real and inverting (−R1/R)."""
        return -self.R1 / self.R

    def _d(self, s):
        return s**2 + s / (self.R1 * self.C1) + self.omega0**2

    def h_bp(self, s):
        return -(s / (self.R * self.C1)) / self._d(s)

    def h_lp(self, s):
        return -(self.r1 / (self.C1 * self.C2 * self.R * self.r * self.r2)) \
            / self._d(s)

    def h_lp2(self, s):
        return (1.0 / (self.R * self.r * self.C1 * self.C2)) / self._d(s)


def akerberg_mossberg(omega0: float, q: float, bp_gain: float = 1.0,
                      lp_gain: float = 1.0, cap: float = 10e-9) -> AkerbergMossberg:
    """Synthesize an Akerberg-Mossberg biquad for (omega0, Q).

    ``bp_gain`` is the band-pass centre magnitude |H_BP(j·omega0)| = R1/R;
    ``lp_gain`` the DC magnitude of the (inverting) low-pass output, R2/R.
    C1 = C2 = ``cap``; the Miller pair is synthesized **matched**
    (r = r1 = r2) — the topology's defining constraint (SNAA287 sec. 3:
    matched pair for stability; Commercial Filter CAD: the pair's outputs are
    "equal and opposite"), and it makes the two low-pass outputs symmetric
    (±lp_gain), exactly as the Tow-Thomas synthesizer's R5 = R6 choice does.

    Design equations (inverting the section's closed forms; with r1 = r2 the
    omega0 relation collapses to omega0^2 = 1/(C1·C2·r·R2)):
        R1 = Q/(omega0·cap),
        R  = R1/bp_gain = Q/(omega0·cap·bp_gain),
        R2 = lp_gain·R,
        r = r1 = r2 = 1/(omega0^2·cap^2·R2).
    """
    if (omega0 <= 0 or q <= 0 or cap <= 0 or bp_gain <= 0 or lp_gain <= 0):
        raise ValueError("omega0, q, cap, bp_gain, lp_gain must be positive")
    R1 = q / (omega0 * cap)
    R = R1 / bp_gain
    R2 = lp_gain * R
    r_m = 1.0 / (omega0**2 * cap**2 * R2)
    return AkerbergMossberg(R=R, R1=R1, R2=R2, r=r_m, r1=r_m, r2=r_m,
                            C1=cap, C2=cap)


def akerberg_mossberg_poles(am: AkerbergMossberg) -> np.ndarray:
    return np.roots([1.0, 1.0 / (am.R1 * am.C1), am.omega0**2])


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
    but NOT verified in FilterBench**: a first-principles nodal derivation of
    the buffered-bootstrapped variant gives H(s) = (s²+w0²)/(s²+(4−2k)w0·s+w0²)
    with Q = 1/(4−2k) ≤ 1/2 for feedback fraction k ∈ [0,1), and the
    unbuffered-divider nodal system moves the zeros off the jω axis — neither
    reproduces the MT-225 ratio, so the classic circuit's exact connectivity
    is needed before any formula is synthesized here.  Left open, not stubbed.
    For an arbitrary-Q notch see :func:`bandstop_pair` (active, Q-controllable).

    Contrast with the lossless-LC theorem (:mod:`filterbench.lc_elliptic`): a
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
        """Notch frequency w0 (rad/s) computed from the actual component values.

        Equals 1/(R·C) for the balanced twin-T (R1=R2=2R3, C1=C2=C3/2);
        tracks the actual complex zero magnitude when elements are perturbed.
        """
        num, _ = _twin_t_num_den(self)
        zs = np.roots(num)
        complex_z = [z for z in zs if abs(z.imag) > 1e-9 * max(1.0, abs(z))]
        if complex_z:
            return float(abs(complex_z[0]))
        return float(1.0 / np.sqrt(self.R1 * self.R2 * self.C1 * self.C2))

    @property
    def q(self) -> float:
        """Effective pole Q of the twin-T (0.25 for the balanced passive twin-T).

        Evaluated from the actual component denominator after cancelling the
        nearest real zero/pole pair so element perturbations are reflected.
        """
        num, den = _twin_t_num_den(self)
        zs = np.roots(num)
        ps = np.roots(den)
        real_z = [z.real for z in zs if abs(z.imag) <= 1e-9 * max(1.0, abs(z))]
        if real_z and len(ps) == 3:
            z0 = real_z[0]
            # Drop the pole closest to the cancelling real zero
            drop = int(np.argmin(np.abs(ps - z0)))
            rem = np.delete(ps, drop)
            w0_eff = float(np.sqrt(abs(rem[0] * rem[1])))
            s_sum = float(-np.real(rem[0] + rem[1]))
            if s_sum > 0.0:
                return float(w0_eff / s_sum)
        return 0.25


def twin_t_notch(omega0: float, C: float = 10e-9) -> TwinTNotch:
    """Synthesize a balanced passive twin-T notch at ``omega0`` (rad/s).

    Pick the high-pass-T series capacitance ``C``; the rest follows from the
    balanced ratios:  R = 1/(omega0·C),  R1 = R2 = R,  R3 = R/2,
    C1 = C2 = C,  C3 = 2C.  The notch Q is fixed at 1/4 (passive twin-T);
    see :class:`TwinTNotch` for the topology and the Q-enhancement note.
    """
    if not (np.isfinite(omega0) and omega0 > 0 and np.isfinite(C) and C > 0):
        raise ValueError("omega0 and C must be positive and finite")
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