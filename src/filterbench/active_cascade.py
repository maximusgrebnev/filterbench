"""Active (op-amp) cascade synthesis for responses with transmission zeros.

Roadmap #13 — transmission-zero placement.  This module turns *any*
analog prototype  H(s) = gain·Z(s)/P(s)  whose zeros lie on the jω axis
(or at the origin) and whose poles are conjugate-closed in the LHP into an
exact cascade of op-amp stages — component values included — and *verifies*
the cascade against the prototype before it is allowed to ship.

Why this module exists
----------------------
The elliptic / Chebyshev-II families have finite transmission zeros (the
notches that buy their selectivity).  A cascade of pole-only Sallen-Key /
MFB stages cannot reproduce them, so ``--components`` used to refuse those
families outright — and, worse, the per-family stage recipes it did have
were only pole-driven:

* an odd-order high-pass built from Sallen-Key HP sections plus a passive
  RC on the real pole carries one origin zero too few and rolls off at HF
  (measured: −78 dB at 1e8 rad/s where the target is 0 dB);
* band-stop recipes placed the notch zeros at each section's own ω0 rather
  than at the prototype's zeros;
* no recipe normalized the overall gain.

This engine replaces all of it: one construction, verified by exact
rational identity, covering every response and approximation the analog
prototype supports.

Stage inventory (all closed forms nodal-verified in the test suites)
--------------------------------------------------------------------
``NotchSection``
    The workhorse for transmission zeros.  Two Sallen-Key sections (LP and
    HP) sharing identical R/C/K — hence identical denominator
    D̃(s) = s² + (ω0/Q)s + ω0² — summed by an inverting op-amp summer:

        H(s) = −(Rf/Ra)·H_LP(s) − (Rf/Rb)·H_HP(s)
             = −K·(Rf/Ra + Rf·a0·s²/Rb) / D(s),   D = a0·s² + a1·s + 1

    Zeros:  s² = −Rb/(a0·Ra)  →  ω_z = ω0·√(Rb/Ra).  The zero frequency is
    set *only* by the summer's resistor ratio, independently of the poles —
    that decoupling is the whole trick.  Poles: the shared SK pair (ω0, Q).
    Three op-amps.  (Requires the corrected Sallen-Key HP numerator scale —
    see the history note in ``topology.SallenKeyHP``; with the old
    ``K·s²`` form the sum's zeros landed at s² = −1, not ±jω0.)

``SallenKeyLP`` / ``SallenKeyHP``  (from :mod:`filterbench.topology`)
    Pole-only second-order sections (SK-LP: all-pass at DC; SK-HP: two
    zeros at the origin — what even-order high-passes consume).

``MFBBP``  (from :mod:`filterbench.topology`)
    Band-pass section: one zero at the origin, one at infinity (numerator
    degree 1 / denominator 2) — consumes a remaining origin zero together
    with a complex pole pair (band-pass prototypes).

``FirstOrderHP``
    Passive CR high-pass  H = s/(s + 1/RC):  the stage that consumes an
    origin zero *together with* a real pole (odd-order high-passes — the
    stage the old recipe was missing).

``FirstOrderRC``  (from :mod:`filterbench.topology`)
    Passive RC low-pass for leftover real poles.

``GainStage``
    One op-amp carrying the cascade's overall gain G = gain·Πlc_D/Πlc_N
    (lc = leading numerator/denominator coefficients of the filter stages):
    inverting (G < 0, any magnitude), non-inverting (G ≥ 1), or buffered
    resistive divider (0 < G < 1).  The identity  G·Π N_i·P ≡ gain·Z·Π D_i
    holds exactly because the section numerators carry the prototype's
    zeros and the denominators its poles, so both sides are the same
    polynomial up to the leading-coefficient ratio.

Structural assignment (deterministic; the *product* is assignment-
invariant — only component values move)
------------------------------------------------------------------------------
Let k0 = origin zeros, kz = jω-axis zero *pairs*, kr = real poles,
kp = complex pole pairs:

1. min(k0, kr) origin zeros pair with real poles → ``FirstOrderHP``.
2. min(kz, kp) axis zero pairs pair with complex pole pairs (both sorted
   by frequency) → ``NotchSection``.  kz > kp is refused: a zero with no
   pole to host it.
3. Remaining origin zeros, in pairs → ``SallenKeyHP`` (two origin zeros
   per complex pole pair); an odd remainder → one ``MFBBP``.
4. Remaining complex pole pairs → ``SallenKeyLP`` (pole-only).
5. Remaining real poles → ``FirstOrderRC``.
6. ``GainStage`` closes the identity.

Anything the structure cannot express (complex zeros off the jω axis —
zero quadruplets; RHP poles; non-conjugate-closed sets; Q ≤ 0.5
sections; resistor values outside sane ranges) raises
:class:`ActiveSynthesisError` with the reason — never a wrong cascade.
(Frequency-asymmetrical bandpasses — origin zeros only — *are*
expressible: the CR-HP / Sallen-Key-HP / MFB-BP assignment consumes
their mixed zero budgets exactly.)

Verification (the engine refuses to ship unverified)
----------------------------------------------------
``ActiveCascade.verify`` checks three independent legs:

1. **coefficient identity** — G·Π N_i·P ≡ gain·Z·Π D_i, cross-multiplied
   and compared coefficient-by-coefficient (scale-normalized);
2. **root sets** — cascade poles/zeros (roots of the convolved
   polynomials) matched against the target sets, nearest-neighbor;
3. **response grid** — |H_cascade(jω)|/|H_target(jω)| over a log grid
   spanning the feature frequencies, masked near the target's zeros.

A tampered component (e.g. Rb off by 1%) moves a notch zero and fails
leg 1 loudly — the verification is a measurement, not a label.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .topology import (
    AkerbergMossberg,
    FirstOrderRC,
    MFBBP,
    MFBLP,
    SallenKeyHP,
    SallenKeyLP,
    StateVariable,
    TowThomas,
    akerberg_mossberg,
    first_order_rc,
    mfb_bp,
    mfb_lp,
    pole_pair_to_omega0_q,
    sallen_key_hp,
    sallen_key_lp,
    svf,
    tow_thomas,
)

ACTIVE_TOPOLOGIES: tuple[str, ...] = (
    "auto",
    "mfb",
    "tow_thomas",
    "akerberg_mossberg",
    "state_variable",
)

ACTIVE_TOPOLOGY_LABELS: dict[str, str] = {
    "auto": "Sallen-Key / Auto",
    "mfb": "MFB (Inverting)",
    "tow_thomas": "Tow-Thomas Biquad (3 OA)",
    "akerberg_mossberg": "Akerberg-Mossberg (3 OA)",
    "state_variable": "State-Variable SVF (3 OA)",
}

__all__ = [
    "ACTIVE_TOPOLOGIES",
    "ACTIVE_TOPOLOGY_LABELS",
    "ActiveSynthesisError",
    "BiquadStage",
    "NotchSection",
    "notch_section",
    "FirstOrderHP",
    "first_order_hp",
    "GainStage",
    "gain_stage",
    "ActiveCascade",
    "active_cascade",
    "user_notch_pz",
]

# Sane range for every discrete resistor the engine places (ohms).  The
# ideal-op-amp model does not care, but a build does: below ~100 ohm the
# summer loads the op-amps, above ~10 Mohm noise/offset currents bite.
_R_MIN = 100.0
_R_MAX = 10e6
_R_PRACTICAL_MAX = 100e3   # soft bench ceiling (noise / stray-C pickup)
_R_PRACTICAL_MIN = 1e3     # soft floor for feedback-stage input/shunt legs
_R_WARN_MAX = 200e3        # threshold above which describe() emits a PCB note


def _clamp_r_ulp(v: float) -> float:
    """Absorb 1-2 ULP IEEE-754 drift when a resistor ratio hits _R_MIN or _R_MAX."""
    if _R_MIN * (1.0 - 1e-12) <= v < _R_MIN:
        return _R_MIN
    if _R_MAX < v <= _R_MAX * (1.0 + 1e-12):
        return _R_MAX
    return v


class ActiveSynthesisError(ValueError):
    """A prototype cannot be expressed as a verified active cascade.

    Raised for structurally unsupported inputs (complex zeros, RHP poles,
    non-conjugate-closed pole/zero sets, more zero pairs than pole pairs,
    leftover origin zeros with no pole to host them), for section Q values
    outside the Sallen-Key range, and for component values outside sane
    ranges — and by :meth:`ActiveCascade.verify` when the built cascade
    fails its identity/root/grid checks (which also means a bug: the
    construction is exact by algebra, so this should never fire).
    """


@dataclass(frozen=True)
class BiquadStage:
    """Cascade adapter binding a multi-output biquad to a single output tap.

    Wraps :class:`TowThomas`, :class:`AkerbergMossberg`, or
    :class:`StateVariable` with ``output`` in ``("lp", "bp", "hp")`` so the
    cascade engine, SPICE exporter, Monte-Carlo walker, E-series snapper, and
    schematic generator handle all multi-output biquads uniformly.
    """

    biquad: TowThomas | AkerbergMossberg | StateVariable
    output: str  # "lp" | "bp" | "hp"

    @property
    def omega0(self) -> float:
        return float(self.biquad.omega0)

    @property
    def q(self) -> float:
        return float(self.biquad.q)

    @property
    def kind_label(self) -> str:
        out_u = self.output.upper()
        if isinstance(self.biquad, TowThomas):
            return f"Tow-Thomas {out_u}"
        if isinstance(self.biquad, AkerbergMossberg):
            return f"Akerberg-Mossberg {out_u}"
        return f"State-Variable {out_u}"

    def h(self, s):
        n, d = _stage_poly(self)
        return np.polyval(n, s) / np.polyval(d, s)


# ---------------------------------------------------------------------------
# Notch section — weighted inverting sum of Sallen-Key LP + HP outputs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NotchSection:
    """Transmission-zero (notch) section: inverting summer over SK LP+HP.

    Circuit: two Sallen-Key sections (LP and HP) with identical R/C/K, so
    both share the denominator D(s) = a0·s² + a1·s + 1 (a0 = R1R2C1C2,
    a1 = R1C1(1−K) + R1C2 + R2C2;  equal R/C: a0 = (RC)², a1 = RC(3−K),
    ω0 = 1/RC, Q = 1/(3−K)).  Their outputs drive an inverting summer
    (V_lp through Ra, V_hp through Rb, feedback Rf into the virtual ground):

        H(s) = −K·(Rf/Ra + Rf·a0·s²/Rb) / D(s)

    Zeros at s = ±j·ω_z with ω_z = √(Rb/(a0·Ra)) = ω0·√(Rb/Ra); poles at
    the shared SK pair.  DC gain −K·Rf/Ra, HF gain −K·Rf/Rb.  3 op-amps.
    """

    lp: SallenKeyLP
    hp: SallenKeyHP
    Ra: float
    Rb: float
    Rf: float

    @property
    def omega0(self) -> float:
        return self.lp.omega0

    @property
    def q(self) -> float:
        return self.lp.q

    @property
    def zero_omega(self) -> float:
        """ω_z = ω0·√(Rb/Ra) — set by the summer ratio alone."""
        a0 = self.lp.R1 * self.lp.R2 * self.lp.C1 * self.lp.C2
        return float(math.sqrt(self.Rb / (a0 * self.Ra)))

    def h(self, s):
        """Exact inverting summer response -Rf·(H_lp(s)/Ra + H_hp(s)/Rb)."""
        return -self.Rf * (self.lp.h(s) / self.Ra + self.hp.h(s) / self.Rb)


def notch_section(omega0: float, q: float, zero_omega: float,
                  cap: float = 10e-9, rf: float = 10e3) -> NotchSection:
    """Build a :class:`NotchSection` with poles at (omega0, q) and zeros at
    ±j·zero_omega.

    The two Sallen-Key sections are synthesized identically (Q > 0.5 — the
    SK limit, enforced by :func:`filterbench.topology.sallen_key_lp`); the
    summer resistors place the zero: Rb/Ra = (ω_z/ω0)².  ``rf`` is the
    summer feedback resistor; if the implied Rb falls outside the sane
    range it (and Ra, which equals it) is rescaled to bring Rb to the
    boundary, and an infeasible ratio is refused rather than shipped with
    absurd resistors.
    """
    if not (omega0 > 0 and math.isfinite(omega0)):
        raise ValueError(f"omega0 must be positive and finite (got {omega0})")
    if not (zero_omega > 0 and math.isfinite(zero_omega)):
        raise ValueError(f"zero_omega must be positive and finite "
                         f"(got {zero_omega})")
    if not (cap > 0 and math.isfinite(cap)):
        raise ValueError(f"cap must be positive and finite (got {cap})")
    if not (rf > 0 and math.isfinite(rf)):
        raise ValueError(f"rf must be positive and finite (got {rf})")
    lp = sallen_key_lp(omega0, q, C=cap)      # raises for q <= 0.5 / K >= 3
    hp = sallen_key_hp(omega0, q, C=cap)      # identical values (dual form)
    rho2 = (zero_omega / omega0) ** 2
    rb = rho2 * rf
    if rb < _R_MIN:
        rf *= _R_MIN / rb
        rb = _R_MIN
    elif rb > _R_MAX:
        rf *= _R_MAX / rb
        rb = _R_MAX
    rf = _clamp_r_ulp(rf)
    ra = rf
    if not (_R_MIN <= ra <= _R_MAX):
        raise ActiveSynthesisError(
            f"notch zero/pole ratio w_z/w0 = {zero_omega / omega0:.4g} is "
            f"outside the feasible range for sane summer resistors "
            f"([{_R_MIN:g}, {_R_MAX:g}] ohm): it forces Ra = {ra:.4g} ohm.  "
            "Move the zero closer to the section's w0 (or re-pole the "
            "section) — refused rather than shipped with absurd resistors.")
    return NotchSection(lp=lp, hp=hp, Ra=ra, Rb=rb, Rf=rf)


# ---------------------------------------------------------------------------
# First-order high-pass (passive CR) — origin zero + real pole
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FirstOrderHP:
    """Passive CR high-pass:  H(s) = s / (s + 1/(R·C)).

    One zero at the origin, one pole at −1/(R·C), HF gain 1.  This is the
    stage that consumes a prototype's origin zero *together with* a real
    pole — the piece the old odd-order high-pass recipe lacked (its real
    pole got a passive RC *low-pass*, leaving one origin zero unplaced and
    the HF asymptote rolling off instead of flat).
    """

    R: float
    C: float

    @property
    def omega0(self) -> float:
        return 1.0 / (self.R * self.C)

    def h(self, s):
        return s / (s + self.omega0)


def first_order_hp(omega_p: float, C: float = 10e-9) -> FirstOrderHP:
    """CR high-pass with pole at −omega_p (rad/s), cap ``C``."""
    if not (omega_p > 0 and math.isfinite(omega_p)):
        raise ValueError(f"omega_p must be positive and finite (got {omega_p})")
    if not (C > 0 and math.isfinite(C)):
        raise ValueError(f"C must be positive and finite (got {C})")
    return FirstOrderHP(R=1.0 / (omega_p * C), C=C)


# ---------------------------------------------------------------------------
# Gain stage — the cascade's overall gain in one op-amp
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class GainStage:
    """Single-op-amp block carrying the cascade's overall gain G.

    Modes (all exact in the ideal-op-amp model, all nodal-verified):

    ``inverting``     G = −Rf/Rin          — any G < 0, any magnitude
    ``noninverting``  G = 1 + Rf/Rg        — G ≥ 1 (Rf = 0 gives G = 1)
    ``divider``       G = Rg2/(Rg1+Rg2)    — 0 < G < 1, into an ideal
                                             buffer (load-independent)
    """

    mode: str
    g: float
    Rin: float = 0.0
    Rf: float = 0.0
    Rg: float = 0.0
    Rg2: float = 0.0

    def h(self, s):
        return complex(self.g)


def gain_stage(g: float, r_ref: float = 10e3) -> GainStage:
    """Pick the mode that realizes gain ``g`` exactly with sane resistors.

    The gain is set by a resistor *ratio*, so the absolute level is free
    within the sane range: each mode solves its ratio for the resistor
    that lands *both* resistors inside ``[_R_MIN, _R_MAX]``, anchored at
    ``r_ref`` where feasible.  A gain outside the single-stage window
    (roughly |G| ∈ [1e-5, 1e5]) is refused with the reason rather than
    shipped with absurd resistors — a gain-scaling network (attenuator +
    amplifier pair) is roadmap.
    """
    g = float(g)
    if not math.isfinite(g) or g == 0.0:
        raise ActiveSynthesisError(
            f"cascade gain G = {g} is zero or non-finite — a gain of 0 "
            "would delete the filter; the prototype gain must be finite "
            "and nonzero")
    if not (r_ref > 0 and math.isfinite(r_ref)):
        raise ValueError(f"r_ref must be positive and finite (got {r_ref})")

    def _window(lo: float, hi: float, what: str, *, target: float = r_ref):
        """The feasible interval for one resistor; raises if empty."""
        if lo > hi > 0.0 and lo <= hi * (1.0 + 1e-12):
            lo = hi
        if not (lo <= hi):
            raise ActiveSynthesisError(
                f"gain stage G = {g:.6g} cannot be realized by a single "
                f"op-amp with resistors in [{_R_MIN:g}, {_R_MAX:g}] Ω "
                f"({what} window [{lo:.4g}, {hi:.4g}] Ω is empty) — a "
                "gain-scaling network is roadmap; refusing rather than "
                "shipping absurd resistors")
        return min(max(target, lo), hi)

    if abs(g - 1.0) <= 1e-12:
        rg = min(max(r_ref, _R_MIN), _R_MAX)
        st = GainStage(mode="noninverting", g=1.0, Rg=rg, Rf=0.0)
    elif g < 0:
        a = abs(g)
        # Rin in [_R_MIN, _R_MAX] and Rf = a·Rin in [_R_MIN, _R_MAX];
        # keep Rf <= _R_PRACTICAL_MAX when Rin can stay >= _R_PRACTICAL_MIN.
        lo = max(_R_MIN, _R_MIN / a)
        hi = min(_R_MAX, _R_MAX / a)
        pref_hi = min(hi, max(lo, _R_PRACTICAL_MIN, _R_PRACTICAL_MAX / a))
        rin = _window(lo, hi, "inverting Rin", target=min(r_ref, pref_hi))
        st = GainStage(mode="inverting", g=g, Rin=rin, Rf=_clamp_r_ulp(a * rin))
    elif g < 1.0:
        # Rg2 in [_R_MIN, _R_MAX] and Rg1 = Rg2·(1-g)/g in [_R_MIN, _R_MAX].
        # The preceding stage sees R_load = Rg + Rg2, so scaling Rg2 down
        # toward _R_MIN keeps series Rg <= 100 kΩ (low thermal noise & stray-C
        # pickup) without loading the driving op-amp.
        lo = max(_R_MIN, _R_MIN * g / (1.0 - g))
        hi = min(_R_MAX, _R_MAX * g / (1.0 - g))
        pref_hi = min(hi, max(lo, _R_PRACTICAL_MAX * g / (1.0 - g)))
        rg2 = _window(lo, hi, "divider Rg2", target=min(r_ref, pref_hi))
        st = GainStage(mode="divider", g=g,
                       Rg=_clamp_r_ulp(rg2 * (1.0 - g) / g), Rg2=rg2)
    else:
        # Rg in [_R_MIN, _R_MAX] and Rf = (g-1)·Rg in [_R_MIN, _R_MAX]
        lo = max(_R_MIN, _R_MIN / (g - 1.0))
        hi = min(_R_MAX, _R_MAX / (g - 1.0))
        pref_hi = min(hi, max(lo, _R_PRACTICAL_MIN, _R_PRACTICAL_MAX / (g - 1.0)))
        rg = _window(lo, hi, "noninverting Rg", target=min(r_ref, pref_hi))
        st = GainStage(mode="noninverting", g=g, Rg=rg,
                       Rf=_clamp_r_ulp((g - 1.0) * rg))

    # belt-and-braces: every placed resistor inside the sane range
    for name in ("Rin", "Rf", "Rg", "Rg2"):
        v = getattr(st, name)
        if v != 0.0 and not (_R_MIN <= v <= _R_MAX):
            raise ActiveSynthesisError(                 # pragma: no cover
                f"gain stage G = {g:.6g} ({st.mode}): {name} = {v:.6g} ohm "
                f"outside [{_R_MIN:g}, {_R_MAX:g}] — internal inconsistency")
    return st


# ---------------------------------------------------------------------------
# The cascade
# ---------------------------------------------------------------------------

def _stage_poly(st) -> tuple[np.ndarray, np.ndarray]:
    """(numerator, denominator) coefficient arrays (descending powers) of
    one stage, straight from its *component values* — not from ω0/Q
    properties, so verification checks the hardware, not a parallel
    parameterization of it.  Denominators are kept raw (leading
    coefficient a0 etc.); the gain stage balances the leading-coefficient
    ratio."""
    if isinstance(st, NotchSection):
        n_lp, d_lp = _stage_poly(st.lp)
        n_hp, d_hp = _stage_poly(st.hp)
        if np.allclose(d_lp, d_hp, rtol=1e-13, atol=0.0):
            # Shared denominator cancels cleanly in nominal equal-section notch
            num = np.array([-st.Rf * float(n_hp[0]) / st.Rb, 0.0,
                            -st.Rf * float(n_lp[0]) / st.Ra])
            return num, d_lp
        # Mismatched LP/HP legs (e.g. perturbed component): exact summed rational
        t_lp = -st.Rf / st.Ra * np.convolve(n_lp, d_hp)
        t_hp = -st.Rf / st.Rb * np.convolve(n_hp, d_lp)
        m = max(len(t_lp), len(t_hp))
        num = np.pad(t_lp, (m - len(t_lp), 0)) + np.pad(t_hp, (m - len(t_hp), 0))
        return num, np.convolve(d_lp, d_hp)
    if isinstance(st, SallenKeyLP):
        a0 = st.R1 * st.R2 * st.C1 * st.C2
        a1 = (st.R1 * st.C1 * (1 - st.K)
              + st.R1 * st.C2 + st.R2 * st.C2)
        return np.array([st.K]), np.array([a0, a1, 1.0])
    if isinstance(st, SallenKeyHP):
        a0 = st.R1 * st.R2 * st.C1 * st.C2
        a1 = (st.R1 * st.C1 + st.R1 * st.C2
              + st.R2 * st.C2 * (1 - st.K))
        return np.array([st.K * a0, 0.0, 0.0]), np.array([a0, a1, 1.0])
    if isinstance(st, MFBLP):
        a2 = st.R2 * st.R3 * st.C1 * st.C2
        a1 = st.R3 * st.C1 + st.R2 * st.C1 + st.R2 * st.R3 * st.C1 / st.R1
        return np.array([-st.R2 / st.R1]), np.array([a2, a1, 1.0])
    if isinstance(st, MFBBP):
        w0sq = (1 / st.R1 + 1 / st.R2) / (st.R3 * st.C**2)
        return (np.array([-1.0 / (st.R1 * st.C), 0.0]),
                np.array([1.0, 2.0 / (st.R3 * st.C), w0sq]))
    if isinstance(st, BiquadStage):
        b = st.biquad
        out = st.output
        if isinstance(b, TowThomas):
            w0sq = b.R6 / (b.R2 * b.R4 * b.R5 * b.C1 * b.C2)
            d = np.array([1.0, 1.0 / (b.R3 * b.C1), w0sq])
            if out == "lp":
                n = np.array([-b.R6 / (b.R1 * b.R4 * b.R5 * b.C1 * b.C2)])
            elif out == "bp":
                n = np.array([-1.0 / (b.R1 * b.C1), 0.0])
            else:
                raise ActiveSynthesisError(f"Tow-Thomas has no {out!r} output")
            return n, d
        if isinstance(b, AkerbergMossberg):
            w0sq = b.r1 / (b.C1 * b.C2 * b.r * b.r2 * b.R2)
            d = np.array([1.0, 1.0 / (b.R1 * b.C1), w0sq])
            if out == "lp":
                n = np.array([-b.r1 / (b.C1 * b.C2 * b.R * b.r * b.r2)])
            elif out == "bp":
                n = np.array([-1.0 / (b.R * b.C1), 0.0])
            else:
                raise ActiveSynthesisError(f"Akerberg-Mossberg has no {out!r} output")
            return n, d
        if isinstance(b, StateVariable):
            tau = b.Rint * b.Cint
            a = b.Rf / b.Rin
            bb = b.Rf / b.Rb
            c = b.Rf / b.Rq
            d = np.array([tau**2, c * tau, bb])
            if out == "lp":
                n = np.array([-a])
            elif out == "bp":
                n = np.array([a * tau, 0.0])
            elif out == "hp":
                n = np.array([-a * tau**2, 0.0, 0.0])
            else:
                raise ActiveSynthesisError(f"State-Variable has no {out!r} output")
            return n, d
        raise ActiveSynthesisError(f"unknown biquad {type(b).__name__}")
    if isinstance(st, FirstOrderHP):
        wp = 1.0 / (st.R * st.C)
        return np.array([1.0, 0.0]), np.array([1.0, wp])
    if isinstance(st, FirstOrderRC):
        wp = 1.0 / (st.R * st.C)
        return np.array([wp]), np.array([1.0, wp])
    if isinstance(st, GainStage):
        # From the *resistors*, not the derived g attribute: verification
        # must check the hardware (a tampered Rf moves the realized gain
        # and fails the identity, exactly as a tampered Rb does for a
        # notch section).
        if st.mode == "inverting":
            g_hw = -st.Rf / st.Rin
        elif st.mode == "divider":
            g_hw = st.Rg2 / (st.Rg + st.Rg2)
        elif st.mode == "noninverting":
            g_hw = 1.0 + st.Rf / st.Rg
        else:
            raise ActiveSynthesisError(
                f"gain stage with unknown mode {st.mode!r}")
        return np.array([g_hw]), np.array([1.0])
    raise ActiveSynthesisError(f"unknown stage type {type(st).__name__}")


def _stage_opamps(st) -> int:
    if isinstance(st, (NotchSection, BiquadStage)):
        return 3                      # 3-op-amp notch summer or universal biquad
    if isinstance(st, (SallenKeyLP, SallenKeyHP, MFBLP, MFBBP, GainStage)):
        return 1
    return 0                          # passive RC / CR


def _hz(x: float) -> str:
    return f"{x / (2 * np.pi):,.6g}"


@dataclass
class ActiveCascade:
    """An ordered, verified stage cascade realizing H(s) = gain·Z(s)/P(s).

    ``stages`` ends with the :class:`GainStage`; ``poles``/``zeros``/
    ``gain`` are the prototype data the cascade was built to reproduce
    (the verification targets).
    """

    stages: list
    poles: np.ndarray
    zeros: np.ndarray
    gain: float
    cap: float
    stage_topology: str = "auto"

    # -- transfer function -------------------------------------------------

    def num_den(self) -> tuple[np.ndarray, np.ndarray]:
        """Convolved (numerator, denominator) of the whole cascade."""
        num = np.array([1.0])
        den = np.array([1.0])
        for st in self.stages:
            n, d = _stage_poly(st)
            num = np.convolve(num, n)
            den = np.convolve(den, d)
        return num, den

    def transfer(self, s):
        """H(s) — scalar or array complex frequency (evaluated per stage)."""
        s_arr = np.asarray(s, dtype=complex)
        out = np.ones(s_arr.shape, dtype=complex)
        for st in self.stages:
            n, d = _stage_poly(st)
            out = out * (np.polyval(n, s_arr) / np.polyval(d, s_arr))
        return complex(out) if np.ndim(s) == 0 else out

    def magnitude_db(self, f_hz) -> np.ndarray:
        """20·log10|H(j2πf)| in dB."""
        f = np.asarray(f_hz, float)
        h = self.transfer(1j * 2 * np.pi * f)
        with np.errstate(divide="ignore", invalid="ignore"):
            return 20.0 * np.log10(np.abs(h))

    # -- properties ---------------------------------------------------------

    @property
    def opamp_count(self) -> int:
        return sum(_stage_opamps(st) for st in self.stages)

    # -- verification --------------------------------------------------------

    def verify(self, tol_id: float = 1e-9, tol_roots: float = 1e-8,
               tol_grid: float = 1e-6, n_grid: int = 4001) -> dict:
        """Three-leg verification; raises :class:`ActiveSynthesisError`
        above any tolerance.  Returns the measured errors.

        1. coefficient identity  G·Π N_i·P ≡ gain·Z·Π D_i  (scale-normalized
           max coefficient deviation) — the *rigorous* leg: equal
           cross-multiplied polynomials mean equal rational functions,
           hence equal pole/zero sets with multiplicities;
        2. root sets: cascade poles/zeros vs target, nearest-neighbor,
           normalized by the feature scale.  A redundant sanity leg — and
           its tolerance is raised by the target's root *multiplicity*
           (:func:`_mult_aware_tol`): band-stop prototypes carry n copies
           of every zero at ±jω0, and ``np.roots`` on an m-fold root
           resolves only to ~eps^(1/m) (~6e-4 measured at m=5) no matter
           how exact the coefficients are;
        3. response grid: max |H_c/H_t − 1| over a log grid spanning the
           feature frequencies, masked where the target is within 1e-6 of
           its peak (deep-notch neighborhoods are float-cancellation
           noise on both sides and carry no comparison signal — legs 1-2
           pin the zeros exactly).
        """
        # Normalize frequency scale by an exact power of 2 near the geometric
        # mean of nonzero features: exact exponent shift with zero mantissa
        # rounding while preventing polynomial overflow at MHz/GHz or high N.
        feats = [abs(v) for v in np.concatenate(
            [np.abs(self.poles), np.abs(self.zeros)]) if abs(v) > 0]
        if feats:
            gm = float(np.exp(np.mean(np.log(feats))))
            w_scale = float(2.0 ** round(math.log2(gm)))
        else:
            w_scale = 1.0

        def _scale_poly(poly: np.ndarray, s_fac: float) -> np.ndarray:
            deg = len(poly) - 1
            return np.asarray(poly, float) * (s_fac ** np.arange(deg, -1, -1))

        num_s = np.array([1.0])
        den_s = np.array([1.0])
        cz_list: list[np.ndarray] = []
        cp_list: list[np.ndarray] = []
        for st in self.stages:
            ns, ds = _stage_poly(st)
            ns_sc = _scale_poly(ns, w_scale)
            ds_sc = _scale_poly(ds, w_scale)
            # Balance per-stage scale so intermediate products stay O(1)
            d_lead = abs(ds_sc[0]) if ds_sc[0] != 0.0 else 1.0
            num_s = np.convolve(num_s, ns_sc / d_lead)
            den_s = np.convolve(den_s, ds_sc / d_lead)
            if len(ns) > 1:
                cz_list.append(np.roots(ns_sc) * w_scale)
            if len(ds) > 1:
                cp_list.append(np.roots(ds_sc) * w_scale)

        p_s = np.real(np.poly(np.asarray(self.poles, complex) / w_scale))
        z_s = (np.real(np.poly(np.asarray(self.zeros, complex) / w_scale))
               if len(self.zeros) else np.array([1.0]))
        gain_s = float(self.gain) * (w_scale ** (len(self.zeros) - len(self.poles)))
        lhs = np.convolve(num_s, p_s)
        rhs = gain_s * np.convolve(z_s, den_s)
        if len(lhs) != len(rhs):
            raise ActiveSynthesisError(
                f"cascade degree mismatch: deg(num)+deg(P) = {len(lhs) - 1} "
                f"!= deg(Z)+deg(den) = {len(rhs) - 1} — the stage structure "
                "does not reproduce the prototype's pole/zero budget")
        scale = max(float(np.abs(lhs).max()), float(np.abs(rhs).max()))
        err_id = float(np.abs(lhs - rhs).max()) / scale if scale > 0 else 0.0

        # Per-stage root extraction avoids high-order companion-matrix blowup
        cz = np.concatenate(cz_list) if cz_list else np.array([], complex)
        cp = np.concatenate(cp_list) if cp_list else np.array([], complex)
        err_z = _root_match_err(cz, np.asarray(self.zeros, complex))
        err_p = _root_match_err(cp, np.asarray(self.poles, complex))
        tol_z = tol_roots
        tol_p = tol_roots

        if feats:
            w_lo = min(feats) * 1e-2
            w_hi = max(feats) * 1e2
        else:
            w_lo, w_hi = 1e-2, 1e2
        w = np.logspace(math.log10(w_lo), math.log10(w_hi), n_grid)
        s = 1j * w
        # Factored evaluation of target H_t(s) avoids high-order polyval overflow
        log_ht = np.full(w.shape, complex(math.log(abs(self.gain)),
                                          0.0 if self.gain >= 0 else math.pi))
        for zz in np.asarray(self.zeros, complex):
            with np.errstate(divide="ignore", invalid="ignore"):
                log_ht += np.log(s - zz)
        for pp in np.asarray(self.poles, complex):
            log_ht -= np.log(s - pp)
        with np.errstate(over="ignore", invalid="ignore"):
            ht = np.exp(log_ht)
        hc = self.transfer(s)
        finite_ht = ht[np.isfinite(ht)]
        peak = float(np.abs(finite_ht).max()) if finite_ht.size else 0.0
        mask = (np.abs(ht) < 1e-6 * peak) | ~np.isfinite(ht) | ~np.isfinite(hc)
        ratio = np.abs(hc[~mask] / ht[~mask] - 1.0)
        if ratio.size == 0:
            raise ActiveSynthesisError(
                "cascade verification grid had zero finite comparison points "
                "— refusing to ship unverified")
        err_grid = float(ratio.max())

        metrics = {"identity": err_id, "zeros": err_z, "poles": err_p,
                   "grid": err_grid, "n_grid": int((~mask).sum())}
        tols = {"identity": tol_id, "zeros": tol_z, "poles": tol_p,
                "grid": tol_grid}
        bad = {k: v for k, v in metrics.items()
               if k != "n_grid" and not (v <= tols[k])}
        if bad:
            raise ActiveSynthesisError(
                "cascade verification failed: "
                + ", ".join(f"{k} = {v:.3e} > {tols[k]:.1e}"
                            for k, v in sorted(bad.items()))
                + " — refusing to ship")
        return metrics

    # -- reporting ------------------------------------------------------------

    def describe(self) -> str:
        """One line per stage (component values), then the totals."""
        lines: list[str] = []
        for i, st in enumerate(self.stages, start=1):
            if isinstance(st, NotchSection):
                lp = st.lp
                lines.append(
                    f"    stage {i}: notch   poles w0 = {_hz(st.omega0)} Hz, "
                    f"Q = {st.q:.4g}; zeros ±j·{_hz(st.zero_omega)} Hz — "
                    f"SK R = {lp.R1:,.6g} Ω, C = {lp.C1 * 1e9:g} nF, "
                    f"K = {lp.K:.4g}; summer Rf = {st.Rf:,.6g}, "
                    f"Ra = {st.Ra:,.6g}, Rb = {st.Rb:,.6g} Ω (3 op-amps)")
            elif isinstance(st, SallenKeyLP):
                lines.append(
                    f"    stage {i}: Sallen-Key LP   w0 = {_hz(st.omega0)} Hz, "
                    f"Q = {st.q:.4g}, K = {st.K:.4g}, "
                    f"R1 = R2 = {st.R1:,.6g} Ω, "
                    f"C1 = C2 = {st.C1 * 1e9:g} nF (1 op-amp)")
            elif isinstance(st, SallenKeyHP):
                lines.append(
                    f"    stage {i}: Sallen-Key HP   w0 = {_hz(st.omega0)} Hz, "
                    f"Q = {st.q:.4g}, K = {st.K:.4g}, "
                    f"R1 = R2 = {st.R1:,.6g} Ω, "
                    f"C1 = C2 = {st.C1 * 1e9:g} nF (1 op-amp)")
            elif isinstance(st, MFBLP):
                lines.append(
                    f"    stage {i}: MFB LP   w0 = {_hz(st.omega0)} Hz, "
                    f"Q = {st.q:.4g}, R1 = {st.R1:,.6g}, R2 = {st.R2:,.6g}, "
                    f"R3 = {st.R3:,.6g} Ω, C1 = {st.C1 * 1e9:g} nF, "
                    f"C2 = {st.C2 * 1e9:g} nF (1 op-amp)")
            elif isinstance(st, MFBBP):
                lines.append(
                    f"    stage {i}: MFB BP (origin zero)   "
                    f"w0 = {_hz(st.omega0)} Hz, Q = {st.q:.4g}, "
                    f"R1 = {st.R1:,.6g}, R2 = {st.R2:,.6g}, "
                    f"R3 = {st.R3:,.6g} Ω, C = {st.C * 1e9:g} nF "
                    "(1 op-amp)")
            elif isinstance(st, BiquadStage):
                b = st.biquad
                if isinstance(b, TowThomas):
                    lines.append(
                        f"    stage {i}: Tow-Thomas {st.output.upper()}   "
                        f"w0 = {_hz(b.omega0)} Hz, Q = {b.q:.4g}, "
                        f"R1 = {b.R1:,.6g}, R2 = {b.R2:,.6g}, R3 = {b.R3:,.6g}, "
                        f"R4 = {b.R4:,.6g}, R5 = R6 = {b.R5:,.6g} Ω, "
                        f"C1 = C2 = {b.C1 * 1e9:g} nF (3 op-amps)")
                elif isinstance(b, AkerbergMossberg):
                    lines.append(
                        f"    stage {i}: Akerberg-Mossberg {st.output.upper()}   "
                        f"w0 = {_hz(b.omega0)} Hz, Q = {b.q:.4g}, "
                        f"R = {b.R:,.6g}, R1 = {b.R1:,.6g}, R2 = {b.R2:,.6g}, "
                        f"r = r1 = r2 = {b.r:,.6g} Ω, "
                        f"C1 = C2 = {b.C1 * 1e9:g} nF (3 op-amps)")
                elif isinstance(b, StateVariable):
                    lines.append(
                        f"    stage {i}: State-Variable {st.output.upper()}   "
                        f"w0 = {_hz(b.omega0)} Hz, Q = {b.q:.4g}, "
                        f"Rint = {b.Rint:,.6g}, Cint = {b.Cint * 1e9:g} nF, "
                        f"Rf = {b.Rf:,.6g}, Rin = {b.Rin:,.6g}, "
                        f"Rb = {b.Rb:,.6g}, Rq = {b.Rq:,.6g} Ω (3 op-amps)")
            elif isinstance(st, FirstOrderHP):
                lines.append(
                    f"    stage {i}: 1st-order CR HP   zero at DC, pole at "
                    f"−{_hz(st.omega0)} Hz — R = {st.R:,.6g} Ω, "
                    f"C = {st.C * 1e9:g} nF (passive)")
            elif isinstance(st, FirstOrderRC):
                lines.append(
                    f"    stage {i}: 1st-order RC LP   pole at "
                    f"−{_hz(st.omega0)} Hz — R = {st.R:,.6g} Ω, "
                    f"C = {st.C * 1e9:g} nF (passive)")
            elif isinstance(st, GainStage):
                vals = [v for v in (st.Rin, st.Rf, st.Rg, st.Rg2) if v != 0.0]
                res = ", ".join(f"{k} = {v:,.6g} Ω"
                                for k, v in (("Rin", st.Rin), ("Rf", st.Rf),
                                             ("Rg", st.Rg), ("Rg2", st.Rg2))
                                if v != 0.0)
                warn = (
                    " [note: high R > 200 kΩ — consider splitting attenuation to limit noise/stray C]"
                    if any(v > _R_WARN_MAX for v in vals)
                    else ""
                )
                lines.append(
                    f"    stage {i}: gain   G = {st.g:,.6g} — {st.mode} "
                    f"({res}) (1 op-amp){warn}")
            else:                                     # pragma: no cover
                lines.append(f"    stage {i}: {type(st).__name__}")
        lines.append(f"    totals: {len(self.stages)} stages, "
                     f"{self.opamp_count} op-amps")
        return "\n".join(lines)


_ROOT_EPS = 2.2e-16   # float64 rounding floor of the identity leg


def _mult_aware_tol(m: int, base: float) -> float:
    """Root-extraction noise floor for *m*-fold roots.

    ``np.roots`` resolves an m-fold root only to ~eps^(1/m) no matter how
    exact the coefficients are (measured on band-stop prototypes, whose
    zeros are all n copies at ±jω0: 4e-6 for m=3, 6e-5 for m=4, 6e-4 for
    m=5).  30x margin over the worst measured case.  Multiplicities ≥ 8
    make coefficient→root extraction meaningless (tolerance ≥ 0.1) — the
    leg stands down (inf) and the coefficient-identity leg carries the
    check; it is the rigorous one (equal cross-multiplied polynomials =
    equal rational functions = equal pole/zero sets with multiplicities).
    """
    if m <= 1:
        return base
    t = 30.0 * _ROOT_EPS ** (1.0 / m)
    return t if t < 0.1 else float("inf")


def _max_multiplicity(roots) -> int:
    """Largest cluster of (near-)identical target roots — the multiplicity
    the root leg must tolerate.  Cluster tolerance 1e-4·scale: distinct
    features in real designs are separated by ≥ 1e-3 relative, exact
    repeats (band-stop's n copies at ±jω0) by 0."""
    r = np.sort_complex(np.asarray(roots, complex))
    if r.size == 0:
        return 1
    scale = max(1.0, float(np.abs(r).max()))
    best, run = 1, 1
    for i in range(1, r.size):
        if abs(r[i] - r[i - 1]) <= 1e-4 * scale:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


def _root_match_err(got: np.ndarray, want: np.ndarray) -> float:
    """Max over *want* roots of the nearest-*got* distance, normalized by
    the feature scale.  Nearest-neighbor (not sorted pairwise) so repeated
    roots cannot mispair."""
    want = np.asarray(want, complex)
    got = np.asarray(got, complex)
    if want.size == 0:
        return 0.0
    if got.size == 0:
        return float("inf")
    scale = max(1.0, float(np.abs(want).max()))
    return float(max(np.min(np.abs(got - t)) / scale for t in want))


# ---------------------------------------------------------------------------
# User-placed notches
# ---------------------------------------------------------------------------

def user_notch_pz(omega_z: float, q_notch: float = 10.0
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Pole and zero pairs of a user-placed notch section (roadmap #13).

    Zeros: ±j·ω_z — exact transmission zeros at the user's frequency.
    Poles: the hosting Sallen-Key pair at (ω_z, Q): 
    −ω_z/(2Q) ± j·ω_z·√(1 − 1/(4Q²)), requiring Q > 0.5 (the SK limit —
    below it the equal-R/equal-C section does not exist).  High Q keeps
    the poles close to the jω axis: a deep, narrow notch with minimal
    passband intrusion (the intrusion is the section's own pole ripple,
    quantified by the cascade verification against the extended target).
    """
    if not (omega_z > 0 and math.isfinite(omega_z)):
        raise ValueError(f"notch frequency must be positive and finite "
                         f"(got {omega_z} rad/s)")
    if not (q_notch > 0.5 and math.isfinite(q_notch)):
        raise ValueError(
            f"notch pole Q must be > 0.5 (Sallen-Key limit; got {q_notch})")
    sig = -omega_z / (2.0 * q_notch)
    wd = omega_z * math.sqrt(1.0 - 0.25 / q_notch**2)
    return (np.array([sig + 1j * wd, sig - 1j * wd]),
            np.array([1j * omega_z, -1j * omega_z]))


# ---------------------------------------------------------------------------
# The engine
# ---------------------------------------------------------------------------

def active_cascade(poles, zeros, gain: float, cap: float = 10e-9,
                   rf: float = 10e3, r_ref: float = 10e3,
                   *, stage_topology: str = "auto") -> ActiveCascade:
    """Exact active cascade for H(s) = gain·Z(s)/P(s).

    ``poles``/``zeros``: prototype pole/zero arrays (rad/s; any conjugate-
    closed LHP pole set, zeros on the jω axis or at the origin).  ``gain``:
    the prototype's s-domain gain.  ``cap``: the base stage capacitor
    (farads); ``rf``/``r_ref``: summer and gain-stage resistor anchors.
    ``stage_topology`` selects the 2nd-order stage architecture from
    :data:`ACTIVE_TOPOLOGIES`: ``"auto"`` (Sallen-Key + MFB BP),
    ``"mfb"`` (MFB LP/BP), ``"tow_thomas"`` (Tow-Thomas 3-OA biquad),
    ``"akerberg_mossberg"`` (Akerberg-Mossberg 3-OA biquad), or
    ``"state_variable"`` (universal 3-OA SVF supporting LP/BP/HP).

    Builds the stages by the structural assignment documented in the module
    docstring, solves the gain stage for the exact leading-coefficient
    ratio, and runs :meth:`ActiveCascade.verify` before returning — an
    unverified cascade never escapes this function.  Structural problems
    raise :class:`ActiveSynthesisError` with the reason.
    """
    if stage_topology not in ACTIVE_TOPOLOGIES:
        raise ValueError(
            f"unknown active stage_topology {stage_topology!r}; "
            f"choose from {ACTIVE_TOPOLOGIES}"
        )
    poles = np.atleast_1d(np.asarray(poles, dtype=complex))
    zeros = np.atleast_1d(np.asarray(zeros, dtype=complex))
    gain = float(gain)
    if poles.size == 0:
        raise ActiveSynthesisError("empty pole set — nothing to synthesize")
    if not np.all(np.isfinite(poles)):
        raise ActiveSynthesisError("pole set contains NaN or Inf — cannot synthesize")
    if zeros.size and not np.all(np.isfinite(zeros)):
        raise ActiveSynthesisError("zero set contains NaN or Inf — cannot synthesize")
    if not math.isfinite(gain) or gain == 0.0:
        raise ActiveSynthesisError(
            f"prototype gain {gain} must be finite and nonzero")
    if not (cap > 0 and math.isfinite(cap)):
        raise ValueError(f"cap must be positive and finite (got {cap})")

    # -- pole validation: conjugate-closed, strictly LHP --------------------
    p_scale = float(np.max(np.abs(poles)))
    if not (p_scale > 0.0 and math.isfinite(p_scale)):
        raise ActiveSynthesisError("degenerate zero-magnitude poles")
    p_coeff = np.poly(poles / p_scale)
    if float(np.abs(p_coeff.imag).max()) > 1e-8 * float(np.abs(p_coeff).max()):
        raise ActiveSynthesisError(
            "pole set is not conjugate-closed (the pole polynomial has "
            "imaginary coefficients) — a real-component cascade cannot "
            "reproduce it")
    if bool(np.any(poles.real >= 0.0)):
        bad = poles[poles.real >= 0.0]
        raise ActiveSynthesisError(
            f"pole(s) in the right half plane or on the jω axis "
            f"({', '.join(f'{b.real:.6g}{b.imag:+.6g}j' for b in bad)}) — "
            "unstable stages are not shippable")

    # -- zero classification -------------------------------------------------
    # Scale origin threshold by the smallest pole magnitude so a distant
    # user notch cannot misclassify a low-frequency zero as an origin zero.
    min_pole = float(np.min(np.abs(poles)))
    origin_tol = 1e-6 * min_pole
    if zeros.size:
        z_scale = max(float(np.max(np.abs(zeros))), 1.0)
        z_coeff = np.poly(zeros / z_scale)
        if float(np.abs(z_coeff.imag).max()) > 1e-8 * float(np.abs(z_coeff).max()):
            raise ActiveSynthesisError(
                "zero set is not conjugate-closed — a real-component "
                "cascade cannot reproduce it")
    origin = zeros[np.abs(zeros) <= origin_tol]
    axis = zeros[np.abs(zeros) > origin_tol]
    for z in axis:
        if abs(z.real) > 1e-6 * abs(z):
            raise ActiveSynthesisError(
                f"zero {z.real:.6g}{z.imag:+.6g}j is off the jω axis — "
                "complex zeros (quadruplets, e.g. asymmetrical or "
                "mapping-composed designs) need stage structures beyond "
                "SK/notch/MFB; that synthesis is roadmap, and we refuse "
                "rather than approximate it")
    # Tolerance-based conjugate pairing for jω-axis zeros
    wz: list[float] = []
    used_z = np.zeros(len(axis), dtype=bool)
    for i, zi in enumerate(axis):
        if used_z[i]:
            continue
        match = None
        for j in range(i + 1, len(axis)):
            if not used_z[j] and abs(axis[j] - np.conj(zi)) <= 1e-9 * max(1.0, abs(zi)):
                match = j
                break
        if match is None:
            raise ActiveSynthesisError(
                f"unpaired jω-axis zero {zi} — zeros must come in conjugate "
                "pairs for real-component stages")
        used_z[i] = used_z[match] = True
        wz.append(0.5 * (abs(zi.imag) + abs(axis[match].imag)))
    wz.sort()

    # -- pole classification --------------------------------------------------
    real_poles = sorted((float(p.real) for p in poles
                         if abs(p.imag) <= 1e-9 * max(1.0, abs(p))),
                        key=abs)
    pairs: list[tuple[complex, complex]] = []
    used = np.zeros(poles.size, dtype=bool)
    for i, p in enumerate(poles):
        if used[i] or abs(p.imag) <= 1e-9 * max(1.0, abs(p)):
            continue
        match = None
        for j in range(i + 1, poles.size):
            # tolerance, not exact equality: prototype conjugates can
            # differ by an ulp after denormalization
            if not used[j] and abs(poles[j] - np.conj(p)) \
                    <= 1e-9 * max(1.0, abs(p)):
                match = j
                break
        if match is None:
            raise ActiveSynthesisError(
                f"complex pole {p} has no conjugate in the set — refusing "
                "to pair it into a second-order section")
        used[i] = used[match] = True
        pairs.append((p, np.conj(p)))
    pairs.sort(key=lambda pr: abs(pr[0]))
    k0, kz, kr, kp = len(origin), len(wz), len(real_poles), len(pairs)

    # -- structural assignment -------------------------------------------------
    stages: list = []
    pair_i = 0
    n_hp1 = min(k0, kr)
    for j in range(n_hp1):
        stages.append(first_order_hp(abs(real_poles[j]), C=cap))
    k0_rem = k0 - n_hp1
    if kz > kp:
        extra = ""
        if kr > n_hp1:
            extra = (f"  The {kr - n_hp1} real pole(s) left over (a wide-band "
                     "mapping artifact) cannot host jω zero pairs: every "
                     "shipped zero-bearing stage (notch, Sallen-Key HP, MFB "
                     "BP) hangs its zeros on a *complex* pole pair.")
        raise ActiveSynthesisError(
            f"{kz} jω zero pairs but only {kp} complex pole pairs — a "
            "transmission zero needs a resonant (pole) section to hang "
            "from; refusing rather than dropping zeros." + extra)
    n_notch = min(kz, kp)
    # Pair each jω zero with its closest complex pole pair in log-frequency
    # (minimizing |log(w_z/w0)| keeps summer Rb/Ra ratios near 1, so user
    # notches at distant frequencies always pair with their own host poles).
    avail_pairs = list(range(kp))
    if n_notch > 0:
        from scipy.optimize import linear_sum_assignment
        w0_pairs = [pole_pair_to_omega0_q(pairs[idx][0])[0] for idx in avail_pairs]
        cost = np.array([[abs(math.log(wzi / w0j)) for w0j in w0_pairs]
                         for wzi in wz], dtype=float)
        row_ind, col_ind = linear_sum_assignment(cost)
        paired_cols = set(int(c) for c in col_ind)
        notch_stages: list[NotchSection] = []
        for r_i, c_i in zip(row_ind, col_ind):
            p, _c = pairs[int(c_i)]
            w0, q = pole_pair_to_omega0_q(p)
            try:
                notch_stages.append(notch_section(w0, q, wz[int(r_i)], cap=cap, rf=rf))
            except ValueError as e:
                raise ActiveSynthesisError(
                    f"notch stage {len(stages) + len(notch_stages) + 1} "
                    f"(poles w0 = {w0:.6g} rad/s, Q = {q:.4g}, "
                    f"zero ω_z = {wz[int(r_i)]:.6g} rad/s): {e}") from e
        # Ascending Q order within notch group for dynamic headroom
        notch_stages.sort(key=lambda s: (round(s.q, 9), s.zero_omega))
        stages.extend(notch_stages)
        rem_pairs = [pairs[idx] for idx in avail_pairs if idx not in paired_cols]
    else:
        rem_pairs = list(pairs)
    pair_i = 0
    kp_rem = len(rem_pairs)
    n_skhp = k0_rem // 2
    if n_skhp > kp_rem:
        raise ActiveSynthesisError(
            f"{k0_rem} leftover origin zeros need {n_skhp} Sallen-Key HP "
            f"sections but only {kp_rem} complex pole pairs remain — "
            "structural mismatch, refusing")
    def _make_svf(w0_s: float, q_s: float, out_kind: str) -> BiquadStage:
        r_int = 1.0 / (w0_s * cap)
        rf_sv = min(10e3, max(1e3, 1e6 / max(q_s, 1.0)))
        return BiquadStage(
            svf(w0_s, q_s, gain=1.0, Rint=r_int, Cint=cap, Rf=rf_sv),
            out_kind,
        )

    hp_stages: list = []
    for _ in range(n_skhp):
        p, _c = rem_pairs[pair_i]
        w0, q = pole_pair_to_omega0_q(p)
        try:
            if stage_topology == "state_variable":
                hp_stages.append(_make_svf(w0, q, "hp"))
            else:
                hp_stages.append(sallen_key_hp(w0, q, C=cap))
        except ValueError as e:
            raise ActiveSynthesisError(
                f"HP stage {len(stages) + len(hp_stages) + 1}: {e}") from e
        pair_i += 1
    hp_stages.sort(key=lambda s: (round(s.q, 9), s.omega0))
    stages.extend(hp_stages)
    if k0_rem % 2 == 1:
        if kp_rem - n_skhp < 1:
            raise ActiveSynthesisError(
                "odd leftover origin zero has no complex pole pair left to "
                "host its band-pass section — structural mismatch, refusing")
        p, _c = rem_pairs[pair_i]
        w0, q = pole_pair_to_omega0_q(p)
        try:
            if stage_topology == "tow_thomas":
                r_fb = max(1e3, min(100e3, 1.0 / (w0 * cap)))
                stages.append(BiquadStage(
                    tow_thomas(w0, q, bp_gain=q, lp_gain=1.0, cap=cap, r_fb=r_fb),
                    "bp",
                ))
            elif stage_topology == "akerberg_mossberg":
                stages.append(BiquadStage(
                    akerberg_mossberg(w0, q, bp_gain=q, lp_gain=1.0, cap=cap),
                    "bp",
                ))
            elif stage_topology == "state_variable":
                stages.append(_make_svf(w0, q, "bp"))
            else:
                # The MFB's centre gain is a *free* parameter (the closing gain
                # stage re-balances the identity), so solve for one that keeps R2
                # positive:  1/R2 = w0^2·R3·C^2 - 1/R1 > 0  <=>  gain < 2·Q^2.
                # min(1, 0.9·Q^2) is feasible for every Q > 0.
                g_mfb = min(1.0, 0.9 * q * q)
                st = mfb_bp(w0, q, g_mfb, C=cap)
                for name, v in (("R1", st.R1), ("R2", st.R2), ("R3", st.R3)):
                    if not (_R_MIN <= v <= _R_MAX):
                        raise ActiveSynthesisError(
                            f"MFB BP stage {len(stages) + 1} (w0 = {w0:.6g} rad/s, "
                            f"Q = {q:.4g}): {name} = {v:.6g} Ω outside the sane "
                            f"range [{_R_MIN:g}, {_R_MAX:g}] at cap = {cap:g} F — "
                            "refused rather than shipped with absurd resistors; "
                            "try a different --cap")
                stages.append(st)
        except ActiveSynthesisError:
            raise
        except ValueError as e:
            raise ActiveSynthesisError(
                f"BP stage {len(stages) + 1}: {e}") from e
        pair_i += 1
    lp_stages: list = []
    while pair_i < kp_rem:
        p, _c = rem_pairs[pair_i]
        w0, q = pole_pair_to_omega0_q(p)
        try:
            if stage_topology == "mfb":
                lp_stages.append(mfb_lp(w0, q, gain=1.0, C1=cap))
            elif stage_topology == "tow_thomas":
                r_fb = max(1e3, min(100e3, 1.0 / (w0 * cap)))
                lp_stages.append(BiquadStage(
                    tow_thomas(w0, q, bp_gain=q, lp_gain=1.0, cap=cap, r_fb=r_fb),
                    "lp",
                ))
            elif stage_topology == "akerberg_mossberg":
                lp_stages.append(BiquadStage(
                    akerberg_mossberg(w0, q, bp_gain=q, lp_gain=1.0, cap=cap),
                    "lp",
                ))
            elif stage_topology == "state_variable":
                lp_stages.append(_make_svf(w0, q, "lp"))
            else:
                lp_stages.append(sallen_key_lp(w0, q, C=cap))
        except ValueError as e:
            raise ActiveSynthesisError(
                f"LP stage {len(stages) + len(lp_stages) + 1}: {e}") from e
        pair_i += 1
    # Place lower-Q LP sections ahead of higher-Q sections to preserve dynamic headroom
    lp_stages.sort(key=lambda s: (round(s.q, 9), s.omega0))
    stages.extend(lp_stages)
    for j in range(n_hp1, kr):
        stages.append(first_order_rc(abs(real_poles[j]), C=cap))

    # -- gain stage: exact leading-coefficient balance -------------------------
    lc_num = 1.0
    lc_den = 1.0
    for st in stages:
        n, d = _stage_poly(st)
        lc_num *= float(n[0])
        lc_den *= float(d[0])
    g = gain * lc_den / lc_num
    stages.append(gain_stage(g, r_ref=r_ref))

    cascade = ActiveCascade(
        stages=stages, poles=poles, zeros=zeros,
        gain=gain, cap=cap, stage_topology=stage_topology,
    )
    cascade.verify()          # never ship unverified
    return cascade
