"""Exact LC-ladder transformations (Norton, star-delta, splitting, scaling).

Classical network transformations from the ladder-synthesis literature
(Zverev, *Handbook of Filter Synthesis*, ch. 10; Crawford, *Filters and
Immittance Networks* — Norton, star-delta π↔T, impedance scaling, source-
resistance scaling, and element splitting).  Every
transformation shipped here is an *exact circuit identity*: the transformed
ladder reproduces the original S-parameters to machine precision (the test
suite re-analyzes both networks through the ABCD engine and asserts it), or
raises rather than shipping an unrealizable element.

Transformations
---------------

``norton_transform``
    Norton's ideal-transformer equivalence (Zverev §10.4).  A pure series
    arm of impedance ``Z`` at position *k* is replaced by a π of three like
    reactances and everything to the right has its impedance scaled by n²::

        Z_A =  n·Z /(n−1)      shunt, source side of the arm
        Z_B =  n·Z             series replacement
        Z_C = −n²·Z /(n−1)     shunt, load side of the arm

    For n > 1 the load-side branch ``Z_C`` is *negative* and must be absorbed
    into the adjacent load-side shunt reactance (parallel combination at the
    same node — an exact identity, not an approximation: capacitances add,
    parallel inductances combine as ``1/L = 1/L₁ + 1/L₂``); for n < 1 the
    source-side branch ``Z_A`` is the negative one.  Absorption happens
    automatically when a same-family shunt neighbour exists (lossless) and
    the combined value stays positive; otherwise the transform raises
    because the negative element cannot be absorbed into a realizable shunt.

    **Theorem (exact, any left/right networks).**  With ``M = [[A, B], [C, D]]``
    the ABCD cascade of the original ladder and ``M'`` that of the transformed
    ladder::

        A' = A/n,   B' = n·B,   C' = C/n,   D' = n·D,   R_L' = n²·R_L

    then ``Z_in' = (A'R_L' + B')/(C'R_L' + D') = Z_in`` — so **S11 is
    pointwise identical** — and ``H' = n·H``, hence
    ``S21' = 2·sqrt(R_S/R_L')·H' = S21``: **transmission and transducer gain
    are pointwise identical**, while the load voltage scales by exactly n
    (delivered power unchanged).  Proof sketch: the π of ``(Z_A, nZ, Z_C)``
    has ABCD ``[[1/n, nZ], [0, n]] = diag(1/n, n)·[[1, n²Z], [0, 1]]`` —
    the off-diagonal entry cancels identically, ``Y_A(1 + nZ·Y_C) + Y_C = 0``
    — and scaling the right-hand network by n² conjugates its ABCD by
    ``diag(n, 1/n)``; multiplying out gives the entrywise rescaling above.

    Uses (Zverev §10.4): give a filter an unequal source or load
    resistance without redesigning it, equalize element values, and set the
    source resistance of a zigzag bandpass.  ``side="source"`` mirrors the
    operation (reverse → transform → reverse): ``R_S' = n²·R_S``, the
    *left*-hand network scales by n², S21/S22 stay identical and ``H' = H/n``
    (source-resistance scaling).

``pi_to_t`` / ``t_to_pi``
    Star-delta (Zverev §10.2) for three *like* reactances forming a π
    (shunt–series–shunt) or a T (series–shunt–series).  With delta arms
    ``Z_12, Z_1g, Z_2g`` and star arms ``Z_l, Z_g, Z_r`` (l = source-side
    terminal, r = load-side terminal, g = ground)::

        star → delta:  Z_12 = Z_l + Z_r + Z_l·Z_r/Z_g   (and cyclic)
        delta → star:  Z_l  = Z_12·Z_1g / (Z_12 + Z_1g + Z_2g)

    For inductors (Z = sL, degree-1 homogeneous) the s cancels and the same
    algebraic form holds in henries; for capacitors (Z = 1/sC, degree −1)
    the roles invert::

        L:  L_12 = L_l + L_r + L_l·L_r/L_g
            L_l  = L_12·L_1g / (L_12 + L_1g + L_2g)
        C:  C_12 = C_l·C_r / (C_l + C_r + C_g)
            C_l  = (C_12·C_1g + C_12·C_2g + C_1g·C_2g) / C_2g

    All three arms must be lossless (``r_series = 0``): with coil resistance
    the equivalent arms are rational in s and leave the pure-reactance ladder
    model, so a lossy window raises instead.

``split_element``
    Replace one arm by *count* identical arms sharing its immittance (m
    series arms of Z/m, or m parallel shunt arms of Y/m): series L →
    m×(L/m, R_s/m); series C → m×(m·C); shunt C → m×(C/m); shunt L →
    m×(m·L, m·R_s); series parallel-tank ``LpCp_series`` → m×(L/m || m·C);
    shunt series-trap ``LsCs_shunt`` → m×(m·L + C/m).  Exact identity through
    the cascade — S-parameters and tank notch frequencies come out identical
    to machine precision (even with finite Q, DCR, SRF, and ESL).

``scale_impedance``
    Every impedance (L·k, C/k, R_s·k, R_S·k, R_L·k; composites scale their
    L up and C down) — all S-parameters invariant, cutoff unchanged.

``scale_frequency``
    Every L and C divided by k — the whole response moves up by k:
    ``S_new(k·f) = S_old(f)``, resistances unchanged, cutoff/band ×k.

Deliberately *not* here (open, see docs/FEATURE_PLAN.md): Kuroda and
Richards transforms — both need distributed transmission-line resonators /
90° segments, outside the lumped chain model; balanced (differential)
derivations — no balanced-circuit model yet.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .lc import LCElement, LCLadder

__all__ = [
    "NortonTransform",
    "norton_transform",
    "pi_to_t",
    "t_to_pi",
    "split_element",
    "scale_impedance",
    "scale_frequency",
]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _check_index(ladder: LCLadder, index: int, what: str) -> int:
    """Validate *index* against the ladder length; return it as ``int``."""
    if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
        raise ValueError(f"{what}: index must be an integer, got {index!r}")
    index = int(index)
    if not 0 <= index < len(ladder.elements):
        raise ValueError(
            f"{what}: index {index} out of range for a ladder with "
            f"{len(ladder.elements)} elements")
    return index


def _scaled_element(el: LCElement, k: float) -> LCElement:
    """One element with every impedance multiplied by *k* (k > 0).

    Inductors and composite L-parts scale up, capacitors down, coil/cap
    resistances and ESL scale up; Q factors and SRF are invariant; the
    L/C ratio (resonant frequency) of a composite is preserved.
    """
    if el.kind.startswith("L"):
        return LCElement(
            el.kind,
            el.value * k,
            el.r_series * k,
            el.value2 / k if el.value2 else 0.0,
            r_esr=el.r_esr * k,
            q_coil=el.q_coil,
            q_cap=el.q_cap,
            q_freq_dependent=el.q_freq_dependent,
            dcr_ohm=el.dcr_ohm * k,
            srf_hz=el.srf_hz,
            esl_h=el.esl_h * k,
        )
    return LCElement(
        el.kind,
        el.value / k,
        el.r_series * k,
        el.value2 / k if el.value2 else 0.0,
        r_esr=el.r_esr * k,
        q_coil=el.q_coil,
        q_cap=el.q_cap,
        q_freq_dependent=el.q_freq_dependent,
        dcr_ohm=el.dcr_ohm * k,
        srf_hz=el.srf_hz,
        esl_h=el.esl_h * k,
    )


def _family(el: LCElement) -> str:
    """'L' or 'C' for a pure reactance kind; '' for composites."""
    if el.kind in ("L_series", "L_shunt"):
        return "L"
    if el.kind in ("C_series", "C_shunt"):
        return "C"
    return ""


def _absorb_shunt(kind: str, neighbour: LCElement, branch: float,
                  what: str) -> float:
    """Parallel-combine a shunt-reactance neighbour with a π branch value.

    Capacitances add directly; parallel *inductances* combine as
    ``1/L = 1/L1 + 1/L2`` (admittances add — simple value addition would be
    wrong for the L family).  A lossy neighbour (``r_series ≠ 0``) cannot
    absorb a lossless branch within the series-R-L element model, a singular
    combination (``L1 + L2 = 0`` — the branch admittance exactly cancels the
    neighbour's, an open circuit at every frequency) cannot be represented,
    and a non-positive result is not realizable; all three raise.
    """
    if kind == "C_shunt":
        return neighbour.value + branch
    if neighbour.r_series != 0.0:
        raise ValueError(
            f"{what}: cannot absorb the π branch into a lossy {kind} "
            f"(r_series = {neighbour.r_series:g} Ω) — the parallel "
            "combination leaves the series-R-L element model.")
    denom = neighbour.value + branch
    if denom == 0.0:
        raise ValueError(
            f"{what}: the π branch admittance exactly cancels the "
            "neighbour's (open circuit at every frequency) — the chain "
            "model cannot represent it.")
    return neighbour.value * branch / denom


# ---------------------------------------------------------------------------
# Norton transformation
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NortonTransform:
    """Result of :func:`norton_transform`.

    ``ladder`` is the transformed ladder; ``ca``/``cb``/``cc`` are the *raw*
    π branch values (farads or henries, before absorption — ``cc`` is
    negative for n > 1, ``ca`` for n < 1); ``absorbed_ca``/``absorbed_cc``
    say whether each shunt branch was folded into a same-family shunt
    neighbour (exact parallel addition) or added as a new element.  For
    ``side="source"`` the scaling and branch placement are mirrored: the
    π's ``ca`` branch ends up on the load side of the transformed arm in
    the original orientation.
    """

    ladder: LCLadder
    ca: float
    cb: float
    cc: float
    absorbed_ca: bool
    absorbed_cc: bool


def _norton_load_side(lad: LCLadder, index: int, n: float):
    """Norton transform at a series arm, scaling the *right*-hand side."""
    els = list(lad.elements)
    el = els[index]
    if el.value <= 0.0:
        raise ValueError(
            f"norton_transform: element {index} has value {el.value:g} ≤ 0 — "
            "the π branch formulas assume a positive pure reactance.")
    if el.kind == "C_series":
        ca = el.value * (n - 1.0) / n
        cb = el.value / n
        cc = el.value * (1.0 - n) / (n * n)
        shunt_kind = "C_shunt"
    elif el.kind == "L_series":
        ca = el.value * n / (n - 1.0)
        cb = el.value * n
        cc = el.value * n * n / (1.0 - n)
        shunt_kind = "L_shunt"
    else:
        raise ValueError(
            f"norton_transform: element {index} is {el.kind!r}; the Norton "
            "transform applies to pure series arms (L_series / C_series). "
            "Resonant composites have frequency-dependent impedance and "
            "coil resistance (r_series ≠ 0) does not fold into fixed π "
            "branches — both are refused rather than approximated.")
    if el.r_series != 0.0:
        raise ValueError(
            f"norton_transform: element {index} carries r_series = "
            f"{el.r_series:g} Ω; the π branches assume a pure reactance "
            "(a resistive arm would need a lossy shunt equivalent outside "
            "the ladder model) — refused, not approximated.")

    is_c = el.kind == "C_series"

    def _branch_kw(z_scale: float) -> dict:
        """Preserve and impedance-scale Q/parasitics for a Norton π branch α·Z0."""
        sc = abs(float(z_scale))
        if is_c:
            return dict(
                r_esr=el.r_esr * sc,
                q_cap=el.q_cap,
                q_freq_dependent=el.q_freq_dependent,
                esl_h=el.esl_h * sc,
            )
        return dict(
            q_coil=el.q_coil,
            q_freq_dependent=el.q_freq_dependent,
            dcr_ohm=el.dcr_ohm * sc,
            srf_hz=el.srf_hz,
        )

    k = n * n
    left = els[:index]
    right = [_scaled_element(e, k) for e in els[index + 1:]]

    # Source-side branch: scan the entire contiguous shunt run at the left node
    # (parallel shunt elements at the same node commute — critical for bandpass
    # ladders whose shunt resonators appear as [L_shunt, C_shunt]).
    absorbed_ca = False
    left_match = -1
    for idx_l in range(len(left) - 1, -1, -1):
        if not left[idx_l].kind.endswith("_shunt"):
            break
        if left[idx_l].kind == shunt_kind:
            left_match = idx_l
            break
    if left_match >= 0:
        total = _absorb_shunt(shunt_kind, left[left_match], ca, "norton_transform")
        if total <= 0.0:
            raise ValueError(
                f"norton_transform: absorbing the source-side branch "
                f"CA = {ca:.6g} into the neighbouring {shunt_kind} "
                f"({left[left_match].value:.6g}) would give {total:.6g} ≤ 0 — the "
                "transformation is not realizable at this ratio.")
        nb = left[left_match]
        left[left_match] = LCElement(
            shunt_kind, total, nb.r_series,
            r_esr=nb.r_esr, q_coil=nb.q_coil, q_cap=nb.q_cap,
            q_freq_dependent=nb.q_freq_dependent,
            dcr_ohm=nb.dcr_ohm, srf_hz=nb.srf_hz, esl_h=nb.esl_h,
        )
        absorbed_ca = True
    else:
        if ca <= 0.0:
            raise ValueError(
                f"norton_transform: the source-side branch CA = {ca:.6g} is "
                f"negative (ratio {n:g}) and no same-family shunt neighbour "
                f"exists to absorb it — not realizable; choose another "
                "ratio, transform position, or neighbour element.")
        left.append(LCElement(shunt_kind, ca, **_branch_kw(n / (n - 1.0))))

    # Load-side branch: scan the entire contiguous shunt run at the right node.
    absorbed_cc = False
    right_match = -1
    for idx_r in range(len(right)):
        if not right[idx_r].kind.endswith("_shunt"):
            break
        if right[idx_r].kind == shunt_kind:
            right_match = idx_r
            break
    if right_match >= 0:
        total = _absorb_shunt(shunt_kind, right[right_match], cc, "norton_transform")
        if total <= 0.0:
            raise ValueError(
                f"norton_transform: absorbing the load-side branch "
                f"CC = {cc:.6g} into the neighbouring {shunt_kind} "
                f"({right[right_match].value:.6g}, scaled by n² = {k:g}) would give "
                f"{total:.6g} ≤ 0 — the transformation is not realizable "
                "at this ratio.")
        nb = right[right_match]
        right[right_match] = LCElement(
            shunt_kind, total, nb.r_series,
            r_esr=nb.r_esr, q_coil=nb.q_coil, q_cap=nb.q_cap,
            q_freq_dependent=nb.q_freq_dependent,
            dcr_ohm=nb.dcr_ohm, srf_hz=nb.srf_hz, esl_h=nb.esl_h,
        )
        absorbed_cc = True
    else:
        if cc <= 0.0:
            raise ValueError(
                f"norton_transform: the load-side branch CC = {cc:.6g} is "
                f"negative (ratio {n:g}) and no same-family shunt neighbour "
                f"exists to absorb it — not realizable; choose another "
                "ratio, transform position, or neighbour element.")
        right.insert(0, LCElement(shunt_kind, cc, **_branch_kw(n * n / (1.0 - n))))

    new_els = left + [LCElement(el.kind, cb, **_branch_kw(n))] + right
    new_lad = LCLadder(new_els, lad.r_source, lad.r_load * k,
                       lad.cutoff_hz, lad.order, lad.response, lad.band,
                       balanced=lad.balanced, approx=lad.approx)
    return new_lad, ca, cb, cc, absorbed_ca, absorbed_cc


def norton_transform(ladder: LCLadder, index: int, ratio: float, *,
                     side: str = "load") -> NortonTransform:
    """Norton transformation at the series arm *index* with ratio *n*.

    ``side="load"`` (default) scales the network to the *right* of the arm
    and ``r_load`` by n² — the reflection/gain response is preserved with
    the new load resistance (Zverev §10.4 impedance transformation).
    ``side="source"`` mirrors it: the network to the *left* and ``r_source``
    scale by n² (source-resistance scaling).  See the module
    docstring for the exactness theorem and the branch formulas.
    """
    if isinstance(ratio, bool) or not isinstance(ratio, (int, float, np.floating, np.integer)):
        raise ValueError(f"norton_transform: ratio must be a number, got {ratio!r}")
    n = float(ratio)
    if not np.isfinite(n) or n <= 0.0:
        raise ValueError(f"norton_transform: ratio must be positive and "
                         f"finite, got {ratio!r}")
    if n == 1.0:
        raise ValueError(
            "norton_transform: ratio n = 1 is the identity — the π branch "
            "Z_A = n·Z/(n−1) diverges; pick n ≠ 1.")
    if side not in ("load", "source"):
        raise ValueError(f"norton_transform: side must be 'load' or 'source', "
                         f"got {side!r}")

    index = _check_index(ladder, index, "norton_transform")

    if side == "load":
        new_lad, ca, cb, cc, a_ca, a_cc = _norton_load_side(ladder, index, n)
        return NortonTransform(new_lad, ca, cb, cc, a_ca, a_cc)

    # side == "source": reverse → transform at the mirrored index → reverse.
    rev = LCLadder(list(reversed(ladder.elements)),
                   ladder.r_load, ladder.r_source,
                   ladder.cutoff_hz, ladder.order, ladder.response,
                   ladder.band, balanced=ladder.balanced, approx=ladder.approx)
    rev_lad, ca, cb, cc, a_ca, a_cc = _norton_load_side(
        rev, len(ladder.elements) - 1 - index, n)
    new_lad = LCLadder(list(reversed(rev_lad.elements)),
                       rev_lad.r_load, rev_lad.r_source,
                       rev_lad.cutoff_hz, rev_lad.order, rev_lad.response,
                       rev_lad.band, balanced=ladder.balanced, approx=ladder.approx)
    return NortonTransform(new_lad, ca, cb, cc, a_ca, a_cc)


# ---------------------------------------------------------------------------
# star-delta  (π <-> T, three like reactances)
# ---------------------------------------------------------------------------

def _check_star_window(ladder: LCLadder, index: int,
                       positions: tuple[str, str, str], what: str):
    """Validate a 3-element window: arms at *positions* (each "series" or
    "shunt"), all of one family, all lossless.

    Returns ``(family, v0, v1, v2)`` — the family letter and the three
    element values in window order.
    """
    if not 0 <= index <= len(ladder.elements) - 3:
        raise ValueError(
            f"{what}: need three consecutive elements starting at *index*; "
            f"ladder has {len(ladder.elements)} elements, index {index} "
            "leaves fewer than three.")
    win = ladder.elements[index:index + 3]
    kinds = tuple(e.kind for e in win)
    for kind, pos in zip(kinds, positions):
        if not kind.endswith("_" + pos):
            raise ValueError(
                f"{what}: window at {index} is {kinds}, expected one family "
                f"in the series/shunt pattern {positions}.")
    families = {_family(e) for e in win}
    if len(families) != 1 or "" in families:
        raise ValueError(
            f"{what}: window at {index} is {kinds} — star-delta needs three "
            "reactances of the *same* family (all L or all C), resonant "
            "composites are refused.")
    if any(e.value <= 0.0 for e in win):
        raise ValueError(
            f"{what}: window at {index} contains a non-positive element "
            "value — star-delta assumes positive reactances.")
    if any(e.r_series != 0.0 for e in win):
        raise ValueError(
            f"{what}: star-delta with lossy arms (r_series ≠ 0) yields "
            "rational-in-s equivalents outside the pure-reactance ladder "
            "model — refused, not approximated.")
    family = families.pop()
    return family, win[0].value, win[1].value, win[2].value


def pi_to_t(ladder: LCLadder, index: int) -> LCLadder:
    """π (shunt–series–shunt) → T (series–shunt–series) at *index*.

    Exact star-delta for three like lossless reactances; the ladder's
    terminations, order and cutoff are unchanged.
    """
    index = _check_index(ladder, index, "pi_to_t")
    family, a, b, c = _check_star_window(
        ladder, index, ("shunt", "series", "shunt"), "pi_to_t")
    if family == "L":
        tot = a + b + c
        l_val = a * b / tot
        g_val = a * c / tot
        r_val = b * c / tot
    else:
        ssum = a * b + b * c + a * c
        l_val = ssum / c
        g_val = ssum / b
        r_val = ssum / a
    win = ladder.elements[index:index + 3]
    q_kw = (
        dict(q_coil=win[0].q_coil, q_freq_dependent=win[0].q_freq_dependent,
             dcr_ohm=win[0].dcr_ohm, srf_hz=win[0].srf_hz)
        if family == "L"
        else dict(q_cap=win[0].q_cap, q_freq_dependent=win[0].q_freq_dependent,
                  r_esr=win[0].r_esr, esl_h=win[0].esl_h)
    )
    new_els = (ladder.elements[:index]
               + [LCElement(f"{family}_series", l_val, **q_kw),
                  LCElement(f"{family}_shunt", g_val, **q_kw),
                  LCElement(f"{family}_series", r_val, **q_kw)]
               + ladder.elements[index + 3:])
    return LCLadder(new_els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    ladder.band, balanced=ladder.balanced, approx=ladder.approx)


def t_to_pi(ladder: LCLadder, index: int) -> LCLadder:
    """T (series–shunt–series) → π (shunt–series–shunt) at *index*.

    Exact inverse of :func:`pi_to_t` for three like lossless reactances.
    """
    index = _check_index(ladder, index, "t_to_pi")
    family, l_val, g_val, r_val = _check_star_window(
        ladder, index, ("series", "shunt", "series"), "t_to_pi")
    if family == "L":
        a_val = l_val + g_val + l_val * g_val / r_val
        b_val = l_val + r_val + l_val * r_val / g_val
        c_val = r_val + g_val + r_val * g_val / l_val
    else:
        tot = l_val + g_val + r_val
        a_val = l_val * g_val / tot
        b_val = l_val * r_val / tot
        c_val = r_val * g_val / tot
    win = ladder.elements[index:index + 3]
    q_kw = (
        dict(q_coil=win[0].q_coil, q_freq_dependent=win[0].q_freq_dependent,
             dcr_ohm=win[0].dcr_ohm, srf_hz=win[0].srf_hz)
        if family == "L"
        else dict(q_cap=win[0].q_cap, q_freq_dependent=win[0].q_freq_dependent,
                  r_esr=win[0].r_esr, esl_h=win[0].esl_h)
    )
    new_els = (ladder.elements[:index]
               + [LCElement(f"{family}_shunt", a_val, **q_kw),
                  LCElement(f"{family}_series", b_val, **q_kw),
                  LCElement(f"{family}_shunt", c_val, **q_kw)]
               + ladder.elements[index + 3:])
    return LCLadder(new_els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    ladder.band, balanced=ladder.balanced, approx=ladder.approx)


# ---------------------------------------------------------------------------
# element splitting and scaling
# ---------------------------------------------------------------------------

def split_element(ladder: LCLadder, index: int, count: int) -> LCLadder:
    """Replace the arm at *index* by *count* identical arms sharing its
    immittance (series: each carries Z/count; shunt: each carries Y/count in
    parallel).  Supports pure reactances (``L_series``, ``C_series``,
    ``L_shunt``, ``C_shunt``) as well as resonant LC tanks (``LpCp_series`` →
    *count* series sub-tanks ``(L/count || count·C)``; ``LsCs_shunt`` →
    *count* parallel shunt traps ``(count·L + C/count)``).  Exact identity —
    S-parameters and resonant frequencies match to machine precision.
    """
    index = _check_index(ladder, index, "split_element")
    if isinstance(count, bool) or not isinstance(count, (int, np.integer)):
        raise ValueError(f"split_element: count must be an integer, got {count!r}")
    count = int(count)
    if count < 1:
        raise ValueError(f"split_element: count must be >= 1, got {count}")

    el = ladder.elements[index]
    if el.value <= 0.0:
        raise ValueError(
            f"split_element: element {index} has value {el.value:g} ≤ 0 — "
            "splitting assumes a positive reactance.")
    m = float(count)
    if el.kind == "L_series":
        copies = [
            LCElement(
                "L_series", el.value / m, el.r_series / m,
                q_coil=el.q_coil, q_freq_dependent=el.q_freq_dependent,
                dcr_ohm=el.dcr_ohm / m, srf_hz=el.srf_hz,
            )
            for _ in range(count)
        ]
    elif el.kind == "C_series":
        copies = [
            LCElement(
                "C_series", el.value * m,
                r_esr=el.r_esr / m, q_cap=el.q_cap,
                q_freq_dependent=el.q_freq_dependent, esl_h=el.esl_h / m,
            )
            for _ in range(count)
        ]
    elif el.kind == "C_shunt":
        copies = [
            LCElement(
                "C_shunt", el.value / m,
                r_esr=el.r_esr * m, q_cap=el.q_cap,
                q_freq_dependent=el.q_freq_dependent, esl_h=el.esl_h * m,
            )
            for _ in range(count)
        ]
    elif el.kind == "L_shunt":
        copies = [
            LCElement(
                "L_shunt", el.value * m, el.r_series * m,
                q_coil=el.q_coil, q_freq_dependent=el.q_freq_dependent,
                dcr_ohm=el.dcr_ohm * m, srf_hz=el.srf_hz,
            )
            for _ in range(count)
        ]
    elif el.kind == "LpCp_series":
        if el.value2 <= 0.0:
            raise ValueError(
                f"split_element: element {index} ({el.kind}) has value2 = "
                f"{el.value2:g} ≤ 0 — splitting requires positive tank C."
            )
        copies = [
            LCElement(
                "LpCp_series", el.value / m, el.r_series / m, el.value2 * m,
                r_esr=el.r_esr / m, q_coil=el.q_coil, q_cap=el.q_cap,
                q_freq_dependent=el.q_freq_dependent,
                dcr_ohm=el.dcr_ohm / m, srf_hz=el.srf_hz, esl_h=el.esl_h / m,
            )
            for _ in range(count)
        ]
    elif el.kind == "LsCs_shunt":
        if el.value2 <= 0.0:
            raise ValueError(
                f"split_element: element {index} ({el.kind}) has value2 = "
                f"{el.value2:g} ≤ 0 — splitting requires positive trap C."
            )
        copies = [
            LCElement(
                "LsCs_shunt", el.value * m, el.r_series * m, el.value2 / m,
                r_esr=el.r_esr * m, q_coil=el.q_coil, q_cap=el.q_cap,
                q_freq_dependent=el.q_freq_dependent,
                dcr_ohm=el.dcr_ohm * m, srf_hz=el.srf_hz, esl_h=el.esl_h * m,
            )
            for _ in range(count)
        ]
    else:
        raise ValueError(
            f"split_element: cannot split unknown element kind {el.kind!r}."
        )

    new_els = ladder.elements[:index] + copies + ladder.elements[index + 1:]
    return LCLadder(new_els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    ladder.band, balanced=ladder.balanced, approx=ladder.approx)


def scale_impedance(ladder: LCLadder, k: float) -> LCLadder:
    """Scale every impedance by *k* > 0 (L·k, C/k, R_s·k, R_S·k, R_L·k).

    All S-parameters are invariant at the same frequencies; cutoff and band
    are unchanged.  Composite resonators keep their resonant frequency (L up,
    C down by the same factor).
    """
    if isinstance(k, bool) or not isinstance(k, (int, float, np.floating, np.integer)):
        raise ValueError(f"scale_impedance: k must be a number, got {k!r}")
    kf = float(k)
    if not np.isfinite(kf) or kf <= 0.0:
        raise ValueError(f"scale_impedance: k must be positive and finite, "
                         f"got {k!r}")
    new_els = [_scaled_element(e, kf) for e in ladder.elements]
    return LCLadder(new_els, ladder.r_source * kf, ladder.r_load * kf,
                    ladder.cutoff_hz, ladder.order, ladder.response,
                    ladder.band, balanced=ladder.balanced, approx=ladder.approx)


def scale_frequency(ladder: LCLadder, k: float) -> LCLadder:
    """Scale the whole response up by *k* > 0: every L and C is divided by
    *k* (resistances unchanged), so ``S_new(k·f) = S_old(f)``; cutoff and
    band edges multiply by *k*.
    """
    if isinstance(k, bool) or not isinstance(k, (int, float, np.floating, np.integer)):
        raise ValueError(f"scale_frequency: k must be a number, got {k!r}")
    kf = float(k)
    if not np.isfinite(kf) or kf <= 0.0:
        raise ValueError(f"scale_frequency: k must be positive and finite, "
                         f"got {k!r}")
    new_els = [
        LCElement(
            e.kind,
            e.value / kf,
            e.r_series,
            e.value2 / kf if e.value2 else 0.0,
            r_esr=e.r_esr,
            q_coil=e.q_coil,
            q_cap=e.q_cap,
            q_freq_dependent=e.q_freq_dependent,
            dcr_ohm=e.dcr_ohm,
            srf_hz=(e.srf_hz * kf if e.srf_hz is not None else None),
            esl_h=e.esl_h / kf,
        )
        for e in ladder.elements
    ]
    band = ((ladder.band[0] * kf, ladder.band[1] * kf)
            if ladder.band is not None else None)
    return LCLadder(new_els, ladder.r_source, ladder.r_load,
                    ladder.cutoff_hz * kf, ladder.order, ladder.response,
                    band, balanced=ladder.balanced, approx=ladder.approx)
