"""Elliptic / Chebyshev-II LC ladder synthesis — the realizability theorem.

Status
------
**Not realizable as a chain of single L/C arms (order >= 2).**  This module
records the proof, exposes the transmission-zero structure that blocks it, and
returns an honest refusal instead of a guessed ladder.  Nothing here is a stub
waiting to be filled with unverified formulas — the obstruction is a theorem,
and the constructive route (resonant arms) is scoped separately in
``docs/FEATURE_PLAN.md``.

Theorem (no pure-chain realization of a stopband-zero lowpass/highpass)
-----------------------------------------------------------------------
Take a doubly-terminated lossless 2-port built as an LC *chain*: every series
arm a single reactance and every shunt arm a single reactance — the topology
behind FilterLab's Butterworth and Chebyshev-I ladders.  Write its cascade
transmission matrix as ``[[A, B], [C, D]]``.  A chain element contributes

    series L:  Z = s L        series C:  Z = 1/(s C)
    shunt  C:  Y = s C        shunt  L:  Y = 1/(s L)

so every entry of the cascade is a Laurent polynomial in ``s`` whose only
finite pole is at ``s = 0`` (from the ``1/(sC)``, ``1/(sL)`` terms).  With
``V_th = V_out * Xi`` and

.. math::

    \\Xi(s) = (A + R_S\\,C) + (B + R_S\\,D)/R_L ,

``Xi`` is therefore a rational function whose only possible poles sit at
``s = 0`` and ``s = \\infty``.  The voltage transfer is ``V_out/V_th = 1/Xi``
and for the matched case ``S21 = 2/Xi`` (in general ``S21 = 2 R_L/(N+M)`` with
``Z_in = N/M``).  Consequently

    S21(j w) = 0   <=>   Xi(j w) -> infinity   <=>   w = 0  or  w = infinity.

A chain has *no transmission zero at any finite, nonzero frequency*: the only
places the signal can be fully blocked are the two ends of the spectrum.
(Equivalently, ``N + M`` is a polynomial with no ``jw``-axis root — an axis
root would make ``|S21|`` unbounded, violating passivity — so ``|S21|^2 =
4 R_L^2/|N+M|^2`` never vanishes at finite ``w``.)

The elliptic (Cauer) and Chebyshev-II lowpass prototypes carry transmission
zeros at *finite stopband frequencies* ``w_i`` by construction — the Jacobi-sn
/ inverse-Chebyshev zeros (e.g. elliptic n=3, Rp=0.5 dB, Rs=40 dB: a single
zero pair at ``w = 3.103098``, where ``|H(j w_i)| = 0`` to machine precision;
see :func:`elliptic_transmission_zeros`).  Those zeros are the entire point of
the family — they buy the sharper transition that defines "maximum
selectivity."  A pure chain cannot create them, so

    elliptic / Chebyshev-II   LP or HP   ladder, order >= 2
        =  NOT REALIZABLE as a chain of single L / C arms.

Even order is excluded twice over.  An even-n elliptic LP is *improper*:
``|H(inf)| -> 10^(-Rs/20) != 0`` (a direct high-frequency feedthrough set by
the stopband spec, independent of n), whereas every LP chain forces
``S21(inf) = 0`` (the input series inductor opens).  Odd order is proper
(``S21(inf) = 0``, ``S21(0) = 1``) and its *edge* behavior matches a chain —
but the interior transmission zeros still forbid it.  The same argument covers
highpass by duality (its zeros then sit at ``w = 0`` only for a chain, while
the prototype's sit at finite ``1/w_i``).

What *does* realize them
------------------------
A transmission zero needs a *resonant* arm: a series parallel-LC tank (open at
``w_i``) or a shunt series-LC arm (short at ``w_i``) drives ``Xi -> infinity``
at a finite ``w_i``.  That is exactly Commercial Filter CAD' "Classic LC Tank" and
"Bridged T" topologies for lowpass/highpass *stopband* filters — its manual:
"filters with transmission zeros in the stop band" — and the resonator
structure of its bandpass/bandstop elliptic filters.  Synthesis is a
continued-fraction (Cauer) expansion of the elliptic characteristic immittance
in which each transmission zero peels off as a resonant arm: the
"transmission-zero extraction" roadmap item.  Band filters additionally hit a
second wall — FilterLab's ``lc_band`` machinery transforms a *realizable*
lowpass prototype's g-values, and elliptic has no realizable lowpass chain to
transform, so a band elliptic ladder needs the direct resonator synthesis too.

Until that synthesis is derived and ABCD-verified to the project's tolerance,
an elliptic / Chebyshev-II LC ladder request is refused here rather than
stubbed.  The digital (ZPK / IIR) elliptic and Chebyshev-II designs are
unaffected and fully supported.

Cross-checks (tests/test_lc_elliptic.py)
----------------------------------------
* the normalized prototype's transmission zeros are real, finite, in the
  stopband, and ``|H| = 0`` to machine precision at each;
* a same-order Butterworth chain's ``|S21|`` stays bounded away from zero at
  every finite frequency, and its HF asymptote is ``w^-2n`` (elliptic odd-n is
  ``w^-2``) — the two families cannot be the same network;
* even-n elliptic is improper (``|H(inf)| = 10^(-Rs/20)``);
* the refusal message names the resonant-arm requirement.
"""
from __future__ import annotations

import numpy as np

from .core.prototype import _elliptic_lp

__all__ = ["elliptic_transmission_zeros", "elliptic_lc_refusal"]


def elliptic_transmission_zeros(n: int, rp_db: float,
                                rs_db: float) -> np.ndarray:
    """Distinct real transmission-zero frequencies of the normalized elliptic
    lowpass prototype (rad/s, cutoff = 1 rad/s), ascending.

    These are the ``|H| = 0`` points that obstruct a pure-LC-chain realization
    (see the module theorem).  Order 1 has no finite zeros -> empty array.
    Conjugate ``+-j w_i`` pairs collapse to one entry each.
    """
    n = int(n)
    if n < 1:
        raise ValueError("order must be >= 1")
    z, _p, _k = _elliptic_lp(n, rp_db, rs_db)
    z = np.asarray(z, dtype=complex)
    if z.size == 0:
        return np.array([], dtype=float)
    w = np.abs(z.imag)
    w = w[np.isfinite(w)]
    if w.size == 0:                      # all-zero (degenerate) -> nothing
        return np.array([], dtype=float)
    w.sort()
    out: list[float] = []
    for wk in w:                         # merge +-pairs / numerical duplicates
        if not out or abs(wk - out[-1]) > 1e-9 * max(1.0, abs(wk)):
            out.append(float(wk))
    return np.array(out, dtype=float)


def elliptic_lc_refusal(n: int, response: str,
                        approx: str = "Elliptic") -> str:
    """The honest, theorem-backed refusal message for a stopband-zero LC
    ladder request (elliptic, Chebyshev-II, hourglass).

    *response* is the FilterType value (``"lowpass"`` / ``"highpass"`` /
    ``"bandpass"`` / ``"bandstop"``); it only selects wording, the obstruction
    is the same for every response in these families.
    """
    n = int(n)
    if n == 1:
        return (
            f"  LC ladder: {approx} order-1 is a degenerate single-pole case "
            "(no passband ripple, no transmission zeros) — it collapses to one "
            "reactive element.  Use a Butterworth order-1 LC ladder, or design "
            f"{approx} digitally (ZPK/IIR), which is fully supported."
        )
    band = response in ("bandpass", "bandstop")
    tail = (
        "  Band filters add a second wall: the band machinery transforms a "
        "*realizable* lowpass prototype's g-values, and elliptic has no "
        "realizable lowpass chain to transform, so a band ladder needs the "
        "direct resonator synthesis as well."
        if band else
        "  (Chebyshev-II and hourglass stopband filters share this exact "
        "obstruction — they, too, carry finite transmission zeros.)"
    )
    return (
        f"  LC ladder: {approx} order-{n} {response} is not realizable as a "
        "chain of single L/C arms.  Its stopband transmission zeros require "
        "*resonant* arms — a series parallel-LC tank (open at the zero) or a "
        "shunt series-LC arm (short at the zero) — because a pure chain's "
        "transfer S21 = 2/Xi can only vanish at w = 0 or w = inf, never at a "
        "finite stopband frequency (see lc_elliptic for the proof).  This is "
        "the topology Commercial Filter CAD calls 'Classic LC Tank' / 'Bridged T' "
        "for stopband filters.  That transmission-zero extraction is a "
        "roadmap item; we do not stub it with unverified formulas."
        + tail
        + f"  Use Butterworth / Chebyshev-I for LC ladders, or design {approx} "
        "digitally (fully supported)."
    )
