"""Minimum-order synthesis from a stopband specification.

Given (Rp, Rs, fstop) — passband ripple, stopband attenuation, stopband
edge — find the *smallest* order N whose realized filter meets the spec.

Method: direct verification, not closed-form guesswork.  For each candidate
N the filter is designed with the normal pipeline and the *realized* response
is evaluated against the spec on dense grids.  This is immune to convention
mismatches (band-edge definitions, geometric symmetry, transform quirks)
because it checks the actual filter, and it doubles as its own test: the
smallest passing N is returned, and the test-suite asserts N−1 fails.

For Butterworth / Chebyshev I the result is additionally cross-checked
against the classical closed-form bounds, and against ``scipy.signal.*ord``
(see tests/test_autoorder.py).

Specification semantics (per response type)
-------------------------------------------
lowpass   fstop > cutoff.  Require |H(f)| <= -Rs for all f >= fstop.
highpass  fstop < cutoff.  Require |H(f)| <= -Rs for all f <= fstop.
bandpass  fstop outside [f1, f2].  Passband [f1, f2] must hold |H| >= -Rp
          (equiripple check); the stopband side containing fstop must hold
          |H| <= -Rs beyond it.  (The realized bandpass is geometrically
          symmetric, so one stopband edge implies its mirror f0^2/fstop.)
bandstop  f1 < fstop < f2.  fstop lies inside the rejection band: require
          |H(fstop)| <= -Rs there, and |H| >= -Rp across the passband
          outside the band.

Not supported (honest refusal, not a guess)
-------------------------------------------
* Bessel — order is chosen from delay/transient requirements (settling
  time, delay error), which FilterSpec does not model.  Specify order.
* Chebyshev II — by FilterBench's convention the cutoff *is* the -Rs point,
  and the stopband is equiripple at -Rs from the cutoff onward for *any*
  order.  "Minimum order meeting Rs at fstop" is therefore degenerate (any
  N works); order selection for cheb2 is a zero-placement/transition
  trade-off.  Use elliptic for a true (Rp, Rs, fstop) spec, or set order.

Gaussian and Legendre are supported: both are monotonic all-pole families
(no ripple parameter), so the search runs exactly as for Butterworth — the
stopband check at fstop is the binding constraint.
"""
from __future__ import annotations

import math

import numpy as np

from .spec import Approximation, FilterSpec, FilterType

__all__ = ["auto_order", "meets_spec", "MaxOrderError"]

_MAX_ORDER = 64          # safety cap; beyond this the spec is extreme
_PASS_GRID = 600         # points across any passband (equiripple check)
_STOP_GRID = 400         # points in the stopband check region


class MaxOrderError(RuntimeError):
    """No order up to the cap meets the specification."""


# Sentinel reason marker: meets_spec returns this (prefixed) when the design
# gain itself is not float64-representable at the candidate order.  auto_order
# uses it to fail fast — gain grows with order, so no higher N can help.
_GAIN_OVERFLOW = "gain not representable"


def _not_supported(approx: Approximation) -> None:
    if approx is Approximation.BESSEL:
        raise NotImplementedError(
            "auto-order is not defined for Bessel: its order comes from "
            "delay/transient requirements (settling time, delay error), "
            "which FilterSpec does not model.  Set the order explicitly, "
            "or use elliptic/Chebyshev for a stopband-driven spec."
        )
    if approx is Approximation.CHEBYSHEV2:
        raise NotImplementedError(
            "auto-order is degenerate for Chebyshev II: the cutoff is by "
            "convention the -Rs point and the stopband is equiripple at "
            "-Rs from there onward for ANY order.  Set the order "
            "explicitly (it controls zero placement / transition), or use "
            "elliptic for a true (Rp, Rs, fstop)-driven spec."
        )


def meets_spec(spec: FilterSpec, n: int) -> tuple[bool, str]:
    """Design order ``n`` and check the *realized* filter against the spec.

    Returns ``(ok, reason)`` — ``reason`` explains the first violation
    (useful for error messages and tests).
    """
    from .prototype import design_prototype
    from .response import analyze

    if spec.asymmetric:
        raise NotImplementedError(
            "asymmetric bandpass: auto order needs a joint search over the "
            "(LP leg × HP leg) order pair — future work; give explicit "
            "order/order_hi")
    if spec.fstop_hz is None or not (math.isfinite(spec.fstop_hz) and spec.fstop_hz > 0.0):
        raise ValueError("auto-order needs positive finite fstop_hz (the stopband edge)")
    if not (math.isfinite(spec.rs_db) and spec.rs_db > 0.0):
        raise ValueError(f"auto-order needs positive finite rs_db (got {spec.rs_db})")
    if spec.approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
        if not (math.isfinite(spec.rp_db) and spec.rp_db > 0.0):
            raise ValueError(f"auto-order needs positive finite rp_db (got {spec.rp_db})")
    if spec.ftype is FilterType.LOWPASS and not spec.fstop_hz > spec.cutoff_hz:
        raise ValueError("lowpass auto-order needs fstop_hz > cutoff_hz")
    if spec.ftype is FilterType.HIGHPASS and not spec.fstop_hz < spec.cutoff_hz:
        raise ValueError("highpass auto-order needs fstop_hz < cutoff_hz")
    if spec.ftype is FilterType.BANDPASS:
        f1, f2 = spec.cutoff_hz, spec.cutoff2_hz
        if not (spec.fstop_hz < f1 or spec.fstop_hz > f2):
            raise ValueError(
                "bandpass auto-order needs fstop_hz outside the passband "
                f"[{f1:g}, {f2:g}] Hz")
    if spec.ftype is FilterType.BANDSTOP:
        f1, f2 = spec.cutoff_hz, spec.cutoff2_hz
        if not f1 < spec.fstop_hz < f2:
            raise ValueError(
                f"bandstop auto-order needs fstop_hz inside the rejection "
                f"band ({f1:g}, {f2:g}) Hz")

    candidate = FilterSpec(
        approx=spec.approx, ftype=spec.ftype, order=n,
        cutoff_hz=spec.cutoff_hz, cutoff2_hz=spec.cutoff2_hz,
        rp_db=spec.rp_db, rs_db=spec.rs_db, fstop_hz=spec.fstop_hz,
    )
    try:
        proto = design_prototype(candidate)
    except OverflowError as e:
        return False, f"{_GAIN_OVERFLOW} at order {n}: {e}"
    except (ValueError, RuntimeError) as e:
        return False, f"numeric synthesis limit at order {n}: {e}"

    # -- passband checks (equiripple families) ----------------------------
    if spec.approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
        if spec.ftype is FilterType.LOWPASS:
            fp = np.linspace(spec.cutoff_hz * 1e-6, spec.cutoff_hz, _PASS_GRID)
        elif spec.ftype is FilterType.HIGHPASS:
            fp = np.geomspace(spec.cutoff_hz, _hi_end(spec), _PASS_GRID)
        elif spec.ftype is FilterType.BANDPASS:
            fp = np.linspace(f1, f2, _PASS_GRID)
        else:  # BANDSTOP: passband is outside the rejection band
            fp = np.concatenate((
                np.linspace(f1 * 1e-6, f1, _PASS_GRID // 2),
                np.geomspace(f2, _hi_end(spec), _PASS_GRID // 2)))
        r = analyze(proto, w=2.0 * np.pi * fp, floor_db=None)
        if not np.all(np.isfinite(r.mag_db)):
            return False, f"non-finite passband response at order {n}"
        worst = float(r.mag_db.min())
        peak = float(r.mag_db.max())
        if peak > 1e-6:
            return False, (f"passband peak {peak:+.3f} dB exceeds 0 dB "
                           f"(numerical breakdown) at order {n}")
        if worst < -spec.rp_db - 1e-9:
            return False, (f"passband ripple {worst:.3f} dB exceeds "
                           f"-{spec.rp_db:g} dB at order {n}")

    # -- stopband checks ----------------------------------------------------
    if spec.ftype is FilterType.LOWPASS:
        fs = np.geomspace(spec.fstop_hz, spec.fstop_hz * 1e3, _STOP_GRID)
    elif spec.ftype is FilterType.HIGHPASS:
        fs = np.geomspace(spec.fstop_hz * 1e-3, spec.fstop_hz, _STOP_GRID)
    elif spec.ftype is FilterType.BANDPASS:
        if spec.fstop_hz > f2:
            fs = np.geomspace(spec.fstop_hz, spec.fstop_hz * 1e3, _STOP_GRID)
        else:
            fs = np.geomspace(spec.fstop_hz * 1e-3, spec.fstop_hz, _STOP_GRID)
    else:  # BANDSTOP: the spec point is inside the rejection band
        fs = np.array([spec.fstop_hz])

    r = analyze(proto, w=2.0 * np.pi * fs, floor_db=None)
    if not np.all(np.isfinite(r.mag_db)):
        return False, f"numerical overflow in stopband evaluation at order {n}"
    if float(np.max(r.mag_db)) > -spec.rs_db + 1e-9:
        bad = fs[int(np.argmax(r.mag_db))]
        return False, (f"stopband gain {float(np.max(r.mag_db)):.3f} dB at "
                       f"{bad:g} Hz exceeds -{spec.rs_db:g} dB at order {n}")
    return True, ""


def _hi_end(spec: FilterSpec) -> float:
    """Sane upper end for passband grids of HP / band-stop designs."""
    if spec.ftype is FilterType.HIGHPASS:
        return spec.cutoff_hz * 1e3
    # band-stop: well above the rejection band
    return spec.cutoff2_hz * 10.0


def auto_order(spec: FilterSpec) -> int:
    """Minimum order N whose realized filter meets (Rp, Rs, fstop).

    Raises ``NotImplementedError`` for Bessel / Chebyshev II (see module
    docstring), ``ValueError`` for malformed stopband specs, and
    ``MaxOrderError`` if nothing up to the internal cap passes.
    """
    _not_supported(spec.approx)
    if spec.asymmetric:
        raise NotImplementedError(
            "asymmetric bandpass: auto order needs a joint search over the "
            "(LP leg × HP leg) order pair — future work; give explicit "
            "order/order_hi")
    for n in range(1, _MAX_ORDER + 1):
        ok, reason = meets_spec(spec, n)
        if ok:
            return n
        if reason.startswith(_GAIN_OVERFLOW):
            raise MaxOrderError(
                f"the design gain is not float64-representable from order "
                f"{n} up ({reason}); gain grows with order, so no higher "
                f"order can be evaluated — reduce the cutoff frequency or "
                f"the required attenuation")
    raise MaxOrderError(
        f"no order up to {_MAX_ORDER} meets the spec "
        f"(Rp={spec.rp_db:g} dB, Rs={spec.rs_db:g} dB @ {spec.fstop_hz:g} Hz)"
    )