"""Transfer-function polynomial extraction (b/a form).

The zpk model is the numerically robust representation FilterLab designs and
evaluates with; polynomial (b/a) form is what people ask for when moving a
design into SPICE-ish workflows, control toolboxes, or just reading off the
differential equation.  Extraction is exact algebra (expand the factored
polynomials), but the *coefficients* themselves overflow float64 at high
order — a 40th-order Butterworth has coefficients near 1e100+.  We therefore
verify finiteness and raise :class:`PolynomialOverflowError` instead of
silently returning inf/nan (the same honesty rule as everywhere else here).
"""
from __future__ import annotations

import numpy as np

__all__ = ["PolynomialOverflowError", "transfer_function", "tf_from_sos",
           "format_poly", "format_poly_zinv"]


class PolynomialOverflowError(RuntimeError):
    """b/a coefficients do not fit in float64 at this order.

    The design itself is fine (zpk/SOS representations are used
    internally); only the polynomial readout is unavailable.  Use the
    pole/zero or SOS listing instead, or a lower order.
    """


def _poly_from_roots(roots: np.ndarray) -> np.ndarray:
    """Real polynomial coefficients (descending powers) from complex roots.

    Conjugate-pair roots give exactly real coefficients up to rounding; we
    verify the *coefficient* imaginary residue is negligible (root imaginary
    parts are of course large — that check would be meaningless).
    """
    if len(roots) == 0:
        return np.array([1.0])
    roots = np.asarray(roots, dtype=complex)
    coeff_c = np.poly(roots)
    scale = max(1.0, float(np.max(np.abs(coeff_c))))
    if float(np.max(np.abs(coeff_c.imag))) > 1e-8 * scale:
        raise ValueError("roots are not conjugate-symmetric; polynomial would "
                         "not have real coefficients")
    return coeff_c.real


def transfer_function(zeros: np.ndarray, poles: np.ndarray,
                      gain: float) -> tuple[np.ndarray, np.ndarray]:
    """(b, a) descending-power coefficients of  H(s) = gain·Π(s−z)/Π(s−p).

    Raises :class:`PolynomialOverflowError` if any coefficient is non-finite
    (float64 max ~1.8e308), which happens for high-order designs.
    """
    b = float(gain) * _poly_from_roots(np.asarray(zeros, dtype=complex))
    a = _poly_from_roots(np.asarray(poles, dtype=complex))
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        n = max(len(poles), len(zeros))
        raise PolynomialOverflowError(
            f"b/a coefficients overflow float64 at order {n} "
            "(coefficients exceed ~1.8e308). The zpk/SOS form is exact; "
            "use it instead, or reduce the order.")
    return b, a


def tf_from_sos(sos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cascade second-order sections into a single (b, a) pair.

    ``sos`` has the usual scipy layout: rows of ``[b0 b1 b2 1 a1 a2]``.
    Same overflow contract as :func:`transfer_function`.
    """
    sos = np.atleast_2d(np.asarray(sos, dtype=float))
    b = np.array([1.0])
    a = np.array([1.0])
    for row in sos:
        b = np.convolve(b, row[:3])
        a = np.convolve(a, row[3:])
    if not (np.all(np.isfinite(b)) and np.all(np.isfinite(a))):
        raise PolynomialOverflowError(
            f"b/a coefficients overflow float64 when cascading {len(sos)} "
            "sections. The SOS form is exact; use it instead.")
    return b, a


def format_poly(c: np.ndarray, var: str = "s", per_line: int = 4) -> str:
    """Human-readable polynomial, e.g. ``s^4 + 2.61s^3 + ...``."""
    n = len(c) - 1
    terms = []
    for i, coef in enumerate(c):
        power = n - i
        sign = "+" if coef >= 0 else "-"
        mag = abs(coef)
        unit = power > 0 and np.isclose(mag, 1.0)
        if power == 0:
            body = f"{mag:.6g}"
        elif power == 1:
            body = ("" if unit else f"{mag:.6g}") + var
        else:
            body = f"{'' if unit else f'{mag:.6g}'}{var}^{power}"
        terms.append(f"{sign} {body}")
    head = terms[0]
    if head.startswith("+ "):
        head = head[2:]
    else:
        head = "-" + head[2:]
    rest = terms[1:]
    lines = [head]
    for i in range(0, len(rest), per_line):
        lines.append("  " + " ".join(rest[i:i + per_line]))
    return " ".join(lines) if len(rest) == 0 else "\n".join(lines)


def format_poly_zinv(c: np.ndarray) -> str:
    """Format *c* as a digital polynomial in z⁻¹:  c[0] + c[1]·z⁻¹ + ...

    (SOS/tf coefficients are stored in ascending z⁻¹ power, the convention
    every DSP text and tool uses.)
    """
    terms = []
    for i, coef in enumerate(c):
        sign = "+" if coef >= 0 else "-"
        mag = abs(float(coef))
        if i == 0:
            body = f"{mag:.6g}"
        elif i == 1:
            body = f"{mag:.6g}·z⁻¹"
        else:
            body = f"{mag:.6g}·z⁻¹^{i}"
        terms.append(f"{sign} {body}")
    head = terms[0]
    if head.startswith("+ "):
        head = head[2:]
    else:
        head = "-" + head[2:]
    rest = terms[1:]
    if not rest:
        return head
    per_line = 4
    lines = [head]
    for i in range(0, len(rest), per_line):
        lines.append("  " + " ".join(rest[i:i + per_line]))
    return "\n".join(lines)
