"""Analog filter prototype synthesis.

Computes the normalized analog low-pass prototype (poles, zeros, gain) for each
approximation, then applies the standard frequency transformations to realize
lowpass / highpass / bandpass / bandstop responses.  Results are plain numpy
complex arrays in zero-pole-gain (ZPK) form.

Status of approximations
------------------------
* Butterworth, Chebyshev I, Bessel — implemented & verified.
* Chebyshev II, elliptic — planned next iteration (raise :class:`NotImplementedError`
  for now, so nothing silently returns wrong numbers).

Math references
---------------
* A. van Valkenburg, "Filter Design Tools Using MATLAB".
* R. Schaumann & M. Ghausi, "Design of Analog Filters".
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .spec import Approximation, FilterSpec, FilterType

__all__ = ["Prototype", "design_prototype", "prototype_for_approx"]


@dataclass
class Prototype:
    """Analog prototype in zero-pole-gain form:  H(s) = gain·Π(s−z)/Π(s−p)."""

    zeros: np.ndarray
    poles: np.ndarray
    gain: float
    approximation: Approximation
    order: int

    @property
    def pole_pairs(self) -> list[tuple[complex, complex | None]]:
        """Group poles into second-order sections: ``(pole, conjugate|None)``.

        A real pole appears as ``(p, None)``; a complex pair as ``(p, conj(p))``.
        This mirrors how a cascaded active-filter build consumes the design.
        """
        out: list[tuple[complex, complex | None]] = []
        used = np.zeros(len(self.poles), dtype=bool)
        for i, p in enumerate(self.poles):
            if used[i]:
                continue
            if abs(p.imag) < 1e-12:
                out.append((p, None))
                used[i] = True
                continue
            conjugate = None
            for j in range(i + 1, len(self.poles)):
                if not used[j] and abs(self.poles[j] - np.conj(p)) < 1e-9:
                    conjugate = self.poles[j]
                    used[i] = used[j] = True
                    break
            if conjugate is not None:
                out.append((p, conjugate))
            else:
                out.append((p, None))
                used[i] = True
        return out


# ---------------------------------------------------------------------------
# Normalized low-pass prototypes (cutoff = 1 rad/s)
# ---------------------------------------------------------------------------

def _butterworth_lp(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """All-pole Butterworth; |H(jw)|^2 = 1/(1+w^(2n)); DC gain 1."""
    k = np.arange(1, n + 1)
    theta = np.pi * (2 * k + n - 1) / (2 * n)
    poles = np.exp(1j * theta)
    zeros = np.array([], dtype=complex)
    gain = float(np.prod(-poles).real)
    return zeros, poles, gain


def _chebyshev1_lp(n: int, rp_db: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Chebyshev Type I: equiripple passband, band edge = 1 rad/s."""
    eps = np.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    if eps <= 0:
        return _butterworth_lp(n)
    beta = np.arcsinh(1.0 / eps) / n
    k = np.arange(1, n + 1)
    theta = (2 * k - 1) * np.pi / (2 * n)
    poles = -np.sinh(beta) * np.sin(theta) + 1j * np.cosh(beta) * np.cos(theta)
    zeros = np.array([], dtype=complex)
    # Normalize so the maximum passband gain is 1 (0 dB).
    gain = float(np.prod(-poles).real)
    if n % 2 == 0:
        gain /= np.sqrt(1.0 + eps**2)
    return zeros, poles, gain


def _bessel_lp(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Bessel (Thomson): maximally flat group delay.

    Poles are the left-half-plane roots of the reverse Bessel polynomial.
    """
    coeffs = _reverse_bessel_coeffs(n)
    poles = np.roots(coeffs)
    poles = poles[np.real(poles) < 0]
    zeros = np.array([], dtype=complex)
    gain = float(np.prod(-poles).real)
    return zeros, poles, gain


def _reverse_bessel_coeffs(n: int) -> np.ndarray:
    """Reverse Bessel polynomial theta_n(s), coefficients in descending order.

    Recurrence: theta_0 = 1, theta_1 = s + 1,
                theta_m = (2m−1)·s·theta_{m−1} + theta_{m−2}.
    """
    if n == 0:
        return np.array([1.0])
    # Coefficients are stored in DESCENDING power order (numpy.roots convention).
    polys = [np.array([1.0]), np.array([1.0, 1.0])]  # theta_0 = 1, theta_1 = s + 1
    for m in range(2, n + 1):
        # Multiply theta_{m-1} by s  ->  append a zero at the low-order end.
        shifted = np.concatenate((polys[m - 1], [0.0])) * (2 * m - 1)
        prev = polys[m - 2]
        # Align for addition by padding the lower-degree poly with leading zeros.
        prev = np.concatenate((np.zeros(len(shifted) - len(prev)), prev))
        polys.append(shifted + prev)
    return polys[n]


def _not_implemented(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    raise NotImplementedError(
        f"{name} synthesis is scheduled for the next iteration and is not "
        f"implemented yet. Use butterworth / chebyshev1 / bessel for now."
    )


def _chebyshev2_lp(n: int, rs_db: float):  # pragma: no cover - stub
    return _not_implemented("Chebyshev Type II")


def _elliptic_lp(n: int, rp_db: float, rs_db: float):  # pragma: no cover - stub
    return _not_implemented("Elliptic (Cauer)")


# ---------------------------------------------------------------------------
# Frequency transformations (normalized LP -> target response)
# ---------------------------------------------------------------------------

def _lp_to_hp(z: np.ndarray, p: np.ndarray, gain: float, wc: float):
    """Low-pass -> high-pass, cutoff ``wc`` rad/s, via  s_lp = wc / s."""
    n, m = len(p), len(z)
    p_hp = wc / p
    z_hp = np.zeros(n - m, dtype=complex)          # zeros at the origin
    if m:
        z_hp = np.concatenate([z_hp, wc / z])       # mapped LP zeros
    # Gain so |H| -> gain as w -> inf.  Derived from the substitution:
    g_hp = gain * ((-1.0) ** (m - n)) * (np.prod(z) if m else 1.0) / np.prod(p)
    return z_hp, p_hp, float(np.real(g_hp))


def _gain_at(z: np.ndarray, p: np.ndarray, w_ref: float, target: float) -> float:
    """Positive real gain so that |H(j·w_ref)| == ``target``.

    |H(jw)| = gain·Π|jw−z| / Π|jw−p|  =>  gain = target·Π|jw−p| / Π|jw−z|.
    """
    s = 1j * w_ref
    num = np.prod(np.abs(s - p)) if len(p) else 1.0
    den = np.prod(np.abs(s - z)) if len(z) else 1.0
    return float(target * num / den)


def _lp_to_band(z: np.ndarray, p: np.ndarray, gain: float, w0: float, bw: float):
    """Low-pass -> band-pass, center ``w0``, bandwidth ``bw``.

    Substitution:  s_lp = (s^2 + w0^2) / (bw·s).  Doubles the order.
    Transmission zeros land at the origin (the band-pass blocks DC); the extra
    roll-off at infinity comes from the pole/zero order difference.
    """
    n, m = len(p), len(z)
    p_bp: list[complex] = []
    for pi in p:
        disc = np.sqrt(complex(bw * pi) ** 2 - 4 * w0**2)
        p_bp.append((bw * pi + disc) / 2)
        p_bp.append((bw * pi - disc) / 2)
    z_bp: list[complex] = [0j] * (n - m)            # zeros at the origin
    for zi in z:                                     # mapped LP zeros (pairs)
        disc = np.sqrt(complex(bw * zi) ** 2 - 4 * w0**2)
        z_bp.append((bw * zi + disc) / 2)
        z_bp.append((bw * zi - disc) / 2)
    z_arr = np.array(z_bp, dtype=complex)
    p_arr = np.array(p_bp, dtype=complex)
    # Normalize so the center-frequency gain is 0 dB.
    g = _gain_at(z_arr, p_arr, w0, 1.0)
    return z_arr, p_arr, g


def _lp_to_bandstop(z: np.ndarray, p: np.ndarray, gain: float, w0: float, bw: float):
    """Low-pass -> band-stop.  Substitution:  s_lp = (bw·s) / (s^2 + w0^2).

    Transmission zeros sit at ±j·w0 (the stopband center), with multiplicity
    equal to the prototype order.
    """
    p_bs: list[complex] = []
    for pi in p:
        disc = np.sqrt(complex(bw) ** 2 - 4 * pi**2 * w0**2)
        p_bs.append((bw + disc) / (2 * pi))
        p_bs.append((bw - disc) / (2 * pi))
    z_bs: list[complex] = []
    for _ in p:
        z_bs.append(1j * w0)
        z_bs.append(-1j * w0)
    z_arr = np.array(z_bs, dtype=complex)
    p_arr = np.array(p_bs, dtype=complex)
    # Normalize so the DC (passband) gain is 0 dB.
    g = _gain_at(z_arr, p_arr, 0.0, 1.0)
    return z_arr, p_arr, g


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

_PROTO_FN = {
    Approximation.BUTTERWORTH: lambda n, spec: _butterworth_lp(n),
    Approximation.CHEBYSHEV1: lambda n, spec: _chebyshev1_lp(n, spec.rp_db),
    Approximation.CHEBYSHEV2: lambda n, spec: _chebyshev2_lp(n, spec.rs_db),
    Approximation.BESSEL: lambda n, spec: _bessel_lp(n),
    Approximation.ELLIPTIC: lambda n, spec: _elliptic_lp(n, spec.rp_db, spec.rs_db),
}


def prototype_for_approx(approx: Approximation, order: int, spec: FilterSpec) -> Prototype:
    """Return the *normalized* (cutoff = 1 rad/s) low-pass prototype."""
    zeros, poles, gain = _PROTO_FN[approx](order, spec)
    return Prototype(
        zeros=np.asarray(zeros, dtype=complex),
        poles=np.asarray(poles, dtype=complex),
        gain=gain,
        approximation=approx,
        order=order,
    )


def design_prototype(spec: FilterSpec) -> Prototype:
    """Design the analog prototype for *spec*, applying frequency transforms."""
    if spec.order is None or spec.order < 1:
        raise ValueError("order must be a positive integer (auto-order is TBD)")

    proto = prototype_for_approx(spec.approx, spec.order, spec)
    z, p, g = proto.zeros, proto.poles, proto.gain

    if spec.ftype is FilterType.LOWPASS:
        wc = spec.omega_c()
        n, m = len(p), len(z)
        # Denormalize: poles/zeros scale by wc, and the gain must scale by
        # wc^(n-m) to preserve the prototype's passband level.
        g_lp = g * wc ** (n - m)
        return Prototype(z * wc, p * wc, g_lp, spec.approx, spec.order)

    if spec.ftype is FilterType.HIGHPASS:
        z, p, g = _lp_to_hp(z, p, g, spec.omega_c())
        return Prototype(z, p, g, spec.approx, spec.order)

    if spec.ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
        w0 = float(np.sqrt(spec.omega_c() * spec.omega_c2()))
        bw = spec.omega_c2() - spec.omega_c()
        fn = _lp_to_band if spec.ftype is FilterType.BANDPASS else _lp_to_bandstop
        z, p, g = fn(z, p, g, w0, bw)
        return Prototype(z, p, g, spec.approx, 2 * spec.order)

    raise ValueError(f"unsupported filter type {spec.ftype}")