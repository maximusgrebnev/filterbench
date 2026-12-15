"""Analog filter prototype synthesis.

Computes the normalized analog low-pass prototype (poles, zeros, gain) for each
approximation, then applies the standard frequency transformations to realize
lowpass / highpass / bandpass / bandstop responses.  Results are plain numpy
complex arrays in zero-pole-gain (ZPK) form.

Status of approximations
------------------------
* Butterworth, Chebyshev I, Bessel, Chebyshev II, elliptic — implemented.
  Chebyshev II & elliptic are cross-verified against ``scipy.signal`` and
  their defining properties (equiripple stopband / passband, jw-axis zeros).
* Gaussian & Legendre (Papoulis "L-optimal", monotonic class) — implemented
  in :mod:`filterlab.core.gaussian_lp` / :mod:`filterlab.core.legendre_lp`
  with full derivations; verified against published anchors and their
  defining identities (no scipy equivalent exists for either family).

Band-edge conventions (prototype edge = 1 rad/s, scaled by the user cutoff)
---------------------------------------------------------------------------
* Butterworth & Bessel: -3 dB point (Bessel: delay-normalized pole shape,
  uniformly scaled; cross-checked against scipy.signal.besselap(norm='mag')).
* Gaussian & Legendre: -3 dB point.  Legendre: L_n(1) = 1 puts -3 dB at
  w = 1 exactly (no scaling).  Gaussian: the canonical Maclaurin prototype's
  -3 dB sits at w_3dB(n) -> sqrt(ln 2); poles are uniformly scaled by
  1/w_3dB so -3 dB lands at 1 rad/s (same rule as Bessel's mag norm; the
  shape is untouched).
* Chebyshev I: end of the passband ripple.
* Chebyshev II: the frequency where |H| first reaches **-Rs dB** (the
  stopband edge — scipy's convention for type II).
* Elliptic: the passband edge where |H| first drops to **-Rp dB**; the
  stopband edge follows from the design (report it, don't assume it).

Math references
---------------
* A. van Valkenburg, "Filter Design Tools Using MATLAB".
* R. Schaumann & M. Ghausi, "Design of Analog Filters".
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special as _sp

from .spec import Approximation, FilterSpec, FilterType

__all__ = ["Prototype", "design_prototype", "prototype_for_approx"]

# exp(_LOG_MAX) ~ 1e304 — a safe ceiling below float64 max (~1.8e308).
# Gains outside e^±_LOG_MAX are not representable; we raise instead of
# silently clipping (a clipped gain would corrupt every downstream
# evaluation, and honest failure beats wrong numbers).
_LOG_MAX = 700.0


def _log_ratio(num_terms, den_terms) -> complex:
    """Π(num) / Π(den) evaluated in the log/angle domain.

    Overflow-proof at any order: only sums of log-magnitudes and angles are
    accumulated, never products.  The result of a conjugate-symmetric term
    set is real; the sign is resolved from the accumulated angle.  Raises
    :class:`OverflowError` when the magnitude leaves the float64 range.
    """
    num_terms = np.asarray(num_terms, dtype=complex)
    den_terms = np.asarray(den_terms, dtype=complex)
    log_mag = 0.0
    angle = 0.0
    if len(num_terms):
        log_mag += float(np.sum(np.log(np.abs(num_terms))))
        angle += float(np.sum(np.angle(num_terms)))
    if len(den_terms):
        if np.any(den_terms == 0):
            raise ZeroDivisionError("zero in denominator product")
        log_mag -= float(np.sum(np.log(np.abs(den_terms))))
        angle -= float(np.sum(np.angle(den_terms)))
    if not (-_LOG_MAX <= log_mag <= _LOG_MAX):
        raise OverflowError(
            f"product magnitude e^{log_mag:+.1f} is outside the float64 "
            "range (~1e±308); this design's gain is not representable — "
            "reduce the order or the frequency scale")
    mag = float(np.exp(log_mag))
    return complex(mag if np.cos(angle) >= 0.0 else -mag, 0.0)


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
    gain = float(_log_ratio(-poles, []).real)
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
    gain = float(_log_ratio(-poles, []).real)
    if n % 2 == 0:
        gain /= np.sqrt(1.0 + eps**2)
    return zeros, poles, gain


def _bessel_lp(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Bessel (Thomson): maximally flat group delay.

    Pole base: the roots of the *ordinary* Bessel polynomial — equivalently
    the reciprocals of the reverse-Bessel (theta_n) roots.  That base has
    group delay tau(0) = 1 exactly (the classic delay normalization; it is
    also what scipy.signal.besselap starts from).

    The base is then scaled *uniformly* so the -3 dB point lands at 1 rad/s,
    matching FilterLab's cutoff semantics for every approximation (same rule
    as scipy's ``besselap(norm='mag')``).  Uniform scaling preserves the
    maximally-flat delay shape — only the absolute frequency scale changes.
    """
    coeffs = _reverse_bessel_coeffs(n)
    r = np.roots(coeffs)
    r = r[np.real(r) < 0]
    if len(r) != n:
        # The reverse-Bessel roots are all LHP by theorem, so a short count
        # means np.roots' eigensolve lost roots to the coefficient dynamic
        # range (~(2n-1)!! at this order).  Measured: orders <= 26 keep
        # every root to ~1e-28 residual; from 27 up, roots vanish silently
        # (e.g. 21 of 27 at n=27).  A named refusal beats a silently
        # wrong lower-order filter; a balanced-variable root finder to lift
        # the wall is roadmap.
        digits = sum(math.log10(k) for k in range(1, 2 * n, 2))
        raise ValueError(
            f"bessel poles: order {n} exceeds the numerically reliable root "
            f"range — np.roots returned {len(r)} of {n} left-half-plane "
            f"roots (the reverse-Bessel coefficients span ~1e{digits:.0f} at "
            f"this order; measured wall: orders <= 26 are exact to ~1e-28 "
            f"residual, orders >= 27 silently lose roots)")
    poles = 1.0 / r                       # delay-normalized base: tau(0) = 1
    alpha = _bessel_minus3db(poles)       # its -3 dB frequency
    poles = poles / alpha                 # -> -3 dB at 1 rad/s
    zeros = np.array([], dtype=complex)
    gain = float(_log_ratio(-poles, []).real)
    return zeros, poles, gain


def _bessel_minus3db(poles: np.ndarray) -> float:
    """-3 dB frequency of the all-pole filter H(s) = prod|p|²/prod(s−p).

    Solved in log-magnitude by bisection (overflow-safe for high orders).
    """
    log_p2 = float(np.sum(np.log(np.abs(poles) ** 2)))

    def f(w: float) -> float:
        # log |H(jw)|² - log(1/2)  (> 0 below -3 dB, < 0 above)
        return log_p2 - float(np.sum(np.log(np.abs(1j * w - poles) ** 2))) - np.log(0.5)

    lo, hi = 1e-9, float(np.max(np.abs(poles))) * 10.0
    flo = f(lo)
    if flo * f(hi) > 0:
        raise RuntimeError("bessel -3dB bracketing failed")
    for _ in range(100):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0.0:
            return mid
        if flo * fm < 0:
            hi = mid
        else:
            lo, flo = mid, fm
    return 0.5 * (lo + hi)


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


def _gaussian_lp(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Gaussian: |H(jw)|^2 = 1/M_n(-(w/w3)^2), Maclaurin-matched to e^{-w^2}.

    Poles are the LHP square roots of the truncated-exponential roots
    (see :mod:`filterlab.core.gaussian_lp` for the derivation), uniformly
    scaled by 1/w_3dB so the -3 dB point lands at 1 rad/s — FilterLab's
    cutoff convention, the same rule as Bessel's mag normalization.  DC
    gain 1.
    """
    from .gaussian_lp import gaussian_minus3db, gaussian_poles
    poles = gaussian_poles(n) / gaussian_minus3db(n)
    zeros = np.array([], dtype=complex)
    gain = float(_log_ratio(-poles, []).real)
    return zeros, poles, gain


def _legendre_lp(n: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Legendre (Papoulis L-optimal): |H(jw)|^2 = 1/(1 + L_n(w^2)).

    Monotonic passband ("Monotonic Class L"), steepest cutoff without
    ripple; L_n(1) = 1 puts -3 dB at w = 1 exactly, so no rescaling is
    needed.  See :mod:`filterlab.core.legendre_lp` for the derivation and
    the published verification anchors.  DC gain 1.
    """
    from .legendre_lp import legendre_poles
    poles = legendre_poles(n)
    zeros = np.array([], dtype=complex)
    gain = float(_log_ratio(-poles, []).real)
    return zeros, poles, gain


def _not_implemented(name: str) -> tuple[np.ndarray, np.ndarray, float]:
    raise NotImplementedError(
        f"{name} synthesis is scheduled for the next iteration and is not "
        f"implemented yet. Use butterworth / chebyshev1 / bessel for now."
    )


def _chebyshev2_lp(n: int, rs_db: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Chebyshev Type II (inverse Chebyshev): monotonic passband, equiripple
    stopband with transmission zeros on the jw axis.

    Band edge (1 rad/s) = the frequency where |H| first reaches -rs_db.

    Construction (standard closed form, cross-checked against scipy.signal.
    cheb2ap):  with the stopband ripple factor eps = sqrt(10^(Rs/10) - 1) and
    mu = asinh(eps)/n,

        zeros:  z_k = j / sin(m_k·pi/(2n))          (m_k of parity matching n)
        poles:  p_k = -1 / sinh(mu + j·theta_k)     (theta_k = pi·m1_k/(2n))

    Odd order has n-1 finite zeros (one goes to infinity); DC gain is 1.
    """
    if rs_db <= 0:
        raise ValueError("Chebyshev II needs rs_db > 0")
    eps = np.sqrt(10.0 ** (rs_db / 10.0) - 1.0)
    mu = np.arcsinh(eps) / n

    # Zeros on the jw axis.  Index parity: even n -> odd indices (no 0),
    # odd n -> even indices excluding 0.
    if n % 2:
        m = np.concatenate((np.arange(-n + 1, 0, 2), np.arange(2, n, 2)))
    else:
        m = np.arange(-n + 1, n, 2)
    zeros = 1j / np.sin(m * np.pi / (2 * n))

    # Poles: reciprocal of a Chebyshev-I-style sinh locus (Butterworth-like
    # circle warped by the stopband ripple).
    m1 = np.arange(-n + 1, n, 2)
    theta1 = np.pi * m1 / (2 * n)
    poles = -1.0 / np.sinh(mu + 1j * theta1)

    gain = float(_log_ratio(-poles, -zeros).real)
    return zeros, poles, gain


# ---------------------------------------------------------------------------
# Elliptic (Cauer) helpers — complete elliptic integrals & Jacobi sn
# ---------------------------------------------------------------------------

# Number of series terms in the "degree equation" solution (scipy uses 7;
# converges rapidly for the moduli that arise in practice).
_ELLIP_DEG_TERMS = 7
# Landen-descent iteration cap for the inverse Jacobi sn.
_ARC_JAC_MAXITER = 10


def _ellip_deg(n: int, m1: float) -> float:
    """Solve the elliptic 'degree equation' for the design modulus parameter m.

    Classical series solution:  m = 16·q·(Σ_i q^{i(i+1)} / (1 + 2Σ_i q^{i²}))^4
    with q = q1^{1/n}, where q1 = exp(-π·K'(m1)/K(m1)) is the nome built from
    the complete elliptic integrals of the discrimination factor m1 = (Rp/Rs)
    ratio in epsilon-squared terms.
    """
    k1 = _sp.ellipk(m1)
    k1p = _sp.ellipkm1(m1)
    q1 = np.exp(-np.pi * k1p / k1)
    q = q1 ** (1.0 / n)

    mnum = np.arange(_ELLIP_DEG_TERMS + 1)          # 0 .. 7
    mden = np.arange(1, _ELLIP_DEG_TERMS + 2)       # 1 .. 8
    num = np.sum(q ** (mnum * (mnum + 1)))
    den = 1.0 + 2.0 * np.sum(q ** (mden ** 2))
    return float(16.0 * q * (num / den) ** 4)


def _arc_jac_sn(w, m: float):
    """Inverse Jacobi elliptic integral u = sn^{-1}(w, m) via Landen descent.

    Complex-safe (numpy handles the complex arithmetic); used to locate the
    pole locus of the elliptic prototype.
    """
    def _complement(kx):
        return ((1 - kx) * (1 + kx)) ** 0.5

    k = m ** 0.5
    if k > 1:
        return np.nan
    if k == 1:
        return np.arctanh(w)

    ks = [k]
    niter = 0
    while ks[-1] != 0:
        k_ = ks[-1]
        k_p = _complement(k_)
        ks.append((1 - k_p) / (1 + k_p))
        niter += 1
        if niter > _ARC_JAC_MAXITER:
            raise ValueError("Landen transformation not converging")

    kap = float(np.prod(1 + np.array(ks[1:]))) * np.pi / 2

    wns = [w]
    for kn, knext in zip(ks[:-1], ks[1:]):
        wn = wns[-1]
        wnext = 2 * wn / ((1 + knext) * (1 + _complement(kn * wn)))
        wns.append(wnext)

    u = 2 / np.pi * np.arcsin(wns[-1])
    return kap * u


def _arc_jac_sc1(w: float, m: float) -> float:
    """Real u with sc(u, 1-m) = w, computed as Im[sn^{-1}(j·w, m)]."""
    zcomplex = _arc_jac_sn(1j * w, m)
    if abs(zcomplex.real) > 1e-14:
        raise ValueError("arc-jac sc1: unexpected complex result")
    return float(zcomplex.imag)


def _elliptic_lp(n: int, rp_db: float, rs_db: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Elliptic (Cauer): equiripple in BOTH passband and stopband — the
    maximally-selective rational approximation.

    Band edge (1 rad/s) = the passband edge where |H| first drops to -rp_db.
    Zeros lie on the jw axis at ±j/(√m·sn(j·K(m)/n, m)); poles follow the
    classical closed form built from the same Jacobi values.

    Odd order: n-1 finite zeros, DC gain 1.  Even order: n finite zeros,
    DC gain -rp_db (the passband touches its minimum at DC).
    """
    if rp_db <= 0:
        raise ValueError("elliptic needs rp_db > 0 (rp_db = 0 is Butterworth)")
    if rs_db <= rp_db:
        raise ValueError("elliptic needs rs_db > rp_db")
    if n == 1:
        # Single real pole; no finite zeros.
        eps = np.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
        p = np.array([-1.0 / eps])
        return np.array([], dtype=complex), p, float(1.0 / eps)

    eps_sq = 10.0 ** (rp_db / 10.0) - 1.0
    eps = np.sqrt(eps_sq)
    ck1_sq = eps_sq / (10.0 ** (rs_db / 10.0) - 1.0)   # (eps_p/eps_s)^2
    if ck1_sq <= 0:
        raise ValueError("rp_db/rs_db give a zero discrimination factor")

    k1 = _sp.ellipk(ck1_sq)          # K(m1)
    m = _ellip_deg(n, ck1_sq)        # design modulus parameter
    capk = _sp.ellipk(m)             # K(m)

    # Zeros: ±j / (sqrt(m)·sn(j·K(m)/n, m)) over the parity-matched indices.
    j = np.arange(1 - n % 2, n, 2)
    s, c, d, _ = _sp.ellipj(j * capk / n, m * np.ones(len(j)))
    snew = s[np.abs(s) > 2e-16]
    zeros = 1j / (np.sqrt(m) * snew)
    zeros = np.concatenate((zeros, np.conjugate(zeros)))

    # Poles: closed form mixing the zero-locus values (s, c, d) with the
    # complementary-modulus Jacobi values at v0.
    r = _arc_jac_sc1(1.0 / eps, ck1_sq)
    v0 = capk * r / (n * k1)
    sv, cv, dv, _ = _sp.ellipj(v0, 1.0 - m)
    poles = -(c * d * sv * cv + 1j * s * dv) / (1.0 - (d * sv) ** 2)

    if n % 2:
        # Keep the full half-set (includes one real pole) + conjugate the rest.
        scale = np.sqrt(np.sum(poles * np.conjugate(poles)).real)
        newp = poles[np.abs(poles.imag) > 2e-16 * scale]
        poles = np.concatenate((poles, np.conjugate(newp)))
    else:
        poles = np.concatenate((poles, np.conjugate(poles)))

    gain = float(_log_ratio(-poles, -zeros).real)
    if n % 2 == 0:
        gain /= np.sqrt(1.0 + eps_sq)
    return zeros, poles, gain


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
    g_hp = (gain * (-1.0) ** (m - n)
            * _log_ratio(z if m else [], p))
    return z_hp, p_hp, float(np.real(g_hp))


def _lp_to_band(z: np.ndarray, p: np.ndarray, gain: float, w0: float, bw: float):
    """Low-pass -> band-pass, center ``w0``, bandwidth ``bw``.

    Substitution:  s_lp = (s^2 + w0^2) / (bw·s).  Doubles the order.
    Transmission zeros land at the origin (the band-pass blocks DC); the extra
    roll-off at infinity comes from the pole/zero order difference.

    Gain: the band center w0 corresponds to s_lp = 0, so the transformed
    filter must reproduce the prototype's DC gain there,
    H_bp(j·w0) = H_lp(0).  (For even-order Chebyshev I / elliptic prototypes
    H_lp(0) = -Rp dB, *not* 0 dB — forcing 0 dB at the center would shift the
    whole response up by Rp: passband peaks above 0 dB and stopband above
    -Rs.  scipy preserves H_lp(0) through the mapping; so do we.)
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
    h_lp0 = _lp_dc_gain(z, p, gain)
    g = _gain_matching(z_arr, p_arr, 1j * w0, h_lp0)
    return z_arr, p_arr, g


def _lp_to_bandstop(z: np.ndarray, p: np.ndarray, gain: float, w0: float, bw: float):
    """Low-pass -> band-stop.  Substitution:  s_lp = (bw·s) / (s^2 + w0^2).

    Pole mapping: each prototype pole p solves  p·s² − bw·s + p·w0² = 0.
    Zero mapping: each prototype zero z solves  z·s² − bw·s + z·w0² = 0
    (for an all-pole prototype this reduces to the classic 2n transmission
    zeros at ±j·w0, the stopband center).

    Gain: DC maps to the prototype's DC point, so H_bs(0) = H_lp(0) — see
    the note in :func:`_lp_to_band` for why this must not be forced to 0 dB.
    """
    p_bs: list[complex] = []
    for pi in p:
        disc = np.sqrt(complex(bw) ** 2 - 4 * pi**2 * w0**2)
        p_bs.append((bw + disc) / (2 * pi))
        p_bs.append((bw - disc) / (2 * pi))

    n, m = len(p), len(z)
    z_bs: list[complex] = []
    for zi in z:
        if zi == 0:
            z_bs.append(0j)
            continue
        disc = np.sqrt(complex(bw) ** 2 - 4 * zi**2 * w0**2)
        z_bs.append((bw + disc) / (2 * zi))
        z_bs.append((bw - disc) / (2 * zi))
    for _ in range(n - m):                      # stopband-center zeros
        z_bs.append(1j * w0)
        z_bs.append(-1j * w0)

    z_arr = np.array(z_bs, dtype=complex)
    p_arr = np.array(p_bs, dtype=complex)
    h_lp0 = _lp_dc_gain(z, p, gain)
    g = _gain_matching(z_arr, p_arr, 0.0 + 0j, h_lp0)
    return z_arr, p_arr, g


def _lp_dc_gain(z: np.ndarray, p: np.ndarray, gain: float) -> complex:
    """Signed prototype DC gain  H_lp(0) = gain·Π(−z)/Π(−p)  (log domain)."""
    return complex(gain) * _log_ratio(-z if len(z) else [],
                                      -p if len(p) else [])


def _gain_matching(z: np.ndarray, p: np.ndarray, s_ref: complex,
                   target: complex) -> float:
    """Signed real k with  k·Π(s_ref−z)/Π(s_ref−p) ==  target.

    Evaluated in the log/angle domain (sums of log-magnitudes and angles),
    so it is immune to overflow at high orders where direct products of
    |s_ref − pole| would exceed float64.
    """
    log_abs = 0.0
    angle = 0.0
    if len(z):
        d = s_ref - z
        log_abs += float(np.sum(np.log(np.abs(d))))
        angle += float(np.sum(np.angle(d)))
    if len(p):
        d = s_ref - p
        log_abs -= float(np.sum(np.log(np.abs(d))))
        angle -= float(np.sum(np.angle(d)))
    log_mag = np.log(abs(target)) - log_abs
    if not (-_LOG_MAX <= log_mag <= _LOG_MAX):
        raise OverflowError(
            f"matched gain e^{log_mag:+.1f} is outside the float64 range "
            "(~1e±308); reduce the order or the frequency scale")
    mag = float(np.exp(log_mag))
    # k must come out real for a real filter: choose the sign whose phase
    # matches the (real) target's.
    return mag if np.cos(np.angle(target) - angle) >= 0.0 else -mag


def _denormalize_lp(z: np.ndarray, p: np.ndarray, g: float, wc: float,
                    ctx: str):
    """Scale a normalized LP prototype to cutoff ``wc`` rad/s.

    Poles/zeros scale by ``wc``; the gain must scale by ``wc^(n−m)`` to
    preserve the passband level.  Log domain: ``wc^(n−m)`` overflows float64
    for high-order, high-frequency designs (e.g. N=50 at 1 MHz -> ~1e338),
    where we fail honestly instead of storing a clipped (and therefore
    wrong) gain.  ``ctx`` names the design in the error message.
    """
    n, m = len(p), len(z)
    if g == 0.0:
        return z * wc, p * wc, 0.0
    log_g = math.log(abs(g)) + (n - m) * math.log(wc)
    if not (-_LOG_MAX <= log_g <= _LOG_MAX):
        raise OverflowError(
            f"denormalized gain e^{log_g:+.1f} is outside the "
            f"float64 range (~1e±308): {ctx} has a gain this large. Reduce "
            f"the order or the cutoff frequency.")
    return z * wc, p * wc, math.copysign(math.exp(log_g), g)


def _asym_bandpass(spec: FilterSpec) -> Prototype:
    """Frequency-asymmetrical bandpass:  H(s) = H_LP(s; w2) · H_HP(s; w1).

    Roadmap #12 — the wideband band-pass construction (Commercial Filter CAD'
    "frequency asymmetrical bandpass": separate low-pass and high-pass leg
    orders).  ``cutoff2_hz`` (upper edge) is the **LP leg** cutoff — it owns
    the high-frequency stopband; ``cutoff_hz`` (lower edge) is the **HP
    leg** cutoff — it owns the low-frequency stopband.  Each leg is an
    ordinary prototype of the same family, denormalized by the same verified
    machinery as the LP / HP branches (:func:`_denormalize_lp`,
    :func:`_lp_to_hp`); the cascade multiplies poles, zeros and gains.

    Realized order = ``order`` (LP leg) + ``order_hi`` (HP leg).  Zero
    structure, all-pole families (Butterworth, Bessel, Gaussian, Legendre,
    Chebyshev I): the HP leg contributes ``order_hi`` zeros at the origin,
    the LP leg ``order`` zeros at infinity — the asymmetry is exactly this
    unequal roll-off: ``20·order`` dB/decade above the band,
    ``20·order_hi`` dB/decade below it.  Families with transmission zeros
    (Chebyshev II, elliptic; the LP leg has ``m`` finite jω zeros, the HP
    leg ``order_hi − m`` origin zeros after the LP→HP map): the LP leg's
    stopband zeros stay above w2, the HP leg's mapped zeros land below w1,
    and ``order − m`` zeros sit at infinity — the active cascade consumes
    the mixed budget exactly (FirstOrderHP / NotchSection / SallenKeyHP /
    MFB-BP assignment, roadmap #13 machinery).

    Passband semantics (honest, documented): the composite in-band
    attenuation is the two legs' SUM.  For the equiripple families
    (Chebyshev I, elliptic) the worst case reaches ``2·Rp`` where the two
    legs' peaks coincide — design each leg with ``rp_db = Rp/2`` to hold
    the composite under ``Rp``.  For Chebyshev II each leg's band edge IS
    its −Rs point, so the composite edges sit ``Rs + (the other leg's
    in-band attenuation at the mapped frequency)`` below 0 dB and the
    in-band droop is inherent (the legs roll off monotonically across
    their passbands; there is no per-leg knob that flattens it) — use
    Butterworth / Chebyshev I for a flat composite.  For narrow,
    frequency-symmetric bands the LP→BP band transform
    (:func:`_lp_to_band`) is the right construction; the cascade's midband
    droop vanishes only as f2/f1 grows.

    Not an LC-chain construction: Commercial Filter CAD realizes asymmetrical BPs
    through parametric / Tx-line synthesis; the CLI's ``--lc`` path refuses
    (``cli._print_lc``), and per-pair MFB band-pass stage synthesis does not
    match the zero structure (``cli._print_components``).
    """
    n_lo, n_hi = spec.order, spec.order_hi
    w1, w2 = spec.omega_c(), spec.omega_c2()

    # LP leg: normalized prototype of order n_lo, denormalized to w2.
    leg = prototype_for_approx(spec.approx, n_lo, spec)
    z1, p1, g1 = _denormalize_lp(
        leg.zeros, leg.poles, leg.gain, w2,
        f"the order-{n_lo} LP leg of an asymmetrical bandpass at "
        f"{spec.cutoff2_hz:g} Hz")

    # HP leg: normalized prototype of order n_hi through the verified
    # LP→HP map at w1.
    leg = prototype_for_approx(spec.approx, n_hi, spec)
    z2, p2, g2 = _lp_to_hp(leg.zeros, leg.poles, leg.gain, w1)

    # Cascade gain: log-domain product (each leg gain is representable, the
    # product need not be — same honesty contract as everywhere else).
    if g1 == 0.0 or g2 == 0.0:
        g = 0.0
    else:
        log_g = math.log(abs(g1)) + math.log(abs(g2))
        if not (-_LOG_MAX <= log_g <= _LOG_MAX):
            raise OverflowError(
                f"cascade gain e^{log_g:+.1f} is outside the float64 range "
                f"(~1e±308): the order-{n_lo}+{n_hi} asymmetrical bandpass "
                f"has a gain this large.  Reduce the leg orders or the "
                f"frequency scale.")
        sign = 1.0 if (g1 > 0.0) == (g2 > 0.0) else -1.0
        g = math.copysign(math.exp(log_g), sign)

    return Prototype(np.concatenate([z1, z2]), np.concatenate([p1, p2]),
                     float(g), spec.approx, n_lo + n_hi)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

_PROTO_FN = {
    Approximation.BUTTERWORTH: lambda n, spec: _butterworth_lp(n),
    Approximation.CHEBYSHEV1: lambda n, spec: _chebyshev1_lp(n, spec.rp_db),
    Approximation.CHEBYSHEV2: lambda n, spec: _chebyshev2_lp(n, spec.rs_db),
    Approximation.BESSEL: lambda n, spec: _bessel_lp(n),
    Approximation.ELLIPTIC: lambda n, spec: _elliptic_lp(n, spec.rp_db, spec.rs_db),
    Approximation.GAUSSIAN: lambda n, spec: _gaussian_lp(n),
    Approximation.LEGENDRE: lambda n, spec: _legendre_lp(n),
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
    """Design the analog prototype for *spec*, applying frequency transforms.

    ``spec.order is None`` triggers minimum-order synthesis from the
    stopband specification (see :mod:`filterlab.core.autoorder`).  The spec
    is not mutated; the realized order is reported on the Prototype.
    """
    order = spec.order
    if order is None:
        from .autoorder import auto_order
        order = auto_order(spec)
    if order < 1:
        raise ValueError("order must be a positive integer")

    proto = prototype_for_approx(spec.approx, order, spec)
    z, p, g = proto.zeros, proto.poles, proto.gain

    if spec.ftype is FilterType.LOWPASS:
        wc = spec.omega_c()
        # Denormalize: poles/zeros scale by wc, gain by wc^(n-m), log domain
        # with an honest overflow failure — see _denormalize_lp.
        z, p, g = _denormalize_lp(
            z, p, g, wc,
            f"a {spec.approx.value} order-{order} lowpass at "
            f"{spec.cutoff_hz:g} Hz")
        return Prototype(z, p, g, spec.approx, order)

    if spec.ftype is FilterType.HIGHPASS:
        z, p, g = _lp_to_hp(z, p, g, spec.omega_c())
        return Prototype(z, p, g, spec.approx, order)

    if spec.ftype is FilterType.BANDPASS and spec.asymmetric:
        # Frequency-asymmetrical bandpass: LP·HP cascade (roadmap #12).
        return _asym_bandpass(spec)

    if spec.ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
        w0 = float(np.sqrt(spec.omega_c() * spec.omega_c2()))
        bw = spec.omega_c2() - spec.omega_c()
        fn = _lp_to_band if spec.ftype is FilterType.BANDPASS else _lp_to_bandstop
        z, p, g = fn(z, p, g, w0, bw)
        return Prototype(z, p, g, spec.approx, 2 * order)

    raise ValueError(f"unsupported filter type {spec.ftype}")