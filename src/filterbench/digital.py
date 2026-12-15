"""Digital filter design: IIR (bilinear transform) and FIR (windowed-sinc).

IIR path
--------
1. Prewarp the digital critical frequencies so the *digital* cutoff lands
   exactly where the user asked:  Wa = 2·fs·tan(pi·f_d/fs)  (the same
   prewarp scipy/iirfilter applies).
2. Synthesize the analog prototype with our verified core (all five
   approximations) at the prewarped edge.
3. Map to the z-domain with the bilinear transform (our own zpk-level
   implementation, cross-checked against scipy.signal.bilinear_zpk):

       z = (2fs + s_analog·... )  ⇔  pole/zero:  z_d = (fs2 + a)/(fs2 - a)
       zeros at infinity → z = -1 (Nyquist);  gain: k·Π(fs2−z_a)/Π(fs2−p_a)

4. Group into second-order sections (SOS) for numerical robustness.

Digitization methods (``design_iir(..., method=...)``)
------------------------------------------------------
The bilinear transform is the default; three sampled transforms are also
supported, each with the Commercial Filter CAD manual's contract as the pin:

* ``bilinear`` — conformal map, frequency-warped; edges hit exactly via
  prewarping.  (Default.)
* ``impulse-invariant`` — *exactly reproduces the analog impulse response
  at every sample point* (manual: "retains the exact impulse response ...
  properly performed on the parallel transfer function").  Parallel
  residue expansion of the analog prototype; each term r/(s-p) becomes
  r/(1 - e^{pT}z^-1); a direct (feedthrough) term lands as a discrete
  impulse at n=0.  No prewarping — there is no exact frequency anchor for
  a sampled transform; the analog prototype is designed as specified and
  sampled.  The price is aliasing: the digital response equals the analog
  one only where the analog response has decayed below the alias floor.
* ``step-invariant`` — *exactly reproduces the analog step response at
  every sample point* (manual: impulse-invariant applied to F(s)/s, then
  multiplied back by (z-1)/(Tz)).  Same no-prewarping caveat.
* ``matched-z`` — every analog pole *and zero* mapped individually by
  z = e^{sT} (manual: "gain must be set to match the continuous gain").
  No aliasing (each singularity maps on its own), but no frequency
  correspondence either — the response is neither the analog shape nor a
  warped copy of it.  Gain is matched to the analog filter's *maximum*
  gain (dense log-frequency scan + parabolic refinement, disclosed in
  ``info``); DC would fail for bandpass (H(0) = H(inf) = 0) and Nyquist
  for lowpass peaking above DC, so the maximum is the one
  family-agnostic anchor.

All three sampled transforms refuse analog edges at or above Nyquist (an
aliased prototype would not resemble the design) and repeated analog poles
(the residue expansion is undefined there — an honest refusal, never a
silently wrong expansion).

FIR path
--------
Windowed-sinc: ideal lowpass/highpass/bandpass/bandstop impulse responses
sampled at n = 0..N-1, centered at M = (N-1)/2 (linear phase), multiplied by
rectangular / Hann / Hamming / Blackman / Kaiser windows.  Cross-checked
tap-for-tap against scipy.signal.firwin.

Everything here is verified in tests/test_digital.py against scipy's design
functions *and* against defining properties (prewarp exactness, linear phase,
window sidelobe levels, SOS == full zpk response).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from scipy import signal as _sig
from scipy import special as _sp

from .core import (
    Approximation,
    FilterSpec,
    FilterType,
    FrequencyResponse,
    design_prototype,
)

__all__ = [
    "DigitalFilter",
    "design_iir",
    "design_fir",
    "bilinear_zpk",
    "impulse_invariance_zpk",
    "step_invariance_zpk",
    "matched_z_zpk",
    "DIGITAL_METHODS",
    "prewarp",
    "window_taps",
    "WINDOWS",
]

WINDOWS = ("rectangular", "hann", "hamming", "blackman", "kaiser")

DIGITAL_METHODS = ("bilinear", "impulse-invariant", "step-invariant",
                   "matched-z")


# ---------------------------------------------------------------------------
# Bilinear transform (zpk level) — our implementation
# ---------------------------------------------------------------------------

def prewarp(f_digital_hz: float, fs: float) -> float:
    """Pre-distort a digital critical frequency (Hz) to its analog edge (rad/s).

    Wa = 2·fs·tan(pi·f_d/fs) — guarantees the bilinear-transformed filter has
    its critical frequency exactly at f_digital_hz.
    """
    if not (math.isfinite(fs) and fs > 0):
        raise ValueError("fs must be positive and finite")
    if not (math.isfinite(f_digital_hz) and 0 < f_digital_hz < fs / 2):
        raise ValueError("digital frequency must lie in (0, fs/2)")
    return 2.0 * fs * np.tan(np.pi * f_digital_hz / fs)


def bilinear_zpk(z: np.ndarray, p: np.ndarray, k: float, fs: float):
    """Bilinear-transform an analog zpk model to the z-domain.

    z_d = (fs2 + a)/(fs2 - a) for every finite pole/zero ``a`` (fs2 = 2·fs);
    the ``len(p) - len(z)`` zeros at infinity land at z = -1 (Nyquist);
    gain compensation k·Π(fs2 − z_a)/Π(fs2 − p_a).
    """
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    if fs <= 0:
        raise ValueError("fs must be positive")
    fs2 = 2.0 * fs
    degree = len(p) - len(z)
    if degree < 0:
        raise ValueError("more zeros than poles: not a proper analog filter")
    zd = (fs2 + z) / (fs2 - z)
    pd = (fs2 + p) / (fs2 - p)
    zd = np.concatenate((zd, -np.ones(degree, dtype=complex)))
    # Gain compensation: k·Π(fs2 − z_a)/Π(fs2 − p_a)  (zeros at ∞ contribute
    # no factor; the Nyquist zeros are accounted for by the z = -1 factors).
    # Log-domain ratio: the individual products overflow float64 at very high
    # order even when the ratio itself is modest.
    from .core.prototype import _log_ratio
    ratio = _log_ratio(fs2 - z if len(z) else [], fs2 - p)
    kd = float(np.real(complex(k) * ratio))
    return zd, pd, kd


# ---------------------------------------------------------------------------
# Sampled transforms: impulse-invariant, step-invariant, matched-z
# ---------------------------------------------------------------------------

def _check_distinct_poles(p: np.ndarray, method: str) -> None:
    """The residue expansion needs simple poles; repeated ones are refused.

    A repeated pole makes Pi_{j!=i}(p_i - p_j) vanish — the expansion is
    undefined, and any code that merely proceeds would ship garbage.  The
    prototype families in this core have simple poles; this guard exists so
    a future family (or a hand-entered spec) fails loudly instead.
    """
    if len(p) < 2:
        return
    d = np.abs(p[:, None] - p[None, :])
    np.fill_diagonal(d, np.inf)
    closest = float(d.min())
    scale = max(1.0, float(np.max(np.abs(p))))
    if closest < 1e-9 * scale:
        raise NotImplementedError(
            f"{method}: repeated analog poles (closest pair {closest:.3e} "
            f"rad/s) — the parallel residue expansion is undefined there; "
            f"this transform requires simple poles")


def _zpk_residues(z: np.ndarray, p: np.ndarray, k: float):
    """Parallel residues of  H(s) = k + sum_i r_i/(s - p_i)  from zpk.

        r_i = K · prod_j (p_i - z_j) / prod_{j != i} (p_i - p_j)

    Scalar products only — no polynomial expansion, so no companion-matrix
    conditioning loss at high order (the lesson of the LC Chebyshev
    restructure applies here too).  The formula is exact for M < N and for
    M == N alike: when the direct term k = K is stripped, the residue of
    the remainder at p_i is still N(p_i)/D'(p_i) because D(p_i) = 0.

    Returns (residues, direct_term); the direct term is K when the analog
    filter is proper-but-not-strictly-proper (M == N — every highpass in
    this core), else 0.
    """
    if len(z) > len(p):
        raise ValueError("more zeros than poles: not a realizable analog filter")
    direct = float(np.real(k)) if len(z) == len(p) else 0.0
    r = np.empty(len(p), dtype=complex)
    for i, pi in enumerate(p):
        num = complex(k) * (np.prod(pi - z) if len(z) else 1.0)
        den = np.prod(pi - np.delete(p, i)) if len(p) > 1 else 1.0
        r[i] = num / den
    return r, direct


def _parallel_ba(const: complex,
                 poles: list[complex],
                 coeffs: list[complex],
                 u_factor: np.ndarray):
    """Common-denominator assembly in u = z^-1 (ascending coefficients).

    The parallel form  H(u) = const + sum_i c_i·u_factor(u)/(1 - q_i·u)
    put over  A(u) = prod_i (1 - q_i·u):

        B(u) = const·A(u) + sum_i c_i·u_factor(u)·A_i(u),
        A_i(u) = A(u)/(1 - q_i·u)

    with every A_i built by *skipping* the i-th factor in the product —
    exact synthetic construction, no polynomial division, no deflation, no
    remainder to police.  ``u_factor`` is the ascending-u numerator factor
    common to every term: ``[1]`` for impulse-invariant (the r/(1 - q·u)
    terms as they stand), ``[1, -1]`` = 1 - u for step-invariant (the
    (1 - z^-1) multiply-back of the ZOH equivalence).

    Returns (B, A), both ascending in u, A[0] = 1.
    """
    A = np.array([1.0 + 0j])
    for q in poles:
        A = np.convolve(A, np.array([1.0 + 0j, -q]))
    B = const * A.copy()
    for i, (c, _q) in enumerate(zip(coeffs, poles)):
        Ai = np.array([1.0 + 0j])
        for j, qj in enumerate(poles):
            if j != i:
                Ai = np.convolve(Ai, np.array([1.0 + 0j, -qj]))
        term = c * np.convolve(u_factor, Ai)
        if len(term) < len(B):
            # impulse-invariant's u_factor = [1] makes every term one
            # degree below A — align the ascending-u arrays before adding
            term = np.concatenate((term,
                                   np.zeros(len(B) - len(term), complex)))
        B = B + term
    return B, A


def _zpk_from_ba(B: np.ndarray, A: np.ndarray, lead: complex):
    """Reported zpk (zeros, gain) of  H(z) = B(u)/A(u),  u = z^-1.

    N(z) = z^N·B(1/z) = B_0·z^N + B_1·z^(N-1) + ... + B_M, degree N - M
    (D(z) = z^N·A(1/z) is monic because A(0) = 1).  The degree decision
    uses the ANALYTIC leading coefficient ``lead`` = H(inf): for strictly
    proper analog prototypes it vanishes exactly, and keeping the noisy
    assembled value (~1e-12 relative) at face value would masquerade as a
    genuine z^N term whose root is garbage far off the plane.  When the
    degree genuinely drops, the zpk honestly carries fewer zeros.
    """
    B = np.real(np.asarray(B, complex))
    N = len(A) - 1
    M = len(B) - 1
    if M > N:
        raise ValueError("degenerate transform: numerator degree exceeds "
                         "denominator — not realizable")
    num_desc = np.concatenate((B, np.zeros(N - M)))
    scale = max(abs(lead), float(np.max(np.abs(num_desc))), 1e-300)
    while len(num_desc) > 1 and abs(num_desc[0]) < 1e-9 * scale:
        num_desc = num_desc[1:]
    if float(np.max(np.abs(num_desc))) < 1e-300:
        raise ValueError("degenerate transform: numerator vanished identically")
    zeros = np.roots(num_desc) if len(num_desc) > 1 else np.array([], dtype=complex)
    gain = float(np.real(num_desc[0]))
    return zeros, gain


def _real_den_sections(pd: np.ndarray):
    """Exact real denominator sections (ascending u) from digital poles.

    Conjugate pairs -> [1, -2·Re q, |q|²]; leftover real poles pair
    together -> [1, -(p1+p2), p1·p2]; an unpaired real pole stands alone
    -> [1, -p].  Pairing the reals maximally leaves floor(N/2) quadratic
    slots, which is the maximum any numerator can ask for — that is the
    feasibility guarantee for the first-fit packer.  Returns a list of
    (factor, capacity) with capacity = factor degree.
    """
    pd = np.asarray(pd, complex)
    secs: list[tuple[np.ndarray, int]] = []
    used = np.zeros(len(pd), dtype=bool)
    for i in range(len(pd)):
        if used[i]:
            continue
        used[i] = True
        q = pd[i]
        if abs(q.imag) > 1e-12 * max(1.0, abs(q)):
            j = -1
            for kk in range(i + 1, len(pd)):
                if not used[kk] and abs(pd[kk] - np.conj(q)) < 1e-9 * (1 + abs(q)):
                    j = kk
                    break
            if j < 0:
                raise ValueError("poles are not conjugate-closed")
            used[j] = True
            secs.append((np.array([1.0, -2.0 * q.real, float(abs(q) ** 2)]), 2))
        else:
            j = -1
            for kk in range(i + 1, len(pd)):
                if not used[kk] and abs(pd[kk].imag) <= 1e-12 * max(1.0, abs(pd[kk])):
                    j = kk
                    break
            if j >= 0:
                used[j] = True
                pr = pd[j].real
                secs.append((np.array([1.0, -(q.real + pr), q.real * pr]), 2))
            else:
                secs.append((np.array([1.0, -q.real]), 1))
    return secs


def _num_pieces_from_roots(x: np.ndarray):
    """Real numerator factors (ascending u, root form) from u-plane roots.

    Conjugate pair (x, x*) -> [|x|², -2·Re x, 1];  real root -> [-x, 1].
    The product of the pieces is the monic factorization of the numerator
    polynomial; the caller scales it back by the leading coefficient.
    Roots within 1e-12 of the real axis are taken as real — the residual
    error is at that level and the pieces stay exactly real.
    """
    x = np.asarray(x, complex)
    pieces: list[np.ndarray] = []
    used = np.zeros(len(x), dtype=bool)
    for i in range(len(x)):
        if used[i]:
            continue
        used[i] = True
        xi = x[i]
        if abs(xi.imag) > 1e-12 * max(1.0, abs(xi)):
            j = -1
            for kk in range(i + 1, len(x)):
                if not used[kk] and abs(x[kk] - np.conj(xi)) < 1e-9 * (1 + abs(xi)):
                    j = kk
                    break
            if j < 0:
                raise ValueError("numerator roots are not conjugate-closed")
            used[j] = True
            pieces.append(np.array([float(abs(xi) ** 2), -2.0 * xi.real, 1.0]))
        else:
            pieces.append(np.array([-float(xi.real), 1.0]))
    return pieces


def _pack_sos(den_secs, pieces, scale: float = 1.0):
    """First-fit pack of numerator pieces into denominator sections -> SOS.

    The cascade product is invariant to the zero-to-section assignment
    (numerator and denominator factors multiply independently), so any
    feasible packing yields the same transfer function.  Pieces are taken
    largest-degree first so quadratics land on quadratic slots; the
    denominator has floor(N/2) quadratic slots (maximal real pairing),
    which is never fewer than the numerator can ask for, so first-fit
    cannot strand a piece.  ``scale`` (the numerator's leading
    coefficient) is folded into the first piece.
    """
    pieces = list(pieces)
    if scale != 1.0:
        if pieces:
            pieces[0] = pieces[0] * scale
        else:
            pieces = [np.array([scale])]
    caps = [cap for (_f, cap) in den_secs]
    assigned: list[list[np.ndarray]] = [[] for _ in den_secs]
    for i in sorted(range(len(pieces)), key=lambda k: -len(pieces[k])):
        piece = pieces[i]
        deg = len(piece) - 1
        for s in range(len(den_secs)):
            used = sum(len(a) - 1 for a in assigned[s])
            if caps[s] - used >= deg:
                assigned[s].append(piece)
                break
        else:
            raise ValueError("numerator degree exceeds denominator — "
                             "not realizable")
    rows = np.zeros((len(den_secs), 6))
    for s, (a_sec, _cap) in enumerate(den_secs):
        b_sec = np.array([1.0 + 0j])
        for fac in assigned[s]:
            b_sec = np.convolve(b_sec, fac)
        b_sec = np.real(b_sec)
        a_sec = np.real(a_sec)
        rows[s, :len(b_sec)] = b_sec[:3]
        rows[s, 3:3 + len(a_sec)] = a_sec[:3]
    return rows


def _sos_from_ba(B: np.ndarray, pd: np.ndarray):
    """SOS cascade of  H(u) = B(u)/A(u)  with  A = prod(1 - q_i·u).

    The denominator sections factor A *exactly* from the mapped poles q
    (no root-finding — the mapped poles are known); the numerator sections
    factor B by root-finding (the assembled B has no closed-form
    factorization).  Root noise (~1e-12 relative) enters the numerator
    only; the identity tests pin the resulting transfer-function error.

    This is deliberately *not* scipy's zpk2sos/tf2sos: both pad a
    degree-short numerator with zeros at the origin, and the factor
    (z - 0) = z vanishes in the u-domain — they silently return H(z)·z
    instead of H(z) whenever H(inf) = 0, which every strictly proper
    sampled transform produces.
    """
    B = np.real(np.asarray(B, complex))
    Bd = B[::-1]
    peak = float(np.max(np.abs(B)))
    if not (math.isfinite(peak) and peak > 0.0):
        raise ValueError("degenerate transform: numerator vanished identically")
    tol = 1e-12 * peak
    i_lead = 0
    while i_lead < len(Bd) - 1 and abs(Bd[i_lead]) < tol:
        i_lead += 1
    lead = float(Bd[i_lead])
    if abs(lead) < tol:
        raise ValueError("degenerate transform: numerator vanished identically")
    roots = np.roots(Bd[i_lead:]) if len(Bd) - i_lead > 1 \
        else np.array([], dtype=complex)
    pieces = _num_pieces_from_roots(roots)
    return _pack_sos(_real_den_sections(pd), pieces, scale=lead)


def _sos_from_zpk_exact(zd: np.ndarray, pd: np.ndarray, gain: float):
    """SOS cascade of the matched-z zpk — exact pieces, no root-finding.

    H_d(z) = gain·prod(z - zd)/prod(z - pd) becomes, in u = z^-1,

        gain·u^(N-M)·prod(1 - zd_i·u) / prod(1 - pd_i·u),

    so the numerator pieces are the delay factors u (one per missing
    degree — the honest representation of zeros at infinity) and the
    exact (1 - zd_i·u) factors, conjugate-grouped into real quadratics.
    Every factor is known in closed form here, so the SOS carries no
    root-finding noise at all.
    """
    zd = np.asarray(zd, complex)
    pd = np.asarray(pd, complex)
    N, M = len(pd), len(zd)
    if M > N:
        raise ValueError("more zeros than poles: not realizable")
    pieces: list[np.ndarray] = [np.array([0.0, 1.0])] * (N - M)
    used = np.zeros(M, dtype=bool)
    for i in range(M):
        if used[i]:
            continue
        used[i] = True
        zi = zd[i]
        if abs(zi.imag) > 1e-12 * max(1.0, abs(zi)):
            j = -1
            for kk in range(i + 1, M):
                if not used[kk] and abs(zd[kk] - np.conj(zi)) < 1e-9 * (1 + abs(zi)):
                    j = kk
                    break
            if j < 0:
                raise ValueError("zeros are not conjugate-closed")
            used[j] = True
            pieces.append(np.array([1.0, -2.0 * zi.real, float(abs(zi) ** 2)]))
        else:
            pieces.append(np.array([1.0, -float(zi.real)]))
    return _pack_sos(_real_den_sections(pd), pieces, scale=float(gain))


def impulse_invariance_zpk(z: np.ndarray, p: np.ndarray, k: float, fs: float):
    """Impulse-invariant transform (parallel/residue form) — zpk level.

    Standard DSP scaling: ``h_d[n] = T·h_a(nT)`` with ``T = 1/fs`` (so
    ``H_d(e^{jωT}) ≈ H_a(jω)`` with 0 dB passband gain independent of ``fs``).
    Each residue term ``r_i/(s - p_i)`` maps to ``(T·r_i)/(1 - e^{p_i T} z^-1)``
    and a direct feedthrough ``k`` becomes ``k·delta[n]`` (already dimensionless).

    Returns (zeros, poles, gain, sos) with q_i = e^{p_i T}.
    """
    if not (math.isfinite(fs) and fs > 0):
        raise ValueError("fs must be positive and finite")
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    _check_distinct_poles(p, "impulse-invariant")
    r, direct = _zpk_residues(z, p, k)
    r_scaled = r / fs
    q = np.exp(p / fs)
    B, A = _parallel_ba(complex(direct), list(q), list(r_scaled),
                        np.array([1.0 + 0j]))
    zeros, gain = _zpk_from_ba(B, A, lead=complex(direct) + np.sum(r_scaled))
    sos = _sos_from_ba(B, q)
    return zeros, q, gain, sos


def step_invariance_zpk(z: np.ndarray, p: np.ndarray, k: float, fs: float):
    """Step-invariant (zero-order-hold-equivalent) transform — zpk level.

    The digital unit-step response equals the analog one at every sample
    point, exactly.  Construction (the manual's route): apply the
    impulse-invariant residue machinery to the *step* response, i.e. to
    G(s) = F_tilde(s)/s where F_tilde = H_a - k is the strictly proper
    part, then multiply back by (1 - z^-1):

        G(s) = r_0/s + sum_i (r_i/p_i)/(s - p_i)      (r_0 = F_tilde(0),
                                                        present iff != 0)
        S(z) = (k + r_0)·z/(z - 1) + sum_i (r_i/p_i)·z/(z - q_i)
        H(z) = (1 - z^-1)·S(z) = (k + r_0) + sum_i (r_i/p_i)·(z-1)/(z-q_i)

    The s = 0 pole of G carries the analog step-response final value; the
    k jump of a proper-but-not-strictly-proper analog (highpass) lands at
    n = 0 exactly like the analog step's discontinuity.

    Returns (zeros, poles, gain, sos) with q_i = e^{p_i T}.
    """
    if fs <= 0:
        raise ValueError("fs must be positive")
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    _check_distinct_poles(p, "step-invariant")
    r, direct = _zpk_residues(z, p, k)
    # G = F_tilde/s: residues at the analog poles are r_i/p_i (prototype
    # poles are never at the origin in this core — guarded below); the
    # origin pole exists iff F_tilde(0) = H_a(0) - k != 0.
    if np.any(np.abs(p) < 1e-12):
        raise NotImplementedError(
            "step-invariant: an analog pole at the origin collides with "
            "G(s) = F(s)/s — the expansion is undefined")
    ha0 = complex(k) * ((np.prod(-z) if len(z) else 1.0) / np.prod(-p))
    ft0 = ha0 - direct                    # F_tilde(0) = H_a(0) - k
    r0 = ft0 if abs(ft0) > 1e-12 else 0.0
    q = np.exp(p / fs)
    coeffs = list(r / p)
    const = complex(direct + r0)
    B, A = _parallel_ba(const, list(q), coeffs, np.array([1.0, -1.0]))
    zeros, gain = _zpk_from_ba(B, A, lead=const + np.sum(coeffs))
    sos = _sos_from_ba(B, q)
    return zeros, q, gain, sos


def _zpk_log_mag(s: np.ndarray, z: np.ndarray, p: np.ndarray, k: float) -> np.ndarray:
    """log|H_a(s)| of k·prod(s - z_i)/prod(s - p_i) without float64 overflow."""
    s = np.asarray(s, dtype=complex)
    ak = abs(complex(k))
    if ak == 0.0:
        return np.full(s.shape, -np.inf, dtype=float)
    out = np.full(s.shape, math.log(ak), dtype=float)
    with np.errstate(divide="ignore"):
        for zi in z:
            out += np.log(np.abs(s - zi))
        for pi in p:
            out -= np.log(np.abs(s - pi))
    return out


def _zpk_val_z(zd_pt: complex, zd: np.ndarray, pd: np.ndarray) -> complex:
    """Unit-gain digital zpk value at a point of the z-plane."""
    num = 1.0 + 0j
    for zi in zd:
        num *= (zd_pt - zi)
    den = 1.0 + 0j
    for pi in pd:
        den *= (zd_pt - pi)
    return num / den


def matched_z_zpk(z: np.ndarray, p: np.ndarray, k: float, fs: float):
    """Matched-z (pole-zero) transform — zpk level.

    Every analog pole *and zero* maps individually, ``z_d = e^{s_a T}``.
    Gain is matched to the analog filter's maximum gain inside the digital
    Nyquist band ``[0, fs/2]`` (log-domain evaluation — no overflow at high
    order, and never places the anchor above Nyquist where HP filters alias).

    Returns (zeros, poles, gain, sos, anchor_hz).
    """
    if not (math.isfinite(fs) and fs > 0):
        raise ValueError("fs must be positive and finite")
    z = np.asarray(z, dtype=complex)
    p = np.asarray(p, dtype=complex)
    if len(p) == 0:
        raise ValueError("matched-z needs at least one analog pole")
    zd = np.exp(z / fs)
    pd = np.exp(p / fs)

    # Scan [0, pi*fs] (DC through Nyquist) in log-magnitude so neither high
    # order nor high-pass filters overflow or alias above Nyquist.
    w_nyq = math.pi * fs
    w_scale = min(float(np.max(np.abs(p))), w_nyq)
    w_lo = max(w_scale * 1e-6, w_nyq * 1e-9)
    w_log = np.geomspace(w_lo, w_nyq, 16000)
    w_lin = np.linspace(0.0, w_nyq, 4001)
    w = np.unique(np.concatenate(([0.0], w_log, w_lin, [w_nyq])))
    log_mag = _zpk_log_mag(1j * w, z, p, k)
    i_best = int(np.argmax(log_mag))
    best_lm = float(log_mag[i_best])
    if not math.isfinite(best_lm):
        raise ValueError("matched-z: the analog filter has zero or non-finite "
                         "maximum gain — no gain anchor exists")
    gain_a = math.exp(best_lm)

    # Parabolic refinement for interior peaks (keep exact DC/Nyquist endpoints).
    w_anchor = float(w[i_best])
    if 0 < i_best < len(w) - 1 and w[i_best - 1] > 0.0:
        x0, x1, x2 = math.log(w[i_best - 1]), math.log(w[i_best]), math.log(w[i_best + 1])
        y0, y1, y2 = float(log_mag[i_best - 1]), float(log_mag[i_best]), float(log_mag[i_best + 1])
        denom = (x0 - x1) * (x0 - x2) * (x1 - x2)
        if abs(denom) > 1e-300:
            a_coef = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denom
            b_coef = (x2**2 * (y0 - y1) + x1**2 * (y2 - y0) + x0**2 * (y1 - y2)) / denom
            if a_coef < -1e-18:
                xv = -b_coef / (2.0 * a_coef)
                if x0 <= xv <= x2:
                    w_cand = math.exp(xv)
                    lm_cand = float(_zpk_log_mag(np.array([1j * w_cand]), z, p, k)[0])
                    if math.isfinite(lm_cand) and lm_cand >= best_lm:
                        w_anchor = w_cand
                        gain_a = math.exp(lm_cand)
    f_anchor = w_anchor / (2.0 * np.pi)

    za = np.exp(1j * w_anchor / fs)
    h_unit = _zpk_val_z(za, zd, pd)
    if abs(h_unit) <= 1e-14:
        raise ValueError(
            "matched-z: a mapped zero sits exactly at the gain anchor — "
            "the anchor cannot carry gain")
    gain = gain_a / abs(h_unit)
    sos = _sos_from_zpk_exact(zd, pd, gain)
    return zd, pd, float(gain), sos, float(f_anchor)


# ---------------------------------------------------------------------------
# Unified digital filter result
# ---------------------------------------------------------------------------

@dataclass
class DigitalFilter:
    """A designed digital filter: FIR taps or IIR SOS (+ digital zpk)."""

    kind: str                      # "fir" | "iir"
    fs: float
    taps: np.ndarray | None = None             # FIR: impulse response
    sos: np.ndarray | None = None              # IIR: second-order sections
    zeros: np.ndarray | None = None            # IIR: digital z-plane zeros
    poles: np.ndarray | None = None            # IIR: digital z-plane poles
    gain: float = 1.0
    approx: Approximation | None = None
    ftype: FilterType | None = None
    order: int = 0
    window: str | None = None
    info: dict = field(default_factory=dict)

    # -- response ----------------------------------------------------------

    def response(self, f_hz: np.ndarray | None = None,
                 points: int = 2000) -> FrequencyResponse:
        """Evaluate mag/phase/group-delay over [0, fs/2] (Hz)."""
        if f_hz is None:
            f_hz = np.linspace(0.0, self.fs / 2, points)
        f_hz = np.atleast_1d(np.asarray(f_hz, dtype=float))
        if not np.all(np.isfinite(f_hz)):
            raise ValueError("digital frequencies must be finite")
        if np.any(f_hz < 0) or np.any(f_hz > self.fs / 2 + 1e-9):
            raise ValueError("digital frequencies must lie in [0, fs/2]")
        w = 2.0 * np.pi * f_hz / self.fs          # rad/sample
        if self.kind == "fir":
            h = np.asarray(self.taps, dtype=float)
            _, h_eval = _sig.freqz(h, [1.0], worN=w)
        else:
            z = np.exp(1j * w)
            h_eval = np.ones(len(z), dtype=complex)
            for row in np.atleast_2d(self.sos):
                b, a = row[0:3], row[3:6]
                h_eval *= (b[0] + b[1] * z ** -1 + b[2] * z ** -2) / \
                          (a[0] + a[1] * z ** -1 + a[2] * z ** -2)
        mag_db = 20.0 * np.log10(np.maximum(np.abs(h_eval), 1e-12))
        phase_deg = np.degrees(np.unwrap(np.angle(h_eval)))
        # Group delay: tau = -d(phi)/d(omega) in samples, /fs for seconds.
        omega = w
        if len(omega) >= 2:
            with np.errstate(divide="ignore", invalid="ignore"):
                dphi = np.gradient(np.unwrap(np.angle(h_eval)), omega)
                gd = -dphi / self.fs
        else:
            gd = np.zeros(len(omega))
        gd = np.where(np.isfinite(gd), gd, 0.0)
        return FrequencyResponse(w=omega * self.fs, f_hz=f_hz,
                                 mag_db=mag_db, phase_deg=phase_deg,
                                 group_delay=gd)

    # -- metrics -------------------------------------------------------------

    def metrics(self) -> dict:
        """Passband/stopband summary + group delay (FIR: linear-phase check)."""
        out: dict = {}
        if self.kind == "fir":
            n = len(self.taps)
            out["group_delay_samples"] = (n - 1) / 2.0
            out["taps"] = n
        else:
            out["sections"] = int(np.atleast_2d(self.sos).shape[0])
            out["poles_inside_unit_circle"] = bool(
                np.all(np.abs(self.poles) < 1.0))
        return out

    def describe(self) -> str:
        if self.kind == "fir":
            head = (f"FIR {self.ftype.value if self.ftype else 'lowpass'} "
                    f"{self.order}-tap windowed-sinc, {self.window} window, "
                    f"fs={self.fs:g} Hz")
            if self.info.get("cutoff2_hz"):
                head += (f", edges {self.info['cutoff_hz']:g}.."
                         f"{self.info['cutoff2_hz']:g} Hz")
            else:
                head += f", cutoff {self.info.get('cutoff_hz'):g} Hz"
            return head
        approx = self.approx.value if self.approx else "iir"
        method = self.info.get("method", "bilinear")
        tag = "bilinear, prewarped" if method == "bilinear" else method
        head = (f"IIR {approx} {self.ftype.value if self.ftype else ''} "
                f"N={self.order}, fs={self.fs:g} Hz "
                f"({tag})")
        if self.info.get("cutoff2_hz"):
            head += (f", edges {self.info['cutoff_hz']:g}.."
                     f"{self.info['cutoff2_hz']:g} Hz")
        else:
            head += f", cutoff {self.info.get('cutoff_hz'):g} Hz"
        return head

    def time_response(self, kind: str = "step", n: int = 1001):
        """Unit step (``kind="step"``) or impulse (``"impulse"``) response.

        Returns a :class:`filterbench.core.timedomain.TimeResponse` whose
        ``t`` axis is in seconds (sample index / fs).  FIR responses are
        exact convolutions with the tap train; IIR responses run the SOS
        cascade through ``sosfilt`` (section-chained state, no polynomial
        expansion, so no overflow at any order).
        """
        from .core.timedomain import TimeResponse

        if kind not in ("step", "impulse"):
            raise ValueError(f"kind must be 'step' or 'impulse', got {kind!r}")
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
            raise ValueError(f"n must be a positive integer, got {n!r}")
        n = int(n)
        x = np.ones(n) if kind == "step" else np.zeros(n)
        if kind == "impulse":
            x[0] = 1.0
        if self.kind == "fir":
            y = _sig.lfilter(self.taps, np.array([1.0]), x)
        else:
            y = _sig.sosfilt(self.sos, x)
        return TimeResponse(t=np.arange(n) / self.fs, y=np.asarray(y))


# ---------------------------------------------------------------------------
# IIR design
# ---------------------------------------------------------------------------

def design_iir(spec: FilterSpec, fs: float,
               method: str = "bilinear") -> DigitalFilter:
    """Digital IIR from an analog prototype, by the chosen digitization.

    ``spec.cutoff_hz``/``cutoff2_hz`` are *digital* frequencies in Hz.

    With ``method="bilinear"`` (default) they are prewarped so the realized
    digital filter hits them exactly.  With a sampled transform
    (``impulse-invariant``, ``step-invariant``, ``matched-z``) there is no
    exact frequency anchor — the analog prototype is designed *as
    specified* and sampled, so every critical frequency must lie in
    (0, fs/2) and the realized response deviates from the analog shape by
    the method's inherent distortion (aliasing for impulse/step-invariant,
    singularity-mapping warp for matched-z).  ``describe()`` and
    ``info["method"]`` disclose which transform produced the filter.
    """
    if method not in DIGITAL_METHODS:
        raise ValueError(
            f"method must be one of {DIGITAL_METHODS}, got {method!r}")

    info = {"cutoff_hz": spec.cutoff_hz,
            "cutoff2_hz": spec.cutoff2_hz,
            "rp_db": spec.rp_db, "rs_db": spec.rs_db,
            "asymmetric": spec.asymmetric, "order_hi": spec.order_hi,
            "method": method, "gain_anchor_hz": None}

    if method == "bilinear":
        # Prewarp the digital edges to analog rad/s, then back to "analog
        # Hz" so the core's spec-driven denormalization does the scaling.
        wa = prewarp(spec.cutoff_hz, fs)
        analog_cutoff_hz = wa / (2.0 * np.pi)
        cutoff2 = None
        if spec.is_band:
            wb = prewarp(spec.cutoff2_hz, fs)
            cutoff2 = wb / (2.0 * np.pi)
        # The stopband edge is also a digital frequency: prewarp it too, so
        # an auto-order search runs entirely in the prewarped analog domain
        # and the bilinear transform maps the realized edge back exactly.
        fstop_a = None
        if spec.fstop_hz is not None:
            fstop_a = prewarp(spec.fstop_hz, fs) / (2.0 * np.pi)

        analog_spec = FilterSpec(
            approx=spec.approx, ftype=spec.ftype, order=spec.order,
            cutoff_hz=analog_cutoff_hz, cutoff2_hz=cutoff2,
            rp_db=spec.rp_db, rs_db=spec.rs_db, fstop_hz=fstop_a,
            asymmetric=spec.asymmetric, order_hi=spec.order_hi,
        )
        proto = design_prototype(analog_spec)
        zd, pd, kd = bilinear_zpk(proto.zeros, proto.poles, proto.gain, fs)
        # Bilinear preserves the degree (len(zeros) == len(poles): every
        # zero at infinity lands at z = -1), so scipy's zpk2sos is safe on
        # this path.  The sampled transforms do NOT use it: they routinely
        # produce H(inf) = 0 (degree-short numerator), and both of scipy's
        # sectionizers pad that shortfall with zeros at the origin — whose
        # (z - 0) = z factor vanishes in the u = z^-1 domain — silently
        # returning H(z)·z instead of H(z).  Each sampled transform builds
        # its own SOS from exact u-domain factors instead.
        sos = _sig.zpk2sos(zd, pd, kd)
    else:
        # Sampled transforms: no prewarping — the analog prototype is the
        # design; every critical frequency must sit below Nyquist or the
        # sampled response aliases beyond recognition of the design.
        for f in (spec.cutoff_hz, spec.cutoff2_hz, spec.fstop_hz):
            if f is not None and not 0.0 < f < fs / 2.0:
                raise ValueError(
                    f"{method}: critical frequencies must lie in (0, fs/2) "
                    f"= (0, {fs / 2.0:g}) Hz — at or above Nyquist the "
                    f"sampled response aliases beyond recognition")
        proto = design_prototype(spec)
        if method == "impulse-invariant":
            zd, pd, kd, sos = impulse_invariance_zpk(
                proto.zeros, proto.poles, proto.gain, fs)
        elif method == "step-invariant":
            zd, pd, kd, sos = step_invariance_zpk(
                proto.zeros, proto.poles, proto.gain, fs)
        else:  # matched-z
            zd, pd, kd, sos, anchor = matched_z_zpk(
                proto.zeros, proto.poles, proto.gain, fs)
            info["gain_anchor_hz"] = anchor

    return DigitalFilter(
        kind="iir", fs=fs, sos=np.atleast_2d(sos),
        zeros=zd, poles=pd, gain=kd,
        approx=spec.approx, ftype=spec.ftype, order=len(proto.poles),
        info=info,
    )


# ---------------------------------------------------------------------------
# FIR design (windowed-sinc)
# ---------------------------------------------------------------------------

def window_taps(n: int, kind: str = "hamming", beta: float | None = None) -> np.ndarray:
    """Symmetric window of length n (same convention as scipy.signal.get_window)."""
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("window length must be >= 1")
    if kind not in WINDOWS:
        raise ValueError(f"unknown window {kind!r}; choose from {WINDOWS}")
    if kind == "kaiser":
        if beta is None or not (math.isfinite(beta) and beta >= 0.0):
            raise ValueError("kaiser window needs finite non-negative beta")
    if kind == "rectangular" or n == 1:
        return np.ones(int(n))
    m = np.arange(int(n))
    x = 2.0 * np.pi * m / (n - 1)
    if kind == "hann":
        return 0.5 - 0.5 * np.cos(x)
    if kind == "hamming":
        return 0.54 - 0.46 * np.cos(x)
    if kind == "blackman":
        return 0.42 - 0.5 * np.cos(x) + 0.08 * np.cos(2.0 * x)
    # Kaiser: use exponentially-scaled i0e so beta >= 710 never overflows to NaN
    arg = beta * np.sqrt(np.maximum(1.0 - ((m - (n - 1) / 2) / ((n - 1) / 2)) ** 2, 0.0))
    return (_sp.i0e(arg) / _sp.i0e(beta)) * np.exp(arg - beta)


def design_fir(numtaps: int, cutoff_hz: float, fs: float,
               window: str = "hamming", beta: float | None = None,
               ftype: FilterType = FilterType.LOWPASS,
               cutoff2_hz: float | None = None,
               scale: bool = True) -> DigitalFilter:
    """Windowed-sinc FIR design (linear phase)."""
    if isinstance(numtaps, bool) or not isinstance(numtaps, (int, np.integer)) or numtaps < 1:
        raise ValueError("numtaps must be >= 1")
    if window not in WINDOWS:
        raise ValueError(f"window must be one of {WINDOWS}")
    if not (math.isfinite(fs) and fs > 0.0):
        raise ValueError("fs must be positive and finite")
    ftype = FilterType(ftype)  # tolerate plain strings from UI layers
    nyq = fs / 2.0
    if not (math.isfinite(cutoff_hz) and 0 < cutoff_hz < nyq):
        raise ValueError("cutoff must lie in (0, fs/2)")
    is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
    if is_band:
        if cutoff2_hz is None or not (math.isfinite(cutoff2_hz) and cutoff_hz < cutoff2_hz < nyq):
            raise ValueError("band FIR needs cutoff < cutoff2 < fs/2")

    # Passbands in half-cycle units, as (left, right) edge pairs.
    f1 = cutoff_hz / nyq
    f2 = (cutoff2_hz / nyq) if is_band else None
    if ftype is FilterType.LOWPASS:
        bands = [(0.0, f1)]
    elif ftype is FilterType.HIGHPASS:
        bands = [(f1, 1.0)]
    elif ftype is FilterType.BANDPASS:
        bands = [(f1, f2)]
    else:  # BANDSTOP
        bands = [(0.0, f1), (f2, 1.0)]

    # Nyquist-passing responses need odd length (type II forces H(Nyq) = 0).
    passes_nyquist = any(right == 1.0 for _, right in bands)
    if passes_nyquist and numtaps % 2 == 0:
        raise ValueError(
            "highpass/bandstop need an odd number of taps (an even-length "
            "linear-phase FIR has a forced zero at Nyquist)")

    m = np.arange(numtaps, dtype=float) - 0.5 * (numtaps - 1)
    h = np.zeros(numtaps)
    for left, right in bands:
        h += right * np.sinc(right * m) - left * np.sinc(left * m)
    h *= window_taps(numtaps, window, beta)

    if scale:
        left, right = bands[0]
        if left == 0.0:
            scale_freq = 0.0
        elif right == 1.0:
            scale_freq = 1.0
        else:
            scale_freq = 0.5 * (left + right)
        denom = float(np.sum(h * np.cos(np.pi * m * scale_freq)))
        if not (math.isfinite(denom) and abs(denom) > 1e-15):
            raise ValueError(
                f"FIR passband gain vanishes for numtaps={numtaps}, "
                f"window={window!r} — use >= 3 taps or a non-vanishing window")
        h = h / denom

    return DigitalFilter(
        kind="fir", fs=fs, taps=h, ftype=ftype, order=numtaps, window=window,
        info={"cutoff_hz": cutoff_hz, "cutoff2_hz": cutoff2_hz,
              "beta": beta, "scale": scale},
    )