"""Chebyshev Type-I LC ladder synthesis by Cauer spectral-factor extraction.

Spec
----
A doubly-terminated lossless ladder realizing the equiripple transducer gain

    G_T(w) = 1 / (1 + eps^2 * C_N^2(w/wc)),   eps = sqrt(10^(Rp/10) - 1)

with C_N the N-th Chebyshev polynomial.  g-values are normalized to
R_S = 1 ohm and wc = 1 rad/s; the load g_{N+1} is an *output* of the
synthesis, not an assumption (see step 3).

Derivation
----------
1. **Poles.**  1 + eps^2 C_N^2(s/j) = 0  <=>  C_N(s/j) = +-j/eps.
   Writing s/j = cosh(b + j·phi) and solving gives the N left-half-plane
   poles

       p_k = -sinh(b)·sin(phi_k) + j·cosh(b)·cos(phi_k),
       b   = arcsinh(1/eps)/N,   phi_k = (2k-1)·pi/(2N),  k = 1..N.

   (N = 1 collapses to the single real pole -1/eps: sinh(arcsinh(1/eps))
   = 1/eps exactly.)

2. **Spectral factor.**  P(s) = prod_k (s - p_k) is monic, real, Hurwitz,
   and the even polynomial factorizes as
   1 + eps^2 C_N^2(s/j) = kappa·P(s)·P(-s)  with  kappa = eps^2·4^(N-1)
   (both pinned numerically in the test-suite).  The reflection coefficient
   of the *series-L-first* ladder is then

       S11(s) = j^N · C_N(s/j) / (2^(N-1) · P(s)),

   whose on-axis magnitude is eps|C_N|/sqrt(1 + eps^2 C_N^2) and whose
   high-frequency value is S11(inf) = +1 — the signature of a series
   inductor at the input (Z_in(inf) = inf).  Its zeros, the roots of
   C_N(s/j), are the reflection zeros: for odd N one sits at the origin
   (hence a perfect DC match), for even N none does.

3. **Cauer expansion.**  Z_in = (1 + S11)/(1 - S11) is positive-real; its
   continued-fraction expansion about s = inf peels off g_1 (series L),
   then g_2 (shunt C), alternating.  The constant left when the expansion
   terminates *is the load resistance*.  Odd N leaves 1 (equal terminations,
   G_T(0) = 0 dB).  Even N leaves (sqrt(1+eps^2) + eps)^2, because an
   even-order equiripple response has its passband *minimum* at DC while
   any lossless DC-through ladder forces G_T(0) = 4 R_S R_L/(R_S+R_L)^2 —
   equal terminations would make even-order Chebyshev unrealizable.  This
   module checks the remainder against that closed form at synthesis time
   and raises rather than ship a mismatched ladder.

Cross-checks (tests/test_lc_chebyshev.py)
-----------------------------------------
* the published recursion (Bowick / Engineering LibreTexts):
  beta = ln coth(R_dB·ln10/40), gamma = sinh(beta/(2N)),
  a_k = sin((2k-1)pi/(2N)), b_k = gamma^2 + sin^2(kpi/N),
  g_1 = 2a_1/gamma, g_k = 4·a_{k-1}·a_k/(b_{k-1}·g_{k-1}),
  g_{N+1} = coth^2(beta/4) for even N (identically (sqrt(1+eps^2)+eps)^2);
* reference anchors: N=4, 0.5 dB ripple ->
  [1.67031, 1.19256, 2.36611, 0.84186], R_L = 1.98406;
* ABCD re-analysis of the built ladder against the defining G_T;
* the closed-form load resistance to ~1e-10 relative.
"""
from __future__ import annotations

import math

import numpy as np

from .lc import LCLadder, LCElement, ladder_gt_db

__all__ = ["LCSynthesisError", "chebyshev_g", "chebyshev_lowpass",
           "chebyshev_highpass", "verify_chebyshev", "chebyshev_t_real"]


class LCSynthesisError(RuntimeError):
    """The synthesis self-check failed — no ladder is returned on doubt."""


# ---------------------------------------------------------------------------
# polynomial helpers (descending coefficients; complex-capable)
# ---------------------------------------------------------------------------

def _strip(c: np.ndarray, tol: float = 1e-11) -> np.ndarray:
    """Drop leading (highest-degree) near-zero coefficients; no rescaling."""
    c = np.asarray(c, dtype=complex)
    scale = float(np.max(np.abs(c)))
    if scale == 0.0:
        raise LCSynthesisError("zero polynomial in extraction")
    i = 0
    while i < len(c) - 1 and abs(c[i]) < tol * scale:
        i += 1
    return c[i:]


def _xmul(p: np.ndarray) -> np.ndarray:
    """Multiply polynomial (descending coefficients) by s: append a zero.

    Descending order is [c_deg, ..., c_1, c_0]; x·p shifts every exponent
    up by one, so the new trailing (constant) coefficient is 0.
    """
    return np.concatenate((np.asarray(p, dtype=complex), [0.0 + 0.0j]))


# ---------------------------------------------------------------------------
# Chebyshev polynomials
# ---------------------------------------------------------------------------

def _cheb_t_desc(n: int) -> np.ndarray:
    """Descending coefficients of C_N(x) via the three-term recurrence."""
    if n < 0:
        raise ValueError("order must be >= 0")
    if n == 0:
        return np.array([1.0])
    if n == 1:
        return np.array([1.0, 0.0])
    a, b = np.array([1.0]), np.array([1.0, 0.0])     # C_0, C_1
    for _ in range(1, n):
        bx = _xmul(b)                                # 2x·C_m, descending
        c = 2.0 * bx - _pad(a, len(bx))              # ... minus C_{m-1}
        a, b = b, c
    return b


def _pad(p: np.ndarray, length: int) -> np.ndarray:
    """Left-pad (high-order side) with zeros to *length* (descending order)."""
    if len(p) > length:
        raise ValueError("cannot pad to a shorter polynomial")
    out = np.zeros(length, dtype=p.dtype)
    out[length - len(p):] = p
    return out


# (-j)^m cycles with period 4 — kept exact (no complex pow round-off).
_J_CYCLE = np.array([1.0 + 0.0j, -1.0j, -1.0 + 0.0j, 1.0j])
_I_CYCLE = np.array([1.0 + 0.0j, 1.0j, -1.0 + 0.0j, -1.0j])


def _cn_in_s(n: int) -> np.ndarray:
    """Descending coefficients of C_N(s/j) as a polynomial in s (complex).

    x = s/j  =>  x^m = (-j)^m s^m.
    """
    cd = _cheb_t_desc(n)
    powers = np.arange(len(cd) - 1, -1, -1)
    return cd * _J_CYCLE[powers % 4]


def chebyshev_t_real(n: int, x) -> np.ndarray:
    """C_N(x) for real x: cos(N·arccos x) inside the band, cosh(N·arccosh
    |x|)·(±1)^N outside (C_N(-x) = (-1)^N C_N(x); arccosh needs x >= 1)."""
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    out = np.empty_like(x)
    inside = ax <= 1.0
    out[inside] = np.cos(n * np.arccos(x[inside]))
    outside = ~inside
    out[outside] = np.cosh(n * np.arccosh(ax[outside]))
    neg_out = outside & (x < 0)
    out[neg_out] *= (-1.0) ** n          # C_N(-x) = (-1)^N C_N(x)
    return out


# ---------------------------------------------------------------------------
# poles and the Cauer extraction
# ---------------------------------------------------------------------------

def _poles(n: int, eps: float) -> np.ndarray:
    """Left-half-plane poles of the Chebyshev spectral factor (step 1)."""
    b = math.asinh(1.0 / eps) / n
    k = np.arange(1, n + 1)
    phi = (2 * k - 1) * np.pi / (2 * n)
    return (-math.sinh(b) * np.sin(phi)
            + 1j * math.cosh(b) * np.cos(phi))


def _cauer_extract(num: np.ndarray, den: np.ndarray,
                   n: int) -> tuple[list[complex], complex]:
    """Continued-fraction expansion of num/den about s = inf.

    Peels n reactances (series L, shunt C, alternating) and returns the
    g-values plus the terminating constant — the normalized load resistance.

    Polynomials are only ever *stripped* of leading zeros, never monicized:
    each g_k is a ratio of leading coefficients and monicizing one side of
    the pair would corrupt every subsequent ratio.  Numerical growth is
    controlled by *balancing* — dividing numerator and denominator by the
    same scalar, which leaves the rational function (and every ratio)
    untouched.
    """
    z_num = _strip(np.asarray(num, dtype=complex))
    z_den = _strip(np.asarray(den, dtype=complex))
    gs: list[complex] = []
    for k in range(1, n + 1):
        if k % 2:                                    # series element
            if len(z_num) != len(z_den) + 1:
                raise LCSynthesisError(
                    f"element {k}: expected a pole at infinity in Z_in "
                    "(wrong S11 branch or non-ladder realizable response)")
            gk = z_num[0] / z_den[0]
            gs.append(gk)
            # Z <- Z - gk·s
            z_num = _strip(z_num - gk * _xmul(z_den))
        else:                                        # shunt element
            y_num, y_den = z_den, z_num              # Y = 1/Z
            if len(y_num) != len(y_den) + 1:
                raise LCSynthesisError(
                    f"element {k}: expected a pole at infinity in Y_in "
                    "(degenerate ladder structure)")
            gk = y_num[0] / y_den[0]
            gs.append(gk)
            # Z <- 1 / (Y - gk·s)
            z_num = y_den
            z_den = _strip(y_num - gk * _xmul(y_den))
        scale = max(float(np.max(np.abs(z_num))), float(np.max(np.abs(z_den))))
        if scale == 0.0:
            raise LCSynthesisError("zero polynomial in extraction")
        z_num, z_den = z_num / scale, z_den / scale  # ratio-preserving
    z_num, z_den = _strip(z_num), _strip(z_den)
    if len(z_num) != 1 or len(z_den) != 1:
        raise LCSynthesisError(
            "expansion did not terminate in a resistance — response is not "
            "realizable as an LC ladder")
    return gs, z_num[0] / z_den[0]


def _real_positive(name: str, z: complex, tol: float = 1e-7) -> float:
    """Guard: synthesis intermediates must be real and positive."""
    if abs(z.imag) > tol * max(1.0, abs(z.real)):
        raise LCSynthesisError(f"{name} is not real: {z}")
    if z.real <= 0.0:
        raise LCSynthesisError(f"{name} must be positive, got {z.real}")
    return float(z.real)


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def chebyshev_g(n: int, rp_db: float) -> tuple[np.ndarray, float]:
    """Normalized Chebyshev Type-I lowpass ladder g-values.

    Returns ``(g[1..N], g_{N+1})`` with g_0 = 1 (source).  Odd N:
    g_{N+1} = 1 (equal terminations).  Even N:
    g_{N+1} = (sqrt(1+eps^2)+eps)^2 — the even-order equiripple response
    has its passband minimum at DC, which a lossless DC-through ladder can
    only deliver with unequal terminations (G_T(0) = 4R_S·R_L/(R_S+R_L)^2).

    Raises
    ------
    LCSynthesisError
        if any intermediate is non-real/non-positive or the terminated
        remainder disagrees with the closed-form load resistance.
    """
    if not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("order must be a positive integer")
    if not math.isfinite(rp_db) or rp_db <= 0.0:
        raise ValueError("rp_db must be positive and finite")
    eps = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)

    poles = _poles(int(n), eps)
    if np.any(poles.real >= 0.0):
        raise LCSynthesisError("pole pattern is not Hurwitz")
    p_poly = np.poly(poles).real                     # monic, real, descending

    # S11 = j^N C_N(s/j) / (2^(N-1) P(s));  Z_in = (1+S11)/(1-S11)
    cn = _cn_in_s(int(n))
    num_s11 = _I_CYCLE[int(n) % 4] * cn
    den_s11 = (2.0 ** (int(n) - 1)) * p_poly.astype(complex)
    z_num = den_s11 + num_s11
    z_den = den_s11 - num_s11

    gs, r_load = _cauer_extract(z_num, z_den, int(n))
    g = np.array([_real_positive(f"g_{k}", gk) for k, gk in enumerate(gs, 1)])
    rl = _real_positive("g_{N+1} (load)", r_load)

    # Independent closed-form self-check (derivation step 3).
    expect = 1.0 if n % 2 else (math.sqrt(1.0 + eps * eps) + eps) ** 2
    if abs(rl - expect) > 1e-8 * expect:
        raise LCSynthesisError(
            f"load resistance {rl!r} disagrees with the closed form "
            f"{expect!r} — synthesis inconsistency, refusing to ship")
    return g, rl


def chebyshev_lowpass(n: int, r0: float, rp_db: float,
                      fc: float) -> LCLadder:
    """Chebyshev Type-I lowpass LC ladder (series L first).

    Denormalization: odd k -> L_series = g_k·R_0/wc; even k ->
    C_shunt = g_k/(R_0·wc).  For even N the load is
    R_L = (sqrt(1+eps^2)+eps)^2·R_0 — that is part of the design, not an
    error; the cutoff fc is the first -rp_db point (the band edge).
    """
    if r0 <= 0 or fc <= 0:
        raise ValueError("r0 and fc must be positive")
    g, rl = chebyshev_g(n, rp_db)
    wc = 2.0 * math.pi * fc
    els: list[LCElement] = []
    for k, gk in enumerate(g, start=1):
        if k % 2:
            els.append(LCElement("L_series", float(gk) * r0 / wc))
        else:
            els.append(LCElement("C_shunt", float(gk) / (r0 * wc)))
    return LCLadder(els, r0, rl * r0, fc, int(n), "lowpass")


def chebyshev_highpass(n: int, r0: float, rp_db: float,
                       fc: float) -> LCLadder:
    """Chebyshev Type-I highpass LC ladder (series C first, lowpass dual).

    Frequency-inversion dual: series L <-> shunt C with reciprocal values;
    terminations unchanged.  The band edge fc is the first -rp_db point
    from above.
    """
    if r0 <= 0 or fc <= 0:
        raise ValueError("r0 and fc must be positive")
    g, rl = chebyshev_g(n, rp_db)
    wc = 2.0 * math.pi * fc
    els: list[LCElement] = []
    for k, gk in enumerate(g, start=1):
        if k % 2:
            els.append(LCElement("C_series", 1.0 / (float(gk) * r0 * wc)))
        else:
            els.append(LCElement("L_shunt", r0 / (float(gk) * wc)))
    return LCLadder(els, r0, rl * r0, fc, int(n), "highpass")


def verify_chebyshev(ladder: LCLadder, f_hz, rp_db: float,
                     tol_db: float = 1e-8) -> float:
    """Max |G_T_dB(ladder) − target| over the sweep, target =
    −10·log10(1 + eps^2 C_N^2(Ω)) (the defining Chebyshev transducer gain).

    Re-analyzes the built network with the ABCD engine and compares against
    the *spec itself*, including the unequal-termination DC behavior for
    even N.  Returns the max error in dB; raises :class:`LCSynthesisError`
    if it exceeds *tol_db*.
    """
    if ladder.response not in ("lowpass", "highpass"):
        raise ValueError("verify_chebyshev covers lowpass/highpass only")
    if not math.isfinite(rp_db) or rp_db <= 0.0:
        raise ValueError("rp_db must be positive and finite")
    eps = math.sqrt(10.0 ** (rp_db / 10.0) - 1.0)
    f_hz = np.asarray(f_hz, dtype=float)
    if ladder.response == "lowpass":
        omega = f_hz / ladder.cutoff_hz
    else:
        omega = ladder.cutoff_hz / f_hz
    spec_db = -10.0 * np.log10(1.0 + eps ** 2 * chebyshev_t_real(
        ladder.order, omega) ** 2)
    got = ladder_gt_db(ladder, f_hz)
    err = float(np.max(np.abs(got - spec_db)))
    if err > tol_db:
        raise LCSynthesisError(
            f"re-analysis deviates from the Chebyshev spec by {err:.3e} dB "
            f"(tolerance {tol_db:.1e} dB)")
    return err
