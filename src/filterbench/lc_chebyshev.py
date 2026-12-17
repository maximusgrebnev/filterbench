"""Chebyshev Type-I LC ladder synthesis — published recursion primary,
Cauer extraction cross-checked, ABCD artifact gate as the ship guarantee.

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

Routes and the gate
-------------------
Two independent routes compute the g-values; one gate vouches for the
answer.  (Historical note: this module began as extraction-only, and the
extraction carried an order wall — at N >= ~15 the root round-trip feeding
it (np.poly) loses the exact structural cancellations the continued
fraction needs, and synthesis raised LCSynthesisError.  The wall was a
numerical artifact, not a realizability limit: the published recursion
below is the same expansion in closed scalar form and is well-conditioned
at any order, so it became the primary route.)

* **Primary — the published recursion** (Bowick / Engineering LibreTexts,
  ``_recursion_g``): O(N) scalar arithmetic, no polynomial roots,
  machine-accurate at any order.  beta = ln coth(ln(1+eps^2)/4),
  gamma = sinh(beta/(2N)), a_k = sin((2k-1)pi/(2N)),
  b_k = gamma^2 + sin^2(kpi/N), g_1 = 2a_1/gamma,
  g_k = 4·a_{k-1}·a_k/(b_{k-1}·g_{k-1}), g_{N+1} = coth^2(beta/4) for
  even N (identically (sqrt(1+eps^2)+eps)^2), 1 for odd N.
* **Cross-check — the Cauer extraction** (steps 1-3 above, now fed by the
  pairwise-conjugate polynomial construction ``_poly_from_poles`` and a
  1e-9 strip tolerance): shares no arithmetic with the recursion and must
  agree with it to 1e-8 relative wherever it runs.  Measured agreement
  where both run: <= 1.5e-11.  Its noise floor grows with order (~1e-13
  at N=15 to ~1e-7 at N=30 even pairwise), so above roughly N~16-18
  (ripple-dependent, and sporadic — N=17 may complete where N=16 breaks)
  the exact cancellations degrade past the strip tolerance and the
  extraction breaks down on a degree mismatch.  A breakdown is a tool
  limitation, not a disagreement: it downgrades the cross-check to
  "unavailable" instead of refusing.
* **The gate — ABCD artifact re-analysis** (``_artifact_gate``, runs at
  *every* order): the normalized ladder (R_S = 1, wc = 1) that the g-values
  denote is re-analyzed against the defining G_T over the passband and
  five decades (grid top capped where eps^2·C_N^2 would overflow float64)
  and must reproduce it to 1e-8 dB.  A positive-real doubly-terminated LC
  ladder's g-values are *uniquely* determined by its characteristic
  function, so a ladder reproducing the spec is the Chebyshev ladder —
  the gate verifies the answer, not the arithmetic that produced it.
  Measured: < 1e-8 dB (typically ~2e-13) for every N = 1..64 x Rp in
  {0.1, 0.5, 1, 3} dB.  The gate is what lets synthesis run past the old
  wall with the same honesty contract: nothing ships without reproducing
  the spec it claims.

Cross-checks (tests/test_lc_chebyshev.py)
-----------------------------------------
* the recursion re-transcribed independently in the test-suite, and the
  two routes pinned against each other wherever the extraction runs;
* reference anchors: N=4, 0.5 dB ripple ->
  [1.67031, 1.19256, 2.36611, 0.84186], R_L = 1.98406;
* ABCD re-analysis of the built ladder against the defining G_T, both
  parities, LP+HP, through N=64;
* the closed-form load resistance to ~1e-10 relative;
* the gate and the cross-check each demonstrated to *catch* a wrong g
  (monkeypatched recursion) — the guards are not decorative.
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
                   n: int, tol: float = 1e-11) -> tuple[list[complex], complex]:
    """Continued-fraction expansion of num/den about s = inf.

    Peels n reactances (series L, shunt C, alternating) and returns the
    g-values plus the terminating constant — the normalized load resistance.

    Polynomials are only ever *stripped* of leading zeros, never monicized:
    each g_k is a ratio of leading coefficients and monicizing one side of
    the pair would corrupt every subsequent ratio.  Numerical growth is
    controlled by *balancing* — dividing numerator and denominator by the
    same scalar, which leaves the rational function (and every ratio)
    untouched.

    *tol* is the strip tolerance for structural zeros (leading coefficients
    that cancel exactly in exact arithmetic): the synthesis passes 1e-9 so
    the exact cancellations survive the noise floor of the polynomial
    construction at moderate order — see the module docstring, "Routes and
    the gate".  A degree mismatch beyond that tolerance is raised, not
    silently trimmed: the expansion is either clean or the response is not
    ladder-realizable.
    """
    z_num = _strip(np.asarray(num, dtype=complex), tol)
    z_den = _strip(np.asarray(den, dtype=complex), tol)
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
            z_num = _strip(z_num - gk * _xmul(z_den), tol)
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
            z_den = _strip(y_num - gk * _xmul(y_den), tol)
        scale = max(float(np.max(np.abs(z_num))), float(np.max(np.abs(z_den))))
        if scale == 0.0:
            raise LCSynthesisError("zero polynomial in extraction")
        z_num, z_den = z_num / scale, z_den / scale  # ratio-preserving
    z_num, z_den = _strip(z_num, tol), _strip(z_den, tol)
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
# route 1 (primary): the published recursion
# ---------------------------------------------------------------------------

def _recursion_g(n: int, rp_db: float) -> tuple[np.ndarray, float]:
    """Published Chebyshev prototype recursion (Bowick / Engineering
    LibreTexts), normalized to R_S = 1 ohm.

        beta  = ln coth(ln(1+eps^2)/4)          (the ripple parameter in
        gamma = sinh(beta/(2N))                  closed scalar form — the
        a_k   = sin((2k-1)·pi/(2N))              same continued-fraction
        b_k   = gamma^2 + sin^2(k·pi/N)          expansion the Cauer route
        g_1   = 2·a_1/gamma                      expands term by term)
        g_k   = 4·a_{k-1}·a_k/(b_{k-1}·g_{k-1})
        g_{N+1} = coth^2(beta/4)  for even N  == (sqrt(1+eps^2)+eps)^2
                = 1                for odd N

    O(N) scalar arithmetic with no polynomial roots — the reason it is the
    primary route at high order, where a root round-trip (np.poly or
    equivalent) loses the exact structural cancellations the continued
    fraction consumes.  It shares no arithmetic with the Cauer extraction;
    the test-suite pins the two routes against each other wherever both
    run (measured agreement <= 1.5e-11 relative), pins this transcription
    against the published N=4 reference values, and the artifact gate in
    :func:`chebyshev_g` re-analyzes the ladder it denotes against the
    defining spec at every order.
    """
    eps2 = math.expm1(rp_db * math.log(10.0) / 10.0)
    if eps2 <= 0.0 or not math.isfinite(eps2):
        raise ValueError(f"rp_db={rp_db} out of float64 Chebyshev range")
    eps = math.sqrt(eps2)
    # Exact identity: ln(coth(ln(1 + eps^2) / 4)) == 2 * asinh(1 / eps),
    # free of tanh saturation at large rp_db and cancellation at tiny rp_db.
    beta = 2.0 * math.asinh(1.0 / eps)
    gamma = math.sinh(beta / (2 * n))
    a = [math.sin((2 * k - 1) * math.pi / (2 * n)) for k in range(1, n + 1)]
    b = [gamma ** 2 + math.sin(k * math.pi / n) ** 2 for k in range(1, n + 1)]
    g = [2.0 * a[0] / gamma]
    for k in range(2, n + 1):
        g.append(4.0 * a[k - 2] * a[k - 1] / (b[k - 2] * g[k - 2]))
    if n % 2:
        g_next = 1.0
    else:
        g_next = (math.sqrt(1.0 + eps2) + eps) ** 2
    return np.array(g), g_next


# ---------------------------------------------------------------------------
# route 2 (cross-check): the spectral factor, well-conditioned
# ---------------------------------------------------------------------------

def _poly_from_poles(poles: np.ndarray) -> np.ndarray:
    """Monic real polynomial from the LHP poles, by pairwise conjugate-pair
    quadratics — the well-conditioned replacement for ``np.poly``.

    np.poly expands the polynomial through a companion-matrix eigen-solve
    and loses accuracy fast at high order (measured root round-trip: 6e-13
    at N=14, 1.9e-7 at N=25, 4.3e-5 at N=30 for rp=0.5); multiplying the
    conjugate pairs out directly — (s-p)(s-conj p) = s^2 - 2Re(p)s + |p|^2,
    each factor real by construction — is ~2 orders of magnitude better
    (1.1e-9 at N=25, 9.8e-8 at N=30).  The continued fraction consumes the
    polynomial's *exact* structural cancellations, so the better-conditioned
    construction is the one that feeds the extraction cross-check.
    """
    used = np.zeros(len(poles), dtype=bool)
    out = np.array([1.0 + 0.0j])
    for i, p in enumerate(poles):
        if used[i]:
            continue
        used[i] = True
        if abs(p.imag) < 1e-14 * max(1.0, abs(p)):
            # odd N has exactly one real pole (cos(phi_k) = 0 at
            # k = (N+1)/2); it arrives with ~1e-17 imaginary residue
            out = np.convolve(out, np.array([1.0, -p.real], dtype=complex))
            continue
        j = -1
        for k in range(i + 1, len(poles)):
            if not used[k] and abs(poles[k] - np.conj(p)) < 1e-12 * (1 + abs(p)):
                j = k
                break
        if j < 0:
            raise LCSynthesisError(
                f"pole {p} has no conjugate partner — pole pattern invalid")
        used[j] = True
        out = np.convolve(out, np.array(
            [1.0, -2.0 * p.real, float(abs(p) ** 2)], dtype=complex))
    return out.real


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

    Two routes, one gate (module docstring, "Routes and the gate"): the
    published recursion is the **primary** computation; the Cauer
    extraction of the reflection coefficient is a **cross-check** that must
    agree to 1e-8 relative wherever its polynomial arithmetic stays clean
    (roughly N <= 16-18, ripple-dependent and sporadic — a noise-floor
    breakdown downgrades it to "unavailable", it does not refuse); the
    **artifact gate** re-analyzes the normalized ladder the g-values denote
    against the defining G_T at *every* order and must reproduce it to
    1e-8 dB.  Nothing ships unless it reproduces the spec it claims.

    Raises
    ------
    LCSynthesisError
        if the two routes disagree, an intermediate is non-real/non-positive,
        the recursion's load resistance disagrees with the closed form, or
        the artifact gate deviates from the defining spec.
    """
    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 1:
        raise ValueError("order must be a positive integer")
    if not math.isfinite(rp_db) or rp_db <= 0.0:
        raise ValueError("rp_db must be positive and finite")
    n = int(n)
    eps2 = math.expm1(rp_db * math.log(10.0) / 10.0)
    if eps2 <= 0.0 or not math.isfinite(eps2):
        raise ValueError(f"rp_db={rp_db} out of float64 Chebyshev range")
    eps = math.sqrt(eps2)

    # --- primary route: the published recursion --------------------------
    g, rl = _recursion_g(n, rp_db)
    if not np.all(np.isfinite(g)) or np.any(g <= 0.0):
        raise LCSynthesisError(
            f"recursion produced non-positive or non-finite g-values "
            f"(N={n}, Rp={rp_db} dB) — refusing to ship")

    # --- closed-form load resistance (derivation step 3) -----------------
    expect = 1.0 if n % 2 else (math.sqrt(1.0 + eps * eps) + eps) ** 2
    if abs(rl - expect) > 1e-10 * expect:
        raise LCSynthesisError(
            f"load resistance {rl!r} disagrees with the closed form "
            f"{expect!r} — synthesis inconsistency, refusing to ship")

    # --- cross-check: the Cauer extraction (well-conditioned regime) -----
    # Only run the polynomial-basis cross-check where 2^(N-1) and the Cauer
    # continued fraction stay well-conditioned (N <= 18 and eps < 50); beyond
    # that, the ABCD artifact gate below still vouches for every single order.
    if n <= 18 and eps < 50.0:
        poles = _poles(n, eps)
        if np.any(poles.real >= 0.0):
            raise LCSynthesisError("pole pattern is not Hurwitz")
        p_poly = _poly_from_poles(poles)
        cn = _cn_in_s(n)
        num_s11 = _I_CYCLE[n % 4] * cn
        den_s11 = (2.0 ** (n - 1)) * p_poly.astype(complex)
        try:
            gs, r_load = _cauer_extract(den_s11 + num_s11, den_s11 - num_s11,
                                        n, tol=1e-9)
        except LCSynthesisError:
            pass
        else:
            g_ext = np.array([_real_positive(f"g_{k}", gk)
                              for k, gk in enumerate(gs, 1)])
            rl_ext = _real_positive("g_{N+1} (load)", r_load)
            rel_g = float(np.max(np.abs(g_ext - g) / g))
            rel_rl = abs(rl_ext - rl) / rl
            if rel_g > 1e-8 or rel_rl > 1e-8:
                raise LCSynthesisError(
                    f"recursion and Cauer extraction disagree at N={n} "
                    f"(max relative deviation {max(rel_g, rel_rl):.3e}) — "
                    f"refusing to ship")

    # --- the ship guarantee: the artifact gate -----------------------------
    _artifact_gate(n, rp_db, g, rl)
    return g, rl


def _artifact_gate(n: int, rp_db: float, g: np.ndarray, rl: float) -> float:
    """The ship guarantee: re-analyze the ladder *g* denotes against the
    defining characteristic function, at every order.

    Builds the normalized ladder (R_S = 1 ohm, wc = 1 rad/s) — L_series =
    g_k for odd k, C_shunt = g_k for even k at these normalizations — sweeps
    it with the ABCD engine over the passband and five decades beyond, and
    requires max |G_T_dB − spec| <= 1e-8 dB (verify_chebyshev's tolerance).
    The grid top is capped where eps^2·C_N^2 would overflow float64
    (N·arccosh(omega) <= 300 keeps the squared term below ~1e260), so the
    gate is total at any order rather than nan-silent.

    The g-values of a positive-real doubly-terminated LC ladder are
    *uniquely* determined by its characteristic function — that is what the
    Cauer extraction proves constructively at moderate order — so a ladder
    reproducing the spec to 1e-8 dB over five decades is the Chebyshev
    ladder.  The gate therefore verifies the *answer*, not the arithmetic
    that produced it, which is what lets synthesis run past the extraction's
    noise wall without weakening the honesty contract.
    """
    fc = 1.0 / (2.0 * math.pi)                        # wc = 1 rad/s
    els = [LCElement("L_series" if k % 2 else "C_shunt", float(gk))
           for k, gk in enumerate(g, 1)]
    lad = LCLadder(els, 1.0, float(rl), fc, n, "lowpass")
    om_top = min(1e3, math.cosh(300.0 / n))
    f = np.geomspace(fc * 1e-4, fc * om_top, 2000)
    try:
        return verify_chebyshev(lad, f, rp_db)
    except LCSynthesisError as exc:
        raise LCSynthesisError(
            f"artifact gate (N={n}, Rp={rp_db} dB): {exc}") from exc


def chebyshev_lowpass(n: int, r0: float, rp_db: float,
                      fc: float, *, topology: str = "t") -> LCLadder:
    """Chebyshev Type-I lowpass LC ladder (``topology="t"`` series-first or ``"pi"`` shunt-first).

    In the ``"t"`` form odd k -> ``L_series = g_k·R_0/wc``, even k -> ``C_shunt = g_k/(R_0·wc)``,
    and for even N the load is ``R_L = rl·R_0``.  In the exact impedance-dual ``"pi"`` form
    odd k -> ``C_shunt``, even k -> ``L_series``, and ``R_L = R_0/rl`` — yielding pointwise
    identical transducer gain ``G_T(ω)``.
    """
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc) and fc > 0.0):
        raise ValueError("r0 and fc must be positive and finite")
    if topology not in ("t", "pi"):
        raise ValueError(f"topology must be 't' or 'pi' (got {topology!r})")
    g, rl = chebyshev_g(n, rp_db)
    wc = 2.0 * math.pi * fc
    els: list[LCElement] = []
    shunt_first = (topology == "pi")
    for k, gk in enumerate(g, start=1):
        is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
        if is_shunt:
            els.append(LCElement("C_shunt", float(gk) / (r0 * wc)))
        else:
            els.append(LCElement("L_series", float(gk) * r0 / wc))
    r_load = float(r0 / rl) if shunt_first else float(rl * r0)
    return LCLadder(els, float(r0), r_load, float(fc), int(n), "lowpass", approx="Chebyshev")


def chebyshev_highpass(n: int, r0: float, rp_db: float,
                       fc: float, *, topology: str = "t") -> LCLadder:
    """Chebyshev Type-I highpass LC ladder (``topology="t"`` series-first or ``"pi"`` shunt-first).

    Frequency-inversion dual: series L <-> shunt C with reciprocal values;
    terminations follow the ``"t"`` (``R_L = rl·R_0``) or ``"pi"`` (``R_L = R_0/rl``) dual.
    """
    if not (math.isfinite(r0) and r0 > 0.0 and math.isfinite(fc) and fc > 0.0):
        raise ValueError("r0 and fc must be positive and finite")
    if topology not in ("t", "pi"):
        raise ValueError(f"topology must be 't' or 'pi' (got {topology!r})")
    g, rl = chebyshev_g(n, rp_db)
    wc = 2.0 * math.pi * fc
    els: list[LCElement] = []
    shunt_first = (topology == "pi")
    for k, gk in enumerate(g, start=1):
        is_shunt = (k % 2 == 1) if shunt_first else (k % 2 == 0)
        if is_shunt:
            els.append(LCElement("L_shunt", r0 / (float(gk) * wc)))
        else:
            els.append(LCElement("C_series", 1.0 / (float(gk) * r0 * wc)))
    r_load = float(r0 / rl) if shunt_first else float(rl * r0)
    return LCLadder(els, float(r0), r_load, float(fc), int(n), "highpass", approx="Chebyshev")


def verify_chebyshev(ladder: LCLadder, f_hz, rp_db: float,
                     tol_db: float = 1e-8) -> float:
    """Max |G_T_dB(ladder) − target| over the sweep in the overflow-safe log domain."""
    if ladder.response not in ("lowpass", "highpass"):
        raise ValueError("verify_chebyshev covers lowpass/highpass only")
    if not math.isfinite(rp_db) or rp_db <= 0.0:
        raise ValueError("rp_db must be positive and finite")
    eps2 = math.expm1(rp_db * math.log(10.0) / 10.0)
    if eps2 <= 0.0 or not math.isfinite(eps2):
        raise ValueError(f"rp_db={rp_db} out of float64 Chebyshev range")
    eps = math.sqrt(eps2)
    f_arr = np.atleast_1d(np.asarray(f_hz, dtype=float))
    if np.any(~np.isfinite(f_arr)) or np.any(f_arr <= 0.0):
        raise ValueError("verify_chebyshev frequencies must be positive and finite")
    omega = f_arr / ladder.cutoff_hz if ladder.response == "lowpass" else ladder.cutoff_hz / f_arr
    # Log-domain target (never overflows at high order)
    from .lc_band import _chebyshev_spec_db
    spec_db = _chebyshev_spec_db(ladder.order, eps, omega)
    got = np.atleast_1d(ladder_gt_db(ladder, f_arr))
    # Mask points where true spec falls below float64 |H|^2 dynamic range (-3000 dB clamp).
    valid = spec_db >= -2800.0
    if not np.any(valid):
        raise LCSynthesisError(
            "re-analysis sweep fell entirely below float64 dynamic range")
    err = float(np.max(np.abs(got[valid] - spec_db[valid])))
    if not math.isfinite(err):
        raise LCSynthesisError(
            "re-analysis deviation is not finite — the sweep reached a "
            "numeric limit (overflow); nothing verifies on a nan")
    if err > tol_db:
        raise LCSynthesisError(
            f"re-analysis deviates from the Chebyshev spec by {err:.3e} dB "
            f"(tolerance {tol_db:.1e} dB)")
    return err
