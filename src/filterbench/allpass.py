"""All-pass sections and group delay — the building blocks of delay equalizers.

An **all-pass** network has flat magnitude, |H(j·w)| = 1 for every w, so it
changes neither the amplitude spectrum nor the power of a signal — only its
*phase* and therefore its *group delay*  tau(w) = -d(arg H)/dw.  Cascading
all-pass sections with a filter leaves the filter's magnitude untouched while
shaping the total group delay; that is exactly what a **delay equalizer** does
(roadmap #15).  This module supplies the verified building blocks.

Structure
---------
An all-pass transfer function has its zeros placed as the *mirror image* of its
poles about the j·w axis:  for every pole ``p`` a zero at ``-conj(p)``.  With
poles in the left half-plane the zeros land in the right half-plane, and

    H(s) = g · Π (s - z) / Π (s - p),    z = -conj(p),  |g| = 1,

gives |H(jw)| ≡ 1 identically.  Two canonical sections:

* **1st order** (one pole/zero pair):

      H(s) = (s - w0) / (s + w0),
      tau(w) = 2·w0 / (w^2 + w0^2),      tau(0) = 2/w0.

* **2nd order** (one conjugate pole/zero pair, pole Q):

      H(s) = (s^2 - (w0/Q)·s + w0^2) / (s^2 + (w0/Q)·s + w0^2),

  whose group delay peaks at w0.  Analytically (derived and verified here):

      tau(w0) = 4·Q / w0.

  Inverting gives the **delay-at-w0 design rule**: to realise a group delay
  ``D`` at ``w0``, choose  ``Q = D·w0 / 4``  (:func:`allpass_2nd_for_delay`).

Group delays **add** when sections are cascaded (tau_total = Σ tau_i), and the
cascade is still all-pass (|H| ≡ 1), so a chain of 2nd-order sections placed at
different w0 shapes a smooth delay profile — the equalizer toolkit.

Verification
------------
Every section is checked by reconstructing its response from the zero/pole/gain
model: |H(jw)| = 1 to machine precision across a wide sweep, zeros ==
-conj(poles), the closed-form group-delay identities above, tau(w) > 0 (a
passive all-pass delays, never advances), and additivity under cascade.  See
:func:`verify_allpass` and the test suite.

Scope note
----------
This module provides the *sections* and the delay design rule.  Designing an
equalizer that complements one specific filter's delay profile to a flat target
is a delay-approximation / optimisation problem (place the section w0's and Q's
to minimise the deviation of the summed delay from a constant); that full
synthesis is left on the roadmap rather than stubbed with guessed formulas.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

__all__ = [
    "AllPassSection",
    "allpass_1st",
    "allpass_2nd",
    "allpass_2nd_for_delay",
    "allpass_cascade",
    "verify_allpass",
    "DelayEqualizerError",
    "EqualizerReport",
    "design_delay_equalizer",
]


@dataclass
class AllPassSection:
    """An all-pass section in zero-pole-gain form.

    ``omega0`` / ``q`` are the design parameters of the originating section
    (``None`` for a cascade, which has no single resonance); ``order`` is the
    section order (== number of poles == number of zeros).
    """

    zeros: np.ndarray
    poles: np.ndarray
    gain: float
    omega0: float | None = None
    q: float | None = None
    order: int = 0

    # -- response ----------------------------------------------------------
    def magnitude(self, w) -> np.ndarray:
        """|H(j·w)| — identically 1 for a true all-pass (returned for checks)."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        s = 1j * w[:, None]
        log_mag = np.full(w.shape, np.log(abs(self.gain)) if self.gain else -np.inf)
        if len(self.zeros):
            log_mag += np.sum(np.log(np.abs(s - self.zeros[None, :])), axis=1)
        if len(self.poles):
            log_mag -= np.sum(np.log(np.abs(s - self.poles[None, :])), axis=1)
        return np.exp(log_mag)

    def phase(self, w) -> np.ndarray:
        """Unwrapped phase in degrees."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        s = 1j * w[:, None]
        ph = np.full(w.shape, np.angle(self.gain) if self.gain else 0.0)
        if len(self.zeros):
            ph += np.sum(np.angle(s - self.zeros[None, :]), axis=1)
        if len(self.poles):
            ph -= np.sum(np.angle(s - self.poles[None, :]), axis=1)
        ph = (ph + np.pi) % (2.0 * np.pi) - np.pi
        return np.degrees(np.unwrap(ph))

    def group_delay(self, w) -> np.ndarray:
        """Analytic group delay  tau(w) = Re[ Σ 1/(jw-p) - Σ 1/(jw-z) ]  (s).

        All-pass zeros live in the right half-plane, so jw-z never vanishes on
        the imaginary-axis sweep and tau is finite everywhere."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        s = 1j * w[:, None]
        pole_term = (np.sum(1.0 / (s - self.poles[None, :]), axis=1)
                     if len(self.poles) else 0.0)
        zero_term = (np.sum(1.0 / (s - self.zeros[None, :]), axis=1)
                     if len(self.zeros) else 0.0)
        return np.real(pole_term - zero_term)

    def response(self, w):
        """(f_hz, mag_db, phase_deg, group_delay_s) over sweep ``w`` (rad/s)."""
        w = np.atleast_1d(np.asarray(w, dtype=float))
        mag = self.magnitude(w)
        mag_db = 20.0 * np.log10(np.maximum(mag, 1e-15))
        return w / (2.0 * np.pi), mag_db, self.phase(w), self.group_delay(w)

    def describe(self) -> str:
        kind = {1: "1st-order", 2: "2nd-order"}.get(self.order,
                                                    f"{self.order}th-order")
        if self.omega0 is None:
            head = f"All-pass cascade (order {self.order})"
        elif self.q is None:
            head = (f"{kind} all-pass, w0 = {self.omega0 / (2 * np.pi):,.6g} Hz")
        else:
            head = (f"{kind} all-pass, w0 = {self.omega0 / (2 * np.pi):,.6g} Hz, "
                    f"Q = {self.q:.4f}")
        return head


# ---------------------------------------------------------------------------
# Synthesis
# ---------------------------------------------------------------------------

def allpass_1st(omega0: float) -> AllPassSection:
    """1st-order all-pass  H(s) = (s - w0)/(s + w0);  tau(w) = 2·w0/(w²+w0²)."""
    if not (math.isfinite(omega0) and omega0 > 0.0):
        raise ValueError("omega0 must be positive and finite")
    zeros = np.array([omega0], dtype=complex)     # RHP zero  (= -conj(pole))
    poles = np.array([-omega0], dtype=complex)    # LHP pole
    return AllPassSection(zeros=zeros, poles=poles, gain=1.0,
                          omega0=float(omega0), q=None, order=1)


def allpass_2nd(omega0: float, q: float) -> AllPassSection:
    """2nd-order all-pass with pole/resonance ``omega0`` and pole quality ``q``.

        H(s) = (s^2 - (w0/Q)s + w0^2) / (s^2 + (w0/Q)s + w0^2).

    Group delay peaks at w0 with tau(w0) = 4·Q/w0.  Requires q > 0 (a real,
    positive pole Q; the section is all-pass for any q > 0)."""
    if not (math.isfinite(omega0) and omega0 > 0.0):
        raise ValueError("omega0 must be positive and finite")
    if not (math.isfinite(q) and q > 0.0):
        raise ValueError("q must be positive and finite")
    a = omega0 / q
    poles = np.roots([1.0, a, omega0 ** 2])       # LHP pair
    zeros = np.roots([1.0, -a, omega0 ** 2])      # RHP mirror pair
    return AllPassSection(zeros=zeros, poles=poles, gain=1.0,
                          omega0=float(omega0), q=float(q), order=2)


def allpass_2nd_for_delay(omega0: float, delay: float) -> AllPassSection:
    """2nd-order all-pass whose group delay at ``omega0`` equals ``delay`` (s).

    Uses the verified design rule  tau(w0) = 4·Q/w0  =>  ``Q = delay·w0 / 4``.
    ``delay`` must be positive (a passive all-pass only adds delay)."""
    if not (math.isfinite(omega0) and omega0 > 0.0):
        raise ValueError("omega0 must be positive and finite")
    if not (math.isfinite(delay) and delay > 0.0):
        raise ValueError("delay must be positive and finite (an all-pass adds delay)")
    q = delay * omega0 / 4.0
    return allpass_2nd(omega0, q)


def allpass_cascade(sections: list[AllPassSection]) -> AllPassSection:
    """Cascade all-pass sections: multiply zeros/poles/gain.

    The result is still all-pass (|H| ≡ 1) and its group delay is the sum of
    the sections'.  ``omega0``/``q`` are left ``None`` (a cascade has no single
    resonance)."""
    if not sections:
        raise ValueError("need at least one section to cascade")
    zeros = np.concatenate([s.zeros for s in sections])
    poles = np.concatenate([s.poles for s in sections])
    gain = float(np.prod([s.gain for s in sections]))
    order = int(sum(s.order for s in sections))
    return AllPassSection(zeros=zeros, poles=poles, gain=gain,
                          omega0=None, q=None, order=order)


# ---------------------------------------------------------------------------
# Verification
# ---------------------------------------------------------------------------

def verify_allpass(section: AllPassSection, w) -> float:
    """Max deviation of |H(j·w)| from 1 over sweep ``w`` (should be ~machine
    epsilon).  Asserts strict LHP stability and mirror-zero structure
    (zeros == -conj(poles) as a set); raises ``ValueError`` on violation."""
    w = np.atleast_1d(np.asarray(w, dtype=float))
    zeros = np.asarray(section.zeros, dtype=complex)
    poles = np.asarray(section.poles, dtype=complex)
    if len(zeros) != len(poles):
        raise ValueError(
            f"all-pass requires equal zero and pole counts "
            f"(got {len(zeros)} zeros, {len(poles)} poles)")
    if not (np.all(np.isfinite(zeros)) and np.all(np.isfinite(poles))):
        raise ValueError("all-pass poles and zeros must be finite")
    if len(poles):
        if np.any(poles.real >= 0.0):
            raise ValueError(
                "all-pass poles must lie strictly in the left half-plane")
        z_sorted = np.sort_complex(zeros)
        m_sorted = np.sort_complex(-np.conj(poles))
        scale = max(float(np.max(np.abs(poles))), 1e-300)
        if not np.allclose(z_sorted, m_sorted, rtol=0.0, atol=1e-8 * scale):
            raise ValueError(
                "zeros are not the mirror image of the poles; not an all-pass")
    mag = section.magnitude(w)
    if not np.all(np.isfinite(mag)):
        raise ValueError("all-pass magnitude evaluation produced non-finite values")
    return float(np.max(np.abs(mag - 1.0)))

# ---------------------------------------------------------------------------
# delay equalizer synthesis (complement one filter's delay to a flat target)
# ---------------------------------------------------------------------------

class DelayEqualizerError(ValueError):
    """Raised when the best equalizer found still misses the flatness target —
    an honest refusal rather than shipping a mis-shaped cascade."""


@dataclass
class EqualizerReport:
    """A fitted delay equalizer: the section cascade plus its fit quality.

    ``omega0s`` / ``qs`` are the per-section design parameters (rad/s and
    dimensionless); ``target_delay`` is the flat total delay C the cascade
    complements the filter's own delay toward; ``rms_residual`` /
    ``max_residual`` are the deviation of (tau_filter + tau_equalizer) from C
    over the band, in seconds and as a fraction of C (``rms_pct``).  Sections
    whose delay share is negligible may appear (the optimiser is free to spend
    sections where they do nothing); ``delay_shares`` reports each section's
    fraction of the band-integrated equalizer delay.
    """

    cascade: AllPassSection
    omega0s: np.ndarray
    qs: np.ndarray
    target_delay: float
    band: tuple[float, float]          # rad/s
    rms_residual: float
    max_residual: float
    rms_pct: float
    delay_shares: np.ndarray

    def describe(self) -> str:
        rows = "\n".join(
            f"    section {i + 1}: w0 = {w / (2 * np.pi):,.6g} Hz, "
            f"Q = {q:.4f}, delay share {s:.1%}"
            for i, (w, q, s) in enumerate(zip(self.omega0s, self.qs,
                                              self.delay_shares)))
        return (f"Delay equalizer ({len(self.omega0s)} sections), flat target "
                f"C = {self.target_delay:.6e} s over "
                f"[{self.band[0] / (2 * np.pi):,.6g}, "
                f"{self.band[1] / (2 * np.pi):,.6g}] Hz:\n{rows}\n"
                f"    residual: rms {self.rms_pct:.3f}% of C, "
                f"max {(self.max_residual / self.target_delay) if self.target_delay > 0 else float('nan'):.3%} of C")


def _ap2_delay(w: np.ndarray, w0: float, q: float) -> np.ndarray:
    """Closed-form group delay of a 2nd-order all-pass section (dimensionless-safe)."""
    a = w0 / q
    w2 = w * w
    w02 = w0 * w0
    return 2.0 * a * (w2 + w02) / ((w02 - w2) ** 2 + (a * w) ** 2)


def design_delay_equalizer(proto, f_band_hz, n_sections: int = 3,
                           max_rms_pct: float = 10.0, seed: int = 0,
                           points: int = 400) -> EqualizerReport:
    """Fit an all-pass cascade so filter + equalizer delay is flat over a band.

    Frequency-scale invariant: the optimisation runs in dimensionless frequency
    ``u = w / sqrt(w1·w2)`` and dimensionless delay ``tau * w_scale`` so kHz,
    MHz, and GHz problems share identical conditioning.
    """
    from scipy.optimize import least_squares

    from .core.response import _group_delay_from_zpk

    if n_sections < 1:
        raise ValueError("n_sections must be >= 1")
    f1, f2 = float(f_band_hz[0]), float(f_band_hz[1])
    if not (math.isfinite(f1) and math.isfinite(f2) and 0.0 < f1 < f2):
        raise ValueError("band must be finite (f1, f2) with 0 < f1 < f2")
    if not (math.isfinite(max_rms_pct) and max_rms_pct > 0.0):
        raise ValueError("max_rms_pct must be positive and finite")
    if points < 8:
        raise ValueError("points must be >= 8")

    w1, w2 = 2.0 * math.pi * f1, 2.0 * math.pi * f2
    # Check explicitly for jw-axis transmission zeros inside [w1, w2] (because
    # _group_delay_from_zpk clamps exact hits to +/-1e6 and nearby grids skip them).
    zeros = np.asarray(proto.zeros, dtype=complex)
    for z in zeros:
        if abs(z.real) <= 1e-6 * max(1.0, abs(z)) and w1 <= abs(z.imag) <= w2:
            raise ValueError(
                f"filter has a transmission zero at {abs(z.imag) / (2 * math.pi):g} Hz "
                f"inside the equalization band [{f1:g}, {f2:g}] Hz")

    w_band = np.linspace(w1, w2, points)
    tau_f = _group_delay_from_zpk(proto.zeros, proto.poles, w_band)
    if not np.all(np.isfinite(tau_f)):
        raise ValueError("filter group delay has non-finite samples "
                         "(transmission zeros inside the band)")

    # Scale to dimensionless variables: u = w / w_scale, tau_n = tau * w_scale.
    w_scale = math.sqrt(w1 * w2)
    u_band = w_band / w_scale
    tau_fn = tau_f * w_scale
    c0_n = max(float(tau_fn.mean()), 1e-6)

    u2 = u_band * u_band  # shape (points,)

    def unpack_norm(p):
        u0 = np.exp(p[:n_sections])
        q = np.exp(p[n_sections:2 * n_sections])
        return u0, q

    def tot_delay_norm(u0, q):
        # Vectorized across (n_sections, points)
        u0_c = u0[:, None]
        u02 = u0_c * u0_c
        a = (u0 / q)[:, None]
        diff = u02 - u2[None, :]
        au = a * u_band[None, :]
        denom = diff * diff + au * au
        num = 2.0 * a * (u2[None, :] + u02)
        return tau_fn + np.sum(num / denom, axis=0)

    def resid_norm(p):
        u0, q = unpack_norm(p)
        tot = tot_delay_norm(u0, q)
        c_opt = float(np.mean(tot))
        return (tot - c_opt) / max(abs(c_opt), 1e-12)

    def jac_norm(p):
        u0, q = unpack_norm(p)
        u0_c = u0[:, None]
        u02 = u0_c * u0_c
        a = (u0 / q)[:, None]
        u2_row = u2[None, :]
        diff = u02 - u2_row
        au = a * u_band[None, :]
        au2 = au * au
        denom = diff * diff + au2
        denom2 = denom * denom
        num = 2.0 * a * (u2_row + u02)
        tot = tau_fn + np.sum(num / denom, axis=0)
        c_opt = float(np.mean(tot))
        inv_c = 1.0 / max(abs(c_opt), 1e-12)
        # Exact d(tau_i)/d(ln u0_i) and d(tau_i)/d(ln q_i), shape (n_sections, points)
        dnum_du = 2.0 * a * (u2_row + 3.0 * u02)
        dden_du = 4.0 * u02 * diff + 2.0 * au2
        dtau_du = (denom * dnum_du - num * dden_du) / denom2
        dtau_dq = (num * (au2 - diff * diff)) / denom2
        # Chain rule through r = (T - mean(T)) / c_opt
        dtau_all = np.vstack((dtau_du, dtau_dq))  # (2*n_sections, points)
        mean_dtau = np.mean(dtau_all, axis=1, keepdims=True)
        if abs(c_opt) > 1e-12:
            ratio = (tot * inv_c)[None, :]
            dr = (dtau_all - ratio * mean_dtau) * inv_c
        else:
            dr = (dtau_all - mean_dtau) * inv_c
        return dr.T

    lo = np.concatenate([np.full(n_sections, math.log(u_band[0] / 4.0)),
                         np.full(n_sections, math.log(0.01))])
    hi = np.concatenate([np.full(n_sections, math.log(u_band[-1] * 4.0)),
                         np.full(n_sections, math.log(200.0))])

    rng = np.random.default_rng(seed)
    u0_geo = np.geomspace(u_band[0], u_band[-1], n_sections)
    q_geo = np.clip(np.array([(c0_n / n_sections) * u / 4.0 for u in u0_geo]),
                    0.01, 200.0)
    starts = [np.concatenate([np.log(u0_geo), np.log(q_geo)])]
    for _ in range(7):
        u0_r = np.exp(rng.uniform(math.log(u_band[0] / 2.0),
                                  math.log(u_band[-1] * 2.0), n_sections))
        q_r = np.exp(rng.uniform(math.log(0.05), math.log(50.0), n_sections))
        starts.append(np.concatenate([np.log(u0_r), np.log(q_r)]))

    def _solve_start(s0_raw: np.ndarray):
        s0 = np.clip(s0_raw, lo, hi)
        sol = least_squares(resid_norm, s0, jac=jac_norm, bounds=(lo, hi), x_scale="jac",
                            xtol=1e-13, ftol=1e-13, gtol=1e-13, max_nfev=15000)
        u0_s, q_s = unpack_norm(sol.x)
        tot_s = tot_delay_norm(u0_s, q_s)
        c_s = float(np.mean(tot_s))
        if c_s <= 0.0 or not math.isfinite(c_s):
            return None
        rms_pct_s = float(np.sqrt(np.mean((tot_s - c_s) ** 2))) / c_s * 100.0
        return (rms_pct_s, u0_s, q_s, tot_s, c_s)

    best = None
    for s0_raw in starts:
        cand = _solve_start(s0_raw)
        if cand is None:
            continue
        if best is None or cand[0] < best[0]:
            best = cand
            if best[0] < 1e-4:
                break

    if best is None:
        raise DelayEqualizerError("equalizer optimization failed to find a valid positive delay target")
    rms_pct, u0, q, tot_n, c_n = best
    w0 = u0 * w_scale
    c = c_n / w_scale
    r = (tot_n - c_n) / w_scale
    rms = float(np.sqrt(np.mean(r ** 2)))
    if not math.isfinite(rms_pct) or rms_pct > max_rms_pct:
        raise DelayEqualizerError(
            f"best equalizer over {len(starts)} restarts still misses the "
            f"flat target: rms residual {rms_pct:.2f}% of C (tolerance "
            f"{max_rms_pct:g}%); the band's delay curvature exceeds what "
            f"{n_sections} all-pass bumps can remove — widen the tolerance, "
            f"add sections, or narrow the band")

    sections = [allpass_2nd(float(w0[i]), float(q[i])) for i in range(n_sections)]
    cascade = allpass_cascade(sections)
    shares = np.array([float(np.trapezoid(s.group_delay(w_band), w_band))
                       for s in sections])
    total = shares.sum()
    shares = shares / total if total > 0 else shares
    return EqualizerReport(cascade=cascade, omega0s=w0, qs=q,
                           target_delay=c, band=(w_band[0], w_band[-1]),
                           rms_residual=rms, max_residual=float(np.max(np.abs(r))),
                           rms_pct=rms_pct, delay_shares=shares)
