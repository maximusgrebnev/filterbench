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

from dataclasses import dataclass, field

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
        w = np.asarray(w, dtype=float)
        s = 1j * w[:, None]
        log_mag = np.full(w.shape, np.log(abs(self.gain)) if self.gain else -np.inf)
        if len(self.zeros):
            log_mag += np.sum(np.log(np.abs(s - self.zeros[None, :])), axis=1)
        if len(self.poles):
            log_mag -= np.sum(np.log(np.abs(s - self.poles[None, :])), axis=1)
        return np.exp(log_mag)

    def phase(self, w) -> np.ndarray:
        """Unwrapped phase in degrees."""
        w = np.asarray(w, dtype=float)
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
        w = np.asarray(w, dtype=float)
        s = 1j * w[:, None]
        pole_term = (np.sum(1.0 / (s - self.poles[None, :]), axis=1)
                     if len(self.poles) else 0.0)
        zero_term = (np.sum(1.0 / (s - self.zeros[None, :]), axis=1)
                     if len(self.zeros) else 0.0)
        return np.real(pole_term - zero_term)

    def response(self, w):
        """(f_hz, mag_db, phase_deg, group_delay_s) over sweep ``w`` (rad/s)."""
        w = np.asarray(w, dtype=float)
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
    if omega0 <= 0:
        raise ValueError("omega0 must be positive")
    zeros = np.array([omega0], dtype=complex)     # RHP zero  (= -conj(pole))
    poles = np.array([-omega0], dtype=complex)    # LHP pole
    return AllPassSection(zeros=zeros, poles=poles, gain=1.0,
                          omega0=float(omega0), q=None, order=1)


def allpass_2nd(omega0: float, q: float) -> AllPassSection:
    """2nd-order all-pass with pole/resonance ``omega0`` and pole quality ``q``.

        H(s) = (s^2 - (w0/Q)s + w0^2) / (s^2 + (w0/Q)s + w0^2).

    Group delay peaks at w0 with tau(w0) = 4·Q/w0.  Requires q > 0 (a real,
    positive pole Q; the section is all-pass for any q > 0)."""
    if omega0 <= 0:
        raise ValueError("omega0 must be positive")
    if q <= 0:
        raise ValueError("q must be positive")
    a = omega0 / q
    poles = np.roots([1.0, a, omega0 ** 2])       # LHP pair
    zeros = np.roots([1.0, -a, omega0 ** 2])      # RHP mirror pair
    return AllPassSection(zeros=zeros, poles=poles, gain=1.0,
                          omega0=float(omega0), q=float(q), order=2)


def allpass_2nd_for_delay(omega0: float, delay: float) -> AllPassSection:
    """2nd-order all-pass whose group delay at ``omega0`` equals ``delay`` (s).

    Uses the verified design rule  tau(w0) = 4·Q/w0  =>  ``Q = delay·w0 / 4``.
    ``delay`` must be positive (a passive all-pass only adds delay)."""
    if omega0 <= 0:
        raise ValueError("omega0 must be positive")
    if delay <= 0:
        raise ValueError("delay must be positive (an all-pass adds delay)")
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
    epsilon).  Also asserts the mirror-zero structure (zeros == -conj(poles)
    as a set); raises ``ValueError`` on violation."""
    w = np.asarray(w, dtype=float)
    if len(section.poles):
        # mirror symmetry as sets (np.roots ordering is not guaranteed aligned)
        z_sorted = np.sort_complex(section.zeros)
        m_sorted = np.sort_complex(-np.conj(section.poles))
        scale = max(1.0, float(np.max(np.abs(section.poles))))
        if not np.allclose(z_sorted, m_sorted, rtol=0.0, atol=1e-8 * scale):
            raise ValueError(
                "zeros are not the mirror image of the poles; not an all-pass")
    mag = section.magnitude(w)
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
                f"{self.band[1] / (2 * np.pi):,.6g}] rad/s-band:\n{rows}\n"
                f"    residual: rms {self.rms_pct:.3f}% of C, "
                f"max {self.max_residual / self.target_delay:.3%} of C")


def design_delay_equalizer(proto, f_band_hz, n_sections: int = 3,
                           max_rms_pct: float = 10.0, seed: int = 0,
                           points: int = 400) -> EqualizerReport:
    """Fit an all-pass cascade so filter + equalizer delay is flat over a band.

    The filter's own group delay tau_f(w) comes from its zpk (analytic, same
    engine as :func:`filterlab.core.response.analyze`).  The equalizer is a
    cascade of :func:`allpass_2nd` sections; its parameters
    (w0_i, Q_i) plus the flat target C are fitted by bounded least squares on
    the residuals  tau_f(w) + sum_i tau_i(w) - C  over a dense in-band grid,
    with multi-start (seeded) to escape local minima.  The cascade stays
    all-pass (|H| = 1 exactly), so the filter's magnitude is untouched — only
    its delay is reshaped.

    Raises :class:`DelayEqualizerError` when the best fit over all restarts
    still has rms residual above ``max_rms_pct`` percent of C: a band whose
    delay curvature exceeds what n_sections bumps can remove is reported, not
    silently mis-equalized.  ``ValueError`` on nonsensical inputs.
    """
    from scipy.optimize import least_squares

    from .core.response import _group_delay_from_zpk

    if n_sections < 1:
        raise ValueError("n_sections must be >= 1")
    f1, f2 = float(f_band_hz[0]), float(f_band_hz[1])
    if not (f1 > 0 and f2 > f1):
        raise ValueError("band must be (f1, f2) with 0 < f1 < f2")
    if max_rms_pct <= 0:
        raise ValueError("max_rms_pct must be positive")
    if points < 8:
        raise ValueError("points must be >= 8")

    w_band = np.linspace(2 * np.pi * f1, 2 * np.pi * f2, points)
    tau_f = _group_delay_from_zpk(proto.zeros, proto.poles, w_band)
    if not np.all(np.isfinite(tau_f)):
        raise ValueError("filter group delay has non-finite samples "
                         "(transmission zeros inside the band)")
    c0 = float(tau_f.mean())

    def unpack(p):
        return np.exp(p[:n_sections]), np.exp(p[n_sections:2 * n_sections]), \
            float(p[2 * n_sections])

    def resid(p):
        w0, q, c = unpack(p)
        tot = tau_f.copy()
        for i in range(n_sections):
            tot = tot + allpass_2nd(w0[i], q[i]).group_delay(w_band)
        return tot - c

    lo = np.concatenate([np.full(n_sections, np.log(w_band[0] / 4)),
                         np.full(n_sections, np.log(0.01)), [0.0]])
    hi = np.concatenate([np.full(n_sections, np.log(w_band[-1] * 4)),
                         np.full(n_sections, np.log(200.0)), [np.inf]])

    rng = np.random.default_rng(seed)
    w0_geo = np.geomspace(w_band[0], w_band[-1], n_sections)
    q_geo = np.clip(np.array([(c0 / n_sections) * w / 4.0 for w in w0_geo]),
                    0.01, 200.0)   # keep the seed inside the Q bounds
    starts = [np.concatenate([np.log(w0_geo), np.log(q_geo), [c0]])]
    for _ in range(7):
        w0_r = np.exp(rng.uniform(np.log(w_band[0] / 2),
                                  np.log(w_band[-1] * 2), n_sections))
        q_r = np.exp(rng.uniform(np.log(0.05), np.log(50), n_sections))
        starts.append(np.concatenate([np.log(w0_r), np.log(q_r),
                                      [c0 * rng.uniform(0.5, 1.5)]]))
    best = None
    for s0 in starts:
        s0 = np.clip(s0, lo, hi)   # defensive: seeds always inside bounds
        sol = least_squares(resid, s0, bounds=(lo, hi), xtol=1e-14,
                            ftol=1e-14, gtol=1e-14, max_nfev=20000)
        score = float(np.sqrt(np.mean(resid(sol.x) ** 2)))
        if best is None or score < best[0]:
            best = (score, sol)
    sol = best[1]
    w0, q, c = unpack(sol.x)
    r = resid(sol.x)
    rms = float(np.sqrt(np.mean(r ** 2)))
    rms_pct = rms / c * 100.0
    if rms_pct > max_rms_pct:
        raise DelayEqualizerError(
            f"best equalizer over {len(starts)} restarts still misses the "
            f"flat target: rms residual {rms_pct:.2f}% of C (tolerance "
            f"{max_rms_pct:g}%); the band's delay curvature exceeds what "
            f"{n_sections} all-pass bumps can remove — widen the tolerance, "
            f"add sections, or narrow the band")

    sections = [allpass_2nd(w0[i], q[i]) for i in range(n_sections)]
    cascade = allpass_cascade(sections)
    # per-section share of the band-integrated equalizer delay
    shares = np.array([float(np.trapezoid(s.group_delay(w_band), w_band))
                       for s in sections])
    total = shares.sum()
    shares = shares / total if total > 0 else shares
    return EqualizerReport(cascade=cascade, omega0s=w0, qs=q,
                           target_delay=c, band=(w_band[0], w_band[-1]),
                           rms_residual=rms, max_residual=float(np.max(np.abs(r))),
                           rms_pct=rms_pct, delay_shares=shares)
