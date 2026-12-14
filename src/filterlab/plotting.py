"""Matplotlib-based figures for FilterLab designs.

Uses the non-interactive ``Agg`` backend so it works headless (CI, batch, and
before the Qt GUI exists).  The same helpers will feed the GUI's plot widget.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np

from .core.prototype import Prototype
from .core.response import FrequencyResponse

__all__ = ["plot_bode", "plot_pole_zero", "plot_design", "plot_digital",
           "plot_time_response", "plot_smith_chart", "plot_polar_response"]


def _freq_axis(f_hz: np.ndarray, cutoff_hz: float | None):
    """Pick sane x-axis units (Hz / kHz / MHz)."""
    if cutoff_hz and cutoff_hz >= 1e6:
        return f_hz / 1e6, "MHz"
    if cutoff_hz and cutoff_hz >= 1e3:
        return f_hz / 1e3, "kHz"
    return f_hz, "Hz"


def plot_bode(resp: FrequencyResponse, cutoff_hz: float | None = None,
              show_group_delay: bool = True) -> plt.Figure:
    """Magnitude + phase (and optionally group delay) Bode plot."""
    x, unit = _freq_axis(resp.f_hz, cutoff_hz)
    n_rows = 3 if show_group_delay else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 3 * n_rows), sharex=True)
    if n_rows == 2:
        axes = np.atleast_1d(axes)

    axes[0].plot(x, resp.mag_db, color="#1f77b4", lw=1.8)
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].set_title("Filter response")

    axes[1].plot(x, resp.phase_deg, color="#d62728", lw=1.4)
    axes[1].set_ylabel("Phase (deg)")
    axes[1].grid(True, which="both", alpha=0.3)

    if show_group_delay:
        gd = np.clip(resp.group_delay, *np.percentile(resp.group_delay, [1, 99]))
        axes[2].plot(x, gd * 1e3, color="#2ca02c", lw=1.4)
        axes[2].set_ylabel("Group delay (ms)")
        axes[2].grid(True, which="both", alpha=0.3)

    if cutoff_hz:
        xc, _ = _freq_axis(np.array([cutoff_hz]), cutoff_hz)
        for ax in axes:
            ax.axvline(xc[0], color="gray", ls="--", lw=1, alpha=0.7)

    axes[-1].set_xlabel(f"Frequency ({unit})")
    fig.tight_layout()
    return fig


def plot_pole_zero(proto: Prototype) -> plt.Figure:
    """Pole-zero map on the complex s-plane."""
    fig, ax = plt.subplots(figsize=(6, 6))
    if len(proto.poles):
        ax.scatter(proto.poles.real, proto.poles.imag, marker="x", s=90,
                   color="#d62728", label="poles", zorder=3)
    if len(proto.zeros):
        ax.scatter(proto.zeros.real, proto.zeros.imag, marker="o", s=70,
                   facecolors="none", edgecolors="#1f77b4", label="zeros", zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    # Unit circle for reference.
    t = np.linspace(0, 2 * np.pi, 400)
    ax.plot(np.cos(t), np.sin(t), color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Real (σ)")
    ax.set_ylabel("Imag (jω)")
    ax.set_title("Pole-zero map")
    ax.grid(True, alpha=0.3)
    ax.legend()
    ax.set_aspect("equal")
    fig.tight_layout()
    return fig


def plot_design(proto: Prototype, resp: FrequencyResponse,
                cutoff_hz: float | None = None, out_path: str | Path | None = None,
                show_group_delay: bool = True) -> plt.Figure:
    """Combined figure: Bode (left) + pole-zero (right). Saves if *out_path*."""
    fig_bode = plot_bode(resp, cutoff_hz=cutoff_hz, show_group_delay=show_group_delay)
    fig_pz = plot_pole_zero(proto)

    # Stitch into one figure.
    n_rows = fig_bode.axes[0].get_subplotspec().get_gridspec().get_geometry()[0] \
        if hasattr(fig_bode.axes[0], "get_subplotspec") else 2
    fig = plt.figure(figsize=(15, 4.2 * n_rows))
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[2.2, 1])
    ax_mag = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[1, 0])
    ax_pz = fig.add_subplot(gs[:, 1])

    x, unit = _freq_axis(resp.f_hz, cutoff_hz)
    ax_mag.plot(x, resp.mag_db, color="#1f77b4", lw=1.8)
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_title("Magnitude response")
    ax_mag.grid(True, which="both", alpha=0.3)
    ax_phase.plot(x, resp.phase_deg, color="#d62728", lw=1.4)
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.set_xlabel(f"Frequency ({unit})")
    ax_phase.grid(True, which="both", alpha=0.3)
    if cutoff_hz:
        xc, _ = _freq_axis(np.array([cutoff_hz]), cutoff_hz)
        ax_mag.axvline(xc[0], color="gray", ls="--", lw=1, alpha=0.7)
        ax_phase.axvline(xc[0], color="gray", ls="--", lw=1, alpha=0.7)

    if len(proto.poles):
        ax_pz.scatter(proto.poles.real, proto.poles.imag, marker="x", s=90,
                      color="#d62728", label="poles", zorder=3)
    if len(proto.zeros):
        ax_pz.scatter(proto.zeros.real, proto.zeros.imag, marker="o", s=70,
                      facecolors="none", edgecolors="#1f77b4", label="zeros", zorder=3)
    ax_pz.axhline(0, color="black", lw=0.8)
    ax_pz.axvline(0, color="black", lw=0.8)
    t = np.linspace(0, 2 * np.pi, 400)
    ax_pz.plot(np.cos(t), np.sin(t), color="gray", ls=":", lw=0.8, alpha=0.6)
    ax_pz.set_title("Pole-zero map")
    ax_pz.set_xlabel("Real (σ)")
    ax_pz.set_ylabel("Imag (jω)")
    ax_pz.grid(True, alpha=0.3)
    ax_pz.legend()
    ax_pz.set_aspect("equal")

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig


def plot_digital(dig, out_path: str | Path | None = None) -> plt.Figure:
    """Combined figure for a digital design.

    FIR:  Bode (mag/phase/group delay) + impulse-response stem.
    IIR:  Bode + z-plane pole-zero map (unit circle highlighted).
    """
    resp = dig.response()
    n_rows = 3
    fig = plt.figure(figsize=(15, 4.2 * n_rows))
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[2.2, 1])
    ax_mag = fig.add_subplot(gs[0, 0])
    ax_phase = fig.add_subplot(gs[1, 0])
    ax_gd = fig.add_subplot(gs[2, 0])
    ax_right = fig.add_subplot(gs[:, 1])

    f_khz = resp.f_hz / 1e3
    ax_mag.plot(f_khz, resp.mag_db, color="#1f77b4", lw=1.8)
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_title(f"Digital {dig.kind.upper()} response")
    ax_mag.grid(True, which="both", alpha=0.3)
    if dig.info.get("cutoff_hz"):
        for ax in (ax_mag, ax_phase, ax_gd):
            ax.axvline(dig.info["cutoff_hz"] / 1e3, color="gray",
                       ls="--", lw=1, alpha=0.7)
    if dig.info.get("cutoff2_hz"):
        for ax in (ax_mag, ax_phase, ax_gd):
            ax.axvline(dig.info["cutoff2_hz"] / 1e3, color="gray",
                       ls="--", lw=1, alpha=0.7)

    ax_phase.plot(f_khz, resp.phase_deg, color="#d62728", lw=1.4)
    ax_phase.set_ylabel("Phase (deg)")
    ax_phase.grid(True, alpha=0.3)

    gd = np.clip(resp.group_delay, *np.percentile(resp.group_delay, [1, 99]))
    ax_gd.plot(f_khz, gd * 1e3, color="#2ca02c", lw=1.4)
    ax_gd.set_ylabel("Group delay (ms)")
    ax_gd.set_xlabel("Frequency (kHz)")
    ax_gd.grid(True, alpha=0.3)

    if dig.kind == "fir":
        n = np.arange(len(dig.taps))
        ax_right.stem(n, dig.taps, basefmt=" ")
        ax_right.set_title(f"Impulse response ({len(dig.taps)} taps, "
                           f"{dig.window} window)")
        ax_right.set_xlabel("Sample")
        ax_right.set_ylabel("h[n]")
        ax_right.grid(True, alpha=0.3)
    else:
        ax_right.scatter(np.real(dig.poles), np.imag(dig.poles), marker="x",
                         s=90, color="#d62728", label="poles", zorder=3)
        if len(dig.zeros):
            ax_right.scatter(np.real(dig.zeros), np.imag(dig.zeros),
                             marker="o", s=70, facecolors="none",
                             edgecolors="#1f77b4", label="zeros", zorder=3)
        t = np.linspace(0, 2 * np.pi, 400)
        ax_right.plot(np.cos(t), np.sin(t), color="gray", ls=":", lw=0.8,
                      alpha=0.8)
        ax_right.set_title("z-plane pole-zero map")
        ax_right.set_xlabel("Re(z)")
        ax_right.set_ylabel("Im(z)")
        ax_right.grid(True, alpha=0.3)
        ax_right.legend()
        ax_right.set_aspect("equal")

    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig

def plot_time_response(step, impulse=None, title: str = "Time response",
                       out_path: str | Path | None = None) -> plt.Figure:
    """Step (and optionally impulse) response figure.

    ``step`` / ``impulse`` are :class:`filterlab.core.timedomain.TimeResponse`
    objects; the x-axis unit is chosen from the time scale (ms / µs / s).
    """
    n_rows = 2 if impulse is not None else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 3 * n_rows), sharex=True)
    axes = np.atleast_1d(axes)

    t_max = float(max(step.t[-1], impulse.t[-1] if impulse is not None else 0.0))
    if t_max >= 1.0:
        x, unit = step.t, "s"
        xi = impulse.t if impulse is not None else None
    elif t_max >= 1e-3:
        x, unit = step.t * 1e3, "ms"
        xi = impulse.t * 1e3 if impulse is not None else None
    else:
        x, unit = step.t * 1e6, "µs"
        xi = impulse.t * 1e6 if impulse is not None else None

    axes[0].plot(x, step.y, color="#1f77b4", lw=1.6)
    axes[0].set_ylabel("Step response")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(title)

    if impulse is not None:
        axes[1].plot(xi, impulse.y, color="#d62728", lw=1.6)
        axes[1].set_ylabel("Impulse response")
        axes[1].grid(True, alpha=0.3)

    axes[-1].set_xlabel(f"Time ({unit})")
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig


def plot_smith_chart(z, z0: float = 50.0, *, freqs=None,
                     r_circles=(0.0, 0.2, 0.5, 1.0, 2.0, 5.0),
                     x_arcs=(0.25, 0.5, 1.0, 2.0),
                     title: str = "Smith chart",
                     out_path: str | Path | None = None) -> plt.Figure:
    """Smith chart: impedance plane mapped onto the reflection-coefficient disk.

    ``z`` is one or more complex impedances (ohms); each is referred to the real
    reference ``z0`` and mapped by  Γ = (Z − Z0)/(Z + Z0)  (see
    :mod:`filterlab.smith` for the transforms and their verification).  The grid
    draws the constant-normalized-resistance circles and the constant-reactance
    arcs; ``z`` is overlaid as a trajectory (line + markers) so a frequency sweep
    of an impedance — e.g. a matching network's Z_in — reads as a path across the
    chart.  If ``freqs`` is given, the sweep's start and end are annotated.

    Special points are marked: match (Γ = 0, centre), short (Γ = −1) and open
    (Γ = +1).  Raises ``ValueError`` if any impedance equals −Z0 (Γ diverges).
    """
    from .smith import constant_r_circle, z_to_gamma

    if z0 <= 0:
        raise ValueError("reference impedance z0 must be positive")
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    if np.any(np.abs(z + z0) < 1e-12 * z0):
        raise ValueError("impedance equals -Z0: reflection coefficient diverges")
    gam = z_to_gamma(z, z0)

    fig, ax = plt.subplots(figsize=(6.4, 6.4))

    # --- grid: constant-r circles (full circles, internally tangent at Γ=+1)
    for r in r_circles:
        (cx, _), rad = constant_r_circle(r)
        t = np.linspace(0.0, 2.0 * np.pi, 721)
        ax.plot(cx + rad * np.cos(t), rad * np.sin(t),
                color="#9aa5b1", lw=0.7, alpha=0.8)
        # label at the circle's left real-axis crossing (r-1)/(r+1), below the
        # axis — every r-circle is tangent to the rim at Γ=+1, so labeling
        # there would stack all the labels on the open-circuit point.
        ax.text((r - 1.0) / (r + 1.0), -0.055, f"r={r:g}", fontsize=7,
                color="#5b6570", ha="center", va="top")

    # --- grid: constant-x arcs (sampled over r >= 0; stays inside |Γ| <= 1)
    r_param = np.linspace(0.0, 1e4, 800)
    for x in x_arcs:
        for sx in (+x, -x):
            zn = r_param + 1j * sx
            g = (zn - 1.0) / (zn + 1.0)
            ax.plot(g.real, g.imag, color="#9aa5b1", lw=0.7, alpha=0.8)

    # --- unit rim (r = 0, lossless) + real axis
    t = np.linspace(0.0, 2.0 * np.pi, 721)
    ax.plot(np.cos(t), np.sin(t), color="#3b4550", lw=1.2)
    ax.plot([-1.0, 1.0], [0.0, 0.0], color="#3b4550", lw=0.9)

    # --- special points
    ax.plot(0.0, 0.0, marker="+", ms=10, color="#2ca02c", mew=2, zorder=4)
    ax.text(0.03, 0.035, "match", fontsize=8, color="#2ca02c")
    ax.plot(-1.0, 0.0, marker="s", ms=5, color="#d62728", zorder=4)
    ax.text(-0.98, 0.05, "short", fontsize=8, color="#d62728")
    ax.plot(1.0, 0.0, marker="s", ms=5, color="#d62728", zorder=4)
    ax.text(0.9, 0.05, "open", fontsize=8, color="#d62728", ha="right")

    # --- impedance trajectory
    if len(gam) == 1:
        ax.plot(gam.real, gam.imag, marker="o", ms=8, color="#1f77b4",
                zorder=5, label="Z")
    else:
        ax.plot(gam.real, gam.imag, color="#1f77b4", lw=1.4, alpha=0.85,
                zorder=5)
        ax.plot(gam.real, gam.imag, marker=".", ms=6, color="#1f77b4",
                zorder=5)
        if freqs is not None:
            freqs = np.asarray(freqs, dtype=float)
            if len(freqs) == len(gam):
                ax.annotate(f"{freqs[0]:g}", (gam.real[0], gam.imag[0]),
                            textcoords="offset points", xytext=(8, 8),
                            fontsize=8, color="#1f77b4")
                ax.annotate(f"{freqs[-1]:g}", (gam.real[-1], gam.imag[-1]),
                            textcoords="offset points", xytext=(8, 8),
                            fontsize=8, color="#1f77b4")

    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_xlabel("Real (Γ)")
    ax.set_ylabel("Imaginary (Γ)")
    ax.set_title(title)
    ax.grid(False)  # the chart grid *is* the grid
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig


def plot_polar_response(resp: FrequencyResponse, cutoff_hz: float | None = None,
                        title: str = "Polar response",
                        out_path: str | Path | None = None) -> plt.Figure:
    """Polar display of a frequency response: radius = |H|, angle = phase.

    The classic classic RF CAD-style polar plot — the transfer function traced
    in the complex plane as frequency sweeps:  radius ``r = |H(jw)|`` (linear,
    from ``mag_db``) at angle ``theta = arg H(jw)`` (unwrapped phase, converted
    to radians).  A lowpass spirals clockwise from the unit radius at DC toward
    the origin; the wrap-around count reflects the filter order (each pole adds
    -90 deg of phase).  If ``cutoff_hz`` is given the cutoff sample is marked.
    """
    mag = 10.0 ** (resp.mag_db / 20.0)
    theta = np.radians(resp.phase_deg)

    fig, ax = plt.subplots(subplot_kw={"projection": "polar"},
                           figsize=(6.4, 6.4))
    ax.plot(theta, mag, color="#1f77b4", lw=1.4)
    if cutoff_hz:
        i = int(np.argmin(np.abs(resp.f_hz - cutoff_hz)))
        ax.plot(theta[i], mag[i], marker="o", ms=7, color="#d62728",
                zorder=4, label=f"f_c = {cutoff_hz:g} Hz")
        ax.legend(fontsize=8, loc="upper right")
    ax.set_title(title)
    fig.tight_layout()
    if out_path:
        fig.savefig(out_path, dpi=130)
    return fig
