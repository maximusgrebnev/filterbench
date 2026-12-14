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
           "plot_time_response"]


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
