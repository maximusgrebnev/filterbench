"""Matplotlib-based figures for FilterBench designs.

Uses ``Agg`` when running headless (CLI/CI/batch) without clobbering an
already-active interactive Qt backend in the desktop GUI.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

if "matplotlib.pyplot" not in sys.modules and "PySide6" not in sys.modules:
    matplotlib.use("Agg")  # headless-safe; must precede pyplot import
import matplotlib.pyplot as plt
import numpy as np

from .core.prototype import Prototype
from .core.response import FrequencyResponse

__all__ = ["plot_bode", "plot_pole_zero", "plot_design", "plot_digital",
           "plot_time_response", "plot_smith_chart", "plot_polar_response"]


def _freq_axis(f_hz: np.ndarray, cutoff_hz: float | None = None):
    """Pick sane x-axis frequency units (Hz / kHz / MHz / GHz)."""
    ref = cutoff_hz if (cutoff_hz and cutoff_hz > 0) else (
        float(np.max(f_hz)) if len(f_hz) else 1.0)
    if ref >= 1e9:
        return f_hz / 1e9, "GHz", 1e9
    if ref >= 1e6:
        return f_hz / 1e6, "MHz", 1e6
    if ref >= 1e3:
        return f_hz / 1e3, "kHz", 1e3
    return f_hz, "Hz", 1.0


def _delay_axis(gd_s: np.ndarray):
    """Pick sane group-delay units (s / ms / µs / ns) from finite samples."""
    finite = gd_s[np.isfinite(gd_s)]
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    if peak == 0.0 or peak >= 1.0:
        return gd_s, "s"
    if peak >= 1e-3:
        return gd_s * 1e3, "ms"
    if peak >= 1e-6:
        return gd_s * 1e6, "µs"
    return gd_s * 1e9, "ns"


def _draw_bode_on_axes(axes, resp: FrequencyResponse,
                       cutoff_hz: float | None = None,
                       cutoff2_hz: float | None = None,
                       log_freq: bool = True,
                       title: str = "Filter response") -> None:
    """Draw magnitude, phase, and optional group delay onto *axes*."""
    x, unit, f_scale = _freq_axis(resp.f_hz, cutoff_hz)
    axes[0].plot(x, resp.mag_db, color="#1f77b4", lw=1.8)
    axes[0].set_ylabel("Magnitude (dB)")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].set_title(title)

    axes[1].plot(x, resp.phase_deg, color="#d62728", lw=1.4)
    axes[1].set_ylabel("Phase (deg)")
    axes[1].grid(True, which="both", alpha=0.3)

    if len(axes) >= 3:
        gd = resp.group_delay
        finite = gd[np.isfinite(gd)]
        if finite.size >= 4:
            lo, hi = np.percentile(finite, [1, 99])
            gd = np.clip(gd, lo, hi)
        gd_scaled, gd_unit = _delay_axis(gd)
        axes[2].plot(x, gd_scaled, color="#2ca02c", lw=1.4)
        axes[2].set_ylabel(f"Group delay ({gd_unit})")
        axes[2].grid(True, which="both", alpha=0.3)

    if log_freq and np.all(x > 0):
        for ax in axes:
            ax.set_xscale("log")

    for fc in (cutoff_hz, cutoff2_hz):
        if fc and fc > 0:
            xc = fc / f_scale
            for ax in axes:
                ax.axvline(xc, color="gray", ls="--", lw=1, alpha=0.7)

    axes[-1].set_xlabel(f"Frequency ({unit})")


def _draw_pz_on_axis(ax, proto: Prototype,
                     cutoff_hz: float | None = None) -> None:
    """Draw the s-plane pole-zero map onto *ax*."""
    if len(proto.poles):
        ax.scatter(proto.poles.real, proto.poles.imag, marker="x", s=90,
                   color="#d62728", label="poles", zorder=3)
    if len(proto.zeros):
        ax.scatter(proto.zeros.real, proto.zeros.imag, marker="o", s=70,
                   facecolors="none", edgecolors="#1f77b4", label="zeros", zorder=3)
    ax.axhline(0, color="black", lw=0.8)
    ax.axvline(0, color="black", lw=0.8)
    # Reference circle at ωc = 2π·fc (or unit circle for normalized prototypes).
    if cutoff_hz and cutoff_hz > 0:
        rad = 2.0 * np.pi * cutoff_hz
    else:
        max_r = float(np.max(np.abs(proto.poles))) if len(proto.poles) else 1.0
        rad = 1.0 if max_r <= 5.0 else None
    if rad is not None:
        t = np.linspace(0, 2 * np.pi, 400)
        ax.plot(rad * np.cos(t), rad * np.sin(t),
                color="gray", ls=":", lw=0.8, alpha=0.6)
    ax.set_xlabel("Real (σ)")
    ax.set_ylabel("Imag (jω)")
    ax.set_title("Pole-zero map")
    ax.grid(True, alpha=0.3)
    if len(proto.poles) or len(proto.zeros):
        ax.legend()
    ax.set_aspect("equal")


def plot_bode(resp: FrequencyResponse, cutoff_hz: float | None = None,
              show_group_delay: bool = True,
              cutoff2_hz: float | None = None) -> plt.Figure:
    """Magnitude + phase (and optionally group delay) Bode plot."""
    n_rows = 3 if show_group_delay else 2
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 3 * n_rows), sharex=True)
    axes = np.atleast_1d(axes)
    _draw_bode_on_axes(axes, resp, cutoff_hz=cutoff_hz, cutoff2_hz=cutoff2_hz,
                       log_freq=True, title="Filter response")
    fig.tight_layout()
    return fig


def plot_pole_zero(proto: Prototype,
                   cutoff_hz: float | None = None) -> plt.Figure:
    """Pole-zero map on the complex s-plane."""
    fig, ax = plt.subplots(figsize=(6, 6))
    _draw_pz_on_axis(ax, proto, cutoff_hz=cutoff_hz)
    fig.tight_layout()
    return fig


def plot_design(proto: Prototype, resp: FrequencyResponse,
                cutoff_hz: float | None = None, out_path: str | Path | None = None,
                show_group_delay: bool = True,
                cutoff2_hz: float | None = None) -> plt.Figure:
    """Combined figure: Bode (left) + pole-zero (right). Saves if *out_path*."""
    n_rows = 3 if show_group_delay else 2
    fig = plt.figure(figsize=(15, 4.2 * n_rows))
    gs = fig.add_gridspec(n_rows, 2, width_ratios=[2.2, 1])
    bode_axes = [fig.add_subplot(gs[0, 0])]
    for row in range(1, n_rows):
        bode_axes.append(fig.add_subplot(gs[row, 0], sharex=bode_axes[0]))
    ax_pz = fig.add_subplot(gs[:, 1])

    _draw_bode_on_axes(bode_axes, resp, cutoff_hz=cutoff_hz,
                       cutoff2_hz=cutoff2_hz, log_freq=True,
                       title="Magnitude response")
    _draw_pz_on_axis(ax_pz, proto, cutoff_hz=cutoff_hz)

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
    ax_phase = fig.add_subplot(gs[1, 0], sharex=ax_mag)
    ax_gd = fig.add_subplot(gs[2, 0], sharex=ax_mag)
    ax_right = fig.add_subplot(gs[:, 1])

    _draw_bode_on_axes(
        [ax_mag, ax_phase, ax_gd], resp,
        cutoff_hz=dig.info.get("cutoff_hz"),
        cutoff2_hz=dig.info.get("cutoff2_hz"),
        log_freq=False,
        title=f"Digital {dig.kind.upper()} response",
    )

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

    ``step`` / ``impulse`` are :class:`filterbench.core.timedomain.TimeResponse`
    objects; the x-axis unit is chosen from the time scale (s / ms / µs / ns).
    """
    n_rows = 2 if impulse is not None else 1
    fig, axes = plt.subplots(n_rows, 1, figsize=(9, 3 * n_rows), sharex=True)
    axes = np.atleast_1d(axes)

    t_max = float(max(step.t[-1], impulse.t[-1] if impulse is not None else 0.0))
    if t_max >= 1.0:
        scale, unit = 1.0, "s"
    elif t_max >= 1e-3:
        scale, unit = 1e3, "ms"
    elif t_max >= 1e-6:
        scale, unit = 1e6, "µs"
    else:
        scale, unit = 1e9, "ns"
    x = step.t * scale
    xi = impulse.t * scale if impulse is not None else None

    axes[0].plot(x, step.y, color="#1f77b4", lw=1.6)
    axes[0].set_ylabel("Step response")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_title(title)

    if impulse is not None:
        from .core.timedomain import analyze_ringing

        axes[1].plot(xi, impulse.y, color="#d62728", lw=1.6)
        axes[1].axhline(0.0, color="#6b7280", lw=0.7, ls=":", alpha=0.6)
        axes[1].set_ylabel("Impulse / Ringing")
        axes[1].grid(True, alpha=0.3)
        try:
            ring = analyze_ringing(impulse)
            band_y = ring.settle_band * abs(ring.peak_value)
            if band_y > 0.0:
                axes[1].axhspan(-band_y, band_y, color="#d62728", alpha=0.07)
            axes[1].axvline(ring.settling_time_s * scale, color="#6b7280", ls="--", lw=0.9, alpha=0.75)
            axes[1].text(
                0.985, 0.08, f"Filter Ringing: {ring.short_summary()}",
                transform=axes[1].transAxes, ha="right", va="bottom",
                fontsize=8.2, fontweight="bold", color="#111827",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#ffffff",
                          edgecolor="#d62728", lw=0.8, alpha=0.9),
            )
        except ValueError:
            pass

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
    """Smith chart: impedance plane mapped onto the reflection-coefficient disk."""
    from .smith import constant_r_circle, constant_x_circle, z_to_gamma

    if not (math.isfinite(z0) and z0 > 0.0):
        raise ValueError("reference impedance z0 must be positive and finite")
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
        ax.text((r - 1.0) / (r + 1.0), -0.055, f"r={r:g}", fontsize=7,
                color="#5b6570", ha="center", va="top")

    # --- grid: constant-x circular arcs clipped cleanly to |Γ| <= 1
    for x in x_arcs:
        for sx in (+x, -x):
            (cx, cy), rad = constant_x_circle(sx)
            # Circle centered at (1, 1/sx) of radius 1/|sx| intersects |Γ|=1
            # at Γ = +1 (angle = -pi/2 for sx>0, +pi/2 for sx<0) and at
            # z = j*sx -> Γ_0 = (j*sx - 1)/(j*sx + 1).
            g0 = (1j * sx - 1.0) / (1j * sx + 1.0)
            a_open = math.atan2(0.0 - cy, 1.0 - cx)
            a_rim = math.atan2(g0.imag - cy, g0.real - cx)
            # Always take the short arc inside the unit disk
            da = (a_rim - a_open + math.pi) % (2.0 * math.pi) - math.pi
            ang = np.linspace(a_open, a_open + da, 300)
            ax.plot(cx + rad * np.cos(ang), cy + rad * np.sin(ang),
                    color="#9aa5b1", lw=0.7, alpha=0.8)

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
    """Polar display of a frequency response: radius = |H|, angle = phase."""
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
