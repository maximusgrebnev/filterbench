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
           "plot_time_response", "plot_smith_chart", "plot_polar_response",
           "apply_group_delay_ylim", "FreeSpacePlacer"]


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


def passband_freq_mask(
    freq_hz: np.ndarray,
    *,
    cutoff_hz: float | None = None,
    cutoff2_hz: float | None = None,
    mag_db: np.ndarray | None = None,
    ftype: str | None = None,
) -> np.ndarray:
    """Return a boolean mask selecting the passband & corner region of ``freq_hz``."""
    f = np.asarray(freq_hz, dtype=float)
    n = f.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    ft = (ftype or "").strip().lower()
    if not ft and mag_db is not None and len(mag_db) == n:
        m = np.asarray(mag_db, dtype=float)
        fin = np.isfinite(m)
        if np.count_nonzero(fin) >= 6:
            k_edge = max(1, n // 10)
            m_lo = float(np.nanmedian(m[:k_edge]))
            m_hi = float(np.nanmedian(m[-k_edge:]))
            if cutoff_hz and cutoff2_hz and cutoff2_hz > cutoff_hz > 0:
                mid = (f >= cutoff_hz) & (f <= cutoff2_hz) & fin
                m_mid = float(np.nanmedian(m[mid])) if np.any(mid) else -999.0
                ft = "bandpass" if m_mid > max(m_lo, m_hi) - 3.0 else "bandstop"
            elif cutoff_hz and cutoff_hz > 0:
                ft = "highpass" if m_hi > m_lo + 3.0 else "lowpass"
    if ft == "lowpass" and cutoff_hz and cutoff_hz > 0:
        mask = f <= 1.15 * cutoff_hz
    elif ft == "highpass" and cutoff_hz and cutoff_hz > 0:
        mask = f >= 0.85 * cutoff_hz
    elif ft == "bandpass" and cutoff_hz and cutoff2_hz and cutoff2_hz > cutoff_hz > 0:
        mask = (f >= 0.85 * cutoff_hz) & (f <= 1.15 * cutoff2_hz)
    elif ft == "bandstop" and cutoff_hz and cutoff2_hz and cutoff2_hz > cutoff_hz > 0:
        mask = (f <= 1.15 * cutoff_hz) | (f >= 0.85 * cutoff2_hz)
    elif cutoff_hz and cutoff_hz > 0 and not cutoff2_hz:
        mask = f <= 1.15 * cutoff_hz
    else:
        mask = np.ones(n, dtype=bool)
    return mask if np.count_nonzero(mask) >= 6 else np.ones(n, dtype=bool)


def apply_group_delay_ylim(
    ax,
    freq_hz: np.ndarray,
    tau_scaled: np.ndarray,
    fc_hz: float | None = None,
    *,
    fc2_hz: float | None = None,
    mag_db: np.ndarray | None = None,
    ftype: str | None = None,
    unit: str = "ns",
    clip_negative_notch: bool = True,
    note_text: str | None = None,
    note_loc: str = "bottom_notch",
    note_bg: str = "#ffffff",
    note_edge: str = "#cccccc",
    note_fg: str = "#555555",
) -> tuple[float, float]:
    """Set readable Y limits for group delay when finite-Q notches dip negative.

    Works across lowpass, highpass, bandpass, and bandstop responses and any
    delay unit (``s`` / ``ms`` / ``µs`` / ``ns``).  When a deep negative spike
    at a transmission zero is clipped below the axis floor, annotates the chart
    with the true raw minimum while keeping the passband plateau readable.
    """
    f_arr = np.asarray(freq_hz, dtype=float)
    t_arr = np.asarray(tau_scaled, dtype=float)
    finite = np.isfinite(t_arr) & np.isfinite(f_arr)
    if not np.any(finite):
        return ax.get_ylim()

    f = f_arr[finite]
    tau = t_arr[finite]

    if not clip_negative_notch:
        lo, hi = float(np.min(tau)), float(np.max(tau))
        pad = 0.08 * max(hi - lo, 1e-6)
        ax.set_ylim(lo - pad, hi + pad)
        return ax.get_ylim()

    m_fin = (
        np.asarray(mag_db, dtype=float)[finite]
        if (mag_db is not None and len(mag_db) == len(f_arr))
        else None
    )
    band_mask = passband_freq_mask(
        f, cutoff_hz=fc_hz, cutoff2_hz=fc2_hz, mag_db=m_fin, ftype=ftype
    )
    band = tau[band_mask]
    ref = band if band.size >= 6 else tau
    pos = ref[ref >= 0.0]

    if pos.size:
        p99 = float(np.percentile(pos, 99.5))
        pmax = float(np.max(pos))
        hi = pmax if pmax <= 1.35 * max(p99, 1e-12) else p99
    else:
        hi = float(np.max(ref))
    hi = max(hi, 1e-6)
    lo = -0.12 * hi

    y_min_raw = float(np.min(tau))
    ax.set_ylim(lo, hi * 1.24)

    if y_min_raw < lo:
        txt = note_text or f"↓ Clipped (min: {y_min_raw:.3g} {unit})"
        if note_loc == "bottom_notch":
            # Anchor right at the bottom border directly over the clipped notch spikes
            clipped_f = f[tau < lo]
            if clipped_f.size and f[0] > 0 and f[-1] > f[0] and ax.get_xscale() == "log":
                log_lo, log_hi = math.log10(float(f[0])), math.log10(float(f[-1]))
                u_c = (math.log10(float(np.median(clipped_f))) - log_lo) / max(1e-9, log_hi - log_lo)
            elif clipped_f.size and f[-1] > f[0]:
                u_c = (float(np.median(clipped_f)) - float(f[0])) / max(1e-9, float(f[-1] - f[0]))
            else:
                u_c = 0.5
            if u_c < 0.25:
                nx, ny, nha, nva = 0.015, 0.03, "left", "bottom"
            elif u_c > 0.75:
                nx, ny, nha, nva = 0.985, 0.03, "right", "bottom"
            else:
                nx, ny, nha, nva = u_c, 0.03, "center", "bottom"
        else:
            loc_map = {
                "upper right": (0.985, 0.90, "right", "top"),
                "center right": (0.985, 0.54, "right", "center"),
                "upper left": (0.015, 0.90, "left", "top"),
                "center left": (0.015, 0.54, "left", "center"),
                "lower left": (0.015, 0.03, "left", "bottom"),
                "lower right": (0.985, 0.03, "right", "bottom"),
                "lower center": (0.50, 0.03, "center", "bottom"),
            }
            nx, ny, nha, nva = loc_map.get(note_loc, (0.50, 0.03, "center", "bottom"))
        t_obj = ax.text(
            nx,
            ny,
            txt,
            transform=ax.transAxes,
            fontsize=6.9,
            fontweight="bold",
            color=note_fg,
            va=nva,
            ha=nha,
            bbox=dict(
                boxstyle="round,pad=0.22",
                facecolor=note_bg,
                edgecolor=note_edge,
                lw=0.8,
                alpha=0.92,
            ),
            zorder=7,
        )
        t_obj.set_in_layout(False)
    return ax.get_ylim()


def _clip_segments_to_box(
    u0: np.ndarray,
    v0: np.ndarray,
    u1: np.ndarray,
    v1: np.ndarray,
    lo: float = -0.05,
    hi: float = 1.05,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Liang-Barsky clip of 2D segments against [lo, hi] x [lo, hi]."""
    du = u1 - u0
    dv = v1 - v0
    t0 = np.zeros_like(u0, dtype=float)
    t1 = np.ones_like(u0, dtype=float)
    valid = np.ones(len(u0), dtype=bool)
    for p, q in (
        (-du, u0 - lo),
        (du, hi - u0),
        (-dv, v0 - lo),
        (dv, hi - v0),
    ):
        par = np.abs(p) < 1e-12
        valid &= ~(par & (q < 0.0))
        safe_p = np.where(par, 1.0, p)
        r = q / safe_p
        neg = (~par) & (p < 0.0)
        pos = (~par) & (p > 0.0)
        t0 = np.where(neg, np.maximum(t0, r), t0)
        t1 = np.where(pos, np.minimum(t1, r), t1)
    valid &= t0 <= t1
    if not np.any(valid):
        empty = np.empty(0, dtype=float)
        return empty, empty, empty, empty
    idx = np.where(valid)[0]
    ta, tb = t0[idx], t1[idx]
    return (
        u0[idx] + ta * du[idx],
        v0[idx] + ta * dv[idx],
        u0[idx] + tb * du[idx],
        v0[idx] + tb * dv[idx],
    )


def _segments_intersect(
    ax: float,
    ay: float,
    bx: np.ndarray,
    by: np.ndarray,
    cx: float,
    cy: float,
    dx: float,
    dy: float,
) -> np.ndarray:
    """Vectorized proper segment intersection test between (A -> B[m]) and (C -> D)."""
    abx = bx - ax
    aby = by - ay
    cdx = dx - cx
    cdy = dy - cy
    denom = abx * cdy - aby * cdx
    acx = cx - ax
    acy = cy - ay
    safe_d = np.where(np.abs(denom) > 1e-12, denom, 1.0)
    t = (acx * cdy - acy * cdx) / safe_d
    u = (acx * aby - acy * abx) / safe_d
    return (np.abs(denom) > 1e-12) & (t > 0.04) & (t < 0.96) & (u > 0.04) & (u < 0.96)


class FreeSpacePlacer:
    """Curve- and obstacle-aware callout plate allocator in normalized axes coords (u, v).

    Places rectangular annotation plates inside curve-free pockets while avoiding
    plotted traces (including steep vertical jumps and clipped spikes), legends,
    markers, reference lines, previously placed plates, and crossed leader lines.
    """

    def __init__(
        self,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        *,
        log_x: bool = False,
        ax_w_pt: float = 420.0,
        ax_h_pt: float = 200.0,
    ) -> None:
        self.x0 = float(xlim[0])
        self.x1 = float(xlim[1])
        self.y0 = float(ylim[0])
        self.y1 = float(ylim[1])
        self.log_x = bool(log_x and self.x0 > 0.0 and self.x1 > self.x0)
        if self.log_x:
            self._lx0 = math.log10(self.x0)
            self._lx_span = max(1e-12, math.log10(self.x1) - self._lx0)
        else:
            self._lx0 = 0.0
            self._lx_span = 1.0
        self._x_span = max(1e-12, self.x1 - self.x0)
        self._y_span = max(1e-12, self.y1 - self.y0)
        self.ax_w_pt = max(140.0, float(ax_w_pt))
        self.ax_h_pt = max(60.0, float(ax_h_pt))
        self._curve_u: list[np.ndarray] = []
        self._curve_v: list[np.ndarray] = []
        self._curve_w: list[np.ndarray] = []
        self._cu_all: np.ndarray | None = None
        self._cv_all: np.ndarray | None = None
        self._cw_all: np.ndarray | None = None
        self._dirty: bool = False
        self.occupied: list[tuple[float, float, float, float]] = []
        self.markers: list[tuple[float, float]] = []
        self.vlines: list[float] = []
        self.hlines: list[float] = []
        self.leaders: list[tuple[float, float, float, float]] = []

    def to_uv(self, x: float, y: float) -> tuple[float, float]:
        if self.log_x and x > 0.0:
            u = (math.log10(float(x)) - self._lx0) / self._lx_span
        else:
            u = (float(x) - self.x0) / self._x_span
        v = (float(y) - self.y0) / self._y_span
        return u, v

    def add_curve(self, x: Any, y: Any, *, weight: float = 1.0) -> None:
        """Register a plotted curve, clipping and subdividing steep visible segments."""
        if x is None or y is None:
            return
        xa = np.asarray(x, dtype=float)
        ya = np.asarray(y, dtype=float)
        n = min(xa.size, ya.size)
        if n == 0:
            return
        xa, ya = xa[:n], ya[:n]
        fin = np.isfinite(xa) & np.isfinite(ya)
        if self.log_x:
            fin &= xa > 0.0
        if not np.any(fin):
            return
        # Map finite entries; non-finite entries split polylines naturally
        u = np.full(n, np.nan, dtype=float)
        v = np.full(n, np.nan, dtype=float)
        if self.log_x:
            u[fin] = (np.log10(xa[fin]) - self._lx0) / self._lx_span
        else:
            u[fin] = (xa[fin] - self.x0) / self._x_span
        v[fin] = (ya[fin] - self.y0) / self._y_span

        if n == 1:
            if -0.05 <= u[0] <= 1.05 and -0.05 <= v[0] <= 1.05:
                self._curve_u.append(u[:1].copy())
                self._curve_v.append(v[:1].copy())
                self._curve_w.append(np.full(1, float(weight), dtype=float))
                self._dirty = True
            return

        seg_ok = fin[:-1] & fin[1:]
        if not np.any(seg_ok):
            return
        au, av, bu, bv = _clip_segments_to_box(
            u[:-1][seg_ok], v[:-1][seg_ok], u[1:][seg_ok], v[1:][seg_ok]
        )
        if au.size == 0:
            return

        seg_len = np.hypot(bu - au, bv - av)
        # Keep representative vertices (strided if very dense) plus endpoints of long segments
        stride = max(1, au.size // 380)
        keep_idx = np.zeros(au.size, dtype=bool)
        keep_idx[::stride] = True
        keep_idx[-1] = True
        steep = seg_len > 0.014
        keep_idx |= steep

        pts_u: list[np.ndarray] = [au[keep_idx], bu[keep_idx]]
        pts_v: list[np.ndarray] = [av[keep_idx], bv[keep_idx]]

        steep_ids = np.where(steep)[0]
        if steep_ids.size:
            sub_u: list[np.ndarray] = []
            sub_v: list[np.ndarray] = []
            for idx in steep_ids:
                k = min(36, int(math.ceil(float(seg_len[idx]) / 0.011)))
                if k > 1:
                    ts = np.linspace(0.0, 1.0, k + 1, dtype=float)[1:-1]
                    sub_u.append(au[idx] + ts * (bu[idx] - au[idx]))
                    sub_v.append(av[idx] + ts * (bv[idx] - av[idx]))
            if sub_u:
                pts_u.append(np.concatenate(sub_u))
                pts_v.append(np.concatenate(sub_v))

        cu = np.concatenate(pts_u)
        cv = np.concatenate(pts_v)
        self._curve_u.append(cu)
        self._curve_v.append(cv)
        self._curve_w.append(np.full(cu.size, float(weight), dtype=float))
        self._dirty = True

    def add_marker(self, x: float, y: float) -> None:
        if math.isfinite(x) and math.isfinite(y):
            if not self.log_x or x > 0.0:
                self.markers.append(self.to_uv(x, y))

    def add_vline(self, x: float) -> None:
        if math.isfinite(x) and (not self.log_x or x > 0.0):
            u, _ = self.to_uv(x, self.y0)
            if -0.02 <= u <= 1.02:
                self.vlines.append(u)

    def add_hline(self, y: float) -> None:
        if math.isfinite(y):
            _, v = self.to_uv(self.x0 if not self.log_x else max(self.x0, 1e-12), y)
            if -0.02 <= v <= 1.02:
                self.hlines.append(v)

    def reserve_rect(self, u0: float, v0: float, u1: float, v1: float) -> None:
        self.occupied.append((min(u0, u1), min(v0, v1), max(u0, u1), max(v0, v1)))

    def estimate_box_uv(self, text: str, fontsize: float = 7.6) -> tuple[float, float]:
        lines = str(text or "").splitlines() or [""]
        max_ch = max(len(ln) for ln in lines)
        n_ln = len(lines)
        box_w_pt = max_ch * (fontsize * 0.62) + 2.0 * (fontsize * 0.36 + 2.0)
        box_h_pt = n_ln * (fontsize * 1.24) + 2.0 * (fontsize * 0.28 + 1.1)
        bw = min(0.84, box_w_pt / self.ax_w_pt)
        bh = min(0.62, box_h_pt / self.ax_h_pt)
        return bw, bh

    def reserve_legend(self, loc: str, labels: list[str], fontsize: float = 8.2) -> None:
        if not labels:
            return
        max_ch = max(len(str(lb)) for lb in labels)
        leg_w_pt = 28.0 + max_ch * (fontsize * 0.58) + 16.0
        leg_h_pt = len(labels) * (fontsize * 1.48) + 14.0
        lw = min(0.46, leg_w_pt / self.ax_w_pt)
        lh = min(0.55, leg_h_pt / self.ax_h_pt)
        px, py = 0.018, 0.022
        if loc == "lower left":
            self.reserve_rect(px, py, px + lw, py + lh)
        elif loc == "lower right":
            self.reserve_rect(1.0 - px - lw, py, 1.0 - px, py + lh)
        elif loc == "upper right":
            self.reserve_rect(1.0 - px - lw, 1.0 - py - lh, 1.0 - px, 1.0 - py)
        elif loc == "upper left":
            self.reserve_rect(px, 1.0 - py - lh, px + lw, 1.0 - py)

    def reserve_axes_text(self, text_artist) -> None:
        """Reserve the bounding box of a static axes-fraction text badge (e.g. Rise Time)."""
        if text_artist is None:
            return
        tx, ty = text_artist.get_position()
        ha = text_artist.get_ha()
        va = text_artist.get_va()
        fs = float(text_artist.get_fontsize() or 7.6)
        bw, bh = self.estimate_box_uv(text_artist.get_text(), fontsize=fs)
        if ha == "right":
            u0, u1 = tx - bw, tx
        elif ha == "center":
            u0, u1 = tx - bw * 0.5, tx + bw * 0.5
        else:
            u0, u1 = tx, tx + bw
        if va == "top":
            v0, v1 = ty - bh, ty
        elif va == "center":
            v0, v1 = ty - bh * 0.5, ty + bh * 0.5
        else:
            v0, v1 = ty, ty + bh
        self.reserve_rect(u0, v0, u1, v1)

    def _sync_curves(self) -> None:
        if not self._dirty:
            return
        if self._curve_u:
            self._cu_all = np.concatenate(self._curve_u)
            self._cv_all = np.concatenate(self._curve_v)
            self._cw_all = np.concatenate(self._curve_w)
        else:
            self._cu_all = self._cv_all = self._cw_all = None
        self._dirty = False

    def reset_placements(self, *, ax_w_pt: float, ax_h_pt: float) -> None:
        """Reset dynamic placements for fast re-layout after canvas resize without rebuilding curves."""
        self.ax_w_pt = max(120.0, float(ax_w_pt))
        self.ax_h_pt = max(54.0, float(ax_h_pt))
        self.occupied.clear()
        self.leaders.clear()

    def allocate(
        self,
        x: float,
        y: float,
        text: str,
        *,
        fontsize: float = 7.6,
        prefer_dx: float = 0.0,
        prefer_dy: float = 0.0,
        u_bounds: tuple[float, float] = (0.015, 0.985),
        v_bounds: tuple[float, float] = (0.035, 0.965),
        prefer_u_range: tuple[float, float] | None = None,
        radial_max: float | None = None,
        coord_mode: str = "axes_fraction",
    ) -> tuple[tuple[float, float], str]:
        """Choose a collision-free plate center for ``(x, y)`` and register its box & leader."""
        self._sync_curves()
        u_a, v_a = self.to_uv(x, y)
        bw, bh = self.estimate_box_uv(text, fontsize=fontsize)
        hx, hy = bw * 0.5, bh * 0.5

        u_lo = max(0.012, float(u_bounds[0])) + hx
        u_hi = min(0.988, float(u_bounds[1])) - hx
        v_lo = max(0.028, float(v_bounds[0])) + hy
        v_hi = min(0.972, float(v_bounds[1])) - hy
        if u_lo > u_hi:
            u_mid = max(hx + 0.01, min(1.0 - hx - 0.01, 0.5 * (u_bounds[0] + u_bounds[1])))
            u_lo = u_hi = u_mid
        if v_lo > v_hi:
            v_mid = max(hy + 0.02, min(1.0 - hy - 0.02, 0.5 * (v_bounds[0] + v_bounds[1])))
            v_lo = v_hi = v_mid

        # 1. Concentric rings around anchor using exact ray-to-box-border clearance
        angles = np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False)
        ca, sa = np.cos(angles), np.sin(angles)
        t_box = np.minimum(hx / np.maximum(np.abs(ca), 1e-6), hy / np.maximum(np.abs(sa), 1e-6))
        min_gap = max(8.0 / self.ax_w_pt, 8.0 / self.ax_h_pt, 0.024)
        extras = (min_gap, min_gap + 0.045, min_gap + 0.105, min_gap + 0.18, min_gap + 0.27, min_gap + 0.38)
        cand_u_list: list[np.ndarray] = []
        cand_v_list: list[np.ndarray] = []
        for ex in extras:
            r = t_box + ex
            cand_u_list.append(u_a + ca * r)
            cand_v_list.append(v_a + sa * r)

        # 2. Dense full-region grid (13 x 11) so narrow/tall pockets are never skipped
        gx = np.linspace(u_lo, u_hi, 13)
        gy = np.linspace(v_lo, v_hi, 11)
        GU, GV = np.meshgrid(gx, gy)
        cand_u_list.append(GU.ravel())
        cand_v_list.append(GV.ravel())

        U = np.clip(np.concatenate(cand_u_list), u_lo, u_hi)
        V = np.clip(np.concatenate(cand_v_list), v_lo, v_hi)

        if radial_max is not None:
            rad = np.hypot(2.0 * U - 1.0, 2.0 * V - 1.0)
            ok_rad = rad <= float(radial_max)
            if np.any(ok_rad):
                U, V = U[ok_rad], V[ok_rad]

        M = U.size
        cost = np.zeros(M, dtype=float)

        pad_u = 3.5 / self.ax_w_pt
        pad_v = 3.0 / self.ax_h_pt
        box_pad_u = 5.0 / self.ax_w_pt
        box_pad_v = 4.5 / self.ax_h_pt

        # Tier 1 (Hard Veto): Overlap with legends, static cards, and previously placed plates
        for ou0, ov0, ou1, ov1 in self.occupied:
            ov_u = np.maximum(0.0, np.minimum(U + hx + box_pad_u, ou1) - np.maximum(U - hx - box_pad_u, ou0))
            ov_v = np.maximum(0.0, np.minimum(V + hy + box_pad_v, ov1) - np.maximum(V - hy - box_pad_v, ov0))
            hit = (ov_u > 0.0) & (ov_v > 0.0)
            cost += np.where(hit, 20000.0 + 80000.0 * ov_u * ov_v, 0.0)

        # Tier 2: Overlap with markers (including own anchor dot)
        m_pad_u = 7.5 / self.ax_w_pt
        m_pad_v = 7.5 / self.ax_h_pt
        for mu, mv in (*self.markers, (u_a, v_a)):
            m_hit = (np.abs(U - mu) < hx + m_pad_u) & (np.abs(V - mv) < hy + m_pad_v)
            cost += np.where(m_hit, 8000.0, 0.0)

        # Tier 3: Curve collision (bounded below Tier 1/2 so plates never stack to avoid a line)
        cu, cv, cw = self._cu_all, self._cv_all, self._cw_all
        if cu is not None and cu.size:
            dx_box = np.maximum(0.0, np.abs(U[:, None] - cu[None, :]) - (hx + pad_u))
            dy_box = np.maximum(0.0, np.abs(V[:, None] - cv[None, :]) - (hy + pad_v))
            inside = (dx_box == 0.0) & (dy_box == 0.0)
            strong_mask = cw >= 0.5
            if np.any(strong_mask):
                strong_w = np.sum(inside[:, strong_mask] * cw[None, strong_mask], axis=1)
                strong_hit = strong_w > 0.0
                # Strong binary touch (1200) + smooth saturation up to 4000
                cost += np.where(strong_hit, 1200.0 + 2800.0 * np.minimum(1.0, strong_w / 10.0), 0.0)
                dist_pt = np.hypot(
                    dx_box[:, strong_mask] * self.ax_w_pt,
                    dy_box[:, strong_mask] * self.ax_h_pt,
                )
                min_dist_pt = np.min(dist_pt, axis=1)
                cost -= 0.65 * np.minimum(min_dist_pt, 10.0)
            light_mask = ~strong_mask
            if np.any(light_mask):
                light_w = np.sum(inside[:, light_mask] * cw[None, light_mask], axis=1)
                cost += np.where(light_w > 0.0, 140.0 + 220.0 * np.minimum(1.0, light_w / 6.0), 0.0)

        # Tier 4: Soft side-region preference (continuous overhang + center check)
        if prefer_u_range is not None:
            pu0, pu1 = float(prefer_u_range[0]), float(prefer_u_range[1])
            over_l = np.maximum(0.0, pu0 - (U - hx))
            over_r = np.maximum(0.0, (U + hx) - pu1)
            center_out = (U < pu0) | (U > pu1)
            cost += np.where(center_out, 320.0, 0.0) + 750.0 * (over_l + over_r)

        # Tier 5: Reference dashed vertical & horizontal lines
        v_pad = 3.5 / self.ax_w_pt
        for vu in self.vlines:
            cost += np.where(np.abs(U - vu) < hx + v_pad, 85.0, 0.0)
        h_pad = 3.0 / self.ax_h_pt
        for hv in self.hlines:
            cost += np.where(np.abs(V - hv) < hy + h_pad, 20.0, 0.0)

        # Tier 6: Leader-line cleanliness (avoid slicing through occupied plates, other leaders, or curves)
        u_edge = np.clip(u_a, U - hx, U + hx)
        v_edge = np.clip(v_a, V - hy, V + hy)
        for lu0, lv0, lu1, lv1 in self.leaders:
            cost += np.where(_segments_intersect(u_a, v_a, U, V, lu0, lv0, lu1, lv1), 650.0, 0.0)

        ts_lead = np.linspace(0.14, 0.86, 8, dtype=float)
        lu_pts = u_a + (u_edge - u_a)[:, None] * ts_lead[None, :]
        lv_pts = v_a + (v_edge - v_a)[:, None] * ts_lead[None, :]
        for ou0, ov0, ou1, ov1 in self.occupied:
            l_in = (lu_pts >= ou0) & (lu_pts <= ou1) & (lv_pts >= ov0) & (lv_pts <= ov1)
            cost += np.where(np.any(l_in, axis=1), 900.0, 0.0)
        if cu is not None and cu.size:
            strong_mask = cw >= 0.5
            if np.any(strong_mask):
                scu = cu[strong_mask]
                scv = cv[strong_mask]
                du_l = (lu_pts[:, :, None] - scu[None, None, :]) * self.ax_w_pt
                dv_l = (lv_pts[:, :, None] - scv[None, None, :]) * self.ax_h_pt
                near_c = np.any((du_l * du_l + dv_l * dv_l) < 12.25, axis=2)  # < 3.5 pt
                cost += 32.0 * np.sum(near_c, axis=1)

        # Tier 7: Distance from anchor + subtle directional tie-breaker
        du = U - u_a
        dv = V - v_a
        dist = np.hypot(du, dv)
        cost += 125.0 * dist + 140.0 * (du * du + dv * dv)
        if prefer_dx != 0.0 or prefer_dy != 0.0:
            inv_d = 1.0 / np.maximum(dist, 1e-6)
            cost -= 8.0 * (prefer_dx * du * inv_d + prefer_dy * dv * inv_d)

        best = int(np.argmin(cost))
        u_c = float(U[best])
        v_c = float(V[best])
        self.reserve_rect(u_c - hx, v_c - hy, u_c + hx, v_c + hy)
        self.leaders.append((u_a, v_a, u_c, v_c))

        if coord_mode == "offset_points":
            dx_pt = (u_c - u_a) * self.ax_w_pt
            dy_pt = (v_c - v_a) * self.ax_h_pt
            return (dx_pt, dy_pt), "offset points"
        return (u_c, v_c), "axes fraction"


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
        gd_raw = np.asarray(resp.group_delay, dtype=float)
        pb_mask = passband_freq_mask(
            resp.f_hz, cutoff_hz=cutoff_hz, cutoff2_hz=cutoff2_hz, mag_db=resp.mag_db
        )
        pb_gd = gd_raw[pb_mask]
        pb_pos = pb_gd[np.isfinite(pb_gd) & (pb_gd >= 0.0)]
        _, gd_unit = _delay_axis(pb_pos if pb_pos.size else gd_raw)
        scale_map = {"s": 1.0, "ms": 1e3, "µs": 1e6, "ns": 1e9}
        gd_scaled = gd_raw * scale_map[gd_unit]
        axes[2].plot(x, gd_scaled, color="#2ca02c", lw=1.4)
        axes[2].set_ylabel(f"Group delay ({gd_unit})")
        axes[2].grid(True, which="both", alpha=0.3)
        apply_group_delay_ylim(
            axes[2], resp.f_hz, gd_scaled, cutoff_hz,
            fc2_hz=cutoff2_hz, mag_db=resp.mag_db, unit=gd_unit,
        )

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
