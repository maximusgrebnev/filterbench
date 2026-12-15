"""Verification for the Smith-chart transforms and rendering.

Checks the defining geometry: Γ = (Z−Z0)/(Z+Z0) round-trips, the constant-r
circle / constant-x arc identities hold to machine precision, passive Z maps
into |Γ| ≤ 1, special points land where they must (match → 0, short → −1, open
→ +1), and the plot/CLI paths render without error.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.smith import (
    constant_r_circle,
    constant_x_circle,
    gamma_to_z,
    z_to_gamma,
)


# ---------------------------------------------------------------------------
# transforms
# ---------------------------------------------------------------------------

def test_round_trip_normalized():
    z = np.array([0.2 + 0.5j, 1.0, 3.0 - 2.0j, 10 + 10j])
    g = z_to_gamma(z)
    assert np.allclose(gamma_to_z(g), z, rtol=1e-12)


def test_round_trip_with_reference():
    z0 = 50.0
    Z = np.array([10.0 + 25.0j, 50.0, 200.0 - 100.0j])
    g = z_to_gamma(Z, z0)
    assert np.allclose(gamma_to_z(g, z0), Z, rtol=1e-12)


def test_reference_is_normalized_impedance():
    """z_to_gamma(Z, z0) == z_to_gamma(Z/z0) — the reference only normalizes."""
    z0 = 75.0
    Z = np.array([30.0 + 10.0j, 150.0])
    assert np.allclose(z_to_gamma(Z, z0), z_to_gamma(Z / z0))


def test_special_points():
    assert z_to_gamma(1.0 + 0j) == pytest.approx(0.0, abs=1e-15)     # match
    assert z_to_gamma(0.0 + 0j) == pytest.approx(-1.0, abs=1e-15)    # short
    g_open = z_to_gamma(1e14 + 0j)                                    # open
    assert g_open == pytest.approx(1.0, abs=1e-12)


def test_passive_z_maps_into_unit_disk():
    rng = np.random.default_rng(7)
    z = rng.uniform(0.0, 1000.0, 500) + 1j * rng.uniform(-1000.0, 1000.0, 500)
    g = z_to_gamma(z)
    assert np.all(np.abs(g) <= 1.0 + 1e-12)


def test_s11_consistency():
    """Γ must equal the S11 formula already used for LC ladders."""
    # Z_in of a series L (jwL) referred to R_S:  S11 = (Z_in-R_S)/(Z_in+R_S)
    w = np.array([1e6, 1e8, 1e10])
    rs, l = 50.0, 100e-9
    z_in = 1j * w * l
    assert np.allclose(z_to_gamma(z_in, rs),
                       (z_in - rs) / (z_in + rs), rtol=1e-14)


def test_gamma_to_z_open_raises():
    with pytest.raises(ValueError):
        gamma_to_z(np.array([1.0 + 0j]))


def test_z0_zero_raises():
    with pytest.raises(ValueError):
        z_to_gamma(np.array([50.0 + 0j]), z0=0.0)


# ---------------------------------------------------------------------------
# grid geometry
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("r", [0.0, 0.2, 0.5, 1.0, 2.0, 5.0, 100.0])
def test_constant_r_circle_identity(r):
    """Every point r + jx lies on the circle (r/(1+r), 1/(1+r))."""
    (cx, _), rad = constant_r_circle(r)
    assert cx == pytest.approx(r / (1.0 + r), rel=1e-14)
    assert rad == pytest.approx(1.0 / (1.0 + r), rel=1e-14)
    x = np.array([-5.0, -1.0, -0.1, 0.0, 0.1, 1.0, 5.0])
    g = z_to_gamma(r + 1j * x)
    assert np.allclose(np.abs(g - cx), rad, atol=1e-12)


def test_constant_r_negative_raises():
    with pytest.raises(ValueError):
        constant_r_circle(-0.1)


@pytest.mark.parametrize("x", [-5.0, -1.0, -0.25, 0.25, 1.0, 5.0])
def test_constant_x_arc_identity(x):
    """Every point r + jx (r >= 0) lies on the circle ((1, 1/x), 1/|x|)."""
    (cx, cy), rad = constant_x_circle(x)
    assert (cx, cy) == (1.0, pytest.approx(1.0 / x))
    assert rad == pytest.approx(1.0 / abs(x), rel=1e-14)
    r = np.linspace(0.0, 20.0, 300)
    g = z_to_gamma(r + 1j * x)
    assert np.allclose(np.abs(g - complex(cx, cy)), rad, atol=1e-12)
    # and the arc stays inside the unit disk (passive r >= 0)
    assert np.all(np.abs(g) <= 1.0 + 1e-12)


def test_constant_x_zero_is_axis():
    assert constant_x_circle(0.0) is None


def test_arc_endpoints():
    """The x-arc runs from the rim (r=0) to the open point Γ=+1 (r→∞)."""
    x = 1.0
    g_start = z_to_gamma(0.0 + 1j * x)          # r = 0 -> on the rim
    assert abs(abs(g_start) - 1.0) < 1e-12
    g_end = z_to_gamma(1e9 + 1j * x)            # r -> inf -> open
    assert g_end == pytest.approx(1.0, abs=1e-8)


# ---------------------------------------------------------------------------
# rendering
# ---------------------------------------------------------------------------

def _close(fig):
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_plot_single_impedance():
    from filterbench.plotting import plot_smith_chart
    fig = plot_smith_chart(50.0 + 0j, z0=50.0)
    assert len(fig.axes) == 1
    _close(fig)


def test_plot_trajectory_with_freqs(tmp_path):
    from filterbench.plotting import plot_smith_chart
    from filterbench.matching import l_match

    w0 = 2 * np.pi * 100e6
    m = l_match(50.0, 500.0, w0)
    f = np.logspace(np.log10(10e6), np.log10(1e9), 201)
    z = m.z_in(2 * np.pi * f)
    out = tmp_path / "smith.png"
    fig = plot_smith_chart(z, z0=50.0, freqs=f, out_path=out)
    assert out.exists() and out.stat().st_size > 1000
    _close(fig)


def test_plot_match_point_at_center():
    """A perfectly matched load plots at Γ = 0 (chart centre)."""
    from filterbench.plotting import plot_smith_chart
    fig = plot_smith_chart(np.array([50.0 + 0j, 25.0 + 0j]), z0=50.0)
    lines = [ln for ln in fig.axes[0].get_lines()
             if ln.get_color() == "#1f77b4"]
    assert lines, "trajectory line not drawn"
    data = lines[0].get_ydata()
    assert data[0] == pytest.approx(0.0, abs=1e-12)   # Γ(Z=Z0) = 0
    _close(fig)


def test_plot_rejects_negative_reference():
    from filterbench.plotting import plot_smith_chart
    with pytest.raises(ValueError):
        plot_smith_chart(50.0 + 0j, z0=0.0)


def test_plot_rejects_minus_z0():
    from filterbench.plotting import plot_smith_chart
    with pytest.raises(ValueError, match="-Z0"):
        plot_smith_chart(-50.0 + 0j, z0=50.0)


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------

def test_cli_match_smith(tmp_path, capsys):
    from filterbench.cli import main
    out = tmp_path / "chart.png"
    rc = main(["match", "--rs", "50", "--rl", "500", "--f0", "1e8",
               "--topology", "pi", "--q", "4", "--smith", str(out)])
    assert rc == 0
    assert out.exists() and out.stat().st_size > 1000
    assert "Smith chart" in capsys.readouterr().out


def test_cli_match_without_smith_unchanged(capsys):
    from filterbench.cli import main
    rc = main(["match", "--rs", "50", "--rl", "500", "--f0", "1e8"])
    assert rc == 0
    assert "Smith chart" not in capsys.readouterr().out
