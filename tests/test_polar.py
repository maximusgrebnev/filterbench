"""Verification for the polar display (roadmap #18, half two).

The polar plot traces H(jw) in the complex plane: radius = |H| (linear),
angle = unwrapped phase.  Checks the plotted data equals the response's own
mag_db/phase_deg converted accordingly, the cutoff marker lands on the right
sample, and lowpass phase spirals clockwise (each pole adds -90 deg).
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.core import Approximation, FilterSpec, FilterType, analyze
from filterbench.core.prototype import design_prototype
from filterbench.plotting import plot_polar_response


def _lp_response(order=5, cutoff=1e3):
    spec = FilterSpec(approx=Approximation.BUTTERWORTH,
                      ftype=FilterType.LOWPASS, order=order, cutoff_hz=cutoff)
    proto = design_prototype(spec)
    return proto, analyze(proto)


def test_polar_data_matches_response():
    proto, resp = _lp_response()
    fig = plot_polar_response(resp)
    ax = fig.axes[0]
    line = ax.get_lines()[0]
    theta, r = line.get_data()
    assert np.allclose(theta, np.radians(resp.phase_deg), rtol=1e-12)
    assert np.allclose(r, 10.0 ** (resp.mag_db / 20.0), rtol=1e-12)
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_polar_dc_at_unit_radius_zero_phase():
    """A response sample at DC plots at r = 1, theta = 0 exactly."""
    from filterbench.core.response import FrequencyResponse
    resp = FrequencyResponse(w=np.array([0.0, 1.0, 10.0]),
                             f_hz=np.array([0.0, 1.0, 10.0]),
                             mag_db=np.array([0.0, -6.0206, -40.0]),
                             phase_deg=np.array([0.0, -45.0, -170.0]),
                             group_delay=np.zeros(3))
    fig = plot_polar_response(resp)
    theta, r = fig.axes[0].get_lines()[0].get_data()
    assert r[0] == pytest.approx(1.0, rel=1e-12)
    assert theta[0] == pytest.approx(0.0, abs=1e-15)
    assert theta[1] == pytest.approx(np.radians(-45.0), rel=1e-12)
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_polar_phase_wraps_with_order():
    """An N-pole lowpass accumulates -N*90 deg of (unwrapped) phase.

    The phase approaches the -N*90 deg asymptote from above as w grows (the
    double-angle identity does NOT hold for N >= 2, so the approach is exact
    only in the limit): at the sweep top (100*fc) a 5-pole Butterworth sits
    at -448.1 deg, and at the sweep bottom (fc/100) within ~2 deg of 0.
    """
    _, resp = _lp_response(order=5)
    fig = plot_polar_response(resp)
    theta = fig.axes[0].get_lines()[0].get_data()[0]
    assert theta[-1] == pytest.approx(np.radians(-5 * 90.0), abs=np.radians(2.5))
    assert theta[0] == pytest.approx(0.0, abs=np.radians(2.5))
    # strictly decreasing (clockwise spiral)
    assert np.all(np.diff(theta) <= 1e-9)
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_polar_cutoff_marker_on_right_sample():
    _, resp = _lp_response(cutoff=1e3)
    fig = plot_polar_response(resp, cutoff_hz=1e3)
    lines = fig.axes[0].get_lines()
    assert len(lines) == 2               # trace + cutoff marker
    theta_m, r_m = lines[1].get_data()
    i = int(np.argmin(np.abs(resp.f_hz - 1e3)))
    assert theta_m[0] == pytest.approx(np.radians(resp.phase_deg[i]), abs=1e-9)
    assert r_m[0] == pytest.approx(10.0 ** (resp.mag_db[i] / 20.0), rel=1e-9)
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_polar_savefig(tmp_path):
    _, resp = _lp_response()
    out = tmp_path / "polar.png"
    fig = plot_polar_response(resp, out_path=out)
    assert out.exists() and out.stat().st_size > 1000
    import matplotlib.pyplot as plt
    plt.close(fig)


def test_polar_digital_response_renders():
    """Polar display works for digital designs too (same FrequencyResponse)."""
    from filterbench.core import FilterSpec as _S
    from filterbench.digital import design_iir
    spec = _S(approx=Approximation.BUTTERWORTH, ftype=FilterType.LOWPASS,
              order=4, cutoff_hz=1e3)
    dig = design_iir(spec, fs=20e3)
    resp = dig.response()
    fig = plot_polar_response(resp, cutoff_hz=dig.info.get("cutoff_hz"))
    assert len(fig.axes) == 1
    import matplotlib.pyplot as plt
    plt.close(fig)
