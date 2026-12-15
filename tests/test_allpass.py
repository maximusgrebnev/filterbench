"""Verification for all-pass sections and group delay (delay-equalizer blocks).

Checks the defining properties: |H(jw)| == 1 across a wide sweep, zeros are the
mirror of the poles (z == -conj(p)), the closed-form group-delay identities
(1st-order tau(w) = 2 w0/(w^2+w0^2); 2nd-order tau(w0) = 4Q/w0), tau > 0, the
delay-at-w0 design rule, and additivity under cascade.
"""
from __future__ import annotations

import numpy as np
import pytest

from filterbench.allpass import (
    AllPassSection,
    allpass_1st,
    allpass_2nd,
    allpass_2nd_for_delay,
    allpass_cascade,
    verify_allpass,
)

W0 = 2 * np.pi * 1000.0  # 1 kHz


def _sweep(w0=W0, decades=3, n=20000):
    return np.logspace(np.log10(w0) - decades, np.log10(w0) + decades, n)


# ---------------------------------------------------------------------------
# 1st-order all-pass
# ---------------------------------------------------------------------------

def test_allpass_1st_unit_magnitude():
    a = allpass_1st(W0)
    w = _sweep()
    assert np.allclose(a.magnitude(w), 1.0, rtol=0, atol=1e-12)
    assert verify_allpass(a, w) < 1e-12


def test_allpass_1st_mirror_zeros():
    a = allpass_1st(W0)
    assert np.allclose(a.zeros, -np.conj(a.poles), rtol=1e-12)
    assert a.poles[0] == pytest.approx(-W0, rel=1e-12)   # LHP pole
    assert a.zeros[0] == pytest.approx(+W0, rel=1e-12)   # RHP zero


def test_allpass_1st_group_delay_formula():
    a = allpass_1st(W0)
    w = _sweep()
    tau = a.group_delay(w)
    tau_ref = 2 * W0 / (w ** 2 + W0 ** 2)
    assert np.allclose(tau, tau_ref, rtol=1e-10)
    # tau(0) = 2/w0 ; tau strictly positive
    assert a.group_delay(np.array([0.0]))[0] == pytest.approx(2 / W0, rel=1e-12)
    assert np.all(tau > 0)


# ---------------------------------------------------------------------------
# 2nd-order all-pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("q", [0.5, 1.0, 2.0, 5.0, 10.0])
def test_allpass_2nd_unit_magnitude(q):
    a = allpass_2nd(W0, q)
    w = _sweep()
    assert np.allclose(a.magnitude(w), 1.0, rtol=0, atol=1e-12)
    assert verify_allpass(a, w) < 1e-12


@pytest.mark.parametrize("q", [0.5, 1.0, 2.0, 5.0])
def test_allpass_2nd_mirror_zeros(q):
    a = allpass_2nd(W0, q)
    assert len(a.poles) == 2 and len(a.zeros) == 2
    assert np.allclose(np.sort_complex(a.zeros),
                       np.sort_complex(-np.conj(a.poles)), atol=1e-9 * W0)
    # poles in LHP, zeros in RHP
    assert np.all(a.poles.real < 0)
    assert np.all(a.zeros.real > 0)


@pytest.mark.parametrize("q", [0.5, 1.0, 2.0, 5.0, 10.0])
def test_allpass_2nd_delay_at_w0(q):
    """tau(w0) = 4Q/w0 (derived analytically and verified)."""
    a = allpass_2nd(W0, q)
    tau0 = a.group_delay(np.array([W0]))[0]
    assert tau0 == pytest.approx(4 * q / W0, rel=1e-10)


@pytest.mark.parametrize("q", [0.5, 2.0, 10.0])
def test_allpass_2nd_group_delay_positive(q):
    a = allpass_2nd(W0, q)
    assert np.all(a.group_delay(_sweep()) > 0)


# ---------------------------------------------------------------------------
# delay-at-w0 design rule
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("delay", [1e-4, 1e-3, 1e-2, 5e-2])
def test_allpass_2nd_for_delay(delay):
    a = allpass_2nd_for_delay(W0, delay)
    assert a.q == pytest.approx(delay * W0 / 4.0, rel=1e-12)
    tau0 = a.group_delay(np.array([W0]))[0]
    assert tau0 == pytest.approx(delay, rel=1e-10)


# ---------------------------------------------------------------------------
# cascade
# ---------------------------------------------------------------------------

def test_cascade_unit_magnitude_and_order():
    secs = [allpass_2nd(W0, 2.0), allpass_2nd(3 * W0, 1.5), allpass_1st(W0 / 2)]
    c = allpass_cascade(secs)
    assert c.order == 5
    assert c.omega0 is None and c.q is None
    assert len(c.poles) == 5 and len(c.zeros) == 5
    w = _sweep(W0, decades=4)
    assert np.allclose(c.magnitude(w), 1.0, rtol=0, atol=1e-12)
    assert verify_allpass(c, w) < 1e-12


def test_cascade_group_delays_add():
    s1 = allpass_2nd(W0, 2.0)
    s2 = allpass_2nd(3 * W0, 1.5)
    s3 = allpass_1st(W0 / 2)
    c = allpass_cascade([s1, s2, s3])
    w = _sweep(W0, decades=3)
    tau_c = c.group_delay(w)
    tau_sum = s1.group_delay(w) + s2.group_delay(w) + s3.group_delay(w)
    assert np.allclose(tau_c, tau_sum, rtol=1e-10)


def test_cascade_empty_raises():
    with pytest.raises(ValueError):
        allpass_cascade([])


# ---------------------------------------------------------------------------
# verify_allpass catches non-all-pass sections
# ---------------------------------------------------------------------------

def test_verify_rejects_broken_mirror():
    # pole at -w0 but zero also at -w0 (not the mirror +w0) -> not all-pass
    bad = AllPassSection(zeros=np.array([-W0]), poles=np.array([-W0]),
                         gain=1.0, order=1)
    with pytest.raises(ValueError, match="mirror"):
        verify_allpass(bad, _sweep())


def test_verify_detects_nonunit_gain():
    # mirror holds but gain = 2  =>  |H| = 2 everywhere, deviation 1
    a = allpass_2nd(W0, 2.0)
    scaled = AllPassSection(zeros=a.zeros, poles=a.poles, gain=2.0,
                            omega0=a.omega0, q=a.q, order=a.order)
    dev = verify_allpass(scaled, _sweep(W0, decades=1, n=2000))
    assert dev == pytest.approx(1.0, rel=1e-9)


# ---------------------------------------------------------------------------
# response() tuple + phase/group-delay consistency
# ---------------------------------------------------------------------------

def test_response_tuple_shapes():
    a = allpass_2nd(W0, 2.0)
    w = np.logspace(np.log10(100), np.log10(1e5), 37)
    f, mdb, ph, gd = a.response(w)
    assert f.shape == ph.shape == mdb.shape == gd.shape == (37,)
    assert np.allclose(f, w / (2 * np.pi))
    assert np.allclose(mdb, 0.0, atol=1e-9)      # |H| = 1 -> 0 dB


def test_group_delay_matches_negative_phase_slope():
    """tau(w) = -d(phase)/dw (central difference on a dense sweep)."""
    a = allpass_2nd(W0, 2.0)
    w = np.logspace(np.log10(W0) - 1.5, np.log10(W0) + 1.5, 200001)
    ph_rad = np.radians(a.phase(w))
    tau = a.group_delay(w)
    # numerical derivative via np.gradient (handles the log-spaced grid)
    tau_num = -np.gradient(ph_rad, w)
    # compare away from the very edges and the sharp peak (loose tolerance)
    mask = (w > W0 * 0.2) & (w < W0 * 5.0)
    assert np.allclose(tau[mask], tau_num[mask], rtol=2e-2, atol=1e-6)


# ---------------------------------------------------------------------------
# validation + describe
# ---------------------------------------------------------------------------

def test_validation():
    with pytest.raises(ValueError):
        allpass_1st(0.0)
    with pytest.raises(ValueError):
        allpass_1st(-W0)
    with pytest.raises(ValueError):
        allpass_2nd(W0, 0.0)
    with pytest.raises(ValueError):
        allpass_2nd(-W0, 1.0)
    with pytest.raises(ValueError):
        allpass_2nd_for_delay(W0, -1.0)
    with pytest.raises(ValueError):
        allpass_2nd_for_delay(0.0, 1e-3)


@pytest.mark.parametrize("a,needle", [
    (allpass_1st(W0), "1st-order"),
    (allpass_2nd(W0, 2.0), "2nd-order"),
    (allpass_2nd_for_delay(W0, 1e-3), "Q ="),
    (allpass_cascade([allpass_1st(W0), allpass_2nd(W0, 1.0)]), "cascade"),
])
def test_describe(a, needle):
    s = a.describe()
    assert needle in s
    assert "Hz" in s or "cascade" in s


# ---------------------------------------------------------------------------
# CLI end-to-end
# ---------------------------------------------------------------------------

def test_cli_allpass_2nd_q(capsys):
    from filterbench.cli import main
    rc = main(["allpass", "--f0", "1000", "--q", "2"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "2nd-order all-pass" in out
    assert "verified" in out
    assert "4·Q/w0" in out


def test_cli_allpass_delay_rule(capsys):
    from filterbench.cli import main
    rc = main(["allpass", "--f0", "1000", "--delay", "1e-3"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "tau(f0) = 1.000000e-03" in out


def test_cli_allpass_1st(capsys):
    from filterbench.cli import main
    rc = main(["allpass", "--f0", "1000", "--order", "1"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "1st-order all-pass" in out
    assert "2/w0" in out


def test_cli_allpass_errors(capsys):
    from filterbench.cli import main
    # 1st-order must not take q/delay
    rc = main(["allpass", "--f0", "1000", "--order", "1", "--q", "2"])
    assert rc == 2 and "2nd-order" in capsys.readouterr().err
    # 2nd-order needs exactly one of q/delay
    rc = main(["allpass", "--f0", "1000"])
    assert rc == 2 and "exactly one" in capsys.readouterr().err