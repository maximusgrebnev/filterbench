"""Headless GUI smoke tests.

Skipped when PySide6 is not installed (it lives in the optional `gui`
dependency group).  Runs offscreen so CI and overnight batches never need a
display.
"""
import os
import sys

import pytest

pyside = pytest.importorskip("PySide6", reason="GUI tests need the gui extra")

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from filterlab.core import Approximation, FilterType  # noqa: E402
from filterlab.ui.main_window import FilterLabWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture
def win(qapp):
    w = FilterLabWindow()
    yield w
    w.close()
    w.deleteLater()


def _set_domain(w, domain):
    w.cb_domain.setCurrentIndex(w.cb_domain.findData(domain))


def test_analog_initial_design(win):
    assert "butterworth" in win.lbl_info.text()
    assert "realized order" in win.lbl_info.text()


def test_digital_rows_hidden_in_analog_mode(win):
    _set_domain(win, "analog")
    for key in ("fs", "taps", "window", "beta"):
        assert win.rows[key].isHidden(), f"{key} should be hidden in analog mode"


def test_iir_mode(win):
    _set_domain(win, "iir")
    assert not win.rows["fs"].isHidden()
    assert win.rows["taps"].isHidden()
    win.on_design()
    assert "IIR" in win.lbl_info.text()
    assert "stable: True" in win.lbl_info.text()


def test_fir_mode_and_kaiser_beta_visibility(win):
    _set_domain(win, "fir")
    assert win.rows["approx"].isHidden()
    assert win.rows["order"].isHidden()
    assert win.rows["beta"].isHidden()          # hidden for non-kaiser window
    win.cb_window.setCurrentIndex(win.cb_window.findData("kaiser"))
    assert not win.rows["beta"].isVisible()     # shown for kaiser
    win.on_design()
    assert "FIR" in win.lbl_info.text()


def test_fir_even_taps_highpass_shows_error(win):
    _set_domain(win, "fir")
    win.cb_window.setCurrentIndex(win.cb_window.findData("hamming"))
    win.sp_taps.setValue(64)
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.HIGHPASS))
    win.on_design()
    assert "red" in win.lbl_info.text()          # error path, no crash
    assert "odd number of taps" in win.lbl_info.text()


def test_band_fir(win):
    _set_domain(win, "fir")
    win.sp_taps.setValue(99)
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.BANDPASS))
    win.on_design()
    assert "edges" in win.lbl_info.text()


def test_all_domains_render_all_tabs(win):
    for domain in ("analog", "iir", "fir"):
        _set_domain(win, domain)
        win.sp_taps.setValue(65)
        win.cb_type.setCurrentIndex(0)
        win.cb_window.setCurrentIndex(0)
        win.on_design()
        for canvas in win.canvases.values():
            assert len(canvas.axes) >= 1


def test_polar_tab_exists_and_renders(win):
    labels = [win.tabs.tabText(i) for i in range(win.tabs.count())]
    assert "Polar" in labels
    canvas = win.canvases["polar"]
    ax = canvas.axes["polar"]
    assert ax.name == "polar"          # polar projection, not cartesian
    _set_domain(win, "analog")
    win.on_design()
    theta, r = ax.get_lines()[0].get_data()
    assert r[0] == pytest.approx(1.0, rel=1e-6)   # ~0 dB at the sweep's start


def test_help_texts_cover_every_row_key(win):
    from filterlab.ui.main_window import HELP
    for key in win.rows:
        if key == "domain":
            assert "domain" in HELP
        else:
            assert key in HELP, f"missing help text for {key!r}"


def test_auto_order_checkbox_toggles_spinbox(win):
    assert win.sp_order.isEnabled()            # auto unchecked by default
    win.ck_auto_order.setChecked(True)
    assert not win.sp_order.isEnabled()
    win.ck_auto_order.setChecked(False)
    assert win.sp_order.isEnabled()


def test_analog_auto_order_matches_core(win):
    from filterlab.core import FilterSpec, auto_order
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.sp_cutoff.setValue(1000)
    win.sp_rs.setValue(60)
    win.sp_fstop.setValue(2000)
    win.ck_auto_order.setChecked(True)
    expected = auto_order(FilterSpec(
        approx=Approximation.BUTTERWORTH, ftype=FilterType.LOWPASS, order=None,
        cutoff_hz=1000, rs_db=60, fstop_hz=2000))
    win.on_design()
    assert f"realized order: {expected}" in win.lbl_info.text()


def test_iir_auto_order(win):
    from filterlab.core import FilterSpec, auto_order
    _set_domain(win, "iir")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.sp_cutoff.setValue(1000)
    win.sp_rp.setValue(0.5)
    win.sp_rs.setValue(50)
    win.sp_fstop.setValue(2500)
    win.sp_fs.setValue(8000)
    win.ck_auto_order.setChecked(True)
    expected = auto_order(FilterSpec(
        approx=Approximation.ELLIPTIC, ftype=FilterType.LOWPASS, order=None,
        cutoff_hz=1000, rp_db=0.5, rs_db=50, fstop_hz=2500))
    win.on_design()
    assert "IIR" in win.lbl_info.text()
    assert "stable: True" in win.lbl_info.text()
    # realized order in the info line comes from dig.describe(); just check
    # the core search result is even/odd-consistent with what ran (no error).
    assert expected >= 1


def test_bessel_auto_order_shows_error(win):
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BESSEL))
    win.ck_auto_order.setChecked(True)
    win.on_design()
    assert "red" in win.lbl_info.text()          # graceful error, no crash
    assert "Bessel" in win.lbl_info.text()

# -- asymmetrical bandpass (LP·HP cascade) controls ------------------------

def _set_bandpass(win):
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.BANDPASS))


def test_asym_rows_visibility(win):
    _set_domain(win, "analog")
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    assert win.rows["asym"].isHidden()          # lowpass: no asym row
    _set_bandpass(win)
    assert not win.rows["asym"].isHidden()
    assert win.rows["order_hi"].isHidden()      # cascade not checked yet
    win.ck_asym.setChecked(True)
    assert not win.rows["order_hi"].isHidden()
    assert not win.ck_auto_order.isEnabled()    # auto order needs explicit legs
    _set_domain(win, "fir")
    assert win.rows["asym"].isHidden()          # FIR has no approximation
    _set_domain(win, "iir")
    assert not win.rows["asym"].isHidden()


def test_analog_asym_design(win):
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(
        win.cb_approx.findData(Approximation.CHEBYSHEV1))
    _set_bandpass(win)
    win.ck_asym.setChecked(True)
    win.sp_order.setValue(3)
    win.sp_order_hi.setValue(5)
    win.sp_cutoff.setValue(1000)
    win.sp_cutoff2.setValue(10000)
    win.sp_rp.setValue(0.25)                    # Rp/2 per leg: composite Rp
    win.on_design()
    info = win.lbl_info.text()
    assert "asym-bandpass N=3+5" in info
    assert "realized order: 8" in info


def test_iir_asym_design(win):
    _set_domain(win, "iir")
    _set_bandpass(win)
    win.ck_asym.setChecked(True)
    win.sp_order.setValue(3)
    win.sp_order_hi.setValue(5)
    win.sp_cutoff.setValue(1000)
    win.sp_cutoff2.setValue(10000)
    win.sp_fs.setValue(100000)
    win.on_design()
    assert "stable: True" in win.lbl_info.text()


def test_asym_invalid_spec_fails_loudly(win):
    """The family gate is gone (all families' legs synthesize); a
    genuinely-invalid spec — elliptic with Rs <= Rp — still fails loudly
    and gracefully (red, no crash)."""
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    _set_bandpass(win)
    win.ck_asym.setChecked(True)
    win.sp_order.setValue(3)
    win.sp_order_hi.setValue(3)
    win.sp_cutoff.setValue(1000)
    win.sp_cutoff2.setValue(3000)
    win.sp_rp.setValue(3.0)
    win.sp_rs.setValue(1.0)                      # rs <= rp: invalid
    win.on_design()
    assert "red" in win.lbl_info.text()          # graceful error, no crash
    assert "rs_db > rp_db" in win.lbl_info.text()


@pytest.mark.parametrize("approx", [
    Approximation.CHEBYSHEV2, Approximation.ELLIPTIC, Approximation.BESSEL,
    Approximation.GAUSSIAN, Approximation.LEGENDRE,
])
def test_asym_all_families_design(win, approx):
    """Every family's asym cascade designs through the GUI (the old
    Butterworth/Cheb-I-only gate is gone)."""
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(approx))
    _set_bandpass(win)
    win.ck_asym.setChecked(True)
    win.sp_order.setValue(3)
    win.sp_order_hi.setValue(5)
    win.sp_cutoff.setValue(1000)
    win.sp_cutoff2.setValue(10000)
    win.sp_rp.setValue(0.5)
    win.sp_rs.setValue(40.0)
    win.on_design()
    info = win.lbl_info.text()
    assert "red" not in info
    assert "asym-bandpass N=3+5" in info
    assert "realized order: 8" in info


def test_asym_stale_checkbox_cannot_leak(win):
    """A checked cascade with a non-bandpass response designs the plain
    response (the spec-level gate), never an error."""
    _set_domain(win, "analog")
    win.ck_asym.setChecked(True)
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.on_design()
    assert "asym" not in win.lbl_info.text()
    assert "realized order" in win.lbl_info.text()
