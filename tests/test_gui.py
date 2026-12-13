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


def test_help_texts_cover_every_row_key(win):
    from filterlab.ui.main_window import HELP
    for key in win.rows:
        if key == "domain":
            assert "domain" in HELP
        else:
            assert key in HELP, f"missing help text for {key!r}"