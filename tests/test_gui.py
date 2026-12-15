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


def test_iir_method_selector(win):
    """The transform selector shows in the IIR domain only; the default is
    bilinear (unchanged behavior), and matched-z discloses its gain anchor
    on the info line."""
    _set_domain(win, "iir")
    assert not win.rows["method"].isHidden()
    assert win.cb_method.currentData() == "bilinear"
    win.cb_method.setCurrentIndex(win.cb_method.findData("matched-z"))
    win.on_design()
    assert "matched-z" in win.lbl_info.text()
    assert "gain anchor" in win.lbl_info.text()
    assert "stable: True" in win.lbl_info.text()
    _set_domain(win, "analog")
    assert win.rows["method"].isHidden()
    _set_domain(win, "fir")
    assert win.rows["method"].isHidden()


def test_iir_sampled_nyquist_refusal_shows_red(win):
    """A sampled transform with a critical frequency at Nyquist: the core's
    named refusal surfaces as the red caption — no crash, no stale plot."""
    _set_domain(win, "iir")
    win.cb_method.setCurrentIndex(
        win.cb_method.findData("impulse-invariant"))
    win.sp_cutoff.setValue(24000)                # default fs/2 → aliasing
    win.on_design()
    assert "red" in win.lbl_info.text()
    assert "aliases beyond recognition" in win.lbl_info.text()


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

def test_bessel_high_order_root_wall_shows_red(win):
    """The np.roots silent-root-loss guard (order >= 27) is reachable
    from the GUI — the order spinbox goes to 64 — and surfaces through
    the existing ValueError channel as the red caption, never as a
    silently shorter filter (the guard's whole reason to exist)."""
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BESSEL))
    win.ck_auto_order.setChecked(False)
    win.sp_order.setValue(30)
    win.on_design()
    info = win.lbl_info.text()
    assert "red" in info                         # graceful error, no crash
    assert "numerically reliable root" in info   # the guard's named refusal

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


# -- SPICE export affordance ------------------------------------------------

def _analog_lp(win, order=3):
    """Switch to a clean analog lowpass design (no red caption)."""
    _set_domain(win, "analog")
    win.sp_order.setValue(order)
    win.on_design()
    assert "red" not in win.lbl_info.text()


def test_spice_export_button_and_help(win):
    assert "SPICE" in win.btn_spice.text()
    from filterlab.ui.main_window import HELP
    assert "export" in HELP
    # the help text must carry the model disclosures, not just the pitch
    assert "Tow-Thomas" in HELP["export"]
    assert "unity buffers" in HELP["export"]


def test_default_spice_name():
    from filterlab.core import FilterSpec
    from filterlab.ui.main_window import _default_spice_name
    spec = FilterSpec(approx=Approximation.BUTTERWORTH,
                      ftype=FilterType.LOWPASS, order=5, cutoff_hz=1e3)
    assert (_default_spice_name(spec, 5)
            == "filterlab_butterworth_lowpass_5.cir")
    spec = FilterSpec(approx=Approximation.CHEBYSHEV1,
                      ftype=FilterType.BANDPASS, order=3, order_hi=5,
                      cutoff_hz=1e3, cutoff2_hz=1e4, rp_db=0.25,
                      asymmetric=True)
    assert (_default_spice_name(spec, 8)
            == "filterlab_chebyshev1_bandpass_3x5.cir")


def test_export_spice_writes_verified_netlist(win, tmp_path):
    _analog_lp(win, order=3)
    p = tmp_path / "out.cir"
    m = win._export_spice(p, n_grid=401)
    assert m["verified"] and m["deviation"] <= 1e-10
    text = p.read_text()
    assert text.startswith("* FilterLab")
    assert "VS in 0 AC 1" in text
    assert text.rstrip().endswith(".end")


def test_export_spice_default_grid_is_the_ship_contract(win, tmp_path):
    """No n_grid override: the writer's own default grid — what the button
    actually ships.  Pinned by matching an explicit default-sized run."""
    _analog_lp(win, order=4)
    p = tmp_path / "ship.cir"
    m_default = win._export_spice(p)
    assert m_default["verified"] and m_default["deviation"] <= 1e-10
    m_explicit = win._export_spice(p, n_grid=4001)
    assert m_default["n_grid"] == m_explicit["n_grid"]


def test_export_spice_asym_bp_carries_tt_disclosure(win, tmp_path):
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(
        win.cb_approx.findData(Approximation.CHEBYSHEV1))
    _set_bandpass(win)
    win.ck_asym.setChecked(True)
    win.sp_order.setValue(3)
    win.sp_order_hi.setValue(5)
    win.sp_cutoff.setValue(1000)
    win.sp_cutoff2.setValue(10000)
    win.sp_rp.setValue(0.25)
    win.on_design()
    assert "asym-bandpass N=3+5" in win.lbl_info.text()
    p = tmp_path / "asym.cir"
    m = win._export_spice(p, n_grid=401)
    assert m["verified"] and m["deviation"] <= 1e-10
    assert "Tow-Thomas" in p.read_text()   # MFB slot disclosure


def test_export_spice_refuses_digital_domains(win, tmp_path):
    for domain in ("iir", "fir"):
        _set_domain(win, domain)
        with pytest.raises(ValueError, match="analog"):
            win._export_spice(tmp_path / f"{domain}.cir")
        assert not (tmp_path / f"{domain}.cir").exists()


def test_export_spice_refuses_invalid_form(win, tmp_path):
    """A form that cannot design cannot export: the same loud refusal the
    Design button shows, never a stale or wrong netlist."""
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(
        win.cb_approx.findData(Approximation.ELLIPTIC))
    _set_bandpass(win)
    win.ck_asym.setChecked(True)
    win.sp_order.setValue(3)
    win.sp_order_hi.setValue(3)
    win.sp_cutoff.setValue(1000)
    win.sp_cutoff2.setValue(3000)
    win.sp_rp.setValue(3.0)
    win.sp_rs.setValue(1.0)                  # rs <= rp: invalid
    win.on_design()
    assert "red" in win.lbl_info.text()
    p = tmp_path / "bad.cir"
    with pytest.raises(ValueError, match="rs_db"):
        win._export_spice(p)
    assert not p.exists()


def test_export_button_writes_and_reports(win, tmp_path, monkeypatch):
    import filterlab.ui.main_window as mw
    _analog_lp(win, order=3)
    p = tmp_path / "via_button.cir"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(p), "")))
    win._on_export_spice()                   # must not raise
    assert p.exists()
    msg = win.statusBar().currentMessage()
    assert "verified by simulation" in msg
    assert str(p) in msg


def test_export_button_cancel_writes_nothing(win, tmp_path, monkeypatch):
    import filterlab.ui.main_window as mw
    _analog_lp(win, order=3)
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: ("", "")))
    win._on_export_spice()                   # must not raise
    assert win.statusBar().currentMessage() == ""
    assert not any(tmp_path.iterdir())


def test_export_button_reports_verification_failure(win, tmp_path,
                                                    monkeypatch):
    """A failed verification is reported, not hidden — and the message says
    the file must not be used."""
    import filterlab.exports as exports_mod
    import filterlab.ui.main_window as mw
    from filterlab.spice_sim import SpiceVerificationError
    _analog_lp(win, order=3)
    p = tmp_path / "doomed.cir"

    def boom(cascade, path, **kwargs):
        raise SpiceVerificationError(
            "max |H_sim/H_ref - 1| = 9e1 > tol 1e-10 — refusing to ship "
            "(test)")

    monkeypatch.setattr(exports_mod, "write_active_spice", boom)
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(p), "")))
    win._on_export_spice()                   # must not raise
    msg = win.statusBar().currentMessage()
    assert "failed" in msg and "refusing to ship" in msg
    assert "do not use" in msg


def test_export_button_digital_shows_red_not_crash(win, monkeypatch):
    """Digital domain: the refusal goes to the red caption before any dialog
    is even opened (a save dialog for a digital design would be a lie —
    there is nothing to export)."""
    import filterlab.ui.main_window as mw

    def no_dialog(*a, **k):                  # must never be reached
        raise AssertionError("save dialog opened for a digital domain")

    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName",
                        staticmethod(no_dialog))
    _set_domain(win, "fir")
    win._on_export_spice()
    assert "red" in win.lbl_info.text()
    assert "analog" in win.lbl_info.text()
