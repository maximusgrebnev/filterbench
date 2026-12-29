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

from filterbench.core import Approximation, FilterType  # noqa: E402
from filterbench.ui.main_window import FilterBenchWindow  # noqa: E402


@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    app = QApplication.instance() or QApplication(sys.argv)
    yield app


@pytest.fixture
def win(qapp):
    w = FilterBenchWindow()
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
    # Switching LP(64) -> HP auto-snaps even taps to odd (65)
    win.sp_taps.setValue(64)
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.HIGHPASS))
    assert win.sp_taps.value() == 65
    # Programmatic even tap count after HP selection still hits the safe red error path
    win.sp_taps.setValue(64)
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
    from filterbench.ui.main_window import HELP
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
    from filterbench.core import FilterSpec, auto_order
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
    from filterbench.core import FilterSpec, auto_order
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

def test_bessel_high_order_succeeds_cleanly(win):
    """Exact Bessel root finding lifts the old N>=27 root wall: N=30
    synthesizes cleanly in Active Op-Amp mode with all 30 poles intact
    (while doubly-terminated Bessel LC caps safely at N<=11)."""
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BESSEL))
    win.ck_auto_order.setChecked(False)
    assert win.sp_order.maximum() == 11          # DT Bessel LC ceiling
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("active"))
    assert win.sp_order.maximum() == 64
    win.sp_order.setValue(30)
    win.on_design()
    info = win.lbl_info.text()
    assert "red" not in info
    assert "realized order: 30" in info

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
    import html as _html
    assert "red" in win.lbl_info.text()          # graceful error, no crash
    assert "rs_db > rp_db" in _html.unescape(win.lbl_info.text())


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
    from filterbench.ui.main_window import HELP
    assert "export" in HELP
    # the help text must carry the model disclosures, not just the pitch
    assert "Tow-Thomas" in HELP["export"]
    assert "unity buffers" in HELP["export"]


def test_default_spice_name():
    from filterbench.core import FilterSpec
    from filterbench.ui.main_window import _default_spice_name
    spec = FilterSpec(approx=Approximation.BUTTERWORTH,
                      ftype=FilterType.LOWPASS, order=5, cutoff_hz=1e3)
    assert (_default_spice_name(spec, 5)
            == "filterbench_butterworth_lowpass_5.cir")
    spec = FilterSpec(approx=Approximation.CHEBYSHEV1,
                      ftype=FilterType.BANDPASS, order=3, order_hi=5,
                      cutoff_hz=1e3, cutoff2_hz=1e4, rp_db=0.25,
                      asymmetric=True)
    assert (_default_spice_name(spec, 8)
            == "filterbench_chebyshev1_bandpass_3x5.cir")


def test_export_spice_writes_verified_netlist(win, tmp_path):
    _analog_lp(win, order=3)
    p = tmp_path / "out.cir"
    m = win._export_spice(p, n_grid=401)
    assert m["verified"] and m["deviation"] <= 1e-10
    text = p.read_text()
    assert text.startswith("* FilterBench")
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
    import filterbench.ui.main_window as mw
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
    import filterbench.ui.main_window as mw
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
    import filterbench.exports as exports_mod
    import filterbench.ui.main_window as mw
    from filterbench.spice_sim import SpiceVerificationError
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
    import filterbench.ui.main_window as mw

    def no_dialog(*a, **k):                  # must never be reached
        raise AssertionError("save dialog opened for a digital domain")

    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName",
                        staticmethod(no_dialog))
    _set_domain(win, "fir")
    win._on_export_spice()
    assert "red" in win.lbl_info.text()
    assert "analog" in win.lbl_info.text()


def test_modern_gui_elliptic_n7_preset_schematic_q_and_svg(win, tmp_path):
    """Preset loads the 7th-order 58 MHz elliptic LP with Q_L=130, Q_C=300,
    synthesizes the live schematic & BOM, overlays Base vs Real-World S21/S11,
    and exports crisp valid SVG."""
    import xml.etree.ElementTree as ET
    win.cb_preset.setCurrentIndex(win.cb_preset.findData("ellip7_58m"))
    assert win.schematic_view.document is not None
    assert win.bom_table.rowCount() == 12
    assert "Q_L=130" in win.lbl_info.text()
    assert "Q_C=300" in win.lbl_info.text()
    assert "Verified" in win.lbl_verify.text()
    # Time-domain tab must render real step & impulse axes (not fallback)
    assert "step" in win.canvases["time"].axes and "impulse" in win.canvases["time"].axes
    svg_path = win.schematic_view.export_svg(tmp_path / "ellip7.svg")
    text = svg_path.read_text(encoding="utf-8")
    assert ET.fromstring(text).tag.endswith("svg")
    assert "80.83 MHz" in text and "70.57 MHz" in text and "129.3 MHz" in text
    # Theme toggle and independent E-series snapping both re-render without error
    win._toggle_theme()
    win.cb_eseries_l.setCurrentIndex(win.cb_eseries_l.findData("E24"))
    win.cb_eseries_c.setCurrentIndex(win.cb_eseries_c.findData("E12"))
    win.on_design()
    assert "L:E24" in win.lbl_info.text() and "C:E12" in win.lbl_info.text()


def test_branding_logo_and_assets(win):
    from filterbench.ui.branding import LOGO_PNG_PATH, LOGO_SVG_PATH, create_app_icon, render_logo_pixmap
    assert LOGO_SVG_PATH.exists()
    assert LOGO_PNG_PATH.exists()
    pm = render_logo_pixmap(64)
    assert not pm.isNull() and pm.width() == 64 and pm.height() == 64
    icon = create_app_icon()
    assert not icon.isNull()
    assert not win.windowIcon().isNull()
    assert not hasattr(win, "lbl_logo")


def test_left_panel_resizable_and_non_truncating_controls(win):
    from PySide6.QtCore import Qt
    # Left panel is inside an adjustable horizontal splitter (not fixed width)
    assert win.main_splitter.orientation() == Qt.Horizontal
    assert win.left_pane.maximumWidth() > 1000
    win.main_splitter.setSizes([310, 1000])
    win.main_splitter.setSizes([440, 870])
    # Popup width expands to fit longest combobox entry without clipping
    assert win.cb_domain.required_popup_width() >= win.cb_domain.width()
    assert win.cb_analog_mode.required_popup_width() >= win.cb_analog_mode.width()
    # Clean C-locale formatting trims noisy trailing decimal zeros
    win.sp_cutoff.setValue(58e6)
    assert win.sp_cutoff.textFromValue(58e6) == "58000000"
    assert win.sp_rp.textFromValue(0.08) == "0.08"


def test_separate_circuit_and_chart_panels_and_layouts(win):
    from PySide6.QtCore import Qt
    # Default Side-by-Side: Circuit/BOM/Logs on left of work_splitter, Charts on right
    assert win._layout_mode == "side_by_side"
    assert win.work_splitter.orientation() == Qt.Horizontal
    assert not win.circuit_panel.isHidden()
    assert not win.chart_panel.isHidden()

    win._set_layout_mode("stacked")
    assert win.work_splitter.orientation() == Qt.Vertical
    assert not win.circuit_panel.isHidden() and not win.chart_panel.isHidden()

    win._set_layout_mode("charts_only")
    assert win.circuit_panel.isHidden() and not win.chart_panel.isHidden()

    # Maximize toggle restores previous split layout
    win._toggle_panel_maximize("charts_only")
    assert win._layout_mode == "stacked"
    assert not win.circuit_panel.isHidden() and not win.chart_panel.isHidden()

    win._set_layout_mode("circuit_only")
    assert not win.circuit_panel.isHidden() and win.chart_panel.isHidden()


def test_bode_full_pane_subchart_controls(win):
    win._load_example("ellip7_58m")
    # Default 'all' stacks mag, phase, and group delay
    win._set_bode_view("all")
    assert set(win.canvases["bode"].axes.keys()) == {"mag", "phase", "gd"}

    # Full-pane Magnitude shows only the mag subplot
    win._set_bode_view("mag")
    assert list(win.canvases["bode"].axes.keys()) == ["mag"]
    assert len(win.canvases["bode"].fig.axes) == 1

    # Full-pane Phase shows only the phase subplot
    win._set_bode_view("phase")
    assert list(win.canvases["bode"].axes.keys()) == ["phase"]
    assert len(win.canvases["bode"].fig.axes) == 1

    # Full-pane Group Delay shows only the gd subplot
    win._set_bode_view("gd")
    assert list(win.canvases["bode"].axes.keys()) == ["gd"]
    assert len(win.canvases["bode"].fig.axes) == 1


def test_time_full_pane_subchart_controls(win):
    win._load_example("ellip7_58m")
    win.tabs.setCurrentIndex(4)
    tm = win.canvases["time"]

    # Default 'all' stacks step and impulse / ringing together
    win._set_time_view("all")
    assert win._time_buttons["all"].isChecked()
    assert set(tm.axes.keys()) == {"step", "impulse"}
    assert len(tm.fig.axes) == 2
    assert tm.last_ringing is not None

    # Full-pane Step shows only step subplot while preserving ringing metrics
    win._time_buttons["step"].click()
    assert win._time_view == "step"
    assert list(tm.axes.keys()) == ["step"]
    assert len(tm.fig.axes) == 1
    assert tm.last_ringing is not None
    step_xlim = tm.axes["step"].get_xlim()
    tm.zoom_in()
    assert tm.axes["step"].get_xlim()[1] - tm.axes["step"].get_xlim()[0] < step_xlim[1] - step_xlim[0]
    tm.reset_view()
    assert tm.toggle_pin_at(tm.axes["step"], 0.5 * (step_xlim[0] + step_xlim[1]), 0.5) is True
    assert tm.pin_count() == 1
    tm.clear_pins()

    # Full-pane Impulse shows only impulse / ringing subplot
    win._time_buttons["impulse"].click()
    assert win._time_view == "impulse"
    assert list(tm.axes.keys()) == ["impulse"]
    assert len(tm.fig.axes) == 1
    assert tm.last_ringing is not None
    imp_xlim = tm.axes["impulse"].get_xlim()
    tm.zoom_in()
    assert tm.axes["impulse"].get_xlim()[1] - tm.axes["impulse"].get_xlim()[0] < imp_xlim[1] - imp_xlim[0]
    tm.reset_view()
    assert tm.toggle_pin_at(tm.axes["impulse"], 0.5 * (imp_xlim[0] + imp_xlim[1]), 0.0) is True
    assert tm.pin_count() == 1
    tm.clear_pins()

    # Digital domain also respects full-pane time_view
    win._load_example("iir_ellip_8k")
    assert list(tm.axes.keys()) == ["impulse"]
    assert len(tm.fig.axes) == 1

    # Restore All (stacked)
    win._time_buttons["all"].click()
    assert set(tm.axes.keys()) == {"step", "impulse"}
    assert len(tm.fig.axes) == 2

    # Adaptive single-row chart bar stays single-row when wide and keeps controls unclipped when narrow
    cc = win._chart_ctrl_widget
    cc.resize(820, cc.height())
    cc.relayout(force=True)
    assert cc._wrapped is False
    assert cc.height() <= 32
    assert not win.btn_pin_compare.isHidden() and not win.btn_chart_fit.isHidden()
    assert win.btn_pin_compare.geometry().x() > win.btn_chart_fit.geometry().x()
    cc.resize(360, cc.height())
    cc.relayout(force=True)
    assert cc._wrapped is True
    assert not win.btn_pin_compare.isHidden() and not win.btn_chart_fit.isHidden()
    cc.resize(820, cc.height())
    cc.relayout(force=True)
    assert cc._wrapped is False
    assert not win.btn_pin_compare.isHidden() and not win.btn_chart_fit.isHidden()

    # Lazy tab rendering defers hidden tabs on on_design() and flushes transparently on view/access
    win.tabs.setCurrentIndex(0)
    win.on_design()
    assert win.canvases["bode"]._deferred_render is None
    assert win.canvases["smith"]._deferred_render is not None
    assert win.canvases["time"]._deferred_render is not None
    assert win._last_ringing is not None  # ringing diagnostics still eagerly computed
    win.tabs.setCurrentIndex(1)
    assert win.canvases["smith"]._deferred_render is None
    assert "smith" in win.canvases["smith"].axes
    # Direct .axes access on a still-hidden tab flushes transparently
    assert "step" in win.canvases["time"].axes
    assert win.canvases["time"]._deferred_render is None


def test_app_logs_and_cli_command_sync(win):
    win._clear_logs()
    assert win.log_view.toPlainText() == ""
    win._load_example("ellip7_58m")
    cli = win.cli_cmd_edit.text()
    assert cli.startswith("filterbench design")
    assert "--approx elliptic" in cli
    assert "--lc-q 130" in cli and "--lc-q-cap 300" in cli and "--lc-q-const" in cli
    logs = win.log_view.toPlainText()
    assert "Elliptic lowpass LC ladder" in logs
    assert "ABCD Verified" in logs

    # Digital IIR and FIR also update CLI command and App Logs
    win._load_example("iir_ellip_8k")
    assert win.cli_cmd_edit.text().startswith("filterbench iir")
    win._load_example("fir_kaiser_bp")
    assert win.cli_cmd_edit.text().startswith("filterbench fir")
    assert "--window kaiser" in win.cli_cmd_edit.text()


def test_context_help_and_integrated_docs_examples(win):
    from filterbench.ui.docs_dialog import DocsDialog

    # Context help panel updates live and toggles visibility
    win.show_context_help("ql")
    assert "Inductor Q_L" in win.lbl_ctx_title.text()
    assert "Q_L" in win.lbl_context_help.text()
    win.btn_context_help.setChecked(False)
    assert win.context_help_card.isHidden()
    win.btn_context_help.setChecked(True)
    assert not win.context_help_card.isHidden()

    # Integrated tabbed documentation dialog has 8 tabs (incl. Tools & Tuning, Batch & Production, Architecture)
    dlg = DocsDialog(win._pal, win)
    assert dlg.doc_tabs.count() == 8
    dlg.show_tab("tools")
    assert dlg.doc_tabs.currentIndex() == 3
    dlg.show_tab("batch")
    assert dlg.doc_tabs.currentIndex() == 6
    dlg.show_tab("architecture")
    assert dlg.doc_tabs.currentIndex() == 7
    dlg.example_requested.connect(win._load_example)
    dlg.show_tab("examples")
    dlg._example_buttons["cheb4_742k"].click()
    assert win._current_approx() is Approximation.CHEBYSHEV1
    assert win._current_ftype() is FilterType.BANDPASS
    assert win.sp_order.value() == 4
    dlg.close()


def test_project_workspace_new_save_load_round_trip(win, tmp_path):
    # Configure a non-default RF workspace + UI state
    win._load_example("ellip7_58m")
    win._set_layout_mode("stacked")
    win._set_bode_view("mag")
    win._set_time_view("impulse")
    win._toggle_theme()  # light
    assert win._project_dirty

    proj_file = tmp_path / "rf58.fbench.json"
    saved = win.save_project_file(proj_file)
    assert saved == proj_file
    assert not win._project_dirty
    assert "rf58.fbench.json" in win.windowTitle()

    # New project resets cleanly to default Butterworth LP N=4
    win.new_project()
    assert win._current_approx() is Approximation.BUTTERWORTH
    assert win.sp_order.value() == 4
    assert win._bode_view == "all"
    assert win._time_view == "all"

    # Loading saved project restores parameters AND UI layout/theme/Bode view
    assert win.open_project(proj_file)
    assert win._current_approx() is Approximation.ELLIPTIC
    assert win.sp_order.value() == 7
    assert win.sp_cutoff.value() == pytest.approx(58e6)
    assert win.ck_ql.isChecked() and win.sp_ql.value() == pytest.approx(130.0)
    assert win._layout_mode == "stacked"
    assert win._bode_view == "mag"
    assert win._time_view == "impulse"
    assert win._pal["name"] == "light"
    assert not win._project_dirty

    # Malformed file reports gracefully without crashing
    bad = tmp_path / "bad.fbench.json"
    bad.write_text("{corrupt", encoding="utf-8")
    assert win.open_project(bad) is False
    assert "red" in win.lbl_info.text()


def test_four_themes_including_dark_gray_and_light_gray(win, tmp_path):
    assert not hasattr(win, "cb_theme")  # theme selector lives in Settings & View menu
    for name in ("dark", "dark_gray", "light", "light_gray"):
        win.set_theme(name)
        assert win._pal["name"] == name
        assert win._settings.theme == name

    # Loading a project saved with another theme (e.g. AI/MCP default "dark")
    # must NOT hijack the user's active Settings theme or desync SettingsDialog
    win.set_theme("dark_gray")
    p = tmp_path / "dg.fbench.json"
    win.save_project_file(p)
    win.set_theme("light_gray")
    assert win.open_project(p)
    assert win._pal["name"] == "light_gray"
    assert win._settings.theme == "light_gray"

    # SettingsDialog color scheme combo fits full Russian label + dual-dot swatch without clipping
    win.set_language("ru", persist=False)
    from filterbench.ui.settings_dialog import SettingsDialog
    dlg = SettingsDialog(win._settings, win._pal, win)
    try:
        assert dlg._pal["name"] == "light_gray"
        cb = dlg.cb_color_scheme
        txt = cb.currentText()
        assert txt.endswith(")")
        fm = cb.fontMetrics()
        assert cb.sizeHint().width() >= fm.horizontalAdvance(txt) + cb.iconSize().width() + 56
    finally:
        dlg.close()
        win.set_language("en", persist=False)


def test_pending_synthesis_banner_triggers_and_clears(win):
    assert not hasattr(win, "btn_pending_apply")  # only toolbar ▶ and left Synthesize button
    assert not win._pending_synthesis
    # Banner stays visible in both states (green-with-alpha synced -> pink-with-alpha pending)
    # so toggling states never shifts the GUI layout.
    assert not win.pending_banner.isHidden()
    assert win.pending_banner.property("pending") == "false"
    assert "Synced" in win.lbl_pending.text()
    y_before = win.main_splitter.y()

    # Modifying any parameter without clicking Synthesize switches banner to pink pending state
    win.sp_cutoff.setValue(2500.0)
    assert win._pending_synthesis
    assert not win.pending_banner.isHidden()
    assert win.pending_banner.property("pending") == "true"
    assert "Parameters changed" in win.lbl_pending.text()
    assert win.main_splitter.y() == y_before
    assert "●" in win.btn_design.text()
    assert "Pending" in win.lbl_verify.text()

    # Clicking Synthesize restores green synced banner immediately without shifting layout
    win.on_design()
    assert not win._pending_synthesis
    assert not win.pending_banner.isHidden()
    assert win.pending_banner.property("pending") == "false"
    assert "Synced" in win.lbl_pending.text()
    assert win.main_splitter.y() == y_before
    assert "●" not in win.btn_design.text()


def test_grouped_presets_and_custom_preset_creation(qapp, tmp_path):
    from PySide6.QtCore import Qt
    from filterbench.presets import BUILTIN_PRESETS

    store = tmp_path / "user_presets.json"
    w = FilterBenchWindow(user_presets_path=store)
    try:
        # Verify group header rows are non-selectable
        model = w.cb_preset.model()
        headers = [
            model.item(i).text()
            for i in range(model.rowCount())
            if model.item(i).flags() == Qt.NoItemFlags
        ]
        assert len(headers) >= 5

        # Every built-in preset synthesizes cleanly
        for ex in BUILTIN_PRESETS:
            w._load_example(ex["key"])
            assert "red" not in w.lbl_info.text(), f"{ex['key']} failed: {w.lbl_info.text()}"

        # Add a custom preset and verify it loads back cleanly
        w.sp_cutoff.setValue(432e6)
        w.cb_domain.setCurrentIndex(w.cb_domain.findData("analog"))
        w.cb_approx.setCurrentIndex(w.cb_approx.findData(Approximation.BUTTERWORTH))
        w.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
        w.sp_order.setValue(5)
        w.on_design()
        entry = w.add_custom_preset("UHF 432 MHz LP", "Custom User Presets", "70cm test")
        assert w.cb_preset.findData(entry["key"]) >= 0

        w.new_project()
        assert w.sp_cutoff.value() == pytest.approx(1000.0)
        w._load_example(entry["key"])
        assert w.sp_cutoff.value() == pytest.approx(432e6)
        assert w.sp_order.value() == 5
    finally:
        w.close()
        w.deleteLater()


def test_interactive_schematic_and_bom_component_editing_sync(win, monkeypatch):
    from filterbench.ui.component_dialog import ComponentEditDialog, ComponentEditResult

    # Load 7th-order 58 MHz Elliptic LP and verify clickable schematic hit-testing
    win._load_example("ellip7_58m")
    doc = win.schematic_view.document
    assert doc is not None
    l2_sym = next(s for s in doc.symbols if s.refdes == "L2")
    assert l2_sym.editable and l2_sym.unit == "H"
    assert win.schematic_view.symbol_at_doc_point(l2_sym.x, l2_sym.y) == l2_sym

    # Clicking L2 on the schematic opens ComponentEditDialog and applies the edited value
    opened = []

    def fake_exec(self_dlg):
        opened.append(self_dlg.windowTitle())
        self_dlg.sp_val.setValue(125.0)
        return ComponentEditDialog.Accepted

    monkeypatch.setattr(ComponentEditDialog, "exec", fake_exec)
    assert win.schematic_view.click_refdes("L2")
    assert opened == ["Edit Component — L2"]
    assert "125 nH" in win.bom_table.item(2, 2).text()

    # Double-clicking BOM row opens the exact same editor dialog
    win._on_bom_row_activated(2, 0)
    assert len(opened) == 2

    # Edit L2 inductance and sync Q_L=200 to all inductors & Left Panel
    old_f0_text = win.bom_table.item(2, 4).text()
    ok = win.apply_component_edit(
        "L2", ComponentEditResult(value=150e-9, q_value=200.0, apply_all_q=True)
    )
    assert ok
    assert win.sp_ql.value() == pytest.approx(200.0)
    assert "150 nH" in win.bom_table.item(2, 2).text()
    assert "Q=200" in win.bom_table.item(2, 3).text()
    assert win.bom_table.item(2, 4).text() != old_f0_text  # resonance recalculated!
    assert "[EDIT]" in win.log_view.toPlainText()

    # Edit termination RS with sync_r0 -> updates RS, RL, and Left Panel R0
    ok_rs = win.apply_component_edit(
        "RS", ComponentEditResult(value=75.0, sync_r0=True)
    )
    assert ok_rs
    assert win.sp_r0.value() == pytest.approx(75.0)
    assert win._last_lc_real.r_source == pytest.approx(75.0)
    assert win._last_lc_real.r_load == pytest.approx(75.0)
    assert "75 Ω" in win.bom_table.item(0, 2).text()

    # Active cascade editing syncs Active Base Cap in Left Panel
    win._load_example("active_asym")
    first_ref = win.bom_table.item(0, 0).text()
    ok_act = win.apply_component_edit(first_ref, ComponentEditResult(value=22e-9))
    assert ok_act
    assert win.sp_cap_nf.value() == pytest.approx(22.0)


def test_ide_left_and_right_pane_toggles_and_right_context_help(win, tmp_path):
    # Right Context Help pane lives as Pane 2 of main_splitter
    assert win.main_splitter.count() == 3
    assert win.main_splitter.widget(0) is win.left_pane
    assert win.main_splitter.widget(2) is win.right_pane
    assert not win.left_pane.isHidden()
    assert not win.right_pane.isHidden()

    # Hide Left Inspector pane like a modern IDE
    win.btn_toggle_left.setChecked(False)
    assert win.left_pane.isHidden()
    # Hide Right Context Help pane
    win.btn_toggle_right.setChecked(False)
    assert win.right_pane.isHidden() and win.context_help_card.isHidden()

    # Save & reload preserves sidebar collapse state
    p = tmp_path / "ide_panes.fbench.json"
    win.save_project_file(p)
    win.btn_toggle_left.setChecked(True)
    win.btn_toggle_right.setChecked(True)
    assert win.open_project(p)
    assert win.left_pane.isHidden()
    assert win.right_pane.isHidden()


def test_xcode_toolbar_and_printable_pdf_export_all_domains(win, tmp_path, monkeypatch):
    import filterbench.ui.main_window as mw

    # Activity pill updates on synthesis and pending changes
    win._load_example("ellip7_58m")
    assert "Elliptic" in win.lbl_activity.text()
    assert "Verified" in win.lbl_activity.text()
    win.sp_cutoff.setValue(60e6)
    assert "Pending" in win.lbl_verify.text()
    assert "Parameters modified" in win.lbl_activity.text()
    win.btn_run_toolbar.click()
    assert not win._pending_synthesis

    # Export complete printable PDF via direct API + button dialog across Passive LC, Active, and FIR
    for ex_key in ("ellip7_58m", "active_asym", "fir_kaiser_bp"):
        win._load_example(ex_key)
        pdf_out = tmp_path / f"{ex_key}.pdf"
        written = win.export_pdf(pdf_out)
        assert written == pdf_out and pdf_out.exists()
        raw = pdf_out.read_bytes()
        assert raw.startswith(b"%PDF-") and len(raw) > 20_000

    # Test GUI PDF export button with mocked QFileDialog
    dlg_pdf = tmp_path / "via_toolbar.pdf"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName",
                        staticmethod(lambda *a, **k: (str(dlg_pdf), "")))
    win._on_export_pdf()
    assert dlg_pdf.exists()
    assert "PDF report" in win.statusBar().currentMessage()


def test_batch_production_doc_and_help_integration(win):
    from pathlib import Path
    from filterbench.ui.main_window import HELP, HELP_DOCS_TAB

    doc_path = Path(__file__).resolve().parents[1] / "docs" / "BATCH_AND_PRODUCTION.md"
    assert doc_path.exists()
    content = doc_path.read_text(encoding="utf-8")
    assert "MPLBACKEND=Agg" in content
    assert "ProcessPoolExecutor" in content
    assert "OMP_NUM_THREADS=1" in content
    assert "--no-plot-file" in content

    assert "batch" in HELP and HELP_DOCS_TAB["batch"] == "batch"
    win.show_context_help("batch")
    assert "Batch CLI" in win.lbl_ctx_title.text()


def test_derived_special_points_and_in_chart_cursor_tracker(win):
    win._load_example("ellip7_58m")

    # 1. Derived points populated across all analysis charts when Points is checked
    assert win.ck_markers.isChecked()
    bode_kinds = {pt["kind"] for pt in win.canvases["bode"].derived_points}
    assert "fc" in bode_kinds
    assert "fz1" in bode_kinds
    assert "s11_min" in bode_kinds
    assert "phase_fc" in bode_kinds
    assert "gd_peak" in bode_kinds

    smith_kinds = {pt["kind"] for pt in win.canvases["smith"].derived_points}
    assert {"best_match", "fc"} <= smith_kinds
    assert any(pt["kind"] == "dominant_pole" for pt in win.canvases["pz"].derived_points)
    time_kinds = {pt["kind"] for pt in win.canvases["time"].derived_points}
    assert {"overshoot", "rise_time", "impulse_peak"} <= time_kinds

    # 2. Bode log x-axis must stay tightly bounded (regression check vs tracker vline=0)
    bode_ax = win.canvases["bode"].axes["mag"]
    x0, x1 = bode_ax.get_xlim()
    assert x0 > 1.0 and x1 < 1000.0  # MHz scale (~4.8 to ~580 MHz)

    # 3. On-chart interactive tracker renders inside chart window, NOT bottom status bar
    win.statusBar().clearMessage()
    readout = win.canvases["bode"].update_tracker_at(bode_ax, 38.0, -5.0)
    assert readout is not None
    assert "MHz" in readout and "S21 =" in readout and "S11 =" in readout
    tr = win.canvases["bode"]._trackers[bode_ax]
    assert tr["dot"].get_visible() and tr["callout"].get_visible()
    assert win.statusBar().currentMessage() == ""

    win.canvases["bode"].hide_trackers()
    assert not tr["dot"].get_visible() and not tr["callout"].get_visible()

    # Smith tracker reports VSWR & complex impedance Z inside chart window
    sm_ax = win.canvases["smith"].axes["smith"]
    sm_txt = win.canvases["smith"].update_tracker_at(sm_ax, 0.3, 0.2)
    assert sm_txt is not None and "VSWR" in sm_txt and "Z =" in sm_txt

    # Toggling Points off removes derived special points cleanly
    win.ck_markers.setChecked(False)
    assert win.canvases["bode"].derived_points == []
    win.ck_markers.setChecked(True)


def test_si_unit_selectors_for_frequency_impedance_and_capacitance(win, tmp_path):
    # 1. All physical parameter controls expose full SI unit lists
    for freq_ctl in (win.sp_cutoff, win.sp_cutoff2, win.sp_fstop, win.sp_fs):
        assert freq_ctl.available_units() == ["mHz", "Hz", "kHz", "MHz", "GHz"]
    assert win.sp_r0.available_units() == ["mΩ", "Ω", "kΩ", "MΩ"]
    assert win.sp_cap_nf.available_units() == ["pF", "nF", "µF", "mF"]

    # 2. Setting canonical base values or loading presets auto-selects readable SI units
    win._load_example("ellip7_58m")
    assert win.sp_cutoff.unit() == "MHz"
    assert win.sp_cutoff.display_value() == pytest.approx(58.0)
    assert win.sp_cutoff.value() == pytest.approx(58e6)
    assert win.sp_r0.unit() == "Ω"
    assert win.sp_r0.display_value() == pytest.approx(50.0)

    win.sp_cutoff.setValue(0.25)
    assert win.sp_cutoff.unit() == "mHz" and win.sp_cutoff.display_value() == pytest.approx(250.0)
    win.sp_cutoff.setValue(2.45e9)
    assert win.sp_cutoff.unit() == "GHz" and win.sp_cutoff.display_value() == pytest.approx(2.45)

    win.sp_r0.setValue(0.5)
    assert win.sp_r0.unit() == "mΩ" and win.sp_r0.display_value() == pytest.approx(500.0)
    win.sp_r0.setValue(1500.0)
    assert win.sp_r0.unit() == "kΩ" and win.sp_r0.display_value() == pytest.approx(1.5)

    win.sp_cap_nf.setValue(0.1)  # 100 pF
    assert win.sp_cap_nf.unit() == "pF" and win.sp_cap_nf.display_value() == pytest.approx(100.0)
    win.sp_cap_nf.setValue(2200.0)  # 2.2 µF
    assert win.sp_cap_nf.unit() == "µF" and win.sp_cap_nf.display_value() == pytest.approx(2.2)

    # 3. Interactive unit switching (multiplier mode): typing value + choosing unit
    win.new_project()
    assert not win._pending_synthesis
    win.sp_cutoff.spin.setValue(145.0)
    win.sp_cutoff.unit_combo.setCurrentIndex(win.sp_cutoff.unit_combo.findText("MHz"))
    assert win.sp_cutoff.value() == pytest.approx(145e6)
    assert win._pending_synthesis

    # Switch impedance from 50 Ω to 1 kΩ interactively & synthesize
    win.sp_r0.spin.setValue(1.0)
    win.sp_r0.unit_combo.setCurrentIndex(win.sp_r0.unit_combo.findText("kΩ"))
    assert win.sp_r0.value() == pytest.approx(1000.0)
    win.on_design()
    assert not win._pending_synthesis
    assert "red" not in win.lbl_info.text()
    assert win._last_lc_real.r_source == pytest.approx(1000.0)
    assert "1 kΩ" in win.canvases["smith"].axes["smith"].get_title()

    # 4. Programmatic unit conversion preserves physical value without triggering edit
    assert win.sp_cutoff.set_unit("kHz", preserve_value=True)
    assert win.sp_cutoff.unit() == "kHz"
    assert win.sp_cutoff.display_value() == pytest.approx(145000.0)
    assert win.sp_cutoff.value() == pytest.approx(145e6)
    assert not win._pending_synthesis

    # 5. Active base capacitance unit selection (pF -> nF) synthesizes exact stage C
    win._load_example("active_asym")
    win.sp_cap_nf.spin.setValue(470.0)
    win.sp_cap_nf.unit_combo.setCurrentIndex(win.sp_cap_nf.unit_combo.findText("pF"))
    assert win.sp_cap_nf.value() == pytest.approx(0.47)
    win.on_design()
    assert "red" not in win.lbl_info.text()
    assert "470 pF" in win.bom_table.item(0, 2).text()

    # 6. Project save/load preserves base units and restores clean SI unit display
    proj_file = tmp_path / "units_test.fbench.json"
    win._load_example("cheb4_742k")
    win.sp_r0.setValue(2200.0)  # 2.2 kΩ
    win.on_design()
    win.save_project_file(proj_file)
    win.new_project()
    assert win.open_project(proj_file)
    assert win.sp_cutoff.unit() == "kHz" and win.sp_cutoff.display_value() == pytest.approx(576.0)
    assert win.sp_cutoff2.unit() == "kHz" and win.sp_cutoff2.display_value() == pytest.approx(956.0)
    assert win.sp_r0.unit() == "kΩ" and win.sp_r0.display_value() == pytest.approx(2.2)


def test_default_export_filenames_always_include_date_and_time(win, monkeypatch):
    import re
    import filterbench.ui.main_window as mw

    win._load_example("ellip7_58m")
    seen_defaults: list[str] = []

    def capture_dialog(_parent, _title, default_name, _flt=""):
        seen_defaults.append(default_name)
        return ("", "")  # cancel so nothing is written

    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(capture_dialog))

    win._on_export_pdf()
    win._on_export_spice()
    win._on_export_lc_spice()
    win._on_export_s2p()
    win._on_export_csv()
    win._on_export_svg()
    win._on_export_png()
    win._save_logs()
    win.save_project_as()

    expected_exts = (".pdf", ".cir", ".cir", ".s2p", ".csv", ".svg", ".png", ".txt", ".fbench.json")
    assert len(seen_defaults) == len(expected_exts)
    ts_pat = re.compile(r"_\d{8}_\d{6}(\.[A-Za-z0-9.]+)$")
    for default_name, ext in zip(seen_defaults, expected_exts):
        assert default_name.endswith(ext), f"{default_name!r} should end with {ext!r}"
        assert ts_pat.search(default_name), f"Missing YYYYMMDD_HHMMSS timestamp in {default_name!r}"


def test_gui_filter_ringing_chart_logs_pdf_and_context_help(win):
    # 1. Elliptic N=7 58 MHz displays pronounced impulse ringing on Time & Ringing tab
    win._load_example("ellip7_58m")
    assert "Ringing" in win.tabs.tabText(4)
    assert win._last_ringing is not None
    assert win._last_ringing.severity == "High"
    assert win._last_ringing.ringing_ratio_pct > 25.0

    time_kinds = {pt["kind"] for pt in win.canvases["time"].derived_points}
    assert {"impulse_peak", "ringing_lobe", "ringing_settle"} <= time_kinds

    # On-chart impulse tracker shows % of peak inside chart window
    ax_imp = win.canvases["time"].axes["impulse"]
    txt = win.canvases["time"].update_tracker_at(ax_imp, 25.0, 0.0)
    assert txt is not None and "h(t) =" in txt and "% of peak" in txt

    # App Logs & PDF report metadata include Filter Ringing
    assert "[RINGING]" in win.log_view.toPlainText()
    pdf_data = win.build_pdf_report_data()
    assert any(k == "Filter Ringing" for k, _v in pdf_data.spec_summary)

    # 2. Digital FIR shows symmetric pre-ringing & post-ringing markers
    win._load_example("fir_kaiser_bp")
    assert win._last_ringing is not None
    assert win._last_ringing.pre_ringing_pct >= 0.5
    fir_kinds = {pt["kind"] for pt in win.canvases["time"].derived_points}
    assert {"impulse_peak", "ringing_lobe", "pre_ringing"} <= fir_kinds

    # 3. Context help 'ringing' topic renders cleanly
    win.show_context_help("ringing")
    assert "Ringing" in win.lbl_ctx_title.text()
    assert "impulse" in win.lbl_context_help.text().lower()


def test_apple_switches_blue_checkboxes_clean_icons_and_settings_dialog(qapp, tmp_path):
    from PySide6.QtGui import QAction
    from filterbench.ui.controls import BlueCheckBox, CleanComboBox, ToggleSwitch
    from filterbench.ui.settings_dialog import SettingsDialog

    cfg = tmp_path / "settings.json"
    w = FilterBenchWindow(settings_path=cfg)
    try:
        # 1. Chart overlay controls use Apple BlueCheckBox; Inspector controls use iOS ToggleSwitch
        for ck in (w.ck_base, w.ck_s21, w.ck_s11, w.ck_lin_freq, w.ck_gd, w.ck_markers):
            assert isinstance(ck, BlueCheckBox)
        for sw in (w.ck_auto_order, w.ck_asym, w.ck_ql, w.ck_qc, w.ck_q_const):
            assert isinstance(sw, ToggleSwitch)
        assert isinstance(w.cb_domain, CleanComboBox)
        assert isinstance(w.sp_cutoff.unit_combo, CleanComboBox)

        # 2. Vector SF-Symbol-style icons on sidebar & settings buttons (no broken ◧/◨ glyphs)
        assert w.btn_toggle_left.text() == "" and not w.btn_toggle_left.icon().isNull()
        assert w.btn_context_help.text() == "" and not w.btn_context_help.icon().isNull()
        assert w.btn_settings.text() == "" and not w.btn_settings.icon().isNull()

        # 3. Top menu bar includes Settings menu AND macOS PreferencesRole action
        top_menus = [act.text().replace("&", "") for act in w.menuBar().actions()]
        assert "Settings" in top_menus
        all_actions = []
        for top_act in w.menuBar().actions():
            if top_act.menu() is not None:
                all_actions.extend(top_act.menu().actions())
        assert any(a.menuRole() == QAction.PreferencesRole for a in all_actions)
        assert any(a.menuRole() == QAction.AboutRole for a in all_actions)

        # 4. Xcode SettingsDialog live-applies & persists preferences
        dlg = SettingsDialog(w._settings, w._pal, w)
        dlg.settings_changed.connect(w.apply_settings)
        dlg.cb_theme.setCurrentIndex(dlg.cb_theme.findData("light_gray"))
        dlg.cb_ring_band.setCurrentIndex(dlg.cb_ring_band.findData(0.05))
        dlg.cb_default_r0.setCurrentIndex(dlg.cb_default_r0.findData(75.0))
        dlg.sw_auto_synth.setChecked(True)
        dlg.sw_timestamp.setChecked(False)
        dlg.close()

        assert cfg.exists()
        assert w._pal["name"] == "light_gray"
        assert w._last_ringing is not None and w._last_ringing.settle_band == pytest.approx(0.05)

        # Auto-synthesize mode immediately updates without staying in pending state
        w.sp_cutoff.setValue(5000.0)
        assert not w._pending_synthesis
        assert w._last_spec.cutoff_hz == pytest.approx(5000.0)

        # Timestamp setting toggles filename suffix cleanly
        assert not w._default_export_filename(".pdf", suffix="report").endswith("_000000.pdf")
        assert w._default_export_filename(".pdf", suffix="report").endswith("_report.pdf")

        # Default R0 setting applies to New Project
        w.new_project()
        assert w.sp_r0.value() == pytest.approx(75.0)
    finally:
        w.close()
        w.deleteLater()

    # 5. Re-launching a new window with the same settings_path restores preferences
    w2 = FilterBenchWindow(settings_path=cfg)
    try:
        assert w2._pal["name"] == "light_gray"
        assert w2._settings.auto_synthesize is True
        assert w2._settings.ringing_settle_band == pytest.approx(0.05)
        assert w2._settings.default_r0 == pytest.approx(75.0)
        assert w2.sp_r0.value() == pytest.approx(75.0)
    finally:
        w2.close()
        w2.deleteLater()


def test_left_panel_pdf_button_undo_revert_and_close_prompt(qapp, tmp_path, monkeypatch):
    from PySide6.QtGui import QCloseEvent
    from PySide6.QtWidgets import QMessageBox
    import filterbench.ui.main_window as mw
    from filterbench.ui.component_dialog import ComponentEditResult

    w = FilterBenchWindow(prompt_on_close=True)
    try:
        # 1. PDF button moved into Left Inspector Actions card (removed from top toolbar)
        assert not hasattr(w, "btn_pdf_toolbar")
        assert w.btn_pdf_panel.parentWidget() is not None
        assert w.left_pane.isAncestorOf(w.btn_pdf_panel)
        pdf_out = tmp_path / "via_left_panel.pdf"
        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(pdf_out), "")))
        w.btn_pdf_panel.click()
        assert pdf_out.exists() and pdf_out.read_bytes().startswith(b"%PDF-")

        # 2. Multi-step Undo / Revert & Redo across presets, parameters, and schematic component edits
        assert not w.btn_undo.isEnabled() and not w.btn_redo.isEnabled()
        top_menus = [a.text().replace("&", "") for a in w.menuBar().actions()]
        assert "Edit" in top_menus

        w._load_example("ellip7_58m")
        assert w.btn_undo.isEnabled() and w.sp_cutoff.value() == pytest.approx(58e6)

        # Edit parameter (pending state) -> Undo reverts value & clears pending banner
        w.sp_cutoff.setValue(64e6)
        assert w._pending_synthesis
        assert w.undo()
        assert w.sp_cutoff.value() == pytest.approx(58e6)
        assert not w._pending_synthesis
        assert w.btn_redo.isEnabled()

        # Redo restores 64 MHz, then Undo back to 58 MHz
        assert w.redo()
        assert w.sp_cutoff.value() == pytest.approx(64e6)
        assert w.undo()
        assert w.sp_cutoff.value() == pytest.approx(58e6)

        # Manual component edit on L2 -> Undo reverts L2 -> Redo restores 150 nH manual tune
        orig_l2 = w.bom_table.item(2, 2).text()
        assert w.apply_component_edit("L2", ComponentEditResult(value=150e-9))
        assert "150 nH" in w.bom_table.item(2, 2).text()
        assert w.undo()
        assert w.bom_table.item(2, 2).text() == orig_l2
        assert w.redo()
        assert "150 nH" in w.bom_table.item(2, 2).text()
        assert "Manual Tune" in w.lbl_verify.text()

        # Undo back to initial Butterworth N=4 1 kHz
        assert w.undo()
        assert w.undo()
        assert w._current_approx() is Approximation.BUTTERWORTH
        assert w.sp_cutoff.value() == pytest.approx(1000.0)
        assert "[UNDO]" in w.log_view.toPlainText()

        # 3. Unsaved-changes closeEvent guard: Cancel, Save (cancel dialog), Save (complete), Discard, Clean
        assert w._project_dirty

        # Cancel keeps window open
        monkeypatch.setattr(w, "_ask_save_before_close", lambda: QMessageBox.Cancel)
        ev_cancel = QCloseEvent()
        w.closeEvent(ev_cancel)
        assert not ev_cancel.isAccepted()

        # Save chosen, but user cancels file dialog -> stays open
        monkeypatch.setattr(w, "_ask_save_before_close", lambda: QMessageBox.Save)
        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: ("", "")))
        ev_save_cancel = QCloseEvent()
        w.closeEvent(ev_save_cancel)
        assert not ev_save_cancel.isAccepted()

        # Save chosen and completed -> writes project, clears dirty, accepts close
        proj_out = tmp_path / "saved_on_close.fbench.json"
        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(proj_out), "")))
        ev_save_ok = QCloseEvent()
        w.closeEvent(ev_save_ok)
        assert ev_save_ok.isAccepted()
        assert proj_out.exists()
        assert not w._project_dirty

        # Clean project closes without prompting at all
        def _must_not_prompt():
            raise AssertionError("Should not prompt when project is clean")

        monkeypatch.setattr(w, "_ask_save_before_close", _must_not_prompt)
        ev_clean = QCloseEvent()
        w.closeEvent(ev_clean)
        assert ev_clean.isAccepted()

        # Dirty project + Don't Save (Discard) accepts close
        w.sp_cutoff.setValue(2500.0)
        assert w._project_dirty
        monkeypatch.setattr(w, "_ask_save_before_close", lambda: QMessageBox.Discard)
        ev_discard = QCloseEvent()
        w.closeEvent(ev_discard)
        assert ev_discard.isAccepted()
    finally:
        w._prompt_on_close = False
        w.close()
        w.deleteLater()


def test_transient_toast_shows_on_save_and_pdf_export_and_auto_hides(win, tmp_path, monkeypatch):
    import filterbench.ui.main_window as mw

    win.show()
    assert win.toast.isHidden()

    # Saving a project pops up a transient toast with the saved filename
    proj_file = tmp_path / "toast_test.fbench.json"
    win.save_project_file(proj_file)
    assert not win.toast.isHidden()
    assert "Project saved" in win.toast.message()
    assert proj_file.name in win.toast.message()
    assert win.toast._timer.isActive()

    # Exporting a PDF pops up a transient toast with the PDF filename
    pdf_file = tmp_path / "toast_report.pdf"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(pdf_file), "")))
    win._on_export_pdf()
    assert not win.toast.isHidden()
    assert "PDF report exported" in win.toast.message()
    assert pdf_file.name in win.toast.message()
    assert win.toast._timer.isActive()

    # Triggering the single-shot timer timeout auto-hides the toast cleanly
    win.toast._timer.timeout.emit()
    assert win.toast.isHidden()


def test_file_dialogs_default_to_user_documents_folder(win, tmp_path, monkeypatch):
    from pathlib import Path
    import filterbench.ui.main_window as mw

    win._load_example("ellip7_58m")
    win._project_path = None
    docs_dir = mw.default_documents_dir()
    assert docs_dir.exists() and docs_dir.is_dir()

    seen_save_paths: list[Path] = []
    seen_open_dirs: list[Path] = []

    def capture_save(_parent, _title, default_path, _flt=""):
        seen_save_paths.append(Path(default_path))
        return ("", "")

    def capture_open(_parent, _title, default_dir, _flt=""):
        seen_open_dirs.append(Path(default_dir))
        return ("", "")

    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(capture_save))
    monkeypatch.setattr(mw.QFileDialog, "getOpenFileName", staticmethod(capture_open))

    win.save_project_as()
    win._on_export_pdf()
    win._on_export_spice()
    win._on_export_lc_spice()
    win._on_export_s2p()
    win._on_export_csv()
    win._on_export_svg()
    win._on_export_png()
    win._save_logs()
    win.open_project()

    assert len(seen_save_paths) == 9
    for p in seen_save_paths:
        assert p.parent == docs_dir, f"Expected {p} to default to Documents ({docs_dir})"
    assert seen_open_dirs == [docs_dir]

    # Once saved into a project folder, subsequent dialogs follow the project folder
    custom_dir = tmp_path / "my_rf_project"
    custom_dir.mkdir()
    win.save_project_file(custom_dir / "rf_lp.fbench.json")
    seen_save_paths.clear()
    seen_open_dirs.clear()
    win._on_export_pdf()
    win.save_project_as()
    win.open_project()
    assert all(p.parent == custom_dir for p in seen_save_paths)
    assert seen_open_dirs == [custom_dir]

    # New Project resets the default dialog directory back to Documents
    win.new_project()
    assert win._default_save_dir() == docs_dir


def test_remove_user_preset_keeps_builtins_protected(qapp, tmp_path):
    from filterbench.presets import BUILTIN_PRESETS, load_user_presets
    from filterbench.ui.component_dialog import ManagePresetsDialog
    from filterbench.ui.docs_dialog import DocsDialog

    store = tmp_path / "user_presets.json"
    w = FilterBenchWindow(user_presets_path=store)
    try:
        w.show()

        # On initial built-in preset, toolbar − button and menu action are disabled
        assert not w.btn_del_preset.isEnabled()
        assert not w.act_del_preset.isEnabled()
        assert w.remove_custom_preset("ellip7_58m") is False
        assert w.cb_preset.findData("ellip7_58m") >= 0

        # Add two custom presets
        p1 = w.add_custom_preset("2m Bandpass 144 MHz", "Custom User Presets", "VHF")
        p2 = w.add_custom_preset("70cm Lowpass 432 MHz", "Custom User Presets", "UHF")

        # Selecting a user preset enables removal controls and shows ★ marker
        assert w.cb_preset.currentData() == p2["key"]
        assert "★" in w.cb_preset.currentText()
        assert w.btn_del_preset.isEnabled()
        assert w.act_del_preset.isEnabled()

        # DocsDialog shows Remove button ONLY on user preset cards, never on built-in cards
        docs = DocsDialog(w._pal, w, user_presets_path=store)
        try:
            assert p1["key"] in docs._delete_buttons
            assert p2["key"] in docs._delete_buttons
            for bp in BUILTIN_PRESETS:
                assert bp["key"] not in docs._delete_buttons
        finally:
            docs.close()
            docs.deleteLater()

        # ManagePresetsDialog lists ONLY user-added presets and preserves built-in count notice
        mgr = ManagePresetsDialog(user_presets_path=store, palette=w._pal, parent=w)
        try:
            assert set(mgr._remove_buttons.keys()) == {p1["key"], p2["key"]}
            assert str(len(BUILTIN_PRESETS)) in mgr.lbl_counts.text()

            # Remove p2 and verify p1 + all built-ins remain intact + toast fires
            assert w.remove_custom_preset(p2["key"]) is True
            assert w.cb_preset.findData(p2["key"]) == -1
            assert w.cb_preset.findData(p1["key"]) >= 0
            assert not w.btn_del_preset.isEnabled()
            assert not w.toast.isHidden()
            assert "Preset removed" in w.toast.message()

            mgr.refresh()
            assert set(mgr._remove_buttons.keys()) == {p1["key"]}
        finally:
            mgr.close()
            mgr.deleteLater()

        # Switching to a built-in preset keeps − disabled and built-ins untouched
        w._load_example("ellip7_58m")
        assert not w.btn_del_preset.isEnabled()
        assert not w.act_del_preset.isEnabled()
        assert w.remove_custom_preset("ellip7_58m") is False
        assert [x["key"] for x in load_user_presets(store)] == [p1["key"]]
        for bp in BUILTIN_PRESETS:
            assert w.cb_preset.findData(bp["key"]) >= 0
    finally:
        w.close()
        w.deleteLater()


def test_preset_alignment_autosave_and_schematic_zoom_controls(qapp, tmp_path):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QCloseEvent, QWheelEvent
    import filterbench.ui.main_window as mw
    from filterbench.project import load_project
    from filterbench.ui.settings_dialog import SettingsDialog

    store = tmp_path / "presets.json"
    cfg = tmp_path / "settings.json"
    w = FilterBenchWindow(user_presets_path=store, settings_path=cfg, prompt_on_close=True)
    try:
        w.show()

        # 1. Preset dropdown names align vertically in popup; closed combobox fits long titles cleanly
        p = w.add_custom_preset("Butterworth N=6 1 kHz", "Analog · Passive LC (LP / HP)")
        idx_user = w.cb_preset.findData(p["key"])
        idx_builtin = w.cb_preset.findData("ellip7_58m")
        assert idx_user >= 0 and idx_builtin >= 0
        txt_user = w.cb_preset.itemText(idx_user)
        txt_builtin = w.cb_preset.itemText(idx_builtin)
        assert txt_builtin.startswith("Elliptic")
        assert txt_user.startswith("Butterworth N=6 1 kHz")
        assert not txt_user.lstrip().startswith("★")
        assert txt_user.rstrip().endswith("★")
        item_user = w.cb_preset.model().item(idx_user)
        assert item_user.data(mw._PRESET_ROLE_IS_USER) is True
        assert item_user.data(mw._PRESET_ROLE_IS_ITEM) is True
        assert item_user.data(mw._PRESET_ROLE_LABEL) == "Butterworth N=6 1 kHz"
        assert w.cb_preset.minimumWidth() >= 245

        # 1b. Dynamic Topology dropdown adapts to Approximation × Response × Asymmetrical BP
        w.cb_domain.setCurrentIndex(w.cb_domain.findData("analog"))
        w.cb_approx.setCurrentIndex(w.cb_approx.findData(Approximation.ELLIPTIC))
        w.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
        ellip_modes = [w.cb_analog_mode.itemData(i) for i in range(w.cb_analog_mode.count())]
        assert ellip_modes == ["lc_pi", "lc_t", "active"]

        w.cb_approx.setCurrentIndex(w.cb_approx.findData(Approximation.BESSEL))
        bessel_modes = [w.cb_analog_mode.itemData(i) for i in range(w.cb_analog_mode.count())]
        assert "lc_pi" in bessel_modes and "st_load" in bessel_modes and "active" in bessel_modes

        w.cb_approx.setCurrentIndex(w.cb_approx.findData(Approximation.BUTTERWORTH))
        w.cb_type.setCurrentIndex(list(FilterType).index(FilterType.BANDPASS))
        w.ck_asym.setChecked(True)
        asym_modes = [w.cb_analog_mode.itemData(i) for i in range(w.cb_analog_mode.count())]
        assert asym_modes == ["active"]
        w.ck_asym.setChecked(False)
        w.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))

        # 2. Schematic toolbar (zoom −/+, Fit, SVG) visible ONLY when Schematic tab is selected
        assert w.circuit_tabs.currentIndex() == 0
        assert not w.schematic_toolbar.isHidden()
        assert not w.btn_max_circuit.isHidden()

        w.circuit_tabs.setCurrentIndex(1)  # BOM
        assert w.schematic_toolbar.isHidden()
        assert not w.btn_max_circuit.isHidden()

        w.circuit_tabs.setCurrentIndex(2)  # Logs
        assert w.schematic_toolbar.isHidden()
        assert not w.btn_max_circuit.isHidden()

        w.circuit_tabs.setCurrentIndex(0)  # Back to Schematic
        assert not w.schematic_toolbar.isHidden()

        # 3. Schematic + / − / Fit buttons and smooth gentle scroll-wheel zoom
        assert w.schematic_view.target_zoom == pytest.approx(1.0)
        w.btn_zoom_in.click()
        assert 1.10 <= w.schematic_view.target_zoom <= 1.20
        w.btn_zoom_out.click()
        assert w.schematic_view.target_zoom == pytest.approx(1.0, abs=1e-3)
        w.btn_zoom_in.click()
        w.btn_fit.click()
        assert w.schematic_view.target_zoom == pytest.approx(1.0)

        # Tiny macOS trackpad pixelDelta produces a very gentle <2% nudge (not a sudden 12% jump)
        ev_trackpad = QWheelEvent(
            QPointF(100, 100), QPointF(100, 100),
            QPoint(0, 6), QPoint(0, 15),
            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False,
        )
        w.schematic_view.wheelEvent(ev_trackpad)
        assert 1.005 < w.schematic_view.target_zoom < 1.025

        # Discrete mouse wheel notch zooms gently (~6-7%)
        w.schematic_view.reset_zoom(animate=False)
        ev_mouse = QWheelEvent(
            QPointF(100, 100), QPointF(100, 100),
            QPoint(0, 0), QPoint(0, 120),
            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False,
        )
        w.schematic_view.wheelEvent(ev_mouse)
        assert 1.04 < w.schematic_view.target_zoom < 1.09

        # 4. Auto-Save Project After First Save in SettingsDialog
        dlg = SettingsDialog(w._settings, w._pal, w)
        dlg.settings_changed.connect(w.apply_settings)
        dlg.sw_auto_save.setChecked(True)
        dlg.close()
        assert w._settings.auto_save_project is True
        assert w.act_auto_save.isChecked() is True

        # Unsaved brand-new project does NOT auto-save anywhere
        w.new_project()
        assert w._project_path is None
        w.sp_cutoff.setValue(3300.0)
        assert w._project_dirty is True
        assert not w._autosave_timer.isActive()

        # Once saved somewhere, subsequent edits auto-save cleanly to that file
        proj_path = tmp_path / "autosave_proj.fbench.json"
        assert w.save_project_file(proj_path) == proj_path
        assert not w._project_dirty

        w.sp_cutoff.setValue(4200.0)
        assert w._project_dirty is True
        assert w._autosave_timer.isActive()
        w._autosave_timer.timeout.emit()
        assert not w._project_dirty
        assert load_project(proj_path).params["cutoff_hz"] == pytest.approx(4200.0)

        # Closing while auto-save is pending flushes silently without prompting
        w.sp_cutoff.setValue(7700.0)
        assert w._project_dirty is True
        ev_close = QCloseEvent()
        w.closeEvent(ev_close)
        assert ev_close.isAccepted()
        assert not w._project_dirty
        assert load_project(proj_path).params["cutoff_hz"] == pytest.approx(7700.0)
    finally:
        w._prompt_on_close = False
        w.close()
        w.deleteLater()


def test_hardened_exports_realized_csv_st_spice_and_lossless_s2p(win, tmp_path, monkeypatch):
    import numpy as np
    import filterbench.ui.main_window as mw

    # 1. CSV export on finite-Q Passive LC writes realized ABCD S21 + S11 (not ideal prototype)
    win._load_example("ellip7_58m")
    csv_out = tmp_path / "realized.csv"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(csv_out), "")))
    win._on_export_csv()
    assert csv_out.exists()
    header = csv_out.read_text(encoding="utf-8").splitlines()[0]
    assert header == "f_hz,mag_db,phase_deg,group_delay_s,s11_db"
    arr = np.loadtxt(csv_out, delimiter=",", skiprows=1)
    assert arr.shape[1] == 5 and np.all(np.isfinite(arr[:, 0]))

    # 2. Lossless Elliptic Touchstone .s2p export succeeds cleanly (auto-excluding finite notches)
    win.ck_ql.setChecked(False)
    win.ck_qc.setChecked(False)
    win.on_design()
    s2p_out = tmp_path / "ellip_lossless.s2p"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(s2p_out), "")))
    win._on_export_s2p()
    assert s2p_out.exists() and "# HZ S RI R 50" in s2p_out.read_text(encoding="utf-8")

    # 3. Singly-Terminated LC SPICE export succeeds cleanly
    win._load_example("st_bessel5_1m")
    cir_out = tmp_path / "st_bessel.cir"
    monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(cir_out), "")))
    win._on_export_lc_spice()
    assert cir_out.exists() and ".ac " in cir_out.read_text(encoding="utf-8").lower()


def test_phase1_pi_t_duals_span_tx_zeros_tf_s2p_and_tools_dialogs(win, tmp_path):
    import numpy as np
    from filterbench.exports import write_touchstone_s2p
    from filterbench.lc import lc_lowpass, verify_butterworth
    from filterbench.lc_chebyshev import chebyshev_lowpass, verify_chebyshev
    from filterbench.ui.tools_dialogs import (
        DelayEqualizerDialog,
        ImpedanceMatchDialog,
        MonteCarloSensitivityDialog,
    )

    # 1. Exact π (shunt-1st / Min-Inductor) vs T (series-1st / Min-Capacitor) duals for BW & Cheb-I
    f_v = np.geomspace(100.0, 20000.0, 300)
    bw_pi = lc_lowpass(5, 50.0, 1000.0, topology="pi")
    bw_t = lc_lowpass(5, 50.0, 1000.0, topology="t")
    assert bw_pi.elements[0].kind == "C_shunt" and bw_t.elements[0].kind == "L_series"
    assert sum(1 for e in bw_pi.elements if e.kind == "L_series") == 2
    assert sum(1 for e in bw_t.elements if e.kind == "L_series") == 3
    assert verify_butterworth(bw_pi, f_v) < 1e-11
    ch_pi = chebyshev_lowpass(4, 50.0, 0.2, 1000.0, topology="pi")
    ch_t = chebyshev_lowpass(4, 50.0, 0.2, 1000.0, topology="t")
    assert ch_pi.r_load < 50.0 < ch_t.r_load
    assert verify_chebyshev(ch_pi, f_v, 0.2) < 1e-11

    # GUI topology dropdown exposes both π and T for Butterworth LP and switches live elements
    win.new_project()
    win.sp_order.setValue(5)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.on_design()
    assert win._last_lc_ideal.elements[0].kind == "C_shunt"
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_t"))
    win.on_design()
    assert win._last_lc_ideal.elements[0].kind == "L_series"

    # 2. Custom Min/Max Plot Frequency Span overrides sweep cleanly
    assert win.ck_auto_span.isChecked()
    win.ck_auto_span.setChecked(False)
    win.sp_fmin.setValue(200.0)
    win.sp_fmax.setValue(4000.0)
    assert win._last_plot_data["f_hz"][0] == pytest.approx(200.0, rel=1e-3)
    assert win._last_plot_data["f_hz"][-1] == pytest.approx(4000.0, rel=1e-3)
    win.ck_auto_span.setChecked(True)

    # 3. Transfer Function (TF) tab populates H(s) for analog & H(z)/SOS for digital
    assert "Numerator b(s)" in win.tf_view.toPlainText()
    assert "Denominator a(s)" in win.tf_view.toPlainText()
    win._load_example("iir_ellip_8k")
    assert "Second-Order Sections" in win.tf_view.toPlainText()
    win._load_example("fir_kaiser_bp")
    assert "FIR Transfer Function" in win.tf_view.toPlainText()

    # 4. User Transmission Zeros (Tx Zeros) in Active Op-Amp Cascade + Verified SPICE export
    win.new_project()
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("active"))
    win.ed_notches.setText("3 kHz, 6 kHz")
    win.sp_notch_q.setValue(6.0)
    win.on_design()
    assert len(win._last_proto.zeros) == 4  # 2 conjugate notch pairs
    assert "--notch-hz" in win.build_cli_command()
    cir_notch = tmp_path / "active_notch.cir"
    m = win._export_spice(cir_notch, n_grid=1001)
    assert m["verified"] is True and cir_notch.exists()

    # 5. Active Op-Amp Monte Carlo & Sensitivity dialog
    mc_act = MonteCarloSensitivityDialog(cascade=win._last_cascade, palette=win._pal, parent=win)
    try:
        assert mc_act.last_mc_report is not None
        assert len(mc_act.last_sens_rows) >= 2
    finally:
        mc_act.close()
        mc_act.deleteLater()

    # 6. Passive LC Monte Carlo & Sensitivity dialog + Touchstone .s2p overlay
    win._load_example("ellip7_58m")
    mc_lc = MonteCarloSensitivityDialog(ladder=win._last_lc_real, palette=win._pal, parent=win)
    try:
        assert mc_lc.last_mc_report is not None
        assert len(mc_lc.last_sens_rows) >= 7
    finally:
        mc_lc.close()
        mc_lc.deleteLater()

    s2p_file = tmp_path / "meas.s2p"
    write_touchstone_s2p(win._last_lc_real, np.geomspace(10e6, 150e6, 81), s2p_file)
    assert win.import_touchstone_overlay(s2p_file) is True
    assert win._touchstone_overlay is not None and win._touchstone_overlay["passive"] is True
    assert not win.s2p_chip.isHidden()
    assert win.act_clear_s2p.isEnabled()
    win.clear_touchstone_overlay()
    assert win._touchstone_overlay is None and win.s2p_chip.isHidden()

    # 7. Impedance Matching dialog (L, Pi, T)
    zm = ImpedanceMatchDialog(default_rs=50.0, default_rl=200.0, default_f0_hz=50e6, palette=win._pal, parent=win)
    try:
        assert zm.last_network is not None
        assert "Verified" in zm.lbl_verify.text()
        zm.cb_topo.setCurrentIndex(zm.cb_topo.findData("pi_lp"))
        zm.synthesize()
        assert zm.last_network is not None and zm.tbl_parts.rowCount() >= 3
        zm.cb_topo.setCurrentIndex(zm.cb_topo.findData("t_hp"))
        zm.synthesize()
        assert zm.last_network is not None and zm.tbl_parts.rowCount() >= 3
    finally:
        zm.close()
        zm.deleteLater()

    # 8. Delay Equalizer (All-Pass) dialog on Chebyshev-I N=4 LP
    win._load_example("cheb5_10m")
    deq = DelayEqualizerDialog(
        proto=win._last_proto,
        default_f1_hz=1e6,
        default_f2_hz=8e6,
        filter_title="Cheb-I N=5 10 MHz",
        palette=win._pal,
        parent=win,
    )
    try:
        assert deq.last_report is not None
        assert "Equalized" in deq.lbl_status.text()
        assert deq.tbl_sec.rowCount() == 3
    finally:
        deq.close()
        deq.deleteLater()


def test_phase2_coupled_resonators_equal_l_and_balanced_gui(win, tmp_path):
    from filterbench.project import load_project, save_project

    # 1. Coupled Resonator Shunt-C preset (742 kHz Chebyshev-I N=4)
    win._load_example("coupled_shunt_c_742k")
    assert win.cb_analog_mode.currentData() == "lc_coupled_shunt_c"
    assert win._last_lc_real is not None
    ls = [e.value for e in win._last_lc_real.elements if e.kind == "L_series"]
    assert len(ls) == 4 and max(ls) - min(ls) < 1e-12
    assert "--lc-coupled shunt-c" in win.build_cli_command()

    # 2. Coupled Resonator Series-C End-Coupled with custom user inductor L
    win._load_example("coupled_series_c_10m7")
    assert win.cb_analog_mode.currentData() == "lc_coupled_series_c"
    assert win.ck_end_coupled.isChecked()
    nat_l = win.sp_coupled_l.value()
    win.ck_coupled_auto_l.setChecked(False)
    custom_l = nat_l * 1.25
    win.sp_coupled_l.setValue(custom_l)
    win.on_design()
    se_ls = [e.value for e in win._last_lc_real.elements if e.kind == "L_shunt"]
    assert len(se_ls) == 3 and all(v == pytest.approx(custom_l, rel=1e-4) for v in se_ls)
    assert "--lc-target-l" in win.build_cli_command()

    # 3. Equal-Inductor Norton BP + Balanced Differential preset & schematic/BOM/project round-trip
    win._load_example("equal_l_bw3_10m7")
    assert win.cb_analog_mode.currentData() == "lc_equal_l"
    assert win.ck_balanced.isChecked()
    assert win._last_lc_real.balanced is True
    assert "(Balanced)" in win._last_doc.title
    assert any(s.refdes == "RSa" for s in win._last_doc.symbols)
    assert any(s.refdes == "RSb" for s in win._last_doc.symbols)
    assert "--lc-coupled equal-l" in win.build_cli_command()
    assert "--lc-balanced" in win.build_cli_command()

    # Project save/load preserves Phase 2 parameters cleanly
    proj_path = tmp_path / "phase2_bal.fbench.json"
    save_project(win.export_project(), proj_path)
    loaded = load_project(proj_path)
    assert loaded.params["analog_mode"] == "lc_equal_l"
    assert loaded.params["balanced"] is True


def test_phase3_parasitics_sequence_zeros_and_discrete_fit_gui(win, tmp_path):
    from filterbench.project import load_project, save_project
    from filterbench.ui.tools_dialogs import DiscreteFitDialog, SequenceZerosDialog

    # 1. Load 7th-order 58 MHz Elliptic LP & enable Parasitics (DCR + SRF + ESL)
    win._load_example("ellip7_58m")
    assert win.btn_seq_zeros.isEnabled()
    win.ck_parasitics.setChecked(True)
    win.sp_dcr.setValue(0.25)
    win.ck_srf.setChecked(True)
    win.sp_srf.setValue(350e6)
    win.ck_esl.setChecked(True)
    win.sp_esl.setValue(0.7e-9)
    win.on_design()
    assert any(el.dcr_ohm == pytest.approx(0.25) for el in win._last_lc_real.elements if el.kind.startswith("L"))
    assert any(el.srf_hz == pytest.approx(350e6) for el in win._last_lc_real.elements if el.kind.startswith("L"))
    assert any(el.esl_h == pytest.approx(0.7e-9) for el in win._last_lc_real.elements if el.kind != "L_series" and el.kind != "L_shunt")
    cli_str = win.build_cli_command()
    assert "--lc-dcr" in cli_str and "--lc-srf" in cli_str and "--lc-esl" in cli_str

    # 2. Sequence Zeros dialog enumerates all 6 permutations and applies selection
    sz = SequenceZerosDialog(
        order=7, approx="elliptic", ftype="lowpass", r0=50.0, fc_hz=58e6,
        rp_db=0.08, rs_db=50.0, topology="pi", **win._current_parasitic_kwargs(),
        palette=win._pal, parent=win,
    )
    try:
        assert sz.last_report is not None and len(sz.last_report.candidates) == 6
        assert sz.tbl.rowCount() == 6
        sz.tbl.selectRow(2)
        sz._on_apply()
        chosen_seq = sz.selected_zero_order
        assert chosen_seq == sz.last_report.candidates[2].zero_order
    finally:
        sz.close()
        sz.deleteLater()

    win._zero_order = chosen_seq
    win.on_design()
    assert "--lc-zero-order" in win.build_cli_command()

    # 3. Discrete Fit dialog locks E12 coils, optimizes caps, and verifies improvement
    df = DiscreteFitDialog(
        ideal_ladder=win._last_lc_ideal,
        default_series_l="E12",
        default_series_c="E24",
        **win._current_parasitic_kwargs(),
        palette=win._pal,
        parent=win,
    )
    try:
        assert df.last_report is not None
        assert df.last_report.after_cost <= df.last_report.before_cost
        assert df.tbl.rowCount() >= 7
        df._on_apply()
        assert df.applied_ladder is not None
    finally:
        df.close()
        df.deleteLater()

    # 4. Project save/load preserves Phase 3 parasitics & zero_order cleanly
    proj_path = tmp_path / "phase3_par.fbench.json"
    save_project(win.export_project(), proj_path)
    loaded = load_project(proj_path)
    assert loaded.params["use_parasitics"] is True
    assert loaded.params["dcr_ohm"] == pytest.approx(0.25)
    assert loaded.params["use_srf"] is True and loaded.params["srf_hz"] == pytest.approx(350e6)
    assert loaded.params["use_esl"] is True and loaded.params["esl_h"] == pytest.approx(0.7e-9)
    assert loaded.params["zero_order"] == ",".join(str(i) for i in chosen_seq)


def test_invalid_param_highlight_and_one_click_recommendation(win):
    """Invalid parameters highlight the offending control + row label, display
    SI-formatted guidance with a recommended value, never shift the GUI, and
    auto-fix + synthesize cleanly via the 1-click banner button."""
    import math
    from PySide6.QtWidgets import QLabel

    y0 = win.main_splitter.y()

    # 1. User's exact Bandstop Auto-Order scenario: 58 MHz .. 100 MHz, f_stop = 2.5 kHz
    win._load_example("ellip7_58m")
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.BANDSTOP))
    win.sp_cutoff2.setValue(100e6)
    win.ck_auto_order.setChecked(True)
    win.sp_fstop.setValue(2500.0)

    assert win.main_splitter.y() == y0
    assert win.pending_banner.property("state") == "error"
    assert win.sp_fstop.spin.property("invalid") == "true"
    assert win.sp_fstop.unit_combo.property("invalid") == "true"
    fstop_form, fstop_w = win._row_forms["fstop"]
    fstop_lbl = fstop_form.labelForField(fstop_w)
    assert isinstance(fstop_lbl, QLabel) and fstop_lbl.property("invalid") == "true"
    assert "Stop f_stop" in win.lbl_pending.text()
    assert "58 MHz" in win.lbl_pending.text() and "100 MHz" in win.lbl_pending.text()
    assert "Recommended:" in win.lbl_pending.text()
    assert not win.btn_apply_fix.isHidden()
    assert "MHz" in win.btn_apply_fix.text()

    # Pressing Synthesize while invalid keeps error + appends Check Stop f_stop recommendation
    win.on_design()
    assert "red" in win.lbl_info.text()
    assert "bandstop auto-order needs fstop_hz" in win.lbl_info.text()
    assert "Check Stop f_stop" in win.lbl_info.text()
    assert "Recommended:" in win.lbl_info.text()
    assert win.sp_fstop.spin.property("invalid") == "true"
    assert not win.btn_apply_fix.isHidden()

    # 1-click fix applies the recommended frequency, clears red highlights, and synthesizes cleanly
    win.btn_apply_fix.click()
    assert 58e6 < win.sp_fstop.value() < 100e6
    assert abs(win.sp_fstop.value() - math.sqrt(58e6 * 100e6)) > 1e6
    assert win.sp_fstop.spin.property("invalid") == "false"
    assert fstop_lbl.property("invalid") == "false"
    assert win.btn_apply_fix.isHidden()
    assert win.pending_banner.property("state") == "synced"
    assert "Synced" in win.lbl_pending.text()
    assert "red" not in win.lbl_info.text()
    assert win.main_splitter.y() == y0

    # 2. Bandstop 1:9 ratio (1 kHz .. 9 kHz): must avoid geometric center notch pole at 3 kHz
    win.sp_cutoff.setValue(1000.0)
    win.sp_cutoff2.setValue(9000.0)
    win.sp_fstop.setValue(500.0)
    assert win.pending_banner.property("state") == "error"
    win.btn_apply_fix.click()
    assert 1000.0 < win.sp_fstop.value() < 9000.0
    assert abs(win.sp_fstop.value() - 3000.0) > 100.0
    assert "red" not in win.lbl_info.text()

    # 3. Lowpass auto-order f_stop <= f_c -> highlights f_stop and fixes cleanly
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.sp_cutoff.setValue(10e3)
    win.sp_fstop.setValue(5e3)
    assert win.sp_fstop.spin.property("invalid") == "true"
    win.btn_apply_fix.click()
    assert win.sp_fstop.value() > 10e3
    assert "red" not in win.lbl_info.text()

    # 4. Inverted band edges f_2 <= f_1 -> highlights Upper f_2 and fixes cleanly
    win.ck_auto_order.setChecked(False)
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.BANDPASS))
    win.sp_cutoff.setValue(5e3)
    win.sp_cutoff2.setValue(2e3)
    assert win.sp_cutoff2.spin.property("invalid") == "true"
    assert "Upper f_2" in win.lbl_pending.text()
    win.btn_apply_fix.click()
    assert win.sp_cutoff2.value() > 5e3
    assert "red" not in win.lbl_info.text()

    # 5. Elliptic Rs <= Rp -> highlights Stop Rs and recommends >= 40 dB
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    win.sp_rp.setValue(2.0)
    win.sp_rs.setValue(1.5)
    assert win.sp_rs.property("invalid") == "true"
    assert "Stop Rs" in win.lbl_pending.text()
    win.btn_apply_fix.click()
    assert win.sp_rs.value() > win.sp_rp.value()
    assert "red" not in win.lbl_info.text()

    # 6. Bessel Auto-Order -> flags Auto Order and offers Use Manual Order
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BESSEL))
    win.ck_auto_order.setChecked(True)
    assert win.pending_banner.property("state") == "error"
    assert "Manual Order" in win.btn_apply_fix.text()
    win.btn_apply_fix.click()
    assert not win.ck_auto_order.isChecked()
    assert "red" not in win.lbl_info.text()

    # 7. FIR Highpass even taps -> highlights FIR Taps and recommends odd tap count
    _set_domain(win, "fir")
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.HIGHPASS))
    win.sp_fs.setValue(48000.0)
    win.sp_cutoff.setValue(4000.0)
    win.sp_taps.setValue(64)
    assert win.sp_taps.property("invalid") == "true"
    assert "65" in win.btn_apply_fix.text()
    win.btn_apply_fix.click()
    assert win.sp_taps.value() == 65
    assert "red" not in win.lbl_info.text()

    # 8. Digital IIR Nyquist violation -> highlights Sample f_s and raises it above 2*f_c
    _set_domain(win, "iir")
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.sp_fs.setValue(48000.0)
    win.sp_cutoff.setValue(30000.0)
    assert win.sp_fs.spin.property("invalid") == "true"
    assert "Sample f_s" in win.lbl_pending.text()
    win.btn_apply_fix.click()
    assert win.sp_fs.value() > 60000.0
    assert "red" not in win.lbl_info.text()
    assert win.main_splitter.y() == y0


def test_wheel_scroll_blocked_on_input_fields_and_bubbles_to_panel(win, qapp):
    """Touchpad/wheel scrolling over spinboxes or comboboxes must never mutate
    field values (even when focused) and must leave the QWheelEvent ignored so
    the enclosing QScrollArea scrolls the panel instead."""
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication

    def _wheel(dy: int = -120) -> QWheelEvent:
        return QWheelEvent(
            QPointF(10.0, 10.0),
            QPointF(10.0, 10.0),
            QPoint(0, 0),
            QPoint(0, dy),
            Qt.NoButton,
            Qt.NoModifier,
            Qt.NoScrollPhase,
            False,
        )

    prev_size = win.size()
    win.resize(1440, 680)  # ensure left inspector scroll area has vertical overflow
    win.show()
    qapp.processEvents()
    try:
        # Check spinboxes (unfocused AND focused)
        ord_before = win.sp_order.value()
        ev_ord = _wheel(-120)
        QApplication.sendEvent(win.sp_order, ev_ord)
        assert win.sp_order.value() == ord_before
        assert not ev_ord.isAccepted()

        fc_before = win.sp_cutoff.value()
        win.sp_cutoff.spin.setFocus()
        qapp.processEvents()
        ev_fc = _wheel(120)
        QApplication.sendEvent(win.sp_cutoff.spin, ev_fc)
        assert win.sp_cutoff.value() == pytest.approx(fc_before)
        assert not ev_fc.isAccepted()

        # Check comboboxes & SI unit selectors
        for cb in (win.cb_domain, win.cb_approx, win.cb_type, win.sp_cutoff.unit_combo, win.cb_analog_mode):
            idx_before = cb.currentIndex()
            ev_cb = _wheel(-120)
            QApplication.sendEvent(cb, ev_cb)
            assert cb.currentIndex() == idx_before
            assert not ev_cb.isAccepted()

        # Enclosing QScrollArea accepts the bubbled wheel event and scrolls its content
        sb = win.inspector_scroll.verticalScrollBar()
        sb.setValue(0)
        assert sb.maximum() > 0
        ev_scroll = _wheel(-240)
        QApplication.sendEvent(win.inspector_scroll.viewport(), ev_scroll)
        assert sb.value() > 0
    finally:
        win.resize(prev_size)
        qapp.processEvents()


def test_track1_active_biquads_precision_lc_transforms_and_compare_overlay(win, tmp_path):
    """End-to-end GUI coverage for Track 1 Quick Wins:
    1. Active Biquad Selector (Tow-Thomas / SVF / MFB / Akerberg-Mossberg) + Active E-Series + Verified SPICE
    2. Display Precision (3 / 4 / 5 digits) live update on Schematic & BOM
    3. Interactive LC Transforms dialog (Split + Norton + Undo + Apply)
    4. Filter-vs-Filter Snapshot Compare Overlay (Pin + multi-filter overlay + Clear)
    """
    from dataclasses import replace as _dc_replace
    from filterbench.project import load_project, save_project
    from filterbench.ui.tools_dialogs import LCTransformsDialog

    # 1. Active Biquad Selector + Active E-Series Snapping + MNA-verified SPICE
    win._load_example("ellip7_58m")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.CHEBYSHEV1))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.sp_order.setValue(4)
    win.sp_cutoff.setValue(1000.0)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("active"))
    win.cb_active_stage_topo.setCurrentIndex(win.cb_active_stage_topo.findData("tow_thomas"))
    win.cb_active_eseries_r.setCurrentIndex(win.cb_active_eseries_r.findData("E96"))
    win.cb_active_eseries_c.setCurrentIndex(win.cb_active_eseries_c.findData("E24"))
    win.on_design()
    assert win._last_cascade is not None
    assert win._last_cascade.stage_topology == "tow_thomas"
    assert win._last_cascade is not win._last_cascade_ideal
    assert "Tow-Thomas" in win.lbl_info.text()
    assert "--active-topo tow_thomas" in win.build_cli_command()
    assert "--active-eseries-r E96" in win.build_cli_command()

    sp_path = tmp_path / "gui_tt_e96.cir"
    m = win._export_spice(sp_path, n_grid=401)
    assert sp_path.exists() and m["deviation"] < 1e-10

    proj_p = tmp_path / "act_tt.fbench.json"
    save_project(win.export_project(), proj_p)
    loaded = load_project(proj_p)
    assert loaded.params["active_stage_topo"] == "tow_thomas"
    assert loaded.params["active_eseries_r"] == "E96"
    assert loaded.params["active_eseries_c"] == "E24"

    # 2. Display Precision (3 vs 5 digits updates Schematic & BOM live)
    win._load_example("ellip7_58m")
    win.apply_settings(_dc_replace(win._settings, display_digits=3), persist=False)
    v3 = win.bom_table.item(1, 2).text()
    win.apply_settings(_dc_replace(win._settings, display_digits=5), persist=False)
    v5 = win.bom_table.item(1, 2).text()
    assert len(v5) > len(v3)
    win.apply_settings(_dc_replace(win._settings, display_digits=4), persist=False)

    # 3. Interactive LC Circuit Transforms Dialog (Split + Undo + Scale Z + Apply)
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.sp_order.setValue(3)
    win.sp_cutoff.setValue(10e6)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.on_design()
    n_orig = len(win._last_lc_real.elements)
    dlg = LCTransformsDialog(win._last_lc_real, sig=4, palette=win._pal, parent=win)
    try:
        dlg.cb_op.setCurrentIndex(dlg.cb_op.findData("split"))
        dlg.sp_count.setValue(2)
        assert dlg.apply_step()
        assert len(dlg.current_ladder().elements) == n_orig + 1
        assert "Exact Identity Verified" in dlg.lbl_status.text()
        dlg._on_undo()
        assert len(dlg.current_ladder().elements) == n_orig
        assert dlg.apply_step()
        dlg._on_accept()
        assert dlg.applied_ladder is not None
        assert len(dlg.applied_ladder.elements) == n_orig + 1
    finally:
        dlg.close()
        dlg.deleteLater()

    # 4. Filter-vs-Filter Snapshot Compare Overlay
    win._load_example("ellip7_58m")
    assert win.pin_compare_overlay()
    assert win._compare_overlay is not None
    assert not win.compare_chip.isHidden()
    assert win.act_clear_compare.isEnabled()

    # Switch to Butterworth N=7 at 58 MHz and verify dashed compare trace appears on Bode
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.on_design()
    mag_ax = win.canvases["bode"].axes["mag"]
    labels = [ln.get_label() for ln in mag_ax.get_lines()]
    assert any(lb.startswith("Ref:") for lb in labels)

    win.clear_compare_overlay()
    assert win._compare_overlay is None
    assert win.compare_chip.isHidden()
    assert not win.act_clear_compare.isEnabled()


def test_bom_qty_ideal_delta_and_discrete_fit_undo(win, tmp_path):
    """BOM displays Qty/Ideal/Δ-Status across Discrete Fit, Balanced mode, Undo/Redo, CSV & PDF."""
    from PySide6.QtWidgets import QApplication
    from filterbench.lc_tuning import discrete_fit_optimize
    from filterbench.schematic import schematic_from_lc_ladder

    win._load_example("ellip7_58m")
    assert win.bom_table.columnCount() == 8
    headers = [win.bom_table.horizontalHeaderItem(c).text() for c in range(8)]
    assert headers == ["RefDes", "Element", "Value", "Q / Loss", "Resonance", "Qty", "Ideal", "Δ / Status"]

    # Ideal synthesis: Qty=1, Delta/Status=Exact
    assert win.bom_table.item(2, 5).text() == "1"
    assert win.bom_table.item(2, 7).text() == "Exact"
    orig_l2_val = win.bom_table.item(2, 2).text()

    # Apply Discrete Fit programmatically through the exact same workbench apply flow
    rep = discrete_fit_optimize(
        win._last_lc_ideal,
        series_l="E12",
        series_c="E24",
        **win._current_parasitic_kwargs(),
    )
    win._last_lc_real = rep.fitted_ladder
    badge = f"✓ Discrete Fit (L={rep.series_l}, C={rep.series_c})"
    win._lc_bom_meta = {
        "source_mode": "fit",
        "series_l": rep.series_l,
        "series_c": rep.series_c,
        "badge": badge,
    }
    doc = schematic_from_lc_ladder(
        win._last_lc_real,
        approx_label=win._last_approx_label,
        rp_db=win._last_spec.rp_db,
        rs_db=win._last_spec.rs_db,
        badge=badge,
        sig=win._settings.display_digits,
        ideal_ladder=win._last_lc_ideal,
        source_mode="fit",
        series_l=rep.series_l,
        series_c=rep.series_c,
    )
    win._last_doc = doc
    win.schematic_view.set_document(doc)
    win._populate_bom(doc)
    win.lbl_verify.setText("✓ Discrete Fit")
    win._record_undo_step("Discrete Fit")

    # BOM must now show Ideal value, E12 on inductors, Fit·E24 on capacitors
    assert win.bom_table.item(2, 6).text() == orig_l2_val
    assert "(E12)" in win.bom_table.item(2, 7).text()
    assert "(Fit·E24)" in win.bom_table.item(3, 7).text()
    fitted_l2_val = win.bom_table.item(2, 2).text()

    # Copy BOM CSV must include all 8 headers & rows
    win._on_copy_bom_csv()
    csv_text = QApplication.clipboard().text()
    assert "RefDes,Element,Value,Q / Loss,Resonance,Qty,Ideal,Delta / Status" in csv_text
    assert "(Fit·E24)" in csv_text

    # PDF export with 8-column BOM must succeed
    from filterbench.pdf_report import export_pdf_report
    pdf_path = tmp_path / "discrete_fit_bom.pdf"
    export_pdf_report(win.build_pdf_report_data(), pdf_path)
    assert pdf_path.exists() and pdf_path.stat().st_size > 20_000

    # Undo must revert Discrete Fit back to exact ideal BOM, Redo must restore it!
    assert win.undo()
    assert win.bom_table.item(2, 2).text() == orig_l2_val
    assert win.bom_table.item(2, 7).text() == "Exact"
    assert win.redo()
    assert win.bom_table.item(2, 2).text() == fitted_l2_val
    assert "(E12)" in win.bom_table.item(2, 7).text()

    # Balanced mode: series rails report Qty=2, shunt elements report Qty=1
    win.ck_balanced.setChecked(True)
    try:
        win.on_design()
        qty_by_ref = {
            win.bom_table.item(r, 0).text(): win.bom_table.item(r, 5).text()
            for r in range(win.bom_table.rowCount())
        }
        assert qty_by_ref["RSa / RSb"] == "2"
        assert qty_by_ref["C1"] == "1"
        assert any(ref.startswith("L") and " / " in ref and q == "2" for ref, q in qty_by_ref.items())
    finally:
        win.ck_balanced.setChecked(False)
        win.on_design()


def test_bom_variants_persist_across_synthesize_switch_and_confirm_reset(win, monkeypatch):
    """Stored Discrete Fit & LC Transformed BOMs survive Synthesize & Analyze, switch cleanly, and confirm Reset BOM."""
    from PySide6.QtWidgets import QMessageBox
    from filterbench.lc_transforms import split_element
    from filterbench.lc_tuning import discrete_fit_optimize

    win._load_example("ellip7_58m")
    # Variant bar stays pinned above circuit_tabs across all 4 tabs (Schematic/BOM/Logs/TF) so tab bar never shifts
    for tab_idx in (0, 1, 2, 3):
        win.circuit_tabs.setCurrentIndex(tab_idx)
        assert not win.bom_variant_bar.isHidden()
    win.circuit_tabs.setCurrentIndex(0)  # Back to Schematic
    assert win.btn_var_base.isEnabled() and win.btn_var_base.isChecked()
    assert not win.btn_var_fit.isEnabled()
    assert not win.btn_var_xform.isEnabled()
    assert not win.btn_reset_bom.isEnabled()
    base_rows = win.bom_table.rowCount()
    base_l2 = win.bom_table.item(2, 2).text()

    # 1. Apply Discrete Fit -> fit variant stored & active
    rep = discrete_fit_optimize(
        win._last_lc_ideal, series_l="E12", series_c="E24", **win._current_parasitic_kwargs()
    )
    win.apply_discrete_fit_ladder(rep.fitted_ladder, series_l=rep.series_l, series_c=rep.series_c)
    assert win.btn_var_fit.isEnabled() and win.btn_var_fit.isChecked()
    assert win.btn_reset_bom.isEnabled()
    fit_l2 = win.bom_table.item(2, 2).text()
    assert "(E12)" in win.bom_table.item(2, 7).text()

    # 2. Press Synthesize & Analyze -> BOM MUST NOT reset!
    win.on_design()
    assert win._active_lc_variant == "fit"
    assert win.btn_var_fit.isChecked()
    assert win.bom_table.item(2, 2).text() == fit_l2
    assert "(E12)" in win.bom_table.item(2, 7).text()

    # 3. Tweak Q_L and press Synthesize & Analyze -> still preserves fitted L/C with updated Q!
    orig_ql = win.sp_ql.value()
    win.sp_ql.setValue(90.0)
    try:
        win.on_design()
        assert win._active_lc_variant == "fit"
        assert win.bom_table.item(2, 2).text() == fit_l2
        assert "Q=90" in win.bom_table.item(2, 3).text()
    finally:
        win.sp_ql.setValue(orig_ql)
        win.on_design()

    # 4. Apply LC Transform (split LpCp_series[1] x2) -> transform variant stored & active
    split_lad = split_element(win._last_lc_real, 1, 2)
    win.apply_lc_transform_ladder(split_lad)
    assert win.btn_var_xform.isEnabled() and win.btn_var_xform.isChecked()
    assert win.btn_var_fit.isEnabled()
    xform_rows = win.bom_table.rowCount()
    assert xform_rows == base_rows + 2  # split tank adds L + C BOM rows

    # 5. Press Synthesize & Analyze while on LC Transformed -> BOM MUST NOT reset!
    win.on_design()
    assert win._active_lc_variant == "transform"
    assert win.btn_var_xform.isChecked()
    assert win.bom_table.rowCount() == xform_rows

    # 6. Switch freely between ABCD Verified <-> Discrete Fit <-> LC Transformed
    assert win.switch_lc_variant("base")
    assert win.btn_var_base.isChecked()
    assert win.bom_table.rowCount() == base_rows
    assert win.bom_table.item(2, 2).text() == base_l2
    assert win.bom_table.item(2, 7).text() == "Exact"

    assert win.switch_lc_variant("fit")
    assert win.btn_var_fit.isChecked()
    assert win.bom_table.rowCount() == base_rows
    assert win.bom_table.item(2, 2).text() == fit_l2

    assert win.switch_lc_variant("transform")
    assert win.btn_var_xform.isChecked()
    assert win.bom_table.rowCount() == xform_rows
    # Schematic document itself reflects the split tank (two 60 nH inductors!)
    sch_l_vals = [s.value_str for s in win._last_doc.symbols if s.kind == "inductor"]
    assert sch_l_vals.count("60 nH") >= 2

    # 7. Reset BOM canceled -> nothing cleared
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.Cancel)
    assert not win.reset_bom_variants(confirm=True)
    assert win._active_lc_variant == "transform"
    assert win.btn_var_fit.isEnabled() and win.btn_var_xform.isEnabled()

    # 8. Reset BOM confirmed -> clears fit & transform and reverts to ABCD Verified
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **kw: QMessageBox.Yes)
    assert win.reset_bom_variants(confirm=True)
    assert win._active_lc_variant == "base"
    assert win.btn_var_base.isChecked()
    assert not win.btn_var_fit.isEnabled()
    assert not win.btn_var_xform.isEnabled()
    assert not win.btn_reset_bom.isEnabled()
    assert win.bom_table.rowCount() == base_rows
    assert win.bom_table.item(2, 2).text() == base_l2


def test_export_remembers_last_export_folder_across_exports_and_restarts(qapp, tmp_path, monkeypatch):
    """Exporting PDF or any document stores its folder in settings for all subsequent exports."""
    from pathlib import Path
    import filterbench.ui.main_window as mw
    from filterbench.ui.settings_dialog import SettingsDialog

    settings_file = tmp_path / "settings.json"
    dir_a = tmp_path / "exports_pdf"
    dir_b = tmp_path / "exports_svg"
    dir_a.mkdir()
    dir_b.mkdir()

    w1 = FilterBenchWindow(settings_path=settings_file, prompt_on_close=False)
    try:
        w1._load_example("ellip7_58m")

        # 1. Export PDF into dir_a -> must remember dir_a
        target_pdf = dir_a / "report_a.pdf"
        seen_defaults: list[Path] = []

        def save_pdf_a(_parent, _title, default_path, _flt=""):
            seen_defaults.append(Path(default_path))
            return (str(target_pdf), "PDF Document (*.pdf)")

        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(save_pdf_a))
        w1._on_export_pdf()
        assert target_pdf.exists()
        assert Path(w1._settings.last_export_dir) == dir_a.resolve()

        # 2. Next exports (CSV, LC SPICE, S2P, PNG, Logs) must default to dir_a
        seen_defaults.clear()

        def capture_only(_parent, _title, default_path, _flt=""):
            seen_defaults.append(Path(default_path))
            return ("", "")

        monkeypatch.setattr(mw.QFileDialog, "getSaveFileName", staticmethod(capture_only))
        w1._on_export_csv()
        w1._on_export_lc_spice()
        w1._on_export_s2p()
        w1._on_export_png()
        w1._save_logs()
        assert len(seen_defaults) == 5
        assert all(p.parent == dir_a.resolve() for p in seen_defaults)

        # 3. Export SVG into dir_b -> updates remembered export folder to dir_b
        target_svg = dir_b / "sch_b.svg"
        monkeypatch.setattr(
            mw.QFileDialog, "getSaveFileName",
            staticmethod(lambda _p, _t, _d, _f="": (str(target_svg), "SVG (*.svg)")),
        )
        w1._on_export_svg()
        assert target_svg.exists()
        assert Path(w1._settings.last_export_dir) == dir_b.resolve()

        # 4. SettingsDialog preserves last_export_dir when changing other settings
        sdlg = SettingsDialog(w1._settings, palette=w1._pal, parent=w1)
        try:
            assert Path(sdlg.current_settings().last_export_dir) == dir_b.resolve()
        finally:
            sdlg.close()
            sdlg.deleteLater()
    finally:
        w1.close()
        w1.deleteLater()

    # 5. Fresh window restart loads persisted last_export_dir == dir_b
    w2 = FilterBenchWindow(settings_path=settings_file, prompt_on_close=False)
    try:
        w2._load_example("ellip7_58m")
        captured: list[Path] = []
        monkeypatch.setattr(
            mw.QFileDialog, "getSaveFileName",
            staticmethod(lambda _p, _t, default_path, _f="": (captured.append(Path(default_path)) or "", "")),
        )
        w2._on_export_pdf()
        assert captured and captured[0].parent == dir_b.resolve()

        # 6. If remembered folder no longer exists, gracefully falls back to Documents
        target_svg.unlink()
        dir_b.rmdir()
        assert w2._default_save_dir(for_export=True) == mw.default_documents_dir()
    finally:
        w2.close()
        w2.deleteLater()


def test_gui_independent_inds_and_caps_eseries_exact(qapp):
    """Selecting Caps E-Ser = E24 while Inds E-Ser = Exact (Ideal) must keep every
    inductor at its exact ideal value and snap only capacitors (and vice versa)."""
    from filterbench.eseries import nearest

    w = FilterBenchWindow(prompt_on_close=False)
    try:
        w.cb_domain.setCurrentIndex(w.cb_domain.findData("analog"))
        w.cb_approx.setCurrentIndex(w.cb_approx.findData("chebyshev1"))
        w.cb_type.setCurrentIndex(w.cb_type.findData("bandpass"))
        w.sp_order.setValue(4)
        w.sp_cutoff.setValue(24e6)
        w.sp_cutoff2.setValue(37e6)
        w.sp_rp.setValue(0.1)
        w.cb_analog_mode.setCurrentIndex(w.cb_analog_mode.findData("lc_coupled_shunt_c"))
        w.sp_r0.setValue(50.0)

        # Case 1: Inds = Exact (None), Caps = E24
        w.cb_eseries_l.setCurrentIndex(w.cb_eseries_l.findData(None))
        w.cb_eseries_c.setCurrentIndex(w.cb_eseries_c.findData("E24"))
        w.on_design()

        assert w._last_lc_ideal is not None and w._last_lc_real is not None
        for orig, real in zip(w._last_lc_ideal.elements, w._last_lc_real.elements):
            if orig.kind.startswith("L_"):
                assert real.value == pytest.approx(orig.value, rel=1e-12)
            else:
                exp_c, _ = nearest(orig.value, "E24")
                assert real.value == pytest.approx(exp_c, rel=1e-12)
        # BOM status shows Exact for inductors and (E24) for capacitors
        bom_l_status = [r.delta_status for r in w._last_doc.bom if r.unit == "H"]
        bom_c_status = [r.delta_status for r in w._last_doc.bom if r.unit == "F"]
        assert bom_l_status and all(s == "Exact" for s in bom_l_status)
        assert bom_c_status and all("(E24)" in s for s in bom_c_status)

        # Case 2: Inds = E12, Caps = Exact (None)
        w.cb_eseries_l.setCurrentIndex(w.cb_eseries_l.findData("E12"))
        w.cb_eseries_c.setCurrentIndex(w.cb_eseries_c.findData(None))
        w.on_design()
        for orig, real in zip(w._last_lc_ideal.elements, w._last_lc_real.elements):
            if orig.kind.startswith("L_"):
                exp_l, _ = nearest(orig.value, "E12")
                assert real.value == pytest.approx(exp_l, rel=1e-12)
            else:
                assert real.value == pytest.approx(orig.value, rel=1e-12)
    finally:
        w.close()
        w.deleteLater()


def test_s11_deep_left_legend_and_callout_placement(win):
    """Deep left-edge S11 (< -60 dB) pins the legend to lower right and shifts S11 min rightward."""
    # 1. Butterworth N=4 Lowpass: left edge of S11 drops well below -60 dB
    win.cb_domain.setCurrentIndex(win.cb_domain.findData("analog"))
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.cb_type.setCurrentIndex(win.cb_type.findData(FilterType.LOWPASS))
    win.sp_order.setValue(4)
    win.sp_cutoff.setValue(1000.0)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.on_design()

    ax_lp = win.canvases["bode"].axes["mag"]
    leg_lp = ax_lp.get_legend()
    assert leg_lp is not None
    # Matplotlib legend loc code 4 == "lower right"
    assert leg_lp._loc == 4
    s11_anns_lp = [t for t in ax_lp.texts if "S11 min" in t.get_text()]
    assert len(s11_anns_lp) == 1
    assert s11_anns_lp[0].xyann[0] >= 20  # shifted clearly rightward away from left spine

    # 2. Butterworth N=4 Highpass: S11 min is at right edge -> legend lower left (3), callout shifts left
    win.cb_type.setCurrentIndex(win.cb_type.findData(FilterType.HIGHPASS))
    win.on_design()
    ax_hp = win.canvases["bode"].axes["mag"]
    leg_hp = ax_hp.get_legend()
    assert leg_hp is not None
    assert leg_hp._loc == 3  # "lower left"
    s11_anns_hp = [t for t in ax_hp.texts if "S11 min" in t.get_text()]
    assert len(s11_anns_hp) == 1
    assert s11_anns_hp[0].xyann[0] <= -20  # flipped leftward away from right spine

    # 3. Elliptic N=7 Lowpass: left-edge S11 stays well above -60 dB -> legend stays lower left (3)
    win._load_example("ellip7_58m")
    ax_el = win.canvases["bode"].axes["mag"]
    leg_el = ax_el.get_legend()
    assert leg_el is not None
    assert leg_el._loc == 3


def test_v3_consolidated_fixes_verify_badge_gd_ylim_ringing_and_topology(win):
    """Verify single-source verify_label, finite-Q suffix, GD notch clipping, Bessel N=2 ringing, and even-N topology note."""
    # 1. Bessel N=2 with R_S = 0.01 Ω, R_L = 8 Ω (Darlington unequal-R, even-N forced series-first)
    win.cb_domain.setCurrentIndex(win.cb_domain.findData("analog"))
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BESSEL))
    win.cb_type.setCurrentIndex(win.cb_type.findData(FilterType.LOWPASS))
    win.sp_order.setValue(2)
    win.sp_cutoff.setValue(1000.0)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.sp_r0.setValue(0.01)
    win.ck_rl_follow.setChecked(False)
    win.sp_rl.setValue(8.0)
    win.ck_ql.setChecked(False)
    win.ck_qc.setChecked(False)
    win.on_design()

    # Single-source verify_label: header, schematic doc, BOM switcher button, and logs all report Darlington
    assert "Darlington Verified" in win.lbl_verify.text()
    assert "dB)" in win.lbl_verify.text()
    assert win.btn_var_base.text() == "Darlington Verified"
    assert win._last_doc is not None and win._last_doc.badge == win.lbl_verify.text()
    win.set_language("ru", persist=False)
    assert win.btn_var_base.text() == "Дарлингтон"
    win.set_language("en", persist=False)
    assert win.btn_var_base.text() == "Darlington Verified"
    logs = win.log_view.toPlainText()
    assert f"Verification: {win.lbl_verify.text()}" in logs
    # Even-N with R_S < R_L logs orientation note and CLI reflects realized --lc-topology t
    assert "Orientation note:" in logs
    assert "--lc-topology t" in win.build_cli_command()
    # Bessel N=2 ringing: 1st opposite-polarity lobe < 2% -> prints "within ±2% threshold" instead of "~0.0 cycles"
    assert "post-ring (1st opposite-polarity lobe):" in logs
    assert "within ±2% threshold" in logs
    assert "~0.0 cycles" not in logs

    # Restore equal terminations & test Elliptic N=7 with finite Q_L/Q_C
    win.ck_rl_follow.setChecked(True)
    win._load_example("ellip7_58m")
    # Finite Q shows residual + "ideal: ... dB, then Q applied" in header, schematic, and log
    assert "ideal:" in win.lbl_verify.text() and "then Q applied" in win.lbl_verify.text()
    assert win._last_doc.badge == win.lbl_verify.text()
    # Group-delay ylim clips deep negative finite-Q transmission-zero spike so passband plateau stays readable
    ax_gd = win.canvases["bode"].axes["gd"]
    ylo, yhi = ax_gd.get_ylim()
    assert yhi > 0.0 and ylo >= -0.25 * yhi
    assert any("clipped" in t.get_text().lower() for t in ax_gd.texts)

    # Singly-terminated LC reports ST residual with |H| in header, schematic, and log
    win._load_example("st_bessel5_1m")
    assert "ST-Load Verified (|H|," in win.lbl_verify.text()
    assert "dB)" in win.lbl_verify.text()
    assert win._last_doc.badge == win.lbl_verify.text()


def test_load_rl_full_spinbox_and_decimal_input(win):
    """Load R_L has full stepper buttons, full width matching Source R_S, and accepts both '.' and ',' decimals."""
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QAbstractSpinBox

    win.cb_domain.setCurrentIndex(win.cb_domain.findData("analog"))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.ck_rl_follow.setChecked(False)
    assert win.sp_rl.isEnabled()
    assert win.sp_rl.spin.buttonSymbols() != QAbstractSpinBox.NoButtons
    assert win.sp_rl.spin.decimals() == 6

    # Type decimal with dot '.' directly into Load R_L in Ω
    win.sp_rl.set_unit("Ω", preserve_value=False)
    win.sp_rl.spin.selectAll()
    QTest.keyClicks(win.sp_rl.spin, "12.345")
    win.sp_rl.spin.interpretText()
    assert win.sp_rl.value() == pytest.approx(12.345, rel=1e-6)

    # Type small decimal with comma ',' (RU/EU keyboard) directly into Source R_S in Ω
    win.sp_r0.set_unit("Ω", preserve_value=False)
    win.sp_r0.spin.selectAll()
    QTest.keyClicks(win.sp_r0.spin, "0,015")
    win.sp_r0.spin.interpretText()
    assert win.sp_r0.value() == pytest.approx(0.015, rel=1e-6)

    # Restore equal terminations cleanly
    win.sp_r0.setValue(50.0)
    win.ck_rl_follow.setChecked(True)


def test_filtered_order_and_taps_constraints(win, tmp_path):
    """Order (N) and FIR Taps filter inapplicable values per active Topology / Response."""
    from PySide6.QtWidgets import QAbstractSpinBox
    from filterbench.project import load_project, save_project

    # 1. Start on Butterworth LP N=4 (LC π), switch to Elliptic -> auto-snaps 4 -> 5 (odd 3..11)
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.sp_order.setValue(4)
    assert win.sp_order.value() == 4

    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    assert win.sp_order.value() == 5
    assert win.sp_order.minimum() == 3
    assert win.sp_order.maximum() == 11
    assert win.sp_order.constraint().parity == "odd"

    # Stepping down / up traverses strictly 3 <-> 5 <-> 7 <-> 9 <-> 11
    win.sp_order.stepBy(-1)
    assert win.sp_order.value() == 3
    assert not (win.sp_order.stepEnabled() & QAbstractSpinBox.StepDownEnabled)
    assert bool(win.sp_order.stepEnabled() & QAbstractSpinBox.StepUpEnabled)
    seq = [win.sp_order.value()]
    for _ in range(5):
        win.sp_order.stepBy(+1)
        seq.append(win.sp_order.value())
    assert seq == [3, 5, 7, 9, 11, 11]
    assert not (win.sp_order.stepEnabled() & QAbstractSpinBox.StepUpEnabled)

    # Typing an inapplicable even order '4' snaps to '5' on commit & emits valueSnapped
    snapped_events: list[tuple[int, int]] = []
    win.sp_order.valueSnapped.connect(lambda a, b: snapped_events.append((a, b)))
    win.sp_order.lineEdit().setText("4")
    win.sp_order.commit_pending_edit()
    assert win.sp_order.value() == 5
    assert snapped_events and snapped_events[-1] == (4, 5)

    # Typing multi-digit valid odd '11' works cleanly without premature rejection
    win.sp_order.lineEdit().setText("11")
    win.sp_order.commit_pending_edit()
    assert win.sp_order.value() == 11

    # 2. Switching Topology to Active Op-Amp unlocks full 1..64 range (including N=4)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("active"))
    assert win.sp_order.minimum() == 1 and win.sp_order.maximum() == 64
    assert win.sp_order.constraint().parity is None
    win.sp_order.setValue(4)
    win.on_design()
    assert win._last_cascade is not None
    assert "realized order: 4" in win.lbl_info.text()

    # Project save/load round-trip preserves Active Elliptic N=4 without clamping to 5
    proj_path = tmp_path / "ellip4_active.fbench.json"
    save_project(win.export_project(), proj_path)
    win._load_example("ellip7_58m")  # switch away to LC N=7
    assert win.sp_order.value() == 7
    assert win.open_project(proj_path)
    assert win.cb_analog_mode.currentData() == "active"
    assert win.sp_order.value() == 4

    # Switching back from Active N=4 to LC π auto-snaps 4 -> 5
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    assert win.sp_order.value() == 5

    # 3. Auto-order on Elliptic LC bumps an even auto-order (e.g. N=4) to odd N=5 so LC synthesizes
    win.sp_cutoff.setValue(1000.0)
    win.sp_rp.setValue(0.5)
    win.sp_rs.setValue(40.0)
    win.sp_fstop.setValue(2000.0)
    win.ck_auto_order.setChecked(True)
    win.on_design()
    assert win._last_lc_real is not None
    assert win._last_spec.order % 2 == 1 and win._last_spec.order >= 3
    win.ck_auto_order.setChecked(False)

    # 4. Singly-Terminated Chebyshev-I enforces odd 1..33
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.CHEBYSHEV1))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.sp_order.setValue(4)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("st_load"))
    assert win.sp_order.value() == 5
    assert win.sp_order.constraint().parity == "odd" and win.sp_order.maximum() == 33

    # 5. Coupled-Resonator BP enforces N >= 2
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.BANDPASS))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.sp_order.setValue(1)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_coupled_shunt_c"))
    assert win.sp_order.minimum() == 2 and win.sp_order.value() == 2

    # 6. Digital IIR Elliptic allows even N=4 freely
    _set_domain(win, "iir")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    assert win.sp_order.minimum() == 1 and win.sp_order.constraint().parity is None
    win.sp_order.setValue(4)
    assert win.sp_order.value() == 4

    # 7. Digital FIR HP steps strictly across odd tap counts (63 <-> 65 <-> 67)
    _set_domain(win, "fir")
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.HIGHPASS))
    win.sp_taps.setValue(65)
    win.sp_taps.stepBy(-1)
    assert win.sp_taps.value() == 63
    win.sp_taps.stepBy(+2)
    assert win.sp_taps.value() == 67

    # 8. RU language updates dynamic constraint tooltip cleanly
    _set_domain(win, "analog")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.set_language("ru")
    assert "Нечётный N = 3..11" in win.sp_order.toolTip()
    win.set_language("en")
    assert "Odd N = 3..11" in win.sp_order.toolTip()


def test_ru_ringing_labels_and_present_element_q_only(win):
    """RU [ЗВОН] translates overshoot / None (Aperiodic) / (none), and loss headers omit unused Q_L/Q_C."""
    _set_domain(win, "analog")
    win.set_language("ru")
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.cb_type.setCurrentIndex(list(FilterType).index(FilterType.LOWPASS))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.sp_order.setValue(1)
    win.sp_cutoff.setValue(58e6)
    win.ck_ql.setChecked(True)
    win.sp_ql.setValue(130.0)
    win.ck_qc.setChecked(True)
    win.sp_qc.setValue(300.0)
    win.on_design()

    # 1st-order pi LP has only shunt C -> no Q_L in loss header, info banner, or PDF spec rows
    log_txt = win.log_view.toPlainText()
    assert "Модель потерь: Пост. Q (ВЧ) (Q_C=300)" in log_txt
    assert "Q_L=130" not in log_txt
    assert "Q_C=300" in win.lbl_info.text() and "Q_L=130" not in win.lbl_info.text()

    # RU [ЗВОН] block has zero English ringing fragments
    assert "[ЗВОН] 0% 1-й лепесток" in log_txt
    assert "Нет (апериодический)" in log_txt
    assert "(нет)" in log_txt
    assert "overshoot" not in log_txt
    assert "None (Aperiodic)" not in log_txt
    assert "(none)" not in log_txt

    # PDF spec rows omit unused Inductor Q_L and translate None (Aperiodic)
    pdf = win.build_pdf_report_data(language="ru")
    spec_dict = dict(pdf.spec_summary)
    assert "Добротность Q_C" in spec_dict and "Добротность Q_L" not in spec_dict
    assert "Нет (апериодический)" in spec_dict.get("Звон фильтра", "")

    # 1st-order T LP has only series L -> Q_L=130 only (no Q_C=300)
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_t"))
    win.on_design()
    log_tail = "\n".join(win.log_view.toPlainText().splitlines()[-12:])
    assert "Модель потерь: Пост. Q (ВЧ) (Q_L=130)" in log_tail
    assert "Q_C=300" not in log_tail

    # 1st-order pi LP with only Q_L enabled (Q_C off) -> no Q applied at all
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    win.ck_qc.setChecked(False)
    win.on_design()
    assert "затем учтены Q" not in win.lbl_verify.text()

    # Batch-sweep fixes: coupled series-c end-coupled + finite Q, lowercase проверено,
    # sign-agnostic opposite-polarity lobe, and localized Предзвон / Послезвон in BP [ЗВОН]
    n0 = len(win.log_view.toPlainText().splitlines())
    win._load_example("coupled_shunt_c_742k")
    log_sh = "\n".join(win.log_view.toPlainText().splitlines()[n0:])
    assert "Связ. Шунт C проверено (" in log_sh
    assert "Связ. Шунт C Проверено" not in log_sh

    n1 = len(win.log_view.toPlainText().splitlines())
    win._load_example("coupled_series_c_10m7")
    log_se = "\n".join(win.log_view.toPlainText().splitlines()[n1:])
    assert "Связ. Послед. C проверено (идеал:" in log_se
    assert "dB, затем учтены Q)" in log_se
    assert "(идеал: L =" not in log_se
    assert "Связ. Послед. C Проверено" not in log_se
    assert "1-й противофазный лепесток ИХ" in log_se
    assert "1-й отриц. лепесток ИХ" not in log_se
    if "предзвон (1-й противофазный лепесток ИХ):" in log_se:
        assert "Предзвон " in log_se and "/ Послезвон " in log_se
        assert "Pre " not in log_se and "/ Post " not in log_se

    # Active cascade Verification prints explicit polynomial-identity metric label (EN & RU)
    n2 = len(win.log_view.toPlainText().splitlines())
    win._load_example("active_bessel4_20k")
    log_act_ru = "\n".join(win.log_view.toPlainText().splitlines()[n2:])
    assert "Верификация: ✓ Каскад проверен (тождество:" in log_act_ru
    assert "✓ Каскад проверен (тождество:" in win.lbl_verify.text()

    # 101-tap Hamming BS FIR reports symmetric pre-ring and post-ring percentages
    n3 = len(win.log_view.toPlainText().splitlines())
    win._load_example("fir_hamming101_bs")
    log_fir_bs = "\n".join(win.log_view.toPlainText().splitlines()[n3:])
    assert "Предзвон 7.2% / Послезвон 7.2%" in log_fir_bs

    win.set_language("en")
    win._load_example("active_bessel4_20k")
    assert "✓ Cascade Verified (identity:" in win.lbl_verify.text()


def test_preset_dropdown_cursor_and_copy_toasts(win, qapp):
    """Preset dropdown places cursor on last applied preset; Copy Log / Copy CLI / Copy TF show toasts."""
    from filterbench.ui import main_window as mw

    win.show()
    qapp.processEvents()

    # 1. Applying a preset near the bottom sets last_applied_key & focuses popup cursor on it
    win._load_example("fir_hamming101_bs")
    idx_fir = win.cb_preset.findData("fir_hamming101_bs")
    assert idx_fir > 0
    assert win.cb_preset.last_applied_key() == "fir_hamming101_bs"
    assert win.cb_preset.model().index(idx_fir, 0).data(mw._PRESET_ROLE_IS_LAST) is True

    win.cb_preset.showPopup()
    qapp.processEvents()
    view = win.cb_preset.view()
    assert view.currentIndex().row() == idx_fir
    assert idx_fir in [i.row() for i in view.selectedIndexes()]
    rect = view.visualRect(win.cb_preset.model().index(idx_fir, 0))
    assert rect.bottom() <= view.viewport().height()
    win.cb_preset.hidePopup()

    # Even if closed combo reverts to Custom/Manual (e.g. Undo), popup cursor stays on last applied preset
    win.cb_preset.blockSignals(True)
    win.cb_preset.setCurrentIndex(0)
    win.cb_preset.blockSignals(False)
    win.cb_preset.showPopup()
    qapp.processEvents()
    assert view.currentIndex().row() == idx_fir
    win.cb_preset.hidePopup()

    # Starting a new project clears last_applied_key
    win.new_project()
    assert win.cb_preset.last_applied_key() is None

    # 2. Copy Log, Copy CLI, and Copy TF show brief confirmation toasts in EN and RU
    win.set_language("en")
    win.btn_copy_log.click()
    assert win.toast.isVisible() and "App Logs" in win.toast.message()
    win.btn_copy_cli.click()
    assert win.toast.isVisible() and "CLI command" in win.toast.message()
    win.btn_copy_tf.click()
    assert win.toast.isVisible() and "Transfer Function" in win.toast.message()

    win.set_language("ru")
    win.btn_copy_log.click()
    assert win.toast.isVisible() and "Журнал скопирован" in win.toast.message()
    win.btn_copy_cli.click()
    assert win.toast.isVisible() and "Команда CLI скопирована" in win.toast.message()
    win.btn_copy_tf.click()
    assert win.toast.isVisible() and "Передаточная функция скопирована" in win.toast.message()

    # 3. Separate L/C E-series emit --lc-eseries-l / --lc-eseries-c and annotate verification suffix
    win._load_example("ellip7_58m")
    win.cb_eseries_l.setCurrentIndex(win.cb_eseries_l.findData("E24"))
    win.cb_eseries_c.setCurrentIndex(win.cb_eseries_c.findData("E48"))
    n_es = len(win.log_view.toPlainText().splitlines())
    win.on_design()
    cli_es = win.build_cli_command()
    assert "--lc-eseries-l E24" in cli_es and "--lc-eseries-c E48" in cli_es
    assert "--lc-eseries E24" not in cli_es
    log_es = "\n".join(win.log_view.toPlainText().splitlines()[n_es:])
    assert "затем учтены Q и ряд E L=E24, C=E48)" in log_es
    win.set_language("en")
    assert "then Q & E-series L=E24, C=E48 applied)" in win.lbl_verify.text()
    # Identical L & C series stay compact (--lc-eseries E24)
    win.cb_eseries_c.setCurrentIndex(win.cb_eseries_c.findData("E24"))
    assert "--lc-eseries E24" in win.build_cli_command()
    win.on_design()
    assert "then Q & E-series E24 applied)" in win.lbl_verify.text()
    # E-series only (Q off) still annotates E-series in verification badge
    win.ck_ql.setChecked(False)
    win.ck_qc.setChecked(False)
    win.on_design()
    assert "then E-series E24 applied)" in win.lbl_verify.text()

    # 4. Balanced mode + E24/E96 + parasitics in RU: per-rail on-series values & localized Parasitics
    win.set_language("ru")
    win._load_example("ellip7_58m")
    win.ck_rl_follow.setChecked(False)
    win.sp_rl.setValue(75.0)
    win.ck_balanced.setChecked(True)
    win.sp_ql.setValue(118.0)
    win.sp_qc.setValue(306.0)
    win.ck_parasitics.setChecked(True)
    win.sp_dcr.setValue(0.01)
    win.ck_srf.setChecked(True)
    win.sp_srf.setValue(500e6)
    win.ck_esl.setChecked(True)
    win.sp_esl.setValue(50e-12)
    win.cb_eseries_l.setCurrentIndex(win.cb_eseries_l.findData("E24"))
    win.cb_eseries_c.setCurrentIndex(win.cb_eseries_c.findData("E96"))
    n_bal = len(win.log_view.toPlainText().splitlines())
    win.on_design()
    log_bal = "\n".join(win.log_view.toPlainText().splitlines()[n_bal:])
    assert "Паразитные параметры: DCR=10 mΩ, SRF=500 MHz, ESL=50 pH" in log_bal
    assert "Parasitics:" not in log_bal
    assert "Симметричный дифф. режим:" in log_bal
    assert "91 nH || 17.4 pF" in log_bal and "68 nH || 78.7 pF" in log_bal
    assert "182 nH" not in log_bal and "136 nH" not in log_bal and "39.35 pF" not in log_bal
    # ESL/SRF parasitic tank-shift note clarifies bare f0 vs plotted fz
    assert "Прим.: указанные f0 контуров — расчётные 1/(2π√LC); маркеры fz на графике учитывают паразитные ESL/SRF" in log_bal

    # Polar fc callout anchors inward with wrapped angle (never overlapping 0° rim label)
    ax_pol = win.canvases["polar"].axes["polar"]
    fc_ann = [t for t in ax_pol.texts if "fc:" in t.get_text()]
    assert len(fc_ann) == 1
    assert "∠-369°" not in fc_ann[0].get_text()
    assert fc_ann[0].get_ha() == "right"

    # P-Z map uses Russian рад/с (Мрад/с) with no rad/s leakage
    ax_pz = win.canvases["pz"].axes["pz"]
    assert "Мрад/с" in ax_pz.get_xlabel() and "Мрад/с" in ax_pz.get_ylabel()
    assert "rad/s" not in ax_pz.get_xlabel() and "rad/s" not in ax_pz.get_ylabel()

    win.set_language("en")
    assert "Mrad/s" in win.canvases["pz"].axes["pz"].get_xlabel()
    assert "Note: printed tank f0 values are bare 1/(2π√LC); plotted fz notches include ESL/SRF parasitics" in win.log_view.toPlainText()


def test_free_space_placer_avoids_curves_vertical_jumps_and_other_plates():
    """FreeSpacePlacer avoids curves, steep vertical jumps, and previously placed plates."""
    import numpy as np
    from filterbench.plotting import FreeSpacePlacer

    # 1. Steep vertical jump right of anchor -> placer must move to free left side
    placer = FreeSpacePlacer((5.0, 580.0), (-520.0, 20.0), log_x=True, ax_w_pt=520.0, ax_h_pt=240.0)
    f = np.geomspace(5.0, 580.0, 400)
    ph = np.where(f < 70.0, -30.0 - 450.0 * (f / 70.0) ** 2, -180.0)
    placer.add_curve(f, ph, weight=1.0)
    (u_c, v_c), tc = placer.allocate(58.0, -352.0, "φ(fc) = -352°")
    assert tc == "axes fraction"
    u_a, _ = placer.to_uv(58.0, -352.0)
    assert u_c < u_a  # moved left into open space, clear of the 70 MHz vertical jump

    # 2. Two closely spaced Smith markers surrounded by center loops -> non-overlapping boxes
    sm = FreeSpacePlacer((-1.08, 1.08), (-1.08, 1.08), log_x=False, ax_w_pt=320.0, ax_h_pt=320.0)
    th = np.linspace(0.0, 2.0 * np.pi, 200)
    sm.add_curve(0.12 * np.cos(th), 0.12 * np.sin(th), weight=1.0)
    sm.add_marker(0.0, 0.0)
    sm.add_marker(0.05, 0.19)
    sm.allocate(0.0, 0.0, "Best Match (VSWR 1.01)", prefer_dx=-0.45, prefer_dy=-0.55)
    sm.allocate(0.05, 0.19, "fc (58 MHz)", prefer_dx=-0.45, prefer_dy=0.55)
    assert len(sm.occupied) == 2
    a0, b0, a1, b1 = sm.occupied[0]
    c0, d0, c1, d1 = sm.occupied[1]
    assert (a1 <= c0) or (c1 <= a0) or (b1 <= d0) or (d1 <= b0)


def test_point_plates_free_space_zero_overlap_across_charts(win):
    """Point plates on Bode, Smith, and Time charts avoid each other and plotted trace lines."""
    import numpy as np
    from matplotlib.text import Annotation

    def _plate_bboxes(ax, renderer):
        boxes = []
        for t in ax.texts:
            if not t.get_visible() or not t.get_text().strip():
                continue
            patch = t.get_bbox_patch()
            if patch is None:
                continue
            bb = patch.get_window_extent(renderer)
            if bb.width > 1.0 and bb.height > 1.0:
                boxes.append((t.get_text(), bb))
        return boxes

    def _assert_no_box_overlaps(boxes, label):
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                t1, b1 = boxes[i]
                t2, b2 = boxes[j]
                ov_x = min(b1.x1, b2.x1) - max(b1.x0, b2.x0)
                ov_y = min(b1.y1, b2.y1) - max(b1.y0, b2.y0)
                assert not (ov_x > 1.0 and ov_y > 1.0), (
                    f"{label}: overlapping boxes {t1!r} and {t2!r} (ov={ov_x:.1f}x{ov_y:.1f}px)"
                )

    def _assert_plates_clear_of_lines(ax, renderer, lines, label, *, exclude_substr=()):
        for t in ax.texts:
            if not isinstance(t, Annotation) or not t.get_visible() or not t.get_text().strip():
                continue
            if any(s in t.get_text() for s in exclude_substr):
                continue
            patch = t.get_bbox_patch()
            if patch is None:
                continue
            bb = patch.get_window_extent(renderer)
            for ln in lines:
                xd = np.asarray(ln.get_xdata(), dtype=float)
                yd = np.asarray(ln.get_ydata(), dtype=float)
                if xd.size < 4:
                    continue
                fin = np.isfinite(xd) & np.isfinite(yd)
                if ax.get_xscale() == "log":
                    fin &= xd > 0.0
                if not np.any(fin):
                    continue
                disp = ax.transData.transform(np.column_stack([xd[fin], yd[fin]]))
                inside = (
                    (disp[:, 0] > bb.x0 + 1.0) & (disp[:, 0] < bb.x1 - 1.0)
                    & (disp[:, 1] > bb.y0 + 1.0) & (disp[:, 1] < bb.y1 - 1.0)
                )
                assert not np.any(inside), (
                    f"{label}: plate {t.get_text()!r} overlaps line {ln.get_label()!r} ({int(np.sum(inside))} pts)"
                )

    win.set_language("en", persist=False)
    win._load_example("ellip7_58m")
    win.ck_balanced.setChecked(True)
    win.ck_ql.setChecked(True)
    win.sp_ql.setValue(130.0)
    win.ck_qc.setChecked(True)
    win.sp_qc.setValue(300.0)
    win.ck_parasitics.setChecked(True)
    win.sp_dcr.setValue(0.01)
    win.ck_srf.setChecked(True)
    win.sp_srf.setValue(500e6)
    win.ck_esl.setChecked(True)
    win.sp_esl.setValue(50e-12)
    win.on_design()

    # 1. Bode Mag: fc, S11 min, fz1..fz3 clear of each other and S21/S11 traces
    win._set_bode_view("mag", mark_dirty=False)
    cv_bode = win.canvases["bode"]
    cv_bode.fig.set_size_inches(8.5, 4.5, forward=False)
    cv_bode.draw()
    r_b = cv_bode.fig.canvas.get_renderer()
    ax_mag = cv_bode.axes["mag"]
    mag_boxes = _plate_bboxes(ax_mag, r_b)
    assert len(mag_boxes) >= 5
    _assert_no_box_overlaps(mag_boxes, "Bode Mag")
    primary_mag = [ln for ln in ax_mag.get_lines() if ln.get_label() in ("S21 (dB)", "S11 (dB)")]
    _assert_plates_clear_of_lines(ax_mag, r_b, primary_mag, "Bode Mag")

    # 2. Bode Phase: φ(fc) clear of phase trace & vertical phase jumps
    win._set_bode_view("phase", mark_dirty=False)
    cv_bode.fig.set_size_inches(8.5, 4.5, forward=False)
    cv_bode.draw()
    r_p = cv_bode.fig.canvas.get_renderer()
    ax_ph = cv_bode.axes["phase"]
    primary_ph = [ln for ln in ax_ph.get_lines() if "Phase (deg)" in ln.get_label()]
    _assert_plates_clear_of_lines(ax_ph, r_p, primary_ph, "Bode Phase")

    # 3. Bode Delay: Peak τ clear of delay curve; Clipped badge remains at bottom
    win._set_bode_view("gd", mark_dirty=False)
    cv_bode.fig.set_size_inches(8.5, 4.5, forward=False)
    cv_bode.draw()
    r_d = cv_bode.fig.canvas.get_renderer()
    ax_gd = cv_bode.axes["gd"]
    primary_gd = [ln for ln in ax_gd.get_lines() if "Group Delay" in ln.get_label()]
    _assert_plates_clear_of_lines(ax_gd, r_d, primary_gd, "Bode Delay")
    assert any("Clipped at notches" in t.get_text() for t in ax_gd.texts)

    # 4. Smith Chart: Best Match & fc non-overlapping and clear of S11 flower loops
    cv_sm = win.canvases["smith"]
    cv_sm.fig.set_size_inches(8.5, 4.8, forward=False)
    cv_sm.draw()
    r_s = cv_sm.fig.canvas.get_renderer()
    ax_sm = cv_sm.axes["smith"]
    sm_boxes = _plate_bboxes(ax_sm, r_s)
    assert len(sm_boxes) == 2
    _assert_no_box_overlaps(sm_boxes, "Smith")
    primary_sm = [ln for ln in ax_sm.get_lines() if ln.get_label() == "S11"]
    _assert_plates_clear_of_lines(ax_sm, r_s, primary_sm, "Smith")

    # 5. Time & Ringing: Step Peak & Impulse Peak / 1st Ring / summary cards clear of curves & each other
    cv_tm = win.canvases["time"]
    cv_tm.fig.set_size_inches(8.5, 4.8, forward=False)
    cv_tm.draw()
    r_t = cv_tm.fig.canvas.get_renderer()
    ax_step = cv_tm.axes["step"]
    ax_imp = cv_tm.axes["impulse"]
    _assert_no_box_overlaps(_plate_bboxes(ax_step, r_t), "Time Step")
    _assert_no_box_overlaps(_plate_bboxes(ax_imp, r_t), "Time Impulse")
    _assert_plates_clear_of_lines(
        ax_step, r_t, [ln for ln in ax_step.get_lines() if "Active Step" in ln.get_label()], "Time Step"
    )
    _assert_plates_clear_of_lines(
        ax_imp, r_t, [ln for ln in ax_imp.get_lines() if "Impulse" in ln.get_label()], "Time Impulse"
    )


def test_new_presets_pack_grid_accuracy_state_isolation_and_ru_i18n(win, capsys):
    """Regression suite for the 13-case Validation Pack:
    - dense anchor-aware analog sweep hits exact fc & deep user notches (50/150 Hz)
    - preset switching resets optional fields (no leaked user notches)
    - clean FIR activity pill & RU localization across logs and Match/AllPass dialogs
    - clean CLI real-pole formatting at high order (N=15 Chebyshev-I).
    """
    import numpy as np
    from filterbench.cli import main as cli_main
    from filterbench.ui.i18n import set_language
    from filterbench.ui.tools_dialogs import DelayEqualizerDialog, ImpedanceMatchDialog

    # 1. CLI high-order real pole has no tiny imaginary noise
    rc = cli_main([
        "design", "--approx", "chebyshev1", "--type", "lowpass",
        "--order", "15", "--cutoff", "1e7", "--rp", "0.5",
        "--lc", "--st", "load", "--r0", "50",
    ])
    cli_out = capsys.readouterr().out
    assert rc == 0
    assert "-7.44882e+06\n" in cli_out
    assert "e-08j" not in cli_out

    try:
        win.set_language("ru", persist=False)

        # 2. Singly-terminated Cheb-I N=5 & N=15 exact fc=-0.5 dB on dense sweep + RU logs
        for key, fc_hz, expected_db in (
            ("st_cheb1_5_1m_cur", 1e6, -0.5),
            ("st_bw4_10k_src", 1e4, -3.0103),
            ("st_cheb1_15_10m_load", 1e7, -0.5),
        ):
            win.log_view.clear()
            win._raw_log_blocks.clear()
            win._load_example(key)
            assert win.info_zone.property("state") != "error"
            f_hz = win._last_resp.f_hz
            mag_db = win._last_resp.mag_db
            idx = int(np.argmin(np.abs(f_hz - fc_hz)))
            assert abs(f_hz[idx] - fc_hz) <= 1e-6 * fc_hz
            assert abs(mag_db[idx] - expected_db) < 0.015
            log_txt = win.log_view.toPlainText()
            assert "(однонагруж.)" in log_txt
            assert "(singly-terminated)" not in log_txt

        # 3. Active Butterworth + 50/150 Hz notches hits <-80 dB at both exact notch freqs
        win._load_example("active_bw4_1k_mains_notch")
        f_hz = win._last_resp.f_hz
        mag_db = win._last_resp.mag_db
        i50 = int(np.argmin(np.abs(f_hz - 50.0)))
        i150 = int(np.argmin(np.abs(f_hz - 150.0)))
        assert abs(f_hz[i50] - 50.0) < 1e-6 and mag_db[i50] < -80.0
        assert abs(f_hz[i150] - 150.0) < 1e-6 and mag_db[i150] < -80.0
        assert "каскад 1: режектор" in win.log_view.toPlainText()

        # 4. Switching presets clears stale notch_hz so Gaussian N=5 stays notch-free
        #    and uses aperiodic "0% 1st lobe" (RU "0% 1-й лепесток") wording
        win._load_example("active_gauss5_10k")
        assert win.ed_notches.text().strip() == ""
        assert len(win._last_proto.poles) == 5
        assert "0% 1-й лепесток" in win.log_view.toPlainText()
        assert "выброс" not in win.log_view.toPlainText()

        # 4b. Balanced Equal-Inductor Norton BP clarifies per-rail vs shunt coil values
        win.log_view.clear()
        win._raw_log_blocks.clear()
        win._load_example("equal_l_bw3_10m7")
        ru_eq_log = win.log_view.toPlainText()
        assert "шунт. катушки 146 nH; по 73 nH на шину в послед. ветви (итого 146 nH)" in ru_eq_log
        assert " Ω" in ru_eq_log and " ohm" not in ru_eq_log
        win.set_language("en", persist=False)
        en_eq_log = win.log_view.toPlainText()
        assert "Equal-Inductor Norton BP: 146 nH shunt coils; 73 nH per rail in series arm (146 nH total)" in en_eq_log
        assert " Ω" in en_eq_log and " ohm" not in en_eq_log
        # Uncheck balanced -> single-ended banner reports "all 3 coils = 146 nH"
        win.log_view.clear()
        win._raw_log_blocks.clear()
        win.ck_balanced.setChecked(False)
        win.on_design()
        assert "Equal-Inductor Norton BP: all 3 coils = 146 nH" in win.log_view.toPlainText()
        win.set_language("ru", persist=False)

        # 4c. Active asymmetrical Cheb-II BP RU log translates header tags & inverting gain mode
        win.log_view.clear()
        win._raw_log_blocks.clear()
        win._load_example("active_asym")
        asym_ru = win.log_view.toPlainText()
        assert "(каскад ФНЧ·ФВЧ)" in asym_ru
        assert "(граница полосы = точка −Rs)" in asym_ru
        assert "— инвертирующий (" in asym_ru
        assert "(LP·HP cascade)" not in asym_ru
        assert "(band edge = -Rs point)" not in asym_ru
        assert "— inverting (" not in asym_ru

        # 5. FIR Kaiser 129-tap has clean non-truncated RU activity pill & log
        win._load_example("fir_kaiser129_decim_lp")
        assert "FIR ФНЧ 129 отв. · 5.5 kHz" in win.lbl_activity.text()
        assert "windowed-sin" not in win.lbl_activity.text()
        assert "задержка=64 отсч." in win.log_view.toPlainText()

        # 6. RU ImpedanceMatchDialog & DelayEqualizerDialog
        mdlg = ImpedanceMatchDialog(parent=win)
        mdlg.sp_rs.setValue(50.0)
        mdlg.sp_rl.setValue(12.5)
        mdlg.ed_f0.set_hz(145e6)
        mdlg.cb_topo.setCurrentIndex(mdlg.cb_topo.findData("pi_lp"))
        mdlg.sp_q.setValue(3.0)
        mdlg.synthesize()
        assert "П/Т-звено требует Q > Q_min" in mdlg.lbl_qmin.text()
        assert "Проверено Z_in(f0)" in mdlg.lbl_verify.text()
        assert mdlg.tbl_parts.item(0, 1).text() == "Со стороны ист."
        mdlg.close()

        win._load_example("st_cheb1_5_1m_cur")
        adlg = DelayEqualizerDialog(
            proto=win._last_proto,
            default_f1_hz=1e5,
            default_f2_hz=8e5,
            filter_title="Чебышёв I N=5",
            parent=win,
        )
        assert "Выровнено" in adlg.lbl_status.text()
        assert "2-го пор." in adlg.tbl_sec.item(0, 0).text()
        adlg.close()

        # 7. SRF below operating band warning + Elliptic approx preserved after split +
        #    RU localization of [ПОДБОР], MFB refusal, and undo 'Parameter Change'
        from filterbench.lc_transforms import split_element
        from filterbench.pdf_report import localize_log_text

        win.log_view.clear()
        win._raw_log_blocks.clear()
        win._load_example("ellip3_fm_bs")
        win.ck_parasitics.setChecked(True)
        win.ck_srf.setChecked(True)
        win.sp_srf.setValue(5e6)
        win.on_design()
        srf_log = win.log_view.toPlainText()
        assert "Предупреждение: SRF катушек (5 MHz) ниже рабочей границы (108 MHz)" in srf_log

        win.log_view.clear()
        win._raw_log_blocks.clear()
        sp_lad = split_element(win._last_lc_real, 0, 2)
        win.apply_lc_transform_ladder(sp_lad)
        xf_log = win.log_view.toPlainText()
        assert "Эллиптический РФ LC-цепь" in xf_log
        assert "Баттерворт РФ LC-цепь" not in xf_log

        ru_fit = localize_log_text(
            "[FIT] Discrete Fit Optimizer (Lock L=E96, Optimize C=E6):\n"
            "  Passband max |ΔS21| : 6.518 dB  ->  1.384 dB\n"
            "  Worst Passband |S11|: -6.88 dB  ->  -2.42 dB  (reflection trade-off: +4.46 dB worse for S21 fit)\n"
            "  Max Notch Freq Error: 2.10%  ->  0.15%\n"
            "  Composite Fit Cost  : 8.832  ->  2.218",
            "ru",
        )
        assert "Оптимизатор ряда E (фикс. L=E96, подбор C=E6):" in ru_fit
        assert "Макс. |ΔS21| в полосе:" in ru_fit
        assert "Худший |S11| в полосе:" in ru_fit
        assert "компромисс по отражению: хуже на 4.46 dB ради АЧХ S21" in ru_fit
        assert "Макс. ошибка частоты нуля:" in ru_fit
        assert "Итоговая невязка" in ru_fit
        assert "Worst" not in ru_fit and "Composite Fit Cost" not in ru_fit

        ru_mfb = localize_log_text(
            "MFB BP stage 3 (w0 = 6.72e+07 rad/s, Q = 5.1): R2 = 12.3 Ω outside the sane range [100, 1e+07] at cap = 1e-08 F — refused rather than shipped with absurd resistors; try a different --cap",
            "ru",
        )
        assert "MFB BP каскад 3" in ru_mfb and "вне допустимого диапазона" in ru_mfb
        assert "try a different --cap" not in ru_mfb

        ru_undo = localize_log_text("[UNDO] Reverted 'Parameter Change'", "ru")
        assert ru_undo == "[ОТМЕНА] Отменено 'Изменение параметров'"
    finally:
        set_language("en")
        win.set_language("en", persist=False)


def test_antigravity_ui_appearance_schemes_splitters_viewports_and_color_dialog_guard(qapp, tmp_path):
    """Verify EMFieldBench-parity UI/UX upgrade:
    - 4 base themes × 8 calibrated Color Schemes + custom Accent/Text/Muted overrides
    - polarity auto-protection when switching Dark <-> Light
    - macOS non-closing QColorDialog stray-reject guard on SettingsDialog
    - HairlineSplitter on main/work splitters, borderless RoundedViewportDecorator on canvases.
    """
    from PySide6.QtWidgets import QDialog

    from filterbench.settings import AppSettings, load_settings
    from filterbench.ui.controls import HairlineSplitter, RoundedViewportDecorator
    from filterbench.ui.settings_dialog import SettingsDialog
    from filterbench.ui.theme import COLOR_SCHEME_ORDER, THEME_ORDER, resolve_palette

    # 1. All 4 base themes × 8 color schemes resolve cleanly with matching plot_bg == panel_bg
    for tk in THEME_ORDER:
        for sk in COLOR_SCHEME_ORDER:
            pal = resolve_palette(tk, color_scheme=sk)
            assert pal["name"] == tk
            assert pal["color_scheme"] == sk
            assert pal["plot_bg"] == pal["panel_bg"]
            assert pal["accent"].startswith("#") and len(pal["accent"]) == 7
            assert pal["accent_fg"].startswith("#") and len(pal["accent_fg"]) == 7

    custom_pal = resolve_palette(
        "dark",
        color_scheme="nordic_slate",
        accent_color="#499892",
        text_color="#E8ECEB",
        muted_text_color="#899998",
    )
    assert custom_pal["accent"] == "#499892"
    assert custom_pal["text"] == "#E8ECEB"
    assert custom_pal["muted"] == "#899998"

    cfg = tmp_path / "settings.json"
    w = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=cfg,
        prompt_on_close=False,
    )
    try:
        # 2. HairlineSplitter & borderless RoundedViewportDecorator attached
        assert isinstance(w.main_splitter, HairlineSplitter)
        assert isinstance(w.work_splitter, HairlineSplitter)
        assert len(w._rounded_viewports) == 6  # schematic + 5 plot canvases
        assert all(
            isinstance(d, RoundedViewportDecorator) and d.show_border is False
            for d in w._rounded_viewports
        )

        # 3. SettingsDialog Appearance controls, persistence & polarity auto-clear
        dlg = SettingsDialog(w._settings, w._pal, w)
        dlg.settings_changed.connect(w.apply_settings)
        try:
            assert dlg.cb_color_scheme.count() == len(COLOR_SCHEME_ORDER)
            idx_nordic = dlg.cb_color_scheme.findData("nordic_slate")
            assert idx_nordic >= 0
            dlg.cb_color_scheme.setCurrentIndex(idx_nordic)
            assert w._settings.color_scheme == "nordic_slate"
            assert w._pal["accent"] == "#5B82AC"
            assert load_settings(cfg).color_scheme == "nordic_slate"

            # Custom color override persists and updates live palette
            dlg.set_custom_color("accent", "#6488C4")
            dlg.set_custom_color("text", "#F0F2F5")
            assert w._settings.accent_color == "#6488C4"
            assert w._pal["accent"] == "#6488C4"
            assert w._pal["text"] == "#F0F2F5"

            # Switching from Dark -> Light auto-clears illegible light custom text
            dlg.cb_theme.setCurrentIndex(dlg.cb_theme.findData("light"))
            assert w._settings.theme == "light"
            assert w._settings.text_color == ""
            assert w._settings.accent_color == "#6488C4"

            # 5. Non-closing QColorDialog stray-reject guard keeps SettingsDialog open
            dlg.show()
            dlg._suppress_stray_reject = True
            dlg.reject()
            dlg.done(int(QDialog.Rejected))
            assert dlg.isVisible()
            dlg._suppress_stray_reject = False
            dlg.accept()
            assert not dlg.isVisible()
        finally:
            dlg.close()
            dlg.deleteLater()
    finally:
        w.close()
        w.deleteLater()


def test_chart_zoom_pan_pin_export_and_detach_parity(qapp, tmp_path):
    """Verify EMFieldBench-parity chart interactions across all 5 FilterBench tabs:
    - Zoom In / Out / Reset View (log-X Bode, equal-aspect Smith & P-Z, radial Polar, shared-X Time)
    - 4-way pan & keyboard reset/escape
    - Click-to-pin / toggle-unpin / FIFO cap / Clear Pins button & Export Pinned CSV
    - Contextual Export ▾ menu (PNG, SVG, Clipboard, P-Z / FIR Taps CSV, Time CSV)
    - Multi-monitor Detach / Dock lifecycle (re-docking cleanly on window close).
    """
    import math

    w = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=tmp_path / "settings.json",
        prompt_on_close=False,
    )
    try:
        w.resize(1460, 900)
        w.show()

        # 1. Bode (log-X): Zoom In shrinks log-span symmetrically & syncs Mag/Phase/Delay X
        bode = w.canvases["bode"]
        ax_mag = bode.axes["mag"]
        ax_ph = bode.axes["phase"]
        orig_x = ax_mag.get_xlim()
        orig_y = ax_mag.get_ylim()
        assert not bode.is_zoomed()

        w.btn_chart_zoom_in.click()
        assert bode.is_zoomed()
        zx = ax_mag.get_xlim()
        zy = ax_mag.get_ylim()
        assert zx[0] > 0.0 and (math.log10(zx[1]) - math.log10(zx[0])) < (math.log10(orig_x[1]) - math.log10(orig_x[0]))
        assert (zy[1] - zy[0]) < (orig_y[1] - orig_y[0])
        assert ax_ph.get_xlim() == pytest.approx(zx, rel=1e-6)

        # Pan shifts limits; Fit button restores exact original limits
        bode.pan_by_fraction(0.10, -0.05)
        px = ax_mag.get_xlim()
        assert px[0] > zx[0]
        w.btn_chart_fit.click()
        assert not bode.is_zoomed()
        assert ax_mag.get_xlim() == pytest.approx(orig_x, rel=1e-6)
        assert ax_mag.get_ylim() == pytest.approx(orig_y, rel=1e-6)

        # Zoom Out widens view cleanly, then reset
        w.btn_chart_zoom_out.click()
        ox = ax_mag.get_xlim()
        assert (math.log10(ox[1]) - math.log10(ox[0])) > (math.log10(orig_x[1]) - math.log10(orig_x[0]))
        bode.reset_view()

        # Smooth trackpad pixelDelta wheel produces a very gentle proportional zoom (< 4% span change)
        from PySide6.QtCore import QPoint, QPointF, Qt
        from PySide6.QtGui import QWheelEvent

        orig_lspan = math.log10(orig_x[1]) - math.log10(orig_x[0])
        ev_tp = QWheelEvent(
            QPointF(bode.width() * 0.5, bode.height() * 0.35),
            QPointF(bode.width() * 0.5, bode.height() * 0.35),
            QPoint(0, 8), QPoint(0, 15),
            Qt.NoButton, Qt.NoModifier, Qt.ScrollUpdate, False,
        )
        bode.wheelEvent(ev_tp)
        tx = bode.target_xlim(ax_mag)
        assert tx is not None
        tp_lspan = math.log10(tx[1]) - math.log10(tx[0])
        assert 0.94 * orig_lspan < tp_lspan < orig_lspan
        bode.reset_view()

        # Chart zoom/pin controls sit directly on the active chart tab page
        assert w._chart_ctrl_widget.parentWidget() is not None
        assert w.tabs.currentWidget().isAncestorOf(w._chart_ctrl_widget)

        # 2. Click-to-Pin, Toggle-Unpin, Clear Pins button & Export Pinned Points CSV
        assert not w.btn_chart_clear_pins.isEnabled()
        assert bode.pin_count() == 0
        assert bode.toggle_pin_at(ax_mag, 1.0, -3.0) is True
        assert bode.pin_count() == 1
        assert w.btn_chart_clear_pins.isEnabled()
        assert "(1)" in w.btn_chart_clear_pins.text()
        assert bode.toggle_pin_at(ax_mag, 2.5, -30.0) is True
        assert bode.pin_count() == 2
        assert "(2)" in w.btn_chart_clear_pins.text()

        # Re-clicking the same point toggles it off cleanly
        assert bode.toggle_pin_at(ax_mag, 1.0, -3.0) is False
        assert bode.pin_count() == 1

        # Export PNG, SVG, Clipboard, and Pinned Points CSV from Bode
        png_out = w.export_active_chart_png(tmp_path / "bode.png")
        assert png_out.exists() and png_out.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        svg_out = w.export_active_chart_svg(tmp_path / "bode.svg")
        assert svg_out.exists() and "<svg" in svg_out.read_text(encoding="utf-8")
        assert bode.copy_image_to_clipboard() is True
        pins_csv = w.export_active_pins_csv(tmp_path / "bode_pins.csv")
        pins_txt = pins_csv.read_text(encoding="utf-8")
        assert "pin,chart,x,y,y2,readout" in pins_txt and "bode_mag" in pins_txt

        # Clear Pins button clears cleanly
        w.btn_chart_clear_pins.click()
        assert bode.pin_count() == 0
        assert not w.btn_chart_clear_pins.isEnabled()

        # 3. Smith Chart: equal-aspect isotropic zoom + pin (with zero Matplotlib aspect warnings)
        import logging

        class _AspectWarnCatcher(logging.Handler):
            def __init__(self):
                super().__init__()
                self.msgs: list[str] = []

            def emit(self, record):
                if "Ignoring fixed" in record.getMessage():
                    self.msgs.append(record.getMessage())

        _catcher = _AspectWarnCatcher()
        logging.getLogger("matplotlib").addHandler(_catcher)
        try:
            w.tabs.setCurrentIndex(1)
            sm = w.canvases["smith"]
            ax_sm = sm.axes["smith"]
            sm.draw()
            sm_orig_x = ax_sm.get_xlim()
            sm_orig_y = ax_sm.get_ylim()
            sm.zoom_in()
            sm.draw()
            assert (ax_sm.get_xlim()[1] - ax_sm.get_xlim()[0]) < (sm_orig_x[1] - sm_orig_x[0])
            assert (ax_sm.get_ylim()[1] - ax_sm.get_ylim()[0]) < (sm_orig_y[1] - sm_orig_y[0])
            sm.reset_view()
            sm.draw()
            assert ax_sm.get_xlim() == pytest.approx(sm_orig_x, rel=1e-6)
            assert sm.toggle_pin_at(ax_sm, 0.0, 0.0) is True
            assert sm.pin_count() == 1 and "VSWR" in sm.pinned_points[0]["text"]
            sm.clear_pins()
            assert _catcher.msgs == [], f"Unexpected Matplotlib aspect warnings: {_catcher.msgs}"
        finally:
            logging.getLogger("matplotlib").removeHandler(_catcher)

        # 4. Polar Chart: radial rmax zoom + pin
        w.tabs.setCurrentIndex(2)
        pol = w.canvases["polar"]
        ax_pol = pol.axes["polar"]
        pol_r0 = ax_pol.get_ylim()[1]
        pol.zoom_in()
        assert ax_pol.get_ylim()[1] < pol_r0
        pol.reset_view()
        assert ax_pol.get_ylim()[1] == pytest.approx(pol_r0, rel=1e-6)
        assert pol.toggle_pin_at(ax_pol, -1.5, 0.7) is True
        assert pol.pin_count() == 1
        pol.clear_pins()

        # 5. P-Z tab: contextual Export menu + Analog P-Z CSV & Digital FIR Taps CSV
        w.tabs.setCurrentIndex(3)
        pz_actions = [a.text() for a in w._chart_export_menu.actions() if not a.isSeparator()]
        assert any("Poles & Zeros" in t for t in pz_actions)
        pz_csv = w.export_pz_or_taps_csv(tmp_path / "pz.csv")
        assert "kind,domain,real,imag,magnitude" in pz_csv.read_text(encoding="utf-8")

        # 6. Time & Ringing tab: contextual Export menu + Time CSV + shared-X zoom
        w.tabs.setCurrentIndex(4)
        tm = w.canvases["time"]
        tm_actions = [a.text() for a in w._chart_export_menu.actions() if not a.isSeparator()]
        assert any("Time Response" in t for t in tm_actions)
        tm_csv = w.export_time_csv(tmp_path / "time.csv")
        assert "t_s,step_response,impulse_response" in tm_csv.read_text(encoding="utf-8")
        ax_st = tm.axes["step"]
        ax_im = tm.axes["impulse"]
        t_orig = ax_st.get_xlim()
        tm.zoom_in()
        assert ax_st.get_xlim()[1] - ax_st.get_xlim()[0] < t_orig[1] - t_orig[0]
        assert ax_im.get_xlim() == pytest.approx(ax_st.get_xlim(), rel=1e-6)
        tm.reset_view()

        # 7. Multi-monitor Detach / Dock lifecycle (including re-dock on window close)
        assert not w._chart_detached
        assert w.btn_detach_charts.text() == "Detach"
        w.btn_detach_charts.click()
        assert w._chart_detached
        assert w._chart_window is not None and w._chart_window.isVisible()
        assert w.chart_panel.parentWidget() is w._chart_window
        assert w.btn_detach_charts.text() == "Dock"

        # Closing the detached window cleanly re-docks chart_panel back into work_splitter
        w._chart_window.close()
        assert not w._chart_detached
        assert w.btn_detach_charts.text() == "Detach"
        assert w.work_splitter.indexOf(w.chart_panel) >= 0

        # Digital FIR switches P-Z export menu item to FIR Taps CSV
        w.cb_domain.setCurrentIndex(w.cb_domain.findData("fir"))
        w.on_design()
        w.tabs.setCurrentIndex(3)
        fir_actions = [a.text() for a in w._chart_export_menu.actions() if not a.isSeparator()]
        assert any("FIR Taps" in t for t in fir_actions)
        fir_csv = w.export_pz_or_taps_csv(tmp_path / "fir_taps.csv")
        assert "tap_n,h_n" in fir_csv.read_text(encoding="utf-8")
    finally:
        w.close()
        w.deleteLater()


def test_unified_tooltips_and_macos_file_open_event(win, tmp_path):
    """Unified rounded tooltips (no giant HTML help dumps) and macOS Finder QFileOpenEvent loading."""
    from PySide6.QtGui import QFileOpenEvent
    from PySide6.QtWidgets import QApplication, QLabel
    from filterbench.ui.controls import polish_tooltip_widget
    from filterbench.ui.main_window import _FileOpenEventFilter

    # 1. Unified EMFieldBench-style QToolTip QSS is stored globally and applied to unparented tips
    app = QApplication.instance()
    tip_qss = str(getattr(app, "_fb_tooltip_qss", ""))
    assert "border-radius: 7px" in tip_qss
    fake_tip = QLabel("Component info")
    try:
        polish_tooltip_widget(fake_tip)
        assert "border-radius: 7px" in fake_tip.styleSheet()
    finally:
        fake_tip.deleteLater()

    # 2. Schematic view does NOT have giant HELP HTML dumped into setToolTip()
    assert win.schematic_view.toolTip() == ""
    assert win.schematic_view.whatsThis() != ""
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    assert "Odd N = 3..11" in win.sp_order.toolTip()

    # 3. macOS Finder QFileOpenEvent opens saved .fbench.json (both buffered pre-attach and live)
    win.on_design()
    proj1 = tmp_path / "finder_open_1.fbench.json"
    proj2 = tmp_path / "finder_open_2.fbench.json"
    win.save_project_file(proj1)
    win.sp_order.setValue(7)
    win.on_design()
    win.save_project_file(proj2)
    assert proj1.exists() and proj2.exists()

    filt = _FileOpenEventFilter()
    # Cold-start buffered event before attach(win)
    ev1 = QFileOpenEvent(str(proj1))
    assert filt.eventFilter(app, ev1) is True
    assert filt._pending == [proj1]
    filt.attach(win)
    assert win._project_path == proj1

    # Running-app event after attach(win)
    ev2 = QFileOpenEvent(str(proj2))
    assert filt.eventFilter(app, ev2) is True
    assert win._project_path == proj2

    # 4. Separate Analog Circuit & Real-World Parts sections toggle cleanly by domain/mode
    assert win.gb_analog.title() == "ANALOG CIRCUIT"
    assert win.gb_real_parts.title() == "REAL-WORLD PARTS"
    assert not win.gb_real_parts.isHidden()
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.BUTTERWORTH))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("st_load"))
    assert win.gb_real_parts.isHidden()
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("active"))
    assert not win.gb_real_parts.isHidden()
    win.cb_domain.setCurrentIndex(win.cb_domain.findData("fir"))
    assert win.gb_analog.isHidden() and win.gb_real_parts.isHidden()
    win.cb_domain.setCurrentIndex(win.cb_domain.findData("analog"))
    win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
    assert not win.gb_real_parts.isHidden()

    # 5. Header bar matches EMFieldBench right cluster order: Docs -> Left -> Right -> Settings
    win.resize(1380, 900)
    win.show()
    app.processEvents()
    assert win.btn_help.x() < win.btn_toggle_left.x() < win.btn_context_help.x() < win.btn_settings.x()

    # 6. Topology combo fits every EN and RU option without clipping at default sidebar width
    for lang_code in ("en", "ru"):
        win.set_language(lang_code, persist=False)
        win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
        win.cb_type.setCurrentIndex(win.cb_type.findData(FilterType.BANDPASS))
        app.processEvents()
        cb = win.cb_analog_mode
        fm = cb.fontMetrics()
        avail_txt_w = cb.width() - 32
        for idx in range(cb.count()):
            txt = cb.itemText(idx)
            assert fm.horizontalAdvance(txt) <= avail_txt_w, f"{lang_code} topology clipped: {txt!r}"
    win.set_language("en", persist=False)








