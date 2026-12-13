"""Main application window: design form (left) + tabbed charts (right).

The chart section is a QTabWidget: a combined "Summary" tab plus one tab per
chart (magnitude / phase / group-delay / pole-zero).  Each tab has its own
canvas and zoom toolbar.  Context help ``?`` popups sit beside every parameter
control; a caption above the tabs describes the current design.
"""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg as FigureCanvas,
    NavigationToolbar2QT as NavigationToolbar,
)
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..core import (
    Approximation,
    FilterSpec,
    FilterType,
    analyze,
    design_prototype,
)

# Approximations the current engine can synthesize (others shown but disabled).
_ENABLED = {
    Approximation.BUTTERWORTH: "Butterworth",
    Approximation.CHEBYSHEV1: "Chebyshev I",
    Approximation.CHEBYSHEV2: "Chebyshev II",
    Approximation.ELLIPTIC: "Elliptic",
    Approximation.BESSEL: "Bessel",
}
_DISABLED: dict = {}

# Chart tab order: (mode, label)
_TABS = [
    ("summary", "Summary"),
    ("magnitude", "Magnitude"),
    ("phase", "Phase"),
    ("group_delay", "Group delay"),
    ("pole_zero", "Pole-zero"),
]

# -- Context help text for each parameter control --------------------------
HELP = {
    "approx": (
        "Approximation family\n\n"
        "Butterworth — maximally flat passband, no ripple; moderate roll-off "
        "(-20·N dB/decade).\n"
        "Chebyshev I — steeper roll-off at the cost of an equiripple passband "
        "(set the ripple).\n"
        "Chebyshev II — monotonic passband with an equiripple stopband and "
        "transmission zeros; sharper cutoff than Chebyshev I. The cutoff "
        "frequency is where the gain first reaches -Rs.\n"
        "Elliptic (Cauer) — equiripple in BOTH bands; the maximally-selective "
        "rational approximation for a given order. Cutoff = passband edge "
        "(where gain first drops to -Rp).\n"
        "Bessel — maximally flat group delay (near-linear phase); gentlest "
        "roll-off. Good for pulses/transients."
    ),
    "type": (
        "Response type\n\n"
        "lowpass — passes frequencies below the cutoff, attenuates above.\n"
        "highpass — the mirror image: passes above the cutoff.\n"
        "bandpass — passes the band between f1 and f2.\n"
        "bandstop — rejects the band between f1 and f2."
    ),
    "order": (
        "Filter order (N)\n\n"
        "Higher order gives a steeper roll-off. Realized order equals N for "
        "lowpass/highpass and 2·N for bandpass/bandstop (each prototype pole "
        "becomes a complex-conjugate pair)."
    ),
    "cutoff": (
        "Cutoff / lower edge f1 (Hz)\n\n"
        "Butterworth & Bessel: the -3 dB corner. Chebyshev I: end of the "
        "passband ripple. Chebyshev II: the frequency where the gain first "
        "reaches -Rs. Elliptic: the passband edge where the gain first drops "
        "to -Rp. Band filters: the lower band edge f1."
    ),
    "cutoff2": (
        "Upper band edge f2 (Hz)\n\n"
        "Used only by bandpass / bandstop. Must be greater than f1. The "
        "geometric centre is sqrt(f1·f2)."
    ),
    "rp": (
        "Passband ripple Rp (dB)\n\n"
        "For Chebyshev I / elliptic: the peak-to-peak variation allowed in the "
        "passband (gain swings between 0 dB and -Rp). Ignored by "
        "Butterworth / Bessel (which are ripple-free)."
    ),
    "rs": (
        "Stopband attenuation Rs (dB)\n\n"
        "For Chebyshev II: the equiripple stopband level — the gain never "
        "rises above -Rs beyond the cutoff. For elliptic: the minimum "
        "stopband attenuation. Not used by Butterworth / Chebyshev I / Bessel."
    ),
    "fstop": (
        "Stopband edge (Hz)\n\n"
        "For elliptic: the frequency at which Rs attenuation is required "
        "(informational — the design's actual stopband edge follows from "
        "Rp, Rs and the order). For Chebyshev II the cutoff frequency already "
        "is the -Rs point, so this field is not needed."
    ),
}

CHART_HELP = (
    "Reading the charts\n\n"
    "Magnitude — gain in dB vs frequency. The dashed line marks the cutoff; "
    "the -3 dB point defines it.\n"
    "Phase — phase shift in degrees vs frequency.\n"
    "Group delay — -d(phase)/dω in ms. A flat curve means linear phase (no "
    "transient distortion); Bessel is designed for this.\n"
    "Pole-zero map — poles (×) and zeros (○) on the s-plane. All poles in the "
    "left half-plane ⇒ a stable filter. The dotted circle is the unit circle."
)


class HelpDialog(QDialog):
    """Icon-free modal help popup.

    macOS renders QMessageBox with the native alert style, which stamps the
    generic application (folder) icon onto the dialog.  A plain QDialog lets us
    show the explanation with no icon at all.
    """

    def __init__(self, title: str, text: str, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 12)
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(lbl)
        row = QHBoxLayout()
        row.addStretch(1)
        ok = QPushButton("OK")
        ok.setDefault(True)
        ok.clicked.connect(self.accept)
        row.addWidget(ok)
        lay.addLayout(row)
        self.setFixedWidth(480)


class PlotCanvas(FigureCanvas):
    """A matplotlib canvas that renders one or more charts depending on mode.

    Modes: ``summary`` (stacked mag/phase/gd + pole-zero) or a single chart
    (``magnitude`` / ``phase`` / ``group_delay`` / ``pole_zero``).
    """

    def __init__(self, mode: str = "summary", parent: QWidget | None = None):
        self.mode = mode
        self.fig = Figure(figsize=(9, 6), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.axes: dict[str, object] = {}
        # Canonical axis keys shared by summary and single-chart modes.
        canon = {"magnitude": "mag", "phase": "phase",
                 "group_delay": "gd", "pole_zero": "pz"}
        if mode == "summary":
            gs = self.fig.add_gridspec(3, 2, width_ratios=[2.2, 1.0])
            self.axes["mag"] = self.fig.add_subplot(gs[0, 0])
            self.axes["phase"] = self.fig.add_subplot(gs[1, 0])
            self.axes["gd"] = self.fig.add_subplot(gs[2, 0])
            self.axes["pz"] = self.fig.add_subplot(gs[:, 1])
        else:
            self.axes[canon[mode]] = self.fig.add_subplot(111)
        self.clear_plot()

    # -- individual chart painters ---------------------------------------
    def _mag(self, ax, resp, cutoff_hz):
        f = resp.f_hz / 1e3
        ax.plot(f, resp.mag_db, color="#1f77b4", lw=1.6)
        ax.set_xscale("log")
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel("Gain (dB)")
        ax.set_title("Magnitude response (dB)")
        ax.grid(True, which="both", alpha=0.3)
        if cutoff_hz:
            ax.axvline(cutoff_hz / 1e3, color="gray", ls="--", lw=1, alpha=0.7)

    def _phase(self, ax, resp, cutoff_hz):
        f = resp.f_hz / 1e3
        ax.plot(f, resp.phase_deg, color="#d62728", lw=1.3)
        ax.set_xscale("log")
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel("Phase (deg)")
        ax.set_title("Phase response (degrees)")
        ax.grid(True, which="both", alpha=0.3)
        if cutoff_hz:
            ax.axvline(cutoff_hz / 1e3, color="gray", ls="--", lw=1, alpha=0.7)

    def _gd(self, ax, resp, cutoff_hz):
        f = resp.f_hz / 1e3
        gd = np.clip(resp.group_delay, *np.percentile(resp.group_delay, [1, 99]))
        ax.plot(f, gd * 1e3, color="#2ca02c", lw=1.3)
        ax.set_xscale("log")
        ax.set_ylabel("Delay (ms)")
        ax.set_title("Group delay (ms) — flat = linear phase")
        ax.set_xlabel("Frequency (kHz)")
        ax.grid(True, which="both", alpha=0.3)
        if cutoff_hz:
            ax.axvline(cutoff_hz / 1e3, color="gray", ls="--", lw=1, alpha=0.7)

    def _pz(self, ax, proto):
        if len(proto.poles):
            ax.scatter(proto.poles.real, proto.poles.imag, marker="x", s=70,
                       color="#d62728", label="poles")
        if len(proto.zeros):
            ax.scatter(proto.zeros.real, proto.zeros.imag, marker="o", s=60,
                       facecolors="none", edgecolors="#1f77b4", label="zeros")
        t = np.linspace(0, 2 * np.pi, 300)
        ax.plot(np.cos(t), np.sin(t), color="gray", ls=":", lw=0.8, alpha=0.6)
        ax.axhline(0, color="black", lw=0.7)
        ax.axvline(0, color="black", lw=0.7)
        ax.set_xlabel("Real (σ)")
        ax.set_ylabel("Imag (jω)")
        ax.set_title("Pole-zero map (s-plane)")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    # -- public API -------------------------------------------------------
    def clear_plot(self):
        for ax in self.axes.values():
            ax.clear()
        self.draw()

    def render(self, proto, resp, cutoff_hz):
        # Clear before painting so repeated designs replace (not stack on) curves.
        for ax in self.axes.values():
            ax.clear()
        a = self.axes
        if "mag" in a:
            self._mag(a["mag"], resp, cutoff_hz)
        if "phase" in a:
            self._phase(a["phase"], resp, cutoff_hz)
        if "gd" in a:
            self._gd(a["gd"], resp, cutoff_hz)
        if "pz" in a:
            self._pz(a["pz"], proto)
        self.fig.tight_layout()
        self.draw()


class FilterLabWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("FilterLab — filter design & analysis")
        self.resize(1250, 800)
        self._build_ui()
        self.on_design()  # initial plot

    # -- help helpers ----------------------------------------------------
    @staticmethod
    def _show_help(text: str) -> None:
        HelpDialog("FilterLab help", text).exec()

    def _help_button(self, key: str) -> QPushButton:
        btn = QPushButton("?")
        btn.setFixedWidth(26)
        btn.setToolTip(HELP[key].split("\n")[0])
        btn.clicked.connect(lambda _=False, t=HELP[key]: self._show_help(t))
        return btn

    def _row(self, form: QFormLayout, label: str, control: QWidget, key: str) -> None:
        wrap = QWidget()
        lay = QHBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(control, 1)
        lay.addWidget(self._help_button(key))
        form.addRow(label, wrap)

    # -- UI construction -------------------------------------------------
    def _build_ui(self):
        splitter = QSplitter()

        # Left: parameter panel.
        panel = QWidget()
        form = QFormLayout()

        self.cb_approx = QComboBox()
        for ap, label in {**_ENABLED, **_DISABLED}.items():
            self.cb_approx.addItem(label, ap)
            if ap in _DISABLED:
                self.cb_approx.model().item(self.cb_approx.count() - 1).setEnabled(False)
        self._row(form, "Approximation", self.cb_approx, "approx")

        self.cb_type = QComboBox()
        for ft in FilterType:
            self.cb_type.addItem(ft.value, ft)
        self._row(form, "Response", self.cb_type, "type")

        self.sp_order = QSpinBox()
        self.sp_order.setRange(1, 16)
        self.sp_order.setValue(4)
        self._row(form, "Order", self.sp_order, "order")

        self.sp_cutoff = QDoubleSpinBox()
        self.sp_cutoff.setRange(1, 1e7)
        self.sp_cutoff.setValue(1000)
        self.sp_cutoff.setSuffix(" Hz")
        self._row(form, "Cutoff / f1", self.sp_cutoff, "cutoff")

        self.sp_cutoff2 = QDoubleSpinBox()
        self.sp_cutoff2.setRange(1, 1e7)
        self.sp_cutoff2.setValue(2000)
        self.sp_cutoff2.setSuffix(" Hz")
        self._row(form, "f2 (band)", self.sp_cutoff2, "cutoff2")

        self.sp_rp = QDoubleSpinBox()
        self.sp_rp.setRange(0.01, 12)
        self.sp_rp.setValue(0.5)
        self.sp_rp.setSuffix(" dB")
        self._row(form, "Passband ripple", self.sp_rp, "rp")

        self.sp_rs = QDoubleSpinBox()
        self.sp_rs.setRange(1, 120)
        self.sp_rs.setValue(40)
        self.sp_rs.setSuffix(" dB")
        self._row(form, "Stopband attn.", self.sp_rs, "rs")

        self.sp_fstop = QDoubleSpinBox()
        self.sp_fstop.setRange(1, 1e7)
        self.sp_fstop.setValue(2000)
        self.sp_fstop.setSuffix(" Hz")
        self._row(form, "Stopband edge", self.sp_fstop, "fstop")

        self.btn_design = QPushButton("Design")
        self.btn_design.clicked.connect(self.on_design)
        form.addRow(self.btn_design)

        self.lbl_info = QLabel("")
        self.lbl_info.setWordWrap(True)
        form.addRow(self.lbl_info)

        box = QGroupBox("Design parameters  (click ? for help)")
        box.setLayout(form)
        left = QWidget()
        lv = QVBoxLayout(left)
        lv.addWidget(box)
        lv.addStretch(1)
        splitter.addWidget(left)

        # Right: caption + chart help, then tabbed charts.
        right = QWidget()
        rv = QVBoxLayout(right)

        header = QWidget()
        hl = QHBoxLayout(header)
        hl.setContentsMargins(0, 0, 0, 0)
        self.lbl_chart_desc = QLabel("")
        self.lbl_chart_desc.setWordWrap(True)
        self.lbl_chart_desc.setStyleSheet("color:#444;")
        hl.addWidget(self.lbl_chart_desc, 1)
        btn_chart_help = QPushButton("?")
        btn_chart_help.setFixedWidth(26)
        btn_chart_help.setToolTip("How to read the charts")
        btn_chart_help.clicked.connect(lambda: self._show_help(CHART_HELP))
        hl.addWidget(btn_chart_help)
        rv.addWidget(header)

        self.tabs = QTabWidget()
        self.canvases: dict[str, PlotCanvas] = {}
        for mode, label in _TABS:
            tab = QWidget()
            tl = QVBoxLayout(tab)
            canvas = PlotCanvas(mode, tab)
            toolbar = NavigationToolbar(canvas, tab)
            tl.addWidget(toolbar)
            tl.addWidget(canvas)
            self.tabs.addTab(tab, label)
            self.canvases[mode] = canvas
        rv.addWidget(self.tabs)
        splitter.addWidget(right)
        splitter.setSizes([360, 880])

        self.setCentralWidget(splitter)

    # -- actions ---------------------------------------------------------
    def _render_all(self, proto, resp, cutoff_hz):
        for canvas in self.canvases.values():
            canvas.render(proto, resp, cutoff_hz)

    def _clear_all(self):
        for canvas in self.canvases.values():
            canvas.clear_plot()

    def on_design(self):
        approx = self.cb_approx.currentData()
        ftype = self.cb_type.currentData()
        try:
            spec = FilterSpec(
                approx=approx,
                ftype=ftype,
                order=self.sp_order.value(),
                cutoff_hz=self.sp_cutoff.value(),
                cutoff2_hz=(self.sp_cutoff2.value()
                            if ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
                            else None),
                rp_db=self.sp_rp.value(),
                rs_db=self.sp_rs.value(),
                fstop_hz=self.sp_fstop.value(),
            )
            proto = design_prototype(spec)
        except (ValueError, NotImplementedError) as e:
            self.lbl_info.setText(f"<font color='red'>{e}</font>")
            self.lbl_chart_desc.setText("")
            self._clear_all()
            return

        resp = analyze(proto)
        self._render_all(proto, resp, spec.cutoff_hz)
        self.lbl_info.setText(
            f"{spec.describe()}<br>realized order: {len(proto.poles)}"
        )
        self.lbl_chart_desc.setText(
            f"{spec.describe()} — Summary shows all charts; other tabs show each "
            f"chart separately."
        )


def run() -> int:
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication(sys.argv)
    win = FilterLabWindow()
    win.show()
    return app.exec()