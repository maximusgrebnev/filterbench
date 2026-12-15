"""Main application window: design form (left) + tabbed charts (right).

The chart section is a QTabWidget: a combined "Summary" tab plus one tab per
chart (magnitude / phase / group-delay / pole-zero).  Each tab has its own
canvas and zoom toolbar.  Context help ``?`` popups sit beside every parameter
control; a caption above the tabs describes the current design.

Below the form, "Export SPICE…" writes the current analog design as a
simulation-verified netlist (the same contract as the CLI's ``--spice``:
write, re-read from disk, simulate, compare against the cascade transfer
before the file counts as shipped).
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
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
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
    MaxOrderError,
    analyze,
    design_prototype,
)
from ..digital import DIGITAL_METHODS, WINDOWS, design_fir, design_iir

# Approximations the current engine can synthesize (others shown but disabled).
_ENABLED = {
    Approximation.BUTTERWORTH: "Butterworth",
    Approximation.CHEBYSHEV1: "Chebyshev I",
    Approximation.CHEBYSHEV2: "Chebyshev II",
    Approximation.ELLIPTIC: "Elliptic",
    Approximation.BESSEL: "Bessel",
    Approximation.GAUSSIAN: "Gaussian",
    Approximation.LEGENDRE: "Legendre (optimal)",
}
_DISABLED: dict = {}

# Chart tab order: (mode, label)
_TABS = [
    ("summary", "Summary"),
    ("magnitude", "Magnitude"),
    ("phase", "Phase"),
    ("group_delay", "Group delay"),
    ("pole_zero", "Pole-zero"),
    ("polar", "Polar"),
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
        "roll-off. Good for pulses/transients.\n"
        "Gaussian — most gradual monotonic roll-off; approximates the ideal "
        "Gaussian magnitude exp(-w^2/2) to the highest order possible for "
        "its pole count, with a near-overshoot-free step response. Cutoff = "
        "-3 dB point.\n"
        "Legendre (Papoulis 'L'-optimal) — the steepest cutoff achievable "
        "with a strictly monotonic (ripple-free) passband; between "
        "Butterworth and Chebyshev I in selectivity, with less group delay "
        "at the band edge than Chebyshev I. Cutoff = -3 dB point."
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
        "becomes a complex-conjugate pair).\n\n"
        "Check 'auto' to synthesize the minimum order that meets the Rp / "
        "Rs / stopband-edge spec (Commercial Filter CAD' 'minimum order from "
        "specs'). Requires a stopband edge; defined for Butterworth, "
        "Chebyshev I and elliptic only — Bessel order comes from delay "
        "requirements and Chebyshev II order from the notch placement, which "
        "the spec model does not cover."
    ),
    "asym": (
        "Asymmetrical bandpass (LP·HP cascade)\n\n"
        "Builds the bandpass by cascading two independent legs: a low-pass "
        "leg at f2 (Order = LP-leg order; owns the high-frequency stopband) "
        "and a high-pass leg at f1 (HP-leg order; owns the low-frequency "
        "stopband).  Realized order = LP + HP.  All approximation families "
        "(the legs share Rp/Rs; auto order is not defined — leg orders are "
        "explicit).\n\n"
        "Passband caveats: the composite in-band attenuation is the sum of "
        "the two legs'.  Chebyshev I / elliptic: each leg is equiripple, so "
        "the composite worst case reaches 2·Rp — set Rp/2 per leg to hold "
        "Rp.  Chebyshev II: each leg's band edge IS its -Rs point, so the "
        "composite edges sit below -Rs and the in-band droop is inherent "
        "(the legs roll off monotonically across their passbands) — use "
        "Butterworth / Chebyshev I for a flat composite.  This is the "
        "wideband construction: for narrow, symmetric bands use the plain "
        "bandpass response (band transform) instead.  (Commercial Filter CAD' "
        "'frequency asymmetrical bandpass'.)"
    ),
    "order_hi": (
        "HP-leg order\n\n"
        "Order of the high-pass leg of an asymmetrical bandpass (cutoff f1, "
        "owns the low-frequency stopband).  Realized total order = LP-leg "
        "order + this."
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
    "domain": (
        "Design domain\n\n"
        "Analog — continuous-time (s-plane) filter: Sallen-Key / MFB stages, "
        "LC ladders.\n"
        "Digital IIR — infinite-impulse-response digital filter from an "
        "analog prototype via an s-to-z transform (see the Transform row: "
        "bilinear prewarps the critical frequencies so they land exactly "
        "where you asked; the sampled transforms do not). Digital "
        "frequencies must be < fs/2.\n"
        "Digital FIR — finite-impulse-response windowed-sinc filter: always "
        "stable, linear phase (constant group delay). Highpass/bandstop need "
        "an odd number of taps."
    ),
    "fs": (
        "Sample rate fs (Hz)\n\n"
        "The digital sample rate. All digital frequencies must lie below "
        "fs/2 (Nyquist). For IIR the chosen s-to-z transform maps the "
        "analog design onto the unit circle at this rate."
    ),
    "method": (
        "s-to-z transform (IIR)\n\n"
        "How the analog prototype becomes a digital filter.\n"
        "Bilinear — the default. Warps the whole analog response onto the "
        "unit circle; the critical frequencies are prewarped so they land "
        "exactly where you asked. No aliasing, mild frequency distortion "
        "elsewhere.\n"
        "Impulse-invariant — samples the analog impulse response: "
        "h[n] = h_a(nT) exactly. No frequency warping, but anything at or "
        "above fs/2 aliases.\n"
        "Step-invariant — the digital step response equals the analog one "
        "at every sample point (the zero-order-hold equivalent).\n"
        "Matched-z — maps every analog pole and zero individually, "
        "z = e^(sT); the gain is matched to the analog filter's maximum "
        "gain, and the anchor frequency is reported with the design.\n"
        "The sampled transforms do NOT prewarp: cutoff / stopband edges "
        "must lie strictly inside (0, fs/2), or the design is refused."
    ),
    "taps": (
        "Number of taps\n\n"
        "FIR filter length N. More taps = sharper transition, larger group "
        "delay ((N-1)/2 samples). Highpass/bandstop require an odd N (an "
        "even-length linear-phase FIR has a forced zero at Nyquist)."
    ),
    "window": (
        "Window function\n\n"
        "Shapes the sinc impulse response; trades transition sharpness "
        "against stopband attenuation.\n"
        "Rectangular — narrowest transition, worst sidelobes (-13 dB).\n"
        "Hann — general purpose (-31 dB).\n"
        "Hamming — best for finite-length filters (-43 dB).\n"
        "Blackman — deep sidelobes (-58 dB), wider transition.\n"
        "Kaiser — tunable via beta: higher beta = deeper stopband, wider "
        "transition."
    ),
    "beta": (
        "Kaiser beta\n\n"
        "Shape parameter for the Kaiser window (only used when window = "
        "Kaiser). Typical range 2-10: beta ≈ 2 gives ~-30 dB stopband, "
        "beta ≈ 6 gives ~-60 dB, beta ≈ 9 gives ~-100 dB."
    ),
    "export": (
        "Export SPICE netlist\n\n"
        "Writes the current analog design as a SPICE netlist of the active "
        "cascade (Sallen-Key / MFB / Tow-Thomas / RC stages + gain stage), "
        "then RE-SIMULATES the written file and compares V(vout) against "
        "the verified cascade transfer before the export counts as shipped "
        "— the status line reports the measured worst deviation and the "
        "frequency where it occurs.\n\n"
        "Model disclosures (also written into the netlist header): op-amps "
        "are ideal E sources; inverting gain blocks are G+E pairs; passive "
        "CR/RC stages drive unity buffers (raw chaining loads adjacent "
        "stages); MFB band-pass slots are equivalent Tow-Thomas blocks. "
        "Device set is the linear .ac subset R/C/L/V/I/E/G that ngspice "
        "and LTspice both accept.\n\n"
        "Digital IIR / FIR designs have no SPICE export — the export "
        "covers the analog active cascade; digital filters are z-domain "
        "objects with no analog circuit to netlist. The same export is "
        "available headlessly as 'design --spice PATH' on the CLI."
    ),
}

# One-line chart-caption blurbs per s-to-z transform (IIR domain).
_METHOD_BLURB = {
    "bilinear": ("bilinear transform of the analog prototype — critical "
                 "frequencies prewarped onto the unit circle, so the cutoff "
                 "lands exactly where you asked."),
    "impulse-invariant": ("impulse-invariant sampling of the analog "
                          "prototype — h[n] = h_a(nT) at every sample "
                          "point; no prewarping, edges at/above fs/2 are "
                          "refused (they would alias)."),
    "step-invariant": ("step-invariant sampling — the digital step response "
                       "equals the analog one at every sample point (the "
                       "zero-order-hold equivalent)."),
    "matched-z": ("matched-z — every analog pole and zero maps "
                  "individually (z = e^(sT)); gain matched to the analog "
                  "maximum at the disclosed anchor frequency."),
}

CHART_HELP = (
    "Reading the charts\n\n"
    "Magnitude — gain in dB vs frequency. The dashed line marks the cutoff; "
    "the -3 dB point defines it.\n"
    "Phase — phase shift in degrees vs frequency.\n"
    "Group delay — -d(phase)/dω in ms. A flat curve means linear phase (no "
    "transient distortion); Bessel and FIR filters are designed for this.\n"
    "Pole-zero map — for analog designs, poles (×) and zeros (○) on the "
    "s-plane (all poles left-half ⇒ stable). For digital IIR, the z-plane "
    "(poles inside the unit circle ⇒ stable). For FIR, the impulse response.\n"
    "Digital designs use a linear frequency axis from 0 to fs/2 (Nyquist)."
)


def _default_spice_name(spec: FilterSpec, realized_order: int) -> str:
    """Predictable default filename for the SPICE save dialog.

    ``filterlab_<approx>_<type>_<order>.cir`` — the order tag is the
    realized pole count, except for asymmetrical bandpass where the leg
    pair (``<lo>x<hi>``) is the meaningful identity (the realized order is
    their sum, recoverable from the legs).
    """
    if (spec.asymmetric and spec.order is not None
            and spec.order_hi is not None):
        tag = f"{spec.order}x{spec.order_hi}"
    else:
        tag = str(realized_order)
    return f"filterlab_{spec.approx.value}_{spec.ftype.value}_{tag}.cir"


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
    (``magnitude`` / ``phase`` / ``group_delay`` / ``pole_zero`` / ``polar``).
    """

    def __init__(self, mode: str = "summary", parent: QWidget | None = None):
        self.mode = mode
        self.fig = Figure(figsize=(9, 6), tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.axes: dict[str, object] = {}
        # Canonical axis keys shared by summary and single-chart modes.
        canon = {"magnitude": "mag", "phase": "phase",
                 "group_delay": "gd", "pole_zero": "pz", "polar": "polar"}
        if mode == "summary":
            gs = self.fig.add_gridspec(3, 2, width_ratios=[2.2, 1.0])
            self.axes["mag"] = self.fig.add_subplot(gs[0, 0])
            self.axes["phase"] = self.fig.add_subplot(gs[1, 0])
            self.axes["gd"] = self.fig.add_subplot(gs[2, 0])
            self.axes["pz"] = self.fig.add_subplot(gs[:, 1])
        elif mode == "polar":
            self.axes["polar"] = self.fig.add_subplot(111, projection="polar")
        else:
            self.axes[canon[mode]] = self.fig.add_subplot(111)
        self.clear_plot()

    # -- individual chart painters ---------------------------------------
    def _xscale(self, ax, digital):
        """Log-x for analog sweeps; linear for digital (spans DC..Nyquist)."""
        ax.set_xscale("linear" if digital else "log")

    def _mag(self, ax, resp, cutoff_hz, digital=False):
        f = resp.f_hz / 1e3
        ax.plot(f, resp.mag_db, color="#1f77b4", lw=1.6)
        self._xscale(ax, digital)
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel("Gain (dB)")
        ax.set_title("Magnitude response (dB)")
        ax.grid(True, which="both", alpha=0.3)
        if cutoff_hz:
            ax.axvline(cutoff_hz / 1e3, color="gray", ls="--", lw=1, alpha=0.7)

    def _phase(self, ax, resp, cutoff_hz, digital=False):
        f = resp.f_hz / 1e3
        ax.plot(f, resp.phase_deg, color="#d62728", lw=1.3)
        self._xscale(ax, digital)
        ax.set_xlabel("Frequency (kHz)")
        ax.set_ylabel("Phase (deg)")
        ax.set_title("Phase response (degrees)")
        ax.grid(True, which="both", alpha=0.3)
        if cutoff_hz:
            ax.axvline(cutoff_hz / 1e3, color="gray", ls="--", lw=1, alpha=0.7)

    def _gd(self, ax, resp, cutoff_hz, digital=False):
        f = resp.f_hz / 1e3
        gd = np.clip(resp.group_delay, *np.percentile(resp.group_delay, [1, 99]))
        ax.plot(f, gd * 1e3, color="#2ca02c", lw=1.3)
        self._xscale(ax, digital)
        ax.set_ylabel("Delay (ms)")
        ax.set_title("Group delay (ms) — flat = linear phase")
        ax.set_xlabel("Frequency (kHz)")
        ax.grid(True, which="both", alpha=0.3)
        if cutoff_hz:
            ax.axvline(cutoff_hz / 1e3, color="gray", ls="--", lw=1, alpha=0.7)

    def _pz(self, ax, proto, digital=False):
        kind = getattr(proto, "kind", None)
        if kind == "fir":
            # FIR: show the impulse response — for an FIR the tap pattern is
            # the whole story (poles all sit at z=0 and say nothing useful).
            h = np.asarray(proto.taps)
            ax.stem(np.arange(len(h)), h, basefmt=" ")
            ax.set_title(f"Impulse response ({len(h)} taps, {proto.window} window)")
            ax.set_xlabel("Sample")
            ax.set_ylabel("h[n]")
            ax.grid(True, alpha=0.3)
            return
        if kind == "iir":
            ax.scatter(np.real(proto.poles), np.imag(proto.poles), marker="x",
                       s=70, color="#d62728", label="poles")
            if len(proto.zeros):
                ax.scatter(np.real(proto.zeros), np.imag(proto.zeros),
                           marker="o", s=60, facecolors="none",
                           edgecolors="#1f77b4", label="zeros")
            t = np.linspace(0, 2 * np.pi, 300)
            ax.plot(np.cos(t), np.sin(t), color="gray", ls=":", lw=0.8, alpha=0.8)
            ax.axhline(0, color="black", lw=0.7)
            ax.axvline(0, color="black", lw=0.7)
            ax.set_xlabel("Re(z)")
            ax.set_ylabel("Im(z)")
            ax.set_title("Pole-zero map (z-plane, unit circle)")
            ax.set_aspect("equal")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
            return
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

    def _polar(self, ax, resp, cutoff_hz, digital=False):
        mag = 10.0 ** (resp.mag_db / 20.0)
        theta = np.radians(resp.phase_deg)
        ax.plot(theta, mag, color="#1f77b4", lw=1.3)
        if cutoff_hz:
            i = int(np.argmin(np.abs(resp.f_hz - cutoff_hz)))
            ax.plot(theta[i], mag[i], marker="o", ms=6, color="#d62728",
                    zorder=4)
        ax.set_title("Polar response — |H| (radius) vs phase (angle)")
        ax.grid(True, alpha=0.3)

    def render(self, proto, resp, cutoff_hz, digital=False):
        # Clear before painting so repeated designs replace (not stack on) curves.
        for ax in self.axes.values():
            ax.clear()
        a = self.axes
        if "mag" in a:
            self._mag(a["mag"], resp, cutoff_hz, digital)
        if "phase" in a:
            self._phase(a["phase"], resp, cutoff_hz, digital)
        if "gd" in a:
            self._gd(a["gd"], resp, cutoff_hz, digital)
        if "pz" in a:
            self._pz(a["pz"], proto, digital)
        if "polar" in a:
            self._polar(a["polar"], resp, cutoff_hz, digital)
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

    def _row(self, form: QFormLayout, label: str, control: QWidget, key: str):
        wrap = QWidget()
        lay = QHBoxLayout(wrap)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)
        lay.addWidget(control, 1)
        lay.addWidget(self._help_button(key))
        form.addRow(label, wrap)
        self.rows[key] = wrap
        return wrap

    # -- UI construction -------------------------------------------------
    def _build_ui(self):
        self.rows: dict[str, QWidget] = {}
        splitter = QSplitter()

        # Left: parameter panel.
        panel = QWidget()
        form = QFormLayout()

        self.cb_domain = QComboBox()
        self.cb_domain.addItem("Analog (s-plane)", "analog")
        self.cb_domain.addItem("Digital IIR (s-to-z)", "iir")
        self.cb_domain.addItem("Digital FIR (windowed-sinc)", "fir")
        self.cb_domain.currentIndexChanged.connect(self._on_domain_changed)
        self._row(form, "Domain", self.cb_domain, "domain")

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
        # Asym-BP row visibility depends on the response type.
        self.cb_type.currentIndexChanged.connect(self._apply_domain_visibility)

        self.sp_order = QSpinBox()
        self.sp_order.setRange(1, 64)
        self.sp_order.setValue(4)
        self.ck_auto_order = QCheckBox("auto")
        self.ck_auto_order.setToolTip(
            "Synthesize the minimum order meeting Rp / Rs / stopband edge")
        self.ck_auto_order.toggled.connect(
            lambda checked: self.sp_order.setEnabled(not checked))
        order_wrap = QWidget()
        order_lay = QHBoxLayout(order_wrap)
        order_lay.setContentsMargins(0, 0, 0, 0)
        order_lay.setSpacing(6)
        order_lay.addWidget(self.sp_order, 1)
        order_lay.addWidget(self.ck_auto_order)
        self._row(form, "Order", order_wrap, "order")

        self.ck_asym = QCheckBox("LP·HP cascade")
        self.ck_asym.setToolTip(
            "Frequency-asymmetrical bandpass: cascade an LP leg (at f2) "
            "with an HP leg (at f1)")
        self.ck_asym.toggled.connect(self._on_asym_toggled)
        self._row(form, "Asym BP", self.ck_asym, "asym")

        self.sp_order_hi = QSpinBox()
        self.sp_order_hi.setRange(1, 64)
        self.sp_order_hi.setValue(4)
        self._row(form, "HP-leg order", self.sp_order_hi, "order_hi")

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

        self.sp_fs = QDoubleSpinBox()
        self.sp_fs.setRange(1, 1e7)
        self.sp_fs.setValue(48000)
        self.sp_fs.setSuffix(" Hz")
        self._row(form, "Sample rate", self.sp_fs, "fs")

        self.cb_method = QComboBox()
        for m in DIGITAL_METHODS:
            self.cb_method.addItem(m, m)
        self._row(form, "Transform", self.cb_method, "method")

        self.sp_taps = QSpinBox()
        self.sp_taps.setRange(1, 9999)
        self.sp_taps.setSingleStep(2)
        self.sp_taps.setValue(65)
        self._row(form, "Taps (FIR)", self.sp_taps, "taps")

        self.cb_window = QComboBox()
        for w in WINDOWS:
            self.cb_window.addItem(w, w)
        self.cb_window.currentIndexChanged.connect(self._on_window_changed)
        self._row(form, "Window", self.cb_window, "window")

        self.sp_beta = QDoubleSpinBox()
        self.sp_beta.setRange(0.0, 20.0)
        self.sp_beta.setValue(6.0)
        self.sp_beta.setDecimals(2)
        self._row(form, "Kaiser beta", self.sp_beta, "beta")

        self.btn_design = QPushButton("Design")
        self.btn_design.clicked.connect(self.on_design)
        self.btn_spice = QPushButton("Export SPICE…")
        self.btn_spice.setToolTip(
            "Write a simulation-verified SPICE netlist of the current "
            "analog design (active cascade)")
        self.btn_spice.clicked.connect(self._on_export_spice)
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(6)
        btn_row.addWidget(self.btn_design, 1)
        btn_row.addWidget(self.btn_spice, 1)
        btn_row.addWidget(self._help_button("export"))
        form.addRow(btn_row)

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
        self._apply_domain_visibility()  # hide digital rows while in analog mode

    # -- actions ---------------------------------------------------------
    # Which parameter rows belong to which domain (key = _row key).
    _ROWS_ANALOG = {"approx", "type", "order", "cutoff", "cutoff2", "rp",
                    "rs", "fstop"}
    _ROWS_IIR = _ROWS_ANALOG | {"fs", "method"}
    _ROWS_FIR = {"type", "cutoff", "cutoff2", "fs", "taps", "window"}

    def _on_window_changed(self):
        self._apply_domain_visibility()

    def _on_domain_changed(self):
        self._apply_domain_visibility()

    def _on_asym_toggled(self, checked: bool):
        """Asym BP needs explicit leg orders — no joint auto-order search
        yet, so checking it disables the auto-order checkbox."""
        if checked:
            self.ck_auto_order.setChecked(False)
            self.ck_auto_order.setEnabled(False)
        else:
            self.ck_auto_order.setEnabled(True)
        self._apply_domain_visibility()

    def _apply_domain_visibility(self):
        domain = self.cb_domain.currentData()
        rows = {"analog": self._ROWS_ANALOG,
                "iir": self._ROWS_IIR,
                "fir": self._ROWS_FIR}[domain]
        for key, wrap in self.rows.items():
            if key in ("domain",):
                continue
            wrap.setVisible(key in rows)
        # Kaiser beta only applies to the Kaiser window.
        if "window" in rows:
            self.rows["beta"].setVisible(
                self.cb_window.currentData() == "kaiser")
        # Asym BP: analog/iir domains with a bandpass response; the HP-leg
        # order row only while the cascade is checked.  (The blanket loop
        # above hides these keys — they are not in the per-domain sets —
        # and this controls them individually.)
        is_bp = self.cb_type.currentData() == FilterType.BANDPASS
        asym_ok = is_bp and domain in ("analog", "iir")
        self.rows["asym"].setVisible(asym_ok)
        self.rows["order_hi"].setVisible(
            asym_ok and self.ck_asym.isChecked())
        self.sp_cutoff.setSuffix(" Hz (digital)" if domain != "analog" else " Hz")

    def _render_all(self, proto, resp, cutoff_hz, digital=False):
        for canvas in self.canvases.values():
            canvas.render(proto, resp, cutoff_hz, digital)

    def _clear_all(self):
        for canvas in self.canvases.values():
            canvas.clear_plot()

    def _order_value(self) -> int | None:
        """Order spinbox value, or None when 'auto' is checked."""
        return None if self.ck_auto_order.isChecked() else self.sp_order.value()

    def _fail(self, e):
        self.lbl_info.setText(f"<font color='red'>{e}</font>")
        self.lbl_chart_desc.setText("")
        self._clear_all()

    # -- SPICE export -----------------------------------------------------
    # Capacitor choice for the active-cascade export — the same default the
    # CLI uses; the netlist header discloses it ("C = ... nF").
    CAP = 10e-9

    def _spec_from_form(self) -> FilterSpec:
        """FilterSpec for the current widget state (analog/IIR form rows)."""
        ftype = FilterType(self.cb_type.currentData())
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)
        # Asym BP is a bandpass-only cascade construction (gated here so a
        # stale checkbox can never leak into a non-band spec).
        asym = bool(is_band and ftype is FilterType.BANDPASS
                    and self.ck_asym.isChecked())
        return FilterSpec(
            approx=Approximation(self.cb_approx.currentData()),
            ftype=ftype,
            order=self._order_value(),
            cutoff_hz=self.sp_cutoff.value(),
            cutoff2_hz=(self.sp_cutoff2.value() if is_band else None),
            rp_db=self.sp_rp.value(),
            rs_db=self.sp_rs.value(),
            fstop_hz=self.sp_fstop.value(),
            asymmetric=asym,
            order_hi=(self.sp_order_hi.value() if asym else None),
        )

    def _build_export(self):
        """``(cascade, spec)`` for the *current form state* — analog only.

        The cascade is rebuilt from the widgets on every call: the export
        always corresponds to what the window would design right now, never
        to a stale cache.  Raises on a digital domain, an invalid spec, or a
        synthesis refusal — the caller displays and ships nothing.
        """
        domain = self.cb_domain.currentData()
        if domain != "analog":
            raise ValueError(
                "SPICE export covers the analog active cascade — switch the "
                f"domain from {domain!r} to analog first")
        from ..active_cascade import ActiveSynthesisError, active_cascade
        spec = self._spec_from_form()
        proto = design_prototype(spec)
        try:
            casc = active_cascade(proto.poles, proto.zeros, proto.gain,
                                  cap=self.CAP)
        except (ActiveSynthesisError, ValueError, NotImplementedError) as e:
            raise ValueError(f"component synthesis: {e}") from e
        return casc, spec

    def _export_spice(self, path, **kwargs):
        """Write the verified SPICE netlist for the current design to
        *path*; returns :func:`write_active_spice`'s metrics dict.

        Raises on any domain / design / synthesis / simulator failure —
        never writes a file it cannot stand behind.  (Tests and scripts call
        this directly; the button handler adds the save dialog.)
        """
        from ..exports import write_active_spice
        casc, _ = self._build_export()
        return write_active_spice(casc, path, **kwargs)

    def _on_export_spice(self):
        try:
            casc, spec = self._build_export()
        except (ValueError, NotImplementedError, MaxOrderError,
                OverflowError) as e:
            self._fail(e)                    # red caption, charts cleared
            return
        from ..exports import write_active_spice
        from ..spice_sim import (SpiceParseError, SpiceSingularError,
                                 SpiceVerificationError)
        default = _default_spice_name(spec, len(casc.poles))
        path, _flt = QFileDialog.getSaveFileName(
            self, "Save SPICE netlist", default,
            "SPICE netlist (*.cir);;All files (*)")
        if not path:
            return                           # cancelled: nothing written,
                                             # nothing claimed
        try:
            m = write_active_spice(casc, path)
        except (SpiceParseError, SpiceSingularError,
                SpiceVerificationError, OSError) as e:
            self.statusBar().showMessage(
                f"SPICE export failed: {e}  —  any file at that path is "
                "unverified; do not use it", 15000)
            return
        self.statusBar().showMessage(
            f"Wrote {path}  —  verified by simulation: max "
            f"|H_sim/H_ref - 1| = {m['deviation']:.3e} over {m['n_grid']} "
            f"points (tol {m['tol']:.0e}, worst at {m['f_worst']:.6g} Hz)",
            20000)

    def on_design(self):
        domain = self.cb_domain.currentData()
        # currentData() hands back plain strings for str-Enum payloads —
        # coerce explicitly so downstream `is` comparisons are safe.
        ftype = FilterType(self.cb_type.currentData())
        is_band = ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)

        try:
            if domain == "fir":
                dig = design_fir(
                    numtaps=self.sp_taps.value(),
                    cutoff_hz=self.sp_cutoff.value(),
                    fs=self.sp_fs.value(),
                    window=self.cb_window.currentData(),
                    beta=(self.sp_beta.value()
                          if self.cb_window.currentData() == "kaiser" else None),
                    ftype=ftype,
                    cutoff2_hz=(self.sp_cutoff2.value() if is_band else None),
                )
                resp = dig.response()
                self._render_all(dig, resp, dig.info.get("cutoff_hz"),
                                 digital=True)
                m = dig.metrics()
                self.lbl_info.setText(
                    f"{dig.describe()}<br>group delay: "
                    f"{m['group_delay_samples']:g} samples (linear phase)")
                self.lbl_chart_desc.setText(
                    "FIR: Pole-zero tab shows the impulse response; group "
                    "delay is flat (linear phase) by construction.")
                return

            if domain == "iir":
                spec = self._spec_from_form()
                dig = design_iir(spec, self.sp_fs.value(),
                                 method=self.cb_method.currentData())
            else:
                spec = self._spec_from_form()
                proto = design_prototype(spec)
                resp = analyze(proto)
                self._render_all(proto, resp, spec.cutoff_hz)
                self.lbl_info.setText(
                    f"{spec.describe()}<br>realized order: {len(proto.poles)}")
                self.lbl_chart_desc.setText(
                    f"{spec.describe()} — Summary shows all charts; other "
                    "tabs show each chart separately.")
                return

            resp = dig.response()
            self._render_all(dig, resp, dig.info.get("cutoff_hz"), digital=True)
            m = dig.metrics()
            info = (f"{dig.describe()}<br>sections: {m['sections']}, stable: "
                    f"{m['poles_inside_unit_circle']}")
            anchor = dig.info.get("gain_anchor_hz")
            if anchor is not None:
                # matched-z discloses where its gain anchor sits
                info += (f"<br>gain anchor: analog max gain matched at "
                         f"{anchor:.6g} Hz")
            self.lbl_info.setText(info)
            blurb = _METHOD_BLURB.get(dig.info.get("method", "bilinear"), "")
            self.lbl_chart_desc.setText(
                f"IIR: {blurb} Pole-zero tab shows the z-plane.")
        except (ValueError, NotImplementedError, MaxOrderError,
                OverflowError) as e:
            self._fail(e)


def run() -> int:
    from PySide6.QtWidgets import QApplication
    import sys

    app = QApplication(sys.argv)
    win = FilterLabWindow()
    win.show()
    return app.exec()