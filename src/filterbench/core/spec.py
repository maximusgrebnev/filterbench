"""Filter specification data model.

A :class:`FilterSpec` is the single input object every tool in FilterBench
consumes.  It is deliberately plain-data (no Qt / no plotting) so the same
spec can be used by the CLI, the GUI, tests, and batch scripts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import Optional


class FilterType(str, Enum):
    LOWPASS = "lowpass"
    HIGHPASS = "highpass"
    BANDPASS = "bandpass"
    BANDSTOP = "bandstop"


class Approximation(str, Enum):
    BUTTERWORTH = "butterworth"
    CHEBYSHEV1 = "chebyshev1"
    CHEBYSHEV2 = "chebyshev2"
    ELLIPTIC = "elliptic"
    BESSEL = "bessel"
    GAUSSIAN = "gaussian"
    LEGENDRE = "legendre"


@dataclass
class FilterSpec:
    """Declarative description of a filter to design.

    Attributes
    ----------
    approx:
        Which approximation family to use.
    ftype:
        Lowpass / highpass / bandpass / bandstop.
    order:
        Desired prototype order.  ``None`` means "auto": synthesize the
        minimum order whose realized response meets Rp, Rs at
        ``fstop_hz`` (direct verification search — see
        :func:`filterbench.core.autoorder.auto_order`).  Requires
        ``fstop_hz``; defined for Butterworth / Chebyshev I / Gaussian /
        Legendre / elliptic (Bessel order comes from delay specs, Chebyshev
        II from notch placement — both raise ``NotImplementedError``).  For
        band filters this is the *prototype* order; the realized order is 2x.
    cutoff_hz:
        Corner / cutoff frequency in Hz.  For lowpass & highpass this is the
        -3 dB (or band-edge) frequency.  For bandpass/bandstop it is the
        *lower* band edge f1 (the upper edge is cutoff2_hz); the geometric
        center sqrt(f1·f2) is derived, not stored.
    cutoff2_hz:
        Second edge for bandpass/bandstop (upper or lower corner).  Ignored
        for lowpass/highpass.
    rp_db:
        Passband ripple in dB (Chebyshev I / elliptic).
    rs_db:
        Stopband attenuation in dB (Chebyshev II / elliptic), paired with
        ``fstop_hz``.
    fstop_hz:
        Frequency (Hz) at which ``rs_db`` attenuation is required.
    z_transform:
        Optional name of a discrete-time mapping to apply after analog
        design (``"bilinear"``, ``"impulse"``).  ``None`` keeps it analog.
    asymmetric:
        Frequency-asymmetrical bandpass (bandpass only): the LP·HP cascade
        construction — ``order`` is the **LP-leg** order (cutoff
        ``cutoff2_hz``, owns the high-frequency stopband), ``order_hi`` the
        **HP-leg** order (cutoff ``cutoff_hz``, owns the low-frequency
        stopband).  Realized order = ``order + order_hi``.
    order_hi:
        HP-leg order for ``asymmetric`` bandpasses (required, >= 1).
    """

    approx: Approximation = Approximation.BUTTERWORTH
    ftype: FilterType = FilterType.LOWPASS
    order: Optional[int] = 4
    cutoff_hz: float = 1e3
    cutoff2_hz: Optional[float] = None
    rp_db: float = 0.5
    rs_db: float = 40.0
    fstop_hz: Optional[float] = None
    z_transform: Optional[str] = None
    asymmetric: bool = False
    order_hi: Optional[int] = None
    # Free-form notes the user can attach (carried through to reports/exports).
    notes: str = field(default="")

    def __post_init__(self) -> None:
        # Coerce enums from strings so JSON/config round-trips are easy.
        self.approx = Approximation(self.approx)
        self.ftype = FilterType(self.ftype)
        if not (isinstance(self.cutoff_hz, (int, float))
                and not isinstance(self.cutoff_hz, bool)
                and math.isfinite(self.cutoff_hz) and self.cutoff_hz > 0):
            raise ValueError("cutoff_hz must be positive and finite")
        if self.order is not None:
            if (isinstance(self.order, bool)
                    or not isinstance(self.order, int)
                    or self.order < 1):
                raise ValueError("order must be a positive integer")
        if self.ftype in (FilterType.BANDPASS, FilterType.BANDSTOP):
            if (self.cutoff2_hz is None
                    or isinstance(self.cutoff2_hz, bool)
                    or not math.isfinite(self.cutoff2_hz)
                    or self.cutoff2_hz <= self.cutoff_hz):
                raise ValueError(
                    "bandpass/bandstop need finite cutoff2_hz > cutoff_hz"
                )
        if self.fstop_hz is not None:
            if (isinstance(self.fstop_hz, bool)
                    or not math.isfinite(self.fstop_hz)
                    or self.fstop_hz <= 0):
                raise ValueError("fstop_hz must be positive and finite")
        # Fail fast on approximation-specific spec requirements.
        if self.approx is Approximation.CHEBYSHEV1:
            if not (math.isfinite(self.rp_db) and self.rp_db > 0):
                raise ValueError("Chebyshev I needs finite rp_db > 0")
        if self.approx is Approximation.CHEBYSHEV2:
            if not (math.isfinite(self.rs_db) and self.rs_db > 0):
                raise ValueError("Chebyshev II needs finite rs_db > 0")
        if self.approx is Approximation.ELLIPTIC:
            if not (math.isfinite(self.rp_db) and self.rp_db > 0):
                raise ValueError("elliptic needs finite rp_db > 0")
            if not (math.isfinite(self.rs_db) and self.rs_db > self.rp_db):
                raise ValueError("elliptic needs finite rs_db > rp_db")
        # Fail fast on asymmetrical-bandpass requirements (roadmap #12).
        if self.asymmetric:
            if self.ftype is not FilterType.BANDPASS:
                raise ValueError(
                    "asymmetric is bandpass-only: the construction is an "
                    "LP-leg / HP-leg cascade")
            if self.order is None:
                raise NotImplementedError(
                    "asymmetric bandpass needs explicit leg orders "
                    "(order = LP leg, order_hi = HP leg); a joint auto-order "
                    "search is future work")
            if self.order < 1:
                raise ValueError(
                    "asymmetric bandpass needs order >= 1 (LP leg)")
            if (self.order_hi is None or isinstance(self.order_hi, bool)
                    or not isinstance(self.order_hi, int)
                    or self.order_hi < 1):
                raise ValueError(
                    "asymmetric bandpass needs integer order_hi >= 1 (HP leg order)")
            # No family gate: the cascade engine (active_cascade) is
            # pole/zero-driven and every family's normalized prototype is
            # fully determined by the explicit leg orders + the shared
            # rp_db/rs_db — fstop_hz only feeds the auto-order search, which
            # asym already refuses above.  (The old "per-leg stopband
            # fields" refusal conflated the two; cheb2/elliptic/bessel/
            # gaussian/legendre legs verify through the cascade engine
            # digit-for-digit — see tests/test_asym_band.py.)

    # -- convenience ----------------------------------------------------
    @property
    def is_band(self) -> bool:
        return self.ftype in (FilterType.BANDPASS, FilterType.BANDSTOP)

    def omega_c(self) -> float:
        """Cutoff (or lower band edge) in rad/s."""
        return 2.0 * math.pi * self.cutoff_hz

    def omega_c2(self) -> float:
        """Upper band edge in rad/s (bandpass/bandstop only)."""
        if self.cutoff2_hz is None:
            raise ValueError("cutoff2_hz not set for band filter")
        return 2.0 * math.pi * self.cutoff2_hz

    def describe(self) -> str:
        if self.asymmetric:
            base = (f"{self.approx.value} asym-bandpass "
                    f"N={self.order}+{self.order_hi} (LP·HP cascade) "
                    f"fc={self.cutoff_hz:g}..{self.cutoff2_hz:g} Hz")
            if self.approx is Approximation.CHEBYSHEV1:
                base += f" Rp={self.rp_db:g} dB/leg"
            elif self.approx is Approximation.CHEBYSHEV2:
                # Type II band edge *is* the -Rs point (each leg's edge);
                # the composite in-band attenuation is the legs' sum.
                base += f" Rs={self.rs_db:g} dB (band edge = -Rs point)"
            elif self.approx is Approximation.ELLIPTIC:
                base += (f" Rp={self.rp_db:g} dB/leg, "
                         f"Rs={self.rs_db:g} dB")
            return base
        base = f"{self.approx.value} {self.ftype.value}"
        if self.order is None:
            base += " N=auto"
        elif self.order:
            base += f" N={self.order}"
        base += f" fc={self.cutoff_hz:g} Hz"
        if self.is_band and self.cutoff2_hz:
            base += f"..{self.cutoff2_hz:g} Hz"
        if self.approx in (Approximation.CHEBYSHEV1, Approximation.ELLIPTIC):
            base += f" Rp={self.rp_db:g} dB"
        if self.approx is Approximation.CHEBYSHEV2:
            # Type II band edge *is* the -Rs point, so no separate stop edge.
            base += f" Rs={self.rs_db:g} dB (at cutoff)"
        elif self.approx is Approximation.ELLIPTIC:
            if self.fstop_hz:
                base += f" Rs={self.rs_db:g} dB@{self.fstop_hz:g} Hz"
            else:
                base += f" Rs={self.rs_db:g} dB"
        return base