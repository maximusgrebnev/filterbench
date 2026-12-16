"""Grouped built-in & custom user preset library for FilterBench.

Organizes engineering filter presets by domain and topology family, and
persists custom user-defined presets cleanly to JSON.
"""
from __future__ import annotations

import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

from .project import default_params, validate_project_dict

PRESET_GROUPS: tuple[str, ...] = (
    "Analog · Passive LC (LP / HP)",
    "Analog · Passive LC (BP / BS)",
    "Analog · Active Op-Amp",
    "Digital · IIR",
    "Digital · FIR",
    "Custom User Presets",
)


BUILTIN_PRESETS: list[dict[str, Any]] = [
    # ---- Analog · Passive LC (LP / HP) ----
    {
        "key": "ellip7_58m",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Elliptic N=7 · 58 MHz LP",
        "title": "7th-Order 58 MHz RF Elliptic Lowpass (Q_L=130, Q_C=300)",
        "badge": "RF Passive LC",
        "summary": (
            "50 Ω harmonic-suppression filter synthesized via exact algebraic Darlington/Fujisawa "
            "zero-shifting extraction. Demonstrates finite coil Q_L=130 and capacitor Q_C=300 "
            "passband corner rounding & notch filling against the ideal Base S21/S11 overlay."
        ),
        "specs": "Elliptic LP · N=7 · fc=58 MHz · Rp=0.08 dB · Rs=50 dB · R0=50 Ω · Min Inductor (π) · Q_L=130, Q_C=300",
        "cli": (
            "filterbench design --approx elliptic --type lowpass --order 7 "
            "--cutoff 58e6 --rp 0.08 --rs 50 --lc --r0 50 --lc-q 130 --lc-q-cap 300 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "elliptic", "ftype": "lowpass",
            "order": 7, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 58e6, "rp_db": 0.08, "rs_db": 50.0,
            "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 130.0, "use_qc": True, "qc": 300.0,
            "q_const": True, "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "bw5_1k",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Butterworth N=5 · 1 kHz LP (E24)",
        "title": "5th-Order 1 kHz Butterworth LC Lowpass (E24 Parts)",
        "badge": "E-Series Snapping",
        "summary": (
            "Classic maximally-flat 5th-order LC lowpass snapped to off-the-shelf IEC 60063 E24 "
            "standard values for both inductors and capacitors."
        ),
        "specs": "Butterworth LP · N=5 · fc=1 kHz · R0=50 Ω · L: E24 · C: E24",
        "cli": (
            "filterbench design --approx butterworth --type lowpass --order 5 "
            "--cutoff 1000 --lc --r0 50 --lc-eseries E24"
        ),
        "params": {
            "domain": "analog", "approx": "butterworth", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 1000.0, "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": False, "use_qc": False, "q_const": True,
            "eseries_l": "E24", "eseries_c": "E24",
        },
    },
    {
        "key": "cheb5_10m",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Cheb-I N=5 · 10 MHz LP",
        "title": "5th-Order 10 MHz HF Chebyshev-I Lowpass (Rp=0.1 dB)",
        "badge": "HF Lowpass",
        "summary": (
            "Tight 0.1 dB equiripple HF lowpass filter (50 Ω, Q_L=120) for transmitter PA "
            "second-harmonic attenuation with low passband return loss."
        ),
        "specs": "Chebyshev I LP · N=5 · fc=10 MHz · Rp=0.1 dB · R0=50 Ω · Q_L=120",
        "cli": (
            "filterbench design --approx chebyshev1 --type lowpass --order 5 "
            "--cutoff 10e6 --rp 0.1 --lc --r0 50 --lc-q 120 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 10e6, "rp_db": 0.1, "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 120.0, "use_qc": False, "q_const": True,
            "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "ellip5_100m_hp",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Elliptic N=5 · 100 MHz HP",
        "title": "5th-Order 100 MHz VHF Elliptic Highpass (Q_L=100, Q_C=250)",
        "badge": "VHF Highpass",
        "summary": (
            "Steep 5th-order Elliptic highpass ladder blocking below-100 MHz interference "
            "using finite transmission-zero traps with realistic VHF Q losses."
        ),
        "specs": "Elliptic HP · N=5 · fc=100 MHz · Rp=0.1 dB · Rs=45 dB · R0=50 Ω · Q_L=100, Q_C=250",
        "cli": (
            "filterbench design --approx elliptic --type highpass --order 5 "
            "--cutoff 100e6 --rp 0.1 --rs 45 --lc --r0 50 --lc-q 100 --lc-q-cap 250 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "elliptic", "ftype": "highpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 100e6, "rp_db": 0.1, "rs_db": 45.0,
            "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 100.0, "use_qc": True, "qc": 250.0,
            "q_const": True, "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "cheb2_7_145m",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Cheb-II N=7 · 145 MHz VHF LP",
        "title": "7th-Order 145 MHz VHF Chebyshev-II Lowpass (Rs=60 dB)",
        "badge": "VHF Lowpass",
        "summary": (
            "Maximally flat passband with 60 dB equiripple stopband notches synthesized via "
            "Darlington zero-shifting — ideal when passband ripple is unacceptable."
        ),
        "specs": "Chebyshev II LP · N=7 · fc=145 MHz · Rs=60 dB · R0=50 Ω · Q_L=150, Q_C=300",
        "cli": (
            "filterbench design --approx chebyshev2 --type lowpass --order 7 "
            "--cutoff 145e6 --rs 60 --lc --r0 50 --lc-q 150 --lc-q-cap 300 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev2", "ftype": "lowpass",
            "order": 7, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 145e6, "rs_db": 60.0, "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 150.0, "use_qc": True, "qc": 300.0,
            "q_const": True, "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "st_bessel5_1m",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Singly-Term Bessel N=5 · 1 MHz",
        "title": "5th-Order 1 MHz Singly-Terminated Bessel LP (Load-Term)",
        "badge": "Singly-Term LC",
        "summary": (
            "Linear-phase pulse-shaping Bessel LC ladder driven by a low-impedance voltage source "
            "(R_S=0) into a 50 Ω load, extracted via exact Cauer-I continued fractions."
        ),
        "specs": "Bessel LP · N=5 · fc=1 MHz · Singly-Terminated (Load) · R_L=50 Ω",
        "cli": (
            "filterbench design --approx bessel --type lowpass --order 5 "
            "--cutoff 1e6 --lc --st load --r0 50"
        ),
        "params": {
            "domain": "analog", "approx": "bessel", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 1e6, "analog_mode": "st_load", "r0": 50.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
        },
    },

    # ---- Analog · Passive LC (BP / BS) ----
    {
        "key": "cheb4_742k",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Cheb-I N=4 · 742 kHz IF BP",
        "title": "4th-Order 742 kHz Chebyshev-I IF Bandpass (50 Ω)",
        "badge": "IF Bandpass",
        "summary": (
            "IF selectivity bandpass filter spanning 576 kHz to 956 kHz (380 kHz BW) with 0.2 dB "
            "passband ripple and realistic Q_L=150 inductor losses."
        ),
        "specs": "Chebyshev I BP · N=4 · f1=576 kHz · f2=956 kHz · Rp=0.2 dB · R0=50 Ω · Q_L=150",
        "cli": (
            "filterbench design --approx chebyshev1 --type bandpass --order 4 "
            "--cutoff 576e3 --cutoff2 956e3 --rp 0.2 --lc --r0 50 --lc-q 150 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "bandpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 576000.0, "cutoff2_hz": 956000.0, "rp_db": 0.2,
            "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 150.0, "use_qc": False, "q_const": True,
            "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "coupled_shunt_c_742k",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Cheb-I N=4 · 742 kHz Shunt-C BP",
        "title": "4th-Order 742 kHz Chebyshev-I Coupled-Resonator Shunt-C BP",
        "badge": "Coupled Shunt-C",
        "summary": (
            "Identical-inductor 4th-order Chebyshev-I bandpass (f0=742 kHz, BW=380 kHz, Rp=0.2 dB) "
            "using series LC resonators coupled by shunt K-inverter capacitors with matched 50 Ω ports."
        ),
        "specs": "Chebyshev I Coupled Shunt-C BP · N=4 · 576–956 kHz · Rp=0.2 dB · R0=50 Ω",
        "cli": (
            "filterbench design --approx chebyshev1 --type bandpass --order 4 "
            "--cutoff 576100 --cutoff2 956100 --rp 0.2 --lc --lc-coupled shunt-c --r0 50"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "bandpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 576100.0, "cutoff2_hz": 956100.0, "rp_db": 0.2,
            "analog_mode": "lc_coupled_shunt_c", "r0": 50.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
            "balanced": False, "coupled_auto_l": True, "end_coupled": False, "swap_end_lc": False,
        },
    },
    {
        "key": "coupled_series_c_10m7",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Cheb-I N=3 · 10.7 MHz Series-C BP",
        "title": "3rd-Order 10.7 MHz End-Coupled Series-C RF Bandpass",
        "badge": "Coupled Series-C",
        "summary": (
            "Top-capacitively coupled 10.7 MHz IF bandpass with three identical shunt coils "
            "and capacitive end-coupling inverters (Q_L=150, Q_C=300)."
        ),
        "specs": "Chebyshev I Series-C End-Coupled BP · N=3 · 10.2–11.2 MHz · Rp=0.2 dB · R0=50 Ω",
        "cli": (
            "filterbench design --approx chebyshev1 --type bandpass --order 3 "
            "--cutoff 10.2e6 --cutoff2 11.2e6 --rp 0.2 --lc --lc-coupled series-c --lc-end-coupled --r0 50 --lc-q 150 --lc-q-cap 300 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "bandpass",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 10.2e6, "cutoff2_hz": 11.2e6, "rp_db": 0.2,
            "analog_mode": "lc_coupled_series_c", "r0": 50.0,
            "use_ql": True, "ql": 150.0, "use_qc": True, "qc": 300.0, "q_const": True,
            "eseries_l": None, "eseries_c": None,
            "balanced": False, "coupled_auto_l": True, "end_coupled": True, "swap_end_lc": False,
        },
    },
    {
        "key": "equal_l_bw3_10m7",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "BW N=3 · 10.7 MHz Equal-L BP",
        "title": "3rd-Order 10.7 MHz Equal-Inductor Norton Bandpass (Balanced)",
        "badge": "Equal-L Norton",
        "summary": (
            "Exact Norton-transformed Butterworth bandpass where all three coils share one identical "
            "inductance (|ΔG_T| < 1e-13 dB vs classical BP) shown in balanced differential mode."
        ),
        "specs": "Butterworth Equal-L BP (Balanced) · N=3 · 9.7–11.8 MHz · R0=50 Ω",
        "cli": (
            "filterbench design --approx butterworth --type bandpass --order 3 "
            "--cutoff 9.7e6 --cutoff2 11.8e6 --lc --lc-coupled equal-l --lc-balanced --r0 50"
        ),
        "params": {
            "domain": "analog", "approx": "butterworth", "ftype": "bandpass",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 9.7e6, "cutoff2_hz": 11.8e6,
            "analog_mode": "lc_equal_l", "r0": 50.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
            "balanced": True,
        },
    },
    {
        "key": "bw3_10m7_bp",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Butterworth N=3 · 10.7 MHz BP",
        "title": "3rd-Order 10.7 MHz FM IF Butterworth Bandpass",
        "badge": "FM IF BP",
        "summary": (
            "Classic 10.7 MHz FM receiver intermediate-frequency bandpass (9.7–11.8 MHz) "
            "demonstrating series and shunt resonator tanks with Q_L=180."
        ),
        "specs": "Butterworth BP · N=3 · 9.7–11.8 MHz · R0=50 Ω · Q_L=180",
        "cli": (
            "filterbench design --approx butterworth --type bandpass --order 3 "
            "--cutoff 9.7e6 --cutoff2 11.8e6 --lc --r0 50 --lc-q 180 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "butterworth", "ftype": "bandpass",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 9.7e6, "cutoff2_hz": 11.8e6,
            "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 180.0, "use_qc": False, "q_const": True,
            "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "ellip3_fm_bs",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Elliptic N=3 · 88–108 MHz FM BS",
        "title": "3rd-Order 88–108 MHz FM Broadcast Trap (Elliptic Bandstop)",
        "badge": "FM Notch Trap",
        "summary": (
            "SDR front-end FM broadcast rejection trap suppressing 88–108 MHz stations by >40 dB "
            "while passing HF and VHF airband cleanly."
        ),
        "specs": "Elliptic BS · N=3 · 88–108 MHz · Rp=0.2 dB · Rs=40 dB · R0=50 Ω · Q_L=120, Q_C=300",
        "cli": (
            "filterbench design --approx elliptic --type bandstop --order 3 "
            "--cutoff 88e6 --cutoff2 108e6 --rp 0.2 --rs 40 --lc --r0 50 --lc-q 120 --lc-q-cap 300 --lc-q-const"
        ),
        "params": {
            "domain": "analog", "approx": "elliptic", "ftype": "bandstop",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 88e6, "cutoff2_hz": 108e6, "rp_db": 0.2, "rs_db": 40.0,
            "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 120.0, "use_qc": True, "qc": 300.0,
            "q_const": True, "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "cheb3_60hz_bs",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Cheb-I N=3 · 60 Hz Hum Trap",
        "title": "3rd-Order 60 Hz Mains Hum Rejection Bandstop (600 Ω)",
        "badge": "Audio Notch",
        "summary": (
            "600 Ω line-level passive bandstop filter rejecting 55–65 Hz power-line hum "
            "with sharp 0.5 dB ripple Chebyshev-I skirts."
        ),
        "specs": "Chebyshev I BS · N=3 · 55–65 Hz · Rp=0.5 dB · R0=600 Ω",
        "cli": (
            "filterbench design --approx chebyshev1 --type bandstop --order 3 "
            "--cutoff 55 --cutoff2 65 --rp 0.5 --lc --r0 600"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "bandstop",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 55.0, "cutoff2_hz": 65.0, "rp_db": 0.5,
            "analog_mode": "lc_pi", "r0": 600.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
        },
    },

    # ---- Analog · Active Op-Amp ----
    {
        "key": "active_asym",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active 3×5 Asym Cheb-II BP",
        "title": "Active Op-Amp 3×5 Asymmetrical Chebyshev-II Bandpass",
        "badge": "Active Op-Amp",
        "summary": (
            "Cascaded 3rd-order LP leg and 5th-order HP leg (realized order 8) for unequal upper "
            "and lower stopband skirts with verified SPICE export."
        ),
        "specs": "Chebyshev II Asym BP · N=3+5 (8) · 1–3 kHz · Rs=40 dB · Active Cascade (C=10 nF)",
        "cli": (
            "filterbench design --approx chebyshev2 --type bandpass --asym --order 3 "
            "--order-hi 5 --cutoff 1000 --cutoff2 3000 --rs 40 --components --cap 10e-9"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev2", "ftype": "bandpass",
            "order": 3, "auto_order": False, "asymmetric": True, "order_hi": 5,
            "cutoff_hz": 1000.0, "cutoff2_hz": 3000.0, "rs_db": 40.0,
            "analog_mode": "active", "cap_nf": 10.0,
        },
    },
    {
        "key": "active_bessel4_20k",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active Bessel N=4 · 20 kHz Audio",
        "title": "Active 4th-Order 20 kHz Audio Bessel Lowpass (Linear Phase)",
        "badge": "Audio DAC LP",
        "summary": (
            "Two-stage Sallen-Key Bessel reconstruction filter for audio DAC output with "
            "maximally flat group delay and virtually zero step overshoot."
        ),
        "specs": "Bessel LP · N=4 · fc=20 kHz · Active Sallen-Key Cascade (C=2.2 nF)",
        "cli": (
            "filterbench design --approx bessel --type lowpass --order 4 "
            "--cutoff 20000 --components --cap 2.2e-9"
        ),
        "params": {
            "domain": "analog", "approx": "bessel", "ftype": "lowpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 20000.0, "analog_mode": "active", "cap_nf": 2.2,
        },
    },
    {
        "key": "active_ellip5_3k4",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active Elliptic N=5 · 3.4 kHz Voice",
        "title": "Active 5th-Order 3.4 kHz Voice Anti-Aliasing Elliptic LP",
        "badge": "Telecom AA",
        "summary": (
            "Brick-wall telephony anti-aliasing filter (0.2 dB passband ripple, 60 dB stopband) "
            "combining buffered RC and active Notch biquad sections."
        ),
        "specs": "Elliptic LP · N=5 · fc=3.4 kHz · Rp=0.2 dB · Rs=60 dB · Active Cascade (C=10 nF)",
        "cli": (
            "filterbench design --approx elliptic --type lowpass --order 5 "
            "--cutoff 3400 --rp 0.2 --rs 60 --components --cap 10e-9"
        ),
        "params": {
            "domain": "analog", "approx": "elliptic", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 3400.0, "rp_db": 0.2, "rs_db": 60.0,
            "analog_mode": "active", "cap_nf": 10.0,
        },
    },
    {
        "key": "active_leg6_1k",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active Legendre N=6 · 1 kHz LP",
        "title": "Active 6th-Order 1 kHz Legendre (Optimum-L) Lowpass",
        "badge": "Optimum-L",
        "summary": (
            "Steepest monotonic all-pole roll-off without passband ripple (Papoulis Optimum-L), "
            "realized as three cascaded Sallen-Key op-amp sections."
        ),
        "specs": "Legendre LP · N=6 · fc=1 kHz · Active Sallen-Key Cascade (C=10 nF)",
        "cli": (
            "filterbench design --approx legendre --type lowpass --order 6 "
            "--cutoff 1000 --components --cap 10e-9"
        ),
        "params": {
            "domain": "analog", "approx": "legendre", "ftype": "lowpass",
            "order": 6, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 1000.0, "analog_mode": "active", "cap_nf": 10.0,
        },
    },

    # ---- Digital · IIR ----
    {
        "key": "iir_ellip_8k",
        "group": "Digital · IIR",
        "preset_label": "IIR Elliptic N=5 · 8 kHz LP",
        "title": "Digital IIR 5th-Order Elliptic Audio Lowpass (fs=48 kHz)",
        "badge": "Digital IIR",
        "summary": (
            "Prewarped bilinear IIR filter with 8 kHz cutoff at 48 kHz sample rate (0.3 dB ripple, "
            "60 dB stopband). Inspect z-plane poles/zeros inside the unit circle."
        ),
        "specs": "Digital IIR · Elliptic LP · N=5 · fc=8 kHz · fs=48 kHz · Bilinear · Rp=0.3 dB · Rs=60 dB",
        "cli": (
            "filterbench iir --approx elliptic --type lowpass --order 5 "
            "--cutoff 8000 --fs 48000 --rp 0.3 --rs 60 --method bilinear"
        ),
        "params": {
            "domain": "iir", "approx": "elliptic", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 8000.0, "rp_db": 0.3, "rs_db": 60.0,
            "fs_hz": 48000.0, "iir_method": "bilinear",
        },
    },
    {
        "key": "iir_cheb4_voice_bp",
        "group": "Digital · IIR",
        "preset_label": "IIR Cheb-I N=4 · Voice BP",
        "title": "Digital IIR 4th-Order 300–3400 Hz Speech Bandpass (16 kHz)",
        "badge": "Speech DSP",
        "summary": (
            "Standard narrowband speech channel bandpass filter at 16 kHz sample rate using "
            "bilinear prewarping with 0.5 dB passband ripple."
        ),
        "specs": "Digital IIR · Chebyshev I BP · N=4 · 300–3400 Hz · fs=16 kHz · Bilinear · Rp=0.5 dB",
        "cli": (
            "filterbench iir --approx chebyshev1 --type bandpass --order 4 "
            "--cutoff 300 --cutoff2 3400 --rp 0.5 --fs 16000 --method bilinear"
        ),
        "params": {
            "domain": "iir", "approx": "chebyshev1", "ftype": "bandpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 300.0, "cutoff2_hz": 3400.0, "rp_db": 0.5,
            "fs_hz": 16000.0, "iir_method": "bilinear",
        },
    },
    {
        "key": "iir_bw4_matchedz",
        "group": "Digital · IIR",
        "preset_label": "IIR Butterworth N=4 · Matched-Z",
        "title": "Digital IIR 4th-Order 2 kHz Butterworth LP (Matched-Z)",
        "badge": "Matched-Z IIR",
        "summary": (
            "Direct s-to-z pole/zero mapping (z = exp(sT)) with Nyquist-bounded gain anchor, "
            "comparing sampled mapping against bilinear frequency warping."
        ),
        "specs": "Digital IIR · Butterworth LP · N=4 · fc=2 kHz · fs=48 kHz · Matched-Z",
        "cli": (
            "filterbench iir --approx butterworth --type lowpass --order 4 "
            "--cutoff 2000 --fs 48000 --method matched-z"
        ),
        "params": {
            "domain": "iir", "approx": "butterworth", "ftype": "lowpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 2000.0, "fs_hz": 48000.0, "iir_method": "matched-z",
        },
    },

    # ---- Digital · FIR ----
    {
        "key": "fir_kaiser_bp",
        "group": "Digital · FIR",
        "preset_label": "FIR Kaiser 99-Tap BP (3–9 kHz)",
        "title": "Digital FIR Linear-Phase Kaiser Bandpass (99 Taps)",
        "badge": "Digital FIR",
        "summary": (
            "Exact linear-phase Type-I windowed-sinc FIR bandpass filter (3–9 kHz at 48 kHz) "
            "with Kaiser β=6.5 shaping and flat constant group delay of 49 samples."
        ),
        "specs": "Digital FIR · Bandpass · 99 taps · 3–9 kHz · fs=48 kHz · Kaiser β=6.5",
        "cli": (
            "filterbench fir --type bandpass --taps 99 --cutoff 3000 "
            "--cutoff2 9000 --fs 48000 --window kaiser --beta 6.5"
        ),
        "params": {
            "domain": "fir", "ftype": "bandpass",
            "cutoff_hz": 3000.0, "cutoff2_hz": 9000.0, "fs_hz": 48000.0,
            "fir_taps": 99, "fir_window": "kaiser", "kaiser_beta": 6.5,
        },
    },
    {
        "key": "fir_blackman65_lp",
        "group": "Digital · FIR",
        "preset_label": "FIR Blackman 65-Tap · 4 kHz LP",
        "title": "Digital FIR 65-Tap Blackman Lowpass (4 kHz, fs=48 kHz)",
        "badge": "Low-Sidelobe FIR",
        "summary": (
            "High-attenuation Blackman-windowed linear-phase lowpass filter (~74 dB stopband "
            "rejection, 32-sample constant delay) for clean decimation."
        ),
        "specs": "Digital FIR · Lowpass · 65 taps · fc=4 kHz · fs=48 kHz · Blackman",
        "cli": (
            "filterbench fir --type lowpass --taps 65 --cutoff 4000 --fs 48000 --window blackman"
        ),
        "params": {
            "domain": "fir", "ftype": "lowpass",
            "cutoff_hz": 4000.0, "fs_hz": 48000.0,
            "fir_taps": 65, "fir_window": "blackman",
        },
    },
    {
        "key": "fir_hamming101_bs",
        "group": "Digital · FIR",
        "preset_label": "FIR Hamming 101-Tap · 4–6 kHz BS",
        "title": "Digital FIR 101-Tap Hamming Bandstop Notch (4–6 kHz)",
        "badge": "FIR Notch",
        "summary": (
            "Linear-phase Type-I odd-length FIR bandstop suppressing a 4–6 kHz interference "
            "band with zero phase distortion in the surrounding audio spectrum."
        ),
        "specs": "Digital FIR · Bandstop · 101 taps · 4–6 kHz · fs=48 kHz · Hamming",
        "cli": (
            "filterbench fir --type bandstop --taps 101 --cutoff 4000 "
            "--cutoff2 6000 --fs 48000 --window hamming"
        ),
        "params": {
            "domain": "fir", "ftype": "bandstop",
            "cutoff_hz": 4000.0, "cutoff2_hz": 6000.0, "fs_hz": 48000.0,
            "fir_taps": 101, "fir_window": "hamming",
        },
    },
]


BUILTIN_KEYS: frozenset[str] = frozenset(p["key"] for p in BUILTIN_PRESETS)


def is_builtin_preset(key: str | None) -> bool:
    """Return True if ``key`` belongs to a protected built-in preset."""
    return bool(key) and key in BUILTIN_KEYS


def default_user_presets_path() -> Path:
    """Default per-user JSON store for custom presets (portable folder when frozen)."""
    from .runtime import portable_data_dir

    pdir = portable_data_dir()
    if pdir is not None:
        return pdir / "presets.json"
    return Path.home() / ".config" / "filterbench" / "presets.json"


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "preset"


def load_user_presets(path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load custom user presets from disk (returns [] if missing/unreadable)."""
    p = Path(path) if path is not None else default_user_presets_path()
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    if not isinstance(raw, list):
        return []
    valid: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        key = item.get("key")
        title = item.get("title")
        params = item.get("params")
        if not (isinstance(key, str) and key and isinstance(title, str) and title and isinstance(params, dict)):
            continue
        try:
            norm = validate_project_dict({"schema_version": 1, "name": title, "params": params})["params"]
        except ValueError:
            continue
        group = item.get("group") if isinstance(item.get("group"), str) and item.get("group") else "Custom User Presets"
        valid.append(
            {
                "key": key,
                "group": group,
                "preset_label": str(item.get("preset_label") or title)[:34],
                "title": title,
                "badge": str(item.get("badge") or "User Preset"),
                "summary": str(item.get("summary") or "Custom user-saved FilterBench preset."),
                "specs": str(item.get("specs") or ""),
                "cli": str(item.get("cli") or ""),
                "params": norm,
                "is_user": True,
            }
        )
    return valid


def _write_user_presets(items: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(items, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".fb_presets_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def save_user_preset(
    name: str,
    group: str,
    params: dict[str, Any],
    *,
    summary: str = "",
    specs: str = "",
    cli: str = "",
    path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and save a custom preset into the user's preset store."""
    clean_name = name.strip()
    if not clean_name:
        raise ValueError("Preset name cannot be empty.")
    merged = default_params()
    merged.update(params)
    validated_params = validate_project_dict({"schema_version": 1, "name": clean_name, "params": merged})["params"]

    store_path = Path(path) if path is not None else default_user_presets_path()
    existing = load_user_presets(store_path)
    used_keys = {e["key"] for e in BUILTIN_PRESETS} | {e["key"] for e in existing}

    base_key = f"user_{_slugify(clean_name)}"
    key = base_key
    suffix = 2
    while key in used_keys:
        key = f"{base_key}_{suffix}"
        suffix += 1

    clean_group = group.strip() or "Custom User Presets"
    entry: dict[str, Any] = {
        "key": key,
        "group": clean_group,
        "preset_label": clean_name[:34],
        "title": clean_name,
        "badge": "User Preset",
        "summary": summary.strip() or "Custom user-saved FilterBench preset.",
        "specs": specs.strip(),
        "cli": cli.strip(),
        "params": validated_params,
        "is_user": True,
    }
    existing.append(entry)
    _write_user_presets(existing, store_path)
    return entry


def delete_user_preset(key: str, path: str | Path | None = None) -> bool:
    """Delete a custom user preset by key; built-in presets are always protected."""
    if is_builtin_preset(key):
        return False
    store_path = Path(path) if path is not None else default_user_presets_path()
    existing = load_user_presets(store_path)
    kept = [item for item in existing if item["key"] != key]
    if len(kept) == len(existing):
        return False
    _write_user_presets(kept, store_path)
    return True


def all_presets(user_presets_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Return built-in presets followed by custom user presets."""
    return list(BUILTIN_PRESETS) + load_user_presets(user_presets_path)


def grouped_presets(user_presets_path: str | Path | None = None) -> list[tuple[str, list[dict[str, Any]]]]:
    """Return presets grouped by category in canonical display order."""
    items = all_presets(user_presets_path)
    buckets: dict[str, list[dict[str, Any]]] = {g: [] for g in PRESET_GROUPS}
    for item in items:
        g = item.get("group", "Custom User Presets")
        buckets.setdefault(g, []).append(item)
    return [(g, lst) for g, lst in buckets.items() if lst]
