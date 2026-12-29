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
        "title": "7th-order elliptic RF lowpass, 58 MHz (Q_L=130, Q_C=300)",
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
        "title": "5th-order Butterworth LC lowpass, 1 kHz (E24 parts)",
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
        "title": "5th-order Chebyshev-I HF lowpass, 10 MHz (Rp=0.1 dB)",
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
        "title": "5th-order elliptic VHF highpass, 100 MHz (Q_L=100, Q_C=250)",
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
        "title": "7th-order Chebyshev-II VHF lowpass, 145 MHz (Rs=60 dB)",
        "badge": "VHF Lowpass",
        "summary": (
            "Maximally flat passband (−3 dB ≈ 88 MHz) with 60 dB equiripple stopband starting at "
            "the 145 MHz stopband edge, synthesized via Darlington zero-shifting — ideal when passband ripple is unacceptable."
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
        "title": "5th-order singly-terminated Bessel lowpass, 1 MHz (load-term)",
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
    {
        "key": "st_cheb1_5_1m_cur",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Singly-Term Cheb-I N=5 · 1 MHz (I-src)",
        "title": "5th-order singly-terminated Chebyshev-I lowpass, 1 MHz (current-driven)",
        "badge": "Singly-Term (I)",
        "summary": (
            "Open-source current-driven (R_S=∞) 5th-order Chebyshev-I LC ladder into 50 Ω load. "
            "Starts with a shunt capacitor (C1) and verifies exact transimpedance |Z_t| in dB·Ω."
        ),
        "specs": "Chebyshev I LP · N=5 · fc=1 MHz · Rp=0.5 dB · Singly-Terminated (Current) · R_L=50 Ω",
        "cli": (
            "filterbench design --approx chebyshev1 --type lowpass --order 5 "
            "--cutoff 1e6 --rp 0.5 --lc --st current --r0 50"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 1e6, "rp_db": 0.5, "analog_mode": "st_current", "r0": 50.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "st_bw4_10k_src",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Singly-Term BW N=4 · 10 kHz HP (Src)",
        "title": "4th-order singly-terminated Butterworth highpass, 10 kHz (source-terminated)",
        "badge": "Singly-Term (Src)",
        "summary": (
            "Open-load (R_L=∞) 4th-order Butterworth highpass driven from a 600 Ω source "
            "into a high-impedance stage, ending in a shunt inductor with exact |H(fc)| = -3.01 dB."
        ),
        "specs": "Butterworth HP · N=4 · fc=10 kHz · Singly-Terminated (Source) · R_S=600 Ω · R_L=∞",
        "cli": (
            "filterbench design --approx butterworth --type highpass --order 4 "
            "--cutoff 10000 --lc --st source --r0 600"
        ),
        "params": {
            "domain": "analog", "approx": "butterworth", "ftype": "highpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 10000.0, "analog_mode": "st_source", "r0": 600.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
        },
    },
    {
        "key": "st_cheb1_15_10m_load",
        "group": "Analog · Passive LC (LP / HP)",
        "preset_label": "Singly-Term Cheb-I N=15 · 10 MHz",
        "title": "15th-order singly-terminated Chebyshev-I lowpass, 10 MHz (load-terminated)",
        "badge": "High-Order ST",
        "summary": (
            "High-order (N=15) brick-wall singly-terminated Chebyshev-I ladder into 50 Ω load "
            "(R_S=0), synthesized with factor-tree Cauer-I extraction without polynomial overflow."
        ),
        "specs": "Chebyshev I LP · N=15 · fc=10 MHz · Rp=0.5 dB · Singly-Terminated (Load) · R_L=50 Ω",
        "cli": (
            "filterbench design --approx chebyshev1 --type lowpass --order 15 "
            "--cutoff 1e7 --rp 0.5 --lc --st load --r0 50"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "lowpass",
            "order": 15, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 1e7, "rp_db": 0.5, "analog_mode": "st_load", "r0": 50.0,
            "use_ql": False, "use_qc": False, "eseries_l": None, "eseries_c": None,
        },
    },

    # ---- Analog · Passive LC (BP / BS) ----
    {
        "key": "cheb4_742k",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Cheb-I N=4 · 742 kHz IF BP",
        "title": "4th-order Chebyshev-I IF bandpass, 742 kHz (50 Ω)",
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
        "title": "4th-order Chebyshev-I coupled-resonator shunt-C bandpass, 742 kHz",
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
        "title": "3rd-order end-coupled series-C RF bandpass, 10.7 MHz",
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
        "title": "3rd-order equal-inductor Norton bandpass, 10.7 MHz (balanced)",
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
        "title": "3rd-order Butterworth FM IF bandpass, 10.7 MHz",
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
        "title": "3rd-order elliptic FM broadcast trap, 88–108 MHz (bandstop)",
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
        "title": "3rd-order 60 Hz mains hum rejection bandstop (600 Ω)",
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
    {
        "key": "cheb3_vhf_airband_bp",
        "group": "Analog · Passive LC (BP / BS)",
        "preset_label": "Cheb-I N=3 · 118–137 MHz Airband BP",
        "title": "3rd-order Chebyshev-I VHF airband bandpass, 118–137 MHz (finite Q + E24)",
        "badge": "VHF Airband",
        "summary": (
            "50 Ω VHF aviation receiver front-end bandpass (118–137 MHz, Rp=0.1 dB, realized order 6) "
            "combining finite Q_L=140, Q_C=300 losses with IEC E24 standard-value snapping."
        ),
        "specs": "Chebyshev I BP · N=3 (6) · 118–137 MHz · Rp=0.1 dB · R0=50 Ω · Q_L=140, Q_C=300 · E24",
        "cli": (
            "filterbench design --approx chebyshev1 --type bandpass --order 3 "
            "--cutoff 118e6 --cutoff2 137e6 --rp 0.1 --lc --r0 50 --lc-topology pi "
            "--lc-q 140 --lc-q-cap 300 --lc-q-const --lc-eseries E24"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev1", "ftype": "bandpass",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 118e6, "cutoff2_hz": 137e6, "rp_db": 0.1,
            "analog_mode": "lc_pi", "r0": 50.0,
            "use_ql": True, "ql": 140.0, "use_qc": True, "qc": 300.0,
            "q_const": True, "eseries_l": "E24", "eseries_c": "E24",
        },
    },

    # ---- Analog · Active Op-Amp ----
    {
        "key": "active_asym",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active 3×5 Asym Cheb-II BP",
        "title": "Active op-amp 3×5 asymmetrical Chebyshev-II bandpass",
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
        "title": "Active 4th-order Bessel audio lowpass, 20 kHz (linear phase)",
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
        "title": "Active 5th-order elliptic voice anti-aliasing lowpass, 3.4 kHz",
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
        "title": "Active 6th-order Legendre (Optimum-L) lowpass, 1 kHz",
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
    {
        "key": "active_bw4_1k_mains_notch",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active BW N=4 · 1 kHz + 50/150 Hz Notch",
        "title": "Active 4th-order Butterworth lowpass, 1 kHz (50/150 Hz mains notches)",
        "badge": "Mains Notches",
        "summary": (
            "Precision instrumentation lowpass (1 kHz Butterworth) augmented with user-defined "
            "Q=15 biquad transmission zeros at 50 Hz and 150 Hz to strip AC mains fundamental and 3rd harmonic."
        ),
        "specs": "Butterworth LP · N=4 (+2 notches) · fc=1 kHz · Notches 50, 150 Hz (Q=15) · Active (C=10 nF)",
        "cli": (
            "filterbench design --approx butterworth --type lowpass --order 4 "
            "--cutoff 1000 --notch-hz 50,150 --notch-q 15 --components --cap 1e-8"
        ),
        "params": {
            "domain": "analog", "approx": "butterworth", "ftype": "lowpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 1000.0, "analog_mode": "active", "cap_nf": 10.0,
            "notch_hz": "50, 150", "notch_q": 15.0,
        },
    },
    {
        "key": "active_gauss5_10k",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active Gaussian N=5 · 10 kHz LP",
        "title": "Active 5th-order Gaussian lowpass, 10 kHz (minimal ringing)",
        "badge": "Minimal Ringing",
        "summary": (
            "5th-order Gaussian pulse-shaping active cascade with virtually zero step overshoot "
            "and sub-2% impulse ringing, ideal for oscilloscope and time-domain transient paths."
        ),
        "specs": "Gaussian LP · N=5 · fc=10 kHz · Active Cascade (C=4.7 nF)",
        "cli": (
            "filterbench design --approx gaussian --type lowpass --order 5 "
            "--cutoff 10000 --components --cap 4.7e-9"
        ),
        "params": {
            "domain": "analog", "approx": "gaussian", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 10000.0, "analog_mode": "active", "cap_nf": 4.7,
        },
    },
    {
        "key": "active_cheb2_5_80hz_hp",
        "group": "Analog · Active Op-Amp",
        "preset_label": "Active Cheb-II N=5 · 80 Hz Rumble HP",
        "title": "Active 5th-order Chebyshev-II highpass, 80 Hz (subsonic rumble filter)",
        "badge": "Subsonic HP",
        "summary": (
            "Flat-passband 80 Hz subsonic rumble filter combining a 1st-order CR stage with "
            "two active notch sections placing 50 dB stopband zeros below 80 Hz."
        ),
        "specs": "Chebyshev II HP · N=5 · fc=80 Hz · Rs=50 dB · Active Cascade (C=100 nF)",
        "cli": (
            "filterbench design --approx chebyshev2 --type highpass --order 5 "
            "--cutoff 80 --rs 50 --components --cap 1e-7"
        ),
        "params": {
            "domain": "analog", "approx": "chebyshev2", "ftype": "highpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 80.0, "rs_db": 50.0, "analog_mode": "active", "cap_nf": 100.0,
        },
    },

    # ---- Digital · IIR ----
    {
        "key": "iir_ellip_8k",
        "group": "Digital · IIR",
        "preset_label": "IIR Elliptic N=5 · 8 kHz LP",
        "title": "Digital IIR 5th-order elliptic audio lowpass, 8 kHz (fs=48 kHz)",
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
        "title": "Digital IIR 4th-order speech bandpass, 300–3400 Hz (fs=16 kHz)",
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
        "title": "Digital IIR 4th-order Butterworth lowpass, 2 kHz (Matched-Z)",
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
    {
        "key": "iir_bessel4_4k_step",
        "group": "Digital · IIR",
        "preset_label": "IIR Bessel N=4 · 4 kHz (Step-Inv)",
        "title": "Digital IIR 4th-order Bessel lowpass, 4 kHz (step-invariant, fs=48 kHz)",
        "badge": "Step-Invariant",
        "summary": (
            "Zero-order-hold (step-invariant) 4th-order Bessel IIR filter reproducing the exact "
            "analog step response at every 48 kHz sample without bilinear frequency warping."
        ),
        "specs": "Digital IIR · Bessel LP · N=4 · fc=4 kHz · fs=48 kHz · Step-Invariant",
        "cli": (
            "filterbench iir --approx bessel --type lowpass --order 4 "
            "--cutoff 4000 --fs 48000 --method step-invariant"
        ),
        "params": {
            "domain": "iir", "approx": "bessel", "ftype": "lowpass",
            "order": 4, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 4000.0, "fs_hz": 48000.0, "iir_method": "step-invariant",
        },
    },
    {
        "key": "iir_cheb1_5_5k_imp",
        "group": "Digital · IIR",
        "preset_label": "IIR Cheb-I N=5 · 5 kHz (Imp-Inv)",
        "title": "Digital IIR 5th-order Chebyshev-I lowpass, 5 kHz (impulse-invariant, fs=48 kHz)",
        "badge": "Impulse-Invariant",
        "summary": (
            "Impulse-invariant 5th-order Chebyshev-I IIR filter (Rp=0.2 dB) constructed via exact "
            "partial-fraction residue mapping at fs=48 kHz."
        ),
        "specs": "Digital IIR · Chebyshev I LP · N=5 · fc=5 kHz · Rp=0.2 dB · fs=48 kHz · Impulse-Invariant",
        "cli": (
            "filterbench iir --approx chebyshev1 --type lowpass --order 5 "
            "--cutoff 5000 --rp 0.2 --fs 48000 --method impulse-invariant"
        ),
        "params": {
            "domain": "iir", "approx": "chebyshev1", "ftype": "lowpass",
            "order": 5, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 5000.0, "rp_db": 0.2, "fs_hz": 48000.0, "iir_method": "impulse-invariant",
        },
    },
    {
        "key": "iir_cheb2_50hz_mains_bs",
        "group": "Digital · IIR",
        "preset_label": "IIR Cheb-II · 50 Hz Mains BS (1 kHz)",
        "title": "Digital IIR Chebyshev-II 50 Hz mains notch, 48–52 Hz (fs=1 kHz)",
        "badge": "50 Hz DSP Notch",
        "summary": (
            "Narrow 48–52 Hz biomedical/sensor mains-rejection IIR bandstop (Rs=50 dB, realized "
            "order 6, 3 SOS sections) at fs=1000 Hz demonstrating sharp notch ring-down."
        ),
        "specs": "Digital IIR · Chebyshev II BS · N=3 (6) · 48–52 Hz · Rs=50 dB · fs=1 kHz · Bilinear",
        "cli": (
            "filterbench iir --approx chebyshev2 --type bandstop --order 3 "
            "--cutoff 48 --cutoff2 52 --rs 50 --fs 1000 --method bilinear"
        ),
        "params": {
            "domain": "iir", "approx": "chebyshev2", "ftype": "bandstop",
            "order": 3, "auto_order": False, "asymmetric": False,
            "cutoff_hz": 48.0, "cutoff2_hz": 52.0, "rs_db": 50.0,
            "fs_hz": 1000.0, "iir_method": "bilinear",
        },
    },

    # ---- Digital · FIR ----
    {
        "key": "fir_kaiser_bp",
        "group": "Digital · FIR",
        "preset_label": "FIR Kaiser 99-Tap BP (3–9 kHz)",
        "title": "Digital FIR linear-phase Kaiser bandpass, 3–9 kHz (99 taps)",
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
        "title": "Digital FIR Blackman lowpass, 4 kHz (65 taps, fs=48 kHz)",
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
        "title": "Digital FIR Hamming bandstop notch, 4–6 kHz (101 taps)",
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
    {
        "key": "fir_kaiser129_decim_lp",
        "group": "Digital · FIR",
        "preset_label": "FIR Kaiser 129-Tap · 5.5 kHz Decim LP",
        "title": "Digital FIR Kaiser anti-aliasing lowpass (129 taps, 5.5 kHz, fs=48 kHz)",
        "badge": "×4 Decimation",
        "summary": (
            "High-attenuation 129-tap Type-I Kaiser (β=8.0) anti-aliasing lowpass for ×4 decimation "
            "(48 → 12 kHz) with exact 64-sample linear delay and symmetric pre/post-ringing."
        ),
        "specs": "Digital FIR · Lowpass · 129 taps · fc=5.5 kHz · fs=48 kHz · Kaiser β=8.0",
        "cli": (
            "filterbench fir --type lowpass --taps 129 --cutoff 5500 "
            "--fs 48000 --window kaiser --beta 8.0"
        ),
        "params": {
            "domain": "fir", "ftype": "lowpass",
            "cutoff_hz": 5500.0, "fs_hz": 48000.0,
            "fir_taps": 129, "fir_window": "kaiser", "kaiser_beta": 8.0,
        },
    },
]


BUILTIN_KEYS: frozenset[str] = frozenset(p["key"] for p in BUILTIN_PRESETS)

PRESET_GROUPS_RU: dict[str, str] = {
    "Analog · Passive LC (LP / HP)": "Аналог. · Пассивн. LC (ФНЧ / ФВЧ)",
    "Analog · Passive LC (BP / BS)": "Аналог. · Пассивн. LC (ПФ / РФ)",
    "Analog · Active Op-Amp": "Аналог. · Активные (ОУ)",
    "Digital · IIR": "Цифровые · БИХ (IIR)",
    "Digital · FIR": "Цифровые · КИХ (FIR)",
    "Custom User Presets": "Пользовательские пресеты",
}

BUILTIN_PRESETS_RU: dict[str, dict[str, str]] = {
    "ellip7_58m": {
        "preset_label": "Эллипт. N=7 · 58 MHz ФНЧ",
        "title": "Эллиптический ВЧ ФНЧ 7-го порядка, 58 MHz (Q_L=130, Q_C=300)",
        "badge": "ВЧ пассивн. LC",
        "summary": (
            "50 Ω фильтр подавления гармоник, синтезированный точным алгебраическим методом "
            "Дарлингтона/Фудзисавы. Показывает влияние конечных Q_L=130 и Q_C=300 на скругление "
            "края полосы и заполнение нулей по сравнению с идеальным наложением S21/S11."
        ),
        "specs": "Эллиптический ФНЧ · N=7 · fc=58 MHz · Rp=0.08 dB · Rs=50 dB · R0=50 Ω · Мин. катушек (π) · Q_L=130, Q_C=300",
    },
    "bw5_1k": {
        "preset_label": "Баттерворт N=5 · 1 kHz ФНЧ (E24)",
        "title": "LC ФНЧ Баттерворта 5-го порядка, 1 kHz (ряд E24)",
        "badge": "Подбор ряда E",
        "summary": (
            "Классический максимально-плоский LC ФНЧ 5-го порядка с округлением номиналов "
            "катушек и конденсаторов к стандартному ряду IEC 60063 E24."
        ),
        "specs": "Баттерворт ФНЧ · N=5 · fc=1 kHz · R0=50 Ω · L: E24 · C: E24",
    },
    "cheb5_10m": {
        "preset_label": "Чебышёв I N=5 · 10 MHz ФНЧ",
        "title": "КВ ФНЧ Чебышёва I 5-го порядка, 10 MHz (Rp=0.1 dB)",
        "badge": "КВ ФНЧ",
        "summary": (
            "КВ ФНЧ с малыми пульсациями 0.1 dB (50 Ω, Q_L=120) для подавления второй "
            "гармоники передатчика с хорошим согласованием в полосе пропускания."
        ),
        "specs": "Чебышёв I ФНЧ · N=5 · fc=10 MHz · Rp=0.1 dB · R0=50 Ω · Q_L=120",
    },
    "ellip5_100m_hp": {
        "preset_label": "Эллипт. N=5 · 100 MHz ФВЧ",
        "title": "Эллиптический УКВ ФВЧ 5-го порядка, 100 MHz (Q_L=100, Q_C=250)",
        "badge": "УКВ ФВЧ",
        "summary": (
            "Крутой эллиптический ФВЧ 5-го порядка для подавления помех ниже 100 MHz "
            "с резонансными нулями передачи и реальными УКВ-потерями Q."
        ),
        "specs": "Эллиптический ФВЧ · N=5 · fc=100 MHz · Rp=0.1 dB · Rs=45 dB · R0=50 Ω · Q_L=100, Q_C=250",
    },
    "cheb2_7_145m": {
        "preset_label": "Чебышёв II N=7 · 145 MHz ФНЧ",
        "title": "УКВ ФНЧ Чебышёва II 7-го порядка, 145 MHz (Rs=60 dB)",
        "badge": "УКВ ФНЧ",
        "summary": (
            "Максимально гладкая полоса пропускания (−3 dB ≈ 88 MHz) и равноволновое заграждение "
            "60 dB от границы 145 MHz, синтезированное методом Дарлингтона — без пульсаций в полосе."
        ),
        "specs": "Чебышёв II ФНЧ · N=7 · fc=145 MHz · Rs=60 dB · R0=50 Ω · Q_L=150, Q_C=300",
    },
    "st_bessel5_1m": {
        "preset_label": "Однонагр. Бессель N=5 · 1 MHz",
        "title": "Однонагруженный ФНЧ Бесселя 5-го порядка, 1 MHz (нагрузка)",
        "badge": "Однонагр. LC",
        "summary": (
            "Линейно-фазовый импульсный LC-фильтр Бесселя от источника напряжения с нулевым "
            "импедансом (R_S=0) на нагрузку 50 Ω, синтезированный цепной дробью Кауэра-I."
        ),
        "specs": "Бессель ФНЧ · N=5 · fc=1 MHz · Однонагр. (Нагрузка) · R_L=50 Ω",
    },
    "cheb4_742k": {
        "preset_label": "Чебышёв I N=4 · 742 kHz ПФ",
        "title": "Полосовой фильтр ПЧ Чебышёва I 4-го порядка, 742 kHz (50 Ω)",
        "badge": "ПФ ПЧ",
        "summary": (
            "Полосовой фильтр ПЧ 576–956 kHz (полоса 380 kHz) с пульсациями 0.2 dB "
            "и реалистичной добротностью катушек Q_L=150."
        ),
        "specs": "Чебышёв I ПФ · N=4 · f1=576 kHz · f2=956 kHz · Rp=0.2 dB · R0=50 Ω · Q_L=150",
    },
    "coupled_shunt_c_742k": {
        "preset_label": "Чебышёв I N=4 · 742 kHz Шунт-C",
        "title": "Полосовой фильтр Чебышёва I 4-го порядка со связью шунт-C, 742 kHz",
        "badge": "Связь шунт-C",
        "summary": (
            "Полосовой фильтр 4-го порядка с одинаковыми катушками (f0=742 kHz, полоса 380 kHz, "
            "Rp=0.2 dB) на последовательных контурах, связанных шунтовыми конденсаторами."
        ),
        "specs": "Чебышёв I ПФ (Шунт-C) · N=4 · 576–956 kHz · Rp=0.2 dB · R0=50 Ω",
    },
    "coupled_series_c_10m7": {
        "preset_label": "Чебышёв I N=3 · 10.7 MHz Посл.-C",
        "title": "ВЧ ПФ 3-го порядка с ёмкостной связью послед.-C, 10.7 MHz",
        "badge": "Связь послед.-C",
        "summary": (
            "Полосовой фильтр ПЧ 10.7 MHz с верхней ёмкостной связью, тремя одинаковыми "
            "шунтовыми катушками и входными/выходными ёмкостными инверторами (Q_L=150, Q_C=300)."
        ),
        "specs": "Чебышёв I ПФ (Послед.-C, вх/вых C) · N=3 · 10.2–11.2 MHz · Rp=0.2 dB · R0=50 Ω",
    },
    "equal_l_bw3_10m7": {
        "preset_label": "Баттерв. N=3 · 10.7 MHz Равн. L",
        "title": "Полосовой фильтр Нортона 3-го порядка с равными катушками, 10.7 MHz",
        "badge": "Нортон (Равн. L)",
        "summary": (
            "Точный полосовой фильтр Баттерворта с преобразованием Нортона (все три катушки "
            "одинаковые, |ΔG_T| < 1e-13 dB) в балансной дифференциальной реализации."
        ),
        "specs": "Баттерворт ПФ Равные катушки (Балансный) · N=3 · 9.7–11.8 MHz · R0=50 Ω",
    },
    "bw3_10m7_bp": {
        "preset_label": "Баттерворт N=3 · 10.7 MHz ПФ",
        "title": "Полосовой фильтр ПЧ ЧМ Баттерворта 3-го порядка, 10.7 MHz",
        "badge": "ПФ ЧМ ПЧ",
        "summary": (
            "Классический фильтр ПЧ 10.7 MHz ЧМ-приёмника (9.7–11.8 MHz) "
            "с последовательными и параллельными контурами при Q_L=180."
        ),
        "specs": "Баттерворт ПФ · N=3 · 9.7–11.8 MHz · R0=50 Ω · Q_L=180",
    },
    "ellip3_fm_bs": {
        "preset_label": "Эллипт. N=3 · 88–108 MHz FM РФ",
        "title": "Режекторный эллиптический FM-фильтр 3-го порядка, 88–108 MHz",
        "badge": "Режектор FM",
        "summary": (
            "Режекторный фильтр вещательного FM-диапазона для входа SDR-приёмника: "
            "подавляет станции 88–108 MHz более чем на 40 dB, пропуская КВ и авиадиапазон."
        ),
        "specs": "Эллиптический РФ · N=3 · 88–108 MHz · Rp=0.2 dB · Rs=40 dB · R0=50 Ω · Q_L=120, Q_C=300",
    },
    "cheb3_60hz_bs": {
        "preset_label": "Чебышёв I N=3 · 60 Hz Режектор",
        "title": "Режекторный фильтр сетевого фона 60 Hz 3-го порядка (600 Ω)",
        "badge": "Аудио-режектор",
        "summary": (
            "Линейный пассивный режекторный фильтр 600 Ω для подавления сетевых наводок "
            "55–65 Hz с крутыми скатами Чебышёва I (Rp=0.5 dB)."
        ),
        "specs": "Чебышёв I РФ · N=3 · 55–65 Hz · Rp=0.5 dB · R0=600 Ω",
    },
    "active_asym": {
        "preset_label": "Активн. 3×5 Асим. Чебышёв II ПФ",
        "title": "Активный асимметричный ПФ 3×5 Чебышёва II на ОУ",
        "badge": "Активный ОУ",
        "summary": (
            "Каскад ФНЧ 3-го порядка и ФВЧ 5-го порядка (реализ. порядок 8) для разной "
            "крутизны нижнего и верхнего скатов с верифицированным экспортом SPICE."
        ),
        "specs": "Чебышёв II асим. ПФ · N=3+5 (8) · 1–3 kHz · Rs=40 dB · Активный каскад (C=10 nF)",
    },
    "active_bessel4_20k": {
        "preset_label": "Активн. Бессель N=4 · 20 kHz Аудио",
        "title": "Активный аудио-ФНЧ Бесселя 4-го порядка, 20 kHz (лин. фаза)",
        "badge": "Аудио ЦАП ФНЧ",
        "summary": (
            "Двухкаскадный фильтр Саллена–Ки Бесселя для восстановления сигнала ЦАП "
            "с максимально плоским ГВЗ и почти нулевым выбросом ПХ."
        ),
        "specs": "Бессель ФНЧ · N=4 · fc=20 kHz · Каскад Саллена–Ки (C=2.2 nF)",
    },
    "active_ellip5_3k4": {
        "preset_label": "Активн. Эллипт. N=5 · 3.4 kHz Речь",
        "title": "Активный антиалиасинговый эллиптический ФНЧ 5-го порядка, 3.4 kHz",
        "badge": "Телеком ФНЧ",
        "summary": (
            "Телефонический антиалиасинговый фильтр с крутым спадом (Rp=0.2 dB, Rs=60 dB), "
            "объединяющий буферизованное RC-звено и активные режекторные биквады."
        ),
        "specs": "Эллиптический ФНЧ · N=5 · fc=3.4 kHz · Rp=0.2 dB · Rs=60 dB · Активный каскад (C=10 nF)",
    },
    "active_leg6_1k": {
        "preset_label": "Активн. Лежандр N=6 · 1 kHz ФНЧ",
        "title": "Активный ФНЧ Лежандра (Optimum-L) 6-го порядка, 1 kHz",
        "badge": "Optimum-L",
        "summary": (
            "Самый крутой монотонный спад без пульсаций в полосе пропускания (Папулис Optimum-L), "
            "реализованный тремя каскадами Саллена–Ки на ОУ."
        ),
        "specs": "Лежандр ФНЧ · N=6 · fc=1 kHz · Каскад Саллена–Ки (C=10 nF)",
    },
    "iir_ellip_8k": {
        "preset_label": "IIR Эллипт. N=5 · 8 kHz ФНЧ",
        "title": "Цифровой IIR эллиптический аудио-ФНЧ 5-го порядка, 8 kHz (fs=48 kHz)",
        "badge": "Цифровой IIR",
        "summary": (
            "Билинейный БИХ-фильтр с предыскажением частоты среза 8 kHz при fs=48 kHz "
            "(Rp=0.3 dB, Rs=60 dB). Изучите полюсы и нули внутри единичной окружности z-плоскости."
        ),
        "specs": "Цифровой IIR · Эллипт. ФНЧ · N=5 · fc=8 kHz · fs=48 kHz · Билинейн. · Rp=0.3 dB · Rs=60 dB",
    },
    "iir_cheb4_voice_bp": {
        "preset_label": "IIR Чебышёв I N=4 · Речь ПФ",
        "title": "Цифровой IIR речевой ПФ 4-го порядка, 300–3400 Hz (fs=16 kHz)",
        "badge": "Речевой ЦОС",
        "summary": (
            "Стандартный узкополосный речевой полосовой фильтр на частоте дискретизации 16 kHz "
            "с билинейным предыскажением и пульсациями 0.5 dB."
        ),
        "specs": "Цифровой IIR · Чебышёв I ПФ · N=4 · 300–3400 Hz · fs=16 kHz · Билинейн. · Rp=0.5 dB",
    },
    "iir_bw4_matchedz": {
        "preset_label": "IIR Баттерворт N=4 · Matched-Z",
        "title": "Цифровой IIR ФНЧ Баттерворта 4-го порядка, 2 kHz (Matched-Z)",
        "badge": "Matched-Z IIR",
        "summary": (
            "Прямое отображение полюсов и нулей s→z (z = exp(sT)) с привязкой усиления, "
            "позволяющее сравнить matched-z с билинейным преобразованием."
        ),
        "specs": "Цифровой IIR · Баттерворт ФНЧ · N=4 · fc=2 kHz · fs=48 kHz · Matched-Z",
    },
    "fir_kaiser_bp": {
        "preset_label": "FIR Кайзер 99 отв. ПФ (3–9 kHz)",
        "title": "Цифровой линейно-фазовый FIR ПФ Кайзера, 3–9 kHz (99 отводов)",
        "badge": "Цифровой FIR",
        "summary": (
            "Линейно-фазовый КИХ-фильтр I типа (3–9 kHz при fs=48 kHz) с окном Кайзера "
            "β=6.5 и строго постоянным ГВЗ 49 отсчётов."
        ),
        "specs": "Цифровой FIR · ПФ · 99 отводов · 3–9 kHz · fs=48 kHz · Кайзер β=6.5",
    },
    "fir_blackman65_lp": {
        "preset_label": "FIR Блэкман 65 отв. · 4 kHz ФНЧ",
        "title": "Цифровой FIR ФНЧ Блэкмана, 4 kHz (65 отводов, fs=48 kHz)",
        "badge": "Низк. лепестки FIR",
        "summary": (
            "Линейно-фазовый ФНЧ с окном Блэкмана (подавление ~74 dB, постоянная задержка "
            "32 отсчёта) для чистой децимации сигнала."
        ),
        "specs": "Цифровой FIR · ФНЧ · 65 отводов · fc=4 kHz · fs=48 kHz · Блэкман",
    },
    "fir_hamming101_bs": {
        "preset_label": "FIR Хэмминг 101 отв. · 4–6 kHz РФ",
        "title": "Цифровой режекторный FIR-фильтр Хэмминга, 4–6 kHz (101 отвод)",
        "badge": "Режектор FIR",
        "summary": (
            "Линейно-фазовый режекторный КИХ-фильтр I типа, подавляющий помеху 4–6 kHz "
            "без фазовых искажений в остальной части звукового спектра."
        ),
        "specs": "Цифровой FIR · РФ · 101 отвод · 4–6 kHz · fs=48 kHz · Хэмминг",
    },
    "st_cheb1_5_1m_cur": {
        "preset_label": "Однонагр. Чебышёв I N=5 · 1 MHz (ток)",
        "title": "Однонагруженный ФНЧ Чебышёва I 5-го порядка, 1 MHz (источник тока)",
        "badge": "Однонагр. (ток)",
        "summary": (
            "Однонагруженный LC ФНЧ Чебышёва I 5-го порядка от источника тока (R_S=∞) "
            "на нагрузку 50 Ω. Начинается с шунтового конденсатора C1, верификация по |Z_t| (dB·Ω)."
        ),
        "specs": "Чебышёв I ФНЧ · N=5 · fc=1 MHz · Rp=0.5 dB · Однонагр. (Ток) · R_L=50 Ω",
    },
    "st_bw4_10k_src": {
        "preset_label": "Однонагр. Баттерворт N=4 · 10 kHz ФВЧ",
        "title": "Однонагруженный ФВЧ Баттерворта 4-го порядка, 10 kHz (со стороны источника)",
        "badge": "Однонагр. (ист.)",
        "summary": (
            "Однонагруженный ФВЧ Баттерворта 4-го порядка от источника 600 Ω на высокоомную "
            "нагрузку (R_L=∞); завершается шунтовой катушкой, точный срез |H(fc)| = -3.01 dB."
        ),
        "specs": "Баттерворт ФВЧ · N=4 · fc=10 kHz · Однонагр. (Источник) · R_S=600 Ω · R_L=∞",
    },
    "st_cheb1_15_10m_load": {
        "preset_label": "Однонагр. Чебышёв I N=15 · 10 MHz",
        "title": "Однонагруженный ФНЧ Чебышёва I 15-го порядка, 10 MHz (нагрузка 50 Ω)",
        "badge": "Высокий порядок",
        "summary": (
            "Однонагруженный LC ФНЧ Чебышёва I 15-го порядка на нагрузку 50 Ω (R_S=0), "
            "синтезированный разложением Кауэра-I по дереву множителей без переполнения полиномов."
        ),
        "specs": "Чебышёв I ФНЧ · N=15 · fc=10 MHz · Rp=0.5 dB · Однонагр. (Нагрузка) · R_L=50 Ω",
    },
    "cheb3_vhf_airband_bp": {
        "preset_label": "Чебышёв I N=3 · 118–137 MHz Авиа ПФ",
        "title": "Полосовой ВЧ-фильтр Чебышёва I авиадиапазона, 118–137 MHz (Q и E24)",
        "badge": "Авиадиапазон",
        "summary": (
            "Входной полосовой фильтр УКВ-авиадиапазона 50 Ω (118–137 MHz, Rp=0.1 dB, реализ. порядок 6) "
            "с учётом конечных Q_L=140, Q_C=300 и округлением номиналов к стандартному ряду E24."
        ),
        "specs": "Чебышёв I ПФ · N=3 (6) · 118–137 MHz · Rp=0.1 dB · R0=50 Ω · Q_L=140, Q_C=300 · E24",
    },
    "active_bw4_1k_mains_notch": {
        "preset_label": "Активн. Батт. N=4 · 1 kHz + 50/150 Hz",
        "title": "Активный ФНЧ Баттерворта 4-го порядка, 1 kHz (режекторы 50 и 150 Hz)",
        "badge": "Сетевые режект.",
        "summary": (
            "Измерительный ФНЧ Баттерворта 1 kHz с дополнительными режекторными биквадами Q=15 "
            "на частотах 50 Hz и 150 Hz для подавления фона сети и его 3-й гармоники."
        ),
        "specs": "Баттерворт ФНЧ · N=4 (+2 режект.) · fc=1 kHz · Нули 50, 150 Hz (Q=15) · Активн. (C=10 nF)",
    },
    "active_gauss5_10k": {
        "preset_label": "Активн. Гаусс N=5 · 10 kHz ФНЧ",
        "title": "Активный ФНЧ Гаусса 5-го порядка, 10 kHz (минимальный звон)",
        "badge": "Мин. звон",
        "summary": (
            "Импульсный активный каскад Гаусса 5-го порядка с практически нулевым выбросом ПХ "
            "и звоном ИХ ниже порога 2% для осциллографических и измерительных трактов."
        ),
        "specs": "Гаусс ФНЧ · N=5 · fc=10 kHz · Активный каскад (C=4.7 nF)",
    },
    "active_cheb2_5_80hz_hp": {
        "preset_label": "Активн. Чебышёв II N=5 · 80 Hz ФВЧ",
        "title": "Активный ФВЧ Чебышёва II 5-го порядка, 80 Hz (инфразвуковой фильтр)",
        "badge": "Инфразвук ФВЧ",
        "summary": (
            "Инфразвуковой фильтр с гладкой полосой пропускания выше 80 Hz: объединяет "
            "CR-звено 1-го порядка и два активных режекторных биквада с заграждением 50 dB."
        ),
        "specs": "Чебышёв II ФВЧ · N=5 · fc=80 Hz · Rs=50 dB · Активный каскад (C=100 nF)",
    },
    "iir_bessel4_4k_step": {
        "preset_label": "IIR Бессель N=4 · 4 kHz (Step-Inv)",
        "title": "Цифровой IIR ФНЧ Бесселя 4-го порядка, 4 kHz (step-invariant, 48 kHz)",
        "badge": "Step-Invariant",
        "summary": (
            "Инвариантный к ступенчатому воздействию (ZOH) БИХ-фильтр Бесселя 4-го порядка, "
            "точно воспроизводящий аналоговую ПХ в отсчётах при fs=48 kHz."
        ),
        "specs": "Цифровой IIR · Бессель ФНЧ · N=4 · fc=4 kHz · fs=48 kHz · Step-Invariant",
    },
    "iir_cheb1_5_5k_imp": {
        "preset_label": "IIR Чебышёв I N=5 · 5 kHz (Imp-Inv)",
        "title": "Цифровой IIR ФНЧ Чебышёва I 5-го порядка, 5 kHz (impulse-invariant, 48 kHz)",
        "badge": "Impulse-Invariant",
        "summary": (
            "Импульсно-инвариантный БИХ-фильтр Чебышёва I 5-го порядка (Rp=0.2 dB), построенный "
            "точным разложением на простейшие дроби при fs=48 kHz."
        ),
        "specs": "Цифровой IIR · Чебышёв I ФНЧ · N=5 · fc=5 kHz · Rp=0.2 dB · fs=48 kHz · Impulse-Invariant",
    },
    "iir_cheb2_50hz_mains_bs": {
        "preset_label": "IIR Чебышёв II · 50 Hz Режектор (1 kHz)",
        "title": "Цифровой IIR режектор 50 Hz Чебышёва II, 48–52 Hz (fs=1 kHz)",
        "badge": "Режектор 50 Hz",
        "summary": (
            "Узкополосный режектор сетевой помехи 48–52 Hz (Rs=50 dB, реализ. порядок 6, 3 звена SOS) "
            "при fs=1000 Hz для биомедицинских и измерительных датчиков."
        ),
        "specs": "Цифровой IIR · Чебышёв II РФ · N=3 (6) · 48–52 Hz · Rs=50 dB · fs=1 kHz · Билинейн.",
    },
    "fir_kaiser129_decim_lp": {
        "preset_label": "FIR Кайзер 129 отв. · 5.5 kHz Децим.",
        "title": "Цифровой FIR ФНЧ Кайзера для децимации ×4, 5.5 kHz (129 отводов, 48 kHz)",
        "badge": "Децимация ×4",
        "summary": (
            "Линейно-фазовый 129-отводный КИХ-фильтр с окном Кайзера (β=8.0) для децимации ×4 "
            "(48 → 12 kHz) с постоянной задержкой 64 отсчёта и симметричным пред/послезвоном."
        ),
        "specs": "Цифровой FIR · ФНЧ · 129 отводов · fc=5.5 kHz · fs=48 kHz · Кайзер β=8.0",
    },
}


def localize_preset_group(group: str, lang: str = "en") -> str:
    """Return localized display label for a canonical preset group name."""
    if str(lang or "en").strip().lower() == "ru":
        return PRESET_GROUPS_RU.get(group, group)
    return group


def localize_preset(preset: dict[str, Any], lang: str = "en") -> dict[str, Any]:
    """Return a shallow copy of ``preset`` with localized display text for built-ins.

    Custom user presets are preserved verbatim as entered by the user (only their
    default category badge/group falls back cleanly).
    """
    if str(lang or "en").strip().lower() != "ru":
        return preset
    if preset.get("is_user"):
        out = dict(preset)
        if out.get("badge") == "User Preset":
            out["badge"] = "Свой пресет"
        return out
    ru = BUILTIN_PRESETS_RU.get(str(preset.get("key", "")))
    if not ru:
        return preset
    out = dict(preset)
    out.update(ru)
    return out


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
