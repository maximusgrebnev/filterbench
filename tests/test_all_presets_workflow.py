"""End-to-end bench workflow test suite across ALL 34 built-in FilterBench presets.

Models the complete interactive workflow in Russian UI mode (simultaneously exercising
core math, CLI parity, real-world loss/parasitics, Discrete Fit, Sequence Zeros,
LC Transforms, Active SPICE MNA, Digital stability, Ringing consistency, and RU
localization leak detection):

  1. Load every built-in preset (34/34) in RU mode → verify synthesis, ringing cycle
     self-consistency, zero nan/inf, zero RU English leaks, physical invariants, and
     CLI command execution parity (rc == 0).
  2. Drive every doubly-terminated Passive LC preset (13/13) through:
       Balanced + Parasitics (DCR/SRF/ESL) + Independent E-Series (L=E12, C=E24)
       → Discrete Fit (L=E12, C=E48)
       → LC Transform (split_element) with S21 invariance & parasitic scaling
       → Sequence Zeros (odd-N Elliptic / Chebyshev-II) & baseline-preservation RU log
  3. Drive every Active Op-Amp preset (7/7) through independent E-series R=E24 / C=E12
     and verify MNA SPICE disk-equivalent accuracy (≤ 1e-10).
  4. Verify low-SRF below-band warning rendering in RU mode.
"""
from __future__ import annotations

import contextlib
import io
import math
import re
import shlex
import warnings

import numpy as np
import pytest

from filterbench.cli import main as cli_main
from filterbench.exports import active_spice_netlist, verify_active_spice
from filterbench.lc import ladder_s_params
from filterbench.lc_transforms import scale_impedance, split_element
from filterbench.lc_tuning import discrete_fit_optimize, sequence_zeros_analyze
from filterbench.presets import BUILTIN_PRESETS
from filterbench.ui.main_window import FilterBenchWindow

# Ignore intentional lossless/open-circuit labels (Q_L=inf, Q_C=inf, R_S=inf, R_L=inf)
_INTENTIONAL_INF_RE = re.compile(r"\b(?:Q_L|Q_C|R_S|R_L)\s*=\s*inf\b", re.IGNORECASE)
_NONFINITE_RE = re.compile(r"(?<![A-Za-z])(?:nan|inf)(?![A-Za-z])", re.IGNORECASE)


def _has_unexpected_nonfinite(text: str) -> bool:
    return bool(_NONFINITE_RE.search(_INTENTIONAL_INF_RE.sub("", text)))

# Strict allowlist of legitimate technical/SI/E-series/proper-noun ASCII tokens permitted in RU logs.
# Any unexpected English prose word (>=3 ASCII letters) fails the RU localization gate.
_RU_ALLOWED_ASCII = frozenset({
    # Units, SI prefixes & standard EDA acronyms
    "Hz", "kHz", "MHz", "GHz", "dB", "ohm", "mOhm", "kOhm", "MOhm",
    "pH", "nH", "uH", "mH", "pF", "nF", "uF", "mF", "ns", "us", "ms", "sec", "rad", "deg",
    "BOM", "BOMs", "CLI", "CSV", "PDF", "PNG", "SVG", "SPICE", "Touchstone",
    "ABCD", "MNA", "VNA", "VSWR", "RF", "VHF", "UHF", "IF", "FM", "HF", "AF", "DC", "AC",
    "LC", "RC", "CR", "RLC", "LP", "HP", "BP", "BS", "LPF", "HPF", "BPF", "BSF",
    "IIR", "FIR", "SOS", "ZOH", "FFT", "RMS", "SNR",
    "DCR", "SRF", "ESL", "ESR", "Q_L", "Q_C", "R_S", "R_L", "R_s", "R_p", "Z_t", "G_T",
    "V_out", "V_src", "I_src",
    "S11", "S21", "S12", "S22", "f0", "fc", "f1", "f2", "fz", "fs", "f3dB", "f_ring",
    "E6", "E12", "E24", "E48", "E96",
    # Active/digital stage & method identifiers (standard international names)
    "Sallen", "Key", "MFB", "SVF", "Tow", "Thomas", "Akerberg", "Mossberg", "Twin",
    "Rin", "Rf", "Rg", "Rg2", "R1", "R2", "R3", "R4", "R5", "R6", "C1", "C2", "C3",
    "w0", "Q", "Rp", "Rs", "asym", "seq", "min", "max", "tol",
    "bilinear", "matched", "Matched", "impulse", "step", "invariant", "ZOH", "sinc",
    "Kaiser", "Blackman", "Hamming", "Hann", "Rectangular", "kaiser", "blackman", "hamming", "hann", "rectangular",
    "Optimum", "Class", "Papoulis", "Butterworth", "Chebyshev", "Elliptic", "Bessel", "Gaussian", "Legendre",
    "Cauer", "Darlington", "Norton", "Pi", "Shunt", "Series", "Equal", "Coupled",
    # Scientific notation / math tokens
    "exp", "log", "sqrt", "sin", "cos", "tan", "eps", "Omega", "pi",
})

_UNIT_TO_SEC = {"s": 1.0, "ms": 1e-3, "µs": 1e-6, "us": 1e-6, "ns": 1e-9, "ps": 1e-12}


def _find_ru_english_leaks(log_text: str) -> list[str]:
    """Scan RU log lines (excluding literal `$ filterbench ...` CLI commands and preset titles)
    for untranslated ASCII English prose words."""
    leaks: list[str] = []
    for line in log_text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("$ "):
            continue
        # Strip scientific-notation exponents (e.g. 1.45e+08), intentional =inf labels, and CLI flags
        cleaned = re.sub(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b", " ", stripped)
        cleaned = _INTENTIONAL_INF_RE.sub(" ", cleaned)
        cleaned = re.sub(r"--[a-z0-9-]+", " ", cleaned)
        for word in re.findall(r"[A-Za-z][A-Za-z0-9_]*", cleaned):
            if len(word) >= 3 and word not in _RU_ALLOWED_ASCII and not re.fullmatch(r"[LCRU]\d+", word):
                leaks.append(f"{word!r} in: {stripped}")
    return leaks


def _assert_ringing_cycles_consistent(log_text: str) -> None:
    """When an oscillatory ringing block is printed, assert `cycles ≈ duration / period`."""
    m_per = re.search(r"период\s+([0-9.]+)\s*(ps|ns|µs|us|ms|s)\)", log_text)
    m_dec = re.search(
        r"длит\.\s+([0-9.]+)\s*(ps|ns|µs|us|ms|s),\s*~([0-9.]+)\s*циклов",
        log_text,
    )
    if m_per and m_dec:
        period_s = float(m_per.group(1)) * _UNIT_TO_SEC[m_per.group(2)]
        dur_s = float(m_dec.group(1)) * _UNIT_TO_SEC[m_dec.group(2)]
        reported_cycles = float(m_dec.group(3))
        if period_s > 0.0:
            expected = dur_s / period_s
            assert abs(reported_cycles - expected) <= max(0.15, 0.05 * expected), (
                f"Ringing cycles mismatch: duration={dur_s:g}s / period={period_s:g}s "
                f"= {expected:.2f}, reported ~{reported_cycles:.1f}"
            )


def _run_cli_line(cli_line: str) -> tuple[int, str]:
    """Execute a logged `$ filterbench ...` command headlessly and return ``(rc, output)``."""
    cmd = cli_line.strip()
    if cmd.startswith("$ "):
        cmd = cmd[2:].strip()
    tokens = shlex.split(cmd)
    if tokens and tokens[0] == "filterbench":
        tokens = tokens[1:]
    if tokens and tokens[0] == "design" and "--no-plot-file" not in tokens:
        tokens.append("--no-plot-file")
    buf = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
            rc = cli_main(tokens)
    return rc, buf.getvalue()


def _extract_last_cli_line(log_slice: str) -> str:
    for ln in reversed(log_slice.splitlines()):
        if ln.strip().startswith("$ filterbench "):
            return ln.strip()
    raise AssertionError(f"No `$ filterbench ...` line found in log slice:\n{log_slice}")


@pytest.fixture(scope="module")
def ru_win(tmp_path_factory):
    """Module-scoped offscreen FilterBenchWindow running in Russian UI mode."""
    from PySide6.QtWidgets import QApplication

    _app = QApplication.instance() or QApplication([])
    tmp = tmp_path_factory.mktemp("all_presets_ru")
    w = FilterBenchWindow(
        user_presets_path=tmp / "presets.json",
        settings_path=tmp / "settings.json",
        prompt_on_close=False,
    )
    w.set_language("ru", persist=False)
    yield w
    w.set_language("en", persist=False)
    w.close()


def test_all_34_presets_baseline_ru_logs_ringing_and_cli_parity(ru_win):
    """Load all 34 built-in presets in RU mode and verify logs, ringing, physics & CLI parity."""
    assert len(BUILTIN_PRESETS) == 34

    for preset in BUILTIN_PRESETS:
        key = preset["key"]
        n_before = len(ru_win.log_view.toPlainText().splitlines())
        ru_win._load_example(key)
        log_slice = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_before:])

        # 1. Zero errors, zero non-finite tokens
        assert "[ОШИБКА]" not in log_slice and "[ERROR]" not in log_slice, f"{key}:\n{log_slice}"
        assert "Ошибка синтеза" not in log_slice and "Synthesis failed" not in log_slice, f"{key}:\n{log_slice}"
        assert not _has_unexpected_nonfinite(log_slice), f"{key} non-finite token in log:\n{log_slice}"

        # 2. Zero untranslated English prose leaks in RU log
        leaks = _find_ru_english_leaks(log_slice)
        assert not leaks, f"{key} RU localization leaks:\n  " + "\n  ".join(leaks)

        # 3. Ringing cycle consistency (when oscillatory)
        _assert_ringing_cycles_consistent(log_slice)

        # 4. Printed CLI command runs cleanly (rc == 0, 0 RuntimeWarnings, 0 nan/inf)
        cli_line = _extract_last_cli_line(log_slice)
        rc, cli_out = _run_cli_line(cli_line)
        assert rc == 0, f"{key} CLI failed (rc={rc}): {cli_line}\n{cli_out}"
        assert not _has_unexpected_nonfinite(cli_out), f"{key} non-finite CLI output:\n{cli_out}"

        # 5. Domain-specific physical invariants
        dom = preset["params"].get("domain", "analog")
        if dom == "analog" and ru_win._last_lc_real is not None:
            lad = ru_win._last_lc_real
            f_lo = lad.band[0] / 4.0 if lad.is_band and lad.band else lad.cutoff_hz / 4.0
            f_hi = lad.band[1] * 4.0 if lad.is_band and lad.band else lad.cutoff_hz * 4.0
            f_chk = np.geomspace(f_lo, f_hi, 120)
            s11, s21 = ladder_s_params(lad, f_chk)
            fin = np.isfinite(s11) & np.isfinite(s21)
            assert np.any(fin), f"{key}: no finite S-params"
            max_pwr = float(np.max(np.abs(s11[fin]) ** 2 + np.abs(s21[fin]) ** 2))
            assert max_pwr <= 1.0 + 1e-9, f"{key}: passivity violated ({max_pwr})"
        elif dom == "analog" and ru_win._last_cascade is not None:
            casc = ru_win._last_cascade_ideal or ru_win._last_cascade
            v = casc.verify()
            assert v["identity"] <= 1e-10 and v["grid"] <= 1e-9, f"{key}: active cascade verify failed: {v}"
        elif dom == "iir":
            poles = (ru_win._last_plot_data or {}).get("poles")
            assert poles is not None and len(poles) > 0 and np.all(np.abs(poles) < 1.0), f"{key}: unstable IIR poles"
        elif dom == "fir":
            taps = (ru_win._last_plot_data or {}).get("fir_taps")
            assert taps is not None and np.all(np.isfinite(taps))
            assert float(np.max(np.abs(taps - taps[::-1]))) < 1e-12, f"{key}: FIR not linear-phase"


def test_all_passive_lc_presets_full_bench_workflow_ru(ru_win):
    """Drive every doubly-terminated Passive LC preset through the full log workflow:
    Balanced + Parasitics + Independent E-Series (L=E12, C=E24) → Discrete Fit (L=E12, C=E48)
    → LC Transform (split_element) → Sequence Zeros (odd-N Elliptic/Cheb-II)."""
    lc_presets_tested = 0

    for preset in BUILTIN_PRESETS:
        key = preset["key"]
        if preset["params"].get("domain", "analog") != "analog":
            continue
        ru_win._load_example(key)
        if ru_win._last_lc_ideal is None:
            continue
        lc_presets_tested += 1

        # Determine realistic operating upper frequency for sensible SRF = 10 * f_op
        lad0 = ru_win._last_lc_ideal
        f_op = lad0.band[1] if (lad0.is_band and lad0.band) else lad0.cutoff_hz
        srf_ok = max(10.0 * f_op, 1e6)

        # ---- Stage A: Balanced + Parasitics (DCR=1mΩ, SRF=10*f_op, ESL=5pH) + E-series (L=E12, C=E24) ----
        ru_win.ck_balanced.setChecked(True)
        ru_win.ck_parasitics.setChecked(True)
        ru_win.sp_dcr.setValue(0.001)
        ru_win.ck_srf.setChecked(True)
        ru_win.sp_srf.setValue(srf_ok)
        ru_win.ck_esl.setChecked(True)
        ru_win.sp_esl.setValue(5e-12)
        ru_win.cb_eseries_l.setCurrentIndex(ru_win.cb_eseries_l.findData("E12"))
        ru_win.cb_eseries_c.setCurrentIndex(ru_win.cb_eseries_c.findData("E24"))

        n_a = len(ru_win.log_view.toPlainText().splitlines())
        ru_win.on_design()
        log_a = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_a:])

        assert "[ОШИБКА]" not in log_a and "Ошибка синтеза" not in log_a, f"{key} Stage A:\n{log_a}"
        assert not _has_unexpected_nonfinite(log_a), f"{key} Stage A non-finite:\n{log_a}"
        assert "E-series" not in log_a, f"{key} Stage A leaked 'E-series':\n{log_a}"
        assert "DCR = 0.0005 Ω" not in log_a, f"{key} Stage A unformatted DCR:\n{log_a}"
        leaks_a = _find_ru_english_leaks(log_a)
        assert not leaks_a, f"{key} Stage A RU leaks:\n  " + "\n  ".join(leaks_a)

        # Passivity check on balanced + parasitic + snapped ladder
        lad_a = ru_win._last_lc_real
        assert lad_a is not None and lad_a.balanced is True
        f_chk = np.geomspace(f_op / 10.0, f_op * 3.0, 90)
        s11, s21 = ladder_s_params(lad_a, f_chk)
        fin = np.isfinite(s11) & np.isfinite(s21)
        assert float(np.max(np.abs(s11[fin]) ** 2 + np.abs(s21[fin]) ** 2)) <= 1.0 + 1e-9

        # CLI parity for Stage A
        rc_a, out_a = _run_cli_line(_extract_last_cli_line(log_a))
        assert rc_a == 0, f"{key} Stage A CLI failed (rc={rc_a}):\n{out_a}"

        # ---- Stage B: Discrete Fit Optimizer (L=E12, C=E48) ----
        rw_kw = ru_win._current_parasitic_kwargs()
        fit_rep = discrete_fit_optimize(
            ru_win._last_lc_ideal,
            series_l="E12",
            series_c="E48",
            maxiter=60,
            **rw_kw,
        )
        assert math.isfinite(fit_rep.before_pb_delta_db) and math.isfinite(fit_rep.after_pb_delta_db)
        assert math.isfinite(fit_rep.before_worst_s11_db) and math.isfinite(fit_rep.after_worst_s11_db)
        assert fit_rep.after_cost <= fit_rep.before_cost + 1e-9, f"{key}: Discrete Fit increased cost"
        assert fit_rep.after_worst_s11_db < -1.0, (
            f"{key}: unrealistic passband |S11| = {fit_rep.after_worst_s11_db:.2f} dB"
        )

        n_b = len(ru_win.log_view.toPlainText().splitlines())
        ru_win.apply_discrete_fit_ladder(
            fit_rep.fitted_ladder,
            series_l=fit_rep.series_l,
            series_c=fit_rep.series_c,
            report_desc=fit_rep.describe(),
        )
        log_b = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_b:])
        assert "[ПОДБОР]" in log_b
        leaks_b = _find_ru_english_leaks(log_b)
        assert not leaks_b, f"{key} Stage B RU leaks:\n  " + "\n  ".join(leaks_b)

        # ---- Stage C: LC Transform (split_element on pure L/C arm, or scale_impedance on all-composite BS) ----
        pure_idx = next(
            (i for i, el in enumerate(lad_a.elements) if el.kind in ("C_shunt", "L_series", "C_series", "L_shunt")),
            None,
        )
        if pure_idx is not None:
            xform_lad = split_element(lad_a, pure_idx, 2)
        else:
            # All-composite bandstop ladder: verify round-trip impedance scaling preserves S21 & parasitics
            xform_lad = scale_impedance(scale_impedance(lad_a, 2.0), 0.5)
        s11_0, s21_0 = ladder_s_params(lad_a, f_chk)
        s11_1, s21_1 = ladder_s_params(xform_lad, f_chk)
        db0 = 20.0 * np.log10(np.maximum(np.abs(s21_0), 1e-12))
        db1 = 20.0 * np.log10(np.maximum(np.abs(s21_1), 1e-12))
        mask = np.isfinite(db0) & np.isfinite(db1) & (db0 > -80.0)
        assert float(np.max(np.abs(db0[mask] - db1[mask]))) < 1e-9, f"{key}: LC transform broke S21"

        n_c = len(ru_win.log_view.toPlainText().splitlines())
        ru_win.apply_lc_transform_ladder(xform_lad)
        log_c = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_c:])
        assert "[ТРАНСФ.]" in log_c
        leaks_c = _find_ru_english_leaks(log_c)
        assert not leaks_c, f"{key} Stage C RU leaks:\n  " + "\n  ".join(leaks_c)

        # ---- Stage D: Sequence Zeros on odd-N Elliptic / Chebyshev-II presets ----
        spec = ru_win._last_spec
        if (
            spec is not None
            and spec.approx.value in ("elliptic", "chebyshev2")
            and spec.order is not None
            and spec.order >= 3
            and spec.order % 2 == 1
        ):
            mode = ru_win.cb_analog_mode.currentData()
            topo = "t" if mode == "lc_t" else "pi"
            seq_rep = sequence_zeros_analyze(
                spec.order,
                spec.approx.value,
                spec.ftype.value,
                ru_win.sp_r0.value(),
                spec.cutoff_hz,
                cutoff2_hz=spec.cutoff2_hz if spec.is_band else None,
                rp_db=spec.rp_db,
                rs_db=spec.rs_db,
                topology=topo,
                balanced=True,
                r_load=ru_win._effective_r_load(),
                **rw_kw,
            )
            ru_win._zero_order = seq_rep.best.zero_order
            n_d = len(ru_win.log_view.toPlainText().splitlines())
            ru_win.on_design()
            log_d = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_d:])

            assert "Синтезирован новый базовый вариант" in log_d, f"{key} Stage D missing RU baseline note:\n{log_d}"
            assert "Synthesized new" not in log_d and "remain stored" not in log_d
            assert "ряд E L=E12, C=E24" in log_d
            leaks_d = _find_ru_english_leaks(log_d)
            assert not leaks_d, f"{key} Stage D RU leaks:\n  " + "\n  ".join(leaks_d)

            rc_d, out_d = _run_cli_line(_extract_last_cli_line(log_d))
            assert rc_d == 0, f"{key} Stage D CLI failed (rc={rc_d}):\n{out_d}"

    assert lc_presets_tested == 13


def test_all_active_presets_eseries_and_spice_mna_ru(ru_win):
    """Drive every Active Op-Amp preset (7/7) through E-series R=E24/C=E12, RU log check & SPICE MNA."""
    active_tested = 0

    for preset in BUILTIN_PRESETS:
        key = preset["key"]
        if preset["params"].get("domain", "analog") != "analog":
            continue
        ru_win._load_example(key)
        if ru_win._last_cascade is None:
            continue
        active_tested += 1

        # 1. MNA SPICE simulation verification on the ideal cascade
        casc = ru_win._last_cascade_ideal or ru_win._last_cascade
        mna = verify_active_spice(casc, active_spice_netlist(casc))
        assert mna["deviation"] <= 1e-10, f"{key}: active SPICE MNA deviation {mna['deviation']}"

        # 2. Apply independent Active E-series (R=E24, C=E12) & verify clean RU logs + CLI parity
        ru_win.cb_active_eseries_r.setCurrentIndex(ru_win.cb_active_eseries_r.findData("E24"))
        ru_win.cb_active_eseries_c.setCurrentIndex(ru_win.cb_active_eseries_c.findData("E12"))
        n0 = len(ru_win.log_view.toPlainText().splitlines())
        ru_win.on_design()
        log_act = "\n".join(ru_win.log_view.toPlainText().splitlines()[n0:])

        assert "[ОШИБКА]" not in log_act and not _has_unexpected_nonfinite(log_act), f"{key}:\n{log_act}"
        assert "Подбор ряда E для активн. схемы (R=E24, C=E12):" in log_act, f"{key}:\n{log_act}"
        leaks = _find_ru_english_leaks(log_act)
        assert not leaks, f"{key} active RU leaks:\n  " + "\n  ".join(leaks)

        rc, cli_out = _run_cli_line(_extract_last_cli_line(log_act))
        assert rc == 0, f"{key} active E-series CLI failed (rc={rc}):\n{cli_out}"

    assert active_tested == 7


def test_low_srf_warning_localized_in_ru(ru_win):
    """Reproduce the exact Cheb-II 145 MHz + SRF=5 MHz case and assert clean RU warning."""
    ru_win._load_example("cheb2_7_145m")
    ru_win.ck_balanced.setChecked(True)
    ru_win.ck_parasitics.setChecked(True)
    ru_win.sp_dcr.setValue(0.001)
    ru_win.ck_srf.setChecked(True)
    ru_win.sp_srf.setValue(5e6)
    ru_win.ck_esl.setChecked(True)
    ru_win.sp_esl.setValue(5e-12)

    n0 = len(ru_win.log_view.toPlainText().splitlines())
    ru_win.on_design()
    log = "\n".join(ru_win.log_view.toPlainText().splitlines()[n0:])

    assert "Предупреждение: SRF катушек (5 MHz) ниже рабочей границы (145 MHz)" in log
    assert "DCR = 500 µΩ" in log
    leaks = _find_ru_english_leaks(log)
    assert not leaks, "Low-SRF RU leaks:\n  " + "\n  ".join(leaks)


_GUI_SURFACE_ALLOWED_ASCII = frozenset({
    *_RU_ALLOWED_ASCII,
    "FilterBench", "mHz", "fF", "deg", "s2p", "s1p", "R0", "Z0", "BW", "OA",
    "Vin", "Vout", "GND", "VS", "IS", "Vdiff", "RSa", "RSb", "Rint", "Rq", "Rb", "Ra", "Cint",
    "ST", "OS", "GD", "TF", "PZ", "EN", "RU", "Re", "Im", "val", "ref", "nbsp", "tau",
    "matched-z", "I-src", "V-src", "Bode",
    "flattop", "bartlett", "bohman", "parzen", "nuttall",
})
_GUI_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")


def _find_ru_gui_leaks(text: str) -> list[str]:
    """Scan rendered Russian GUI / SVG / PDF surface text for untranslated English words."""
    clean = re.sub(r"<[^>]+>", " ", text or "")
    leaks: list[str] = []
    for m in _GUI_WORD_RE.finditer(clean):
        tok = m.group(0).rstrip("-_")
        if len(tok) < 3 or tok in _GUI_SURFACE_ALLOWED_ASCII:
            continue
        if re.fullmatch(r"(?:[A-Z]\d+[ab]?|(?:fz|RC|SOS|E)\d+|[pz]\d+|\d*e[+-]?\d+j?)", tok, re.I):
            continue
        leaks.append(tok)
    return sorted(set(leaks))


def _scan_all_ru_gui_surfaces(win: FilterBenchWindow, tag: str) -> list[str]:
    """Inspect every visible RU GUI text surface + SVG export for untranslated English."""
    from filterbench.pdf_report import localize_engineering_phrase, localize_network_report
    from filterbench.schematic import to_svg

    failures: list[str] = []

    def _chk(surface: str, txt: str) -> None:
        lk = _find_ru_gui_leaks(txt)
        if lk:
            failures.append(f"[{tag}] {surface}: {lk} in {txt!r}")

    doc = getattr(win.schematic_view, "_doc", None)
    if doc is not None:
        for a in doc.annotations:
            if a.role != "freq":
                _chk(f"schematic.ann.{a.role}", localize_engineering_phrase(a.text, "ru"))
        if doc.badge:
            _chk("schematic.badge", localize_engineering_phrase(doc.badge, "ru"))
        for s in doc.symbols:
            if s.kind == "opamp_block":
                _chk("schematic.opamp.refdes", localize_engineering_phrase(s.refdes, "ru"))
                _chk("schematic.opamp.value", s.value_str)
                _chk("schematic.opamp.extra", s.extra_str)
            elif s.kind == "port":
                _chk("schematic.port.refdes", s.refdes)
            else:
                _chk("schematic.sym.refdes", s.refdes)
                _chk("schematic.sym.value", s.value_str)
                _chk("schematic.sym.q", s.q_str)
        svg = to_svg(doc, lang="ru")
        for m in re.finditer(r"<text[^>]*>([^<]+)</text>", svg):
            _chk("schematic.svg_ru", m.group(1))
    else:
        empty_msg = getattr(win.schematic_view, "_empty_message", "")
        if empty_msg:
            _chk("schematic.empty_msg", localize_network_report(empty_msg, "ru"))

    for c in range(win.bom_table.columnCount()):
        hi = win.bom_table.horizontalHeaderItem(c)
        if hi is not None:
            _chk(f"bom.header.{c}", hi.text())
    for r in range(win.bom_table.rowCount()):
        for c in range(win.bom_table.columnCount()):
            it = win.bom_table.item(r, c)
            if it is not None:
                _chk(f"bom.r{r}c{c}", it.text())

    for name, lbl in (
        ("lbl_verify", win.lbl_verify),
        ("lbl_activity", win.lbl_activity),
        ("lbl_info", win.lbl_info),
        ("lbl_tf_title", getattr(win, "lbl_tf_title", None)),
        ("lbl_chart_desc", getattr(win, "lbl_chart_desc", None)),
    ):
        if lbl is not None:
            _chk(name, lbl.text())

    if hasattr(win, "tf_view"):
        for ln in win.tf_view.toPlainText().splitlines():
            _chk("tf_view", ln)

    for cname, canvas in getattr(win, "canvases", {}).items():
        fig = getattr(canvas, "fig", None)
        if fig is None:
            continue
        if fig._suptitle is not None:
            _chk(f"chart.{cname}.suptitle", fig._suptitle.get_text())
        for ax in fig.get_axes():
            _chk(f"chart.{cname}.title", ax.get_title())
            _chk(f"chart.{cname}.xlabel", ax.get_xlabel())
            _chk(f"chart.{cname}.ylabel", ax.get_ylabel())
            leg = ax.get_legend()
            if leg is not None:
                for lt in leg.get_texts():
                    _chk(f"chart.{cname}.legend", lt.get_text())
            for tx in ax.texts:
                _chk(f"chart.{cname}.text", tx.get_text())

    return failures


def test_all_34_presets_and_active_topologies_ru_gui_surfaces(ru_win, tmp_path):
    """Assert zero English prose leaks across Schematic, SVG, BOM, banners, TF, charts & RU PDF."""
    from PySide6.QtPdf import QPdfDocument

    all_failures: list[str] = []

    # 1. All 34 built-in presets
    for preset in BUILTIN_PRESETS:
        key = preset["key"]
        ru_win._load_example(key)
        all_failures.extend(_scan_all_ru_gui_surfaces(ru_win, key))

    # 2. All 5 active biquad architectures across LP, HP & asymmetrical BP
    for base_key in ("active_bessel4_20k", "active_asym", "active_cheb2_5_80hz_hp"):
        ru_win._load_example(base_key)
        for ti in range(ru_win.cb_active_stage_topo.count()):
            tval = ru_win.cb_active_stage_topo.itemData(ti)
            ru_win.cb_active_stage_topo.setCurrentIndex(ti)
            ru_win.on_design()
            all_failures.extend(_scan_all_ru_gui_surfaces(ru_win, f"{base_key}:{tval}"))

    # 3. Spot-check Active Asymmetric RU BOM CSV & RU PDF report (schematic header, subtitle, op-amp blocks, BOM)
    from PySide6.QtWidgets import QApplication

    ru_win._load_example("active_asym")
    ru_win._on_copy_bom_csv()
    bom_csv_ru = QApplication.clipboard().text()
    assert "Поз.,Элемент,Номинал,Q / Потери,Резонанс,Кол-во,Идеал,Δ / Статус" in bom_csv_ru
    assert "Буфериз." in bom_csv_ru
    assert "Усиление (инверт.)" in bom_csv_ru
    for leaked_csv in ("Buffered", "(inverting)", "RefDes,Element"):
        assert leaked_csv not in bom_csv_ru, f"Leaked {leaked_csv!r} in RU BOM CSV"

    pdf_out = ru_win.export_pdf(tmp_path / "active_asym_ru.pdf")
    pdf_doc = QPdfDocument()
    pdf_doc.load(str(pdf_out))
    try:
        p1_text = pdf_doc.getAllText(0).text()
    finally:
        pdf_doc.close()
    assert "Активный Саллен–Ки / Авто" in p1_text
    assert "6 каскадов" in p1_text and "10 ОУ" in p1_text and "Базовый C = 10 nF" in p1_text
    assert "К1: CR ФВЧ 1-го пор." in p1_text
    assert "К6: Усиление (инверт.)" in p1_text
    assert "Буфериз." in p1_text
    for leaked in ("Active Sallen-Key", "6 stages", "10 op-amps", "Base C =", "Buffered", "(inverting)"):
        assert leaked not in p1_text, f"Leaked {leaked!r} in active_asym RU PDF"

    # 4. Spot-check Digital FIR & IIR RU PDF headers/titles (zero 'tap'/'windowed-sinc'/'cutoff'/'edges' leaks)
    ru_win._load_example("fir_kaiser_bp")
    fir_pdf = ru_win.export_pdf(tmp_path / "fir_kaiser_bp_ru.pdf")
    pdf_fir = QPdfDocument()
    pdf_fir.load(str(fir_pdf))
    try:
        fir_p12 = pdf_fir.getAllText(0).text() + "\n" + pdf_fir.getAllText(1).text()
    finally:
        pdf_fir.close()
    assert "99 отв." in fir_p12
    for leaked_fir in ("99-tap", "windowed-sinc", "kaiser window", "edges "):
        assert leaked_fir not in fir_p12, f"Leaked {leaked_fir!r} in FIR RU PDF"

    assert not all_failures, (
        f"Found {len(all_failures)} RU GUI surface leak(s):\n  " + "\n  ".join(all_failures[:30])
    )


_PDF_EXTRA_ALLOWED_ASCII = frozenset({
    *_GUI_SURFACE_ALLOWED_ASCII,
    "Open-Source", "EDA", "Apache", "Apache-2", "SK", "Sallen-Key", "Tow-Thomas",
    "Optimum-L", "Twin-T", "L-C", "f_c", "f_2", "f_s", "inf",
    "step-invariant", "impulse-invariant",
})


def _scan_ru_pdf_text(txt: str) -> list[str]:
    """Scan extracted RU PDF page text (ignoring CLI command lines) for English prose leaks."""
    leaks: list[str] = []
    for ln in txt.splitlines():
        s = ln.strip()
        if not s or s.startswith("$ ") or s.startswith("--"):
            continue
        # Strip inline or wrapped CLI invocations/flags printed in cover CLI box or logs
        if "filterbench " in s or re.search(r"--[a-z0-9-]+", s):
            s = re.sub(r"\$?\s*filterbench.*$", "", s)
            s = re.sub(r"--[a-z0-9-\ufffe]+(?:\s+\S+)?", "", s)
        # Skip pure CLI continuation line like "source --r0 600" or "50 --lc-topology pi"
        if re.fullmatch(r"(?:load|source|current)\s*", s):
            continue
        s = re.sub(r"\b\d+(?:\.\d+)?[eE][+-]?\d+\b", " ", s)
        s = re.sub(r"\b(?:RL|RS)\d+\b", " ", s)  # PDF text extractor joining "RL" + "50 Ω"
        for m in _GUI_WORD_RE.finditer(s):
            tok = m.group(0).rstrip("-_")
            if len(tok) < 3 or tok in _PDF_EXTRA_ALLOWED_ASCII:
                continue
            if re.fullmatch(r"(?:[A-Z]\d+[ab]?|(?:fz|RC|SOS|E)\d+|[pz]\d+)", tok):
                continue
            leaks.append(f"{tok!r} in: {ln.strip()[:120]}")
    return leaks


def test_all_34_presets_ru_bom_csv_and_pdf_reports(ru_win, tmp_path):
    """Validate RU BOM CSV (all 24 analog presets) and multi-page RU PDF reports across ALL 34 presets,
    plus EN single-language (zero Cyrillic) verification across every filter domain."""
    from PySide6.QtPdf import QPdfDocument
    from PySide6.QtWidgets import QApplication

    bom_csv_checked = 0
    pdf_checked = 0
    failures: list[str] = []

    for preset in BUILTIN_PRESETS:
        key = preset["key"]
        ru_win._load_example(key)
        # Keep only current preset's log entries so each PDF tests its own preset cleanly
        ru_win._raw_log_blocks = ru_win._raw_log_blocks[-2:]
        ru_win._refresh_logs_view()

        # 1. RU BOM CSV clipboard export for every preset with a schematic/BOM (24/24 analog presets)
        if ru_win._last_doc is not None and ru_win._last_doc.bom:
            bom_csv_checked += 1
            ru_win._on_copy_bom_csv()
            csv_txt = QApplication.clipboard().text()
            if "Поз.,Элемент,Номинал,Q / Потери,Резонанс,Кол-во,Идеал,Δ / Статус" not in csv_txt:
                failures.append(f"[{key}] RU BOM CSV missing localized headers")
            csv_rows = [ln for ln in csv_txt.splitlines() if ln.strip()]
            if len(csv_rows) != len(ru_win._last_doc.bom) + 1:
                failures.append(f"[{key}] RU BOM CSV row count mismatch: {len(csv_rows)} vs {len(ru_win._last_doc.bom) + 1}")
            lk_csv = _find_ru_gui_leaks(csv_txt)
            if lk_csv:
                failures.append(f"[{key}] RU BOM CSV leaks: {lk_csv}")

        # 2. Multi-page RU PDF report across ALL 34/34 presets
        pdf_path = ru_win.export_pdf(tmp_path / f"{key}_ru.pdf")
        pdoc = QPdfDocument()
        pdoc.load(str(pdf_path))
        try:
            pdf_checked += 1
            if pdoc.pageCount() < 4:
                failures.append(f"[{key}] RU PDF expected >=4 pages, got {pdoc.pageCount()}")
            full_ru_txt = []
            for pg in range(pdoc.pageCount()):
                ptxt = pdoc.getAllText(pg).text()
                full_ru_txt.append(ptxt)
                cleaned_nf = re.sub(r"\b(?:Q_L|Q_C|R_S|R_L|SRF)\s*=\s*inf\b", "", ptxt, flags=re.I)
                if _has_unexpected_nonfinite(cleaned_nf):
                    failures.append(f"[{key}] RU PDF p{pg + 1} unexpected nan/inf")
                lk_pdf = _scan_ru_pdf_text(ptxt)
                if lk_pdf:
                    failures.append(f"[{key}] RU PDF p{pg + 1} leaks: {lk_pdf[:3]}")
            if key == "active_gauss5_10k":
                p3 = full_ru_txt[2] if len(full_ru_txt) > 2 else ""
                if "Нет (апериодический)" not in p3 or "None (Aperiodic)" in p3:
                    failures.append(f"[{key}] RU PDF p3 missing aperiodic RU severity: {p3[-200:]!r}")
        finally:
            pdoc.close()

    assert bom_csv_checked == 24
    assert pdf_checked == 34
    assert not failures, f"RU BOM CSV / PDF failures ({len(failures)}):\n  " + "\n  ".join(failures[:25])

    # 3. Single-language EN PDF check (zero Cyrillic) across all 5 filter domains
    try:
        ru_win.set_language("en", persist=False)
        for key in ("ellip7_58m", "st_cheb1_5_1m_cur", "active_bessel4_20k", "iir_bessel4_4k_step", "fir_kaiser_bp"):
            ru_win._load_example(key)
            en_pdf = ru_win.export_pdf(tmp_path / f"{key}_en.pdf")
            pdoc = QPdfDocument()
            pdoc.load(str(en_pdf))
            try:
                en_all = "\n".join(pdoc.getAllText(i).text() for i in range(pdoc.pageCount()))
                cyr = [ch for ch in en_all if "\u0400" <= ch <= "\u04FF"]
                assert not cyr, f"[{key}] Unexpected Cyrillic in EN PDF: {''.join(cyr[:20])!r}"
            finally:
                pdoc.close()
    finally:
        ru_win.set_language("ru", persist=False)


def test_all_lc_presets_approx_metadata_norton_esl_and_srf_boundaries(ru_win):
    """Across ALL 13 doubly-terminated LC presets verify:
    1. LCLadder.approx matches the true filter family (Elliptic != Chebyshev-II, Coupled Cheb-I != Butterworth).
    2. split_element, scale_impedance, scale_frequency, and norton_transform preserve approx, balanced,
       ESL on series/shunt capacitors, DCR/SRF on inductors, and S21 invariance (< 1e-9 dB lossless).
    3. Exact boundary SRF == 1.5 * f_max and below-band SRF == 0.5 * f_max emit clean RU warnings."""
    from filterbench.lc import with_component_q, with_parasitics
    from filterbench.lc_transforms import norton_transform, scale_frequency

    _EXPECTED_APPROX_PREFIX = {
        "butterworth": "butterworth",
        "chebyshev1": "chebyshev",
        "chebyshev2": "chebyshev-ii",
        "elliptic": "elliptic",
        "bessel": "bessel",
        "gaussian": "gaussian",
        "legendre": "legendre",
    }

    lc_checked = 0
    norton_c_checked = 0
    norton_l_checked = 0

    for preset in BUILTIN_PRESETS:
        key = preset["key"]
        if preset["params"].get("domain", "analog") != "analog":
            continue
        ru_win._load_example(key)
        if ru_win._last_lc_ideal is None:
            continue
        lc_checked += 1

        lad_id = ru_win._last_lc_ideal
        spec = ru_win._last_spec
        assert lad_id.approx is not None, f"[{key}] lad_id.approx must never be None"
        want_pfx = _EXPECTED_APPROX_PREFIX[spec.approx.value]
        assert lad_id.approx.lower().startswith(want_pfx), (
            f"[{key}] wrong lad_id.approx={lad_id.approx!r} for spec.approx={spec.approx.value!r}"
        )
        if spec.approx.value == "elliptic":
            assert "chebyshev" not in lad_id.approx.lower(), f"[{key}] Elliptic mislabeled as {lad_id.approx!r}"

        f_op = lad_id.band[1] if (lad_id.is_band and lad_id.band) else lad_id.cutoff_hz
        f_chk = np.geomspace(f_op / 6.0, f_op * 2.5, 80)
        lad_par = with_component_q(lad_id, q_coil=130.0, q_cap=300.0, freq_dependent=True)
        lad_par = with_parasitics(lad_par, dcr_ohm=0.01, srf_hz=10.0 * f_op, esl_h=5e-12)
        assert lad_par.approx == lad_id.approx

        # Transforms preserve approx, balanced, ESL, DCR, SRF
        for tname, res_lad in (
            ("split", split_element(lad_par, 0, 2)),
            ("scale_z", scale_impedance(lad_par, 1.5)),
            ("scale_f", scale_frequency(lad_par, 2.0)),
        ):
            assert res_lad.approx == lad_par.approx, f"[{key}] {tname} lost approx"
            assert res_lad.balanced == lad_par.balanced, f"[{key}] {tname} lost balanced"
            if spec.approx.value != "butterworth":
                assert "Butterworth" not in res_lad.describe(), f"[{key}] {tname} reverted to Butterworth"
            for e in res_lad.elements:
                if e.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt"):
                    assert e.esl_h > 0.0, f"[{key}] {tname} lost ESL on {e.kind}"
                if e.kind in ("L_series", "L_shunt", "LpCp_series", "LsCs_shunt"):
                    assert e.dcr_ohm > 0.0 and e.srf_hz is not None, f"[{key}] {tname} lost DCR/SRF on {e.kind}"

        # Norton transform on every realizable pure C_series & L_series arm (both ESL preservation and lossless S21 invariance)
        _, s21_ref = ladder_s_params(lad_id, f_chk)
        db_ref = 20.0 * np.log10(np.maximum(np.abs(s21_ref), 1e-12))
        for idx, el in enumerate(lad_par.elements):
            if el.kind not in ("C_series", "L_series"):
                continue
            for n_cand in (1.05, 0.95, 1.25, 0.8):
                try:
                    nt_par = norton_transform(lad_par, idx, n_cand, side="load")
                    nt_id = norton_transform(lad_id, idx, n_cand, side="load")
                except ValueError:
                    continue
                if el.kind == "C_series":
                    norton_c_checked += 1
                    # Verify exact ESL scaling on newly created series capacitor CB (n * esl_h);
                    # if source-side CA was not absorbed into a left shunt, CA sits at idx and CB at idx+1.
                    cb_idx = idx if nt_par.absorbed_ca else idx + 1
                    c_arm = nt_par.ladder.elements[cb_idx]
                    assert c_arm.kind == "C_series" and c_arm.esl_h == pytest.approx(el.esl_h * n_cand, rel=1e-12)
                else:
                    norton_l_checked += 1
                assert nt_par.ladder.approx == lad_par.approx
                for ne in nt_par.ladder.elements:
                    if ne.kind in ("C_series", "C_shunt", "LpCp_series", "LsCs_shunt"):
                        assert ne.esl_h > 0.0, f"[{key}] Norton(idx={idx}, n={n_cand}) dropped ESL on {ne.kind}"
                    if ne.kind in ("L_series", "L_shunt", "LpCp_series", "LsCs_shunt"):
                        assert ne.dcr_ohm > 0.0 and ne.srf_hz is not None
                _, s21_nt = ladder_s_params(nt_id.ladder, f_chk)
                db_nt = 20.0 * np.log10(np.maximum(np.abs(s21_nt), 1e-12))
                ok = np.isfinite(db_ref) & np.isfinite(db_nt) & (db_ref > -80.0)
                assert float(np.max(np.abs(db_ref[ok] - db_nt[ok]))) < 1e-9
                break

        # Exact SRF == 1.5 * f_max (close-to-edge warning) & SRF == 0.5 * f_max (below-edge warning) in RU GUI
        has_ind = any(e.kind.startswith("L") for e in lad_id.elements)
        if has_ind:
            ru_win.ck_parasitics.setChecked(True)
            ru_win.ck_srf.setChecked(True)
            for srf_val, expected_ru in (
                (1.5 * f_op, "близка к рабочей границе"),
                (0.5 * f_op, "ниже рабочей границы"),
            ):
                ru_win.sp_srf.setValue(srf_val)
                n0 = len(ru_win.log_view.toPlainText().splitlines())
                ru_win.on_design()
                log_srf = "\n".join(ru_win.log_view.toPlainText().splitlines()[n0:])
                assert expected_ru in log_srf, f"[{key}] Missing RU SRF warning ({expected_ru!r}):\n{log_srf}"
                leaks_srf = _find_ru_english_leaks(log_srf)
                assert not leaks_srf, f"[{key}] SRF RU log leaks: {leaks_srf}"

    assert lc_checked == 13
    assert norton_c_checked >= 8 and norton_l_checked >= 3


def test_ru_manual_edit_undo_redo_mfb_refusal_and_s11_tradeoff(ru_win):
    """Verify RU localization of manual component edit badges, Undo/Redo transaction names,
    Active MFB BP sane-range refusal, and Discrete Fit reflection trade-off wording."""
    from filterbench.lc_tuning import DiscreteFitReport
    from filterbench.pdf_report import localize_log_text
    from filterbench.ui.component_dialog import ComponentEditResult

    # 1. Passive LC manual component edit + Undo/Redo in RU mode
    ru_win._load_example("bw5_1k")
    row_c1 = next(r for r in ru_win._last_doc.bom if r.refdes == "C1")
    ok = ru_win.apply_component_edit(
        "C1", ComponentEditResult(value=row_c1.raw_value * 1.1, q_value=None, apply_all_q=False, sync_r0=False)
    )
    assert ok
    assert "Ручная подстр." in ru_win.lbl_verify.text()
    assert "Manual Tune" not in ru_win.lbl_verify.text()

    n_u = len(ru_win.log_view.toPlainText().splitlines())
    assert ru_win.undo()
    undo_log = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_u:])
    assert "Отменено" in undo_log and "Правка C1" in undo_log
    assert not _find_ru_english_leaks(undo_log), f"Undo RU leaks: {undo_log}"

    # Trigger a real 'Parameter Change' undo entry and verify RU translation
    ru_win.sp_cutoff.setValue(2000.0)
    ru_win.on_design()
    ru_win._record_undo_step("Parameter Change")
    n_p = len(ru_win.log_view.toPlainText().splitlines())
    assert ru_win.undo()
    undo_param_log = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_p:])
    assert "Отменено 'Изменение параметров'" in undo_param_log
    assert "'Parameter Change'" not in undo_param_log
    assert not _find_ru_english_leaks(undo_param_log), f"Param undo RU leaks: {undo_param_log}"

    # Verify undoing a preset load also localizes the preset title cleanly (zero English words)
    ru_win._load_example("bw5_1k")
    n_pr = len(ru_win.log_view.toPlainText().splitlines())
    assert ru_win.undo()
    undo_preset_log = "\n".join(ru_win.log_view.toPlainText().splitlines()[n_pr:])
    assert "Отменено 'Пресет: " in undo_preset_log
    assert "5th-order" not in undo_preset_log and "E24 parts" not in undo_preset_log
    assert not _find_ru_english_leaks(undo_preset_log), f"Preset undo RU leaks: {undo_preset_log}"

    # 2. Singly-Terminated LC manual edit badge in RU mode
    ru_win._load_example("st_bessel5_1m")
    row_st = next(r for r in ru_win._last_doc.bom if r.editable and r.sub_part == "primary")
    ok_st = ru_win.apply_component_edit(
        row_st.refdes,
        ComponentEditResult(value=row_st.raw_value * 1.05, q_value=None, apply_all_q=False, sync_r0=False),
    )
    assert ok_st
    assert "Ручная подстр. (однонагр.)" in ru_win.lbl_verify.text()
    assert "Manual Tune" not in ru_win.lbl_verify.text()

    # 3. Active MFB BP sane-range refusal localized cleanly in RU
    mfb_raw = (
        "Active cascade unavailable: MFB BP stage 3 (w0 = 62831.9 rad/s, Q = 25.0): "
        "R2 = 12.5 Ω outside the sane range [100, 1e+07] at cap = 1e-08 F — "
        "refused rather than shipped with absurd resistors; try a different --cap"
    )
    mfb_ru = localize_log_text(mfb_raw, "ru")
    assert "Активный каскад недоступен:" in mfb_ru
    assert "вне допустимого диапазона" in mfb_ru
    assert not _find_ru_english_leaks(mfb_ru), f"MFB refusal RU leaks: {mfb_ru}"

    # 4. Discrete Fit reflection trade-off localized cleanly in RU
    ru_win._load_example("bw5_1k")
    lad = ru_win._last_lc_ideal
    rep = DiscreteFitReport(
        ideal_ladder=lad, naive_ladder=lad, fitted_ladder=lad,
        series_l="E96", series_c="E6",
        before_pb_delta_db=6.518, after_pb_delta_db=1.384,
        before_worst_s11_db=-6.88, after_worst_s11_db=-2.42,
        before_notch_err_pct=1.25, after_notch_err_pct=0.10,
        before_cost=8.832, after_cost=2.218, changes=(),
    )
    fit_ru = localize_log_text(rep.describe(), "ru")
    assert "Оптимизатор ряда E (фикс. L=E96, подбор C=E6):" in fit_ru
    assert "Худший |S11| в полосе:" in fit_ru
    assert "компромисс по отражению: хуже на 4.46 dB ради АЧХ S21" in fit_ru
    assert "Макс. ошибка частоты нуля:" in fit_ru
    assert "Итоговая невязка" in fit_ru
    assert not _find_ru_english_leaks(fit_ru), f"Discrete Fit RU leaks: {fit_ru}"
