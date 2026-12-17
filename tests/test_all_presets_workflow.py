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
