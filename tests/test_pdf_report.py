"""Tests for printable multi-page vector PDF engineering reports."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from filterbench.lc import ladder_s_params, with_component_q
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.pdf_report import PDFReportData, export_pdf_report
from filterbench.schematic import BOMRow, SchematicDocument, schematic_from_lc_ladder


def test_export_pdf_report_analog_lc_with_bom_and_logs(tmp_path: Path):
    lad_id = stopband_lc_ladder(7, "Elliptic", "lowpass", 50.0, 58e6, 0.08, 50.0, topology="pi")
    lad_rl = with_component_q(lad_id, q_coil=130.0, q_cap=300.0, freq_dependent=True)
    doc = schematic_from_lc_ladder(lad_rl, approx_label="Elliptic", rp_db=0.08, rs_db=50.0,
                                   badge="✓ ABCD Verified")

    f = np.geomspace(5e6, 500e6, 400)
    s11_id, s21_id = ladder_s_params(lad_id, f)
    s11_rl, s21_rl = ladder_s_params(lad_rl, f)
    ph = np.degrees(np.unwrap(np.angle(s21_rl)))
    gd = -np.gradient(np.unwrap(np.angle(s21_rl)), 2 * np.pi * f)

    # Include multi-page logs to verify auto-pagination
    long_logs = "\n".join(f"[16:00:{i % 60:02d}] [LOG] Entry #{i}: verified ABCD residual = 1.2e-14 dB" for i in range(95))

    data = PDFReportData(
        project_name="RF-58M",
        title="Elliptic Lowpass N=7 (58 MHz)",
        domain="analog",
        verify_badge="✓ ABCD Verified",
        cli_command="filterbench design --approx elliptic --type lowpass --order 7 --cutoff 58e6 --lc",
        spec_summary=[("Domain", "Analog"), ("Order", "7"), ("Cutoff", "58 MHz"), ("R0", "50 Ω")],
        schematic=doc,
        f_hz=f,
        s21_db=20 * np.log10(np.maximum(np.abs(s21_rl), 1e-12)),
        s11_db=20 * np.log10(np.maximum(np.abs(s11_rl), 1e-12)),
        base_s21_db=20 * np.log10(np.maximum(np.abs(s21_id), 1e-12)),
        base_s11_db=20 * np.log10(np.maximum(np.abs(s11_id), 1e-12)),
        phase_deg=ph,
        group_delay_s=gd,
        s11_complex=s11_rl,
        base_s11_complex=s11_id,
        cutoff_hz=58e6,
        network_details=lad_rl.describe(approx="Elliptic"),
        logs_text=long_logs,
    )

    out = export_pdf_report(data, tmp_path / "rf58_report")
    assert out.suffix == ".pdf"
    assert out.exists()
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert b"%%EOF" in raw[-128:]
    # Multi-page PDF (> 4 pages due to 95-line log pagination)
    assert raw.count(b"/Type /Page\n") + raw.count(b"/Type /Page ") >= 5


def test_export_pdf_report_overflow_bom_and_digital_fir(tmp_path: Path):
    # High-row BOM (>12 rows triggers BOM continuation page)
    bom = [BOMRow(f"C{i}", "Shunt Cap", f"{i * 10} pF", "Q=300", "—") for i in range(1, 20)]
    doc = SchematicDocument(title="Large Ladder", subtitle_lines=[], width=600, height=300, bom=bom)
    f = np.linspace(0, 24000, 256)
    data = PDFReportData(
        project_name="BigBOM",
        title="Large BOM Test",
        domain="fir",
        schematic=doc,
        f_hz=f,
        s21_db=np.zeros_like(f),
        phase_deg=np.zeros_like(f),
        group_delay_s=np.ones_like(f) * 1e-3,
        log_freq=False,
        fir_taps=np.sinc(np.linspace(-4, 4, 33)),
        fir_window="hamming",
        step_t=np.arange(32) / 48000.0,
        step_y=np.ones(32),
        imp_t=np.arange(32) / 48000.0,
        imp_y=np.zeros(32),
        logs_text="[12:00:00] [FIR] 33-tap Hamming lowpass",
    )
    out = export_pdf_report(data, tmp_path / "fir_bigbom.pdf")
    assert out.exists()
    raw = out.read_bytes()
    assert raw.startswith(b"%PDF-")
    assert len(raw) > 20_000


def test_export_pdf_report_directory_auto_timestamps_filename(tmp_path: Path):
    import re
    from filterbench.core import Approximation, FilterSpec, FilterType, design_prototype, impulse_response, step_response

    proto = design_prototype(FilterSpec(Approximation.ELLIPTIC, FilterType.LOWPASS, 5, 10e6, rp_db=0.1, rs_db=50.0))
    tr_s = step_response(proto, points=600)
    tr_i = impulse_response(proto, points=600)

    data = PDFReportData(
        project_name="Elliptic_10M",
        title="Elliptic LP N=5 (10 MHz)",
        domain="analog",
        step_t=tr_s.t,
        step_y=tr_s.y,
        imp_t=tr_i.t,
        imp_y=tr_i.y,
        logs_text="[12:00:00] [RINGING] verified",
    )
    out = export_pdf_report(data, tmp_path)
    assert out.parent == tmp_path
    assert re.match(r"^Elliptic_10M_\d{8}_\d{6}\.pdf$", out.name)
    assert out.exists() and out.read_bytes().startswith(b"%PDF-")

