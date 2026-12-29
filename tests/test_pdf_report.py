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


def _extract_pdf_pages_text(pdf_path: Path) -> list[str]:
    from PySide6.QtPdf import QPdfDocument

    doc = QPdfDocument()
    doc.load(str(pdf_path))
    try:
        return [doc.getAllText(i).text() for i in range(doc.pageCount())]
    finally:
        doc.close()


def test_export_pdf_strictly_single_language_en_and_ru(tmp_path: Path):
    """Verify EN PDF has zero Cyrillic and RU PDF has zero English headings/labels."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from filterbench.core import Approximation
    from filterbench.ui.main_window import FilterBenchWindow

    _app = QApplication.instance() or QApplication([])
    win = FilterBenchWindow(prompt_on_close=False)
    win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
    win.sp_order.setValue(5)
    win.sp_cutoff.setValue(39e6)
    win.sp_rp.setValue(0.08)
    win.sp_rs.setValue(30.0)
    win.ck_ql.setChecked(True)
    win.sp_ql.setValue(130.0)
    win.ck_qc.setChecked(True)
    win.sp_qc.setValue(300.0)
    win.on_design()

    # Switch to RU, export RU PDF; then switch back to EN and export EN PDF
    win.set_language("ru", persist=False)
    ru_pdf = win.export_pdf(tmp_path / "report_ru.pdf")
    win.set_language("en", persist=False)
    en_pdf = win.export_pdf(tmp_path / "report_en.pdf")

    en_pages = _extract_pdf_pages_text(en_pdf)
    ru_pages = _extract_pdf_pages_text(ru_pdf)
    assert len(en_pages) >= 4
    assert len(ru_pages) >= 4

    en_all = "\n".join(en_pages)
    ru_all = "\n".join(ru_pages)

    # EN PDF must contain ZERO Cyrillic characters across every page
    cyr_in_en = [ch for ch in en_all if "\u0400" <= ch <= "\u04FF"]
    assert not cyr_in_en, f"Found unexpected Cyrillic in EN PDF: {''.join(cyr_in_en[:30])!r}"
    assert "FilterBench Engineering Design Report" in en_pages[0]
    assert "Design Specification" in en_pages[0]
    assert "Bill of Materials (BOM)" in en_pages[0]
    assert "Page 1 of" in en_pages[0]
    assert "Magnitude (dB)" in en_pages[1]
    assert "Smith Chart" in en_pages[2]

    # RU PDF must be Russian on every page with zero leaked English section/header/axis labels
    assert sum(1 for ch in ru_all if "\u0400" <= ch <= "\u04FF") > 600
    assert "Инженерный отчёт FilterBench" in ru_pages[0]
    assert "Спецификация фильтра" in ru_pages[0]
    assert "Принципиальная схема (вектор)" in ru_pages[0]
    assert "Спецификация элементов (BOM)" in ru_pages[0]
    assert "Стр. 1 из" in ru_pages[0]
    assert "Амплитуда (dB)" in ru_pages[1]
    assert "Диаграмма Смита" in ru_pages[2]
    assert "Карта полюсов и нулей" in ru_pages[2]
    assert "Отчёт о реализации цепи и элементах" in ru_pages[3]
    assert "Журнал приложения и история верификации" in ru_pages[3]

    # Verify canonical technical tokens remain intact in RU PDF
    assert "39 MHz" in ru_pages[0]
    assert "50 Ω" in ru_pages[0]
    assert "$ filterbench design" in ru_pages[0]

    # Ensure zero leaked English UI/section/chart strings in RU PDF
    forbidden_en_in_ru = (
        "FilterBench Engineering Design Report",
        "Design Specification",
        "Circuit Schematic (Vector)",
        "Bill of Materials (BOM)",
        "Magnitude (dB)",
        "Phase (deg)",
        "Smith Chart",
        "Polar Response",
        "Pole-Zero Map",
        "Step Response",
        "Application Logs & Verification History",
        "Network Realization & Element Report",
        "Page 1 of",
        "Generated ",
        "Фильтр Ringing",
        "устан.d",
        "Verification:",
        "Loss model:",
    )
    for bad in forbidden_en_in_ru:
        assert bad not in ru_all, f"Leaked English phrase {bad!r} found in RU PDF"


def test_pdf_parasitic_schematic_non_truncated_bode_and_split_time_charts(tmp_path: Path):
    """Verify stacked parasitic schematic labels, full Bode title, clean project name & split Step/Impulse."""
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from filterbench.core import Approximation, FilterType
    from filterbench.schematic import split_q_lines
    from filterbench.ui.main_window import FilterBenchWindow

    assert split_q_lines("Q=120 · DCR=150 mΩ · SRF=500 MHz") == ["Q=120", "DCR=150 mΩ", "SRF=500 MHz"]
    assert split_q_lines("Q=300 · ESL=300 pH") == ["Q=300", "ESL=300 pH"]
    assert split_q_lines("") == []

    _app = QApplication.instance() or QApplication([])
    win = FilterBenchWindow(prompt_on_close=False)
    try:
        win._project_path = tmp_path / "active_filter.fbench.json"
        win.cb_approx.setCurrentIndex(win.cb_approx.findData(Approximation.ELLIPTIC))
        win.cb_type.setCurrentIndex(win.cb_type.findData(FilterType.BANDPASS))
        win.sp_order.setValue(3)
        win.sp_cutoff.setValue(55.1e6)
        win.sp_cutoff2.setValue(60.9e6)
        win.sp_rp.setValue(0.5)
        win.sp_rs.setValue(60.0)
        win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_t"))
        win.ck_ql.setChecked(True)
        win.sp_ql.setValue(120.0)
        win.ck_qc.setChecked(True)
        win.sp_qc.setValue(300.0)
        win.ck_parasitics.setChecked(True)
        win.sp_dcr.setValue(0.15)
        win.ck_srf.setChecked(True)
        win.sp_srf.setValue(500e6)
        win.ck_esl.setChecked(True)
        win.sp_esl.setValue(300e-12)
        win.cb_eseries_l.setCurrentIndex(win.cb_eseries_l.findData("E96"))
        win.cb_eseries_c.setCurrentIndex(win.cb_eseries_c.findData("E96"))
        win.on_design()

        # Verify horizontal and vertical spacing expands cleanly when parasitics are present
        doc = win.schematic_view.document
        assert doc is not None
        shunt_ind = [s for s in doc.symbols if s.kind == "inductor" and s.orientation == "V"]
        assert len(shunt_ind) >= 2
        assert abs(shunt_ind[1].x - shunt_ind[0].x) >= 115.0

        # Verify series parallel-LC tanks (lc_pi) expand vertical branch gap for multi-line parasitics
        win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_pi"))
        win.on_design()
        doc_pi = win.schematic_view.document
        assert doc_pi is not None
        l_tanks = [s for s in doc_pi.symbols if s.sub_part == "tank_l" and s.orientation == "H"]
        c_tanks = [s for s in doc_pi.symbols if s.sub_part == "tank_c" and s.orientation == "H"]
        assert len(l_tanks) >= 2 and len(c_tanks) >= 2
        assert abs(c_tanks[0].y - l_tanks[0].y) >= 80.0
        # Restore lc_t for the remaining PDF assertions
        win.cb_analog_mode.setCurrentIndex(win.cb_analog_mode.findData("lc_t"))
        win.on_design()

        # Project name strips compound .fbench.json cleanly
        rep_ru_data = win.build_pdf_report_data()
        assert rep_ru_data.project_name == "active_filter"

        # RU PDF: full non-truncated Bode title, split Step + Impulse charts & printable-width margin check
        win.set_language("ru", persist=False)
        ru_pdf = win.export_pdf(tmp_path / "bp58_ru.pdf")
        ru_pages = _extract_pdf_pages_text(ru_pdf)
        ru_all = "\n".join(ru_pages)
        assert "active_filter.fbench" not in ru_all
        assert "55.1–60.9 MHz" in ru_all
        assert "55.1–60.9 MH…" not in ru_all
        assert "55.1–60.9 MH..." not in ru_all
        assert "Переходная характеристика (ПХ)" in ru_all
        assert "Импульсная характеристика (ИХ / звон)" in ru_all

        # Every page's rendered ink must stay inside the printable content width (~[0.065, 0.935])
        from PySide6.QtCore import QSize
        from PySide6.QtGui import QImage
        from PySide6.QtPdf import QPdfDocument

        qdoc = QPdfDocument()
        qdoc.load(str(ru_pdf))
        try:
            w_px, h_px = 620, 877
            for pi in range(qdoc.pageCount()):
                img = qdoc.render(pi, QSize(w_px, h_px)).convertToFormat(QImage.Format.Format_RGB888)
                arr = np.frombuffer(img.constBits(), dtype=np.uint8).reshape((h_px, img.bytesPerLine()))
                rgb = arr[:, : w_px * 3].reshape((h_px, w_px, 3))
                cols = np.where(np.any(np.any(rgb < 250, axis=2), axis=0))[0]
                assert cols.size > 0
                assert cols[0] / w_px >= 0.055, f"Page {pi + 1} left overflow: {cols[0] / w_px:.4f}"
                assert cols[-1] / w_px <= 0.940, f"Page {pi + 1} right overflow: {cols[-1] / w_px:.4f}"
        finally:
            qdoc.close()

        # EN PDF: split Step + Impulse charts
        win.set_language("en", persist=False)
        en_pdf = win.export_pdf(tmp_path / "bp58_en.pdf")
        en_all = "\n".join(_extract_pdf_pages_text(en_pdf))
        assert "Step Response" in en_all
        assert "Impulse Response & Ringing" in en_all
    finally:
        win.close()
        win.deleteLater()



