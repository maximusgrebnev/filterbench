"""Printable multi-page vector PDF engineering report generator for FilterBench.

Exports a complete, print-ready A4/US-Letter engineering dossier containing:
  • Page 1: Executive summary, specification table, reproducible CLI command,
            100% vector circuit schematic, and Bill of Materials (auto-paginated).
  • Page 2: Printable vector S-Parameters / Bode plots (Magnitude, Phase, Delay).
  • Page 3: RF Smith Chart, Polar locus, Pole-Zero map (or FIR taps), and
            Time-Domain step/impulse responses.
  • Page 4+: Complete network summary & wrapped, paginated Application Logs.

Pure Python + Matplotlib ``PdfPages`` (no Qt dependency), atomic file write,
and true white-paper print palette regardless of active GUI theme.
"""
from __future__ import annotations

import datetime
import math
import os
import re
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Arc, Circle, FancyBboxPatch, Polygon

from . import __version__
from .core.timedomain import TimeResponse, analyze_ringing
from .exports import timestamped_filename
from .schematic import BOMRow, SchematicDocument, split_q_lines
from .smith import constant_r_circle, constant_x_circle

__all__ = [
    "PDFReportData",
    "export_pdf_report",
    "localize_engineering_phrase",
    "localize_bom_field",
    "localize_network_report",
    "localize_log_text",
]

SUPPORTED_PDF_LANGUAGES = ("en", "ru")


def _norm_lang(lang: str | None) -> str:
    s = str(lang or "en").strip().lower()
    return "ru" if s.startswith("ru") else "en"


_PDF_RU: dict[str, str] = {
    "report_banner": "Инженерный отчёт FilterBench",
    "design_spec": "Спецификация фильтра",
    "fallback_design": "Проект",
    "fallback_domain": "Область",
    "schematic_title": "Принципиальная схема (вектор)",
    "bom_title": "Спецификация элементов (BOM)",
    "bom_cont": "Спецификация элементов (продолжение)",
    "realization_summary": "Сводка реализации фильтра",
    "digital_no_sch": "Цифровая реализация (без аналоговой LC/ОУ схемы).",
    "net_report": "Отчёт о реализации цепи и элементах",
    "logs_title": "Журнал приложения и история верификации",
    "logs_cont": "Журнал приложения (продолжение)",
    "logs_empty": "(Записи журнала приложения отсутствуют.)",
    "footer_gen": "Создано {timestamp}  ·  FilterBench Open-Source EDA (Apache-2.0)",
    "footer_page": "Стр. {page} из {total}",
    "meta_title": "Отчёт FilterBench — {title}",
    "meta_subject": "Синтез фильтра, схема, спецификация (BOM), S-параметры и журнал ({project})",
    # BOM column headers
    "col_refdes": "Поз.",
    "col_element": "Элемент",
    "col_value": "Номинал",
    "col_q": "Q / Потери",
    "col_res": "Резонанс",
    "col_qty": "Кол-во",
    "col_ideal": "Идеал",
    "col_delta": "Δ / Статус",
    # Bode page
    "bode_title": "Частотная характеристика / S-параметры — {title}",
    "mag_ylabel": "Амплитуда (dB)",
    "phase_ylabel": "Фаза (deg)",
    "delay_ylabel": "ГВЗ ({unit})",
    "freq_xlabel": "Частота ({unit})",
    "base_s21": "Идеал S21",
    "base_s11": "Идеал S11",
    "base_phase": "Идеал ФЧХ",
    "base_delay": "Идеал ГВЗ",
    # RF & Time page
    "smith_title": "Диаграмма Смита (R0 = {r0:g} Ω)",
    "smith_na": "Диаграмма Смита применима\nк пассивным LC-цепям",
    "base_s11_short": "Идеал S11",
    "polar_title": "Полярная характеристика H(jω)",
    "fir_title": "Отводы ИХ FIR ({n}, {win})",
    "sample_xlabel": "Отсчёт n",
    "pz_title": "Карта полюсов и нулей ({dom}-плоскость)",
    "pz_real": "Действ. (σ, {unit})",
    "pz_imag": "Мним. (jω, {unit})",
    "poles": "Полюсы",
    "zeros": "Нули",
    "time_title": "Переходная и импульсная характеристики (звон)",
    "time_title_short": "Временные характеристики",
    "step_title": "Переходная характеристика (ПХ)",
    "imp_title": "Импульсная характеристика (ИХ / звон)",
    "time_na": "Временные характеристики недоступны",
    "step_lbl": "ПХ",
    "step_ylabel": "Переходная х-ка",
    "imp_lbl": "ИХ",
    "imp_ylabel": "Импульс / Звон",
    "imp_ylabel_scaled": "Импульс / Звон ({scale})",
    "time_xlabel": "Время ({unit})",
    "ring_line1": "Звон фильтра ({sev}): 1-й лепесток {lobe:.1f}% · {energy:.1f}% энергии",
    "ring_pre": " · предзвон {pre:.1f}%",
    "ring_settle": "±{pct}% устан. {val:.3g} {unit}",
    # Ringing severities
    "sev_None (Aperiodic)": "Нет (апериодический)",
    "sev_Minimal": "Минимальный",
    "sev_Low": "Низкий",
    "sev_Moderate": "Умеренный",
    "sev_High": "Высокий",
    "sev_Severe": "Сильный",
    # BOM cell tokens
    "bom_Source R": "Сопр. источника",
    "bom_Source R (bal ×2)": "Сопр. источника (симм. ×2)",
    "bom_Load R": "Сопр. нагрузки",
    "bom_Load R (diff)": "Сопр. нагрузки (дифф.)",
    "bom_Series Inductor": "Послед. индуктивность",
    "bom_Shunt Inductor": "Паралл. индуктивность",
    "bom_Series Capacitor": "Послед. конденсатор",
    "bom_Shunt Capacitor": "Паралл. конденсатор",
    "bom_Series L (bal ×2)": "Послед. L (симм. ×2)",
    "bom_Series C (bal ×2)": "Послед. C (симм. ×2)",
    "bom_Shunt L (diff)": "Паралл. L (дифф.)",
    "bom_Shunt C (diff)": "Паралл. C (дифф.)",
    "bom_Series L (BP)": "Послед. L (ПФ)",
    "bom_Series C (BP)": "Послед. C (ПФ)",
    "bom_Shunt L (BP)": "Паралл. L (ПФ)",
    "bom_Shunt C (BP)": "Паралл. C (ПФ)",
    "bom_Series L (BP, bal ×2)": "Послед. L (ПФ, симм. ×2)",
    "bom_Series C (BP, bal ×2)": "Послед. C (ПФ, симм. ×2)",
    "bom_Shunt L (BP, diff)": "Паралл. L (ПФ, дифф.)",
    "bom_Shunt C (BP, diff)": "Паралл. C (ПФ, дифф.)",
    "bom_Tank L (series)": "Послед. контур L",
    "bom_Tank C (series)": "Послед. контур C",
    "bom_Tank L (bal ×2)": "Послед. контур L (симм. ×2)",
    "bom_Tank C (bal ×2)": "Послед. контур C (симм. ×2)",
    "bom_Shunt SLC L": "Паралл. контур L",
    "bom_Shunt SLC C": "Паралл. контур C",
    "bom_Shunt SLC L (diff)": "Паралл. контур L (дифф.)",
    "bom_Shunt SLC C (diff)": "Паралл. контур C (дифф.)",
    "bom_Sallen-Key LP (1 OA)": "Саллен-Ки ФНЧ (1 ОУ)",
    "bom_Sallen-Key HP (1 OA)": "Саллен-Ки ФВЧ (1 ОУ)",
    "bom_MFB LP (1 OA)": "MFB ФНЧ (1 ОУ)",
    "bom_MFB BP (1 OA)": "MFB ПФ (1 ОУ)",
    "bom_Notch Summer (3 OA)": "Режектор-сумматор (3 ОУ)",
    "bom_1st-Order RC LP": "RC ФНЧ 1-го порядка",
    "bom_1st-Order CR HP": "CR ФВЧ 1-го порядка",
    "bom_Gain (inverting)": "Усиление (инверт.)",
    "bom_Gain (noninverting)": "Усиление (неинверт.)",
    "bom_Gain (divider)": "Усиление (делитель)",
    "bom_Gain (unity)": "Усиление (1×)",
    "bom_Buffered": "Буфериз.",
    "bom_Transformed": "Трансф.",
    "bom_Edited": "Правка",
    "bom_Ideal": "Идеал",
    "bom_Exact": "Точно",
    "bom_Unity": "1×",
}

_PDF_EN: dict[str, str] = {
    "report_banner": "FilterBench Engineering Design Report",
    "design_spec": "Design Specification",
    "fallback_design": "Design",
    "fallback_domain": "Domain",
    "schematic_title": "Circuit Schematic (Vector)",
    "bom_title": "Bill of Materials (BOM)",
    "bom_cont": "Bill of Materials (Continued)",
    "realization_summary": "Filter Realization Summary",
    "digital_no_sch": "Digital domain realization (no analog LC/op-amp schematic).",
    "net_report": "Network Realization & Element Report",
    "logs_title": "Application Logs & Verification History",
    "logs_cont": "Application Logs (Continued)",
    "logs_empty": "(No application log entries recorded.)",
    "footer_gen": "Generated {timestamp}  ·  FilterBench Open-Source EDA (Apache-2.0)",
    "footer_page": "Page {page} of {total}",
    "meta_title": "FilterBench Report — {title}",
    "meta_subject": "Filter Synthesis, Schematic, BOM, S-Parameters & Logs ({project})",
    "col_refdes": "RefDes",
    "col_element": "Element",
    "col_value": "Value",
    "col_q": "Q / Loss",
    "col_res": "Resonance",
    "col_qty": "Qty",
    "col_ideal": "Ideal",
    "col_delta": "Δ / Status",
    "bode_title": "Frequency Response / S-Parameters — {title}",
    "mag_ylabel": "Magnitude (dB)",
    "phase_ylabel": "Phase (deg)",
    "delay_ylabel": "Delay ({unit})",
    "freq_xlabel": "Frequency ({unit})",
    "base_s21": "Base S21 (ideal)",
    "base_s11": "Base S11 (ideal)",
    "base_phase": "Base Phase",
    "base_delay": "Base Delay",
    "smith_title": "Smith Chart (R0 = {r0:g} Ω)",
    "smith_na": "Smith chart applies to Passive LC ladders",
    "base_s11_short": "Base S11",
    "polar_title": "Polar Response H(jω)",
    "fir_title": "FIR Impulse Taps ({n}, {win})",
    "sample_xlabel": "Sample n",
    "pz_title": "{dom}-Plane Pole-Zero Map",
    "pz_real": "Real (σ, {unit})",
    "pz_imag": "Imag (jω, {unit})",
    "poles": "Poles",
    "zeros": "Zeros",
    "time_title": "Time-Domain Step & Impulse Ringing",
    "time_title_short": "Time-Domain Response",
    "step_title": "Step Response",
    "imp_title": "Impulse Response & Ringing",
    "time_na": "Time-domain response unavailable",
    "step_lbl": "Step",
    "step_ylabel": "Step Response",
    "imp_lbl": "Impulse",
    "imp_ylabel": "Impulse / Ringing",
    "imp_ylabel_scaled": "Impulse / Ringing ({scale})",
    "time_xlabel": "Time ({unit})",
    "ring_line1": "Filter Ringing ({sev}): 1st lobe {lobe:.1f}% · {energy:.1f}% energy",
    "ring_pre": " · pre {pre:.1f}%",
    "ring_settle": "±{pct}% settle {val:.3g} {unit}",
}


def _pt(key: str, lang: str, **kwargs) -> str:
    table = _PDF_RU if lang == "ru" else _PDF_EN
    template = table.get(key, _PDF_EN.get(key, key))
    return template.format(**kwargs) if kwargs else template


_RU_PHRASE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    # Longest phrases first so shorter words never split longer phrases
    ("FilterBench Engineering Design Report", "Инженерный отчёт FilterBench"),
    ("Digital IIR filter — inspect z-plane poles/zeros in Charts and CLI output in App Logs.", "Цифровой IIR-фильтр — полюсы/нули z-плоскости на вкладке «Графики», команда CLI в «Журнале»."),
    ("Digital FIR filter — inspect impulse taps in Charts and CLI output in App Logs.", "Цифровой FIR-фильтр — отводы ИХ на вкладке «Графики», команда CLI в «Журнале»."),
    ("Singly-terminated LC ladders apply to symmetric filters only.", "Однонагруженные LC-цепи применимы только к симметричным фильтрам."),
    ("Asymmetrical LP·HP bandpass is an active/digital construction. Switch Topology to 'Active Op-Amp Cascade' to view its schematic.", "Асимметричный ПФ (ФНЧ·ФВЧ) реализуется активно или цифрово. Выберите «Активный каскад ОУ» для просмотра схемы."),
    ("Coupled Shunt-C LC Ladder", "LC-цепь (связ. Шунт C)"),
    ("Coupled Series-C LC Ladder", "LC-цепь (связ. Послед. C)"),
    ("Equal Inductors LC Ladder", "LC-цепь (равные L)"),
    ("Equal-L LC Ladder", "LC-цепь (равные L)"),
    ("Singly Terminated at Load", "Одност. нагрузка (выход)"),
    ("Singly Terminated at Source", "Одност. нагрузка (вход)"),
    ("Singly Terminated (Current)", "Одност. нагрузка (ток)"),
    ("Singly Terminated", "Одност. нагрузка"),
    ("Singly-Terminated (load)", "Однонагруж. (нагрузка)"),
    ("Singly-Terminated (source)", "Однонагруж. (источник)"),
    ("Singly-Terminated (current)", "Однонагруж. (ток)"),
    ("Singly-Terminated", "Однонагруж."),
    ("Coupled Shunt-C Verified", "Связ. Шунт C проверено"),
    ("Coupled Series-C Verified", "Связ. Послед. C проверено"),
    ("Coupled Shunt-C", "Связ. Шунт C"),
    ("Coupled Series-C", "Связ. Послед. C"),
    ("Equal Inductors", "Равные индуктивности"),
    ("Equal-L", "Равные L"),
    ("Active Sallen-Key / Auto", "Активный Саллен–Ки / Авто"),
    ("Active MFB (Inverting)", "Активный MFB (инвертир.)"),
    ("Active Tow-Thomas Biquad (3 OA)", "Активный Тау–Томас (3 ОУ)"),
    ("Active Akerberg-Mossberg (3 OA)", "Активный Акерберг–Моссберг (3 ОУ)"),
    ("Active State-Variable SVF (3 OA)", "Активный SVF с перем. сост. (3 ОУ)"),
    ("Sallen-Key / Auto", "Саллен–Ки / Авто"),
    ("MFB (Inverting)", "MFB (инвертир.)"),
    ("Tow-Thomas Biquad (3 OA)", "Тау–Томас (3 ОУ)"),
    ("Akerberg-Mossberg (3 OA)", "Акерберг–Моссберг (3 ОУ)"),
    ("State-Variable SVF (3 OA)", "С переменными сост. SVF (3 ОУ)"),
    ("Active Op-Amp Cascade", "Активный каскад ОУ"),
    ("Active Cascade", "Активный каскад"),
    ("SK Low-Pass", "Саллен–Ки ФНЧ"),
    ("SK High-Pass", "Саллен–Ки ФВЧ"),
    ("MFB Low-Pass", "MFB ФНЧ"),
    ("MFB Band-Pass", "MFB ПФ"),
    ("Tow-Thomas LP", "Тау–Томас ФНЧ"),
    ("Tow-Thomas HP", "Тау–Томас ФВЧ"),
    ("Tow-Thomas BP", "Тау–Томас ПФ"),
    ("Akerberg-M. LP", "Акерберг–М. ФНЧ"),
    ("Akerberg-M. HP", "Акерберг–М. ФВЧ"),
    ("Akerberg-M. BP", "Акерберг–М. ПФ"),
    ("SVF LP", "SVF ФНЧ"),
    ("SVF HP", "SVF ФВЧ"),
    ("SVF BP", "SVF ПФ"),
    ("Active Notch", "Активн. режектор"),
    ("1st-Order CR HP", "CR ФВЧ 1-го пор."),
    ("1st-Order RC LP", "RC ФНЧ 1-го пор."),
    ("Gain (inverting)", "Усиление (инверт.)"),
    ("Gain (noninverting)", "Усиление (неинв.)"),
    ("Gain (divider)", "Усиление (делит.)"),
    ("Gain (unity)", "Усиление (1×)"),
    ("LC Ladder", "LC-цепь"),
    ("ABCD Verified", "ABCD проверено"),
    ("Darlington Verified", "Дарлингтон проверено"),
    ("Norton Verified", "Нортон проверено"),
    ("Cascade Verified", "Каскад проверен"),
    ("identity:", "тождество:"),
    ("ST-Load Verified", "Однонагр. (нагр.) проверено"),
    ("ST-Source Verified", "Однонагр. (ист.) проверено"),
    ("ST-Current Verified", "Однонагр. (ток) проверено"),
    ("ST Verified", "Однонагр. проверено"),
    ("ideal, then Q applied", "идеал, затем учтены Q"),
    ("then Q applied", "затем учтены Q"),
    ("ideal:", "идеал:"),
    ("Discrete Fit", "Подбор E"),
    ("LC Transformed", "LC трансформ."),
    ("Manual Tune (ST)", "Ручная подстр. (однонагр.)"),
    ("Manual Tune", "Ручная подстр."),
    ("Prototype Only (Asym BP)", "Только прототип (асимм. ПФ)"),
    ("Prototype Only", "Только прототип"),
    ("Constant-Q RF", "Пост. Q (ВЧ)"),
    ("Constant-Q", "Пост. Q"),
    ("Fixed-f0 ESR", "Фикс. f0 ESR"),
    ("[Balanced Differential]", "[Симметричн. дифф.]"),
    ("Balanced Differential (Z/2 per rail)", "Симметричн. дифф. (Z/2 на шину)"),
    ("Balanced", "Симметричн."),
    ("Base C =", "Базовый C ="),
    ("E-series snapping", "Подбор ряда E"),
    ("E-series", "ряд E"),
    ("totals:", "итого:"),
    ("(LP·HP cascade)", "(каскад ФНЧ·ФВЧ)"),
    ("(band edge = -Rs point)", "(граница полосы = точка −Rs)"),
    ("(at cutoff)", "(на частоте среза)"),
    ("(bilinear, prewarped)", "(билинейн., с преддыск.)"),
    ("(step-invariant)", "(инвар. ПХ)"),
    ("(impulse-invariant)", "(инвар. ИХ)"),
    ("asym-bandpass", "асим. ПФ"),
    ("Topology:", "Топология:"),
    ("Prototype ", "Прототип "),
    ("Realized ", "Реализ. "),
    ("Realized", "Реализ."),
    ("Lowpass", "ФНЧ"),
    ("Highpass", "ФВЧ"),
    ("Bandpass", "ПФ"),
    ("Bandstop", "РФ"),
    ("Low-Pass", "ФНЧ"),
    ("High-Pass", "ФВЧ"),
    ("Band-Pass", "ПФ"),
    ("Band-Stop", "РФ"),
    ("Butterworth", "Баттерворт"),
    ("Chebyshev II", "Чебышёв II"),
    ("Chebyshev I", "Чебышёв I"),
    ("Chebyshev2", "Чебышёв II"),
    ("Chebyshev1", "Чебышёв I"),
    ("Elliptic (Cauer)", "Эллиптический (Кауэр)"),
    ("Elliptic", "Эллиптический"),
    ("Bessel", "Бессель"),
    ("Gaussian", "Гауссов"),
    ("Legendre", "Лежандр"),
    ("Tuned", "Подстр."),
    ("Transformed", "Трансф."),
    ("Fitted", "Подобр."),
    ("Exact", "Точно"),
    ("Ideal", "Идеал"),
    ("Source", "Источник"),
    ("Load", "Нагрузка"),
    ("Order", "Порядок"),
    ("Stage", "Каскад"),
    ("Stages", "Каскады"),
    ("Elements", "Элементы"),
    ("Element", "Элемент"),
    ("Taps", "Отводы"),
    ("Window", "Окно"),
    ("Sample Rate", "Частота дискр."),
    ("Cutoff", "Срез"),
    ("Ripple", "Пульсации"),
    ("Stopband", "Полоса загражд."),
    ("Passband", "Полоса пропускания"),
    ("Impedance", "Импеданс"),
    ("Linear Phase", "Линейная фаза"),
    ("Stable IIR", "Устойчивый IIR"),
    ("Check Poles", "Проверьте полюсы"),
    ("Source: ", "Источник: "),
    ("Parsed: ", "Распознано: "),
    ("Embedded reference elements:", "Встроенных эталонных элементов:"),
    ("Warnings:", "Предупреждения:"),
    ("Active cascade unavailable:", "Активный каскад недоступен:"),
    ("Singly-terminated LC unavailable:", "Однонагруженная LC-цепь недоступна:"),
    ("LC synthesis unavailable:", "Синтез LC-цепи недоступен:"),
    ("Double-click to edit", "Двойной клик для правки"),
    ("Cutoff ", "Срез "),
    ("Filter Ringing", "Звон фильтра"),
    ("Impulse Response", "Импульсная х-ка"),
    ("1st lobe", "1-й лепесток"),
    ("settled @", "устан. @"),
    ("settle ", "устан. "),
    ("ringing energy", "энергия звона"),
    ("of impulse energy outside main lobe", "энергии ИХ вне главного лепестка"),
    ("energy", "энергии"),
    ("Severity:", "Уровень:"),
    ("None (Aperiodic)", "Нет (апериодический)"),
    ("overshoot", "выброс"),
    ("(none)", "(нет)"),
    ("Minimal", "Минимальный"),
    ("Moderate", "Умеренный"),
    ("Severe", "Сильный"),
    ("Low", "Низкий"),
    ("High", "Высокий"),
    ("smp", "отсч."),
)

_RU_LOG_TAG_MAP: dict[str, str] = {
    "[SYNTH]": "[СИНТЕЗ]",
    "[PROJECT]": "[ПРОЕКТ]",
    "[EXPORT]": "[ЭКСПОРТ]",
    "[IMPORT]": "[ИМПОРТ]",
    "[RINGING]": "[ЗВОН]",
    "[PRESET]": "[ПРЕСЕТ]",
    "[EDIT]": "[ПРАВКА]",
    "[FIT]": "[ПОДБОР]",
    "[TRANSFORM]": "[ТРАНСФ.]",
    "[BOM]": "[BOM]",
    "[UNDO]": "[ОТМЕНА]",
    "[REDO]": "[ПОВТОР]",
    "[ERROR]": "[ОШИБКА]",
    "[AUTO-SAVE]": "[АВТОСОХР.]",
    "[COMPARE]": "[СРАВНЕНИЕ]",
    "[MONTE CARLO]": "[МОНТЕ-КАРЛО]",
    "[MATCH]": "[СОГЛАС.]",
    "[DELAY EQ]": "[КОРР. ГВЗ]",
    "[S2P]": "[S2P]",
}


def _ru_plural_stages(n: int) -> str:
    n_abs = abs(int(n))
    if n_abs % 10 == 1 and n_abs % 100 != 11:
        return f"{n} каскад"
    if 2 <= (n_abs % 10) <= 4 and not (12 <= (n_abs % 100) <= 14):
        return f"{n} каскада"
    return f"{n} каскадов"


def _localize_phrase(text: str, lang: str) -> str:
    """Localize known English engineering phrases for Russian GUI and PDF output."""
    if lang != "ru" or not text:
        return text
    out = text
    for en, ru in _RU_PHRASE_REPLACEMENTS:
        if en in out:
            out = out.replace(en, ru)
    # Active schematic stage prefix (e.g. "S1: Саллен–Ки ФНЧ" -> "К1: Саллен–Ки ФНЧ")
    if out.startswith("S") and ": " in out[:6]:
        out = re.sub(r"^S(\d+):\s+", r"К\1: ", out)
    # Active schematic subtitle counts ("6 stages   10 op-amps" -> "6 каскадов   10 ОУ")
    if "stage" in out:
        out = re.sub(r"\b(\d+)\s+stages?\b", lambda m: _ru_plural_stages(int(m.group(1))), out)
    if "op-amp" in out:
        out = re.sub(r"\b(\d+)\s+op-amps?\b", r"\1 ОУ", out)
    # Lowercase approximation & response names (e.g. from FilterSpec.describe())
    for pat, repl in (
        (r"\blowpass\b", "ФНЧ"),
        (r"\bhighpass\b", "ФВЧ"),
        (r"\bbandpass\b", "ПФ"),
        (r"\bbandstop\b", "РФ"),
        (r"\bbutterworth\b", "Баттерворт"),
        (r"\bchebyshev1\b", "Чебышёв I"),
        (r"\bchebyshev2\b", "Чебышёв II"),
        (r"\belliptic\b", "Эллиптический"),
        (r"\bbessel\b", "Бессель"),
        (r"\bgaussian\b", "Гауссов"),
        (r"\blegendre\b", "Лежандр"),
        (r"\b(\d+)-tap windowed-sinc\b", r"\1 отв. (оконный sinc)"),
        (r"\b([a-zA-Z0-9_-]+) window\b", r"окно \1"),
        (r"\bcutoff\b", "срез"),
        (r"\bedges\b", "границы"),
    ):
        out = re.sub(pat, repl, out)
    if "then " in out and " applied" in out:
        out = re.sub(
            r"then (.+?) applied\b",
            lambda m: (
                "затем учтены "
                + m.group(1)
                .replace(" & ", " и ")
                .replace("E-series", "ряд E")
                .replace("parasitics", "паразитные пар.")
            ),
            out,
        )
    return out


def _localize_bom_field(text: str, lang: str) -> str:
    if lang != "ru" or not text:
        return text
    direct = _PDF_RU.get(f"bom_{text}")
    if direct is not None:
        return direct
    if text.startswith("Tow-Thomas "):
        return (
            text.replace("Tow-Thomas ", "Тау–Томас ")
            .replace(" LP ", " ФНЧ ")
            .replace(" HP ", " ФВЧ ")
            .replace(" BP ", " ПФ ")
            .replace("(3 OA)", "(3 ОУ)")
        )
    if text.startswith("Akerberg-Mossberg "):
        return (
            text.replace("Akerberg-Mossberg ", "Акерберг–Моссберг ")
            .replace(" LP ", " ФНЧ ")
            .replace(" HP ", " ФВЧ ")
            .replace(" BP ", " ПФ ")
            .replace("(3 OA)", "(3 ОУ)")
        )
    if text.startswith("State-Variable "):
        return (
            text.replace("State-Variable ", "SVF с перем. сост. ")
            .replace(" LP ", " ФНЧ ")
            .replace(" HP ", " ФВЧ ")
            .replace(" BP ", " ПФ ")
            .replace("(3 OA)", "(3 ОУ)")
        )
    if text.startswith("Gain ("):
        return (
            text.replace("Gain (", "Усиление (")
            .replace("(inverting)", "(инверт.)")
            .replace("(noninverting)", "(неинверт.)")
            .replace("(divider)", "(делитель)")
            .replace("(unity)", "(1×)")
        )
    out = (
        text.replace("(Edited)", "(Правка)")
        .replace("(Xform)", "(Трансф.)")
        .replace("(Fit·", "(Подбор·")
        .replace("(Fit)", "(Подбор)")
    )
    return _localize_phrase(out, lang)


def _localize_network_report(text: str, lang: str) -> str:
    """Translate structural English labels in monospace network descriptions for RU PDF."""
    if lang != "ru" or not text:
        return text
    lines: list[str] = []
    for raw in text.splitlines():
        if raw.lstrip().startswith("$ "):
            lines.append(raw)
            continue
        # Translate full multi-word engineering templates BEFORE generic phrase replacement
        # so words like "Discrete Fit" or "Passband" don't fragment composite labels.
        pre = raw
        for pat, repl in (
            (
                r"Discrete Fit Optimizer \(Lock L=([^,]+), Optimize C=Continuous\):",
                r"Оптимизатор ряда E (фикс. L=\1, подбор C=непрерывн.):",
            ),
            (
                r"Discrete Fit Optimizer \(Lock L=([^,]+), Optimize C=([^)]+)\):",
                r"Оптимизатор ряда E (фикс. L=\1, подбор C=\2):",
            ),
            (r"Passband max \|ΔS21\|\s*:", "Макс. |ΔS21| в полосе:"),
            (r"Worst Passband \|S11\|:", "Худший |S11| в полосе:"),
            (
                r"\(reflection trade-off: \+([0-9.]+) dB worse for S21 fit\)",
                r"(компромисс по отражению: хуже на \1 dB ради АЧХ S21)",
            ),
            (r"Max Notch Freq Error:", "Макс. ошибка частоты нуля:"),
            (r"Composite Fit Cost\s*:", "Итоговая невязка     :"),
            (
                r"Warning: inductor SRF \(([^)]+)\) is below operating edge \(([^)]+)\) — inductors behave capacitively above SRF",
                r"Предупреждение: SRF катушек (\1) ниже рабочей границы (\2) — выше SRF индуктивности работают в ёмкостной области",
            ),
            (
                r"Warning: inductor SRF \(([^)]+)\) is close to operating edge \(([^)]+)\) — self-resonance will significantly shift response",
                r"Предупреждение: SRF катушек (\1) близка к рабочей границе (\2) — собственный резонанс заметно сместит АЧХ",
            ),
            (
                r"MFB BP stage (\d+) \(w0 = ([^,]+) rad/s, Q = ([^)]+)\): ([A-Za-z0-9_]+) = ([^\s]+) (?:Ω|ohm) outside the sane range (\[[^\]]+\]) at cap = ([^\s]+) F — refused rather than shipped with absurd resistors; try a different --cap",
                r"MFB BP каскад \1 (w0 = \2 рад/с, Q = \3): \4 = \5 Ω вне допустимого диапазона \6 при C = \7 F — синтез отклонён (нереалистичные номиналы резисторов); выберите другой номинал C",
            ),
            (
                r"(\d+) identical coils L = ([^(]+)\(natural L = ([^,)]+), realizable (\[[^\]]+\])\)",
                r"\1 одинак. катушки L = \2(естеств. L = \3, реализуемо \4)",
            ),
            (
                r"(\d+) identical coils L = ([^(]+)\(natural L = ([^)]+)\)",
                r"\1 одинак. катушки L = \2(естеств. L = \3)",
            ),
            (
                r"Synthesized new (.+?) baseline \(previous Discrete Fit / LC Transformed BOMs remain stored until Reset BOM\)",
                r"Синтезирован новый базовый вариант «\1» (предыдущие BOM «Подбор E» / «LC трансформ.» сохраняются до «Сброс BOM»)",
            ),
            (
                r"Active E-series rounding \(([^)]+)\):",
                r"Подбор ряда E для активн. схемы (\1):",
            ),
            (r"\bmax part deviation:", "макс. откл. номинала:"),
            (r"\bmax \|Δ\|H\|\| across feature band:", "макс. |Δ|H|| в рабочей полосе:"),
            (r"\bmax pole frequency shift:", "макс. сдвиг частоты полюса:"),
            (
                r"Auto-order N=(\d+) → N=(\d+) \(Odd N = 3\.\.11 for passive LC \(switch Topology to Active Op-Amp for even or higher N\)\)",
                r"Авто-порядок N=\1 → N=\2 (для пассивн. LC нужен нечётный N = 3..11; для чётных/высоких N выберите Активный ОУ)",
            ),
            (
                r"Auto-order N=(\d+) → N=(\d+)",
                r"Авто-порядок N=\1 → N=\2",
            ),
        ):
            pre = re.sub(pat, repl, pre)
        ln = _localize_phrase(pre, lang)
        for pat, repl in (
            (
                r"Equal-Inductor Norton BP: ([^;]+) shunt coils; ([^\s]+ [^\s]+) per rail in series arm \(([^)]+) total\)",
                r"ПФ Нортона с равными L: шунт. катушки \1; по \2 на шину в послед. ветви (итого \3)",
            ),
            (
                r"Equal-Inductor Norton BP: all (\d+) coils = (.+)",
                r"ПФ Нортона с равными L: все \1 катушек = \2",
            ),
            (
                r"\[note: high R > 200 kΩ — consider splitting attenuation to limit noise/stray C\]",
                "[прим.: высокое R > 200 kΩ — рекомендуется разделить ослабление для снижения шумов и паразитной ёмкости]",
            ),
            (r"\bLC ladder\b", "LC-цепь"),
            (r"\(singly-terminated\)", "(однонагруж.)"),
            (r"\bChebyshev-I\b", "Чебышёв I"),
            (r"\bChebyshev-II\b", "Чебышёв II"),
            (r"\(open — ideal current source\)", "(х.х. — идеальный источник тока)"),
            (r"\(shorted — ideal voltage source\)", "(к.з. — идеальный источник напр.)"),
            (r"\(open load\)", "(нагрузка х.х.)"),
            (r"— singly terminated at the load", "— однонагруж. со стороны нагрузки"),
            (r"— singly terminated at the source", "— однонагруж. со стороны источника"),
            (
                r"\bnote: S-parameters / transducer gain are undefined for singly-terminated ladders; the verified metric is\b",
                "прим.: S-параметры / G_T не определены для однонагруженных цепей; проверяемая метрика —",
            ),
            (r"\(at cutoff\)", "(на частоте среза)"),
            (r"\(bilinear, prewarped\)", "(билинейн., с преддыск.)"),
            (r"\(LP·HP cascade\)", "(каскад ФНЧ·ФВЧ)"),
            (r"\(band edge = -Rs point\)", "(граница полосы = точка −Rs)"),
            (r"\bdB/leg\b", "dB/звено"),
            (r"\(origin zero\)", "(ноль на DC)"),
            (r"\bprototype N=", "прототип N="),
            (r"\bE-series snapping\b", "Подбор ряда E"),
            (r"\bE-series\b", "ряд E"),
            (r"\bmax Δ =", "макс. Δ ="),
            (r"\bpassband Δ =", "в полосе Δ ="),
            (r"\bstage (\d+):", r"каскад \1:"),
            (r"\btotals: (\d+) stages, (\d+) op-amps\b", r"итого: \1 каск., \2 ОУ"),
            (r"\btotals: (\d+) stages, (\d+) op-amp\b", r"итого: \1 каск., \2 ОУ"),
            (r"\((\d+) op-amps\)", r"(\1 ОУ)"),
            (r"\((\d+) op-amp\)", r"(\1 ОУ)"),
            (r"\(passive\)", "(пассивн.)"),
            (r"\b1st-order RC LP\b", "RC ФНЧ 1-го порядка"),
            (r"\b1st-order CR HP\b", "CR ФВЧ 1-го порядка"),
            (r"\bzero at DC, pole at\b", "ноль на DC, полюс на"),
            (r"\bpole at\b", "полюс на"),
            (r"\bpoles w0 =", "полюсы w0 ="),
            (r"\bzeros ±j·", "нули ±j·"),
            (r"\bnotch\s+полюсы", "режектор  полюсы"),
            (r"\bgain\s+G =", "усиление  G ="),
            (r"— divider\b", "— делитель"),
            (r"— inverting\b", "— инвертирующий"),
            (r"— noninverting\b", "— неинвертирующий"),
            (r"\bsummer\b", "сумматор"),
            (r"\b(\d+)-tap windowed-sinc\b", r"\1 отв. (оконный sinc)"),
            (r"\b([a-zA-Z0-9_-]+) window\b", r"окно \1"),
            (r"\bcutoff\b", "срез"),
            (r"\bedges\b", "границы"),
            (r"\bsections=", "звеньев="),
            (r"\bstable=True\b", "устойчив=Да"),
            (r"\bstable=False\b", "устойчив=Нет"),
            (r"\bdelay=([0-9.]+) samples\b", r"задержка=\1 отсч."),
            (r"\bSeries L\b", "Послед. L"),
            (r"\bShunt L\b", "Паралл. L"),
            (r"\bSeries C\b", "Послед. C"),
            (r"\bShunt C\b", "Паралл. C"),
            (r"\bSeries tank\b", "Послед. контур"),
            (r"\bShunt tank\b", "Паралл. контур"),
            (r"\(series resonator ×2 rails,", "(послед. резонатор ×2 шины,"),
            (r"\(series ×2 rails\)", "(послед. ×2 шины)"),
            (r"\(series resonator,", "(послед. резонатор,"),
            (r"\(shunt resonator,", "(паралл. резонатор,"),
            (r"\(series\)", "(послед.)"),
            (r"\(shunt\)", "(паралл.)"),
            (r"\bseries resonator\b", "послед. резонатор"),
            (r"\bshunt resonator\b", "паралл. резонатор"),
            (r"\blowpass\b", "ФНЧ"),
            (r"\bhighpass\b", "ФВЧ"),
            (r"\bbandpass\b", "ПФ"),
            (r"\bbandstop\b", "РФ"),
            (r"\bbutterworth\b", "Баттерворт"),
            (r"\bchebyshev1\b", "Чебышёв I"),
            (r"\bchebyshev2\b", "Чебышёв II"),
            (r"\belliptic\b", "Эллиптический"),
            (r"\bbessel\b", "Бессель"),
            (r"\bgaussian\b", "Гауссов"),
            (r"\blegendre\b", "Лежандр"),
            (r"\bohm\b", "Ω"),
            (r"\brealized order\b", "реализ. порядок"),
            (r"\bVerified\b", "Проверено"),
            (r"\bUnverified\b", "Не проверено"),
            (r"\bSynthesis\b", "Синтез"),
            (r"\bDesign\b", "Проект"),
            (r"\bFilter\b", "Фильтр"),
            (r"\bDigital\b", "Цифровой"),
            (r"\bAnalog\b", "Аналоговый"),
            (r"\bPassive\b", "Пассивный"),
            (r"\bActive\b", "Активный"),
            (r"\bLossless\b", "Без потерь"),
        ):
            ln = re.sub(pat, repl, ln)
        lines.append(ln)
    return "\n".join(lines)


def _localize_logs(text: str, lang: str) -> str:
    """Localize log category tags and standard phrases for Russian PDF output."""
    if lang != "ru" or not text:
        return text
    out_lines: list[str] = []
    for raw in text.splitlines():
        # Preserve literal CLI commands verbatim
        if raw.lstrip().startswith("$ "):
            out_lines.append(raw)
            continue
        ln = raw
        for en_tag, ru_tag in _RU_LOG_TAG_MAP.items():
            if en_tag in ln:
                ln = ln.replace(en_tag, ru_tag, 1)
                break
        if "Loaded preset:" in ln or "'Preset:" in ln:
            from .presets import BUILTIN_PRESETS, BUILTIN_PRESETS_RU
            for _bp in BUILTIN_PRESETS:
                _en_t = _bp.get("title", "")
                _ru_t = BUILTIN_PRESETS_RU.get(_bp.get("key", ""), {}).get("title", "")
                if _en_t and _ru_t and _en_t in ln:
                    ln = ln.replace(_en_t, _ru_t, 1)
                    break
        ln = re.sub(
            r"Synthesized new (.+?) baseline \(previous Discrete Fit / LC Transformed BOMs remain stored until Reset BOM\)",
            r"Синтезирован новый базовый вариант «\1» (предыдущие BOM «Подбор E» / «LC трансформ.» сохраняются до «Сброс BOM»)",
            ln,
        )
        for en_s, ru_s in (
            ("Created new project workspace", "Создан новый проект"),
            ("Opened workspace", "Открыт проект"),
            ("Saved workspace", "Сохранён проект"),
            ("Auto-saved workspace", "Автосохранение проекта"),
            ("Imported filter file", "Импортирован файл фильтра"),
            ("Loaded preset:", "Загружен пресет:"),
            ("Saved custom preset", "Сохранён пользовательский пресет"),
            ("Removed custom preset", "Удалён пользовательский пресет"),
            ("Wrote printable PDF engineering report ->", "Сохранён печатный PDF-отчёт ->"),
            ("Wrote Passive LC SPICE netlist ->", "Сохранён SPICE-список соединений ->"),
            ("Wrote Touchstone .s2p ->", "Сохранён Touchstone .s2p ->"),
            ("Wrote response CSV ->", "Сохранена АЧХ/ФЧХ в CSV ->"),
            ("Wrote schematic SVG ->", "Сохранена схема SVG ->"),
            ("Wrote schematic PNG ->", "Сохранена схема PNG ->"),
            ("Pinned reference overlay:", "Закреплена опорная кривая:"),
            ("Reset BOM", "Сброс BOM"),
            ("Reverted", "Отменено"),
            ("Re-applied", "Повторено"),
            ("'Parameter Change'", "'Изменение параметров'"),
            ("'LC Transform'", "'LC-трансформация'"),
            ("'Discrete Fit'", "'Подбор E'"),
            ("'Reset BOM'", "'Сброс BOM'"),
            ("'New Project'", "'Новый проект'"),
            ("Synthesis failed:", "Ошибка синтеза:"),
            ("Tolerance & Sensitivity Analysis", "Анализ допусков и чувствительности"),
            ("Verification:", "Верификация:"),
            ("Loss model:", "Модель потерь:"),
            ("Parasitics:", "Паразитные параметры:"),
            (
                "Note: printed tank f0 values are bare 1/(2π√LC); plotted fz notches include ESL/SRF parasitics",
                "Прим.: указанные f0 контуров — расчётные 1/(2π√LC); маркеры fz на графике учитывают паразитные ESL/SRF",
            ),
            (
                "Note: printed tank f0 values are bare 1/(2π√LC); plotted fz notches include ESL parasitics",
                "Прим.: указанные f0 контуров — расчётные 1/(2π√LC); маркеры fz на графике учитывают паразитную ESL",
            ),
            (
                "Note: printed tank f0 values are bare 1/(2π√LC); plotted fz notches include SRF parasitics",
                "Прим.: указанные f0 контуров — расчётные 1/(2π√LC); маркеры fz на графике учитывают паразитную SRF",
            ),
            ("Balanced Differential mode: series arms split Z/2 across + and − rails", "Симметричный дифф. режим: послед. ветви разделены Z/2 по шинам + и −"),
            ("main peak:", "главный пик:"),
            ("post-ring (1st opposite-polarity lobe):", "послезвон (1-й противофазный лепесток ИХ):"),
            ("post-ring (1st impulse undershoot):", "послезвон (1-й противофазный лепесток ИХ):"),
            ("post-ring 1st lobe:", "послезвон (1-й противофазный лепесток ИХ):"),
            ("pre-ring (1st opposite-polarity lobe):", "предзвон (1-й противофазный лепесток ИХ):"),
            ("pre-ringing lobe:", "предзвон (1-й противофазный лепесток ИХ):"),
            ("pre-ring 1st lobe:", "предзвон (1-й лепесток ИХ):"),
            ("of peak", "от пика"),
            ("ringing frequency:", "частота звона:"),
            ("(period ", "(период "),
            ("ringing decay", "затухание звона"),
            ("(duration ", "(длит. "),
            ("within ±1% threshold", "в пределах порога ±1%"),
            ("within ±2% threshold", "в пределах порога ±2%"),
            ("within ±5% threshold", "в пределах порога ±5%"),
            (" cycles)", " циклов)"),
            ("first undershoot", "1-й противофазный лепесток ИХ"),
            ("pre-ringing", "предзвон"),
            ("settling", "установление"),
            ("Orientation note:", "Прим. по топологии:"),
            ("forces series-first (T / L-section)", "требует послед. элемент на входе (T / L-звено)"),
            ("forces shunt-first (π / L-section)", "требует шунт. элемент на входе (π / L-звено)"),
            ("for passive realizability", "для пассивной реализуемости"),
            ("default", "по умолчанию"),
        ):
            if en_s in ln:
                ln = ln.replace(en_s, ru_s)
        ln = re.sub(r"'Edit ([^']+)'", r"'Правка \1'", ln)
        ln = re.sub(r"'Open ([^']+)'", r"'Открытие \1'", ln)
        ln = re.sub(r"'Import ([^']+)'", r"'Импорт \1'", ln)
        ln = re.sub(r"'Preset: ([^']+)'", r"'Пресет: \1'", ln)
        ln = re.sub(r"'Fix ([^']+)'", r"'Исправление \1'", ln)
        ln = re.sub(r"'Zero Seq ([^']+)'", r"'Порядок нулей \1'", ln)
        ln = re.sub(
            r"\bPre\s+([0-9.]+%)\s*/\s*Post\s+([0-9.]+%)",
            r"Предзвон \1 / Послезвон \2",
            ln,
        )
        ln = _localize_network_report(ln, lang)
        out_lines.append(ln)
    return "\n".join(out_lines)


# Public aliases shared with GUI widgets (Schematic, BOM, Logs, TF)
localize_engineering_phrase = _localize_phrase
localize_bom_field = _localize_bom_field
localize_network_report = _localize_network_report
localize_log_text = _localize_logs

# US Letter dimensions (inches) — prints cleanly on both Letter and A4 ("Fit")
PAGE_W = 8.5
PAGE_H = 11.0

# High-contrast print-ready palette (white paper, dark ink, colorblind-safe traces)
_PRINT = {
    "paper": "#FFFFFF",
    "ink": "#111827",
    "muted": "#4B5563",
    "hairline": "#CBD5E1",
    "band_bg": "#F1F5F9",
    "accent": "#0055D4",
    "accent_soft": "#EBF3FF",
    "badge_bg": "#DCFCE7",
    "badge_fg": "#166534",
    "wire": "#1F2937",
    "sym": "#0055D4",
    "q_col": "#047857",
    "freq_col": "#B45309",
    "base": "#93C5FD",
    "s21": "#004BB5",
    "s11": "#047857",
    "phase": "#C41224",
    "gd": "#6D28D9",
    "grid": "#E2E8F0",
    "spine": "#94A3B8",
}


@dataclass
class PDFReportData:
    """Complete dataset for a printable multi-page FilterBench PDF report."""

    project_name: str
    title: str
    domain: str
    verify_badge: str = ""
    cli_command: str = ""
    spec_summary: list[tuple[str, str]] = field(default_factory=list)
    schematic: SchematicDocument | None = None

    # Frequency response arrays
    f_hz: np.ndarray | None = None
    s21_db: np.ndarray | None = None
    phase_deg: np.ndarray | None = None
    group_delay_s: np.ndarray | None = None
    s11_db: np.ndarray | None = None
    base_s21_db: np.ndarray | None = None
    base_s11_db: np.ndarray | None = None
    base_phase_deg: np.ndarray | None = None
    base_gd_s: np.ndarray | None = None
    s11_complex: np.ndarray | None = None
    base_s11_complex: np.ndarray | None = None
    cutoff_hz: float | None = None
    cutoff2_hz: float | None = None
    log_freq: bool = True
    r0: float = 50.0
    notch_freqs_hz: list[float] = field(default_factory=list)

    # Pole-zero / FIR taps
    poles: np.ndarray | None = None
    zeros: np.ndarray | None = None
    pz_domain: str = "s"
    fir_taps: np.ndarray | None = None
    fir_window: str = ""

    # Time domain
    step_t: np.ndarray | None = None
    step_y: np.ndarray | None = None
    imp_t: np.ndarray | None = None
    imp_y: np.ndarray | None = None

    # Textual reports & logs
    network_details: str = ""
    logs_text: str = ""
    generated_at: str = ""
    language: str = "en"


def _freq_scale_unit(f_hz: np.ndarray, ref_hz: float | None = None) -> tuple[float, str]:
    ref = ref_hz if (ref_hz and ref_hz > 0) else (float(np.max(f_hz)) if len(f_hz) else 1.0)
    if ref >= 1e9:
        return 1e9, "GHz"
    if ref >= 1e6:
        return 1e6, "MHz"
    if ref >= 1e3:
        return 1e3, "kHz"
    return 1.0, "Hz"


def _delay_scale_unit(gd_s: np.ndarray) -> tuple[float, str]:
    finite = gd_s[np.isfinite(gd_s)]
    peak = float(np.max(np.abs(finite))) if finite.size else 0.0
    if peak == 0.0 or peak >= 1.0:
        return 1.0, "s"
    if peak >= 1e-3:
        return 1e3, "ms"
    if peak >= 1e-6:
        return 1e6, "µs"
    return 1e9, "ns"


def _time_scale_unit(t_max: float) -> tuple[float, str]:
    if t_max >= 1.0:
        return 1.0, "s"
    if t_max >= 1e-3:
        return 1e3, "ms"
    if t_max >= 1e-6:
        return 1e6, "µs"
    return 1e9, "ns"


def _omega_scale_unit(max_omega: float, lang: str = "en") -> tuple[float, str]:
    if lang == "ru":
        if max_omega >= 1e9:
            return 1e9, "Град/с"
        if max_omega >= 1e6:
            return 1e6, "Мрад/с"
        if max_omega >= 1e3:
            return 1e3, "крад/с"
        return 1.0, "рад/с"
    if max_omega >= 1e9:
        return 1e9, "Grad/s"
    if max_omega >= 1e6:
        return 1e6, "Mrad/s"
    if max_omega >= 1e3:
        return 1e3, "krad/s"
    return 1.0, "rad/s"


_SUP_MAP = str.maketrans("0123456789-+", "⁰¹²³⁴⁵⁶⁷⁸⁹⁻⁺")


def _pow10_label(exp: int) -> str:
    return f"×10{str(exp).translate(_SUP_MAP)}"


def _wrap_cell(text: str, width: int) -> str:
    """Wrap table cell text cleanly so it never overflows Matplotlib table column borders."""
    s = str(text or "").strip()
    if not s or len(s) <= width:
        return s
    if " · " in s:
        parts = s.split(" · ")
        lines: list[str] = []
        cur = ""
        for part in parts:
            cand = f"{cur} · {part}" if cur else part
            if len(cand) <= width:
                cur = cand
            else:
                if cur:
                    lines.append(cur)
                if len(part) <= width:
                    cur = part
                else:
                    wrapped_part = textwrap.wrap(
                        part, width=width, break_long_words=True, break_on_hyphens=False
                    )
                    lines.extend(wrapped_part[:-1])
                    cur = wrapped_part[-1] if wrapped_part else ""
        if cur:
            lines.append(cur)
        return "\n".join(lines)
    return textwrap.fill(s, width=width, break_long_words=True, break_on_hyphens=False)


def _draw_rounded_box(
    ax,
    *,
    fig_w_frac: float,
    fig_h_frac: float,
    radius_in: float = 0.08,
    facecolor: str,
    edgecolor: str,
    lw: float = 0.9,
) -> None:
    """Draw a true circular-corner rounded rectangle without aspect distortion."""
    w_in = fig_w_frac * PAGE_W
    h_in = fig_h_frac * PAGE_H
    r = min(radius_in, 0.42 * min(w_in, h_in))
    ax.set_xlim(0.0, w_in)
    ax.set_ylim(0.0, h_in)
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")
    ax.add_patch(FancyBboxPatch(
        (0.0, 0.0), w_in, h_in,
        boxstyle=f"round,pad=0.0,rounding_size={r:.4f}",
        facecolor=facecolor, edgecolor=edgecolor, lw=lw,
        clip_on=False,
    ))


def _row_line_count(row: list[str]) -> int:
    return max((cell.count("\n") + 1 for cell in row), default=1)


def _row_height_in(n_lines: int, *, base_in: float = 0.215, extra_line_in: float = 0.135) -> float:
    return base_in + max(0, n_lines - 1) * extra_line_in


def _clip_line(text: str, max_chars: int) -> str:
    s = str(text or "")
    return s if len(s) <= max_chars else s[: max(1, max_chars - 1)].rstrip() + "…"


def _new_page() -> Figure:
    return Figure(figsize=(PAGE_W, PAGE_H), dpi=150, facecolor=_PRINT["paper"])


def _stamp_chrome(
    fig: Figure,
    *,
    project_name: str,
    title: str,
    timestamp: str,
    page_num: int,
    total_pages: int,
    is_cover: bool = False,
    lang: str = "en",
) -> None:
    """Stamp crisp running headers, footers, and page numbers onto a PDF figure."""
    if not is_cover:
        fig.text(0.065, 0.962, f"FilterBench v{__version__}  ·  {project_name}",
                 fontsize=8, fontweight="bold", color=_PRINT["accent"], va="center")
        hdr_title = _clip_line(title, 88)
        hdr_fs = 7.4 if len(hdr_title) > 60 else 8.0
        fig.text(0.935, 0.962, hdr_title, fontsize=hdr_fs, color=_PRINT["muted"],
                 ha="right", va="center")
        ax_top = fig.add_axes([0.065, 0.948, 0.87, 0.002])
        ax_top.axis("off")
        ax_top.plot([0, 1], [0.5, 0.5], color=_PRINT["hairline"], lw=0.8)

    ax_bot = fig.add_axes([0.065, 0.044, 0.87, 0.002])
    ax_bot.axis("off")
    ax_bot.plot([0, 1], [0.5, 0.5], color=_PRINT["hairline"], lw=0.8)
    fig.text(0.065, 0.028, _pt("footer_gen", lang, timestamp=timestamp),
             fontsize=7.5, color=_PRINT["muted"], va="center")
    fig.text(0.935, 0.028, _pt("footer_page", lang, page=page_num, total=total_pages),
             fontsize=8, fontweight="bold", color=_PRINT["ink"], ha="right", va="center")


def _draw_schematic_vector(ax, doc: SchematicDocument, *, lang: str = "en") -> None:
    """Render a :class:`SchematicDocument` as 100% vector paths on a Matplotlib Axes."""
    ax.set_facecolor(_PRINT["paper"])
    ax.set_xlim(-8.0, doc.width + 8.0)
    ax.set_ylim(doc.height + 6.0, -4.0)  # y grows downward like SchematicDocument
    ax.set_aspect("equal", adjustable="box")
    ax.axis("off")

    # Subtle framing border
    frame = FancyBboxPatch(
        (0.0, 0.0), doc.width, doc.height,
        boxstyle="round,pad=0.0,rounding_size=8.0",
        facecolor="#FAFBFC", edgecolor=_PRINT["hairline"], linewidth=0.9, zorder=0,
    )
    ax.add_patch(frame)

    # Scale typography dynamically to physical points-per-doc-unit inside the PDF
    # bounding box so stacked multi-line parasitic annotations always keep crisp whitespace.
    pos = ax.get_position()
    box_w_pt = float(pos.width) * PAGE_W * 72.0
    box_h_pt = float(pos.height) * PAGE_H * 72.0
    pt_per_u = min(
        box_w_pt / max(1.0, doc.width + 16.0),
        box_h_pt / max(1.0, doc.height + 10.0),
    )
    fs_q = min(5.4, max(3.9, 6.8 * pt_per_u))
    fs_val = min(6.2, max(4.5, 8.0 * pt_per_u))
    fs_ref = min(5.8, max(4.3, 7.6 * pt_per_u))
    fs_freq = min(6.0, max(4.5, 7.8 * pt_per_u))
    fs_title = min(8.2, max(6.4, 10.5 * pt_per_u))
    fs_sub = min(6.3, max(4.8, 8.0 * pt_per_u))
    fs_badge = min(6.0, max(4.6, 7.8 * pt_per_u))

    for w in doc.wires:
        ax.plot([w.x1, w.x2], [w.y1, w.y2], color=_PRINT["wire"], lw=1.25,
                solid_capstyle="round", zorder=2)

    for j in doc.junctions:
        ax.add_patch(Circle((j.x, j.y), 2.6, facecolor=_PRINT["wire"], edgecolor="none", zorder=4))

    for s in doc.symbols:
        x, y, sp = s.x, s.y, s.span
        h = sp * 0.5
        if s.kind == "inductor":
            step = sp / 4.0
            if s.orientation == "H":
                for k in range(4):
                    cx = x - h + (k + 0.5) * step
                    # Note y-axis is inverted, so theta 180..360 arches upward visually!
                    arc = Arc((cx, y), step, step * 1.05, angle=0, theta1=180, theta2=360,
                              color=_PRINT["sym"], lw=1.55, zorder=3)
                    ax.add_patch(arc)
                q_lines = split_q_lines(s.q_str)
                q_lh = 11.2
                if q_lines:
                    for qi, ql_txt in enumerate(q_lines):
                        qy = (y - 13.5) - (len(q_lines) - 1 - qi) * q_lh
                        ax.text(x, qy, ql_txt, ha="center", va="center",
                                fontsize=fs_q, family="monospace", color=_PRINT["q_col"])
                    val_y = (y - 13.5) - len(q_lines) * q_lh - 2.0
                else:
                    val_y = y - 22.0
                if s.value_str:
                    ax.text(x, val_y, s.value_str, ha="center", va="center",
                            fontsize=fs_val, family="monospace", color=_PRINT["ink"])
                ax.text(x, y + 11.5, s.refdes, ha="center", va="center",
                        fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["muted"])
            else:
                for k in range(4):
                    cy = y - h + (k + 0.5) * step
                    arc = Arc((x, cy), step * 1.05, step, angle=0, theta1=-90, theta2=90,
                              color=_PRINT["sym"], lw=1.55, zorder=3)
                    ax.add_patch(arc)
                ax.text(x + 11, y - 11.5, s.refdes, ha="left", va="center",
                        fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["muted"])
                if s.value_str:
                    ax.text(x + 11, y, s.value_str, ha="left", va="center",
                            fontsize=fs_val, family="monospace", color=_PRINT["ink"])
                for qi, ql_txt in enumerate(split_q_lines(s.q_str)):
                    ax.text(x + 11, y + 11.5 + qi * 10.8, ql_txt, ha="left", va="center",
                            fontsize=fs_q, family="monospace", color=_PRINT["q_col"])

        elif s.kind == "capacitor":
            if s.orientation == "H":
                gap = 4.0
                ax.plot([x - h, x - gap], [y, y], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x + gap, x + h], [y, y], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x - gap, x - gap], [y - 10.5, y + 10.5], color=_PRINT["sym"], lw=1.9, zorder=3)
                ax.plot([x + gap, x + gap], [y - 10.5, y + 10.5], color=_PRINT["sym"], lw=1.9, zorder=3)
                q_lines = split_q_lines(s.q_str)
                q_lh = 11.2
                if q_lines:
                    for qi, ql_txt in enumerate(q_lines):
                        qy = (y - 16.5) - (len(q_lines) - 1 - qi) * q_lh
                        ax.text(x, qy, ql_txt, ha="center", va="center",
                                fontsize=fs_q, family="monospace", color=_PRINT["q_col"])
                    val_y = (y - 16.5) - len(q_lines) * q_lh - 2.0
                else:
                    val_y = y - 24.0
                if s.value_str:
                    ax.text(x, val_y, s.value_str, ha="center", va="center",
                            fontsize=fs_val, family="monospace", color=_PRINT["ink"])
                ax.text(x, y + 19.5, s.refdes, ha="center", va="center",
                        fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["muted"])
            else:
                gap = 3.5
                ax.plot([x, x], [y - h, y - gap], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x, x], [y + gap, y + h], color=_PRINT["wire"], lw=1.25, zorder=2)
                ax.plot([x - 10.5, x + 10.5], [y - gap, y - gap], color=_PRINT["sym"], lw=1.9, zorder=3)
                ax.plot([x - 10.5, x + 10.5], [y + gap, y + gap], color=_PRINT["sym"], lw=1.9, zorder=3)
                ax.text(x + 13, y - 11.5, s.refdes, ha="left", va="center",
                        fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["muted"])
                if s.value_str:
                    ax.text(x + 13, y, s.value_str, ha="left", va="center",
                            fontsize=fs_val, family="monospace", color=_PRINT["ink"])
                for qi, ql_txt in enumerate(split_q_lines(s.q_str)):
                    ax.text(x + 13, y + 11.5 + qi * 10.8, ql_txt, ha="left", va="center",
                            fontsize=fs_q, family="monospace", color=_PRINT["q_col"])

        elif s.kind == "resistor":
            n_zig = 6
            if s.orientation == "H":
                dx = sp / (n_zig + 1)
                xs = [x - h] + [x - h + k * dx for k in range(1, n_zig + 1)] + [x + h]
                ys = [y] + [y + (-5.5 if k % 2 else 5.5) for k in range(1, n_zig + 1)] + [y]
                ax.plot(xs, ys, color=_PRINT["wire"], lw=1.35, zorder=3)
                if s.value_str:
                    ax.text(x, y - 14.5, s.value_str, ha="center", va="center",
                            fontsize=fs_val, family="monospace", color=_PRINT["ink"])
                ax.text(x, y + 14.5, s.refdes, ha="center", va="center",
                        fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["muted"])
            else:
                dy = sp / (n_zig + 1)
                xs = [x] + [x + (-5.5 if k % 2 else 5.5) for k in range(1, n_zig + 1)] + [x]
                ys = [y - h] + [y - h + k * dy for k in range(1, n_zig + 1)] + [y + h]
                ax.plot(xs, ys, color=_PRINT["wire"], lw=1.35, zorder=3)
                ax.text(x + 11, y - 5.5, s.refdes, ha="left", va="center",
                        fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["muted"])
                if s.value_str:
                    ax.text(x + 11, y + 7.5, s.value_str, ha="left", va="center",
                            fontsize=fs_val, family="monospace", color=_PRINT["ink"])

        elif s.kind in ("ac_source", "i_source"):
            ax.add_patch(Circle((x, y), h, facecolor="#FFFFFF", edgecolor=_PRINT["wire"], lw=1.35, zorder=3))
            if s.kind == "ac_source":
                ts = np.linspace(-1.0, 1.0, 40)
                ax.plot(x + ts * 9.0, y - np.sin(ts * np.pi) * 5.0,
                        color=_PRINT["sym"], lw=1.4, zorder=4)
            else:
                ax.plot([x, x], [y + 8, y - 8], color=_PRINT["sym"], lw=1.4, zorder=4)
                ax.plot([x - 4.5, x, x + 4.5], [y - 2.5, y - 8, y - 2.5], color=_PRINT["sym"], lw=1.4, zorder=4)

        elif s.kind == "ground":
            ax.plot([x - 11, x + 11], [y, y], color=_PRINT["wire"], lw=1.3)
            ax.plot([x - 7, x + 7], [y + 4, y + 4], color=_PRINT["wire"], lw=1.3)
            ax.plot([x - 3.5, x + 3.5], [y + 8, y + 8], color=_PRINT["wire"], lw=1.3)

        elif s.kind == "port":
            ax.add_patch(Circle((x, y), 3.6, facecolor="#FFFFFF", edgecolor=_PRINT["sym"], lw=1.4, zorder=4))
            ax.text(x, y - 14, s.refdes, ha="center", va="center",
                    fontsize=fs_ref, fontweight="bold", family="monospace", color=_PRINT["ink"])

        elif s.kind == "opamp_block":
            bw, bh = sp, 88.0
            box = FancyBboxPatch(
                (x - bw * 0.5, y - bh * 0.5), bw, bh,
                boxstyle="round,pad=0.0,rounding_size=7.0",
                facecolor="#FFFFFF", edgecolor=_PRINT["sym"], lw=1.3, zorder=3,
            )
            ax.add_patch(box)
            ax.text(x, y - 22, _localize_phrase(s.refdes, lang), ha="center", va="center",
                    fontsize=fs_val, fontweight="bold", family="monospace", color=_PRINT["ink"], zorder=4)
            if s.value_str:
                ax.text(x, y - 1, s.value_str, ha="center", va="center",
                        fontsize=fs_ref, family="monospace", color=_PRINT["ink"], zorder=4)
            if s.extra_str:
                ax.text(x, y + 20, s.extra_str, ha="center", va="center",
                        fontsize=fs_q, family="monospace", color=_PRINT["q_col"], zorder=4)

    for a in doc.annotations:
        ann_txt = _localize_phrase(a.text, lang) if a.role != "freq" else a.text
        if a.role == "title":
            ax.text(a.x, a.y - 3, ann_txt, ha="left", va="center",
                    fontsize=fs_title, fontweight="bold", color=_PRINT["ink"])
        elif a.role == "freq":
            ax.text(a.x, a.y - 2, ann_txt, ha="center", va="center",
                    fontsize=fs_freq, fontweight="bold", family="monospace", color=_PRINT["freq_col"])
        else:
            ax.text(a.x, a.y - 2, ann_txt, ha="left", va="center",
                    fontsize=fs_sub, color=_PRINT["muted"])

    if doc.badge:
        hdr_ys = [a.y for a in doc.annotations if a.role in ("title", "subtitle")]
        by = (max(hdr_ys) + 14.0) if hdr_ys else 42.0
        ax.text(20.0, by, _localize_phrase(doc.badge, lang), ha="left", va="center",
                fontsize=fs_badge, fontweight="bold", family="monospace", color=_PRINT["q_col"])


_BOM_COL_WIDTHS = [0.08, 0.16, 0.17, 0.14, 0.11, 0.07, 0.11, 0.16]
_BOM_COL_CHARS = [9, 16, 17, 15, 11, 6, 12, 16]


def _wrap_bom_row(r: BOMRow, *, lang: str = "en") -> list[str]:
    val_txt = _localize_bom_field(r.value, lang) if r.value == "Unity" else r.value
    raw = [
        r.refdes,
        _localize_bom_field(r.kind, lang),
        val_txt,
        _localize_bom_field(r.loss_q, lang),
        r.resonance,
        str(r.qty),
        r.ideal_value,
        _localize_bom_field(r.delta_status, lang),
    ]
    return [_wrap_cell(val, w) for val, w in zip(raw, _BOM_COL_CHARS)]


def _draw_bom_table(
    ax,
    wrapped_rows: list[list[str]],
    *,
    ax_height_in: float,
    heading: str | None = None,
    lang: str = "en",
) -> None:
    ax.axis("off")
    ax.text(0.0, 1.015, heading or _pt("bom_title", lang), fontsize=9.5, fontweight="bold",
            color=_PRINT["accent"], transform=ax.transAxes, va="bottom")
    headers = [
        _pt("col_refdes", lang),
        _pt("col_element", lang),
        _pt("col_value", lang),
        _pt("col_q", lang),
        _pt("col_res", lang),
        _pt("col_qty", lang),
        _pt("col_ideal", lang),
        _pt("col_delta", lang),
    ]
    tbl = ax.table(
        cellText=wrapped_rows,
        colLabels=headers,
        colWidths=_BOM_COL_WIDTHS,
        loc="upper center",
        cellLoc="left",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(6.9)

    hdr_h = _row_height_in(1, base_in=0.22) / max(0.25, ax_height_in)
    row_heights = [
        _row_height_in(_row_line_count(row), base_in=0.205, extra_line_in=0.125) / max(0.25, ax_height_in)
        for row in wrapped_rows
    ]
    for (r, c), cell in tbl.get_celld().items():
        cell.PAD = 0.038
        cell.set_edgecolor(_PRINT["hairline"])
        cell.set_linewidth(0.55)
        if r == 0:
            cell.set_height(hdr_h)
            cell.set_facecolor(_PRINT["accent_soft"])
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color(_PRINT["accent"])
        else:
            cell.set_height(row_heights[r - 1])
            cell.set_facecolor("#FFFFFF" if r % 2 else "#F8FAFC")
            cell.get_text().set_color(_PRINT["ink"])
            if c in (0, 2, 3, 4, 5, 6, 7):
                cell.get_text().set_family("monospace")


def _build_cover_and_bom_pages(data: PDFReportData, lang: str) -> list[Figure]:
    """Build Page 1 (Summary + Schematic + BOM) and overflow BOM pages if needed."""
    pages: list[Figure] = []
    fig = _new_page()

    # Top title banner (true geometric circular corners via physical-inch axes)
    banner_w, banner_h = 0.87, 0.076
    banner_y = 0.884
    banner = fig.add_axes([0.065, banner_y, banner_w, banner_h])
    _draw_rounded_box(
        banner,
        fig_w_frac=banner_w,
        fig_h_frac=banner_h,
        radius_in=0.09,
        facecolor=_PRINT["accent_soft"],
        edgecolor=_PRINT["accent"],
        lw=1.0,
    )
    banner.text(0.025, 0.72, _pt("report_banner", lang),
                fontsize=12.6, fontweight="bold", color=_PRINT["accent"], transform=banner.transAxes, va="center")
    title_loc = _localize_phrase(data.title, lang)
    raw_sub = f"{data.project_name}  ·  {title_loc}"
    if data.verify_badge:
        sub_fs = 8.4 if len(raw_sub) <= 58 else (7.6 if len(raw_sub) <= 74 else 7.0)
        sub_text = _wrap_cell(raw_sub, 62) if len(raw_sub) > 68 else raw_sub
    else:
        sub_fs = 8.8 if len(raw_sub) <= 78 else 7.8
        sub_text = raw_sub
    banner.text(0.025, 0.27, sub_text,
                fontsize=sub_fs, fontweight="bold", color=_PRINT["ink"], transform=banner.transAxes, va="center")
    if data.verify_badge:
        badge_loc = _localize_phrase(data.verify_badge, lang)
        badge_wrapped = textwrap.fill(badge_loc, width=36) if len(badge_loc) > 36 else badge_loc
        badge_fs = 7.0 if "\n" in badge_wrapped else 7.7
        banner.text(0.975, 0.50, badge_wrapped, fontsize=badge_fs, fontweight="bold",
                    color=_PRINT["badge_fg"], ha="right", va="center",
                    bbox=dict(boxstyle="round,pad=0.32", facecolor=_PRINT["badge_bg"],
                              edgecolor="#86EFAC", lw=0.8),
                    transform=banner.transAxes)

    # 2-column Specification Summary Table with cell wrapping (zero overflow)
    spec_rows = data.spec_summary or [
        (_pt("fallback_design", lang), title_loc),
        (_pt("fallback_domain", lang), data.domain.upper()),
    ]
    half = (len(spec_rows) + 1) // 2
    left_s = spec_rows[:half]
    right_s = spec_rows[half:]
    spec_col_widths = [0.16, 0.34, 0.16, 0.34]
    spec_col_chars = [16, 33, 16, 33]
    table_rows: list[list[str]] = []
    for i in range(half):
        k1, v1 = left_s[i]
        k2, v2 = right_s[i] if i < len(right_s) else ("", "")
        table_rows.append([
            _wrap_cell(k1, spec_col_chars[0]),
            _wrap_cell(v1, spec_col_chars[1]),
            _wrap_cell(k2, spec_col_chars[2]),
            _wrap_cell(v2, spec_col_chars[3]),
        ])

    spec_row_h_in = [
        _row_height_in(_row_line_count(row), base_in=0.205, extra_line_in=0.125)
        for row in table_rows
    ]
    spec_total_in = max(0.45, sum(spec_row_h_in))
    spec_h = min(0.22, spec_total_in / PAGE_H)
    spec_top = banner_y - 0.028
    spec_y = spec_top - spec_h
    ax_sp = fig.add_axes([0.065, spec_y, 0.87, spec_h])
    ax_sp.axis("off")
    ax_sp.text(0.0, 1.03, _pt("design_spec", lang), fontsize=9.5, fontweight="bold",
               color=_PRINT["accent"], transform=ax_sp.transAxes, va="bottom")
    stbl = ax_sp.table(
        cellText=table_rows,
        colWidths=spec_col_widths,
        loc="upper center",
        cellLoc="left",
    )
    stbl.auto_set_font_size(False)
    stbl.set_fontsize(7.5)
    sp_ax_in = spec_h * PAGE_H
    for (r, c), cell in stbl.get_celld().items():
        cell.PAD = 0.045
        cell.set_height(spec_row_h_in[r] / sp_ax_in)
        cell.set_edgecolor(_PRINT["hairline"])
        cell.set_linewidth(0.5)
        if c in (0, 2):
            cell.set_facecolor(_PRINT["band_bg"])
            cell.get_text().set_fontweight("bold")
            cell.get_text().set_color(_PRINT["muted"])
        else:
            cell.set_facecolor("#FFFFFF")
            cell.get_text().set_color(_PRINT["ink"])

    # CLI command strip (auto-sized height + crisp geometric rounded corners)
    cli_lines = textwrap.wrap(f"$ {data.cli_command or 'filterbench'}", width=92) or ["$ filterbench"]
    if len(cli_lines) > 3:
        cli_lines = cli_lines[:2] + [_clip_line(" ".join(cli_lines[2:]), 92)]
    cli_h_in = 0.17 + 0.13 * len(cli_lines)
    cli_h = cli_h_in / PAGE_H
    cli_y = spec_y - 0.014 - cli_h
    ax_cli = fig.add_axes([0.065, cli_y, 0.87, cli_h])
    _draw_rounded_box(
        ax_cli,
        fig_w_frac=0.87,
        fig_h_frac=cli_h,
        radius_in=0.06,
        facecolor="#F8FAFC",
        edgecolor=_PRINT["hairline"],
        lw=0.7,
    )
    ax_cli.text(0.015, 0.50, "\n".join(cli_lines), fontsize=6.8, family="monospace",
                color=_PRINT["ink"], va="center", transform=ax_cli.transAxes)

    # Vector Circuit Schematic + Height-Aware Paginated BOM
    bom_rows = data.schematic.bom if data.schematic is not None else []
    wrapped_bom = [_wrap_bom_row(r, lang=lang) for r in bom_rows]
    if data.schematic is not None:
        sch_h = 0.246
        sch_y = cli_y - sch_h - 0.026
        ax_sch = fig.add_axes([0.065, sch_y, 0.87, sch_h])
        fig.text(0.065, sch_y + sch_h + 0.005, _pt("schematic_title", lang),
                 fontsize=9.5, fontweight="bold", color=_PRINT["accent"])
        _draw_schematic_vector(ax_sch, data.schematic, lang=lang)

        bom_top = sch_y - 0.026
        bom_bot = 0.062
        bom_avail_h = max(0.08, bom_top - bom_bot)
        bom_avail_in = bom_avail_h * PAGE_H

        # Fit as many wrapped BOM rows onto Page 1 as physically fit above the footer
        bom_first: list[list[str]] = []
        used_in = _row_height_in(1, base_in=0.22)  # header row
        split_idx = 0
        for row in wrapped_bom:
            rh = _row_height_in(_row_line_count(row), base_in=0.205, extra_line_in=0.125)
            if used_in + rh <= bom_avail_in + 1e-6 or not bom_first:
                bom_first.append(row)
                used_in += rh
                split_idx += 1
            else:
                break
        bom_rest = wrapped_bom[split_idx:]
        if bom_first:
            ax_bom = fig.add_axes([0.065, bom_bot, 0.87, bom_avail_h])
            _draw_bom_table(ax_bom, bom_first, ax_height_in=bom_avail_in, lang=lang)
        pages.append(fig)

        # Overflow BOM pages sized dynamically by wrapped row height
        ov_h = 0.835
        ov_in = ov_h * PAGE_H
        idx_r = 0
        while idx_r < len(bom_rest):
            chunk: list[list[str]] = []
            used_ov = _row_height_in(1, base_in=0.22)
            while idx_r < len(bom_rest):
                rh = _row_height_in(_row_line_count(bom_rest[idx_r]), base_in=0.205, extra_line_in=0.125)
                if used_ov + rh <= ov_in + 1e-6 or not chunk:
                    chunk.append(bom_rest[idx_r])
                    used_ov += rh
                    idx_r += 1
                else:
                    break
            bf = _new_page()
            ax_b2 = bf.add_axes([0.065, 0.075, 0.87, ov_h])
            _draw_bom_table(ax_b2, chunk, ax_height_in=ov_in, heading=_pt("bom_cont", lang), lang=lang)
            pages.append(bf)
    else:
        # Digital IIR/FIR: place network description cleanly on cover page
        note_h = max(0.20, cli_y - 0.085)
        ax_note = fig.add_axes([0.065, 0.070, 0.87, note_h])
        ax_note.axis("off")
        ax_note.text(0.0, 0.98, _pt("realization_summary", lang), fontsize=9.5,
                     fontweight="bold", color=_PRINT["accent"], va="top", transform=ax_note.transAxes)
        raw_txt = data.network_details or f"{title_loc}\n{_pt('digital_no_sch', lang)}"
        txt = _localize_network_report(raw_txt, lang)
        wrapped = "\n".join(textwrap.fill(ln, width=92) for ln in txt.splitlines())
        ax_note.text(0.0, 0.90, wrapped, fontsize=7.9, family="monospace",
                     color=_PRINT["ink"], va="top", transform=ax_note.transAxes)
        pages.append(fig)

    return pages


def _style_print_ax(ax, *, polar: bool = False) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.tick_params(colors=_PRINT["muted"], labelsize=8)
    ax.xaxis.label.set_color(_PRINT["ink"])
    ax.yaxis.label.set_color(_PRINT["ink"])
    ax.title.set_color(_PRINT["ink"])
    if polar:
        ax.spines["polar"].set_color(_PRINT["spine"])
    else:
        for sp in ax.spines.values():
            sp.set_color(_PRINT["spine"])
    ax.grid(True, which="both", color=_PRINT["grid"], linewidth=0.65)


def _build_bode_page(data: PDFReportData, lang: str) -> Figure | None:
    """Page 2: Full printable vector S-Parameters / Bode Analysis."""
    if data.f_hz is None or data.s21_db is None:
        return None
    fig = _new_page()
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1.0, 1.0],
                          left=0.132, right=0.935, top=0.905, bottom=0.095, hspace=0.28)
    ax_mag = fig.add_subplot(gs[0])
    ax_ph = fig.add_subplot(gs[1], sharex=ax_mag)
    ax_gd = fig.add_subplot(gs[2], sharex=ax_mag)

    f_div, f_unit = _freq_scale_unit(data.f_hz, data.cutoff_hz)
    x = data.f_hz / f_div

    if data.base_s21_db is not None:
        ax_mag.plot(x, data.base_s21_db, color=_PRINT["base"], lw=1.2, alpha=0.8,
                    ls="-", label=_pt("base_s21", lang), zorder=2)
    if data.base_s11_db is not None:
        ax_mag.plot(x, data.base_s11_db, color=_PRINT["base"], lw=1.0, alpha=0.7,
                    ls="--", label=_pt("base_s11", lang), zorder=2)
    lbl = "S21 (dB)" if data.s11_db is not None else "|H(f)| (dB)"
    ax_mag.plot(x, data.s21_db, color=_PRINT["s21"], lw=1.8, label=lbl, zorder=4)
    if data.s11_db is not None:
        ax_mag.plot(x, data.s11_db, color=_PRINT["s11"], lw=1.4, label="S11 (dB)", zorder=3)

    finite_mag = data.s21_db[np.isfinite(data.s21_db)]
    if finite_mag.size:
        y_top = max(2.0, min(20.0, float(np.max(finite_mag)) + 2.0))
        min_mag = float(np.min(finite_mag))
        p5_mag = float(np.percentile(finite_mag, 5))
        target_lo = min(p5_mag - 12.0, max(-100.0, min_mag - 6.0))
        y_lo = max(-100.0, min(-60.0, math.floor(target_lo / 5.0) * 5.0))
        ax_mag.set_ylim(y_lo, y_top)
    ax_mag.set_ylabel(_pt("mag_ylabel", lang), fontsize=9)
    title_loc = _localize_phrase(data.title, lang)
    bode_full = _pt("bode_title", lang, title=title_loc)
    if len(bode_full) <= 68:
        bode_title_txt, bode_fs = bode_full, 10.0
    elif len(bode_full) <= 86:
        bode_title_txt, bode_fs = bode_full, 8.9
    elif " — " in bode_full:
        p1, p2 = bode_full.split(" — ", 1)
        bode_title_txt, bode_fs = f"{p1}\n{p2}", 8.8
    else:
        bode_title_txt, bode_fs = textwrap.fill(bode_full, width=78), 8.6
    ax_mag.set_title(bode_title_txt, fontsize=bode_fs, fontweight="bold", pad=8)
    mag_leg_loc = "lower left"
    if data.s11_db is not None and len(data.s11_db) >= 4:
        s11_left = data.s11_db[: max(1, len(data.s11_db) // 8)]
        s11_left_fin = s11_left[np.isfinite(s11_left)]
        if s11_left_fin.size and float(np.min(s11_left_fin)) < -60.0:
            mag_leg_loc = "lower right"
    ax_mag.legend(loc=mag_leg_loc, fontsize=8, framealpha=0.92, edgecolor=_PRINT["hairline"])
    _style_print_ax(ax_mag)

    # Derived synthesis special points on printable Bode Magnitude (curve-free placement)
    use_log_pdf = bool(data.log_freq and len(x) > 0 and np.all(x > 0))
    if use_log_pdf:
        ax_mag.set_xscale("log")
    if len(x) >= 2 and math.isfinite(x[0]) and math.isfinite(x[-1]) and x[-1] > x[0]:
        ax_mag.set_xlim(float(x[0]), float(x[-1]))
    from .plotting import FreeSpacePlacer

    fig_w_in, fig_h_in = fig.get_size_inches()
    pos_m = ax_mag.get_position()
    placer_pdf = FreeSpacePlacer(
        ax_mag.get_xlim(),
        ax_mag.get_ylim(),
        log_x=use_log_pdf,
        ax_w_pt=max(180.0, float(pos_m.width) * float(fig_w_in) * 72.0),
        ax_h_pt=max(80.0, float(pos_m.height) * float(fig_h_in) * 72.0),
    )
    placer_pdf.add_curve(x, data.s21_db, weight=1.0)
    if data.s11_db is not None:
        placer_pdf.add_curve(x, data.s11_db, weight=1.0)
    if data.base_s21_db is not None:
        placer_pdf.add_curve(x, data.base_s21_db, weight=0.45)
    if data.base_s11_db is not None:
        placer_pdf.add_curve(x, data.base_s11_db, weight=0.40)
    placer_pdf.reserve_legend(mag_leg_loc, ax_mag.get_legend_handles_labels()[1], fontsize=8.0)
    for fc_vl in (data.cutoff_hz, data.cutoff2_hz):
        if fc_vl and fc_vl > 0:
            placer_pdf.add_vline(fc_vl / f_div)

    pdf_fc_pt = None
    if data.cutoff_hz and data.cutoff_hz > 0 and data.f_hz[0] <= data.cutoff_hz <= data.f_hz[-1]:
        y_fc = float(np.interp(data.cutoff_hz, data.f_hz, data.s21_db))
        x_fc = data.cutoff_hz / f_div
        if math.isfinite(y_fc):
            pdf_fc_pt = (x_fc, y_fc)
            placer_pdf.add_marker(x_fc, y_fc)

    pdf_notches: list[tuple[int, float, float]] = []
    if data.notch_freqs_hz:
        y_lo_m, y_hi_m = ax_mag.get_ylim()
        for k, fz in enumerate(sorted({z for z in data.notch_freqs_hz if data.f_hz[0] <= z <= data.f_hz[-1]})[:3]):
            xz = fz / f_div
            win = np.abs(data.f_hz - fz) <= 0.06 * fz
            yz = float(np.min(data.s21_db[win])) if np.any(win) else float(np.interp(fz, data.f_hz, data.s21_db))
            yp = max(y_lo_m + 2.0, min(y_hi_m - 2.0, yz))
            pdf_notches.append((k, xz, yp))
            placer_pdf.add_marker(xz, yp)

    u_fc_pdf = placer_pdf.to_uv(pdf_fc_pt[0], pdf_fc_pt[1])[0] if pdf_fc_pt is not None else None
    if pdf_fc_pt is not None:
        x_fc, y_fc = pdf_fc_pt
        fc_txt = f"fc: {x_fc:.3g} {f_unit} ({y_fc:.1f} dB)"
        xy_fc, tc_fc = placer_pdf.allocate(
            x_fc, y_fc, fc_txt, fontsize=7.2,
            prefer_dx=(-0.75 if (u_fc_pdf or 0.5) >= 0.32 else 0.75),
            prefer_dy=-0.35,
        )
        ax_mag.plot([x_fc], [y_fc], marker="o", ms=5.0, mfc=_PRINT["s21"], mec="#FFFFFF", mew=0.9, zorder=6)
        ax_mag.annotate(
            fc_txt,
            xy=(x_fc, y_fc), xytext=xy_fc, textcoords=tc_fc,
            fontsize=7.2, fontweight="bold", ha="center", va="center", color=_PRINT["ink"],
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFFFFF", edgecolor=_PRINT["s21"], lw=0.7),
            arrowprops=dict(arrowstyle="-", color=_PRINT["s21"], lw=0.7, alpha=0.8),
        )
    for k, xz, yp in pdf_notches:
        u_z = placer_pdf.to_uv(xz, yp)[0]
        nz_txt = f"fz{k + 1}: {xz:.3g} {f_unit}"
        nz_pr = None
        if u_fc_pdf is not None and u_z >= u_fc_pdf and u_fc_pdf < 0.78:
            nz_pr = (min(0.80, u_fc_pdf + 0.01), 0.985)
        elif u_fc_pdf is not None and u_z < u_fc_pdf and u_fc_pdf > 0.22:
            nz_pr = (0.015, max(0.20, u_fc_pdf - 0.01))
        xy_nz, tc_nz = placer_pdf.allocate(
            xz, yp, nz_txt, fontsize=7.0,
            prefer_dx=(0.45 if u_fc_pdf is None or u_z >= u_fc_pdf else -0.45),
            prefer_dy=0.55, prefer_u_range=nz_pr,
        )
        ax_mag.plot([xz], [yp], marker="v", ms=5.0, mfc=_PRINT["freq_col"], mec="#FFFFFF", mew=0.8, zorder=6)
        ax_mag.annotate(
            nz_txt,
            xy=(xz, yp), xytext=xy_nz, textcoords=tc_nz,
            fontsize=7.0, fontweight="bold", ha="center", va="center", color=_PRINT["ink"],
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFFFF", edgecolor=_PRINT["freq_col"], lw=0.7),
            arrowprops=dict(arrowstyle="-", color=_PRINT["freq_col"], lw=0.7, alpha=0.8),
        )

    if data.base_phase_deg is not None:
        ax_ph.plot(x, data.base_phase_deg, color=_PRINT["base"], lw=1.1, ls="--", label=_pt("base_phase", lang))
    if data.phase_deg is not None:
        ax_ph.plot(x, data.phase_deg, color=_PRINT["phase"], lw=1.4, label=_pt("phase_ylabel", lang))
    ax_ph.set_ylabel(_pt("phase_ylabel", lang), fontsize=9)
    _style_print_ax(ax_ph)

    if data.group_delay_s is not None:
        from .plotting import apply_group_delay_ylim, passband_freq_mask

        gd_raw = np.asarray(data.group_delay_s, dtype=float)
        pb_mask = passband_freq_mask(
            data.f_hz, cutoff_hz=data.cutoff_hz, cutoff2_hz=data.cutoff2_hz, mag_db=data.s21_db
        )
        pb_gd = gd_raw[pb_mask]
        pb_pos = pb_gd[np.isfinite(pb_gd) & (pb_gd >= 0.0)]
        gd_mul, gd_unit = _delay_scale_unit(pb_pos if pb_pos.size >= 4 else gd_raw)
        gd_scaled = gd_raw * gd_mul
        if data.base_gd_s is not None:
            bgd = np.asarray(data.base_gd_s, dtype=float)
            ax_gd.plot(x, bgd * gd_mul, color=_PRINT["base"], lw=1.1, ls="--", label=_pt("base_delay", lang))
        ax_gd.plot(x, gd_scaled, color=_PRINT["gd"], lw=1.4, label=_pt("delay_ylabel", lang, unit=gd_unit))
        ax_gd.set_ylabel(_pt("delay_ylabel", lang, unit=gd_unit), fontsize=9)
        fin_gd = gd_scaled[np.isfinite(gd_scaled)]
        y_min_raw = float(np.min(fin_gd)) if fin_gd.size else 0.0
        clip_note = (
            f"↓ Обрезано на нулях (мин: {y_min_raw:.3g} {gd_unit})"
            if lang == "ru"
            else f"↓ Clipped at notches (min: {y_min_raw:.3g} {gd_unit})"
        )
        if data.log_freq and np.all(x > 0):
            ax_gd.set_xscale("log")
        apply_group_delay_ylim(
            ax_gd, data.f_hz, gd_scaled, data.cutoff_hz,
            fc2_hz=data.cutoff2_hz, mag_db=data.s21_db,
            unit=gd_unit, note_text=clip_note, note_loc="bottom_notch",
            note_bg="#FFFFFF", note_edge=_PRINT["gd"], note_fg=_PRINT["ink"],
        )
    _style_print_ax(ax_gd)

    if data.log_freq and np.all(x > 0):
        for ax in (ax_mag, ax_ph, ax_gd):
            ax.set_xscale("log")
    for fc in (data.cutoff_hz, data.cutoff2_hz):
        if fc and fc > 0:
            xc = fc / f_div
            for ax in (ax_mag, ax_ph, ax_gd):
                ax.axvline(xc, color=_PRINT["muted"], ls="--", lw=0.9, alpha=0.75)

    ax_gd.set_xlabel(_pt("freq_xlabel", lang, unit=f_unit), fontsize=9)
    return fig


def _build_rf_and_time_page(data: PDFReportData, lang: str) -> Figure:
    """Page 3: 2×2 grid — aligned Smith/Polar top row, Pole-Zero/Taps + split Step/Impulse bottom row."""
    fig = _new_page()
    gs = fig.add_gridspec(2, 2, left=0.132, right=0.935, top=0.890, bottom=0.140,
                          wspace=0.34, hspace=0.34)

    # 1. Smith Chart (Top-Left)
    ax_sm = fig.add_subplot(gs[0, 0])
    for r in (0.0, 0.2, 0.5, 1.0, 2.0, 5.0):
        (cx, _), rad = constant_r_circle(r)
        t = np.linspace(0.0, 2.0 * np.pi, 361)
        ax_sm.plot(cx + rad * np.cos(t), rad * np.sin(t), color=_PRINT["spine"], lw=0.55, alpha=0.6)
    for xv in (0.25, 0.5, 1.0, 2.0):
        for sx in (+xv, -xv):
            (cx, cy), rad = constant_x_circle(sx)
            g0 = (1j * sx - 1.0) / (1j * sx + 1.0)
            a_open = math.atan2(0.0 - cy, 1.0 - cx)
            a_rim = math.atan2(g0.imag - cy, g0.real - cx)
            da = (a_rim - a_open + math.pi) % (2.0 * math.pi) - math.pi
            ang = np.linspace(a_open, a_open + da, 180)
            ax_sm.plot(cx + rad * np.cos(ang), cy + rad * np.sin(ang),
                       color=_PRINT["spine"], lw=0.55, alpha=0.6)
    t = np.linspace(0.0, 2.0 * np.pi, 361)
    ax_sm.plot(np.cos(t), np.sin(t), color=_PRINT["ink"], lw=1.0)
    ax_sm.plot([-1.0, 1.0], [0.0, 0.0], color=_PRINT["ink"], lw=0.6, alpha=0.5)
    if data.base_s11_complex is not None:
        g = np.asarray(data.base_s11_complex, dtype=complex)
        ok = np.isfinite(g)
        ax_sm.plot(g.real[ok], g.imag[ok], color=_PRINT["base"], lw=1.0, label=_pt("base_s11_short", lang))
    if data.s11_complex is not None:
        g = np.asarray(data.s11_complex, dtype=complex)
        ok = np.isfinite(g)
        ax_sm.plot(g.real[ok], g.imag[ok], color=_PRINT["s11"], lw=1.5, label="S11")
        ax_sm.legend(loc="upper right", fontsize=7, framealpha=0.9)
    else:
        ax_sm.text(0.0, -0.35, _pt("smith_na", lang),
                   ha="center", va="center", fontsize=7.2, color=_PRINT["muted"])
    ax_sm.set_xlim(-1.08, 1.08)
    ax_sm.set_ylim(-1.08, 1.08)
    ax_sm.set_aspect("equal")
    ax_sm.set_xlabel("Re(Γ)", fontsize=8)
    ax_sm.set_ylabel("Im(Γ)", fontsize=8)
    _style_print_ax(ax_sm)
    ax_sm.grid(False)

    # 2. Polar Response (Top-Right) — inset slightly so 0°/180° labels & fc legend stay strictly within [0.065, 0.935]
    p_pol_cell = gs[0, 1].get_position(fig)
    pol_inset_x = 0.028
    pol_inset_y = 0.018
    ax_pol = fig.add_axes(
        [
            p_pol_cell.x0 + pol_inset_x,
            p_pol_cell.y0 + pol_inset_y,
            max(0.10, p_pol_cell.width - 2.0 * pol_inset_x),
            max(0.10, p_pol_cell.height - 2.0 * pol_inset_y),
        ],
        projection="polar",
    )
    if data.s21_db is not None and data.phase_deg is not None:
        mag = 10.0 ** (np.asarray(data.s21_db, float) / 20.0)
        theta = np.radians(data.phase_deg)
        ax_pol.plot(theta, mag, color=_PRINT["s21"], lw=1.4)
        if data.cutoff_hz and data.f_hz is not None and len(data.f_hz):
            i = int(np.argmin(np.abs(data.f_hz - data.cutoff_hz)))
            ax_pol.plot(theta[i], mag[i], marker="o", ms=5.5, color=_PRINT["phase"], label="fc")
            ax_pol.legend(
                loc="upper right",
                bbox_to_anchor=(0.935, p_pol_cell.y1 + 0.004),
                bbox_transform=fig.transFigure,
                borderaxespad=0.0,
                fontsize=7,
            )
    _style_print_ax(ax_pol, polar=True)

    # Align top-row chart header titles on one shared horizontal baseline
    p_sm = gs[0, 0].get_position(fig)
    p_pol = p_pol_cell
    row1_title_y = max(p_sm.y1, p_pol.y1) + 0.020
    fig.text(
        0.5 * (p_sm.x0 + p_sm.x1), row1_title_y,
        _pt("smith_title", lang, r0=data.r0),
        ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=_PRINT["ink"],
    )
    fig.text(
        0.5 * (p_pol.x0 + p_pol.x1), row1_title_y,
        _pt("polar_title", lang),
        ha="center", va="bottom", fontsize=9.3, fontweight="bold", color=_PRINT["ink"],
    )

    # 3. Pole-Zero Map or FIR Taps (Bottom-Left)
    ax_pz = fig.add_subplot(gs[1, 0])
    if data.fir_taps is not None and len(data.fir_taps):
        n = np.arange(len(data.fir_taps))
        ml, sl, _ = ax_pz.stem(n, data.fir_taps, basefmt=" ")
        sl.set_color(_PRINT["s21"])
        ml.set_color(_PRINT["phase"])
        pz_title_txt = _pt("fir_title", lang, n=len(data.fir_taps), win=data.fir_window)
        ax_pz.set_xlabel(_pt("sample_xlabel", lang), fontsize=8)
        ax_pz.set_ylabel("h[n]", fontsize=8)
        _style_print_ax(ax_pz)
    else:
        poles = np.asarray(data.poles, dtype=complex) if data.poles is not None else np.array([], dtype=complex)
        zeros = np.asarray(data.zeros, dtype=complex) if data.zeros is not None else np.array([], dtype=complex)
        rad = 1.0 if data.pz_domain == "z" else (2.0 * math.pi * data.cutoff_hz if data.cutoff_hz else None)
        if data.pz_domain == "z":
            pz_scale, pz_unit = 1.0, ""
        else:
            mags = []
            if len(poles):
                mags.append(float(np.max(np.abs(poles))))
            if len(zeros):
                mags.append(float(np.max(np.abs(zeros))))
            if rad:
                mags.append(float(rad))
            pz_scale, pz_unit = _omega_scale_unit(max(mags) if mags else 1.0, lang=lang)

        p_s = poles / pz_scale
        z_s = zeros / pz_scale
        if len(p_s):
            ax_pz.scatter(p_s.real, p_s.imag, marker="x", s=55, lw=1.5, color=_PRINT["phase"], label=_pt("poles", lang))
        if len(z_s):
            ax_pz.scatter(z_s.real, z_s.imag, marker="o", s=50, lw=1.4,
                          facecolors="none", edgecolors=_PRINT["s21"], label=_pt("zeros", lang))
        ax_pz.axhline(0, color=_PRINT["spine"], lw=0.8)
        ax_pz.axvline(0, color=_PRINT["spine"], lw=0.8)
        if rad:
            t = np.linspace(0, 2 * np.pi, 361)
            r_s = rad / pz_scale
            ax_pz.plot(r_s * np.cos(t), r_s * np.sin(t), color=_PRINT["muted"], ls=":", lw=0.9)
        ax_pz.set_aspect("equal", adjustable="datalim")
        ax_pz.set_xlabel("Re(z)" if data.pz_domain == "z" else _pt("pz_real", lang, unit=pz_unit), fontsize=8)
        ax_pz.set_ylabel("Im(z)" if data.pz_domain == "z" else _pt("pz_imag", lang, unit=pz_unit), fontsize=8)
        pz_title_txt = _pt("pz_title", lang, dom=data.pz_domain)
        if len(poles) or len(zeros):
            ax_pz.legend(loc="upper right", fontsize=7)
        _style_print_ax(ax_pz)

    p_pz = gs[1, 0].get_position(fig)
    p_tm = gs[1, 1].get_position(fig)
    row2_title_y = max(p_pz.y1, p_tm.y1) + 0.012
    fig.text(
        0.5 * (p_pz.x0 + p_pz.x1), row2_title_y,
        pz_title_txt,
        ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=_PRINT["ink"],
    )

    # 4. Time-Domain — Split into two stacked charts (Step Response top, Impulse & Ringing bottom)
    has_step = data.step_t is not None and data.step_y is not None and len(data.step_t) > 0
    has_imp = data.imp_t is not None and data.imp_y is not None and len(data.imp_t) > 0
    if has_step and has_imp:
        t_max = float(max(data.step_t[-1], data.imp_t[-1]))
        scale, unit = _time_scale_unit(t_max)
        sub_tm = gs[1, 1].subgridspec(2, 1, hspace=0.40)
        ax_st = fig.add_subplot(sub_tm[0])
        ax_im = fig.add_subplot(sub_tm[1], sharex=ax_st)

        # Top sub-chart: Step Response
        ax_st.plot(data.step_t * scale, data.step_y, color=_PRINT["s21"], lw=1.35, label=_pt("step_lbl", lang))
        ax_st.axhline(0.0, color=_PRINT["spine"], lw=0.5, ls=":", alpha=0.5)
        ax_st.set_ylabel(_pt("step_lbl", lang), fontsize=8, color=_PRINT["s21"])
        _style_print_ax(ax_st)
        ax_st.tick_params(labelbottom=False)
        fig.text(
            0.5 * (p_tm.x0 + p_tm.x1), row2_title_y,
            _pt("step_title", lang),
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=_PRINT["ink"],
        )

        # Bottom sub-chart: Impulse Response & Ringing
        imp_arr = np.asarray(data.imp_y, dtype=float)
        peak_imp = float(np.max(np.abs(imp_arr))) if imp_arr.size else 0.0
        if peak_imp > 0.0 and (peak_imp >= 1e4 or peak_imp < 1e-2):
            imp_exp = int(math.floor(math.log10(peak_imp)))
            imp_div = 10.0 ** imp_exp
            imp_ylabel = f"{_pt('imp_lbl', lang)} ({_pow10_label(imp_exp)})"
        else:
            imp_div = 1.0
            imp_ylabel = _pt("imp_lbl", lang)

        ax_im.plot(data.imp_t * scale, imp_arr / imp_div, color=_PRINT["phase"], lw=1.15)
        ax_im.axhline(0.0, color=_PRINT["phase"], lw=0.5, ls=":", alpha=0.45)
        ax_im.set_ylabel(imp_ylabel, fontsize=7.8, color=_PRINT["phase"])
        ax_im.set_xlabel(_pt("time_xlabel", lang, unit=unit), fontsize=8)
        ax_im.ticklabel_format(style="plain", axis="y")
        ax_im.set_title(_pt("imp_title", lang), fontsize=8.5, fontweight="bold", pad=4)
        _style_print_ax(ax_im)
        try:
            ring = analyze_ringing(TimeResponse(t=np.asarray(data.imp_t, float), y=imp_arr))
            band_y = (ring.settle_band * abs(ring.peak_value)) / imp_div
            if band_y > 0.0:
                ax_im.axhspan(-band_y, band_y, color=_PRINT["phase"], alpha=0.08)
            if ring.first_undershoot is not None and ring.first_undershoot_time_s is not None and ring.ringing_ratio_pct >= 0.5:
                ax_im.plot(
                    [ring.first_undershoot_time_s * scale], [ring.first_undershoot / imp_div],
                    marker="v", ms=4.5, mfc=_PRINT["freq_col"], mec="#FFFFFF", mew=0.6, zorder=6,
                )
            sev_lbl = _PDF_RU.get(f"sev_{ring.severity}", ring.severity) if lang == "ru" else ring.severity
            ring_line1 = _pt(
                "ring_line1", lang,
                sev=sev_lbl, lobe=ring.ringing_ratio_pct, energy=ring.ringing_energy_pct,
            )
            ring_parts2: list[str] = []
            if ring.pre_ringing_pct >= 0.5:
                ring_parts2.append(_pt("ring_pre", lang, pre=ring.pre_ringing_pct).lstrip(" ·"))
            if ring.ringing_freq_hz is not None and ring.ringing_freq_hz > 0.0:
                rf_div, rf_u = _freq_scale_unit(np.array([ring.ringing_freq_hz]), ring.ringing_freq_hz)
                ring_parts2.append(f"f_ring {ring.ringing_freq_hz / rf_div:.3g} {rf_u}")
            if ring.settling_time_s is not None and ring.settling_time_s > 0.0:
                st_mul, st_u = _time_scale_unit(ring.settling_time_s)
                band_pct = int(round(ring.settle_band * 100.0))
                ring_parts2.append(_pt("ring_settle", lang, pct=band_pct, val=ring.settling_time_s * st_mul, unit=st_u))
            ring_caption = ring_line1 + ("\n" + " · ".join(ring_parts2) if ring_parts2 else "")
            fig.text(
                0.5 * (p_tm.x0 + p_tm.x1), 0.072, ring_caption,
                ha="center", va="center",
                fontsize=5.6, fontweight="bold", color=_PRINT["ink"],
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF5F5",
                          edgecolor=_PRINT["phase"], lw=0.65, alpha=0.96),
                zorder=7,
            )
        except ValueError:
            pass
    elif has_step:
        ax_tm = fig.add_subplot(gs[1, 1])
        scale, unit = _time_scale_unit(float(data.step_t[-1]))
        ax_tm.plot(data.step_t * scale, data.step_y, color=_PRINT["s21"], lw=1.5)
        ax_tm.set_ylabel(_pt("step_ylabel", lang), fontsize=8, color=_PRINT["s21"])
        ax_tm.set_xlabel(_pt("time_xlabel", lang, unit=unit), fontsize=8)
        _style_print_ax(ax_tm)
        fig.text(
            0.5 * (p_tm.x0 + p_tm.x1), row2_title_y,
            _pt("step_title", lang),
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=_PRINT["ink"],
        )
    else:
        ax_tm = fig.add_subplot(gs[1, 1])
        ax_tm.text(0.5, 0.5, _pt("time_na", lang), ha="center", va="center",
                   fontsize=8, color=_PRINT["muted"], transform=ax_tm.transAxes)
        _style_print_ax(ax_tm)
        fig.text(
            0.5 * (p_tm.x0 + p_tm.x1), row2_title_y,
            _pt("time_title_short", lang),
            ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=_PRINT["ink"],
        )

    return fig


def _build_logs_pages(data: PDFReportData, lang: str) -> list[Figure]:
    """Page 4+: Network realization details and complete auto-paginated App Logs."""
    sections: list[tuple[str, list[str]]] = []
    if data.network_details.strip():
        net_text = _localize_network_report(data.network_details.rstrip(), lang)
        wrapped_net: list[str] = []
        for raw in net_text.splitlines():
            wrapped_net.extend(textwrap.wrap(raw, width=96, replace_whitespace=False) or [""])
        sections.append((_pt("net_report", lang), wrapped_net))

    raw_logs = data.logs_text.strip()
    log_body = _localize_logs(raw_logs, lang) if raw_logs else _pt("logs_empty", lang)
    wrapped_logs: list[str] = []
    for raw in log_body.splitlines():
        wrapped_logs.extend(textwrap.wrap(raw, width=96, replace_whitespace=False) or [""])
    sections.append((_pt("logs_title", lang), wrapped_logs))

    # Flatten into tagged display lines for clean pagination
    flat: list[tuple[str, str]] = []
    for title, lines in sections:
        flat.append(("HEADER", title))
        for ln in lines:
            flat.append(("LINE", ln))
        flat.append(("SPACER", ""))

    lines_per_page = 56
    pages: list[Figure] = []
    idx = 0
    page_chunk = 0
    while idx < len(flat):
        fig = _new_page()
        ax = fig.add_axes([0.065, 0.065, 0.87, 0.86])
        ax.axis("off")

        y = 0.99
        dy = 0.0165
        count = 0
        if page_chunk > 0 and flat[idx][0] != "HEADER":
            ax.text(0.0, y, _pt("logs_cont", lang), fontsize=9.5,
                    fontweight="bold", color=_PRINT["accent"], va="top", transform=ax.transAxes)
            y -= dy * 1.6
            count += 2

        while idx < len(flat) and count < lines_per_page:
            kind, text = flat[idx]
            idx += 1
            if kind == "HEADER":
                if count > lines_per_page - 4:
                    idx -= 1
                    break
                ax.text(0.0, y, text, fontsize=9.8, fontweight="bold",
                        color=_PRINT["accent"], va="top", transform=ax.transAxes)
                y -= dy * 1.55
                count += 2
            elif kind == "SPACER":
                y -= dy * 0.65
                count += 1
            else:
                ax.text(0.005, y, text, fontsize=7.4, family="monospace",
                        color=_PRINT["ink"], va="top", transform=ax.transAxes)
                y -= dy
                count += 1

        pages.append(fig)
        page_chunk += 1

    return pages


def export_pdf_report(data: PDFReportData, path: str | Path) -> Path:
    """Render and atomically write a complete multi-page printable PDF report.

    If ``path`` is an existing directory, a timestamped filename
    ``<project_name>_YYYYMMDD_HHMMSS.pdf`` is generated inside it automatically.
    """
    lang = _norm_lang(data.language)
    dest = Path(path)
    if dest.exists() and dest.is_dir():
        stem = data.project_name or "filterbench_report"
        dest = dest / timestamped_filename(stem, ".pdf")
    elif dest.suffix.lower() != ".pdf":
        dest = dest.with_suffix(".pdf")
    dest.parent.mkdir(parents=True, exist_ok=True)

    timestamp = data.generated_at or datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    title_loc = _localize_phrase(data.title, lang)

    pdf_rc = {
        "pdf.fonttype": 42,  # Embed TrueType outlines for crisp Latin + Cyrillic + Greek glyphs
        "font.sans-serif": ["DejaVu Sans"],
        "font.monospace": ["DejaVu Sans Mono"],
    }

    pages: list[Figure] = []
    fd, tmp_name = tempfile.mkstemp(prefix=".fb_report_", suffix=".pdf", dir=str(dest.parent))
    os.close(fd)
    try:
        with rc_context(pdf_rc):
            pages.extend(_build_cover_and_bom_pages(data, lang))
            bode_fig = _build_bode_page(data, lang)
            if bode_fig is not None:
                pages.append(bode_fig)
            pages.append(_build_rf_and_time_page(data, lang))
            pages.extend(_build_logs_pages(data, lang))

            total = len(pages)
            for page_idx, fig in enumerate(pages, start=1):
                _stamp_chrome(
                    fig,
                    project_name=data.project_name,
                    title=title_loc,
                    timestamp=timestamp,
                    page_num=page_idx,
                    total_pages=total,
                    is_cover=(page_idx == 1),
                    lang=lang,
                )

            with PdfPages(tmp_name) as pdf:
                for fig in pages:
                    pdf.savefig(fig, dpi=150, facecolor=_PRINT["paper"])
                meta = pdf.infodict()
                meta["Title"] = _pt("meta_title", lang, title=title_loc)
                meta["Author"] = f"FilterBench v{__version__}"
                meta["Subject"] = _pt("meta_subject", lang, project=data.project_name)
                meta["Creator"] = f"FilterBench v{__version__}"
        os.replace(tmp_name, dest)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    finally:
        for fig in pages:
            fig.clf()

    return dest
