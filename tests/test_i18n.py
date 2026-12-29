"""Unit and GUI tests for EN / RU interface and help localization."""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtWidgets import QApplication

from filterbench.presets import BUILTIN_PRESETS, PRESET_GROUPS, localize_preset, localize_preset_group
from filterbench.settings import AppSettings, load_settings, save_settings
from filterbench.ui.component_dialog import ComponentEditDialog, ManagePresetsDialog, SavePresetDialog
from filterbench.ui.docs_dialog import DocsDialog
from filterbench.ui.i18n import (
    CHART_DESC_RU,
    HELP_RU,
    HELP_TITLES_RU,
    UI_RU,
    get_language,
    set_language,
    tr,
)
from filterbench.ui.main_window import CHART_DESC, HELP, HELP_TITLES, FilterBenchWindow
from filterbench.ui.settings_dialog import SettingsDialog
from filterbench.ui.tools_dialogs import DiscreteFitDialog, LCTransformsDialog


@pytest.fixture(scope="module")
def qt_app():
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_help_and_chart_desc_ru_parity():
    """Every Context Help key, title, and chart description must have a Russian translation."""
    assert set(HELP_RU) == set(HELP)
    assert set(HELP_TITLES_RU) == set(HELP_TITLES)
    assert set(CHART_DESC_RU) == set(CHART_DESC)
    for k in HELP:
        assert HELP_RU[k].strip() and HELP_RU[k] != HELP[k], f"Untranslated HELP key: {k}"
        assert HELP_TITLES_RU[k].strip() and HELP_TITLES_RU[k] != HELP_TITLES[k], f"Untranslated title: {k}"
    for k in CHART_DESC:
        assert CHART_DESC_RU[k].strip() and CHART_DESC_RU[k] != CHART_DESC[k]


def test_settings_language_persistence_and_clamping(tmp_path: Path):
    cfg = tmp_path / "settings.json"
    s = AppSettings(language="ru")
    save_settings(s, cfg)
    loaded = load_settings(cfg)
    assert loaded.language == "ru"

    # Invalid codes clamp safely to "en"
    assert AppSettings(language="fr").normalized().language == "en"
    assert AppSettings(language="RU").normalized().language == "ru"


def test_tr_passthrough_in_en_and_keeps_eseries_english():
    assert tr("Synthesize && Analyze", "en") == "Synthesize && Analyze"
    assert tr("Synthesize && Analyze", "ru") == "Синтез и анализ"
    for ser in ("E6", "E12", "E24", "E48", "E96"):
        assert tr(ser, "ru") == ser
        assert ser not in UI_RU


def test_live_en_ru_switching_and_english_invariants(qt_app, tmp_path: Path):
    cfg = tmp_path / "settings.json"
    win = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=cfg,
        prompt_on_close=False,
    )
    try:
        # Default startup is English
        assert win._language == "en"
        assert get_language() == "en"
        assert win.btn_design.text() == "Synthesize && Analyze"
        assert win.lbl_ctx_title.text().startswith("CONTEXT HELP ·")

        # Switch live to Russian
        win.set_language("ru")
        assert win._language == "ru"
        assert get_language() == "ru"
        assert load_settings(cfg).language == "ru"

        # Core UI chrome, menus, BOM headers, chart desc & Context Help are Russian
        assert win.btn_design.text() == "Синтез и анализ"
        assert win.btn_new_proj.text() == "Новый"
        assert win.btn_help.text() == "Справка"
        assert win.circuit_tabs.tabText(0) == "Схема"
        assert win.tabs.tabText(4) == "Время и звон"
        assert win.bom_table.horizontalHeaderItem(2).text() == "Номинал"
        assert win.lbl_ctx_title.text().startswith("КОНТЕКСТНАЯ СПРАВКА ·")
        assert "Домен фильтра" in win.lbl_context_help.text()
        assert "Коэффициент передачи S21" in win.lbl_chart_desc.text()
        assert win.btn_export_chart.text() == "Экспорт"
        assert win.btn_detach_charts.text() == "Открепить"
        assert win.btn_chart_clear_pins.text() == "Сброс точек"
        assert [win._time_buttons[k].text() for k in ("all", "step", "impulse")] == ["Все", "ПХ", "Импульс"]
        exp_texts_ru = [a.text() for a in win._chart_export_menu.actions() if not a.isSeparator()]
        assert "Сохранить график как PNG…" in exp_texts_ru
        assert "Копировать график в буфер" in exp_texts_ru
        assert win.canvases["bode"].toggle_pin_at(win.canvases["bode"].axes["mag"], 1.0, -3.0) is True
        assert win.btn_chart_clear_pins.text() == "Сброс точек (1)"
        win.canvases["bode"].clear_pins()
        assert win.btn_chart_clear_pins.text() == "Сброс точек"
        assert win.menu_settings.title() == "&Настройки"
        assert win._language_actions["ru"].isChecked()
        assert not win._language_actions["en"].isChecked()

        # Verify Context Help updates in Russian for every topic
        win.show_context_help("ringing")
        assert "Звон фильтра" in win.lbl_context_help.text()
        assert "КОНТЕКСТНАЯ СПРАВКА · Звон фильтра (ИХ)" == win.lbl_ctx_title.text()

        # ---- LOCALIZED BUILT-IN PRESETS & STRICT ENGLISH TECHNICAL INVARIANTS ----
        # 1. Built-in presets & category headers translate cleanly to Russian (custom user presets stay as typed)
        preset_texts = [win.cb_preset.itemText(i) for i in range(win.cb_preset.count())]
        assert preset_texts[0] == "Пользовательский / Вручную"
        for grp in PRESET_GROUPS[:-1]:
            assert f"── {localize_preset_group(grp, 'ru')} ──" in preset_texts
        for builtin in BUILTIN_PRESETS[:5]:
            ru_lbl = localize_preset(builtin, "ru")["preset_label"]
            assert ru_lbl in preset_texts, f"Missing RU preset label: {ru_lbl}"

        # 2. SI units stay in English
        assert win.sp_cutoff.available_units() == ["mHz", "Hz", "kHz", "MHz", "GHz"]
        assert win.sp_r0.available_units() == ["mΩ", "Ω", "kΩ", "MΩ"]
        assert win.sp_cap_nf.available_units() == ["pF", "nF", "µF", "mF"]
        assert win.sp_coupled_l.available_units() == ["pH", "nH", "µH", "mH", "H"]

        # 3. E-series names stay in English (only Exact translates)
        es_l_texts = [win.cb_eseries_l.itemText(i) for i in range(win.cb_eseries_l.count())]
        assert es_l_texts == ["Точные (Идеал)", "E6", "E12", "E24", "E48", "E96"]
        es_c_texts = [win.cb_eseries_c.itemText(i) for i in range(win.cb_eseries_c.count())]
        assert es_c_texts == ["Точные (Идеал)", "E6", "E12", "E24", "E48", "E96"]

        # 4. Default export filenames & CLI commands stay in English
        pdf_name = win._default_export_filename(".pdf", suffix="report")
        assert pdf_name.startswith("filterbench_") and pdf_name.endswith(".pdf")
        assert pdf_name.isascii()
        assert win.build_cli_command().startswith("filterbench design ")

        # Switch back to English cleanly
        win.set_language("en")
        assert win._language == "en"
        assert win.btn_design.text() == "Synthesize && Analyze"
        assert win.btn_new_proj.text() == "New"
        assert win.bom_table.horizontalHeaderItem(2).text() == "Value"
        assert [win._time_buttons[k].text() for k in ("all", "step", "impulse")] == ["All", "Step", "Impulse"]
        assert win.lbl_ctx_title.text().startswith("CONTEXT HELP ·")
        assert win.cb_eseries_l.itemText(0) == "Exact (Ideal)"
        en_preset_texts = [win.cb_preset.itemText(i) for i in range(win.cb_preset.count())]
        for builtin in BUILTIN_PRESETS[:5]:
            assert builtin["preset_label"] in en_preset_texts
    finally:
        set_language("en")
        win.close()


def test_settings_dialog_and_docs_dialog_in_ru(qt_app, tmp_path: Path):
    cfg = tmp_path / "settings.json"
    save_settings(AppSettings(language="ru"), cfg)
    win = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=cfg,
        prompt_on_close=False,
    )
    try:
        # Startup honors persisted language="ru"
        assert win._language == "ru"
        assert win.btn_design.text() == "Синтез и анализ"

        # SettingsDialog opens in Russian and live-switches to EN when changed
        sdlg = SettingsDialog(win._settings, win._pal, win)
        assert sdlg.windowTitle() == "Настройки FilterBench"
        assert sdlg.cb_language.currentData() == "ru"
        assert sdlg.btn_done.text() == "Готово"
        assert sdlg.btn_accent_color.text() == "Акцент"
        assert sdlg.btn_text_color.text() == "Текст"
        assert sdlg.btn_muted_color.text() == "Приглуш."
        scheme_texts = [sdlg.cb_color_scheme.itemText(i) for i in range(sdlg.cb_color_scheme.count())]
        assert "Спокойный стальной синий" in scheme_texts
        assert "Мягкий кобальт" in scheme_texts

        # DocsDialog renders all 7 HTML tabs + Worked Examples in Russian while keeping preset titles English
        ddlg = DocsDialog(win._pal, win, user_presets_path=tmp_path / "presets.json", language="ru")
        assert ddlg.doc_tabs.count() == 8
        assert "Документация" in ddlg.windowTitle()
        assert ddlg.doc_tabs.tabText(0) == "Обзор"
        assert ddlg.doc_tabs.tabText(3) == "Инструменты"
        assert ddlg.doc_tabs.tabText(4) == "Примеры"
        assert ddlg.doc_tabs.tabText(7) == "Архитектура"
        assert "Добро пожаловать в FilterBench" in ddlg._browsers["overview"].toHtml()
        assert "Семейства аналоговых аппроксимаций" in ddlg._browsers["math"].toHtml()
        assert "Математические формулы и теоремы реализуемости" in ddlg._browsers["math"].toHtml()
        assert "Паразиты (SRF / DCR / ESL)" in ddlg._browsers["realworld"].toHtml()
        assert "Звон фильтра" in ddlg._browsers["realworld"].toHtml()
        assert "LC-преобразования" in ddlg._browsers["tools"].toHtml()
        assert "Анализ Монте-Карло" in ddlg._browsers["tools"].toHtml()
        assert "Согласование импедансов" in ddlg._browsers["tools"].toHtml()
        assert "Фазовый корректор ГВЗ" in ddlg._browsers["tools"].toHtml()
        assert "Все 7 подкоманд CLI" in ddlg._browsers["cli_exports"].toHtml()
        assert "Эквивалентные команды CLI" in ddlg._browsers["cli_exports"].toHtml()
        assert "Пакетный CLI" in ddlg._browsers["batch"].toHtml()
        assert "Слоистая архитектура FilterBench" in ddlg._browsers["architecture"].toHtml()
        assert "6-уровневая методика доказательства" in ddlg._browsers["architecture"].toHtml()
        first_ex_key = BUILTIN_PRESETS[0]["key"]
        assert ddlg._example_buttons[first_ex_key].text() == "Загрузить в проект"

        # Component, Preset, and Engineering Tool dialogs open in Russian with EN units/E-series
        cdlg = ComponentEditDialog(
            refdes="L1",
            kind_label="L_series",
            current_value=100e-9,
            unit="H",
            ideal_value=100e-9,
            allow_q=True,
            current_q=130.0,
            palette=win._pal,
            parent=win,
        )
        assert cdlg.windowTitle() == "Редактировать элемент — L1"
        assert [cdlg.cb_unit.itemText(i) for i in range(cdlg.cb_unit.count())] == ["pH", "nH", "µH", "mH", "H"]

        pdlg = SavePresetDialog(default_name="My Test Filter", palette=win._pal, parent=win)
        assert pdlg.windowTitle() == "Сохранить текущий фильтр как пресет"

        mdlg = ManagePresetsDialog(user_presets_path=tmp_path / "presets.json", palette=win._pal, parent=win)
        assert mdlg.windowTitle() == "Управление своими пресетами"

        dfdlg = DiscreteFitDialog(ideal_ladder=win._last_lc_ideal, palette=win._pal, parent=win)
        assert "Подбор дискретных номиналов" in dfdlg.windowTitle()
        assert [dfdlg.cb_ser_l.itemText(i) for i in range(dfdlg.cb_ser_l.count())] == ["E6", "E12", "E24", "E48", "E96"]

        xfdlg = LCTransformsDialog(win._last_lc_real, palette=win._pal, parent=win)
        assert "LC-преобразования" in xfdlg.windowTitle()

        # Live switch via SettingsDialog combo propagates cleanly
        sdlg.settings_changed.connect(win.apply_settings)
        idx_en = sdlg.cb_language.findData("en")
        sdlg.cb_language.setCurrentIndex(idx_en)
        assert sdlg.windowTitle() == "FilterBench Settings"
        assert win._language == "en"
        assert win.btn_design.text() == "Synthesize && Analyze"

        for d in (sdlg, ddlg, cdlg, pdlg, mdlg, dfdlg, xfdlg):
            d.close()
    finally:
        set_language("en")
        win.close()


def test_popup_menu_and_docs_combo_translucent_corners(qt_app, tmp_path: Path):
    """Popup QMenu ('More Exports…') and Docs category combo must avoid square corner artifacts."""
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QImage

    from filterbench.ui.controls import CleanComboBox

    win = FilterBenchWindow(
        user_presets_path=tmp_path / "presets.json",
        settings_path=tmp_path / "settings.json",
        prompt_on_close=False,
    )
    try:
        menu = win._export_more_menu
        assert menu.testAttribute(Qt.WA_TranslucentBackground)
        assert bool(menu.windowFlags() & Qt.FramelessWindowHint)
        assert bool(menu.windowFlags() & Qt.NoDropShadowWindowHint)

        menu.ensurePolished()
        sz = menu.sizeHint()
        menu.resize(sz)
        img = QImage(sz, QImage.Format_ARGB32_Premultiplied)
        img.fill(Qt.transparent)
        menu.render(img)
        assert img.pixelColor(0, 0).alpha() == 0
        assert img.pixelColor(sz.width() - 1, 0).alpha() == 0
        assert img.pixelColor(0, sz.height() - 1).alpha() == 0
        assert img.pixelColor(sz.width() - 1, sz.height() - 1).alpha() == 0
        assert img.pixelColor(sz.width() // 2, sz.height() // 2).alpha() == 255

        ddlg = DocsDialog(win._pal, win, user_presets_path=tmp_path / "presets.json")
        assert isinstance(ddlg.cb_ex_filter, CleanComboBox)
        ddlg.close()

        # GlobalPopupPolishFilter eliminates macOS square black frame on QToolTip (QTipLabel)
        from PySide6.QtCore import QPoint
        from PySide6.QtWidgets import QToolTip

        QToolTip.showText(QPoint(100, 100), win.btn_pin_compare.toolTip(), win.btn_pin_compare)
        qt_app.processEvents()
        tips = [w for w in qt_app.topLevelWidgets() if w.metaObject().className() == "QTipLabel"]
        assert tips, "Expected QTipLabel top-level widget"
        tip = tips[0]
        assert tip.testAttribute(Qt.WA_TranslucentBackground)
        assert bool(tip.windowFlags() & Qt.FramelessWindowHint)
        assert tip.margin() == 0
        tsz = tip.size()
        timg = QImage(tsz, QImage.Format_ARGB32_Premultiplied)
        timg.fill(Qt.transparent)
        tip.render(timg)
        assert timg.pixelColor(0, 0).alpha() == 0
        assert timg.pixelColor(tsz.width() - 1, 0).alpha() == 0
        assert timg.pixelColor(0, tsz.height() - 1).alpha() == 0
        assert timg.pixelColor(tsz.width() - 1, tsz.height() - 1).alpha() == 0
        assert timg.pixelColor(tsz.width() // 2, tsz.height() // 2).alpha() == 255
        QToolTip.hideText()
    finally:
        set_language("en")
        win.close()


def test_docs_cover_all_major_features_in_en_and_ru(qt_app, tmp_path: Path):
    """Main integrated Documentation must document every major FilterBench feature in both EN & RU."""
    ddlg = DocsDialog(None, None, user_presets_path=tmp_path / "presets.json", language="en")
    try:
        en_all = "\n".join(b.toHtml() for b in ddlg._browsers.values()).lower()
        for kw in (
            "coupled-resonator", "shunt-c", "series-c", "end coupled", "balanced",
            "srf", "dcr", "esl", "discrete fit", "sequence zeros",
            "norton", "star-delta", "split element", "monte carlo", "sensitivity",
            "impedance matching", "delay equalizer", "all-pass", "pin compare",
            "touchstone", "auto span", "tow-thomas", "akerberg-mossberg", "svf",
            "tx zeros", "auto-save", "en / ru", "bom", "reset bom",
            "layered system architecture", "6-layer verification", "docs/math_reference.md",
            "docs/cli_reference.md", "docs/validation_and_proof.md", "agents.md",
            "filterbench match", "filterbench s2p", "filterbench allpass",
        ):
            assert kw in en_all, f"Missing {kw!r} in English DocsDialog"

        ddlg.apply_language("ru")
        ru_all = "\n".join(b.toHtml() for b in ddlg._browsers.values()).lower()
        for kw in (
            "связанные резонаторы", "балансный", "паразиты", "srf", "dcr", "esl",
            "подбор дискретных номиналов", "порядка нулей", "нортон",
            "звезда–треугольник", "разделение элемента", "монте-карло",
            "чувствительность", "согласование импедансов", "фазовый корректор",
            "touchstone", "автодиап", "тау–томас", "акерберг–моссберг",
            "автосохранении", "en / ru", "сброс bom",
            "слоистая архитектура", "6-уровневая методика", "docs/math_reference.md",
            "docs/cli_reference.md", "docs/validation_and_proof.md", "agents.md",
            "filterbench match", "filterbench s2p", "filterbench allpass",
        ):
            assert kw in ru_all, f"Missing {kw!r} in Russian DocsDialog"
    finally:
        set_language("en")
        ddlg.close()


def test_ru_gui_schematic_bom_logs_tf_translated(qt_app):
    """Verify Schematic, BOM ('Спецификация (BOM)'), Logs, TF, and verify badge translate live EN <-> RU."""
    win = FilterBenchWindow(prompt_on_close=False)
    try:
        win.set_language("ru", persist=False)

        assert win.circuit_tabs.tabText(0) == "Схема"
        assert win.circuit_tabs.tabText(1) == "Спецификация (BOM)"
        assert win.circuit_tabs.tabText(2) == "Журнал"
        assert win.circuit_tabs.tabText(3) == "H(s)/H(z)"

        # Verify badge translates cleanly
        assert "проверено" in win.lbl_verify.text().lower()

        # BOM cells are Russian while RefDes and units stay canonical
        assert win.bom_table.rowCount() >= 4
        assert win.bom_table.item(0, 0).text() == "RS"
        assert win.bom_table.item(0, 1).text() == "Сопр. источника"
        assert win.bom_table.item(0, 7).text() == "Точно"
        assert "Ω" in win.bom_table.item(0, 2).text()

        # Logs console translates tags & prose while preserving CLI lines
        ru_logs = win.log_view.toPlainText()
        assert "[СИНТЕЗ]" in ru_logs
        assert "Верификация:" in ru_logs
        assert "$ filterbench design" in ru_logs

        # TF tab translates headings & labels
        ru_tf = win.tf_view.toPlainText()
        assert "Непрерывная аналоговая передаточная функция H(s)" in ru_tf
        assert "Числитель b(s):" in ru_tf
        assert "Знаменатель a(s):" in ru_tf
        assert "Полюсы (" in ru_tf
        assert "Нули (" in ru_tf

        # Switch back to EN -> every tab restores exact English with zero Cyrillic
        win.set_language("en", persist=False)
        assert win.circuit_tabs.tabText(1) == "BOM"
        assert "Verified" in win.lbl_verify.text()
        assert win.bom_table.item(0, 1).text() == "Source R"
        assert win.bom_table.item(0, 7).text() == "Exact"
        en_logs = win.log_view.toPlainText()
        assert "[SYNTH]" in en_logs
        assert "[СИНТЕЗ]" not in en_logs
        en_tf = win.tf_view.toPlainText()
        assert "Continuous-Time Analog Transfer Function H(s)" in en_tf
        assert "Numerator b(s):" in en_tf
    finally:
        set_language("en")
        win.close()


def test_gui_charts_and_summary_zone_live_i18n(qt_app, tmp_path):
    """Switching EN <-> RU live-translates all 5 Matplotlib canvases and ChartSummaryZone."""
    win = FilterBenchWindow(settings_path=tmp_path / "settings.json", prompt_on_close=False)
    try:
        # Styled dedicated summary zone above chart tabs
        assert win.info_zone.objectName() == "ChartSummaryZone"
        assert win.info_zone.property("state") == "normal"
        assert win.lbl_info.parentWidget() is win.info_zone

        # Default EN charts + summary
        assert "butterworth" in win.lbl_info.text()
        assert win.canvases["bode"].axes["mag"].get_ylabel() == "Magnitude (dB)"
        assert win.canvases["bode"].axes["phase"].get_ylabel() == "Phase (deg)"
        assert win.canvases["bode"].axes["gd"].get_ylabel().startswith("Delay (")
        assert win.canvases["bode"].axes["gd"].get_xlabel().startswith("Frequency (")
        assert "Smith Chart" in win.canvases["smith"].axes["smith"].get_title()
        assert "Polar" in win.canvases["polar"].axes["polar"].get_title()
        assert win.canvases["time"].axes["step"].get_ylabel() == "Step Response"
        assert win.canvases["time"].axes["impulse"].get_ylabel() == "Impulse / Ringing"

        # Live toggle -> RU immediately redraws ALL charts and summary card
        win.set_language("ru", persist=False)
        assert "Баттерворт" in win.lbl_info.text()
        assert "Реализ. порядок:" in win.lbl_info.text()
        assert win.canvases["bode"].axes["mag"].get_ylabel() == "Амплитуда (dB)"
        assert win.canvases["bode"].axes["phase"].get_ylabel() == "Фаза (град.)"
        assert win.canvases["bode"].axes["gd"].get_ylabel().startswith("ГВЗ (")
        assert win.canvases["bode"].axes["gd"].get_xlabel().startswith("Частота (")
        assert "Диаграмма Смита" in win.canvases["smith"].axes["smith"].get_title()
        assert "Полярная" in win.canvases["polar"].axes["polar"].get_title()
        assert "Полюсы/нули s-плоскости" in win.canvases["pz"].axes["pz"].get_title()
        assert "Веществ." in win.canvases["pz"].axes["pz"].get_xlabel()
        assert "рад/с" in win.canvases["pz"].axes["pz"].get_xlabel()
        assert "Мним." in win.canvases["pz"].axes["pz"].get_ylabel()
        assert "рад/с" in win.canvases["pz"].axes["pz"].get_ylabel()
        assert win.canvases["time"].axes["step"].get_ylabel() == "Переходная х-ка"
        assert win.canvases["time"].axes["impulse"].get_ylabel() == "Импульс / Звон"
        assert win.canvases["time"].axes["impulse"].get_xlabel().startswith("Время (")

        # Digital FIR in RU
        win.cb_domain.setCurrentIndex(win.cb_domain.findData("fir"))
        win.sp_fs.setValue(48000.0)
        win.sp_cutoff.setValue(6000.0)
        win.btn_design.click()
        assert "FIR" in win.lbl_info.text()
        assert "отсч." in win.lbl_info.text()
        assert "ИХ FIR" in win.canvases["pz"].axes["taps"].get_title()
        assert win.canvases["pz"].axes["taps"].get_xlabel() == "Отсчёт n"
        assert "только пассивн. LC" in win.canvases["smith"].axes["smith"].get_title()

        # Error state updates ChartSummaryZone state property
        win.cb_domain.setCurrentIndex(win.cb_domain.findData("analog"))
        win.cb_approx.setCurrentIndex(win.cb_approx.findData("elliptic"))
        win.sp_rp.setValue(40.0)
        win.sp_rs.setValue(10.0)
        win.btn_design.click()
        assert win.info_zone.property("state") == "error"
        assert "Ошибка:" in win.lbl_info.text()

        # Toggle back to EN restores EN labels cleanly
        win.sp_rp.setValue(0.1)
        win.sp_rs.setValue(50.0)
        win.btn_design.click()
        win.set_language("en", persist=False)
        assert win.info_zone.property("state") == "normal"
        assert win.canvases["bode"].axes["mag"].get_ylabel() == "Magnitude (dB)"
        assert win.canvases["bode"].axes["phase"].get_ylabel() == "Phase (deg)"
        assert "Polar" in win.canvases["polar"].axes["polar"].get_title()
    finally:
        set_language("en")
        win.close()


