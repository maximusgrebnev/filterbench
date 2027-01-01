"""Interface localization (EN / RU) for FilterBench GUI, Context Help & Documentation.

Design rules:
  • Default language is ``"en"``; in English mode :func:`tr` returns strings verbatim
    with zero regressions across existing UI tests.
  • Preset names, SI units (Hz/kHz/MHz/GHz, Ω/kΩ, pF/nF/µF, nH/µH/mH, dB),
    IEC 60063 E-series names (E6/E12/E24/E48/E96), CLI commands/flags, and
    generated filenames are intentionally kept in English across all locales.
"""
from __future__ import annotations

from ..settings import VALID_LANGUAGES

LANGUAGE_LABELS: dict[str, str] = {
    "en": "English (EN)",
    "ru": "Русский (RU)",
}

_CURRENT_LANG: str = "en"


def normalize_language(lang: str | None) -> str:
    val = str(lang or "en").strip().lower()
    return val if val in VALID_LANGUAGES else "en"


def get_language() -> str:
    """Return the active interface language code (``'en'`` or ``'ru'``)."""
    return _CURRENT_LANG


def set_language(lang: str) -> str:
    """Set the active interface language code globally and return the normalized value."""
    global _CURRENT_LANG
    _CURRENT_LANG = normalize_language(lang)
    return _CURRENT_LANG


def tr(text: str, lang: str | None = None) -> str:
    """Translate a UI string ``text`` into the active (or specified) language."""
    active = _CURRENT_LANG if lang is None else normalize_language(lang)
    if active == "en":
        return text
    if active == "ru":
        return UI_RU.get(text, text)
    return text


def tr_fmt(template: str, lang: str | None = None, **kwargs) -> str:
    """Translate a format template and interpolate ``kwargs``."""
    return tr(template, lang).format(**kwargs)


# ---------------------------------------------------------------------------
# UI String Dictionary (English source -> Russian RF Engineering UI)
# ---------------------------------------------------------------------------

UI_RU: dict[str, str] = {
    # ---- Top Menu Bar ----
    "&File": "&Файл",
    "&New Project": "&Новый проект",
    "&Open Project…": "&Открыть проект…",
    "Import Filter File (.ftr / .tfr)…": "Импорт файла фильтра (.ftr / .tfr)…",
    "&Save Project": "&Сохранить проект",
    "Save Project &As…": "Сохранить проект &как…",
    "Save Current as Custom &Preset…": "Сохранить как свой &пресет…",
    "Remove Selected Custom Preset…": "Удалить выбранный свой пресет…",
    "Manage Custom Presets…": "Управление своими пресетами…",
    "Synthesize && Analyze": "Синтез и анализ",
    "Synthesize && Analyze ●": "Синтез и анализ ●",
    "Export Printable &PDF Report (.pdf)…": "Экспорт отчёта &PDF (.pdf)…",
    "Export Verified Active SPICE (.cir)…": "Экспорт верифиц. активного SPICE (.cir)…",
    "Export Passive LC SPICE (.cir)…": "Экспорт пассивного LC SPICE (.cir)…",
    "Export Touchstone (.s2p)…": "Экспорт Touchstone (.s2p)…",
    "Export Frequency Response (.csv)…": "Экспорт АЧХ/ФЧХ (.csv)…",
    "Export Schematic (.svg)…": "Экспорт схемы (.svg)…",
    "Export Schematic (.png)…": "Экспорт схемы (.png)…",
    "Import / Overlay Touchstone (.s2p / .s1p)…": "Импорт / наложение Touchstone (.s2p / .s1p)…",
    "Clear Touchstone Overlay": "Убрать наложение Touchstone",
    "Settings…": "Настройки…",
    "&Quit": "&Выход",

    "&Edit": "&Правка",
    "&Undo / Revert": "&Отменить",
    "&Undo {label}": "&Отменить: {label}",
    "&Redo": "&Повторить",
    "&Redo {label}": "&Повторить: {label}",

    "&View": "&Вид",
    "Toggle Left Inspector Pane": "Показать / скрыть левую панель",
    "Toggle Right Context Help Pane": "Показать / скрыть контекстную справку",
    "Layout: Side-by-Side (Circuit | Charts)": "Макет: Рядом (Схема | Графики)",
    "Layout: Stacked (Circuit / Charts)": "Макет: Сверху вниз (Схема / Графики)",
    "Layout: Circuit / Logs Full": "Макет: Схема / Журнал на весь экран",
    "Layout: Charts Full": "Макет: Графики на весь экран",
    "Bode View: All (Split)": "Боде: Все графики",
    "Bode View: Magnitude Full-Pane": "Боде: АЧХ на всю панель",
    "Bode View: Phase Full-Pane": "Боде: ФЧХ на всю панель",
    "Bode View: Group Delay Full-Pane": "Боде: ГВЗ на всю панель",
    "Time View: All (Split)": "Время: Все графики",
    "Time View: Step Response Full-Pane": "Время: ПХ на всю панель",
    "Time View: Impulse / Ringing Full-Pane": "Время: Импульс / Звон на всю панель",
    "Theme": "Тема оформления",
    "Dark": "Тёмная",
    "Dark Gray": "Тёмно-серая",
    "Sodium Vapor": "Натриевый янтарь",
    "Light": "Светлая",
    "Light Gray": "Светло-серая",

    "&Tools": "&Инструменты",
    "Monte Carlo && Element Sensitivity…": "Монте-Карло и чувствительность…",
    "Impedance Matching (L / Pi / T)…": "Согласование импедансов (L / Pi / T)…",
    "Delay Equalizer (All-Pass)…": "Фазовый корректор ГВЗ (All-Pass)…",
    "Discrete Fit Optimizer (Lock Coils, Tune Caps)…": "Подбор дискретных номиналов (Discrete Fit)…",
    "Sequence Zeros (Elliptic / Cheb-II)…": "Порядок нулей передачи (Эллипт. / Чебышёв II)…",
    "LC Circuit Transforms (Norton / π↔T / Split / Scale)…": "LC-преобразования (Нортон / π↔T / Разделение)…",
    "Pin Current Design for Chart Compare": "Закрепить кривую для сравнения",
    "Clear Compare Overlay": "Убрать кривую сравнения",

    "&Settings": "&Настройки",
    "Preferences / Settings…": "Параметры / Настройки…",
    "Language": "Язык интерфейса",
    "Auto-Synthesize on Parameter Change": "Автосинтез при изменении параметров",
    "Auto-Save Project After First Save": "Автосохранение после первого сохранения",
    "Append Date && Time to Export Filenames": "Добавлять дату и время к именам файлов",
    "Ringing Settling Band": "Полоса установления звона",
    "±1% of Peak (Strict)": "±1% от пика (строгая)",
    "±2% of Peak (Standard)": "±2% от пика (стандарт)",
    "±5% of Peak (Fast)": "±5% от пика (быстрая)",
    "Display Precision": "Точность отображения",
    "3 Significant Digits": "3 значащие цифры",
    "4 Significant Digits (Default)": "4 значащие цифры (по умолч.)",
    "5 Significant Digits": "5 значащих цифр",
    "3 Significant Digits (Compact)": "3 значащие цифры (компакт.)",
    "5 Significant Digits (High Precision)": "5 значащих цифр (высокая)",

    "&Help": "&Справка",
    "About FilterBench": "О программе FilterBench",
    "Documentation && Quick Start": "Документация и быстрый старт",
    "Engineering Tools && Tuning…": "Инструменты и подстройка…",
    "Worked Examples…": "Готовые примеры…",
    "CLI && SPICE Model Disclosures…": "CLI и модели SPICE…",
    "Batch CLI && Production Guide…": "Пакетный CLI и продакшн…",
    "Architecture, Modules && Validation…": "Архитектура, модули и верификация…",

    # ---- Top Toolbar & Banners ----
    "Show / Hide Left Inspector Pane (Ctrl+B)": "Показать / скрыть левую панель параметров (Ctrl+B)",
    "Synthesize & Analyze (Ctrl+Return)": "Синтез и анализ (Ctrl+Return)",
    "New": "Новый",
    "Open": "Открыть",
    "Save": "Сохранить",
    "Undo / Revert Last Change (Cmd/Ctrl+Z)": "Отменить последнее изменение (Cmd/Ctrl+Z)",
    "Undo / Revert: {label} (Cmd/Ctrl+Z)": "Отменить: {label} (Cmd/Ctrl+Z)",
    "Redo (Cmd/Ctrl+Shift+Z)": "Повторить (Cmd/Ctrl+Shift+Z)",
    "Redo: {label} (Cmd/Ctrl+Shift+Z)": "Повторить: {label} (Cmd/Ctrl+Shift+Z)",
    "Custom / Manual": "Пользовательский / Вручную",
    "Save current design as a new custom preset": "Сохранить текущий фильтр как свой пресет",
    "Select a custom user preset to remove (built-in presets are protected)": "Выберите пользовательский пресет для удаления (встроенные защищены)",
    "Built-in presets are protected and cannot be removed": "Встроенные пресеты защищены от удаления",
    "Remove custom preset '{title}'": "Удалить свой пресет «{title}»",
    "Custom user preset — click − to remove": "Пользовательский пресет — нажмите − для удаления",
    "Built-in preset (protected)": "Встроенный пресет (защищён)",
    "Split": "Раздел.",
    "Stack": "Стек",
    "Circuit": "Схема",
    "Charts": "Графики",
    "Side-by-Side: Circuit/BOM/Logs | Charts": "Рядом: Схема/BOM/Журнал | Графики",
    "Stacked: Wide Circuit/BOM/Logs above Charts": "Стек: Схема/BOM/Журнал над Графиками",
    "Maximize Circuit Schematic / BOM / App Logs": "Развернуть панель Схемы / BOM / Журнала",
    "Maximize Charts panel": "Развернуть панель Графиков",
    "Docs": "Справка",
    "Open integrated Documentation & Worked Examples (F1)": "Открыть встроенную документацию и примеры (F1)",
    "Open FilterBench Settings (Cmd/Ctrl+,)": "Открыть настройки FilterBench (Cmd/Ctrl+,)",
    "Show / Hide Right Context Help Pane (Shift+F1)": "Показать / скрыть контекстную справку (Shift+F1)",
    "✓ Synced — schematic, BOM & charts match current parameters.": "✓ Синхронизировано — схема, BOM и графики соответствуют параметрам.",
    "● Parameters changed — press ▶ or Synthesize & Analyze (Ctrl+Return) to update schematic, BOM & charts.": "● Параметры изменены — нажмите ▶ или «Синтез и анализ» (Ctrl+Return) для расчёта.",
    "● Pending": "● Требует расчёта",
    "● Parameters modified · Press ▶ to synthesize": "● Параметры изменены · Нажмите ▶ для синтеза",
    "Ready": "Готово",
    "Ready.": "Готово.",
    "Untitled Project": "Новый проект",
    "FilterBench v{ver} · Ready": "FilterBench v{ver} · Готово",
    "✗ Check {field}": "✗ Проверьте: {field}",
    "✗ Check {field} · Rec: {rec}": "✗ Проверьте {field} · Реком.: {rec}",
    "✗ {field}: {msg}  ·  Recommended: {rec}": "✗ {field}: {msg}  ·  Рекомендация: {rec}",
    "Invalid {field}: {msg}. Recommended: {rec}.": "Некорректное поле «{field}»: {msg}. Рекомендация: {rec}.",
    "Set {field} to {rec} and synthesize": "Установить {field} = {rec} и синтезировать",

    # ---- Left Panel Cards & Form Labels ----
    "FILTER SPECIFICATION": "СПЕЦИФИКАЦИЯ ФИЛЬТРА",
    "ANALOG CIRCUIT": "АНАЛОГОВАЯ СХЕМА",
    "REAL-WORLD PARTS": "РЕАЛЬНЫЕ ДЕТАЛИ",
    "ANALOG CIRCUIT && REAL-WORLD PARTS": "АНАЛОГОВАЯ СХЕМА И РЕАЛЬНЫЕ ДЕТАЛИ",
    "DIGITAL PARAMETERS": "ЦИФРОВЫЕ ПАРАМЕТРЫ",
    "ACTIONS && EXPORT": "РАСЧЁТ И ЭКСПОРТ",

    "Domain": "Домен",
    "Analog (LC / Active)": "Аналог. (LC / ОУ)",
    "Digital IIR": "Цифровой IIR",
    "Digital FIR (Windowed-Sinc)": "Цифровой FIR",
    "Approx": "Аппрокс.",
    "Butterworth": "Баттерворт",
    "Chebyshev I": "Чебышёв I",
    "Chebyshev II": "Чебышёв II",
    "Elliptic (Cauer)": "Эллиптический",
    "Bessel": "Бессель",
    "Gaussian": "Гауссов",
    "Legendre": "Лежандр",
    "Response": "Тип",
    "Lowpass": "ФНЧ (LP)",
    "Highpass": "ФВЧ (HP)",
    "Bandpass": "Полосовой (BP)",
    "Bandstop": "Режектор. (BS)",
    "Order (N)": "Порядок",
    "Auto": "Авто",
    "Cascade": "Каскад",
    "Asym LP·HP cascade": "Асим. ФНЧ·ФВЧ",
    "HP Order": "Поряд. ФВЧ",
    "Cutoff f_c": "Срез f_c",
    "Upper f_2": "Верх. f_2",
    "Ripple Rp": "Пульс. Rp",
    "Stop Rs": "Затух. Rs",
    "Stop f_stop": "Загр. f_stop",

    "Topology": "Топология",
    "LC — Min Inductor (π)": "LC — Мин. катушек (π)",
    "LC — Min Capacitor (T)": "LC — Мин. конд. (T)",
    "Classical LC (Shunt-1st π)": "LC — Шунт-1 (π)",
    "Classical LC (Series-1st T)": "LC — Послед.-1 (T)",
    "Coupled — Shunt C": "Связан. — Шунт C",
    "Coupled — Series C": "Связан. — Послед. C",
    "Equal Inductors (BP)": "Равные катушки (BP)",
    "Singly-Term LC (Load)": "Однонагр. LC (Нагр.)",
    "Singly-Term LC (Source)": "Однонагр. LC (Источ.)",
    "Singly-Term LC (Current)": "Однонагр. LC (Ток)",
    "Active Op-Amp Cascade": "Активный ОУ (Каскад)",

    "Impedance": "Импеданс",
    "Inductor Q": "Катуш. Q_L",
    "Cap Q": "Конд. Q_C",
    "Finite": "Конечн.",
    "Constant-Q RF model": "ВЧ-модель Constant-Q",
    "Exact (Ideal)": "Точные (Идеал)",
    "Inds E-Ser": "Ряд L",
    "Caps E-Ser": "Ряд C",
    "Balanced (Diff Z/2)": "Балансная (Дифф. Z/2)",
    "Split series arms symmetrically (L/2, 2·C, R_S/2) across + and − differential rails": "Симметрично разделить последовательные ветви (L/2, 2·C, R_S/2) по шинам + и −",
    "End Coupled (C)": "Емкостн. связь вх/вых",
    "Add input/output capacitive inverters to enable arbitrary realizable resonator inductance L": "Добавить входные/выходные ёмкостные инверторы для выбора желаемой индуктивности L",
    "Coil L": "Катушка L",
    "Swap End LC": "Поменять крайние LC",
    "Parasitics (SRF/DCR/ESL)": "Паразиты (SRF/DCR/ESL)",
    "Model coil DC resistance (DCR), inductor SRF, and capacitor ESL": "Учитывать сопротивление DCR катушек, частоту SRF и индуктивность ESL конденсаторов",
    "Coil DCR": "DCR катуш.",
    "Coil SRF": "SRF катуш.",
    "Cap ESL": "ESL конд.",
    "Discrete Fit Optimizer…": "Подбор дискретных номиналов…",
    "Lock E-series inductors and re-tune capacitors to recover passband, S11 & notches": "Зафиксировать катушки ряда E и пересчитать конденсаторы для восстановления АЧХ и S11",
    "Sequence Zeros…": "Порядок нулей передачи…",
    "Rank & choose optimal tank zero ordering for odd-N Elliptic / Chebyshev-II LC ladders": "Оценить и выбрать оптимальный порядок звеньев нулей для нечётных Эллиптических / Чебышёв-II LC",
    "LC Transforms (Norton / π↔T)…": "LC-преобразования (Нортон / π↔T)…",
    "Apply exact S-parameter-preserving Norton, star-delta (π↔T), element split, or scaling transforms": "Применить точные преобразования Нортона, звезда-треугольник (π↔T), разделение или масштабирование",

    "Biquad Stage": "Звено биквад",
    "Sallen-Key / Auto": "Саллен–Ки / Авто",
    "MFB (Inverting)": "MFB (Инвертирующий)",
    "Tow-Thomas Biquad (3 OA)": "Тау–Томас (3 ОУ)",
    "Akerberg-Mossberg (3 OA)": "Акерберг–Моссберг (3 ОУ)",
    "State-Variable SVF (3 OA)": "С переменными сост. SVF (3 ОУ)",
    "Select the 2nd-order op-amp biquad architecture (Sallen-Key, MFB, Tow-Thomas, Akerberg-Mossberg, or State-Variable SVF)": "Выберите схемотехнику звена 2-го порядка на ОУ (Саллен–Ки, MFB, Тау–Томас, Акерберг–Моссберг или SVF)",
    "Base Cap": "Баз. конд.",
    "Res E-Ser": "Ряд R",
    "Cap E-Ser": "Ряд C",
    "Tx Zeros": "Нули пер.",
    "e.g., 60 Hz, 180 Hz": "напр., 60 Hz, 180 Hz",
    "Optional comma-separated user transmission-zero notch frequencies (supports Hz, kHz, MHz, GHz suffixes)": "Дополнительные частоты режекции через запятую (поддерживаются Hz, kHz, MHz, GHz)",
    "Notch Q": "Добр. реж.",
    "Pole Q for each user-placed transmission-zero notch section": "Добротность полюсов для каждого пользовательского звена режекции",

    "Sample f_s": "Част. дискр.",
    "Transform": "Преобраз.",
    "bilinear": "Билинейное (bilinear)",
    "impulse-invariant": "Инвар. ИХ (impulse-inv)",
    "step-invariant": "Инвар. ПХ (step-inv)",
    "matched-z": "Matched-z",
    "FIR Taps": "Отводы FIR",
    "Window": "Окно",
    "Rectangular": "Прямоугольное",
    "Hann": "Ханна",
    "Hamming": "Хэмминга",
    "Blackman": "Блэкмана",
    "Kaiser": "Кайзера",
    "Kaiser β": "Кайзер β",

    "Export PDF…": "Экспорт PDF…",
    "Export complete printable PDF report with Schematic, BOM, Charts & Logs (Cmd/Ctrl+P)": "Экспорт полного печатного отчёта PDF со схемой, BOM, графиками и журналом (Cmd/Ctrl+P)",
    "Export SPICE…": "Экспорт SPICE…",
    "Monte Carlo": "Монте-Карло",
    "More Exports…": "Ещё экспорт…",
    "Printable PDF Engineering Report (.pdf)…": "Печатный инженерный отчёт PDF (.pdf)…",
    "Passive LC SPICE Netlist (.cir)…": "Пассивная LC-цепь SPICE (.cir)…",
    "Touchstone S-Parameters (.s2p)…": "S-параметры Touchstone (.s2p)…",
    "Frequency Response (.csv)…": "Частотная характеристика (.csv)…",
    "Schematic Vector (.svg)…": "Векторная схема (.svg)…",
    "Schematic Image (.png)…": "Изображение схемы (.png)…",

    # ---- Center Circuit / BOM / Logs / TF Panel ----
    "CIRCUIT": "СХЕМА",
    "Zoom out schematic": "Уменьшить масштаб схемы",
    "Zoom in schematic": "Увеличить масштаб схемы",
    "Fit": "Впис.",
    "Reset schematic zoom to fit (100%)": "Подогнать схему под размер окна (100%)",
    "Export schematic as vector SVG": "Экспорт схемы в векторный формат SVG",
    "Expand / restore Circuit & Logs panel": "Развернуть / свернуть панель схемы и журнала",
    "Click any component to edit value / Q · Scroll or +/− to zoom": "Кликните по элементу для правки / Q · Колесо или +/− для масштаба",

    "ABCD Verified": "ABCD",
    "Darlington Verified": "Дарлингтон",
    "Norton Verified": "Нортон",
    "Coupled LC": "Связан. LC",
    "Discrete Fit": "Подбор E",
    "LC Transformed": "LC-трансф.",
    "Reset BOM": "Сброс BOM",
    "Clear stored Discrete Fit / LC Transformed schematic & BOM variants and revert to ABCD Verified": "Сбросить сохранённые варианты Discrete Fit / LC-преобразований и вернуться к ABCD",
    "Synthesized ABCD Verified LC ladder": "Синтезированная LC-цепь (проверена ABCD)",
    "Stored Discrete Fit BOM": "Сохранённый вариант Discrete Fit",
    "Run 'Discrete Fit…' to create and store a Discrete Fit BOM variant": "Запустите «Подбор дискретных номиналов…», чтобы создать вариант Discrete Fit",
    "Stored LC Transformed BOM": "Сохранённый вариант LC-преобразований",
    "Run 'LC Transforms…' (Split / Norton / π↔T / Scale) to store an LC Transformed BOM variant": "Запустите «LC-преобразования…», чтобы сохранить преобразованную схему",

    "Schematic": "Схема",
    "BOM": "Спецификация (BOM)",
    "Logs": "Журнал",
    "TF": "H(s)/H(z)",
    "Double-click any row to edit value / Q (syncs schematic, plots & left panel)": "Двойной клик по строке — правка номинала / Q (синхр. схему, графики и панель)",
    "Double-click to edit {refdes}": "Двойной клик для правки {refdes}",
    "(click to edit)": "(клик для правки)",
    "Run Design to synthesize and view the circuit schematic.": "Запустите синтез для расчёта и отображения принципиальной схемы.",
    "Copy CSV": "Копир. CSV",
    "Copy Bill of Materials table as CSV to clipboard": "Скопировать таблицу BOM в буфер обмена в формате CSV",
    "Edit Selected…": "Изменить…",
    "RefDes": "Поз.",
    "Element": "Элемент",
    "Value": "Номинал",
    "Q / Loss": "Q / Потери",
    "Resonance": "Резонанс",
    "Qty": "Кол-во",
    "Ideal": "Идеал",
    "Δ / Status": "Δ / Статус",

    "Equivalent filterbench CLI command": "Эквивалентная команда CLI filterbench",
    "Copy CLI": "Копир. CLI",
    "0 entries": "0 записей",
    "Copy Log": "Копир.",
    "Save Log…": "Сохранить…",
    "Clear": "Очистить",
    "Transfer Function H(s) / H(z) & Pole-Zero Table": "Передаточная функция H(s) / H(z) и полюсы/нули",
    "Copy TF": "Копир. TF",

    # ---- Right Charts Panel ----
    "CHARTS & ANALYSIS": "ГРАФИКИ И АНАЛИЗ",
    "Pin Compare": "Сравнить",
    "Pin current filter response as a dashed reference overlay to compare against other designs": "Закрепить текущий график как пунктирную эталонную кривую для сравнения с другими фильтрами",
    "Expand / restore Charts panel": "Развернуть / свернуть панель графиков",
    "Base": "Идеал",
    "Show ideal lossless Base reference overlay": "Показать идеальную эталонную кривую (без потерь)",
    "Show S21 / |H(f)| transmission curve": "Показать кривую передачи S21 / |H(f)|",
    "Show S11 input return loss curve": "Показать обратные потери на входе S11",
    "Lin Freq": "Лин. част.",
    "Switch frequency axis between logarithmic and linear": "Переключить шкалу частот: логарифмическая / линейная",
    "Delay": "ГВЗ",
    "Include Group Delay subplot in All (Split) Bode view": "Показать график группового времени задержки (ГВЗ)",
    "Points": "Точки",
    "Show derived synthesis & analysis special points on charts": "Показать расчётные особые точки на графиках",
    "Auto Span": "Автодиап.",
    "Automatically fit sweep span around filter cutoff / band edges": "Автоматически подбирать диапазон частот по полосе фильтра",
    "Min:": "Мин:",
    "Max:": "Макс:",
    "Clear ✕": "Убрать ✕",
    "Clear Touchstone .s2p overlay": "Убрать наложение Touchstone .s2p",
    "Clear pinned Filter-vs-Filter comparison overlay": "Убрать закреплённую кривую сравнения",
    "Bode:": "Боде:",
    "Clip GD": "Обрез. ГВЗ",
    "Clip deep negative finite-Q group-delay spikes at transmission zeros so the passband stays readable (uncheck to inspect full negative spikes)": "Обрезать глубокие отрицательные выбросы ГВЗ на нулях передачи для читаемости полосы (снимите флажок, чтобы увидеть полный выброс)",
    "All": "Все",
    "Mag": "АЧХ",
    "Phase": "ФЧХ",
    "Show Magnitude, Phase, and Group Delay stacked together": "Показать АЧХ, ФЧХ и ГВЗ вместе",
    "Show Magnitude (S21 / S11 / Base) at full pane height": "Развернуть АЧХ (S21 / S11 / Идеал) на всю высоту",
    "Show unwrapped Phase at full pane height": "Развернуть развёрнутую ФЧХ на всю высоту",
    "Show Group Delay at full pane height": "Развернуть ГВЗ на всю высоту",
    "Step": "ПХ",
    "Impulse": "Импульс",
    "Show Step Response and Impulse / Ringing stacked together": "Показать переходную (ПХ) и импульсную характеристики вместе",
    "Show Step Response at full pane height": "Развернуть переходную характеристику (ПХ) на всю высоту",
    "Show Impulse / Filter Ringing at full pane height": "Развернуть импульсную характеристику и звон на всю высоту",
    "Bode": "Боде",
    "Smith": "Смит",
    "Polar": "Поляр.",
    "P-Z / Taps": "P-Z / Коэф.",
    "Time && Ringing": "Время и звон",
    "Zoom out active chart (-)": "Уменьшить масштаб графика (-)",
    "Zoom in active chart (+)": "Увеличить масштаб графика (+)",
    "Reset chart zoom and pan (R / Double-click)": "Сбросить масштаб и сдвиг графика (R / двойной клик)",
    "Export": "Экспорт",
    "Export active chart image (PNG/SVG), copy to clipboard, or export chart data": "Экспорт активного графика (PNG/SVG), копирование в буфер или экспорт данных",
    "Detach": "Открепить",
    "Dock": "Вернуть",
    "Detach Charts panel into a separate window for multi-monitor workflows": "Открепить панель графиков в отдельное окно (для нескольких мониторов)",
    "Dock Charts panel back into the main workbench window": "Вернуть панель графиков в главное окно",
    "Clear Pins": "Сброс точек",
    "Clear Pins ({n})": "Сброс точек ({n})",
    "Clear all pinned points on the active chart (Esc / Right-click)": "Очистить все закреплённые точки на активном графике (Esc / ПКМ)",
    "Save Chart Image (.png)…": "Сохранить график как PNG…",
    "Save Chart Vector (.svg)…": "Сохранить график как векторный SVG…",
    "Copy Chart Image": "Копировать график в буфер",
    "Export Poles & Zeros (.csv)…": "Экспорт полюсов и нулей (.csv)…",
    "Export FIR Taps (.csv)…": "Экспорт отводов FIR (.csv)…",
    "Export Time Response (.csv)…": "Экспорт временной характеристики (.csv)…",
    "Export Pinned Points (.csv)…": "Экспорт закреплённых точек (.csv)…",
    "Save Chart PNG": "Сохранить график PNG",
    "Save Chart SVG": "Сохранить график SVG",
    "Export Pinned Points CSV": "Экспорт закреплённых точек CSV",
    "Export Poles & Zeros CSV": "Экспорт полюсов и нулей CSV",
    "Export FIR Taps CSV": "Экспорт отводов FIR CSV",
    "Export Time Response CSV": "Экспорт временной характеристики CSV",
    "Chart PNG exported · {name}": "График PNG сохранён · {name}",
    "Chart SVG exported · {name}": "График SVG сохранён · {name}",
    "Copied chart image to clipboard": "Изображение графика скопировано в буфер обмена",
    "Pinned points exported · {name}": "Закреплённые точки сохранены · {name}",
    "Poles & zeros exported · {name}": "Полюсы и нули сохранены · {name}",
    "FIR taps exported · {name}": "Отводы FIR сохранены · {name}",
    "Time response exported · {name}": "Временная характеристика сохранена · {name}",
    "FilterBench — Charts & Analysis": "FilterBench — Графики и анализ",

    # ---- Right Context Help Sidebar ----
    "CONTEXT HELP": "КОНТЕКСТНАЯ СПРАВКА",
    "Hide Right Context Help Pane (Shift+F1)": "Скрыть панель контекстной справки (Shift+F1)",
    "Open in Documentation →": "Открыть в документации →",
    "QUICK TOPICS": "БЫСТРЫЕ ТЕМЫ",
    "Topologies": "Топологии",
    "LC Transforms": "LC-трансф.",
    "MC / Sens": "MC / Доп.",
    "Parasitics": "Паразиты",
    "BOM Modes": "BOM вар.",
    "Compare/s2p": "Сравн./s2p",
    "Ringing": "Звон (ИХ)",
    "Coil Q_L": "Добр. Q_L",
    "Cap Q_C": "Добр. Q_C",
    "E-Series": "Ряды E",
    "Edit Parts": "Правка сх.",
    "Bode Views": "Виды Боде",
    "Batch CLI": "Пакет CLI",
    "SI Units": "Единицы SI",
    "SPICE / PDF": "SPICE / PDF",

    # ---- Settings Dialog ----
    "FilterBench Settings": "Настройки FilterBench",
    "Appearance": "Оформление",
    "Workspace & Panels": "Рабочее пространство и панели",
    "Appearance & Workspace": "Оформление и рабочее пространство",
    "Interface Language": "Язык интерфейса",
    "Switch UI, Context Help, and Documentation between English and Russian. Preset names, units, E-series, and filenames remain in English.": "Переключает интерфейс, контекстную справку и документацию между английским и русским. Имена пресетов, единицы измерения, ряды E и имена файлов остаются на английском.",
    "Color Theme": "Цветовая тема",
    "Switch between Dark, Dark Gray, Sodium Vapor, Light, and Light Gray.": "Переключение между Тёмной, Тёмно-серой, Натриевым янтарём, Светлой и Светло-серой темами.",
    "Color Scheme": "Цветовая схема",
    "Calibrated UI control and text palettes — including muted, non-vivid blues (Steel, Soft Cobalt) and studio neutrals.": "Откалиброванные палитры элементов управления и текста — включая спокойные синие оттенки (стальной, мягкий кобальт) и студийные нейтральные тона.",
    "UI Controls & Text Colors": "Цвета элементов управления и текста",
    "Fine-tune accent color (buttons, toggles, active indicators) plus primary and secondary text colors.": "Тонкая настройка цвета акцента (кнопки, переключатели, активные индикаторы), а также основного и второстепенного текста.",
    "System Blue (Default)": "Системный синий (по умолч.)",
    "Muted Steel Blue": "Спокойный стальной синий",
    "Soft Cobalt": "Мягкий кобальт",
    "Monochrome Graphite": "Монохромный графит",
    "Muted Sage Teal": "Приглушённый бирюзовый",
    "Soft Emerald": "Мягкий изумрудный",
    "Warm Amber": "Тёплый янтарный",
    "Muted Lavender": "Приглушённый лавандовый",
    "Accent": "Акцент",
    "Text": "Текст",
    "Muted": "Приглуш.",
    "Synthesize": "Синтез",
    "Primary text": "Основной текст",
    "Secondary label": "Второстепенный текст",
    "Select UI Accent Color": "Выбор цвета акцента интерфейса",
    "Select Primary Text Color": "Выбор основного цвета текста",
    "Select Secondary Text Color": "Выбор второстепенного цвета текста",
    "UI control accent color: {hex} (click to pick)": "Цвет акцента элементов управления: {hex} (нажмите для выбора)",
    "Primary interface text color: {hex} (click to pick)": "Основной цвет текста интерфейса: {hex} (нажмите для выбора)",
    "Secondary & muted text color: {hex} (click to pick)": "Цвет второстепенного и приглушённого текста: {hex} (нажмите для выбора)",
    "Reset custom color overrides back to the active scheme": "Сбросить пользовательские цвета к активной цветовой схеме",
    "Default Panel Layout": "Раскладка панелей по умолчанию",
    "Preferred arrangement for Circuit Schematic/BOM/Logs and Analysis Charts.": "Предпочтительное расположение панелей Схемы/BOM/Журнала и Графиков.",
    "Split (Circuit | Charts)": "Рядом (Схема | Графики)",
    "Stacked (Circuit / Charts)": "Стек (Схема / Графики)",
    "Circuit Full": "Схема на весь экран",
    "Charts Full": "Графики на весь экран",
    "Show Left Inspector on Startup": "Показывать левую панель при запуске",
    "Keep the filter specification & real-world parts sidebar open.": "Оставлять панель параметров и реальных деталей открытой при запуске.",
    "Show Right Sidebar on Startup": "Показывать правую панель при запуске",
    "Display the right sidebar (AI Copilot / Context Help) beside the workbench.": "Отображать правую панель (AI-копилот / Контекстная справка) рядом с рабочей областью.",
    "Show Right Context Help on Startup": "Показывать контекстную справку при запуске",
    "Display live hover/focus engineering reference beside the workbench.": "Отображать живую справочную панель справа от рабочей области.",

    "Synthesis & Real-World Parts": "Синтез и реальные компоненты",
    "Default Reference Impedance R0": "Опорный импеданс R0 по умолчанию",
    "Starting termination impedance when creating a New Project.": "Начальное сопротивление источника и нагрузки при создании нового проекта.",
    "50 Ω (RF Standard)": "50 Ω (ВЧ стандарт)",
    "75 Ω (Video / CATV)": "75 Ω (Видео / CATV)",
    "600 Ω (Audio / Telecom)": "600 Ω (Аудио / Телеком)",
    "1 kΩ (High-Z)": "1 kΩ (Высокоомный)",
    "Component Value Display Precision": "Точность отображения номиналов",
    "Number of significant digits shown on Schematic, BOM, and exported PDF reports.": "Количество значащих цифр на схеме, в таблице BOM и в отчётах PDF.",
    "Constant-Q RF Loss Model by Default": "ВЧ-модель Constant-Q по умолчанию",
    "Use frequency-dependent R_L(ω)=ωL/Q_L and G_C(ω)=ωC/Q_C instead of fixed-f0 ESR.": "Использовать частотно-зависимые потери R_L(ω)=ωL/Q_L и G_C(ω)=ωC/Q_C вместо ESR на фиксированной f_0.",
    "Immediately re-synthesize schematic, BOM, and charts while editing controls instead of waiting for ▶.": "Мгновенно пересчитывать схему, BOM и графики при изменении параметров без нажатия ▶.",

    "Charts & Filter Ringing": "Графики и звон фильтра",
    "Default Bode View": "Вид Боде по умолчанию",
    "Show Magnitude, Phase, and Group Delay together or expand a single plot.": "Показывать АЧХ, ФЧХ и ГВЗ вместе или разворачивать один график.",
    "All (Stacked Split)": "Все (совмещённо)",
    "Magnitude Full-Pane": "АЧХ на всю панель",
    "Phase Full-Pane": "ФЧХ на всю панель",
    "Group Delay Full-Pane": "ГВЗ на всю панель",
    "Show Derived Special Points": "Показывать особые точки на графиках",
    "Annotate fc, tank/zero notches, deepest S11 match, best VSWR, and ringing lobes.": "Отмечать fc, нули передачи, минимум S11, лучший КСВ (VSWR) и выбросы звона.",
    "Show Ideal Base Curve Overlay": "Показывать эталонную идеальную кривую",
    "Compare lossy/E-series real-world ladders against the ideal prototype response.": "Сравнивать реальную схему (с потерями и рядом E) с идеальным прототипом.",
    "Filter Ringing Settling Band": "Полоса установления звона",
    "Tolerance band around zero used to measure impulse ringing decay time and cycles.": "Допуск вокруг нуля для измерения времени затухания импульсной характеристики.",

    "Projects, Exports & Filenames": "Проекты, экспорт и имена файлов",
    "Automatically save workspace edits to your .fbench.json file once a project has been saved somewhere or opened. Brand-new unsaved projects are never written automatically.": "Автоматически сохранять правки в файл .fbench.json после первого сохранения или открытия проекта. Новые несохранённые проекты автоматически не записываются.",
    "Append Date & Time to Export Filenames": "Добавлять дату и время к именам файлов",
    "Automatically stamp _YYYYMMDD_HHMMSS onto default .pdf, .cir, .s2p, .csv, .svg, .png, and project files.": "Автоматически добавлять _YYYYMMDD_HHMMSS в имена по умолчанию для .pdf, .cir, .s2p, .csv, .svg, .png и проектов.",
    "Active SPICE Simulation Verification Grid": "Сетка верификации активного SPICE",
    "Frequency sweep resolution used by the built-in MNA AC verifier before shipping .cir files.": "Число частотных точек встроенного MNA AC-верификатора перед сохранением .cir.",
    "4,001 Points (Production Gate)": "4 001 точка (Продакшн-контроль)",
    "1,001 Points (Fast Preview)": "1 001 точка (Быстрая проверка)",
    "Reset to Defaults": "Сбросить по умолч.",
    "Done": "Готово",

    # ---- Documentation Dialog ----
    "FilterBench v{ver} — Documentation & Examples": "FilterBench v{ver} — Документация и примеры",
    "FilterBench Documentation & Workbench Guide": "Документация и руководство FilterBench",
    "v{ver} · Apache-2.0 Open-Source RF, Analog & Digital Filter Synthesis Suite": "v{ver} · Свободный пакет синтеза ВЧ, аналоговых и цифровых фильтров (Apache-2.0)",
    "Overview": "Обзор",
    "Real-World && Charts": "Детали и графики",
    "Tools && Tuning": "Инструменты",
    "Worked Examples": "Примеры",
    "CLI && Exports": "CLI и экспорт",
    "Batch && Production": "Пакетный CLI",
    "Architecture": "Архитектура",
    "Category:": "Категория:",
    "All Categories": "Все категории",
    "Specs:": "Параметры:",
    "Remove": "Удалить",
    "Load into Workbench": "Загрузить в проект",
    "Close": "Закрыть",
    "Remove custom preset '{title}' (built-in presets are kept)": "Удалить свой пресет «{title}» (встроенные пресеты сохраняются)",

    # ---- Component / Preset Dialogs ----
    "Edit Component — {refdes}": "Редактировать элемент — {refdes}",
    "Ideal: {val}": "Идеал: {val}",
    "Quick Set": "Быстро",
    "Snap {ser}": "Ряд {ser}",
    "Reset Ideal": "Идеал",
    "Quality Factor Q": "Добротность Q",
    "Inductor Q_L": "Добротность Q_L",
    "Capacitor Q_C": "Добротность Q_C",
    "Apply Q to all inductors && sync Left Panel": "Применить Q ко всем катушкам и синхр. левую панель",
    "Apply Q to all capacitors && sync Left Panel": "Применить Q ко всем конденсаторам и синхр. левую панель",
    "Sync termination R0 in Left Panel (updates both RS && RL)": "Синхронизировать R0 на левой панели (обновит RS и RL)",
    "Cancel": "Отмена",
    "Apply && Update": "Применить и обновить",
    "Editing the stage capacitor updates Active Base Cap in the Left Panel and re-scales all stage resistors while preserving exact prototype poles & zeros.": "Изменение конденсатора каскада обновляет базовую ёмкость на левой панели и пересчитывает резисторы с сохранением точных полюсов и нулей прототипа.",

    "Save Current Design as Preset": "Сохранить текущий фильтр как пресет",
    "Preset Name": "Имя пресета",
    "e.g., 144 MHz 2m Bandpass (Q=140)": "напр., 144 MHz 2m Bandpass (Q=140)",
    "Group": "Группа",
    "Notes": "Заметки",
    "Optional engineering notes or target spec": "Необязательные заметки или требования",
    "Save Preset": "Сохранить пресет",

    "Manage Custom Presets": "Управление своими пресетами",
    "Remove your custom saved presets below. Built-in FilterBench presets are protected and always remain available.": "Здесь можно удалить сохранённые пользовательские пресеты. Встроенные пресеты FilterBench защищены и всегда остаются доступными.",
    "No custom user presets saved yet.\nClick + next to the preset selector in the toolbar to save your current design.": "Пользовательских пресетов пока нет.\nНажмите + рядом со списком пресетов на панели инструментов, чтобы сохранить текущий фильтр.",
    "{n_user} custom presets · {n_builtin} built-in presets protected": "Своих пресетов: {n_user} · встроенных защищено: {n_builtin}",

    # ---- Confirmation Prompts, About, File Dialogs & Toasts ----
    "Unsaved Project Changes": "Несохранённые изменения",
    "Do you want to save changes to “{name}” before closing?": "Сохранить изменения в «{name}» перед закрытием?",
    "Your workspace has unsaved modifications. If you don't save, your changes will be lost.": "В рабочем пространстве есть несохранённые изменения. Без сохранения они будут потеряны.",
    "Remove Custom Preset": "Удалить пользовательский пресет",
    "Select a custom user-saved preset first. Built-in presets are protected and cannot be removed.": "Сначала выберите пользовательский пресет. Встроенные пресеты защищены от удаления.",
    "Remove custom preset “{title}”?": "Удалить пользовательский пресет «{title}»?",
    "Built-in FilterBench presets are always kept. This only removes your saved custom preset.": "Встроенные пресеты FilterBench сохраняются. Будет удалён только ваш пользовательский пресет.",
    "Reset stored BOM variants ({items}) and revert to the synthesized {base} circuit?": "Сбросить сохранённые варианты BOM ({items}) и вернуться к синтезированной схеме ({base})?",
    "Reset stored BOM variants ({items}) and revert to the synthesized ABCD Verified circuit?": "Сбросить сохранённые варианты BOM ({items}) и вернуться к синтезированной схеме ABCD?",
    "Manual Edits": "Ручные правки",
    "BOM reset to {base}": "BOM сброшен к варианту: {base}",
    "BOM reset to ABCD Verified": "BOM сброшен к варианту ABCD",
    "BOM switched to {name}": "Выбран вариант BOM: {name}",
    "Open FilterBench Project": "Открыть проект FilterBench",
    "Import Filter File (.ftr / .tfr)": "Импорт файла фильтра (.ftr / .tfr)",
    "Imported filter · {name}": "Импортирован фильтр · {name}",
    "Save FilterBench Project As": "Сохранить проект FilterBench как",
    "Save App Logs": "Сохранить журнал",
    "Export Printable PDF Engineering Report": "Экспорт печатного инженерного отчёта PDF",
    "Export Verified SPICE Netlist": "Экспорт верифицированного SPICE-файла",
    "Export Passive LC SPICE Netlist": "Экспорт пассивного LC SPICE-файла",
    "Export Touchstone .s2p": "Экспорт Touchstone .s2p",
    "Export Frequency Response CSV": "Экспорт частотной характеристики CSV",
    "Export Schematic SVG": "Экспорт схемы в SVG",
    "Export Schematic PNG": "Экспорт схемы в PNG",
    "Import / Overlay Touchstone S-Parameters": "Импорт / наложение S-параметров Touchstone",

    "About FilterBench Body": (
        "<b>FilterBench v{ver}</b><br><br>"
        "Свободная среда проектирования ВЧ, аналоговых и цифровых фильтров с приоритетом верификации.<br>"
        "Синтез LC-цепей по Дарлингтону · Активные каскады на ОУ · Линейный AC SPICE (MNA) · "
        "Цифровые IIR/FIR · Печатные векторные отчёты PDF.<br><br>"
        "Лицензия Apache-2.0."
    ),

    "Monte Carlo & Sensitivity": "Монте-Карло и чувствительность",
    "Synthesize a doubly-terminated Passive LC ladder or Active Op-Amp Cascade first.": "Сначала синтезируйте пассивную LC-цепь с двусторонним согласованием или активный каскад на ОУ.",
    "Delay Equalizer (All-Pass)": "Фазовый корректор ГВЗ (All-Pass)",
    "Synthesize an Analog filter first to equalize its passband group delay.": "Сначала синтезируйте аналоговый фильтр для выравнивания его ГВЗ в полосе пропускания.",
    "Discrete Fit Optimizer": "Оптимизатор дискретных номиналов",
    "Synthesize a doubly-terminated Passive LC filter first to run Discrete Fit optimization.": "Сначала синтезируйте пассивный LC-фильтр с двусторонним согласованием для подбора номиналов.",
    "Sequence Zeros": "Порядок нулей передачи",
    "Sequence Zeros applies to odd-order (N = 3, 5, 7, 9, 11) Elliptic and Chebyshev-II LC ladders.": "Выбор порядка нулей применяется для нечётных (N = 3, 5, 7, 9, 11) Эллиптических и Чебышёв-II LC-фильтров.",
    "LC Circuit Transforms": "LC-преобразования схемы",
    "Synthesize a doubly-terminated Passive LC filter first to run Norton, π↔T, split, or scaling transforms.": "Сначала синтезируйте пассивный LC-фильтр с двусторонним согласованием для преобразований Нортона, π↔T, разделения или масштабирования.",
    "Copied BOM CSV to clipboard": "Таблица BOM (CSV) скопирована в буфер обмена",
    "Copied CLI command to clipboard.": "Команда CLI скопирована в буфер обмена.",
    "Copied App Logs to clipboard.": "Журнал скопирован в буфер обмена.",
    "Copied Transfer Function to clipboard.": "Передаточная функция скопирована в буфер обмена.",
    "Project saved · {name}": "Проект сохранён · {name}",
    "PDF report exported · {name}": "Отчёт PDF сохранён · {name}",
    "Verified SPICE exported · {name}": "Верифиц. SPICE сохранён · {name}",
    "LC SPICE exported · {name}": "LC SPICE сохранён · {name}",
    "Touchstone exported · {name}": "Touchstone сохранён · {name}",
    "CSV exported · {name}": "CSV сохранён · {name}",
    "Schematic SVG exported · {name}": "Схема SVG сохранена · {name}",
    "Schematic PNG exported · {name}": "Схема PNG сохранена · {name}",
    "Logs saved · {name}": "Журнал сохранён · {name}",
    "Preset saved · {title}": "Пресет сохранён · {title}",
    "Preset removed · {title}": "Пресет удалён · {title}",
    "Applied LC circuit transform": "LC-преобразование применено",
    "Pinned compare ref · {lbl}": "Эталон закреплён · {lbl}",
    "Touchstone overlaid · {name}": "Touchstone наложен · {name}",

    # ---- Engineering Tool Dialogs (tools_dialogs.py) ----
    "Passive LC Ladder": "Пассивная LC-цепь",
    "Monte Carlo & Sensitivity Analysis — {mode}": "Анализ Монте-Карло и чувствительности — {mode}",
    "Tolerance (±%)": "Допуск (±%)",
    "Samples": "Выборок",
    "Distribution": "Распределение",
    "Uniform (±tol)": "Равномерное (±tol)",
    "Gaussian (3σ=tol)": "Гауссово (3σ=tol)",
    "Stage": "Каскад",
    "Run Analysis": "Запустить расчёт",
    "Monte Carlo Yield": "Монте-Карло (разброс)",
    "Element Sensitivity": "Чувствительность элементов",
    "Copy Summary": "Копировать отчёт",
    "Probe Freq": "Частота",
    "Mean (dB)": "Среднее (dB)",
    "p05 (dB)": "p05 (dB)",
    "p95 (dB)": "p95 (dB)",
    "Spread (dB)": "Разброс (dB)",
    "Component": "Компонент",
    "At f_c (dB / +1%)": "На f_c (dB / +1%)",
    "Peak |ΔG_T| (dB / +1%)": "Пик |ΔG_T| (dB / +1%)",
    "Metric": "Метрика",
    "Nominal": "Номинал",
    "Nominal Value": "Номинальное знач.",

    "Impedance Matching — L / Pi / T Networks": "Согласование импедансов — цепи L / Pi / T",
    "Network": "Схема",
    "L-Match (Low-Pass)": "L-звено (ФНЧ)",
    "L-Match (High-Pass)": "L-звено (ФВЧ)",
    "Pi-Match (Low-Pass)": "П-звено (ФНЧ)",
    "Pi-Match (High-Pass)": "П-звено (ФВЧ)",
    "T-Match (Low-Pass)": "Т-звено (ФНЧ)",
    "T-Match (High-Pass)": "Т-звено (ФВЧ)",
    "Source R_S": "Источник R_S",
    "Load R_L": "Нагрузка R_L",
    "Freq f_0": "Частота f_0",
    "Target Q": "Целевое Q",
    "Synthesize Match": "Рассчитать цепь",
    "Copy Match Report": "Копировать отчёт",
    "Placement": "Включение",

    "Delay Equalizer (All-Pass) — {title}": "Фазовый корректор ГВЗ (All-Pass) — {title}",
    "to f2": "до f2",
    "Sections": "Звенья",
    "Max RMS": "Макс. RMS",
    "Equalize Delay": "Выровнять ГВЗ",
    "Copy Equalizer Summary": "Копировать отчёт",
    "Section": "Звено",
    "Center f_0": "Центр f_0",
    "Pole Q": "Добр. Q",
    "Delay Share": "Доля ГВЗ",

    "Sequence Zeros — {approx} {ftype} N={order} ({topo})": "Порядок нулей — {approx} {ftype} N={order} ({topo})",
    "Rank Permutations By": "Сортировать перестановки по",
    "Combined L×C Spread": "Общему разбросу L×C",
    "Min Inductor Spread": "Мин. разбросу катушек L",
    "Min Capacitor Spread": "Мин. разбросу конденсаторов C",
    "Min Passband Edge Loss (Q)": "Мин. потерям на краю полосы (Q)",
    "Re-Rank Sequences": "Пересчитать порядок",
    "Copy Table": "Копировать таблицу",
    "Apply Selected Sequence": "Применить выбранный порядок",
    "Sequence": "Порядок",
    "Tank Notch Order": "Очерёдность нулей",
    "L-Spread": "Разброс L",
    "C-Spread": "Разброс C",
    "Edge IL (dB)": "Потери края (dB)",
    "PB |S11| (dB)": "Полоса |S11| (dB)",

    "Discrete Fit Optimizer — Lock Standard Inductors & Re-Tune Capacitors": "Подбор дискретных номиналов — фиксация катушек и подстройка конденсаторов",
    "Lock Inductors": "Ряд катушек L",
    "Capacitors": "Конденсаторы C",
    "Continuous (Exact)": "Непрерывные (Точные)",
    "Discrete {ser}": "Ряд {ser}",
    "Optimize Fit": "Оптимизировать",
    "Copy Fit Report": "Копировать отчёт",
    "Apply Fitted Parts to Workbench": "Применить номиналы в проект",
    "Ideal Value": "Идеал",
    "Naive Snap": "Простое окр.",
    "Fitted Value": "Оптимизир.",
    "Δ vs Ideal": "Δ от идеала",

    "FilterBench — LC Circuit Transforms (Norton / π↔T / Split / Scale)": "FilterBench — LC-преобразования (Нортон / π↔T / Разделение / Масштаб)",
    "Apply exact circuit transformations to the active LC ladder. Norton, star-delta (π↔T), element splitting, and impedance scaling preserve S21 and S11 identically to machine precision.": "Точные эквивалентные преобразования активной LC-цепи. Преобразования Нортона, звезда-треугольник (π↔T), разделение элементов и масштабирование сохраняют S21 и S11 с машинной точностью.",
    "Transform:": "Преобразование:",
    "Norton Transform": "Преобразование Нортона",
    "Split Element": "Разделить элемент",
    "Star-Delta: π → T": "Звезда-треугольник: π → T",
    "Star-Delta: T → π": "Звезда-треугольник: T → π",
    "Scale Impedance": "Масштабировать импеданс",
    "Scale Frequency": "Масштабировать частоту",
    "Element:": "Элемент:",
    "Turns n:": "Коэф. n:",
    "Parts:": "Частей:",
    "Factor k:": "Множ. k:",
    "Load side": "Со стороны нагрузки",
    "Source side": "Со стороны источника",
    "Apply Step": "Применить шаг",
    "Ready — choose a transform and click Apply Step.": "Готово — выберите преобразование и нажмите «Применить шаг».",
    "Undo Step": "Отменить шаг",
    "Reset": "Сброс",
    "Copy Ladder": "Копировать схему",
    "Apply to Workbench": "Применить в проект",
    "Element Kind": "Тип элемента",
    "Primary": "Основной",
    "Secondary": "Доп. (контур)",
    "(none available for this topology)": "(недоступно для данной топологии)",
    "Order adjusted {old} → {new} · {hint}": "Порядок скорректирован {old} → {new} · {hint}",
    "Order adjusted {old} → {new}": "Порядок скорректирован {old} → {new}",
    "FIR taps adjusted {old} → {new} · {hint}": "Отводы FIR скорректированы {old} → {new} · {hint}",
    "FIR taps adjusted {old} → {new}": "Отводы FIR скорректированы {old} → {new}",
    "Use N={n}": "Исп. N={n}",
    # ---- AI Copilot & MCP Connector (Settings + MainWindow) ----
    "Help": "Справка",
    "Context Help": "Контекстная справка",
    "AI Copilot": "AI-копилот",
    "AI COPILOT": "AI-КОПИЛОТ",
    "Toggle AI Copilot": "Показать / скрыть AI-копилот",
    "Toggle AI Copilot Sidebar (Ctrl+Shift+A)": "Показать / скрыть панель AI-копилота (Ctrl+Shift+A)",
    "Default Right Sidebar Tab": "Вкладка правой панели по умолчанию",
    "Choose whether the right sidebar opens to Context Help or AI Copilot.": "Выберите, какая вкладка открывается в правой панели при запуске: Контекстная справка или AI-копилот.",
    "AI updated filter · {name}": "AI обновил фильтр · {name}",
    "AI Copilot & MCP Connector": "AI-копилот и MCP-коннектор",
    "AI Projects & Artifacts Folder": "Папка проектов и артефактов AI",
    "Root folder where each AI conversation stores its own sub-folder of synthesized .fbench.json filters, Touchstone .s2p files, SPICE netlists, and reports.": "Корневая папка, в которой каждый диалог AI создаёт подпапку для проектов .fbench.json, файлов Touchstone .s2p, схем SPICE и отчётов.",
    "Browse…": "Обзор…",
    "New…": "Создать…",
    "Auto": "Авто",
    "Ask": "Спрашивать",
    "Deny": "Запретить",
    "Workspace Project Files": "Файлы рабочей папки AI",
    "Creating and saving filter designs, sweeps, Touchstone .s2p, and SPICE files inside your AI workspace folder.": "Создание и сохранение проектов фильтров, расчётов, файлов Touchstone .s2p и SPICE внутри рабочей папки AI.",
    "External Files & Folders": "Внешние файлы и папки",
    "Reading or writing files outside the configured AI workspace folder.": "Чтение или запись файлов за пределами указанной рабочей папки AI.",
    "Local Network & Self-Hosted AI": "Локальная сеть и локальный AI",
    "Calling local or LAN OpenAI-compatible servers (Ollama, LM Studio, vLLM, llama.cpp).": "Подключение к локальным и LAN OpenAI-совместимым серверам (Ollama, LM Studio, vLLM, llama.cpp).",
    "Internet Access (Web Search / Cloud AI)": "Доступ в Интернет (поиск / облачный AI)",
    "Sending prompts to cloud LLM APIs and performing datasheet web search or page fetch.": "Отправка запросов в облачные LLM API и веб-поиск даташитов / загрузка страниц.",
    "Max Agent Tool Steps": "Макс. шагов инструментов AI",
    "Maximum tool calls (synthesize, sweep, optimize, Monte-Carlo, export) per Copilot turn.": "Максимальное число вызовов инструментов (синтез, расчёт, подбор, Монте-Карло, экспорт) за один ход.",
    "Default Reasoning Effort": "Глубина размышлений по умолчанию",
    "Controls thinking depth for reasoning models (also selectable in the Copilot model menu).": "Управляет глубиной рассуждений для thinking-моделей (также выбирается в меню модели в AI-копилоте).",
    "Auto (model default)": "Авто (по умолчанию модели)",
    "None / Off": "Выкл. (без размышлений)",
    "Low": "Низкая",
    "Medium": "Средняя",
    "High": "Высокая",
    "Extra High": "Очень высокая",
    "Max": "Максимум",
    "AI Providers & Models (JSON)": "Провайдеры и модели AI (JSON)",
    "Add any OpenAI-compatible endpoint (Ollama, LM Studio, OpenRouter, OpenAI, DeepSeek, Z.AI) or import JSON. FilterBench does not bundle hosted AI models — add your own provider below.": "Подключите любой OpenAI-совместимый сервер (Ollama, LM Studio, OpenRouter, OpenAI, DeepSeek, Z.AI) или импортируйте JSON. FilterBench не включает встроенные облачные модели — добавьте своего провайдера ниже.",
    "No models added": "Модели не добавлены",
    "Config error: {err}": "Ошибка конфигурации: {err}",
    "+ Add URL / API Key…": "+ Добавить URL / API-ключ…",
    "Import JSON…": "Импорт JSON…",
    "Clear Models": "Очистить модели",
    "Select AI Projects & Artifacts Folder": "Выберите папку проектов и артефактов AI",
    "New AI Workspace Folder": "Новая рабочая папка AI",
    "Folder name to create inside {path}:": "Имя новой подпапки внутри {path}:",
    "Import AI Provider / Models JSON": "Импорт JSON провайдеров / моделей AI",
    "External MCP Harnesses": "Внешние MCP-клиенты (AI-агенты)",
    "One-click install FilterBench's MCP server into OpenCode, Claude Code, Claude Desktop, Codex CLI, Antigravity, Cursor, DeepSeek Harness, or ZCode / Z.ai (13 tools + methodology prompts).": "Установка MCP-сервера FilterBench в один клик для OpenCode, Claude Code, Claude Desktop, Codex CLI, Antigravity, Cursor, DeepSeek Harness и ZCode / Z.ai (13 инструментов и промпты).",
    "Local (stdio)": "Локальный (stdio)",
    "Network (HTTP)": "Сетевой (HTTP)",
    "Copy Server Cmd": "Копировать команду",
    "Requires optional 'mcp' package (pip install \"filterbench[ai]\"). Restart the target AI client after adding.": "Требуется опциональный пакет 'mcp' (pip install \"filterbench[ai]\"). После добавления перезапустите AI-клиент.",
    "Copied HTTP MCP server command to clipboard.": "Команда запуска HTTP MCP-сервера скопирована в буфер.",
    "Remove": "Удалить",
    "Copy": "Копир.",
    "Config error": "Ошибка конфига",
    "Add": "Добавить",
    "Local stdio only": "Только локальный stdio",
    "Connected": "Подключено",
    "Added": "Добавлено",
    "Update available": "Есть обновление",
    "Update": "Обновить",
    "Detected": "Найден",
    "Not configured": "Не настроен",
    "Failed for {name}: {err}": "Ошибка для {name}: {err}",
    "Updated FilterBench MCP in {name} ({path}).": "Обновлён FilterBench MCP в {name} ({path}).",
    "Added FilterBench MCP to {name} ({path}).": "Добавлен FilterBench MCP в {name} ({path}).",
    "Removed FilterBench MCP from {name} ({path}).": "Удалён FilterBench MCP из {name} ({path}).",
    "Copied {name} MCP snippet to clipboard.": "Фрагмент MCP для {name} скопирован в буфер.",
}


# ---------------------------------------------------------------------------
# Russian Context Help (1-to-1 coverage of HELP, HELP_TITLES, CHART_DESC)
# ---------------------------------------------------------------------------

HELP_TITLES_RU: dict[str, str] = {
    "domain": "Домен фильтра",
    "approx": "Семейство аппроксимации",
    "type": "Тип характеристики",
    "order": "Порядок фильтра (N)",
    "asym": "Асимметричный каскад",
    "order_hi": "Порядок звена ФВЧ",
    "cutoff": "Частота среза / нижний край",
    "cutoff2": "Верхний край полосы",
    "rp": "Пульсации в полосе (Rp)",
    "rs": "Затухание в полосе загражд. (Rs)",
    "fstop": "Край полосы заграждения (f_stop)",
    "fs": "Частота дискретизации (f_s)",
    "method": "Преобразование s→z (БИХ)",
    "taps": "Число отводов КИХ (FIR)",
    "window": "Оконная функция FIR",
    "beta": "Параметр Кайзера β",
    "analog_mode": "Аналоговая топология",
    "balanced": "Балансный дифференциальный режим",
    "coupled_l": "Индуктивность связанных контуров",
    "parasitics": "Паразиты SRF / DCR / ESL",
    "discrete_fit": "Подбор дискретных номиналов",
    "seq_zeros": "Оптимизация порядка нулей",
    "lc_transforms": "LC-преобразования схемы",
    "monte_carlo": "Монте-Карло и чувствительность",
    "imatch": "Согласование импедансов (L/Pi/T)",
    "delay_eq": "Фазовый корректор ГВЗ (All-Pass)",
    "bom_variants": "Варианты схемы и BOM",
    "compare": "Сравнение и наложение .s2p",
    "span": "Диапазон частот графика",
    "tf": "Передаточная функция H(s)/H(z)",
    "active_topo": "Архитектура активного звена",
    "notches": "Пользовательские нули передачи",
    "r0": "Сопротивление источника (R_S)",
    "r_load": "Сопротивление нагрузки (R_L)",
    "ql": "Добротность катушек Q_L",
    "qc": "Добротность конденсаторов Q_C",
    "q_const": "Модель потерь (Constant-Q / ESR)",
    "eseries_l": "Ряд E для катушек",
    "eseries_c": "Ряд E для конденсаторов",
    "cap_nf": "Базовая ёмкость активного фильтра",
    "preset": "Группы пресетов",
    "layout": "Макет и панели IDE",
    "theme": "Цветовые темы",
    "bode_view": "Полноэкранные графики Боде",
    "edit_parts": "Редактирование схемы и BOM",
    "project": "Рабочее пространство проекта",
    "logs": "Журнал и синхронизация CLI",
    "batch": "Пакетный CLI и продакшн",
    "export": "Верифицированный SPICE и экспорт",
    "ringing": "Звон фильтра (ИХ)",
    "ai_copilot": "AI-копилот и MCP",
}

HELP_RU: dict[str, str] = {
    "domain": (
        "<b>Домен фильтра</b><br>"
        "• <b>Аналоговый</b>: непрерывный прототип в s-плоскости с синтезом пассивных LC-цепей "
        "или активных каскадов на ОУ и отображением схемы.<br>"
        "• <b>Цифровой БИХ (IIR)</b>: аналоговый прототип, перенесённый в z-плоскость (билинейное "
        "преобразование с преддыскажением, инвариантность ИХ/ПХ или matched-z).<br>"
        "• <b>Цифровой КИХ (FIR)</b>: линейно-фазовый фильтр методом взвешивания окон."
    ),
    "approx": (
        "<b>Семейство аппроксимации</b><br>"
        "• <b>Баттерворт</b>: максимально гладкая АЧХ, −3.01 dB на частоте среза.<br>"
        "• <b>Чебышёв I</b>: равноволновая полоса пропускания (Rp dB), круче спад.<br>"
        "• <b>Чебышёв II</b>: гладкая полоса пропускания, равноволновое заграждение (Rs dB).<br>"
        "• <b>Эллиптический (Кауэр)</b>: максимально крутой переход; нечётные порядки 3..11 "
        "синтезируют точные LC-цепи с резонансными контурами методом Дарлингтона.<br>"
        "• <b>Бессель</b>: максимально плоское групповое время задержки (ГВЗ).<br>"
        "• <b>Гауссов</b>: минимальный выброс переходной характеристики.<br>"
        "• <b>Лежандр</b>: самый крутой монотонный спад без пульсаций."
    ),
    "type": (
        "<b>Тип характеристики</b>: ФНЧ (LP), ФВЧ (HP), Полосовой (BP) "
        "или Режекторный (BS)."
    ),
    "order": (
        "<b>Порядок N</b>: порядок прототипа (1..64), автоматически фильтруется под "
        "допустимые значения активной топологии (например, нечётные N = 3..11 для "
        "пассивных LC Эллиптический / Чебышёв II; для чётных и больших N выберите "
        "«Активный каскад на ОУ»). Включите <b>Авто</b> для расчёта минимального "
        "порядка, удовлетворяющего Rp, Rs и f_stop."
    ),
    "asym": (
        "<b>Асимметричный полосовой фильтр</b>: независимый каскад ФНЧ (порядок N) · ФВЧ "
        "(порядок N_hi) для разной крутизны нижнего и верхнего скатов."
    ),
    "order_hi": (
        "<b>Порядок ФВЧ</b>: порядок ветви верхних частот в асимметричном полосовом каскаде."
    ),
    "cutoff": (
        "<b>Частота среза / нижний край</b>: граничная частота по уровню −3 dB (или −Rp / −Rs). "
        "Выберите единицы SI прямо в поле (<b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "cutoff2": (
        "<b>Верхний край полосы</b>: верхняя граница полосы пропускания или заграждения "
        "(<b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "rp": (
        "<b>Пульсации в полосе Rp (dB)</b>: неравномерность АЧХ в полосе пропускания для "
        "Чебышёв I и Эллиптического фильтра."
    ),
    "rs": (
        "<b>Затухание в полосе заграждения Rs (dB)</b>: уровень подавления для Чебышёв II, "
        "Эллиптического фильтра и автоматического расчёта порядка."
    ),
    "fstop": (
        "<b>Край полосы заграждения</b>: целевая частота подавления при включённом автопорядке "
        "(<b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "fs": (
        "<b>Частота дискретизации f_s</b>: частота выборки цифрового фильтра (Найквист = fs/2; "
        "единицы <b>mHz, Hz, kHz, MHz, GHz</b>)."
    ),
    "method": (
        "<b>Преобразование s→z</b>: bilinear (с преддыскажением, точные края), "
        "impulse-invariant (масштабирование T·h_a(nT)), step-invariant (ZOH) "
        "или matched-z (согласование усиления в пике)."
    ),
    "taps": (
        "<b>Отводы FIR</b>: длина импульсной характеристики (для ФВЧ и режекторных требуется нечётное число)."
    ),
    "window": (
        "<b>Окно FIR</b>: Прямоугольное, Ханна, Хэмминга, Блэкмана или Кайзера."
    ),
    "beta": (
        "<b>Параметр Кайзера β</b>: компромисс между шириной главного лепестка и уровнем боковых."
    ),
    "analog_mode": (
        "<b>Аналоговая топология</b>: выберите пассивную LC-цепь с двусторонним согласованием "
        "(Мин. катушек π или Мин. конд. T), ВЧ полосовые <b>Связанные контуры (Шунт C / Послед. C)</b> "
        "или <b>Равные катушки (Нортон)</b>, однонагруженные LC (Нагрузка / Источник / Ток) "
        "или Активный каскад на ОУ."
    ),
    "balanced": (
        "<b>Балансный (дифференциальный) режим LC</b><br>"
        "Симметрично разделяет каждую последовательную ветвь по <code>Z/2</code> между шинами <b>+</b> и <b>−</b> "
        "(<code>L/2</code>, <code>2·C</code>, <code>R_S/2</code>), а шунтирующие ветви и <code>R_L</code> "
        "включает дифференциально между шинами. Дифференциальные S-параметры "
        "(<code>S_dd21</code>, <code>S_dd11</code>) идентичны, а экспорт SPICE создаёт проверенную балансную схему."
    ),
    "coupled_l": (
        "<b>Параметры связанных резонаторов</b><br>"
        "• <b>Связанные Шунт C</b>: последовательные LC-резонаторы с одинаковыми катушками и шунтирующими K-инверторами на C.<br>"
        "• <b>Связанные Послед. C</b>: параллельные шунтирующие LC-контуры с одинаковыми катушками и последовательными J-инверторами на C.<br>"
        "• <b>Емкостная связь на вх/вых (End Coupled)</b>: добавляет входные/выходные ёмкостные инверторы, позволяя задать "
        "произвольную стандартную индуктивность <b>Катушка L</b> (отключите <b>Авто</b> для ввода L в nH/µH/mH)."
    ),
    "parasitics": (
        "<b>Реальные паразиты (SRF / DCR / ESL)</b><br>"
        "• <b>DCR катушки</b>: омическое сопротивление обмотки на постоянном токе последовательно с каждой L.<br>"
        "• <b>SRF катушки</b>: частота собственного резонанса катушки, моделируется параллельной "
        "межвитковой ёмкостью <code>C_par = 1 / ((2π·SRF)²·L)</code>.<br>"
        "• <b>ESL конденсатора</b>: паразитная последовательная индуктивность выводов (подъём АЧХ на УВЧ)."
    ),
    "discrete_fit": (
        "<b>Подбор дискретных номиналов (Discrete Fit)</b><br>"
        "Фиксирует катушки из стандартного ряда IEC 60063 (E6–E96) и оптимизирует конденсаторы "
        "(непрерывные или дискретного ряда E), восстанавливая плоскостность полосы, S11 и частоты нулей."
    ),
    "seq_zeros": (
        "<b>Порядок нулей передачи (Эллиптический / Чебышёв II)</b><br>"
        "Перебирает все реализуемые перестановки контуров конечных нулей (<code>k!</code> вариантов) "
        "для минимизации разброса номиналов L/C или потерь в полосе при конечной добротности Q."
    ),
    "lc_transforms": (
        "<b>LC-преобразования схемы (Нортон / π↔T / Разделение / Масштаб)</b><br>"
        "Выполняет точные эквивалентные преобразования LC-цепи с сохранением S21 и S11 "
        "(проверка ABCD на каждом шаге) и шаговой отменой/сбросом:<br>"
        "• <b>Преобразование Нортона</b>: масштабирует внутренний импеданс (коэф. витков <code>n</code>).<br>"
        "• <b>Звезда–треугольник (π↔T)</b>: преобразует 3 однородных элемента L или C.<br>"
        "• <b>Разделение элемента</b>: разбивает любую катушку или конденсатор на 2..8 равных частей.<br>"
        "• <b>Масштаб импеданса / частоты</b>: масштабирует схему на множитель <code>k</code>."
    ),
    "monte_carlo": (
        "<b>Монте-Карло и чувствительность элементов</b><br>"
        "Моделирует технологический разброс номиналов (равномерный ±tol или гауссов 3σ=tol) "
        "для пассивных LC-фильтров (огибающие Min–Max / p05–p95) и активных каскадов на ОУ, "
        "а также ранжирует элементы по максимальной чувствительности."
    ),
    "imatch": (
        "<b>Согласование импедансов (L / Pi / T)</b><br>"
        "Синтезирует согласующие цепи ФНЧ и ФВЧ между произвольными <code>R_S</code> и <code>R_L</code> "
        "на частоте <code>f_0</code> с проверкой <code>Q &gt; Q_min</code>, траекторией на диаграмме Смита "
        "и контролем входного импеданса <code>Z_in(f_0)</code>."
    ),
    "delay_eq": (
        "<b>Фазовый корректор ГВЗ (All-Pass)</b><br>"
        "Рассчитывает 1–8 всепропускающих звеньев 2-го порядка для выравнивания группового времени "
        "задержки в заданной полосе <code>[f1, f2]</code> в пределах целевой неравномерности Max RMS %."
    ),
    "bom_variants": (
        "<b>Варианты схемы и BOM (ABCD / Подбор E / LC-трансф.)</b><br>"
        "Переключает активную реализацию между базовым синтезом <b>ABCD</b>, оптимизированными "
        "номиналами <b>Подбор E</b> и преобразованной цепью <b>LC-трансф.</b>. Варианты сохраняются "
        "при изменении Q и паразитов; кнопка <b>Сброс BOM</b> возвращает базовый синтез."
    ),
    "compare": (
        "<b>Сравнение фильтров и наложение Touchstone (.s2p / .s1p)</b><br>"
        "• <b>Сравнить</b>: закрепляет текущую АЧХ/ФЧХ/Смит/ПХ пунктирной эталонной кривой "
        "для наглядного сравнения с другими порядками и топологиями.<br>"
        "• <b>Импорт Touchstone</b>: накладывает измеренные на VNA файлы <code>.s2p</code>/<code>.s1p</code> "
        "с автоматической проверкой пассивности (<code>σ_max(S)</code>) и взаимности."
    ),
    "span": (
        "<b>Диапазон частот графиков</b><br>"
        "При включённом <b>Автодиап.</b> пределы частот подбираются автоматически по полосе фильтра. "
        "Отключите его, чтобы задать точные границы <b>Мин</b> и <b>Макс</b> в единицах SI."
    ),
    "tf": (
        "<b>Передаточная функция H(s) / H(z) и полюсы/нули</b><br>"
        "Отображает коэффициенты полиномов числителя и знаменателя, усиление и полную таблицу "
        "полюсов и нулей (частота, добротность Q, модуль |z|). Кнопка <b>Копир. TF</b> копирует текст."
    ),
    "active_topo": (
        "<b>Архитектура активного звена 2-го порядка</b><br>"
        "Выбор схемотехники биквадов на ОУ: <b>Саллен–Ки / Авто</b>, <b>MFB (инвертирующий)</b>, "
        "<b>Тау–Томас (3 ОУ)</b>, <b>Акерберг–Моссберг (3 ОУ)</b> или <b>SVF (3 ОУ)</b> с независимым "
        "подбором рядов E для резисторов (Ряд R) и конденсаторов (Ряд C)."
    ),
    "notches": (
        "<b>Пользовательские нули передачи (Tx Zeros)</b><br>"
        "Добавляет в активный каскад дополнительные режекторные биквады на указанных частотах "
        "(через запятую, напр. <code>60 Hz, 180 Hz</code>) с заданной добротностью <b>Добр. реж.</b>"
    ),
    "r0": (
        "<b>Сопротивление источника R_S</b>: входной импеданс генератора для пассивных LC-фильтров "
        "(единицы <b>mΩ, Ω, kΩ, MΩ</b> — обычно 50 Ω ВЧ, 75 Ω видео, 600 Ω аудио или кОм). "
        "Когда переключатель <b>= R_S</b> в строке нагрузки включён, R_L автоматически следует за R_S."
    ),
    "r_load": (
        "<b>Сопротивление нагрузки R_L</b>: выходной импеданс двунагруженных пассивных LC-фильтров. "
        "Оставьте переключатель <b>= R_S</b> включённым (по умолчанию), чтобы нагрузка автоматически "
        "повторяла R_S, либо отключите его для точного синтеза неравных нагрузок (<b>R_S ≠ R_L</b>) "
        "во всех классических (Дарлингтон), эллиптических / Чебышёв-II и связанных полосовых LC-схемах."
    ),
    "ql": (
        "<b>Добротность катушек Q_L</b>: учитывает потери в обмотке и сердечнике. "
        "Сглаживает углы АЧХ и поднимает дно режекторных провалов."
    ),
    "qc": (
        "<b>Добротность конденсаторов Q_C</b>: учитывает тангенс угла диэлектрических потерь (tan δ = 1/Q_C)."
    ),
    "q_const": (
        "<b>ВЧ-модель Constant-Q</b>: при включении использует частотно-зависимые R_L(ω)=ωL/Q_L и "
        "G_C(ω)=ωC/Q_C по всему диапазону. Отключите для фиксированного ESR на f_0 (как в AC SPICE)."
    ),
    "eseries_l": (
        "<b>Ряд E для катушек</b>: округляет номиналы индуктивностей к стандартным рядам IEC 60063 "
        "(E6–E96) независимо от конденсаторов."
    ),
    "eseries_c": (
        "<b>Ряд E для конденсаторов</b>: округляет номиналы ёмкостей к стандартным рядам IEC 60063 "
        "(E6–E96) независимо от катушек."
    ),
    "cap_nf": (
        "<b>Базовая ёмкость активного фильтра</b>: опорный конденсатор для расчёта резисторов "
        "в звеньях Саллен–Ки, MFB и режекторных каскадах на ОУ (<b>pF, nF, µF, mF</b>)."
    ),
    "preset": (
        "<b>Группы пресетов</b>: загрузка встроенных ВЧ, активных, IIR и FIR фильтров по категориям. "
        "Нажмите <b>+</b> для сохранения текущей схемы как пользовательского пресета (отмечен ★) "
        "или <b>−</b> (либо <b>Файл → Управление своими пресетами…</b>) для удаления своих пресетов. "
        "Встроенные пресеты защищены и всегда сохраняются."
    ),
    "layout": (
        "<b>Макет и панели IDE</b>: переключение режимов Рядом (Схема | Графики), Стек "
        "(Схема / Графики), только Схема или только Графики. Кнопки левой панели (<b>Ctrl/Cmd+B</b>) "
        "и правой контекстной справки (<b>Shift+F1</b>) скрывают и раскрывают боковые панели."
    ),
    "theme": (
        "<b>Цветовые темы и схемы</b>: переключение между Тёмной, Тёмно-серой, Светлой и "
        "Светло-серой темами, выбор из 8 откалиброванных цветовых схем (включая спокойные "
        "синие и студийные нейтральные тона), а также тонкая настройка цветов акцента и текста "
        "в разделе <b>Настройки → Оформление</b>."
    ),
    "bode_view": (
        "<b>Интерактивные графики, масштаб, закрепление точек и экспорт</b>: переключение "
        "Боде между совмещённым и полноэкранным видами (АЧХ / ФЧХ / ГВЗ), а также переключение "
        "вкладки Время и звон между совмещённым и полноэкранным видами (ПХ / Импульс). Колесо мыши или "
        "<b>− / + / Впис.</b> меняют масштаб, перетаскивание сдвигает график, двойной клик "
        "(или <b>R</b>) сбрасывает вид, <b>клик по кривой</b> закрепляет/снимает измерительную "
        "точку (ПКМ или <b>Esc</b> очищают), <b>Экспорт ▾</b> сохраняет PNG/SVG/CSV или копирует "
        "в буфер, а <b>Открепить</b> выносит графики в отдельное окно."
    ),
    "edit_parts": (
        "<b>Интерактивное редактирование схемы и BOM</b>: кликните по любой катушке, конденсатору, "
        "резистору или каскаду на схеме — либо дважды кликните по строке в таблице BOM — чтобы изменить "
        "номинал, округлить до ряда E или задать Q с мгновенным пересчётом графиков."
    ),
    "project": (
        "<b>Проекты (.fbench.json)</b>: сохранение и загрузка полного состояния рабочей области "
        "(параметры, реальные детали, раскладка, тема, панели и режим Боде) или сброс кнопкой Новый."
    ),
    "logs": (
        "<b>Журнал и команда CLI</b>: фиксирует отчёты синтеза с метками времени, метрики верификации, "
        "правки деталей, результаты Монте-Карло и точную воспроизводимую команду <code>filterbench</code>."
    ),
    "batch": (
        "<b>Пакетный режим CLI и продакшн</b>: запуск FilterBench без GUI для сотен спецификаций через "
        "<code>xargs -P</code> или <code>ProcessPoolExecutor</code> с <code>MPLBACKEND=Agg</code>, "
        "<code>OMP_NUM_THREADS=1</code> и <code>--no-plot-file</code> с проверками ABCD, пассивности, "
        "Монте-Карло и MNA SPICE. Подробнее — <b>Документация → Пакетный режим и CI</b>."
    ),
    "export": (
        "<b>Экспорт SPICE (верифицирован симуляцией)</b><br>"
        "Экспортирует линейную AC SPICE-цепь (.cir) для ngspice/LTspice и проверяет её повторным "
        "разбором во встроенном MNA AC-решателе перед записью. Все файлы из GUI по умолчанию получают "
        "метку даты и времени <code>YYYYMMDD_HHMMSS</code>.<br><br>"
        "<b>Особенности моделей активных каскадов:</b><br>"
        "• Идеальные ОУ моделируются как VCVS (источники E); инвертирующие каскады — пары G+E.<br>"
        "• Пассивные звенья 1-го порядка RC/CR развязаны буферами (E=1).<br>"
        "• Полосовые секции MFB экспортируются как математически эквивалентный 3-ОУ блок Тау–Томас.<br>"
        "• Пассивные LC-цепи включают явные резисторы потерь R_s катушек и ESR конденсаторов."
    ),
    "ringing": (
        "<b>Звон фильтра (Импульсная характеристика)</b><br>"
        "Звон — это затухающий колебательный отклик фильтра <code>h(t)</code> на единичный импульс. "
        "На вкладке <b>Время и звон</b> показаны форма импульса, коридор установления ±2%, "
        "первый выброс звона (% от пика), предзвон линейно-фазовых FIR, частота звона "
        "<code>f_ring</code> и время установления.<br><br>"
        "• <b>Гауссов / 1-й порядок RC</b>: 0% звона (апериодический).<br>"
        "• <b>Бессель</b>: минимальный звон (&lt; 3%), плоское ГВЗ.<br>"
        "• <b>Баттерворт</b>: умеренный звон (~15–20%).<br>"
        "• <b>Чебышёв / Эллиптический</b>: выраженный звон как плата за крутой скат."
    ),
    "ai_copilot": (
        "<b>AI-копилот и MCP-коннектор</b><br>"
        "Откройте вкладку <b>AI-копилот</b> в правой панели (или <code>Ctrl/Cmd+Shift+A</code>), "
        "чтобы проектировать фильтры, запускать свипы, подбор E-рядов (Discrete Fit), анализ "
        "Монте-Карло, согласование импедансов, коррекцию ГВЗ и экспорт Touchstone/SPICE через "
        "любую OpenAI-совместимую модель (Ollama, LM Studio, OpenRouter, OpenAI, DeepSeek, Z.AI).<br><br>"
        "• <b>Свои модели</b>: FilterBench не предоставляет облачный AI — добавьте URL и API-ключ "
        "в <b>Настройки → AI-копилот и MCP-коннектор</b>.<br>"
        "• <b>Внешние MCP-клиенты</b>: подключите OpenCode, Claude Code, Claude Desktop, "
        "Codex CLI, Antigravity или Cursor в один клик через <code>filterbench mcp</code>."
    ),
}

CHART_DESC_RU: dict[str, str] = {
    "bode": (
        "Коэффициент передачи S21 / |H(f)|, обратные потери S11, идеальная кривая и особые точки. "
        "Колесо — масштаб · Перетаскивание — сдвиг · Клик — закрепить точку · Двойной клик — сброс."
    ),
    "smith": (
        "Диаграмма Смита входного коэффициента отражения S11 (нормирована к R0). "
        "Колесо — масштаб · Перетаскивание — сдвиг · Клик — закрепить точку · Двойной клик — сброс."
    ),
    "polar": (
        "Полярная годограмма H(jω): радиус = |H(jω)|, угол = фаза. "
        "Колесо — масштаб · Клик — закрепить точку · Двойной клик — сброс."
    ),
    "pz": (
        "Карта полюсов и нулей в s- или z-плоскости, либо отводы ИХ фильтра FIR. "
        "Колесо — масштаб · Перетаскивание — сдвиг · Клик — закрепить точку · Двойной клик — сброс."
    ),
    "time": (
        "Переходная характеристика и Импульсная характеристика / Звон фильтра. "
        "Колесо — масштаб · Перетаскивание — сдвиг · Клик — закрепить точку · Двойной клик — сброс."
    ),
}

TIPS_HTML_EN = (
    "<b>Tips:</b><br>"
    "• Hover or focus any control to update this panel.<br>"
    "• Click any element on the schematic or double-click a BOM row to tune values live.<br>"
    "• Open <b>Settings</b> (<b>Cmd/Ctrl+,</b>) to customize theme, ringing band &amp; defaults."
)

TIPS_HTML_RU = (
    "<b>Советы:</b><br>"
    "• Наведите курсор или выберите любое поле — справка обновится автоматически.<br>"
    "• Кликните элемент на схеме или строку BOM для мгновенной подстройки номиналов.<br>"
    "• Откройте <b>Настройки</b> (<b>Cmd/Ctrl+,</b>) для выбора языка, темы и точности."
)


# ---------------------------------------------------------------------------
# Russian Integrated Documentation HTML Generators
# ---------------------------------------------------------------------------

def docs_overview_ru() -> str:
    return """
    <h2>Добро пожаловать в FilterBench</h2>
    <p>
      <b>FilterBench</b> — инженерная среда проектирования фильтров с приоритетом верификации,
      охватывающая <b>пассивные LC-цепи</b>, <b>однонагруженные LC-фильтры</b>,
      <b>активные каскады на ОУ</b> и <b>цифровые БИХ/КИХ (IIR / FIR)</b> фильтры.
      Каждая синтезированная схема независимо проверяется расчётом цепочечной матрицы ABCD
      или линейным AC-моделированием (MNA SPICE) до экспорта.
    </p>

    <h2>Современный интерфейс и управление</h2>
    <ul>
      <li><b>Боковые панели IDE</b>: кнопки <b>левой панели</b> (<code>Ctrl/Cmd+B</code>) и
          <b>правой контекстной справки</b> (<code>Shift+F1</code>) скрывают и раскрывают панели.
          Все разделители свободно перетаскиваются мышью.</li>
      <li><b>Настройки (<code>Ctrl/Cmd+,</code>)</b>: откройте меню <b>Настройки</b> или значок
          шестерёнки для выбора <b>языка интерфейса (EN / RU)</b>, темы, макета, опорного
          импеданса <code>R0</code>, точности номиналов (3/4/5 значащих цифр), полосы установления
          звона (1% / 2% / 5%), автосинтеза, автосохранения и меток времени.</li>
      <li><b>Мгновенное переключение EN / RU</b>: переключайте язык интерфейса и справки через
          <b>Настройки → Язык интерфейса</b> без перезапуска. Имена пресетов, единицы SI, ряды E
          (<code>E6</code>–<code>E96</code>), команды CLI и имена файлов остаются на английском.</li>
      <li><b>Темы, 8 цветовых схем и настройка цветов</b>: выбирайте базовую тему (<b>Тёмная</b>,
          <b>Тёмно-серая</b>, <b>Светлая</b>, <b>Светло-серая</b>), одну из 8 откалиброванных цветовых
          схем (включая спокойный стальной синий, мягкий кобальт и монохромный графит) или
          индивидуальные цвета акцента, основного и второстепенного текста в <b>Настройки → Оформление</b>.</li>
      <li><b>Полоса синхронизации и валидация</b>: зелёная — схема синхронизирована, оранжевая —
          параметры изменены (нажмите <code>▶</code> или <code>Ctrl/Cmd+Return</code>), красная —
          подсвечивает некорректное поле и предлагает исправление в один клик.</li>
      <li><b>Отмена/Повтор, Автосохранение и свои пресеты</b>: отмена/повтор правок параметров и
          деталей (<code>Ctrl/Cmd+Z</code> / <code>Shift+Z</code>). При включённом <b>Автосохранении</b>
          изменения автоматически пишутся в уже сохранённый <code>.fbench.json</code>. Кнопки
          <b>+</b> / <b>−</b> рядом со списком пресетов сохраняют и удаляют пользовательские пресеты.</li>
      <li><b>Интерактивная схема, BOM и вкладка H(s)/H(z)</b>: кликните по любому элементу на
          <b>Схеме</b> — либо дважды кликните строку в <b>BOM</b> — для живой правки номинала и Q.
          Во вкладке <b>H(s)/H(z)</b> доступны полиномы передаточной функции и таблица полюсов/нулей.</li>
      <li><b>Интерактивные графики, масштаб, закрепление точек, экспорт и отдельное окно</b>: на всех 5
          вкладках графиков доступны плавное масштабирование (колесо мыши или <code>−</code> / <code>+</code> /
          <code>Впис.</code>), сдвиг перетаскиванием и стрелками, сброс двойным кликом или клавишей <code>R</code>,
          закрепление до 6 измерительных точек кликом по кривой (<code>Сброс точек</code> / ПКМ / <code>Esc</code>),
          контекстное меню <b>Экспорт ▾</b> (PNG, векторный SVG, копирование в буфер, CSV данных и закреплённых точек)
          и кнопка <b>Открепить</b> для выноса графиков на второй монитор. На вкладке <b>Боде</b> нажимайте
          <code>Все</code>, <code>АЧХ</code>, <code>ФЧХ</code> или <code>ГВЗ</code> — а на вкладке
          <b>Время и звон</b> нажимайте <code>Все</code>, <code>ПХ</code> или <code>Импульс</code> —
          для просмотра нужного графика на 100% высоты.</li>
      <li><b>Печатные отчёты PDF и пакетный CLI</b>: нажмите <code>Ctrl/Cmd+P</code> для создания
          многостраничного векторного отчёта PDF строго на выбранном языке интерфейса (RU или EN;
          единицы СИ, ряды E, позиционные обозначения и CLI остаются стандартными), либо откройте
          вкладку <b>Пакетный режим и CI</b> для многопоточного расчёта в продакшне.</li>
      <li><b>Импорт файлов фильтров (<code>.ftr</code> / <code>.tfr</code>)</b>: используйте
          <b>Файл → Импорт файла фильтра (.ftr / .tfr)…</b> (<code>Ctrl/Cmd+Shift+I</code>) либо
          откройте файл напрямую через <b>Открыть проект…</b> для переноса аппроксимации, частот,
          пульсаций, заграждения, R0, Q_L/Q_C и топологии.</li>
      <li><b>AI-копилот и сервер MCP</b>: переключите правую панель в режим <b>AI-копилот</b>
          (<code>Ctrl/Cmd+Shift+A</code>) для интерактивного синтеза, подбора E-рядов, анализа
          Монте-Карло и согласования с вашей OpenAI-совместимой моделью (с выбором глубины
          размышлений, разрешениями доступа и автосжатием контекста), либо подключите
          <code>filterbench mcp</code> к внешним агентам в один клик через <b>Настройки</b>.</li>
    </ul>

    <h2>Горячие клавиши</h2>
    <table>
      <tr><th>Комбинация</th><th>Действие</th></tr>
      <tr><td><code>Ctrl / Cmd + ,</code></td><td>Открыть настройки FilterBench</td></tr>
      <tr><td><code>Ctrl / Cmd + Shift + A</code></td><td>Показать / скрыть панель AI-копилота</td></tr>
      <tr><td><code>Ctrl / Cmd + Z / Shift + Z</code></td><td>Отменить / повторить изменения проекта</td></tr>
      <tr><td><code>Ctrl / Cmd + Return</code></td><td>Синтез и анализ текущих параметров</td></tr>
      <tr><td><code>Ctrl / Cmd + B</code></td><td>Показать / скрыть левую панель параметров</td></tr>
      <tr><td><code>Shift + F1</code></td><td>Показать / скрыть правую контекстную справку</td></tr>
      <tr><td><code>F1</code></td><td>Открыть встроенную документацию</td></tr>
      <tr><td><code>Ctrl / Cmd + P</code></td><td>Экспортировать печатный отчёт PDF</td></tr>
      <tr><td><code>Ctrl / Cmd + Shift + I</code></td><td>Импортировать файл фильтра (<code>.ftr</code> / <code>.tfr</code>)</td></tr>
      <tr><td><code>Ctrl / Cmd + N / O / S</code></td><td>Новый / Открыть / Сохранить проект <code>.fbench.json</code></td></tr>
      <tr><td><code>Ctrl / Cmd + Shift + S</code></td><td>Сохранить проект как…</td></tr>
    </table>
    """


def docs_math_ru() -> str:
    return """
    <h2>Семейства аналоговых аппроксимаций</h2>
    <table>
      <tr><th>Семейство</th><th>Полоса пропускания</th><th>Полоса заграждения</th><th>Область применения</th></tr>
      <tr><td><b>Баттерворт</b></td><td>Максимально гладкая (−3.01 dB на f_c)</td><td>Монотонная 20N dB/дек</td><td>Универсальная плоская АЧХ</td></tr>
      <tr><td><b>Чебышёв I</b></td><td>Равноволновая (Rp dB)</td><td>Монотонная, круче Баттерворта</td><td>Крутой спад без конечных нулей</td></tr>
      <tr><td><b>Чебышёв II</b></td><td>Максимально гладкая</td><td>Равноволновая (Rs dB), конечные нули</td><td>Гладкая полоса + глубокие режекторы</td></tr>
      <tr><td><b>Эллиптический (Кауэр)</b></td><td>Равноволновая (Rp dB)</td><td>Равноволновая (Rs dB), конечные нули</td><td>Максимальная крутизна для порядка N</td></tr>
      <tr><td><b>Бессель</b></td><td>Максимально плоское ГВЗ</td><td>Плавный монотонный спад</td><td>Передача импульсов без искажений</td></tr>
      <tr><td><b>Гауссов</b></td><td>Монотонная гауссова форма</td><td>Плавный монотонный спад</td><td>Нулевой звон и минимальный выброс ПХ</td></tr>
      <tr><td><b>Лежандр</b></td><td>Монотонная</td><td>Самый крутой монотонный спад</td><td>Без пульсаций, круче Баттерворта</td></tr>
    </table>

    <h2>Топологии пассивных LC-фильтров</h2>
    <ul>
      <li><b>Баттерворт и Чебышёв I (все порядки)</b>: двусторонне-согласованные схемы с
          минимальным числом катушек (π) и конденсаторов (T) для ФНЧ, ФВЧ, полосовых и режекторных.
          Для чётных фильтров Чебышёв I точно соблюдается теорема рассогласования на DC (<code>R_L ≠ R_S</code>).</li>
      <li><b>Связанные резонаторы (Полосовой)</b>: точный синтез широкополосных и узкополосных
          полосовых фильтров со связью Шунт C, Послед. C и Равные катушки (Орчард–Темес / ёмкостное
          Т-преобразование Нортона) с одинаковыми индуктивностями. Включите <b>Емкостн. связь вх/вых</b>
          для выбора произвольной стандартной катушки <code>Катушка L</code> (и <b>Поменять крайние LC</b>).</li>
      <li><b>Эллиптический и Чебышёв II (нечётные N = 3..11)</b>: точное алгебраическое выделение
          полюсов Дарлингтона/Фудзисавы с формированием последовательных параллельных LC-контуров (π)
          или шунтирующих последовательных LC-ловушек (T) с точными частотами резонанса нулей.
          Используйте <b>Порядок нулей передачи…</b> для оптимизации порядка контуров.</li>
      <li><b>Балансный (дифференциальный Z/2) режим LC</b>: симметрично разделяет последовательные ветви
          (<code>L/2</code>, <code>2·C</code>, <code>R_S/2</code>) по шинам <b>+</b> и <b>−</b>, а шунты
          и <code>R_L</code> включает дифференциально; <code>S_dd21</code> / <code>S_dd11</code>
          идентичны, экспортируется балансная схема SPICE.</li>
      <li><b>Однонагруженные LC (Нагрузка / Источник / Ток)</b>: разложение в цепную дробь Кауэра-I
          для Баттерворта, нечётных Чебышёв I, Бесселя, Гауссова и Лежандра.</li>
    </ul>

    <h2>Активные каскады на ОУ и асимметричный полосовой фильтр</h2>
    <ul>
      <li><b>Пять верифицированных архитектур биквадов</b>: <b>Саллен–Ки / Авто</b>, <b>MFB (инвертирующий)</b>,
          <b>Тау–Томас (3 ОУ)</b>, <b>Акерберг–Моссберг (3 ОУ)</b> и <b>SVF (3 ОУ)</b> с независимым
          выбором стандартных рядов E для резисторов (<b>Ряд R</b>) и конденсаторов (<b>Ряд C</b>).</li>
      <li><b>Пользовательские нули передачи (Нули пер.)</b>: введите частоты режекции через запятую
          (напр., <code>60 Hz, 180 Hz</code>) и <b>Добр. реж.</b> для каскадирования режекторных звеньев.</li>
      <li><b>Асимметричный полосовой каскад</b>: независимый каскад ФНЧ (порядок <code>N</code>) · ФВЧ
          (порядок <code>N_hi</code>) для разной крутизны нижнего и верхнего скатов.</li>
    </ul>

    <h2>Цифровые фильтры БИХ (IIR) и КИХ (FIR)</h2>
    <ul>
      <li><b>Цифровой IIR</b>: перенос аналогового прототипа в z-плоскость методами <b>билинейного
          преобразования</b> (с преддыскажением), <b>инвариантности ИХ</b>, <b>инвариантности ПХ (ZOH)</b>
          или <b>matched-z</b>.</li>
      <li><b>Цифровой FIR</b>: линейно-фазовые фильтры методом взвешивания окнами Прямоугольное, Ханна,
          Хэмминга, Блэкмана или Кайзера (настраиваемый параметр <code>β</code>). Для ФВЧ и режекторных
          FIR требуется нечётное число отводов.</li>
    </ul>

    <h2>Математические формулы и теоремы реализуемости</h2>
    <ul>
      <li><b>Частотные преобразования</b>: <code>ω_0 = √(ω_1·ω_2)</code>, полоса <code>B = ω_2 − ω_1</code>;
          ПФ <code>s_n = (s² + ω_0²)/(B·s)</code>, РФ <code>s_n = B·s/(s² + ω_0²)</code>.</li>
      <li><b>Цепочечная матрица ABCD и S-параметры</b>: <code>G_T = |S21|² = 4·(R_S/R_L)·|H|²</code>,
          строгий закон пассивности <code>|S11|² + |S21|² ≤ 1 + 1e-9</code> и взаимность <code>S12 = S21</code>.</li>
      <li><b>Неравные порты и теоремы чётности</b>: для чётных Чебышёв I необходимо
          <code>R_L/R_S = (√(1+ε²) + ε)²</code>; Дарлингтон реализует <code>R_S ≠ R_L</code> через
          <code>|S11|² = 1 − η|H|²</code>, <code>η = 4 R_S R_L / (R_S + R_L)²</code>. Чётные
          двунагруженные эллиптические и Чебышёв II LC-цепи без потерь структурно невозможны
          (<code>S21(0) / S21(∞) ∉ {0, 1}</code>).</li>
      <li><b>Однонагруженные пределы (Cauer-I)</b>: режим <code>current</code> — точный J-дуальный
          аналог <code>load</code> (<code>Z_t = R_0·H</code>). Проверенные численные потолки:
          Чебышёв I нечётные <code>N ≤ 33</code>, Бессель <code>N ≤ 21</code> (ядро <code>≤ 26</code>),
          Гауссов <code>N ≤ 19</code>, Лежандр <code>N ≤ 25</code>.</li>
      <li><b>Практичность активных каскадов</b>: звенья упорядочиваются по возрастанию <code>Q</code>
          для максимального запаса по перегрузке ОУ; делители ослабления автоматически масштабируются
          под <code>Rg ≤ 100 kΩ</code> (предупреждение выше <code>200 kΩ</code>).</li>
      <li><b>Цифровое преддыскажение и правила FIR</b>: билинейный метод преддыскивает границы по
          <code>Ω = 2·f_s·tan(π·f/f_s)</code>; импульсно- и ступенчато-инвариантный методы требуют
          всех критических частот строго внутри <code>(0, f_s/2)</code> и используют собственный
          безопасный SOS-секционировщик.</li>
    </ul>
    <p>Полный математический справочник с выводами формул: <code>docs/MATH_REFERENCE.md</code>.</p>
    """


def docs_realworld_ru() -> str:
    return """
    <h2>Учёт реальной добротности Q и паразитов (SRF / DCR / ESL)</h2>
    <ul>
      <li><b>Независимые сопротивления источника R_S и нагрузки R_L</b>: по умолчанию переключатель
        <b>= R_S</b> синхронизирует нагрузку с источником (<code>R_L = R_S</code>). Отключите его (или
        передайте <code>--r-load</code> в CLI), чтобы синтезировать точные двунагруженные LC-фильтры с
        разными портами (<code>R_S ≠ R_L</code>): классические звенья Дарлингтона (Баттерворт, Чебышёв I,
        Бессель, Гаусс, Лежандр), нечётные Эллиптические и Чебышёв II (сдвиг нулей), а также связанные
        полосовые фильтры Шунт-C / Послед.-C с <b>нулевыми потерями рассогласования</b>.</li>
      <li><b>ВЧ-модель Constant-Q (рекомендуется для ВЧ/УКВ)</b>:
        <code>R_L(ω) = ω·L / Q_L</code> и <code>G_C(ω) = ω·C / Q_C</code>.
        Сохраняет постоянную добротность во всём диапазоне частот.</li>
      <li><b>Фиксированный ESR на f_0 (отключено, точно как в SPICE)</b>:
        Вычисляет постоянные паразитные резисторы <code>R_s = ω_0·L / Q_L</code> и
        <code>R_p = Q_C / (ω_0·C)</code> на частоте <code>f_0</code>, строго совпадая с линейным AC SPICE.</li>
      <li><b>Паразиты (SRF / DCR / ESL)</b>: включите <b>Паразиты</b> для учёта омического сопротивления
        обмотки катушек (<b>DCR катуш.</b>), собственного резонанса (<b>SRF катуш.</b>, моделируется
        параллельной ёмкостью <code>C_par = 1/((2π·SRF)²·L)</code>) и индуктивности выводов конденсаторов
        (<b>ESL конд.</b>, подъём АЧХ на УВЧ).</li>
      <li><b>Независимые ряды E для L и C</b>: округляйте катушки (<b>Ряд L</b>) и конденсаторы
        (<b>Ряд C</b>) независимо к рядам IEC 60063 (<code>E6</code>, <code>E12</code>, <code>E24</code>,
        <code>E48</code>, <code>E96</code>) либо оставляйте любой тип <b>Точные (Идеал)</b>.</li>
    </ul>

    <h2>Поэлементная правка и сохраняемые варианты схемы / BOM</h2>
    <p>
      Кликните по любому элементу на <b>Схеме</b> (или дважды кликните строку в таблице <b>BOM</b>),
      чтобы задать точный номинал в единицах SI, округлить к <code>E12</code>/<code>E24</code>/<code>E96</code>,
      изменить индивидуальную или общую добротность <code>Q_L</code>/<code>Q_C</code> либо синхронизировать
      <code>RS</code>/<code>RL</code>.
    </p>
    <ul>
      <li><b>Переключатель вариантов (Схема и BOM)</b>: мгновенно переключайтесь между <b>ABCD</b>
          (базовый синтез), <b>Подбор E</b> (оптимизированные дискретные номиналы) и <b>LC-трансф.</b>
          (результат преобразований Нортона / π↔T / разделения). Варианты сохраняются при изменении Q
          и паразитов; кнопка <b>Сброс BOM</b> (с подтверждением) очищает их.</li>
      <li><b>Таблица BOM и копирование CSV</b>: столбцы <code>Поз.</code>, <code>Элемент</code>,
          <code>Номинал</code>, <code>Q / Потери</code>, <code>Резонанс</code>, <code>Кол-во</code>,
          <code>Идеал</code> и <code>Δ / Статус</code> (% отклонения от идеала). Кнопка <b>Копир. CSV</b>
          копирует таблицу для Excel/Calc.</li>
    </ul>

    <h2>Звон фильтра (Импульсная характеристика)</h2>
    <p>
      <b>Звон фильтра</b> — колебательный отклик <code>h(t)</code> на единичный импульс.
      Крутые переходы в частотной области запасают реактивную энергию вблизи частоты среза, вызывая
      затухающие колебания после основного пика (а в линейно-фазовых FIR также симметричный
      <b>предзвон</b> до пика из-за явления Гиббса):
    </p>
    <ul>
      <li><b>Гауссов / 1-й порядок RC</b>: <code>0%</code> звона (апериодическое затухание).</li>
      <li><b>Бессель</b>: минимальный звон (<code>&lt; 3%</code> первый выброс) и плоское ГВЗ.</li>
      <li><b>Баттерворт</b>: умеренный звон (<code>~15–20%</code>), сбалансированный компромисс.</li>
      <li><b>Чебышёв I / Эллиптический</b>: сильный звон (<code>25–50%+</code>, много периодов) ради высокой избирательности.</li>
      <li><b>Оконный FIR</b>: симметричные предзвон и послезвон; окна Кайзера / Блэкмана сильно снижают боковые выбросы.</li>
    </ul>
    <p>
      Откройте вкладку <b>Время и звон</b> для просмотра коридора установления ±1%/±2%/±5%, величины 1-го выброса,
      маркера предзвона, частоты звона <code>f_ring</code> и времени установления.
    </p>

    <h2>Управление графиками, диапазон частот, сравнение и Touchstone</h2>
    <ul>
      <li><b>Особые точки и курсор</b>: флажок <b>Точки</b> включает аннотации <code>fc</code>, нулей
          <code>fz1..fz3</code>, минимума <code>S11</code>, лучшего КСВ (<code>VSWR</code>), доминирующего
          полюса <code>Q_max</code>, пика ГВЗ, перерегулирования и времени нарастания 10–90%.</li>
      <li><b>Пользовательский диапазон и линейная ось</b>: снимите <b>Автодиап.</b> для ввода точных
          границ <b>Мин</b> / <b>Макс</b> с единицами SI или включите <b>Лин. част.</b> для линейной шкалы.</li>
      <li><b>Сравнение фильтров (Сравнить)</b>: фиксирует текущий фильтр в виде пунктирной эталонной кривой
          на графиках Боде, Смита, полярном и временном для сравнения с другими вариантами.</li>
      <li><b>Наложение измерений Touchstone (<code>.s2p</code> / <code>.s1p</code>)</b>: через
          <b>Файл / Инструменты → Импорт / наложение Touchstone</b> отображает реальные замеры VNA
          поверх расчётных кривых с проверкой пассивности (<code>σ_max(S)</code>) и взаимности.</li>
    </ul>
    """


def docs_tools_ru() -> str:
    return """
    <h2>Интерактивные инженерные инструменты</h2>
    <p>
      Верифицированные модули оптимизации, эквивалентных преобразований и анализа допусков доступны
      через меню <b>Инструменты</b> и кнопки в левой панели.
    </p>

    <h3>1. Подбор дискретных номиналов (Discrete Fit)</h3>
    <p>
      Простое округление катушек и конденсаторов до ряда E часто ухудшает обратные потери S11 и смещает
      нули заграждения. Оптимизатор фиксирует все катушки в стандартном ряду IEC 60063
      (<code>E6</code>–<code>E96</code>) и пересчитывает конденсаторы (непрерывные или дискретные
      <code>E6</code>–<code>E96</code>), восстанавливая плоскостность <code>|ΔS21|</code>,
      согласование <code>|S11|</code> и частоты режекции. Нажмите <b>Применить номиналы в проект</b>,
      чтобы сохранить результат как вариант <b>Подбор E</b> на схеме и в BOM.
    </p>

    <h3>2. LC-преобразования (Нортон / π↔T / Разделение / Масштаб)</h3>
    <p>
      Выполняет точные эквивалентные преобразования любой двусторонне-согласованной LC-цепи с
      автоматической проверкой инвариантности ABCD (<code>max |ΔS21| &lt; 1e-12 dB</code>) и
      шаговой отменой/сбросом:
    </p>
    <ul>
      <li><b>Преобразование Нортона</b>: вводит эквивалентный идеальный трансформатор (коэффициент
          <code>n</code> со стороны нагрузки или источника), поглощаемый соседней парой однородных
          L или C для масштабирования внутреннего импеданса или согласования <code>R_S ≠ R_L</code>.</li>
      <li><b>Звезда–треугольник (<code>π → T</code> и <code>T → π</code>)</b>: преобразует три
          соседних однородных элемента L или C для устранения неудобных номиналов.</li>
      <li><b>Разделение элемента</b>: делит любую последовательную или шунтирующую катушку или
          конденсатор на <code>2..8</code> равных частей (для реализации нестандартных номиналов).</li>
      <li><b>Масштаб импеданса / частоты</b>: масштабирует все элементы в <code>k</code> раз
          (<code>R, L × k; C / k</code> или сдвигает срез и резонансы в <code>k</code> раз).</li>
    </ul>
    <p>
      Нажмите <b>Применить в проект</b> для сохранения результата как варианта <b>LC-трансф.</b>
      на схеме и в BOM.
    </p>

    <h3>3. Оптимизация порядка нулей передачи (Эллиптический / Чебышёв II)</h3>
    <p>
      Для нечётных порядков (<code>N = 3, 5, 7, 9, 11</code>) оценивает все реализуемые <code>k!</code>
      перестановки резонансных контуров нулей и ранжирует их по: <b>Общему разбросу L×C</b>,
      <b>Мин. разбросу катушек L</b>, <b>Мин. разбросу конденсаторов C</b> или
      <b>Мин. потерям на краю полосы (Q)</b>. Выбранный порядок применяется напрямую в проект.
    </p>

    <h3>4. Анализ Монте-Карло и чувствительность элементов</h3>
    <p>
      Выполняет статистическое моделирование разброса допусков (<b>Равномерное ±tol</b> или
      <b>Гауссово 3σ=tol</b>) для <b>пассивных LC-фильтров</b> (огибающие Min–Max и p05–p95, таблица
      контрольных частот) и <b>активных звеньев на ОУ</b> (гистограмма выхода годных по <code>f_0</code> /
      <code>Q</code>). Вкладка <b>Чувствительность элементов</b> ранжирует детали по влиянию
      <code>dB / +1%</code> или нормированной чувствительности Боде <code>∂(ln y)/∂(ln x)</code>.
    </p>

    <h3>5. Согласование импедансов (L / Pi / T)</h3>
    <p>
      Синтезирует согласующие цепи ФНЧ и ФВЧ типов <b>L</b>, <b>П (Pi)</b> и <b>Т (T)</b> между
      заданными <code>R_S</code> и <code>R_L</code> на частоте <code>f_0</code>, контролирует условие
      <code>Q &gt; Q_min</code> для П/Т-звеньев, строит траекторию согласования на диаграмме Смита
      и проверяет <code>Z_in(f_0) = R_S</code>.
    </p>

    <h3>6. Фазовый корректор ГВЗ (All-Pass)</h3>
    <p>
      Проектирует каскад из 1–8 всепропускающих звеньев 2-го порядка в заданной полосе
      <code>[f1, f2]</code> для выравнивания группового времени задержки в пределах целевого
      <b>Макс. RMS %</b>, выводя графики ГВЗ до/после и параметры каждого звена (<code>f_0</code>,
      <code>Q</code>, доля ГВЗ).
    </p>
    """


def docs_cli_exports_ru() -> str:
    return """
    <h2>Все 7 подкоманд CLI и коды возврата</h2>
    <table>
      <tr><th>Подкоманда</th><th>Назначение</th><th>Ключевые флаги</th></tr>
      <tr><td><code>filterbench design</code></td><td>Аналоговые прототипы, пассивные LC, ST, связанные, активные ОУ</td><td><code>--lc</code>, <code>--r0</code>, <code>--r-load</code>, <code>--st</code>, <code>--lc-coupled</code>, <code>--lc-balanced</code>, <code>--lc-q</code>, <code>--lc-dcr/srf/esl</code>, <code>--lc-fit</code>, <code>--lc-norton/split/pi-to-t</code>, <code>--lc-mc</code>, <code>--components</code>, <code>--spice</code>, <code>--lc-s2p</code></td></tr>
      <tr><td><code>filterbench iir</code></td><td>Цифровые IIR (s-в-z преобразования)</td><td><code>--fs</code>, <code>--method {bilinear, impulse-invariant, step-invariant, matched-z}</code>, <code>--asym</code>, <code>--csv</code></td></tr>
      <tr><td><code>filterbench fir</code></td><td>Линейно-фазовые оконные FIR</td><td><code>--taps</code>, <code>--fs</code>, <code>--window</code>, <code>--beta</code> (только Kaiser), <code>--no-scale</code></td></tr>
      <tr><td><code>filterbench match</code></td><td>Согласование импедансов L / Pi / T</td><td><code>--rs</code>, <code>--rl</code>, <code>--f0</code>, <code>--topology {l,pi,t}</code>, <code>--q</code> / <code>--rv</code>, <code>--highpass</code>, <code>--smith</code></td></tr>
      <tr><td><code>filterbench s2p</code></td><td>Инспекция и интерполяция Touchstone v1</td><td><code>FILE</code>, <code>--at F1,F2,...</code></td></tr>
      <tr><td><code>filterbench allpass</code></td><td>Всепропускающие звенья корректора ГВЗ</td><td><code>--f0</code>, <code>--order {1,2}</code>, <code>--q</code> / <code>--delay</code></td></tr>
      <tr><td><code>filterbench gui</code></td><td>Запуск настольного интерфейса PySide6</td><td>—</td></tr>
      <tr><td><code>filterbench mcp</code></td><td>Консольный MCP-сервер (13 инструментов) и установщик клиентов</td><td><code>--transport</code>, <code>--port</code>, <code>--status</code>, <code>--install</code>, <code>--remove</code></td></tr>
    </table>
    <p>
      <b>Единый порядок обработки LC:</b> синтез / <code>--lc-coupled</code> → порядок нулей →
      преобразования (<code>split</code> / <code>norton</code> / <code>pi-to-t</code> / <code>t-to-pi</code>) →
      <code>--lc-balanced</code> → <code>Q_L/Q_C</code> и паразиты → ряды E / <code>--lc-fit</code> →
      Монте-Карло → экспорт <code>.s2p</code> / <code>.cir</code>. Код возврата <code>0</code> — все проверки
      пройдены; <code>2</code> — ошибка параметров, несовместимых флагов или теоремный отказ.
      Полная спецификация: <code>docs/CLI_REFERENCE.md</code>.
    </p>

    <h2>Эквивалентные команды CLI</h2>
    <p>
      Каждый расчёт автоматически записывает точную воспроизводимую команду <code>filterbench</code>
      во вкладку <b>Журнал</b>:
    </p>
<pre># 7-order 58 MHz RF Elliptic LC ladder with finite Q_L, Q_C &amp; parasitics
filterbench design --approx elliptic --type lowpass --order 7 \
  --cutoff 58e6 --rp 0.08 --rs 50 --lc --r0 50 \
  --lc-q 130 --lc-q-cap 300 --lc-q-const --lc-srf 500e6 --lc-esl 0.5e-9 \
  --lc-s2p ellip7.s2p --lc-spice ellip7.cir

# Unequal-port (50 -> 200 ohm) Coupled Shunt-C RF bandpass + Balanced Equal-L + Discrete Fit
filterbench design --approx chebyshev1 --type bandpass --order 3 \
  --cutoff 140e6 --cutoff2 150e6 --rp 0.1 --lc --r0 50 --r-load 200 \
  --lc-coupled shunt-c --lc-q 180 --lc-q-const --no-plot-file
filterbench design --approx butterworth --type bandpass --order 3 \
  --cutoff 9.7e6 --cutoff2 11.7e6 --lc --r0 50 \
  --lc-coupled equal-l --lc-balanced --lc-fit --lc-eseries-l E24 --lc-s2p bp_eq_l.s2p --no-plot-file

# Singly-terminated open-current-source Chebyshev-I N=5 LPF (1 MHz)
filterbench design --approx chebyshev1 --type lowpass --order 5 \
  --cutoff 1e6 --rp 0.5 --lc --st current --r0 50 --no-plot-file

# Active op-amp cascade (Tow-Thomas + user notch + E24/E12 + verified SPICE)
filterbench design --approx chebyshev2 --type bandpass --asym \
  --order 3 --order-hi 5 --cutoff 1000 --cutoff2 3000 --rs 40 \
  --components --active-topo tow_thomas --active-eseries-r E24 --active-eseries-c E12 \
  --notch-hz 60,180 --notch-q 8 --spice active_3x5.cir

# Digital IIR &amp; FIR, Impedance Match, Touchstone Inspect &amp; All-Pass
filterbench iir --approx elliptic --type lowpass --order 5 --cutoff 8000 --fs 48000 --rp 0.3 --rs 60
filterbench fir --type bandpass --taps 99 --cutoff 3000 --cutoff2 9000 --fs 48000 --window kaiser --beta 6.5
filterbench match --rs 50 --rl 200 --f0 145e6 --topology pi --q 5
filterbench s2p ellip7.s2p --at 10e6,58e6,70.57e6
filterbench allpass --f0 1000 --order 2 --delay 0.001</pre>

    <h2>Экспорт SPICE и особенности моделей</h2>
    <ul>
      <li>Активные SPICE-файлы (<code>.cir</code>) повторно парсятся и проверяются встроенным AC MNA-решателем на 4 001 точке.</li>
      <li>Идеальные ОУ экспортируются как VCVS (источники <code>E</code>); инвертирующие каскады — пары <code>G+E</code>.</li>
      <li>Пассивные звенья 1-го порядка RC/CR изолируются буферами с единичным усилением (<code>E=1</code>).</li>
      <li>Полосовые звенья MFB экспортируются в виде эквивалентной схемы <b>Тау–Томас</b> на 3 ОУ.</li>
      <li>Пассивные LC-файлы SPICE содержат явные резисторы потерь катушек <code>R_s</code> и ESR конденсаторов.</li>
    </ul>

    <h2>Поддерживаемые форматы экспорта</h2>
    <p>
      Все файлы из GUI по умолчанию получают в имени дату и время (<code>_YYYYMMDD_HHMMSS</code>)
      для <code>.pdf</code>, <code>.cir</code>, <code>.s2p</code>, <code>.csv</code>,
      <code>.svg</code>, <code>.png</code>, <code>.fbench.json</code> и <code>.txt</code>,
      чтобы новые итерации не перезаписывали предыдущие результаты, а последняя выбранная папка
      экспорта запоминается автоматически.
    </p>
    <ul>
      <li><b>Печатный векторный PDF (<code>.pdf</code>)</b>: многостраничный отчёт строго на активном языке интерфейса (RU или EN) с параметрами, векторной схемой, таблицей BOM, графиками Боде, Смита, полярным, P-Z/отводами, временной областью и журналом.</li>
      <li><b>Импорт файлов фильтров (<code>.ftr</code> / <code>.tfr</code>)</b>: импорт текстовых спецификаций фильтров (аппроксимация, частоты ФНЧ/ФВЧ/ПФ/РФ, пульсации, заграждение, импеданс R0, Q_L/Q_C, топология) через <b>Файл → Импорт файла фильтра (.ftr / .tfr)…</b> или <b>Открыть проект…</b>.</li>
      <li><b>Touchstone <code>.s2p</code></b>: стандарт IEEE/EIA Touchstone v1 (Hz, S, RI) для VNA / ADS / Qucs / scikit-rf.</li>
      <li><b>CSV / SVG / PNG / <code>.fbench.json</code></b>: таблицы АЧХ, векторные схемы и файлы проектов.</li>
    </ul>

    <h2>AI-копилот и сервер MCP (<code>filterbench mcp</code>)</h2>
    <p>
      FilterBench включает встроенную панель <b>AI-копилота</b> (правая панель / <code>Ctrl/Cmd+Shift+A</code>)
      и консольный сервер <b>Model Context Protocol (MCP)</b> для OpenCode, Claude Code, Claude Desktop,
      Codex CLI, Antigravity и Cursor. Доступны 13 инструментов (<code>fb_design_analog</code>,
      <code>fb_design_digital</code>, <code>fb_analyze_sweep</code>, <code>fb_time_and_ringing</code>,
      <code>fb_discrete_fit</code>, <code>fb_monte_carlo</code>, <code>fb_sequence_zeros</code>,
      <code>fb_impedance_match</code>, <code>fb_delay_equalizer</code>, <code>fb_export_artifact</code> и др.),
      ресурсы методологии и 6 рабочих промптов.
    </p>
<pre># Установка опционального пакета MCP и проверка подключённых клиентов
pip install "filterbench[ai]"
filterbench mcp --status
filterbench mcp --install claude_code

# Запуск сетевого HTTP MCP-сервера (порт по умолчанию 8766)
filterbench mcp --transport streamable-http --host 127.0.0.1 --port 8766</pre>
    """


def docs_batch_production_ru() -> str:
    return """
    <h2>Пакетный CLI и архитектура для продакшна</h2>
    <p>
      Ядро синтеза FilterBench, проверка ABCD, MNA-симулятор SPICE, чтение/запись Touchstone,
      анализ Монте-Карло и генерация PDF работают полностью <b>в консольном режиме без PySide6</b>.
      Полные шаблоны для bash, Python и GitHub Actions CI находятся в файле
      <code>docs/BATCH_AND_PRODUCTION.md</code>.
    </p>

    <h2>1. Настройка безголового запуска и производительности</h2>
<pre># Minimal production install (no GUI extras required)
pip install filterbench

# Headless non-interactive backend + single-threaded BLAS per worker
export MPLBACKEND=Agg
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1</pre>
    <div class="callout">
      <b>Совет по скорости:</b> в пакетном режиме CLI всегда передавайте <code>--no-plot-file</code>,
      если картинки PNG не нужны. Синтез + верификация ABCD занимают <b>2–15 ms на фильтр</b>
      (включая эллиптические LC 7–11 порядка) и линейно масштабируются по ядрам CPU.
    </div>

    <h2>2. Параллельный конвейер Shell (CSV + <code>xargs -P</code>)</h2>
<pre>tail -n +2 specs.csv | MPLBACKEND=Agg OMP_NUM_THREADS=1 xargs -P 8 -I {} bash -c '
  IFS="," read -r id approx ftype order fc f2 rp rs r0 ql qc eser &lt;&lt;&lt; "$1"
  args=(design --approx "$approx" --type "$ftype" --order "$order"
        --cutoff "$fc" --rp "$rp" --rs "$rs" --lc --r0 "$r0"
        --lc-s2p "out/${id}.s2p" --lc-spice "out/${id}.cir"
        --csv "out/${id}.csv" --no-plot-file)
  [[ -n "$f2" ]]   &amp;&amp; args+=(--cutoff2 "$f2")
  [[ -n "$ql" ]]   &amp;&amp; args+=(--lc-q "$ql" --lc-q-const)
  [[ -n "$qc" ]]   &amp;&amp; args+=(--lc-q-cap "$qc")
  [[ -n "$eser" ]] &amp;&amp; args+=(--lc-eseries "$eser")
  filterbench "${args[@]}" &gt; "out/${id}.log" 2&gt;&amp;1 || exit 1
' _ {}</pre>

    <h2>3. Пакетный запуск из Python (<code>ProcessPoolExecutor</code>)</h2>
    <p>
      Для расчёта сотен и тысяч вариантов фильтров, подбора BOM или пакетной генерации PDF
      вызывайте Python API FilterBench напрямую через <code>concurrent.futures.ProcessPoolExecutor</code>:
    </p>
<pre>from concurrent.futures import ProcessPoolExecutor
import numpy as np
from filterbench.lc_elliptic import stopband_lc_ladder
from filterbench.lc import with_component_q, ladder_s_params
from filterbench.eseries import round_ladder
from filterbench.montecarlo import monte_carlo_gt
from filterbench.exports import write_touchstone_s2p, write_spice_netlist

def run_job(job):
    lad = stopband_lc_ladder(job["order"], job["approx"], job["ftype"],
                             job["r0"], job["fc"], job["rp"], job["rs"])
    lad_s, rep = round_ladder(lad, series_l="E24", series_c="E24")
    lad_q = with_component_q(lad_s, q_coil=job["ql"], q_cap=job["qc"], freq_dependent=True)
    f = np.geomspace(job["fc"] / 12, job["fc"] * 10, 1400)
    s11, s21 = ladder_s_params(lad_q, f)
    assert np.max(np.abs(s11)**2 + np.abs(s21)**2) &lt;= 1.0 + 1e-9
    mc = monte_carlo_gt(lad_q, np.array([0.8*job["fc"], job["fc"], 1.5*job["fc"]]),
                        tol_pct=2.0, n=1000, seed=42)
    write_touchstone_s2p(lad_q, f, f"out/{job['id']}.s2p")
    write_spice_netlist(lad_q, f"out/{job['id']}.cir")
    return {"id": job["id"], "max_delta_pct": rep.max_abs_deviation_pct}

with ProcessPoolExecutor() as pool:
    manifest = list(pool.map(run_job, jobs))</pre>

    <h2>4. Контроль качества в продакшне (Quality Gates)</h2>
    <table>
      <tr><th>Контроль</th><th>API / Флаг CLI</th><th>Целевой порог</th></tr>
      <tr><td><b>Точность пассивной LC</b></td><td>Проверка ABCD (<code>verify_butterworth</code> / <code>verify_chebyshev</code> / <code>verify_band</code>)</td><td>&lt; 1e-10 dB (идеал)</td></tr>
      <tr><td><b>Инвариант пассивности</b></td><td><code>max(|S11|² + |S21|²)</code> по всему диапазону</td><td>≤ 1.0 + 1e-9</td></tr>
      <tr><td><b>Проверка активного SPICE</b></td><td><code>write_active_spice(..., n_grid=4001)</code> / <code>--spice</code></td><td>≤ 1e-10 (жёсткий отказ)</td></tr>
      <tr><td><b>Допуски и воспроизводимость</b></td><td><code>--lc-mc 2000 --lc-mc-tol 2 --lc-seed 42</code> + файлы <code>.fbench.json</code> в Git</td><td>Воспроизводимый CI</td></tr>
    </table>
    """


def docs_architecture_ru() -> str:
    return """
    <h2>Слоистая архитектура FilterBench</h2>
    <p>
      Весь расчётный стек FilterBench (математическое ядро, синтез LC/ОУ/IIR/FIR, анализ ABCD,
      MNA-симулятор SPICE, Touchstone, Монте-Карло, векторные схемы и отчёты PDF) не зависит от
      GUI и опирается только на <code>numpy</code>, <code>scipy</code> и <code>matplotlib</code>.
      Настольный интерфейс PySide6 строго изолирован в пакете <code>src/filterbench/ui/</code>.
    </p>
    <table>
      <tr><th>Слой</th><th>Модули (<code>src/filterbench/</code>)</th><th>Назначение</th></tr>
      <tr><td><b>1. Математическое ядро</b></td><td><code>core/spec.py</code>, <code>prototype.py</code>, <code>gaussian_lp.py</code>, <code>legendre_lp.py</code>, <code>response.py</code>, <code>tf.py</code>, <code>timedomain.py</code>, <code>autoorder.py</code></td><td>7 семейств прототипов, частотные преобразования, полиномы H(s)/H(z), шаг/импульс и звон, авто-порядок</td></tr>
      <tr><td><b>2. Синтез цепей и DSP</b></td><td><code>lc.py</code>, <code>lc_chebyshev.py</code>, <code>lc_elliptic.py</code>, <code>lc_band.py</code>, <code>lc_coupled.py</code>, <code>singly_terminated.py</code>, <code>topology.py</code>, <code>active_cascade.py</code>, <code>digital.py</code>, <code>matching.py</code>, <code>allpass.py</code>, <code>smith.py</code></td><td>Двунагруженные, однонагруженные и связанные LC-цепи, 5 активных биквадов, IIR/FIR, L/Pi/T согласование, корректоры ГВЗ</td></tr>
      <tr><td><b>3. Реальные цепи и допуски</b></td><td><code>lc_transforms.py</code>, <code>lc_tuning.py</code>, <code>eseries.py</code>, <code>montecarlo.py</code></td><td>Нортон, π↔T, разделение, масштаб, порядок нулей, Discrete Fit, ряды E6–E96, чувствительность и Монте-Карло</td></tr>
      <tr><td><b>4. Верификация и I/O</b></td><td><code>spice_sim.py</code>, <code>exports.py</code>, <code>schematic.py</code>, <code>plotting.py</code>, <code>pdf_report.py</code>, <code>project.py</code>, <code>ftr_import.py</code>, <code>presets.py</code>, <code>settings.py</code>, <code>runtime.py</code></td><td>AC MNA SPICE-решатель, Touchstone v1, UI-независимая схема IR + SVG, PDF EN/RU, 34 пресета, портативный запуск</td></tr>
      <tr><td><b>5. Интерфейсы</b></td><td><code>cli.py</code> и <code>ui/</code> (<code>main_window.py</code>, <code>plot_canvas.py</code>, <code>schematic_widget.py</code>, <code>tools_dialogs.py</code>, <code>docs_dialog.py</code>, <code>i18n.py</code>, <code>theme.py</code>)</td><td>Консоль из 7 подкоманд и настольная IDE-среда (4 темы, EN/RU, варианты схем, сравнение)</td></tr>
    </table>

    <h2>6-уровневая методика доказательства и верификации</h2>
    <p>
      Каждое обновление в FilterBench подтверждается независимыми физическими и математическими
      оракулами, а не только самопроверкой кода:
    </p>
    <ul>
      <li><b>Уровень 1 — Покрытие ветвей</b>: аудит исполняемых путей через Python 3.12 <code>sys.monitoring</code> для выявления мёртвых веток и обходных возвратов.</li>
      <li><b>Уровень 2 — Комбинаторная матрица CLI</b>: перекрёстная проверка флагов (<code>--lc-coupled</code>, <code>--lc-balanced</code>, <code>Q</code>/паразиты, <code>--lc-fit</code>, преобразования, экспорты) без <code>RuntimeWarning</code> и утечек <code>nan/inf</code>.</li>
      <li><b>Уровень 3 — Независимые оракулы</b>: пассивные LC — ABCD (<code>&lt; 1e-10 dB</code>), MNA SPICE (<code>&lt; 1e-9 dB</code>) и пассивность <code>|S11|²+|S21|² ≤ 1+1e-9</code>; активные — 3-этапная проверка + MNA SPICE с диска (<code>≤ 1e-10</code>); цифровые IIR/FIR — SciPy / точная инвариантность ИХ и ПХ (<code>&lt; 1e-12</code>); matching и all-pass — <code>&lt; 1e-10</code>; обязательные tamper-тесты (+1% искажение элемента должно вызывать отказ).</li>
      <li><b>Уровень 4 — Граничный фаззинг</b>: отказ с кодом <code>rc = 2</code> на <code>NaN/inf</code>, отрицательных параметрах, сиротских и несовместимых флагах, крайних масштабах (Hz–GHz) и Float64 ULP-дрейфе <code>R_S ≈ R_L</code>.</li>
      <li><b>Уровень 5 — Паритет CLI ↔ GUI</b>: автоматический прогон всех 34 встроенных пресетов и сложных состояний GUI с проверкой изоляции состояния и запуска сгенерированных команд CLI (<code>rc = 0</code>).</li>
      <li><b>Уровень 6 — Локализация EN/RU и графика</b>: автоматический сканер утечек английских строк по всем 34 пресетам и 5 активным топологиям (заголовки/подзаголовки/блоки схемы, SVG, BOM, баннеры, TF, графики, журнал и PDF), плюс проверка рендера Qt в режиме <code>QT_QPA_PLATFORM=offscreen</code>.</li>
    </ul>

    <h2>Комплект документации репозитория (<code>docs/</code>)</h2>
    <table>
      <tr><th>Файл</th><th>Содержание</th></tr>
      <tr><td><code>docs/README.md</code></td><td>Индекс всего комплекта документации и порядок чтения по ролям</td></tr>
      <tr><td><code>docs/ARCHITECTURE.md</code></td><td>Слоистая архитектура, диаграммы конвейеров, модели данных и упаковка</td></tr>
      <tr><td><code>docs/MODULES_REFERENCE.md</code></td><td>Полный справочник всех модулей <code>core/</code>, <code>filterbench/</code>, <code>ui/</code> и тестов</td></tr>
      <tr><td><code>docs/MATH_REFERENCE.md</code></td><td>Все формулы, соглашения о нормировке и теоремы реализуемости</td></tr>
      <tr><td><code>docs/CLI_REFERENCE.md</code></td><td>Полный справочник всех 7 подкоманд, флагов, ограничений и рецептов</td></tr>
      <tr><td><code>docs/VALIDATION_AND_PROOF.md</code></td><td>6-уровневая методика доказательства корректности и пороги приёмки</td></tr>
      <tr><td><code>docs/BATCH_AND_PRODUCTION.md</code></td><td>Пакетный CLI, многопоточный Python <code>ProcessPoolExecutor</code> и CI</td></tr>
      <tr><td><code>docs/ROADMAP.md</code></td><td>Стратегическая дорожная карта (<code>v0.2</code> → <code>v1.0</code>): этапы развития FilterBench и план A → B → C</td></tr>
      <tr><td><code>AGENTS.md</code></td><td>Регламент внесения правок, обновлений и проверки для агентов и разработчиков</td></tr>
    </table>
    """
