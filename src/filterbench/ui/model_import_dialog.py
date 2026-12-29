"""General-purpose Add AI Provider / Model dialog (URL + API key or JSON import) for FilterBench."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..ai.config import (
    PROVIDER_PRESETS,
    ProviderPreset,
    default_opencode_config_paths,
    fetch_openai_models,
    import_models_json,
    upsert_provider_models_in_config,
)
from ..ai.context import format_context_limit
from .controls import CleanComboBox
from .theme import DARK_PALETTE, build_qss

_STRINGS: dict[str, dict[str, str]] = {
    "en": {
        "title": "Add AI Provider / Model",
        "subtitle": (
            "Connect any local or cloud OpenAI-compatible API using its base URL "
            "and optional API key, or import an existing JSON config file."
        ),
        "lbl_preset": "Provider Preset",
        "btn_import_file": "Import JSON File…",
        "lbl_name": "Provider Name",
        "ph_name": "e.g. Local Ollama, DeepSeek, My Server",
        "lbl_url": "Base URL",
        "ph_url": "http://127.0.0.1:11434/v1 or https://api.deepseek.com/v1",
        "lbl_key": "API Key",
        "ph_key": "Optional for local servers · supports {env:VAR}",
        "btn_show": "Show",
        "btn_hide": "Hide",
        "lbl_model": "Model ID",
        "ph_model": "e.g. qwen2.5-coder:14b, deepseek-chat, glm-4.7",
        "btn_fetch": "Fetch Models",
        "btn_fetching": "Fetching…",
        "lbl_discovered": "Discovered models (check one or more to add):",
        "lbl_display": "Display Name (optional)",
        "ph_display": "Friendly label in model picker",
        "lbl_context": "Context [tokens]",
        "lbl_output": "Max Output",
        "chk_default": "Set as active default model",
        "st_fetching": "Connecting to {url}/models…",
        "st_fetched": "✓ Found {n} model(s) — select below or edit Model ID",
        "st_fetched_empty": "Connected, but server returned no models — enter Model ID manually",
        "st_fetch_err": "⚠ {err} — you can still enter Model ID manually",
        "st_imported": "✓ Imported {n} model(s) from {name}",
        "err_generic": "⚠ {err}",
        "dlg_pick_json": "Import AI Models JSON (OpenCode or URL/API-key JSON)",
        "btn_cancel": "Cancel",
        "btn_add": "Add Model",
        "btn_add_n": "Add {n} Models",
    },
    "ru": {
        "title": "Добавить провайдера / модель ИИ",
        "subtitle": (
            "Подключите любой локальный или облачный OpenAI-совместимый API по "
            "URL и ключу (необязательно для локальных) или импортируйте JSON-файл."
        ),
        "lbl_preset": "Шаблон провайдера",
        "btn_import_file": "Импорт JSON-файла…",
        "lbl_name": "Название провайдера",
        "ph_name": "напр. Local Ollama, DeepSeek, Мой сервер",
        "lbl_url": "Базовый URL",
        "ph_url": "http://127.0.0.1:11434/v1 или https://api.deepseek.com/v1",
        "lbl_key": "API-ключ",
        "ph_key": "Необязателен для локальных · поддерживает {env:VAR}",
        "btn_show": "Показать",
        "btn_hide": "Скрыть",
        "lbl_model": "ID модели",
        "ph_model": "напр. qwen2.5-coder:14b, deepseek-chat, glm-4.7",
        "btn_fetch": "Получить модели",
        "btn_fetching": "Запрос…",
        "lbl_discovered": "Найденные модели (отметьте одну или несколько):",
        "lbl_display": "Отображаемое имя (опц.)",
        "ph_display": "Имя в списке моделей",
        "lbl_context": "Контекст [токены]",
        "lbl_output": "Макс. вывод",
        "chk_default": "Сделать активной моделью по умолчанию",
        "st_fetching": "Подключение к {url}/models…",
        "st_fetched": "✓ Найдено моделей: {n} — выберите ниже или введите ID вручную",
        "st_fetched_empty": "Сервер ответил, но список моделей пуст — введите ID вручную",
        "st_fetch_err": "⚠ {err} — вы всё равно можете ввести ID модели вручную",
        "st_imported": "✓ Импортировано моделей: {n} из {name}",
        "err_generic": "⚠ {err}",
        "dlg_pick_json": "Импорт JSON моделей ИИ (OpenCode или URL/API-ключ)",
        "btn_cancel": "Отмена",
        "btn_add": "Добавить модель",
        "btn_add_n": "Добавить моделей: {n}",
    },
}


class _ModelFetchWorker(QThread):
    fetched = Signal(list)
    failed = Signal(str)

    def __init__(
        self, base_url: str, api_key: str, parent: QWidget | None = None
    ) -> None:
        super().__init__(parent)
        self._base_url = base_url
        self._api_key = api_key

    def run(self) -> None:
        try:
            models = fetch_openai_models(self._base_url, self._api_key, timeout_s=8.0)
        except Exception as exc:  # noqa: BLE001
            self.failed.emit(str(exc))
            return
        self.fetched.emit(models)


class AddModelProviderDialog(QDialog):
    """Modal dialog to add any OpenAI-compatible provider/model via URL + API key."""

    def __init__(
        self,
        existing_config_json: str,
        *,
        palette: dict[str, Any] | None = None,
        lang: str = "en",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._existing_json = str(existing_config_json or "")
        self._pal = palette or DARK_PALETTE
        self._lang = lang if lang in _STRINGS else "en"
        self._presets_by_id: dict[str, ProviderPreset] = {p.id: p for p in PROVIDER_PRESETS}
        self._fetch_worker: _ModelFetchWorker | None = None
        self._fetched_records: dict[str, dict[str, Any]] = {}

        self.result_config_json: str = ""
        self.result_primary_model: str = ""
        self.result_imported_count: int = 0
        self.set_default_checked: bool = True

        self.setObjectName("SettingsDialog")
        self.setModal(True)
        self.setMinimumSize(550, 505)
        self.resize(600, 530)
        self.setWindowTitle(self._tr("title"))

        self._build_ui()
        self.setStyleSheet(build_qss(self._pal))
        self._apply_preset("custom")

    def _tr(self, key: str) -> str:
        return _STRINGS.get(self._lang, _STRINGS["en"]).get(
            key, _STRINGS["en"].get(key, key)
        )

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 14)
        root.setSpacing(10)

        lbl_sub = QLabel(self._tr("subtitle"), self)
        lbl_sub.setObjectName("SettingsDesc")
        lbl_sub.setWordWrap(True)
        root.addWidget(lbl_sub)

        top_row = QHBoxLayout()
        top_row.setSpacing(8)
        lbl_pre = QLabel(self._tr("lbl_preset"), self)
        lbl_pre.setObjectName("SettingsTitle")
        top_row.addWidget(lbl_pre)

        self.cb_preset = CleanComboBox(self)
        self.cb_preset.setFixedHeight(28)
        for p in PROVIDER_PRESETS:
            self.cb_preset.addItem(p.name, p.id)
        self.cb_preset.currentIndexChanged.connect(self._on_preset_changed)
        top_row.addWidget(self.cb_preset, 1)

        self.btn_import_file = QPushButton(self._tr("btn_import_file"), self)
        self.btn_import_file.setObjectName("ToolButton")
        self.btn_import_file.setFixedHeight(28)
        self.btn_import_file.setAutoDefault(False)
        self.btn_import_file.clicked.connect(self._on_import_json_file)
        top_row.addWidget(self.btn_import_file)
        root.addLayout(top_row)

        card = QFrame(self)
        card.setObjectName("SettingsCard")
        clay = QVBoxLayout(card)
        clay.setContentsMargins(14, 12, 14, 12)
        clay.setSpacing(8)

        lbl_name = QLabel(self._tr("lbl_name"), card)
        lbl_name.setObjectName("SettingsTitle")
        self.ed_name = QLineEdit(card)
        self.ed_name.setFixedHeight(28)
        self.ed_name.setPlaceholderText(self._tr("ph_name"))
        clay.addWidget(lbl_name)
        clay.addWidget(self.ed_name)

        lbl_url = QLabel(self._tr("lbl_url"), card)
        lbl_url.setObjectName("SettingsTitle")
        self.ed_url = QLineEdit(card)
        self.ed_url.setFixedHeight(28)
        self.ed_url.setPlaceholderText(self._tr("ph_url"))
        clay.addWidget(lbl_url)
        clay.addWidget(self.ed_url)

        lbl_key = QLabel(self._tr("lbl_key"), card)
        lbl_key.setObjectName("SettingsTitle")
        clay.addWidget(lbl_key)
        key_row = QHBoxLayout()
        key_row.setContentsMargins(0, 0, 0, 0)
        key_row.setSpacing(6)
        self.ed_api_key = QLineEdit(card)
        self.ed_api_key.setFixedHeight(28)
        self.ed_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.ed_api_key.setPlaceholderText(self._tr("ph_key"))
        key_row.addWidget(self.ed_api_key, 1)

        self.btn_toggle_key = QPushButton(self._tr("btn_show"), card)
        self.btn_toggle_key.setObjectName("ToolButton")
        self.btn_toggle_key.setFixedHeight(28)
        self.btn_toggle_key.setAutoDefault(False)
        self.btn_toggle_key.setCheckable(True)
        self.btn_toggle_key.toggled.connect(self._on_toggle_key_visibility)
        key_row.addWidget(self.btn_toggle_key)
        clay.addLayout(key_row)

        lbl_model = QLabel(self._tr("lbl_model"), card)
        lbl_model.setObjectName("SettingsTitle")
        clay.addWidget(lbl_model)
        mod_row = QHBoxLayout()
        mod_row.setContentsMargins(0, 0, 0, 0)
        mod_row.setSpacing(6)
        self.ed_model_id = QLineEdit(card)
        self.ed_model_id.setFixedHeight(28)
        self.ed_model_id.setPlaceholderText(self._tr("ph_model"))
        mod_row.addWidget(self.ed_model_id, 1)

        self.btn_fetch = QPushButton(self._tr("btn_fetch"), card)
        self.btn_fetch.setObjectName("ToolButton")
        self.btn_fetch.setFixedHeight(28)
        self.btn_fetch.setAutoDefault(False)
        self.btn_fetch.clicked.connect(self._on_fetch_models)
        mod_row.addWidget(self.btn_fetch)
        clay.addLayout(mod_row)

        self.lbl_discovered = QLabel(self._tr("lbl_discovered"), card)
        self.lbl_discovered.setObjectName("SettingsDesc")
        self.lbl_discovered.setVisible(False)
        clay.addWidget(self.lbl_discovered)

        self.list_fetched = QListWidget(card)
        self.list_fetched.setMaximumHeight(132)
        self.list_fetched.setMinimumHeight(80)
        self.list_fetched.setVisible(False)
        self.list_fetched.itemChanged.connect(self._on_fetched_selection_changed)
        self.list_fetched.currentItemChanged.connect(self._on_fetched_item_focused)
        clay.addWidget(self.list_fetched)

        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 4, 0, 2)
        meta_row.setSpacing(8)

        col_disp = QVBoxLayout()
        col_disp.setSpacing(3)
        lbl_disp = QLabel(self._tr("lbl_display"), card)
        lbl_disp.setObjectName("SettingsDesc")
        self.ed_display_name = QLineEdit(card)
        self.ed_display_name.setFixedHeight(28)
        self.ed_display_name.setPlaceholderText(self._tr("ph_display"))
        col_disp.addWidget(lbl_disp)
        col_disp.addWidget(self.ed_display_name)
        meta_row.addLayout(col_disp, 2)

        col_ctx = QVBoxLayout()
        col_ctx.setSpacing(3)
        lbl_ctx = QLabel(self._tr("lbl_context"), card)
        lbl_ctx.setObjectName("SettingsDesc")
        self.sp_context = QSpinBox(card)
        self.sp_context.setRange(2048, 2_000_000)
        self.sp_context.setSingleStep(4096)
        self.sp_context.setValue(32768)
        self.sp_context.setFixedHeight(28)
        col_ctx.addWidget(lbl_ctx)
        col_ctx.addWidget(self.sp_context)
        meta_row.addLayout(col_ctx, 1)

        col_out = QVBoxLayout()
        col_out.setSpacing(3)
        lbl_out = QLabel(self._tr("lbl_output"), card)
        lbl_out.setObjectName("SettingsDesc")
        self.sp_max_output = QSpinBox(card)
        self.sp_max_output.setRange(256, 131_072)
        self.sp_max_output.setSingleStep(1024)
        self.sp_max_output.setValue(4096)
        self.sp_max_output.setFixedHeight(28)
        col_out.addWidget(lbl_out)
        col_out.addWidget(self.sp_max_output)
        meta_row.addLayout(col_out, 1)

        clay.addLayout(meta_row)
        clay.addSpacing(6)

        self.chk_set_default = QCheckBox(self._tr("chk_default"), card)
        self.chk_set_default.setMinimumHeight(24)
        self.chk_set_default.setChecked(True)
        clay.addWidget(self.chk_set_default)

        root.addWidget(card, 1)

        self.lbl_status = QLabel("", self)
        self.lbl_status.setObjectName("SettingsDesc")
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)

        foot = QHBoxLayout()
        foot.setContentsMargins(0, 2, 0, 0)
        foot.setSpacing(8)
        foot.addStretch(1)

        self.btn_cancel = QPushButton(self._tr("btn_cancel"), self)
        self.btn_cancel.setObjectName("ToolButton")
        self.btn_cancel.setFixedHeight(30)
        self.btn_cancel.setAutoDefault(False)
        self.btn_cancel.clicked.connect(self.reject)
        foot.addWidget(self.btn_cancel)

        self.btn_add = QPushButton(self._tr("btn_add"), self)
        self.btn_add.setObjectName("PrimaryButton")
        self.btn_add.setFixedHeight(30)
        self.btn_add.setDefault(True)
        self.btn_add.clicked.connect(self._on_accept_clicked)
        foot.addWidget(self.btn_add)
        root.addLayout(foot)

    def _set_status(self, text: str, *, kind: str = "muted") -> None:
        self.lbl_status.setText(text)
        if kind == "ok":
            col = self._pal.get("sync_fg", "#22c55e")
            self.lbl_status.setStyleSheet(f"color: {col}; font-weight: 600;")
        elif kind == "err":
            col = self._pal.get("err_color", "#ef4444")
            self.lbl_status.setStyleSheet(f"color: {col}; font-weight: 600;")
        else:
            self.lbl_status.setStyleSheet("")

    def _on_toggle_key_visibility(self, checked: bool) -> None:
        self.ed_api_key.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self.btn_toggle_key.setText(self._tr("btn_hide" if checked else "btn_show"))

    def _on_preset_changed(self) -> None:
        pid = str(self.cb_preset.currentData() or "custom")
        self._apply_preset(pid)

    def _apply_preset(self, preset_id: str) -> None:
        preset = self._presets_by_id.get(preset_id)
        if preset is None:
            return
        if preset.id == "custom":
            self.ed_name.setText("")
            self.ed_url.setText("")
            self.ed_model_id.setText("")
        else:
            self.ed_name.setText(preset.name)
            self.ed_url.setText(preset.base_url)
            self.ed_model_id.setText(preset.default_model)
        self.ed_api_key.setPlaceholderText(preset.api_key_placeholder or self._tr("ph_key"))
        self.sp_context.setValue(int(preset.context_limit))
        self.sp_max_output.setValue(int(preset.max_output_tokens))
        self.list_fetched.clear()
        self.list_fetched.setVisible(False)
        self.lbl_discovered.setVisible(False)
        self._fetched_records.clear()
        self._update_add_button_label()
        self._set_status("")

    def _on_fetch_models(self) -> None:
        if self._fetch_worker is not None and self._fetch_worker.isRunning():
            return
        url = self.ed_url.text().strip()
        if not url:
            self._set_status(
                self._tr("err_generic").format(err="Enter Base URL first"),
                kind="err",
            )
            return
        key = self.ed_api_key.text().strip()
        self.btn_fetch.setEnabled(False)
        self.btn_fetch.setText(self._tr("btn_fetching"))
        self._set_status(self._tr("st_fetching").format(url=url.rstrip("/")))

        worker = _ModelFetchWorker(url, key, parent=self)
        worker.fetched.connect(self._on_models_fetched)
        worker.failed.connect(self._on_models_fetch_failed)
        worker.finished.connect(self._on_fetch_finished)
        self._fetch_worker = worker
        worker.start()

    def _on_fetch_finished(self) -> None:
        self.btn_fetch.setEnabled(True)
        self.btn_fetch.setText(self._tr("btn_fetch"))

    def _on_models_fetched(self, records: list[dict[str, Any]]) -> None:
        self.list_fetched.blockSignals(True)
        self.list_fetched.clear()
        self._fetched_records.clear()
        cur_mid = self.ed_model_id.text().strip()
        for idx, rec in enumerate(records):
            mid = str(rec.get("id") or "").strip()
            if not mid:
                continue
            self._fetched_records[mid] = rec
            label = mid
            ctx = int(rec.get("context_limit") or 0)
            if ctx > 0:
                label = f"{mid}  ({format_context_limit(ctx)} ctx)"
            item = QListWidgetItem(label)
            item.setData(Qt.ItemDataRole.UserRole, mid)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            check = (cur_mid == mid) or (not cur_mid and idx == 0)
            item.setCheckState(
                Qt.CheckState.Checked if check else Qt.CheckState.Unchecked
            )
            self.list_fetched.addItem(item)
        self.list_fetched.blockSignals(False)

        if self.list_fetched.count() > 0:
            self.lbl_discovered.setVisible(True)
            self.list_fetched.setVisible(True)
            self.resize(self.width(), max(self.height(), 645))
            if not cur_mid:
                first_id = str(
                    self.list_fetched.item(0).data(Qt.ItemDataRole.UserRole) or ""
                )
                self.ed_model_id.setText(first_id)
                first_ctx = int(
                    self._fetched_records.get(first_id, {}).get("context_limit") or 0
                )
                if first_ctx >= 2048:
                    self.sp_context.setValue(first_ctx)
            self._set_status(
                self._tr("st_fetched").format(n=self.list_fetched.count()),
                kind="ok",
            )
        else:
            self.lbl_discovered.setVisible(False)
            self.list_fetched.setVisible(False)
            self._set_status(self._tr("st_fetched_empty"))
        self._update_add_button_label()

    def _on_models_fetch_failed(self, err: str) -> None:
        self._set_status(
            self._tr("st_fetch_err").format(err=err.splitlines()[0][:140]),
            kind="err",
        )

    def _checked_fetched_models(self) -> list[dict[str, Any]]:
        selected: list[dict[str, Any]] = []
        for i in range(self.list_fetched.count()):
            item = self.list_fetched.item(i)
            if item.checkState() == Qt.CheckState.Checked:
                mid = str(item.data(Qt.ItemDataRole.UserRole) or "").strip()
                if not mid:
                    continue
                rec = dict(self._fetched_records.get(mid) or {"id": mid, "name": mid})
                selected.append(rec)
        return selected

    def _on_fetched_selection_changed(self, _item: QListWidgetItem) -> None:
        self._update_add_button_label()

    def _on_fetched_item_focused(
        self, cur: QListWidgetItem | None, _prev: QListWidgetItem | None
    ) -> None:
        if cur is None:
            return
        mid = str(cur.data(Qt.ItemDataRole.UserRole) or "").strip()
        if mid:
            self.ed_model_id.setText(mid)
            ctx = int(self._fetched_records.get(mid, {}).get("context_limit") or 0)
            if ctx >= 2048:
                self.sp_context.setValue(ctx)

    def _update_add_button_label(self) -> None:
        n_checked = len(self._checked_fetched_models())
        if n_checked > 1:
            self.btn_add.setText(self._tr("btn_add_n").format(n=n_checked))
        else:
            self.btn_add.setText(self._tr("btn_add"))

    def _on_import_json_file(self) -> None:
        start_dir = str(Path.home())
        for cand in default_opencode_config_paths():
            if cand.exists() or cand.parent.exists():
                start_dir = str(cand.parent)
                break
        picked, _ = QFileDialog.getOpenFileName(
            self,
            self._tr("dlg_pick_json"),
            start_dir,
            "JSON files (*.json);;All files (*)",
        )
        if not picked:
            return
        try:
            text = Path(picked).read_text(encoding="utf-8")
            merged, count = import_models_json(text, self._existing_json, merge=True)
        except (OSError, ValueError) as exc:
            self._set_status(self._tr("err_generic").format(err=str(exc)), kind="err")
            return
        self.result_config_json = merged
        self.result_imported_count = count
        self.result_primary_model = ""
        self.set_default_checked = False
        self.accept()

    def apply_current_inputs(self) -> bool:
        url = self.ed_url.text().strip()
        key = self.ed_api_key.text().strip()
        pname = self.ed_name.text().strip()
        preset_id = str(self.cb_preset.currentData() or "custom")
        ctx = int(self.sp_context.value())
        out_tok = int(self.sp_max_output.value())

        checked = self._checked_fetched_models()
        manual_id = self.ed_model_id.text().strip()
        manual_disp = self.ed_display_name.text().strip()

        models: list[dict[str, Any]] = []
        if checked:
            for rec in checked:
                mid = str(rec["id"])
                name = (
                    manual_disp
                    if (len(checked) == 1 and manual_disp)
                    else str(rec.get("name") or mid)
                )
                models.append(
                    {
                        "id": mid,
                        "name": name,
                        "context_limit": int(rec.get("context_limit") or ctx),
                        "max_output_tokens": int(rec.get("max_output_tokens") or out_tok),
                    }
                )
        elif manual_id:
            models.append(
                {
                    "id": manual_id,
                    "name": manual_disp or manual_id,
                    "context_limit": ctx,
                    "max_output_tokens": out_tok,
                }
            )

        pid = "" if preset_id == "custom" else preset_id
        if pname and preset_id != "custom":
            preset = self._presets_by_id.get(preset_id)
            if preset is not None and pname != preset.name:
                pid = ""

        try:
            merged, primary_key = upsert_provider_models_in_config(
                self._existing_json,
                provider_id=pid,
                provider_name=pname,
                base_url=url,
                api_key=key,
                models=models,
                set_default=self.chk_set_default.isChecked(),
            )
        except ValueError as exc:
            self._set_status(self._tr("err_generic").format(err=str(exc)), kind="err")
            return False

        self.result_config_json = merged
        self.result_primary_model = primary_key
        self.result_imported_count = len(models)
        self.set_default_checked = self.chk_set_default.isChecked()
        return True

    def _on_accept_clicked(self) -> None:
        if self.apply_current_inputs():
            self.accept()

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._fetch_worker is not None and self._fetch_worker.isRunning():
            self._fetch_worker.quit()
            self._fetch_worker.wait(500)
        super().closeEvent(event)
