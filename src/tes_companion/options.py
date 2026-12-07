"""Controls for the next Skyrim question in this connection."""
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QWidget,
)

LLM_QUERY_FLAGS = ("standalone", "english_branch", "english_rerank")


class RequestOptionsPanel(QScrollArea):
    def __init__(self):
        super().__init__()
        self.setWidgetResizable(True)
        content = QWidget()
        self.setWidget(content)
        self.form = QFormLayout(content)
        self.hint = QLabel()
        self.hint.setWordWrap(True)
        self.form.addRow(self.hint)
        self.api_url = QLineEdit("https://api.deepseek.com")
        self.api_model = QLineEdit("deepseek-flash")
        self.api_key = QLineEdit()
        self.api_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.api_key.setClearButtonEnabled(True)
        self.api_key.setToolTip("Ключ передаётся серверу Companion на время сессии.")
        for field, label, limit in (
            (self.api_url, "Адрес API", 2048), (self.api_model, "Модель API", 256),
            (self.api_key, "API-ключ", 4096),
        ):
            field.setAccessibleName(label)
            field.setMaxLength(limit)
            field.textChanged.connect(self.update_api_button)
            self.form.addRow(label, field)
        self.api_actions = QWidget()
        api_layout = QHBoxLayout(self.api_actions)
        api_layout.setContentsMargins(0, 0, 0, 0)
        self.api_button = QPushButton("Подключить API")
        self.api_disconnect_button = QPushButton("Отключить API")
        self.api_key.returnPressed.connect(self.api_button.click)
        api_layout.addWidget(self.api_button)
        api_layout.addWidget(self.api_disconnect_button)
        api_layout.addStretch()
        self.form.addRow(self.api_actions)
        self.model = QComboBox()
        self.model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model.setMinimumContentsLength(16)
        self.form.addRow("Модель ответа", self.model)
        self.model_label = QLabel()
        self.model_label.setWordWrap(True)
        self.form.addRow(self.model_label)
        self.unload_button = QPushButton("Выгрузить локальную модель")
        self.unload_button.setToolTip("Освобождает память на сервере. При возврате к Ollama модель снова загрузится с диска.")
        self.form.addRow(self.unload_button)
        self.candidates, self.top_n = QSpinBox(), QSpinBox()
        self.form.addRow("Кандидатов из поиска", self.candidates)
        self.form.addRow("Чанков после реранкера", self.top_n)
        self.candidates.valueChanged.connect(lambda n: self.top_n.setMaximum(min(n, 10)))
        self.search = QComboBox()
        self.search.addItems(["Dense", "Hybrid · dense + BM25"])
        self.form.addRow("Поиск", self.search)
        self.glossary = QCheckBox("Использовать глоссарий переводов")
        self.glossary.setToolTip("Добавляет английские варианты игровых названий к поиску. "
                                 "Подсказывает генератору официальные русские названия.")
        self.form.addRow(self.glossary)
        self.flags = {}
        for key, label in (
            ("query_history", "Учитывать историю в поиске"),
            ("standalone", "Переформулировка запроса"),
            ("english_branch", "Расширение query переведенным запросом"),
            ("english_rerank", "Передавать реранкеру английскую формулировку"),
            ("clarify", "Просить уточнение для вопроса без контекста"),
        ):
            self.flags[key] = QCheckBox(label)
            self.form.addRow(self.flags[key])
        self.flags["standalone"].setToolTip("Модель формулирует полный вопрос на языке пользователя. "
                                            "Если история включена, уточняет отсылки по диалогу.")
        self.flags["english_branch"].setToolTip("Добавляет английский перевод как второй запрос для поиска. "
                                                "Кандидаты из обеих формулировок объединяются.")
        self.model.currentIndexChanged.connect(self.update_generation_controls)
        self.configure(None, connected=False)

    def configure(self, caps, *, connected=True):
        self.caps = caps
        defaults = caps["defaults"] if caps else {"candidates": 40, "top_n": 5}
        self.candidates.setRange(1 if caps else 5, 100 if caps else 80)
        self.candidates.setValue(defaults["candidates"])
        self.top_n.setRange(1, min(self.candidates.value(), 10))
        self.top_n.setValue(defaults["top_n"])
        self.search.setCurrentIndex(int(defaults.get("hybrid", False)))
        self.form.setRowVisible(self.search, bool(caps and caps["hybrid"]))
        has_glossary = bool(caps and caps["official_names"])
        self.glossary.setChecked(has_glossary and defaults["aliases"] and defaults["official_names"])
        self.form.setRowVisible(self.glossary, has_glossary)
        for key, box in self.flags.items():
            box.setChecked(defaults.get(key, False))
            self.form.setRowVisible(box, bool(caps))
        has_api = bool(caps and caps.get("personal_api"))
        for field in (self.api_url, self.api_model, self.api_key, self.api_actions):
            self.form.setRowVisible(field, has_api)
        self.api_key.clear()
        self.set_api_models([])
        if not connected:
            hint = "Подключитесь к серверу для настройки поиска и модели."
        elif not has_api:
            hint = "Для личного API запустите обновлённый сервер Companion."
        else:
            hint = ""
        self.hint.setText(hint)
        self.hint.setVisible(bool(hint))

    def set_api_models(self, models):
        caps = self.caps or {}
        server_models = caps.get("models", [])
        default = caps.get("defaults", {}).get("model")
        self.model.blockSignals(True)
        self.model.clear()
        for model in server_models:
            label = f"Ollama · {model}" if caps["backend"] == "ollama" else model
            self.model.addItem(label, (False, model))
        for model in models:
            self.model.addItem(f"API · {model}", (True, model))
        if models:
            self.model.setCurrentIndex(len(server_models))
        elif default in server_models:
            self.model.setCurrentIndex(server_models.index(default))
        self.model.blockSignals(False)
        self.form.setRowVisible(self.model, self.model.count() > 1)
        self.form.setRowVisible(self.model_label, self.model.count() == 1)
        self.model_label.setText("Модель ответа · " + self.model.currentText())
        self.api_disconnect_button.setVisible(bool(models))
        self.update_generation_controls()
        self.update_api_button()

    @property
    def using_personal_api(self):
        choice = self.model.currentData()
        return bool(choice and choice[0])

    def update_generation_controls(self):
        caps = self.caps or {}
        for key in LLM_QUERY_FLAGS:
            self.form.setRowVisible(self.flags[key], bool(caps.get("query_llm") or self.using_personal_api))
        self.form.setRowVisible(self.unload_button, self.using_personal_api and caps.get("unload_ollama", False))

    def update_api_button(self):
        self.api_button.setEnabled(all(field.text().strip() for field in (self.api_url, self.api_model, self.api_key)))

    def values(self):
        values = {"candidates": self.candidates.value(), "top_n": self.top_n.value()}
        if self.caps:
            glossary_enabled = self.glossary.isChecked()
            use_personal_api, model = self.model.currentData()
            values.update({key: box.isChecked() for key, box in self.flags.items()},
                          aliases=glossary_enabled, official_names=glossary_enabled,
                          hybrid=bool(self.search.currentIndex()), model=model)
            if not (self.caps["query_llm"] or use_personal_api):
                values.update({key: False for key in LLM_QUERY_FLAGS})
            if self.caps.get("personal_api"):
                values["personal_api"] = use_personal_api
        return values
