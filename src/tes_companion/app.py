from __future__ import annotations

import argparse
import json
import re
import sys
import time
import uuid
from pathlib import Path

from markdown_it import MarkdownIt
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import (
    QColor,
    QDesktopServices,
    QFont,
    QIcon,
    QPainter,
    QPixmap,
    QTextCursor,
)
from PySide6.QtNetwork import QLocalServer, QLocalSocket
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QTabWidget,
    QTextBrowser,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from .config import DEFAULT_SETTINGS, ROOT, Preferences, server_url
from .journal import RequestJournal, timestamp
from .options import RequestOptionsPanel
from .review import DebugView, ReviewBar

STYLE = """
QWidget { background: #141a23; color: #e5e9ef; font-family: 'Segoe UI'; font-size: 14px; }
QLabel#title { font-size: 25px; font-weight: 600; }
QLabel#hint, QLabel#status { color: #b1bdce; font-size: 12px; }
QFrame#connection { background: #1a2330; border-radius: 8px; }
QLineEdit, QTextEdit { background: #0e141d; border: 1px solid #364355; border-radius: 6px; padding: 7px; selection-background-color: #755f36; }
QLineEdit:focus, QTextEdit:focus { border: 1px solid #bba57e; }
QPushButton { background: #253244; border: 1px solid #3b4a60; border-radius: 5px; padding: 7px 12px; }
QPushButton:hover { background: #34435a; }
QPushButton:disabled { color: #6c788a; background: #1c2532; border-color: #293345; }
QPushButton:checked { background: #63563d; border-color: #d4bd92; color: #fff1d4; }
QComboBox { background: #0e141d; border: 1px solid #364355; border-radius: 4px; padding: 5px; }
QTreeWidget, QPlainTextEdit { background: #111923; border: 1px solid #364355; }
QPushButton#primary { background: #bba57e; color: #151a22; font-weight: 600; border: 0; }
QPushButton#primary:hover { background: #d4bd92; }
QPushButton#primary:disabled { background: #554f45; color: #969085; }
QTextBrowser { background: #141a23; border: 0; padding: 8px; }
QTabWidget::pane { border: 1px solid #2f3b4d; border-radius: 5px; }
QTabBar::tab { background: #1c2634; color: #aebbd0; padding: 8px 20px; }
QTabBar::tab:selected { background: #2c394b; color: #f1dfbc; }
"""


def render_markdown(text):
    parser = MarkdownIt("commonmark", {"html": False})
    parser.disable("image")  # No remote or local image loads from generated text.
    return parser.render(text)


def document(body):
    return ("<html><head><style>body {font-family:'Segoe UI';font-size:11pt;color:#e5e9ef;}"
            "a {color:#dbc08b;} pre {white-space:pre-wrap;background-color:#202b3a;}"
            "code {font-size:10pt;} h3 {color:#bba57e;} </style></head><body>" + body + "</body></html>")


class NetworkWorker(QObject):
    reply = Signal(dict)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.process = None
        self.buffer = b""
        self.request_id = 0
        self.busy = False
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.timed_out)

    def stop(self):
        self.timer.stop()
        self.busy = False
        self.request_id += 1
        if self.process:
            process, self.process = self.process, None
            process.finished.connect(process.deleteLater)
            if process.state() == QProcess.ProcessState.NotRunning:
                process.deleteLater()
            else:
                process.kill()
        self.buffer = b""

    def request(self, operation, **payload):
        if self.busy:
            raise RuntimeError("A request is already in progress")
        if operation == "connect":
            self.stop()
            process = QProcess(self)
            self.process = process
            env = QProcessEnvironment.systemEnvironment()
            env.insert("PYTHONPATH", str(ROOT / "src"))
            env.insert("PYTHONIOENCODING", "utf-8")
            env.insert("GRADIO_ANALYTICS_ENABLED", "False")
            env.insert("HF_HUB_DISABLE_TELEMETRY", "1")
            process.setProcessEnvironment(env)
            python = Path(sys.executable).with_name("python.exe") if sys.platform == "win32" else Path(sys.executable)
            process.setProgram(str(python))
            process.setArguments(["-m", "tes_companion.worker"])
            process.readyReadStandardOutput.connect(lambda: self.read_output(process))
            # Drain diagnostics; don't persist arbitrary HTTP exception data or credentials.
            process.readyReadStandardError.connect(lambda: process.readAllStandardError())
            process.finished.connect(lambda *_: self.exited(process))
            process.errorOccurred.connect(lambda *_: self.exited(process))
        if self.process is None:
            self.failed.emit("Подключитесь к серверу ещё раз.")
            return
        self.request_id += 1
        self.busy = True
        data = (json.dumps({"id": self.request_id, "operation": operation, **payload}, ensure_ascii=False) + "\n").encode("utf-8")
        # A rewrite, an answer and a grounding retry may each use one server timeout.
        self.timer.start(1_860_000 if operation == "ask" else 90_000)
        if operation == "connect":
            process.started.connect(lambda: process.write(data))
            process.start()
        else:
            self.process.write(data)

    def read_output(self, process):
        if process is not self.process:
            return
        self.buffer += bytes(process.readAllStandardOutput())
        if len(self.buffer) > 16_000_000:
            self.stop()
            self.failed.emit("Ответ сервера слишком большой. Переподключитесь.")
            return
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            try:
                result = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(result, dict) or result.get("id") != self.request_id or not self.busy:
                continue
            self.timer.stop()
            self.busy = False
            self.reply.emit(result)

    def exited(self, process):
        if process is self.process:
            self.stop()
            self.failed.emit("Соединение прервалось. Переподключитесь; новый диалог начнётся без прежнего контекста.")

    def timed_out(self):
        self.stop()
        self.failed.emit("Время ожидания истекло. Сервер мог продолжить обработку. Переподключитесь; вопрос не будет отправлен повторно автоматически.")


class QuestionBox(QTextEdit):
    submitted = Signal()

    def keyPressEvent(self, event):
        if event.key() in {Qt.Key.Key_Return, Qt.Key.Key_Enter} and not event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            self.submitted.emit()
        else:
            super().keyPressEvent(event)


class CompanionWindow(QMainWindow):
    def __init__(self, settings_path=DEFAULT_SETTINGS):
        super().__init__()
        self.settings_path = Path(settings_path)
        self.prefs = Preferences.read(self.settings_path)
        self.connected = False
        self.history = []
        self.sources = ""
        self.pending_question = ""
        self.active_request_id = None
        self.trace_requested = False
        self.request_started = 0
        self.conversation_id = str(uuid.uuid4())
        self.supports_debug = False
        self.records = {}
        self.turn_request_ids = {}
        self.unsaved_records = set()
        self.journal = RequestJournal(self.settings_path.parent / "requests")
        self.worker = NetworkWorker(self)
        self.worker.reply.connect(self.received)
        self.worker.failed.connect(self.failed)
        self.setWindowTitle("Skyrim Assistant")
        self.setMinimumSize(560, 520)
        screen = QApplication.primaryScreen().availableGeometry()
        self.resize(min(self.prefs.width, screen.width() - 40), min(self.prefs.height, screen.height() - 50))
        self.move(screen.right() - self.width() - 24, screen.top() + 24)
        self.setStyleSheet(STYLE)
        self.build_ui()
        self.set_window_icon()
        self.render()
        self.update_controls()
        try:
            recent = self.journal.recent()
        except OSError:
            recent = []
            self.log_status.setText("Не удалось прочитать журнал. Проверьте доступ к папке проекта.")
        for record in recent:
            self.records[record["request_id"]] = record
            self.review.remember(record)
        self.review.selector.setCurrentIndex(-1)
        self.elapsed = QTimer(self)
        self.elapsed.timeout.connect(self.tick)
        self.elapsed.start(1000)
        self.wait_seconds = 0

    def build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(20, 16, 20, 14)
        layout.setSpacing(10)
        top = QHBoxLayout()
        title = QLabel("Skyrim Assistant")
        title.setObjectName("title")
        top.addWidget(title, 1)
        self.settings_button = QPushButton("Подключение")
        self.settings_button.clicked.connect(lambda: self.connection.setVisible(not self.connection.isVisible()))
        top.addWidget(self.settings_button)
        layout.addLayout(top)
        self.connection = QFrame()
        self.connection.setObjectName("connection")
        form = QHBoxLayout(self.connection)
        self.url = QLineEdit(self.prefs.url)
        self.url.setAccessibleName("Адрес сервера")
        self.url.setPlaceholderText("https://….gradio.live")
        self.url.returnPressed.connect(self.connect_server)
        form.addWidget(self.url, 1)
        self.connect_button = QPushButton("Подключиться")
        self.connect_button.setObjectName("primary")
        self.connect_button.clicked.connect(self.connect_server)
        form.addWidget(self.connect_button)
        layout.addWidget(self.connection)
        self.tabs = QTabWidget()
        self.chat = QTextBrowser()
        self.chat.setAccessibleName("История диалога")
        self.source_view = QTextBrowser()
        self.source_view.setAccessibleName("Источники ответа")
        for browser in (self.chat, self.source_view):
            browser.setOpenLinks(False)
            browser.anchorClicked.connect(self.open_link)
        self.tabs.addTab(self.chat, "Диалог")
        self.tabs.addTab(self.source_view, "Источники")
        self.debug_view = DebugView()
        self.debug_index = self.tabs.addTab(self.debug_view, "Отладка")
        settings = QWidget()
        settings_layout = QVBoxLayout(settings)
        self.debug_mode = QCheckBox("Режим отладки")
        self.debug_mode.toggled.connect(self.set_debug_mode)
        settings_layout.addWidget(self.debug_mode)
        self.options = RequestOptionsPanel()
        self.options.api_button.clicked.connect(self.configure_api)
        self.options.api_disconnect_button.clicked.connect(lambda: self.configure_api(disconnect=True))
        self.options.unload_button.clicked.connect(self.unload_ollama)
        settings_layout.addWidget(self.options, 1)
        self.tabs.addTab(settings, "Настройки")
        layout.addWidget(self.tabs, 1)
        self.question = QuestionBox()
        self.question.setAccessibleName("Ваш вопрос")
        self.question.setFixedHeight(82)
        self.question.submitted.connect(self.ask)
        self.question.textChanged.connect(self.update_controls)
        layout.addWidget(self.question)
        actions = QHBoxLayout()
        self.clear_button = QPushButton("Новый диалог")
        self.clear_button.clicked.connect(self.clear_chat)
        actions.addWidget(self.clear_button)
        self.logs_button = QPushButton("Логи")
        self.logs_button.setToolTip("Открыть папку логов")
        self.logs_button.clicked.connect(self.open_logs)
        actions.addWidget(self.logs_button)
        actions.addStretch()
        self.cancel_button = QPushButton("Прервать ожидание")
        self.cancel_button.clicked.connect(self.cancel_wait)
        actions.addWidget(self.cancel_button)
        self.ask_button = QPushButton("Спросить")
        self.ask_button.setObjectName("primary")
        self.ask_button.clicked.connect(self.ask)
        actions.addWidget(self.ask_button)
        layout.addLayout(actions)
        self.logs_panel = QWidget()
        logs_layout = QVBoxLayout(self.logs_panel)
        logs_layout.setContentsMargins(0, 0, 0, 0)
        logs_layout.setSpacing(5)
        self.review = ReviewBar()
        self.review.selected.connect(self.select_record)
        self.review.annotated.connect(self.annotate_record)
        logs_layout.addWidget(self.review)
        log_actions = QHBoxLayout()
        self.save_logs_button = QPushButton("Сохранять логи")
        self.save_logs_button.setCheckable(True)
        log_actions.addWidget(self.save_logs_button)
        self.log_status = QLabel()
        self.log_status.setObjectName("hint")
        self.log_status.setWordWrap(True)
        log_actions.addWidget(self.log_status, 1)
        logs_layout.addLayout(log_actions)
        layout.addWidget(self.logs_panel)
        self.status = QLabel("Вставьте ссылку на запущенный сервер и подключитесь.")
        self.status.setObjectName("status")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.set_debug_mode(False)

    def set_debug_mode(self, enabled):
        self.tabs.setTabVisible(self.debug_index, enabled)
        self.logs_button.setVisible(enabled)
        self.logs_panel.setVisible(enabled)
        if not enabled:
            self.save_logs_button.setChecked(False)
            self.show_sources(self.sources)

    def set_window_icon(self):
        pixmap = QPixmap(32, 32)
        pixmap.fill(QColor("#141a23"))
        painter = QPainter(pixmap)
        painter.setPen(QColor("#dbc08b"))
        painter.setFont(QFont("Segoe UI", 17, QFont.Weight.Bold))
        painter.drawText(pixmap.rect(), Qt.AlignmentFlag.AlignCenter, "T")
        painter.end()
        self.setWindowIcon(QIcon(pixmap))

    def save_preferences(self):
        self.prefs.width, self.prefs.height = self.width(), self.height()
        try:
            self.prefs.save(self.settings_path)
        except OSError:
            self.status.setText("Не удалось сохранить настройки окна. Проверьте доступ к папке проекта.")

    def connect_server(self):
        if self.worker.busy:
            return
        try:
            url = server_url(self.url.text())
        except ValueError as error:
            self.status.setText(str(error))
            return
        self.connected = False
        self.status.setText("Подключаюсь к серверу…")
        self.worker.request("connect", url=url)
        self.wait_seconds = 0
        self.update_controls()

    def ask(self):
        question = self.question.toPlainText().strip()
        if not self.connected or self.worker.busy or not 1 <= len(question) <= 4000:
            return
        options = self.options.values()
        record = self.journal.begin(question, self.history, self.conversation_id, self.supports_debug, options)
        self.active_request_id = record["request_id"]
        self.records[self.active_request_id] = record
        self.trace_requested = self.debug_mode.isChecked()
        self.request_started = time.perf_counter()
        self.pending_question = question
        self.worker.request("ask", question=question, request_id=self.active_request_id,
                            options=options, debug=self.trace_requested)
        self.wait_seconds = 0
        self.status.setText("Получаю ответ…")
        self.tabs.setCurrentIndex(0)
        self.render()
        self.update_controls()

    def clear_chat(self):
        if self.connected and not self.worker.busy:
            self.worker.request("clear")
            self.wait_seconds = 0
            self.status.setText("Начинаю новый диалог…")
            self.update_controls()

    def configure_api(self, *, disconnect=False):
        if self.connected and not self.worker.busy and (self.options.caps or {}).get("personal_api"):
            self.worker.request("configure_api", api_key="" if disconnect else self.options.api_key.text().strip(),
                                base_url=self.options.api_url.text().strip(), model=self.options.api_model.text().strip())
            self.status.setText("Отключаю внешний API…" if disconnect else "Проверяю подключение к API…")
            self.update_controls()

    def unload_ollama(self):
        if self.connected and not self.worker.busy and self.options.using_personal_api:
            self.worker.request("unload_ollama")
            self.status.setText("Освобождаю память на сервере…")
            self.update_controls()

    def received(self, result):
        if not result["ok"]:
            self.failed(result["message"])
            return
        if result["operation"] == "connect":
            self.connected = True
            # A new client always gets an independent server session; old context is not replayed.
            self.history, self.sources = [], ""
            self.turn_request_ids = {}
            self.conversation_id = str(uuid.uuid4())
            self.supports_debug = result.get("supports_debug", False)
            self.options.configure(result.get("capabilities"))
            self.prefs.url = server_url(self.url.text())
            self.save_preferences()
            self.connection.hide()
            self.status.setText("Подключено.")
            if not self.supports_debug:
                self.log_status.setText("Сервер не передаёт трассировку.")
            elif not self.unsaved_records:
                self.log_status.clear()
        elif result["operation"] == "ask":
            self.history, self.sources = result["history"], result["sources"]
            if self.active_request_id:
                self.turn_request_ids[len(self.history) - 1] = self.active_request_id
                trace = result.get("debug") if self.trace_requested else None
                record_status = "server_error" if (trace or {}).get("outcome") == "error" else "completed"
                self.finish_record(record_status, answer=self.history[-1]["content"],
                    sources_markdown=self.sources, debug=trace)
            self.question.clear()
            self.status.setText(f"Запрос завершён за {self.wait_seconds} с.")
        elif result["operation"] == "clear":
            self.history, self.sources = [], ""
            self.turn_request_ids = {}
            self.conversation_id = str(uuid.uuid4())
            self.question.clear()
            self.status.setText("Новый диалог.")
        elif result["operation"] == "configure_api":
            if result["applied"]:
                self.options.api_key.clear()
                self.options.set_api_models(result["models"])
            self.status.setText(result["message"])
        elif result["operation"] == "unload_ollama":
            self.status.setText(result["message"])
        self.pending_question = ""
        self.render()
        self.update_controls()

    def failed(self, message, *, request_status="failed"):
        self.finish_record(request_status, error=message)
        self.worker.stop()
        self.connected = False
        self.pending_question = ""
        self.options.configure(None, connected=False)
        self.status.setText(message + " Переподключение начнёт новый диалог.")
        self.connection.show()
        self.render()
        self.update_controls()

    def cancel_wait(self):
        self.failed("Ожидание остановлено. Сервер мог продолжить обработку; его сессия больше не используется.",
                    request_status="cancelled")

    def finish_record(self, status, **result):
        if not self.active_request_id:
            return
        record = self.records[self.active_request_id]
        record.update(status=status, finished_at=timestamp(),
                      client_seconds=round(time.perf_counter() - self.request_started, 3), **result)
        self.active_request_id = None
        if self.trace_requested:
            self.persist_record(record)
            self.review.remember(record, select=self.debug_mode.isChecked())
        self.trace_requested = False

    def persist_record(self, record):
        if not (self.debug_mode.isChecked() and self.save_logs_button.isChecked()):
            return
        request_id = record["request_id"]
        try:
            self.journal.write(record)
            self.unsaved_records.discard(request_id)
            if not self.unsaved_records:
                missing = " · Без трассировки" if record["status"] == "completed" and not record.get("debug") else ""
                self.log_status.setText(f"Сохранено · {request_id[:8]}{missing}")
        except OSError:
            self.unsaved_records.add(request_id)
            self.log_status.setText("Не удалось записать лог.")

    def select_record(self, request_id):
        record = self.records.get(request_id)
        if record:
            self.review.show_record(record)
            self.debug_view.show_record(self.journal.expand_chunks(record))
            self.show_sources(record.get("sources_markdown", ""))

    def annotate_record(self, request_id, rating, comment):
        record = self.records.get(request_id)
        if not record:
            return
        self.journal.annotate(record, rating, comment)
        self.persist_record(record)
        self.review.remember(record)
        if self.review.request_id == request_id:
            self.review.show_record(record)
            self.debug_view.show_record(self.journal.expand_chunks(record))

    def tick(self):
        if self.worker.busy:
            self.wait_seconds += 1
            if self.pending_question:
                self.status.setText(f"Получаю ответ… {self.wait_seconds} с.")

    def update_controls(self):
        busy = self.worker.busy
        length = len(self.question.toPlainText().strip())
        self.ask_button.setEnabled(self.connected and not busy and 0 < length <= 4000)
        self.clear_button.setEnabled(self.connected and not busy)
        self.options.setEnabled(self.connected and not busy)
        self.cancel_button.setVisible(busy)
        self.connect_button.setEnabled(not busy)
        self.url.setEnabled(not busy)
        if length > 4000:
            self.status.setText(f"Вопрос слишком длинный: {length} символов. Допустимо до 4000.")

    def render(self):
        pieces = []
        messages = list(self.history)
        if self.pending_question:
            messages.append({"role": "user", "content": self.pending_question})
        for index, message in enumerate(messages):
            role = "ВЫ" if message["role"] == "user" else "Skyrim Assistant"
            content = render_markdown(message["content"])
            if message["role"] == "assistant":
                request_id = self.turn_request_ids.get(index, "")
                prefix = f"{request_id}:" if request_id else ""
                content = re.sub(r"\[(\d+)\]", rf'<a href="source:{prefix}\1">[\1]</a>', content)
            pieces.append(f'<p style="color:#baa57c;font-size:9pt;"><b>{role}</b></p>{content}<hr>')
        self.chat.setHtml(document("".join(pieces)))
        self.chat.moveCursor(QTextCursor.MoveOperation.End)
        self.show_sources(self.sources)

    def show_sources(self, sources):
        sources = re.sub(r"(?m)^<small>Оценка реранкера:.*?</small>\s*$", "", sources)
        self.source_view.setHtml(document(render_markdown(sources)))
        count = len(re.findall(r"(?m)^\*\*\[\d+\]", sources))
        self.tabs.setTabText(1, f"Источники ({count})" if count else "Источники")

    def open_link(self, url):
        if url.scheme() == "source":
            path = url.path()
            if ":" in path:
                request_id, path = path.rsplit(":", 1)
                record = self.records.get(request_id)
                if record:
                    self.show_sources(record["sources_markdown"])
                    index = self.review.selector.findData(request_id)
                    if self.debug_mode.isChecked() and index >= 0:
                        self.review.selector.setCurrentIndex(index)
            self.tabs.setCurrentIndex(1)
            self.source_view.moveCursor(QTextCursor.MoveOperation.Start)
            self.source_view.find(f"[{path}]")
        elif url.scheme() == "https" and url.host() == "en.uesp.net":
            QDesktopServices.openUrl(url)
        else:
            self.status.setText("Можно открыть ссылки источников на en.uesp.net.")

    def open_logs(self):
        try:
            self.journal.directory.mkdir(parents=True, exist_ok=True)
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.journal.directory)))
        except OSError:
            self.log_status.setText("Не удалось открыть папку журналов.")

    def closeEvent(self, event):
        self.elapsed.stop()
        self.review.flush_comment()
        self.finish_record("interrupted", error="Приложение закрыто во время ожидания.")
        for request_id in list(self.unsaved_records):
            self.persist_record(self.records[request_id])
        self.save_preferences()
        process = self.worker.process
        self.worker.stop()
        if process is not None and process.state() != QProcess.ProcessState.NotRunning:
            process.waitForFinished(1000)
        super().closeEvent(event)


def main():
    parser = argparse.ArgumentParser(description="TES Assistant: lightweight Skyrim companion")
    parser.add_argument("--settings", type=Path, default=DEFAULT_SETTINGS)
    parser.add_argument("--url")
    args = parser.parse_args()
    app = QApplication(sys.argv[:1])
    app.setApplicationName("Skyrim Assistant")
    # A second launch activates the running window.
    socket = QLocalSocket()
    socket.connectToServer("tes-assistant-companion")
    if socket.waitForConnected(200):
        socket.write(b"show")
        socket.waitForBytesWritten(200)
        return
    server = QLocalServer(app)
    if not server.listen("tes-assistant-companion"):
        raise RuntimeError("Unable to start the companion instance")
    window = CompanionWindow(args.settings)
    if args.url:
        window.url.setText(args.url)

    def show_existing():
        connection = server.nextPendingConnection()
        connection.close()
        connection.deleteLater()
        if window.isMinimized():
            window.setWindowState(window.windowState() & ~Qt.WindowState.WindowMinimized)
        window.raise_()
        window.activateWindow()

    server.newConnection.connect(show_existing)
    window.show()
    if window.prefs.connect_on_launch and window.url.text():
        QTimer.singleShot(0, window.connect_server)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
