"""Request selection, lightweight human feedback and full retrieval diagnostics."""
from __future__ import annotations

import json

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)


def query_formulations(question, trace):
    preparation = trace['query_preparation']
    features = preparation.get('features', {})
    mode = preparation.get('mode')
    queries = trace.get('search_queries', [])
    sections = [f'Исходный вопрос\n{question}']
    if features.get('standalone', mode == 'standalone'):
        rewritten = preparation.get('standalone')
        if rewritten and queries:
            rewritten = queries[0]
        sections.append('Переформулировка запроса\n' + (rewritten or 'Переформулировка не получена.'))
    english = preparation.get('english')
    if features.get('english_branch', mode == 'english'):
        if english and queries:
            english = queries[-1]
        sections.append('Английский запрос для поиска\n' + (english or 'Перевод не получен.'))
    elif features.get('english_rerank'):
        if english:
            english = trace.get('rerank_query') or english
        sections.append('Английский запрос для реранкера\n' + (english or 'Перевод не получен.'))
    return '\n\n'.join(sections)


class ReviewBar(QWidget):
    selected = Signal(str)
    annotated = Signal(str, str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.request_id = None
        self.rating = 'unrated'
        self.pending_comment = None
        self.comment_timer = QTimer(self)
        self.comment_timer.setSingleShot(True)
        self.comment_timer.timeout.connect(self.flush_comment)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(5)
        row = QHBoxLayout()
        row.addWidget(QLabel('Промпт:'))
        self.selector = QComboBox()
        self.selector.setPlaceholderText('Выберите вопрос')
        self.selector.setAccessibleName('Ответ для оценки и отладки')
        row.addWidget(self.selector, 1)
        self.yes = QPushButton('Верно')
        self.no = QPushButton('Есть ошибки')
        self.reset = QPushButton('Снять метку')
        for button, rating in [(self.yes, 'correct'), (self.no, 'incorrect'), (self.reset, 'unrated')]:
            if button is not self.reset:
                button.setCheckable(True)
            button.clicked.connect(lambda checked=False, value=rating: self.vote(value))
            row.addWidget(button)
        layout.addLayout(row)
        self.comment = QLineEdit()
        self.comment.setMaxLength(4000)
        self.comment.setPlaceholderText('Комментарий (необязательно)')
        self.comment.setAccessibleName('Комментарий к оценке ответа')
        self.comment.textEdited.connect(self.edit_comment)
        layout.addWidget(self.comment)
        self.selector.currentIndexChanged.connect(self.choose)
        for field in (self.yes, self.no, self.reset, self.comment):
            field.setEnabled(False)
        self.setEnabled(False)

    def remember(self, record, *, select=False):
        request_id = record['request_id']
        index = self.selector.findData(request_id)
        mark = {'correct': '✓', 'incorrect': '×', 'unrated': '—'}[record['annotation']['rating']]
        label = f"{mark} {record['question'][:85]}"
        self.selector.blockSignals(True)
        if index < 0:
            self.selector.addItem(label, request_id)
            index = self.selector.count() - 1
        else:
            self.selector.setItemText(index, label)
        if select:
            self.selector.setCurrentIndex(index)
        self.selector.blockSignals(False)
        self.setEnabled(True)
        if select:
            self.choose()

    def choose(self, *_):
        self.flush_comment()
        value = self.selector.currentData()
        if value:
            self.selected.emit(value)

    def show_record(self, record):
        self.request_id = record['request_id']
        self.rating = record['annotation']['rating']
        self.comment.setText(record['annotation']['comment'])
        self.yes.setChecked(self.rating == 'correct')
        self.no.setChecked(self.rating == 'incorrect')
        enabled = bool(record.get('answer'))
        for field in (self.yes, self.no, self.reset, self.comment):
            field.setEnabled(enabled)

    def vote(self, rating):
        self.flush_comment()
        if self.request_id:
            self.rating = rating
            self.annotated.emit(self.request_id, rating, self.comment.text())

    def edit_comment(self, text):
        if self.request_id:
            # Capture the ID now: changing the selected answer must not move this comment.
            self.pending_comment = (self.request_id, self.rating, text)
            self.comment_timer.start(400)

    def flush_comment(self):
        self.comment_timer.stop()
        if self.pending_comment:
            pending, self.pending_comment = self.pending_comment, None
            self.annotated.emit(*pending)


class DebugView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        splitter = QSplitter()
        self.tree = QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setAccessibleName('Этапы обработки вопроса')
        self.details = QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setAccessibleName('Полные данные выбранного этапа')
        self.details.setPlaceholderText('После ответа здесь появятся данные поиска и генерации.')
        splitter.addWidget(self.tree)
        splitter.addWidget(self.details)
        splitter.setSizes([210, 450])
        layout.addWidget(splitter)
        self.payloads = []
        self.tree.currentItemChanged.connect(self.show_item)

    def node(self, parent, title, payload):
        item = QTreeWidgetItem(parent, [title])
        item.setData(0, Qt.ItemDataRole.UserRole, len(self.payloads))
        self.payloads.append(payload)
        return item

    def chunks(self, parent, title, records):
        branch = self.node(parent, f'{title} ({len(records)})', records)
        for rank, chunk in enumerate(records, 1):
            score = chunk.get('score')
            if score is None:
                score = chunk.get('dense_score')
            suffix = f' · {score:.3f}' if isinstance(score, (int, float)) else ''
            metadata = chunk.get('metadata', {})
            section = metadata.get('section_title') or ' > '.join(metadata.get('section_path', []))
            title = metadata.get('title') or chunk.get('id', 'Чанк')
            item = self.node(branch, f'{rank}. {title}{suffix}', chunk)
            item.setToolTip(0, f"{metadata.get('title', '')}\n{section}")

    def show_record(self, record):
        self.tree.clear()
        self.payloads = []
        trace = record.get('debug') or {}
        formulations = None
        if trace.get('query_preparation'):
            formulations = self.node(self.tree, 'Формулировки запроса', query_formulations(record['question'], trace))
        overview = {k: record.get(k) for k in ('request_id', 'conversation_id', 'created_at',
                    'question', 'answer', 'status', 'annotation', 'client_seconds', 'error')}
        overview.update({'trace_available': bool(trace), 'timings': trace.get('timings'),
                         'outcome': trace.get('outcome')})
        if not trace:
            overview['trace_note'] = ('Сервер не передал трассировку. Нужен обновлённый notebook; '
                                      'при обрыве соединения серверные данные могут быть недоступны.')
        if missing := record.get('unresolved_chunk_ids'):
            overview['trace_note'] = (f'Не удалось загрузить {len(missing)} чанков. '
                'Для полного текста нужен исходный снимок data/processed/skyrim/chunks.jsonl. '
                'ID, порядок и оценки сохранены.')
        summary = self.node(self.tree, 'Вопрос, ответ и оценка', overview)
        self.node(self.tree, 'История до вопроса', record.get('history_before', []))
        self.node(self.tree, 'Настройки запроса', trace.get('request_options', record.get('client', {})))
        self.node(self.tree, 'История для модели', trace.get('history_used', []))
        self.node(self.tree, 'Поисковые запросы', {k: trace[k] for k in trace
                  if 'query' in k and k not in {'generation_inputs'}})
        for i, branch in enumerate(trace.get('dense_branches', []), 1):
            self.chunks(self.tree, f'Поиск {i}', branch.get('candidates', []))
        if not trace.get('dense_branches'):
            self.chunks(self.tree, 'Dense', trace.get('dense_candidates', []))
        if trace.get('lexical_candidates'):
            self.chunks(self.tree, 'BM25', trace['lexical_candidates'])
        self.chunks(self.tree, 'Кандидаты до реранкера', trace.get('fused_candidates', []))
        self.chunks(self.tree, 'После реранкера', trace.get('reranked_candidates', []))
        self.chunks(self.tree, 'Контекст ответа', trace.get('selected', []))
        if 'name_glossary' in trace:
            self.node(self.tree, 'Официальные русские названия', trace['name_glossary'])
        self.node(self.tree, 'Промпты генерации', trace.get('generation_inputs', []))
        self.node(self.tree, 'Попытки и проверки', {k: trace.get(k) for k in
                  ('generation_attempts', 'answer_checks', 'outcome')})
        self.node(self.tree, 'Модели и версия сервера', trace.get('runtime', {}))
        self.node(self.tree, 'Вся запись JSON', record)
        self.tree.setCurrentItem(formulations or summary)

    def show_item(self, current, previous=None):
        if current is not None:
            value = self.payloads[current.data(0, Qt.ItemDataRole.UserRole)]
            if isinstance(value, str):
                content = value
            elif isinstance(value, dict) and isinstance(value.get('text'), str) and 'metadata' in value:
                metadata = value['metadata']
                section = metadata.get('section_title') or ' > '.join(metadata.get('section_path', []))
                content = (f"{metadata.get('title', '')}\n{section}\n"
                    f"ID: {value.get('id')}\n"
                    f"Dense: {value.get('dense_score')} · Reranker: {value.get('score')}\n"
                    f"{metadata.get('source_url', '')}\n\nПОЛНЫЙ ТЕКСТ ЧАНКА\n\n{value['text']}\n\n"
                    f"МЕТАДАННЫЕ\n{json.dumps(metadata, ensure_ascii=False, indent=2)}")
            else:
                content = json.dumps(value, ensure_ascii=False, indent=2)
            self.details.setPlainText(content)
