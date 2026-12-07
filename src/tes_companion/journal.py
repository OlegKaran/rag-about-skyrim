"""Atomic per-request records; human labels are feedback, never golden answers."""
from __future__ import annotations

import json
import os
import uuid
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path

from .chunk_corpus import ChunkCorpus
from .config import ROOT

RATINGS = {'unrated', 'correct', 'incorrect'}
FULL_SCHEMA = 'tes-companion-request-v1'
REFERENCE_SCHEMA = 'tes-companion-request-v2'
CHUNK_LISTS = ('dense_candidates', 'lexical_candidates', 'fused_candidates',
               'reranked_candidates', 'selected')


def chunk_lists(trace):
    for name in CHUNK_LISTS:
        yield trace.get(name, [])
    for branch in trace.get('dense_branches', []):
        yield branch.get('candidates', [])


def timestamp():
    return datetime.now(UTC).isoformat()


class RequestJournal:
    def __init__(self, directory, *, corpus_path=ROOT / 'data/processed/skyrim/chunks.jsonl'):
        self.directory = Path(directory)
        self.corpus = ChunkCorpus(corpus_path)

    def path(self, request_id):
        return self.directory / f'{uuid.UUID(request_id)}.json'

    def write(self, record):
        path = self.path(record['request_id'])
        stored = self.compact(record)
        self.directory.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix('.tmp')
        with temp.open('w', encoding='utf-8') as stream:
            json.dump(stored, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)

    def read(self, request_id):
        """Read the stored JSON. Use expand_chunks when reviewing the evidence."""
        return json.loads(self.path(request_id).read_text(encoding='utf-8'))

    def compact(self, record):
        trace = record.get('debug')
        if not isinstance(trace, dict) or record.get('schema') == REFERENCE_SCHEMA:
            return record
        expected_digest = trace.get('runtime', {}).get('config', {}).get('index', {}).get('chunks_sha256')
        if not expected_digest:
            return record
        candidates = [c for group in chunk_lists(trace) for c in group]
        chunks = self.corpus.lookup({c['id'] for c in candidates}, expected_digest)
        if not chunks or any(chunks.get(c['id']) != {'text': c.get('text'), 'metadata': c.get('metadata')}
                             for c in candidates):
            return record
        stored_trace = deepcopy(trace)
        for group in chunk_lists(stored_trace):
            for index, chunk in enumerate(group):
                group[index] = {key: value for key, value in chunk.items() if key not in {'text', 'metadata'}}
        return {**record, 'schema': REFERENCE_SCHEMA, 'chunk_corpus_sha256': expected_digest,
                'debug': stored_trace}

    def expand_chunks(self, record):
        """Restore text and metadata from the pinned corpus, leaving the file untouched."""
        if record.get('schema') != REFERENCE_SCHEMA:
            return record
        trace = deepcopy(record['debug'])
        ids = {chunk['id'] for group in chunk_lists(trace) for chunk in group}
        chunks = self.corpus.lookup(ids, record['chunk_corpus_sha256'])
        for group in chunk_lists(trace):
            for chunk in group:
                chunk.update(chunks.get(chunk['id'], {}))
        expanded = {**record, 'debug': trace}
        if missing := ids - chunks.keys():
            expanded['unresolved_chunk_ids'] = sorted(missing)
        return expanded

    def begin(self, question, history, conversation_id, supports_debug, options=None):
        return {'schema': FULL_SCHEMA, 'request_id': str(uuid.uuid4()),
                'conversation_id': conversation_id, 'created_at': timestamp(), 'game': 'Skyrim',
                'question': question, 'history_before': list(history), 'status': 'pending',
                'answer': None, 'sources_markdown': '', 'debug': None,
                'server_supports_debug': supports_debug,
                'client': {'version': '0.3.0', **(options or {'candidates': 40, 'top_n': 5})},
                'annotation': {'rating': 'unrated', 'comment': '', 'updated_at': None},
                'annotation_history': [],
                'reference_status': 'unreviewed_user_feedback_not_golden_set'}

    def annotate(self, record, rating, comment):
        if rating not in RATINGS:
            raise ValueError('Unknown feedback label')
        current = record['annotation']
        if current['rating'] == rating and current['comment'] == comment:
            return
        annotation = {'rating': rating, 'comment': comment[:4000], 'updated_at': timestamp()}
        record['annotation'] = annotation
        record['annotation_history'].append(annotation.copy())

    def recent(self, limit=40):
        records = []
        paths = sorted(self.directory.glob('*.json'), key=lambda p: p.stat().st_mtime, reverse=True)
        for path in paths[:limit]:
            try:
                record = self.read(path.stem)
                if record.get('schema') in {FULL_SCHEMA, REFERENCE_SCHEMA}:
                    records.append(record)
            except (OSError, ValueError):
                continue
        return list(reversed(records))
