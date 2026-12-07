"""Public, credential-free provenance for one explicitly requested diagnostic answer."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def runtime_info(settings, *, answer_generator=None, query_generator=None, catalog_sha256=None):
    files = sorted(Path(__file__).parent.glob('*.py'))
    digest = hashlib.sha256()
    for path in files:
        digest.update(path.name.encode('utf-8'))
        digest.update(path.read_bytes())
    # Never serialize Settings itself: it contains Qdrant credentials.
    config = {k: settings.config[k] for k in
              ('game', 'collection', 'expected_chunks', 'models', 'retrieval',
               'generation', 'query', 'index', 'chunking') if k in settings.config}
    digest.update(json.dumps(config, sort_keys=True, ensure_ascii=False).encode('utf-8'))
    if catalog_sha256:
        digest.update(catalog_sha256.encode('ascii'))
    return {'fingerprint': digest.hexdigest(), 'config': config,
            'catalog_sha256': catalog_sha256,
            'answer_generator': getattr(answer_generator, 'info', None),
            'query_generator': getattr(query_generator, 'info', None),
            'dense_score_kind': 'Qdrant cosine similarity; not a probability',
            'reranker_score_kind': 'reranker raw score; not a probability'}
