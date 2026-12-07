"""CPU BM25 experiment over the same prepared chunks; no dense reindexing."""
from __future__ import annotations

import json

from .data import Chunk, file_hash, load_chunks


def reciprocal_rank_fusion(branches: list[list[Chunk]], limit: int, k: int = 60):
    scores, chunks = {}, {}
    for branch in branches:
        seen = set()
        for rank, chunk in enumerate(branch, 1):
            if chunk.id in seen:
                continue
            seen.add(chunk.id)
            chunks.setdefault(chunk.id, chunk)
            scores[chunk.id] = scores.get(chunk.id, 0) + 1 / (k + rank)
    # Stable ties follow branch/rank order. Different sections retain different IDs.
    return [chunks[key] for key in sorted(scores, key=lambda key: -scores[key])[:limit]]


class LexicalIndex:
    def __init__(self, settings, chunks=None):
        import bm25s

        if chunks is None:
            if settings.game == "Skyrim":
                if file_hash(settings.data_path) != settings.config["index"]["chunks_sha256"]:
                    raise ValueError("BM25 corpus differs from the dense index snapshot")
                with settings.data_path.open(encoding="utf-8") as stream:
                    rows = [json.loads(line) for line in stream if line.strip()]
                chunks = [Chunk(row["id"], row["page_content"], row["metadata"]) for row in rows]
            else:
                chunks = load_chunks(settings.data_path, **settings.config["chunking"])
            if len(chunks) != settings.config["expected_chunks"]:
                raise ValueError("BM25 corpus has an unexpected chunk count")
        if not chunks or any(c.metadata.get("game") != settings.game for c in chunks):
            raise ValueError("BM25 corpus empty or contains another game")
        if len({c.id for c in chunks}) != len(chunks):
            raise ValueError("Duplicate BM25 chunk IDs")
        self.chunks = chunks
        texts = [c.metadata.get("title", "") + "\n" + c.text for c in chunks]
        tokens = bm25s.tokenize(texts, stopwords="en", show_progress=False)
        self.model = bm25s.BM25(method="lucene", k1=1.5, b=0.75, backend="numpy")
        self.model.index(tokens, show_progress=False)

    def search(self, query, limit):
        import bm25s

        tokens = bm25s.tokenize([query], stopwords="en", show_progress=False)
        ids, scores = self.model.retrieve(tokens, k=min(limit, len(self.chunks)),
            show_progress=False, n_threads=1, backend_selection="numpy")
        return [self.chunks[int(i)] for i, score in zip(ids[0], scores[0], strict=True) if score > 0]
