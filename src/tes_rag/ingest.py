from __future__ import annotations

import json
import time

import numpy as np
from qdrant_client import models

from .config import Settings
from .data import file_hash, load_chunks
from .models import Embedder
from .store import VECTOR_SIZE, connect, validate_collection


def ingest(settings: Settings, device: str | None = None, batch_size: int = 32) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size должен быть положительным.")
    chunks = load_chunks(settings.data_path, **{
        "size": settings.config["chunking"]["size"],
        "overlap": settings.config["chunking"]["overlap"],
    })
    signature = {
        "dataset_sha256": file_hash(settings.data_path),
        "chunking": settings.config["chunking"],
        "model": settings.config["models"]["embedding"],
        "max_sequence_length": settings.config["models"]["max_sequence_length"],
        "normalized": True, "vector_size": VECTOR_SIZE, "schema": 1,
    }
    cache = settings.root / "artifacts/embeddings"
    cache.mkdir(parents=True, exist_ok=True)
    cache_manifest = cache / "manifest.json"
    if cache_manifest.exists() and json.loads(cache_manifest.read_text()) != signature:
        raise ValueError("Кэш относится к другому корпусу/модели. Переместите artifacts/embeddings.")
    cache_manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    client = connect(settings)
    embedder = None
    started = time.monotonic()
    try:
        if not client.collection_exists(settings.collection):
            client.create_collection(
                settings.collection,
                vectors_config=models.VectorParams(size=VECTOR_SIZE, distance=models.Distance.COSINE),
            )
        validate_collection(client, settings, require_data=False)
        # Keep collection schema compatible with the old LangChain payload.
        existing, _ = client.scroll(settings.collection, limit=1, with_payload=True)
        if existing:
            previous = existing[0].payload.get("ingestion")
            if previous != signature:
                raise ValueError("Коллекция содержит другой корпус/модель. Укажите новое имя в TOML.")
        print(f"Indexing {len(chunks)} chunks -> {settings.collection}", flush=True)
        for offset in range(0, len(chunks), batch_size):
            batch = chunks[offset:offset + batch_size]
            present = client.retrieve(settings.collection, ids=[c.id for c in batch], with_payload=False)
            known = {str(point.id) for point in present}
            missing = [c for c in batch if c.id not in known]
            if missing:
                vectors = []
                uncached = []
                for chunk in missing:
                    path = cache / f"{chunk.id}.npy"
                    if not path.exists():
                        uncached.append(chunk)
                if uncached:
                    if embedder is None:
                        embedder = Embedder(settings, device=device)
                    encoded = embedder.encode([c.text for c in uncached])
                    for chunk, vector in zip(uncached, encoded, strict=True):
                        path = cache / f"{chunk.id}.npy"
                        temporary = path.with_suffix(".tmp")
                        with temporary.open("wb") as stream:
                            np.save(stream, vector)
                        temporary.replace(path)
                for chunk in missing:
                    vector = np.load(cache / f"{chunk.id}.npy", allow_pickle=False)
                    if vector.shape != (VECTOR_SIZE,) or not np.isfinite(vector).all():
                        raise ValueError(f"Некорректный вектор: {chunk.id}")
                    vectors.append(vector.tolist())
                points = [
                    models.PointStruct(
                        id=c.id, vector=v,
                        payload={"page_content": c.text, "metadata": c.metadata, "ingestion": signature},
                    ) for c, v in zip(missing, vectors, strict=True)
                ]
                for attempt in range(4):
                    try:
                        client.upsert(settings.collection, points=points, wait=True)
                        break
                    except Exception:
                        if attempt == 3:
                            raise
                        time.sleep(2 ** attempt)
            print(f"Uploaded/verified {min(offset + batch_size, len(chunks))}/{len(chunks)}", flush=True)
        count = client.count(settings.collection, exact=True).count
        if count != len(chunks):
            raise RuntimeError(f"Ожидалось {len(chunks)} точек, в Qdrant {count}.")
        report = {**signature, "collection": settings.collection, "points": count,
                  "seconds": round(time.monotonic() - started, 2), "complete": True}
        output = settings.root / "artifacts/ingestion-report.json"
        output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        return report
    finally:
        client.close()
