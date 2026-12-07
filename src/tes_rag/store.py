from __future__ import annotations

from qdrant_client import QdrantClient, models

from .config import Settings
from .data import Chunk

VECTOR_SIZE = 1024


def connect(settings: Settings) -> QdrantClient:
    settings.require_qdrant()
    return QdrantClient(
        url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=120,
    )


def validate_collection(client: QdrantClient, settings: Settings, require_data: bool = True):
    info = client.get_collection(settings.collection)
    vector = info.config.params.vectors
    if not isinstance(vector, models.VectorParams):
        raise ValueError("Ожидался один безымянный dense-вектор. Используйте новую коллекцию.")
    if vector.size != VECTOR_SIZE or vector.distance != models.Distance.COSINE:
        raise ValueError("Коллекция несовместима: нужны BGE-M3, 1024 измерения и Cosine.")
    if require_data and not info.points_count:
        raise ValueError("Коллекция пуста. Сначала выполните tes-rag ingest.")
    if require_data:
        expected = settings.config.get("expected_chunks")
        actual = client.count(settings.collection, exact=True).count
        if expected is not None and actual != expected:
            raise ValueError(f"Индекс загружен не полностью: {actual}/{expected}. Продолжите ingest.")
        points, _ = client.scroll(settings.collection, limit=1, with_payload=True)
        provenance = points[0].payload.get("ingestion", {})
        config = settings.config
        common_mismatch = (provenance.get("model") != config["models"]["embedding"]
                or provenance.get("max_sequence_length") != config["models"]["max_sequence_length"]
                or provenance.get("normalized") is not True)
        if settings.game == "Skyrim":
            expected_index = {**config["index"], "game": "Skyrim", "vector_size": VECTOR_SIZE,
                              "model_revision": config["models"]["embedding_revision"]}
            mismatch = common_mismatch or any(provenance.get(k) != v for k, v in expected_index.items())
        else:
            mismatch = common_mismatch or provenance.get("chunking") != config["chunking"]
        if mismatch:
            raise ValueError("Параметры коллекции не совпадают с конфигурацией модели/чанкинга.")
    return info


def search(client: QdrantClient, settings: Settings, vector: list[float], limit: int):
    points = client.query_points(
        collection_name=settings.collection, query=vector, limit=limit, with_payload=True,
    ).points
    chunks = [
        Chunk(str(p.id), p.payload["page_content"], p.payload["metadata"], float(p.score))
        for p in points
    ]
    if any(c.metadata.get("game") != settings.game for c in chunks):
        raise ValueError("Коллекция вернула источник из другой игры.")
    return chunks
