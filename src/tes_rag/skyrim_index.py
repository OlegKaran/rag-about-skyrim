"""Embedding and resumable indexing of already prepared Skyrim chunks (no re-splitting)."""
from __future__ import annotations

import hashlib
import json
import time
import tomllib
import uuid
from pathlib import Path

import numpy as np

SMOKE_QUERIES = [
    "Where can I find a Speech trainer in Skyrim?",
    "How do I start the quest A Blade in the Dark?",
    "Where can I gather blue mountain flowers?",
    "What is the base damage of a Daedric sword?",
    "How can I fix bugs in the Blood on the Ice quest?",
]


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def save_json(path: Path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def load_prepared(root: Path, config_path: Path | None = None):
    with (config_path or root / "configs/skyrim_index.toml").open("rb") as stream:
        config = tomllib.load(stream)
    manifest_path = root / config["preparation_manifest"]
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    path = root / config["chunks"]
    if not manifest["complete"] or sha_file(path) != manifest["output_files"]["chunks"]["sha256"]:
        raise ValueError("Prepared Skyrim corpus is incomplete or its checksum has changed")
    with path.open(encoding="utf-8") as stream:
        chunks = [json.loads(line) for line in stream if line.strip()]
    if len(chunks) != manifest["chunks"] or len({c["id"] for c in chunks}) != len(chunks):
        raise ValueError("Prepared chunk count or unique IDs do not match the manifest")
    for chunk in chunks:
        uuid.UUID(chunk["id"])
        if chunk["metadata"]["game"] != "Skyrim":
            raise ValueError("Refusing to index a non-Skyrim chunk")
    if config["collection"] == "oblivion_lore":
        raise ValueError("Refusing to write Skyrim to the Oblivion collection")
    embedding = config["embedding"]
    if embedding["max_sequence_length"] < manifest["token_budget"]["observed_maximum"]:
        raise ValueError("Embedding model would truncate prepared chunks")
    signature = {
        "schema": "skyrim-dense-index-v1", "game": "Skyrim",
        "chunks_sha256": manifest["output_files"]["chunks"]["sha256"],
        "preparation_manifest_sha256": sha_file(manifest_path),
        "model": embedding["model"], "model_revision": embedding["revision"],
        "tokenizer_sha256": manifest["token_budget"]["tokenizer_sha256"],
        "vector_size": embedding["vector_size"], "normalized": True,
        "max_sequence_length": embedding["max_sequence_length"],
        "inference_dtype": "float16", "storage_dtype": "float32", "count": len(chunks),
    }
    return config, chunks, signature


def normalize(vectors, dimension):
    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[1] != dimension or not np.isfinite(vectors).all():
        raise ValueError("Invalid dense embedding matrix")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if (norms < 1e-8).any():
        raise ValueError("Zero embedding vector")
    return vectors / norms


class GPUEncoder:
    def __init__(self, config, signature):
        import torch
        from huggingface_hub import hf_hub_download
        from sentence_transformers import SentenceTransformer

        devices = [f"cuda:{i}" for i in range(torch.cuda.device_count())]
        if not devices:
            raise RuntimeError("Enable GPU in Kaggle. CPU fallback is intentionally not automatic.")
        tokenizer = Path(hf_hub_download(config["model"], "tokenizer.json", revision=config["revision"]))
        if sha_file(tokenizer) != signature["tokenizer_sha256"]:
            raise ValueError("Pinned model tokenizer differs from the chunking tokenizer")
        torch.set_num_threads(2)
        self.model = SentenceTransformer(config["model"], revision=config["revision"], device="cpu")
        self.model.max_seq_length = config["max_sequence_length"]
        self.model.half()
        self.pool = self.model.start_multi_process_pool(target_devices=devices) if len(devices) > 1 else None
        if not self.pool:
            self.model.to(devices[0])
        self.batch_size = config["batch_size"]
        self.devices = devices
        print(f"BGE-M3 loaded, devices={devices}, FP16 inference", flush=True)

    def encode(self, texts):
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False,
                                 pool=self.pool, chunk_size=128)

    def close(self):
        if self.pool:
            self.model.stop_multi_process_pool(self.pool)


def encode_prepared(root: Path, output: Path, config_path=None, encoder_factory=GPUEncoder):
    config, chunks, signature = load_prepared(root, config_path)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "embedding-manifest.json"
    state = json.loads(checkpoint.read_text(encoding="utf-8")) if checkpoint.exists() else None
    if state and state["signature"] != signature:
        raise ValueError("Embedding cache belongs to another prepared corpus/model revision")
    if state and state["complete"]:
        checked = load_embeddings(output, chunks, signature)
        del checked
        print("Existing embedding artifact already complete and verified", flush=True)
        return state
    vector_path = output / "vectors.npy"
    count, dimension = len(chunks), signature["vector_size"]
    if state:
        vectors = np.load(vector_path, mmap_mode="r+", allow_pickle=False)
        if vectors.shape != (count, dimension) or vectors.dtype != np.float32:
            raise ValueError("Embedding cache has invalid shape/dtype")
        completed = state["completed_rows"]
        if not 0 <= completed <= count:
            raise ValueError("Invalid embedding checkpoint")
    else:
        vectors = np.lib.format.open_memmap(vector_path, mode="w+", dtype="float32", shape=(count, dimension))
        completed = 0
        state = {"signature": signature, "completed_rows": 0, "complete": False}
        save_json(checkpoint, state)
    started = time.monotonic()
    encoder = None
    try:
        step = config["embedding"]["checkpoint_rows"]
        for offset in range(completed, count, step):
            if encoder is None:
                encoder = encoder_factory(config["embedding"], signature)
            texts = [c["page_content"] for c in chunks[offset:offset + step]]
            encoded = normalize(encoder.encode(texts), dimension)
            if len(encoded) != len(texts):
                raise ValueError("Encoder returned a different number of rows")
            vectors[offset:offset + len(texts)] = encoded
            vectors.flush()
            state.update(completed_rows=offset + len(texts), complete=False)
            save_json(checkpoint, state)
            print(f"Encoded {state['completed_rows']}/{count}; elapsed={time.monotonic()-started:.0f}s", flush=True)
        if not (state.get("complete") and all((output / p).exists() for p in [
            "ids.json", "queries.json", "query-vectors.npy",
        ])):
            if encoder is None:
                encoder = encoder_factory(config["embedding"], signature)
            query_vectors = normalize(encoder.encode(SMOKE_QUERIES), dimension)
            np.save(output / "query-vectors.npy", query_vectors, allow_pickle=False)
            save_json(output / "queries.json", SMOKE_QUERIES)
            save_json(output / "ids.json", [c["id"] for c in chunks])
        state.update(complete=True, seconds=round(time.monotonic() - started, 2))
        state["files"] = {name: sha_file(output / name) for name in [
            "vectors.npy", "ids.json", "queries.json", "query-vectors.npy",
        ]}
        save_json(checkpoint, state)
        print(f"Embedding artifact complete: {count} x {dimension}", flush=True)
    finally:
        if encoder:
            encoder.close()
        del vectors
    return state


def load_embeddings(output, chunks, signature):
    manifest = json.loads((output / "embedding-manifest.json").read_text(encoding="utf-8"))
    if not manifest["complete"] or manifest["signature"] != signature:
        raise ValueError("Embedding artifact is incomplete or belongs to another corpus/model")
    for name, expected in manifest["files"].items():
        if sha_file(output / name) != expected:
            raise ValueError(f"Embedding artifact checksum mismatch: {name}")
    ids = json.loads((output / "ids.json").read_text(encoding="utf-8"))
    if ids != [c["id"] for c in chunks]:
        raise ValueError("Embedding rows do not match prepared chunk IDs/order")
    vectors = np.load(output / "vectors.npy", mmap_mode="r", allow_pickle=False)
    if vectors.shape != (len(chunks), signature["vector_size"]) or vectors.dtype != np.float32:
        raise ValueError("Invalid embedding matrix shape/dtype")
    for offset in range(0, len(vectors), 512):
        part = vectors[offset:offset + 512]
        if not np.isfinite(part).all() or not np.allclose(np.linalg.norm(part, axis=1), 1, atol=1e-4):
            raise ValueError("Non-finite or non-normalized embeddings")
    return vectors


def retry(operation):
    for attempt in range(5):
        try:
            return operation()
        except (ValueError, AssertionError):
            raise
        except Exception:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)


def upload_prepared(root: Path, embeddings: Path, config_path=None, client=None):
    from qdrant_client import QdrantClient, models

    config, chunks, signature = load_prepared(root, config_path)
    vectors = load_embeddings(embeddings, chunks, signature)
    own_client = client is None
    if own_client:
        import os

        from dotenv import load_dotenv

        load_dotenv(root / ".env")
        client = QdrantClient(url=os.environ["QDRANT_URL"], api_key=os.environ["QDRANT_API_KEY"],
                              timeout=120, prefer_grpc=config["upload"]["prefer_grpc"])
    name = config["collection"]
    started = time.monotonic()
    try:
        if not retry(lambda: client.collection_exists(name)):
            client.create_collection(name, vectors_config=models.VectorParams(
                size=signature["vector_size"], distance=models.Distance.COSINE, on_disk=True),
                hnsw_config=models.HnswConfigDiff(on_disk=True), on_disk_payload=True)
        info = client.get_collection(name)
        vector_config = info.config.params.vectors
        if (not isinstance(vector_config, models.VectorParams) or
                vector_config.size != signature["vector_size"] or vector_config.distance != models.Distance.COSINE):
            raise ValueError("Existing Skyrim collection has incompatible vector settings")
        existing, _ = client.scroll(name, limit=1, with_payload=True)
        if existing and existing[0].payload.get("ingestion") != signature:
            raise ValueError("Existing collection contains another corpus/model; nothing was overwritten")
        for field in ["metadata.game", "metadata.page_type", "metadata.article_id", "metadata.section_id"]:
            if field not in info.payload_schema:
                client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD, wait=True)
        uploaded = 0
        size = config["upload"]["batch_size"]
        for offset in range(0, len(chunks), size):
            batch = chunks[offset:offset + size]
            ids = [c["id"] for c in batch]
            present = retry(lambda ids=ids: client.retrieve(name, ids=ids, with_payload=["ingestion"],
                                                           with_vectors=False))
            if any(p.payload.get("ingestion") != signature for p in present):
                raise ValueError("Existing point has incompatible provenance")
            known = {str(p.id) for p in present}
            points = [models.PointStruct(id=c["id"], vector=vectors[offset + i].tolist(),
                       payload={"page_content": c["page_content"], "metadata": c["metadata"], "ingestion": signature})
                      for i, c in enumerate(batch) if c["id"] not in known]
            if points:
                retry(lambda points=points: client.upsert(name, points=points, wait=True))
                uploaded += len(points)
            if offset % (size * 8) == 0 or offset + size >= len(chunks):
                print(f"Uploaded/verified {min(offset+size,len(chunks))}/{len(chunks)}", flush=True)
        actual = client.count(name, exact=True).count
        if actual != len(chunks):
            raise ValueError(f"Unexpected collection size: {actual} != {len(chunks)}")
        expected = {c["id"]: c for c in chunks}
        seen = set()
        next_offset = None
        while True:
            page, next_offset = retry(lambda cursor=next_offset: client.scroll(
                name, limit=256, offset=cursor, with_payload=True, with_vectors=False))
            for point in page:
                identity = str(point.id)
                source = expected.get(identity)
                if (source is None or point.payload.get("ingestion") != signature or
                        point.payload.get("metadata") != source["metadata"] or
                        point.payload.get("page_content") != source["page_content"]):
                    raise ValueError(f"Remote payload verification failed: {identity}")
                seen.add(identity)
            if next_offset is None:
                break
        if seen != set(expected):
            raise ValueError("Remote collection is missing prepared IDs")
        sample = client.retrieve(name, ids=[c["id"] for c in chunks[::max(1,len(chunks)//16)]],
                                 with_vectors=True, with_payload=False)
        by_id = {c["id"]: i for i, c in enumerate(chunks)}
        for point in sample:
            vector = np.asarray(point.vector, dtype=np.float32)
            cached = vectors[by_id[str(point.id)]]
            if vector.shape != (signature["vector_size"],) or not np.isfinite(vector).all():
                raise ValueError("Invalid remote vector")
            if not np.isclose(np.dot(vector, cached), 1, atol=1e-4):
                raise ValueError("Remote vector does not match the computed embedding")
        queries = json.loads((embeddings / "queries.json").read_text(encoding="utf-8"))
        query_vectors = np.load(embeddings / "query-vectors.npy", allow_pickle=False)
        retrieval = []
        for query, vector in zip(queries, query_vectors, strict=True):
            hits = client.query_points(name, query=vector.tolist(), limit=3, with_payload=True).points
            retrieval.append({"query": query, "hits": [{
                "id": str(p.id), "score": p.score, "title": p.payload["metadata"]["title"],
                "section_path": p.payload["metadata"]["section_path"],
                "source_url": p.payload["metadata"]["source_url"],
                "excerpt": p.payload["page_content"][:650],
            } for p in hits]})
        report = {"collection": name, "points": actual, "uploaded_this_run": uploaded,
                  "all_ids_and_payloads_verified": True, "sampled_vectors_verified": len(sample),
                  "signature": signature, "retrieval_smoke": retrieval,
                  "seconds": round(time.monotonic()-started, 2), "complete": True}
        destination = root / "artifacts/skyrim"
        destination.mkdir(parents=True, exist_ok=True)
        save_json(destination / "ingestion-report.json", report)
        print(f"Verified Skyrim collection: {actual} points, all payloads match", flush=True)
        return report
    finally:
        if own_client:
            client.close()
