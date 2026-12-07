from __future__ import annotations

from .config import Settings


def select_device(configured: str = "auto") -> str:
    import torch

    if configured != "auto":
        return configured
    return "cuda:0" if torch.cuda.is_available() else "cpu"


class Embedder:
    def __init__(self, settings: Settings, device: str | None = None):
        import torch
        from sentence_transformers import SentenceTransformer

        config = settings.config["models"]
        self.name = config["embedding"]
        self.device = device or select_device(config["device"])
        if self.device == "cpu":
            torch.set_num_threads(min(6, torch.get_num_threads()))
        self.model = SentenceTransformer(self.name, device=self.device,
                                         revision=config.get("embedding_revision"))
        self.model.max_seq_length = config["max_sequence_length"]
        self.revision = config.get("embedding_revision")
        if self.device.startswith("cuda"):
            self.model.half()
        self.batch_size = config["embedding_batch_size"]

    def encode(self, texts: list[str]):
        return self.model.encode(
            texts, normalize_embeddings=True, batch_size=self.batch_size,
            show_progress_bar=False, convert_to_numpy=True,
        ).astype("float32")


class Reranker:
    def __init__(self, settings: Settings, device: str | None = None):
        from sentence_transformers import CrossEncoder

        config = settings.config["models"]
        self.name = config["reranker"]
        self.revision = config.get("reranker_revision")
        self.model = CrossEncoder(
            self.name, device=device or select_device(config["device"]),
            max_length=config["max_sequence_length"], revision=self.revision,
        )
        if self.model.device.type == "cuda":
            self.model.model.half()
        self.batch_size = config["reranker_batch_size"]

    def score(self, query: str, chunks: list):
        return self.model.predict(
            [(query, chunk.text) for chunk in chunks], batch_size=self.batch_size,
            show_progress_bar=False,
        )
