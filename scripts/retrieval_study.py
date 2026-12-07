"""Compare Skyrim retrieval variants on a fixed split, without generating answers."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from tes_rag.config import load_settings
from tes_rag.data import Chunk
from tes_rag.evaluation import require, sha256
from tes_rag.evaluation_run import read_dataset, run_evaluation
from tes_rag.localized_names import CATALOG_PATH
from tes_rag.pipeline import RAGPipeline
from tes_rag.skyrim_index import load_embeddings, load_prepared, save_json

VARIANTS = {
    "baseline": ("baseline", False),
    "aliases": ("aliases", False),
    "standalone": ("standalone", False),
    "english": ("english", False),
    "multi_query": ("multi_query", False),
    "hybrid": ("aliases", True),
}


class ExportedDenseIndex:
    """Exact cosine search over the already indexed, normalized Skyrim vectors."""

    def __init__(self, settings, folder):
        _, self.chunks, signature = load_prepared(settings.root)
        require(signature["chunks_sha256"] == settings.config["index"]["chunks_sha256"],
                "The local vectors do not match the runtime corpus.")
        require(signature["model_revision"] == settings.config["models"]["embedding_revision"],
                "The local vectors do not match the runtime embedding revision.")
        self.vectors = load_embeddings(folder, self.chunks, signature)
        self.provenance = {"kind": "exact_cosine_export", "signature": signature,
                           "embedding_manifest_sha256": sha256(folder / "embedding-manifest.json")}

    def search(self, vector, limit):
        scores = self.vectors @ vector
        indices = np.argsort(-scores, kind="stable")[:limit]
        return [Chunk(self.chunks[i]["id"], self.chunks[i]["page_content"],
                      self.chunks[i]["metadata"], float(scores[i])) for i in indices]


class SharedPipeline:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.skyrim_names = pipeline.skyrim_names
        self.dense_index = pipeline.dense_index
        self.embedder = pipeline.embedder
        self.reranker = pipeline.reranker

    def retrieve_question(self, *args, **kwargs):
        return self.pipeline.retrieve_question(*args, **kwargs)

    def answer(self, *args, **kwargs):
        return self.pipeline.answer(*args, **kwargs)

    def close(self):
        pass  # The suite owns the shared model and search resources.


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default=None)
    parser.add_argument("--embeddings", type=Path,
                        help="Use exact cosine over the verified export; otherwise use live Qdrant.")
    parser.add_argument("--variant", choices=VARIANTS, action="append")
    parser.add_argument("--selection", type=Path, help="Frozen dev choice, required for test")
    args = parser.parse_args()
    dataset = read_dataset(args.dataset, "Skyrim")
    split = dataset["metadata"].get("split")
    if split == "test":
        if not args.selection or args.variant:
            parser.error("Use --selection and omit --variant for held-out test.")
        selection = json.loads(args.selection.read_bytes())
        require(selection.get("catalog_sha256"), "Repeat development with the current Skyrim names catalog.")
        require(selection["development_dataset_sha256"] != dataset["sha256"],
                "Development and test must be different datasets.")
        winner = selection["variant"]
        control = selection.get("control", "baseline" if winner == "aliases" else "aliases")
        require(winner in VARIANTS and control in VARIANTS and winner != control,
                "The frozen selection must contain distinct known variants.")
        variants = [control, winner]
    else:
        require(split == "development" and not args.selection, "Invalid split/selection.")
        variants = list(dict.fromkeys(args.variant or VARIANTS))
    require(not args.output.exists() or not any(args.output.iterdir()), "Use an empty output directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    settings = load_settings(game="Skyrim")
    settings.config.setdefault("query", {})["mode"] = "aliases"
    settings.config["query"]["rerank_language"] = "original"
    settings.config["retrieval"]["hybrid"] = False
    require((settings.root / CATALOG_PATH).is_file() or variants == ["baseline"],
            "The Skyrim names catalog is required for variants with aliases.")
    started = time.perf_counter()
    dense = ExportedDenseIndex(settings, args.embeddings) if args.embeddings else None
    pipeline = RAGPipeline(settings, device=args.device, generation_enabled=False, dense_index=dense)
    catalog_sha256 = getattr(pipeline.skyrim_names, "checksum", None)
    loaded = time.perf_counter() - started
    summaries = {}
    try:
        if split == "test":
            require(selection["catalog_sha256"] == catalog_sha256, "Development used a different Skyrim names catalog.")
        for name in variants:
            mode, hybrid = VARIANTS[name]
            settings.config["query"]["mode"] = mode
            settings.config["retrieval"]["hybrid"] = hybrid
            pipeline.query_preparer.cache.clear()
            print(f"Starting {name} on {split}", flush=True)
            summaries[name] = run_evaluation(
                settings, dataset, args.output / name, mode="retrieval", device=args.device,
                candidates=40, top_n=5, pipeline_factory=lambda *a, **k: SharedPipeline(pipeline),
            )
    finally:
        pipeline.close()
    report = {
        "dataset_sha256": dataset["sha256"], "catalog_sha256": catalog_sha256,
        "split": split, "device": args.device,
        "index": dense.provenance if dense else {"kind": "qdrant", "collection": settings.collection},
        "load_seconds": loaded,
        "variants": {name: {key: summary[key] for key in (
            "failures", "query_preparation_fallbacks", "known_retrieval", "latency_seconds", "model_versions",
        )} for name, summary in summaries.items()},
    }
    if split == "test":
        report["selection"] = selection
    save_json(args.output / "study-report.json", report)
    if any(summary["failures"] for summary in summaries.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
