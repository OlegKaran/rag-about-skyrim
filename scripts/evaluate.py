"""Run a Skyrim or Oblivion evaluation with per-stage evidence traces."""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

from tes_rag.config import QUERY_MODES, ROOT, load_settings
from tes_rag.evaluation_run import read_dataset, run_evaluation
from tes_rag.localized_names import CATALOG_PATH


def main():
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", choices=["Skyrim", "Oblivion"])
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--mode", choices=["answer", "retrieval"], default="answer")
    parser.add_argument("--device", default=None)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int)
    parser.add_argument("--top-n", type=int)
    parser.add_argument("--query-mode", choices=QUERY_MODES)
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clarify", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--rerank-language", choices=["original", "english"])
    parser.add_argument("--evidence-policy", choices=["baseline", "precise_v1", "precise_v2"])
    parser.add_argument("--embeddings", type=Path, help="Verified Skyrim vector export in place of Qdrant")
    parser.add_argument("--official-names", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--compare-glossary", action="store_true", help="Run the same answer cases with and without names")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    if args.game == "Oblivion" and args.dataset is None:
        parser.error("--dataset is required for Oblivion.")
    dataset_path = args.dataset or ROOT / "data/evaluation/skyrim/pilot_v1.json"
    dataset = read_dataset(dataset_path, args.game)
    settings = load_settings(game=dataset["game"])
    if args.compare_glossary and (settings.game != "Skyrim" or args.mode != "answer"):
        parser.error("--compare-glossary requires Skyrim answer mode")
    for key, value in {"mode": args.query_mode, "rerank_language": args.rerank_language,
                       "clarify_unresolved": args.clarify}.items():
        if value is not None:
            settings.config.setdefault("query", {})[key] = value
    if args.hybrid is not None:
        settings.config["retrieval"]["hybrid"] = args.hybrid
    if args.evidence_policy is not None:
        settings.config["generation"]["evidence_policy"] = args.evidence_policy
    if args.official_names is not None:
        settings.config["generation"]["official_names"] = args.official_names
    if args.temperature is not None:
        if not math.isfinite(args.temperature) or args.temperature < 0:
            parser.error("--temperature must be finite and nonnegative")
        settings.config["generation"]["temperature"] = args.temperature
    if args.max_output_tokens is not None:
        if args.max_output_tokens < 1:
            parser.error("--max-output-tokens must be positive")
        settings.config["generation"]["max_output_tokens"] = args.max_output_tokens
    if args.compare_glossary or args.official_names or args.query_mode in {"aliases", "multi_query"}:
        if (settings.game != "Skyrim" or not (settings.root / CATALOG_PATH).is_file()
                or settings.config["generation"]["evidence_policy"] != "precise_v2"):
            parser.error("Для этого режима нужны официальный глоссарий Skyrim и precise_v2.")
    if args.output:
        output = args.output
    elif Path("/kaggle/working").exists():
        output = Path("/kaggle/working/evaluation")
    else:
        output = ROOT / "artifacts/evaluation" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    factory = None
    if args.embeddings:
        from retrieval_study import ExportedDenseIndex

        from tes_rag.pipeline import RAGPipeline
        if settings.game != "Skyrim":
            parser.error("--embeddings requires Skyrim")
        factory = partial(RAGPipeline, dense_index=ExportedDenseIndex(settings, args.embeddings))
    runs = [("without_names", False), ("with_names", True)] if args.compare_glossary else [("", None)]
    failures = 0
    for label, enabled in runs:
        if enabled is not None:
            settings.config["generation"]["official_names"] = enabled
        summary = run_evaluation(settings, dataset, output / label, mode=args.mode, device=args.device,
            limit=args.limit, seed=args.seed, candidates=args.candidates, top_n=args.top_n, pipeline_factory=factory)
        print(json.dumps({"output": str(output / label), "questions": summary["questions"],
                          "failures": summary["failures"],
                          "evidence_diagnostics": summary["evidence_diagnostics"]}, indent=2))
        failures += summary["failures"]
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
