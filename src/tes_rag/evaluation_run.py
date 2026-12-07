"""Evaluation orchestration. References are diagnostics, never model inputs."""
from __future__ import annotations

import ast
import csv
import hashlib
import importlib.metadata
import json
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

from .evaluation import quote_present, require, sha256
from .generation import GeneratorError


def read_dataset(path: Path, game: str | None = None) -> dict:
    if path.suffix.lower() == ".csv":
        with path.open(encoding="utf-8-sig", newline="") as stream:
            raw = list(csv.DictReader(stream))
        for row in raw:
            row["reference_contexts"] = ast.literal_eval(row["reference_contexts"])
    else:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, dict):
        require(raw.get("schema") == "tes-golden-set-v1", "Unsupported evaluation schema")
        dataset_game = raw["game"]
        require(game is None or game == dataset_game, "Dataset and requested game differ")
        rows = raw["cases"]
        metadata = {k: v for k, v in raw.items() if k != "cases"}
    else:
        require(isinstance(raw, list), "Expected an evaluation object or legacy array")
        dataset_game = game or "Oblivion"
        rows = raw
        metadata = {"schema": "legacy", "dataset_id": path.stem,
                    "provenance_status": "legacy references not independently verified"}
    require(dataset_game in {"Skyrim", "Oblivion"}, "Unsupported game")
    require(isinstance(rows, list) and bool(rows), "Evaluation dataset is empty")
    cases, seen = [], set()
    for index, row in enumerate(rows, 1):
        case = {"id": f"legacy-{index:03}", "history": [], "expected_behavior": "answer", **row}
        require(isinstance(case["id"], str) and case["id"] not in seen, "Duplicate/invalid case ID")
        seen.add(case["id"])
        require(isinstance(case.get("user_input"), str) and bool(case["user_input"].strip()),
                "Missing question")
        require(case["expected_behavior"] in {"answer", "refuse", "clarify"}, "Invalid behavior")
        require(isinstance(case["history"], list) and all(
            isinstance(m, dict) and m.get("role") in {"user", "assistant"}
            and isinstance(m.get("content"), str) for m in case["history"]), "Invalid history")
        require(isinstance(case.get("reference_contexts"), list) and all(
            isinstance(c, str) for c in case["reference_contexts"]), "Invalid reference contexts")
        if metadata["schema"] != "legacy":
            require(case.get("review", {}).get("status") in {"assistant_reviewed", "human_reviewed"},
                    f"Unreviewed case cannot be evaluated: {case['id']}")
            require(isinstance(case.get("evidence"), list), "Missing evidence labels")
        cases.append(case)
    return {"game": dataset_game, "metadata": metadata, "sha256": sha256(path), "cases": cases}


def context_coverage(reference_contexts, retrieved):
    """Legacy lexical diagnostic; not factuality or retrieval recall."""
    def tokens(text):
        return set(re.findall(r"\w+", text.lower()))
    expected = tokens(" ".join(reference_contexts))
    return len(expected & tokens(" ".join(retrieved))) / len(expected) if expected else None


def evidence_diagnostic(case: dict, sources: list[dict]) -> dict | None:
    evidence = case.get("evidence", [])
    if not evidence or case["expected_behavior"] != "answer":
        return None
    ranks, matches = {}, {}
    for item in evidence:
        found = [
            (rank, source["id"]) for rank, source in enumerate(sources, 1)
            if source["metadata"].get("article_id") == item["article_id"]
            and (source["id"] in item["chunk_ids"] or quote_present(item["quote"], source["text"]))
        ]
        if found:
            ranks[item["id"]] = found[0][0]
            matches[item["id"]] = [chunk_id for _, chunk_id in found]
    facts = case.get("required_facts", [])
    supported = sum(all(e in ranks for e in f["evidence_ids"]) for f in facts)
    seed = {chunk_id for item in evidence for chunk_id in item["chunk_ids"]}
    retrieved = {source["id"] for source in sources}
    return {"matched_evidence": matches, "first_ranks": ranks,
            "missing_evidence": [e["id"] for e in evidence if e["id"] not in ranks],
            "known_evidence_coverage": len(ranks) / len(evidence),
            "all_known_evidence_found": len(ranks) == len(evidence),
            "known_chunk_hit": bool(seed & retrieved),
            "known_chunk_recall": len(seed & retrieved) / len(seed) if seed else None,
            "required_fact_evidence_coverage": supported / len(facts) if facts else None,
            "scope": "Known source labels/verbatim alternatives only; not answer correctness."}


def latency_summary(values):
    if not values:
        return None
    return {"count": len(values), "mean": statistics.mean(values), "median": statistics.median(values),
            "p95": statistics.quantiles(values, n=20, method="inclusive")[-1] if len(values) > 1
            else values[0]}


def usage_summary(records):
    groups = {}
    for record in records:
        trace = record["trace"]
        phases = {"answer": trace.get("generation_attempts", []), "query": trace.get(
            "query_preparation", {}).get("generation_attempts", [])}
        for phase, attempts in phases.items():
            for attempt in attempts:
                key = (phase, attempt.get("backend"), attempt.get("model"))
                group = groups.setdefault(key, {"phase": phase, "backend": key[1], "model": key[2],
                                                "calls": 0, "failures": 0, "seconds": 0.0, "costs": []})
                group["calls"] += 1
                group["failures"] += "error" in attempt
                group["seconds"] += attempt.get("seconds", 0.0)
                for field, value in attempt.get("usage", {}).items():
                    if value is not None:
                        totals = group.setdefault("tokens", {}).setdefault(field, {"total": 0, "calls": 0})
                        totals["total"] += value
                        totals["calls"] += 1
                if attempt.get("cost"):
                    group["costs"].append(attempt["cost"])
    return list(groups.values())


def known_retrieval_summary(results, cases_by_id, candidates, top_n):
    stages = {f"pre_reranker@{candidates}": ("fused_candidates", candidates)}
    for k in sorted({3, 5, 8, 10, top_n}):
        if k > candidates:
            continue
        stages[f"post_reranker@{k}"] = ("reranked_candidates", k)
    summary = {}
    for stage, (key, k) in stages.items():
        metrics = [evidence_diagnostic(cases_by_id[r["case_id"]], r["trace"][key][:k])
                   for r in results if not r["error"] and key in r["trace"]]
        comparable = [m for m in metrics if m is not None]
        values = {output_key: [m[metric] for m in comparable if m[metric] is not None]
                  for output_key, metric in [("hit", "known_chunk_hit"), ("recall", "known_chunk_recall"),
                                             ("fact_coverage", "required_fact_evidence_coverage")]}
        summary[stage] = {
            "labeled_cases": len(comparable), "without_evidence": len(metrics) - len(comparable),
            **{name: statistics.mean(items) if items else None for name, items in values.items()},
        }
    return summary


def model_versions(pipeline):
    models = {}
    for name in ("embedder", "reranker"):
        wrapper = getattr(pipeline, name, None)
        if wrapper is None:
            continue
        model = getattr(wrapper, "model", None)
        device = getattr(model, "device", getattr(wrapper, "device", None))
        config = getattr(getattr(model, "model", model), "config", None)
        models[name] = {"name": getattr(wrapper, "name", None),
                        "device": str(device) if device is not None else None,
                        "revision": getattr(config, "_commit_hash", None) or getattr(wrapper, "revision", None)}
    return models


def code_fingerprint(root: Path) -> str:
    digest = hashlib.sha256()
    paths = sorted((root / "src/tes_rag").rglob("*.py"))
    paths += sorted((root / "configs").glob("*.toml"))
    paths += sorted((root / "configs").glob("*.json"))
    paths += [root / "scripts/evaluate.py", root / "requirements/runtime.lock.txt"]
    for path in paths:
        if path.exists():
            digest.update(path.relative_to(root).as_posix().encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def run_evaluation(settings, dataset: dict, output: Path, *, mode="answer", device=None,
                   limit=None, seed=42, candidates=None, top_n=None, pipeline_factory=None, on_record=None) -> dict:
    require(mode in {"answer", "retrieval"}, "Invalid evaluation mode")
    require(settings.game == dataset["game"], "Evaluation game mismatch")
    expected_hash = dataset["metadata"].get("corpus", {}).get("chunks_sha256")
    if expected_hash:
        require(expected_hash == settings.config.get("index", {}).get("chunks_sha256"),
                "Pilot evidence belongs to a different index snapshot")
    require(limit is None or limit > 0, "Limit must be positive")
    effective_candidates = candidates if candidates is not None else settings.config["retrieval"]["candidates"]
    effective_top_n = top_n if top_n is not None else settings.config["retrieval"]["top_n"]
    require(1 <= effective_top_n <= effective_candidates <= 100, "Invalid retrieval limits")
    cases = dataset["cases"]
    if limit is not None and limit < len(cases):
        indices = sorted(random.Random(seed).sample(range(len(cases)), limit))
        cases = [cases[i] for i in indices]
    output.mkdir(parents=True, exist_ok=True)
    require(not any((output / name).exists() for name in ["records.jsonl", "summary.json", "review.json"]),
            "Results already exist; use another output directory")
    if pipeline_factory is None:
        from .pipeline import RAGPipeline
        pipeline_factory = RAGPipeline
    started = time.perf_counter()
    pipeline = pipeline_factory(settings, device=device, generation_enabled=mode == "answer")
    load_seconds = time.perf_counter() - started
    results = []
    model_info = model_versions(pipeline)
    retrieval = {k: v for k, v in {"candidates": candidates, "top_n": top_n}.items() if v is not None}
    try:
        with (output / "records.jsonl").open("x", encoding="utf-8") as stream:
            for index, case in enumerate(cases, 1):
                trace = {}
                record = {"case_id": case["id"], "family_id": case.get("family_id"),
                          "game": settings.game, "user_input": case["user_input"],
                          "history": case["history"], "expected_behavior": case["expected_behavior"],
                          "reference": case["reference"], "response": None, "error": None}
                started = time.perf_counter()
                try:
                    if mode == "answer":
                        answer = pipeline.answer(case["user_input"], history=case["history"],
                                                 trace=trace, **retrieval)
                        record["response"] = answer.text
                    else:
                        pipeline.retrieve_question(case["user_input"], history=case["history"],
                                                   trace=trace, **retrieval)
                    selected = trace.get("selected", [])
                    record["source_ids"] = [s["id"] for s in selected]
                    record["context_token_coverage"] = context_coverage(
                        case["reference_contexts"], [s["text"] for s in selected])
                    record["evidence_diagnostics"] = {
                        stage: evidence_diagnostic(case, trace.get(stage, []))
                        for stage in ["dense_candidates", "fused_candidates", "selected"]
                    }
                except Exception as exc:
                    # HTTP exception strings can contain credentials or service addresses.
                    record["error"] = type(exc).__name__
                    if isinstance(exc, GeneratorError) and exc.status_code is not None:
                        record["http_status"] = exc.status_code
                record["seconds"] = time.perf_counter() - started
                record["trace"] = trace
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
                stream.flush()
                results.append(record)
                if on_record is not None:
                    on_record(record)
                status = record["error"] or "ok"
                if "http_status" in record:
                    status += f" HTTP {record['http_status']}"
                print(f"Evaluated {index}/{len(cases)} {case['id']}: {status} ({record['seconds']:.2f}s)", flush=True)
    finally:
        pipeline.close()
    stage_summary = {}
    for stage in ["dense_candidates", "fused_candidates", "selected"]:
        diagnostics = [r["evidence_diagnostics"][stage] for r in results if not r["error"]
                       and r.get("evidence_diagnostics", {}).get(stage) is not None]
        stage_summary[stage] = {
            "labeled_cases": len(diagnostics),
            "all_known_evidence_found": sum(d["all_known_evidence_found"] for d in diagnostics),
            "mean_known_evidence_coverage": statistics.mean(
                d["known_evidence_coverage"] for d in diagnostics) if diagnostics else None,
        }
    versions = {}
    for package in ["torch", "transformers", "sentence-transformers", "qdrant-client", "httpx"]:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    stages = defaultdict(list)
    for record in results:
        if not record["error"]:
            stages["request"].append(record["seconds"])
            for key, seconds in record["trace"].get("timings", {}).items():
                stages[key].append(seconds)
    summary = {"schema": "tes-evaluation-run-v1", "mode": mode, "game": settings.game,
        "questions": len(results), "case_ids": [c["id"] for c in cases],
        "failures": sum(r["error"] is not None for r in results),
        "dataset_sha256": dataset["sha256"], "dataset": dataset["metadata"],
        "catalog_sha256": getattr(getattr(pipeline, "skyrim_names", None), "checksum", None),
        "index": getattr(getattr(pipeline, "dense_index", None), "provenance",
                         {"kind": "qdrant", "collection": settings.collection}),
        "config": settings.config, "retrieval_overrides": retrieval, "seed": seed,
        "code_sha256": code_fingerprint(settings.root), "package_versions": versions,
        "pipeline_load_seconds": load_seconds, "first_question_seconds": results[0]["seconds"],
        "mean_seconds": statistics.mean(r["seconds"] for r in results),
        "median_seconds": statistics.median(r["seconds"] for r in results),
        "model_versions": model_info,
        "query_preparation_fallbacks": sum(
            bool(r["trace"].get("query_preparation", {}).get("fallback")) for r in results),
        "latency_seconds": {key: latency_summary(values) for key, values in stages.items()},
        "generation_usage": usage_summary(results),
        "known_retrieval": known_retrieval_summary(results, {c["id"]: c for c in cases},
                                                   effective_candidates, effective_top_n),
        "evidence_diagnostics": stage_summary, "answer_quality": "pending source-based review",
        "note": "Development pilot. Known evidence coverage is not exhaustive recall or answer "
                "accuracy. Refusals/clarifications have no retrieval coverage score."}
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    review = {"dataset_sha256": dataset["sha256"], "reviewer": None, "status": "pending",
        "cases": [{"case_id": c["id"], "expected_behavior": c["expected_behavior"],
                   "required_facts": c.get("required_facts", []),
                   "action_criteria": c.get("action_criteria", []),
                   "behavior_correct": None, "facts_correct": None,
                   "citations_support_claims": None, "unsupported_claims": None,
                   "notes": ""} for c in cases]}
    (output / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary
