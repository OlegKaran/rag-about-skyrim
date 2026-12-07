"""Build a blind, corpus-backed retrieval pool and score graded qrels."""
from __future__ import annotations

import json
import math
import random
import statistics
from pathlib import Path

from .evaluation import quote_present, require, sha256

ASSESSOR_RULES = [
    "Use the question, necessary history, reference facts and the candidate text.",
    "Grade 2 if the chunk directly establishes a numbered required fact. List the fact numbers "
    "and quote the exact supporting text. Judge the subject and conditions, including any numerical units.",
    "Grade 1 if it supplies a necessary premise or useful context without directly establishing a "
    "required fact. Quote the passage that makes it useful. A mention of the topic alone scores 0.",
    "Grade 0 if irrelevant or insufficiently connected. Return empty quotes and fact_numbers.",
    "Do not use outside game knowledge, guess unlabeled table columns or infer facts from a title alone.",
]


def load_runs(folder, dataset):
    runs = {}
    for path in sorted(folder.glob("*/records.jsonl")):
        summary = json.loads((path.parent / "summary.json").read_bytes())
        require(summary["dataset_sha256"] == dataset["sha256"] and summary["mode"] == "retrieval",
                f"{path.parent.name}: run belongs to a different dataset or mode.")
        with path.open(encoding="utf-8") as stream:
            records = {row["case_id"]: row for row in map(json.loads, stream)}
        require(set(records) == {case["id"] for case in dataset["cases"]},
                f"{path.parent.name}: missing or extra cases.")
        runs[path.parent.name] = records
    require(bool(runs), "No retrieval runs found.")
    return runs


def candidate_ids(runs, cases, depth):
    return {case["id"]: sorted({chunk_id for evidence in case["evidence"] for chunk_id in evidence["chunk_ids"]}
            | {chunk["id"] for run in runs.values()
               for chunk in run[case["id"]]["trace"].get("reranked_candidates", [])[:depth]})
            for case in cases if case["evidence"]}


def load_candidates(path: Path, dataset, ids):
    require(sha256(path) == dataset["metadata"]["corpus"]["chunks_sha256"],
            "Qrels must use the same chunk export as the retrieval run.")
    expected = {chunk_id for chunks in ids.values() for chunk_id in chunks}
    candidates = {}
    with path.open(encoding="utf-8") as stream:
        for row in map(json.loads, stream):
            if row["id"] in expected:
                candidates[row["id"]] = row
    require(set(candidates) == expected, "The pool refers to missing chunk IDs.")
    return candidates


def exact_label(case, chunk):
    matching = {e["id"]: e["quote"] for e in case["evidence"]
                if e["article_id"] == chunk["metadata"]["article_id"]
                and quote_present(e["quote"], chunk["page_content"])}
    if not matching:
        return None
    facts = [index for index, fact in enumerate(case["required_facts"], 1)
             if all(e in matching for e in fact["evidence_ids"])]
    return {"grade": 2 if facts else 1, "fact_numbers": facts,
            "quotes": list(dict.fromkeys(matching.values())), "source": "exact_evidence"}


def make_pool(dataset, runs, path, depth):
    cases = dataset["cases"]
    ids = candidate_ids(runs, cases, depth)
    candidates = load_candidates(path, dataset, ids)
    rng = random.Random(42)
    prompts, seeded = [], {}
    for case in cases:
        case_id = case["id"]
        if case_id not in ids:
            continue
        seeded[case_id] = {}
        blind = []
        for chunk_id in ids[case_id]:
            chunk = candidates[chunk_id]
            label = exact_label(case, chunk)
            if label:
                seeded[case_id][chunk_id] = label
                continue
            metadata = chunk["metadata"]
            blind.append({"chunk_id": chunk_id, "article": metadata.get("title"),
                          "section": metadata.get("section_path"), "text": chunk["page_content"]})
        rng.shuffle(blind)
        prompts.append({"case_id": case_id, "question": case["user_input"], "history": case["history"],
                        "reference": case["reference"], "required_facts": [
                            {"number": index, "claim": fact["claim"]}
                            for index, fact in enumerate(case["required_facts"], 1)], "candidates": blind})
    return prompts, seeded, ids, candidates


def merge_judgments(seeded, rows, dataset, candidates, ids):
    cases = {case["id"]: case for case in dataset["cases"]}
    qrels = {case_id: labels.copy() for case_id, labels in seeded.items()}
    for row in rows:
        case_id, chunk_id = row["case_id"], row["chunk_id"]
        require(chunk_id in ids.get(case_id, []), f"Candidate is outside the pool: {case_id}/{chunk_id}")
        require(chunk_id not in qrels[case_id], f"Duplicate judgment: {case_id}/{chunk_id}")
        grade, facts, quotes = row["grade"], row["fact_numbers"], row["quotes"]
        require(type(grade) is int and grade in {0, 1, 2}, "Invalid grade.")
        require(isinstance(facts, list) and all(type(f) is int and 1 <= f <= len(cases[case_id]["required_facts"])
                                               for f in facts), "Invalid fact numbers.")
        require(bool(facts) == (grade == 2), "Grade 2 needs numbered facts.")
        text = candidates[chunk_id]["page_content"]
        require(isinstance(quotes, list) and bool(quotes) == (grade > 0) and all(
            isinstance(quote, str) and quote.strip() and quote_present(quote, text) for quote in quotes),
            f"Missing or non-verbatim evidence: {case_id}/{chunk_id}")
        qrels[case_id][chunk_id] = {"grade": grade, "fact_numbers": facts, "quotes": quotes,
                                   "source": "assessor"}
    return qrels


def dcg(grades):
    return sum((2 ** grade - 1) / math.log2(rank + 1) for rank, grade in enumerate(grades, 1))


def rank_metrics(ranking, labels, k):
    top = ranking[:k]
    relevant = {chunk for chunk, label in labels.items() if label["grade"] >= 1}
    hit_ranks = [rank for rank, chunk in enumerate(top, 1) if chunk in relevant]
    judged = sum(chunk in labels for chunk in top)
    metrics = {"ranked": len(top), "judged": judged, "hit": bool(hit_ranks),
               "recall": len(set(top) & relevant) / len(relevant) if relevant else None,
               "precision": None, "mrr": None, "ndcg": None}
    if judged == len(top) and relevant:
        actual = [labels[chunk]["grade"] for chunk in top]
        ideal = sorted((label["grade"] for label in labels.values()), reverse=True)[:k]
        metrics.update(precision=len(hit_ranks) / k, mrr=1 / hit_ranks[0] if hit_ranks else 0.0,
                       ndcg=dcg(actual) / dcg(ideal))
    return metrics


def score_runs(dataset, runs, qrels, ids, depth):
    from .evaluation_run import evidence_diagnostic

    stages = {"pre_reranker@40": ("fused_candidates", 40),
              **{f"post_reranker@{k}": ("reranked_candidates", k) for k in (3, 5, 8, 10)}}
    cases = {case["id"]: case for case in dataset["cases"]}
    comparisons = {}
    for variant, run in runs.items():
        stages_by_case = {}
        for case_id, labels in qrels.items():
            record = run[case_id]
            if record["error"]:
                continue
            case = cases[case_id]
            for stage, (key, k) in stages.items():
                ranked = record["trace"].get(key, [])[:k]
                ranking = [source["id"] for source in ranked]
                values = rank_metrics(ranking, labels, k)
                known = evidence_diagnostic(case, ranked)["matched_evidence"]
                direct = {n for chunk_id in ranking if chunk_id in labels
                          for n in labels[chunk_id]["fact_numbers"]}
                direct.update(n for n, fact in enumerate(case["required_facts"], 1)
                              if all(ref in known for ref in fact["evidence_ids"]))
                values["fact_coverage"] = len(direct) / len(case["required_facts"])
                stages_by_case.setdefault(stage, {})[case_id] = values
        comparisons[variant] = {stage: {"cases": rows, "means": aggregate(rows.values())}
                                for stage, rows in stages_by_case.items()}
    for stage in stages:
        complete = all(run.get(stage, {}).get("means", {}).get("complete_cases") == len(qrels)
                       for run in comparisons.values())
        if not complete:
            for run in comparisons.values():
                if stage in run:
                    for metric in ("precision", "mrr", "ndcg"):
                        run[stage]["means"][metric] = None
    return {
        "dataset_sha256": dataset["sha256"], "pool_depth_after_reranker": depth,
        "questions_without_evidence": [case["id"] for case in cases.values() if not case["evidence"]],
        "pool_pairs": sum(map(len, ids.values())), "judged_pairs": sum(map(len, qrels.values())),
        "binary_relevance": "grade >= 1",
        "recall_scope": "judged positive chunks in the combined pool and verified source anchors",
        "metrics": comparisons,
    }


def aggregate(rows):
    rows = list(rows)
    judged = sum(m["judged"] for m in rows)
    ranked = sum(m["ranked"] for m in rows)
    result = {"labeled_cases": len(rows), "judged_fraction": judged / ranked if ranked else None,
              "complete_cases": sum(m["judged"] == m["ranked"] for m in rows)}
    for key in ("hit", "recall", "precision", "mrr", "ndcg", "fact_coverage"):
        known = [row[key] for row in rows if row[key] is not None]
        result[key] = statistics.mean(known) if known else None
    return result
