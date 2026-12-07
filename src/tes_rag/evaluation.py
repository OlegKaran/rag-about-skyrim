"""Offline provenance checks for the Skyrim evaluation pilot; no model-based judging."""
from __future__ import annotations

import hashlib
import json
from collections import Counter
from pathlib import Path


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def nonempty(value) -> bool:
    return isinstance(value, str) and bool(value.strip())


def quote_present(quote: str, text: str) -> bool:
    # Table chunking inserts blank lines between rows; preserve words and punctuation.
    return " ".join(quote.split()) in " ".join(text.split())


def covered(text: str, start: int, end: int, spans: list[dict]) -> bool:
    """Ignore whitespace discarded by chunking, but require every evidence character."""
    cursor = start
    for span in sorted(spans, key=lambda item: item["start"]):
        left, right = max(start, span["start"]), min(end, span["end"])
        if right <= cursor:
            continue
        if left > cursor and text[cursor:left].strip():
            return False
        cursor = max(cursor, right)
    return not text[cursor:end].strip()


def verify_dataset(dataset: dict, articles_path: Path, chunks_path: Path) -> dict:
    require(isinstance(dataset, dict), "Dataset must be a JSON object")
    require(dataset.get("schema") == "tes-golden-set-v1", "Unsupported dataset schema")
    require(dataset.get("game") == "Skyrim", "This verifier supports the Skyrim corpus only")
    require(nonempty(dataset.get("dataset_id")), "Missing dataset_id")
    require(dataset.get("split") in {"development", "test"}, "Invalid dataset split")
    corpus = dataset["corpus"]
    for kind, path in [("articles", articles_path), ("chunks", chunks_path)]:
        require(sha256(path) == corpus[f"{kind}_sha256"], f"{kind}: corpus checksum mismatch")
    cases = dataset["cases"]
    require(isinstance(cases, list) and bool(cases), "Dataset must contain cases")
    ids, questions = set(), set()
    article_ids, chunk_ids, absent_terms = set(), set(), set()
    for case in cases:
        require(isinstance(case, dict), "Each case must be an object")
        case_id = case["id"]
        require(nonempty(case_id) and case_id not in ids, f"Duplicate/empty case ID: {case_id}")
        ids.add(case_id)
        require(nonempty(case.get("family_id")), f"{case_id}: missing family_id")
        require(nonempty(case.get("user_input")), f"{case_id}: missing question")
        require(nonempty(case.get("reference")), f"{case_id}: missing reference")
        history = case.get("history", [])
        require(isinstance(history, list), f"{case_id}: invalid history")
        for message in history:
            require(isinstance(message, dict) and message.get("role") in {"user", "assistant"}
                    and nonempty(message.get("content")), f"{case_id}: invalid history message")
        key = (" ".join(case["user_input"].casefold().split()),
               json.dumps(history, ensure_ascii=False, sort_keys=True))
        require(key not in questions, f"{case_id}: duplicate question and history")
        questions.add(key)
        behavior = case["expected_behavior"]
        require(behavior in {"answer", "refuse", "clarify"}, f"{case_id}: invalid behavior")
        evidence = case["evidence"]
        facts = case["required_facts"]
        require(isinstance(evidence, list) and isinstance(facts, list),
                f"{case_id}: evidence and facts must be lists")
        require(all(isinstance(e, dict) for e in evidence)
                and all(isinstance(f, dict) for f in facts), f"{case_id}: invalid evidence/fact")
        require(case["reference_contexts"] == [e["quote"] for e in evidence],
                f"{case_id}: reference_contexts differ from evidence")
        evidence_ids = [e["id"] for e in evidence]
        require(all(nonempty(e) for e in evidence_ids)
                and len(evidence_ids) == len(set(evidence_ids)), f"{case_id}: invalid evidence IDs")
        if behavior == "answer":
            require(bool(evidence) and bool(facts), f"{case_id}: answer needs evidence and facts")
            used = set()
            for fact in facts:
                refs = fact["evidence_ids"]
                require(nonempty(fact.get("claim")) and isinstance(refs, list) and bool(refs)
                        and all(ref in evidence_ids for ref in refs),
                        f"{case_id}: fact has missing evidence")
                used.update(refs)
            require(used == set(evidence_ids), f"{case_id}: unused evidence")
        else:
            require(not facts and not evidence, f"{case_id}: non-answer has factual evidence")
            criteria = case.get("action_criteria")
            require(isinstance(criteria, list) and bool(criteria)
                    and all(nonempty(c) for c in criteria), f"{case_id}: missing action criteria")
        if behavior == "refuse":
            terms = case.get("absence_check", {}).get("exact_terms", [])
            require(isinstance(terms, list) and bool(terms) and all(nonempty(t) for t in terms),
                    f"{case_id}: refusal needs a recorded exact-name check")
            absent_terms.update(terms)
        for item in evidence:
            require(nonempty(item.get("quote")), f"{case_id}: empty evidence quote")
            candidates = item["chunk_ids"]
            require(isinstance(candidates, list) and bool(candidates)
                    and all(nonempty(c) for c in candidates)
                    and len(candidates) == len(set(candidates)), f"{case_id}: invalid chunk IDs")
            article_ids.add(item["article_id"])
            chunk_ids.update(candidates)
    articles, chunks = {}, {}
    term_counts = dict.fromkeys(absent_terms, 0)
    with articles_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            article_id = row["metadata"]["article_id"]
            if article_id in article_ids:
                require(article_id not in articles, f"Duplicate article: {article_id}")
                articles[article_id] = row
            for term in absent_terms:
                term_counts[term] += row["text"].casefold().count(term.casefold())
    with chunks_path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if row["id"] in chunk_ids:
                require(row["id"] not in chunks, f"Duplicate chunk: {row['id']}")
                chunks[row["id"]] = row
    require(article_ids == articles.keys(), "Evidence refers to missing articles")
    require(chunk_ids == chunks.keys(), "Evidence refers to missing chunks")
    require(not any(term_counts.values()), "A supposedly absent exact name occurs in the corpus")
    for case in cases:
        for item in case["evidence"]:
            label = f"{case['id']}/{item['id']}"
            article = articles[item["article_id"]]
            text, meta = article["text"], article["metadata"]
            require(hashlib.sha256(text.encode("utf-8")).hexdigest()
                    == item["article_sha256"] == meta["content_sha256"],
                    f"{label}: article checksum mismatch")
            require(item["title"] == meta["wiki_title"]
                    and item["source_url"] == meta["source_url"], f"{label}: wrong source metadata")
            start, end = item["start"], item["end"]
            require(type(start) is int and type(end) is int and 0 <= start < end <= len(text),
                    f"{label}: invalid source offsets")
            require(text[start:end] == item["quote"], f"{label}: quote differs from source")
            for chunk_id in item["chunk_ids"]:
                chunk = chunks[chunk_id]
                cm = chunk["metadata"]
                require(cm["game"] == "Skyrim" and cm["article_id"] == item["article_id"],
                        f"{label}: chunk belongs to another game/article")
                require(quote_present(item["quote"], chunk["page_content"]),
                        f"{label}: quote missing from chunk {chunk_id}")
                require(covered(text, start, end, cm["source_spans"]),
                        f"{label}: chunk spans do not cover the evidence")
    return {
        "dataset_id": dataset["dataset_id"], "split": dataset["split"],
        "cases": len(cases), "families": len({c["family_id"] for c in cases}),
        "behaviors": dict(Counter(c["expected_behavior"] for c in cases)),
        "evidence_quotes": sum(len(c["evidence"]) for c in cases),
        "articles": len(articles), "referenced_chunks": len(chunks),
        "exact_name_occurrences": term_counts, "provenance_check": "passed",
        "quote_comparison": "exact in article; whitespace-normalized in chunk",
        "semantic_correctness": "not assessed by this program",
        "note": "Known evidence IDs are not exhaustive relevance labels. Exact-name absence "
                "does not establish semantic absence. This report does not measure RAG quality.",
    }
