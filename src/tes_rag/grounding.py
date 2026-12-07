"""Cheap checks for literal names/sequences, not a semantic truth classifier."""
from __future__ import annotations

import re
from collections import defaultdict

from .query import normalized

NAME_PUNCTUATION = str.maketrans("–—’", "--'")


def citation_ids(text):
    groups = re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", text)
    return [int(value.strip()) for group in groups for value in group.split(",")]


def word_pattern(term):
    return r"(?<!\w)" + re.escape(normalized(term)) + r"(?!\w)"


def word_match(term, text):
    return re.search(word_pattern(term), normalized(text))


def sequence_words(text):
    return " ".join(re.findall(r"[a-z]+", text.casefold()))


def cited_blocks(text):
    """Attach a separate line of references to the preceding paragraph."""
    blocks = []
    for paragraph in re.split(r"\n\s*\n", text):
        remainder = re.sub(r"\[\d+(?:\s*,\s*\d+)*\]", "", paragraph)
        if blocks and citation_ids(paragraph) and not remainder.strip(" \t\r\n.,;*"):
            blocks[-1] += "\n" + paragraph
        else:
            blocks.append(paragraph)
    return blocks


def answer_format_issues(text, question, sources):
    """Narrow presentation checks, independent of factual correctness.

    Numbers and short English names are valid answers to Russian questions. This
    only rejects whole English explanations and mixed-script words absent from
    evidence; it neither translates nor silently replaces a model's answer.
    """
    issues = []
    prose = re.sub(r"https?://\S+", "", text)
    source_text = "\n".join(chunk.text for chunk, _ in sources)
    mixed = list(dict.fromkeys(word for word in re.findall(r"[A-Za-zА-Яа-яЁё]+", prose)
        if re.search(r"[A-Za-z]", word) and re.search(r"[А-Яа-яЁё]", word)
        and not word_match(word, source_text)))
    if mixed:
        issues.append({"type": "mixed_script_words", "words": mixed})
    russian = len(re.findall(r"[А-Яа-яЁё]", question))
    english = len(re.findall(r"[A-Za-z]", question))
    explicit_english = re.search(r"по[ -]английски|на английск|in english", question, re.I)
    if (russian > english and not explicit_english and not re.search(r"[А-Яа-яЁё]", prose)
            and len(re.findall(r"[A-Za-z]+", prose)) > 5):
        issues.append({"type": "answer_language", "expected": "Russian prose; English names allowed"})
    return issues


def name_key(text):
    return normalized(text).translate(NAME_PUNCTUATION)


def literal_issues(text, sources, *, localized_names=()):
    """Check explicit claims against their cited fragments; unknown names pass unchanged.

    This catches only known entity substitutions and quoted ordered English sequences.
    Co-occurrence is not proof of a relationship, and this does not check all factual claims.
    """
    spellings = defaultdict(list)
    for entry in localized_names:
        for spelling in {name_key(entry["en"]), name_key(entry["ru"])}:
            spellings[spelling].append(entry)
    # Prefer the full label when two game names share a prefix.
    labels = "|".join(re.escape(term) for term in sorted(spellings, key=len, reverse=True))
    name_pattern = re.compile(r"(?<!\w)(?:" + labels + r")(?!\w)") if labels else None
    issues = []
    for paragraph in cited_blocks(text):
        ids = list(dict.fromkeys(citation_ids(paragraph)))
        if not ids or any(i < 1 or i > len(sources) for i in ids):
            continue  # Citation syntax/absence is handled by the caller.
        cited = "\n".join(sources[i - 1][0].text for i in ids)
        if name_pattern:
            for term in dict.fromkeys(name_pattern.findall(name_key(paragraph))):
                matches = spellings[term]
                supporting = sorted({number for entry in matches for number in entry["sources"]})
                if set(ids).isdisjoint(supporting):
                    issue = {"type": "name_missing_from_cited_fragment",
                             "name": matches[0]["en"] if len(matches) == 1 else term,
                             "cited": ids, "literal_occurs_in": supporting}
                    if issue not in issues:
                        issues.append(issue)
        phrases = [bold or code for bold, code in re.findall(r"\*\*([^*]+)\*\*|`([^`]+)`", paragraph)]
        phrases.extend(re.findall(r"[A-Za-z][A-Za-z']*(?:\s*(?:--+|->|→)\s*[A-Za-z][A-Za-z']*)+", paragraph))
        seen_sequences = set()
        for phrase in phrases:
            if not re.search(r"--|->|→", phrase):
                continue
            words = sequence_words(phrase)
            if len(words.split()) < 2 or words in seen_sequences:
                continue
            seen_sequences.add(words)
            # Sequence order matters, punctuation/Markdown do not.
            if not word_match(words, sequence_words(cited)):
                supporting = [i for i, (chunk, _) in enumerate(sources, 1)
                              if word_match(words, sequence_words(chunk.text))]
                issues.append({"type": "sequence_missing_from_cited_fragment", "sequence": phrase,
                               "cited": ids, "literal_occurs_in": supporting})
    return issues


def evidence_hints(issues, localized_names):
    return {"failed_answer_checks": issues,
            "known_names_in_evidence": list(dict.fromkeys(entry["en"] for entry in localized_names))}
