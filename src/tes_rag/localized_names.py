"""Match official names in search questions and the evidence sent to the generator."""
from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

CATALOG_PATH = Path("artifacts/skyrim-names-ru-en.json")
EXPORTED_SCHEMA = "skyrim-se-display-names-v1"
BUNDLED_SCHEMA = "skyrim-en-ru-glossary-v1"
MAX_PROMPT_NAMES = 16
MAX_QUERY_NAMES = 6
CYRILLIC = re.compile(r"[а-яё]", re.I)
ENGLISH_REQUEST = re.compile(r"по[ -]английски|на английск|in english", re.I)
TOKENS = re.compile(r"[^\W_]+(?:'[^\W_]+)*|[^\w\s]")
SOURCE_HEADER = re.compile(r"\AArticle:[^\n]*\nSection:[^\n]*\nContent:[^\n]*\n\n")
PAGE_RECORD_TYPES = {
    "Actor": {"NPC_"}, "Creature": {"NPC_", "RACE"}, "Book": {"BOOK"},
    "Faction": {"FACT"}, "Ingredient": {"INGR"},
    "Item": {"ALCH", "AMMO", "ARMO", "KEYM", "MISC", "SCRL", "SLGM", "WEAP"},
    "Location": {"CELL", "LCTN", "WRLD"}, "Magic": {"ENCH", "MGEF", "SPEL"},
    "Quest": {"QUST"}, "Perk": {"PERK"}, "Race": {"RACE"}, "Shout": {"SHOU"},
    "Skill": {"AVIF"},
}
SINGLE_WORD_QUERY_TYPES = {"NPC_", "CELL", "LCTN", "WRLD"}
RUSSIAN_MODIFIER = re.compile(
    r"[а-яё]{2,}(?:ый|ий|ой|ая|яя|ое|ее|ые|ие|ого|его|ому|ему|ым|им|ую|юю|ых|их|ыми|ими)", re.I,
)


def _tokens(text):
    normalized = unicodedata.normalize("NFKC", text).replace("’", "'")
    return tuple(TOKENS.findall(normalized))


def _key(text):
    return tuple(t.casefold().replace("ё", "е") for t in _tokens(text))


@dataclass(frozen=True)
class _Name:
    en: str
    ru: str
    kind: str
    article_ids: tuple[str, ...]


def _read_catalog(path):
    raw = path.read_bytes()
    payload = json.loads(raw)
    if not isinstance(payload, dict) or payload.get("schema") not in {EXPORTED_SCHEMA, BUNDLED_SCHEMA}:
        raise ValueError(f"Неподдерживаемый формат словаря названий Skyrim: {path.name}")
    compact = payload["schema"] == BUNDLED_SCHEMA
    rows = set()
    for row in payload["entries"]:
        en, ru = (" ".join(row[key].split()) for key in ("en", "ru"))
        if not (en and CYRILLIC.search(ru) and len(en) <= 100 and len(ru) <= 100):
            continue
        article_ids = (row["article_ids"] if compact else
                       [candidate["article_id"] for candidate in row["article_candidates"]])
        rows.add(_Name(en, ru, row["record_type"], tuple(sorted(set(article_ids)))))
    checksum = hashlib.sha256(raw).hexdigest()
    source_checksum = payload["source_sha256"] if compact else checksum
    return sorted(rows, key=lambda row: (row.en, row.ru, row.kind, row.article_ids)), source_checksum


def compact_catalog(path):
    """Keep the original translations and disambiguation data in the small Kaggle ZIP."""
    rows, checksum = _read_catalog(path)
    return {
        "schema": BUNDLED_SCHEMA,
        "source_sha256": checksum,
        "entries": [{"en": row.en, "ru": row.ru, "record_type": row.kind, "article_ids": row.article_ids}
                    for row in rows],
    }


def wants_russian_names(question):
    return not ENGLISH_REQUEST.search(question) and bool(
        CYRILLIC.search(question) or re.search(r"\bin Russian\b", question, re.I))


def _translation(rows, metadata, in_title, in_heading):
    # A title/ID can establish which homonym the article is about. The general
    # topic of a chunk is insufficient for disambiguating a name inside its text.
    if len({_key(row.ru) for row in rows}) == 1:
        return rows[0]
    if not in_heading:
        return None
    article_id = metadata.get("article_id")
    linked = [row for row in rows if article_id in row.article_ids]
    if linked and len({_key(row.ru) for row in linked}) == 1:
        return linked[0]
    if in_title:
        kinds = PAGE_RECORD_TYPES.get(metadata.get("page_type"), ())
        typed = [row for row in (linked or rows) if row.kind in kinds]
        if typed and len({_key(row.ru) for row in typed}) == 1:
            return typed[0]
    return None


def _widths(index):
    widths = defaultdict(set)
    for key in index:
        widths[key[0]].add(len(key))
    return {first: sorted(lengths, reverse=True) for first, lengths in widths.items()}


def _find(text, index, widths):
    surface = _tokens(text)
    ordered = tuple(token.casefold().replace("ё", "е") for token in surface)
    start = 0
    while start < len(ordered):
        for width in widths.get(ordered[start], ()):
            key = ordered[start:start + width]
            if len(key) == width and key in index:
                previous = surface[start - 1] if start else ""
                yield key, surface[start:start + width], previous, index[key]
                start += width
                break
        else:
            start += 1


class SkyrimNames:
    def __init__(self, path):
        names, self.checksum = _read_catalog(path)
        self.names = defaultdict(list)
        russian = defaultdict(list)
        for row in names:
            if key := _key(row.en):
                self.names[key].append(row)
            if key := _key(row.ru):
                russian[key].append(row)
        self.widths = _widths(self.names)
        self.query_names = {}
        english_keys = {key: {_key(row.en) for row in rows} for key, rows in russian.items()}
        for key, rows in russian.items():
            if len(english_keys[key]) != 1:
                if len(key) > 1:
                    self.query_names[key] = None  # Consume an ambiguous phrase before considering its parts.
                continue
            linked = next((row for row in rows if row.article_ids and
                           (len(key) > 1 or row.kind in SINGLE_WORD_QUERY_TYPES)), None)
            if linked is not None:
                self.query_names[key] = linked
        self.query_widths = _widths(self.query_names)
        self.query_suffixes = set()
        for key, spellings in english_keys.items():
            for start in range(1, len(key) - 1):
                suffix = key[start:]
                if self.query_names.get(suffix) is not None and english_keys[suffix] != spellings:
                    self.query_suffixes.add(suffix)

    def for_query(self, text):
        matches = {}
        for key, surface, previous, row in _find(text, self.query_names, self.query_widths):
            if row is None or (key in self.query_suffixes and RUSSIAN_MODIFIER.fullmatch(previous)):
                continue
            if len(surface) > 1 or surface[0][0].isupper():
                matches.setdefault(row.en, row)
                if len(matches) == MAX_QUERY_NAMES:
                    break
        return list(matches.values())

    def for_answer(self, question, sources):
        request = " " + " ".join(_key(question)) + " "
        matches = {}
        for number, (chunk, _) in enumerate(sources, 1):
            metadata = chunk.metadata
            title = metadata.get("title", "").removeprefix("Skyrim:")
            title_key = _key(title.split(" (", 1)[0])
            sections = metadata.get("section_path") or []
            if section := metadata.get("section_title"):
                sections = [*sections, section]
            heading_keys = {_key(section) for section in sections} | {title_key}
            heading_keys.discard(())
            focused = any(
                f" {' '.join(key)} " in request
                or any(f" {' '.join(_key(row.ru))} " in request for row in self.names.get(key, ()))
                for key in heading_keys
            )
            text_body = SOURCE_HEADER.sub("", chunk.text, count=1)
            for text in dict.fromkeys([title, *sections, text_body]):
                for term, surface, _, rows in _find(text, self.names, self.widths):
                    in_heading = term in heading_keys
                    row = _translation(rows, metadata, term == title_key, in_heading)
                    if row is None:
                        continue
                    mentioned = (f" {' '.join(term)} " in request
                                 or f" {' '.join(_key(row.ru))} " in request)
                    if not (mentioned or in_heading or any(t[0].isupper() for t in surface)):
                        continue
                    rank = (not mentioned, not focused, not in_heading, number, -len(term))
                    label = (term, _key(row.ru))
                    match = matches.setdefault(label, {"en": row.en, "ru": row.ru,
                                                       "sources": set(), "rank": rank})
                    match["sources"].add(number)
                    match["rank"] = min(match["rank"], rank)
        ranked = sorted(matches.values(), key=lambda row: row["rank"])[:MAX_PROMPT_NAMES]
        return [{"en": row["en"], "ru": row["ru"], "sources": sorted(row["sources"])} for row in ranked]


def format_name_glossary(entries):
    if not entries:
        return ""
    lines = ["Официальные русские названия"]
    for entry in entries:
        sources = ", ".join(map(str, entry["sources"]))
        lines.append(f"[{sources}] {entry['en']} → {entry['ru']}")
    return "\n\n" + "\n".join(lines) + "\nВ ответе используй русские варианты перечисленных названий."
