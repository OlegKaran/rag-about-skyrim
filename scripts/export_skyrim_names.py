"""Export EN/RU display names from the Skyrim SE masters and their local Interface BSA."""
from __future__ import annotations

import argparse
import json
import mmap
import re
import struct
import sys
import unicodedata
import zlib
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile

from tes_rag.evaluation import sha256

ROOT = Path(__file__).resolve().parents[1]
MASTERS = ("Skyrim.esm", "Update.esm", "Dawnguard.esm", "HearthFires.esm", "Dragonborn.esm")
ITEM_TYPES = {"ALCH", "AMMO", "ARMO", "BOOK", "INGR", "KEYM", "MISC", "SCRL", "SLGM", "WEAP"}
QUALIFIERS = {
    "book": {"BOOK"}, "effect": {"ENCH", "MGEF"}, "faction": {"FACT"},
    "ingredient": {"INGR"}, "item": ITEM_TYPES, "perk": {"PERK"},
    "person": {"NPC_"}, "place": {"CELL", "LCTN", "WRLD"}, "quest": {"QUST"},
    "race": {"RACE"}, "shout": {"SHOU"}, "skill": {"AVIF"}, "spell": {"SPEL"},
}
DISPLAY_TYPES = {kind.encode("ascii") for kinds in QUALIFIERS.values() for kind in kinds}
RECORD = struct.Struct("<4sIII8x")


def name_key(name):
    normalized = unicodedata.normalize("NFKC", name).casefold().replace("ё", "е")
    return " ".join(normalized.replace("’", "'").replace("_", " ").split())


def string_table(data, encoding):
    count, text_size = struct.unpack_from("<II", data)
    text_start = 8 + count * 8
    if len(data) != text_start + text_size:
        raise ValueError("Invalid StringID table length.")
    strings = {}
    for key, offset in struct.iter_unpack("<II", data[8:text_start]):
        start = text_start + offset
        raw = data[start:data.index(b"\0", start)]
        try:
            strings[key] = raw.decode("utf-8")
        except UnicodeDecodeError:
            strings[key] = raw.decode(encoding)
    if len(strings) != count:
        raise ValueError("Duplicate StringID in a table.")
    return strings


def read_tables(path, names):
    with path.open("rb") as file:
        magic, version, offset, flags, dirs, count, _, names_size, _ = struct.unpack(
            "<4s8I", file.read(36)
        )
        if (magic, version) != (b"BSA\0", 105) or flags & 0x103 != 0x03:
            raise ValueError("Expected the Skyrim SE Interface BSA with named paths.")
        file.seek(offset)
        folder_counts = [struct.unpack("<QIIQ", file.read(24))[1] for _ in range(dirs)]
        members = []
        for folder_count in folder_counts:
            name_length = file.read(1)[0]
            folder = file.read(name_length).rstrip(b"\0").decode("ascii").lower()
            members.extend(
                (folder, *struct.unpack("<QII", file.read(16))[1:]) for _ in range(folder_count)
            )
        filenames = file.read(names_size).rstrip(b"\0").split(b"\0")
        if count != len(members) or count != len(filenames):
            raise ValueError("Invalid BSA file directory.")
        by_name = {}
        for (folder, size, offset), filename in zip(members, filenames, strict=True):
            name = filename.decode("ascii").lower()
            if folder == "strings" and name in names:
                if bool(flags & 4) ^ bool(size & 0x40000000):
                    raise ValueError(f"{name} must be stored uncompressed in the Interface BSA.")
                file.seek(offset)
                by_name[name] = file.read(size & 0x3FFFFFFF)
    if missing := names - by_name.keys():
        raise ValueError(f"Missing string tables: {', '.join(sorted(missing))}")
    return by_name


def subrecords(data):
    offset = 0
    extended = None
    while offset < len(data):
        tag, size = struct.unpack_from("<4sH", data, offset)
        offset += 6
        if tag == b"XXXX":
            if size != 4 or extended is not None:
                raise ValueError("Invalid extended subrecord header.")
            extended = struct.unpack_from("<I", data, offset)[0]
            offset += size
            continue
        if extended is not None:
            size, extended = extended, None
        if offset + size > len(data):
            raise ValueError(f"Truncated subrecord {tag!r}.")
        yield tag, data[offset:offset + size]
        offset += size


def display_records(data, offset, stop):
    while offset < stop:
        kind, size, flags, form_id = RECORD.unpack_from(data, offset)
        start = offset + RECORD.size
        if kind == b"GRUP":
            end = offset + size
            if not start <= end <= stop:
                raise ValueError("Invalid plugin group boundaries.")
            yield from display_records(data, start, end)
        else:
            end = start + size
            if end > stop:
                raise ValueError("Truncated plugin record.")
            if kind in DISPLAY_TYPES:
                yield kind, flags, form_id, data[start:end]
        offset = end


def extract_forms(path, english, russian, entries, counts):
    with path.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        kind, header_size, flags, _ = RECORD.unpack_from(data)
        if kind != b"TES4" or not flags & 0x80:
            raise ValueError(f"{path.name} is not a localized Skyrim SE plugin.")
        start = RECORD.size + header_size
        load_order = [value.rstrip(b"\0").decode("ascii") for tag, value in
                      subrecords(data[RECORD.size:start]) if tag == b"MAST"]
        load_order.append(path.name)
        for kind, flags, raw_id, body in display_records(data, start, len(data)):
            form_id = f"{load_order[raw_id >> 24]}:{raw_id & 0xFFFFFF:06X}"
            # The winning record owns FULL, including a deletion or removal of the name.
            entries.pop(form_id, None)
            if flags & 0x20:
                continue
            if flags & 0x40000:
                size = struct.unpack_from("<I", body)[0]
                body = zlib.decompress(body[4:])
                if len(body) != size:
                    raise ValueError(f"Invalid record size for {form_id}.")
            full = next((value for tag, value in subrecords(body) if tag == b"FULL"), b"")
            if not full:
                continue
            string_id, = struct.unpack("<I", full)
            en, ru = english.get(string_id, ""), russian.get(string_id, "")
            if not en.strip() or not ru.strip():
                counts["empty_or_missing_display_string"] += 1
                continue
            entries[form_id] = {"form_id": form_id, "plugin": path.name, "string_id": string_id,
                                "record_type": kind.decode("ascii"), "en": en, "ru": ru}


def corpus_titles(path):
    index = defaultdict(dict)
    with path.open(encoding="utf-8") as file:
        for row in map(json.loads, file):
            meta = row["metadata"]
            title = meta["wiki_title"]
            entry = {"article_id": meta["article_id"], "title": title,
                     "page_type": meta["classification"]["primary_type"]}
            names = [name["title"] for name in meta["aliases"]]
            for name in [title, *names]:
                key = name_key(name.removeprefix("Skyrim:"))
                index[key].setdefault(entry["article_id"], {
                    **entry, "match": "title" if name == title else "corpus_alias",
                    "matched_title": name,
                })
                if match := re.fullmatch(r"(.+) \(([a-z]+)\)", key):
                    base, qualifier = match.groups()
                    if qualifier in QUALIFIERS:
                        index[base].setdefault(entry["article_id"], {
                            **entry, "match": "qualified_title", "matched_title": name,
                            "qualifier": qualifier,
                        })
    return index


def export(data, articles):
    archive = data / "Skyrim - Interface.bsa"
    tables = read_tables(archive, {
        f"{Path(master).stem.lower()}_{language}.strings"
        for master in MASTERS for language in ("english", "russian")
    })
    entries, counts, source_hashes = {}, Counter(), {archive.name: sha256(archive)}
    for master in MASTERS:
        plugin = data / master
        stem = plugin.stem.lower()
        english = string_table(tables[f"{stem}_english.strings"], "cp1252")
        russian = string_table(tables[f"{stem}_russian.strings"], "cp1251")
        extract_forms(plugin, english, russian, entries, counts)
        source_hashes[master] = sha256(plugin)
    titles = corpus_titles(articles)
    pairs, candidates_by_russian, linked_pairs, article_ids = set(), defaultdict(set), set(), set()
    translations = defaultdict(set)
    for entry in entries.values():
        en, ru = name_key(entry["en"]), name_key(entry["ru"])
        entry["article_candidates"] = [
            hit for hit in titles.get(en, {}).values()
            if "qualifier" not in hit or entry["record_type"] in QUALIFIERS[hit["qualifier"]]
        ]
        if re.search(r"[а-я]", ru):
            pairs.add((en, ru))
            candidates_by_russian[ru].add(en)
            translations[en].add(ru)
            if entry["article_candidates"]:
                linked_pairs.add((en, ru))
        article_ids.update(hit["article_id"] for hit in entry["article_candidates"])
    return {
        "schema": "skyrim-se-display-names-v1",
        "source_sha256": source_hashes,
        "articles_sha256": sha256(articles),
        "summary": {
            "named_forms": len(entries),
            "pairs_with_cyrillic": len(pairs),
            "english_names": len(translations),
            "english_names_with_multiple_russian_names": sum(len(names) > 1 for names in translations.values()),
            "russian_names": len(candidates_by_russian),
            "russian_names_with_multiple_english_names": sum(
                len(names) > 1 for names in candidates_by_russian.values()
            ),
            "pairs_with_uesp_candidates": len(linked_pairs),
            "candidate_articles": len(article_ids),
            **counts,
        },
        "entries": sorted(entries.values(), key=lambda entry: entry["form_id"]),
    }


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="Skyrim Special Edition Data folder")
    parser.add_argument("--articles", type=Path, default=ROOT / "data/processed/skyrim/articles.jsonl")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts/skyrim-names-ru-en.json")
    args = parser.parse_args()
    inputs = [args.articles, *(args.data_dir / name for name in ("Skyrim - Interface.bsa", *MASTERS))]
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("--output must be separate from the game and corpus input files.")
    temporary = None
    try:
        result = export(args.data_dir, args.articles)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile("w", encoding="utf-8", dir=args.output.parent, delete=False) as file:
            temporary = Path(file.name)
            json.dump(result, file, ensure_ascii=False, indent=2)
            file.write("\n")
        temporary.replace(args.output)
    except (OSError, ValueError, IndexError, struct.error, zlib.error) as error:
        parser.exit(1, f"Skyrim name export failed: {error}\n")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({"output": str(args.output), **result["summary"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
