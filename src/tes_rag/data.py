from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict
    retrieval_score: float | None = None


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_chunks(path: Path, size: int = 1024, overlap: int = 124) -> list[Chunk]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=size, chunk_overlap=overlap)
    result = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            metadata, sections = row["metadata"], row["clean_text"]
            if metadata.get("game") != "Oblivion":
                raise ValueError(f"{path}:{number}: ожидалась игра Oblivion.")
            if not metadata.get("title") or not isinstance(sections, dict):
                raise ValueError(f"{path}:{number}: неверный формат статьи.")
            for title, text in sections.items():
                if not isinstance(text, str):
                    raise ValueError(f"{path}:{number}: раздел {title!r} должен быть строкой.")
                if not text.strip():
                    continue
                for index, part in enumerate(splitter.split_text(text)):
                    chunk_metadata = {**metadata, "section_title": title, "chunk_index": index}
                    identity = json.dumps([chunk_metadata, part], sort_keys=True, ensure_ascii=False)
                    chunk_id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity))
                    if chunk_id not in seen:
                        result.append(Chunk(chunk_id, part, chunk_metadata))
                        seen.add(chunk_id)
    if not result:
        raise ValueError(f"{path}: корпус пуст.")
    return result
