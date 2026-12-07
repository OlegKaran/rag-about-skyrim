"""Resolve saved chunk IDs against the exact local Skyrim corpus snapshot."""
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

# The prepared JSONL starts each row with an ASCII UUID. Parse normally if it was reformatted.
ID_PREFIX = re.compile(rb'^\{"id":"([0-9a-f-]{36})",')


def file_stamp(stream):
    stat = os.fstat(stream.fileno())
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class ChunkCorpus:
    def __init__(self, path):
        self.path = Path(path)
        self.stamp = None
        self.digest = None
        self.offsets = {}

    def _index(self, stream, stamp):
        digest = hashlib.sha256()
        offsets = {}
        offset = 0
        for line in stream:
            digest.update(line)
            if line.strip():
                match = ID_PREFIX.match(line)
                chunk_id = match[1].decode('ascii') if match else json.loads(line)['id']
                if chunk_id in offsets:
                    raise ValueError('Duplicate chunk ID in the local corpus')
                offsets[chunk_id] = offset
            offset += len(line)
        if file_stamp(stream) != stamp:
            raise OSError('The corpus changed while building its index')
        self.digest, self.offsets, self.stamp = digest.hexdigest(), offsets, stamp

    def lookup(self, ids, expected_digest):
        if not ids or not expected_digest:
            return {}
        try:
            with self.path.open('rb') as stream:
                stamp = file_stamp(stream)
                if stamp != self.stamp:
                    self._index(stream, stamp)
                if self.digest != expected_digest:
                    return {}
                chunks = {}
                for chunk_id in ids:
                    if chunk_id not in self.offsets:
                        continue
                    stream.seek(self.offsets[chunk_id])
                    row = json.loads(stream.readline())
                    if (row['id'] == chunk_id and isinstance(row['page_content'], str)
                            and isinstance(row['metadata'], dict)):
                        chunks[chunk_id] = {'text': row['page_content'], 'metadata': row['metadata']}
                return chunks if file_stamp(stream) == stamp else {}
        except (OSError, ValueError, KeyError, TypeError):
            # Missing, damaged or replaced corpus: never supply evidence from another snapshot.
            return {}
