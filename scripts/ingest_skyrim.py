from __future__ import annotations

import argparse
from pathlib import Path

from tes_rag.skyrim_index import upload_prepared

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Upload prepared Skyrim embeddings without re-splitting")
    parser.add_argument("--embeddings", type=Path, required=True)
    args = parser.parse_args()
    upload_prepared(Path(__file__).resolve().parents[1], args.embeddings)
