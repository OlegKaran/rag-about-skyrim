from __future__ import annotations

import argparse
from pathlib import Path

from tes_rag.skyrim_index import encode_prepared

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute BGE-M3 for prepared Skyrim chunks on GPU")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    encode_prepared(Path(__file__).resolve().parents[1], args.output)
