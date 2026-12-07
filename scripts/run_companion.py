"""Run the desktop client using its small, separate virtual environment."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tes_companion.app import main  # noqa: E402

if __name__ == "__main__":
    main()
