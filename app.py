"""Convenience entry point. See README for setup."""
from tes_rag.config import load_settings
from tes_rag.ui import launch

if __name__ == "__main__":
    launch(load_settings(game="Skyrim"))
