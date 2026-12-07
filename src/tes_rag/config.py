from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GAMES = {"Oblivion": "The Elder Scrolls IV: Oblivion", "Skyrim": "The Elder Scrolls V: Skyrim"}
API_KEY_ENV = "TES_LLM_API_KEY"
LLM_QUERY_MODES = {"standalone", "english", "multi_query"}
QUERY_MODES = ("baseline", "aliases", "standalone", "english", "multi_query")


@dataclass(frozen=True)
class Settings:
    root: Path
    config: dict
    qdrant_url: str
    qdrant_api_key: str = field(repr=False)
    ollama_url: str = "http://127.0.0.1:11434"
    llm_api_key: str = field(default="", repr=False)

    @property
    def game(self) -> str:
        return self.config["game"]

    @property
    def collection(self) -> str:
        return self.config["collection"]

    @property
    def data_path(self) -> Path:
        return self.root / self.config["data_path"]

    def require_qdrant(self) -> None:
        if not self.qdrant_url or not self.qdrant_api_key:
            raise ValueError("Задайте QDRANT_URL и QDRANT_API_KEY в .env или Kaggle Secrets.")


def read_config(path: str | Path | None = None, game: str | None = None) -> dict:
    """Resolve non-secret launch overrides. This is also used before Kaggle installs dependencies."""
    if game is not None and game not in GAMES:
        raise ValueError(f"Неизвестная игра: {game}")
    path = Path(path).resolve() if path else ROOT / f"configs/{(game or 'Oblivion').lower()}.toml"
    with path.open("rb") as stream:
        config = tomllib.load(stream)
    if config["game"] not in GAMES or (game and config["game"] != game):
        raise ValueError("Игра не поддерживается или не совпадает с конфигурацией.")
    if config["game"] == "Oblivion":
        size, overlap = config["chunking"]["size"], config["chunking"]["overlap"]
    else:
        size, overlap = config["chunking"]["max_tokens"], config["chunking"]["overlap_tokens"]
    if not 0 <= overlap < size:
        raise ValueError("Нужно 0 <= chunk overlap < chunk size.")
    generation = config["generation"]
    api = generation.setdefault("api", {})
    overrides = (
        ("TES_GENERATION_BACKEND", generation, "backend"),
        ("TES_OLLAMA_MODEL", config["models"], "generator"),
        ("TES_OLLAMA_THINKING", generation, "ollama_thinking"),
        ("TES_API_BASE_URL", api, "base_url"),
        ("TES_API_MODEL", api, "model"),
        ("TES_API_THINKING", api, "thinking"),
    )
    for variable, target, key in overrides:
        if value := os.getenv(variable):
            target[key] = value.strip()
    for variable, key in [("TES_QUERY_BACKEND", "generator_backend"),
                          ("TES_QUERY_MODEL", "generator_model")]:
        if value := os.getenv(variable):
            config.setdefault("query", {})[key] = value.strip()
    if config["game"] == "Skyrim" and (value := os.getenv("TES_SKYRIM_OFFICIAL_NAMES")):
        value = value.strip().casefold()
        if value not in {"on", "off"}:
            raise ValueError("Для TES_SKYRIM_OFFICIAL_NAMES укажите on или off.")
        generation["official_names"] = value == "on"
    return config


def generator_selection(config: dict, *, for_query: bool = False) -> tuple[str, str]:
    generation = config["generation"]
    query = config.get("query", {}) if for_query else {}
    backend = query.get("generator_backend", generation.get("backend", "ollama"))
    if backend not in {"ollama", "openai-compatible"}:
        raise ValueError("Выберите backend ollama или openai-compatible.")
    default_model = (config["models"]["generator"] if backend == "ollama"
                     else generation.get("api", {}).get("model", "deepseek-flash"))
    model = query.get("generator_model", default_model)
    if not isinstance(model, str) or not model.strip():
        raise ValueError("Укажите модель генератора.")
    return backend, model


def load_settings(path: str | Path | None = None, game: str | None = None) -> Settings:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    return Settings(
        ROOT, read_config(path, game), os.getenv("QDRANT_URL", ""), os.getenv("QDRANT_API_KEY", ""),
        os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/"),
        os.getenv(API_KEY_ENV, "").strip(),
    )
