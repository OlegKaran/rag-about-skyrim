from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS = ROOT / "artifacts/companion/settings.json"


def local_gradio_credentials() -> tuple[str, str]:
    values = dotenv_values(ROOT / ".env")
    username = os.getenv("GRADIO_USERNAME") or values.get("GRADIO_USERNAME") or ""
    password = os.getenv("GRADIO_PASSWORD") or values.get("GRADIO_PASSWORD") or ""
    return username, password


def server_url(value: str) -> str:
    value = value.strip().rstrip("/")
    parsed = urlsplit(value)
    if (not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.scheme not in {"http", "https"}):
        raise ValueError("Укажите адрес HTTPS без пароля, параметров и ссылки на страницу ноутбука.")
    if parsed.scheme == "http" and parsed.hostname not in {"localhost", "127.0.0.1", "::1"}:
        raise ValueError("HTTP разрешён только для локального тестового сервера. Для Kaggle нужен HTTPS.")
    if parsed.hostname.endswith("kaggle.com"):
        raise ValueError("Нужна ссылка запущенного приложения вида https://….gradio.live, а не ноутбука.")
    return value


@dataclass
class Preferences:
    url: str = ""
    width: int = 740
    height: int = 820
    connect_on_launch: bool = False

    @classmethod
    def read(cls, path: Path):
        try:
            values = json.loads(path.read_text(encoding="utf-8"))
            prefs = cls(**{k: v for k, v in values.items() if k in cls.__dataclass_fields__})
            if not isinstance(prefs.url, str):
                return cls()
            prefs.width = max(560, min(1400, int(prefs.width)))
            prefs.height = max(500, min(1600, int(prefs.height)))
            prefs.connect_on_launch = prefs.connect_on_launch is True
            return prefs
        except (OSError, ValueError, TypeError, AttributeError):
            return cls()

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(path)
