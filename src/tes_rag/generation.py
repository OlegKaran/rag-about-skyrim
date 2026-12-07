from __future__ import annotations

import math
import socket
import time
from dataclasses import replace
from ipaddress import ip_address
from typing import Protocol
from urllib.parse import urlsplit

import httpx

from .config import API_KEY_ENV, Settings, generator_selection

DEEPSEEK_PRICING_DATE = "2026-12-03"
DEEPSEEK_PRICES = {
    # Documented revision, off-peak USD per 1M cached input / uncached input / output tokens.
    "deepseek-flash": ("DeepSeek-V4.1-Flash-1017", 0.003, 0.15, 0.6),
    "deepseek-v4-pro": ("DeepSeek-V4-Pro-0813", 0.022, 0.66, 1.98),
}
POLZA_BASE_URL = "https://polza.ai/api/v1"
POLZA_V41_FLASH = "deepseek/deepseek-v4.1-flash"
POLZA_V41_FLASH_MAX_PRICE = {"prompt": 30, "completion": 65}  # RUB per million tokens
POLZA_MODELS = ("deepseek/deepseek-v4-flash", "deepseek/deepseek-v4-pro")


class Generator(Protocol):
    info: dict
    supports_telemetry: bool

    def check(self) -> None: ...

    def chat(self, messages: list[dict], temperature: float | None = None, *,
             max_output_tokens: int | None = None, response_format: str | None = None,
             telemetry: dict | None = None) -> str: ...


class GeneratorError(RuntimeError):
    def __init__(self, message, *, status_code=None):
        super().__init__(message)
        self.status_code = status_code


def build_generator(settings: Settings, *, for_query: bool = False) -> Generator:
    backend, model = generator_selection(settings.config, for_query=for_query)
    if backend == "ollama":
        return Ollama(settings, model)
    return ChatCompletions(settings, model)


def connect_personal_api(settings: Settings, api_key: str, base_url: str, model: str, *,
                         transport=None) -> ChatCompletions:
    if not all(isinstance(value, str) for value in (api_key, base_url, model)):
        raise ValueError("Укажите адрес API, модель и ключ.")
    api_key, model = api_key.strip(), model.strip()
    if not 1 <= len(api_key) <= 4096 or any(not 33 <= ord(char) <= 126 for char in api_key):
        raise ValueError("Введите действующий API-ключ без пробелов.")
    if not 1 <= len(model) <= 256 or not model.isprintable():
        raise ValueError("Введите идентификатор модели из настроек сервиса.")
    base_url = base_url.strip().rstrip("/").removesuffix("/chat/completions")
    invalid_url = "Укажите общедоступный HTTPS-адрес API без учётных данных и параметров."
    try:
        url = httpx.URL(base_url)
    except httpx.InvalidURL:
        raise ValueError(invalid_url) from None
    if (url.scheme != "https" or not url.host or url.userinfo or "?" in base_url or "#" in base_url
            or len(base_url) > 2048):
        raise ValueError(invalid_url)
    api = {"base_url": str(url).rstrip("/")}
    if api["base_url"] == POLZA_BASE_URL:
        api["selectable_models"] = POLZA_MODELS
    elif url.host == "api.deepseek.com":
        api["selectable_models"] = tuple(DEEPSEEK_PRICES)
    config = {**settings.config, "generation": {**settings.config["generation"], "api": api}}
    generator = ChatCompletions(replace(settings, config=config, llm_api_key=api_key),
                                 model, transport=transport, public_only=True)
    generator.check()
    return generator


class PublicAPITransport(httpx.HTTPTransport):
    """Keep caller-supplied URLs on public HTTPS addresses."""

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        hostname = request.url.raw_host.decode("ascii")
        try:
            hosts = socket.getaddrinfo(hostname, request.url.port or 443, type=socket.SOCK_STREAM)
        except OSError:
            raise GeneratorError("Не удалось найти сервер API. Проверьте адрес.") from None
        addresses = dict.fromkeys(ip_address(row[4][0]) for row in hosts)
        failure = None
        for address in addresses:
            address = getattr(address, "ipv4_mapped", None) or address
            if not address.is_global or address.is_multicast or address.is_reserved:
                continue
            # Connect to the checked address without a second DNS lookup. TLS and Host use the original name.
            pinned = httpx.Request(request.method, request.url.copy_with(host=str(address)),
                                   headers=request.headers, stream=request.stream,
                                   extensions={**request.extensions, "sni_hostname": hostname})
            try:
                return super().handle_request(pinned)
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                failure = error
        if failure is not None:
            raise failure
        raise GeneratorError("Укажите общедоступный HTTPS-адрес API.")


def output_limit(config: dict, requested: int | None) -> int:
    limit = config["max_output_tokens"]
    if type(limit) is not int or limit <= 0 or (
        requested is not None and (type(requested) is not int or requested <= 0)
    ):
        raise ValueError("Лимит токенов генератора должен быть положительным целым.")
    return limit if requested is None else min(limit, requested)


def chat_recorded(generator, messages, attempt=None, **options) -> str:
    """Keep usage and timing for failed calls, grounding retries, and query preparation."""
    if attempt is None:
        return generator.chat(messages, **options)
    attempt.update(getattr(generator, "info", {}))
    telemetry = {}
    if getattr(generator, "supports_telemetry", False):
        options["telemetry"] = telemetry
    started = time.perf_counter()
    try:
        attempt["text"] = generator.chat(messages, **options)
        return attempt["text"]
    except Exception as error:
        attempt["error"] = type(error).__name__
        raise
    finally:
        attempt.update(telemetry)
        attempt["seconds"] = time.perf_counter() - started


def token_count(value):
    return value if type(value) is int and value >= 0 else None


class Ollama:
    supports_telemetry = True

    def __init__(self, settings: Settings, model: str | None = None, *, transport=None):
        self.settings = settings
        self.model = model or settings.config["models"]["generator"]
        self.transport = transport
        self.thinking = settings.config["generation"].get("ollama_thinking", "model_default")
        if self.thinking not in {"model_default", "enabled", "disabled"}:
            raise ValueError("ollama_thinking: model_default, enabled или disabled.")
        self.info = {"backend": "ollama", "model": self.model, "thinking": self.thinking}

    def check(self) -> None:
        with httpx.Client(timeout=15, trust_env=False, transport=self.transport) as client:
            response = client.get(f"{self.settings.ollama_url}/api/tags")
            response.raise_for_status()
            names = {item["name"]: item for item in response.json()["models"]}
        model = names.get(self.model) or names.get(f"{self.model}:latest")
        if model is None:
            raise ValueError(f"Модель {self.model} не установлена. Выполните ollama pull {self.model}")
        if model.get("digest"):
            self.info["model_version"] = model["digest"]

    def is_loaded(self, client: httpx.Client) -> bool:
        response = client.get(f"{self.settings.ollama_url}/api/ps")
        names = {self.model, f"{self.model}:latest"}
        return any(model["name"] in names for model in response.raise_for_status().json()["models"])

    def unload(self) -> bool:
        """Release this model's memory, leaving its installed weights intact."""
        try:
            with httpx.Client(timeout=15, trust_env=False, transport=self.transport) as client:
                if not self.is_loaded(client):
                    return False
                response = client.post(f"{self.settings.ollama_url}/api/generate", json={
                    "model": self.model, "keep_alive": 0, "stream": False,
                })
                response.raise_for_status()
                for _ in range(10):
                    if not self.is_loaded(client):
                        return True
                    time.sleep(0.2)
        except (httpx.HTTPError, ValueError, TypeError, KeyError):
            raise GeneratorError("Не удалось подтвердить выгрузку модели из Ollama.") from None
        raise GeneratorError("Ollama пока держит модель в памяти. Повторите выгрузку позже.")

    def chat(self, messages: list[dict], temperature: float | None = None, *,
             max_output_tokens: int | None = None, response_format=None, telemetry=None) -> str:
        config = self.settings.config["generation"]
        with httpx.Client(timeout=config["timeout_seconds"], trust_env=False,
                          transport=self.transport) as client:
            response = client.post(f"{self.settings.ollama_url}/api/chat", json={
                "model": self.model, "messages": messages, "stream": False,
                **({"format": response_format} if response_format else {}),
                **({"think": self.thinking == "enabled"} if self.thinking != "model_default" else {}),
                "options": {
                    "temperature": config["temperature"] if temperature is None else temperature,
                    "num_ctx": config["context_window"],
                    "num_predict": output_limit(config, max_output_tokens),
                },
            })
            response.raise_for_status()
            result = response.json()
        if telemetry is not None:
            telemetry["ollama"] = {key: result.get(key) for key in [
                "prompt_eval_count", "eval_count", "total_duration", "load_duration",
                "prompt_eval_duration", "eval_duration",
            ]}
            telemetry["model"] = result.get("model") or self.model
            telemetry["finish_reason"] = result.get("done_reason")
            telemetry["usage"] = {
                "input_tokens": token_count(result.get("prompt_eval_count")),
                "output_tokens": token_count(result.get("eval_count")),
            }
            if result["message"].get("thinking"):
                telemetry["thinking"] = "enabled"
        return result["message"]["content"]


class ChatCompletions:
    supports_telemetry = True

    def __init__(self, settings: Settings, model: str, *, transport=None, public_only=False):
        self.settings = settings
        self.model = model
        self.transport = transport
        self.public_only = public_only
        config = settings.config["generation"].get("api", {})
        self.base_url = config.get("base_url", "https://api.deepseek.com/v1").rstrip("/")
        url = urlsplit(self.base_url)
        loopback = url.hostname in {"localhost", "127.0.0.1", "::1"}
        if (not url.hostname or url.username is not None or url.query or url.fragment
                or not (url.scheme == "https" or (url.scheme == "http" and loopback))):
            raise ValueError("Укажите URL API без учётных данных и параметров. Для внешнего API нужен HTTPS.")
        self.deepseek = url.hostname == "api.deepseek.com"
        self.polza = self.base_url == POLZA_BASE_URL
        self.thinking = config.get("thinking", "disabled") if self.deepseek else "provider_default"
        if self.deepseek and self.thinking not in {"disabled", "enabled"}:
            raise ValueError("DeepSeek thinking: disabled или enabled.")
        if self.polza and model.startswith("deepseek/"):
            self.thinking = "disabled"
        if not settings.llm_api_key:
            raise ValueError(f"Задайте {API_KEY_ENV} на сервере в .env или Kaggle Secrets.")
        self.info = {"backend": "openai-compatible", "provider": url.hostname,
                     "model": model, "thinking": self.thinking}
        if self.polza and model == POLZA_V41_FLASH:
            self.info["max_price_rub_per_million"] = POLZA_V41_FLASH_MAX_PRICE.copy()
        self.selectable_models = (model,)

    def request(self, method, path, *, timeout, payload=None):
        try:
            # Do not follow redirects or forward the bearer token through ambient proxies.
            transport = self.transport
            if transport is None and self.public_only:
                transport = PublicAPITransport(trust_env=False)
            with httpx.Client(timeout=timeout, trust_env=False, transport=transport) as client:
                response = client.request(method, self.base_url + path, json=payload,
                                          headers={"Authorization": f"Bearer {self.settings.llm_api_key}"})
                response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if status in {401, 403}:
                raise GeneratorError(
                    f"Внешний API отклонил доступ (HTTP {status}). Проверьте адрес и права ключа.",
                    status_code=status,
                ) from None
            if status == 402:
                raise GeneratorError(
                    "Внешний API отклонил запрос (HTTP 402). Проверьте баланс и лимиты.",
                    status_code=status,
                ) from None
            raise GeneratorError(f"Внешний API вернул HTTP {status}.", status_code=status) from None
        except httpx.RequestError as error:
            raise GeneratorError(f"Ошибка связи с внешним API ({type(error).__name__}).") from None
        except ValueError:
            raise GeneratorError("Внешний API вернул некорректный JSON.") from None

    def check(self) -> None:
        if self.polza:
            # The model catalogue is public. This endpoint checks the actual key without generating text.
            self.request("GET", "/key", timeout=15)
        try:
            result = self.request("GET", "/models", timeout=15)
        except GeneratorError as error:
            if self.deepseek or self.polza or error.status_code not in {404, 405, 501}:
                raise
            self.info["availability"] = "server_responded_no_model_listing"
            return
        if not isinstance(result, dict) or not isinstance(result.get("data"), list):
            raise GeneratorError("Внешний API вернул некорректный список моделей.")
        listed = {item["id"] for item in result["data"] if isinstance(item, dict) and isinstance(item.get("id"), str)}
        if self.model not in listed:
            raise ValueError("Указанной модели нет в списке моделей API. Проверьте её идентификатор.")
        allowed = self.settings.config["generation"]["api"].get("selectable_models", [])
        self.selectable_models = tuple(dict.fromkeys([self.model, *(m for m in allowed if m in listed)]))

    def for_model(self, model):
        if model not in self.selectable_models:
            raise ValueError("Эта модель недоступна на подключённом сервере.")
        return ChatCompletions(self.settings, model, transport=self.transport, public_only=self.public_only)

    def chat(self, messages: list[dict], temperature: float | None = None, *,
             max_output_tokens: int | None = None, response_format=None, telemetry=None) -> str:
        config = self.settings.config["generation"]
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "max_tokens": output_limit(config, max_output_tokens)}
        if self.thinking != "enabled":
            payload["temperature"] = config["temperature"] if temperature is None else temperature
        if self.deepseek:
            payload["thinking"] = {"type": self.thinking}
        if self.polza and self.thinking == "disabled":
            if self.model == POLZA_V41_FLASH:
                # This Polza model only accepts low, medium, and high in the effort field.
                payload["reasoning"] = {"enabled": False}
                payload["provider"] = {"sort": "price", "max_price": POLZA_V41_FLASH_MAX_PRICE}
            else:
                payload["reasoning"] = {"effort": "none"}
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}
        elif response_format is not None:
            raise ValueError("Поддерживается формат ответа json.")
        try:
            result = self.request("POST", "/chat/completions",
                                  timeout=config["timeout_seconds"], payload=payload)
        except GeneratorError as error:
            if telemetry is not None and error.status_code is not None:
                telemetry["http_status"] = error.status_code
            raise
        try:
            choice = result["choices"][0]
            if telemetry is not None:
                self.record_usage(result, choice, telemetry)
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError, AttributeError):
            raise GeneratorError("Внешний API не вернул сообщение.") from None
        if content is None and choice.get("finish_reason") == "length":
            return ""
        if not isinstance(content, str):
            raise GeneratorError("Внешний API не вернул текст ответа.")
        return content

    def record_usage(self, result, choice, telemetry):
        returned_model = result.get("model") or self.model
        telemetry.update({"model": returned_model, "requested_model": self.model,
                          "finish_reason": choice.get("finish_reason")})
        for field in ("model_version", "system_fingerprint"):
            if isinstance(result.get(field), str):
                telemetry[field] = result[field]
        price = DEEPSEEK_PRICES.get(self.model) if self.deepseek else None
        if price and returned_model in (self.model, price[0]):
            telemetry["documented_model_version"] = price[0]
        else:
            price = None
        usage = result.get("usage")
        if not isinstance(usage, dict):
            return
        prompt = usage.get("prompt_tokens_details") or {}
        completion = usage.get("completion_tokens_details") or {}
        input_tokens = token_count(usage.get("prompt_tokens"))
        cached = token_count(usage.get("prompt_cache_hit_tokens", prompt.get("cached_tokens")))
        uncached = token_count(usage.get("prompt_cache_miss_tokens"))
        if uncached is None and cached is not None and input_tokens is not None and cached <= input_tokens:
            uncached = input_tokens - cached
        output = token_count(usage.get("completion_tokens"))
        telemetry["usage"] = {
            "input_tokens": input_tokens, "cached_input_tokens": cached,
            "uncached_input_tokens": uncached, "output_tokens": output,
            "reasoning_tokens": token_count(completion.get("reasoning_tokens")),
            "total_tokens": token_count(usage.get("total_tokens")),
        }
        cost = usage.get("cost", usage.get("cost_rub", result.get("cost")))
        if type(cost) in {int, float} and math.isfinite(cost) and cost >= 0:
            telemetry["cost"] = {"source": "provider", "amount": cost,
                                 "currency": usage.get("cost_currency") or usage.get("currency")
                                             or result.get("currency") or ("RUB" if self.polza else None)}
        elif price and None not in (cached, uncached, output):
            # completion_tokens already includes reasoning. Peak rates are twice off-peak rates.
            off_peak = (cached * price[1] + uncached * price[2] + output * price[3]) / 1_000_000
            telemetry["cost"] = {"source": "estimate", "currency": "USD",
                                 "tariff_date": DEEPSEEK_PRICING_DATE,
                                 "off_peak": off_peak, "peak": 2 * off_peak}
