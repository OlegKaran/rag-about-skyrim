"""Adapter for the existing Gradio 5 API, isolated from UI and model imports."""
from __future__ import annotations

from dataclasses import dataclass
from uuid import uuid4

from .config import local_gradio_credentials, server_url


class ConnectionProblem(Exception):
    pass


@dataclass
class Reply:
    history: list[dict[str, str]]
    sources: str
    debug: dict | None = None


def parse_reply(value, question: str, request_id: str | None = None) -> Reply:
    if not isinstance(value, (list, tuple)) or len(value) not in {3, 4}:
        raise ConnectionProblem("Сервер вернул ответ неизвестного формата. Проверьте версию notebook.")
    history, _, sources = value[:3]
    debug = value[3] if len(value) == 4 else None
    if debug is not None and (not isinstance(debug, dict) or debug.get("schema") != "tes-rag-trace-v1"
            or debug.get("game") != "Skyrim" or debug.get("question") != question
            or (request_id is not None and debug.get("request_id") != request_id)):
        raise ConnectionProblem("Отладочная информация не относится к этому запросу. Переподключитесь.")
    if (not isinstance(history, list) or len(history) < 2 or not isinstance(sources, str)
            or any(not isinstance(m, dict) or m.get("role") not in {"user", "assistant"}
                   or not isinstance(m.get("content"), str) for m in history)):
        raise ConnectionProblem("Сервер не вернул ожидаемый диалог. Начните новое подключение.")
    if (history[-2]["role"] != "user" or history[-2]["content"] != question
            or history[-1]["role"] != "assistant"):
        raise ConnectionProblem("Ответ не относится к последнему вопросу. Начните новое подключение.")
    return Reply([{k: m[k] for k in ("role", "content")} for m in history], sources, debug)


class GradioTransport:
    def __init__(self, url, username="", password="", *, client_factory=None):
        self.url = server_url(url)
        if bool(username) != bool(password):
            raise ValueError("Укажите и имя, и пароль, либо оставьте оба поля пустыми.")
        self.auth = (username, password) if username else None
        self.client_factory = client_factory
        self.client = None
        self.supports_debug = False
        self.capabilities = None

    def connect(self):
        from gradio_client.exceptions import AuthenticationError

        if self.client_factory is None:
            from gradio_client import Client
            self.client_factory = Client

        def make_client(auth):
            return self.client_factory(self.url, verbose=False, auth=auth, hf_token=False,
                # NetworkWorker serializes app requests, but Gradio also needs event-reader workers.
                max_workers=8, analytics_enabled=False, download_files=False, httpx_kwargs={"timeout": 30.0})

        try:
            self.client = make_client(self.auth)
        except AuthenticationError:
            if self.auth is not None:
                raise ConnectionProblem("Сервер отклонил данные для входа.") from None
            credentials = local_gradio_credentials()
            if not all(credentials):
                raise ConnectionProblem("Для этого сервера задайте GRADIO_USERNAME и GRADIO_PASSWORD в .env.") from None
            try:
                self.client = make_client(credentials)
            except AuthenticationError:
                raise ConnectionProblem("Сервер отклонил данные для входа из .env.") from None
        endpoints = self.client.view_api(print_info=False, return_format="dict").get("named_endpoints", {})
        if not all(name in endpoints for name in ("/ask", "/select_game", "/clear_chat")):
            raise ConnectionProblem("Это другой сервер: не найдены методы TES Assistant.")
        self.client.predict("Skyrim", api_name="/select_game")
        self.supports_debug = "/ask_debug" in endpoints
        self.capabilities = (self.client.predict(api_name="/runtime_options")
                             if "/runtime_options" in endpoints and "/ask_configured" in endpoints else None)

    def ask(self, question, request_id=None, options=None, *, debug=True):
        if self.client is None:
            raise ConnectionProblem("Сначала подключитесь к серверу.")
        question = question.strip()
        if not 1 <= len(question) <= 4000:
            raise ValueError("Введите вопрос длиной от 1 до 4000 символов.")
        request_id = request_id or str(uuid4())
        if self.capabilities is not None:
            options = dict(options or {})
            if not debug and self.capabilities.get("debug_toggle"):
                options["debug"] = False
            result = self.client.predict(question, request_id, options, api_name="/ask_configured")
            reply = parse_reply(result, question, request_id)
            if not debug:
                reply.debug = None
            return reply
        options = options or {}
        if options.keys() - {"candidates", "top_n"}:
            raise ConnectionProblem("Для выбранных настроек нужен обновлённый сервер.")
        limits = (options.get("candidates", 40), options.get("top_n", 5))
        if debug and self.supports_debug:
            result = self.client.predict(question, "Skyrim", *limits, request_id, api_name="/ask_debug")
            return parse_reply(result, question, request_id)
        return parse_reply(self.client.predict(question, "Skyrim", *limits, api_name="/ask"), question)

    def clear(self):
        if self.client is None:
            raise ConnectionProblem("Сначала подключитесь к серверу.")
        self.client.predict(api_name="/clear_chat")

    def configure_api(self, api_key, base_url, model):
        if self.client is None or not (self.capabilities or {}).get("personal_api"):
            raise ConnectionProblem("Для подключения внешнего API обновите сервер Companion.")
        result = self.client.predict(api_key, base_url, model, api_name="/configure_api")
        if (not isinstance(result, dict) or not isinstance(result.get("message"), str)
                or not isinstance(result.get("applied"), bool)
                or not isinstance(result.get("models"), list)
                or not all(isinstance(model, str) for model in result["models"])):
            raise ConnectionProblem("Сервер вернул неизвестный формат настроек API.")
        return result

    def unload_ollama(self):
        if self.client is None or not (self.capabilities or {}).get("unload_ollama"):
            raise ConnectionProblem("Этот сервер не поддерживает выгрузку Ollama.")
        return self.client.predict(api_name="/unload_ollama")

    def close(self):
        if self.client is not None:
            self.client.close()


def public_error(error):
    # HTTP exception text may contain auth data, tokens or private endpoint details.
    if isinstance(error, ConnectionProblem):
        return str(error)
    return "Не удалось связаться с сервером. Проверьте адрес и состояние сессии Kaggle."
