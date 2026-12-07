from __future__ import annotations

import logging
import os
import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from urllib.parse import quote, urlsplit

from .config import LLM_QUERY_MODES, Settings, generator_selection
from .diagnostics import runtime_info
from .generation import ChatCompletions, GeneratorError, connect_personal_api
from .live_options import answer_arguments, capabilities, resolve_options
from .pipeline import RAGPipeline, create_game_pipelines, game_settings, section_name

LOGGER = logging.getLogger(__name__)
EXAMPLES = {
    "Skyrim": [["Где собрать синие горноцветы?"],
               ["Как начать квест A Blade in the Dark?"],
               ["Кто обучает красноречию в Skyrim?"]],
    "Oblivion": [["Кто обучает красноречию в Oblivion?"],
                 ["Как начать квест A Brush with Death?"]],
}


def format_sources(sources) -> str:
    parts = []
    for i, (chunk, score) in enumerate(sources, 1):
        title = chunk.metadata["title"]
        url = chunk.metadata.get("source_url", "")
        if not isinstance(url, str) or urlsplit(url).scheme != "https" or urlsplit(url).hostname != "en.uesp.net":
            # Oblivion export titles lost punctuation; use UESP search instead of guessing.
            url = "https://en.uesp.net/w/index.php?search=" + quote(title)
        label = title.replace("[", r"\[").replace("]", r"\]")
        section = section_name(chunk.metadata)
        excerpt = chunk.text[:1200]
        fence = "`" * max(3, 1 + max((len(s) for s in re.findall(r"`+", excerpt)), default=0))
        parts.append(f"**[{i}] [{label}](<{url}>) — {section}**\n\n{fence}text\n{excerpt}\n{fence}\n\n"
                     f"<small>Оценка реранкера: {score:.3f} (не вероятность достоверности)</small>")
    return "\n\n---\n\n".join(parts) if parts else "Источники не найдены."


@dataclass
class ChatSession:
    game: str
    revision: int = 0
    histories: dict = field(default_factory=dict)
    sources: dict = field(default_factory=dict)
    personal_api: ChatCompletions | None = field(default=None, repr=False)

    def select(self, game):
        self.game = game
        self.revision += 1
        return list(self.histories.get(game, [])), self.sources.get(game, "")

    def clear(self):
        self.revision += 1
        self.histories[self.game] = []
        self.sources[self.game] = ""


class ChatController:
    def __init__(self, pipelines):
        self.pipelines = pipelines

    def ask(self, message, game, session, candidates, top_n, *, trace=None, **options):
        if game not in self.pipelines:
            raise ValueError("Неизвестная игра.")
        # Ignore stale queued requests after a game switch. History is authoritative server state.
        if game != session.game:
            return None
        revision = session.revision
        history = list(session.histories.get(game, []))
        if not message.strip():
            return history, "", session.sources.get(game, "")
        try:
            result = self.pipelines[game].answer(
                message, history=list(history), candidates=int(candidates), top_n=int(top_n),
                **({"trace": trace} if trace is not None else {}),
                **options,
            )
            answer, sources = result.text, format_sources(result.sources)
        except ValueError as exc:
            if trace is not None:
                trace.update({"outcome": "error", "error_type": type(exc).__name__})
            if session.revision != revision:
                return None
            return history, message, str(exc)
        except GeneratorError as exc:
            if trace is not None:
                trace.update({"outcome": "error", "error_type": type(exc).__name__})
            answer, sources = str(exc), "Запрос к генератору завершился ошибкой."
        except Exception as exc:
            if trace is not None:
                trace.update({"outcome": "error", "error_type": type(exc).__name__})
            LOGGER.exception("Question failed for %s", game)
            answer = "Не удалось получить ответ. Проверьте доступность Qdrant и генератора."
            sources = "Подробности ошибки записаны в серверный лог."
        if session.revision != revision or session.game != game:
            return None
        history.extend([{"role": "user", "content": message}, {"role": "assistant", "content": answer}])
        session.histories[game], session.sources[game] = history, sources
        return history, "", sources


def build_app(pipeline: RAGPipeline | dict, default_game: str | None = None, *, personal_api=False):
    import gradio as gr

    pipelines = pipeline if isinstance(pipeline, dict) else {pipeline.settings.game: pipeline}
    default_game = default_game or next(iter(pipelines))
    if default_game not in pipelines:
        raise ValueError("Игра по умолчанию отсутствует.")
    defaults = dict(pipelines[default_game].settings.config["retrieval"])
    defaults["candidates"] = max(p.settings.config["retrieval"]["candidates"] for p in pipelines.values())
    controller = ChatController(pipelines)
    skyrim = pipelines.get("Skyrim")
    desktop_caps = capabilities(skyrim, personal_api=personal_api) if skyrim is not None else None
    runtimes = {game: runtime_info(p.settings, answer_generator=getattr(p, "llm", None),
        query_generator=getattr(getattr(p, "query_preparer", None), "llm", None),
        catalog_sha256=getattr(getattr(p, "skyrim_names", None), "checksum", None))
        for game, p in pipelines.items()}

    def respond(message, game, candidates, top_n, session):
        result = controller.ask(message, game, session, candidates, top_n)
        return (*result, session) if result is not None else (gr.skip(),) * 4

    with gr.Blocks(title="TES Assistant — Skyrim и Oblivion", analytics_enabled=False) as demo:
        gr.Markdown("# TES Assistant\nВыберите игру. У Skyrim и Oblivion отдельные диалоги и источники.")
        game = gr.Dropdown(choices=list(pipelines), value=default_game, label="Игра", interactive=True)
        session = gr.State(ChatSession(default_game))
        chatbot = gr.Chatbot(type="messages", height=450, label=f"Диалог — {default_game}")
        message = gr.Textbox(label="Вопрос", max_lines=4)
        with gr.Row():
            submit = gr.Button("Спросить", variant="primary")
            clear = gr.Button("Очистить диалог")
        with gr.Accordion("Параметры поиска", open=False):
            candidates = gr.Slider(5, 80, value=defaults["candidates"], step=1, label="Кандидаты")
            top_n = gr.Slider(1, 10, value=defaults["top_n"], step=1, label="Фрагменты для ответа")
        sources = gr.Markdown()
        debug_result = gr.JSON(visible=False)
        client_request_id = gr.Textbox(visible=False)
        debug_submit = gr.Button(visible=False)
        examples = gr.Dataset(components=[message], samples=EXAMPLES[default_game], label="Примеры вопросов")
        examples.click(lambda sample: sample[0], inputs=examples, outputs=message, queue=False, api_name=False)
        gr.Markdown("Источник: [UESP](https://en.uesp.net/), снимок April 2025, "
                    "[CC BY-SA 2.5](https://creativecommons.org/licenses/by-sa/2.5/). "
                    "Данные очищены и разбиты на фрагменты; ответы могут содержать ошибки.")
        events = []
        for i, event in enumerate((submit.click, message.submit)):
            events.append(event(respond, [message, game, candidates, top_n, session],
                                [chatbot, message, sources, session],
                                concurrency_limit=1, concurrency_id="rag", api_name="ask" if i == 0 else False))

        def respond_debug(message, game, candidates, top_n, request_id, session, options=None, *,
                          generator=None, with_debug=True):
            if game not in pipelines:
                raise gr.Error("Неизвестная игра.")
            if not isinstance(request_id, str) or len(request_id) > 80:
                raise gr.Error("Неверный идентификатор запроса.")
            started = time.perf_counter()
            trace = None
            if with_debug:
                trace = {"schema": "tes-rag-trace-v1", "request_id": request_id or str(uuid.uuid4()),
                         "started_at": datetime.now(UTC).isoformat(), "game": game,
                         "question": message, "runtime": runtimes[game]}
                if options is not None:
                    trace["request_options"] = options
            arguments = {"candidates": candidates, "top_n": top_n}
            if options is not None:
                arguments = answer_arguments(options)
            if generator is not None:
                arguments["generator_override"] = generator
            result = controller.ask(message, game, session, trace=trace, **arguments)
            if trace is not None:
                trace.setdefault("timings", {})["server_total"] = time.perf_counter() - started
                if result is None:
                    trace["outcome"] = "discarded"
                else:
                    trace["final_answer"] = result[0][-1]["content"] if result[0] else ""
            if result is None:
                return gr.skip(), gr.skip(), gr.skip(), trace, session
            return *result, trace, session

        events.append(debug_submit.click(respond_debug,
            [message, game, candidates, top_n, client_request_id, session],
            [chatbot, message, sources, debug_result, session],
            concurrency_limit=1, concurrency_id="rag", api_name="ask_debug"))

        if desktop_caps is not None:
            gr.Button(visible=False).click(lambda: desktop_caps, inputs=[], outputs=gr.JSON(visible=False),
                                           queue=False, api_name="runtime_options")
            def configured(message, request_id, changes, session):
                try:
                    if not isinstance(changes, dict):
                        raise ValueError("Неверные параметры запроса.")
                    changes = changes.copy()
                    with_debug = changes.pop("debug", True)
                    if type(with_debug) is not bool:
                        raise ValueError("Неверное значение режима отладки.")
                    personal = session.personal_api
                    options = resolve_options(changes, desktop_caps,
                                              api_models=personal.selectable_models if personal else ())
                    generator = personal.for_model(options["model"]) if options.get("personal_api") else None
                except ValueError as exc:
                    raise gr.Error(str(exc)) from exc
                return respond_debug(message, "Skyrim", options["candidates"], options["top_n"],
                                     request_id, session, options, generator=generator, with_debug=with_debug)

            events.append(gr.Button(visible=False).click(configured,
                [message, client_request_id, gr.JSON(visible=False), session],
                [chatbot, message, sources, debug_result, session],
                concurrency_limit=1, concurrency_id="rag", api_name="ask_configured"))

            if personal_api:
                def configure_api(key, base_url, model, session):
                    if not key:
                        session.personal_api = None
                        return {"applied": True, "models": [], "message": "Внешний API отключён."}, session
                    try:
                        generator = connect_personal_api(skyrim.settings, key, base_url, model)
                    except (ValueError, GeneratorError) as exc:
                        return {"applied": False, "models": [], "message": str(exc)}, session
                    session.personal_api = generator
                    return {"applied": True, "models": list(generator.selectable_models),
                            "message": "Модель API подключена."}, session

                gr.Button(visible=False).click(configure_api,
                    [gr.Textbox(type="password", visible=False), gr.Textbox(visible=False),
                     gr.Textbox(visible=False), session], [gr.JSON(visible=False), session],
                    concurrency_limit=1, concurrency_id="rag", api_name="configure_api")

                if desktop_caps["unload_ollama"]:
                    def unload_ollama(session):
                        if session.personal_api is None:
                            return "Сначала подключите личный API-ключ."
                        try:
                            unloaded = skyrim.llm.unload()
                        except GeneratorError as exc:
                            return str(exc)
                        return "Модель Ollama выгружена из памяти." if unloaded else "Модель Ollama уже вне памяти."

                    gr.Button(visible=False).click(unload_ollama, [session], [gr.Textbox(visible=False)],
                        concurrency_limit=1, concurrency_id="rag", api_name="unload_ollama")

        def select_game(game, session):
            if game not in pipelines:
                raise gr.Error("Неизвестная игра.")
            history, citation_text = session.select(game)
            return (gr.update(value=history, label=f"Диалог — {game}"), "", citation_text, session,
                    gr.update(samples=EXAMPLES[game]))

        game.change(select_game, [game, session],
                    [chatbot, message, sources, session, examples],
                    queue=False, cancels=events, api_name="select_game")

        def clear_chat(session):
            session.clear()
            return [], "", "", session

        clear.click(clear_chat, inputs=session, outputs=[chatbot, message, sources, session],
                    queue=False, cancels=events, api_name="clear_chat")
    return demo


def gradio_auth(settings):
    username, password = os.getenv("GRADIO_USERNAME"), os.getenv("GRADIO_PASSWORD")
    if bool(username) != bool(password):
        raise ValueError("Укажите оба GRADIO_USERNAME/GRADIO_PASSWORD или ни одного.")
    if not username:
        for config in (item.config for item in settings):
            external_answer = generator_selection(config)[0] == "openai-compatible"
            external_query = (config.get("query", {}).get("mode") in LLM_QUERY_MODES
                              and generator_selection(config, for_query=True)[0] == "openai-compatible")
            if external_answer or external_query:
                raise ValueError("Для API-режима Gradio задайте GRADIO_USERNAME и GRADIO_PASSWORD.")
        return None
    return username, password


def launch(settings: Settings, share: bool = False, device: str | None = None):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    auth = gradio_auth(game_settings(settings).values())
    pipelines = create_game_pipelines(settings, device=device)
    try:
        pipelines["Skyrim"].warm_live_search()
        demo = build_app(pipelines, default_game=settings.game)
        demo.queue(max_size=8).launch(
            server_name=settings.config["ui"]["host"], server_port=settings.config["ui"]["port"],
            share=share or settings.config["ui"]["share"],
            auth=auth,
        )
    finally:
        for pipeline in pipelines.values():
            pipeline.close()
