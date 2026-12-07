"""Settings the running Skyrim server can apply to one desktop request."""
from dataclasses import asdict, fields

from .config import generator_selection
from .generation import Ollama
from .query import QueryFeatures


def capabilities(pipeline, *, personal_api=False):
    config = pipeline.settings.config
    backend, model = generator_selection(config)
    query = config.get("query", {})
    answer_llm = getattr(pipeline, "llm", None)
    query_llm = getattr(getattr(pipeline, "query_preparer", None), "llm", None)
    query_backend, query_model = generator_selection(config, for_query=True)
    # A second local model would evict the answer model on the single-model Ollama server.
    ready_llm = (answer_llm is not None and (query_backend, query_model) == (backend, model)
                 or query_llm is not None and (query_backend != "ollama" or backend != "ollama"))
    names = getattr(pipeline, "skyrim_names", None) is not None
    hybrid = getattr(pipeline, "lexical", None) is not None
    features = QueryFeatures.from_mode(query.get("mode", "baseline"), query.get("rerank_language"))
    defaults = {
        "candidates": config["retrieval"]["candidates"], "top_n": config["retrieval"]["top_n"],
        "hybrid": hybrid and config["retrieval"].get("hybrid", False),
        "official_names": names and config["generation"].get("official_names", False),
        "query_history": True, "clarify": query.get("clarify_unresolved", False),
        **asdict(features), "model": model,
    }
    defaults["aliases"] = names and features.aliases
    if not ready_llm:
        defaults.update(standalone=False, english_branch=False, english_rerank=False)
    result = {"defaults": defaults, "hybrid": hybrid, "official_names": names, "query_llm": ready_llm,
              "backend": backend, "models": list(getattr(answer_llm, "selectable_models", (model,))),
              "debug_toggle": True}
    if personal_api:
        defaults["personal_api"] = False
        result.update(personal_api=True, unload_ollama=isinstance(answer_llm, Ollama))
    return result


def resolve_options(changes, caps, *, api_models=()):
    defaults = caps["defaults"]
    if not isinstance(changes, dict) or changes.keys() - defaults.keys():
        raise ValueError("Неизвестные параметры запроса.")
    if any(type(value) is not type(defaults[key]) for key, value in changes.items()):
        raise ValueError("Неверный тип параметра запроса.")
    options = {**defaults, **changes}
    if not (1 <= options["top_n"] <= 10 and options["top_n"] <= options["candidates"] <= 100):
        raise ValueError("Выберите от 1 до 100 кандидатов и до 10 источников в пределах числа кандидатов.")
    personal = options.get("personal_api", False)
    if personal and not api_models:
        raise ValueError("Подключите личный API-ключ.")
    if options["model"] not in (api_models if personal else caps["models"]):
        raise ValueError("Модель недоступна на этом сервере.")
    for key, resource in (("hybrid", "hybrid"), ("official_names", "official_names"),
                          ("aliases", "official_names")):
        if options[key] and not caps[resource]:
            raise ValueError(f"Сервер не загрузил ресурс для {key}.")
    if not (caps["query_llm"] or personal) and any(options[k] for k in ("standalone", "english_branch", "english_rerank")):
        raise ValueError("Модель для подготовки поискового запроса не загружена.")
    return options


def answer_arguments(options):
    args = options.copy()
    args.pop("personal_api", None)
    args["query_features"] = QueryFeatures(**{f.name: args.pop(f.name) for f in fields(QueryFeatures)})
    return args
