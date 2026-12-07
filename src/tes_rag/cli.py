from __future__ import annotations

import argparse
import json
from contextlib import closing

from .config import GAMES, LLM_QUERY_MODES, generator_selection, load_settings


def check_generators(settings, args, report):
    from .generation import Ollama, build_generator

    if args.ollama:
        Ollama(settings).check()
        report["ollama"] = "ready"
    if args.generator:
        generator = build_generator(settings)
        generator.check()
        report["generator"] = generator.info
        if settings.config.get("query", {}).get("mode") in LLM_QUERY_MODES:
            query_generator = generator
            if generator_selection(settings.config, for_query=True) != generator_selection(settings.config):
                query_generator = build_generator(settings, for_query=True)
                query_generator.check()
            report["query_generator"] = query_generator.info


def main():
    parser = argparse.ArgumentParser(description="TES RAG: Oblivion and Skyrim")
    parser.add_argument("--config", default=None)
    parser.add_argument("--game", choices=list(GAMES), default=None)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check", help="Check Qdrant and optionally the generator")
    check.add_argument("--ollama", action="store_true")
    check.add_argument("--generator", action="store_true")
    check.add_argument("--all-games", action="store_true")
    commands.add_parser("status", help="Show exact ingestion progress without requiring a full index")
    index = commands.add_parser("ingest", help="Resume an idempotent Oblivion upload")
    index.add_argument("--device", default=None)
    index.add_argument("--batch-size", type=int, default=32)
    serve = commands.add_parser("serve")
    serve.add_argument("--share", action="store_true")
    serve.add_argument("--device", default=None)
    args = parser.parse_args()
    game = args.game or ("Skyrim" if args.command == "serve" and not args.config else None)
    settings = load_settings(args.config, game=game)
    if args.command in {"check", "status"}:
        from .store import connect, validate_collection

        if args.command == "check" and args.all_games:
            report = {}
            with closing(connect(settings)) as client:
                for name in GAMES:
                    candidate = settings if name == settings.game else load_settings(game=name)
                    validate_collection(client, candidate)
                    report[name] = {"collection": candidate.collection,
                                    "points": client.count(candidate.collection, exact=True).count}
                    if args.generator:
                        check_generators(candidate, args, report[name])
            if args.ollama and not args.generator:
                check_generators(settings, args, report)
            print(json.dumps(report, indent=2))
            return
        with closing(connect(settings)) as client:
            collections = [c.name for c in client.get_collections().collections]
            report = {"collections": collections, "target": settings.collection}
            if settings.collection in collections:
                validate_collection(client, settings, require_data=args.command == "check")
                report["points"] = client.count(settings.collection, exact=True).count
                report["expected"] = settings.config.get("expected_chunks")
                report["complete"] = report["points"] == report["expected"]
            else:
                if args.command == "check":
                    raise RuntimeError(f"Нет коллекции {settings.collection}. Выполните ingest.")
                report.update({"points": 0, "complete": False})
            if args.command == "check" and (args.ollama or args.generator):
                check_generators(settings, args, report)
            print(json.dumps(report, indent=2))
    elif args.command == "ingest":
        if settings.game != "Oblivion":
            parser.error("Для готовых чанков Skyrim используйте scripts/ingest_skyrim.py.")
        from .ingest import ingest

        ingest(settings, device=args.device, batch_size=args.batch_size)
    elif args.command == "serve":
        from .ui import launch

        launch(settings, share=args.share, device=args.device)
