"""Kaggle runtime setup; imports no project dependencies before installation."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from contextlib import contextmanager, nullcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORKING = Path("/kaggle/working")
VENV = Path("/tmp/tes-rag-venv")
PYTHON = VENV / "bin/python"
UV = Path("/tmp/tes-rag-tools/uv")
OLLAMA_URL = "http://127.0.0.1:11434"


def run(*args, **kwargs):
    subprocess.run([str(arg) for arg in args], check=True, **kwargs)


def configure_secrets(required):
    try:
        from kaggle_secrets import UserSecretsClient
        secrets = UserSecretsClient()
    except Exception:
        missing = [name for name in required if not os.environ.get(name)]
        if missing:
            raise RuntimeError("Укажите в Kaggle Secrets или окружении " + ", ".join(missing) + ".") from None
        return

    for name in dict.fromkeys((*required, "GRADIO_USERNAME", "GRADIO_PASSWORD")):
        if os.environ.get(name):
            continue
        try:
            value = secrets.get_secret(name)
            if not value:
                raise ValueError(f"Пустой секрет: {name}")
            os.environ[name] = value
        except Exception:
            if name in required:
                raise RuntimeError(f"Добавьте и включите {name} в Add-ons → Secrets.") from None


def setup_python():
    global UV
    existing_uv = shutil.which("uv")
    if existing_uv:
        UV = Path(existing_uv)
    if not UV.exists():
        installer = Path("/tmp/tes-rag-uv-install.sh")
        urllib.request.urlretrieve("https://astral.sh/uv/install.sh", installer)
        run("sh", installer, env={**os.environ, "UV_INSTALL_DIR": str(UV.parent),
                                  "UV_NO_MODIFY_PATH": "1"})
    if not PYTHON.exists():
        run(UV, "venv", "--python", shutil.which("python3.12") or "3.12", VENV)
    if not shutil.which("nvidia-smi"):
        raise RuntimeError("Включите GPU accelerator в настройках Kaggle Notebook.")
    run("nvidia-smi", "--query-gpu=index,name,driver_version", "--format=csv")
    run(UV, "pip", "install", "--python", PYTHON, "torch==2.6.0",
        "--index-url", "https://download.pytorch.org/whl/cu124")
    run(UV, "pip", "install", "--python", PYTHON, "-r",
        ROOT / "requirements/runtime.lock.txt")
    run(UV, "pip", "install", "--python", PYTHON, "--no-deps", "-e", ROOT)
    run(UV, "pip", "check", "--python", PYTHON)


def install_ollama():
    if not shutil.which("ollama"):
        run("apt-get", "update", "-qq")
        run("apt-get", "install", "-y", "zstd", "pciutils")
        installer = WORKING / "ollama-install.sh"
        urllib.request.urlretrieve("https://ollama.com/install.sh", installer)
        run("sh", installer, env={"OLLAMA_VERSION": "0.11.8", **os.environ})


def ollama_models():
    with urllib.request.urlopen(f"{OLLAMA_URL}/api/tags", timeout=3) as response:
        return {model["name"] for model in json.load(response)["models"]}


def configure_model_cache(mode: str, *, legacy_root: Path = Path("/tmp"), include_ollama=True):
    for variable, name in (("HF_HOME", "huggingface"), ("OLLAMA_MODELS", "ollama")):
        if name == "ollama" and not include_ollama:
            continue
        legacy = legacy_root / f"tes-rag-{name}"
        target = WORKING / "tes-rag-models" / name if mode == "serve" else legacy
        if mode == "serve" and variable not in os.environ and legacy.is_dir() and not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(legacy), str(target))
            # An already running Ollama may still refer to its original path.
            legacy.symlink_to(target, target_is_directory=True)
        os.environ.setdefault(variable, str(target))


@contextmanager
def running_ollama(*, models_needed, allow_pull: bool):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": os.environ.get("TES_OLLAMA_CUDA_VISIBLE_DEVICES", "0"),
           "OLLAMA_HOST": "127.0.0.1:11434",
           "OLLAMA_NUM_PARALLEL": "1", "OLLAMA_MAX_LOADED_MODELS": "1",
           "OLLAMA_KEEP_ALIVE": "30m"}
    os.environ["OLLAMA_BASE_URL"] = OLLAMA_URL
    process = None
    try:
        try:
            models = ollama_models()
        except OSError:
            with (ROOT / "ollama.log").open("a") as log:
                process = subprocess.Popen(["ollama", "serve"], env=env, stdout=log,
                                           stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("Ollama завершилась при старте. См. ollama.log.") from None
                try:
                    models = ollama_models()
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise RuntimeError("Ollama не запустилась за 60 секунд. См. ollama.log.") from None
        for model in models_needed:
            if model in models or f"{model}:latest" in models:
                continue
            if not allow_pull:
                raise RuntimeError(f"В Ollama нет {model}. Подготовка требует запуска без --skip-setup.")
            run("ollama", "pull", model, env=env)
        yield
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


def required_generators(args):
    from tes_rag.config import LLM_QUERY_MODES, generator_selection, read_config

    if args.mode == "serve":
        games = ("Skyrim", "Oblivion")
    else:
        games = ("Skyrim" if args.mode == "companion" else args.game,)
    answer_enabled = args.mode != "evaluate" or args.evaluation_mode == "answer"
    targets = []
    for game in games:
        config = read_config(game=game)
        if answer_enabled:
            targets.append(generator_selection(config))
        mode = (getattr(args, "query_mode", None) if args.mode == "evaluate" else None) or config.get("query", {}).get("mode")
        if mode in LLM_QUERY_MODES or args.mode == "grid":
            targets.append(generator_selection(config, for_query=True))
    return list(dict.fromkeys(targets))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["serve", "companion", "evaluate", "grid"], default="serve")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--game", choices=["Skyrim", "Oblivion"], default="Skyrim")
    parser.add_argument("--evaluation-mode", choices=["answer", "retrieval"], default="answer")
    parser.add_argument("--candidates", type=int, default=40)
    parser.add_argument("--top-n", type=int, default=5)
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--embeddings", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--max-output-tokens", type=int)
    parser.add_argument("--query-mode", choices=["baseline", "aliases", "standalone", "english", "multi_query"])
    parser.add_argument("--rerank-language", choices=["original", "english"])
    parser.add_argument("--hybrid", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--clarify", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compare-glossary", action="store_true")
    parser.add_argument("--budget-rub", type=float, default=100.0)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--no-test", action="store_true")
    parser.add_argument("--session-minutes", type=int, default=30)
    startup = parser.add_mutually_exclusive_group()
    startup.add_argument("--setup-only", action="store_true")
    startup.add_argument("--skip-setup", action="store_true")
    args = parser.parse_args()
    if args.mode == "grid" and (args.game != "Skyrim" or args.output is None):
        parser.error("--mode grid requires Skyrim and --output")
    if args.mode != "serve" and (args.setup_only or args.skip_setup):
        parser.error("--setup-only и --skip-setup доступны для --mode serve.")
    if not WORKING.exists():
        raise RuntimeError("Этот скрипт предназначен для Linux runtime Kaggle.")
    # Config selection is standard-library only, including before the first installation.
    sys.path.insert(0, str(ROOT / "src"))
    from tes_rag.config import API_KEY_ENV

    targets = required_generators(args)
    local_models = [model for backend, model in targets if backend == "ollama"]
    required = [] if args.mode in {"evaluate", "grid"} and args.embeddings else ["QDRANT_URL", "QDRANT_API_KEY"]
    if any(backend == "openai-compatible" for backend, _ in targets):
        required.append(API_KEY_ENV)
        if args.mode in {"serve", "companion"}:
            required.extend(["GRADIO_USERNAME", "GRADIO_PASSWORD"])
    configure_secrets(list(dict.fromkeys(required)))
    os.environ["PYTHONUNBUFFERED"] = "1"
    configure_model_cache(args.mode, include_ollama=bool(local_models))
    os.environ.setdefault("UV_CACHE_DIR", "/tmp/tes-rag-uv-cache")
    os.environ.setdefault("NO_PROXY", "localhost,127.0.0.1")
    if args.skip_setup:
        if not PYTHON.is_file() or (local_models and not shutil.which("ollama")):
            raise RuntimeError("Сначала выполните --mode serve --setup-only в этой сессии Kaggle.")
    else:
        setup_python()
    if local_models and not args.skip_setup:
        install_ollama()
    ollama = (running_ollama(models_needed=local_models, allow_pull=not args.skip_setup)
              if local_models else nullcontext())
    if args.setup_only:
        with ollama:
            print("Подготовка завершена. Для запуска Gradio укажите --mode serve --skip-setup.")
        return
    single_gpu_device = "cpu" if local_models else "cuda:0"
    device = subprocess.check_output([
        str(PYTHON), "-c",
        f"import torch; print('cuda:1' if torch.cuda.device_count()>1 else {single_gpu_device!r})",
    ], text=True).strip()
    with ollama:
        if args.mode == "companion":
            run(PYTHON, ROOT / "scripts/serve_companion.py", "--device", device,
                "--minutes", args.session_minutes)
        elif args.mode == "grid":
            options = ["--embeddings", args.embeddings] if args.embeddings else []
            if args.no_test:
                options.append("--no-test")
            if args.resume_from:
                options.extend(["--resume-from", args.resume_from])
            run(PYTHON, ROOT / "scripts/grid_search.py", "--device", device, "--output", args.output,
                "--budget-rub", args.budget_rub, *options)
        elif args.mode == "evaluate":
            options = []
            for flag in ("dataset", "embeddings", "output", "query_mode", "rerank_language",
                         "temperature", "max_output_tokens"):
                if (value := getattr(args, flag)) is not None:
                    options.extend(["--" + flag.replace("_", "-"), value])
            for flag in ("hybrid", "clarify"):
                if (enabled := getattr(args, flag)) is not None:
                    options.append(("--" if enabled else "--no-") + flag)
            if args.compare_glossary:
                options.append("--compare-glossary")
            run(PYTHON, ROOT / "scripts/evaluate.py", "--device", device,
                "--limit", args.limit, "--seed", args.seed, "--game", args.game,
                "--mode", args.evaluation_mode, "--candidates", args.candidates, "--top-n", args.top_n, *options)
        else:
            run(PYTHON, "-m", "tes_rag", "check", "--all-games", "--generator")
            run(PYTHON, "-m", "tes_rag", "serve", "--share", "--device", device)


if __name__ == "__main__":
    main()
