<h1 align="center">TES Assistant RAG</h1>

Question-Answer RAG-чатбот по The Elder Scrolls на статьях [UESP](https://en.uesp.net/). Показывает источники и трассировку ответа в интерфейсе.

## Как устроен пайплайн

1. **Данные**.  Экспорт статей UESP.net в JSONL. Каждый раздел статьи становится отдельным документом с метаданными.
2. **Чанкинг**. `RecursiveCharacterTextSplitter` с сохранением заголовков и таблиц. `chunk_size=768`, `overlap=64`. 
3. [Обработка запроса](src/tes_rag/query.py). История диалога, расширение запроса по словарю RU/EN, Query Rewriting, Multi-Query Retrieval. 
4. **Эмбеддинги**. `BAAI/bge-m3` (многоязычная модель для работы с вопросами на русском и тестом на английском).
5. **Поиск (retrieve)**. Гибридный поиск: косинусное сходство + BM25 с объединением по Reciprocal Rank Fusion (RRF).
6. **Реранкинг**. Кросс-энкодер `BAAI/bge-reranker-v2-m3` ранжирует кандидатов, в промпт уходят top-N.
7. **Генерация**. API или `Qwen3-14B` через **Ollama**.
8. [Проверка ответа](src/tes_rag/grounding.py). Проверка ссылок, имён и языка. Повторная генерация при ошибках, отказ при нехватке данных.
9. **Интерфейс**. Gradio и Windows-клиент PySide6 с просмотром источников и трассировкой ответа.

## Оценка качества

**Данные.** Использовался [эталонный набор](data/evaluation/skyrim/). Часть вопросов сгенерирована через RAGAS (с помощью графа знаний и эволюции вопросов), часть из логов.

На валидации сравнили варианты обработки запроса, глубину поиска, режимы с BM25 и без него, а также размер контекста. Поиск оценивали по эталонным фрагментам. DeepSeek V4.1 Flash генерировал ответы и отдельным вызовом оценивал их как **LLM-as-a-Judge**. [Рубрика](scripts/grid_search.py) учитывала полноту фактов, обоснованность утверждений и корректность ссылок.

### Эксперименты на валидации

- При увеличении пула с 20 до 60 кандидатов медианное время поиска выросло с 0,47 до 1,53 с, а Recall@5 после реранкинга снизился с 57,4% до 55,9%.
- Английская ветка и Multi-Query дали одинаковый прирост Recall@5 с 57,4% до 61,8%. Лучшую точность ответов среди финалистов показал векторный поиск со словарём RU/EN без BM25.

### Результаты на тестовой выборке

Точный косинусный поиск по векторам BGE-M3 → 20 кандидатов → 5 фрагментов после реранкинга → DeepSeek V4.1 Flash.

| Recall@5 | Hit Rate@5 | Answer Accuracy | Faithfulness | Citation Precision | Refusal Rate |
|---:|---:|---:|---:|---:|---:|
| 66,7% | 72,2% | 88,9% | 98,6% | 96,6% | 25,0% |

## Структура проекта

| Путь | Назначение |
|---|---|
| [src/tes_rag/](src/tes_rag/) | Индексация, поиск, генерация и оценка |
| [src/tes_companion/](src/tes_companion/) | Десктопный клиент |
| [configs/](configs/) | Настройки моделей, индексов и поиска |
| [scripts/](scripts/) | Установка, загрузка векторов и запуск экспериментов |
| [notebooks/02_evaluate.ipynb](notebooks/02_evaluate.ipynb) | Оценка и подбор параметров на Kaggle |
| [app.py](app.py) | Запуск Gradio |

## Запуск

Для локального запуска на Windows нужны Python 3.12, `uv`, запущенный Ollama и обе заполненные коллекции Qdrant. Корпуса, векторы и словарь RU/EN в репозиторий не входят.

Создайте `.env` по [образцу](.env.example) и укажите `QDRANT_URL` и `QDRANT_API_KEY`. Выполните в PowerShell из корня проекта следующие команды.

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_local.ps1
ollama pull qwen2.5:14b-instruct-q4_K_M
.\.venv\Scripts\python.exe app.py
```

Веб-чат доступен по адресу [http://127.0.0.1:7860](http://127.0.0.1:7860). Для Windows-клиента выполните `powershell -ExecutionPolicy Bypass -File .\scripts\setup_companion.ps1` и откройте `Start-Assistant.cmd`.

## Стек

Python · PyTorch · Sentence Transformers · LangChain Text Splitters · Qdrant · BM25S · Ollama · Ragas · Gradio · PySide6 · Kaggle

Данные — [UESP](https://en.uesp.net/), выгрузка RoyalCities. Статьи очищены и разбиты на фрагменты. [CC BY-SA 2.5](data/LICENSE.md).
