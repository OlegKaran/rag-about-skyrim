# 🏛️ RAG-ассистент по The Elder Scrolls

Чат-система вопрос-ответ по The Elder Scrolls на статьях **UESP.net** (Unofficial Elder Scrolls Pages). Классический RAG-пайплайн: ретрив кандидатов → реранк кросс-энкодером → генерация ответа локальной LLM, с показом источников и их скоров прямо в интерфейсе.

---

## 📋 Содержание

- [Как устроен пайплайн](#-как-устроен-пайплайн)
- [Оценка качества (RAGAS)](#-оценка-качества-ragas)
- [Структура проекта](#-структура-проекта)
- [Известные ограничения / TODO](#️-известные-ограничения--todo)
- [Запуск](#-запуск)
- [Стек технологий](#-стек-технологий)

---

## 🧩 Как устроен пайплайн

1. **Данные** — экспорт статей UESP.net в JSONL: `{"metadata": {...}, "clean_text": {"Раздел": "текст", ...}}`. Каждый раздел статьи становится отдельным документом с метаданными (заголовок статьи, раздел).
2. **Чанкинг** — `RecursiveCharacterTextSplitter`, финальные параметры **`chunk_size=1024`, `chunk_overlap=124`**.
3. **Эмбеддинги** — `BAAI/bge-m3` (многоязычная модель для работы с русскими вопросами и англоязычным текстом).
4. **Векторное хранилище** — Qdrant Cloud.
5. **Ретрив** — top-K similarity search по эмбеддингам.
6. **Реранк** — кросс-энкодер `BAAI/bge-reranker-v2-m3` пересортировывает кандидатов, в промпт уходят top-N лучших.
7. **Генерация** — через **Ollama** моделью `qwen2.5:14b`
8. **Интерфейс** — Gradio-чат с гиперпараметрами и блоком источников под каждым ответом.

---

## 📊 Оценка качества (RAGAS)

Качество ретрива мерили метриками из **RAGAS**: `context_precision` и `context_recall`, в качестве judge-LLM использовалась Qwen2.5:14b.

Использовались **два независимых golden-сета**: один сгенерирован через RAGAS (с помощью графа знаний и эволюции вопросов), второй через Claude, для более устойчивой оценки.

### Подбор гиперпараметров

Для начала был произведен обычный перебор гиперпараметров чанкинга по сетке: 
baseline: chunk_size = 512, chunk_overlap = 64 - "context_precision": 0.39, "context_recall": 0.63;
best_result: chunk_size = 1024, overlap_size=124.
Дальше тестировали с реранкером и подбирали разные top-k и top-n:

| Golden-сет | retrieve_k | top_n | context_precision | context_recall |
| ---------- | ---------- | ----- | ----------------- | -------------- |
| RAGAS      | 10         | 3     | 0.567             | 0.758          |
| RAGAS      | 10         | 5     | 0.506             | 0.717          |
| RAGAS      | 10         | 7     | 0.544             | 0.733          |
| RAGAS      | 20         | 3     | 0.608             | 0.700          |
| RAGAS      | 20         | 5     | 0.612             | 0.733          |
| RAGAS      | 20         | 7     | 0.592             | 0.778          |
| Claude     | 10         | 3     | 0.542             | 0.842          |
| Claude     | 10         | 5     | **0.625**             | **0.892**          |
| Claude     | 10         | 7     | 0.540             | 0.800          |
| Claude     | 20         | 3     | 0.542             | 0.842          |
| Claude     | 20         | 5     | 0.542             | 0.792          |
| Claude     | 20         | 7     | 0.592             | 0.842          |


---

## 📁 Структура проекта

| Файл                     | Роль                                                                                                                                                                                                                                                                                |
| ------------------------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `rag_core.py`            | Ядро пайплайна: `RerankingRetriever` (Qdrant + bge-m3 + bge-reranker-v2-m3) и `RAGPipeline` (ретрив + генерация через Ollama). Импортируется в `app.py`.                                                                                                                            |
| `app.py`                 | Gradio-приложение для тестирования веб-интерфейса.                                                                                                                                                                                                  |
| `data_to_db.py`          | Основной пайплайн выгрузки чанков в виде векторов: читает исходный JSONL, разбивает на чанки, эмбеддит через bge-m3, загружает в коллекцию `oblivion_lore` в Qdrant Cloud.                          |
| `gradio.ipynb`           | Ноутбук для запуска `app.py` на Kaggle, чтобы увеличить скорость генерации за счет бесплатных GPU: поднимает Ollama на GPU, включает публичную ссылку (`share=True`) и стартует приложение. |
| `golden_set_generate.py` | Генерирует синтетический golden-сет вопрос-ответ через `RAGAS TestsetGenerator` по случайным чанкам корпуса.                                                                                                                                                                        |
| `eval_data_generate.py`  | Подбор `chunk_size`/`chunk_overlap` без реранкера через RAGAS (`context_precision`/`context_recall`).        |
| `eval_rerank_t4x2.ipynb` | Второй этап тюнинга (с реранкером) для параметров реранкера (`retrieve_k`, `top_n`).                            |


---

## 🚀 Запуск

**1. Зависимости**

```bash
pip install gradio langchain-core langchain-qdrant langchain-ollama langchain-text-splitters \
            langchain-community sentence-transformers python-dotenv torch ragas datasets pandas
```

**2. Ollama (локальная генерация)**

```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama serve
ollama pull qwen2.5-coder:7b
```

**3. Данные и Qdrant**

Подготовьте JSONL с данными в формате `{"metadata": {...}, "clean_text": {"Раздел": "текст"}}` и положите в `rag_data/Oblivion_Cleaned-2.jsonl`, затем один раз залейте его в Qdrant Cloud:

```bash
python data_to_db.py
```

**4. Конфигурация**

Создайте `.env` в корне проекта:

```env
QDRANT_URL=...
QDRANT_API_KEY=...
COLLECTION_NAME=oblivion_lore
EMBEDDING_MODEL_NAME=BAAI/bge-m3
CROSS_ENCODER_MODEL_NAME=BAAI/bge-reranker-v2-m3
OLLAMA_MODEL=qwen2.5-coder:7b
OLLAMA_BASE_URL=http://localhost:11434
RETRIEVE_K=10
RERANK_TOP_N=5
```

**5. Запуск приложения**

```bash
python app.py
```

Интерфейс поднимется на **http://localhost:7860**.

---

## 🛠 Стек технологий

- **Оркестрация RAG:** LangChain (`langchain-core`, `langchain-qdrant`, `langchain-ollama`, `langchain-text-splitters`)
- **Эмбеддинги:** `sentence-transformers`, `BAAI/bge-m3`
- **Реранкер:** cross-encoder `BAAI/bge-reranker-v2-m3`
- **Векторная БД:** Qdrant Cloud
- **Инференс LLM:** Ollama
- **Интерфейс:** Gradio
- **Оценка качества:** RAGAS (`context_precision`, `context_recall`)
- **Данные:** UESP.net (Unofficial Elder Scrolls Pages), формат JSONL
