# QLoRA: instruction-tuning для структурированного JSON

Проект: воспроизводимый ML-пайплайн — подготовка датасета, дообучение open-source LLM методом QLoRA (4-bit NF4 + LoRA), сравнение **base** и **fine-tuned** при одинаковых настройках декодирования.

---

## Соответствие требованиям к сдаче

| Требование | Статус | Где в репозитории |
|------------|--------|-------------------|
| `README` с описанием, мотивацией метрик и воспроизведением | Выполнено | этот файл |
| `data/` — train/test в JSONL | Выполнено | `data/train.jsonl`, `data/test.jsonl` |
| Ноутбук: создание, ревизия, валидация + leakage | Выполнено | `notebooks/data_preparation.ipynb` |
| Ноутбук: дообучение, конфиг LoRA, логи | Выполнено | `notebooks/fine_tuning.ipynb` (альтернатива GPU: `train_qlora.py`) |
| Ноутбук: base vs fine-tuned, decoding, метрики, кейсы | Выполнено | `notebooks/evaluation.ipynb` (CLI: `evaluate_hf.py` → `artifacts/`) |
| `requirements.txt` (pip freeze, фиксированные версии) | Выполнено | `requirements.txt` |
| `config.yaml` — seed, модель, гиперпараметры, inference | Выполнено | `config.yaml` |
| Сохранённые LoRA-адаптеры + загрузка к базе | Выполнено | `adapters/qwen2.5-1.5b-json-lora/`, раздел [ниже](#загрузка-адаптера) |

**Воспроизводимость (обязательно):**

| Пункт | Реализация |
|-------|------------|
| Семена `random` / `numpy` / `torch` в ноутбуках | Во всех трёх ноутбуках; при наличии GPU также `torch.cuda.manual_seed_all` (где применимо) |
| Точное имя модели + ревизия HF | `config.yaml`: `model_name`, `base_model_revision` (используется в `from_pretrained(..., revision=...)`) |
| `requirements.txt` | Сгенерирован `pip freeze` |
| Параметры не разбросаны по коду | Чтение из `config.yaml` в ноутбуках и скриптах `train_qlora.py` / `evaluate_hf.py` |

---

## 1. Постановка задачи

Нужно научить модель по **инструкции** и **тексту** возвращать **только валидный JSON** с фиксированной схемой (поля: `task_type`, `label`, `confidence`, `evidence`).

**Мотивация:** такой формат удобен для встраивания в RAG/агенты, валидации схемой и последующей обработки без парсинга свободного текста.

Формат одного примера в датасете:

```json
{
  "instruction": "…",
  "input": "…",
  "output": "{\"task_type\": \"…\", \"label\": \"…\", \"confidence\": \"…\", \"evidence\": \"…\"}"
}
```

### Мотивация выбора метрик

| Метрика | Зачем |
|---------|--------|
| **JSON validity** | Без валидного JSON downstream-логика падает; отдельно смотрим «техническую» грамотность |
| **Exact match** | Строгое совпадение с эталоном — суровая, но прозрачная цель при фиксированных полях |
| **Field-level accuracy** | Доля совпавших по значению полей (четырёх ключей) — сглаживает штраф за мелкие несоответствия, пока схема в целом близка |

Таблица последнего зафиксированного прогона (также в `artifacts/metrics.csv`):

| Метрика | Base | Fine-tuned |
|--------|------|------------|
| `exact_match` | 0.0 | 0.0 |
| `field_level_accuracy` | 0.0 | ~0.177 |
| `json_validity` | 1.0 | 1.0 |

**Примечание:** качество можно дальше улучшать (больше эпох, больше/разнообразнее данных, жёстче negative-примеры).

**5–10 разобранных кейсов (успехи + ошибки + анализ причин):** отдельный документ — [`artifacts/CASES_RU.md`](artifacts/CASES_RU.md). Сырые пары `input` / `expected` / `base_output` / `tuned_output`: [`artifacts/improved_cases.json`](artifacts/improved_cases.json) (5 улучшений) и [`artifacts/error_cases.json`](artifacts/error_cases.json) (5 ошибок tuned; поле `comment` там только краткий тег, подробный текст — в `CASES_RU.md`). В ноутбуке: последние ячейки `notebooks/evaluation.ipynb` после прогона.

---

## 2. Данные (источники и лицензии)

Данные агрегируются из нескольких датасетов Hugging Face, приводятся к единой схеме JSON, проверяются в ноутбуке подготовки.

| Источник | Ссылка | Лицензия |
|----------|--------|----------|
| ag_news | <https://huggingface.co/datasets/ag_news> | MIT |
| dair-ai/emotion | <https://huggingface.co/datasets/dair-ai/emotion> | Apache-2.0 |
| yelp_polarity | <https://huggingface.co/datasets/yelp_polarity> | по карточке датасета |
| sms_spam | <https://huggingface.co/datasets/sms_spam> | CC-BY-4.0 |

Подтипы в данных: `topic_classification`, `emotion_detection`, `sentiment_detection`, `spam_detection` (4+ сценариев), плюс edge-cases (короткий/двусмысленный текст, при необходимости негативные примеры).

**Текущий размер:** `train` — 156 строк, `test` — 24 строки (дубликаты в test удалены; разрыв с целевым 80/15 частично компенсирован валидацией и требованием `min_test_samples=20`).

---

## 3. Модель (база и адаптер)

- **Базовая модель (Hugging Face):** `Qwen/Qwen2.5-1.5B-Instruct`  
- **Ревизия (snapshot ветки):** задаётся в `config.yaml` → `base_model_revision` (по умолчанию `main`; для бит-в-бит воспроизводимости можно pin конкретный commit hash)  
- **Метод дообучения:** QLoRA, 4-bit NF4, LoRA-адаптеры  
- **Папка адаптеров:** `adapters/qwen2.5-1.5b-json-lora/`

### Загрузка аптера

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM

import yaml
CONFIG = yaml.safe_load(open("config.yaml", encoding="utf-8").read())
base = AutoModelForCausalLM.from_pretrained(
    CONFIG["model_name"],
    revision=CONFIG.get("base_model_revision", "main"),
    trust_remote_code=True,
)
model = PeftModel.from_pretrained(base, "adapters/qwen2.5-1.5b-json-lora")
```

Merged-модель не требуется: достаточно базовой весов + LoRA, как в задании.

---

## 4. Структура репозитория

```text
project/
├── README.md
├── config.yaml
├── requirements.txt
├── data/
│   ├── train.jsonl
│   └── test.jsonl
├── notebooks/
│   ├── data_preparation.ipynb
│   ├── fine_tuning.ipynb
│   └── evaluation.ipynb
├── adapters/                    # LoRA-артефакты после обучения
├── artifacts/                    # metrics.csv, JSON-кейсы, CASES_RU.md (разбор причин)
├── train_qlora.py               # QLoRA в среде с GPU (в т.ч. Docker)
└── evaluate_hf.py               # сравнение base vs tuned на одном prompt/decoding
```

---

## 5. Конфигурация

Все ключевые параметры — в `config.yaml`:

- `seed` — единая точка фиксации случайности  
- `model_name`, `base_model_revision`  
- `dataset` — пути, пороги split, ссылки на источники  
- `lora` / `training` / `inference` / `leakage`  

Скрипты и ноутбуки **не** дублируют эти значения, а читают YAML.

---

## 6. Как воспроизвести (по шагам)

### 6.1 Окружение (локально)

```bash
python -m venv .venv
# Windows PowerShell:
# .\.venv\Scripts\Activate.ps1
# Linux/macOS:
# source .venv/bin/activate
pip install -r requirements.txt
```

### 6.2 Подготовка и валидация данных

Откройте и выполните `notebooks/data_preparation.ipynb` — проверки пустых полей, JSON, дубликатов, длины, распределения по подтипам, **leakage** (косинус эмбеддингов + при необходимости чистка test), перезапись очищенных `data/*.jsonl`.

### 6.3 QLoRA-обучение (нужен **GPU** + CUDA; на Windows удобно **Docker**)

**Ноутбук:** `notebooks/fine_tuning.ipynb` — полный цикл, если `torch.cuda.is_available()`; иначе выводится сообщение, что обучение нужно на GPU.

**Рекомендуемая команда (пример, путь к проекту подставьте свой):**

```bash
docker run --rm --gpus all -v E:/21project:/workspace -w /workspace pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime bash -lc "pip install transformers==4.46.3 datasets==3.1.0 peft==0.13.2 trl==0.12.1 bitsandbytes==0.45.0 accelerate==1.1.1 evaluate==0.4.3 sentence-transformers==3.3.1 PyYAML==6.0.2 pandas==2.2.3 scikit-learn==1.5.2 && python train_qlora.py"
```

В логах: loss по шагам, `train_runtime`, итоговая потеря; чекпоинты в `adapters/.../checkpoint-*`, финальные веса — в `adapters/qwen2.5-1.5b-json-lora/`.

### 6.4 Оценка base vs fine-tuned

**Ноутбук:** `notebooks/evaluation.ipynb`  
Установите `inference.backend: hf` в `config.yaml` для сравнения двух весов HF с одинаковыми `max_new_tokens`, `temperature`, `top_p`, `do_sample` и **одинаковым chat-шаблоном** (как при обучении).

**CLI (тот же образ и зависимости, что при обучении, вывод в `artifacts/`):**

```bash
docker run --rm --gpus all -v E:/21project:/workspace -w /workspace pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime bash -lc "pip install transformers==4.46.3 datasets==3.1.0 peft==0.13.2 trl==0.12.1 bitsandbytes==0.45.0 accelerate==1.1.1 evaluate==0.4.3 sentence-transformers==3.3.1 PyYAML==6.0.2 pandas==2.2.3 scikit-learn==1.5.2 && python evaluate_hf.py"
```

Результаты: `artifacts/metrics.csv`, `improved_cases.json`, `error_cases.json` (по 5 кейсов улучшения и ошибок с полем `comment`).

### 6.5 Опционально: Ollama (другой backend инференса)

В `config.yaml` можно задать `inference.backend: ollama` и имена локальных моделей (`ollama_model`, `ollama_tuned_model` при наличии экспорта), сохранив те же числовые параметры декодирования. QLoRA по-прежнему делается через `transformers` + `peft` + `bitsandbytes`.

---

## 7. Одинаковый инференс для base и tuned

Для честного сравнения совпадают: шаблон промпта (Qwen chat / `im_start` …), системные инструкции, `temperature` / `top_p` / `max_new_tokens` / `do_sample` из `config.yaml` и **одинаковая** процедура генерации (только веса base vs base+LoRA).

---

## 8. Чек-лист «хорошего решения» (для проверяющих)

- Описана задача и **зачем** выбраны метрики (раздел 1).  
- Есть **JSONL** train/test, подтипы и edge cases, ручные проверки отражены в ноутбуке валидации.  
- Ноутбук валидации: **статистика**, **leakage-check**.  
- Ноутбук обучения: QLoRA, **seed** из конфига, **логи** loss, **чекпоинты** (`save_strategy`), адаптеры на диске.  
- **Таблица метрик** base vs tuned при фиксированных decoding settings.  
- **Кейсы** — `artifacts/CASES_RU.md` (полный разбор), плюс `improved_cases.json` / `error_cases.json` и ячейки в `notebooks/evaluation.ipynb`.  
- **config** + **pip freeze**; сценарий «с нуля» описан в разделе 6.  
- **Адаптеры** лежат в `adapters/`, к базе подключаются по коду в разделе 3.  

---

Если что-то из путей (диск `E:`) у вас другое — замените в командах `docker run -v` на корень клонированного репозитория.
