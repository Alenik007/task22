# Разбор кейсов: base vs fine-tuned (5 улучшений + 5 ошибок)

Кейсы сформированы автоматически при запуске `evaluate_hf.py` (те же пары лежат в `improved_cases.json` и `error_cases.json`). Ниже — **качественный разбор причин**: почему база ведёт себя так, чем отличается дообученная модель и почему метрики/эталон всё ещё расходятся.

---

## Часть A. Кейсы, где fine-tuned лучше по метрике (field-level / частичное совпадение)

### 1. Тема «бизнес / инвестиции»

- **input:** `CloudForge secured new investment and opened offices in India.`
- **Ожидаемый JSON:** `topic_classification` / `business` / `high` / короткое `evidence`.

**Base:** Подменяет семантику задачи: `task_type: news`, `confidence` как число `95`, `evidence` раздут. Модель «объясняет новость», а не отдаёт фиксированную схему классификации.  
**Fine-tuned:** Сужает стиль к более коротким полям, совпал **confidence: high** (как в эталоне) и формат строки. При этом **ошибается в `task_type`** (идёт в `sentiment` вместо `topic_classification`) — дообучение подтянуло «аккуратность» к форме, но не устранило путаницу типа задачи.  
**Почему так:** мало эпох / данные с перекрывающимися инструкциями; LLM тяготеет к sentiment при «positive» сигналах в тексте.

---

### 2. Парламент, Индия

- **input:** `Parliament in India passed an emergency law after debate.`
- **Ожидаемый:** `topic_classification` / `world`.

**Base:** **Галлюцинации:** вставляет «источник», дату, несуществующий акт (EPRA). JSON валиден, но **не по схеме задания** — это критичный провал base на структуре.  
**Fine-tuned:** Убирает веб-мусор, ответ короче; `confidence: high` совпадает по стилю с датасетом. `task_type` снова уезжает в `sentiment`, **label** не `world`.  
**Почему так:** база обобщает как «RAG-ответ»; адаптер сужает к коротким JSON, но не выучил жёстко 4 `task_type` из схемы.

---

### 3. Эмоция: радость

- **input:** `I am relieved and excited about the new offer.`
- **Ожидаемый:** `emotion_detection` / `joy`.

**Base:** Смешивает типы (`text`, `positive_emotion`), числовой `confidence`.  
**Fine-tuned:** Приводит `confidence` к `high` и `evidence` к фрагменту текста — **ближе к эталону по полю confidence**. `task_type`/`label` всё ещё не `joy`.  
**Почему так:** частичное выравнивание под дискретные `confidence` из train; `label` требует больше примеров именно с `joy`.

---

### 4. Бизнес, Кения (аналог п.1)

- **input:** `BioPulse secured new investment and opened offices in Kenya.`
- **Ожидаемый:** `topic_classification` / `business`.

**Base:** `news_event`, сложный `label`, `evidence` — массив. Сильное отклонение от фиксированного формата.  
**Fine-tuned:** Снова **совпадение** по стилю `high` + короткое `evidence`, но **не тот** `task_type` (`sentiment`).  
**Почему:** та же устойчивая ошибка «тема новости → sentiment positive».

---

### 5. Парламент, Кения

- **input:** `Parliament in Kenya passed an emergency law after debate.`
- **Ожидаемый:** `world`.

**Base:** Как в п.2 — выдуманные `source` и структура `evidence`.  
**Fine-tuned:** Без длинных галлюцинаций; `confidence: high` в строке, как в датасете, но `task_type` = `sentiment_analysis`, `label` = `negative` — **семантически неверно для world**.  
**Почему:** сильные маркеры («emergency», «law») тянут модель к «негативному сентименту», перекрывая classification.

---

## Часть B. Ошибки дообученной модели (эталон не достигнут)

Те же примеры, но с акцентом: **почему `exact match` = 0 даже у tuned**.

1. **Путаница topic vs sentiment** — fine-tuned стабильно сжимает ответ в «sentiment/positive» там, где нужен `topic_classification` (см. п.1–2, 4).  
2. **Неверный `label`** при согласии по **форме** `confidence` — reward на уровне «похоже на train» без полного совпадения полей.  
3. **Sentiment vs эмоция** — `joy` в эталоне, у tuned `positive` и `sentiment` (см. п.3).  
4. **«Average + polite»** — эталон `sentiment_detection` / `positive` / `high` / `staff…`; tuned даёт `neutral` и `moderate` — **нарушение схемы** (`confidence` не из `{low,medium,high}` в смысле датасета) и смысловая ошибка.  
5. **Спам** — эталон `spam_detection` / `spam` / `medium` / `verify your wallet`; tuned снова уезжает в `sentiment` / `negative`. Модель **не закрепила** отдельный `task_type` для спама.

**Общие причины ошибок tuned:** недостаточно контрастных negative-примеров по границам `task_type`, короткое обучение, смещение train к «sentiment-like» ответам на коротких текстах.

---

## Где в репозитории лежат «сырые» пары

| Файл | Содержание |
|------|------------|
| `artifacts/improved_cases.json` | 5 примеров с относительным улучшением fine-tuned vs base (поле `comment` — краткий тег) |
| `artifacts/error_cases.json` | 5 примеров, где tuned не совпал с эталоном |
| `notebooks/evaluation.ipynb` | Ячейки в конце: `display` тех же таблиц после прогона |

**Обновление:** перезапустите `python evaluate_hf.py` (с GPU/адаптером), чтобы пересчитать JSON и при необходимости согласовать этот документ с новыми цифрами.
