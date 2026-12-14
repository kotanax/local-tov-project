# Сравнение промптинга и файнтюнинга для адаптации текстов под Tone of Voice банка

Финальный проект по курсу «Глубокое обучение для анализа и обработки текстов» (Иван Соболев).

Исследование сравнивает **промптинг** (zero-shot, few-shot, BM25, RAG по редполитике, many-shot) и **файнтюнинг** (LoRA) при приведении банковских черновиков к [редполитике Райффайзен Банка](Редполитики/Редполитика%20Райффайзен%20Банка.md) по трём критериям: **качество правки** (тон, сохранение фактов, отсутствие новых ошибок), **время ответа** и **стоимость / энергопотребление GPU**.

Основной файл проекта — [ToV_Final_full.ipynb](ToV_Final_full.ipynb) (весь код, таблицы, графики, слепые проверки и выводы собраны в одном ноутбуке).

---

## Ключевые результаты

- **Лучший баланс качества, скорости и стоимости — `Policy10`** (короткая инструкция `MIN` + 10 примеров из редполитики на `Qwen3.5-9B`): 3 из 5 правок прошли все три проверки редактора, факты сохранены в 5 из 5 случаев, среднее время ответа **3,84 с**, расход GPU — **0,64 ₽ за 1000 запросов** (при тарифе 8 ₽/кВт·ч).
- **Адаптер `FT1` vs `Policy76` на одинаковых 76 парах:** output-head LoRA сократил среднее время ответа и расход GPU на запрос на **33%** (окупаемость по энергии GPU — с 42-го запроса), но уступил по сохранности фактов (2 из 5 полностью успешных правок против 3 из 5).
- **Объединение данных (`FT3`):** дал лучший результат по тону (4 из 5), но допустил искажение/потерю фактов в 2 из 5 случаев — модель целесообразно использовать как ассистент редактора с обязательной финальной проверкой условий человеком.
- **Главный фактор качества — мощность базовой модели:** переход от `Qwen2.5-1.5B` к `Qwen3.5-9B` поднял `chrF++` на валидации с 53,01 до 69,55 (`MIN`) и снизил число фактических флагов с 6 до 1.

---

## Железо и окружение

Все эксперименты выполнялись **локально**:

- **Видеокарта:** NVIDIA GeForce RTX 2070 Max-Q (8 ГБ VRAM), CUDA 12.4
- **ОС / Python:** Windows x64, Python `3.13.9` (Anaconda `base`)
- **Проверенные версии ключевых библиотек:**
  - `torch 2.6.0+cu124`
  - `transformers 5.11.0`
  - `pandas 2.3.3`
  - `scikit-learn 1.7.2`
  - `xgboost 3.4.1`
  - `matplotlib 3.10.0`
  - `peft`, `sentence-transformers`, `safetensors`, `sacrebleu`, `rank-bm25`, `pymorphy3` (+ `pymorphy3-dicts-ru`), `scipy`, `nvidia-ml-py` (`pynvml`)

---

## Используемые модели (Hugging Face)

| Модель | Назначение в проекте | Разделы ноутбука | Ссылка на Hugging Face |
|---|---|---|---|
| **ruBERT-tiny2** | Дообучение классификатора стиля (групповая кросс-валидация, тест предобработки) | 5.5, 6 | [cointegrated/rubert-tiny2](https://huggingface.co/cointegrated/rubert-tiny2) |
| **LaBSE-ru-turbo** | Семантическая близость (`similarity`) и векторный поиск правил редполитики в RAG | 7, 8.6, 10.4, 12.1 | [sergeyzh/LaBSE-ru-turbo](https://huggingface.co/sergeyzh/LaBSE-ru-turbo) |
| **Qwen2.5-1.5B-Instruct** | Первая серия редактирования (`E0`–`E3`), LoRA-файнтюнинг (`E4`) и пилот сравнения моделей | 8, 9 | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| **Qwen3.5-9B (HauhauCS Aggressive, Q4_K_M GGUF)** | Основная модель: пилот, few-shot, температура, RAG, many-shot и output-head LoRA (`FT1`–`FT3`) | 9, 10, 11, 12 | [HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive) (на базе [Qwen/Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B)) |

---

## Структура репозитория

```text
├── ToV_Final_full.ipynb              # Основной ноутбук со всем кодом, графиками и выводами
├── dataset-augmented.csv             # Корпус пар «черновик → публикация банка» (438 строк)
├── Редполитики/
│   └── Редполитика Райффайзен Банка.md
├── blind_template.html               # Шаблон слепой A/B-оценки (раздел 10.2)
├── temperature_template.html         # Шаблон оценки температуры (раздел 10.3)
├── rag_template.html                 # Шаблон слепой оценки RAG (раздел 10.4)
├── results/course/                   # Сохранённые таблицы, JSON-оценки и HTML-примеры
├── requirements.txt                  # Список Python-зависимостей
└── README.md
```

---

## Инструкция по запуску и воспроизведению

### 1. Клонирование и установка зависимостей

```bash
git clone https://github.com/kotanax/local-tov-project.git
cd local-tov-project

python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

# Установка PyTorch с поддержкой CUDA 12.4 (при наличии GPU NVIDIA):
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# Остальные библиотеки:
pip install -r requirements.txt
```

### 2. Быстрое воспроизведение всех таблиц, метрик и графиков (без повторной генерации)

По умолчанию в ноутбуке выставлены флаги:
- `RUN_GPU = False` (раздел 8.1 — серия `Qwen2.5-1.5B`);
- `RUN_QWEN9B = False` (раздел 9 — серия `Qwen3.5-9B`).

В этом режиме достаточно иметь локальный кеш `cointegrated/rubert-tiny2` и `sergeyzh/LaBSE-ru-turbo` (или на первом запуске закомментировать `os.environ['HF_HUB_OFFLINE'] = '1'` в первой кодовой ячейке и заменить `local_files_only=True` на `False`, чтобы модели скачались автоматически). После этого выполните в Jupyter **Run All** — все таблицы, статистические тесты и графики пересчитаются по сохранённым результатам из `results/course/`.

### 3. Полное повторное обучение и генерация на GPU

1. **Для `Qwen2.5-1.5B-Instruct` и `LoRA` (раздел 8):**
   - скачайте веса `Qwen/Qwen2.5-1.5B-Instruct` в локальный кеш Hugging Face;
   - установите `RUN_GPU = True` в разделе 8.1 и запустите ячейки раздела 8 (требуется GPU NVIDIA с 8+ ГБ VRAM).
2. **Для `Qwen3.5-9B` и output-head LoRA (разделы 9–12):**
   - скачайте GGUF-файл `Q4_K_M` из репозитория [HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive](https://huggingface.co/HauhauCS/Qwen3.5-9B-Uncensored-HauhauCS-Aggressive);
   - установите сборку `llama.cpp` **b9000** (Windows x64, CUDA 12.4);
   - задайте переменные окружения:
     ```powershell
     $env:LLAMA_B9000 = "путь\к\llama.cpp-b9000"
     $env:QWEN_GGUF   = "путь\к\Qwen3.5-9B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf"
     # опционально, если CUDA-библиотеки лежат в LM Studio:
     $env:LMSTUDIO_HOME = "D:\AI\.lmstudio"
     ```
   - установите `RUN_QWEN9B = True` в разделе 9 (для чистого повторного обучения адаптеров очистите прежние файлы в `results/course/head9/`).
