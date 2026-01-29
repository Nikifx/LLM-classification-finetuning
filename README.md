# LLM Classification Finetuning — NLP решение (DeBERTaV3 reward model)

Это репозиторий-проект (под GitHub) для Kaggle соревнования **LLM Classification Finetuning**: по `prompt` и двум ответам (`response_a`, `response_b`) предсказать вероятность:
- `winner_model_a`
- `winner_model_b`
- `winner_tie`

## Подход

Модель решает задачу **как сравнение двух ответов**, а не как независимую оценку каждого ответа:

- Берём один и тот же `prompt`, и формируем два входа:
  - (prompt, response_a)
  - (prompt, response_b)
- Прогоняем оба входа через **общий (shared) DeBERTaV3 backbone** (Siamese / shared-weight схема).
- Сливаем эмбеддинги (конкатенация + разница + произведение) и классифицируем в 3 класса.
- Добавлена **аугментация против position bias**: дублируем датасет со swapped A/B и меняем метку A<->B (tie остаётся tie).

Реализация сделана на **KerasHub / KerasNLP** (предобученные чекпойнты лежат в Kaggle Models и обычно доступны в Kaggle notebook даже при отключенном интернете).

## Структура

- `notebooks/deberta_siamese_keras_hub.ipynb` — ноутбук для Kaggle (тренировка + инференс + `submission.csv`).
- `src/train.py` — тренировка и валидация (локально или в Kaggle).
- `src/infer.py` — инференс (читает сохранённые веса и делает `submission.csv`).
- `src/utils.py` — парсинг/очистка полей `prompt/response_*`, которые в датасете могут быть JSON/списками сообщений.

## Как запустить на Kaggle

1. Создайте Kaggle Notebook внутри соревнования.
2. Включите GPU (Settings -> Accelerator -> GPU).
3. Скопируйте код из `notebooks/deberta_siamese_keras_hub.ipynb` (или загрузите ноутбук целиком).
4. Запустите все ячейки.
5. В конце появится файл `submission.csv` — именно его и нужно отправлять.

## Важные настройки

В ноутбуке вверху есть блок `CFG`:
- `PRESET` (по умолчанию `deberta_v3_small_en`)
- `SEQ_LEN` (по умолчанию 512)
- `BATCH_SIZE`, `EPOCHS`
- `N_FOLDS` (можно 1 для быстрого, 3-5 для качества)

## Заметки

- Логистическая регрессия **не используется** — это NLP решение с fine-tuning трансформера.
- Если `from_preset()` по какой-то причине не находит веса, в коде есть fallback на Kaggle-handle вида:
  `kaggle://keras/deberta_v3/keras/deberta_v3_small_en`.

## Ссылки

- Kaggle competition: https://www.kaggle.com/competitions/llm-classification-finetuning
- KerasHub DebertaV3TextClassifier docs: https://keras.io/keras_hub/api/models/deberta_v3/deberta_v3_text_classifier/
- KerasHub DebertaV3Backbone docs: https://keras.io/keras_hub/api/models/deberta_v3/deberta_v3_backbone/
