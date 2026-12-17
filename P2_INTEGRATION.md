# Часть 2. Предобработка, метрики и логистическая регрессия

## Запуск

Из корня проекта в виртуальном окружении с Python 3.12 выполните

```bash
python -m pip install -r requirements.txt
python -m pytest -q tests/test_preprocess.py tests/test_metrics.py tests/test_logreg.py
python -m src.logreg
```

Последняя команда читает `data/splits/train.csv` и `val.csv`, обновляет таблицу и анализ в `results/validation/`, а также прогнозы регрессии в `results/predictions/`.

## Использование

```python
from src.constants import ALL_FEATURES, RANDOM_STATE, TARGET_COL
from src.logreg import train_logreg
from src.metrics import compute_metrics

prep, model = train_logreg(df_train, ALL_FEATURES, {"C": 1}, RANDOM_STATE)
prob = model.predict_proba(prep.transform(df_val))[:, 1]
scores = compute_metrics(df_val[TARGET_COL], (prob >= 0.5).astype(int))
```

В `train_logreg` передаётся исходная таблица train с целевым столбцом. Функция возвращает обученные предобработчик и модель. Для сравнения без `distance_m` и `briefing` используйте `REDUCED_FEATURES` из `src.constants`.

Для деревьев вызовите `prep = Preprocessor(features).fit(df_train)` из `src.preprocess`. Получите обе матрицы через `prep.transform(df_train)` и `prep.transform(df_val)`. На val повторно обучать предобработчик нельзя.

`compute_metrics(y_true, y_pred)` возвращает словарь с ключами `balanced_accuracy`, `accuracy` и `confusion_matrix`. Порядок элементов матрицы — `[[TN, FP], [FN, TP]]`.
