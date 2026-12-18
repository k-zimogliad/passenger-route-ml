# ПассажирМаршрут. Интеграция части №3

В части №3 подготовлены деревья решений и их интерпретация. Участнику 4 для сводного сравнения, абляции и выбора финальной модели нужны код деревьев, таблицы валидации, прогнозы и графики. Модуль использует общие `Preprocessor` и `compute_metrics` участника 2. Все пути ниже указаны от корня проекта.

## Что передать

| Назначение | Файлы |
|---|---|
| Реализация | `src/trees.py` |
| Таблицы валидации | `results/validation/trees_metrics.csv`, `trees_selected_config.csv`, `trees_depth_curve.csv`, `trees_min_leaf.csv`, `trees_feature_importance.csv`, `trees_importance_stability.csv`, `trees_vs_logreg_val.csv` |
| Прогнозы на val | `results/predictions/tree_d3_val.csv`, `tree_d5_val.csv`, `tree_dnone_val.csv` |
| Графики | `results/figures/p3_tree_depth3.png`, `p3_depth_curve.png`, `p3_feature_importance.png`, `p3_importance_stability.png` |
| Инструкция и журнал | `P3_INTEGRATION.md`, раздел участника 3 в [EXPERIMENTS.md](EXPERIMENTS.md) |

Для запуска и интеграции этой части достаточно общих `requirements.txt`, `src/constants.py`, `src/preprocess.py`, `src/metrics.py`, `data/splits/train.csv` и `data/splits/val.csv` из актуальной версии проекта. `test.csv` и скрытые переменные в части №3 не использовались.

## Запуск

Из корня проекта в окружении с зависимостями из `requirements.txt`:

```bash
python -m src.trees