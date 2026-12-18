# Эксперименты участника 2

## Логистическая регрессия, 17.12.2026

Запуск — `python -m src.logreg`. Предобработка и обучение выполнены на train. Конфигурацию выбирали по Balanced Accuracy на val, при равенстве — по Accuracy. Test не использовался.

На полном наборе проверены C = 0,01, 0,1, 1, 10 и 100. При C = 1 дополнительно проверены сокращённый набор без distance_m и briefing, только числовые и только категориальные признаки.

Лучший результат на val дал полный набор при C = 1.

| Выборка | Balanced Accuracy | Accuracy |
|---|---:|---:|
| train | 0,9421 | 0,9472 |
| val | 0,9566 | 0,9583 |

[Все измерения и матрицы ошибок](results/validation/logreg_experiments.csv) · [Анализ](results/validation/logreg_analysis.md)


# Эксперименты участника 3

## Деревья решений, 18.12.2026

Запуск — `python -m src.trees`. Предобработка и обучение выполнены на train. Конфигурацию среди деревьев выбирали по Balanced Accuracy на val, при близком качестве (разница не более 0,01) предпочитали более простую модель. Test не использовался.

Проверены деревья глубины 3, 5 и без ограничения при `min_samples_leaf = 5`, кривая глубины от 1 до 10 и `None`, а также `min_samples_leaf = 1, 5 и 20` при глубине 5. Дополнительно проверены устойчивость важности признаков по 4 значениям `random_state` и 30 бутстрэп-подвыборкам и сравнение с логистической регрессией на val.

Лучший результат на val показало дерево без ограничения глубины (`tree_dnone`, Balanced Accuracy 0,9037), но разница с деревом глубины 5 (`tree_d5`, 0,8988) меньше 0,01, поэтому по правилу выбрана `tree_d5`.

| Выборка | Balanced Accuracy | Accuracy |
|---|---:|---:|
| train | 0,9226 | 0,9306 |
| val | 0,8988 | 0,9067 |

[Все измерения и матрицы ошибок](results/validation/trees_metrics.csv) · [Кривая глубины](results/validation/trees_depth_curve.csv) · [Влияние min_samples_leaf](results/validation/trees_min_leaf.csv) · [Сравнение с logreg](results/validation/trees_vs_logreg_val.csv) · [Устойчивость важности](results/validation/trees_importance_stability.csv)