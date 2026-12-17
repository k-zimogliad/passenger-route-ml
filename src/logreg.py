"""Logistic regression training and train/validation experiments."""

import json


import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.constants import (
    ALL_FEATURES, CAT_FEATURES, NUM_FEATURES, REDUCED_FEATURES, ID_COL,
    MODEL_LOGREG, PREDICTIONS_DIR, PREDICTION_COLS, RESULTS_DIR,
    RANDOM_STATE, TARGET_COL, TRAIN_PATH, VAL_PATH,
)
from src.metrics import compute_metrics
from src.preprocess import Preprocessor


def train_logreg(df_train, features=None, params=None, random_state=RANDOM_STATE):
    features = list(ALL_FEATURES if features is None else features)
    params = dict(params or {})
    C = params.pop("C", 1.0)
    if params.get("class_weight") is not None:
        raise ValueError("Class weighting is disabled")
    preprocessor = Preprocessor(features).fit(df_train)
    model = LogisticRegression(C=C, random_state=random_state, **params)
    model.fit(preprocessor.transform(df_train), df_train[TARGET_COL])
    return preprocessor, model


def run_experiments():
    df_train = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(VAL_PATH, encoding="utf-8")
    experiments = [
        ("all_features", ALL_FEATURES, 0.01), ("all_features", ALL_FEATURES, 0.1),
        ("all_features", ALL_FEATURES, 1.0), ("all_features", ALL_FEATURES, 10.0),
        ("all_features", ALL_FEATURES, 100.0), ("reduced_features", REDUCED_FEATURES, 1.0),
        ("numeric_only", NUM_FEATURES, 1.0),
        ("categorical_only", CAT_FEATURES, 1.0),
    ]
    rows = []
    predictions = {}
    for feature_set, features, C in experiments:
        prep, model = train_logreg(df_train, features, {"C": C}, RANDOM_STATE)
        for split_name, df in (("train", df_train), ("val", df_val)):
            pred = (model.predict_proba(prep.transform(df))[:, 1] >= 0.5).astype(int)
            predictions[feature_set, C, split_name] = pred
            scores = compute_metrics(df[TARGET_COL], pred)
            rows.append({"feature_set": feature_set, "features": ",".join(features), "C": C,
                         "split": split_name, "balanced_accuracy": scores["balanced_accuracy"],
                         "accuracy": scores["accuracy"], "confusion_matrix": json.dumps(scores["confusion_matrix"])})
    result = pd.DataFrame(rows)
    output = RESULTS_DIR / "validation" / "logreg_experiments.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output, index=False)
    validation = result[result["split"] == "val"].sort_values(
        ["balanced_accuracy", "accuracy"], ascending=False
    )
    best = validation.iloc[0]
    best_train = result[(result["split"] == "train") &
                        (result["feature_set"] == best["feature_set"]) &
                        (result["C"] == best["C"])].iloc[0]
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    for split, df in (("train", df_train), ("val", df_val)):
        pred = predictions[best.feature_set, best.C, split]
        pd.DataFrame({
            ID_COL: df[ID_COL], "y_true": df[TARGET_COL],
            "y_pred": pred, "model": MODEL_LOGREG,
        }, columns=PREDICTION_COLS).to_csv(
            PREDICTIONS_DIR / f"{MODEL_LOGREG}_{split}.csv", index=False, encoding="utf-8"
        )

    report = ["# Логистическая регрессия", "",
              "Выбор по Balanced Accuracy на val, при равенстве по Accuracy на val. Обучение только на train.", "",
              "| Набор | C | BA train | BA val | Accuracy train | Accuracy val |",
              "|---|---:|---:|---:|---:|---:|"]
    for row in validation.itertuples():
        train_row = result[(result["split"] == "train") &
                           (result["feature_set"] == row.feature_set) &
                           (result["C"] == row.C)].iloc[0]
        report.append(f"| {row.feature_set} | {row.C:g} | {train_row.balanced_accuracy:.4f} | {row.balanced_accuracy:.4f} | {train_row.accuracy:.4f} | {row.accuracy:.4f} |")
    ba = validation.set_index(["feature_set", "C"])["balanced_accuracy"]
    delta = ba["all_features", 1] - ba["reduced_features", 1]
    report.extend(["", f"Лучшая конфигурация среди проверенных — {best.feature_set}, C={best.C:g}.",
                   f"При C=1 разность BA на val (полный набор минус набор без distance_m и briefing) равна {delta:.4f}. Отдельные эффекты этих признаков не измерялись.",
                   "Меньшее C усиливает регуляризацию. Линейная модель логарифма шансов может пропустить взаимодействия признаков. Выводы относятся только к синтетическим данным.", ""])
    for row in (best_train, best):
        (tn, fp), (fn, tp) = json.loads(row.confusion_matrix)
        report.append(f"- {row.split} — TN={tn}, FP={fp}, FN={fn}, TP={tp}.")
    output.with_name("logreg_analysis.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    run_experiments()
