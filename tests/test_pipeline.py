import ast

import numpy as np
import pandas as pd
import pytest
import yaml

from src.baseline import (
    compute_metrics,
    evaluate_split,
    predict_baseline,
    save_predictions,
    train_baseline,
)
from src.constants import (
    ABLATION_DROP_FEATURES,
    ALL_FEATURES,
    BRIEFING_VALUES,
    DECK_VALUES,
    GENERATOR_CONFIG_PATH,
    HIDDEN_COLS,
    ID_AGE,
    ID_BRIEFING,
    ID_COL,
    ID_DECK,
    ID_DIST,
    ID_LUGGAGE,
    MODEL_BASELINE,
    PREDICTION_COLS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REDUCED_FEATURES,
    TARGET_COL,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from src.split import create_split


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return pd.read_csv(RAW_DATA_PATH, encoding="utf-8")


@pytest.fixture(scope="module")
def splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_train = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    df_val = pd.read_csv(VAL_PATH, encoding="utf-8")
    df_test = pd.read_csv(TEST_PATH, encoding="utf-8")
    return df_train, df_val, df_test


# Проверяет, что списки признаков не содержат скрытые переменные и служебные колонки
def test_feature_lists_have_no_leakage() -> None:
    forbidden = set(HIDDEN_COLS) | {ID_COL, TARGET_COL}
    assert not (set(ALL_FEATURES) & forbidden)
    assert not (set(REDUCED_FEATURES) & forbidden)
    assert not (set(REDUCED_FEATURES) & set(ABLATION_DROP_FEATURES))
    assert set(REDUCED_FEATURES) == set(ALL_FEATURES) - set(ABLATION_DROP_FEATURES)


# Проверяет пропорции 60/20/20 и отсутствие пересечений по passenger_id между выборками
def test_splits_cover_raw_dataset_without_overlap(
    raw_df: pd.DataFrame,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    with open(GENERATOR_CONFIG_PATH, mode="r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)["dataset"]

    df_train, df_val, df_test = splits
    total_rows = len(raw_df)

    assert len(df_train) == pytest.approx(total_rows * cfg["train_size"], abs=1)
    assert len(df_val) == pytest.approx(total_rows * cfg["val_size"], abs=1)
    assert len(df_test) == pytest.approx(total_rows * cfg["test_size"], abs=1)
    assert len(df_train) + len(df_val) + len(df_test) == total_rows

    train_ids = set(df_train[ID_COL])
    val_ids = set(df_val[ID_COL])
    test_ids = set(df_test[ID_COL])

    assert len(train_ids) == len(df_train)
    assert len(val_ids) == len(df_val)
    assert len(test_ids) == len(df_test)
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert (train_ids | val_ids | test_ids) == set(raw_df[ID_COL])


# Проверяет сохранение стратификации и минимальную долю каждого класса (не менее 20%)
def test_splits_preserve_stratification_and_class_balance(
    raw_df: pd.DataFrame,
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    raw_pos_rate = raw_df[TARGET_COL].mean()

    for df_split in splits:
        assert set(df_split[TARGET_COL].unique()).issubset({0, 1})
        pos_rate = df_split[TARGET_COL].mean()
        assert 0.2 <= pos_rate <= 0.8
        assert pos_rate == pytest.approx(raw_pos_rate, abs=0.01)


# Проверяет отсутствие скрытых переменных и соблюдение допустимых диапазонов в выборках
def test_splits_exclude_hidden_columns_and_respect_schema(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    expected_cols = {ID_COL, *ALL_FEATURES, TARGET_COL}

    for df_split in splits:
        assert not (set(df_split.columns) & set(HIDDEN_COLS))
        assert expected_cols.issubset(df_split.columns)

        assert set(df_split[ID_DECK].unique()).issubset(DECK_VALUES)
        assert set(df_split[ID_BRIEFING].unique()).issubset(BRIEFING_VALUES)
        assert df_split[ID_AGE].isna().any()
        assert df_split[ID_AGE].dropna().between(18, 80).all()
        assert df_split[ID_DIST].between(20, 300).all()
        assert set(df_split[ID_LUGGAGE].unique()).issubset({0, 1, 2, 3})


# Проверяет воспроизводимость create_split() и соответствие сохранённым CSV
def test_split_reproducibility_matches_saved_files(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    saved_train, saved_val, saved_test = splits
    first_run = create_split()
    second_run = create_split()

    for df_a, df_b, df_saved in zip(first_run, second_run, (saved_train, saved_val, saved_test)):
        assert df_a[ID_COL].tolist() == df_b[ID_COL].tolist()
        assert df_a[ID_COL].tolist() == df_saved[ID_COL].tolist()


# Проверяет стыковку обучения, прогноза, сохранения CSV и оценки baseline на val
def test_baseline_pipeline_end_to_end(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tmp_path,
) -> None:
    df_train, df_val, _ = splits

    model = train_baseline(df_train, features=ALL_FEATURES, random_state=RANDOM_STATE)
    y_pred = predict_baseline(model, df_val, features=ALL_FEATURES)

    assert len(y_pred) == len(df_val)
    assert set(np.unique(y_pred)).issubset({0, 1})

    # Используем tmp_path, чтобы тест не перезаписывал рабочие артефакты в results/
    pred_path = save_predictions(df_val, y_pred, "val", output_dir=tmp_path)
    assert pred_path.name == f"{MODEL_BASELINE}_val.csv"
    assert pred_path.exists()

    pred_df = pd.read_csv(pred_path, encoding="utf-8")
    assert list(pred_df.columns) == PREDICTION_COLS
    assert len(pred_df) == len(df_val)
    assert not pred_df.isna().any().any()
    assert pred_df[ID_COL].tolist() == df_val[ID_COL].tolist()
    assert pred_df["y_true"].tolist() == df_val[TARGET_COL].tolist()
    assert set(pred_df["model"].unique()) == {MODEL_BASELINE}

    summary = evaluate_split(model, df_val, "val", features=ALL_FEATURES, save_preds=False)
    assert summary["model"] == MODEL_BASELINE
    assert summary["split"] == "val"
    assert summary["n_samples"] == len(df_val)
    assert 0.0 <= summary["balanced_accuracy"] <= 1.0
    assert 0.0 <= summary["accuracy"] <= 1.0

    matrix = ast.literal_eval(summary["confusion_matrix"])
    assert sum(sum(row) for row in matrix) == len(df_val)


# Проверяет работу baseline на сокращённом наборе признаков и защиту от пустого train
def test_baseline_supports_reduced_features_and_rejects_empty_train(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    df_train, df_val, _ = splits

    model = train_baseline(df_train, features=REDUCED_FEATURES, random_state=RANDOM_STATE)
    y_pred = predict_baseline(model, df_val, features=REDUCED_FEATURES)
    assert len(y_pred) == len(df_val)

    with pytest.raises(ValueError):
        train_baseline(df_train.iloc[0:0], features=ALL_FEATURES)


# Проверяет точность расчёта метрик и матрицы ошибок на контрольном примере
def test_compute_metrics_values_and_matrix_sum() -> None:
    y_true = np.array([0, 0, 1, 1, 1])
    y_pred = np.array([0, 1, 1, 1, 0])

    metrics = compute_metrics(y_true, y_pred)
    cm = metrics["confusion_matrix"]
    cm_list = cm.tolist() if hasattr(cm, "tolist") else cm

    assert metrics["balanced_accuracy"] == pytest.approx((0.5 + 2 / 3) / 2)
    assert metrics["accuracy"] == pytest.approx(0.6)
    assert cm_list == [[1, 1], [1, 2]]
    assert sum(sum(row) for row in cm_list) == len(y_true)
