import ast

import numpy as np
import pandas as pd
import pytest
import yaml

import src.evaluate as evaluate_module
import src.trees as trees_module
from src.ablation import (
    baseline_train_predict,
    build_ablation_feature_sets,
    get_default_runners,
    logreg_train_predict,
    plot_ablation_results,
    run_ablation,
    run_ablation_for_model,
    tree_train_predict,
)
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
    MODEL_LOGREG,
    MODEL_TREE_D3,
    MODEL_TREE_D5,
    MODEL_TREE_DNONE,
    PREDICTION_COLS,
    RANDOM_STATE,
    RAW_DATA_PATH,
    REDUCED_FEATURES,
    TARGET_COL,
    TEST_PATH,
    TRAIN_PATH,
    VAL_PATH,
)
from src.logreg import train_logreg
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


# Проверяет поочерёдные и совместный наборы абляции на baseline и построение графика
def test_ablation_feature_sets_and_baseline_variants(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    tmp_path,
) -> None:
    df_train, df_val, _ = splits
    forbidden = set(HIDDEN_COLS) | {ID_COL, TARGET_COL}

    feature_sets = build_ablation_feature_sets()
    assert [name for name, _, _ in feature_sets] == [
        "full",
        f"without_{ID_DIST}",
        f"without_{ID_BRIEFING}",
        "reduced",
    ]
    for _, features, _ in feature_sets:
        assert not (set(features) & forbidden)

    by_name = {name: features for name, features, _ in feature_sets}
    assert by_name["full"] == ALL_FEATURES
    assert by_name[f"without_{ID_DIST}"] == [col for col in ALL_FEATURES if col != ID_DIST]
    assert by_name[f"without_{ID_BRIEFING}"] == [col for col in ALL_FEATURES if col != ID_BRIEFING]
    assert by_name["reduced"] == REDUCED_FEATURES

    detail_rows, summary_row = run_ablation_for_model(
        df_train,
        df_val,
        MODEL_BASELINE,
        baseline_train_predict,
        random_state=RANDOM_STATE,
    )
    assert len(detail_rows) == 4
    for row in detail_rows:
        assert row["delta_val_ba_vs_full"] == pytest.approx(0.0)
        assert row["delta_val_acc_vs_full"] == pytest.approx(0.0)

    assert summary_row["delta_val_ba"] == pytest.approx(0.0)
    assert summary_row[f"delta_without_{ID_DIST}_val_ba"] == pytest.approx(0.0)
    assert summary_row[f"delta_without_{ID_BRIEFING}_val_ba"] == pytest.approx(0.0)

    fig_path = plot_ablation_results(pd.DataFrame(detail_rows), tmp_path / "ablation.png")
    assert fig_path.exists()
    assert fig_path.stat().st_size > 0


# Проверяет, что абляция корректно различает одиночное и совместное исключение признаков
def test_ablation_tracks_single_and_joint_feature_effects(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    df_train, df_val, _ = splits

    def feature_sensitive_runner(
        tr_df: pd.DataFrame,
        va_df: pd.DataFrame,
        features: list[str],
        random_state: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        preds: list[np.ndarray] = []
        for df_part in (tr_df, va_df):
            has_dist = ID_DIST in features
            has_brief = ID_BRIEFING in features
            if has_dist and has_brief:
                pred = df_part[TARGET_COL].to_numpy()
            elif has_brief:
                pred = (df_part[ID_BRIEFING] == 1).astype(int).to_numpy()
            elif has_dist:
                pred = (df_part[ID_DIST] <= 160).astype(int).to_numpy()
            else:
                pred = np.zeros(len(df_part), dtype=int)
            preds.append(pred)
        return preds[0], preds[1]

    _, summary_row = run_ablation_for_model(
        df_train,
        df_val,
        "mock_model",
        feature_sensitive_runner,
        random_state=RANDOM_STATE,
    )

    assert summary_row["full_val_ba"] == pytest.approx(1.0)
    assert summary_row["reduced_val_ba"] == pytest.approx(0.5)
    assert summary_row["delta_val_ba"] == pytest.approx(-0.5)
    assert 0.5 < summary_row[f"without_{ID_DIST}_val_ba"] < 1.0
    assert 0.5 < summary_row[f"without_{ID_BRIEFING}_val_ba"] < 1.0
    assert summary_row[f"without_{ID_DIST}_val_ba"] != pytest.approx(
        summary_row[f"without_{ID_BRIEFING}_val_ba"]
    )
    assert summary_row[f"delta_without_{ID_DIST}_val_ba"] < 0.0
    assert summary_row[f"delta_without_{ID_BRIEFING}_val_ba"] < 0.0


# Проверяет подключение logreg к абляции по умолчанию
def test_ablation_includes_logreg_runner(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    df_train, df_val, _ = splits
    runners = get_default_runners()

    assert MODEL_BASELINE in runners
    assert MODEL_LOGREG in runners
    assert runners[MODEL_LOGREG] is logreg_train_predict

    detail_rows, summary_row = run_ablation_for_model(
        df_train,
        df_val,
        MODEL_LOGREG,
        runners[MODEL_LOGREG],
        random_state=RANDOM_STATE,
    )
    assert len(detail_rows) == 4
    assert summary_row["full_val_ba"] > summary_row["reduced_val_ba"]
    assert summary_row["delta_val_ba"] < 0.0


# Проверяет автоматическое разрешение logreg при итоговой оценке и ошибку для неизвестной модели
def test_evaluate_resolves_logreg_for_final_test_without_touching_real_test(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    monkeypatch,
    tmp_path,
) -> None:
    df_train, df_val, _ = splits
    mock_test_path = tmp_path / "mock_test.csv"
    df_val.to_csv(mock_test_path, index=False, encoding="utf-8")

    monkeypatch.setattr(evaluate_module, "TEST_PATH", mock_test_path)
    monkeypatch.setattr(evaluate_module, "PREDICTIONS_DIR", tmp_path / "predictions")
    monkeypatch.setattr(evaluate_module, "TEST_RESULTS_DIR", tmp_path / "test")
    monkeypatch.setattr(evaluate_module, "FIGURES_DIR", tmp_path / "figures")

    res = evaluate_module.run_final_test_evaluation(MODEL_LOGREG, random_state=RANDOM_STATE)
    metrics_df = res["test_metrics_df"]

    assert list(metrics_df["model"]) == [
        MODEL_BASELINE,
        f"{MODEL_LOGREG}_full",
        f"{MODEL_LOGREG}_reduced",
    ]
    by_model = metrics_df.set_index("model")["balanced_accuracy"]
    assert by_model[f"{MODEL_LOGREG}_full"] > by_model[MODEL_BASELINE]
    assert by_model[f"{MODEL_LOGREG}_full"] > by_model[f"{MODEL_LOGREG}_reduced"]

    full_pred_df = pd.read_csv(
        tmp_path / "predictions" / f"{MODEL_LOGREG}_full_test.csv",
        encoding="utf-8",
    )
    assert list(full_pred_df.columns) == PREDICTION_COLS
    assert len(full_pred_df) == len(df_val)

    assert (tmp_path / "test" / "test_metrics.csv").exists()
    assert (tmp_path / "test" / "test_error_analysis.csv").exists()
    assert (tmp_path / "figures" / "p4_error_analysis_test.png").exists()

    with pytest.raises(ValueError):
        evaluate_module.run_final_test_evaluation("unknown_model")


# Проверяет сквозную валидационную оценку, сравнение baseline и logreg и разбор ошибок по группам
def test_validation_evaluation_integrates_baseline_and_logreg(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    monkeypatch,
    tmp_path,
) -> None:
    df_train, df_val, _ = splits
    preds_dir = tmp_path / "predictions"
    preds_dir.mkdir(parents=True, exist_ok=True)

    baseline_model = train_baseline(df_train, features=ALL_FEATURES, random_state=RANDOM_STATE)
    prep, logreg_model = train_logreg(df_train, ALL_FEATURES, {"C": 1.0}, RANDOM_STATE)

    for split_name, df_split in (("train", df_train), ("val", df_val)):
        save_predictions(
            df_split,
            predict_baseline(baseline_model, df_split, features=ALL_FEATURES),
            split_name,
            output_dir=preds_dir,
        )
        y_pred_logreg = (logreg_model.predict_proba(prep.transform(df_split))[:, 1] >= 0.5).astype(int)
        pd.DataFrame(
            {
                PREDICTION_COLS[0]: df_split[ID_COL].to_numpy(),
                PREDICTION_COLS[1]: df_split[TARGET_COL].to_numpy(),
                PREDICTION_COLS[2]: y_pred_logreg,
                PREDICTION_COLS[3]: MODEL_LOGREG,
            }
        ).to_csv(preds_dir / f"{MODEL_LOGREG}_{split_name}.csv", index=False, encoding="utf-8")

    monkeypatch.setattr(evaluate_module, "PREDICTIONS_DIR", preds_dir)
    monkeypatch.setattr(evaluate_module, "VALIDATION_DIR", tmp_path / "validation")
    monkeypatch.setattr(evaluate_module, "FIGURES_DIR", tmp_path / "figures")

    res = evaluate_module.run_validation_evaluation()
    comparison_df = res["comparison_df"]
    error_df = res["error_df"]

    assert list(comparison_df["model"]) == [MODEL_LOGREG, MODEL_BASELINE]
    assert res["selection"]["selected_model"] == MODEL_LOGREG
    assert comparison_df.iloc[0]["delta_vs_baseline_val"] > 0.0

    for model_name in (MODEL_LOGREG, MODEL_BASELINE):
        model_errors = error_df[error_df["model"] == model_name]
        deck_rows = model_errors[model_errors["group_type"] == "deck"]
        age_rows = model_errors[model_errors["group_type"] == "age_status"]
        assert set(deck_rows["group_value"]) == set(DECK_VALUES)
        assert set(age_rows["group_value"]) == {"known", "missing"}
        assert deck_rows["n_samples"].sum() == len(df_val)
        assert age_rows["n_samples"].sum() == len(df_val)

    assert (tmp_path / "validation" / "model_comparison.csv").exists()
    assert (tmp_path / "validation" / "val_error_analysis.csv").exists()
    assert (tmp_path / "figures" / "p4_error_analysis_val.png").exists()


# Проверяет выбор модели с учётом допуска равенства 0.001 и приоритета простоты
def test_select_best_model_respects_tiebreak_tolerance() -> None:
    close_df = pd.DataFrame(
        [
            {"model": MODEL_TREE_D5, "val_balanced_accuracy": 0.9570},
            {"model": MODEL_TREE_D3, "val_balanced_accuracy": 0.9565},
            {"model": MODEL_LOGREG, "val_balanced_accuracy": 0.9562},
        ]
    )
    assert evaluate_module.select_best_model(close_df)["selected_model"] == MODEL_LOGREG

    trees_only_df = pd.DataFrame(
        [
            {"model": MODEL_TREE_D5, "val_balanced_accuracy": 0.9570},
            {"model": MODEL_TREE_D3, "val_balanced_accuracy": 0.9565},
        ]
    )
    assert evaluate_module.select_best_model(trees_only_df)["selected_model"] == MODEL_TREE_D3

    clear_winner_df = pd.DataFrame(
        [
            {"model": MODEL_TREE_D5, "val_balanced_accuracy": 0.9600},
            {"model": MODEL_LOGREG, "val_balanced_accuracy": 0.9550},
        ]
    )
    assert evaluate_module.select_best_model(clear_winner_df)["selected_model"] == MODEL_TREE_D5


# Проверяет подключение выбранного дерева (tree_d5) к абляции по умолчанию
def test_ablation_includes_tree_runner(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
) -> None:
    df_train, df_val, _ = splits
    runners = get_default_runners()

    assert MODEL_TREE_D5 in runners
    assert runners[MODEL_TREE_D5] is tree_train_predict

    detail_rows, summary_row = run_ablation_for_model(
        df_train,
        df_val,
        MODEL_TREE_D5,
        runners[MODEL_TREE_D5],
        random_state=RANDOM_STATE,
    )
    assert len(detail_rows) == 4
    assert summary_row["full_val_ba"] > summary_row["reduced_val_ba"]
    assert summary_row["delta_val_ba"] < 0.0


# Проверяет сохранение train/val-прогнозов деревьев и разрешение tree-раннера на итоговой оценке
def test_trees_predictions_integrate_with_evaluate_and_test_runner(
    splits: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame],
    monkeypatch,
    tmp_path,
) -> None:
    _, df_val, _ = splits
    preds_dir = tmp_path / "predictions"
    val_dir = tmp_path / "validation"
    preds_dir.mkdir(parents=True, exist_ok=True)
    val_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(trees_module, "PREDICTIONS_DIR", preds_dir)
    monkeypatch.setattr(trees_module, "VALIDATION_DIR", val_dir)
    trees_module.run_main_tree_experiments()

    for model_name in (MODEL_TREE_D3, MODEL_TREE_D5, MODEL_TREE_DNONE):
        assert (preds_dir / f"{model_name}_train.csv").exists()
        assert (preds_dir / f"{model_name}_val.csv").exists()

    monkeypatch.setattr(evaluate_module, "PREDICTIONS_DIR", preds_dir)
    monkeypatch.setattr(evaluate_module, "VALIDATION_DIR", val_dir)
    monkeypatch.setattr(evaluate_module, "FIGURES_DIR", tmp_path / "figures")

    val_res = evaluate_module.run_validation_evaluation()
    comparison_df = val_res["comparison_df"]
    trees_metrics_df = pd.read_csv(val_dir / "trees_metrics.csv", encoding="utf-8")

    assert set(comparison_df["model"]) == {MODEL_TREE_D3, MODEL_TREE_D5, MODEL_TREE_DNONE}
    assert comparison_df["train_balanced_accuracy"].notna().all()
    assert comparison_df["train_accuracy"].notna().all()
    assert comparison_df["overfit_gap_ba"].notna().all()

    cmp_by_model = comparison_df.set_index("model")
    for model_name in (MODEL_TREE_D3, MODEL_TREE_D5, MODEL_TREE_DNONE):
        for split_name, cmp_col in (("train", "train_balanced_accuracy"), ("val", "val_balanced_accuracy")):
            expected_ba = float(
                trees_metrics_df.loc[
                    (trees_metrics_df["model"] == model_name)
                    & (trees_metrics_df["split"] == split_name),
                    "balanced_accuracy",
                ].iloc[0]
            )
            assert cmp_by_model.loc[model_name, cmp_col] == pytest.approx(expected_ba)

    assert {MODEL_TREE_D3, MODEL_TREE_D5, MODEL_TREE_DNONE}.issubset(
        evaluate_module.DEFAULT_TEST_RUNNERS
    )

    mock_test_path = tmp_path / "mock_test.csv"
    df_val.to_csv(mock_test_path, index=False, encoding="utf-8")
    monkeypatch.setattr(evaluate_module, "TEST_PATH", mock_test_path)
    monkeypatch.setattr(evaluate_module, "TEST_RESULTS_DIR", tmp_path / "test")

    test_res = evaluate_module.run_final_test_evaluation(MODEL_TREE_D5, random_state=RANDOM_STATE)
    assert list(test_res["test_metrics_df"]["model"]) == [
        MODEL_BASELINE,
        f"{MODEL_TREE_D5}_full",
        f"{MODEL_TREE_D5}_reduced",
    ]


# Проверяет полный запуск run_ablation() для всех подключённых моделей по умолчанию
def test_run_ablation_runs_all_default_models(tmp_path) -> None:
    ablation_dir = tmp_path / "ablation"
    figure_path = tmp_path / "p4_ablation_val.png"

    res = run_ablation(output_dir=ablation_dir, figure_path=figure_path)
    metrics_df = res["metrics_df"]
    summary_df = res["summary_df"]

    assert summary_df["model"].tolist() == [MODEL_BASELINE, MODEL_LOGREG, MODEL_TREE_D5]
    assert len(metrics_df) == 12
    assert (ablation_dir / "ablation_metrics.csv").exists()
    assert (ablation_dir / "ablation_summary.csv").exists()
    assert figure_path.exists()
    assert figure_path.stat().st_size > 0
