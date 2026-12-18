"""
Деревья решений для проекта «ПассажирМаршрут» (участник 3).

Запуск из корня репозитория:
    python -m src.trees
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.constants import (
    RANDOM_STATE,
    ID_COL,
    TARGET_COL,
    ALL_FEATURES,
    MODEL_TREE_D3,
    MODEL_TREE_D5,
    MODEL_TREE_DNONE,
    TRAIN_PATH,
    VAL_PATH,
    PREDICTIONS_DIR,
    FIGURES_DIR,
    RESULTS_DIR,
)
from src.preprocess import Preprocessor
from src.metrics import compute_metrics


VALIDATION_DIR: Path = RESULTS_DIR / "validation"


def ensure_dirs() -> None:
    VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
    PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame]:
    df_train = pd.read_csv(TRAIN_PATH)
    df_val = pd.read_csv(VAL_PATH)
    return df_train, df_val


def fit_preprocessor(df_train: pd.DataFrame, features: list[str]) -> Preprocessor:
    pre = Preprocessor(features=features)
    pre.fit(df_train)
    return pre


def transform_features(pre: Preprocessor, df: pd.DataFrame):
    return pre.transform(df)


def get_feature_names(pre: Preprocessor, features: list[str]) -> list[str]:
    if hasattr(pre, "feature_names_out_"):
        names = list(pre.feature_names_out_)
        if names:
            return names
    if hasattr(pre, "get_feature_names_out"):
        try:
            names = list(pre.get_feature_names_out())
            if names:
                return names
        except Exception:
            pass
    if hasattr(pre, "feature_names_in_"):
        return list(pre.feature_names_in_)
    return list(features)


def train_tree(
    X_train,
    y_train,
    max_depth: int | None,
    min_samples_leaf: int = 5,
    random_state: int = RANDOM_STATE,
) -> DecisionTreeClassifier:
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        random_state=random_state,
    )
    clf.fit(X_train, y_train)
    return clf


def unpack_metrics(metrics: dict) -> dict:
    cm = np.asarray(metrics["confusion_matrix"])
    return {
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "accuracy": float(metrics["accuracy"]),
        "tn": int(cm[0, 0]),
        "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]),
        "tp": int(cm[1, 1]),
    }


def save_predictions(
    df: pd.DataFrame,
    y_true,
    y_pred,
    model_name: str,
    split_name: str,
) -> None:
    out = pd.DataFrame(
        {
            ID_COL: df[ID_COL].to_numpy(),
            "y_true": np.asarray(y_true),
            "y_pred": np.asarray(y_pred),
            "model": model_name,
        }
    )
    out.to_csv(PREDICTIONS_DIR / f"{model_name}_{split_name}.csv", index=False)


def run_main_tree_experiments() -> pd.DataFrame:
    df_train, df_val = load_splits()
    features = ALL_FEATURES

    pre = fit_preprocessor(df_train, features)
    X_train = transform_features(pre, df_train)
    X_val = transform_features(pre, df_val)
    y_train = df_train[TARGET_COL].to_numpy()
    y_val = df_val[TARGET_COL].to_numpy()

    models = [
        (MODEL_TREE_D3, 3),
        (MODEL_TREE_D5, 5),
        (MODEL_TREE_DNONE, None),
    ]

    rows = []
    for model_name, depth in models:
        clf = train_tree(X_train, y_train, max_depth=depth, min_samples_leaf=5)

        for split_name, X, y, df in [
            ("train", X_train, y_train, df_train),
            ("val", X_val, y_val, df_val),
        ]:
            y_pred = clf.predict(X)
            metrics = compute_metrics(y, y_pred)
            rows.append(
                {
                    "model": model_name,
                    "max_depth": "None" if depth is None else depth,
                    "min_samples_leaf": 5,
                    "split": split_name,
                    **unpack_metrics(metrics),
                }
            )
            if split_name == "val":
                save_predictions(df, y, y_pred, model_name, "val")

    result = pd.DataFrame(rows)
    result.to_csv(VALIDATION_DIR / "trees_metrics.csv", index=False)
    return result


def select_tree_config(metrics_df: pd.DataFrame, tolerance: float = 0.01) -> dict:
    """Выбирает конфигурацию дерева по валидационной выборке.

    Среди моделей с Balanced Accuracy не ниже лучшего значения минус
    tolerance выбирается более простая модель (с меньшей глубиной).
    Отсутствие ограничения глубины (None) считается самой сложной моделью.
    """
    val = metrics_df[metrics_df["split"] == "val"].copy()
    best_ba = val["balanced_accuracy"].max()
    candidates = val[val["balanced_accuracy"] >= best_ba - tolerance].copy()

    def depth_order(value) -> int:
        return 999 if str(value) == "None" else int(value)

    candidates["depth_order"] = candidates["max_depth"].apply(depth_order)
    return candidates.sort_values("depth_order").iloc[0].to_dict()


def plot_tree_depth3() -> None:
    df_train, _ = load_splits()
    features = ALL_FEATURES
    pre = fit_preprocessor(df_train, features)
    X_train = transform_features(pre, df_train)
    y_train = df_train[TARGET_COL].to_numpy()
    feature_names = get_feature_names(pre, features)

    clf = train_tree(X_train, y_train, max_depth=3, min_samples_leaf=5)

    plt.figure(figsize=(18, 10))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=["0", "1"],
        filled=True,
        rounded=True,
        fontsize=8,
    )
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "p3_tree_depth3.png", bbox_inches="tight")
    plt.close()


def run_depth_curve() -> pd.DataFrame:
    df_train, df_val = load_splits()
    features = ALL_FEATURES
    pre = fit_preprocessor(df_train, features)
    X_train = transform_features(pre, df_train)
    X_val = transform_features(pre, df_val)
    y_train = df_train[TARGET_COL].to_numpy()
    y_val = df_val[TARGET_COL].to_numpy()

    depths: list[int | None] = list(range(1, 11)) + [None]
    rows = []

    for depth in depths:
        clf = train_tree(X_train, y_train, max_depth=depth, min_samples_leaf=5)
        for split_name, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
            y_pred = clf.predict(X)
            m = compute_metrics(y, y_pred)
            rows.append(
                {
                    "max_depth": "None" if depth is None else depth,
                    "depth_for_plot": 11 if depth is None else depth,
                    "split": split_name,
                    "balanced_accuracy": float(m["balanced_accuracy"]),
                    "accuracy": float(m["accuracy"]),
                }
            )

    curve = pd.DataFrame(rows)
    curve.to_csv(VALIDATION_DIR / "trees_depth_curve.csv", index=False)

    plt.figure(figsize=(8, 5))
    for split_name in ["train", "val"]:
        part = curve[curve["split"] == split_name].sort_values("depth_for_plot")
        plt.plot(
            part["depth_for_plot"],
            part["balanced_accuracy"],
            marker="o",
            label=split_name,
        )
    plt.xticks(list(range(1, 12)), [str(i) for i in range(1, 11)] + ["None"])
    plt.xlabel("max_depth")
    plt.ylabel("Balanced Accuracy")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "p3_depth_curve.png", bbox_inches="tight")
    plt.close()
    return curve


def run_min_samples_leaf_experiment(chosen_depth: int | None) -> pd.DataFrame:
    df_train, df_val = load_splits()
    features = ALL_FEATURES
    pre = fit_preprocessor(df_train, features)
    X_train = transform_features(pre, df_train)
    X_val = transform_features(pre, df_val)
    y_train = df_train[TARGET_COL].to_numpy()
    y_val = df_val[TARGET_COL].to_numpy()

    rows = []
    for leaf in [1, 5, 20]:
        clf = train_tree(
            X_train, y_train, max_depth=chosen_depth, min_samples_leaf=leaf
        )
        for split_name, X, y in [("train", X_train, y_train), ("val", X_val, y_val)]:
            y_pred = clf.predict(X)
            m = compute_metrics(y, y_pred)
            rows.append(
                {
                    "max_depth": "None" if chosen_depth is None else chosen_depth,
                    "min_samples_leaf": leaf,
                    "split": split_name,
                    **unpack_metrics(m),
                }
            )

    result = pd.DataFrame(rows)
    result.to_csv(VALIDATION_DIR / "trees_min_leaf.csv", index=False)
    return result


def run_feature_importance(chosen_depth: int | None) -> pd.DataFrame:
    df_train, _ = load_splits()
    features = ALL_FEATURES
    pre = fit_preprocessor(df_train, features)
    X_train = transform_features(pre, df_train)
    y_train = df_train[TARGET_COL].to_numpy()
    feature_names = get_feature_names(pre, features)

    clf = train_tree(
        X_train, y_train, max_depth=chosen_depth, min_samples_leaf=5
    )
    imp = pd.DataFrame(
        {"feature": feature_names, "importance": clf.feature_importances_}
    ).sort_values("importance", ascending=False)
    imp.to_csv(VALIDATION_DIR / "trees_feature_importance.csv", index=False)

    plt.figure(figsize=(8, 5))
    plt.barh(imp["feature"][::-1], imp["importance"][::-1])
    plt.xlabel("feature_importances_")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "p3_feature_importance.png", bbox_inches="tight")
    plt.close()
    return imp


def run_importance_stability(
    chosen_depth: int | None,
    n_bootstrap: int = 30,
    random_states: list[int] | None = None,
) -> pd.DataFrame:
    if random_states is None:
        random_states = [0, 1, 42, 123]

    df_train, _ = load_splits()
    features = ALL_FEATURES
    pre = fit_preprocessor(df_train, features)
    X_train = transform_features(pre, df_train)
    y_train = df_train[TARGET_COL].to_numpy()
    feature_names = get_feature_names(pre, features)

    rows = []
    n = len(y_train)
    is_df = hasattr(X_train, "iloc")

    for rs in random_states:
        rng = np.random.default_rng(rs)
        for b in range(n_bootstrap):
            idx = rng.integers(0, n, size=n)
            X_b = X_train.iloc[idx] if is_df else X_train[idx]
            clf = train_tree(
                X_b,
                y_train[idx],
                max_depth=chosen_depth,
                min_samples_leaf=5,
                random_state=rs,
            )
            for feature, value in zip(feature_names, clf.feature_importances_):
                rows.append(
                    {
                        "random_state": rs,
                        "bootstrap": b,
                        "feature": feature,
                        "importance": float(value),
                    }
                )

    raw = pd.DataFrame(rows)
    summary = (
        raw.groupby("feature")["importance"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("mean", ascending=False)
    )
    summary.to_csv(
        VALIDATION_DIR / "trees_importance_stability.csv", index=False
    )

    plt.figure(figsize=(8, 5))
    plt.barh(
        summary["feature"][::-1],
        summary["mean"][::-1],
        xerr=summary["std"][::-1],
    )
    plt.xlabel("mean importance ± std")
    plt.tight_layout()
    plt.savefig(
        FIGURES_DIR / "p3_importance_stability.png", bbox_inches="tight"
    )
    plt.close()
    return summary


def compare_with_logreg_on_val(tree_metrics_df: pd.DataFrame) -> pd.DataFrame | None:
    path = PREDICTIONS_DIR / "logreg_val.csv"
    if not path.exists():
        return None

    df = pd.read_csv(path)
    m = compute_metrics(df["y_true"], df["y_pred"])
    logreg_row = {
        "model": "logreg",
        "max_depth": np.nan,
        "min_samples_leaf": np.nan,
        "split": "val",
        **unpack_metrics(m),
    }

    tree_val = tree_metrics_df[tree_metrics_df["split"] == "val"].copy()
    combined = pd.concat([tree_val, pd.DataFrame([logreg_row])], ignore_index=True)
    combined.to_csv(VALIDATION_DIR / "trees_vs_logreg_val.csv", index=False)
    return combined


def main() -> None:
    ensure_dirs()

    metrics_df = run_main_tree_experiments()
    chosen = select_tree_config(metrics_df)
    chosen_depth = None if str(chosen["max_depth"]) == "None" else int(chosen["max_depth"])

    pd.DataFrame([chosen]).to_csv(
        VALIDATION_DIR / "trees_selected_config.csv", index=False
    )
    print(
        f"[trees] выбрана конфигурация: max_depth={chosen['max_depth']}, "
        f"val BA={chosen['balanced_accuracy']:.4f}"
    )

    plot_tree_depth3()
    run_depth_curve()
    run_min_samples_leaf_experiment(chosen_depth)
    run_feature_importance(chosen_depth)
    run_importance_stability(chosen_depth)

    cmp_df = compare_with_logreg_on_val(metrics_df)
    if cmp_df is None:
        print(
            "[trees] logreg_val.csv не найден — сравнение с логистической "
            "регрессией отложено."
        )

    print(
        "[trees] готово. Файлы в results/validation, results/predictions, "
        "results/figures (префикс p3_)."
    )


if __name__ == "__main__":
    main()