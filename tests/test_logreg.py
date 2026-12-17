import numpy as np
import pandas as pd
import pytest

from src.constants import ALL_FEATURES, REDUCED_FEATURES, TRAIN_PATH, RANDOM_STATE
from src.logreg import train_logreg


def test_logreg_defaults_and_reduced():
    train = pd.read_csv(TRAIN_PATH, encoding="utf-8")
    prep, model = train_logreg(train)
    assert prep.features == ALL_FEATURES
    assert model.C == 1 and model.class_weight is None and model.random_state == RANDOM_STATE
    assert prep.medians_["age"] == train.age.median()
    x = prep.transform(train)
    np.testing.assert_array_equal(model.predict(x), model.predict_proba(x)[:, 1] >= 0.5)
    reduced, other = train_logreg(train, REDUCED_FEATURES, {"C": 0.1}, 7)
    assert other.C == 0.1 and other.random_state == 7
    assert reduced.transform(train[REDUCED_FEATURES]).shape == (len(train), 5)
    with pytest.raises(ValueError):
        train_logreg(train, params={"class_weight": "balanced"})


def test_experiment_selection_and_exports(tmp_path, monkeypatch):
    import json
    import src.logreg as lr
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
    from src.constants import ID_COL, TARGET_COL, VAL_PATH, PREDICTION_COLS

    monkeypatch.setattr(lr, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(lr, "PREDICTIONS_DIR", tmp_path / "predictions")
    original_fit = lr.Preprocessor.fit
    train = pd.read_csv(TRAIN_PATH)

    def checked_fit(self, df):
        pd.testing.assert_frame_equal(df, train)
        return original_fit(self, df)

    monkeypatch.setattr(lr.Preprocessor, "fit", checked_fit)
    lr.run_experiments()
    table = pd.read_csv(tmp_path / "validation/logreg_experiments.csv")
    assert table.groupby("split").size().to_dict() == {"train": 8, "val": 8}
    best = table[table.split == "val"].sort_values(
        ["balanced_accuracy", "accuracy"], ascending=False
    ).iloc[0]
    for split, data in [("train", train), ("val", pd.read_csv(VAL_PATH))]:
        out = pd.read_csv(lr.PREDICTIONS_DIR / f"logreg_{split}.csv")
        assert list(out) == PREDICTION_COLS
        assert out[ID_COL].equals(data[ID_COL]) and out.y_true.equals(data[TARGET_COL])
        row = table[(table.split == split) & (table.C == best.C) &
                    (table.feature_set == best.feature_set)].iloc[0]
        assert balanced_accuracy_score(out.y_true, out.y_pred) == pytest.approx(row.balanced_accuracy)
        assert accuracy_score(out.y_true, out.y_pred) == pytest.approx(row.accuracy)
        assert confusion_matrix(out.y_true, out.y_pred).tolist() == json.loads(row.confusion_matrix)
