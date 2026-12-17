import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import NotFittedError

from src.preprocess import Preprocessor


@pytest.fixture
def sample():
    return pd.DataFrame({"passenger_id": [1, 2, 3], "age": [20.0, np.nan, 40.0],
                         "distance_m": [10.0, 20.0, 30.0], "luggage_count": [0, 1, 2],
                         "deck": ["lower", "middle", "upper"], "briefing": [0, 1, 0],
                         "arrived_in_time": [0, 1, 1], "actual_speed": [1, 2, 3]})


def test_preprocess_imputes_scales_encodes_and_drops_nonfeatures(sample):
    prep = Preprocessor().fit(sample)
    transformed = prep.transform(sample)
    assert prep.medians_["age"] == 30
    assert transformed.shape[0] == len(sample)
    assert all("passenger_id" not in col and "actual_speed" not in col for col in transformed.columns)
    assert transformed.select_dtypes(include="number").notna().all().all()
    assert abs(transformed["age"].mean()) < 1e-10


def test_unknown_category_is_ignored(sample):
    prep = Preprocessor().fit(sample)
    incoming = sample.iloc[[0]].copy()
    incoming.loc[:, "deck"] = "unknown"
    assert np.isfinite(prep.transform(incoming).to_numpy()).all()


def test_validation_and_test_do_not_change_train_statistics(sample):
    prep = Preprocessor().fit(sample)
    before = dict(prep.medians_)
    other = sample.copy()
    other.loc[:, "age"] = [1000, 2000, 3000]
    other.loc[:, "deck"] = "not_in_train"
    prep.transform(other)
    assert prep.medians_ == before
    assert prep.medians_["age"] == 30


def test_transform_requires_fit(sample):
    with pytest.raises(NotFittedError):
        Preprocessor().transform(sample)


def test_encoding_and_frozen_statistics(sample):
    prep = Preprocessor().fit(sample)
    x = prep.transform(sample)
    np.testing.assert_allclose(x.iloc[:, :3].std(ddof=0), 1)
    assert x.age.iloc[1] == 0
    np.testing.assert_array_equal(x.filter(regex="^deck_"), np.eye(3))
    np.testing.assert_array_equal(x.filter(regex="^briefing_"), [[1, 0], [0, 1], [1, 0]])
    for age in [80, 18]:
        other = sample.assign(age=[age, np.nan, age], deck="new", briefing=2)
        z = prep.transform(other)
        assert z.age.iloc[1] == 0
        assert z.age.iloc[0] == pytest.approx((age - 30) / np.std([20, 30, 40]))
        assert (z.iloc[:, 3:] == 0).all().all()
        pd.testing.assert_frame_equal(prep.transform(sample), x)


def test_invalid_training_features(sample):
    from src.constants import ID_COL, TARGET_COL, HIDDEN_COLS
    for name in [ID_COL, TARGET_COL, *HIDDEN_COLS]:
        with pytest.raises(ValueError):
            Preprocessor([name])
    with pytest.raises(ValueError):
        Preprocessor().fit(sample.assign(age=np.nan))


def test_missing_categories_use_train_modes(sample):
    train = sample.assign(deck=["lower", None, "lower"],
                          briefing=pd.Series([1, pd.NA, 1], dtype="Int64"))
    prep = Preprocessor(["deck", "briefing"]).fit(train)
    incoming = sample.assign(deck=[None, "upper", "upper"], briefing=[np.nan, 0, 0])
    encoded = prep.transform(incoming)
    np.testing.assert_array_equal(encoded.to_numpy(), [[1, 1], [0, 0], [0, 0]])
    assert pd.isna(train.deck.iloc[1])
