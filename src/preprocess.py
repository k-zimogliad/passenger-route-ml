"""Leakage-safe preprocessing for passenger classification data."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.constants import ALL_FEATURES, CAT_FEATURES, NUM_FEATURES


class Preprocessor:
    """Fit preprocessing statistics on training rows and reuse them later."""

    def __init__(self, features=None):
        self.features = list(ALL_FEATURES if features is None else features)
        if not self.features or len(set(self.features)) != len(self.features):
            raise ValueError("Expected distinct, non-empty features")
        invalid = set(self.features) - set(ALL_FEATURES)
        if invalid:
            raise ValueError(f"Unsupported model features: {sorted(invalid)}")
        self.numeric_features = [name for name in NUM_FEATURES if name in self.features]
        self.categorical_features = [name for name in CAT_FEATURES if name in self.features]

    def _inputs(self, df):
        data = df.loc[:, self.features].copy()
        for name in self.categorical_features:
            values = data[name].astype(object)
            data[name] = values.where(values.notna(), float("nan"))
        return data

    def fit(self, df):
        if df[self.features].isna().all().any():
            raise ValueError("Cannot impute an entirely missing training feature")
        numeric = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        categorical = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers = []
        if self.numeric_features:
            transformers.append(("numeric", numeric, self.numeric_features))
        if self.categorical_features:
            transformers.append(("categorical", categorical, self.categorical_features))
        self.transformer_ = ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)
        self.transformer_.fit(self._inputs(df))
        self.feature_names_out_ = self.transformer_.get_feature_names_out()
        self.medians_ = ({name: float(value) for name, value in zip(
            self.numeric_features,
            self.transformer_.named_transformers_["numeric"].named_steps["imputer"].statistics_,
        )} if self.numeric_features else {})
        return self

    def transform(self, df):
        check_is_fitted(self, "transformer_")
        return pd.DataFrame(self.transformer_.transform(self._inputs(df)),
                            columns=self.feature_names_out_, index=df.index)
