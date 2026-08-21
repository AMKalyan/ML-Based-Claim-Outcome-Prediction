from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    ENGINEERED_NUMERIC_FEATURES,
    NUMERIC_FEATURES,
    POSITIVE_CLASS,
)


class DenialRateEncoder(BaseEstimator, TransformerMixin):
    """Adds `<column>_denial_rate`: the share of that category's claims that were denied.

    Smoothed as (denied + k * global_rate) / (total + k) so a payer seen twice in
    training does not get an extreme 0.0 or 1.0. Unseen categories fall back to
    the global rate, which is what the API needs for a new payer.
    """

    def __init__(self, columns: list[str], positive_class: str = POSITIVE_CLASS, smoothing: float = 10.0):
        self.columns = columns
        self.positive_class = positive_class
        self.smoothing = smoothing

    def fit(self, X: pd.DataFrame, y=None):
        if y is None:
            raise ValueError("DenialRateEncoder needs the target y to compute denial rates.")
        # y is the training labels only, which is what keeps this leakage-free.
        is_positive = (pd.Series(np.asarray(y), index=X.index) == self.positive_class).astype(float)

        self.global_rate_ = float(is_positive.mean())
        self.rates_ = {}
        for column in self.columns:
            grouped = is_positive.groupby(X[column])
            counts, positives = grouped.count(), grouped.sum()
            smoothed = (positives + self.smoothing * self.global_rate_) / (counts + self.smoothing)
            self.rates_[column] = smoothed.to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for column in self.columns:
            X[f"{column}_denial_rate"] = (
                X[column].map(self.rates_[column]).astype(float).fillna(self.global_rate_)
            )
        return X


class CptAmountRatio(BaseEstimator, TransformerMixin):
    """Adds `billed_vs_cpt_median`: how unusual this bill is for this procedure.

    A $600 bill is normal for CPT 20610 and very high for 93000, so the raw
    amount on its own is hard to interpret.
    """

    def __init__(self, amount_column: str = "billed_amount", group_column: str = "cpt_code"):
        self.amount_column = amount_column
        self.group_column = group_column

    def fit(self, X: pd.DataFrame, y=None):
        self.global_median_ = float(X[self.amount_column].median())
        self.medians_ = X.groupby(self.group_column)[self.amount_column].median().to_dict()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        reference = X[self.group_column].map(self.medians_).astype(float).fillna(self.global_median_)
        reference = reference.replace(0.0, self.global_median_)
        X["billed_vs_cpt_median"] = X[self.amount_column].astype(float) / reference
        return X


class DerivedColumns(BaseEstimator, TransformerMixin):
    """Adds log_billed_amount. Deterministic, so there is nothing to fit."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["log_billed_amount"] = np.log1p(X["billed_amount"].astype(float))
        return X


def build_preprocessor() -> ColumnTransformer:
    """One-hot the categoricals, scale the numerics, drop anything else."""
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                # A live request can name a payer that was not in the training
                # data; "ignore" encodes it as zeros instead of raising.
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", StandardScaler(), NUMERIC_FEATURES + ENGINEERED_NUMERIC_FEATURES),
        ],
        remainder="drop",
    )


def build_pipeline(model) -> Pipeline:
    """Feature engineering, preprocessing and the classifier as one fitted object."""
    return Pipeline(
        steps=[
            ("denial_rates", DenialRateEncoder(columns=["payer", "provider"])),
            ("cpt_ratio", CptAmountRatio()),
            ("derived", DerivedColumns()),
            ("preprocess", build_preprocessor()),
            ("model", model),
        ]
    )
