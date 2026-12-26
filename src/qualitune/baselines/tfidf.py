"""TF-IDF + logistic regression for multi-label component classification."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
from joblib import parallel_config
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline, make_pipeline

from qualitune.eval.classification import indicator, score


class SortedTfidf(TfidfVectorizer):  # type: ignore[misc]
    """TF-IDF with canonical rows, so parallel fits never modify the shared matrix."""

    def fit_transform(self, raw_documents: Any, y: Any = None) -> Any:
        x = super().fit_transform(raw_documents, y)
        x.sum_duplicates()
        return x


def fit(train_text: Sequence[str], truth: npt.NDArray[np.bool_], seed: int = 13) -> Pipeline:
    with parallel_config(backend="threading"):  # liblinear releases the GIL
        return build(seed).fit(list(train_text), truth)


def build(seed: int = 13) -> Pipeline:
    return make_pipeline(
        SortedTfidf(
            ngram_range=(1, 2), min_df=5, max_features=100_000, sublinear_tf=True, dtype=np.float32
        ),
        OneVsRestClassifier(
            LogisticRegression(solver="liblinear", C=3.0, random_state=seed), n_jobs=4
        ),
    )


def evaluate(
    train: pl.DataFrame, evaluation: pl.DataFrame, threshold: float | None
) -> dict[str, Any]:
    """Fit on `train`. With no threshold given, tune it on `evaluation` (validation only)."""
    model = fit(train["text"].to_list(), indicator(train["labels"].to_list()))
    prob = np.asarray(model.predict_proba(evaluation["text"].to_list()), dtype=np.float64)
    truth = indicator(evaluation["labels"].to_list())
    return {"n_train": train.height, **score(truth, prob, threshold)}
