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

from qualitune.data.taxonomy import classes
from qualitune.eval import bootstrap, metrics


def indicator(labels: Sequence[Sequence[str]]) -> npt.NDArray[np.bool_]:
    names = classes()
    return np.array([[c in row for c in names] for row in labels], dtype=np.bool_)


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
    t = metrics.best_threshold(truth, prob) if threshold is None else threshold
    pred = prob >= t
    micro, macro, per_class = metrics.f1_scores(truth, pred)
    ci = bootstrap.statistic_ci(lambda i: metrics.f1_scores(truth[i], pred[i])[0], len(truth), 300)
    return {
        "n_train": train.height,
        "n_eval": evaluation.height,
        "threshold": t,
        "micro_f1": micro,
        "micro_f1_ci": ci[1:],
        "macro_f1": macro,
        "ece_predicted_labels": metrics.ece(prob[pred], truth[pred]),
        "per_class_f1": dict(zip(classes(), per_class.round(4).tolist(), strict=True)),
    }
