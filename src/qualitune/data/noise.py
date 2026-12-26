"""Likely label errors, from out-of-fold predictions on training data only."""

import numpy as np
import polars as pl
from cleanlab.multilabel_classification.filter import find_label_issues
from sklearn.model_selection import KFold

from qualitune.baselines import tfidf
from qualitune.eval.classification import indicator


def flag_issues(train: pl.DataFrame, folds: int = 3, seed: int = 13) -> pl.DataFrame:
    """Add `label_issue` to a labelled training sample."""
    text, truth = (
        np.array(train["text"].to_list(), dtype=object),
        indicator(train["labels"].to_list()),
    )
    prob = np.zeros(truth.shape, dtype=np.float64)
    for fit, held in KFold(folds, shuffle=True, random_state=seed).split(text):
        prob[held] = tfidf.fit(text[fit], truth[fit], seed).predict_proba(text[held])
    labels = [np.flatnonzero(row).tolist() for row in truth]
    issues = np.asarray(find_label_issues(labels=labels, pred_probs=prob, n_jobs=1), dtype=bool)
    return train.with_columns(pl.Series("label_issue", issues))
