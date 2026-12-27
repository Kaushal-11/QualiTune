"""Scores for multi-label component classification, shared by every classifier."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.data.taxonomy import classes
from qualitune.eval import bootstrap, metrics


def indicator(labels: Sequence[Sequence[str]]) -> npt.NDArray[np.bool_]:
    names = classes()
    return np.array([[c in row for c in names] for row in labels], dtype=np.bool_)


def score(
    truth: metrics.Bool, prob: metrics.Float, threshold: float | None = None
) -> dict[str, Any]:
    """F1 and calibration. With no threshold given, tune it on this data (validation only)."""
    t = metrics.best_threshold(truth, prob) if threshold is None else threshold
    pred = prob >= t
    micro, macro, per_class = metrics.f1_scores(truth, pred)
    ci = bootstrap.statistic_ci(lambda i: metrics.f1_scores(truth[i], pred[i])[0], len(truth), 300)
    return {
        "n_eval": len(truth),
        "threshold": t,
        "micro_f1": micro,
        "micro_f1_ci": ci[1:],
        "macro_f1": macro,
        "ece_predicted_labels": metrics.ece(prob[pred], truth[pred]),
        "per_class_f1": dict(zip(classes(), per_class.round(4).tolist(), strict=True)),
    }


def counts(
    ids: pl.DataFrame, truth: metrics.Bool, prob: metrics.Float, threshold: float
) -> pl.DataFrame:
    """Counts per complaint, enough to bootstrap F1 and compare two runs. Holds no text."""
    pred = prob >= threshold
    return ids.select("odi_no").with_columns(
        hits=(truth & pred).sum(1), predicted=pred.sum(1), actual=truth.sum(1)
    )
