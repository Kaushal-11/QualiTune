"""Classification, retrieval and calibration metrics. All inputs are plain numpy arrays."""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

Bool = npt.NDArray[np.bool_]
Float = npt.NDArray[np.float64]


def f1_scores(truth: Bool, pred: Bool) -> tuple[float, float, Float]:
    """Micro F1, macro F1 and per-class F1 for (examples, classes) indicator matrices."""
    tp = (truth & pred).sum(axis=0).astype(np.float64)
    denom = (truth.sum(axis=0) + pred.sum(axis=0)).astype(np.float64)
    per_class = np.divide(2 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    total = denom.sum()
    return float(2 * tp.sum() / total) if total else 0.0, float(per_class.mean()), per_class


def best_threshold(truth: Bool, prob: Float) -> float:
    """Single probability threshold with the best micro F1. Use validation data only."""
    grid = np.round(np.arange(0.05, 0.95, 0.025), 3)
    return float(max(grid, key=lambda t: f1_scores(truth, prob >= t)[0]))


def ece(confidence: Float, correct: Bool, bins: int = 15) -> float:
    """Expected calibration error with equal-width bins."""
    index = np.minimum((confidence * bins).astype(int), bins - 1)
    gaps = [
        abs(confidence[index == b].mean() - correct[index == b].mean()) * (index == b).mean()
        for b in np.unique(index)
    ]
    return float(sum(gaps))


def rank_of_first(ranked: Sequence[Sequence[str]], relevant: Sequence[set[str]]) -> Float:
    """1-based rank of the first relevant document per query, inf when absent."""
    return np.array(
        [
            next((i for i, d in enumerate(docs, 1) if d in rel), np.inf)
            for docs, rel in zip(ranked, relevant, strict=True)
        ],
        dtype=np.float64,
    )


def ndcg(ranked: Sequence[Sequence[str]], relevant: Sequence[set[str]], k: int = 10) -> Float:
    """Per-query nDCG@k with binary relevance."""
    discount = 1 / np.log2(np.arange(2, k + 2))
    out = []
    for docs, rel in zip(ranked, relevant, strict=True):
        hits = np.array([d in rel for d in docs[:k]], dtype=np.float64)
        ideal = discount[: min(len(rel), k)].sum()
        out.append(float((hits * discount[: len(hits)]).sum() / ideal) if ideal else 0.0)
    return np.array(out, dtype=np.float64)


def retrieval_scores(
    ranked: Sequence[Sequence[str]], relevant: Sequence[set[str]]
) -> dict[str, Float]:
    """Per-query scores, so that callers can bootstrap them."""
    first = rank_of_first(ranked, relevant)

    def recall(k: int) -> Float:
        found = [
            len(set(d[:k]) & r) / len(r) if r else 0.0
            for d, r in zip(ranked, relevant, strict=True)
        ]
        return np.array(found, dtype=np.float64)

    return {
        "recall@5": recall(5),
        "recall@10": recall(10),
        "ndcg@10": ndcg(ranked, relevant),
        "mrr@10": np.where(first <= 10, 1 / first, 0.0),
    }
