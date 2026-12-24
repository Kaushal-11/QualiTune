"""Percentile bootstrap intervals and a paired bootstrap test."""

from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt

Float = npt.NDArray[np.float64]


def _indices(n: int, reps: int, seed: int) -> npt.NDArray[np.int64]:
    return np.random.default_rng(seed).integers(0, n, size=(reps, n))


def mean_ci(values: Float, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean with its 95% interval."""
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.array([values[rng.integers(0, n, n)].mean() for _ in range(reps)])
    low, high = np.quantile(means, [0.025, 0.975])
    return float(values.mean()), float(low), float(high)


def statistic_ci(
    stat: Callable[[npt.NDArray[np.int64]], float], n: int, reps: int = 500, seed: int = 0
) -> tuple[float, float, float]:
    """Interval for any statistic of row indices, such as F1."""
    draws = [stat(row) for row in _indices(n, reps, seed)]
    low, high = np.quantile(draws, [0.025, 0.975])
    return stat(np.arange(n)), float(low), float(high)


def paired_test(a: Float, b: Float, reps: int = 5000, seed: int = 0) -> dict[str, Any]:
    """Mean of b - a over the same queries, 95% interval and two-sided p-value."""
    diff = b - a
    rng = np.random.default_rng(seed)
    n = len(diff)
    means = np.array([diff[rng.integers(0, n, n)].mean() for _ in range(reps)])
    low, high = np.quantile(means, [0.025, 0.975])
    tail = min((means <= 0).mean(), (means >= 0).mean())
    return {
        "difference": float(diff.mean()),
        "low": float(low),
        "high": float(high),
        "p": float(min(1.0, max(2 * tail, 1 / reps))),
    }
