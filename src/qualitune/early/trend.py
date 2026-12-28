"""Monthly complaint counts per vehicle model and component, and scores for unusual growth.

A score for a month uses only complaints received up to the end of that month.
"""

from dataclasses import dataclass
from datetime import date

import numpy as np
import numpy.typing as npt
import polars as pl

Float = npt.NDArray[np.float64]
CELL = ["make", "model", "label"]
RECENT, BEFORE = 3, 12  # months compared: the last 3 with the 12 before them


def month_index(column: str) -> pl.Expr:
    """Months since January 2015."""
    c = pl.col(column)
    return (c.dt.year().cast(pl.Int64) - 2015) * 12 + c.dt.month().cast(pl.Int64) - 1


def month_end(month: int) -> date:
    """First day after the month: the day its alarms are raised."""
    return date(2015 + (month + 1) // 12, (month + 1) % 12 + 1, 1)


def events(complaints: pl.DataFrame) -> pl.DataFrame:
    """One row per complaint and component.

    Left out: copies, recall notices, and complaints that quote a recall, because they follow a
    known defect instead of announcing a new one.
    """
    new = complaints.filter(
        pl.col("duplicate_of").is_null()
        & ~pl.col("recall_notice")
        & (pl.col("cited_campaigns").list.len() == 0)
        & pl.col("model").is_not_null()
    )
    rows = new.select("odi_no", "make", "model", "model_year", "received_date", label="labels")
    return (
        rows.explode("label")
        .drop_nulls("label")
        .with_columns(month=month_index("received_date"))
        .sort("received_date", "odi_no", "label")
    )


@dataclass
class Counts:
    """Complaints per cell (row) and month (column)."""

    cells: pl.DataFrame
    n: Float


def count(rows: pl.DataFrame, months: int) -> Counts:
    cells = rows.select(CELL).unique().sort(CELL).with_row_index("cell")
    long = rows.join(cells, on=CELL).group_by("cell", "month").len()
    n = np.zeros((cells.height, months))
    n[long["cell"].to_numpy(), long["month"].to_numpy()] = long["len"].to_numpy()
    return Counts(cells, n)


def window(n: Float, length: int, lag: int = 0) -> Float:
    """Sum over the `length` months that end `lag` months ago. Months before the data count as 0."""
    total = np.concatenate([np.zeros((len(n), 1)), n.cumsum(1)], axis=1)
    end = np.arange(1, n.shape[1] + 1) - lag
    out: Float = total[:, np.maximum(end, 0)] - total[:, np.maximum(end - length, 0)]
    return out


def growth(n: Float) -> Float:
    """Recent complaints against those expected from the year before, in standard deviations.

    The expectation follows the overall number of complaints, so that a busy season or a change in
    reporting does not raise alarms everywhere. Counts are square-root transformed, which gives a
    Poisson count about the same spread at every size.
    """
    recent, before = window(n, RECENT), window(n, BEFORE, RECENT)
    scale = recent.sum(0) / np.maximum(before.sum(0), 1)
    expected = before * scale
    return np.asarray(2 * (np.sqrt(recent + 3 / 8) - np.sqrt(expected + 3 / 8)))


def volume(n: Float) -> Float:
    """The naive rule: the cells with the most recent complaints."""
    return window(n, RECENT)


SCORES = {"growth": growth, "volume": volume}


def alarms(score: Float, recent: Float, threshold: float, first: int, last: int,
           min_recent: int = 5, quiet: int = 12) -> list[tuple[int, int]]:  # fmt: skip
    """(cell, month) where the score reaches the threshold. A cell then stays quiet for a year.

    Alarms before `first` are not returned but do keep their cell quiet, as in daily use.
    """
    out = []
    hit = (score >= threshold) & (recent >= min_recent)
    for cell in np.flatnonzero(hit[:, : last + 1].any(1)):
        free = 0
        for month in map(int, np.flatnonzero(hit[cell, : last + 1])):
            if month >= max(free, RECENT + BEFORE - 1):
                free = month + quiet
                if month >= first:
                    out.append((int(cell), month))
    return out


def threshold_for(score: Float, recent: Float, per_month: float, first: int, last: int) -> float:
    """The threshold that gives about `per_month` alarms a month, found by bisection."""
    values = np.unique(score[:, first : last + 1][recent[:, first : last + 1] >= 5])
    low, high = 0, len(values) - 1
    while low < high:
        mid = (low + high) // 2
        found = len(alarms(score, recent, float(values[mid]), first, last))
        if found > per_month * (last - first + 1):
            low = mid + 1
        else:
            high = mid
    return float(values[low])
