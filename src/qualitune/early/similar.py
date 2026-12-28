"""Growth in complaints that describe the same fault, found with sentence vectors.

python -m qualitune.early.similar --vectors <folder> --name untuned

The neighbours of a complaint are the complaints about the same model and component with a similar
text. A cell scores as high as its fastest growing neighbourhood, so a small new fault could stand
out in a component that gets many complaints anyway. On 2018-2022 this did not beat plain counts.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.early import backtest, trend, vectors
from qualitune.early.trend import BEFORE, CELL, RECENT, Counts, Float
from qualitune.eval.record import git_hash

SPAN = RECENT + BEFORE - 1  # the oldest month that can matter, seen from a complaint
Vectors = npt.NDArray[np.float32]
Groups = list[tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]]


def by_cell(events: pl.DataFrame) -> Groups:
    """Rows and months of the complaints in each cell, oldest first."""
    rows = events.with_row_index("row").sort("month", "row")
    groups = rows.group_by(CELL, maintain_order=True).agg("row", "month")
    return [
        (np.array(r, dtype=np.int64), np.array(m, dtype=np.int64))
        for r, m in groups.select("row", "month").iter_rows()
    ]


def cutoffs(vec: Vectors, groups: Groups, quantiles: list[float], pairs: int = 200_000) -> Float:
    """Similarities that only the given share of random pairs from one cell stays under.

    This puts models with different similarity scales on the same footing.
    """
    rng = np.random.default_rng(13)
    size = np.array([len(r) for r, _ in groups], dtype=float)
    chosen = rng.choice(len(groups), pairs, p=size / size.sum())
    a, b = rng.random(pairs), rng.random(pairs)
    left = np.array([groups[g][0][int(x * size[g])] for g, x in zip(chosen, a, strict=True)])
    right = np.array([groups[g][0][int(x * size[g])] for g, x in zip(chosen, b, strict=True)])
    differ = left != right
    sims = np.einsum("ij,ij->i", vec[left[differ]], vec[right[differ]])
    return np.quantile(sims.astype(np.float64), quantiles)


def neighbours(vec: Vectors, groups: Groups, limits: Float) -> npt.NDArray[np.int32]:
    """Similar complaints per limit, complaint and month. Shape: limits x complaints x (SPAN + 3).

    The last axis runs from SPAN months before the complaint to two months after it. A complaint
    counts itself.
    """
    width = SPAN + RECENT
    out = np.zeros((len(limits), len(vec), width), dtype=np.int32)
    for rows, months in groups:
        mine = vec[rows]
        for month in np.unique(months):
            start, end = np.searchsorted(months, [month, month + 1])
            first, last = np.searchsorted(months, [month - SPAN, month + RECENT])
            offset = months[first:last] - (month - SPAN)
            starts = np.unique(offset, return_index=True)
            for at in range(start, end, 2000):
                part = slice(at, min(at + 2000, end))
                sims = mine[part] @ mine[first:last].T
                for k, limit in enumerate(limits):
                    hits = np.add.reduceat((sims >= limit).astype(np.int32), starts[1], axis=1)
                    out[k][np.ix_(rows[part], starts[0])] = hits
    return out


def growth(near: npt.NDArray[np.int32], events: pl.DataFrame, counts: Counts) -> Float:
    """Per cell and month, the largest growth among the neighbourhoods of its recent complaints.

    `near` is one limit of `neighbours`. For a month, only its columns up to that month are used.
    """
    cell = events.join(counts.cells, on=CELL, maintain_order="left")["cell"].to_numpy()
    month = events["month"].to_numpy()
    recent_all = trend.window(counts.n, RECENT).sum(0)
    before_all = trend.window(counts.n, BEFORE, RECENT).sum(0)
    scale = recent_all / np.maximum(before_all, 1)
    seen = np.concatenate([np.zeros((len(near), 1)), near.cumsum(1)], axis=1)
    out = np.zeros(counts.n.shape)
    for later in range(RECENT):  # the complaint is this many months old
        end = SPAN + later + 1
        recent = seen[:, end] - seen[:, end - RECENT]
        before = seen[:, end - RECENT] - seen[:, end - RECENT - BEFORE]
        now = month + later
        ok = (now < counts.n.shape[1]) & (now >= SPAN)
        expected = before[ok] * scale[now[ok]]
        score = 2 * (np.sqrt(recent[ok] + 3 / 8) - np.sqrt(expected + 3 / 8))
        np.maximum.at(out, (cell[ok], now[ok]), score)
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--vectors", type=Path, required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--save", type=Path)
    args = p.parse_args()
    first, last = map(backtest.month_of, backtest.PERIODS["tune"])
    # Nothing after 2022 is read, apart from the recalls of 2023 that settle the last alarms.
    events = trend.events(pl.read_parquet(args.data / "complaints_full.parquet"))
    events = events.filter(pl.col("month") <= last)
    counts = trend.count(events, last + 1)
    recalls = pl.read_parquet(args.data / "recalls.parquet").filter(
        pl.col("report_date").dt.year() <= 2023
    )
    outcomes = backtest.Outcomes(events, counts, recalls)
    recent, plain = trend.window(counts.n, RECENT), trend.growth(counts.n)
    vec = vectors.load(args.vectors, args.name, events["odi_no"].to_list())
    groups, quantiles = by_cell(events), [0.9, 0.95, 0.98, 0.99]
    near = neighbours(vec, groups, cutoffs(vec, groups, quantiles))
    scores = {"counts": plain}
    for q, n in zip(quantiles, near, strict=True):
        scores[f"text_{q}"] = growth(n, events, counts)
        scores[f"mean_of_both_{q}"] = (scores[f"text_{q}"] + plain) / 2
    rows = []
    for budget in (5, 10, 20):
        for name, s in scores.items():
            limit = trend.threshold_for(s, recent, budget, first, last)
            found = trend.alarms(s, recent, limit, first, last)
            result = backtest.evaluate(outcomes, found, first, last)
            rows.append({"score": name, "budget": budget} | result)
            print(json.dumps(rows[-1]), flush=True)
    if args.save:
        saved = {"vectors": args.name, "period": "tune", "git": git_hash(), "rows": rows}
        args.save.write_text(json.dumps(saved, indent=2) + "\n")


if __name__ == "__main__":
    main()
