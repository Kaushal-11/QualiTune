"""Do alarms come before recalls more often than luck would give?

python -m qualitune.early.backtest                 # 2018-2022, to choose the method
python -m qualitune.early.backtest --period test   # 2024 onwards, once, with those thresholds

An alarm is right when, within a year after it, a recall is issued for the same model and
component that covers the model years of at least half of the alarm's complaints. An alarm for a
defect that was recalled in the year before is dropped, because that is known on the day.
The second target also accepts a federal investigation that is opened within the year.
"""

import argparse
import json
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.data.taxonomy import add_labels
from qualitune.early import trend
from qualitune.early.trend import CELL, Float
from qualitune.embed.fuse import same_name
from qualitune.eval.record import git_hash

HORIZON = 365  # days
VISIBLE = 5  # complaints in the year before a recall that make it possible to see it coming
Bool = npt.NDArray[np.bool_]
Alarm = tuple[int, int]
# Alarm months, first and last. The outcomes of `tune` end in 2023, before the test period.
PERIODS = {"tune": ("2018-01", "2022-12"), "test": ("2024-01", "2025-11")}


def month_of(text: str) -> int:
    year, month = map(int, text.split("-"))
    return (year - 2015) * 12 + month - 1


def recalls_by_cell(cells: pl.DataFrame, recalls: pl.DataFrame) -> pl.DataFrame:
    """Every cell with the recalls of its component and model.

    A longer or shorter model name counts only when no recall uses the owner's name: PACIFICA for
    PACIFICA PLUG-IN HYBRID, but never BRONCO SPORT for BRONCO.

    Columns: cell, campaign, report_date, years.
    """
    listed = (
        recalls.select("campaign", "report_date", "vehicles", label="labels")
        .explode("vehicles")
        .unnest("vehicles")
        .explode("label")
        .drop_nulls(["label", "model"])
    )
    ours = cells.select("make", "model").unique().sort("make", "model")
    theirs = listed.select("make", recall_model="model").unique()
    names = ours.join(theirs, on="make").sort("make", "model", "recall_model")
    plain = [pl.col(c).str.replace_all(r"\W", "") for c in ("model", "recall_model")]
    names = names.with_columns(exact=plain[0] == plain[1])
    names = names.filter(pl.col("exact") | ~pl.col("exact").any().over("make", "model"))
    same = [same_name(a, b) for a, b in names.select("model", "recall_model").iter_rows()]
    return (
        cells.join(
            names.filter(pl.Series(same, dtype=pl.Boolean)).drop("exact"), on=["make", "model"]
        )
        .join(listed.rename({"model": "recall_model"}), on=["make", "recall_model", "label"])
        .group_by("cell", "campaign", "report_date")
        .agg(pl.col("model_year").unique().sort().alias("years"))
        .sort("cell", "report_date", "campaign")
    )


class Outcomes:
    """For every cell and month: was a matching recall issued in the year before or after?"""

    def __init__(self, rows: pl.DataFrame, counts: trend.Counts, recalls: pl.DataFrame) -> None:
        self.pairs = recalls_by_cell(counts.cells, recalls).with_row_index("pair")
        months = counts.n.shape[1]
        covered = (
            rows.join(counts.cells, on=CELL)
            .select("cell", "month", "model_year")
            .join(self.pairs.select("pair", "cell", "years"), on="cell")
            .filter(pl.col("model_year").is_in(pl.col("years")))
            .group_by("pair", "month")
            .len()
        )
        n = np.zeros((self.pairs.height, months))
        n[covered["pair"].to_numpy(), covered["month"].to_numpy()] = covered["len"].to_numpy()
        self.cells = counts.cells
        self.cell = self.pairs["cell"].to_numpy()
        self.campaign = self.pairs["campaign"].to_numpy()
        self.recent = trend.window(counts.n, trend.RECENT)
        self.year_before = trend.window(n, 12)
        share = trend.window(n, trend.RECENT) / np.maximum(self.recent[self.cell], 1)
        days = np.array([trend.month_end(m) for m in range(months)], dtype="datetime64[D]")
        report = self.pairs["report_date"].to_numpy().astype("datetime64[D]")
        self.lead = (report[:, None] - days[None, :]).astype(np.int64)  # days from alarm to recall
        self.match: Bool = (share >= 0.5) & (self.lead > 0) & (self.lead <= HORIZON)
        old = (share >= 0.5) & (self.lead <= 0) & (self.lead > -HORIZON)
        self.right: Bool = np.zeros(counts.n.shape, dtype=bool)
        self.known: Bool = np.zeros(counts.n.shape, dtype=bool)
        np.logical_or.at(self.right, self.cell, self.match)
        np.logical_or.at(self.known, self.cell, old)

    def visible(self, first: int, last: int) -> set[str]:
        """Recalls issued from a year after `first` until `last`, with enough earlier complaints.

        All alarms that could have come before them lie in the period.
        """
        out = set()
        for pair, (campaign, day) in enumerate(
            self.pairs.select("campaign", "report_date").iter_rows()
        ):
            if not trend.month_end(first) + timedelta(HORIZON) <= day <= trend.month_end(last):
                continue
            month = (day.year - 2015) * 12 + day.month - 2  # the last full month before it
            if self.year_before[pair, month] >= VISIBLE:
                out.add(campaign)
        return out

    def leads(self, found: list[Alarm]) -> dict[str, int]:
        """Recalls that an alarm came before, with the days between the first one and the recall."""
        out: dict[str, int] = {}
        by_cell: dict[int, list[int]] = {}
        for cell, month in found:
            by_cell.setdefault(cell, []).append(month)
        for pair, cell in enumerate(self.cell):
            for month in by_cell.get(int(cell), []):
                if self.match[pair, month]:
                    name = str(self.campaign[pair])
                    out[name] = max(out.get(name, 0), int(self.lead[pair, month]))
        return out

    def luck(self, found: list[Alarm], first: int, last: int) -> Float:
        """Per alarm, how often random cell-months with as many recent complaints are right."""
        size = np.floor(2 * np.log2(np.maximum(self.recent, 1))).astype(int)
        inside = np.zeros(self.recent.shape, dtype=bool)
        inside[:, first : last + 1] = True
        inside &= (self.recent >= VISIBLE) & ~self.known
        rates = {s: self.right[inside & (size == s)].mean() for s in np.unique(size[inside])}
        return np.array([rates[size[a]] for a in found], dtype=np.float64)


def interval(values: Float, cells: npt.NDArray[np.int64], reps: int = 2000) -> list[float]:
    """95% interval of the mean over alarms. Whole cells are drawn, as their alarms repeat."""
    names, which = np.unique(cells, return_inverse=True)
    good = np.bincount(which, values)
    total = np.bincount(which)
    draw = np.random.default_rng(0).integers(0, len(names), (reps, len(names)))
    low, high = np.quantile(good[draw].sum(1) / total[draw].sum(1), [0.025, 0.975])
    return [round(float(low), 4), round(float(high), 4)]


def strict(outcomes: Outcomes, new: list[Alarm], first: int, last: int) -> dict[str, Any]:
    """Two checks for defects that hit several models of one maker at the same time.

    The first draws whole maker-component groups for the interval. The second also credits every
    recall only once: later alarms for a recall that already had one are left out. It is severe,
    because repeated wrong alarms stay in.
    """
    group = outcomes.cells.select(pl.concat_str("make", "label", separator="|").rank("dense"))
    group_of = group.to_series().to_numpy().astype(np.int64)

    def gain(chosen: list[Alarm]) -> tuple[Float, list[float]]:
        right = np.array([outcomes.right[a] for a in chosen], dtype=np.float64)
        diff = right - outcomes.luck(chosen, first, last)
        return diff, interval(diff, np.array([group_of[c] for c, _ in chosen]))

    credited: set[str] = set()
    once = []
    for alarm in sorted(new, key=lambda a: (a[1], a[0])):
        pairs = np.flatnonzero(outcomes.cell == alarm[0])
        names = {str(outcomes.campaign[p]) for p in pairs if outcomes.match[p, alarm[1]]}
        if not names & credited:
            credited |= names
            once.append(alarm)
    diff, wide = gain(once)
    return {
        "gain_ci_by_maker_and_component": gain(new)[1],
        "once_per_recall": {
            "alarms": len(once),
            "right": int(sum(outcomes.right[a] for a in once)),
            "gain_over_luck": round(float(diff.mean()), 4),
            "gain_over_luck_ci": wide,
        },
    }


def evaluate(outcomes: Outcomes, found: list[Alarm], first: int, last: int) -> dict[str, Any]:
    new = [a for a in found if not outcomes.known[a]]
    right = np.array([outcomes.right[a] for a in new], dtype=np.float64)
    luck, cells = outcomes.luck(new, first, last), np.array([c for c, _ in new])
    leads, visible = outcomes.leads(new), outcomes.visible(first, last)
    seen = [leads[c] for c in visible if c in leads]
    return {
        "alarms": len(new),
        "right": int(right.sum()),
        "alarms_per_month": round(len(new) / (last - first + 1), 2),
        "already_recalled": len(found) - len(new),
        "precision": round(float(right.mean()), 4),
        "precision_ci": interval(right, cells),
        "precision_by_luck": round(float(luck.mean()), 4),
        "gain_over_luck": round(float((right - luck).mean()), 4),
        "gain_over_luck_ci": interval(right - luck, cells),
        "visible_recalls": len(visible),
        "recalls_warned": round(len(seen) / max(1, len(visible)), 4),
        "median_lead_days": float(np.median(seen)) if seen else None,
        **strict(outcomes, new, first, last),
    }


def openings(investigations: pl.DataFrame) -> pl.DataFrame:
    """Investigations in the shape of recalls. EA is left out: it continues an earlier one."""
    first = investigations.filter(
        pl.col("action_no").str.slice(0, 2).is_in(["PE", "DP", "RQ"])
        & pl.col("open_date").is_not_null()
    )
    return add_labels(
        first.group_by("action_no", maintain_order=True).agg(
            pl.col("open_date").min(),
            pl.struct("make", "model", "model_year").unique(maintain_order=True).alias("vehicles"),
            pl.col("component").drop_nulls().unique().sort().alias("components"),
        )
    ).select("vehicles", "labels", campaign="action_no", report_date="open_date")


def prepare(data: Path) -> tuple[trend.Counts, dict[str, Outcomes]]:
    """Counts, and the outcomes for both targets."""
    complaints = pl.read_parquet(data / "complaints_full.parquet")
    rows = trend.events(complaints)
    counts = trend.count(rows, int(rows["month"].max()) + 1)  # type: ignore[arg-type]
    recalls = pl.read_parquet(data / "recalls.parquet")
    recalls = recalls.select("vehicles", "labels", "campaign", "report_date")
    probes = openings(pl.read_parquet(data / "investigations.parquet"))
    return counts, {
        "recall": Outcomes(rows, counts, recalls),
        "recall_or_investigation": Outcomes(rows, counts, pl.concat([recalls, probes])),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--period", choices=list(PERIODS), default="tune")
    p.add_argument("--save", type=Path)
    p.add_argument("--budgets", type=float, nargs="+", default=[5, 10, 20, 40])
    args = p.parse_args()
    counts, outcomes = prepare(args.data)
    tune, period = (tuple(map(month_of, PERIODS[k])) for k in ("tune", args.period))
    rows = []
    recent = trend.window(counts.n, trend.RECENT)
    for budget in args.budgets:
        for name, score in trend.SCORES.items():
            s = score(counts.n)
            limit = trend.threshold_for(s, recent, budget, *tune)
            found = trend.alarms(s, recent, limit, *period)
            for target, truth in outcomes.items():
                out = {"score": name, "budget": budget, "threshold": round(limit, 3)}
                out |= {"target": target} | evaluate(truth, found, *period)
                rows.append(out)
                print(json.dumps(out), flush=True)
    if args.save:
        saved = {"period": args.period, "months": PERIODS[args.period], "git": git_hash()}
        args.save.write_text(json.dumps(saved | {"rows": rows}, indent=2) + "\n")


if __name__ == "__main__":
    main()
