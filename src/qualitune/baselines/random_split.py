"""How much would a random split flatter the scores? TF-IDF, a few minutes on a CPU.

python -m qualitune.baselines.random_split     # writes results/runs/random_split.json

Two models with the same settings and nearly the same number of training complaints: one learns
from the years up to 2022, the other from a random draw of all years. Each takes its threshold
from its own validation part.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from qualitune.baselines import tfidf
from qualitune.eval import metrics
from qualitune.eval.classification import counts, indicator
from qualitune.eval.final import gain
from qualitune.eval.record import save_run
from qualitune.lora.train import draw


def run(df: pl.DataFrame) -> dict[str, Any]:
    def one(split: str) -> tuple[pl.DataFrame, dict[str, Any]]:
        data = df.with_columns(pl.col(split).alias("split"))
        parts = {p: draw(data, p, None) for p in ("train", "val", "test")}
        model = tfidf.fit(
            parts["train"]["text"].to_list(), indicator(parts["train"]["labels"].to_list())
        )
        prob = {
            p: np.asarray(model.predict_proba(parts[p]["text"].to_list()), dtype=np.float64)
            for p in ("val", "test")
        }
        truth = {p: indicator(parts[p]["labels"].to_list()) for p in prob}
        threshold = metrics.best_threshold(truth["val"], prob["val"])
        micro, macro, _ = metrics.f1_scores(truth["test"], prob["test"] >= threshold)
        info = {
            "n_train": parts["train"].height,
            "n_test": parts["test"].height,
            "threshold": threshold,
            "micro_f1": micro,
            "macro_f1": macro,
        }
        return counts(parts["test"], truth["test"], prob["test"], threshold), info

    with ThreadPoolExecutor(2) as pool:
        (by_time, a), (at_random, b) = pool.map(one, ("split", "split_random"))
    both = by_time.join(at_random, on="odi_no", suffix="_r", validate="1:1").sort("odi_no")
    names = ("hits", "predicted", "actual")
    x = both.select(names).to_numpy().astype(np.int64)
    y = both.select(f"{n}_r" for n in names).to_numpy().astype(np.int64)
    # Complaints from 2024 onwards that are in both test sets: neither model has seen them.
    return {
        "by_time": a,
        "at_random": b,
        "same_complaints": {"n": both.height, "at_random - by_time": gain(x, y)},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    out = run(pl.read_parquet(args.data / "complaints.parquet"))
    save_run("random_split", out, {"model": "tfidf+logreg"}, args.results)
    print(out)


if __name__ == "__main__":
    main()
