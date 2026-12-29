"""Final scores: component classification on unseen data, and the three planned comparisons.

python -m qualitune.eval.final     # reads the saved runs in results/

`test` holds complaints from 2024 onwards. `heldout_make` holds BMW and MINI, which no model has
seen in training. Thresholds always come from the 2023 validation split.
"""

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.eval import classification, metrics
from qualitune.eval.bootstrap import paired_test, statistic_ci
from qualitune.eval.record import save_queries, save_run

SPLITS = ("test", "heldout_make")
SEEDS = {"lora_full": ("s13", "s14"), "deberta": ("s13", "s14"), "tfidf": ("",)}
UNTUNED = "ret_Qwen3-Embedding-0.6B_test"  # the best untuned retriever on validation
TUNED = tuple(f"ret_default_s{s}_test" for s in (13, 14, 15))


def save(
    name: str, split: str, rows: pl.DataFrame, prob: metrics.Float, threshold: float,
    config: dict[str, Any], results: Path, extra: dict[str, Any] | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Score one model on one split with a fixed threshold."""
    truth = classification.indicator(rows["labels"].to_list())
    out = {**(extra or {}), **classification.score(truth, prob, threshold)}
    run = f"final_{name}_{split}"
    save_queries(run, classification.counts(rows, truth, prob, threshold), results)
    save_run(run, out, {**config, "split": split}, results)
    print(run, {k: v for k, v in out.items() if k != "per_class_f1"}, flush=True)
    return out


def read_counts(model: str, split: str, results: Path) -> npt.NDArray[np.int64]:
    """hits, predicted and actual per complaint, summed over the seeds of a model."""
    total: pl.DataFrame | None = None
    for seed in SEEDS[model]:
        name = "_".join(filter(None, ("final", model, seed, split)))
        part = pl.read_parquet(results / "runs" / f"{name}_queries.parquet").sort("odi_no")
        if total is not None and part["odi_no"].to_list() != total["odi_no"].to_list():
            raise ValueError(f"{name} covers other complaints")
        numbers = ["hits", "predicted", "actual"]
        total = part if total is None else total.with_columns(pl.col(c) + part[c] for c in numbers)
    assert total is not None
    out: npt.NDArray[np.int64] = total.select("hits", "predicted", "actual").to_numpy()
    return out.astype(np.int64)


def f1(x: npt.NDArray[np.int64]) -> float:
    hits, predicted, actual = x.sum(0)
    return float(2 * hits / (predicted + actual))


def interval(x: npt.NDArray[np.int64]) -> tuple[float, float, float]:
    return statistic_ci(lambda i: f1(x[i]), len(x))


def gain(a: npt.NDArray[np.int64], b: npt.NDArray[np.int64], reps: int = 2000) -> dict[str, float]:
    """Micro F1 of b minus a, with its interval and two-sided p-value from a paired bootstrap."""
    rng = np.random.default_rng(0)
    n = len(a)
    draws = []
    for _ in range(reps):
        i = rng.integers(0, n, n)
        draws.append(f1(b[i]) - f1(a[i]))
    d = np.array(draws)
    low, high = np.quantile(d, [0.025, 0.975])
    tail = min((d <= 0).mean(), (d >= 0).mean())
    p = min(1.0, max(2 * float(tail), 1 / reps))
    return {"difference": f1(b) - f1(a), "low": float(low), "high": float(high), "p": p}


def holm(p: dict[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Adjusted p-values. A comparison counts only when all smaller p-values count as well."""
    out: dict[str, dict[str, Any]] = {}
    worst = 0.0
    for rank, (name, value) in enumerate(sorted(p.items(), key=lambda kv: kv[1])):
        worst = max(worst, min(1.0, value * (len(p) - rank)))
        out[name] = {"p": value, "p_holm": worst, "significant": worst < alpha}
    return out


def retrieval(results: Path, metric: str = "ndcg@10") -> dict[str, Any]:
    """Tuned embedder, averaged over seeds, against the best untuned one: text only, cited."""

    def read(name: str) -> pl.DataFrame:
        df = pl.read_parquet(results / "runs" / f"{name}_queries.parquet")
        rows = df.filter((pl.col("tier") == "cited") & (pl.col("system") == "dense"))
        return rows.sort("odi_no").select("odi_no", metric)

    base, tuned = read(UNTUNED), [read(n) for n in TUNED]
    if any(t["odi_no"].to_list() != base["odi_no"].to_list() for t in tuned):
        raise ValueError("the runs cover other queries")
    x = np.mean([t[metric].to_numpy() for t in tuned], axis=0)
    y = base[metric].to_numpy()
    return {"untuned": float(y.mean()), "tuned": float(x.mean()), **paired_test(y, x)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    out: dict[str, Any] = {"micro_f1": {}, "gains": {}}
    for split in SPLITS:
        x = {m: read_counts(m, split, args.results) for m in SEEDS}
        out["micro_f1"][split] = {m: interval(v) for m, v in x.items()}
        out["gains"][split] = {
            f"lora_full - {m}": gain(x[m], x["lora_full"]) for m in ("deberta", "tfidf")
        }
    out["retrieval"] = retrieval(args.results)
    extraction = json.loads((args.results / "extraction_test.json").read_text())["comparisons"][0]
    if extraction["a"] != ["qwen_1_7b"] or len(extraction["b"]) != 3:
        raise ValueError("the first extraction comparison is not the planned one")
    out["planned_comparisons"] = holm(
        {
            "tuned embedder against untuned": out["retrieval"]["p"],
            "LoRA against DeBERTa": out["gains"]["test"]["lora_full - deberta"]["p"],
            "trained extraction against untrained": extraction["p"],
        }
    )
    text = json.dumps(out, indent=2)
    print(text)
    (args.results / "final.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
