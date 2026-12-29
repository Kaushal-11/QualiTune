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


def by_period(data: Path, results: Path) -> dict[str, dict[str, float]]:
    """Micro F1 on the test split by year, and before and after the release of Qwen3."""
    dates = pl.read_parquet(
        data / "complaints.parquet", columns=["odi_no", "received_date", "post_llm_release"]
    )
    rows = pl.read_parquet(results / "runs" / "final_tfidf_test_queries.parquet").sort("odi_no")
    rows = rows.join(dates, on="odi_no", how="left", maintain_order="left")
    year, after = rows["received_date"].dt.year().to_numpy(), rows["post_llm_release"].to_numpy()
    parts = {str(y): year == y for y in np.unique(year)}
    parts |= {"before_qwen3_release": ~after, "after_qwen3_release": after}
    x = {m: read_counts(m, "test", results) for m in SEEDS}
    return {
        name: {"n": int(mask.sum()), **{m: f1(v[mask]) for m, v in x.items()}}
        for name, mask in parts.items()
    }


def by_recall(data: Path, results: Path) -> dict[str, dict[str, Any]]:
    """Recall search: the tuned model against its rivals, drawing whole recalls for the interval.

    Many complaints cite the same recall, so drawing single complaints would look too certain.
    """
    known = pl.read_parquet(data / "recalls.parquet", columns=["campaign"])["campaign"].to_list()
    cited = pl.read_parquet(
        data / "complaints_full.parquet", columns=["odi_no", "cited_campaigns"]
    ).explode("cited_campaigns")
    recall_of = dict(cited.filter(pl.col("cited_campaigns").is_in(known)).iter_rows())

    def compare(ours: list[pl.DataFrame], rival: pl.DataFrame) -> dict[str, Any]:
        ids = rival["odi_no"].to_list()
        if any(o["odi_no"].to_list() != ids for o in ours):
            raise ValueError("the runs cover other queries")
        mine = np.mean([o["ndcg@10"].to_numpy() for o in ours], axis=0)
        diff = mine - rival["ndcg@10"].to_numpy()
        _, group = np.unique([recall_of[i] for i in ids], return_inverse=True)
        total, size = np.bincount(group, diff), np.bincount(group)
        draw = np.random.default_rng(0).integers(0, len(size), (3000, len(size)))
        low, high = np.quantile(total[draw].sum(1) / size[draw].sum(1), [0.025, 0.975])
        return {
            "n": len(ids), "recalls": len(size), "tuned": float(mine.mean()),
            "rival": float(mine.mean() - diff.mean()), "difference": float(diff.mean()),
            "low": float(low), "high": float(high),
        }  # fmt: skip

    out = {}
    for split in SPLITS:

        def read(run: str, tier: str, system: str, split: str = split) -> pl.DataFrame:
            df = pl.read_parquet(results / "runs" / f"{run}_{split}_queries.parquet")
            rows = df.filter((pl.col("tier") == tier) & (pl.col("system") == system))
            return rows.sort("odi_no")

        tuned = [read(f"ret_default_s{s}", "cited", "dense") for s in (13, 14, 15)]
        for rival in ("Qwen3-Embedding-0.6B", "bge-small-en-v1.5"):
            out[f"{split}, text only, {rival}"] = compare(
                tuned, read(f"ret_{rival}", "cited", "dense")
            )
        for part in ("same_year", "any_age"):
            tuned = [read("fuse", part, f"tuned_s{s}_fused_wide") for s in (13, 14, 15)]
            for rival in ("lookup_wide", "base_fused_wide"):
                out[f"{split}, {part}, {rival}"] = compare(tuned, read("fuse", part, rival))
    return out


def by_car_named(data: Path, results: Path) -> dict[str, dict[str, float]]:
    """Text-only recall search on test, by whether the text holds the make or model name."""
    cars = pl.read_parquet(
        data / "complaints_full.parquet", columns=["odi_no", "make", "model", "text"]
    )

    def scores(run: str) -> pl.DataFrame:
        df = pl.read_parquet(results / "runs" / f"ret_{run}_test_queries.parquet")
        rows = df.filter((pl.col("tier") == "cited") & (pl.col("system") == "dense"))
        return rows.select("odi_no", pl.col("ndcg@10").alias(run))

    seeds = [f"default_s{s}" for s in (13, 14, 15)]
    table = scores("bge-small-en-v1.5")
    for other in (*map(scores, seeds), cars):
        table = table.join(other, on="odi_no", validate="1:1")
    named = [
        any(name.split()[0].lower() in text.lower() for name in names if name)
        for text, *names in table.select("text", "make", "model").rows()
    ]
    out = {}
    for label, part in (("named", table.filter(named)), ("not_named", table.remove(named))):
        means = part.select(
            tuned=pl.mean_horizontal(seeds).mean(), untuned=pl.col("bge-small-en-v1.5").mean()
        )
        out[label] = {"n": part.height, **means.to_dicts()[0]}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--data", type=Path, default=Path("data/processed"))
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
    out["by_period"] = by_period(args.data, args.results)
    out["recall_search"] = by_recall(args.data, args.results)
    out["recall_search_by_car_named"] = by_car_named(args.data, args.results)
    text = json.dumps(out, indent=2)
    print(text)
    (args.results / "final.json").write_text(text + "\n")


if __name__ == "__main__":
    main()
