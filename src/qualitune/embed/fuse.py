"""Combine an embedder with recall age, among recalls that cover the complaint's vehicle.

python -m qualitune.embed.fuse --data data/processed --model default_s13=outputs/hf/.../default_s13

Only recalls already issued when the complaint arrived are ranked: an owner cannot cite a later one.
The weight on age is chosen on 2020-2022 complaints with the untuned base model, never on
validation. A fine-tuned model has seen those recalls in training, so its scores there would look
better than they are.
"""

import argparse
import re
from collections import defaultdict
from itertools import product
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.baselines.retrieval import VehicleIndex, document_text
from qualitune.data.pairs import cited_pairs, eval_queries
from qualitune.embed.dense_eval import QUERY_PROMPTS, Float, encode
from qualitune.eval import bootstrap, metrics
from qualitune.eval.record import save_queries, save_run

BASE = "BAAI/bge-small-en-v1.5"
WEIGHTS = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, float("inf")]
SPREAD_QUERIES = 300
PENALTIES = [0.0, 0.5, 1.0, 2.0, 4.0, 1000.0, float("inf")]
EXACT, NAME, YEAR = 0, 1, 2
EXACT_ONLY = (float("inf"), float("inf"))


class Candidates(NamedTuple):
    """Recalls for one query: row, age in days, and how the vehicle matched."""

    rows: npt.NDArray[np.int64]
    age: npt.NDArray[np.float64]
    match: npt.NDArray[np.int64]


def same_name(a: str, b: str) -> bool:
    """Equal without punctuation, or one name extends the other: FOCUS and FOCUS ELECTRIC."""
    if re.sub(r"\W", "", a) == re.sub(r"\W", "", b):
        return True
    x, y = a.split(), b.split()
    n = min(len(x), len(y))
    return n > 0 and x[:n] == y[:n]


class WideIndex:
    """Recall rows for a vehicle, then for similar model names, then for the years next to it."""

    def __init__(self, recalls: pl.DataFrame) -> None:
        self.index = VehicleIndex(recalls)
        self.models: dict[str, set[str]] = defaultdict(set)
        for make, model, _ in self.index.by_vehicle:
            if make and model:
                self.models[make].add(model)
        self.similar: dict[tuple[str, str], list[str]] = {}

    def rows(self, make: str, model: str, year: int | None) -> dict[int, int]:
        """Row to kind of match. The closest kind wins."""
        if (make, model) not in self.similar:
            self.similar[make, model] = [
                m for m in sorted(self.models[make]) if m != model and same_name(m, model or "")
            ]
        out = dict.fromkeys(self.index.rows(make, model, year), EXACT)
        for m in self.similar[make, model]:
            for row in self.index.rows(make, m, year):
                out.setdefault(row, NAME)
        if year is not None:
            for y in (year - 1, year + 1):
                for row in self.index.rows(make, model, y):
                    out.setdefault(row, YEAR)
        return dict(sorted(out.items()))


def past_candidates(queries: pl.DataFrame, recalls: pl.DataFrame) -> list[Candidates]:
    """Per query, the matching recalls issued by the complaint date."""
    index = WideIndex(recalls)
    issued = recalls["report_date"].to_physical().to_numpy()
    asked = queries["received_date"].to_physical().to_numpy()
    out = []
    for q, vehicle in enumerate(queries.select("make", "model", "model_year").rows()):
        matched = index.rows(*vehicle)
        rows = np.array(list(matched), dtype=np.int64)
        kind = np.array(list(matched.values()), dtype=np.int64)
        age = asked[q] - issued[rows].astype(np.float64)
        past = age >= 0
        out.append(Candidates(rows[past], age[past], kind[past]))
    return out


def similarities(found: list[Candidates], q_vec: Float, d_vec: Float) -> list[Float]:
    return [d_vec[c.rows] @ q_vec[q] for q, c in enumerate(found)]


def spread(found: list[Candidates], sims: list[Float]) -> float:
    """Typical spread of similarity among a query's exact matches. Uses no labels.

    Dividing by it puts models on one scale, so a weight chosen for one can be used for another.
    """
    exact = [s[c.match == EXACT] for c, s in zip(found, sims, strict=True)]
    return float(np.sqrt(np.mean([np.var(s) for s in exact if len(s) > 1])))


def fuse(
    found: list[Candidates],
    sims: list[Float],
    scale: float,
    weight: float,
    penalties: tuple[float, float] = EXACT_ONLY,
) -> list[list[int]]:
    """Top 10 rows by similarity minus weight * log age. An infinite weight ranks by age alone.

    `penalties` are taken off for a similar name and for a neighbouring year. Infinite: left out.
    """
    out = []
    cost = np.array([0.0, *penalties])
    for c, sim in zip(found, sims, strict=True):
        months = np.log1p(c.age / 30)
        score = -months if np.isinf(weight) else sim / scale - weight * months
        score = score - cost[c.match]
        order = np.argsort(-score, kind="stable")
        out.append(c.rows[order[np.isfinite(score[order])]][:10].tolist())
    return out


def query_sets(
    complaints: pl.DataFrame, recalls: pl.DataFrame, *, limit: int = 1000, split: str = "val"
) -> dict[str, dict[str, pl.DataFrame]]:
    """Tuning queries and those of `split`, all cited, for two settings.

    same_year: complaint and recall from the same year, as in the main validation set. No tuned
               model has seen these recalls, but the right one is always recent.
    any_age:   the recall may be older, as in real use. A tuned model may have trained on it,
               though never on these complaints.
    """
    issued = recalls.select("campaign", pl.col("report_date").dt.year().alias("issued"))
    texts = complaints.select("odi_no", "text", "model", "model_year", "received_date")
    pairs = cited_pairs(complaints, recalls).join(texts, on="odi_no").join(issued, on="campaign")
    pairs = pairs.with_columns(pl.lit("cited").alias("tier"))
    year = pl.col("received_date").dt.year()
    same = pairs.filter(year == pl.col("issued"))
    return {
        "same_year": {
            "tune": eval_queries(same.filter(year >= 2020), "train", "cited", 13, limit=limit),
            split: eval_queries(same, split, "cited", 13),
        },
        "any_age": {
            "tune": eval_queries(pairs.filter(year == 2022), "train", "cited", 13, limit=limit),
            split: eval_queries(pairs, split, "cited", 13, limit=limit),
        },
    }


def main() -> None:
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", action="append", default=[], help="name=path of a tuned model")
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--split", choices=["val", "test", "heldout_make"], default="val")
    args = p.parse_args()

    recalls = pl.read_parquet(args.data / "recalls.parquet")
    # As in the data pipeline: every usable complaint, not only the sampled corpus.
    complaints = pl.read_parquet(args.data / "complaints_full.parquet").filter(
        pl.col("duplicate_of").is_null() & ~pl.col("recall_notice")
    )
    settings = query_sets(complaints, recalls, split=args.split)
    ids, texts = recalls["campaign"].to_list(), document_text(recalls)
    queries = {(s, part): q for s, parts in settings.items() for part, q in parts.items()}
    found = {key: past_candidates(q, recalls) for key, q in queries.items()}
    used = np.unique(np.concatenate([c.rows for f in found.values() for c in f]))

    def score(key: tuple[str, str], ranked: list[list[int]]) -> dict[str, Any]:
        relevant = [{c} for c in queries[key]["campaign"]]
        return metrics.retrieval_scores([[ids[i] for i in r] for r in ranked], relevant)

    def embed(path: str, tuning_rows: int) -> dict[tuple[str, str], list[Float]]:
        """Similarities per query set. A tuned model needs few tuning queries: only its spread."""
        model = SentenceTransformer(path)
        model.max_seq_length = 512
        some = encode(model, [texts[i] for i in used])
        d_vec = np.zeros((len(ids), some.shape[1]), dtype=np.float32)
        d_vec[used] = some
        out = {}
        for key, q in queries.items():
            rows = (
                q.head(tuning_rows)["text"].to_list() if key[1] == "tune" else q["text"].to_list()
            )
            q_vec = encode(model, rows, QUERY_PROMPTS[BASE])
            out[key] = similarities(found[key][: len(rows)], q_vec, d_vec)
        return out

    sims = {"base": embed(BASE, 10**6)}
    weights = {}
    penalties: dict[tuple[str, str], tuple[float, float]] = {}
    out: dict[str, Any] = {}
    for s in settings:
        key = (s, "tune")
        scale = spread(found[key][:SPREAD_QUERIES], sims["base"][key][:SPREAD_QUERIES])
        curve = {
            w: float(score(key, fuse(found[key], sims["base"][key], scale, w))["ndcg@10"].mean())
            for w in WEIGHTS
        }
        weights[s] = max(curve, key=lambda w: curve[w])
        out[s] = {
            "weight": str(weights[s]),
            "tuning_queries": queries[key].height,
            "tuning_ndcg@10": {str(w): round(v, 4) for w, v in curve.items()},
        }
        # The lookup gets the same wider candidates, with penalties chosen for it.
        for name, w in (("fused", weights[s]), ("lookup", float("inf"))):
            wide = {
                p: float(
                    score(key, fuse(found[key], sims["base"][key], scale, w, p))["ndcg@10"].mean()
                )
                for p in product(PENALTIES, PENALTIES)
            }
            penalties[s, name] = max(wide, key=lambda p: wide[p])
            best = penalties[s, name]
            out[s][f"{name}_penalties"] = {
                "name": str(best[0]), "year": str(best[1]), "tuning_ndcg@10": round(wide[best], 4),
            }  # fmt: skip
        print(s, out[s], flush=True)

    for name, path in (m.split("=", 1) for m in args.model):
        sims[name] = embed(path, SPREAD_QUERIES)
    frames = []
    for s in settings:
        key = (s, args.split)
        base = sims["base"][key]
        age_only = float("inf")
        runs = {
            "lookup": fuse(found[key], base, 1.0, age_only),
            "lookup_wide": fuse(found[key], base, 1.0, age_only, penalties[s, "lookup"]),
        }
        for name, by_set in sims.items():
            scale = spread(found[s, "tune"][:SPREAD_QUERIES], by_set[s, "tune"][:SPREAD_QUERIES])
            runs[name] = fuse(found[key], by_set[key], scale, 0.0)
            runs[f"{name}_fused"] = fuse(found[key], by_set[key], scale, weights[s])
            runs[f"{name}_fused_wide"] = fuse(
                found[key], by_set[key], scale, weights[s], penalties[s, "fused"]
            )
        out[s]["n_queries"] = queries[key].height
        for name, ranked in runs.items():
            per_query = score(key, ranked)
            out[s][name] = {m: bootstrap.mean_ci(v, reps=1000) for m, v in per_query.items()}
            labels = {"system": pl.lit(name), "tier": pl.lit(s)}
            frames.append(queries[key].select("odi_no", **labels).with_columns(**per_query))
            print(s, name, out[s][name]["ndcg@10"], flush=True)
    name = f"fuse_{args.split}"
    save_queries(name, pl.concat(frames), args.out)
    save_run(name, out, {"split": args.split, "models": args.model}, args.out)


if __name__ == "__main__":
    main()
