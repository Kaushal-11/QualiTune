"""Combine an embedder with recall age, among recalls that cover the complaint's vehicle.

python -m qualitune.embed.fuse --data data/processed --model default_s13=outputs/hf/.../default_s13

Only recalls already issued when the complaint arrived are ranked: an owner cannot cite a later one.
The weight on age is chosen on 2020-2022 complaints with the untuned base model, never on
validation. A fine-tuned model has seen those recalls in training, so its scores there would look
better than they are.
"""

import argparse
from pathlib import Path
from typing import Any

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
Ages = npt.NDArray[np.float64]
Candidates = list[tuple[npt.NDArray[np.int64], Ages]]


def past_candidates(queries: pl.DataFrame, recalls: pl.DataFrame) -> Candidates:
    """Per query, the vehicle's recalls issued by the complaint date, and their age in days."""
    index = VehicleIndex(recalls)
    issued = recalls["report_date"].to_physical().to_numpy()
    asked = queries["received_date"].to_physical().to_numpy()
    out = []
    for q, vehicle in enumerate(queries.select("make", "model", "model_year").rows()):
        rows = np.array(index.rows(*vehicle), dtype=np.int64)
        age = asked[q] - issued[rows].astype(np.float64)
        out.append((rows[age >= 0], age[age >= 0]))
    return out


def similarities(found: Candidates, q_vec: Float, d_vec: Float) -> list[Float]:
    return [d_vec[rows] @ q_vec[q] for q, (rows, _) in enumerate(found)]


def spread(sims: list[Float]) -> float:
    """Typical spread of similarity within a query. Uses no labels.

    Dividing by it puts models on one scale, so a weight chosen for one can be used for another.
    """
    return float(np.sqrt(np.mean([np.var(s) for s in sims if len(s) > 1])))


def fuse(found: Candidates, sims: list[Float], scale: float, weight: float) -> list[list[int]]:
    """Top 10 rows by similarity minus weight * log age. An infinite weight ranks by age alone."""
    out = []
    for (rows, age), sim in zip(found, sims, strict=True):
        months = np.log1p(age / 30)
        score = -months if np.isinf(weight) else sim / scale - weight * months
        out.append(rows[np.argsort(-score, kind="stable")[:10]].tolist())
    return out


def query_sets(
    complaints: pl.DataFrame, recalls: pl.DataFrame, *, limit: int = 1000
) -> dict[str, dict[str, pl.DataFrame]]:
    """Tuning and validation queries, all cited, for two settings.

    same_year: complaint and recall from the same year, as in the main validation set. No tuned
               model has seen these recalls, but the right one is always recent.
    any_age:   the recall may be older, as in real use. A tuned model may have trained on it,
               though never on these 2023 complaints.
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
            "val": eval_queries(same, "val", "cited", 13),
        },
        "any_age": {
            "tune": eval_queries(pairs.filter(year == 2022), "train", "cited", 13, limit=limit),
            "val": eval_queries(pairs, "val", "cited", 13, limit=limit),
        },
    }


def main() -> None:
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--model", action="append", default=[], help="name=path of a tuned model")
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args()

    recalls = pl.read_parquet(args.data / "recalls.parquet")
    # As in the data pipeline: every usable complaint, not only the sampled corpus.
    complaints = pl.read_parquet(args.data / "complaints_full.parquet").filter(
        pl.col("duplicate_of").is_null() & ~pl.col("recall_notice")
    )
    settings = query_sets(complaints, recalls)
    ids, texts = recalls["campaign"].to_list(), document_text(recalls)
    queries = {(s, part): q for s, parts in settings.items() for part, q in parts.items()}
    found = {key: past_candidates(q, recalls) for key, q in queries.items()}
    used = np.unique(np.concatenate([rows for f in found.values() for rows, _ in f]))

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
    out: dict[str, Any] = {}
    for s in settings:
        key = (s, "tune")
        scale = spread(sims["base"][key][:SPREAD_QUERIES])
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
        print(s, out[s], flush=True)

    for name, path in (m.split("=", 1) for m in args.model):
        sims[name] = embed(path, SPREAD_QUERIES)
    frames = []
    for s in settings:
        key = (s, "val")
        base = sims["base"][key]
        runs = {"lookup": fuse(found[key], base, 1.0, float("inf"))}
        for name, by_set in sims.items():
            scale = spread(by_set[s, "tune"][:SPREAD_QUERIES])
            runs[name] = fuse(found[key], by_set[key], scale, 0.0)
            runs[f"{name}_fused"] = fuse(found[key], by_set[key], scale, weights[s])
        out[s]["n_queries"] = queries[key].height
        for name, ranked in runs.items():
            per_query = score(key, ranked)
            out[s][name] = {m: bootstrap.mean_ci(v, reps=1000) for m, v in per_query.items()}
            labels = {"system": pl.lit(name), "tier": pl.lit(s)}
            frames.append(queries[key].select("odi_no", **labels).with_columns(**per_query))
            print(s, name, out[s][name]["ndcg@10"], flush=True)
    save_queries("fuse_val", pl.concat(frames), args.out)
    save_run("fuse_val", out, {"split": "val", "models": args.model}, args.out)


if __name__ == "__main__":
    main()
