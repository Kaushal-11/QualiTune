"""CPU baselines, scored on the validation split."""

from pathlib import Path
from typing import Any

import polars as pl

from qualitune.baselines import retrieval, tfidf
from qualitune.data.pairs import eval_queries
from qualitune.eval.record import save_queries, save_run


def classification(processed: Path, results: Path, seed: int) -> dict[str, Any]:
    df = pl.read_parquet(processed / "complaints.parquet").filter(pl.col("labels").list.len() > 0)
    train, val = (df.filter(pl.col("split") == s) for s in ("train", "val"))
    out = tfidf.evaluate(train, val, threshold=None)
    save_run("cls_tfidf_val", out, {"model": "tfidf+logreg", "split": "val", "seed": seed}, results)
    return out


def recall_search(processed: Path, results: Path, seed: int) -> dict[str, Any]:
    recalls = pl.read_parquet(processed / "recalls.parquet")
    pairs = pl.read_parquet(processed / "pairs.parquet")
    out, frames = {}, []
    for tier in ("cited", "metadata"):
        out[tier], scores = retrieval.evaluate(eval_queries(pairs, "val", tier, seed), recalls)
        frames.append(scores.with_columns(tier=pl.lit(tier)))
    save_queries("ret_lexical_val", pl.concat(frames), results)
    save_run("ret_lexical_val", out, {"model": "bm25/metadata", "split": "val"}, results)
    return out
