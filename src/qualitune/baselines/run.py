"""CPU baselines, scored on the validation split."""

from pathlib import Path
from typing import Any

import polars as pl

from qualitune.baselines import retrieval, tfidf
from qualitune.data.pairs import eval_queries
from qualitune.eval.record import save_queries, save_run

SIZES = (1000, 5000, 20000, None)  # None: all training complaints


def classification(processed: Path, results: Path, seed: int) -> dict[str, Any]:
    """TF-IDF on the same nested training sets as the LoRA runs."""
    from qualitune.lora.train import draw

    df = pl.read_parquet(processed / "complaints.parquet")
    val, out = draw(df, "val", None), {}
    for n in SIZES:
        name = f"cls_tfidf_n{n}" if n else "cls_tfidf_val"
        out[name], counts = tfidf.evaluate(draw(df, "train", n), val, threshold=None)
        save_queries(name, counts, results)
        config = {"model": "tfidf+logreg", "split": "val", "seed": seed, "n_train": n}
        save_run(name, out[name], config, results)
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
