"""CPU baselines, scored on validation. `final` scores the test split and the held-out makes."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from qualitune.baselines import retrieval, tfidf
from qualitune.data.pairs import eval_queries
from qualitune.eval.classification import indicator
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


def final(processed: Path, results: Path, seed: int) -> dict[str, Any]:
    """The full TF-IDF model with its validation threshold, and word-based recall search."""
    from qualitune.eval import final as final_scores
    from qualitune.lora.train import draw

    df = pl.read_parquet(processed / "complaints.parquet")
    saved = json.loads((results / "runs" / "cls_tfidf_val.json").read_text())
    train = draw(df, "train", None)
    model = tfidf.fit(train["text"].to_list(), indicator(train["labels"].to_list()))
    out = {}
    for split in final_scores.SPLITS:
        rows = draw(df, split, None)
        prob = np.asarray(model.predict_proba(rows["text"].to_list()), dtype=np.float64)
        out[split] = final_scores.save(
            "tfidf", split, rows, prob, saved["metrics"]["threshold"], saved["config"], results
        )
        out[f"recall_search_{split}"] = recall_search(processed, results, seed, split)
    return out


def recall_search(processed: Path, results: Path, seed: int, split: str = "val") -> dict[str, Any]:
    recalls = pl.read_parquet(processed / "recalls.parquet")
    pairs = pl.read_parquet(processed / "pairs.parquet")
    out, frames = {}, []
    for tier in ("cited", "metadata"):
        out[tier], scores = retrieval.evaluate(eval_queries(pairs, split, tier, seed), recalls)
        frames.append(scores.with_columns(tier=pl.lit(tier)))
    save_queries(f"ret_lexical_{split}", pl.concat(frames), results)
    save_run(f"ret_lexical_{split}", out, {"model": "bm25/metadata", "split": split}, results)
    return out
