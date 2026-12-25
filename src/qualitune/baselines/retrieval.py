"""BM25 and metadata-only retrieval of recall campaigns."""

from collections import defaultdict
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.eval import bootstrap, metrics

Float = npt.NDArray[np.float64]


def document_text(recalls: pl.DataFrame) -> list[str]:
    """Defect and consequence. The component name is left out: it is the class label."""
    cols = recalls.select(pl.col("defect", "consequence").fill_null(""))
    return [f"{d} {c}".strip() for d, c in cols.iter_rows()]


class VehicleIndex:
    """Recall rows by make/model/year. An unknown model year matches any year."""

    def __init__(self, recalls: pl.DataFrame) -> None:
        self.by_vehicle: dict[tuple[str, str, int | None], set[int]] = defaultdict(set)
        for row, vehicles in enumerate(recalls["vehicles"].to_list()):
            for v in vehicles:
                self.by_vehicle[v["make"], v["model"], v["model_year"]].add(row)
                self.by_vehicle[v["make"], v["model"], None].add(row)

    def rows(self, make: str, model: str, year: int | None) -> list[int]:
        return sorted(self.by_vehicle.get((make, model, year), set()))


def evaluate(
    queries: pl.DataFrame, recalls: pl.DataFrame, k: int = 10
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Summary and per-query scores. `queries` has the columns of pairs.parquet."""
    # Imported here because bm25s loads JAX when it is installed, as on Kaggle, and JAX then
    # reserves 75% of the GPU. The embedding code imports this module and needs that memory.
    import bm25s

    ids = recalls["campaign"].to_list()
    relevant = [{c} for c in queries["campaign"]]
    index = VehicleIndex(recalls)
    vehicles = queries.select("make", "model", "model_year").rows()

    bm25 = bm25s.BM25()
    bm25.index(bm25s.tokenize(document_text(recalls), stopwords="en", show_progress=False),
               show_progress=False)  # fmt: skip
    vocab = bm25s.tokenize(
        queries["text"].to_list(), stopwords="en", return_ids=False, show_progress=False
    )
    days = recalls["report_date"].to_physical().fill_null(0).to_numpy()
    asked = queries["received_date"].to_physical().to_numpy()

    runs: dict[str, list[list[str]]] = {"bm25": [], "metadata_only": [], "bm25_filtered": []}
    for q, tokens in enumerate(vocab):
        scores = np.asarray(bm25.get_scores(tokens), dtype=np.float64)
        top = np.argpartition(-scores, k)[:k]
        runs["bm25"].append([ids[i] for i in top[np.argsort(-scores[top], kind="stable")]])
        rows = index.rows(*vehicles[q])
        nearest = sorted(rows, key=lambda i: abs(int(days[i]) - int(asked[q])))
        runs["metadata_only"].append([ids[i] for i in nearest[:k]])
        best = sorted(rows, key=lambda i: -scores[i])
        runs["bm25_filtered"].append([ids[i] for i in best[:k]])

    per_query = {name: metrics.retrieval_scores(ranked, relevant) for name, ranked in runs.items()}
    out: dict[str, Any] = {
        name: {m: bootstrap.mean_ci(v, reps=1000) for m, v in scores.items()}
        for name, scores in per_query.items()
    }
    out["n_queries"] = queries.height
    out["n_documents"] = recalls.height
    frames = [
        queries.select("odi_no", system=pl.lit(name)).with_columns(**scores)
        for name, scores in per_query.items()
    ]
    return out, pl.concat(frames)
