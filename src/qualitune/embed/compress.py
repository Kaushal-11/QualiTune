"""Quality and storage of truncated and quantized embeddings.

Search latency is measured in Qdrant instead: numpy has no fast int8 or bit kernels.

python -m qualitune.embed.compress --model outputs/models/emb_matryoshka_s13/model \
    --prompt-from BAAI/bge-small-en-v1.5 --data ... --name matryoshka_s13
"""

import argparse
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.baselines.retrieval import document_text
from qualitune.data.pairs import eval_queries
from qualitune.embed.dense_eval import QUERY_PROMPTS, Float, encode
from qualitune.eval import bootstrap, metrics
from qualitune.eval.record import save_run

PRECISIONS = ("float32", "int8", "binary")
Scorer = Callable[[Float], npt.NDArray[Any]]


def truncate(vec: Float, dim: int) -> Float:
    cut = vec[:, :dim]
    return np.asarray(cut / np.linalg.norm(cut, axis=1, keepdims=True), dtype=np.float32)


def index(docs: Float, precision: str) -> tuple[int, Scorer]:
    """Bytes per document, and a function scoring every document for one float query."""
    if precision == "float32":
        return docs.shape[1] * 4, lambda q: docs @ q
    if precision == "int8":
        # One scale for all dimensions, set by the documents. Queries stay in float.
        scale = 127 / float(np.abs(docs).max())
        small = np.round(docs * scale).astype(np.int8)
        return docs.shape[1], lambda q: small @ q
    if precision == "binary":
        bits = np.packbits(docs > 0, axis=1)
        return bits.shape[
            1
        ], lambda q: -np.bitwise_count(bits ^ np.packbits(q > 0)).sum(axis=1, dtype=np.int32)
    raise ValueError(f"unknown precision: {precision}")


def study(
    q_vec: Float, d_vec: Float, ids: list[str], relevant: list[set[str]], dims: list[int]
) -> list[dict[str, Any]]:
    rows = []
    for dim in dims:
        q, d = truncate(q_vec, dim), truncate(d_vec, dim)
        for precision in PRECISIONS:
            size, score = index(d, precision)
            top = [np.argsort(-score(v), kind="stable")[:10] for v in q]
            scores = metrics.retrieval_scores([[ids[i] for i in t] for t in top], relevant)
            rows.append(
                {
                    "dim": dim,
                    "precision": precision,
                    "bytes_per_document": size,
                    "ndcg@10": bootstrap.mean_ci(scores["ndcg@10"], reps=1000),
                    "recall@10": bootstrap.mean_ci(scores["recall@10"], reps=1000),
                }
            )
    return rows


def main() -> None:
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--prompt-from", required=True, help="base model whose query prompt applies")
    p.add_argument("--name", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--dims", type=int, nargs="+", default=[384, 256, 128, 64])
    args = p.parse_args()

    recalls = pl.read_parquet(args.data / "recalls.parquet")
    q = eval_queries(pl.read_parquet(args.data / "pairs.parquet"), "val", "cited", seed=13)
    model = SentenceTransformer(args.model)
    q_vec = encode(model, q["text"].to_list(), QUERY_PROMPTS.get(args.prompt_from, ""))
    d_vec = encode(model, document_text(recalls))
    relevant = [{c} for c in q["campaign"]]
    rows = study(q_vec, d_vec, recalls["campaign"].to_list(), relevant, args.dims)
    config = {"model": args.model, "split": "val", "tier": "cited"}
    save_run(f"compress_{args.name}", {"rows": rows}, config, args.out)
    print(pl.DataFrame(rows))


if __name__ == "__main__":
    main()
