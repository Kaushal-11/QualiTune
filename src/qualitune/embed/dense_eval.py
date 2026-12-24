"""Score a sentence-embedding model on complaint-to-recall retrieval (GPU).

python -m qualitune.embed.dense_eval --model BAAI/bge-small-en-v1.5 --data /kaggle/input/... \
    --out results
"""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.baselines.retrieval import VehicleIndex, document_text
from qualitune.data.pairs import eval_queries
from qualitune.eval import bootstrap, metrics
from qualitune.eval.record import save_run

# Query prefixes from the model cards. Documents take no prefix.
QUERY_PROMPTS = {
    "BAAI/bge-small-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-base-en-v1.5": "Represent this sentence for searching relevant passages: ",
    "BAAI/bge-m3": "",
    "Qwen/Qwen3-Embedding-0.6B": (
        "Instruct: Given a vehicle owner's complaint, retrieve the safety recall that describes "
        "the same defect\nQuery:"
    ),
}
Float = npt.NDArray[np.float32]


def rank(
    queries: Float, documents: Float, allowed: list[list[int]] | None = None, k: int = 10
) -> list[list[int]]:
    """Top-k document rows per query by dot product, optionally within allowed rows."""
    out = []
    for q, vector in enumerate(queries):
        scores = documents @ vector
        rows = np.arange(len(documents)) if allowed is None else np.array(allowed[q], dtype=int)
        out.append(rows[np.argsort(-scores[rows], kind="stable")[:k]].tolist())
    return out


def evaluate(
    queries: pl.DataFrame, recalls: pl.DataFrame, q_vec: Float, d_vec: Float
) -> dict[str, Any]:
    ids = recalls["campaign"].to_list()
    relevant = [{c} for c in queries["campaign"]]
    index = VehicleIndex(recalls)
    allowed = [index.rows(*v) for v in queries.select("make", "model", "model_year").rows()]
    out: dict[str, Any] = {"n_queries": queries.height, "n_documents": recalls.height}
    for name, rows in (("dense", None), ("dense_filtered", allowed)):
        ranked = [[ids[i] for i in r] for r in rank(q_vec, d_vec, rows)]
        scores = metrics.retrieval_scores(ranked, relevant)
        out[name] = {m: bootstrap.mean_ci(v, reps=1000) for m, v in scores.items()}
    return out


def main() -> None:
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--split", default="val")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--device", default=None)
    args = p.parse_args()

    recalls = pl.read_parquet(args.data / "recalls.parquet")
    pairs = pl.read_parquet(args.data / "pairs.parquet")
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = min(model.max_seq_length or 512, 512)

    def encode(texts: list[str], prompt: str = "") -> Float:
        vec = model.encode(texts, prompt=prompt or None, batch_size=64, normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    start = time.time()
    d_vec = encode(document_text(recalls))
    out: dict[str, Any] = {"documents_seconds": round(time.time() - start, 1)}
    for tier in ("cited", "metadata"):
        q = eval_queries(pairs, args.split, tier, args.seed)
        prompt = QUERY_PROMPTS.get(args.model, "")
        out[tier] = evaluate(q, recalls, encode(q["text"].to_list(), prompt), d_vec)
    name = f"ret_{args.model.split('/')[-1]}_{args.split}"
    save_run(name, out, {"model": args.model, "split": args.split, "dim": d_vec.shape[1]}, args.out)
    print(name, out)


if __name__ == "__main__":
    main()
