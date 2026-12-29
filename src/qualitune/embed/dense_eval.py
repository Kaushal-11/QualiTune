"""Score a sentence-embedding model on complaint-to-recall retrieval (GPU).

python -m qualitune.embed.dense_eval --model BAAI/bge-small-en-v1.5 --data /kaggle/input/... \
    --out results
"""

import argparse
import gc
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.baselines.retrieval import VehicleIndex, document_text
from qualitune.data.pairs import eval_queries
from qualitune.eval import bootstrap, metrics
from qualitune.eval.record import save_queries, save_run

# Query prefixes from the model cards. Documents take no prefix.
_BGE = "Represent this sentence for searching relevant passages: "
QUERY_PROMPTS = {
    "BAAI/bge-small-en-v1.5": _BGE,
    "BAAI/bge-base-en-v1.5": _BGE,
    "BAAI/bge-m3": "",
    "Qwen/Qwen3-Embedding-0.6B": (
        "Instruct: Given a vehicle owner's complaint, retrieve the safety recall that describes "
        "the same defect\nQuery:"
    ),
}
Float = npt.NDArray[np.float32]


def free_memory() -> None:
    """Return unused GPU memory. Delete the model first."""
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def encode(model: Any, texts: list[str], prompt: str = "", batch_size: int = 64) -> Float:
    """Unit-length vectors. Halves the batch when the GPU runs out of memory."""
    import torch

    while True:
        try:
            vec = model.encode(
                texts, prompt=prompt or None, batch_size=batch_size, normalize_embeddings=True
            )
            return np.asarray(vec, dtype=np.float32)
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
        # Outside the except block, where the traceback no longer holds the failed tensors.
        batch_size //= 2
        free_memory()
        print(f"out of GPU memory, retrying with batch size {batch_size}", flush=True)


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
) -> tuple[dict[str, Any], pl.DataFrame]:
    """Summary with confidence intervals, and the per-query scores behind it."""
    ids = recalls["campaign"].to_list()
    relevant = [{c} for c in queries["campaign"]]
    index = VehicleIndex(recalls)
    allowed = [index.rows(*v) for v in queries.select("make", "model", "model_year").rows()]
    out: dict[str, Any] = {"n_queries": queries.height, "n_documents": recalls.height}
    frames = []
    for name, rows in (("dense", None), ("dense_filtered", allowed)):
        ranked = [[ids[i] for i in r] for r in rank(q_vec, d_vec, rows)]
        scores = metrics.retrieval_scores(ranked, relevant)
        out[name] = {m: bootstrap.mean_ci(v, reps=1000) for m, v in scores.items()}
        frames.append(queries.select("odi_no", system=pl.lit(name)).with_columns(**scores))
    return out, pl.concat(frames)


def score_model(
    model: Any,
    name: str,
    prompt: str,
    recalls: pl.DataFrame,
    pairs: pl.DataFrame,
    results: Path,
    *,
    config: dict[str, Any],
    extra: dict[str, Any] | None = None,
    split: str = "val",
) -> dict[str, Any]:
    """Evaluate on both pair tiers and save the summary and the per-query scores."""
    start = time.time()
    d_vec = encode(model, document_text(recalls))
    out: dict[str, Any] = {**(extra or {}), "documents_seconds": round(time.time() - start, 1)}
    frames = []
    for tier in ("cited", "metadata"):
        # The query sample is fixed: it must not change with the training seed.
        q = eval_queries(pairs, split, tier, seed=13)
        out[tier], scores = evaluate(q, recalls, encode(model, q["text"].to_list(), prompt), d_vec)
        frames.append(scores.with_columns(tier=pl.lit(tier)))
    save_queries(name, pl.concat(frames), results)
    save_run(name, out, {**config, "dim": int(d_vec.shape[1])}, results)
    return out


def main() -> None:
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--split", default="val")
    p.add_argument("--prompt-from", help="base model whose query prompt applies to a tuned model")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    prompt = QUERY_PROMPTS.get(args.prompt_from or args.model)
    if prompt is None:
        raise ValueError(f"no query prompt is known for {args.model}: give --prompt-from")
    model = SentenceTransformer(args.model, device=args.device)
    model.max_seq_length = min(model.max_seq_length or 512, 512)
    name = f"ret_{Path(args.model).name}_{args.split}"
    out = score_model(
        model,
        name,
        prompt,
        pl.read_parquet(args.data / "recalls.parquet"),
        pl.read_parquet(args.data / "pairs.parquet"),
        args.out,
        config={"model": args.model, "split": args.split, "prompt": prompt},
        split=args.split,
    )
    print(name, out)


if __name__ == "__main__":
    main()
