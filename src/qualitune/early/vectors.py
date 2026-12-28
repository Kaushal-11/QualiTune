"""Turn every complaint that counts for early warning into a vector (GPU).

python -m qualitune.early.vectors --model BAAI/bge-small-en-v1.5 --name untuned \
    --data /kaggle/input/... --out /kaggle/working/vectors
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.early.trend import events
from qualitune.embed.dense_eval import QUERY_PROMPTS, Float, encode
from qualitune.eval.record import git_hash

PROMPT = QUERY_PROMPTS["BAAI/bge-small-en-v1.5"]  # complaints were the queries in training


def texts(data: Path) -> pl.DataFrame:
    """The complaints counted by `trend.events`, ordered by id."""
    complaints = pl.read_parquet(data / "complaints_full.parquet")
    used = events(complaints).select("odi_no").unique()
    return complaints.select("odi_no", "text").join(used, on="odi_no", how="semi").sort("odi_no")


def shrink(vec: Float) -> npt.NDArray[np.int8]:
    """One byte per value. Each vector has its own scale, which a cosine does not notice."""
    top = np.abs(vec).max(1, keepdims=True)
    return np.asarray(np.round(vec * (127 / top)), dtype=np.int8)


def load(folder: Path, name: str, ids: list[str]) -> Float:
    """Unit-length vectors for the given complaints, in their order."""
    saved = pl.read_parquet(folder / f"{name}_ids.parquet").with_row_index("row")
    rows = pl.DataFrame({"odi_no": ids}).join(
        saved, on="odi_no", how="left", maintain_order="left"
    )["row"]
    if rows.null_count():
        raise ValueError(f"{rows.null_count()} complaints have no vector in {folder}")
    vec = np.load(folder / f"{name}.npy", mmap_mode="r")[rows.to_numpy()].astype(np.float32)
    return np.asarray(vec / np.linalg.norm(vec, axis=1, keepdims=True), dtype=np.float32)


def run(model: Any, rows: pl.DataFrame, chunk: int = 20_000, batch_size: int = 128) -> Any:
    """Vectors in the order of `rows`, one byte per value."""
    out, start = [], time.time()
    for at in range(0, rows.height, chunk):
        part = rows["text"][at : at + chunk].to_list()
        out.append(shrink(encode(model, part, PROMPT, batch_size)))
        done = at + len(part)
        left = (time.time() - start) / done * (rows.height - done) / 60
        print(f"{done:,}/{rows.height:,}, about {left:.0f} minutes left", flush=True)
    return np.concatenate(out)


def main() -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--sample", type=int, help="only this many random complaints, to measure speed")
    args = p.parse_args()

    rows = texts(args.data)
    total = rows.height
    if args.sample:
        rows = rows.sample(min(args.sample, total), seed=13)
    model = SentenceTransformer(args.model)
    model.max_seq_length = min(model.max_seq_length or 512, 512)
    if torch.cuda.is_available():
        model.half()
    start = time.time()
    vec = run(model, rows)
    speed = rows.height / (time.time() - start)
    if len(vec) != rows.height or not np.abs(vec).max(1).all():
        raise ValueError("a vector is missing or empty")

    args.out.mkdir(parents=True, exist_ok=True)
    np.save(args.out / f"{args.name}.npy", vec)
    rows.select("odi_no").write_parquet(args.out / f"{args.name}_ids.parquet")
    info = {
        "model": args.model, "git": git_hash(), "n": len(vec), "total": total,
        "dim": int(vec.shape[1]), "complaints_per_second": round(speed, 1),
    }  # fmt: skip
    # Written last: it marks the run as complete.
    (args.out / f"{args.name}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    main()
