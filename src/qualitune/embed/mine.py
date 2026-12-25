"""Mine hard negatives: recalls the model confuses with the right one, but for another defect.

python -m qualitune.embed.mine --model BAAI/bge-small-en-v1.5 --data ... --out negatives.parquet
"""

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from qualitune.baselines.retrieval import document_text
from qualitune.embed.dense_eval import QUERY_PROMPTS, Float, encode, free_memory


def candidates(
    pairs: pl.DataFrame,
    recalls: pl.DataFrame,
    q_vec: Float,
    d_vec: Float,
    *,
    top: int = 100,
    keep: int = 5,
    max_doc_similarity: float = 0.95,
) -> pl.DataFrame:
    """Up to `keep` negatives per pair, hardest first. Rows of `recalls` and `d_vec` must match.

    A negative shares a component class with the positive. It is skipped when it also covers the
    complaint's vehicle, since it could be a second right answer, or when its text is nearly the
    positive's, as in recalls that replace or expand an earlier one.
    """
    row_of = {c: i for i, c in enumerate(recalls["campaign"])}
    ids = recalls["campaign"].to_list()
    labels = [set(x) for x in recalls["labels"].to_list()]
    vehicles = [{(v["make"], v["model"]) for v in x} for x in recalls["vehicles"].to_list()]
    found: list[tuple[str, str, str, int]] = []
    columns = pairs.select("odi_no", "campaign", "make", "model").rows()
    for q, (odi, campaign, make, model) in enumerate(columns):
        pos = row_of[campaign]
        scores = d_vec @ q_vec[q]
        first = np.argpartition(-scores, min(top, len(scores) - 1))[:top]
        kept = 0
        for i in first[np.argsort(-scores[first], kind="stable")].tolist():
            if (
                i == pos
                or not labels[i] & labels[pos]
                or (make, model) in vehicles[i]
                or float(d_vec[i] @ d_vec[pos]) >= max_doc_similarity
            ):
                continue
            found.append((odi, campaign, ids[i], kept))
            kept += 1
            if kept == keep:
                break
    schema = {
        "odi_no": pl.String, "campaign": pl.String, "negative_campaign": pl.String,
        "position": pl.Int64,
    }  # fmt: skip
    return pl.DataFrame(found, schema=schema, orient="row")


def drop_false_negatives(
    found: pl.DataFrame, positive: Float, negative: Float, margin: float
) -> pl.DataFrame:
    """Keep negatives a cross-encoder scores at least `margin` below the positive."""
    return found.filter(pl.Series(negative <= positive - margin))


def main() -> None:
    from sentence_transformers import CrossEncoder, SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    p.add_argument("--reranker", default="BAAI/bge-reranker-base")
    p.add_argument("--margin", type=float, default=0.1)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()

    # Training recalls only: a validation or test recall must not be seen, even as a negative.
    recalls = pl.read_parquet(args.data / "recalls.parquet").filter(pl.col("split") == "train")
    pairs = pl.read_parquet(args.data / "pairs.parquet").filter(pl.col("split") == "train")
    texts = document_text(recalls)
    model = SentenceTransformer(args.model)
    q_vec = encode(model, pairs["text"].to_list(), QUERY_PROMPTS.get(args.model, ""))
    found = candidates(pairs, recalls, q_vec, encode(model, texts))
    del model
    free_memory()

    doc = dict(zip(recalls["campaign"], texts, strict=True))
    query = dict(zip(pairs["odi_no"], pairs["text"], strict=True))
    scorer = CrossEncoder(args.reranker, max_length=512)

    def score(column: str) -> dict[tuple[str, str], float]:
        unique = found.select("odi_no", column).unique(maintain_order=True).rows()
        out = scorer.predict([(query[o], doc[c]) for o, c in unique], batch_size=64)
        return dict(zip(unique, map(float, out), strict=True))

    pos, neg = score("campaign"), score("negative_campaign")
    positive = np.array([pos[k] for k in found.select("odi_no", "campaign").rows()], np.float32)
    negative = np.array(
        [neg[k] for k in found.select("odi_no", "negative_campaign").rows()], np.float32
    )
    kept = drop_false_negatives(found, positive, negative, args.margin)
    # One negative per pair: the hardest that survived.
    kept = kept.sort("position").unique(["odi_no", "campaign"], keep="first", maintain_order=True)
    kept.write_parquet(args.out)
    print(f"pairs {pairs.height}, candidates {found.height}, pairs with a negative {kept.height}")


if __name__ == "__main__":
    main()
