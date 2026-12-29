"""Where the final models fail: search, classification and extraction on the test data (CPU).

python -m qualitune.eval.errors --encode outputs/hf/qualitune-embeddings/default_s13   # once
python -m qualitune.eval.errors     # writes results/errors.json

The first command stores the vectors of the test complaints. It takes a few minutes on a laptop. The
recall vectors come from `python -m qualitune.demo.build` with the same model.
All numbers describe results that were already final: nothing is tuned on them.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.baselines.retrieval import VehicleIndex
from qualitune.data.pairs import eval_queries
from qualitune.extract import schema
from qualitune.extract.score import GOLD, read_gold

SEED = "s13"
# The owner waits for the parts or the remedy of a recall. Often the faulty part is not named.
WAITS = (
    r"(?i)part[s]?\b.{0,80}(not (yet )?available|unavailable|back.?order)"
    r"|recall.{0,120}(no remedy|remedy (is )?not|not (yet )?available)"
)
KINDS = (
    "same car, same component",
    "same car, other component",
    "same make, same component",
    "same make, other component",
    "other make",
)


def ranks(reciprocal: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
    """Rank of the right recall from its reciprocal rank. 0: not in the top 10."""
    out = np.zeros(len(reciprocal), dtype=np.int64)
    found = reciprocal > 0
    out[found] = np.rint(1 / reciprocal[found]).astype(np.int64)
    return out


def kind(
    make: str, model: str, right: set[str], first: list[dict[str, Any]], labels: set[str]
) -> str:
    """How a wrong first result relates to the complaint's car and to the right recall's labels."""
    same = "same component" if right & labels else "other component"
    if any(v["make"] == make and v["model"] == model for v in first):
        return f"same car, {same}"
    if any(v["make"] == make for v in first):
        return f"same make, {same}"
    return "other make"


def encode_all(model_path: str, data: Path, out: Path) -> None:
    from sentence_transformers import SentenceTransformer

    from qualitune.embed.dense_eval import QUERY_PROMPTS, encode

    model = SentenceTransformer(model_path)
    model.max_seq_length = 512
    q = eval_queries(pl.read_parquet(data / "pairs.parquet"), "test", "cited", seed=13)
    out.parent.mkdir(parents=True, exist_ok=True)
    prompt = QUERY_PROMPTS["BAAI/bge-small-en-v1.5"]
    np.save(out, encode(model, q["text"].to_list(), prompt, 8))


def search(data: Path, results: Path, vectors: Path, recall_vectors: Path) -> dict[str, Any]:
    """What stands first when the right recall does not (text only, one seed)."""
    q = eval_queries(pl.read_parquet(data / "pairs.parquet"), "test", "cited", seed=13)
    recalls = pl.read_parquet(data / "recalls.parquet")
    row_of = {c: i for i, c in enumerate(recalls["campaign"].to_list())}
    labels = [set(x) for x in recalls["labels"].to_list()]
    vehicles = recalls["vehicles"].to_list()
    saved = pl.read_parquet(results / "runs" / f"ret_default_{SEED}_test_queries.parquet").filter(
        (pl.col("tier") == "cited") & (pl.col("system") == "dense")
    )
    if saved["odi_no"].to_list() != q["odi_no"].to_list():
        raise ValueError("the saved run covers other queries")
    rank = ranks(saved["mrr@10"].to_numpy())
    vec = np.load(vectors)
    # int8 with one scale for all values, which does not change a ranking.
    documents = np.fromfile(recall_vectors, dtype=np.int8).reshape(recalls.height, -1)
    sims = vec @ documents.T.astype(np.float32)
    first = sims.argmax(1)
    right = np.array([row_of[c] for c in q["campaign"]])
    better = (sims > sims[np.arange(len(q)), right][:, None]).sum(1) + 1
    agree = float(((better == 1) == (rank == 1)).mean())
    if agree < 0.98:
        raise ValueError(f"the vectors do not reproduce the saved run: {agree:.3f}")
    kinds = np.array(
        [
            kind(make, model, labels[r], vehicles[f], labels[f])
            for make, model, r, f in zip(q["make"], q["model"], right, first, strict=True)
        ]
    )
    groups = {"right recall at rank 2-10": rank > 1, "right recall not in the top 10": rank == 0}
    out: dict[str, Any] = {
        "n": len(q),
        "rank": {
            "1": float((rank == 1).mean()),
            "2-5": float(((rank > 1) & (rank <= 5)).mean()),
            "6-10": float((rank > 5).mean()),
            "not in the top 10": float((rank == 0).mean()),
        },
        "agreement_with_saved_run": agree,
        "rank_when_missed": {
            str(k): float((better[rank == 0] <= k).mean()) for k in (20, 50, 100, 1000)
        },
    }
    index = VehicleIndex(recalls)
    covers = np.array(
        [
            row in index.rows(*car)
            for row, car in zip(
                right, q.select("make", "model", "model_year").iter_rows(), strict=True
            )
        ]
    )
    waits = q["text"].str.contains(WAITS).to_numpy()
    ndcg = saved["ndcg@10"].to_numpy()
    parts = {
        "cited recall covers the car": covers & ~waits,
        "cited recall covers the car, owner waits for parts": covers & waits,
        "cited recall lists other cars or years": ~covers,
    }
    out["groups"] = {
        k: {
            "n": int(m.sum()),
            "ndcg@10": float(ndcg[m].mean()),
            "not in the top 10": float((rank[m] == 0).mean()),
        }
        for k, m in parts.items()
    }
    for name, mask in groups.items():
        n = Counter(kinds[mask & (first != right)].tolist())
        out[f"first result, {name}"] = {k: n[k] for k in KINDS}
    return out


def _part(rows: pl.DataFrame) -> dict[str, float]:
    hits, predicted, actual = (float(rows[c].sum()) for c in ("hits", "predicted", "actual"))
    return {
        "n": rows.height,
        "micro_f1": 2 * hits / (predicted + actual),
        "nothing_right": rows.filter(pl.col("hits") == 0).height / rows.height,
    }


def classification(data: Path, results: Path) -> dict[str, Any]:
    """Groups of complaints that LoRA gets wrong, and how often DeBERTa fails on the same ones."""

    def read(name: str) -> pl.DataFrame:
        return pl.read_parquet(results / "runs" / f"final_{name}_{SEED}_test_queries.parquet")

    text = pl.read_parquet(data / "complaints.parquet", columns=["odi_no", "text", "source"])
    rows = read("lora_full").join(text, on="odi_no", validate="1:1")
    rows = rows.join(read("deberta"), on="odi_no", suffix="_d", validate="1:1")
    waits, hotline = pl.col("text").str.contains(WAITS), pl.col("source") == "EVOQ"
    groups = {
        "all": pl.lit(True),
        "one component": pl.col("actual") == 1,
        "two components": pl.col("actual") == 2,
        "three or more components": pl.col("actual") > 2,
        "phone hotline": hotline,
        "web form and others": ~hotline,
        "waits for recall parts": waits,
        "does not wait for recall parts": ~waits,
    }

    def wrong(end: str = "") -> pl.Expr:
        hits = pl.col(f"hits{end}")
        return (hits < pl.col("actual")) | (hits < pl.col(f"predicted{end}"))

    lora = rows.filter(wrong())
    return {
        "missing_labels": int((rows["actual"] - rows["hits"]).sum()),
        "extra_labels": int((rows["predicted"] - rows["hits"]).sum()),
        "not_fully_right": lora.height / rows.height,
        "deberta_wrong_when_lora_is": lora.filter(wrong("_d")).height / lora.height,
        "groups": {name: _part(rows.filter(mask)) for name, mask in groups.items()},
    }


def extraction(answers: Path, gold_path: Path = GOLD) -> dict[str, Any]:
    """Confusions per fact, as means of the three seeds. Only totals: no label of a complaint."""
    gold = read_gold(gold_path, "test")

    def read(name: str) -> dict[str, schema.Answer | None]:
        lines = (answers / f"{name}_test.jsonl").read_text(encoding="utf-8").splitlines()
        return {r["odi_no"]: schema.parse(r["raw"]) for r in map(json.loads, lines)}

    runs = [read(f"extract_1_7b_s{s}") for s in (13, 14, 15)]
    teacher = read("qwen_14b")
    taught: dict[str, Counter[str]] = {f: Counter() for f in schema.FIELDS[1:]}
    for path in sorted((answers.parent / "silver").glob("*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            answer = schema.parse(json.loads(line)["raw"])
            for f in taught:
                taught[f].update([answer[f]] if answer else [])
    out: dict[str, Any] = {}
    for f in schema.FIELDS:
        got = [[(r[o] or {}).get(f) for r in runs] for o in gold]
        want = [gold[o][f] for o in gold]
        stable = [
            (w, g[0], t[f])
            for w, g, t in zip(want, got, (teacher[o] for o in gold), strict=True)
            if t and g[0] != w and g[0] == g[1] == g[2]
        ]
        out[f] = {
            "wrong": sum(a != w for w, g in zip(want, got, strict=True) for a in g) / len(runs),
            "all_seeds_give_the_same_wrong_answer": len(stable),
            # Counted only where the answer of the teacher is valid.
            "of_these_the_teacher_gives_the_same": sum(s == t for _, s, t in stable),
        }
        if f != "component":
            pairs = Counter(
                f"{w} -> {a}" for w, g in zip(want, got, strict=True) for a in g if a != w
            )
            out[f]["most_frequent"] = {k: n / len(runs) for k, n in pairs.most_common(5)}
            right = Counter(w for w, g in zip(want, got, strict=True) for a in g if a == w)
            out[f]["hand_labels"] = {
                v: {
                    "share": n / len(want),
                    "found": right[v] / n / len(runs),
                    "share_in_training": taught[f][v] / taught[f].total(),
                }
                for v, n in Counter(want).most_common()
                if n >= 10
            }
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--encode", metavar="MODEL", help="store the vectors with this model, then stop")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--vectors", type=Path, default=Path("outputs/errors/vectors.npy"))
    p.add_argument("--recall-vectors", type=Path, default=Path("outputs/demo/data/tuned.bin"))
    p.add_argument(
        "--answers",
        type=Path,
        default=Path("outputs/kaggle/07_extract_train/extraction_train/answers"),
    )
    args = p.parse_args()
    if args.encode:
        encode_all(args.encode, args.data, args.vectors)
        return
    out = {
        "search": search(args.data, args.results, args.vectors, args.recall_vectors),
        "classification": classification(args.data, args.results),
        "extraction": extraction(args.answers),
    }
    text = json.dumps(out, indent=2)
    print(text)
    (args.results / "errors.json").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
