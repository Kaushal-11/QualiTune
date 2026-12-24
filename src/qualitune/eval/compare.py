"""Paired comparison of two saved runs over the same queries.

python -m qualitune.eval.compare ret_bge-small-en-v1.5_val emb_default_s13
"""

import argparse
import json
from pathlib import Path
from typing import Any

import polars as pl

from qualitune.eval.bootstrap import paired_test


def compare(
    a: pl.DataFrame, b: pl.DataFrame, tier: str, system_a: str, system_b: str, metric: str
) -> dict[str, Any]:
    """Test whether run `b` beats run `a`. Both must cover exactly the same queries."""

    def pick(df: pl.DataFrame, system: str) -> pl.DataFrame:
        rows = df.filter((pl.col("tier") == tier) & (pl.col("system") == system))
        return rows.select("odi_no", metric)

    left, right = pick(a, system_a), pick(b, system_b)
    both = left.join(right, on="odi_no", suffix="_b")
    if not both.height or not left.height == right.height == both.height:
        raise ValueError(f"query sets differ: {left.height}, {right.height}, {both.height} shared")
    return paired_test(both[metric].to_numpy(), both[f"{metric}_b"].to_numpy())


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--system-a", default="dense")
    p.add_argument("--system-b", default="dense")
    p.add_argument("--metric", default="ndcg@10")
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()
    a, b = (
        pl.read_parquet(args.results / "runs" / f"{n}_queries.parquet") for n in (args.a, args.b)
    )
    for tier in ("cited", "metadata"):
        out = compare(a, b, tier, args.system_a, args.system_b, args.metric)
        print(tier, json.dumps(out))


if __name__ == "__main__":
    main()
