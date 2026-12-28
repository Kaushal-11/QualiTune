"""Score extracted facts against the hand labels (CPU, on the labelling PC).

python -m qualitune.extract.score <folder with answers> --split dev
python -m qualitune.extract.score <folder> --split test --compare qwen_1_7b extract_1_7b \\
    --save results/extraction_test.json

--compare A B tests whether B beats A. Runs that differ only in the seed (B_s13, B_s14, ...) are
averaged first. The saved file holds only totals: no label and no answer to a single complaint.
"""

import argparse
import json
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from qualitune.eval.bootstrap import mean_ci, paired_test
from qualitune.eval.record import git_hash
from qualitune.extract import schema
from qualitune.extract.schema import FIELDS, Answer

GOLD = Path("data/gold/extraction_round1.jsonl")


def read_gold(path: Path, split: str) -> dict[str, Answer]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    gold = {r["odi_no"]: {f: r[f] for f in FIELDS} for r in rows}
    return {odi: gold[odi] | {"component": sorted(gold[odi]["component"])}
            for odi in schema.split_ids(split)}  # fmt: skip


def matches(truth: Sequence[Answer], got: Sequence[Answer | None]) -> npt.NDArray[np.float64]:
    """1 where a field is exactly right. Shape: complaints x fields. Invalid answers get 0."""
    rows = [
        [g is not None and g[f] == t[f] for f in FIELDS] for t, g in zip(truth, got, strict=True)
    ]
    return np.array(rows, dtype=np.float64)


def score(truth: Sequence[Answer], got: Sequence[Answer | None]) -> dict[str, Any]:
    right = matches(truth, got)
    mean, low, high = mean_ci(right.mean(1))
    given = [set(g["component"]) if g else set() for g in got]
    wanted = [set(t["component"]) for t in truth]
    hits = sum(len(a & b) for a, b in zip(given, wanted, strict=True))
    safety = np.array([t["safety_relevant"] for t in truth])
    both = [right[safety == v, 3].mean() for v in ("yes", "no") if (safety == v).any()]
    return {
        "n": len(truth),
        "valid_json": float(np.mean([g is not None for g in got])),
        "field_match": mean,
        "field_match_ci": [low, high],
        "all_four_right": float((right.min(1) == 1).mean()),
        **{f"{f}_match": float(right[:, i].mean()) for i, f in enumerate(FIELDS)},
        "component_f1": 2 * hits / max(1, sum(map(len, given)) + sum(map(len, wanted))),
        "safety_balanced": float(np.mean(both)),  # 0.5 for a model that always says the same
    }


def most_common(truth: Sequence[Answer]) -> Answer:
    """The best constant answer per field: what a model must beat."""
    out: Answer = {}
    for f in FIELDS:
        value = Counter(json.dumps(t[f]) for t in truth).most_common(1)[0][0]
        out[f] = json.loads(value)
    return out


def compare(rows: dict[str, npt.NDArray[np.float64]], a: str, b: str) -> dict[str, Any]:
    """Paired test of field match, B minus A, over the same complaints."""

    def average(name: str) -> tuple[list[str], npt.NDArray[np.float64]]:
        names = [n for n in rows if n == name or re.fullmatch(re.escape(name) + r"_s\d+", n)]
        if not names:
            raise ValueError(f"no answers from {name}")
        return names, np.mean([rows[n].mean(1) for n in names], axis=0)

    (left, x), (right, y) = average(a), average(b)
    return {"a": left, "b": right, **paired_test(x, y)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("answers", type=Path, help="folder with <name>_<split>.jsonl files")
    p.add_argument("--split", choices=["dev", "test"], default="dev")
    p.add_argument("--gold", type=Path, default=GOLD)
    p.add_argument("--compare", nargs=2, action="append", default=[], metavar=("A", "B"))
    p.add_argument("--save", type=Path)
    args = p.parse_args()

    gold = read_gold(args.gold, args.split)
    truth = list(gold.values())
    scores = {"always the most common": score(truth, [most_common(truth)] * len(truth))}
    right = {}
    for path in sorted(args.answers.glob(f"*_{args.split}.jsonl")):
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        raw = {r["odi_no"]: r["raw"] for r in rows}
        if set(raw) != set(gold):
            raise ValueError(f"{path} does not cover exactly the {args.split} complaints")
        name = path.stem.removesuffix(f"_{args.split}")
        got = [schema.parse(raw[odi]) for odi in gold]
        scores[name], right[name] = score(truth, got), matches(truth, got)
    tests = [compare(right, a, b) for a, b in args.compare]
    out = {"split": args.split, "git": git_hash(), "scores": scores, "comparisons": tests}
    text = json.dumps(out, indent=2)
    print(text)
    if args.save:
        args.save.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
