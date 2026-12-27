"""F1 by amount of training data, LoRA against TF-IDF, from the saved runs.

python -m qualitune.eval.learning_curve     # prints the numbers, writes docs/learning_curve.svg
"""

import json
from math import log
from pathlib import Path

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.eval.bootstrap import statistic_ci

Curve = dict[int, float]
TFIDF = ["cls_tfidf_n1000", "cls_tfidf_n5000", "cls_tfidf_n20000", "cls_tfidf_val"]
# The 5,000 runs come from the comparison of settings, scored on 3,000 validation complaints.
LORA = [
    "lora_n1000_s13", "lora_default_s13", "lora_default_s14", "lora_default_s15",
    "lora_n20000_s13", "lora_full_s13", "lora_full_s14",
]  # fmt: skip
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"


def read(names: list[str], results: Path) -> Curve:
    """Micro F1 by training size, averaged over seeds."""
    scores: dict[int, list[float]] = {}
    for name in names:
        m = json.loads((results / "runs" / f"{name}.json").read_text())["metrics"]
        scores.setdefault(m["n_train"], []).append(m["micro_f1"])
    return {n: float(np.mean(s)) for n, s in sorted(scores.items())}


def f1_gain(a: str, b: str, results: Path) -> tuple[float, float, float]:
    """Micro F1 of run b minus run a on the same complaints, with its 95% interval."""

    def counts(name: str) -> pl.DataFrame:
        return pl.read_parquet(results / "runs" / f"{name}_queries.parquet")

    left, right = counts(a), counts(b)
    both = left.join(right, on=["odi_no", "actual"], suffix="_b")
    if not left.height == right.height == both.height:
        raise ValueError(f"complaints differ: {left.height}, {right.height}, {both.height} shared")
    x = both.select("hits", "predicted", "hits_b", "predicted_b", "actual").to_numpy()

    def gain(i: npt.NDArray[np.int64]) -> float:
        hits, predicted, hits_b, predicted_b, actual = x[i].sum(0)
        return float(2 * hits_b / (predicted_b + actual) - 2 * hits / (predicted + actual))

    return statistic_ci(gain, len(x))


def draw_svg(lora: Curve, tfidf: Curve) -> str:
    """A line chart with a log scale for the training size."""
    left, right, top, bottom = 64, 575, 92, 340
    sizes = sorted(lora)
    lo, hi = 0.5, 0.8

    def x(n: int) -> float:
        return left + 16 + (right - left - 32) * log(n / sizes[0]) / log(sizes[-1] / sizes[0])

    def y(v: float) -> float:
        return bottom - (bottom - top) * (v - lo) / (hi - lo)

    def text(at_x: float, at_y: float, s: str, extra: str = "") -> str:
        return f'<text x="{at_x:.1f}" y="{at_y:.1f}" {extra or f"""fill="{MUTED}" """}>{s}</text>'

    ends = ", ".join(f"{n:,}: LoRA {lora[n]:.3f}, TF-IDF {tfidf[n]:.3f}" for n in sizes)
    out = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 400" role="img" '
        'font-family="system-ui, -apple-system, Segoe UI, Helvetica, Arial, sans-serif" '
        'font-size="13">',
        f"<title>Micro F1 by number of training complaints. {ends}</title>",
        f'<rect width="760" height="400" rx="6" fill="{SURFACE}"/>',
        text(24, 34, "LoRA needs far less labelled data than TF-IDF",
             f'fill="{INK}" font-size="17" font-weight="600"'),
        text(24, 56, "Micro F1 on 2023 validation complaints, by number of training complaints"),
    ]  # fmt: skip
    for v in (0.5, 0.6, 0.7, 0.8):
        out.append(f'<path d="M{left} {y(v):.1f}H{right}" stroke="{GRID}"/>')
        out.append(text(left - 10, y(v) + 4, f"{v:.1f}", f'fill="{MUTED}" text-anchor="end"'))
    for n in sizes:
        out.append(text(x(n), bottom + 24, f"{n:,}", f'fill="{MUTED}" text-anchor="middle"'))
    middle = (left + right) / 2
    label = "Training complaints (log scale)"
    out.append(text(middle, bottom + 46, label, f'fill="{MUTED}" text-anchor="middle"'))
    for name, curve, color in (
        ("Qwen3-1.7B + LoRA", lora, "#257de0"),
        ("TF-IDF", tfidf, "#f47230"),
    ):
        path = "L".join(f"{x(n):.1f} {y(curve[n]):.1f}" for n in sizes)
        out.append(
            f'<path d="M{path}" fill="none" stroke="{color}" stroke-width="2" '
            'stroke-linejoin="round" stroke-linecap="round"/>'
        )
        for n in sizes:
            out.append(
                f'<circle cx="{x(n):.1f}" cy="{y(curve[n]):.1f}" r="5" fill="{color}" '
                f'stroke="{SURFACE}" stroke-width="2"/>'
            )
        end = curve[sizes[-1]]
        out.append(text(right + 4, y(end) + 4, f"{name} {end:.3f}", f'fill="{INK}"'))
    return "\n".join([*out, "</svg>"]) + "\n"


def main(results: Path = Path("results"), out: Path = Path("docs/learning_curve.svg")) -> None:
    lora, tfidf = read(LORA, results), read(TFIDF, results)
    for n in sorted(lora):
        print(f"{n:>8,}  TF-IDF {tfidf[n]:.3f}  LoRA {lora[n]:.3f}")
    for a, b in (
        ("cls_tfidf_val", "lora_full_s13"),
        ("cls_tfidf_val", "lora_full_s14"),
        ("cls_tfidf_val", "lora_n20000_s13"),
    ):
        gain, low, high = f1_gain(a, b, results)
        print(f"{b} minus {a}: {gain:+.3f} ({low:+.3f} to {high:+.3f})")
    out.write_text(draw_svg(lora, tfidf), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
