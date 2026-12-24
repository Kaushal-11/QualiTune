"""Component classes and the closed answer sets of the extraction task."""

from functools import cache
from pathlib import Path
from typing import Any

import polars as pl
import yaml

PATH = Path(__file__).resolve().parents[3] / "configs" / "taxonomy.yaml"


@cache
def load() -> dict[str, Any]:
    data: dict[str, Any] = yaml.safe_load(PATH.read_text(encoding="utf-8"))
    return data


def classes() -> list[str]:
    return sorted(load()["components"])


@cache
def _lookup() -> dict[str, str]:
    return {code: cls for cls, codes in load()["components"].items() for code in codes}


def add_labels(df: pl.DataFrame) -> pl.DataFrame:
    """Add `labels`: sorted classes for the `components` codes, empty when none is mapped."""
    top = pl.element().str.split(":").list.first().str.strip_chars()
    mapped = top.replace_strict(_lookup(), default=None, return_dtype=pl.String)
    return df.with_columns(
        pl.col("components").list.eval(mapped.drop_nulls().unique().sort()).alias("labels")
    )
