"""Temporal, held-out-make and random splits."""

import polars as pl


def time_split(date: str, train_end: int, val_year: int) -> pl.Expr:
    """train / val / test from the year of a date column. Null dates stay null."""
    year = pl.col(date).dt.year()
    return (
        pl.when(year <= train_end)
        .then(pl.lit("train"))
        .when(year <= val_year)
        .then(pl.lit("val"))
        .when(year > val_year)
        .then(pl.lit("test"))
    )


def add_splits(
    df: pl.DataFrame,
    *,
    date: str,
    train_end: int,
    val_year: int,
    heldout_makes: list[str],
    llm_release: str,
    seed: int,
) -> pl.DataFrame:
    """Add `split`, `split_random` and `post_llm_release`.

    `split_random` keeps the temporal split's proportions and exists only to measure how much
    a random split inflates scores. Held-out makes are excluded from both.
    """
    held = pl.col("make").is_in(heldout_makes)
    df = df.with_columns(
        pl.when(held)
        .then(pl.lit("heldout_make"))
        .otherwise(time_split(date, train_end, val_year))
        .alias("split"),
        (pl.col(date) >= pl.lit(llm_release).str.to_date()).alias("post_llm_release"),
    )
    shuffled = pl.col("split").shuffle(seed=seed).over("split_is_heldout")
    return (
        df.with_columns((pl.col("split") == "heldout_make").alias("split_is_heldout"))
        .with_columns(shuffled.alias("split_random"))
        .drop("split_is_heldout")
    )
