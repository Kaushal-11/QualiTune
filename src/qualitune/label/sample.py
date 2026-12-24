"""Draw the hand-labelling batches. Batches are written once and never redrawn."""

from pathlib import Path

import polars as pl

from qualitune.data.noise import flag_issues

COLS = ["odi_no", "make", "model", "model_year", "text", "labels"]


def draw(complaints: pl.DataFrame, gold: Path, seed: int = 13) -> dict[str, int]:
    """extraction: 300 test complaints. noise: 100 random and 100 flagged training complaints."""
    gold.mkdir(parents=True, exist_ok=True)
    targets = {name: gold / f"{name}_batch.parquet" for name in ("extraction", "noise")}
    if existing := [str(p) for p in targets.values() if p.exists()]:
        raise FileExistsError(f"labelling batches already drawn: {existing}")

    labelled = complaints.filter(pl.col("labels").list.len() > 0)
    test = complaints.filter(pl.col("split") == "test")
    test.select(COLS).sample(300, seed=seed).write_parquet(targets["extraction"])

    pool = labelled.filter(pl.col("split") == "train").sample(30_000, seed=seed)
    pool = flag_issues(pool)
    random = pool.sample(100, seed=seed).with_columns(pl.lit("random").alias("stratum"))
    flagged = (
        pool.filter(pl.col("label_issue") & ~pl.col("odi_no").is_in(random["odi_no"].to_list()))
        .sample(100, seed=seed)
        .with_columns(pl.lit("flagged").alias("stratum"))
    )
    # Shuffled together, and the app never shows the stratum, so the check is blind.
    batch = pl.concat([random, flagged]).select(*COLS, "stratum")
    batch.sample(fraction=1.0, shuffle=True, seed=seed).write_parquet(targets["noise"])
    return {"noise_pool": pool.height, "noise_flagged": int(pool["label_issue"].sum())}
