"""Complaint-to-recall positives.

cited:    the owner quotes exactly one known campaign, whose make matches the vehicle.
metadata: exactly one campaign has the same make/model/year and a shared component class, and
          was reported within a year after the complaint.

A pair is kept only when the campaign and the complaint fall in the same time split, so no
recall used in training is a validation or test target.
"""

import polars as pl


def eval_queries(
    pairs: pl.DataFrame, split: str, tier: str, seed: int, per_campaign: int = 20, limit: int = 3000
) -> pl.DataFrame:
    """Evaluation queries, capped per campaign because a few recalls draw most complaints."""
    q = pairs.filter((pl.col("split") == split) & (pl.col("tier") == tier)).sort("odi_no")
    q = q.sample(fraction=1.0, shuffle=True, seed=seed)
    q = q.filter(pl.int_range(pl.len()).over("campaign") < per_campaign)
    return q.head(limit)


def _same_split(pairs: pl.DataFrame) -> pl.DataFrame:
    held = pl.col("split") == "heldout_make"
    return pairs.filter(held | (pl.col("split") == pl.col("recall_split")))


def _one_campaign(pairs: pl.DataFrame) -> pl.DataFrame:
    return pairs.filter(pl.col("campaign").n_unique().over("odi_no") == 1).unique(
        "odi_no", maintain_order=True
    )


def cited_pairs(complaints: pl.DataFrame, recalls: pl.DataFrame) -> pl.DataFrame:
    """Complaints that quote exactly one known campaign, whatever its split."""
    makes = (
        recalls.select("campaign", pl.col("split").alias("recall_split"), "vehicles")
        .explode("vehicles")
        .unnest("vehicles")
        .select("campaign", "make", "recall_split")
        .unique()
    )
    return _one_campaign(
        complaints.select("odi_no", "make", "split", pl.col("cited_campaigns").alias("campaign"))
        .explode("campaign")
        .drop_nulls("campaign")
        .filter(pl.col("campaign").is_in(recalls["campaign"].to_list()))
    ).join(makes, on=["campaign", "make"], how="inner")


def build_pairs(complaints: pl.DataFrame, recalls: pl.DataFrame) -> pl.DataFrame:
    """Columns: odi_no, campaign, split, tier. Both inputs need `labels`."""
    vehicles = (
        recalls.select(
            "campaign",
            "report_date",
            pl.col("split").alias("recall_split"),
            pl.col("labels").alias("recall_labels"),
            "vehicles",
        )
        .explode("vehicles")
        .unnest("vehicles")
    )
    keep = ["odi_no", "campaign", "split", "recall_split"]

    cited = cited_pairs(complaints, recalls)

    lag = (pl.col("report_date") - pl.col("received_date")).dt.total_days()
    metadata = _one_campaign(
        complaints.filter(pl.col("cited_campaigns").list.len() == 0)
        .select("odi_no", "make", "model", "model_year", "received_date", "split", "labels")
        .join(vehicles, on=["make", "model", "model_year"], how="inner")
        .filter(lag.is_between(0, 365))
        .filter(pl.col("labels").list.set_intersection("recall_labels").list.len() > 0)
    )
    return pl.concat(
        [
            _same_split(cited).select(keep).with_columns(pl.lit("cited").alias("tier")),
            _same_split(metadata).select(keep).with_columns(pl.lit("metadata").alias("tier")),
        ]
    ).drop("recall_split")
