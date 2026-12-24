"""Raw NHTSA files -> corpus, recalls and investigations tables."""

import json
from pathlib import Path
from typing import Any

import polars as pl

from qualitune.data import clean, ingest, pairs, splits
from qualitune.data.pii import scrub
from qualitune.data.taxonomy import add_labels


def run(cfg: Any) -> dict[str, Any]:
    raw, out, results = Path(cfg.raw_dir), Path(cfg.processed_dir), Path(cfg.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    heldout = list(cfg.heldout_makes)
    funnel = clean.Funnel()

    recalls = ingest.load_recalls(raw / Path(cfg.files.recalls).name)
    codes = clean.manufacturer_codes(recalls)
    investigations = ingest.load_investigations(raw / Path(cfg.files.investigations).name)

    rows = ingest.load_complaints([raw / Path(p).name for p in cfg.files.complaints])
    funnel.log("raw rows", rows)
    rows = funnel.log("vehicle rows", rows.filter(pl.col("product_type") == "V"))
    df = funnel.log("unique complaints", ingest.group_complaints(rows))
    df = funnel.log("dated 2015 or later", df.filter(pl.col("received_date").dt.year() >= 2015))
    df = funnel.log("selected makes", clean.filter_makes(df, cfg.top_makes, heldout))
    df = funnel.log("has a component", df.filter(pl.col("components").list.len() > 0))
    enough = pl.col("text").str.count_matches(r"\S+") >= cfg.min_words
    df = funnel.log("enough words", df.filter(enough))
    df = clean.scrub_text(df, codes)
    df = clean.flag_duplicates(df, cfg.near_dup_threshold)
    df = splits.add_splits(
        df,
        date="received_date",
        train_end=cfg.train_end,
        val_year=cfg.val_year,
        heldout_makes=heldout,
        llm_release=cfg.llm_release,
        seed=cfg.seed,
    )
    df = add_labels(df)
    # Trends count owners, so the full table keeps duplicates and recall notices, flagged.
    df.write_parquet(out / "complaints_full.parquet")
    model = funnel.log("not a duplicate", df.filter(pl.col("duplicate_of").is_null()))
    model = funnel.log("reports a failure", model.filter(~pl.col("recall_notice")))
    sample = clean.sample_corpus(model, cfg.target_size, heldout, cfg.seed)
    funnel.log("sampled corpus", sample)

    recalls = recalls.with_columns(
        splits.time_split("report_date", cfg.train_end, cfg.val_year).alias("split"),
        *[
            pl.col(c).map_elements(lambda t: scrub(t, codes), return_dtype=pl.String)
            for c in ("defect", "consequence", "remedy")
        ],
    )

    recalls = add_labels(recalls)
    positives = pairs.build_pairs(model, recalls)

    sample.write_parquet(out / "complaints.parquet")
    # Positives come from every usable complaint, not only the sampled ones.
    keep = ["odi_no", "text", "make", "model", "model_year", "received_date"]
    positives.join(model.select(keep), on="odi_no").write_parquet(out / "pairs.parquet")
    recalls.write_parquet(out / "recalls.parquet")
    investigations.write_parquet(out / "investigations.parquet")

    known = set(recalls["campaign"])
    cited = [any(c in known for c in cs) for cs in model["cited_campaigns"]]
    report: dict[str, Any] = {
        "funnel": dict(funnel.steps),
        "splits": dict(sample["split"].value_counts(sort=True).iter_rows()),
        "post_llm_release": int(sample["post_llm_release"].sum()),
        "recall_campaigns": recalls.height,
        "recall_splits": dict(recalls["split"].value_counts(sort=True).iter_rows()),
        "complaints_citing_known_campaign": sum(cited),
        "pairs": positives.group_by("tier", "split").len().sort("tier", "split").rows(),
        "sample_without_label": int((sample["labels"].list.len() == 0).sum()),
        "complaints_masked": int(df["text"].str.contains("[RECALL_ID]", literal=True).sum()),
        "sha256": {
            f: ingest.sha256(out / f"{f}.parquet") for f in ("complaints", "recalls", "pairs")
        },
    }
    (results / "data_report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report
