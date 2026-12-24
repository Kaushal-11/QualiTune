"""Turn parsed tables into the modelling corpus, recording how many rows each step removes."""

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial

import polars as pl

from qualitune.data.dedup import duplicate_clusters
from qualitune.data.pii import find_campaigns, has_leak, is_recall_notice, scrub
from qualitune.parallel import map_chunks


@dataclass
class Funnel:
    """Row counts after each step."""

    steps: list[tuple[str, int]] = field(default_factory=list)

    def log(self, name: str, df: pl.DataFrame) -> pl.DataFrame:
        self.steps.append((name, df.height))
        return df


def manufacturer_codes(recalls: pl.DataFrame) -> set[str]:
    """Maker recall codes distinctive enough to mask: letters and digits, 4+ characters.

    Codes that are also model names (F150, CX-5) are excluded.
    """
    codes = recalls["mfr_campaigns"].explode().drop_nulls().str.to_uppercase()
    models = recalls["vehicles"].explode().struct.field("model").drop_nulls().str.to_uppercase()
    known = set(models) | {m.replace("-", "") for m in models}
    return {
        c
        for c in codes
        if len(c) >= 4
        and any(ch.isdigit() for ch in c)
        and any(ch.isalpha() for ch in c)
        and c not in known
        and c.replace("-", "") not in known
    }


def filter_makes(df: pl.DataFrame, top_makes: int, heldout: list[str]) -> pl.DataFrame:
    """Keep the most frequent makes plus the held-out ones, which do not use up a slot."""
    counts = df.filter(~pl.col("make").is_in(heldout))["make"].value_counts(sort=True)
    keep = counts["make"].head(top_makes).to_list() + heldout
    return df.filter(pl.col("make").is_in(keep))


def _scrub_chunk(codes: set[str], texts: Sequence[str]) -> list[tuple[list[str], str, bool, bool]]:
    rows = []
    for t in texts:
        masked = scrub(t, codes)
        rows.append((find_campaigns(t), masked, is_recall_notice(t), has_leak(masked)))
    return rows


def scrub_text(df: pl.DataFrame, codes: set[str]) -> pl.DataFrame:
    """Record cited campaigns, then mask them and any PII. The raw text is dropped."""
    chunks = map_chunks(partial(_scrub_chunk, codes), df["text"].to_list())
    rows = [row for chunk in chunks for row in chunk]
    leaks = sum(r[3] for r in rows)
    if leaks:
        raise ValueError(f"{leaks} complaints still contain a campaign number, its label or a VIN")
    return df.with_columns(
        pl.Series("cited_campaigns", [r[0] for r in rows], dtype=pl.List(pl.String)),
        pl.Series("text", [r[1] for r in rows], dtype=pl.String),
        pl.Series("recall_notice", [r[2] for r in rows], dtype=pl.Boolean),
    )


def flag_duplicates(df: pl.DataFrame, threshold: float) -> pl.DataFrame:
    """Add `duplicate_of`: the earliest complaint in the same near-duplicate cluster, or null."""
    df = df.sort("received_date", "odi_no")
    ids = df["odi_no"]
    first = ids.gather(duplicate_clusters(df["text"].to_list(), threshold))
    return df.with_columns(pl.when(first != ids).then(first).otherwise(None).alias("duplicate_of"))


def sample_corpus(df: pl.DataFrame, target: int, heldout: list[str], seed: int) -> pl.DataFrame:
    """Uniform sample to `target` rows. Held-out makes are always kept in full."""
    held = pl.col("make").is_in(heldout)
    rest = df.filter(~held)
    size = target - (df.height - rest.height)
    if rest.height <= size:
        return df
    return pl.concat([df.filter(held), rest.sample(size, seed=seed)]).sort(
        "received_date", "odi_no"
    )
