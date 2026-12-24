"""Download NHTSA flat files and parse them into typed tables."""

import hashlib
import json
import zipfile
import zlib
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import requests

# Zero-based positions in the NHTSA layouts (CMPL.txt, RCL.txt, INV.txt). Columns holding personal
# data (city, VIN, dealer contact, operator name) are deliberately never read.
COMPLAINT_COLS = {
    0: "cmpl_id", 1: "odi_no", 3: "make", 4: "model", 5: "model_year", 6: "crash", 7: "fail_date",
    8: "fire", 9: "injured", 10: "deaths", 11: "component", 16: "received_date", 17: "miles",
    19: "text", 20: "source", 45: "product_type",
}  # fmt: skip
RECALL_COLS = {
    0: "record_id", 1: "campaign", 2: "make", 3: "model", 4: "model_year", 5: "mfr_campaign",
    6: "component", 10: "product_type", 11: "affected", 15: "report_date", 19: "defect",
    20: "consequence", 21: "remedy",
}  # fmt: skip
INVESTIGATION_COLS = {
    0: "action_no", 1: "make", 2: "model", 3: "model_year", 4: "component", 6: "open_date",
    7: "close_date", 8: "campaign", 9: "subject", 10: "summary",
}  # fmt: skip


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def verify_zip(path: Path) -> None:
    """Raise if the archive is truncated or corrupt."""
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
    except (zipfile.BadZipFile, zlib.error) as e:
        raise ValueError(f"{path} is not a complete zip archive") from e
    if bad:
        raise ValueError(f"{path} is corrupt at {bad}")


def download(base_url: str, files: Sequence[str], raw_dir: Path, manifest: Path) -> dict[str, str]:
    """Fetch missing files, and fail if a file differs from the recorded snapshot."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    pinned: dict[str, str] = json.loads(manifest.read_text()) if manifest.exists() else {}
    for rel in files:
        name = Path(rel).name
        target = raw_dir / name
        if not target.exists():
            part = target.with_name(name + ".part")
            with requests.get(f"{base_url}/{rel}", stream=True, timeout=60) as r:
                r.raise_for_status()
                with part.open("wb") as f:
                    for block in r.iter_content(1 << 20):
                        f.write(block)
            verify_zip(part)
            part.replace(target)
        digest = sha256(target)
        if pinned.setdefault(name, digest) != digest:
            raise ValueError(f"{name} does not match the pinned snapshot in {manifest}")
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(pinned, indent=2) + "\n")
    return pinned


def read_flat(path: Path, columns: dict[int, str]) -> pl.DataFrame:
    """Read selected columns of a headerless, unquoted, tab-delimited file (zipped or plain)."""
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            members = [m for m in z.namelist() if m.lower().endswith(".txt")]
            if len(members) != 1:
                raise ValueError(f"expected one .txt in {path}, found {members}")
            raw = z.read(members[0])
    else:
        raw = path.read_bytes()
    df = pl.read_csv(
        raw,
        separator="\t",
        has_header=False,
        quote_char=None,
        infer_schema=False,
        encoding="utf8-lossy",
        truncate_ragged_lines=True,
        columns=sorted(columns),
    )
    df.columns = [columns[i] for i in sorted(columns)]
    return df.with_columns(pl.all().str.strip_chars().replace("", None))


def _dates(*names: str) -> list[pl.Expr]:
    return [pl.col(n).str.to_date("%Y%m%d", strict=False) for n in names]


def load_complaints(paths: Sequence[Path]) -> pl.DataFrame:
    """One row per complaint and component, as published."""
    df = pl.concat([read_flat(p, COMPLAINT_COLS) for p in paths])
    return df.with_columns(
        *_dates("fail_date", "received_date"),
        pl.col("model_year", "injured", "deaths", "miles").cast(pl.Int64, strict=False),
        pl.col("crash", "fire") == "Y",
    ).with_columns(pl.col("model_year").replace(9999, None))


def group_complaints(rows: pl.DataFrame) -> pl.DataFrame:
    """One row per complaint: components become a sorted list, the multi-label target."""
    return (
        rows.filter(pl.col("odi_no").is_not_null() & pl.col("text").is_not_null())
        .sort("cmpl_id")
        .group_by("odi_no", maintain_order=True)
        .agg(
            pl.col("make", "model", "model_year", "fail_date", "miles", "source").first(),
            pl.col("received_date").min(),
            pl.col("text").sort_by(pl.col("text").str.len_chars(), descending=True).first(),
            pl.col("component").drop_nulls().unique().sort().alias("components"),
            pl.col("crash", "fire").any(),
            pl.col("injured", "deaths").max(),
        )
    )


def load_recalls(path: Path) -> pl.DataFrame:
    """One document per vehicle campaign, with every affected make/model/year."""
    rows = read_flat(path, RECALL_COLS).with_columns(
        *_dates("report_date"),
        pl.col("model_year", "affected").cast(pl.Int64, strict=False),
    )
    return (
        rows.filter(
            (pl.col("product_type") == "V")
            & pl.col("campaign").is_not_null()
            & pl.col("defect").is_not_null()
        )
        .sort("record_id")
        .group_by("campaign", maintain_order=True)
        .agg(
            pl.struct("make", "model", "model_year").unique(maintain_order=True).alias("vehicles"),
            pl.col("mfr_campaign").drop_nulls().unique().sort().alias("mfr_campaigns"),
            pl.col("component").drop_nulls().unique().sort().alias("components"),
            pl.col("report_date").min(),
            pl.col("affected").max(),
            pl.col("defect", "consequence", "remedy").first(),
        )
    )


def load_investigations(path: Path) -> pl.DataFrame:
    return read_flat(path, INVESTIGATION_COLS).with_columns(
        *_dates("open_date", "close_date"), pl.col("model_year").cast(pl.Int64, strict=False)
    )
