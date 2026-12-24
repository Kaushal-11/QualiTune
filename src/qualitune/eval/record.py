"""One JSON file per run, tied to the code and data that produced it."""

import json
import subprocess
from pathlib import Path
from typing import Any

import polars as pl


def git_hash() -> str:
    def git(*args: str) -> str:
        r = subprocess.run(["git", *args], capture_output=True, text=True, check=False)
        return r.stdout.strip()

    head = git("rev-parse", "--verify", "-q", "HEAD") or "uncommitted"
    return head + ("-dirty" if git("status", "--porcelain", "--", "src", "configs") else "")


def save_run(name: str, metrics: dict[str, Any], config: dict[str, Any], results: Path) -> None:
    data = json.loads((results / "data_report.json").read_text())["sha256"]
    out = results / "runs" / f"{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    run = {"name": name, "git": git_hash(), "data": data, "config": config, "metrics": metrics}
    out.write_text(json.dumps(run, indent=2) + "\n")


def save_queries(name: str, scores: pl.DataFrame, results: Path) -> None:
    """Per-query scores (complaint ids and numbers, no text) for paired tests."""
    out = results / "runs" / f"{name}_queries.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    scores.write_parquet(out)
