"""Entry point: python -m qualitune.cli stage=data"""

import json
from pathlib import Path
from typing import Any

import hydra
import polars as pl
from omegaconf import DictConfig

CONFIG_DIR = str(Path(__file__).resolve().parents[2] / "configs")


def run_stage(stage: str, d: DictConfig) -> dict[str, Any]:
    processed, results = Path(d.processed_dir), Path(d.results_dir)
    if stage in {"download", "data"}:
        from qualitune.data import ingest, pipeline

        files = [*d.files.complaints, d.files.recalls, d.files.investigations]
        pinned = ingest.download(d.base_url, files, Path(d.raw_dir), Path("data/snapshot.json"))
        return pipeline.run(d) if stage == "data" else dict(pinned)
    if stage == "baseline_cls":
        from qualitune.baselines import run

        return run.classification(processed, results, d.seed)
    if stage == "baseline_ret":
        from qualitune.baselines import run

        return run.recall_search(processed, results, d.seed)
    if stage == "final":
        from qualitune.baselines import run

        return run.final(processed, results, d.seed)
    if stage == "gold":
        from qualitune.label import sample

        return dict(
            sample.draw(pl.read_parquet(processed / "complaints.parquet"), Path(d.gold_dir))
        )
    raise ValueError(f"unknown stage: {stage}")


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="config")
def main(cfg: DictConfig) -> None:
    print(json.dumps(run_stage(cfg.stage, cfg.data), indent=2))


if __name__ == "__main__":
    main()
