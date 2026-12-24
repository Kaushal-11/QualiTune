"""Fine-tune a sentence-embedding model on complaint-to-recall pairs (GPU).

python -m qualitune.embed.train embed=hard_negatives negatives=negatives.parquet seed=13
"""

import time
from pathlib import Path
from typing import Any

import hydra
import polars as pl
from omegaconf import DictConfig, OmegaConf

from qualitune.baselines.retrieval import document_text
from qualitune.cli import CONFIG_DIR
from qualitune.data.pairs import eval_queries
from qualitune.embed.dense_eval import QUERY_PROMPTS, score_model


def training_rows(
    pairs: pl.DataFrame,
    recalls: pl.DataFrame,
    *,
    tiers: list[str],
    per_campaign: int,
    seed: int,
    negatives: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Columns anchor, positive and, with mined negatives, negative. Training split only."""
    missing = set(tiers) - set(pairs["tier"].unique())
    if missing:
        raise ValueError(f"no pairs for tiers {sorted(missing)}")
    train_recalls = recalls.filter(pl.col("split") == "train")
    documents = train_recalls.select(
        "campaign", pl.Series("positive", document_text(train_recalls))
    )
    rows = (
        pairs.filter((pl.col("split") == "train") & pl.col("tier").is_in(tiers))
        .sort("odi_no", "campaign")
        .sample(fraction=1.0, shuffle=True, seed=seed)
        .filter(pl.int_range(pl.len()).over("campaign") < per_campaign)
        .join(documents, on="campaign", how="inner", maintain_order="left")
        .rename({"text": "anchor"})
    )
    if negatives is None:
        return rows.select("anchor", "positive")
    docs = documents.rename({"campaign": "negative_campaign", "positive": "negative"})
    mined = negatives.join(docs, on="negative_campaign", how="inner")
    return rows.join(mined, on=["odi_no", "campaign"], how="inner", maintain_order="left").select(
        "anchor", "positive", "negative"
    )


def build_loss(model: Any, cfg: DictConfig) -> Any:
    from sentence_transformers.sentence_transformer import losses

    if cfg.loss == "mnrl":
        loss = losses.MultipleNegativesRankingLoss(model)
    elif cfg.loss == "cached_mnrl":
        loss = losses.CachedMultipleNegativesRankingLoss(model, mini_batch_size=cfg.mini_batch_size)
    else:
        raise ValueError(f"unknown loss: {cfg.loss}")
    if cfg.matryoshka_dims:
        loss = losses.MatryoshkaLoss(model, loss, matryoshka_dims=list(cfg.matryoshka_dims))
    return loss


def validation(pairs: pl.DataFrame, recalls: pl.DataFrame, prompt: str, seed: int) -> Any:
    """nDCG@10 on cited validation pairs over the full recall corpus, for checkpoint selection."""
    from sentence_transformers.sentence_transformer.evaluation import InformationRetrievalEvaluator

    q = eval_queries(pairs, "val", "cited", seed)
    return InformationRetrievalEvaluator(
        queries=dict(zip(q["odi_no"], q["text"], strict=True)),
        corpus=dict(zip(recalls["campaign"], document_text(recalls), strict=True)),
        relevant_docs={o: {c} for o, c in q.select("odi_no", "campaign").rows()},
        name="val",
        batch_size=64,
        query_prompt=prompt or None,
        write_csv=False,
    )


def run(cfg: DictConfig) -> dict[str, Any]:
    import torch
    from datasets import Dataset
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer
    from sentence_transformers.sentence_transformer.training_args import (
        BatchSamplers,
        SentenceTransformerTrainingArguments,
    )

    e, data = cfg.embed, Path(cfg.data_dir)
    if e.hard_negatives and not cfg.negatives:
        raise ValueError("embed.hard_negatives needs negatives=<parquet>")
    pairs = pl.read_parquet(data / "pairs.parquet")
    recalls = pl.read_parquet(data / "recalls.parquet")
    pool = pairs
    if cfg.synthetic:
        extra = pl.read_parquet(cfg.synthetic).select(pairs.columns)
        pool = pl.concat([pairs, extra], how="vertical_relaxed")
    rows = training_rows(
        pool,
        recalls,
        tiers=list(e.tiers),
        per_campaign=e.per_campaign,
        seed=cfg.seed,
        negatives=pl.read_parquet(cfg.negatives) if e.hard_negatives else None,
    )

    cuda = torch.cuda.is_available()
    model = SentenceTransformer(e.model)
    eval_length = min(model.max_seq_length or 512, 512)
    model.max_seq_length = min(e.max_seq_length, eval_length)
    prompt = QUERY_PROMPTS.get(e.model, "")
    name = f"emb_{e.name}_s{cfg.seed}"
    out = Path(cfg.output_dir) / name
    trainer = SentenceTransformerTrainer(
        model=model,
        args=SentenceTransformerTrainingArguments(
            output_dir=str(out / "checkpoints"),
            num_train_epochs=e.epochs,
            max_steps=cfg.max_steps,
            per_device_train_batch_size=e.batch_size,
            learning_rate=e.learning_rate,
            warmup_steps=e.warmup,
            # Never two copies of a recall in one batch: the second would be a false negative.
            batch_sampler=BatchSamplers.NO_DUPLICATES,
            prompts={"anchor": prompt} if prompt else None,
            fp16=cuda,
            eval_strategy="epoch",
            save_strategy="epoch",
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="eval_val_cosine_ndcg@10",
            greater_is_better=True,
            logging_steps=50,
            report_to=cfg.report_to,
            run_name=name,
            seed=cfg.seed,
        ),
        train_dataset=Dataset.from_dict(rows.to_dict(as_series=False)),
        loss=build_loss(model, e),
        evaluator=validation(pairs, recalls, prompt, cfg.seed),
    )
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    trainer.train()
    seconds = time.time() - start
    peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else None

    model.max_seq_length = eval_length  # same input length as the untuned baselines
    model.save_pretrained(str(out / "model"))
    history = [
        h["eval_val_cosine_ndcg@10"] for h in trainer.state.log_history
        if "eval_val_cosine_ndcg@10" in h
    ]  # fmt: skip
    config: dict[str, Any] = {
        "seed": cfg.seed,
        "split": "val",
        **OmegaConf.to_container(e, resolve=True),  # type: ignore[dict-item]
    }
    cost = {
        "n_train": rows.height,
        "train_seconds": round(seconds, 1),
        "peak_vram_gb": round(peak, 2) if peak is not None else None,
        "val_ndcg_by_epoch": history,
    }
    return score_model(
        model, name, prompt, recalls, pairs, Path(cfg.results_dir), config=config, extra=cost
    )


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="train_embed")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
