"""DeBERTa-v3-base for component classification: the usual fine-tuned encoder (GPU).

python -m qualitune.baselines.deberta --data ... --seed 13

Trained on the same complaints as the LoRA runs. The threshold comes from validation, and the test
and held-out makes are scored in the same run.
"""

import argparse
import time
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from qualitune.data.taxonomy import classes
from qualitune.embed.dense_eval import free_memory
from qualitune.eval import classification, final, metrics
from qualitune.eval.record import save_queries, save_run
from qualitune.lora.train import draw, optimise

MODEL = "microsoft/deberta-v3-base"


def forward(model: Any, rows: list[list[int]], pad: int) -> Any:
    """One score per class, in float32."""
    import torch

    device = model.device
    width = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device)
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        return model(input_ids=ids, attention_mask=mask).logits.float()


def predict(model: Any, rows: list[list[int]], pad: int, batch_size: int) -> metrics.Float:
    """Probability per class. The batch is halved when the GPU runs out of memory."""
    import torch

    model.eval()
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))  # longest first
    out, start = np.zeros((len(rows), len(classes()))), 0
    while start < len(order):
        part = order[start : start + batch_size]
        try:
            with torch.inference_mode():
                got = forward(model, [rows[i] for i in part], pad).sigmoid()
            out[part] = got.cpu().numpy()
            start += len(part)
            continue
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
        batch_size //= 2
        free_memory()
        print(f"out of GPU memory, retrying with batch size {batch_size}", flush=True)
    return out


def main() -> None:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--n-train", type=int)
    p.add_argument("--epochs", type=float, default=2)
    p.add_argument("--learning-rate", type=float, default=2e-5)
    p.add_argument("--max-text-tokens", type=int, default=384)
    p.add_argument("--eval-limit", type=int, help="first complaints of every split, for tests")
    args = p.parse_args()

    settings = {
        "learning_rate": args.learning_rate, "epochs": args.epochs, "warmup": 0.05,
        "batch_size": 16, "micro_batch": 16,
    }  # fmt: skip
    cfg = OmegaConf.create({"seed": args.seed, "max_steps": -1, "save_every": 0, "lora": settings})
    complaints = pl.read_parquet(args.data / "complaints.parquet")
    train = draw(complaints, "train", args.n_train)
    torch.manual_seed(args.seed)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    # The published weights are in float16, which cannot be trained directly.
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=len(classes()), dtype=torch.float32
    )
    cuda = torch.cuda.is_available()
    if cuda:
        model.to("cuda")
    pad = tokenizer.pad_token_id

    def encode(rows: pl.DataFrame) -> list[list[int]]:
        ids: list[list[int]] = tokenizer(
            rows["text"].to_list(), truncation=True, max_length=args.max_text_tokens
        )["input_ids"]
        return ids

    ids = encode(train)
    target = torch.tensor(
        classification.indicator(train["labels"].to_list()), dtype=torch.float32,
        device=model.device,
    )  # fmt: skip

    def loss(part: list[int]) -> Any:
        logits = forward(model, [ids[i] for i in part], pad)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, target[part])

    out = {"n_train": train.height, **optimise(model, [len(r) for r in ids], loss, cfg)}
    out["peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None
    free_memory()

    name, config = f"deberta_s{args.seed}", {"model": args.model, "seed": args.seed, **settings}
    config["max_text_tokens"] = args.max_text_tokens
    val = draw(complaints, "val", args.eval_limit)
    start = time.time()
    prob = predict(model, encode(val), pad, 64)
    out["eval_samples_per_second"] = round(val.height / (time.time() - start), 2)
    truth = classification.indicator(val["labels"].to_list())
    out |= classification.score(truth, prob)
    threshold = out["threshold"]
    save_queries(f"cls_{name}", classification.counts(val, truth, prob, threshold), args.results)
    save_run(f"cls_{name}", out, {**config, "split": "val"}, args.results)
    print({k: v for k, v in out.items() if k != "per_class_f1"}, flush=True)
    for split in final.SPLITS:
        rows = draw(complaints, split, args.eval_limit)
        prob = predict(model, encode(rows), pad, 64)
        final.save(name, split, rows, prob, threshold, config, args.results)


if __name__ == "__main__":
    main()
