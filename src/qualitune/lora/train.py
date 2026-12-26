"""Train a LoRA adapter for component classification, or score the base model (GPU).

python -m qualitune.lora.train lora=default seed=13
python -m qualitune.lora.train lora=zero_shot
"""

import math
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import hydra
import numpy as np
import polars as pl
from omegaconf import DictConfig, OmegaConf

from qualitune.cli import CONFIG_DIR
from qualitune.embed.dense_eval import free_memory
from qualitune.eval import classification, metrics
from qualitune.eval.record import save_queries, save_run
from qualitune.lora import prompt

DATA_SEED = 13  # which complaints are used never depends on the training seed


def draw(complaints: pl.DataFrame, split: str, limit: int | None) -> pl.DataFrame:
    """Labelled complaints of one split in a fixed random order, so smaller sets are nested."""
    rows = complaints.filter((pl.col("split") == split) & (pl.col("labels").list.len() > 0))
    rows = rows.sort("odi_no").sample(fraction=1.0, shuffle=True, seed=DATA_SEED)
    return rows if limit is None else rows.head(limit)


def pick_shots(train: pl.DataFrame, k: int, max_chars: int = 400) -> list[prompt.Shot]:
    """k short training complaints, each with a different first label."""
    short = train.filter(pl.col("text").str.len_chars() <= max_chars)
    first = short.with_columns(first=pl.col("labels").list.first())
    rows = first.unique("first", keep="first", maintain_order=True).head(k)
    return [(text, labels) for text, labels in rows.select("text", "labels").iter_rows()]


def batches(lengths: Sequence[int], size: int, rng: np.random.Generator) -> Iterator[list[int]]:
    """Shuffled batches of similar length, to spend little time on padding."""
    order = rng.permutation(len(lengths))
    out = []
    for start in range(0, len(order), size * 50):
        block = sorted(order[start : start + size * 50].tolist(), key=lambda i: lengths[i])
        out += [block[i : i + size] for i in range(0, len(block), size)]
    for i in rng.permutation(len(out)):
        yield out[i]


def load(cfg: DictConfig) -> tuple[Any, Any]:
    """The base model, with an adapter when the rank is above zero, and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    e, cuda = cfg.lora, torch.cuda.is_available()
    options: dict[str, Any] = {"dtype": torch.float16 if cuda else torch.float32}
    if e.quantize:
        from transformers import BitsAndBytesConfig

        options["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,
        )
        options["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(e.model, **options)
    if cuda and not e.quantize:
        model.to("cuda")
    if e.gradient_checkpointing:
        model.gradient_checkpointing_enable({"use_reentrant": False})
    model.requires_grad_(False)
    if e.rank:
        from peft import LoraConfig, get_peft_model

        # PEFT keeps the adapter in float32 when the base model is in float16.
        model = get_peft_model(
            model,
            LoraConfig(
                r=e.rank,
                lora_alpha=e.alpha,
                lora_dropout=e.dropout,
                target_modules=list(e.target_modules),
                use_dora=e.dora,
                task_type="CAUSAL_LM",
            ),
        )
    return model, AutoTokenizer.from_pretrained(e.model)


def code_logits(model: Any, rows: list[list[int]], codes: list[int], pad: int) -> Any:
    """Score of every letter as the next token, in float32. Shape: rows x letters."""
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = base.lm_head.weight.device
    last = torch.tensor([len(r) - 1 for r in rows], device=device)
    width = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
    mask = torch.arange(width, device=device) <= last[:, None]
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        hidden = base.model(input_ids=ids, attention_mask=mask.long(), use_cache=False)[0]
    # Only the letters are scored: the full vocabulary would cost memory for nothing.
    return hidden[torch.arange(len(rows)), last].float() @ base.lm_head.weight[codes].float().T


def predict(
    model: Any, rows: list[list[int]], codes: list[int], pad: int, *, trained: bool, batch_size: int
) -> metrics.Float:
    """Probability per class. The batch is halved when the GPU runs out of memory."""
    import torch

    model.eval()
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))  # longest first
    out = np.zeros((len(rows), len(codes) - 1))
    start = 0
    while start < len(order):
        part = order[start : start + batch_size]
        try:
            with torch.inference_mode():
                s = code_logits(model, [rows[i] for i in part], codes, pad)
                # Training compares each class with "none". An untuned model picks one letter.
                p = torch.sigmoid(s[:, :-1] - s[:, -1:]) if trained else s.softmax(1)[:, :-1]
            out[part] = p.cpu().numpy()
            start += len(part)
            continue
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
        batch_size //= 2
        free_memory()
        print(f"out of GPU memory, retrying with batch size {batch_size}", flush=True)
    return out


def fit(
    model: Any, rows: list[list[int]], truth: metrics.Bool, codes: list[int], pad: int,
    cfg: DictConfig,
) -> dict[str, Any]:  # fmt: skip
    """Train the adapter. Returns the loss curve and the speed."""
    import torch

    e = cfg.lora
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=e.learning_rate, weight_decay=0.0)
    total = math.ceil(e.epochs * len(rows) / e.batch_size)
    if cfg.max_steps > 0:
        total = min(total, cfg.max_steps)
    warmup = max(1, round(e.warmup * total))

    def rate(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, rate)
    scaler = torch.amp.GradScaler(enabled=torch.cuda.is_available())
    rng = np.random.default_rng(cfg.seed)
    lengths = [len(r) for r in rows]
    device = params[0].device
    target = torch.tensor(truth, dtype=torch.float32, device=device)

    def forever() -> Iterator[list[int]]:
        while True:
            yield from batches(lengths, e.batch_size, rng)

    def accumulate(batch: list[int], micro: int) -> float:
        """Add up the gradient of one batch in pieces. The piece size does not change the result."""
        out = 0.0
        for at in range(0, len(batch), micro):
            part = batch[at : at + micro]
            s = code_logits(model, [rows[i] for i in part], codes, pad)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                s[:, :-1] - s[:, -1:], target[part]
            ) * (len(part) / len(batch))
            scaler.scale(loss).backward()
            out += loss.item()
        return out

    source, micro = forever(), int(e.micro_batch)
    curve: list[float] = []
    seen = tokens = skipped = 0
    model.train()
    start = time.time()
    for step in range(total):
        batch = next(source)
        while True:
            try:
                step_loss = accumulate(batch, micro)
                break
            except torch.OutOfMemoryError:
                if micro == 1:
                    raise
            # Start this batch again: a failed backward pass may have left part of a gradient.
            optimizer.zero_grad(set_to_none=True)
            micro //= 2
            free_memory()
            print(f"out of GPU memory, retrying with {micro} complaints at a time", flush=True)
        seen += len(batch)
        tokens += sum(lengths[i] for i in batch)
        if not math.isfinite(step_loss):
            raise FloatingPointError(f"loss is {step_loss} at step {step}")
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        before = scaler.get_scale()
        scaler.step(optimizer)
        scaler.update()
        skipped += scaler.get_scale() < before  # float16 overflow: the step was not taken
        optimizer.zero_grad(set_to_none=True)
        schedule.step()
        curve.append(step_loss)
        if (step + 1) % 20 == 0 or step + 1 == total:
            speed = seen / (time.time() - start)
            recent = float(np.mean(curve[-20:]))
            print(f"step {step + 1}/{total} loss {recent:.4f} {speed:.1f} samples/s", flush=True)
    seconds = time.time() - start
    return {
        "steps": total,
        "skipped_steps": int(skipped),
        "micro_batch": micro,
        "train_seconds": round(seconds, 1),
        "train_samples_per_second": round(seen / seconds, 2),
        "train_tokens_per_second": round(tokens / seconds),
        "loss_every_20_steps": [
            round(float(np.mean(curve[i : i + 20])), 4) for i in range(0, total, 20)
        ],
    }


def run(cfg: DictConfig) -> dict[str, Any]:
    import torch

    e, data, results = cfg.lora, Path(cfg.data_dir), Path(cfg.results_dir)
    complaints = pl.read_parquet(data / "complaints.parquet")
    train, val = draw(complaints, "train", e.n_train), draw(complaints, "val", cfg.eval_limit)
    shots = pick_shots(train, e.shots)

    torch.manual_seed(cfg.seed)
    model, tokenizer = load(cfg)
    codes = prompt.code_ids(tokenizer)
    pad = tokenizer.pad_token_id
    name = f"lora_{e.name}_s{cfg.seed}"
    out: dict[str, Any] = {}
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    if e.rank:
        rows = prompt.encode(tokenizer, train["text"].to_list(), e.max_text_tokens, shots)
        truth = classification.indicator(train["labels"].to_list())
        out = {"n_train": train.height, **fit(model, rows, truth, codes, pad, cfg)}
        out["peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None
        adapter = Path(cfg.output_dir) / name / "adapter"
        model.save_pretrained(str(adapter))
        size = (adapter / "adapter_model.safetensors").stat().st_size
        out["adapter_mb"] = round(size / 1e6, 1)
        out["trainable_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        free_memory()

    rows = prompt.encode(tokenizer, val["text"].to_list(), e.max_text_tokens, shots)
    start = time.time()
    prob = predict(model, rows, codes, pad, trained=bool(e.rank), batch_size=cfg.eval_batch_size)
    out["eval_samples_per_second"] = round(len(rows) / (time.time() - start), 2)
    truth = classification.indicator(val["labels"].to_list())
    out |= classification.score(truth, prob)
    # Counts per complaint are enough to bootstrap F1 and compare two runs. No text is saved.
    pred = prob >= out["threshold"]
    counts = {
        "hits": (truth & pred).sum(1), "predicted": pred.sum(1), "actual": truth.sum(1)
    }  # fmt: skip
    save_queries(name, val.select("odi_no").with_columns(**counts), results)
    config = {
        "seed": cfg.seed, "split": "val", "max_steps": cfg.max_steps,
        **OmegaConf.to_container(e, resolve=True),  # type: ignore[dict-item]
    }  # fmt: skip
    save_run(name, out, config, results)
    print({k: v for k, v in out.items() if k != "per_class_f1"}, flush=True)
    return out


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="train_lora")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
