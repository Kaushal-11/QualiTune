"""Train a LoRA adapter for component classification, or score the base model (GPU).

python -m qualitune.lora.train lora=default seed=13
python -m qualitune.lora.train lora=zero_shot
"""

import json
import math
import time
from collections.abc import Callable, Iterator, Sequence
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


def four_bit() -> Any:
    import torch
    from transformers import BitsAndBytesConfig

    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )


def load(cfg: DictConfig) -> tuple[Any, Any]:
    """The base model, with an adapter when the rank is above zero, and its tokenizer."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    e, cuda = cfg.lora, torch.cuda.is_available()
    options: dict[str, Any] = {"dtype": torch.float16 if cuda else torch.float32}
    if e.quantize:
        options["quantization_config"] = four_bit()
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
    cfg: DictConfig, checkpoint: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Train the adapter to score every class against "none". See `optimise`."""
    import torch

    params = [p for p in model.parameters() if p.requires_grad]
    target = torch.tensor(truth, dtype=torch.float32, device=params[0].device)

    def loss(part: list[int]) -> Any:
        s = code_logits(model, [rows[i] for i in part], codes, pad)
        return torch.nn.functional.binary_cross_entropy_with_logits(
            s[:, :-1] - s[:, -1:], target[part]
        )

    return optimise(model, [len(r) for r in rows], loss, cfg, checkpoint)


def optimise(
    model: Any, lengths: list[int], loss_of: Callable[[list[int]], Any], cfg: DictConfig,
    checkpoint: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Train on `loss_of`, the mean loss of the given rows. Returns the loss curve and the speed.

    With a checkpoint path, the state is saved there every `save_every` steps and after the last
    one. A run that finds its own checkpoint continues from it, with the same batches and dropout.
    """
    import torch

    e = cfg.lora
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=e.learning_rate, weight_decay=0.0)
    total = math.ceil(e.epochs * len(lengths) / e.batch_size)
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

    def forever() -> Iterator[list[int]]:
        while True:
            yield from batches(lengths, e.batch_size, rng)

    def accumulate(batch: list[int], micro: int) -> float:
        """Add up the gradient of one batch in pieces. The piece size does not change the result."""
        out = 0.0
        for at in range(0, len(batch), micro):
            part = batch[at : at + micro]
            loss = loss_of(part) * (len(part) / len(batch))
            scaler.scale(loss).backward()
            out += loss.item()
        return out

    source, micro = forever(), int(e.micro_batch)
    curve: list[float] = []
    seen = tokens = skipped = 0
    # A checkpoint is only valid for the same data, seed, settings and length.
    speed_only = {"micro_batch", "gradient_checkpointing"}
    settings = {k: v for k, v in OmegaConf.to_container(e, resolve=True).items()  # type: ignore[union-attr]
                if k not in speed_only}  # fmt: skip
    key = json.dumps([settings, int(cfg.seed), total, len(lengths), sum(lengths)], sort_keys=True)

    def save(step: int) -> None:
        assert checkpoint is not None
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        part = checkpoint.with_suffix(".part")
        torch.save(
            {
                "key": key, "step": step, "params": [p.detach().cpu() for p in params],
                "optimizer": optimizer.state_dict(), "schedule": schedule.state_dict(),
                "scaler": scaler.state_dict(), "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                "curve": curve, "seen": seen, "tokens": tokens, "skipped": int(skipped),
                "micro": micro, "seconds": time.time() - start,
            },
            part,
        )  # fmt: skip
        part.replace(checkpoint)  # a crash while writing leaves the previous checkpoint intact

    first, spent = 0, 0.0
    if checkpoint is not None and checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["key"] != key:
            raise ValueError(f"{checkpoint} belongs to a run with other settings or data")
        with torch.no_grad():
            for p, saved in zip(params, state["params"], strict=True):
                p.copy_(saved)
        optimizer.load_state_dict(state["optimizer"])
        schedule.load_state_dict(state["schedule"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if state["cuda_rng"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state(state["cuda_rng"])
        curve, seen, tokens = state["curve"], state["seen"], state["tokens"]
        skipped, micro = state["skipped"], state["micro"]
        first, spent = state["step"], state["seconds"]
        for _ in range(first):  # the batch order depends only on the seed
            next(source)
        print(f"continuing from step {first}/{total}", flush=True)
    model.train()
    start = time.time() - spent
    for step in range(first, total):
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
        due = cfg.save_every > 0 and ((step + 1) % cfg.save_every == 0 or step + 1 == total)
        if checkpoint is not None and due:
            save(step + 1)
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
        checkpoint = Path(cfg.output_dir) / name / "checkpoint.pt"
        out = {"n_train": train.height, **fit(model, rows, truth, codes, pad, cfg, checkpoint)}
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
    save_queries(name, classification.counts(val, truth, prob, out["threshold"]), results)
    config = {
        "seed": cfg.seed, "split": "val", "max_steps": cfg.max_steps,
        **OmegaConf.to_container(e, resolve=True),  # type: ignore[dict-item]
    }  # fmt: skip
    save_run(name, out, config, results)
    (Path(cfg.output_dir) / name / "checkpoint.pt").unlink(missing_ok=True)  # the run is complete
    print({k: v for k, v in out.items() if k != "per_class_f1"}, flush=True)
    return out


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="train_lora")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
