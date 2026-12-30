"""Let a model extract the facts from complaints (GPU).

python -m qualitune.extract.generate --model Qwen/Qwen3-14B --quantize --name qwen_14b \
    --data /kaggle/input/... --out /kaggle/working/extraction

`--split train --shard 0/2` answers half of a fixed random sample of training complaints, for a
teacher model. Writes the raw answers; a rerun continues after the last saved ones.
Scoring needs the hand labels, which stay on the labelling PC: see qualitune.extract.score.
"""

import argparse
import json
import time
from pathlib import Path
from typing import Any

import polars as pl

from qualitune.embed.dense_eval import free_memory
from qualitune.eval.record import git_hash
from qualitune.extract import schema

SAMPLE_SEED = 13


def load(name: str, quantize: bool) -> tuple[Any, Any]:
    """A model in float16, or 4-bit. It is spread over all visible GPUs."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from qualitune.lora.train import four_bit

    cuda = torch.cuda.is_available()
    options: dict[str, Any] = {"dtype": torch.float16 if cuda else torch.float32}
    if cuda:
        options["device_map"] = "auto"
    if quantize:
        options["quantization_config"] = four_bit()
    model = AutoModelForCausalLM.from_pretrained(name, **options)
    # A model stored in 4-bit brings its own setting, often bfloat16, which a T4 only emulates.
    for module in model.modules():
        if hasattr(module, "compute_dtype"):
            module.compute_dtype, module.compute_type_is_set = torch.float16, True
    return model.eval(), AutoTokenizer.from_pretrained(name)


def generate(
    model: Any, tokenizer: Any, rows: list[list[int]], batch_size: int, max_new_tokens: int = 128
) -> list[str]:
    """Greedy answers in the order of `rows`. The batch is halved when memory runs out."""
    import torch

    order = sorted(range(len(rows)), key=lambda i: -len(rows[i]))  # longest first
    out, start, pad = [""] * len(rows), 0, tokenizer.pad_token_id
    while start < len(order):
        part = order[start : start + batch_size]
        width = max(len(rows[i]) for i in part)
        # Padding goes on the left, so that every answer starts right after its question.
        ids = torch.tensor([[pad] * (width - len(rows[i])) + rows[i] for i in part])
        mask = torch.tensor([[0] * (width - len(rows[i])) + [1] * len(rows[i]) for i in part])
        try:
            with torch.inference_mode():
                got = model.generate(
                    input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                    max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None, pad_token_id=pad,
                )  # fmt: skip
        except torch.OutOfMemoryError:
            if batch_size == 1:
                raise
        else:
            texts = tokenizer.batch_decode(got[:, width:], skip_special_tokens=True)
            for i, text in zip(part, texts, strict=True):
                out[i] = text
            start += len(part)
            print(f"{start}/{len(rows)}", flush=True)
            continue
        batch_size //= 2
        free_memory()
        print(f"out of GPU memory, retrying with batch size {batch_size}", flush=True)
    return out


def read(data: Path, split: str, limit: int = 0) -> pl.DataFrame:
    """The hand-labelled complaints of `dev` or `test`, or `limit` random training complaints."""
    complaints = pl.read_parquet(data / "complaints.parquet", columns=["odi_no", "text", "split"])
    if split == "train":
        rows = complaints.filter(pl.col("split") == "train").sort("odi_no")
        return rows.sample(fraction=1.0, shuffle=True, seed=SAMPLE_SEED).head(limit)
    wanted = schema.split_ids(split)
    rows = complaints.filter(pl.col("odi_no").is_in(wanted)).sort("odi_no")
    if rows["odi_no"].to_list() != sorted(wanted):
        raise ValueError(f"found {rows.height} of {len(wanted)} complaints in the data")
    return rows


def saved(path: Path) -> dict[str, str]:
    """Raw answers by complaint. A last line that was cut off by a stop is ignored."""
    out: dict[str, str] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines(keepends=True):
            if line.endswith("\n"):
                row = json.loads(line)
                out[row["odi_no"]] = row["raw"]
    return out


def answer(
    model: Any, tokenizer: Any, complaints: pl.DataFrame, path: Path, info: dict[str, Any], *,
    short: bool = False, batch_size: int = 8, max_text_tokens: int = 1024, chunk: int = 200,
) -> dict[str, Any]:  # fmt: skip
    """Write the raw answers to `path`, chunk by chunk, and a summary next to it."""
    import torch

    done = saved(path)
    if unknown := set(done) - set(complaints["odi_no"]):
        raise ValueError(f"{path} holds {len(unknown)} answers for other complaints")
    path.parent.mkdir(parents=True, exist_ok=True)

    def write(answers: dict[str, str], mode: str) -> None:
        with path.open(mode, encoding="utf-8", newline="\n") as f:
            f.writelines(json.dumps({"odi_no": o, "raw": r}) + "\n" for o, r in answers.items())

    write(done, "w")
    todo = complaints.filter(~pl.col("odi_no").is_in(list(done)))
    start = time.perf_counter()
    for at in range(0, todo.height, chunk):
        part = todo[at : at + chunk]
        rows = schema.encode(tokenizer, part["text"].to_list(), max_text_tokens, short)
        answers = generate(model, tokenizer, rows, batch_size)
        new = dict(zip(part["odi_no"].to_list(), answers, strict=True))
        write(new, "a")
        done |= new
        print(f"{path.stem}: {len(done)}/{complaints.height} saved", flush=True)
    seconds = time.perf_counter() - start
    gpus = range(torch.cuda.device_count())
    summary = {
        **info, "git": git_hash(), "max_text_tokens": max_text_tokens, "gpus": len(gpus),
        "short_prompt": short,
        "complaints_per_second": round(todo.height / seconds, 3) if todo.height else None,
        "peak_vram_gb": round(sum(torch.cuda.max_memory_reserved(g) for g in gpus) / 2**30, 2),
        "valid": sum(schema.parse(a) is not None for a in done.values()), "n": len(done),
    }  # fmt: skip
    path.with_suffix(".json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)
    return summary


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    # test: final results only
    p.add_argument("--split", choices=["dev", "test", "train"], nargs="+", default=["dev"])
    p.add_argument("--limit", type=int, default=5000, help="number of training complaints")
    p.add_argument("--shard", default="0/1", help="part/parts, to share one split between GPUs")
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-text-tokens", type=int, default=1024)
    args = p.parse_args()

    part, parts = map(int, args.shard.split("/"))
    if not 0 <= part < parts:
        raise ValueError(f"no shard {args.shard}")
    # Read first: a mistake in the data should not cost a model download.
    jobs = [(s, read(args.data, s, args.limit).gather_every(parts, part)) for s in args.split]
    model, tokenizer = load(args.model, args.quantize)
    for split, complaints in jobs:
        tail = f"-{part}" if parts > 1 else ""
        answer(
            model, tokenizer, complaints, args.out / f"{args.name}_{split}{tail}.jsonl",
            {"model": args.model, "split": split, "quantize": args.quantize},
            batch_size=args.batch_size, max_text_tokens=args.max_text_tokens,
        )  # fmt: skip


if __name__ == "__main__":
    main()
