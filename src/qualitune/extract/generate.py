"""Let a model extract the facts from the complaints of one split (GPU).

python -m qualitune.extract.generate --model Qwen/Qwen3-14B --quantize --name qwen_14b \
    --data /kaggle/input/... --out /kaggle/working/extraction

Writes the raw answers. Scoring needs the hand labels, which stay on the labelling PC:
see qualitune.extract.score.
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


def main() -> None:
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["dev", "test"], default="dev")  # test: final results only
    p.add_argument("--quantize", action="store_true")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-text-tokens", type=int, default=1024)
    args = p.parse_args()

    wanted = schema.split_ids(args.split)
    complaints = pl.read_parquet(args.data / "complaints.parquet", columns=["odi_no", "text"])
    complaints = complaints.filter(pl.col("odi_no").is_in(wanted)).sort("odi_no")
    if complaints["odi_no"].to_list() != sorted(wanted):
        raise ValueError(f"found {complaints.height} of {len(wanted)} complaints in the data")

    model, tokenizer = load(args.model, args.quantize)
    rows = schema.encode(tokenizer, complaints["text"].to_list(), args.max_text_tokens)
    start = time.time()
    answers = generate(model, tokenizer, rows, args.batch_size)
    seconds = time.time() - start

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / f"{args.name}_{args.split}.jsonl").open("w", encoding="utf-8") as f:
        for odi, raw in zip(complaints["odi_no"], answers, strict=True):
            f.write(json.dumps({"odi_no": odi, "raw": raw}) + "\n")
    gpus = range(torch.cuda.device_count())
    info = {
        "model": args.model, "split": args.split, "quantize": args.quantize, "git": git_hash(),
        "max_text_tokens": args.max_text_tokens, "gpus": len(gpus),
        "complaints_per_second": round(len(rows) / seconds, 3),
        "peak_vram_gb": round(sum(torch.cuda.max_memory_reserved(g) for g in gpus) / 2**30, 2),
        "valid": sum(schema.parse(a) is not None for a in answers), "n": len(answers),
    }  # fmt: skip
    (args.out / f"{args.name}_{args.split}.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    main()
