"""Teach a small model to extract facts from the answers of a larger one (GPU).

python -m qualitune.extract.train silver=/kaggle/working/extraction_train/silver seed=13

The teacher's answers are not checked by hand. Answers outside the closed sets are left out.
"""

from pathlib import Path
from typing import Any

import hydra
import polars as pl
from omegaconf import DictConfig, OmegaConf

from qualitune.cli import CONFIG_DIR
from qualitune.embed.dense_eval import free_memory
from qualitune.eval.record import save_run
from qualitune.extract import generate, schema
from qualitune.lora import train as lora


def read_silver(folder: Path, data: Path, limit: int | None) -> tuple[pl.DataFrame, int]:
    """Training complaints with the teacher's valid answers, and the number of answers read."""
    raw: dict[str, str] = {}
    for path in sorted(folder.glob("*_train*.jsonl")):
        raw |= generate.saved(path)
    if not raw:
        raise FileNotFoundError(f"no teacher answers in {folder}")
    good = {odi: a for odi, text in raw.items() if (a := schema.parse(text)) is not None}
    if not good:
        raise ValueError(f"none of the {len(raw)} teacher answers in {folder} is valid")
    silver = pl.DataFrame({"odi_no": list(good), "answer": [schema.dump(a) for a in good.values()]})
    complaints = pl.read_parquet(data / "complaints.parquet", columns=["odi_no", "text", "split"])
    rows = silver.join(complaints, on="odi_no", how="inner").sort("odi_no")
    if rows.height != silver.height or set(rows["split"]) != {"train"}:
        raise ValueError("the teacher's answers must all belong to training complaints")
    rows = rows.sample(fraction=1.0, shuffle=True, seed=lora.DATA_SEED)
    return (rows if limit is None else rows.head(limit)), len(raw)


def answer_loss(model: Any, prompts: list[list[int]], answers: list[list[int]], pad: int) -> Any:
    """Cross-entropy of the answer tokens: mean per complaint, then over complaints."""
    import torch

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    device = base.lm_head.weight.device
    rows = [p + a[:-1] for p, a in zip(prompts, answers, strict=True)]
    width = max(map(len, rows))
    ids = torch.tensor([r + [pad] * (width - len(r)) for r in rows], device=device)
    mask = torch.tensor([[1] * len(r) + [0] * (width - len(r)) for r in rows], device=device)
    # The last prompt token predicts the first answer token, and so on.
    which = [i for i, a in enumerate(answers) for _ in a]
    where = [len(p) - 1 + j for p, a in zip(prompts, answers, strict=True) for j in range(len(a))]
    with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == "cuda"):
        hidden = base.model(input_ids=ids, attention_mask=mask, use_cache=False)[0]
        logits = base.lm_head(hidden[which, where])  # the prompt is not scored, to save memory
    target = torch.tensor([t for a in answers for t in a], device=device)
    loss = torch.nn.functional.cross_entropy(logits.float(), target, reduction="none")
    weight = torch.tensor([1 / len(a) for a in answers for _ in a], device=device)
    return (loss * weight).sum() / len(answers)


def run(cfg: DictConfig) -> dict[str, Any]:
    import torch

    e, data, name = cfg.lora, Path(cfg.data_dir), f"{cfg.name}_s{cfg.seed}"
    train, answered = read_silver(Path(cfg.silver), data, e.n_train)
    labelled = {split: generate.read(data, split) for split in ("dev", "test")}

    torch.manual_seed(cfg.seed)
    model, tokenizer = lora.load(cfg)
    pad = tokenizer.pad_token_id
    cuda = torch.cuda.is_available()
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    prompts = schema.encode(tokenizer, train["text"].to_list(), e.max_text_tokens, short=True)
    answers = [
        [*tokenizer.encode(a, add_special_tokens=False), tokenizer.eos_token_id]
        for a in train["answer"]
    ]

    def loss(part: list[int]) -> Any:
        return answer_loss(model, [prompts[i] for i in part], [answers[i] for i in part], pad)

    lengths = [len(p) + len(a) for p, a in zip(prompts, answers, strict=True)]
    checkpoint = Path(cfg.output_dir) / name / "checkpoint.pt"
    out: dict[str, Any] = {"n_teacher_answers": answered, "n_train": train.height}
    out |= lora.optimise(model, lengths, loss, cfg, checkpoint)
    out["peak_vram_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2) if cuda else None
    adapter = Path(cfg.adapters_dir) / name
    model.save_pretrained(str(adapter))
    size = (adapter / "adapter_model.safetensors").stat().st_size
    out["adapter_mb"] = round(size / 1e6, 1)
    free_memory()
    if cuda:
        torch.cuda.reset_peak_memory_stats()  # the answers report their own memory use

    model.eval()
    if e.gradient_checkpointing:  # it switches off the cache that generation needs
        model.gradient_checkpointing_disable()
    for split, complaints in labelled.items():
        path = Path(cfg.answers_dir) / f"{name}_{split}.jsonl"
        path.unlink(missing_ok=True)  # answers of an earlier, unfinished run
        info = {"model": e.model, "adapter": name, "split": split, "quantize": e.quantize}
        got = generate.answer(
            model, tokenizer, complaints, path, info, short=True,
            batch_size=cfg.eval_batch_size, max_text_tokens=e.max_text_tokens,
        )  # fmt: skip
        out[f"valid_{split}"] = got["valid"]
        out["complaints_per_second"] = got["complaints_per_second"]
    settings = OmegaConf.to_container(e, resolve=True)
    config = {"seed": cfg.seed, "max_steps": cfg.max_steps, **settings, "name": cfg.name}  # type: ignore[dict-item]
    save_run(name, out, config, Path(cfg.results_dir))
    checkpoint.unlink(missing_ok=True)  # the run is complete
    print(out, flush=True)
    return out


@hydra.main(version_base="1.3", config_path=CONFIG_DIR, config_name="train_extract")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
