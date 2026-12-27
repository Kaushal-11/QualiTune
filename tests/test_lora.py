import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig

from qualitune.cli import CONFIG_DIR
from qualitune.data.taxonomy import classes
from qualitune.eval import classification
from qualitune.lora import prompt, train

pytest.importorskip("peft")
WORDS = {"brakes": "pedal", "engine": "stalls", "tires": "tread", "seats": "cushion"}


def _complaints(per_class: int = 24) -> pl.DataFrame:
    rows = []
    for split, n in (("train", per_class), ("val", 6)):
        for label, word in WORDS.items():
            for i in range(n):
                both = label == "brakes" and i % 2 == 0
                text = f"my {word} {WORDS['engine'] if both else 'again'}"
                rows.append(
                    (f"{split}-{label}-{i}", split, text, [label, "engine"] if both else [label])
                )
    return pl.DataFrame(rows, schema=["odi_no", "split", "text", "labels"], orient="row")


def _config(tiny: Path, out: Path, *extra: str) -> DictConfig:
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        return compose(
            "train_lora",
            [
                f"lora.model='{tiny.as_posix()}'", f"data_dir='{out.as_posix()}'",
                f"results_dir='{out.as_posix()}'", f"output_dir='{out.as_posix()}'", *extra,
            ],
        )  # fmt: skip


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A randomly initialised two-layer Qwen3 with a word-level tokenizer: no download."""
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("qwen")
    split = pre_tokenizers.Whitespace()
    texts = [prompt.question(), "user assistant my again", *WORDS.values(), prompt.LETTERS]
    words = {w for t in texts for w, _ in split.pre_tokenize_str(t)} | set(prompt.LETTERS)
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", *sorted(words)])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = split
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>",
        chat_template="user {{ messages[0]['content'] }} assistant ",
    )  # fmt: skip
    tokenizer.save_pretrained(path)
    # LoRA adapts a model that can already read. So train all weights on other labels first, and
    # start again when the random start was a poor one.
    texts = _complaints().filter(pl.col("split") == "train")
    rows = prompt.encode(tokenizer, texts["text"].to_list(), 384)
    shifted = np.roll(classification.indicator(texts["labels"].to_list()), 3, axis=1)
    cfg = _config(path, path, "lora.epochs=20", "lora.learning_rate=3e-3")
    for seed in range(2, 12):
        torch.manual_seed(seed)
        model = Qwen3ForCausalLM(
            Qwen3Config(
                vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=2, num_key_value_heads=1, head_dim=16, tie_word_embeddings=True,
            )
        )  # fmt: skip
        # At the default scale a frozen output layer could never give a confident score.
        torch.nn.init.normal_(model.lm_head.weight, std=0.5)
        out = train.fit(model, rows, shifted, prompt.code_ids(tokenizer), 0, cfg)
        if out["loss_every_20_steps"][-1] < 0.01:
            break
    else:
        pytest.fail("no tiny model learned to read")
    model.save_pretrained(path)
    return path


def test_prompt_keeps_instructions_when_the_complaint_is_cut(tiny: Path) -> None:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tiny)
    codes = prompt.code_ids(tokenizer)
    assert len(set(codes)) == len(classes()) + 1
    short, cut = prompt.encode(tokenizer, ["my pedal", "my pedal " * 50], 2)
    assert short == cut
    shown = prompt.question([("my pedal", ["engine", "brakes"])])
    letters = [prompt.LETTERS[classes().index(c)] for c in ("brakes", "engine")]
    assert f"Complaint: my pedal\nAnswer: {', '.join(letters)}" in shown


def test_batches_cover_everything_once_with_similar_lengths() -> None:
    lengths = np.random.default_rng(0).integers(1, 400, 1000).tolist()
    got = list(train.batches(lengths, 8, np.random.default_rng(1)))
    assert sorted(i for b in got for i in b) == list(range(1000))
    spread = np.mean([max(lengths[i] for i in b) - min(lengths[i] for i in b) for b in got])
    assert spread < 20


def test_draw_is_nested_and_shots_differ() -> None:
    df = _complaints()
    small, large = train.draw(df, "train", 10), train.draw(df, "train", 30)
    assert large["odi_no"].to_list()[:10] == small["odi_no"].to_list()
    assert set(small["split"]) == {"train"}
    shots = train.pick_shots(train.draw(df, "train", None), 3)
    assert len({labels[0] for _, labels in shots}) == 3


def test_padding_does_not_change_scores(tiny: Path, tmp_path: Path) -> None:
    model, tokenizer = train.load(_config(tiny, tmp_path, "lora.rank=0"))
    codes = prompt.code_ids(tokenizer)
    rows = prompt.encode(tokenizer, ["my pedal", "my stalls again my tread again"], 99)
    both = train.predict(model, rows, codes, 0, trained=False, batch_size=2)
    alone = train.predict(model, rows, codes, 0, trained=False, batch_size=1)
    assert np.allclose(both, alone, atol=1e-5)
    assert (both.sum(1) < 1).all()


@pytest.mark.parametrize("extra", [[], ["lora.dora=true"], ["lora.gradient_checkpointing=false"]])
def test_adapter_learns_and_reloads(tiny: Path, tmp_path: Path, extra: list[str]) -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    df = _complaints()
    df.write_parquet(tmp_path / "complaints.parquet")
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    cfg = _config(
        tiny, tmp_path, "lora.epochs=25", "lora.learning_rate=5e-3", "lora.dropout=0", *extra
    )
    out = train.run(cfg)
    assert out["micro_f1"] > 0.9
    assert out["loss_every_20_steps"][-1] < out["loss_every_20_steps"][0] / 3

    saved = pl.read_parquet(tmp_path / "runs" / "lora_default_s13_queries.parquet")
    f1 = 2 * saved["hits"].sum() / (saved["predicted"].sum() + saved["actual"].sum())
    assert f1 == pytest.approx(out["micro_f1"]) and "text" not in saved.columns
    assert json.loads((tmp_path / "runs" / "lora_default_s13.json").read_text())["config"]["rank"]

    base = AutoModelForCausalLM.from_pretrained(tiny)
    again = PeftModel.from_pretrained(base, str(tmp_path / "lora_default_s13" / "adapter"))
    tokenizer = AutoTokenizer.from_pretrained(tiny)
    val = train.draw(df, "val", None)
    rows = prompt.encode(tokenizer, val["text"].to_list(), 384)
    prob = train.predict(again, rows, prompt.code_ids(tokenizer), 0, trained=True, batch_size=8)
    truth = classification.indicator(val["labels"].to_list())
    assert classification.score(truth, prob)["micro_f1"] == pytest.approx(out["micro_f1"])


def test_every_lora_config_loads() -> None:
    names = [p.stem for p in (Path(CONFIG_DIR) / "lora").glob("*.yaml")]
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        for name in names:
            assert compose("train_lora", [f"lora={name}"]).lora.name == name


@pytest.mark.parametrize("name", ["zero_shot", "few_shot"])
def test_base_model_is_scored_without_training(tiny: Path, tmp_path: Path, name: str) -> None:
    _complaints().write_parquet(tmp_path / "complaints.parquet")
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    out = train.run(_config(tiny, tmp_path, f"lora={name}", "eval_limit=8"))
    assert out["n_eval"] == 8 and "train_seconds" not in out


def test_prediction_halves_the_batch_when_out_of_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    tried = []

    def scores(_: object, rows: list[list[int]], codes: list[int], pad: int) -> torch.Tensor:
        tried.append(len(rows))
        if len(rows) > 2:
            raise torch.OutOfMemoryError
        return torch.tensor([[float(len(r)), 0.0] for r in rows])

    monkeypatch.setattr(train, "code_logits", scores)
    rows = [[1] * n for n in (3, 1, 2, 5)]
    got = train.predict(torch.nn.Identity(), rows, [0, 1], 0, trained=True, batch_size=8)
    assert tried == [4, 4, 2, 2]
    assert np.argsort(got[:, 0]).tolist() == [1, 2, 0, 3]


def test_training_recovers_when_out_of_memory(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    df = train.draw(_complaints(), "train", 48)
    truth = classification.indicator(df["labels"].to_list())
    real, tried = train.code_logits, []

    def adapter(limit: int) -> tuple[torch.Tensor, int]:
        class Backward(torch.autograd.Function):
            """Runs out of memory in the backward pass, after some gradients were added."""

            @staticmethod
            def forward(ctx: object, x: torch.Tensor) -> torch.Tensor:
                return x.clone()

            @staticmethod
            def backward(ctx: object, grad: torch.Tensor) -> torch.Tensor:
                tried.append(len(grad))
                if len(grad) > limit:
                    raise torch.OutOfMemoryError
                return grad

        monkeypatch.setattr(train, "code_logits", lambda *a: Backward.apply(real(*a)))
        torch.manual_seed(13)
        extra = ("lora.dropout=0", "lora.micro_batch=8", "max_steps=3")
        cfg = _config(tiny, tmp_path, *extra)
        model, tokenizer = train.load(cfg)
        rows = prompt.encode(tokenizer, df["text"].to_list(), 384)
        out = train.fit(model, rows, truth, prompt.code_ids(tokenizer), 0, cfg)
        params = [p.detach().flatten() for p in model.parameters() if p.requires_grad]
        return torch.cat(params), out["micro_batch"]

    plenty, micro = adapter(limit=99)
    assert micro == 8
    tight, micro = adapter(limit=3)
    assert micro == 2 and tried[6:9] == [8, 4, 2]
    assert torch.allclose(plenty, tight, atol=1e-4)


def test_a_stopped_run_continues_to_the_same_adapter(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    cfg = _config(tiny, tmp_path, "save_every=2", "lora.dropout=0.2",
                  "lora.gradient_checkpointing=false")  # fmt: skip
    df = _complaints().filter(pl.col("split") == "train")
    truth = classification.indicator(df["labels"].to_list())

    def fit(checkpoint: Path, seed: int = 0) -> tuple[list[torch.Tensor], dict[str, object]]:
        torch.manual_seed(1)
        model, tokenizer = train.load(cfg)
        torch.manual_seed(seed)
        rows = prompt.encode(tokenizer, df["text"].to_list(), 384)
        out = train.fit(model, rows, truth, prompt.code_ids(tokenizer), 0, cfg, checkpoint)
        return [p.detach() for p in model.parameters() if p.requires_grad], out

    whole, expected = fit(tmp_path / "whole.pt")

    real, calls = train.code_logits, 0

    def stops(*args: object) -> object:
        nonlocal calls
        calls += 1
        if calls > 8:  # two pieces per batch: stops in step 5, after the checkpoint of step 4
            raise RuntimeError("session ended")
        return real(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(train, "code_logits", stops)
    with pytest.raises(RuntimeError, match="session ended"):
        fit(tmp_path / "stopped.pt")
    monkeypatch.setattr(train, "code_logits", real)
    # Another random state: everything needed must come from the checkpoint.
    resumed, got = fit(tmp_path / "stopped.pt", seed=99)
    assert got["loss_every_20_steps"] == expected["loss_every_20_steps"]
    assert all(torch.equal(a, b) for a, b in zip(whole, resumed, strict=True))

    cfg.seed = 14
    with pytest.raises(ValueError, match="other settings"):
        fit(tmp_path / "stopped.pt")
