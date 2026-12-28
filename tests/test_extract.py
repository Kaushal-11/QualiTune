import json
import re
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hydra import compose, initialize_config_dir

from qualitune.cli import CONFIG_DIR
from qualitune.data import taxonomy
from qualitune.extract import generate, schema, score, train

GOOD = {
    "component": ["engine", "brakes"],
    "failure_mode": "leak",
    "operating_condition": "highway",
    "safety_relevant": "yes",
}


TEXTS = "my car stalls while the door rattles"


def test_split_is_fixed_and_disjoint() -> None:
    dev, test = schema.split_ids("dev"), schema.split_ids("test")
    assert (len(set(dev)), len(set(test))) == (100, 200) and not set(dev) & set(test)


def test_prompt_names_every_allowed_value() -> None:
    text = schema.instructions()
    assert set(schema.MODES) == set(taxonomy.load()["failure_mode"])
    assert all(value in text for values in schema.options().values() for value in values)
    example = text.split("Example answer: ")[1].split("\n")[0]
    assert schema.parse(example) is not None
    short = schema.short_instructions()
    assert all(value in short for values in schema.options().values() for value in values)
    assert len(short) < len(text) / 2 and schema.parse(schema.dump(GOOD)) is not None


def test_parse_accepts_only_allowed_answers() -> None:
    got = schema.parse(f"```json\n{json.dumps(GOOD)}\n```")
    assert got is not None and got["component"] == ["brakes", "engine"]
    for bad in (
        {"failure_mode": "exploded"}, {"component": []}, {"component": "engine"},
        {"component": ["motor"]}, {"component": [["engine"]]}, {"safety_relevant": True},
        {"failure_mode": ["leak"]}, {"extra": 1},
    ):  # fmt: skip
        assert schema.parse(json.dumps(GOOD | bad)) is None, bad
    assert schema.parse("no answer") is None and schema.parse('{"component": [') is None
    assert schema.parse(json.dumps({"component": ["engine"]})) is None


def test_scores_by_hand() -> None:
    truth = [GOOD | {"component": ["brakes", "engine"]}, GOOD | {"component": ["tires"]}]
    truth[1]["safety_relevant"] = "no"
    first = truth[0] | {"component": ["engine"], "failure_mode": "other"}
    got = score.score(truth, [first, None])
    assert got["valid_json"] == 0.5
    assert got["field_match"] == pytest.approx(2 / 8)
    assert got["component_match"] == 0 and got["operating_condition_match"] == 0.5
    assert got["component_f1"] == pytest.approx(2 * 1 / (1 + 3))
    assert got["safety_balanced"] == 0.5
    assert score.score(truth, truth)["all_four_right"] == 1.0
    assert score.most_common([*truth, truth[1]])["component"] == ["tires"]


def test_answers_and_labels_meet_by_complaint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    ids = schema.split_ids("dev")
    gold = tmp_path / "gold.jsonl"
    modes = [("leak", "other")[i % 2] for i in range(100)]
    labels = [
        {"odi_no": o, "note": ""} | GOOD | {"failure_mode": m}
        for o, m in zip(ids, modes, strict=True)
    ]
    labels += [{"odi_no": o, "note": ""} | GOOD for o in schema.split_ids("test")]
    gold.write_text("\n".join(json.dumps(r) for r in labels), encoding="utf-8")
    rows = [{"odi_no": r["odi_no"], "raw": json.dumps({f: r[f] for f in schema.FIELDS})}
            for r in reversed(labels[:100])]  # fmt: skip
    (tmp_path / "m_dev.jsonl").write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    argv = ["score", str(tmp_path), "--gold", str(gold)]
    monkeypatch.setattr("sys.argv", argv)
    score.main()
    out = json.loads(capsys.readouterr().out)
    assert out["scores"]["m"]["all_four_right"] == 1.0
    assert out["scores"]["always the most common"]["failure_mode_match"] == 0.5


def test_comparison_averages_seeds_only() -> None:
    low, high = np.zeros((50, 4)), np.ones((50, 4))
    rows = {"base": low, "m_s13": high, "m_s14": low, "m_big_s13": high}
    got = score.compare(rows, "base", "m")
    assert got["b"] == ["m_s13", "m_s14"] and got["difference"] == 0.5
    with pytest.raises(ValueError, match="no answers"):
        score.compare(rows, "base", "x")


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A random two-layer Qwen3 with a word-level tokenizer: no download."""
    import torch

    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("qwen")
    split = pre_tokenizers.Whitespace()
    words = {
        w
        for w, _ in split.pre_tokenize_str(
            " ".join([schema.instructions(), schema.short_instructions(), schema.dump(GOOD), TEXTS])
        )
    }
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", "<eos>", *sorted(words)])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = split
    PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>", eos_token="<eos>",
        chat_template="user {{ messages[0]['content'] }} assistant ",
    ).save_pretrained(path)  # fmt: skip
    torch.manual_seed(0)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, eos_token_id=2,
        )
    ).save_pretrained(path)  # fmt: skip
    return path


def test_padding_and_memory_retries_do_not_change_answers(
    tiny: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch

    model, tokenizer = generate.load(str(tiny), quantize=False)
    rows = schema.encode(tokenizer, ["my car", "my car stalls " * 9, "stalls my car stalls"], 20)
    alone = [generate.generate(model, tokenizer, [r], 1, 6)[0] for r in rows]
    assert generate.generate(model, tokenizer, rows, 3, 6) == alone and all(alone)

    real, tried = model.generate, []

    def small(**kw: object) -> object:
        tried.append(len(kw["input_ids"]))  # type: ignore[arg-type]
        if tried[-1] > 2:
            raise torch.OutOfMemoryError
        return real(**kw)

    monkeypatch.setattr(model, "generate", small)
    assert generate.generate(model, tokenizer, rows, 4, 6) == alone
    assert tried == [3, 2, 1]


def test_generate_writes_one_answer_per_dev_complaint(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ids = [*schema.split_ids("dev"), "other"]
    texts = pl.DataFrame({"odi_no": ids, "text": "my car stalls", "split": "test"})
    texts.write_parquet(tmp_path / "complaints.parquet")
    argv = ["generate", "--model", str(tiny), "--name", "t", "--data", str(tmp_path),
            "--out", str(tmp_path / "out"), "--batch-size", "50"]  # fmt: skip
    monkeypatch.setattr("sys.argv", argv)
    generate.main()
    rows = [json.loads(x) for x in (tmp_path / "out" / "t_dev.jsonl").read_text().splitlines()]
    assert [r["odi_no"] for r in rows] == sorted(ids[:100])
    assert json.loads((tmp_path / "out" / "t_dev.json").read_text())["n"] == 100


def _complaints(folder: Path, n_train: int = 40) -> pl.DataFrame:
    labelled = [*schema.split_ids("dev"), *schema.split_ids("test")]
    words = TEXTS.split()
    df = pl.DataFrame(
        {
            "odi_no": [f"t{i}" for i in range(n_train)] + labelled,
            "text": [" ".join(words[: 2 + i % 6]) for i in range(n_train)] + [TEXTS] * 300,
            "split": ["train"] * n_train + ["test"] * 300,
        }
    )
    df.write_parquet(folder / "complaints.parquet")
    return df


def test_shards_share_the_training_sample(tmp_path: Path) -> None:
    _complaints(tmp_path)
    sample = generate.read(tmp_path, "train", 11)
    parts = [sample.gather_every(2, i)["odi_no"].to_list() for i in (0, 1)]
    assert sorted(parts[0] + parts[1]) == sorted(sample["odi_no"]) and len(parts[0]) == 6
    assert set(sample["split"]) == {"train"}
    assert generate.read(tmp_path, "train", 5)["odi_no"].to_list() == sample["odi_no"].to_list()[:5]


def test_stopped_labelling_continues(
    tiny: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    df = _complaints(tmp_path).head(10)
    model, tokenizer = generate.load(str(tiny), quantize=False)
    asked: list[int] = []

    def fake(_m: object, _t: object, rows: list[list[int]], _b: int) -> list[str]:
        asked.append(len(rows))
        if len(asked) == 3:
            raise RuntimeError("session ended")
        return ["answer"] * len(rows)

    monkeypatch.setattr(generate, "generate", fake)
    path = tmp_path / "out" / "m_train-0.jsonl"
    with pytest.raises(RuntimeError, match="session ended"):
        generate.answer(model, tokenizer, df, path, {}, chunk=4)
    with path.open("a", encoding="utf-8") as f:
        f.write('{"odi_no": "t8", "ra')  # the stop came in the middle of a line
    assert not path.with_suffix(".json").exists()
    assert generate.answer(model, tokenizer, df, path, {}, chunk=4)["n"] == 10
    assert asked == [4, 4, 2, 2] and list(generate.saved(path)) == df["odi_no"].to_list()
    with pytest.raises(ValueError, match="other complaints"):
        generate.answer(model, tokenizer, df.head(3), path, {})


def test_silver_keeps_only_valid_answers_to_training_complaints(tmp_path: Path) -> None:
    _complaints(tmp_path)
    answers = {"t1": json.dumps(GOOD), "t2": "no idea", "t3": json.dumps(GOOD)}
    lines = [json.dumps({"odi_no": o, "raw": r}) + "\n" for o, r in answers.items()]
    (tmp_path / "m_train-0.jsonl").write_text(lines[1])
    with pytest.raises(ValueError, match="none of the 1"):
        train.read_silver(tmp_path, tmp_path, None)
    (tmp_path / "m_train-0.jsonl").write_text("".join(lines[:2]))
    (tmp_path / "m_train-1.jsonl").write_text(lines[2])
    rows, answered = train.read_silver(tmp_path, tmp_path, None)
    assert answered == 3 and set(rows["odi_no"]) == {"t1", "t3"}
    test_id = schema.split_ids("test")[0]
    (tmp_path / "m_train-2.jsonl").write_text(
        json.dumps({"odi_no": test_id, "raw": json.dumps(GOOD)}) + "\n"
    )
    with pytest.raises(ValueError, match="training complaints"):
        train.read_silver(tmp_path, tmp_path, None)


def test_loss_scores_exactly_the_answer(tiny: Path) -> None:
    import torch

    model, _ = generate.load(str(tiny), quantize=False)
    prompts, answers = [[5, 6, 7], [8, 9, 10, 11, 12]], [[13, 14, 15, 2], [16, 2]]
    by_hand = []
    for p, a in zip(prompts, answers, strict=True):
        logp = model(torch.tensor([p + a])).logits[0].log_softmax(-1)
        by_hand.append(-sum(logp[len(p) - 1 + j, t] for j, t in enumerate(a)) / len(a))
    got = train.answer_loss(model, prompts, answers, 0)
    assert got.item() == pytest.approx(sum(x.item() for x in by_hand) / 2, abs=1e-5)


def test_student_learns_to_write_the_answer(tiny: Path, tmp_path: Path) -> None:
    import torch

    model, tokenizer = generate.load(str(tiny), quantize=False)
    # At the default scale a frozen output layer could never give a confident score.
    torch.manual_seed(0)
    torch.nn.init.normal_(model.lm_head.weight, std=0.5)
    model.save_pretrained(tmp_path / "base")
    tokenizer.save_pretrained(tmp_path / "base")
    _complaints(tmp_path)
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    lines = [json.dumps({"odi_no": f"t{i}", "raw": json.dumps(GOOD)}) for i in range(40)]
    (tmp_path / "m_train-0.jsonl").write_text("\n".join(lines) + "\n")
    here = tmp_path.as_posix()
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            "train_extract",
            [
                f"lora.model='{here}/base'", f"silver='{here}'", f"data_dir='{here}'",
                f"results_dir='{here}'", f"output_dir='{here}/models'",
                f"answers_dir='{here}/answers'", f"adapters_dir='{here}/adapters'",
                "lora.epochs=60", "lora.learning_rate=0.02", "lora.micro_batch=16",
                "lora.dropout=0",
            ],
        )  # fmt: skip
    out = train.run(cfg)
    assert out["loss_every_20_steps"][-1] < 0.1 < out["loss_every_20_steps"][0]
    for split, n in (("dev", 100), ("test", 200)):
        rows = generate.saved(tmp_path / "answers" / f"extract_1_7b_s13_{split}.jsonl")
        assert set(rows) == set(schema.split_ids(split)) and len(rows) == n
        # The word-level tokenizer puts spaces between all tokens.
        written = {re.sub(r"\s", "", r) for r in rows.values()}
        expected = schema.dump(GOOD | {"component": ["brakes", "engine"]})  # sorted when parsed
        assert written == {expected.replace(" ", "")}
    assert (tmp_path / "adapters" / "extract_1_7b_s13" / "adapter_model.safetensors").exists()
    assert (tmp_path / "runs" / "extract_1_7b_s13.json").exists()
    assert not list(tmp_path.glob("models/*/checkpoint.pt"))
