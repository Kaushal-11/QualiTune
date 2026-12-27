import json
from pathlib import Path

import polars as pl
import pytest

from qualitune.data import taxonomy
from qualitune.extract import generate, schema, score

GOOD = {
    "component": ["engine", "brakes"],
    "failure_mode": "leak",
    "operating_condition": "highway",
    "safety_relevant": "yes",
}


def test_split_is_fixed_and_disjoint() -> None:
    dev, test = schema.split_ids("dev"), schema.split_ids("test")
    assert (len(set(dev)), len(set(test))) == (100, 200) and not set(dev) & set(test)


def test_prompt_names_every_allowed_value() -> None:
    text = schema.instructions()
    assert set(schema.MODES) == set(taxonomy.load()["failure_mode"])
    assert all(value in text for values in schema.options().values() for value in values)
    example = text.split("Example answer: ")[1].split("\n")[0]
    assert schema.parse(example) is not None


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
    assert out["m"]["all_four_right"] == 1.0
    assert out["always the most common"]["failure_mode_match"] == 0.5


@pytest.fixture(scope="module")
def tiny(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A random two-layer Qwen3 with a word-level tokenizer: no download."""
    import torch

    pytest.importorskip("peft")
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM

    path = tmp_path_factory.mktemp("qwen")
    split = pre_tokenizers.Whitespace()
    words = {w for w, _ in split.pre_tokenize_str(schema.instructions() + " my car stalls")}
    vocab = {w: i for i, w in enumerate(["<pad>", "<unk>", *sorted(words)])}
    raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    raw.pre_tokenizer = split
    PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>",
        chat_template="user {{ messages[0]['content'] }} assistant ",
    ).save_pretrained(path)  # fmt: skip
    torch.manual_seed(0)
    Qwen3ForCausalLM(
        Qwen3Config(
            vocab_size=len(vocab), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, num_key_value_heads=1, head_dim=16, eos_token_id=None,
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
    texts = pl.DataFrame({"odi_no": ids, "text": "my car stalls"})
    texts.write_parquet(tmp_path / "complaints.parquet")
    argv = ["generate", "--model", str(tiny), "--name", "t", "--data", str(tmp_path),
            "--out", str(tmp_path / "out"), "--batch-size", "50"]  # fmt: skip
    monkeypatch.setattr("sys.argv", argv)
    generate.main()
    rows = [json.loads(x) for x in (tmp_path / "out" / "t_dev.jsonl").read_text().splitlines()]
    assert [r["odi_no"] for r in rows] == sorted(ids[:100])
    assert json.loads((tmp_path / "out" / "t_dev.json").read_text())["n"] == 100
