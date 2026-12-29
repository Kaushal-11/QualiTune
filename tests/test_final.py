import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qualitune.eval import classification, final
from qualitune.lora import train

sys.path.insert(0, str(Path(__file__).parent))
from test_lora import WORDS, _complaints, _config, tiny  # noqa: F401


def _all_splits() -> pl.DataFrame:
    df = _complaints()
    val = df.filter(pl.col("split") == "val")
    more = [
        val.with_columns(split=pl.lit(s), odi_no=pl.lit(s) + pl.col("odi_no")) for s in final.SPLITS
    ]
    return pl.concat([df, *more])


def test_holm_by_hand() -> None:
    got = final.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert [got[k]["p_holm"] for k in "acb"] == pytest.approx([0.03, 0.06, 0.06])
    assert [got[k]["significant"] for k in "acb"] == [True, False, False]


def test_gain_finds_an_effect_and_no_effect() -> None:
    rng = np.random.default_rng(0)
    actual = np.ones(500, dtype=np.int64)
    weak, strong = (rng.random(500) < 0.6).astype(int), (rng.random(500) < 0.8).astype(int)
    a, b = (np.stack([h, actual, actual], axis=1) for h in (weak, strong))
    got = final.gain(a, b, reps=300)
    assert got["low"] > 0 and got["p"] < 0.01
    assert got["difference"] == pytest.approx(strong.mean() - weak.mean())
    assert final.gain(a, a, reps=300)["p"] == 1


def _write_runs(folder: Path) -> None:
    ids = [str(i) for i in range(60)]
    rows = pl.DataFrame({"odi_no": ids, "labels": [["brakes"]] * 60})
    truth = classification.indicator(rows["labels"].to_list())
    (folder / "data_report.json").write_text('{"sha256": {}}')
    quality = {
        "lora_full_s13": 6,
        "lora_full_s14": 7,
        "deberta_s13": 3,
        "deberta_s14": 4,
        "tfidf": 2,
    }
    for name, every in quality.items():
        prob = truth * 0.9
        prob[::every] = 0  # misses every n-th complaint
        for split in final.SPLITS:
            final.save(name, split, rows, prob, 0.5, {}, folder)
    scores = pl.DataFrame({"odi_no": ids, "good": np.linspace(0, 1, 60)})

    def system(tier: str, name: str, best: float) -> pl.DataFrame:
        return scores.select("odi_no", (pl.col("good") * best).alias("ndcg@10")).with_columns(
            tier=pl.lit(tier), system=pl.lit(name)
        )

    seeds = [f"default_s{s}" for s in (13, 14, 15)]
    for split in final.SPLITS:
        for name in ("Qwen3-Embedding-0.6B", "bge-small-en-v1.5", *seeds):
            df = system("cited", "dense", 0.7 if name in seeds else 0.3)
            df.write_parquet(folder / "runs" / f"ret_{name}_{split}_queries.parquet")
        names = [("lookup_wide", 0.3), ("base_fused_wide", 0.5)]
        names += [(f"tuned_s{s}_fused_wide", 0.7) for s in (13, 14, 15)]
        parts = [system(t, n, best) for t in ("same_year", "any_age") for n, best in names]
        pl.concat(parts).write_parquet(folder / "runs" / f"fuse_{split}_queries.parquet")
    day = [date(2024 + i % 2, 1, 1) for i in range(60)]
    pl.DataFrame(
        {"odi_no": ids, "received_date": day, "post_llm_release": [d.year > 2024 for d in day]}
    ).write_parquet(folder / "complaints.parquet")
    pl.DataFrame(
        {
            "odi_no": ids,
            "cited_campaigns": [["A" if i < 30 else "B", "x"] for i in range(60)],
            "make": "FORD",
            "model": "F-150",
            "text": ["My Ford stalls" if i < 20 else "It stalls" for i in range(60)],
        }
    ).write_parquet(folder / "complaints_full.parquet")
    pl.DataFrame({"campaign": ["A", "B"]}).write_parquet(folder / "recalls.parquet")
    planned = [{"a": ["qwen_1_7b"], "b": ["x", "y", "z"], "p": 0.0002}]
    (folder / "extraction_test.json").write_text(json.dumps({"comparisons": planned}))


def test_report_joins_all_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write_runs(tmp_path)
    monkeypatch.setattr("sys.argv", ["final", "--results", str(tmp_path), "--data", str(tmp_path)])
    final.main()
    out = json.loads((tmp_path / "final.json").read_text())
    f1 = out["micro_f1"]["test"]
    assert f1["lora_full"][0] > f1["deberta"][0] > f1["tfidf"][0]
    assert len(out["planned_comparisons"]) == 3
    assert out["retrieval"]["difference"] == pytest.approx(0.2)
    assert out["by_period"]["2024"]["n"] == out["by_period"]["after_qwen3_release"]["n"] == 30
    search = out["recall_search"]["test, any_age, base_fused_wide"]
    assert (search["n"], search["recalls"]) == (60, 2)
    assert search["difference"] == pytest.approx(0.1)
    # Only two recalls: their own means are the widest possible interval.
    assert (search["low"], search["high"]) == pytest.approx((0.2 * 14.5 / 59, 0.2 * 44.5 / 59))
    named = out["recall_search_by_car_named"]
    assert (named["named"]["n"], named["not_named"]["n"]) == (20, 40)
    assert named["named"]["tuned"] == pytest.approx(0.7 * 9.5 / 59)
    # Two seeds are pooled: 50 + 51 hits, no wrong label.
    assert f1["lora_full"][0] == pytest.approx(2 * 101 / (101 + 120))


def test_adapter_is_scored_with_its_validation_threshold(
    tiny: Path,  # noqa: F811
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from qualitune.lora import score

    _all_splits().write_parquet(tmp_path / "complaints.parquet")
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    run = train.run(
        _config(tiny, tmp_path, "lora.n_train=null", "lora.epochs=20", "lora.learning_rate=1e-2")
    )
    argv = ["score", "--run", "lora_default_s13", "--data", str(tmp_path), "--split", "test",
            "--results", str(tmp_path)]  # fmt: skip
    good = tmp_path / "lora_default_s13" / "adapter"
    monkeypatch.setattr("sys.argv", [*argv, "--adapter", str(good)])
    score.main()
    out = json.loads((tmp_path / "runs" / "final_lora_default_s13_test.json").read_text())
    # The test complaints are copies of the validation ones here.
    assert out["metrics"]["micro_f1"] == pytest.approx(run["micro_f1"])
    assert out["metrics"]["threshold"] == run["threshold"]

    from safetensors.numpy import load_file, save_file

    weights = load_file(good / "adapter_model.safetensors")
    save_file({k: -v if "lora_B" in k else v for k, v in weights.items()},
              good / "adapter_model.safetensors")  # fmt: skip
    with pytest.raises(ValueError, match="does not repeat"):
        score.main()


def test_deberta_learns_and_keeps_its_threshold(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import (
        DebertaV2Config,
        DebertaV2ForSequenceClassification,
        PreTrainedTokenizerFast,
    )

    from qualitune.baselines import deberta
    from qualitune.data.taxonomy import classes

    words = ["<pad>", "<unk>", "my", "again", *WORDS.values()]
    raw = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.Whitespace()
    base = tmp_path / "base"
    PreTrainedTokenizerFast(
        tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>"
    ).save_pretrained(base)
    torch.manual_seed(0)
    DebertaV2ForSequenceClassification(
        DebertaV2Config(
            vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=64, relative_attention=True, position_biased_input=False,
            num_labels=len(classes()), pooler_hidden_size=32, hidden_dropout_prob=0,
            attention_probs_dropout_prob=0, pooler_dropout=0,
        )
    ).half().save_pretrained(base)  # fmt: skip
    _all_splits().write_parquet(tmp_path / "complaints.parquet")
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    argv = ["deberta", "--model", str(base), "--data", str(tmp_path), "--results", str(tmp_path),
            "--epochs", "60", "--learning-rate", "3e-3"]  # fmt: skip
    monkeypatch.setattr("sys.argv", argv)
    deberta.main()

    def read(name: str) -> dict[str, object]:
        return json.loads((tmp_path / "runs" / f"{name}.json").read_text())["metrics"]

    val, test = read("cls_deberta_s13"), read("final_deberta_s13_test")
    assert val["micro_f1"] > 0.9 and test["micro_f1"] == pytest.approx(val["micro_f1"])
    assert test["threshold"] == val["threshold"]
    assert (tmp_path / "runs" / "final_deberta_s13_heldout_make_queries.parquet").exists()
