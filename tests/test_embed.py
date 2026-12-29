import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hydra import compose, initialize_config_dir

from qualitune.cli import CONFIG_DIR
from qualitune.embed import compress, dense_eval, mine, train
from qualitune.eval import compare, record

PARTS = ["brake", "engine", "airbag", "seat", "mirror", "wiper", "clutch", "horn"]


def _tables(per_part: int = 12) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Each part has one training and one validation recall that share its vocabulary."""
    recalls, pairs = [], []
    for p, part in enumerate(PARTS):
        for split, year in (("train", 2020), ("val", 2023)):
            campaign = f"{split}-{part}"
            car = [{"make": "FORD", "model": f"M{p}", "model_year": 2015}]
            recalls.append(
                (
                    campaign,
                    split,
                    date(year, 6, 1),
                    [part],
                    car,
                    f"the {part} may fail {split}",
                    "crash",
                )
            )
            for i in range(per_part if split == "train" else 2):
                text = f"my {part} broke {'today' if i % 2 else 'again'}"
                pairs.append(
                    (f"{campaign}-{i}", campaign, split, "cited" if i % 2 else "metadata", text,
                     "FORD", f"M{p}", 2015, date(year, 5, 1))
                )  # fmt: skip
    r_cols = ["campaign", "split", "report_date", "labels", "vehicles", "defect", "consequence"]
    p_cols = ["odi_no", "campaign", "split", "tier", "text", "make", "model", "model_year",
              "received_date"]  # fmt: skip
    return (
        pl.DataFrame(pairs, schema=p_cols, orient="row"),
        pl.DataFrame(recalls, schema=r_cols, orient="row"),
    )


def test_training_rows_use_training_split_and_cap() -> None:
    pairs, recalls = _tables()
    rows = train.training_rows(pairs, recalls, tiers=["cited", "metadata"], per_campaign=3, seed=1)
    assert rows.columns == ["anchor", "positive"] and rows.height == 3 * len(PARTS)
    assert not rows["positive"].str.contains("val").any()
    for a, p in rows.rows():
        assert a.split()[1] == p.split()[1]
    with pytest.raises(ValueError, match="synthetic"):
        train.training_rows(pairs, recalls, tiers=["synthetic"], per_campaign=3, seed=1)


def test_training_rows_attach_mined_negative() -> None:
    pairs, recalls = _tables()
    mined = pl.DataFrame(
        [("train-brake-0", "train-brake", "train-horn", 0)],
        schema=["odi_no", "campaign", "negative_campaign", "position"],
        orient="row",
    )
    rows = train.training_rows(
        pairs, recalls, tiers=["metadata"], per_campaign=99, seed=1, negatives=mined
    )
    assert rows.rows() == [
        ("my brake broke again", "the brake may fail train crash", "the horn may fail train crash")
    ]


def test_mining_skips_same_vehicle_other_component_and_near_copies() -> None:
    def car(model: str) -> list[dict[str, object]]:
        return [{"make": "FORD", "model": model, "model_year": 2015}]

    recalls = pl.DataFrame(
        {
            "campaign": ["POS", "SAME_CAR", "OTHER_PART", "COPY", "GOOD"],
            "labels": [["brakes"], ["brakes"], ["engine"], ["brakes"], ["brakes"]],
            "vehicles": [car("A"), car("A"), car("B"), car("C"), car("D")],
        }
    )
    pairs = pl.DataFrame({"odi_no": ["1"], "campaign": ["POS"], "make": ["FORD"], "model": ["A"]})
    docs = np.array([[1, 0], [0.8, 0.6], [0.8, 0.6], [1, 0], [0.6, 0.8]], dtype=np.float32)
    got = mine.candidates(pairs, recalls, docs[:1], docs, top=5)
    assert got["negative_campaign"].to_list() == ["GOOD"]
    ones = np.ones(1, dtype=np.float32)
    assert mine.drop_false_negatives(got, ones, 0.5 * ones, 0.1).height == 1
    assert mine.drop_false_negatives(got, ones, 0.95 * ones, 0.1).height == 0


def test_compression_keeps_ranking_and_reports_size() -> None:
    rng = np.random.default_rng(0)
    docs = compress.truncate(rng.normal(size=(200, 64)).astype(np.float32), 64)
    queries = compress.truncate(docs[:40] + 0.02 * rng.normal(size=(40, 64)), 64)
    ids = [str(i) for i in range(200)]
    rows = compress.study(queries, docs, ids, [{str(i)} for i in range(40)], [64, 32])
    size = {(r["dim"], r["precision"]): r["bytes_per_document"] for r in rows}
    assert size[64, "float32"] == 256 and size[64, "int8"] == 64 and size[32, "binary"] == 4
    assert all(r["ndcg@10"][0] > 0.95 for r in rows if r["dim"] == 64)


def test_compare_needs_identical_queries() -> None:
    a = pl.DataFrame({"odi_no": ["1", "2"], "system": "dense", "tier": "cited", "m": [0.0, 0.5]})
    b = a.with_columns(m=pl.col("m") + 0.5)
    assert compare.compare(a, b, "cited", "dense", "dense", "m")["difference"] == 0.5
    with pytest.raises(ValueError, match="query sets differ"):
        compare.compare(a, b.head(1), "cited", "dense", "dense", "m")


def _tiny_model(path: Path, texts: list[str]) -> None:
    """A randomly initialised one-layer BERT, so that no download is needed."""
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules
    from transformers import BertConfig, BertModel, BertTokenizerFast

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab += sorted({w for t in texts for w in t.lower().split()})
    bert = path.with_name("bert")
    bert.mkdir()
    (bert / "vocab.txt").write_text("\n".join(vocab))
    BertTokenizerFast(str(bert / "vocab.txt")).save_pretrained(bert)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=64, max_position_embeddings=64,
    )  # fmt: skip
    BertModel(config).save_pretrained(bert)
    word = modules.Transformer(str(bert), max_seq_length=32)
    SentenceTransformer(modules=[word, modules.Pooling(32)], device="cpu").save_pretrained(
        str(path)
    )


@pytest.mark.parametrize("extra", [[], ["embed=cached_mnrl"], ["embed=matryoshka"]])
def test_training_learns_on_cpu(tmp_path: Path, extra: list[str]) -> None:
    pytest.importorskip("datasets")
    pairs, recalls = _tables()
    pairs.write_parquet(tmp_path / "pairs.parquet")
    recalls.write_parquet(tmp_path / "recalls.parquet")
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    _tiny_model(tmp_path / "tiny", pairs["text"].to_list() + recalls["defect"].to_list())
    with initialize_config_dir(CONFIG_DIR, version_base="1.3"):
        cfg = compose(
            "train_embed",
            [
                *extra,
                f"embed.model='{(tmp_path / 'tiny').as_posix()}'",
                "embed.batch_size=8", "embed.epochs=15", "embed.learning_rate=5e-3",
                *(["embed.matryoshka_dims=[32,16]"] if "embed=matryoshka" in extra else []),
                f"data_dir='{tmp_path.as_posix()}'", f"results_dir='{tmp_path.as_posix()}'",
                f"output_dir='{tmp_path.as_posix()}'",
            ],
        )  # fmt: skip
    out = train.run(cfg)
    assert out["val_ndcg_by_epoch"][-1] > 0.6
    name = f"emb_{cfg.embed.name}_s13"
    saved = pl.read_parquet(tmp_path / "runs" / f"{name}_queries.parquet")
    assert set(saved["system"]) == {"dense", "dense_filtered"} and "text" not in saved.columns
    assert (tmp_path / name / "model").is_dir() and record.git_hash()


def test_embedding_code_does_not_load_jax(tmp_path: Path) -> None:
    """JAX reserves 75% of the GPU, and bm25s loads it when it is installed."""
    (tmp_path / "jax").mkdir()
    (tmp_path / "jax" / "__init__.py").write_text("")
    code = (
        f"import sys; sys.path.insert(0, {str(tmp_path)!r})\n"
        "import sentence_transformers\n"
        "from qualitune.embed import compress, dense_eval, mine, train\n"
        "assert not {'jax', 'bm25s'} & set(sys.modules)\n"
        "import bm25s\n"
        "assert 'jax' in sys.modules  # the reason for this test"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_encode_halves_batch_when_out_of_memory() -> None:
    import torch

    tried = []

    class Model:
        def encode(self, texts: list[str], batch_size: int, **_: object) -> np.ndarray:
            tried.append(batch_size)
            if batch_size > 16:
                raise torch.OutOfMemoryError
            return np.ones((len(texts), 2))

    assert dense_eval.encode(Model(), ["a", "b"]).shape == (2, 2)
    assert tried == [64, 32, 16]


def test_command_line_steps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import BertConfig, BertForSequenceClassification, BertTokenizerFast

    pairs, recalls = _tables()
    # One shared component, and texts that differ enough not to be skipped as near-copies.
    recalls = recalls.with_columns(
        labels=pl.lit(["brakes"], dtype=pl.List(pl.String)),
        defect=pl.col("campaign").str.split("-").list.last().repeat_by(8).list.join(" "),
        consequence=pl.lit(""),
    )
    pairs.write_parquet(tmp_path / "pairs.parquet")
    recalls.write_parquet(tmp_path / "recalls.parquet")
    (tmp_path / "data_report.json").write_text('{"sha256": {}}')
    tiny, scorer, negatives = (tmp_path / n for n in ("tiny", "scorer", "negatives.parquet"))
    _tiny_model(tiny, pairs["text"].to_list() + recalls["defect"].to_list())
    tokenizer = BertTokenizerFast.from_pretrained(tmp_path / "bert")
    tokenizer.save_pretrained(scorer)
    BertForSequenceClassification(
        BertConfig(
            vocab_size=len(tokenizer),
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=64,
            num_labels=1,
        )
    ).save_pretrained(scorer)

    def call(module: object, *args: object) -> None:
        monkeypatch.setattr(sys, "argv", ["x", *map(str, args)])
        module.main()  # type: ignore[attr-defined]

    data = ("--data", tmp_path)
    scored = ("--model", tiny.as_posix(), *data, "--out", tmp_path, "--device", "cpu")
    with pytest.raises(ValueError, match="no query prompt"):  # a tuned model must name its base
        call(dense_eval, *scored)
    call(dense_eval, *scored, "--prompt-from", "BAAI/bge-m3")
    call(mine, "--model", tiny, "--reranker", scorer, "--margin", -1, *data, "--out", negatives)
    call(compress, "--model", tiny, "--prompt-from", "none", "--name", "t", *data,
         "--out", tmp_path, "--dims", 32, 16)  # fmt: skip
    mined = pl.read_parquet(negatives)
    assert mined.height == pairs.filter(pl.col("split") == "train").height
    assert (mined["campaign"] != mined["negative_campaign"]).all()
    assert {p.name for p in (tmp_path / "runs").glob("*.json")} == {
        "ret_tiny_val.json", "compress_t.json"
    }  # fmt: skip
