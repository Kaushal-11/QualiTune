from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from hydra import compose, initialize_config_dir

from qualitune.cli import CONFIG_DIR
from qualitune.embed import compress, mine, train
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
