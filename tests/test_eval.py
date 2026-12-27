from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from sklearn.metrics import f1_score, ndcg_score

from qualitune.baselines import retrieval, tfidf
from qualitune.data import noise, pairs, taxonomy
from qualitune.embed import dense_eval
from qualitune.eval import bootstrap, metrics
from qualitune.label import app


def test_f1_matches_sklearn() -> None:
    rng = np.random.default_rng(0)
    truth, pred = rng.random((200, 6)) < 0.3, rng.random((200, 6)) < 0.4
    micro, macro, per_class = metrics.f1_scores(truth, pred)
    assert micro == pytest.approx(f1_score(truth, pred, average="micro"))
    assert macro == pytest.approx(f1_score(truth, pred, average="macro"))
    assert per_class == pytest.approx(f1_score(truth, pred, average=None))


def test_ece_hand_computed() -> None:
    conf = np.array([0.9, 0.9, 0.9, 0.9, 0.1, 0.1])
    correct = np.array([True, True, True, False, False, False])
    assert metrics.ece(conf, correct, bins=10) == pytest.approx(0.15 * 4 / 6 + 0.1 * 2 / 6)


def test_retrieval_scores_hand_computed() -> None:
    s = metrics.retrieval_scores([["a", "b", "c"], ["x", "y"]], [{"b"}, {"q"}])
    assert s["recall@5"].tolist() == [1.0, 0.0]
    assert s["mrr@10"].tolist() == [0.5, 0.0]
    assert s["ndcg@10"][0] == pytest.approx(1 / np.log2(3))


def test_ndcg_matches_sklearn_with_several_relevant() -> None:
    ranked = [[f"d{i}" for i in range(10)]]
    truth = np.array([[1 if i in (2, 5, 9) else 0 for i in range(10)]])
    expected = ndcg_score(truth, -np.arange(10)[None, :], k=10)
    assert metrics.ndcg(ranked, [{"d2", "d5", "d9"}])[0] == pytest.approx(expected)


def test_paired_bootstrap_detects_effect_and_null() -> None:
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 400)
    assert bootstrap.paired_test(a, a + rng.normal(0.3, 0.5, 400))["p"] < 0.01
    noise = rng.normal(0, 0.5, 400)
    assert bootstrap.paired_test(a, a + noise - noise.mean())["p"] > 0.5
    mean, low, high = bootstrap.mean_ci(a)
    assert low < mean < high and high - low == pytest.approx(4 * 1 / 20, rel=0.2)


def test_taxonomy_maps_merges_and_ignores_unknown() -> None:
    codes = [
        ["ENGINE", "ENGINE AND ENGINE COOLING:ENGINE"],
        ["UNKNOWN OR OTHER"],
        ["PARKING BRAKE:X", "AIR BAGS"],
    ]
    df = taxonomy.add_labels(pl.DataFrame({"components": codes}))
    assert df["labels"].to_list() == [["engine"], [], ["air_bags", "brakes"]]


def _recalls() -> pl.DataFrame:
    car = [{"make": "FORD", "model": "X", "model_year": 2015}]
    return pl.DataFrame(
        {
            "campaign": ["R1", "R2", "R3"],
            "split": ["train", "test", "test"],
            "report_date": [date(2020, 6, 1), date(2024, 6, 1), date(2024, 9, 1)],
            "labels": [["brakes"], ["brakes"], ["engine"]],
            "vehicles": [car, car, car],
            "defect": ["brake hose rupture", "brake pedal detaches", "engine stall"],
            "consequence": ["crash", "crash", None],
        }
    )


def _complaints() -> pl.DataFrame:
    rows = [
        # id, date, split, labels, cited
        ("cites_same_split", date(2024, 7, 1), "test", ["brakes"], ["R2"]),
        ("cites_train_recall", date(2024, 7, 1), "test", ["brakes"], ["R1"]),
        ("cites_two", date(2024, 7, 1), "test", ["brakes"], ["R2", "R3"]),
        ("before_recall", date(2024, 2, 1), "test", ["engine"], []),
        ("after_recall", date(2024, 12, 1), "test", ["engine"], []),
        ("other_part", date(2024, 2, 1), "test", ["seats"], []),
    ]
    schema = ["odi_no", "received_date", "split", "labels", "cited_campaigns"]
    return pl.DataFrame(rows, schema=schema, orient="row").with_columns(
        make=pl.lit("FORD"), model=pl.lit("X"), model_year=pl.lit(2015, dtype=pl.Int64)
    )


def test_pairs_are_unambiguous_and_never_cross_splits() -> None:
    got = pairs.build_pairs(_complaints(), _recalls())
    assert sorted(got.select("odi_no", "campaign", "tier").rows()) == [
        ("before_recall", "R3", "metadata"),
        ("cites_same_split", "R2", "cited"),
    ]


def test_retrieval_baselines_rank_as_expected() -> None:
    q = pl.DataFrame(
        {
            "text": ["my engine will stall", "brake pedal fell off"],
            "make": ["FORD", "FORD"],
            "model": ["X", "UNKNOWN"],
            "model_year": [None, 2015],
            "received_date": [date(2024, 9, 2), date(2024, 1, 1)],
            "campaign": ["R3", "R2"],
        }
    )
    out, scores = retrieval.evaluate(q.with_columns(odi_no=pl.Series(["1", "2"])), _recalls(), k=2)
    assert scores.height == 6
    assert out["bm25"]["mrr@10"][0] == 1.0
    assert out["metadata_only"]["mrr@10"][0] == 0.5  # the unknown model finds nothing


def test_dense_rank_respects_allowed_rows() -> None:
    docs = np.eye(3, dtype=np.float32)
    query = np.array([[0.1, 0.9, 0.5]], dtype=np.float32)
    assert dense_eval.rank(query, docs, k=2) == [[1, 2]]
    assert dense_eval.rank(query, docs, [[0, 2]], k=2) == [[2, 0]]
    assert dense_eval.rank(query, docs, [[]], k=2) == [[]]


def test_labelling_queue_reads_latest_answer(tmp_path: Path) -> None:
    path = tmp_path / "a.jsonl"
    path.write_text('{"odi_no": "1", "v": 1}\n{"odi_no": "1", "v": 2}\n')
    assert app.load_done(path) == {"1": {"odi_no": "1", "v": 2}}
    assert app.load_done(tmp_path / "none.jsonl") == {}


def _toy_labelled(n: int = 240) -> pl.DataFrame:
    kinds = [
        ("brakes grind and the pedal is soft", "brakes"),
        ("engine stalls and smokes", "engine"),
    ]
    rows = [(f"{kinds[i % 2][0]} case {i % 9}", [kinds[i % 2][1]]) for i in range(n)]
    return pl.DataFrame(rows, schema=["text", "labels"], orient="row")


def test_tfidf_learns_and_shuffled_labels_do_not() -> None:
    df = _toy_labelled()
    assert tfidf.evaluate(df, df.with_row_index("odi_no"), 0.5)[0]["micro_f1"] == 1.0
    shuffled = df.with_columns(pl.col("labels").shuffle(seed=1))
    assert tfidf.evaluate(shuffled, df.with_row_index("odi_no"), 0.5)[0]["micro_f1"] < 0.75


def test_noise_audit_finds_planted_errors() -> None:
    df = _toy_labelled()
    labels = df["labels"].to_list()
    planted = [4, 50, 101]
    for i in planted:
        labels[i] = ["engine"] if labels[i] == ["brakes"] else ["brakes"]
    out = noise.flag_issues(df.with_columns(pl.Series("labels", labels)))
    assert set(planted) <= set(np.flatnonzero(out["label_issue"].to_numpy()).tolist())
    assert out["label_issue"].sum() < 20


def test_learning_curve_pairs_runs_and_draws_every_size(tmp_path: Path) -> None:
    from xml.etree import ElementTree

    from qualitune.eval import learning_curve

    (tmp_path / "runs").mkdir()
    ids = [str(i) for i in range(40)]
    weak = pl.DataFrame({"odi_no": ids, "hits": [1, 0] * 20, "predicted": 1, "actual": 1})
    strong = weak.with_columns(hits=pl.lit(1)).reverse()  # another order must not matter
    weak.write_parquet(tmp_path / "runs" / "weak_queries.parquet")
    strong.write_parquet(tmp_path / "runs" / "strong_queries.parquet")
    gain, low, high = learning_curve.f1_gain("weak", "strong", tmp_path)
    assert gain == 0.5 and 0 < low < gain < high < 1
    strong.head(39).write_parquet(tmp_path / "runs" / "short_queries.parquet")
    with pytest.raises(ValueError, match="complaints differ"):
        learning_curve.f1_gain("weak", "short", tmp_path)

    svg = learning_curve.draw_svg({1000: 0.66, 5000: 0.72}, {1000: 0.56, 5000: 0.65})
    root = ElementTree.fromstring(svg)
    assert len(root.findall("{http://www.w3.org/2000/svg}circle")) == 4
    assert "TF-IDF 0.650" in svg
