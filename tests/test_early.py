from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qualitune.early import backtest, similar, trend, vectors

SPIKE = 40  # month in which the planted defect starts


def _complaints() -> pl.DataFrame:
    """Two complaints a month for each of 20 cells. FOCUS brakes jump to 12 in three months."""
    rows = []
    for month in range(60):
        day = date(2015 + month // 12, month % 12 + 1, 10)
        for model in ("FOCUS", "ESCAPE", "FUSION", "EDGE", "RANGER"):
            for label in ("brakes", "engine", "seats", "tires"):
                jump = model == "FOCUS" and label == "brakes" and SPIKE <= month < SPIKE + 3
                for _ in range(12 if jump else 2):
                    rows.append(("FORD", model, 2016 if jump else 2012, day, [label]))
    df = pl.DataFrame(
        rows, schema=["make", "model", "model_year", "received_date", "labels"], orient="row"
    )
    return df.with_row_index("odi_no").with_columns(
        pl.col("odi_no").cast(pl.String),
        duplicate_of=pl.lit(None, pl.String),
        recall_notice=pl.lit(False),
        cited_campaigns=pl.lit([], pl.List(pl.String)),
    )


def _recall(
    name: str, day: date, model: str, year: int, label: str = "brakes"
) -> dict[str, object]:
    vehicles = [{"make": "FORD", "model": model, "model_year": year}]
    return {"campaign": name, "report_date": day, "vehicles": vehicles, "labels": [label]}


def _outcomes(*recalls: dict[str, object]) -> tuple[trend.Counts, backtest.Outcomes, int]:
    rows = trend.events(_complaints())
    counts = trend.count(rows, 60)
    cell = counts.cells.filter(model="FOCUS", label="brakes")["cell"].item()
    return counts, backtest.Outcomes(rows, counts, pl.DataFrame(list(recalls))), cell


def test_months() -> None:
    assert backtest.month_of("2015-01") == 0 and backtest.month_of("2024-02") == 109
    assert trend.month_end(0) == date(2015, 2, 1) and trend.month_end(11) == date(2016, 1, 1)
    df = pl.DataFrame({"d": [date(2015, 1, 31), date(2024, 2, 1)]})
    assert df.select(trend.month_index("d")).to_series().to_list() == [0, 109]


def test_complaints_about_a_known_recall_are_not_counted() -> None:
    df = (
        _complaints()
        .head(4)
        .with_columns(
            duplicate_of=pl.Series(["x", None, None, None], dtype=pl.String),
            recall_notice=pl.Series([False, True, False, False]),
            cited_campaigns=pl.Series([[], [], ["20V123000"], []], dtype=pl.List(pl.String)),
        )
    )
    assert trend.events(df)["odi_no"].to_list() == ["3"]


@pytest.mark.parametrize("name", list(trend.SCORES))
def test_scores_never_see_the_future(name: str) -> None:
    n = np.random.default_rng(0).poisson(4, (30, 48)).astype(float)
    whole = trend.SCORES[name](n)
    for month in (3, 20, 40):
        assert np.array_equal(trend.SCORES[name](n[:, : month + 1])[:, -1], whole[:, month])


def test_window_by_hand() -> None:
    n = np.array([[1.0, 2, 3, 4, 5]])
    assert trend.window(n, 2).tolist() == [[1, 3, 5, 7, 9]]
    assert trend.window(n, 2, lag=2).tolist() == [[0, 0, 1, 3, 5]]


def test_growth_finds_the_planted_defect_and_ignores_a_general_rise() -> None:
    counts, _, cell = _outcomes(_recall("A", date(2018, 9, 1), "FOCUS", 2016))
    score = trend.growth(counts.n)
    assert np.unravel_index(score[:, 15:].argmax(), score[:, 15:].shape)[0] == cell
    assert score[cell, SPIKE + 2] > 3
    doubled = np.full((10, 30), 10.0)
    doubled[:, 24:] *= 2
    assert np.abs(trend.growth(doubled)[:, 15:]).max() < 0.01


def test_a_cell_is_quiet_for_a_year_after_an_alarm() -> None:
    score = np.zeros((1, 60))
    score[0, [16, 20, 27, 28, 45]] = 5
    recent = np.full((1, 60), 9.0)
    assert trend.alarms(score, recent, 5, 0, 59) == [(0, 16), (0, 28), (0, 45)]
    assert trend.alarms(score, recent, 5, 20, 40) == [(0, 28)]  # 16 still silences 20 and 27
    assert trend.alarms(score, recent, 5, 0, 59, min_recent=10) == []


def test_threshold_gives_the_alarm_budget() -> None:
    n = np.random.default_rng(1).poisson(6, (200, 60)).astype(float)
    score, recent = trend.growth(n), trend.window(n, 3)
    limit = trend.threshold_for(score, recent, 2, 20, 59)
    assert 1.5 <= len(trend.alarms(score, recent, limit, 20, 59)) / 40 <= 2


def test_alarm_is_right_only_before_a_recall_of_the_same_defect() -> None:
    month = SPIKE + 2
    raised = trend.month_end(month)
    later = raised + timedelta(100)
    for recall, right, known in (
        (_recall("A", later, "FOCUS", 2016), True, False),
        (_recall("A", later, "FOCUS ELECTRIC", 2016), True, False),
        (_recall("A", later, "FOCUS", 2012), False, False),  # other model years
        (_recall("A", later, "FOCUS", 2016, "engine"), False, False),
        (_recall("A", later, "ESCAPE", 2016), False, False),
        (_recall("A", raised, "FOCUS", 2016), False, True),  # issued on the same day: not early
        (_recall("A", raised + timedelta(365), "FOCUS", 2016), True, False),
        (_recall("A", raised + timedelta(366), "FOCUS", 2016), False, False),
        (_recall("A", raised - timedelta(364), "FOCUS", 2016), False, True),
    ):
        _, out, cell = _outcomes(recall)
        assert (out.right[cell, month], out.known[cell, month]) == (right, known), recall


def test_lead_time_counts_from_the_first_alarm() -> None:
    month = SPIKE + 2
    recall = _recall("A", trend.month_end(month) + timedelta(100), "FOCUS", 2016)
    _, out, cell = _outcomes(recall, _recall("B", date(2019, 1, 1), "EDGE", 2016))
    days = (trend.month_end(month) - trend.month_end(month - 1)).days
    assert out.leads([(cell, month), (cell, month - 1)]) == {"A": 100 + days}
    # B has no earlier complaint about its model year, so nobody could have seen it coming.
    assert out.visible(15, 59) == {"A"}
    got = backtest.evaluate(out, [(cell, month), (cell + 1, month)], 15, 59)
    assert got["precision"] == 0.5 and got["recalls_warned"] == 1 and got["median_lead_days"] == 100


def test_another_model_with_a_longer_name_is_not_the_same_car() -> None:
    month, later = SPIKE + 2, date(2018, 9, 1)
    sport = _recall("A", later, "FOCUS SPORT", 2016)
    _, out, cell = _outcomes(sport, _recall("B", date(2015, 2, 1), "FOCUS", 2010))
    assert not out.right[cell, month]


def test_investigations_take_the_shape_of_recalls() -> None:
    rows = [
        ("PE18001", "FORD", "FOCUS", 2016, "SERVICE BRAKES", date(2018, 9, 1)),
        ("PE18001", "FORD", "FOCUS", 2017, "SERVICE BRAKES", date(2018, 9, 1)),
        ("EA18001", "FORD", "EDGE", 2016, "ENGINE", date(2018, 9, 1)),
    ]
    cols = ["action_no", "make", "model", "model_year", "component", "open_date"]
    got = backtest.openings(pl.DataFrame(rows, schema=cols, orient="row"))
    assert got["campaign"].to_list() == ["PE18001"] and got["labels"].to_list() == [["brakes"]]
    assert [v["model_year"] for v in got["vehicles"][0]] == [2016, 2017]


def test_vectors_keep_their_complaint_and_direction(tmp_path: Path) -> None:
    class Model:
        def encode(self, part: list[str], **_: object) -> np.ndarray:
            vec = np.array([[len(t), t.count("a") + 1, 3.0] for t in part])
            return vec / np.linalg.norm(vec, axis=1, keepdims=True)

    df = (
        _complaints()
        .head(50)
        .with_columns(
            text=pl.Series(["a" * (i % 7) + "b" * i for i in range(50)]),
            recall_notice=pl.Series([i == 4 for i in range(50)]),
        )
    )
    df.write_parquet(tmp_path / "complaints_full.parquet")
    rows = vectors.texts(tmp_path)
    assert rows.height == 49 and "4" not in rows["odi_no"]
    np.save(tmp_path / "m.npy", vectors.run(Model(), rows, chunk=20))
    rows.select("odi_no").write_parquet(tmp_path / "m_ids.parquet")
    ids = ["30", "7", "12"]
    got = vectors.load(tmp_path, "m", ids)
    exact = Model().encode([df["text"][int(i)] for i in ids])
    assert np.abs(got - exact).max() < 0.01
    with pytest.raises(ValueError, match="no vector"):
        vectors.load(tmp_path, "m", ["4"])


def test_neighbours_match_a_direct_count() -> None:
    rng = np.random.default_rng(0)
    events = _complaints().sample(400, seed=1).pipe(trend.events)
    vec = rng.normal(size=(events.height, 4)).astype(np.float32)
    vec /= np.linalg.norm(vec, axis=1, keepdims=True)
    groups = similar.by_cell(events)
    limits = similar.cutoffs(vec, groups, [0.5, 0.9], pairs=5000)
    near = similar.neighbours(vec, groups, limits)
    cells, month = events.select(trend.CELL).rows(), events["month"].to_numpy()
    for i in range(0, events.height, 23):
        for k, limit in enumerate(limits):
            for column in range(near.shape[2]):
                then = month[i] - similar.SPAN + column
                by_hand = sum(
                    cells[j] == cells[i] and month[j] == then and vec[i] @ vec[j] >= limit
                    for j in range(events.height)
                )
                assert near[k, i, column] == by_hand


def test_text_growth_equals_counts_when_all_texts_agree_and_never_sees_the_future() -> None:
    events = trend.events(_complaints())

    def score(rows: pl.DataFrame, months: int) -> tuple[trend.Counts, np.ndarray]:
        counts = trend.count(rows, months)
        same = np.ones((rows.height, 1), dtype=np.float32)
        near = similar.neighbours(same, similar.by_cell(rows), np.array([0.5]))
        return counts, similar.growth(near[0], rows, counts)

    counts, whole = score(events, 60)
    assert np.allclose(whole[:, 14:], trend.growth(counts.n)[:, 14:].clip(0))  # never negative
    _, early = score(events.filter(pl.col("month") <= 41), 42)
    assert np.allclose(early[:, 41], whole[:, 41])


def test_strict_check_credits_a_recall_once() -> None:
    month = SPIKE + 2
    recall = _recall("A", trend.month_end(month) + timedelta(100), "FOCUS", 2016)
    recall["labels"] = ["brakes", "engine"]
    recall["vehicles"] = [{"make": "FORD", "model": "FOCUS", "model_year": y} for y in (2012, 2016)]
    counts, out, brakes = _outcomes(recall)
    engine = counts.cells.filter(model="FOCUS", label="engine")["cell"].item()
    seats = counts.cells.filter(model="FOCUS", label="seats")["cell"].item()
    got = backtest.evaluate(out, [(brakes, month), (engine, month), (seats, month)], 15, 59)
    assert (got["alarms"], got["right"]) == (3, 2)
    assert (got["once_per_recall"]["alarms"], got["once_per_recall"]["right"]) == (2, 1)
