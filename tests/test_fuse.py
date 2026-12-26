from datetime import date

import numpy as np
import polars as pl
import pytest

from qualitune.embed import fuse

CAR = [{"make": "FORD", "model": "F150", "model_year": 2020}]


def _recalls() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "campaign": ["old", "new", "later", "other"],
            "report_date": [date(2021, 1, 1), date(2023, 2, 1), date(2023, 9, 1), date(2023, 1, 1)],
            "vehicles": [CAR, CAR, CAR, [{**CAR[0], "model": "FOCUS"}]],
            "split": ["train", "val", "val", "val"],
        }
    )


def _complaints() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "odi_no": ["a", "b", "c"],
            "make": ["FORD"] * 3,
            "model": ["F150"] * 3,
            "model_year": [2020] * 3,
            "received_date": [date(2023, 3, 1)] * 3,
            "text": ["brake", "engine", "both"],
            "cited_campaigns": [["new"], ["old"], ["old", "new"]],
            "split": ["val"] * 3,
        }
    )


def _found(age: list[float], match: list[int]) -> list[fuse.Candidates]:
    return [fuse.Candidates(np.arange(len(age)), np.array(age), np.array(match))]


def test_candidates_are_the_vehicles_recalls_already_issued() -> None:
    got = fuse.past_candidates(_complaints(), _recalls())[0]
    assert got.rows.tolist() == [0, 1]
    assert got.age.tolist() == [789.0, 28.0]
    assert got.match.tolist() == [fuse.EXACT, fuse.EXACT]


@pytest.mark.parametrize(
    ("a", "b", "same"),
    [
        ("FOCUS", "FOCUS ELECTRIC", True),
        ("F53", "F-53", True),
        ("RAM 1500", "RAM", True),
        ("CHEROKEE", "GRAND CHEROKEE", False),
        ("300", "3000", False),
        ("RAM 1500", "RAM 2500", False),
        ("", "FOCUS", False),
    ],
)
def test_same_name(a: str, b: str, same: bool) -> None:
    assert fuse.same_name(a, b) == fuse.same_name(b, a) == same


def test_wide_index_labels_the_closest_match() -> None:
    def car(model: str, year: int) -> dict[str, object]:
        return {"make": "FORD", "model": model, "model_year": year}

    vehicles = [
        [car("FOCUS", 2014), car("FOCUS", 2015)],
        [car("FOCUS ELECTRIC", 2014)],
        [car("FOCUS", 2015)],
        [car("FOCUS", 2016)],
        [car("FUSION", 2014)],
    ]
    index = fuse.WideIndex(pl.DataFrame({"vehicles": vehicles}))
    assert index.rows("FORD", "FOCUS", 2014) == {0: fuse.EXACT, 1: fuse.NAME, 2: fuse.YEAR}


def test_weight_moves_from_similarity_to_age() -> None:
    found = _found([789.0, 28.0], [0, 0])
    sims = [np.array([0.9, 0.5], dtype=np.float32)]
    scale = fuse.spread(found, sims)
    assert np.isclose(scale, 0.2)
    assert fuse.fuse(found, sims, scale, 0.0) == [[0, 1]]
    assert fuse.fuse(found, sims, scale, 10.0) == [[1, 0]]
    assert fuse.fuse(found, sims, scale, float("inf")) == [[1, 0]]


def test_penalties_drop_or_demote_loose_matches() -> None:
    found = _found([30.0, 30.0, 30.0], [fuse.EXACT, fuse.NAME, fuse.YEAR])
    sims = [np.array([0.1, 0.9, 0.5], dtype=np.float32)]
    assert fuse.fuse(found, sims, 1.0, 0.0) == [[0]]
    assert fuse.fuse(found, sims, 1.0, 0.0, (0.0, 0.0)) == [[1, 2, 0]]
    assert fuse.fuse(found, sims, 1.0, 0.0, (1000.0, float("inf"))) == [[0, 1]]


def test_rescaled_similarities_give_the_same_ranking() -> None:
    found = _found([10.0, 200.0, 900.0, 50.0], [0, 0, 0, 0])
    sims = [np.array([0.1, 0.5, 0.9, 0.3], dtype=np.float32)]
    wide = [s * 3 for s in sims]
    assert fuse.fuse(found, sims, fuse.spread(found, sims), 0.7) == fuse.fuse(
        found, wide, fuse.spread(found, wide), 0.7
    )


def test_any_age_setting_adds_older_recalls_and_drops_ambiguous_complaints() -> None:
    sets = fuse.query_sets(_complaints(), _recalls())
    assert sets["same_year"]["val"]["odi_no"].to_list() == ["a"]
    assert sorted(sets["any_age"]["val"]["odi_no"]) == ["a", "b"]
