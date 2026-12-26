from datetime import date

import numpy as np
import polars as pl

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


def test_candidates_are_the_vehicles_recalls_already_issued() -> None:
    rows, age = fuse.past_candidates(_complaints(), _recalls())[0]
    assert rows.tolist() == [0, 1]
    assert age.tolist() == [789.0, 28.0]


def test_weight_moves_from_similarity_to_age() -> None:
    found = [(np.array([0, 1]), np.array([789.0, 28.0]))]
    sims = [np.array([0.9, 0.5], dtype=np.float32)]
    scale = fuse.spread(sims)
    assert np.isclose(scale, 0.2)
    assert fuse.fuse(found, sims, scale, 0.0) == [[0, 1]]
    assert fuse.fuse(found, sims, scale, 10.0) == [[1, 0]]
    assert fuse.fuse(found, sims, scale, float("inf")) == [[1, 0]]


def test_rescaled_similarities_give_the_same_ranking() -> None:
    found = [(np.arange(4), np.array([10.0, 200.0, 900.0, 50.0]))]
    sims = [np.array([0.1, 0.5, 0.9, 0.3], dtype=np.float32)]
    wide = [s * 3 for s in sims]
    assert fuse.fuse(found, sims, fuse.spread(sims), 0.7) == fuse.fuse(
        found, wide, fuse.spread(wide), 0.7
    )


def test_any_age_setting_adds_older_recalls_and_drops_ambiguous_complaints() -> None:
    sets = fuse.query_sets(_complaints(), _recalls())
    assert sets["same_year"]["val"]["odi_no"].to_list() == ["a"]
    assert sorted(sets["any_age"]["val"]["odi_no"]) == ["a", "b"]
