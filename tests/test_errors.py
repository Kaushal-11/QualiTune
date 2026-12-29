import re

import numpy as np

from qualitune.eval.errors import WAITS, kind, ranks


def test_ranks_come_back_from_reciprocal_ranks() -> None:
    assert ranks(np.array([1.0, 0.5, 1 / 3, 1 / 7, 0.1, 0.0])).tolist() == [1, 2, 3, 7, 10, 0]


def test_kind_compares_car_and_component() -> None:
    cars = [{"make": "FORD", "model": "ESCAPE"}, {"make": "FORD", "model": "FOCUS"}]
    assert kind("FORD", "FOCUS", {"engine"}, cars, {"engine"}) == "same car, same component"
    assert kind("FORD", "FOCUS", {"engine"}, cars, {"brakes"}) == "same car, other component"
    assert kind("FORD", "EDGE", {"engine"}, cars, {"engine"}) == "same make, same component"
    assert kind("KIA", "FOCUS", {"engine"}, cars, {"engine"}) == "other make"


def test_waiting_for_recall_parts_is_found_in_the_text() -> None:
    for text in (
        "The part to do the recall repair was not yet available.",
        "Parts are on BACKORDER until spring.",
        "This recall was issued in May and there is no remedy.",
    ):
        assert re.search(WAITS, text)
    assert not re.search(WAITS, "The engine stalled and the dealer replaced a part.")
