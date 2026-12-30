import polars as pl

from qualitune.baselines.random_split import run


def test_both_models_are_scored_on_complaints_that_neither_has_seen() -> None:
    parts = ["train"] * 60 + ["val"] * 20 + ["test"] * 20
    words = [("engine stalled on the road", "engine"), ("brake pedal went soft", "brakes")]
    df = pl.DataFrame(
        {
            "odi_no": [str(i) for i in range(100)],
            "text": [words[i % 2][0] for i in range(100)],
            "labels": [[words[i % 2][1]] for i in range(100)],
            "split": parts,
            "split_random": parts[10:] + parts[:10],
        }
    )
    out = run(df)
    # Rows 80 to 89 are in both test sets.
    assert out["same_complaints"]["n"] == 10
    assert out["by_time"]["micro_f1"] == out["at_random"]["micro_f1"] == 1.0
