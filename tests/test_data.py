import json
import zipfile
from datetime import date
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from omegaconf import OmegaConf

from qualitune.data import clean, dedup, ingest, pipeline, splits
from qualitune.data.pii import find_campaigns, has_leak, is_recall_notice, scrub
from qualitune.parallel import map_chunks

LONG = (
    "the transmission jerks hard between second and third gear when the engine is cold and the "
    "dealer could not reproduce the problem after keeping my car for three full days"
)


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("NHTSA CAMPAIGN NUMBER: 14V346000 (AIR BAGS)", ["14V346000"]),
        ("recall 14v-346 and 14V 346 000", ["14V346000"]),
        ("recalls 19V-182 then 20V027000", ["19V182000", "20V027000"]),
        ("RECALL# 14V28400 and 14V346 2015 model", ["14V284000", "14V346000"]),
        ("a 12V battery and 120V400 watts", []),
    ],
)
def test_find_campaigns(text: str, expected: list[str]) -> None:
    assert find_campaigns(text) == expected


def test_scrub_masks_identifiers_and_keeps_content() -> None:
    raw = (
        "VIN 1FTFW1ET5DFC10312, call (555) 123-4567 or 555-123-4567, a.b@mail.com, "
        "recall 21S24 / 14V-346. F150 at 65 mph, 120000 miles, VIN: 1FTFW1ET***"
    )
    out = scrub(raw, {"21S24"})
    for secret in ("1FTFW1ET", "4567", "mail.com", "21S24", "14V-346"):
        assert secret not in out
    assert "F150 at 65 mph, 120000 miles" in out
    assert has_leak(raw) and not has_leak(out)


def test_vin_word_does_not_swallow_ordinary_text() -> None:
    assert (
        scrub("the VIN was not included in the recall") == "the VIN was not included in the recall"
    )


def test_dedup_groups_exact_and_near_but_not_different() -> None:
    near = LONG.replace("three full days", "three days")
    other = (
        "steering wheel locked while turning left at an intersection and the airbag light came on"
    )
    ids = dedup.duplicate_clusters([LONG, other, near, LONG.upper() + "!!", other + " again today"])
    assert ids[0] == ids[2] == ids[3] == 0
    assert ids[1] == 1


def test_signature_estimates_jaccard() -> None:
    a, b = LONG, LONG + " " + LONG[::-1]
    sa, sb = set(dedup.shingles(a).tolist()), set(dedup.shingles(b).tolist())
    sig = dedup.signatures([a, b])
    true = len(sa & sb) / len(sa | sb)
    assert (sig[0] == sig[1]).mean() == pytest.approx(true, abs=0.15)


def test_splits_boundaries_and_heldout() -> None:
    df = pl.DataFrame(
        {
            "make": ["FORD"] * 4 + ["BMW"],
            "d": [
                date(2022, 12, 31),
                date(2023, 1, 1),
                date(2024, 1, 1),
                date(2025, 5, 1),
                date(2020, 1, 1),
            ],
        }
    )
    out = splits.add_splits(
        df, date="d", train_end=2022, val_year=2023, heldout_makes=["BMW"],
        llm_release="2025-04-29", seed=1,
    )  # fmt: skip
    assert out["split"].to_list() == ["train", "val", "test", "test", "heldout_make"]
    assert sorted(out["split_random"]) == sorted(out["split"])
    assert out["split_random"][4] == "heldout_make"
    assert out["post_llm_release"].to_list() == [False, False, False, True, False]


def test_manufacturer_codes_exclude_model_names() -> None:
    recalls = pl.DataFrame(
        {
            "mfr_campaigns": [["21S24", "F150", "1234", "NR"]],
            "vehicles": [[{"make": "FORD", "model": "F-150", "model_year": 2015}]],
        }
    )
    assert clean.manufacturer_codes(recalls) == {"21S24"}


def _line(width: int, values: dict[int, str]) -> str:
    return "\t".join(values.get(i, "") for i in range(width))


def _complaint(n: int, odi: str, make: str, day: str, comp: str, text: str, kind: str = "V") -> str:
    return _line(
        51,
        {0: str(n), 1: odi, 3: make, 4: "X", 5: "2015", 6: "N", 8: "Y", 11: comp, 14: "SECRETVIN",
         16: day, 19: text, 45: kind, 50: "SECRETNAME"},
    )  # fmt: skip


def test_pipeline_end_to_end(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    alt = (
        'brakes grind loudly "every" morning and the pedal goes soft on highways, recall 14V346000'
    )
    complaints = [
        _complaint(1, "100", "FORD", "20180101", "POWER TRAIN", LONG),
        _complaint(2, "100", "FORD", "20180101", "ENGINE", LONG),
        _complaint(3, "101", "FORD", "20240105", "POWER TRAIN", LONG),
        _complaint(4, "102", "FORD", "20240105", "SERVICE BRAKES", alt),
        _complaint(5, "103", "BMW", "20190105", "STEERING", "bmw steering " + LONG[::-1]),
        _complaint(6, "104", "FORD", "20190105", "TIRES", LONG, kind="T"),
        _complaint(7, "105", "FORD", "20190105", "ENGINE", "too short"),
    ]
    (raw / "c.txt").write_text("\n".join(complaints) + "\n", encoding="cp1252")
    recall = {1: "14V346000", 2: "FORD", 3: "X", 4: "2015", 5: "14S21", 6: "SERVICE BRAKES",
              10: "V", 11: "10", 15: "20140601", 19: "Brake fault", 20: "Crash",
              21: "Fix"}  # fmt: skip
    (raw / "r.txt").write_text(
        "\n".join(_line(27, {**recall, 0: str(i), 3: m}) for i, m in enumerate("XY")) + "\n"
    )
    (raw / "i.txt").write_text(_line(11, {0: "PE1", 6: "20140101", 7: "20140301"}) + "\n")
    cfg = OmegaConf.create(
        {
            "raw_dir": str(raw), "processed_dir": str(tmp_path / "p"),
            "results_dir": str(tmp_path / "res"),
            "files": {"complaints": ["c.txt"], "recalls": "r.txt", "investigations": "i.txt"},
            "min_words": 8, "top_makes": 1, "heldout_makes": ["BMW"], "near_dup_threshold": 0.8,
            "train_end": 2022, "val_year": 2023, "llm_release": "2025-04-29", "target_size": 100,
            "seed": 1,
        }
    )  # fmt: skip
    report = pipeline.run(cfg)
    df = pl.read_parquet(tmp_path / "p" / "complaints.parquet")
    # 101 repeats 100's text in a later split, so it must be gone.
    assert dict(zip(df["odi_no"], df["split"], strict=True)) == {
        "100": "train", "102": "test", "103": "heldout_make",
    }  # fmt: skip
    row = df.row(by_predicate=pl.col("odi_no") == "100", named=True)
    assert row["components"] == ["ENGINE", "POWER TRAIN"] and row["fire"] and not row["crash"]
    cited = df.row(by_predicate=pl.col("odi_no") == "102", named=True)
    assert cited["cited_campaigns"] == ["14V346000"] and '"every"' in cited["text"]
    assert "SECRET" not in str(df.to_dicts())
    recalls = pl.read_parquet(tmp_path / "p" / "recalls.parquet")
    assert recalls.height == 1 and len(recalls["vehicles"][0]) == 2
    assert report["complaints_citing_known_campaign"] == 1
    assert json.loads((tmp_path / "res" / "data_report.json").read_text()) == report


def test_download_rejects_changed_file(tmp_path: Path) -> None:
    (tmp_path / "a.zip").write_bytes(b"new")
    manifest = tmp_path / "snapshot.json"
    manifest.write_text(json.dumps({"a.zip": "0" * 64}))
    with pytest.raises(ValueError, match="pinned snapshot"):
        ingest.download("http://unused", ["a.zip"], tmp_path, manifest)


def test_verify_zip_rejects_truncated_archive(tmp_path: Path) -> None:
    good, bad = tmp_path / "good.zip", tmp_path / "bad.zip"
    with zipfile.ZipFile(good, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("a.txt", LONG * 50)
    ingest.verify_zip(good)
    bad.write_bytes(good.read_bytes()[:-60])
    with pytest.raises(ValueError, match="complete zip"):
        ingest.verify_zip(bad)


def test_scrub_removes_component_label_after_campaign() -> None:
    raw = "NHTSA Campaign Number: 25V347000 (STRUCTURE); 14V-346 (AIR BAGS however, the part"
    out = scrub(raw)
    assert "STRUCTURE" not in out and "AIR BAGS" not in out and not has_leak(out)
    assert has_leak("[RECALL_ID] (STRUCTURE)")
    nested = scrub("14V-346 (stability control (ESC), Service Brakes) (AIR BAGS) then it stalled")
    assert nested == "[RECALL_ID] then it stalled"
    assert scrub("14V-346 (AIR BAGS, the car stalled twice") == "[RECALL_ID], the car stalled twice"
    assert scrub("14V346 2015 model") == "[RECALL_ID] 2015 model"


def test_recall_notice_needs_letter_and_no_failure() -> None:
    letter = "The contact received notification of NHTSA Campaign Number 25V347000. "
    assert is_recall_notice(letter + "The contact had not experienced a failure.")
    assert not is_recall_notice(letter + "The brakes failed twice.")
    assert not is_recall_notice("The dealer had not experienced a failure like this.")


def test_parallel_signatures_match_serial() -> None:
    texts = [f"{LONG} case {i} {i * 7}" for i in range(60)]
    parts = map_chunks(dedup.signatures, texts, chunk=25)
    assert (np.concatenate(parts) == dedup.signatures(texts)).all()
