"""The page must rank as the evaluated Python code does."""

import json
import shutil
import subprocess
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from qualitune.demo import build
from qualitune.embed import fuse

SCRIPT = """
import { readFileSync } from "node:fs";
const s = await import(process.argv[2]);
const x = JSON.parse(readFileSync(0, "utf8"));
const vectors = Int8Array.from(x.vectors.flat());
const out = x.queries.map((q) => {
  const sims = s.similarities(vectors, x.dim, q.vector);
  const matched = s.matchVehicle(x.cars, q.make, q.model, q.year);
  return {
    all: s.rankAll(sims).map((h) => h.row),
    vehicle: s.rankVehicle(matched, sims, x.issued, x.today, x.settings, x.spread)
      .map((h) => h.row),
  };
});
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")
def test_page_ranks_like_the_evaluation(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    names = ["FOCUS", "FOCUS ELECTRIC", "F-150", "F150", "GRAND FOCUS"]
    n, day = 300, date(2024, 6, 1)
    recalls = pl.DataFrame(
        {
            "campaign": [f"r{i}" for i in range(n)],
            # Some are issued after the complaint and must be left out.
            "report_date": [day - timedelta(days=int(d)) for d in rng.integers(-300, 3000, n)],
            "vehicles": [
                [
                    {"make": "FORD", "model": str(m), "model_year": int(y)}
                    for m, y in zip(rng.choice(names, 2), rng.integers(2018, 2022, 2), strict=True)
                ]
                for _ in range(n)
            ],
            "defect": ["d"] * n,
            "consequence": ["c"] * n,
            "affected": [1] * n,
        }
    )
    queries = pl.DataFrame(
        {
            "make": "FORD",
            "model": [m for m in names for _ in range(2)],
            "model_year": [2019, None] * len(names),
            "received_date": [day] * 2 * len(names),
        }
    )
    vectors = build.to_int8(rng.normal(size=(n, 8)).astype(np.float32))
    unit = (vectors / np.linalg.norm(vectors.astype(np.float64), axis=1)[:, None]).astype(float)
    asked = rng.normal(size=(queries.height, 8))
    asked /= np.linalg.norm(asked, axis=1, keepdims=True)

    found = fuse.past_candidates(queries, recalls)
    vehicle = fuse.fuse(found, fuse.similarities(found, asked, unit), 0.3, 1.0, (1.0, 4.0))
    assert {k for c in found for k in c.match.tolist()} == {fuse.EXACT, fuse.NAME, fuse.YEAR}

    build.recall_files(recalls, tmp_path)
    payload = {
        "vectors": vectors.tolist(),
        "dim": 8,
        "cars": json.loads((tmp_path / "cars.json").read_text(encoding="utf-8")),
        "issued": json.loads((tmp_path / "recalls.json").read_text(encoding="utf-8"))["issued"],
        "today": (day - date(1970, 1, 1)).days,
        "settings": {"weight": 1.0, "penalties": [0.0, 1.0, 4.0]},
        "spread": 0.3,
        "queries": [
            {"make": a, "model": b, "year": y, "vector": v.tolist()}
            for (a, b, y, _), v in zip(queries.rows(), asked, strict=True)
        ],
    }
    script = tmp_path / "run.mjs"
    script.write_text(SCRIPT)
    page = shutil.copy(build.PAGE / "search.js", tmp_path / "search.mjs")
    run = subprocess.run(
        ["node", str(script), Path(page).as_uri()],
        input=json.dumps(payload), capture_output=True, text=True, check=True,
    )  # fmt: skip
    got = json.loads(run.stdout)
    assert [g["vehicle"] for g in got] == vehicle
    assert [g["all"] for g in got] == [np.argsort(-(unit @ v))[:10].tolist() for v in asked]


def test_exported_model_keeps_its_vectors(tmp_path: Path) -> None:
    pytest.importorskip("onnxscript")
    pytest.importorskip("onnxruntime")
    from sentence_transformers import SentenceTransformer
    from sentence_transformers.sentence_transformer import modules
    from transformers import BertConfig, BertModel, BertTokenizerFast

    from qualitune.embed.dense_eval import encode

    words = ["the", "brake", "pedal", "goes", "to", "floor", "engine", "stalls", "on", "highway"]
    bert = tmp_path / "bert"
    bert.mkdir()
    (bert / "vocab.txt").write_text(
        "\n".join(["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *words])
    )
    BertTokenizerFast(str(bert / "vocab.txt")).save_pretrained(bert)
    sizes = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2}
    config = BertConfig(
        vocab_size=len(words) + 5, intermediate_size=64, max_position_embeddings=64, **sizes
    )
    BertModel(config).save_pretrained(bert)
    parts = [modules.Transformer(str(bert), max_seq_length=64), modules.Pooling(32, "cls")]
    model = SentenceTransformer(modules=parts, device="cpu")

    build.export(model, tmp_path / "out")
    texts = ["the brake pedal goes to the floor", "engine stalls"]
    got = build.browser_encode(tmp_path / "out", texts, "on the ")
    assert (got * encode(model, texts, "on the ")).sum(axis=1) == pytest.approx(1, abs=1e-3)
