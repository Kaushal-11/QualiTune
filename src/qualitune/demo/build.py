"""Build the demo: a static page that searches the recalls inside the visitor's browser (CPU).

python -m qualitune.demo.build --model outputs/hf/qualitune-embeddings/default_s13

Writes the page, both embedding models (ONNX, 8-bit weights) and the recalls with their int8
vectors to outputs/demo. Then scores exactly these files on validation, to show what the
compression costs.
"""

import argparse
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl

from qualitune.baselines.retrieval import document_text
from qualitune.data.pairs import eval_queries
from qualitune.embed import fuse
from qualitune.embed.dense_eval import QUERY_PROMPTS, Float, encode, evaluate
from qualitune.eval.record import save_run

PAGE = Path(__file__).resolve().parents[3] / "demo"
INPUTS = ["input_ids", "attention_mask", "token_type_ids"]


def to_int8(vectors: Float) -> npt.NDArray[np.int8]:
    """One scale for all values. It does not change any ranking."""
    return np.round(vectors * (127 / float(np.abs(vectors).max()))).astype(np.int8)


def export(model: Any, folder: Path) -> None:
    """A sentence-transformers BERT as ONNX with 8-bit weights, laid out for transformers.js.

    Only the weights are compressed and the layers calculate in float32. With int8 layers, Chrome
    and Python gave clearly different vectors, and the scores moved with every setting.
    """
    import onnx
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer

    bert = model[0].auto_model.eval()

    class Hidden(torch.nn.Module):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.bert = bert

        def forward(self, input_ids: Any, attention_mask: Any, token_type_ids: Any) -> Any:
            return self.bert(
                input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids
            ).last_hidden_state

    ids = torch.randint(5, 100, (2, 16))
    shape = {
        0: torch.export.Dim("batch"),
        1: torch.export.Dim("tokens", max=bert.config.max_position_embeddings),
    }
    (folder / "onnx").mkdir(parents=True, exist_ok=True)
    full, small = folder / "onnx" / "model.onnx", folder / "onnx" / "model_quantized.onnx"
    torch.onnx.export(
        Hidden().eval(), (ids, torch.ones_like(ids), torch.zeros_like(ids)), str(full),
        input_names=INPUTS, output_names=["last_hidden_state"],
        dynamic_shapes=dict.fromkeys(INPUTS, shape), external_data=False, dynamo=True,
    )  # fmt: skip
    # The word embeddings first: a table of weights, not a calculation.
    quantize_dynamic(full, small, weight_type=QuantType.QUInt8, op_types_to_quantize=["Gather"])
    layers = MatMulNBitsQuantizer(onnx.load(small), bits=8, block_size=32, accuracy_level=1)
    layers.process()
    layers.model.save_model_to_file(str(small), use_external_data_format=False)
    full.unlink()
    model.tokenizer.save_pretrained(folder)
    bert.config.save_pretrained(folder)


def browser_encode(folder: Path, texts: list[str], prompt: str) -> Float:
    """Query vectors from the exported files: first token, unit length, as on the page."""
    import onnxruntime
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(folder)
    session = onnxruntime.InferenceSession(str(folder / "onnx" / "model_quantized.onnx"))
    out = []
    for text in texts:
        row = tokenizer(prompt + text, truncation=True, max_length=512, return_tensors="np")
        hidden = session.run(None, {name: row[name].astype(np.int64) for name in INPUTS})[0]
        out.append(hidden[0, 0] / np.linalg.norm(hidden[0, 0]))
    return np.asarray(out, dtype=np.float32)


def recall_files(recalls: pl.DataFrame, folder: Path) -> None:
    """The recall texts, and the rows of each make, model and year."""
    cars: dict[str, dict[str, dict[int, set[int]]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(set))
    )
    for row, vehicles in enumerate(recalls["vehicles"].to_list()):
        for v in vehicles:
            cars[v["make"]][v["model"]][v["model_year"]].add(row)
    index = {
        make: {
            model: {y: sorted(rows) for y, rows in sorted(years.items())}
            for model, years in sorted(models.items())
        }
        for make, models in sorted(cars.items())
    }
    text = recalls.select(pl.col("campaign", "defect", "consequence").fill_null(""))
    columns = {
        **text.to_dict(as_series=False),
        "issued": recalls["report_date"].to_physical().to_list(),
        "affected": recalls["affected"].to_list(),
    }
    for name, data in (("recalls", columns), ("cars", index)):
        body = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        (folder / f"{name}.json").write_text(body, encoding="utf-8")


def main() -> None:
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--model", help="folder of the fine-tuned model")
    p.add_argument("--keep-vectors", action="store_true", help="reuse the recall vectors in --out")
    p.add_argument("--page-only", action="store_true", help="copy the page, keep models and data")
    p.add_argument("--data", type=Path, default=Path("data/processed"))
    p.add_argument("--out", type=Path, default=Path("outputs/demo"))
    p.add_argument("--results", type=Path, default=Path("results"))
    args = p.parse_args()

    (args.out / "data").mkdir(parents=True, exist_ok=True)
    for file in PAGE.iterdir():
        shutil.copy(file, args.out / file.name)
    if args.page_only:
        return
    if not args.model:
        p.error("--model is needed to build the data")

    chosen = json.loads((args.results / "runs" / "fuse_test.json").read_text())["metrics"]
    penalties = chosen["any_age"]["fused_penalties"]
    recalls = pl.read_parquet(args.data / "recalls.parquet")
    pairs = pl.read_parquet(args.data / "pairs.parquet")
    complaints = pl.read_parquet(args.data / "complaints_full.parquet").filter(
        pl.col("duplicate_of").is_null() & ~pl.col("recall_notice")
    )
    # The spread of similarities is measured on the same 2022 complaints as in the evaluation.
    tune = fuse.query_sets(complaints, recalls)["any_age"]["tune"].head(fuse.SPREAD_QUERIES)
    found = fuse.past_candidates(tune, recalls)
    val = eval_queries(pairs, "val", "cited", seed=13)

    recall_files(recalls, args.out / "data")
    prompt = QUERY_PROMPTS[fuse.BASE]
    models: dict[str, dict[str, Any]] = {}
    scores: dict[str, Any] = {}
    for name, path in (("tuned", args.model), ("untuned", fuse.BASE)):
        model = SentenceTransformer(path, device="cpu")
        model.max_seq_length = 512
        file = args.out / "data" / f"{name}.bin"
        if not args.keep_vectors:
            to_int8(encode(model, document_text(recalls))).tofile(file)
        docs = np.fromfile(file, dtype=np.int8).reshape(recalls.height, -1)
        folder = args.out / "models" / name
        export(model, folder)
        unit = docs / np.linalg.norm(docs.astype(np.float32), axis=1, keepdims=True)
        spread = fuse.spread(
            found,
            fuse.similarities(found, browser_encode(folder, tune["text"].to_list(), prompt), unit),
        )
        models[name] = {"dim": docs.shape[1], "spread": spread}
        vectors = browser_encode(folder, val["text"].to_list(), prompt)
        scores[name] = evaluate(val, recalls, vectors, unit)[0]
        print(name, models[name], scores[name], flush=True)
    files = sorted((args.out / "models").glob("*/onnx/model_quantized.onnx"))
    version = hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest()[:12]
    settings = {
        "version": version,
        "prompt": prompt,
        "weight": float(chosen["any_age"]["weight"]),
        "penalties": [0.0, float(penalties["name"]), float(penalties["year"])],
        "newest": str(recalls["report_date"].max()),
        "models": models,
    }
    (args.out / "data" / "settings.json").write_text(json.dumps(settings, indent=2))
    config = {"model": args.model, "split": "val", "precision": "8-bit weights"}
    save_run("demo_8bit", scores, config, args.results)


if __name__ == "__main__":
    main()
