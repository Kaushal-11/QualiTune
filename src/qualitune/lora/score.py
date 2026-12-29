"""Score a trained classification adapter on unseen data (GPU).

python -m qualitune.lora.score --run lora_full_s13 --adapter <folder> --data ... --split test
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from omegaconf import OmegaConf

from qualitune.eval import classification, final
from qualitune.lora import prompt, train


def main() -> None:
    from peft import PeftModel

    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="the validation run of this adapter")
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--split", choices=final.SPLITS, required=True)
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--check", type=int, default=300, help="validation complaints scored again")
    args = p.parse_args()

    saved = json.loads((args.results / "runs" / f"{args.run}.json").read_text())
    e, threshold = saved["config"], saved["metrics"]["threshold"]
    complaints = pl.read_parquet(args.data / "complaints.parquet")
    model, tokenizer = train.load(OmegaConf.create({"lora": {**e, "rank": 0}}))
    model = PeftModel.from_pretrained(model, str(args.adapter))
    codes, pad = prompt.code_ids(tokenizer), tokenizer.pad_token_id

    def predict(rows: pl.DataFrame) -> np.ndarray:
        ids = prompt.encode(tokenizer, rows["text"].to_list(), e["max_text_tokens"])
        return train.predict(model, ids, codes, pad, trained=True, batch_size=args.batch_size)

    # The adapter must repeat its own validation answers, or it was not loaded correctly.
    val = train.draw(complaints, "val", args.check)
    truth = classification.indicator(val["labels"].to_list())
    now = classification.counts(val, truth, predict(val), threshold)
    before = pl.read_parquet(args.results / "runs" / f"{args.run}_queries.parquet")
    both = now.join(before, on="odi_no", suffix="_before")
    equal = (pl.col("hits") == pl.col("hits_before")) & (
        pl.col("predicted") == pl.col("predicted_before")
    )
    same = float(np.mean(both.select(equal).to_series().to_numpy()))
    print(f"same answers as in validation: {same:.3f} of {both.height}", flush=True)
    if both.height != val.height or same < 0.97:
        raise ValueError("the adapter does not repeat its validation answers")

    rows = train.draw(complaints, args.split, None)
    start = time.time()
    prob = predict(rows)
    extra = {"samples_per_second": round(rows.height / (time.time() - start), 2)}
    config = {"run": args.run, "model": e["model"], "threshold_from": "val"}
    final.save(args.run, args.split, rows, prob, threshold, config, args.results, extra)


if __name__ == "__main__":
    main()
