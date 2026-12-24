"""Local labelling app: python -m qualitune.label.app extraction|noise [--round 2]"""

import argparse
import json
import random
import time
from pathlib import Path
from typing import Any

import gradio as gr
import polars as pl

from qualitune.data import taxonomy

GOLD = Path("data/gold")
RELABEL = 100


def load_done(path: Path) -> dict[str, dict[str, Any]]:
    """Latest answer per complaint. The file is append-only, so corrections are kept."""
    if not path.exists():
        return {}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    return {r["odi_no"]: r for r in rows}


def queue(task: str, round_no: int, gold: Path = GOLD) -> list[dict[str, Any]]:
    items = pl.read_parquet(gold / f"{task}_batch.parquet").to_dicts()
    if round_no == 1:
        return items
    first = load_done(gold / f"{task}_round1.jsonl")
    done = [i for i in items if i["odi_no"] in first]
    if len(done) < RELABEL:
        raise SystemExit(f"finish at least {RELABEL} round 1 labels first ({len(done)} done)")
    return random.Random(13).sample(done, RELABEL)


def build(task: str, round_no: int) -> gr.Blocks:
    items = queue(task, round_no)
    out = GOLD / f"{task}_round{round_no}.jsonl"
    tax = taxonomy.load()

    def pending() -> dict[str, Any] | None:
        done = load_done(out)
        return next((i for i in items if i["odi_no"] not in done), None)

    def show() -> tuple[Any, ...]:
        item, n = pending(), len(load_done(out))
        if item is None:
            return None, 0.0, f"### All {len(items)} done. You can close this window.", *blank
        head = f"**{n + 1} of {len(items)}** · {item['make']} {item['model']} {item['model_year']}"
        if task == "noise":
            head += "\n\n**Owner's labels:** " + ", ".join(item["labels"])
        return item["odi_no"], time.time(), f"{head}\n\n{item['text']}", *blank

    def save(odi: str | None, started: float, *answers: Any) -> tuple[Any, ...]:
        if odi is None:
            return show()
        if any(a is None or a == [] for a in answers[:required]):
            raise gr.Error("Answer every question first.")
        row = {"odi_no": odi, "seconds": round(time.time() - started, 1)}
        row |= dict(zip(names, answers, strict=True))
        with out.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        return show()

    with gr.Blocks(title=f"QualiTune {task}") as app:
        odi, started, card = gr.State(), gr.State(0.0), gr.Markdown()
        fields: list[Any]
        if task == "extraction":
            names = ["component", "failure_mode", "operating_condition", "safety_relevant", "note"]
            fields = [
                gr.CheckboxGroup([*taxonomy.classes(), "not_stated"], label="Component(s)"),
                gr.Radio(tax["failure_mode"], label="Main failure mode"),
                gr.Radio(tax["operating_condition"], label="Operating condition"),
                gr.Radio(["yes", "no"], label="Safety relevant"),
                gr.Textbox(label="Note (optional)"),
            ]
            blank: list[Any] = [[], None, None, None, ""]
        else:
            names = ["verdict", "correct_labels", "note"]
            fields = [
                gr.Radio(["correct", "partly", "wrong", "cannot_tell"], label="Owner's labels are"),
                gr.CheckboxGroup(taxonomy.classes(), label="Correct labels, if partly or wrong"),
                gr.Textbox(label="Note (optional)"),
            ]
            blank = [None, [], ""]
        required = 4 if task == "extraction" else 1
        outputs = [odi, started, card, *fields]
        gr.Button("Save and next", variant="primary").click(save, [odi, started, *fields], outputs)
        app.load(show, None, outputs)
    return app


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["extraction", "noise"])
    parser.add_argument("--round", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    build(args.task, args.round).launch(server_name="127.0.0.1", inbrowser=True)


if __name__ == "__main__":
    main()
