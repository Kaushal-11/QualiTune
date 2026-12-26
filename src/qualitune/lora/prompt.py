"""Component classification as a one-letter question.

Each class has a letter that is a single token, so one forward pass gives a score per class: no text
is generated, and calibration is defined as for any other classifier.
"""

from collections.abc import Sequence
from typing import Any

from qualitune.data.taxonomy import classes

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
MARK = "@@TEXT@@"
# Wording for the model where the class name alone is unclear.
NAMES = {
    "back_over_prevention": "back-over prevention (rear camera, parking sensors)",
    "collision_avoidance": "forward collision avoidance (automatic braking, warnings)",
    "fuel_propulsion": "fuel or propulsion system",
    "lane_departure": "lane departure warning and lane keeping",
    "latches_locks": "latches, locks and linkages",
    "power_train": "power train (transmission, clutch, driveline)",
    "speed_control": "vehicle speed control (accelerator, cruise control)",
    "stability_traction": "stability and traction control",
    "visibility": "visibility (windshield, wipers, mirrors)",
}
Shot = tuple[str, Sequence[str]]


def code_ids(tokenizer: Any) -> list[int]:
    """Token id per class, then the id of the letter for "none of these"."""
    out = []
    for letter in LETTERS[: len(classes()) + 1]:
        ids = tokenizer.encode(letter, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f"{letter} is not a single token")
        out.append(ids[0])
    return out


def question(shots: Sequence[Shot] = ()) -> str:
    names = classes()
    lines = [f"{LETTERS[i]}: {NAMES.get(c, c.replace('_', ' '))}" for i, c in enumerate(names)]
    lines.append(f"{LETTERS[len(names)]}: none of these")
    parts = [
        "Which vehicle components does this owner complaint report as failing?",
        "\n".join(lines),
        "Answer with the letters only.",
    ]
    for text, labels in shots:
        answer = ", ".join(LETTERS[names.index(c)] for c in sorted(labels))
        parts.append(f"Complaint: {text}\nAnswer: {answer}")
    return "\n\n".join([*parts, f"Complaint: {MARK}\nAnswer:"])


def encode(
    tokenizer: Any, texts: Sequence[str], max_text_tokens: int, shots: Sequence[Shot] = ()
) -> list[list[int]]:
    """Token ids per complaint. Only the complaint is cut, never the instructions."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": question(shots)}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = (tokenizer.encode(part, add_special_tokens=False) for part in chat.split(MARK))
    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [before + row[:max_text_tokens] + after for row in ids]
