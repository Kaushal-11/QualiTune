"""The extraction task: the prompt, the JSON answer and its closed answer sets."""

import json
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any

from qualitune.data import taxonomy
from qualitune.lora.prompt import NAMES

FIELDS = ("component", "failure_mode", "operating_condition", "safety_relevant")
SPLIT = Path(__file__).resolve().parents[3] / "configs" / "extraction_split.json"
MARK = "@@TEXT@@"
Answer = dict[str, Any]

MODES = {
    "loss_of_function": "stops working, or will not start or engage",
    "intermittent": "comes and goes, and no other mode fits",
    "unintended_activation": "acts without being asked, such as phantom braking or surging",
    "failed_to_activate": "did not act when it should, such as an air bag or automatic braking",
    "noise_vibration": "noise, shaking or vibration",
    "leak": "leak or loss of fuel, oil or coolant, or a raw fuel smell",
    "fracture_detachment": "breaks, cracks, separates or falls off",
    "corrosion_wear": "rust or early wear",
    "overheating_fire": "overheating, smoke or fire",
    "degraded_performance": "still works, but slowly, roughly or weakly",
    "warning_or_display": "only a warning light, message or display fault",
    "other": "another fault, or many faults with no main one",
    "not_stated": "no fault is described, or nothing has failed yet",
}
# The rules of docs/labelling_guide.md, which the hand labels follow.
RULES = """Judge only what the text says. Do not use knowledge of known recalls.

component: a list with every part the owner reports as faulty.
- Skip parts mentioned only as background or as a consequence of the fault.
- If the owner names one faulty part as the cause of everything, give only that part.
- Engine does not restart after auto start-stop: engine, unless the owner blames the battery or wiring.
- If no part can be identified, or the text is only an opinion about a design: ["not_stated"].

failure_mode: the one main problem, the one the owner would want fixed.
- Warning light plus a real symptom: give the symptom.
- Loss of power: degraded_performance if the vehicle still drives, loss_of_function if it stops or will not start.
- A part that is sometimes dead: loss_of_function.

operating_condition: what the vehicle was doing at the moment of the fault. If there are several situations, take the first.
- highway means about 45 mph or more. low_speed means moving slower than that.
- Moving, but the speed is unknown: other.
- Just switched off: parked. Stopped in traffic: idling_or_stopped.
- The text gives no situation: not_stated.

safety_relevant: "yes" if the fault could plausibly cause a crash, fire, injury or loss of control, or if it did. Otherwise "no".
- Comfort and cosmetic faults: no.
- Will not start while parked: no. If it also stalls or locks while moving: yes.
- The owner calling it a safety issue is not enough by itself."""  # noqa: E501


@cache
def options() -> dict[str, tuple[str, ...]]:
    tax = taxonomy.load()
    return {
        "component": (*taxonomy.classes(), "not_stated"),
        "failure_mode": tuple(tax["failure_mode"]),
        "operating_condition": tuple(tax["operating_condition"]),
        "safety_relevant": ("yes", "no"),
    }


def split_ids(split: str) -> list[str]:
    ids: list[str] = json.loads(SPLIT.read_text(encoding="utf-8"))[split]
    return ids


def instructions() -> str:
    allowed = options()
    parts = [f"- {c}" + (f": {NAMES[c]}" if c in NAMES else "") for c in allowed["component"]]
    modes = [f"- {m}: {MODES[m]}" for m in allowed["failure_mode"]]
    example = {
        "component": ["power_train"],
        "failure_mode": "degraded_performance",
        "operating_condition": "starting",
        "safety_relevant": "no",
    }
    return "\n\n".join(
        [
            "Extract four facts from a vehicle owner's complaint.",
            RULES,
            "Allowed values for component:\n" + "\n".join(parts),
            "Allowed values for failure_mode:\n" + "\n".join(modes),
            "Allowed values for operating_condition: " + ", ".join(allowed["operating_condition"]),
            "Answer with one JSON object and nothing else.",
            "Example complaint: Just after a cold start the transmission jerks between 2nd and 3rd "
            f"gear.\nExample answer: {json.dumps(example)}",
            f"Complaint: {MARK}",
        ]
    )


def short_instructions() -> str:
    """For trained models: only the allowed values. The rules are learned from the examples."""
    lines = [f"{field}: {', '.join(values)}" for field, values in options().items()]
    return "\n".join(
        [
            "Extract four facts from a vehicle owner's complaint as one JSON object.",
            "component is a list, the other fields have one value. Allowed values:",
            *lines,
            f"Complaint: {MARK}",
        ]
    )


def dump(answer: Answer) -> str:
    """The text a model is trained to write."""
    return json.dumps({f: answer[f] for f in FIELDS})


def encode(
    tokenizer: Any, texts: Sequence[str], max_text_tokens: int, short: bool = False
) -> list[list[int]]:
    """Token ids per complaint. Only the complaint is cut, never the instructions."""
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": short_instructions() if short else instructions()}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    before, after = (tokenizer.encode(part, add_special_tokens=False) for part in chat.split(MARK))
    ids = tokenizer(list(texts), add_special_tokens=False)["input_ids"]
    return [before + row[:max_text_tokens] + after for row in ids]


def parse(raw: str) -> Answer | None:
    """The answer when it is JSON with only allowed values in every field, otherwise None."""
    start, end = raw.find("{"), raw.rfind("}")
    try:
        data = json.loads(raw[start : end + 1]) if start >= 0 else None
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or set(data) != set(FIELDS):
        return None
    parts, allowed = data["component"], options()
    if not isinstance(parts, list) or not parts:
        return None
    if not all(isinstance(p, str) and p in allowed["component"] for p in parts):
        return None
    if any(not isinstance(data[f], str) or data[f] not in allowed[f] for f in FIELDS[1:]):
        return None
    return data | {"component": sorted(set(parts))}
