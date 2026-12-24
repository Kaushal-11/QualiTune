"""Mask identifiers in free text: recall campaign numbers (label leakage) and PII."""

import re
from collections.abc import Collection

RECALL_TOKEN = "[RECALL_ID]"

# NHTSA campaign numbers: 14V346000, 14V-346, 14V 346 000, and typos such as 14V28400.
# The letter is the product type; the last three digits are always 000 in published campaigns.
_CAMPAIGN = re.compile(
    r"(?<![A-Z0-9])(\d{2})\s?-?([VETC])\s?-?(\d{3})(?:[\s-]?000|\d{1,4})?(?![A-Z0-9])", re.I
)
# Hotline text names the component after the number, "14V346000 (AIR BAGS)", which is the label.
# Brackets may be nested or repeated. An unclosed one is cut at the first punctuation mark, so
# that the symptom text behind it survives.
_LABEL_AFTER_ID = re.compile(r"\[RECALL_ID\]\s*\((?:(?:[^()]|\([^()]*\)){0,150}\)|[^().;,]{0,40})")
_NOTICE = re.compile(r"received (?:a |an )?(?:recall )?(?:notification|notice|letter)", re.I)
_NO_FAILURE = re.compile(
    r"(?:not|n't|never) (?:yet )?(?:experienced?|had) (?:a|any) (?:failure|malfunction)", re.I
)
_VIN = re.compile(
    r"(?<![A-Z0-9])(?=[A-Z0-9]*\d)(?=[A-Z0-9]*[A-Z])[A-HJ-NPR-Z0-9]{17}(?![A-Z0-9])", re.I
)
# An 11+ character fragment only counts as a VIN when the text says so.
_VIN_FRAGMENT = re.compile(
    r"\bVIN\b(\s*(?:#|NO\.?|NUMBER|IS|:)*\s*)(?=[A-Z0-9*]*\d)[A-Z0-9*]{6,17}\b", re.I
)
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(
    r"(?<![\w-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])"
)
_TOKEN = re.compile(r"(?<![A-Z0-9-])(?=[A-Z-]*\d)[A-Z0-9]+(?:-[A-Z0-9]+)*", re.I)


def find_campaigns(text: str) -> list[str]:
    """Return cited NHTSA campaign numbers in canonical nine-character form, in order."""
    found = (f"{y}{t.upper()}{n}000" for y, t, n in _CAMPAIGN.findall(text))
    return list(dict.fromkeys(found))


def scrub(text: str, manufacturer_codes: Collection[str] = ()) -> str:
    """Mask recall numbers and PII. `manufacturer_codes` are upper-case maker recall codes."""
    text = _EMAIL.sub("[EMAIL]", text)
    text = _VIN.sub("[VIN]", text)
    text = _VIN_FRAGMENT.sub(r"VIN\1[VIN]", text)
    text = _PHONE.sub("[PHONE]", text)
    text = _CAMPAIGN.sub(RECALL_TOKEN, text)
    if manufacturer_codes:
        text = _TOKEN.sub(
            lambda m: RECALL_TOKEN if m[0].upper() in manufacturer_codes else m[0], text
        )
    while _LABEL_AFTER_ID.search(text):
        text = _LABEL_AFTER_ID.sub(RECALL_TOKEN, text)
    return text


def has_leak(text: str) -> bool:
    """True if a campaign number, its component label or a full VIN is still present."""
    return bool(_CAMPAIGN.search(text) or _LABEL_AFTER_ID.search(text) or _VIN.search(text))


def is_recall_notice(text: str) -> bool:
    """True for complaints about a recall letter that state no failure happened."""
    return bool(_NOTICE.search(text) and _NO_FAILURE.search(text))
