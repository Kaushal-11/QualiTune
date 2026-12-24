# Labelling guide (v0.2, revised after the 20-item pilot)

Judge only what the text says. Do not use outside knowledge of known recalls, and do not use an AI tool to choose or suggest answers. Looking up what a word means is fine.

## Extraction

| Field | Rule |
|---|---|
| Component | Every part the owner reports as faulty. Skip parts mentioned only as background or as consequences ("the airbag did not deploy after the brakes failed": both; "I steered onto the shoulder": not steering). If no part is identifiable, choose `not_stated`. |
| Failure mode | The one main problem. If two fit, take the one the owner would want fixed. |
| Operating condition | What the vehicle was doing at the moment of the fault, not earlier in the story. If the fault happened in several situations, take the first one. `highway` means about 45 mph or more. |
| Safety relevant | `yes` if the fault could plausibly cause a crash, fire, injury or loss of control, or if it did. Comfort and cosmetic faults are `no`. |

Failure mode borders:
- Warning light plus a real symptom: label the symptom. Light only: `warning_or_display`.
- Comes and goes: label the symptom if there is a clear one (a camera that is sometimes blank is `loss_of_function`). Use `intermittent` only when no other mode fits.
- Loss of power: `degraded_performance` if the vehicle still drives, `loss_of_function` if it stops or will not start.
- Fuel or coolant loss, or a raw fuel smell: `leak`, even if no drip was seen.
- Phantom braking, surging: `unintended_activation`. Air bag or emergency braking that did not act: `failed_to_activate`.

Example: "transmission jerks between 2nd and 3rd gear when cold" ->
`power_train`, `degraded_performance`, `starting` if just after start-up, otherwise `other`, safety `no` unless power is lost.

Harder cases:
- **One cause, many symptoms:** if the owner names one faulty part as the cause of everything, label only that part. If no cause is named, label each faulty part.
- **Many separate faults:** label every faulty part, with no limit. The failure mode is the fault the owner stresses most, or `other` if none stands out.
- **Engine does not restart after auto start-stop:** `engine`, unless the owner blames the battery or wiring.
- **Moving, speed unknown** ("in traffic", "at various speeds"): `other`. Use `not_stated` only when the text gives no situation.
- **Just switched off:** `parked`. Stopped in traffic: `idling_or_stopped`, even on a highway.
- **Nothing has failed yet** (waiting for a recall part): label the part named, failure mode and condition `not_stated`. Judge safety on the defect described.
- **Owner says it is not a defect, or blames someone else:** label the problem described, not the opinion.
- **Opinion about a design, with no fault:** `not_stated` for the first three fields.
- **Will not start while parked:** safety `no`. If it also stalls or locks while moving: `yes`. The owner calling it a "safety issue" is not enough by itself.

## Noise check

Read the text, then the owner's labels.
- `correct`: every label fits and none is missing.
- `partly`: at least one fits, but one is wrong or missing. Tick the correct set.
- `wrong`: none fits. Tick the correct set.
- `cannot_tell`: the text is too vague.

## Procedure

1. Label 20 extraction items as a pilot, fix unclear rules here, set the pilot answers aside and restart.
2. Label all 300 extraction items and 200 noise items once, by one person. There is no second round, so no self-agreement score is reported.
3. Write "unsure" and the reason in the note when in doubt, and revisit those at the end.
