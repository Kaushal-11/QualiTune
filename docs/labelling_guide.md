# Labelling guide (v0.1, draft until the 20-item pilot)

Judge only what the text says. Do not use outside knowledge of known recalls.

## Extraction

| Field | Rule |
|---|---|
| Component | Every part the owner reports as faulty. Skip parts mentioned only as background or as consequences ("the airbag did not deploy after the brakes failed": both; "I steered onto the shoulder": not steering). If no part is identifiable, choose `not_stated`. |
| Failure mode | The one main problem. If two fit, take the one the owner would want fixed. |
| Operating condition | When it happens. If several, take the first one mentioned. `highway` means about 45 mph or more. |
| Safety relevant | `yes` if the fault could plausibly cause a crash, fire, injury or loss of control, or if it did. Comfort and cosmetic faults are `no`. |

Failure mode borders:
- Warning light plus a real symptom: label the symptom. Light only: `warning_or_display`.
- Comes and goes, whatever the symptom: `intermittent` only if the owner stresses that it is unpredictable.
- Phantom braking, surging: `unintended_activation`. Air bag or emergency braking that did not act: `failed_to_activate`.

Example: "transmission jerks between 2nd and 3rd gear when cold" ->
`power_train`, `degraded_performance`, `starting` if just after start-up, otherwise `other`, safety `no` unless power is lost.

## Noise check

Read the text, then the owner's labels.
- `correct`: every label fits and none is missing.
- `partly`: at least one fits, but one is wrong or missing. Tick the correct set.
- `wrong`: none fits. Tick the correct set.
- `cannot_tell`: the text is too vague.

## Procedure

1. Label 20 extraction items, then stop. Fix unclear rules here, raise the version, delete the pilot answers and restart.
2. Finish round 1. Wait at least 7 days, then run `--round 2` without looking at round 1.
