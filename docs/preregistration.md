# Decisions fixed before the test set is used

Changes after the first test-set run are listed at the bottom with a reason.

- **Model selection, thresholds and early stopping** use the 2023 validation split only.
- **Primary metrics:** nDCG@10 (retrieval), micro F1 (classification), field exact match (extraction). Everything else is secondary.
- **Primary retrieval set:** gold queries. Cited-campaign pairs are reported as a larger, weaker set.
- **Two retrieval settings, both reported:** text-only over all recalls, and filtered to the complaint's make, model and year. In the filtered setting the bar is `metadata_only` (recalls for the vehicle, nearest in date), which beats filtered BM25 on validation. A tuned embedder counts as useful there only if it beats that lookup.
- **Primary comparisons:** (1) best fine-tuned embedder vs. the best untuned retriever, in the text-only setting; (2) best LoRA adapter vs. DeBERTa-v3-base; (3) best LoRA adapter vs. the same base model few-shot.
- **Test:** paired bootstrap, two-sided, alpha 0.05, Holm-corrected over the three comparisons.
- **Ties:** differences below the seed standard deviation of the default run are reported as ties.

- **Extraction:** the 300 hand-labelled complaints come from the test period, so they are split once at random (`configs/extraction_split.json`), before any model has seen them. 100 (`dev`) choose the teacher model and the prompt. The other 200 (`test`) are scored only for the final results.
- **Extraction, final comparison** (fixed after the pilot on `dev`, before any answer to `test` was scored): the teacher is Qwen3-14B in 4-bit. It ties with 32B on `dev` (field match 0.700 and 0.723, paired 95% interval of the difference -0.028 to 0.070) and is more than twice as fast. The student is Qwen3-1.7B, rank 16, trained for two epochs on the teacher's valid answers to 5,000 random training complaints. Comparison (3) for extraction is this student, averaged over seeds 13, 14 and 15, against the untrained Qwen3-1.7B with the full instructions and one example. The measure is field match on `test`, where an invalid answer counts as wrong. The 0.6B student is secondary. If `dev` shows a fault in the training, it is fixed before `test` is scored.
- **Early warning** (fixed on 2018-2022, before any alarm after 2022 was scored): an alarm is raised for a vehicle model and component when complaints of the last three months grow against the twelve months before (`growth` in `early/trend.py`). The threshold is the one that gives about five alarms a month on 2018-2022, and it is not changed. Sentence vectors, from the tuned and the untuned model, are not used: on 2018-2022 they did not beat plain counts, alone or averaged with them.
  - **Test:** alarms from January 2024 to November 2025, so that every alarm has a full year to be followed by a recall.
  - **Primary measure:** share of alarms followed within a year by a matching recall, minus the share for random model-component pairs with as many recent complaints. The method works if the 95% interval of this gain lies above zero.
  - **Secondary:** the same with investigations counted, the alarms of the `volume` rule, budgets of 10, 20 and 40 a month, the share of recalls that got a warning, and the lead time.

## Hypotheses

1. Fine-tuning improves text-only retrieval more than vehicle-filtered retrieval.
2. F1 stops improving at or below rank 16.
3. Performance on BMW/MINI is lower than on seen makes, and a few hundred examples close most of the gap.
4. A random split gives higher F1 than the temporal split.

## Changes

- **Early warning, after the test run:** the planned interval treats every model-component pair as independent. On the test, 6 of the 17 right alarms came from one recall (25V274, a GM engine used in six models), so that interval is too narrow. Two stricter checks were added and are reported next to the planned result: intervals over whole maker-component groups, and crediting every recall only once. The method, the threshold and the test period did not change.
