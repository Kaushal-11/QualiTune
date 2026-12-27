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

## Hypotheses

1. Fine-tuning improves text-only retrieval more than vehicle-filtered retrieval.
2. F1 stops improving at or below rank 16.
3. Performance on BMW/MINI is lower than on seen makes, and a few hundred examples close most of the gap.
4. A random split gives higher F1 than the temporal split.

## Changes

None.
