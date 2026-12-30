# QualiTune: fine-tuning small language models on automotive quality data

Kaushal Bhanderi, December 2026 · [Code](https://github.com/Kaushal-11/QualiTune) · [Live demo](https://huggingface.co/spaces/Kaushalb11/qualitune)

## Summary

Car owners describe faults in their own words. Quality teams need to know which part failed, whether it is dangerous, and whether a recall already covers it. This project measures how much fine-tuning small open models helps with that, on public complaints and recalls of NHTSA, the US road safety agency.

| Task | Fine-tuned model | Compared with | Gain (95% interval) |
|---|---|---|---|
| Find the recall for a complaint, from text alone | **0.582** nDCG@10 (bge-small, 33M parameters) | 0.509 (Qwen3-Embedding-0.6B, untuned) | +0.073 (0.049 to 0.098) |
| Name the faulty components | **0.760** micro F1 (Qwen3-1.7B with LoRA) | 0.737 (DeBERTa-v3-base, fine-tuned) | +0.023 (0.022 to 0.025) |
| Extract four facts as JSON | **71.3%** of facts right (Qwen3-1.7B with LoRA) | 40.0% (the same model, untrained) | +31.3 points (26.3 to 36.3) |

The models were trained on complaints up to 2022 and tested on complaints from 2024 onwards. The comparisons were [fixed before the test](preregistration.md). BMW and MINI were kept out of all training, and the models did not get worse on them in classification or in search by text alone.

Three lessons matter more than the scores:

1. **Tuning a small model on your own data beat a larger general model.** The tuned search model has about 1/18 of the parameters of the untuned one it beats, and trained in under 8 minutes on one GPU.
2. **LoRA is best at naming components, but not by much, and it is expensive.** DeBERTa is 0.023 behind and handles over 20 times as many complaints a second.
3. **The data now limits the results as much as the models do.** Many of the remaining errors come from vague complaints and doubtful labels.

## 1. Data

The source is 1.1 million raw complaint rows from 2015-2026 and 13,864 recalls since 2010. After removing duplicates, very short texts and letters about recalls, 200,000 complaints from 17 makes were sampled. The [data card](datacard.md) has every step.

Three choices protect the test from flattering results:

- **The split is by time.** Training uses complaints up to 2022 and the test starts in 2024. Models and settings were chosen on data before 2024, except for extraction, where 100 separate hand-labelled complaints were used. A recall belongs to one period only.
- **Recall numbers are masked.** Some owners quote the number of their recall. It links the complaint to the right recall, and the model must not see it.
- **BMW and MINI are held out completely.** This shows how the models do on a manufacturer they have never seen.

**Does the time split matter?** Yes. The same TF-IDF classifier scores 0.698 with the time split and 0.727 with a random split. On the 13,105 recent complaints that neither version had seen, the randomly split version is 0.027 better (0.024 to 0.031), most likely because it learned from complaints of the same period. That is more than the lead of LoRA over DeBERTa. A random split would have hidden how the models do on future complaints.

## 2. Finding the recall

**Method.** bge-small was trained on 21,159 pairs of a complaint and its recall, so that matching texts get similar vectors. Pairs come from owners who quote a recall number, or from vehicles where only one recall fits the car, the part and the date. At most 50 pairs per recall are used.

**Result.** From text alone, tuning lifts the same model from 0.411 to 0.582. On BMW and MINI it goes from 0.336 to 0.590.

**When the car is known, the gain is smaller.** Filtering by make, model and year already does most of the work. For recalls of any age, tuning adds 0.037 (0.816 against 0.779). For recent recalls it adds nothing certain. Even a lookup that only sorts the car's recalls by date reaches 0.810 on recent recalls.

**What did not help:** another loss, hard negatives, more pairs per recall and a base model three times as large. None gave a clear gain over the default on validation data. With a model trained for short vectors, 128 one-byte values work almost as well as the full 384 decimal numbers (0.521 against 0.525 on validation) and take 1/12 of the space.

**In practice:** use the car's data first and the model second. The model is worth most when that data is missing or wrong.

## 3. Naming the faulty components

**Method.** Qwen3-1.7B reads a complaint and gives a probability for each of 21 components. LoRA trains 17 million weights and leaves the rest of the model unchanged. The adapter is a 70 MB file.

| Model | Micro F1, 2024 onwards | BMW and MINI | Training on one T4 GPU | Complaints per second |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.698 | 0.704 | none, runs on a CPU | - |
| DeBERTa-v3-base | 0.737 | 0.743 | 57 minutes | 273 |
| Qwen3-1.7B with LoRA | **0.760** | **0.763** | 7.1 to 7.6 hours | 11 to 13 |

**Which LoRA setting?** Eleven runs on 5,000 complaints compared nine settings, one change at a time, with three seeds for the default. Rank 16 is enough: rank 32 is a tie, and rank 8 is slightly lower. A 4B model and DoRA are ties as well. More training data helped more than any setting: F1 on validation rose from 0.722 with 5,000 complaints to 0.773 with 107,379.

![Micro F1 by number of training complaints](learning_curve.svg)

**In practice:** with a lot of text to process, DeBERTa is the sensible choice. LoRA fits where the last few points of quality matter, or where one base model serves several tasks with small adapters.

## 4. Extracting facts

**Method.** There were only 300 hand-labelled complaints, too few to train on. A larger open model, Qwen3-14B, therefore labelled 5,000 complaints, and its 4,773 valid answers trained the small model. The hand labels were used only to choose the teacher and prompt (100) and for the final test (200).

**Result.** The 1.7B model went from 40.0% to 71.3% of facts right, and always writes valid JSON. It scores higher than its teacher (65.6%) and is about 13 times as fast, partly because its prompt is shorter. That does not mean it understands more: on complaints where the teacher gives a valid answer, the two tie. About 27% of complaints have all four facts right, so the output suits statistics and sorting, not decisions about a single case.

## 5. Early warning

**Method.** Each month, a rule looks for a car model and component whose complaints grow sharply. It uses only what was known at the time.

**Result.** At about five alarms a month, 14.9% were followed by a matching recall within a year, against 5.7% for random picks of the same size. The gain is 9.2 points (2.9 to 15.8). When each recall is credited only once, it falls to 5.4 points and is no longer certain. Only 7 of 97 recalls got a warning.

Sentence vectors from the tuned model did not improve this, so the simple rule was kept. It can help an engineer decide where to look first. It cannot replace the look.

## 6. Where the models fail

The [error analysis](error_analysis.md) counts all errors and reads random samples.

- **Search:** in 25 of 40 misses that were read, the complaint describes no fault, or cites a recall for another fault or car. If the owner does not name the car, search by text alone falls to 0.116.
- **Components:** DeBERTa is also wrong on 90% of the complaints LoRA gets wrong. In 13 of 40 complete misses that were read, the official label does not fit the text.
- **Facts:** the model answers "loss of function" too often, and misses dangers that the owner does not spell out. It learned most of this from its teacher.

## 7. What was expected, and what happened

These hypotheses were written down before the test.

| Hypothesis | Outcome |
|---|---|
| Tuning helps search more from text alone than with the car known | **Yes:** +0.171 against +0.037 |
| A LoRA rank above 16 brings nothing | **Yes,** on 5,000 training complaints |
| The models are worse on BMW and MINI | **No** for components and for search by text alone. With the car known, search scores are lower there, but so are those of the simple lookup |
| A few hundred BMW examples close the gap | Not tested |
| A random split gives higher scores | **Yes:** +0.027 on the same complaints. Tested last, with TF-IDF only |

## 8. Related work

- [Viellieber and Aßenmacher (2020)](https://arxiv.org/abs/2012.02558) trained BERT-type models further on about 500,000 NHTSA complaints and tested whether they fill in the right component. QualiTune asks for the component of a whole complaint, and adds search and extraction.
- [Wang et al. (2025)](https://arxiv.org/abs/2510.09434) fine-tuned open models with LoRA on US crash reports. LLaMA3-8B beat both BERT and GPT-4o at naming the type of collision. The lead of LoRA over an encoder model points the same way here, but is small.
- [Ihshaish et al. (2026)](https://arxiv.org/abs/2609.16267) compared classifiers on repair, flight safety and recall records. Which text field a model reads changed the scores a lot. Here too, complaints written down by hotline staff are easier than those written by owners (0.825 against 0.745).
- [Jones et al. (2026)](https://static.nhtsa.gov/esv/pdf/ESV/Proceedings/28/ESV26-289.pdf) detect unusual growth in NHTSA complaints and test it on the GM ignition switch recalls, where 19 of 24 models got an early signal. They could not measure false alarms in general. The backtest here covers all recalls that fit the rules and does count false alarms, which gives a more sober picture. They also warn against random splits.

Scores from these papers cannot be compared directly with the ones here, because the data and tasks differ.

## 9. Limits

- **The component labels are noisy.** In a hand check of 94 random complaints that could be judged, 33% had a wrong or missing label.
- **Search was tested on owners who already know their recall.** Others may write differently. A hand-labelled query set was planned and not made.
- **One person made the hand labels, once.** How far two people would agree is unknown.
- **DeBERTa was not tuned,** while the LoRA settings were compared on validation data. Tuning could close part of the gap.
- **The data is American and in English.** German text and internal workshop or warranty data were not tested.
- **The errors were read once, with the help of an AI assistant** and without a vehicle engineer.

## 10. Next steps

1. Clean the test labels before trying a larger model.
2. Give the teacher better examples of rare faults, and check the safety answer separately.
3. Add a few hundred labelled cases from a manufacturer's own data, and measure how much they add.
4. Test German complaints.

## Reproducing the results

All runs used free Kaggle GPUs (Tesla T4) and open models. Every result is a JSON file in [results/](../results) with the code version and data hash, and the [notebooks](../kaggle) are shown with their output. The [README](../README.md) has the commands and the full tables.
