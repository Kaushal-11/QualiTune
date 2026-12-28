# QualiTune

How much do LoRA adapters and fine-tuned embedding models help on real automotive quality data, what do they cost, and where do they still fail?

QualiTune works on public NHTSA owner complaints and safety recalls. It covers component classification, structured extraction, complaint-to-recall retrieval and early warning of emerging defects.

## Results so far

- [Finding the recall](#finding-the-recall) that fits a complaint: done on validation data.
- [Naming the faulty component](#component-classification): done on validation data.
- [Extracting facts](#fact-extraction) as JSON: final result on hand-labelled test complaints.
- [Early warning](#early-warning) of recalls: final result on alarms from 2024 and 2025.

### Finding the recall

**Task:** given a driver's complaint, find the safety recall that covers the defect, out of 13,864 recalls.

A fine-tuned 33M-parameter embedding model, combined with the age of each recall and a more forgiving vehicle match, ranks the right recall much better than a lookup by vehicle and date: nDCG@10 rises from 0.65 to 0.82 on 1,000 complaints from 2023. With the same vehicle match, the lookup alone reaches 0.67.

nDCG@10 is 1.0 when the right recall is always ranked first. All scores are on 2023 validation data. **The test set (2024 onwards) has not been scored yet for this task.**

#### Searching all recalls by text alone

524 complaints. None of their recalls were used in training.

| Method | nDCG@10 |
|---|---|
| BM25 (word matching) | 0.141 |
| bge-small, not tuned | 0.363 |
| Qwen3-Embedding-0.6B, not tuned | 0.426 |
| **bge-small, fine-tuned** (3 seeds) | **0.537-0.544** |

Changing the loss, the training data, the base model or the negatives gave no clear gain over the default run. With vectors cut to 128 values and stored as int8, a recall takes 128 bytes instead of 1,536, and nDCG@10 goes from 0.525 to 0.521.

#### When the vehicle is known

Only recalls already issued when the complaint arrived are ranked. An exact match on make, model and year misses many of them, because owners and recalls name cars differently: complaints say `PACIFICA PLUG-IN HYBRID` where the recall says `PACIFICA`. The wider match adds similar model names and the years before and after, with a penalty.

nDCG@10, by the age of the recall that the complaint cites:

| Method | Vehicle match | Recall also from 2023 (524) | Recall of any age (1,000) |
|---|---|---|---|
| Lookup: most recent recall first | exact | 0.777 | 0.646 |
| Lookup: most recent recall first | wider | 0.879 | 0.673 |
| Fine-tuned model alone | exact | 0.637-0.640 | 0.729-0.735 |
| Fine-tuned model + recall age | exact | 0.799-0.800 | 0.788-0.791 |
| Untuned model + recall age | wider | 0.894 | 0.796 |
| **Fine-tuned model + recall age** | **wider** | **0.903-0.905** | **0.823-0.826** |

The wider match brings the right recall into the top 10 for 96.8% of complaints instead of 85.5% (first column), and for 94% instead of 89% (second column). With the same vehicle match, the fine-tuned model + recall age beats the lookup in both columns for all three seeds (paired bootstrap, p < 0.001). The weight on recall age and the penalties were chosen on 2020-2022 complaints.

#### What to keep in mind

- **The first column favours the lookup.** Complaint and recall come from the same year, so the right recall is always recent.
- **The second column favours the tuned model.** 776 of its 1,000 complaints cite a recall from the training period. On the 224 that cite a 2023 recall, with the exact match, tuning adds almost nothing over the untuned model + recall age (0.828 against 0.824).
- **Most of the gain in the first column comes from the wider match, not the model.** Three recalls of hybrid cars make up 68% of it, so other years may gain less.
- **The complaints cite their recall by number.** The number is masked, but these owners may write differently from those who do not know about a recall.

### Component classification

**Task:** name the faulty components in a complaint, out of 21 classes. A complaint can have several.

![Micro F1 by number of training complaints: LoRA is ahead of TF-IDF at every size](docs/learning_curve.svg)

A LoRA adapter on Qwen3-1.7B reaches micro F1 0.773, against 0.715 for TF-IDF with logistic regression on the same 107,379 training complaints. The gain is 0.054-0.063 (95% intervals of two seeds, paired bootstrap). With 20,000 training complaints, LoRA already beats TF-IDF trained on all of them.

Scores on 13,879 complaints from 2023:

| Training complaints | TF-IDF micro F1 | LoRA micro F1 | TF-IDF macro F1 | LoRA macro F1 |
|---|---|---|---|---|
| 1,000 | 0.563 | 0.663 | 0.317 | 0.569 |
| 5,000 | 0.647 | 0.722 * | 0.469 | 0.634 * |
| 20,000 | 0.692 | 0.750 | 0.563 | 0.668 |
| **107,379** | 0.715 | **0.773** (2 seeds) | 0.621 | **0.709** |

\* Mean of three seeds on 3,000 of the 13,879 complaints.

The largest gains are on driver-assistance systems. For one seed, F1 rises from 0.15 to 0.59 on lane departure and from 0.60 to 0.76 on collision avoidance. Speed control (0.40) and stability and traction (0.16, only 31 examples) stay weak.

#### Which LoRA setting?

Each run trains on the same 5,000 complaints and changes one factor of the default. Scores are on the same 3,000 validation complaints, on one Tesla T4.

| Setting | Micro F1 | Training memory | Complaints/s in training | Adapter |
|---|---|---|---|---|
| 4B model, QLoRA | 0.727 | 6.0 GB | 1.4 | 132 MB |
| **Default: 1.7B, rank 16** (3 seeds) | **0.721-0.724** | 9.2 GB | 3.9-4.1 | 70 MB |
| Rank 32 | 0.722 | 9.5 GB | 3.9 | 140 MB |
| DoRA | 0.721 | 6.0 GB | 1.4 | 72 MB |
| Rank 8 | 0.713 | 9.1 GB | 4.1 | 35 MB |
| QLoRA | 0.708 | 7.3 GB | 3.8 | 70 MB |
| Attention layers only | 0.706 | 8.1 GB | 4.7 | 26 MB |
| 0.6B model | 0.702 | 2.7 GB | 5.8 | 40 MB |
| Rank 4 | 0.701 | 9.0 GB | 4.1 | 18 MB |
| No training, 8 examples in the prompt | 0.361 | - | - | - |
| No training | 0.256 | - | - | - |

The 4B model, rank 32 and DoRA are ties with the default. Memory and speed are not fully comparable: DoRA, the 4B model and the 0.6B model used gradient checkpointing, which saves memory and costs speed.

#### What to keep in mind

- **The labels are noisy.** They come from NHTSA. In a hand check of 94 random complaints that could be judged, 33% had a wrong or missing label, so part of the measured error may not be the model's.
- **The decision threshold was tuned on the same validation complaints,** for both methods. The test set will use that fixed threshold.

### Fact extraction

**Task:** read a complaint and return four facts as JSON: the faulty components, the failure mode, what the vehicle was doing, and whether the fault is a safety risk. Each fact has a closed list of allowed values.

There are few hand labels, so a large open model taught a small one. Qwen3-14B labelled 5,000 random complaints from 2015-2022, and the 4,773 valid answers trained LoRA adapters. **The trained Qwen3-1.7B gets 71% of the facts right, against 40% before training,** and always writes valid JSON.

Final scores on 200 hand-labelled complaints from 2024 onwards. The models and this comparison were [fixed](docs/preregistration.md) before the test labels were used.

| Model | Facts right | All four right | Valid JSON | Complaints/s on one T4 |
|---|---|---|---|---|
| Always the most common answer | 42.3% | 0.5% | - | - |
| Qwen3-0.6B, untrained | 21.9% | 1.0% | 74.5% | 2.4 |
| Qwen3-1.7B, untrained | 40.0% | 12.5% | 64.5% | 2.1 |
| Qwen3-14B, the teacher (4-bit) | 65.6% | 26.0% | 93.0% | 0.28 |
| **Qwen3-0.6B, trained** | **69.8%** | 24.5% | 100% | 5.1 |
| **Qwen3-1.7B, trained** (mean of 3 seeds) | **71.3%** | 27.2% | 100% | 3.6 |

Training adds 31.3 points to the 1.7B model (95% interval 26.3 to 36.3, paired bootstrap). The three seeds score 71.0% to 71.6%. The 0.6B model is a tie with it.

#### What to keep in mind

- **The student does not understand complaints better than its teacher.** An invalid answer counts as wrong, and only the teacher gives those. On the 186 complaints where its answer is valid, the two tie (71.4% and 70.6%).
- **Part of the gain is valid JSON.** Where the untrained 1.7B model gave a valid answer, training adds 10 points (62% to 72%). Forcing valid output while decoding could close part of the gap without training. That was not tested.
- **The speeds are not fully comparable.** Trained models use a shorter prompt, and the teacher ran in smaller batches.
- **One person made the labels,** in one pass, so some of the remaining errors may be a matter of judgment.

### Early warning

**Task:** raise an alarm for a vehicle model and component before a recall is issued, using only complaints received so far.

Each month, the complaints of the last three months are compared with the twelve months before. An alarm is right when, within a year, a recall follows for the same model and component, covering the model years of at least half of the complaints. "By luck" is how often random model-component pairs with as many complaints are right.

Final test on alarms from January 2024 to November 2025. The method and its thresholds were [fixed](docs/preregistration.md) on 2018-2022.

| Alarms a month | Right | By luck | Gain (95% interval) | Gain, each recall credited once | Rule "most complaints" |
|---|---|---|---|---|---|
| **5** (planned test) | **14.9%** (17 of 114) | 5.7% | **+9.2 points** (2.9 to 15.8) | +5.4 (-0.6 to 12.2) | 12.6% |
| 10 | 13.3% (31 of 234) | 4.7% | +8.5 points (4.3 to 13.2) | +5.5 (1.5 to 10.2) | 7.5% |
| 20 | 8.3% | 4.3% | +4.1 points (1.6 to 6.7) | +2.1 (-0.3 to 4.8) | 6.6% |

**Growth in complaints does come before recalls more often than luck, but it is a weak signal.** Most alarms are not followed by a recall, and at 5 alarms a month only 7 of 97 recalls that had enough earlier complaints got a warning.

Examples: engine complaints about the Chevrolet Silverado 1500 went from 38 to 160 in three months, 82 days before the recall of its 6.2L V8. Seat belt complaints about the Hyundai Palisade went from 12 to 51, 222 days before the recall.

#### What to keep in mind

- **One recall makes up 6 of the 17 right alarms:** that GM engine is used in six models. The planned interval treats them as independent and is too narrow. With whole maker-component groups it is 1.1 to 18.4 points. With each recall credited once, the gain at 5 alarms a month is no longer certain. These checks were added after the test.
- **With investigations counted as well,** 12.8% of the alarms are right against 6.2% by luck (gain 0.3 to 13.1 points).
- **Sentence vectors did not help.** Counting only complaints with a similar text, with the fine-tuned or the untuned model, did not beat plain counts on 2018-2022, so the simpler method was kept.
- **Some warnings are very late.** Three of the 17 came 5 to 11 days before the recall. News reports and investigations can also set off complaints.
- **A recall for the same component may concern another fault.** The comparison with luck allows for this.

## Status

| Part | State |
|---|---|
| Data pipeline: 1.1M raw rows to 200,000 complaints, split by time | Done |
| Baselines: BM25, TF-IDF, four untuned embedding models | Done |
| Hand labels: 300 for extraction, 200 to check label noise (one annotator, one pass) | Done |
| Embedding fine-tuning: 9 runs, compression, combination with recall age | Done on validation |
| LoRA adapters for Qwen3, classification: 11 trained settings and seeds, then all the data | Done on validation |
| LoRA adapters for Qwen3, extraction: 14B teacher, 1.7B and 0.6B students | Done on test |
| Early warning: complaint growth against text similarity, backtest | Done on test |
| Demo and the other final test-set scores | Planned |

## Setup

```bash
py -3.11 -m venv qt_env            # Linux: python3.11 -m venv qt_env
qt_env/Scripts/python -m pip install -e ".[dev,baselines,label]"
```

## Run

```bash
python -m qualitune.cli stage=data          # download, clean, split, pair
python -m qualitune.cli stage=baseline_ret  # BM25 and vehicle-metadata retrieval
python -m qualitune.cli stage=baseline_cls  # TF-IDF + logistic regression
python -m qualitune.cli stage=gold          # draw labelling batches (once)
python -m qualitune.label.app extraction    # or: noise
```

Embedding fine-tuning needs a GPU and `pip install -e ".[embed]"`. Each file in `configs/embed/` changes one factor of the default run:

```bash
python -m qualitune.embed.train embed=default seed=13
```

LoRA training also needs a GPU, and `pip install -e ".[lora]"`. The settings are in `configs/lora/`. With `save_every=500`, a run that was stopped continues from its last checkpoint:

```bash
python -m qualitune.lora.train lora=default seed=13
python -m qualitune.extract.train silver=<folder with the teacher's answers> seed=13
python -m qualitune.eval.learning_curve     # the chart above, from the saved runs
```

These run on a CPU. The last one combines a trained model with recall age:

```bash
python -m qualitune.early.backtest                 # early warning, 2018-2022
python -m qualitune.early.backtest --period test   # early warning, final test
python -m qualitune.embed.fuse --data data/processed --model tuned=outputs/models/emb_default_s13/model
```

Each run writes a JSON file to `results/`, with the code version and data hash. GPU runs use the notebooks in [`kaggle/`](kaggle), shown with their output.

## Documents

- [Data card](docs/datacard.md)
- [Labelling guide](docs/labelling_guide.md)
- [Decisions fixed before testing](docs/preregistration.md)
