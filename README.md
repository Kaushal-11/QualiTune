# QualiTune

How much do LoRA adapters and fine-tuned embedding models help on real automotive quality data, what do they cost, and where do they still fail?

QualiTune works on public NHTSA owner complaints and safety recalls. It covers component classification, structured extraction, complaint-to-recall retrieval and early warning of emerging defects.

## Results

The [report](docs/report.md) tells the whole story in a few pages. All scores in this table are final: the models and the comparisons were [fixed](docs/preregistration.md) before the test data (2024 onwards) was scored.

| Task | Measure | Fine-tuned model | Compared with | Gain (95% interval) |
|---|---|---|---|---|
| [Finding the recall](#finding-the-recall) from the text alone | nDCG@10 | **0.582** (bge-small, 33M parameters) | 0.509, best untuned model (Qwen3-Embedding-0.6B) | +0.073 (0.049 to 0.098) |
| [Naming the faulty component](#component-classification) | micro F1 | **0.760** (LoRA on Qwen3-1.7B) | 0.737, fine-tuned DeBERTa-v3-base | +0.023 (0.022 to 0.025) |
| [Extracting facts](#fact-extraction) as JSON | facts right | **71.3%** (LoRA on Qwen3-1.7B) | 40.0%, the same model untrained | +31.3 points (26.3 to 36.3) |

These are the three planned comparisons. All three are significant after Holm correction (p < 0.001 each).

**BMW and MINI were left out of all training,** to see how the models do on a make they have never seen. Classification does not drop (0.763), and the fine-tuned search model keeps its lead (0.590 against 0.491).

A fourth part, [early warning](#early-warning) of recalls, uses complaint counts and no language model. Its alarms are right more often than luck, but the signal is weak.

### Finding the recall

**Task:** given a driver's complaint, find the safety recall that covers the defect, out of 13,864 recalls.

nDCG@10 is 1.0 when the right recall is always ranked first. The complaints are those that name their recall by number, with the number masked.

#### Searching all recalls by text alone

| Method | 2024 onwards (2,624) | BMW and MINI (1,036) |
|---|---|---|
| BM25 (word matching) | 0.217 | 0.208 |
| bge-small, not tuned | 0.411 | 0.336 |
| Qwen3-Embedding-0.6B, not tuned | 0.509 | 0.491 |
| **bge-small, fine-tuned** (mean of 3 seeds) | **0.582** | **0.590** |

None of the recalls in the first column were used in training.

#### When the vehicle is known

Only recalls already issued when the complaint arrived are ranked. Owners and recalls name cars differently: complaints say `PACIFICA PLUG-IN HYBRID` where the recall says `PACIFICA`. The vehicle match therefore also accepts similar model names and the years before and after, with a penalty.

| Method | 2024 onwards: recall from the complaint's period (1,741) | 2024 onwards: recall of any age (1,000) | BMW and MINI: recall of any age (1,000) |
|---|---|---|---|
| Lookup: most recent recall first | 0.810 | 0.673 | 0.588 |
| Untuned bge-small + recall age | 0.848 | 0.779 | 0.649 |
| **Fine-tuned bge-small + recall age** | **0.853** | **0.816** | **0.682** |

**Fine-tuning helps most when there is only the text.** There it adds 0.171 to the same model untuned. When the vehicle is known, it adds 0.037 for recalls of any age, and nothing certain for recent recalls (+0.005, and the 95% interval includes zero). Reading the text still beats the lookup in every column.

#### What was tried on validation data (2023)

- Changing the loss, the training data, the base model or the negatives gave no clear gain over the default training run.
- With vectors cut to 128 values and stored as int8, a recall takes 128 bytes instead of 1,536, and nDCG@10 goes from 0.525 to 0.521.
- The wider vehicle match brought the right recall into the top 10 for 94% of complaints instead of 89% (recalls of any age).

#### What to keep in mind

- **Recent recalls favour the lookup,** because the right recall is always near the top of a list sorted by date.
- **In the column for any age, 349 of the 1,000 complaints cite a recall from the training period.** On the other 651, tuning still adds 0.029 (0.847 against 0.818).
- **The complaints cite their recall by number.** These owners already know about a recall and may write differently from others. A hand-labelled set of queries was planned but not made.
- **Search by text alone needs the name of the car in the text.** Most owners write it. For the 170 test complaints without it, the fine-tuned model reaches only 0.116, against 0.096 untuned. With it, the scores are 0.614 and 0.433. This split was made after the test.
- **Many complaints cite the same recall.** The intervals here draw whole recalls instead of single complaints, which makes them wider.

### Component classification

**Task:** name the faulty components in a complaint, out of 21 classes. A complaint can have several.

All three methods learned from the same 107,379 complaints from 2015-2022. LoRA and DeBERTa are means of two seeds.

| Method | Micro F1, 2024 onwards (47,430) | Macro F1 | Micro F1, BMW and MINI (16,453) | Macro F1 |
|---|---|---|---|---|
| TF-IDF + logistic regression | 0.698 | 0.592 | 0.704 | 0.558 |
| DeBERTa-v3-base, fine-tuned | 0.737 | 0.653 | 0.743 | 0.627 |
| **LoRA on Qwen3-1.7B** | **0.760** | **0.691** | **0.763** | **0.669** |

**Newer complaints are not much harder.** LoRA scores 0.765 on 2024, 0.766 on 2025 and 0.751 on 2026. On the 28,231 complaints received after Qwen3 was released, which it cannot have seen, its lead over DeBERTa is as large as before (0.025 against 0.021).

#### How much training data is needed?

![Micro F1 by number of training complaints: LoRA is ahead of TF-IDF at every size](docs/learning_curve.svg)

Micro F1 on 13,879 validation complaints from 2023:

| Training complaints | TF-IDF | LoRA |
|---|---|---|
| 1,000 | 0.563 | 0.663 |
| 5,000 | 0.647 | 0.722 * |
| 20,000 | 0.692 | 0.750 |
| 107,379 | 0.715 | 0.773 |

\* Mean of three seeds on 3,000 of the 13,879 complaints.

With 20,000 training complaints, LoRA already beats TF-IDF trained on all of them. The largest gains are on driver-assistance systems: for one seed, F1 rises from 0.15 to 0.59 on lane departure and from 0.60 to 0.76 on collision avoidance. Speed control (0.40) and stability and traction (0.16, only 31 examples) stay weak.

#### Which LoRA setting?

Each run trains on the same 5,000 complaints and changes one factor of the default. Scores are micro F1 on the same 3,000 validation complaints, on one Tesla T4.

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
- **A random split would have looked better.** TF-IDF scores 0.727 with one, against 0.698 here. On the same recent complaints, training on a random draw of all years adds 0.027 (0.024 to 0.031).
- **DeBERTa was not tuned.** It ran with usual settings, while the LoRA settings were compared on validation data. Its gap of 0.023 is clear but small, and tuning could close part of it.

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

## Where the models fail

The [error analysis](docs/error_analysis.md) counts the errors on all test data and reads random samples of them.

- **Search:** when the right recall is not in the top 10, the complaint often does not hold the answer. In 25 of 40 cases that were read, it describes no fault, or cites a recall for another fault or car.
- **Classification:** DeBERTa is also wrong on 90% of the complaints that LoRA gets wrong. In 13 of 40 complete misses that were read, the official label does not fit the text.
- **Extraction:** the model falls back to common answers such as "loss of function", and misses safety risks that the owner does not spell out. Most of these errors come from its teacher.

## Demo

**[Try it live on Hugging Face](https://huggingface.co/spaces/Kaushalb11/qualitune)**: a web page ([demo/](demo)) that searches the recalls with the fine-tuned model, next to the untuned one if you like. The model runs inside the browser, so the page needs no server and the typed text stays on the device. With 8-bit weights the model file has 38 MB instead of 133 MB, and nDCG@10 on validation is 0.539 against 0.541 at full size.

```bash
pip install -e ".[embed,demo]"
python -m qualitune.demo.build --model <folder of the fine-tuned model>
python -m http.server 8000 --directory outputs/demo
```

## Status

| Part | State |
|---|---|
| Data pipeline: 1.1M raw rows to 200,000 complaints, split by time | Done |
| Baselines: BM25, TF-IDF, four untuned embedding models | Done |
| Hand labels: 300 for extraction, 200 to check label noise (one annotator, one pass) | Done |
| Embedding fine-tuning: 9 runs, compression, combination with recall age | Done on test |
| LoRA adapters for Qwen3, classification: 11 trained settings and seeds, then all the data, against DeBERTa | Done on test |
| LoRA adapters for Qwen3, extraction: 14B teacher, 1.7B and 0.6B students | Done on test |
| Early warning: complaint growth against text similarity, backtest | Done on test |
| [Demo page](https://huggingface.co/spaces/Kaushalb11/qualitune) that runs the search model in the browser | Live |
| [Error analysis](docs/error_analysis.md) | Done |
| [Report](docs/report.md) | Done |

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
python -m qualitune.eval.final              # the final comparisons, from the saved runs
```

These run on a CPU. The last one combines a trained model with recall age:

```bash
python -m qualitune.early.backtest                 # early warning, 2018-2022
python -m qualitune.early.backtest --period test   # early warning, final test
python -m qualitune.embed.fuse --data data/processed --model tuned=outputs/models/emb_default_s13/model
```

Each run writes a JSON file to `results/`, with the code version and data hash. GPU runs use the notebooks in [`kaggle/`](kaggle), shown with their output.

## Documents

- [Report](docs/report.md)
- [Error analysis](docs/error_analysis.md)
- [Data card](docs/datacard.md)
- [Labelling guide](docs/labelling_guide.md)
- [Decisions fixed before testing](docs/preregistration.md)

## Models

- [Search models](https://huggingface.co/Kaushalb11/qualitune-embeddings) (fine-tuned bge)
- [LoRA adapters](https://huggingface.co/Kaushalb11/qualitune-lora) for Qwen3

## License

The code is under the [MIT license](LICENSE). The models have their own licenses, given in their model cards.
