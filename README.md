# QualiTune

How much do LoRA adapters and fine-tuned embedding models help on real automotive quality data, what do they cost, and where do they still fail?

QualiTune works on public NHTSA owner complaints and safety recalls. It covers component classification, structured extraction, complaint-to-recall retrieval and early warning of emerging defects.

## Results so far

**Task:** given a driver's complaint, find the safety recall that covers the defect, out of 13,864 recalls.

A fine-tuned 33M-parameter embedding model, combined with the age of each recall and a more forgiving vehicle match, ranks the right recall much better than a lookup by vehicle and date: nDCG@10 rises from 0.65 to 0.82 on 1,000 complaints from 2023. With the same vehicle match, the lookup alone reaches 0.67.

nDCG@10 is 1.0 when the right recall is always ranked first. All scores are on 2023 validation data. **The test set (2024 onwards) has not been scored yet.**

### Searching all recalls by text alone

524 complaints. None of their recalls were used in training.

| Method | nDCG@10 |
|---|---|
| BM25 (word matching) | 0.141 |
| bge-small, not tuned | 0.363 |
| Qwen3-Embedding-0.6B, not tuned | 0.426 |
| **bge-small, fine-tuned** (3 seeds) | **0.537-0.544** |

Changing the loss, the training data, the base model or the negatives gave no clear gain over the default run. With vectors cut to 128 values and stored as int8, a recall takes 128 bytes instead of 1,536, and nDCG@10 goes from 0.525 to 0.521.

### When the vehicle is known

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

### What to keep in mind

- **The first column favours the lookup.** Complaint and recall come from the same year, so the right recall is always recent.
- **The second column favours the tuned model.** 776 of its 1,000 complaints cite a recall from the training period. On the 224 that cite a 2023 recall, with the exact match, tuning adds almost nothing over the untuned model + recall age (0.828 against 0.824).
- **Most of the gain in the first column comes from the wider match, not the model.** Three recalls of hybrid cars make up 68% of it, so other years may gain less.
- **The complaints cite their recall by number.** The number is masked, but these owners may write differently from those who do not know about a recall.

### Component classification

TF-IDF with logistic regression reaches micro F1 0.715 and macro F1 0.621 over 21 component classes, measured against NHTSA's own noisy labels. This is the baseline for the LoRA experiments.

## Status

| Part | State |
|---|---|
| Data pipeline: 1.1M raw rows to 200,000 complaints, split by time | Done |
| Baselines: BM25, TF-IDF, four untuned embedding models | Done |
| Hand labels: 300 for extraction, 200 to check label noise (one annotator, one pass) | Done |
| Embedding fine-tuning: 9 runs, compression, combination with recall age | Done on validation |
| LoRA adapters for Qwen3: classification and extraction | Next |
| Early warning, demo and final test-set scores | Planned |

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

Combining a trained model with recall age runs on a CPU:

```bash
python -m qualitune.embed.fuse --data data/processed --model tuned=outputs/models/emb_default_s13/model
```

Each run writes a JSON file to `results/`, with the code version and data hash. GPU runs use the notebooks in [`kaggle/`](kaggle), shown with their output.

## Documents

- [Data card](docs/datacard.md)
- [Labelling guide](docs/labelling_guide.md)
- [Decisions fixed before testing](docs/preregistration.md)
