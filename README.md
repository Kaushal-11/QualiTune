# QualiTune

How much do LoRA adapters and fine-tuned embedding models help on real automotive quality data, what do they cost, and where do they still fail?

QualiTune works on public NHTSA owner complaints and safety recalls. It covers component classification, structured extraction, complaint-to-recall retrieval and early warning of emerging defects.

**Status:** the data pipeline, lexical baselines and 300 hand-labelled extraction examples are done. The embedding fine-tuning code is ready, and its GPU runs, the label noise check and the LoRA experiments are next.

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

Each run writes a JSON file to `results/`, with the code version and data hash. GPU runs use the notebooks in `kaggle/`.

## Documents

- [Data card](docs/datacard.md)
- [Labelling guide](docs/labelling_guide.md)
- [Decisions fixed before testing](docs/preregistration.md)
