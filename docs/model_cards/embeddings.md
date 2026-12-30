---
license: mit
language: en
library_name: sentence-transformers
pipeline_tag: sentence-similarity
base_model:
- BAAI/bge-small-en-v1.5
- BAAI/bge-base-en-v1.5
tags:
- sentence-transformers
- automotive
- retrieval
---
# QualiTune embeddings

These models find the safety recall that fits a car owner's complaint. They are bge models, fine-tuned on public data of NHTSA, the US road safety agency. Each folder is one training run. **Use `default_s13`** unless you want to compare runs.

[Try it in the browser](https://huggingface.co/spaces/Kaushalb11/qualitune) · [Code](https://github.com/Kaushal-11/QualiTune) · [Report](https://github.com/Kaushal-11/QualiTune/blob/main/docs/report.md)

## Results

Final test: complaints that quote a recall number, with the number hidden, searched by text alone among 13,864 recalls. nDCG@10 is 1.0 when the right recall is always first.

| Model | From 2024 on (2,624) | BMW and MINI, never trained on (1,036) |
|---|---|---|
| BM25 (word matching) | 0.217 | 0.208 |
| bge-small, not tuned | 0.411 | 0.336 |
| Qwen3-Embedding-0.6B, not tuned | 0.509 | 0.491 |
| **`default`, mean of three seeds** | **0.582** | **0.590** |

The gain over Qwen3-Embedding-0.6B is 0.073 (95% interval 0.049 to 0.098).

## Use

```python
from huggingface_hub import snapshot_download
from sentence_transformers import SentenceTransformer

folder = snapshot_download("Kaushalb11/qualitune-embeddings", allow_patterns="default_s13/*")
model = SentenceTransformer(f"{folder}/default_s13")

prompt = "Represent this sentence for searching relevant passages: "
complaint = "My 2021 Ford Explorer shows a black screen when I shift into reverse."
recalls = [
    "Certain 2020-2021 Explorer vehicles. The rearview camera may display a blank image.",
    "Certain 2020-2021 Explorer vehicles. The rear axle bolt may fracture.",
]
scores = model.similarity(model.encode(complaint, prompt=prompt), model.encode(recalls))
print(scores)  # the first recall scores higher
```

The prompt goes in front of complaints only, not of recalls. Text beyond 512 tokens is cut.

## Training

- **Data:** 21,159 pairs of a complaint from 2015-2022 and its recall. In 13,576 of them the owner quotes the recall. The others are the only recall that fits the car, the part and the date.
- **Settings:** in-batch negatives, batch size 64, two epochs, learning rate 2e-5, at most 50 pairs per recall. About 8 minutes on one Tesla T4.

## All runs

Validation scores on 524 complaints from 2023. The intervals are about ±0.03, so most of these runs are ties.

| Folder | What changes | nDCG@10 |
|---|---|---|
| `default_s13`, `default_s14`, `default_s15` | reference run, three seeds | 0.541, 0.537, 0.544 |
| `cached_mnrl_s13` | batches of 256 | 0.535 |
| `cited_only_s13` | only pairs where the owner quotes the recall | 0.547 |
| `no_cap_s13` | no limit on pairs per recall | 0.530 |
| `matryoshka_s13` | vectors can be cut to 256, 128 or 64 values | 0.525 |
| `bge_base_s13` | bge-base, a larger model | 0.547 |
| `hard_negatives_s13` | mined hard negatives, 6,896 pairs | 0.548 |

`vectors/` holds the vectors of 531,334 complaints from the tuned and the untuned model, used for a test of early warning.

## Limits

- **The text must name the car.** For the 170 test complaints that do not, nDCG@10 is only 0.116.
- **If you know the car, filter by it first.** Then tuning adds little: 0.037 for recalls of any age, and nothing certain for recent ones.
- **The test complaints come from owners who already know their recall.** Others may write differently.
- **The model always returns something,** even when no recall fits. It is not an official recall check.
- English only, US vehicles only.
