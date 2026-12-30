---
license: apache-2.0
language: en
library_name: peft
base_model:
- Qwen/Qwen3-1.7B
- Qwen/Qwen3-0.6B
- Qwen/Qwen3-4B
tags:
- lora
- automotive
- text-classification
- information-extraction
---
# QualiTune LoRA adapters

Small add-ons for Qwen3 that read a car owner's complaint. One kind names the faulty components, the other extracts four facts as JSON. They are trained on public data of NHTSA, the US road safety agency.

| Task | Use this folder | Base model | Size |
|---|---|---|---|
| Name the faulty components (21 classes, several possible) | `models/lora_full_s13/adapter` | Qwen3-1.7B | 70 MB |
| Extract component, failure mode, situation and safety risk | `extraction_train/adapters/extract_1_7b_s13` | Qwen3-1.7B | 70 MB |

[Code](https://github.com/Kaushal-11/QualiTune) · [Report](https://github.com/Kaushal-11/QualiTune/blob/main/docs/report.md) · [Error analysis](https://github.com/Kaushal-11/QualiTune/blob/main/docs/error_analysis.md)

## Results

**Faulty components.** Micro F1, means of two seeds. The models never saw BMW or MINI in training.

| Model | From 2024 on (47,430) | BMW and MINI (16,453) |
|---|---|---|
| TF-IDF + logistic regression | 0.698 | 0.704 |
| DeBERTa-v3-base, fine-tuned | 0.737 | 0.743 |
| **`lora_full`** | **0.760** | **0.763** |

DeBERTa is over 20 times as fast. For large amounts of text it may be the better choice.

**Four facts.** 200 hand-labelled complaints from 2024 on.

| Model | Facts right | All four right | Valid JSON |
|---|---|---|---|
| Qwen3-1.7B, untrained | 40.0% | 12.5% | 64.5% |
| Qwen3-14B, the teacher (4-bit) | 65.6% | 26.0% | 93.0% |
| **`extract_1_7b`**, mean of three seeds | **71.3%** | 27.2% | 100% |

## Use

The prompts are part of the code, so install it first. The examples need a GPU.

```bash
git clone https://github.com/Kaushal-11/QualiTune
pip install -e "./QualiTune[lora]"
```

Name the faulty components:

```python
import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from qualitune.data.taxonomy import classes
from qualitune.lora import prompt, train

BASE, REPO = "Qwen/Qwen3-1.7B", "Kaushalb11/qualitune-lora"
complaints = ["The transmission jerks between 2nd and 3rd gear when the car is cold."]


def load(folder):
    path = snapshot_download(REPO, allow_patterns=f"{folder}/*")
    base = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.float16).to("cuda")
    return PeftModel.from_pretrained(base, f"{path}/{folder}").eval()


tokenizer = AutoTokenizer.from_pretrained(BASE)
model = load("models/lora_full_s13/adapter")
rows = prompt.encode(tokenizer, complaints, max_text_tokens=384)
codes = prompt.code_ids(tokenizer)
scores = train.predict(model, rows, codes, tokenizer.pad_token_id, trained=True, batch_size=8)
for row in scores:
    print([name for name, p in zip(classes(), row) if p >= 0.375])
```

Extract the four facts:

```python
from qualitune.extract import schema
from qualitune.extract.generate import generate

model = load("extraction_train/adapters/extract_1_7b_s13")
rows = schema.encode(tokenizer, complaints, max_text_tokens=1024, short=True)
print([schema.parse(answer) for answer in generate(model, tokenizer, rows, batch_size=8)])
```

The threshold of 0.375 was chosen on 2023 data. For `lora_full_s14` it is 0.4.

## Training

- **Components:** 107,379 complaints from 2015-2022 with the labels in the NHTSA files. Rank 16 on the attention and MLP layers, one epoch, learning rate 2e-4. About 7 hours on one Tesla T4.
- **Facts:** Qwen3-14B answered 5,000 complaints, and its 4,773 valid answers were the training data. Two epochs, about 48 minutes on one Tesla T4. The hand labels were not used for training.

## Other folders

- `models/`: the runs behind the comparison of LoRA settings, on 5,000 complaints each, and the runs with 1,000 and 20,000 complaints. The adapters for Qwen3-0.6B and Qwen3-4B are among them.
- `extraction_pilot/`, `extraction_train/`: answers of the teacher and of the other models. Hand labels are not included.
- `runs/`, `final_test/`: scores and logs.

## Limits

- **The component labels are noisy.** In a hand check of 94 random complaints that could be judged, 33% had a wrong or missing label.
- **The extraction adapter chooses "loss of function" too often,** and misses dangers that the owner does not spell out.
- **Only about 27% of complaints have all four facts right.** Use the output for statistics and sorting, not for a decision about one car.
- English only, US vehicles only. Not for safety decisions without a person checking.
