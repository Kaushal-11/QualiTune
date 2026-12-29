# Where the models fail

The [final scores](../README.md#results) say how often the models are right. This page says where they are wrong, and why. It was made after the test. Nothing was tuned on it, and no score has changed.

**How:** counts over all test complaints, and random samples that were read: 40 missed searches, 40 missed classifications, and 74 wrong facts in 50 complaints. The samples were read once, with the help of an AI assistant and without a vehicle engineer, so the shares are rough. With 40 cases, a share of 30% could be anything from about 17% to 47%.

**In short**

1. **Search** misses mostly when the complaint does not hold the answer: no fault is described, the cited recall is about something else, or the car is not named.
2. **Classification** fails on the same complaints as DeBERTa. In a third of the misses that were read, the official label does not fit the text.
3. **Extraction** has a weakness of its own. It falls back to common answers, and it learned most of that from its teacher.

## Finding the recall

Text only, 2,624 complaints, one of the three trained models. The right recall is first for 37%, at rank 2 to 10 for 42%, and not in the top 10 for 21%.

**When the right recall is at rank 2 to 10, the first result is usually close.** In 78% of these cases it covers the same car model, and in 52% also the same component. Many cars have several recalls for one component.

**Why is a recall not in the top 10?** 40 of the 542 cases, read:

| Reason | Cases | Example |
|---|---|---|
| The cited recall is about another fault or another car | 14 | The owner of a 2014 F-150 cites a camera recall that starts with 2021 cars |
| The text describes no fault | 11 | "When will the recall resolution or test be available?" |
| The fault is described, but not the car | 8 | "The camera is failing in an identical way to recall [number]" |
| A very similar recall comes first | 4 | Two recalls for the same battery fault in the Ford Escape |
| Fault and car are given, the model misses the recall | 3 | A Bronco that hesitates, where the recall speaks of a fuel pump |

In the first two rows, 25 of 40, the recall number was the main link, and it is masked. A text search has little chance there.

**Checked on all complaints:** for 418 of them the cited recall does not list the car and year of the owner. There the model misses 31%, against 19% for the rest. nDCG@10 is 0.490 against 0.596.

## Naming the faulty component

47,430 complaints, one of the two LoRA models. 59% get exactly the right set of components, and 9% get no right component at all.

| Complaints | Number | Micro F1 | No right component |
|---|---|---|---|
| One component | 33,312 | 0.834 | 10% |
| Two components | 9,429 | 0.699 | 7% |
| Three or more | 4,689 | 0.619 | 6% |
| From the phone hotline, written by staff | 10,463 | 0.825 | 9% |
| From the web form and other sources, mostly written by owners | 36,967 | 0.745 | 9% |
| Owner waits for recall parts | 2,763 | 0.738 | 16% |

**The two models fail together.** DeBERTa is also wrong on 90% of the complaints that LoRA gets wrong. When two very different models fail on the same complaints, the text or the labels are a likely cause.

**Why is no component right?** 40 of the 3,163 complaints where both seeds of both models fail, read:

| Reason | Cases | Example |
|---|---|---|
| The official label does not fit the text | 13 | A leaking water pump, labelled as fuel system |
| The car stalls or loses power, and several components fit | 11 | "Car stalled while driving", labelled as fuel system |
| The official label fits, the model is wrong | 9 | Tires worn on the inside, caused by the suspension |
| The text does not name the faulty part | 7 | "There is an unresolved recall" |

These are the hardest complaints, so the first row does not give the label error of the whole data. A hand check of random complaints found 33% with a wrong or missing label.

The saved test scores do not say which wrong component a model chose. A table of confusions would need another run on a GPU.

## Extracting facts

200 hand-labelled complaints, Qwen3-1.7B after training, mean of three seeds. Quotes are left out, because the hand labels are not public.

**The model falls back to the common answer.** "Loss of function" is 37% of the hand labels but 52% of the training answers, and the model finds rarer kinds of faults much less often:

| Failure mode | Hand labels | In training | Found by the model |
|---|---|---|---|
| Loss of function | 37% | 52% | 90% |
| Unintended activation | 15% | 5% | 43% |
| Degraded performance | 10% | 6% | 43% |
| Not stated | 8% | 3% | 56% |
| Fracture detachment | 7% | 8% | 62% |
| Leak | 7% | 6% | 50% |
| Noise vibration | 6% | 6% | 67% |
| Warning or display | 5% | 5% | 60% |

**Safety risks are missed more often than invented.** Of 34 wrong safety answers, 29 say "no" where the hand label says "yes". Usually the owner describes the fault but not the danger.

**Most of these errors come from the teacher.** Where all three seeds give the same wrong answer, the teacher gives that answer too: for 25 of 28 on safety, 39 of 51 on the failure mode, 25 of 40 on the situation and 24 of 45 on the component.

**What went wrong?** 74 wrong facts, read:

| Reason | Facts |
|---|---|
| Falls back to the most common failure mode | 15 |
| Danger not recognised, because the owner does not spell it out | 12 |
| Several faulty parts, one missing or one too many | 9 |
| The model's answer can also be defended | 9 |
| The driving situation is only hinted at | 8 |
| Wrong moment or speed, mostly "highway" | 6 |
| Names the affected part, not the cause | 5 |
| Wrong part | 5 |
| Text misread | 3 |
| Waits for recall parts, and the named part is not given | 2 |

## What would help

| Problem | Next step |
|---|---|
| Complaints without a car or a fault | Ask for them before searching. The [demo](https://huggingface.co/spaces/Kaushalb11/qualitune) already asks for the car |
| Search queries where only the recall number is a link | Test queries with a hand-checked recall, instead of cited numbers |
| Labels that do not fit | Clean the test labels before trying a larger model |
| Stalling with no known cause | Allow "cause not known", or several likely components |
| Common answers from the teacher | Better examples for rare failure modes, and a separate check of the safety answer |

None of these steps has been tested.

The numbers are in [errors.json](../results/errors.json) and [errors_read.json](../results/errors_read.json), and come from [errors.py](../src/qualitune/eval/errors.py).
