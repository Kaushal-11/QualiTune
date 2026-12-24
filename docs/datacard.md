# Data card

## Source

NHTSA Office of Defects Investigation flat files: complaints received 2015-2026, recalls from 2010, and investigations. The files change daily, so `data/snapshot.json` pins the SHA-256 of the December 2026 snapshot.

## Processing

Counts are from `results/data_report.json`.

| Step | Rows left |
|---|---|
| Raw rows (one per complaint and component) | 1,137,909 |
| Vehicles only | 1,124,218 |
| Unique complaints | 801,043 |
| Top 15 makes plus BMW and MINI | 678,966 |
| Has a component, at least 8 words | 664,528 |
| Exact and near duplicates removed | 645,439 |
| Recall letters that report no failure removed | 629,615 |
| Sampled corpus | 200,000 |

| Split | Rule | Complaints |
|---|---|---|
| train | received up to 2022 | 116,112 |
| val | 2023 | 14,933 |
| test | 2024 onwards | 51,484 |
| heldout_make | BMW and MINI, all years | 17,471 |

33,223 complaints arrived after the release of Qwen3 (April 2025) and are flagged for a contamination check.

## Labels

536 raw component codes were seen in a first sample. They map to 21 classes in `configs/taxonomy.yaml`. Codes such as `UNKNOWN OR OTHER` carry no label, which leaves 14,859 sampled complaints unlabelled.

## Retrieval positives

| Tier | Rule | train | val | test | held-out make |
|---|---|---|---|---|---|
| cited | the owner quotes one known campaign | 23,104 | 760 | 8,175 | 2,314 |
| metadata | only one campaign fits vehicle, component and date | 20,258 | 2,215 | 11,890 | 889 |

A campaign never crosses time splits. Evaluation uses at most 20 queries per campaign.

## Leakage and privacy

- Recall numbers are masked, as is the component name that hotline text puts in brackets behind them. The pipeline stops if any remain.
- Columns with names, cities, VINs and dealer contacts are never read. VINs, phone numbers and emails in the text are masked by regular expressions.

## Known limits

- Owners or hotline staff choose the component codes, so labels are noisy.
- Code use drifts: stability-control labels nearly vanish after 2020, and collision-avoidance labels rise sharply from 2021.
- Personal names in free text are not yet masked. Anything published will get a separate name check first.
- The metadata tier is built from vehicle data, so vehicle-filtered retrieval scores on it are inflated.
- Some campaigns quoted by owners, such as 16V381, are missing from the NHTSA recall file.
- Dealer names and addresses can remain in the text.
