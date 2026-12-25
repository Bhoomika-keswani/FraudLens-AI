# Dataset

The project uses a historical credit card transaction CSV named `creditcard.csv`. Obtain the original dataset from its authorized source and place it in `data/raw/creditcard.csv`. Verify the source and redistribution terms before publishing data-derived artifacts.

| Property | Value |
|---|---:|
| Original rows | 284,807 |
| Legitimate | 284,315 |
| Fraud | 492 |
| Fraud prevalence | 0.1727% |
| Missing values | 0 |
| Exact duplicate rows removed | 1,081 |
| Remaining rows | 283,726 |

## Schema

- Time: seconds elapsed since the first transaction.
- V1–V28: anonymized PCA features; original business meanings are unavailable.
- Amount: transaction amount in dataset units.
- Class: target, 0 legitimate and 1 fraud.

## Stratified splits

| Split | Total | Legitimate | Fraud |
|---|---:|---:|---:|
| Train | 198,608 | 198,277 | 331 |
| Validation | 42,559 | 42,488 | 71 |
| Test | 42,559 | 42,488 | 71 |

The split uses random state 42. RobustScaler is fitted on training Time and Amount only, then applied to validation and test. Resampling is restricted to training. Exact duplicate removal assumes identical rows are duplicates because unique transaction identifiers are unavailable. Random stratification does not establish future chronological performance.
