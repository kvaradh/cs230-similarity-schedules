# Surrogate held-out performance -- run `surrogate_relead84347`

- endpoint: **IC50** (scaffold-disjoint split)
- train/val/test: 1592/204/205
- ensemble members: 5 | seeds [0, 1, 2, 3, 4]
- accelerator: cpu
- eval leads held out: 10

## Held-out metrics (scaffold-disjoint test split)

Unfamiliar chemistry: no scaffold here appears in training.

| method                | rmse   | mae    | spearman | n   |
|-----------------------|--------|--------|----------|-----|
| Ridge + ECFP4         | 1.0754 | 0.8438 | 0.5938   | 205 |
| Random forest + ECFP4 | 0.9011 | 0.6916 | 0.6685   | 205 |
| D-MPNN, single        | 0.964  | 0.7255 | 0.6006   | 205 |
| D-MPNN, 5-ensemble    | 0.9336 | 0.7024 | 0.634    | 205 |

## Near-lead metrics (analogs of the evaluation leads)

30 analogs, 3 per lead, spanning each family's activity range and held out alongside the leads. This is the regime the reward operates in: the policy explores inside a lead's own series, where the surrogate interpolates within a chemotype it has seen. Expect lower error here than on the scaffold-disjoint split; that gap is the point of reporting both.

| method                | rmse   | mae    | spearman | n  |
|-----------------------|--------|--------|----------|----|
| Ridge + ECFP4         | 1.1261 | 0.8506 | 0.5346   | 30 |
| Random forest + ECFP4 | 1.1526 | 0.9491 | 0.5737   | 30 |
| D-MPNN, single        | 0.9812 | 0.8382 | 0.7255   | 30 |
| D-MPNN, 5-ensemble    | 1.0091 | 0.8503 | 0.7117   | 30 |

## Ensemble uncertainty calibration

Test predictions binned by ensemble standard deviation (equal-count bins).

| bin | n  | std_min              | std_max             | mean_ensemble_std   | mean_abs_error | rmse   |
|-----|----|----------------------|---------------------|---------------------|----------------|--------|
| 1   | 41 | 0.031599998474121094 | 0.13910000026226044 | 0.10249999910593033 | 0.5964         | 0.8544 |
| 2   | 41 | 0.14069999754428864  | 0.18870000541210175 | 0.16269999742507935 | 0.5929         | 0.7557 |
| 3   | 41 | 0.1907999962568283   | 0.22050000727176666 | 0.20630000531673431 | 0.599          | 0.7544 |
| 4   | 41 | 0.22100000083446503  | 0.3005000054836273  | 0.26330000162124634 | 0.6579         | 0.9301 |
| 5   | 41 | 0.30320000648498535  | 0.8776999711990356  | 0.4142000079154968  | 1.0657         | 1.2737 |

Spearman(ensemble std, |error|) = **0.2102** -- disagreement predicts error
