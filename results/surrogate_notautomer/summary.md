# Surrogate held-out performance -- run `surrogate_notautomer`

- endpoint: **IC50** (scaffold-disjoint split)
- train/val/test: 1594/204/205
- ensemble members: 5 | seeds [0, 1, 2, 3, 4]
- accelerator: gpu
- eval leads held out: 10

## Held-out metrics (scaffold-disjoint test split)

Unfamiliar chemistry: no scaffold here appears in training.

| method                | rmse   | mae    | spearman | n   |
|-----------------------|--------|--------|----------|-----|
| Ridge + ECFP4         | 1.0082 | 0.7909 | 0.6012   | 205 |
| Random forest + ECFP4 | 0.8762 | 0.6754 | 0.6588   | 205 |
| D-MPNN, single        | 0.9923 | 0.739  | 0.5835   | 205 |
| D-MPNN, 5-ensemble    | 0.9305 | 0.7039 | 0.633    | 205 |

## Near-lead metrics (analogs of the evaluation leads)

30 analogs, 3 per lead, spanning each family's activity range and held out alongside the leads. This is the regime the reward operates in: the policy explores inside a lead's own series, where the surrogate interpolates within a chemotype it has seen. Expect lower error here than on the scaffold-disjoint split; that gap is the point of reporting both.

| method                | rmse   | mae    | spearman | n  |
|-----------------------|--------|--------|----------|----|
| Ridge + ECFP4         | 1.0389 | 0.7371 | 0.6316   | 30 |
| Random forest + ECFP4 | 1.1047 | 0.8816 | 0.6338   | 30 |
| D-MPNN, single        | 0.9381 | 0.7899 | 0.7228   | 30 |
| D-MPNN, 5-ensemble    | 0.9656 | 0.806  | 0.7402   | 30 |

## Ensemble uncertainty calibration

Test predictions binned by ensemble standard deviation (equal-count bins).

| bin | n  | std_min             | std_max             | mean_ensemble_std   | mean_abs_error | rmse   |
|-----|----|---------------------|---------------------|---------------------|----------------|--------|
| 1   | 41 | 0.03759999945759773 | 0.15150000154972076 | 0.11490000039339066 | 0.542          | 0.741  |
| 2   | 41 | 0.1517000049352646  | 0.19949999451637268 | 0.17880000174045563 | 0.4573         | 0.6181 |
| 3   | 41 | 0.20110000669956207 | 0.2574999928474426  | 0.22679999470710754 | 0.7185         | 0.8683 |
| 4   | 41 | 0.2628999948501587  | 0.3400000035762787  | 0.301800012588501   | 0.798          | 0.9981 |
| 5   | 41 | 0.3400999903678894  | 0.8385000228881836  | 0.43320000171661377 | 1.0035         | 1.2838 |

Spearman(ensemble std, |error|) = **0.2965** -- disagreement predicts error
