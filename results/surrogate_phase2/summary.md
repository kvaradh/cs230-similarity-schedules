# Surrogate held-out performance -- run `surrogate_phase2`

- endpoint: **IC50** (scaffold-disjoint split)
- train/val/test: 1592/204/205
- ensemble members: 5 | seeds [0, 1, 2, 3, 4]
- accelerator: cpu
- eval leads held out: 10

## Held-out metrics (scaffold-disjoint test split)

Unfamiliar chemistry: no scaffold here appears in training.

| method                | rmse   | mae    | spearman | n   |
|-----------------------|--------|--------|----------|-----|
| Ridge + ECFP4         | 1.0742 | 0.8431 | 0.593    | 205 |
| Random forest + ECFP4 | 0.8995 | 0.6898 | 0.6697   | 205 |
| D-MPNN, single        | 1.0239 | 0.7942 | 0.5325   | 205 |
| D-MPNN, 5-ensemble    | 0.9516 | 0.719  | 0.6041   | 205 |

## Near-lead metrics (analogs of the evaluation leads)

30 analogs, 3 per lead, spanning each family's activity range and held out alongside the leads. This is the regime the reward operates in: the policy explores inside a lead's own series, where the surrogate interpolates within a chemotype it has seen. Expect lower error here than on the scaffold-disjoint split; that gap is the point of reporting both.

| method                | rmse   | mae    | spearman | n  |
|-----------------------|--------|--------|----------|----|
| Ridge + ECFP4         | 1.1595 | 0.8765 | 0.6196   | 30 |
| Random forest + ECFP4 | 1.1036 | 0.8974 | 0.6561   | 30 |
| D-MPNN, single        | 1.0135 | 0.8444 | 0.7068   | 30 |
| D-MPNN, 5-ensemble    | 0.9634 | 0.8025 | 0.7526   | 30 |

## Ensemble uncertainty calibration

Test predictions binned by ensemble standard deviation (equal-count bins).

| bin | n  | std_min             | std_max             | mean_ensemble_std   | mean_abs_error | rmse   |
|-----|----|---------------------|---------------------|---------------------|----------------|--------|
| 1   | 41 | 0.04859999939799309 | 0.16509999334812164 | 0.12399999797344208 | 0.6102         | 0.8309 |
| 2   | 41 | 0.1688999980688095  | 0.2142000049352646  | 0.19009999930858612 | 0.6997         | 0.941  |
| 3   | 41 | 0.2151000052690506  | 0.2632000148296356  | 0.23319999873638153 | 0.7025         | 0.8915 |
| 4   | 41 | 0.26420000195503235 | 0.3221000134944916  | 0.2924000024795532  | 0.6578         | 0.8881 |
| 5   | 41 | 0.323199987411499   | 0.9160000085830688  | 0.41780000925064087 | 0.9249         | 1.1697 |

Spearman(ensemble std, |error|) = **0.1456** -- weak or no relationship -- uncertainty penalty may inject noise
