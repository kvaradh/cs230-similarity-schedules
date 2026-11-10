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
| D-MPNN, single        | 0.9843 | 0.7637 | 0.5796   | 205 |
| D-MPNN, 5-ensemble    | 0.942  | 0.7124 | 0.6155   | 205 |

## Near-lead metrics (analogs of the evaluation leads)

30 analogs, 3 per lead, spanning each family's activity range and held out alongside the leads. This is the regime the reward operates in: the policy explores inside a lead's own series, where the surrogate interpolates within a chemotype it has seen. Expect lower error here than on the scaffold-disjoint split; that gap is the point of reporting both.

| method                | rmse   | mae    | spearman | n  |
|-----------------------|--------|--------|----------|----|
| Ridge + ECFP4         | 1.1595 | 0.8765 | 0.6196   | 30 |
| Random forest + ECFP4 | 1.1036 | 0.8974 | 0.6561   | 30 |
| D-MPNN, single        | 0.9946 | 0.8076 | 0.737    | 30 |
| D-MPNN, 5-ensemble    | 0.9649 | 0.7902 | 0.7446   | 30 |

## Ensemble uncertainty calibration

Test predictions binned by ensemble standard deviation (equal-count bins).

| bin | n  | std_min              | std_max             | mean_ensemble_std   | mean_abs_error | rmse   |
|-----|----|----------------------|---------------------|---------------------|----------------|--------|
| 1   | 41 | 0.029600000008940697 | 0.1446000039577484  | 0.10000000149011612 | 0.5229         | 0.6808 |
| 2   | 41 | 0.14489999413490295  | 0.1875              | 0.16500000655651093 | 0.7039         | 0.9814 |
| 3   | 41 | 0.18799999356269836  | 0.23980000615119934 | 0.2102999985218048  | 0.691          | 0.8925 |
| 4   | 41 | 0.24160000681877136  | 0.3086000084877014  | 0.27639999985694885 | 0.6871         | 0.864  |
| 5   | 41 | 0.3091000020503998   | 0.8245000243186951  | 0.3864000141620636  | 0.9569         | 1.2112 |

Spearman(ensemble std, |error|) = **0.2185** -- disagreement predicts error
