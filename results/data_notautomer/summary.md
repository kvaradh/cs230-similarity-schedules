# Dataset summary — run `data_notautomer`

- target: `CHEMBL301` (CDK2)
- config: `data.yaml` (copied into this directory)
- seed: 0
- raw dump: `data/raw/CHEMBL301_activities_raw.csv`
- endpoints curated separately (never pooled): IC50, Ki
- evaluation leads held out: 10

## Final split sizes

| endpoint | compounds | scaffolds | train | val | test | eval_lead | near_lead | p_activity_min | p_activity_median | p_activity_max |
|----------|-----------|-----------|-------|-----|------|-----------|-----------|----------------|-------------------|----------------|
| IC50     | 2043      | 881       | 1594  | 204 | 205  | 10        | 30        | 3.46           | 6.63              | 9.52           |
| Ki       | 585       | 266       | 468   | 58  | 58   | 1         | 0         | 4.7            | 6.3               | 10.05          |

## Stage-by-stage curation counts

### IC50

| stage                                | n_rows | removed |
|--------------------------------------|--------|---------|
| raw records                          | 4902   | nan     |
| standard_type == IC50                | 3692   | 1210.0  |
| units == nM                          | 3602   | 90.0    |
| relation == '=' (drop censored)      | 2798   | 804.0   |
| numeric value present                | 2798   | 0.0     |
| value in plausible range             | 2798   | 0.0     |
| no data_validity_comment             | 2725   | 73.0    |
| SMILES present                       | 2721   | 4.0     |
| standardized successfully            | 2721   | 0.0     |
| unique compounds (median aggregated) | 2043   | 678.0   |

### Ki

| stage                                | n_rows | removed |
|--------------------------------------|--------|---------|
| raw records                          | 4902   | nan     |
| standard_type == Ki                  | 1210   | 3692.0  |
| units == nM                          | 1208   | 2.0     |
| relation == '=' (drop censored)      | 611    | 597.0   |
| numeric value present                | 611    | 0.0     |
| value in plausible range             | 611    | 0.0     |
| no data_validity_comment             | 611    | 0.0     |
| SMILES present                       | 611    | 0.0     |
| standardized successfully            | 611    | 0.0     |
| unique compounds (median aggregated) | 585    | 26.0    |

## Note added 2026-11-28: `canonical_tautomer: true` in `data.yaml` is a dead flag

`data.yaml` beside this file is a **verbatim copy** of `configs/data.yaml` as it
stood when this run executed, and it is left byte-identical on purpose. It
records `curation.canonical_tautomer: true`. **No tautomer canonicalization was
applied to this dataset**, and none is applied by the current code.

The key was read by no code at any point -- `grep -r canonical_tautomer
--include=*.py` returns nothing but comments. It survived the chemistry audit
that removed tautomer canonicalization from `src/data/curate.py`, whose
docstring now opens "Salt stripping and charge neutralization. **NOT** tautomer
canonicalization", because RDKit's tautomer scorer prefers an aromatic form
that relocated real CDK2 inhibitors to a different parent.

So this run -- and the `_notautomer` chain named after precisely this property
-- did what its name says. The flag has since been deleted from
`configs/data.yaml` rather than set to `false`, since `false` would imply a
switch that exists. Four earlier run configs still carry it:
`data_phase1`, `data_relead_84347`, `surrogate_phase2`,
`surrogate_relead84347`. Those are historical records and are left alone.
