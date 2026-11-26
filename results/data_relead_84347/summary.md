# Dataset summary — run `data_relead_84347`

- target: `CHEMBL301` (CDK2)
- config: `data.yaml` (copied into this directory)
- seed: 0
- raw dump: `data/raw/CHEMBL301_activities_raw.csv`
- endpoints curated separately (never pooled): IC50, Ki
- evaluation leads held out: 10

## Final split sizes

| endpoint | compounds | scaffolds | train | val | test | eval_lead | near_lead | p_activity_min | p_activity_median | p_activity_max |
|----------|-----------|-----------|-------|-----|------|-----------|-----------|----------------|-------------------|----------------|
| IC50     | 2041      | 895       | 1592  | 204 | 205  | 10        | 30        | 3.46           | 6.63              | 9.52           |
| Ki       | 585       | 277       | 468   | 58  | 58   | 1         | 0         | 4.7            | 6.3               | 10.05          |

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
| unique compounds (median aggregated) | 2041   | 680.0   |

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
