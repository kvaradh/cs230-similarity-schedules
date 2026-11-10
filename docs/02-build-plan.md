# Build plan

Ordered by dependency, with the phases that can tell us to stop placed first. Nothing
here requires the GRPO loop: GRPO is remaining work, not milestone work.

## Milestone target (Nov 10 2026, 11:59 PM PST)

The CS230 grading note says: "As long as your milestone follows the instructions and you
seem to have tested any assumptions which might prevent your team from completing the
project, you should do well."

Phase 3 is that assumption test. It leads the Partial Results section.

Minimum that must exist:

1. Curated dataset with stage-by-stage counts
2. Surrogate trained, evaluated on the scaffold-disjoint test set, with cheap baselines
3. Bindingness probe with a figure
4. Three pages compiled in the provided NeurIPS-style template

## Phase 1 — Repo and data (3-4 h)

Repo set up as the portfolio artifact from the first commit: YAML configs rather than
hardcoded constants, fixed seeds, README stating the evaluation design.

Pull CDK2 bioactivity from ChEMBL (`CHEMBL301`) and BindingDB. Standardize with RDKit
(salt stripping, charge neutralization, tautomer canonicalization). Deduplicate by
InChIKey with median aggregation. Keep IC50 and Ki as separate endpoints. Convert to
negative-log molar. Split Bemis-Murcko scaffold-disjoint into train/val/test. Hold the
ten evaluation leads out entirely.

**Produces:** dataset counts for the Dataset section.

## Phase 2 — Surrogate (2-3 h)

Train the Chemprop D-MPNN on the scaffold-disjoint split. Train the five-member ensemble
from the start rather than bolting uncertainty on later.

Train cheap baselines alongside it: ECFP4 + ridge, ECFP4 + random forest. These take
minutes and turn one number into a real results table.

Check uncertainty calibration: bin test predictions by ensemble standard deviation, plot
actual error per bin.

**Produces:** the held-out performance table. This is the primary quantitative milestone
number.

| Method | Test RMSE | Test Spearman |
|---|---|---|
| Ridge + ECFP4 | | |
| Random forest + ECFP4 | | |
| D-MPNN, single | | |
| D-MPNN, 5-ensemble | | |

If random forest beats the GNN, report it. It is a legitimate finding.

## Phase 3 — Bindingness probe (3-4 h). THE CRITICAL ONE

Choose ten evaluation leads. Define a core plus attachment points for each, starting
with a deliberately small core and two or three attachment points.

Load safe-gpt, sample roughly 2,000 decorations per lead, compute ECFP4 Tanimoto to the
parent, plot the distribution. Report the fraction of samples failing floors of 0.4, 0.5,
0.6 and 0.7.

**Gate:** if the distribution piles up above the intended final floor and the failure
fraction is near zero, the constraint cannot bind, all three arms coincide, and the
experiment cannot work as designed. Shrink the core, add attachment points, re-run.

Context: a scaffold-optimization study found a strict similarity threshold
"disproportionately restricts modifications in smaller scaffolds," and scaffold-decoration
tools report median parent-similarity in the 0.52-0.75 band. A final floor in the 0.4-0.7
ECFP4 range is likely workable; 0.85+ probably is not.

Also report a second similarity measure computed on **the decoration only** (or an
MCS/Dice measure), since whole-molecule Tanimoto is dominated by the fixed core and does
not reflect what the policy actually controls.

**Produces:** a figure, and the design decision it drove. This is the assumption test.

**If it fails, that is the milestone.** "We tested whether the fixed core leaves the
constraint room to operate, found it does not at our initial definition, and changed X"
is a stronger milestone than a clean pass.

## Phase 4 — Reward and best-of-N baseline (3-4 h)

Implement the reward: ensemble mean minus lambda times std for activity, plus QED, plus
SA, each transformed to [0,1], combined as a weighted geometric mean, gated by the
similarity floor.

Run best-of-N from the frozen model at N=100 across the ten leads.

Then the hackability check: hand-build five chemically implausible molecules (added
nitro group, extended lipophilic chain, stacked halogens) and score them. If any beats
the sampled population median, the reward is exploitable and gets fixed now rather than
diagnosed in week four.

Use the component distributions from this run to set reward weights, rather than
guessing.

**Produces:** a real baseline evaluated on held-out leads, plus a second assumption test.

## Phase 5 — Docking setup (2 h, optional)

smina, prepared CDK2 receptor, defined box, redocking control reporting RMSD to the
crystal pose. Worth doing only if phases 1-4 are clean.

Separately and early: verify Boltz-2 runs within 24GB on the actual CDK2 complex.

**Produces:** oracle validation. Strengthens Approach, not required for the milestone.

## Phase 6 — Write it (3 h)

Three pages of LaTeX with a figure and a table takes longer than it sounds. Start by
6 PM on Nov 10 at the latest.

## After the milestone

GRPO implementation, the three arms across three seeds and ten leads, oracle evaluation,
analysis.

Adopt published GRPO hyperparameters rather than discovering them: group size 4-8,
learning rate 1e-6 to 1e-5, KL beta around 0.02-0.1 (or adaptive with target near 1.0),
clip epsilon 0.2.

Run a one-lead steps-to-plateau pilot before fixing the candidate budget. 10,000 raw
candidates at group size 8 is only about 1,250 updates, which is on the low end for a
multi-term gated reward with a moving constraint.

## Cut list, in order

1. Phase 5 (docking). Nothing in Partial Results depends on it.
2. The ensemble, falling back to a single D-MPNN. Note it as remaining work.
3. Ten evaluation leads down to five. Halves phases 3 and 4.
4. Best-of-N from N=100 to N=30.

**Never cut phase 3.** Without it there is no assumption test, which is the one thing
the grading notes name.
