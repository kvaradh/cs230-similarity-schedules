# Build plan

> **HISTORICAL.** This is the milestone plan, submitted 2026-11-10. Its "After the
> milestone" section is superseded by [`docs/04-endgame-plan.md`](04-endgame-plan.md)
> wherever the two compete for time. Phase descriptions here record what was *planned*;
> for what each phase actually measured, read `docs/04`.

Ordered by dependency, with the phases that can tell us to stop placed first. Nothing
here requires the GRPO loop: GRPO is remaining work, not milestone work.

## Milestone target (Nov 10 2026, 11:59 PM PST) — SUBMITTED

Submitted as `writeup/ProjectMilestoneKavin.pdf`: three body pages, references from page
four, checked against every requirement in the course template. The feasibility probe
led Partial Results, as planned below.

The CS230 grading note says: "As long as your milestone follows the instructions and you
seem to have tested any assumptions which might prevent your team from completing the
project, you should do well."

Phase 3 is that assumption test, and it led the Partial Results section. It found the
opposite failure from the one anticipated, which is recorded in `docs/03` question 2.

Minimum that must exist:

1. Curated dataset with stage-by-stage counts
2. Surrogate trained, evaluated on the scaffold-disjoint test set, with cheap baselines
3. Bindingness probe with a figure
4. Three pages compiled in the provided NeurIPS-style template

## Phase 1 — Repo and data (3-4 h)

Repo set up as the portfolio artifact from the first commit: YAML configs rather than
hardcoded constants, fixed seeds, README stating the evaluation design.

Pull CDK2 bioactivity from ChEMBL (`CHEMBL301`). (BindingDB was planned here and
**dropped** -- see README's Data section.) Standardize with RDKit
(salt stripping, charge neutralization -- **NOT tautomer canonicalization**, which
the chemistry audit removed: RDKit's scorer prefers an aromatic form that relocated real
CDK2 inhibitors to a different parent. See `src/data/curate.py` and
`results/data_notautomer/summary.md`). Deduplicate by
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

Then the hackability check: hand-build chemically implausible molecules and score them.
(As implemented this is two per lead, a Michael acceptor and a lipophilic chain, 20 in
all. The "five" below was the intention; do not quote it as the denominator.) If any beats
the sampled population median, the reward is exploitable and gets fixed now rather than
diagnosed in week four.

Use the component distributions from this run to set reward weights, rather than
guessing.

**Produces:** a real baseline evaluated on held-out leads, plus a second assumption test.

## Phase 5 — Docking setup (2 h, optional)

**AutoDock Vina** (smina, planned here, is not installable without a source build),
prepared CDK2 receptor, defined box, redocking control reporting RMSD to the
crystal pose. Worth doing only if phases 1-4 are clean.

Separately and early: verify Boltz-2 runs on the actual CDK2 complex. The 24 GB
memory question that once gated this is moot now that compute is not limited to one
A10G; what still needs checking is runtime per complex, since that sets how much of
the candidate distribution can be scored.

**Produces:** oracle validation. Strengthens Approach, not required for the milestone.

## Phase 6 — Write it (3 h)

Three pages of LaTeX with a figure and a table takes longer than it sounds. Start by
6 PM on Nov 10 at the latest.

## After the milestone

Compute is no longer the binding constraint (cluster access, confirmed 2026-11-10). The
plan below is scoped to what the experiment needs, not to one 24 GB A10G. Several
earlier numbers -- three seeds, ten leads, top-k-only oracle scoring -- were budget
compromises and are raised here deliberately.

Ordered by how much each one protects the central claim.

### 1. The loosening-floor arm. Do this first.

A curriculum arm beating a fixed arm shows that **moving** the floor helps. It does not
show that **tightening** it helps. A fourth arm whose floor starts tight and loosens --
same endpoints, reversed -- is what separates those two readings.

- If loosening also beats fixed, the mechanism story in `docs/01` is wrong: the effect
  is schedule variation per se, not a widening-then-narrowing search.
- If loosening loses, the directional claim is clean.

This is the first question a knowledgeable reader asks, and the experiment is one more
arm. It is not optional.

### 2. Schedule-shape ablation

Do not fight REINVENT system-to-system. Reimplement Guo et al.'s *discrete two-stage*
schedule inside this framework and compare shapes with everything else held identical:

| Shape | Floor over training |
|---|---|
| fixed | constant at final value (the matched control) |
| linear | rises smoothly start to final |
| two-stage | Guo's shape: loose, then a single jump to final |
| staircase | three or four discrete steps |
| loosening | reversed (arm 1 above) |

This converts the contribution from "my schedule works" into "here is which schedule
shapes work, and the ordering is consistent with X" -- a better result, and a cleaner
comparison to prior work than any cross-system run.

### 3. Graph-GA on the same leads, gate and oracle

A genetic algorithm with no neural policy, run through the identical reward and
similarity gate on the identical ten-plus leads. Answers the question every reviewer
has: would a GA have found these without any of this machinery? Graph-GA is strong on
molecular optimization benchmarks and was one of RePO's own baselines, so this is a
genuine external baseline expressed in **our** metric rather than theirs.

Informative in both directions. If the GA wins, that is the finding and it must be
reported.

### 4. Seeds and leads

Three seeds was a compute compromise. The effect size here is unknown, and the surrogate
alone carries +/- 0.04 run-to-run RMSE drift (see `docs/03`), so three seeds cannot
separate a small effect from noise. **Ten or more seeds per arm.**

Ten leads is thin when the lead is the unit of the paired test. `configs/evaluation_leads_backups.txt`
holds 22 already-screened candidates, so **20-30 leads** is reachable. Each added lead
needs a core committed through `scripts/choose_cores.py` and a calibrated floor.

~~Note the outstanding prerequisite: CHEMBL211514 is disqualified by the structural-alert
gate and must be replaced before any arm trains.~~ **Done 2026-11-25:** replaced by
CHEMBL84347, which required retraining the surrogate because every backup sat in the
train split. See `docs/03` question 1 and `docs/04` Phase 0 results.

### 5. Oracle coverage beyond top-k

Scoring only the top-k conditions the primary metric on a selected tail. With compute
available, score a random sample of gate-passing candidates per checkpoint as well, so
agreement-conditioned rank improvement is measured on the distribution rather than on
its best corner. Keep the logP-only agreement control.

Docking and Boltz-2 still stay **out** of the reward loop. That was always a latency
argument -- minutes per complex against tens of thousands of reward calls -- not a GPU
memory one, and more compute does not change it.

### 5b. Fix best-of-N's sampling before quoting its pass rates

The realized gate pass rates in `results/bestofn_phase4b` scatter 0.16--0.71 around the
0.25 target, far beyond the binomial spread for n=100. The cause is **not** a coarse
floor grid: `scripts/choose_cores.py` already solves for the exact Tanimoto quantile per
lead (`np.quantile`), and each floor reproduces 0.22--0.29 pass on the 2,000--4,000
probe samples it was fitted to -- verified lead by lead.

The cause is the draw. `scripts/bindingness_probe.py` collects its samples in rounds of
`--batch 500` with `random_seed=seed+rounds`, so 2,000 samples span four independent
generation batches. `scripts/best_of_n.py` calls `scaffold_decoration` with
`n_samples_per_trial=max(args.n, 50)`, which at the default `--n 100` returns everything
in the **first** round, so all 100 samples come from one batch under one seed.
Within-batch correlation then makes the realized rate a high-variance estimate of p.

Fix: have `best_of_n.py` draw across several seeds, as the probe does -- cap
`n_samples_per_trial` well below `--n` so the loop runs multiple rounds. Then re-report
the pass rates, and the dead-group figures can quote measured rather than target p.

This matters beyond tidiness: the entire justification for quantile floors is equal
tightness *in probability* across leads. That equality holds on the probe samples and
should be shown to hold at the operating point too.

### 6. GRPO implementation notes

Adopt published hyperparameters rather than discovering them: group size 4-8, learning
rate 1e-6 to 1e-5, KL beta around 0.02-0.1 (or adaptive with target near 1.0), clip
epsilon 0.2.

Run a one-lead steps-to-plateau pilot before fixing the candidate budget. 10,000 raw
candidates at group size 8 is only about 1,250 updates, which is on the low end for a
multi-term gated reward with a moving constraint. With compute available, prefer a
larger group size: the dead-group rate is `(1-p)^G`, so G is the cheapest lever on it
(`docs/01`, and the dead-group paragraph in the milestone).

### On external comparison, for the writeup

The defensible claim is **not** "nothing comparable exists." It is that a head-to-head
against RePO answers a different question. RePO (arXiv 2603.05900, ICLR 2026) uses
Qwen-2.5-3B Instruct on instruction-based molecule editing over TOMG-Bench and
MuMOInstruct, with similarity entering as an *additive continuous reward term* (its
Eq. 5), not a hard gate. Four things differ at once -- base model, task, oracle and
constraint mechanics -- so a system-vs-system result would confound them.

The specific reason the method is not schedulable in our sense: a continuous similarity
term never yields an all-zero group, so the dead-group quantity `(1-p)^G` has no
counterpart there. Converting it to a gate to apply our schedule would no longer be
their method.

RePO does report sparse RLVR feedback under similarity constraints (abstract), which is
the same *symptom*. Its mechanism is different -- a binary property reward -- and the
paper never discusses all-candidates-fail groups. Do not claim it corroborates the
dead-group analysis beyond the symptom.

## Cut list, in order

1. Phase 5 (docking). Nothing in Partial Results depends on it.
2. The ensemble, falling back to a single D-MPNN. Note it as remaining work.
3. Ten evaluation leads down to five. Halves phases 3 and 4.
4. Best-of-N from N=100 to N=30.

**Never cut phase 3.** Without it there is no assumption test, which is the one thing
the grading notes name.
