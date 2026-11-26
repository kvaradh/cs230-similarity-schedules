# Similarity Schedules for RL Lead Optimization

Does a molecular similarity constraint that **tightens during training** produce better
optimized drug leads than the same constraint held **fixed**?

Stanford CS230 (Deep Learning) final project, Fall 2026. Target: CDK2.

---

## The question

Lead optimization means improving a molecule you already have. That creates a tension:
improving it requires changing it, but every change moves away from the thing worth
optimizing. Generative models in this setting carry a similarity constraint to the
starting lead, and standard practice fixes that constraint for the entire training run.

This project schedules it instead: the floor starts low and rises over training, so the
policy explores freely early and is driven into genuine local optimization late. Both
the scheduled and fixed arms finish at the same floor, so the comparison is between
training paths, not endpoints.

Two mechanisms are claimed. Early freedom lets the policy learn what the reward responds
to before being confined. And because GRPO computes advantages within a sampled group, a
loose early floor keeps samples inside the gate and preserves reward variance, where a
tight floor can zero out an entire group and starve the update of signal.

## Architecture

Two networks with distinct jobs and one-directional information flow.

| | Input | Output | Role |
|---|---|---|---|
| **Surrogate** (Chemprop D-MPNN, 5-member ensemble) | molecular graph | predicted pActivity | reward model, frozen during RL |
| **Policy** (`safe-gpt`, 87M, LoRA r=16) | lead-derived core | decorated molecule | generator, trained with GRPO |

The policy generates, the surrogate scores, the policy updates. The surrogate is never
updated by the policy, which is what prevents the two from collapsing into mutual
agreement.

**Reward:** uncertainty-penalized predicted activity, QED, and synthetic accessibility,
each mapped to [0,1] and combined as a weighted geometric mean, gated by a hard Tanimoto
floor to the starting lead and by a structural-alert filter.

Two parts of that changed in response to measurements rather than by design. The
uncertainty term was `mean - λ·std`; calibration showed ensemble disagreement barely
predicts error, so it is now a flat penalty above a measured threshold. The alert gate
was added after the hackability check found the reward preferring Michael acceptors to
its own sampled median. Both are recorded in
[`docs/01-design-decisions.md`](docs/01-design-decisions.md).

## Evaluation

The surrogate cannot judge the result, since the policy spent the run optimizing against
it and may have learned its errors rather than real chemistry. Final judgment comes from
scorers held out of training entirely: Boltz-2 and physics-based docking.

The primary endpoint is **agreement-conditioned rank improvement**: among candidates
satisfying the final floor, the fraction per lead ranked better than the starting lead by
two mechanistically different independent scorers, with paired tests across leads and
bootstrap confidence intervals.

The floor is **not one shared number**. The bindingness probe found the usable window to
be lead-specific, so it is defined as a fixed quantile of the frozen policy's own
similarity distribution: the quantile is common across leads and arms, the numeric value
is not. A single common numeric floor is retained as a secondary robustness check.

Raw docking-score deltas are deliberately *not* the primary metric. Docking is poor at
rank-ordering within a congeneric series, which is exactly what a tight similarity floor
produces, and its run-to-run variation is comparable in magnitude to the effect being
measured. Building the headline on it would risk a result that cannot distinguish "the
schedule does not help" from "the instrument cannot see the difference." The reasoning is
recorded in [`docs/01-design-decisions.md`](docs/01-design-decisions.md).

## Experimental design

| Arm | Trains | Similarity floor | Isolates |
|---|---|---|---|
| best-of-N | no | fixed at final value | whether training helps at all |
| fixed-GRPO | yes | fixed at final value | matched control |
| curriculum-GRPO | yes | rises on schedule | the contribution |
| loosening-GRPO | yes | falls on schedule | whether tightening matters, or only movement (planned) |

Ten or more seeds, twenty to thirty held-out evaluation leads. Everything except the floor schedule is held
identical between the two GRPO arms.

## Results

_The GRPO loop is verified on one lead; the training arms have not been run, and the
held-out scorers are not built._ What has been measured:

- **Dataset.** 4,902 raw ChEMBL records to 2,041 unique IC50 compounds, scaffold-disjoint
  1,592 / 204 / 205, plus 30 near-lead analogs and 10 evaluation leads held out.
- **Surrogate.** 5-member D-MPNN ensemble, test RMSE 0.934 / Spearman 0.634
  (`results/surrogate_relead84347`). ECFP4 baselines are competitive and the random
  forest is in fact ahead on the test split (0.9011 / 0.6685); a paired bootstrap crosses
  zero on every comparison, so neither is significantly better. The ensemble is retained
  because the design needs a per-molecule uncertainty estimate, not because it won.
- **Uncertainty is weakly informative, and the penalty was withdrawn.**
  Spearman(ensemble std, |error|) is +0.210 (p=0.002) on the test split but +0.079
  (p=0.68) near-lead -- uninformative in the regime the reward operates in. The linear
  `mean - lambda*std` penalty was dropped for a flat penalty above the top uncertainty
  quintile, which the data does support: top-quintile error is 1.74x the mean of the
  lower four.
- **Bindingness probe (the assumption test).** 22 core configurations, 2,000 samples
  each. 5 of 22 put *every* sample below the floor, which would leave GRPO with no
  gradient at all; 3 of 22 never bind. A usable core needs fraction >= 0.69 and >= 2
  attachment points.
- **Reward hackability.** 20 hand-built implausible molecules were scored against the
  reward. Judged against the median reward of *gate-passing* samples -- the only
  non-degenerate criterion, since a floor calibrated to 25% pass makes the median over
  all samples structurally zero -- **3 of 8 eligible beat it before the gate and 0 of 5
  after**. All three survivors were Michael acceptors. The fix is a targeted electrophile
  filter rejecting 2.6% of sampled molecules, against 15.9% for the full Brenk catalog
  for the same exploit coverage.
- **best-of-N.** N=200 per lead across ten leads (`results/bestofn_final`): the
  no-training baseline the training arms are compared against. Gate pass rates land
  0.200-0.305, mean 0.2470 against a 0.25 target, confirming the per-lead floor
  calibration. 13 of 100 top-10 candidates beat their own lead, on 3 of 10 leads -- a
  deliberately hard baseline, because generated molecules carry higher ensemble
  disagreement than the held-out leads do, so the uncertainty penalty falls on candidates
  more often than on the lead they are measured against.
- **The GRPO loop runs.** Verified end to end on one lead with the real reward
  (`results/grpo_slice_84347`, 30 updates at G=8): 97.9% of completions decode to valid
  molecules, and reward scoring is 0.045% of wall time, so generation is the bottleneck.
  Core retention was 80% on unscreened prompts, which turned out to be deterministic in
  the SAFE encoding -- 9 of 12 encodings retain the core on every sample and 3 on none --
  so `scripts/screen_prompts.py` screens them on the frozen policy first.
- **Why the schedule should matter, as a number.** At the measured gate pass rates a
  group is dead -- every reward zero, every within-group advantage zero, no gradient --
  for **10.9% of updates at G=8** on average, and 16.8% for the hardest lead. Group size
  is the cheapest lever on it: 32.5% at G=4, 1.3% at G=16. A fixed tight floor pays that
  tax for the whole run; a schedule that starts loose does not.

## Repository layout

```
configs/          YAML run configs. All parameters live here.
data/raw/         Downloaded ChEMBL dumps (gitignored).
data/processed/   Curated, split datasets (gitignored).
src/data/         Curation, standardization, scaffold splitting.
src/surrogate/    D-MPNN training and inference.
src/policy/       safe-gpt loading, SAFE decoration, sampling.
src/reward/       Reward components and composition.
src/eval/         Docking, Boltz-2, metrics.
scripts/          Entry points.
results/<run_id>/ Outputs, each with a copy of the config that produced it.
docs/             Project context and design reasoning.
```

## Reproducing

```bash
pip install -r requirements.txt          # or: uv pip install -r requirements.txt

# data, leads, cores
python scripts/prepare_data.py
python scripts/select_leads.py                                   # lead shortlist
python scripts/bindingness_probe.py --leads configs/evaluation_leads.txt
python scripts/choose_cores.py results/probe_phase3 results/probe_phase3b \
    results/probe_211514_recore results/probe_refloor results/probe_84347

# frozen reward model
python scripts/train_surrogate.py --run-id surrogate_relead84347

# reward weights, derived from the component distributions
python scripts/derive_weights.py --bestofn results/bestofn_relead84347

# the no-training arm
python scripts/best_of_n.py --n 200 --gen-batch 25 \
    --surrogate-run surrogate_relead84347 --run-id bestofn_final

# GRPO: screen prompts once on the frozen policy, then run the arms
python scripts/screen_prompts.py
python scripts/grpo_slice.py --lead CHEMBL84347 --updates 30   # vertical slice
python scripts/run_arm.py --arm curriculum --lead CHEMBL84347 --seed 0
python scripts/verify_arms.py results/arm_*                    # arms differ only in schedule
```

`choose_cores.py` must be given exactly the probe runs listed in
`configs/cores.yaml` `_provenance.runs`, or the committed per-lead floors can shift.
`best_of_n.py` needs `--gen-batch` below `--n` so the draw spans several seeds.

Every run writes to `results/<run_id>/` together with a copy of its config. Seeds are
config fields and are fixed.

## Design documentation

- [`docs/00-project-overview.md`](docs/00-project-overview.md) — why each component is
  what it is
- [`docs/01-design-decisions.md`](docs/01-design-decisions.md) — what changed from the
  original proposal and the evidence behind each change
- [`docs/02-build-plan.md`](docs/02-build-plan.md) — phase plan
- [`docs/03-open-questions.md`](docs/03-open-questions.md) — decisions still open, and
  verification items

## Data

CDK2 bioactivity from [ChEMBL](https://www.ebi.ac.uk/chembl/) (target `CHEMBL301`,
CC BY-SA 3.0). BindingDB was in the original plan but is **not** used: ChEMBL alone
supplied 2,041 curated IC50 compounds, and adding a second source would have meant
reconciling two curation conventions for no clear gain. IC50 and Ki are kept as separate
endpoints rather than pooled. Splits are Bemis-Murcko scaffold-disjoint,
so reported error measures generalization to unfamiliar chemistry.

## Built on

[Chemprop](https://github.com/chemprop/chemprop) ·
[SAFE](https://github.com/datamol-io/safe) ·
[RDKit](https://www.rdkit.org/) ·
[TRL](https://github.com/huggingface/trl) ·
[Boltz](https://github.com/jwohlwend/boltz)

## Author

Kavin Varadharajulu
