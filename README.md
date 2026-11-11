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

_GRPO not yet run; the training arms are remaining work._ What has been measured:

- **Dataset.** 4,902 raw ChEMBL records to 2,041 unique IC50 compounds, scaffold-disjoint
  1,592 / 204 / 205, plus 30 near-lead analogs and 10 evaluation leads held out.
- **Surrogate.** 5-member D-MPNN ensemble, test RMSE 0.942 / Spearman 0.616. ECFP4
  baselines are competitive: a paired bootstrap of random forest against the ensemble
  crosses zero on every comparison, so neither is significantly better.
- **Bindingness probe (the assumption test).** 22 core configurations, 2,000 samples
  each. 5 of 22 put *every* sample below the floor, which would leave GRPO with no
  gradient at all; 3 of 22 never bind. A usable core needs fraction >= 0.69 and >= 2
  attachment points.
- **Reward hackability.** 4 of 20 hand-built implausible molecules beat their lead's
  sampled median, 3 of them Michael acceptors. Fixed with a targeted electrophile gate
  at 2.6% collateral, against 15.9% for the full Brenk catalog.
- **best-of-N.** Run at N=100 over ten leads, the first arm and the no-training baseline.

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
pip install -r requirements.txt

python scripts/prepare_data.py     --config configs/data.yaml
python scripts/select_leads.py                                  # lead shortlist
python scripts/train_surrogate.py  --config configs/surrogate.yaml
python scripts/bindingness_probe.py --leads configs/evaluation_leads.txt
python scripts/choose_cores.py results/probe_phase3             # commit cores
python scripts/best_of_n.py --n 100                             # arm 1
```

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
