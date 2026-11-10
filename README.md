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

**Reward:** uncertainty-penalized predicted activity (`mean - λ·std` across the
ensemble), QED, and synthetic accessibility, each mapped to [0,1] and combined as a
weighted geometric mean, gated by a hard Tanimoto floor to the starting lead.

## Evaluation

The surrogate cannot judge the result, since the policy spent the run optimizing against
it and may have learned its errors rather than real chemistry. Final judgment comes from
scorers held out of training entirely: Boltz-2 and physics-based docking.

The primary endpoint is **agreement-conditioned rank improvement**: among candidates
satisfying the common final floor, the fraction per lead ranked better than the starting
lead by two mechanistically different independent scorers, with paired tests across leads
and bootstrap confidence intervals.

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

Three seeds, ten held-out evaluation leads. Everything except the floor schedule is held
identical between the two GRPO arms.

## Results

_In progress._

## Repository layout

```
configs/          YAML run configs. All parameters live here.
data/raw/         Downloaded ChEMBL / BindingDB dumps (gitignored).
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

python scripts/prepare_data.py   --config configs/data.yaml
python scripts/train_surrogate.py --config configs/surrogate.yaml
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
CC BY-SA 3.0) and [BindingDB](https://www.bindingdb.org/) (CC BY 3.0). IC50 and Ki are
kept as separate endpoints rather than pooled. Splits are Bemis-Murcko scaffold-disjoint,
so reported error measures generalization to unfamiliar chemistry.

## Built on

[Chemprop](https://github.com/chemprop/chemprop) ·
[SAFE](https://github.com/datamol-io/safe) ·
[RDKit](https://www.rdkit.org/) ·
[TRL](https://github.com/huggingface/trl) ·
[Boltz](https://github.com/jwohlwend/boltz)

## Author

Kavin Varadharajulu
