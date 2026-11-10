# CS230: Similarity Schedules for RL Lead Optimization

## What this is

A Stanford CS230 final project testing whether a molecular similarity constraint that
**tightens during RL training** produces better optimized leads than the same constraint
held **fixed**.

Target protein: CDK2. Solo project. Milestone due Nov 10 2026, final report Dec 4,
poster Dec 9. Compute: one AWS g5.2xlarge (single 24GB A10G).

## The hypothesis, in one sentence

A hard Tanimoto floor to the starting lead that rises on a schedule during GRPO produces
better molecules than the same floor held fixed, judged by independent scorers the policy
never optimized against.

## The two models (do not confuse them)

**Surrogate** — Chemprop D-MPNN, 5-member ensemble. Input: molecular graph. Output:
predicted pActivity. Trained once on curated CDK2 data, then **frozen forever**. This is
the reward model. It never generates anything.

**Policy** — `datamol-io/safe-gpt` (87M params, GPT-2 style), LoRA rank 16, fine-tuned
with GRPO. Input: a lead-derived core with attachment points. Output: a decorated
molecule. This is the generator.

Information flows one direction: policy generates, surrogate scores, policy updates.
The surrogate is never updated by anything the policy does.

## Reward

Four components. Each transformed to [0,1] before combination, combined as a **weighted
geometric mean** (not arithmetic — geometric prevents one great component from masking a
terrible one).

1. Predicted activity: ensemble `mean - lambda * std` (uncertainty-penalized)
2. QED (drug-likeness)
3. Synthetic accessibility (inverted and clamped)
4. Tanimoto similarity to the starting lead — **a hard gate, not a weighted term**

Only the gate's threshold moves, and only in the curriculum arm.

## Experimental arms

| Arm | Trains? | Similarity floor | Isolates |
|---|---|---|---|
| best-of-N | No (frozen model) | Fixed at final value | Whether training helps at all |
| fixed-GRPO | Yes | Fixed at final value | Baseline |
| curriculum-GRPO | Yes | Rises on schedule | **The contribution** |

Everything except the floor schedule must be identical between `fixed-GRPO` and
`curriculum-GRPO`. That difference is the entire claim.

## Evaluation

The surrogate **cannot** judge the result — the policy spent the run optimizing against
it. Final judgment comes from scorers held out of training entirely: Boltz-2 and docking
(smina). Primary endpoint is agreement-conditioned rank improvement, not raw score deltas.
See `docs/01-design-decisions.md`.

## Layout

```
configs/          YAML run configs. All parameters live here.
data/raw/         Downloaded ChEMBL / BindingDB dumps. Never edited.
data/processed/   Curated, split datasets.
src/data/         Curation, standardization, scaffold splitting.
src/surrogate/    D-MPNN training and inference.
src/policy/       safe-gpt loading, SAFE decoration, sampling.
src/reward/       Reward components and composition.
src/eval/         Docking, Boltz-2, metrics.
scripts/          Entry points. Thin — logic lives in src/.
results/<run_id>/ Outputs + a copy of the config that produced them.
docs/             Project context. Read these before planning.
notebooks/        Exploration only. Nothing load-bearing.
```

## Conventions

- Every run parameter lives in a YAML config under `configs/`. No hardcoded constants.
- Every seed is a config field, fixed and recorded.
- Every result is written to `results/<run_id>/` **with a copy of its config**. Numbers
  go into two writeups; "which settings produced this" must never be ambiguous.
- Molecules are standardized once, in `src/data/`, never ad hoc downstream.
- Prefer a vertical slice over a complete pipeline: one lead, 100 samples, one number,
  end to end, before widening anything.

## Current phase

Phases 1 to 3 (data, surrogate, bindingness probe). See `docs/02-build-plan.md`.

## Do not

- **Do not build the GRPO training loop yet.** It is phase 4+ and is not needed for the
  Nov 10 milestone.
- **Do not choose the ten evaluation leads or define core/attachment-point
  decompositions without asking.** These determine whether the experiment is viable at
  all. See `docs/03-open-questions.md`.
- **Do not pool IC50 and Ki.** Separate endpoints.
- **Do not use a random train/test split.** Scaffold-disjoint only.
- **Do not add reward components** beyond the four above. An anti-target (CDK1) term in
  particular is deliberately excluded from the reward and belongs in evaluation only.
- **Do not put docking or Boltz-2 inside the reward loop.** Minutes per complex against
  tens of thousands of reward calls. Offline evaluation only.
- **Do not write a large pipeline before running a vertical slice.**

## Ask before

- Changing the target, the molecular representation, or either model choice
- Adding dependencies not in `requirements.txt`
- Any design change not already written down in `docs/`

## Status note (handover)

`src/data/{fetch,curate,split}.py` were drafted outside this machine and have
**never been executed**. They parse, nothing more. Treat them as a starting
draft: read them, fix what is wrong, and verify against real ChEMBL output
rather than trusting them. There is no `scripts/prepare_data.py` yet.
