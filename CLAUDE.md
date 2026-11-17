# CS230: Similarity Schedules for RL Lead Optimization

## What this is

A Stanford CS230 final project testing whether a molecular similarity constraint that
**tightens during RL training** produces better optimized leads than the same constraint
held **fixed**.

Target protein: CDK2. Solo project. Milestone due Nov 10 2026, final report Dec 4,
poster Dec 9. Compute: substantial, through. The project was originally scoped to
one AWS g5.2xlarge (single 24GB A10G); that is no longer the binding constraint, so do
not shrink seed counts, lead counts, arms or oracle coverage to fit it. Docking and
Boltz-2 still stay out of the reward loop -- that is a latency argument, not a memory
one.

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

A **second gate** rejects targeted electrophile SMARTS. It was added after best-of-N
showed the reward was exploitable by Michael acceptors, and it is not a scored
component. Only the similarity threshold moves, and only in the curriculum arm.

## Experimental arms

| Arm | Trains? | Similarity floor | Isolates |
|---|---|---|---|
| best-of-N | No (frozen model) | Fixed at final value | Whether training helps at all |
| fixed-GRPO | Yes | Fixed at final value | Baseline |
| curriculum-GRPO | Yes | Rises on schedule | **The contribution** |
| loosening-GRPO | Yes | Falls on schedule | Whether *tightening* matters, or only movement (planned) |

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

The Nov 10 milestone is submitted. Phases 1 to 4 are done (data, surrogate, feasibility
probe, reward + best-of-N). **Next is the GRPO training loop**, then the arms and oracle
evaluation. **`docs/04-endgame-plan.md` is the operative plan**, dated and scoped to
the Dec 4 deadline; it supersedes the "After the milestone" section of `docs/02` wherever
they compete for time.

## Do not

- **Do not change the ten evaluation leads or the committed cores without asking.**
  They are settled in `configs/evaluation_leads.txt` and `configs/cores.yaml`, and they
  determine whether the experiment is viable at all. Replacing the disqualified lead is
  the one expected change.
- **Do not pool IC50 and Ki.** Separate endpoints.
- **Do not use a random train/test split.** Scaffold-disjoint only.
- **Do not add reward components** beyond the four above and the structural-alert gate.
  An anti-target (CDK1) term in particular is deliberately excluded from the reward and
  belongs in evaluation only.
- **Do not put docking or Boltz-2 inside the reward loop.** Minutes per complex against
  tens of thousands of reward calls. Offline evaluation only.
- **Do not write a large pipeline before running a vertical slice.**

## Ask before

- Changing the target, the molecular representation, or either model choice
- Adding dependencies not in `requirements.txt`
- Any design change not already written down in `docs/`

## Status note (handover)

Updated 2026-11-10, after the milestone was submitted.

What exists and works: `scripts/prepare_data.py`, `select_leads.py`,
`train_surrogate.py`, `bindingness_probe.py`, `choose_cores.py`, `best_of_n.py`,
`test_reward_fix.py`, `figure_phase3.py`, `combine_probe.py`, `emit_tables.py`.
`src/reward/` and `src/policy/decompose.py` are implemented. `src/eval/` is still empty,
and there is no GRPO loop.

Settled, with reasoning in the docs: the ten evaluation leads and individual holdout
(open question 1), one core per lead in `configs/cores.yaml` (question 2), and a
quantile-matched rather than shared-numeric floor (question 3, and `docs/01` change 4).

Five things a future session must not re-derive from scratch:

- **The surrogate is not reproducible.** Identical config and seeds move test RMSE by up
  to 0.04 and can flip the sign of the near-lead calibration statistic. Treat sub-0.05
  RMSE differences as noise.
- **The probe leaks memory across configurations** (about 6.8 GB after a few) on a 16 GB
  machine. Run one process per lead.
- **CHEMBL211514 is disqualified** by the adopted structural-alert gate and must be
  replaced from `configs/evaluation_leads_backups.txt` before any arm trains.
- **The floors in `configs/cores.yaml` are correct and verified.** Each reproduces
  0.22-0.29 pass on the 2,000-4,000 probe samples it was fitted to. The 0.16-0.71
  scatter seen in `results/bestofn_phase4b` is not a calibration fault: `best_of_n.py`
  passes `n_samples_per_trial=max(args.n, 50)`, so at `--n 100` the first round returns
  everything and all 100 samples come from one generation batch under one seed, where
  the probe spans four. Cap `n_samples_per_trial` below `--n` before quoting pass rates.
- **Probe frames must be deduped on `core_smiles`, not `core_label`.** A core re-probed
  in a later run gets a new label for the same physical core, so label-based dedup
  counted five cores twice and reported 27 configurations where there are 22. Fixed in
  `figure_phase3`, `emit_tables`, `choose_cores` and `combine_probe`; do not reintroduce.

## Writeup

`writeup/` holds exactly the Overleaf inputs: `main.tex`, `neurips_2026.sty`,
`references.bib`, `phase3_bindingness.pdf`. The submitted PDF is
`ProjectMilestoneKavin.pdf` (gitignored). Compile locally with `tectonic -X compile
main.tex`; the page count is a hard limit and only a real compile settles it.

The milestone figure is generated with `--compact --only-a`, which sizes it for the
column so its labels are legible at print size and drops panel B. Without `--compact`
the same PDF is scaled to about a third and its text renders at 2-4pt.
