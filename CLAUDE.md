# CS230: Similarity Schedules for RL Lead Optimization

## What this is

A Stanford CS230 final project testing whether a molecular similarity constraint that
**tightens during RL training** produces better optimized leads than the same constraint
held **fixed**.

Target protein: CDK2. Solo project. Milestone due Nov 10 2026, final report Dec 4,
poster Dec 9. Compute: substantial, on a Slurm cluster. The project was originally scoped to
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

1. Predicted activity: ensemble mean, with a **flat penalty above an uncertainty
   threshold** (0.3400, the measured lower edge of the top quintile). The linear
   `mean - lambda * std` form was the original design and was **withdrawn**: the
   calibration does not support it, so lambda is 0. See `configs/reward.yaml`.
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
| loosening-GRPO | Yes | Falls on schedule | Whether *tightening* matters, or only movement |

Everything except the floor schedule must be identical between `fixed-GRPO` and
`curriculum-GRPO`. That difference is the entire claim.

## Evaluation

The surrogate **cannot** judge the result — the policy spent the run optimizing against
it. Final judgment comes from scorers held out of training entirely: Boltz-2 and docking
(**AutoDock Vina**, not smina -- smina is not installable without a source build).
The primary endpoint is **per-lead mean rank change** under Boltz-2, revised
2026-11-27 before any arm ran; the agreement-conditioned fraction is confirmatory
only, and is reported as compromised because **Vina failed its validation gate**.
See `docs/01-design-decisions.md`.

## Layout

```
configs/          YAML run configs. All parameters live here.
data/raw/         Downloaded ChEMBL dumps. Never edited. (BindingDB was in the
                  original plan and is NOT used -- one endpoint, one source.)
data/processed/   Curated, split datasets.
src/data/         Curation, standardization, scaffold splitting.
src/surrogate/    D-MPNN training and inference.
src/policy/       safe-gpt loading, SAFE decoration, sampling.
src/reward/       Reward components and composition.
src/eval/         Docking, Boltz-2, metrics.
scripts/          Entry points. Thin — logic lives in src/.
slurm/            Cluster submission scripts (the cluster's `gpu` partition).
results/<run_id>/ Outputs + a copy of the config that produced them.
docs/             Project context. Read these before planning.
notebooks/        Exploration only. Nothing load-bearing.
writeup/          Overleaf inputs for the report (see the Writeup section).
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

Updated 2026-11-29. **All compute is finished and the cluster is released.** The Nov 10
milestone is submitted, phases 0 to 4 are done, the chemistry audit's fixes are in, the
800-run array completed, both oracles were put through the same validation gate (Boltz-2
passed, Vina failed), and every endpoint, contrast and baseline run has landed.

**The result is a directional null.** The primary -- per-lead mean rank change under
Boltz-2, curriculum-linear against fixed@p0.25 -- is **+0.0133**, CI [-0.0001, +0.0269],
p 0.131, favouring the curriculum on 6 of 10 leads. 45.8% of the paired test's variance
is seed noise; 24 leads would be needed for 80% power, and more leads are *blocked*
because every molecule meeting the lead criteria sits in the surrogate's training split.
The project's only significant findings are in training diagnostics (dead groups 8.57x
rarer than under a tight fixed floor, p 0.0020, 10/10 leads) and in the baseline contrast.

**The Graph-GA control is the sharpest result, and it bounds the claim.** Graph-GA
optimizes the same reward and beats every arm on it (-0.1772, p 0.0020, 0/10 leads;
unchanged when subsampled to the arms' molecule count). But its best molecules abandon
the committed core in **92 of 100 cells** where the arms retain it in 100 of 100, at
*matched* Tanimoto to the lead -- so **a Tanimoto floor does not enforce scaffold
retention**, and part of the gap is search space rather than optimizer. See
`scripts/graphga_contrast.py` and `results/graphga_contrast/`.

What remains before the Dec 4 report is **writing, not computing**: Kavin's review pass
on `writeup/final.tex`, whose two remaining open judgement calls are how hard to push
the Boltz-2 leakage limitation and how to present a null primary.

**The abstract framing is now settled (2026-12-03): the abstract leads with the
schedule and the null**, which is where it already led, so nothing changes in the file.
The alternative considered and rejected was leading with the Graph-GA contrast and the
Tanimoto-floor finding. Kavin's reason: the schedule is the question the project asked,
and leading with the baseline contrast would make the paper an account of someone
else's optimizer. The Graph-GA result keeps its weight where it belongs -- in Results
and in the limitation it imposes on the claim -- rather than becoming the headline. Do
not reopen this; the deferral recorded on 2026-11-29 is closed.

The report also has requirements that arrived late, on 2026-12-03, from the official
CS230 template (`neurips_2026.sty` is byte-identical to ours and the preamble already
matches, so only structure is at issue). Five required sections were missing: **Related
work**, **Dataset**, **Conclusion, Future Work and Code** (which must carry the GitHub
link), **Contributions** and **AI Disclosure**. The last two do not count against the
five pages; the first three do, in a body that already ended on page 5. Contributions is
a single-author statement -- Kavin worked solo, with no collaborators and no advisors
(confirmed 2026-12-03). Nothing identifying the compute provider goes in the writeup,
for the same reason it stays out of the rest of this repository.

The primary endpoint is **settled but was revised**: as of 2026-11-27, *before any arm
run*, it is **per-lead mean rank change** -- the exact wording already pre-registered in
`docs/01` as a secondary -- with the agreement-conditioned fraction demoted to
confirmatory. The reason is in `docs/01` change 1: Vina scores every candidate while
Boltz covers only the top-k, and five of the ten leads already saturate at 25/25 in
best-of-N, so a top-k counter cannot separate the arms on half the leads.

**`docs/04-endgame-plan.md` is the operative plan**, dated and scoped to the Dec 4
deadline; its "Phase 0 results" section records what the unblocking work measured, and it
supersedes the "After the milestone" section of `docs/02` wherever they compete for
time.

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

Updated 2026-11-25, after Phase 0 and the GRPO vertical slice.

What exists and works: `scripts/prepare_data.py`, `select_leads.py`,
`train_surrogate.py`, `bindingness_probe.py`, `choose_cores.py`, `best_of_n.py`,
`test_reward_fix.py`, `figure_phase3.py`, `combine_probe.py`, `emit_tables.py`,
`derive_weights.py`, `grpo_slice.py`, `run_arm.py`, `verify_arms.py`.

**The evaluation chain**, in the order it runs:
`sample_candidates.py` (adapter -> scored candidates; verified end to end on a
trained run) -> `score_candidates.py` (oracle scores; sharded, resumable,
deduplicated on canonical SMILES) -> `compute_endpoint.py` (the pre-registered
primary and confirmatory endpoints; tested against synthetic data with a known
answer). Supporting: `redock_control.py`, `vina_gate.py`, `boltz_replicates.py`.

Measured on the first trained arm, with `sample_candidates.py --n 40`: the gate
pass rate rises **3/40 (initial) -> 4/40 (middle) -> 16/40 (final)** and the
Tanimoto range rises 0.312-0.581 -> 0.378-0.707, at one shared evaluation floor
of 0.5303. Training moves the quantity it is supposed to move. One run, one
lead, 40 draws -- it is a pipeline check, not a result.

Oracle budget, from measured costs (Vina ~47 s at exhaustiveness 32 on 16
cores; Boltz ~23 s on an L40S; 16,802 idle cores in the `cpu` partition):
Vina over **every** eval-filter survivor is affordable, so docs/01's coverage
is honoured as written. **Superseded 2026-11-27 by docs/01 change 7**: that
budget was costed against sampled ROWS, but scoring is deduplicated on
canonical SMILES, and mode collapse makes the two differ by a factor of 61 --
147,347 survivor rows over the first 151 runs collapse to 2,417 distinct
molecules. Boltz therefore scores **every** eval-filter survivor, across all
three checkpoints, plus best-of-N: ~7,000-10,000 complexes, 41-58 GPU-hours,
5-7 hours on the 8 GPUs the cap allows. Full coverage is cheaper than the
subset it replaced. The superseded pooled random-25 endpoint is still computed
and reported as a robustness check, which is a condition of the change. `src/reward/`,
`src/policy/decompose.py`, `src/policy/grpo.py` and `src/policy/schedules.py` are
implemented, and `slurm/run_arms.sbatch` submits the **800-run** array (8 configurations
x 10 seeds x 10 leads).
**`run_arm.py` runs end to end on GPU** -- 0.467 s/update, ~9.7 min per 1,250-update
run, valid_frac 0.9964, core_frac 0.994, dead_group_frac 0.0064.
**`src/eval/` is built**: `receptor.py` (1OIR fetch/split/box/RMSD, ALA relabelling),
`poses.py` (PDBQT -> RDKit with template bond orders), `protonate.py` (pH 7.4),
`dock.py` (reusable Vina with maps cached per box). Both oracles are validated --
Boltz-2 Spearman -0.4380 p=0.0047 on 40 held-out molecules, and the 1OIR redocking
control at median core RMSD 0.24 A. `scripts/vina_gate.py` puts Vina through the same
gate as Boltz.

Current artifacts (the `_notautomer`/`final2` chain -- everything earlier predates the
tautomer-curation fix and the two core stereo corrections, so do not quote it): surrogate
`results/surrogate_notautomer`, best-of-N `results/bestofn_final2`, weights
`results/weights_final2`, slice `results/grpo_slice_84347`, receptor
`src/eval/assets/1oir.pdb`. **`results/bestofn_final` has different `cores.yaml` from the
repo** and is superseded; it is the single most likely stale citation.

Settled, with reasoning in the docs: the ten evaluation leads and individual holdout
(open question 1), one core per lead in `configs/cores.yaml` (question 2), and a
quantile-matched rather than shared-numeric floor (question 3, and `docs/01` change 4).

Things a future session must not re-derive from scratch:

- **The surrogate is not reproducible.** Identical config and seeds move test RMSE by up
  to 0.04 and can flip the sign of the near-lead calibration statistic. Treat sub-0.05
  RMSE differences as noise.
- **The probe leaks memory across configurations** (about 6.8 GB after a few) on a 16 GB
  machine. Run one process per lead.
- **The tokenizer must not append its EOS token to a GRPO prompt.** This is the one that
  will waste days if rediscovered the hard way, because it fails silently. `safe`'s
  tokenizer appends `[SEP]`, and with it present generation yields **0/16** decodable
  molecules; without it, 16/16. TRL tokenizes plain-text prompts with
  `add_special_tokens` at its default, so it *would* append it, every reward would be
  zero, every advantage zero, and the run would report a healthy loss and KL while
  learning nothing. `src/policy/grpo.py: load_policy()` strips the tokenizer's
  post-processor and asserts the prompt is clean. **Always load the policy through it.**
- **A vertical slice's reward must be the real reward.** A length-based stand-in trained
  happily through the bug above. And note *valid* is not *core-retaining*: a decoration
  can decode to a disconnected molecule RDKit parses fine, so check `HasSubstructMatch`.
- **The reward is not the bottleneck; generation is.** Measured in the slice, reward
  scoring (5-member ensemble + RDKit) is **0.045% of wall time** against ~60 s/update on
  CPU. Do not optimize the reward. Do get on a GPU: at 60 s/update, 1,250 updates is ~21
  hours for ONE run, and Phase 2 wants 90.
- **CHEMBL211514 was disqualified and is now replaced by CHEMBL84347** (2026-11-25).
  Do not re-derive this: every one of the 22 backups sat in the surrogate's `train`
  split, so the swap forced a surrogate retrain to keep `held_out_from_surrogate: true`
  honest. The retrain moved nothing qualitatively; see `docs/04` Phase 0 results.
- **The floors in `configs/cores.yaml` are correct, and this is now measured.** With
  multi-seed sampling at N=2000/lead the ten leads realize pass rates of
  **0.1315-0.3600, mean 0.2690** against a 0.25 target (`results/bestofn_final2`, the
  committed baseline). The old 0.16-0.71 scatter was the single-seed draw,
  exactly as predicted, and no floor was changed to fix it. `best_of_n.py` now takes
  `--gen-batch` (default `--n // 4`); keep it below `--n` or the loop draws one seed.
- **Reward weights are `(3.25, 1, 2.0)`, derived not guessed, and they are a FIXED
  POINT**: derived from `bestofn_final2`, which itself ran at those weights, the
  derivation re-recommends exactly `(3.25, 1, 2.0)`, and two independent derivations
  (5,295 and 5,379 gate-passing molecules) agree to three decimals. The uncertainty
  threshold is `0.3400`, the measured lower edge of the top quintile on
  `surrogate_notautomer`. The derivation is
  fragile in a specific way: `sd(log x)` is dominated by whichever molecule sits nearest
  zero, and a **single** zero-component molecule once tripled the apparent activity
  spread and inverted the answer. `scripts/derive_weights.py` uses a robust spread over
  molecules with all components > 0. Re-derive whenever the surrogate changes.
- **The oracle scores `std_smiles`, not `smiles`, and this is not a preference.**
  The reward standardizes every molecule before scoring, and the Tanimoto gate acts on
  the standardized parent, so `passes_eval_filter` is a property of that parent. Sending
  the raw decode asked Boltz about a different species for 8.63% of survivor rows --
  salts, solvates and charge variants -- and Boltz refuses a multi-component ligand
  outright, so ~6.6% of molecules came back unscored at an uneven rate across arms
  (8.2-9.2% for the trained arms, 14.9% for best-of-N). It also counted one parent as
  two molecules when it appeared as both a free base and a salt: 10,415 raw survivors
  are 9,370 real ones. See `docs/04`.
  **The key is one CONCEPT but two implementations**, and that is not yet fixed:
  `score_candidates.py: mol_key()` and `compute_endpoint.py: oracle_key()` share no
  code, and their null handling is opposite -- `canonical()` returns `None` so the row
  is dropped, `canonical_or_raw()` returns the raw string so the row is kept, which
  would count an unparseable molecule as *missing* rather than *absent*. Measured
  2026-11-28 over 15,879 sampled candidate rows: **0 unparseable in either column**, so
  the divergence does not fire on this data and no reported number depends on it. It is
  recorded because the raw-vs-standardized key error was the same class of bug, and
  because unifying it mid-run -- while the endpoint is computing off these very
  functions -- would risk more than it fixes. Unify after the endpoint lands: one
  function, with drop-vs-fallback as an explicit argument.
- **Never point a Boltz re-run at an existing `--out-dir`.** The prediction cache is
  keyed by a per-shard `m000123` index and `boltz.run` omits `--override`, so a re-run
  whose molecule list differs will match its own index against the earlier run's
  prediction for a different molecule and record a confident score for the wrong
  structure.
- **`canonical_tautomer` was a dead config flag, and it lies in five run
  configs.** No code has ever read it. It survived the chemistry audit that
  removed tautomer canonicalization from `src/data/curate.py`, and because every
  run copies `configs/data.yaml` into its results directory as the record of
  what produced it, `data_phase1`, `data_relead_84347`, `surrogate_phase2`,
  `surrogate_relead84347` and `data_notautomer` all assert
  `canonical_tautomer: true` -- the opposite of what ran, in a chain named
  `_notautomer`. Deleted from the live config (not set to `false`, which would
  imply a switch that exists); the historical copies are left alone and the
  correction is in `results/data_notautomer/summary.md`. Do not "restore" it.
- **Probe frames must be deduped on `core_smiles`, not `core_label`.** A core re-probed
  in a later run gets a new label for the same physical core, so label-based dedup
  counted five cores twice and reported 27 configurations where there are 22. Fixed in
  `figure_phase3`, `emit_tables`, `choose_cores` and `combine_probe`; do not reintroduce.

## Writeup

`writeup/` holds the Overleaf inputs: `main.tex` (the **submitted milestone**, left
untouched as the record of what was handed in), `final.tex` (the **Dec 4 report**),
`numbers.tex` (**generated** -- see below), `neurips_2026.sty`, `references.bib`,
`phase3_bindingness.pdf`. The submitted milestone PDF is `ProjectMilestoneKavin.pdf`
(gitignored). Compile locally with `tectonic -X compile final.tex`; the page count is a
hard limit and only a real compile settles it. `final.tex` is **5 pages with the Results
section still empty**, against the milestone's 5.

**Do not type a number into the writeup by hand.** `scripts/emit_numbers.py` generates
`writeup/numbers.tex` from the artifacts on disk -- every scalar as a LaTeX macro, each
with its source run named in a comment beside it -- and `final.tex` cites those macros.
This exists because the milestone quotes the surrogate at RMSE 0.942 / Spearman 0.616,
which three upstream changes (the lead swap, the tautomer-curation fix, the reward-weight
re-derivation) had replaced with 0.9305 / 0.6330. Every one of those numbers was correct
when typed. Regenerate after any artifact changes:

```
python scripts/emit_numbers.py     # -> writeup/numbers.tex
python scripts/emit_tables.py      # -> writeup/tables_refloor.tex
```

A macro the report cites but no artifact provides yet is emitted as a visible
`\textbf{??}` placeholder, so an in-progress report still compiles and the page count
can be checked. `emit_numbers.py` also refuses to guess: achieved variance shares
come from `weight_shares.json`'s `recommended_achieves`, and only after
cross-checking that the derivation's `recommended_weights` still equals
`configs/reward.yaml`. The committed weights achieve **61.5 / 24.8 / 13.7 %** against
the 60/25/15 target. If config and derivation ever drift apart the macros are omitted
and the drift is printed.

The milestone figure is generated with `--compact --only-a`, which sizes it for the
column so its labels are legible at print size and drops panel B. Without `--compact`
the same PDF is scaled to about a third and its text renders at 2-4pt.
