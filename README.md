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
to before being confined. And because GRPO (Group Relative Policy Optimization) computes advantages within a sampled group, a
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
scorers held out of training entirely.

**Only one of the two held-out scorers earned that role.** Both were put through the same
pre-registered gate — rank 40 held-out molecules of known activity, require a negative
Spearman, since more negative means tighter binding. Boltz-2 passed at ρ = −0.4380
(p = 0.0047). **AutoDock Vina failed**: ρ = +0.0702 (p = 0.667) in the tight box and
+0.1221 (p = 0.453) in the wide one — the wrong sign, nowhere near significance, and it
survives to the partial correlation. What Vina does track is *size*: ρ(heavy atoms, Vina
score) = −0.4079 (p = 0.0090). So Boltz-2 carries the primary claim alone, and Vina is
kept for pose generation and as a size-confound detector rather than as an independent
judge. The agreement-conditioned endpoint is therefore reported as compromised, not as
corroboration (`docs/01-design-decisions.md`, change 6).

The primary endpoint is **per-lead mean rank change** relative to the starting lead,
computed separately per scorer, with paired tests across leads and bootstrap confidence
intervals. The **agreement-conditioned fraction** -- the share per lead ranked above the
lead by both Boltz-2 and docking -- is retained as the confirmatory endpoint. Both were
pre-registered; the primary was revised to the mean-rank form on 2026-11-27, *before any
arm had run*, because five of the ten leads already saturate a top-k counter at 25/25 in
best-of-N, so such a counter cannot separate the arms on half the leads
(`docs/01-design-decisions.md`, change 1).

The floor is **not one shared number**. The bindingness probe -- which measures what fraction
of a core's samples clear the floor at all (`scripts/bindingness_probe.py`) -- found the
usable window to be lead-specific, so it is defined as a fixed quantile of the frozen policy's own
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
| loosening-GRPO | yes | falls on schedule | whether tightening matters, or only movement |
| Graph-GA | n/a (not RL) | fixed at final value | whether any of this beats a genetic algorithm |

Graph-GA is an external, non-RL control: the graph crossover and seven-operator mutation
set of Jensen (2019), which GuacaMol uses as its baseline, through `mol_ga` with the
operators unmodified -- a hand-rolled GA that underperforms is indistinguishable from
evidence that GRPO wins. It optimizes the same reward at the same per-lead floor. Budget
matching is the whole claim there and the two conventions disagree: GRPO pays for every
sampled completion whether or not it has produced that molecule before, while `mol_ga`
caches and pays only for distinct molecules. We match on the distinct count, the more
generous reading for the baseline, and report both -- over its 100 runs Graph-GA spends a
median 19,678 distinct evaluations of 20,000 while *proposing* a median 62,065, i.e.
2.2-6.2x GRPO's budget. It is at least as well resourced under either convention.

Ten seeds x ten held-out evaluation leads x eight configurations (two fixed floors,
three curriculum shapes, three loosening shapes) = 800 runs. Everything except the floor
schedule is held identical between the two GRPO arms, and `scripts/verify_arms.py`
checks that claim mechanically: it compares a fingerprint over the config, the git SHA,
a hash of eighteen source files, the library versions and the GPU model, and reports how
many (lead, seed) cells are controlled comparisons.

## Results

_The 800-run arm array is executing; the held-out scorers are built and both have been
validated._ What has been measured:

- **Dataset.** 4,902 raw ChEMBL records to 2,043 unique IC50 compounds, scaffold-disjoint
  1,594 / 204 / 205, plus 30 near-lead analogs and 10 evaluation leads held out
  (`results/data_notautomer/summary.md`).
- **Surrogate.** 5-member D-MPNN ensemble, test RMSE 0.9305 / Spearman 0.6330
  (`results/surrogate_notautomer`, scaffold-disjoint 1594/204/205). ECFP4 baselines are
  competitive and the random forest is in fact ahead on the test split (0.8762 / 0.6588);
  a paired bootstrap crosses zero on every comparison, so neither is significantly
  better. On the **near-lead** analogs -- the regime the reward actually operates in --
  the D-MPNN ensemble is the best of the four (RMSE 0.9656, Spearman 0.7402 against the
  forest's 1.1047 / 0.6338). The ensemble is retained because the design needs a
  per-molecule uncertainty estimate, and because it wins where it is used.
- **Uncertainty is weakly informative, and the penalty was withdrawn.**
  Spearman(ensemble std, |error|) is +0.2965 (p<0.0001, n=205) on the test split but
  +0.0670 (p=0.73, n=30) near-lead -- uninformative in the regime the reward operates
  in. The linear `mean - lambda*std` penalty was dropped for a flat penalty above the
  top uncertainty quintile, which the data does support: top-quintile mean absolute
  error is 1.60x the mean of the lower four (1.0035 against 0.6290). The threshold in
  `configs/reward.yaml` is 0.3400, which is that quintile's lower edge measured on this
  surrogate, not a round number.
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
- **best-of-N.** N=2000 per lead across ten leads (`results/bestofn_final2`): the
  no-training baseline the training arms are compared against. Gate pass rates land
  0.1315-0.3600, mean 0.2690 against a 0.25 target, confirming the per-lead floor
  calibration. 126 of 250 top-25 candidates beat their own lead, on 6 of 10 leads, and
  **five of those six saturate at 25/25** -- which is itself an argument for the
  per-lead mean-rank-change endpoint over a top-k count, since a ceiling-bound counter
  cannot distinguish the arms on half the leads. Generated molecules carry higher
  ensemble disagreement than the held-out leads do, so the uncertainty penalty falls on candidates
  more often than on the lead they are measured against.
- **Oracle validation (the gate docs/01 pre-registered).** A scorer that cannot rank
  molecules whose activity is known cannot rank molecules whose activity is not, so both
  held-out scorers were tested on the same 40 molecules held out of surrogate training
  (10 evaluation leads + 30 near-lead analogs, pActivity spanning 4.23-9.48). **Boltz-2
  passes**: Spearman -0.4380 (p=0.0047). The subset split is *not* informative -- leads
  -0.2857 (p=0.42) against near-leads -0.4692 (p=0.0089) differ by z=0.50, p=0.62, so
  the two are indistinguishable and no claim is made that Boltz is better where it is
  used. One honest caveat: all 40 are measured compounds, hence in ChEMBL, hence in
  Boltz-2's training corpus, so -0.44 is an optimistic ceiling for novel generated
  molecules. Vina, which has no such leakage, went through the identical gate in
  `scripts/vina_gate.py` **and failed it** (+0.0702, p = 0.667), which is why the
  primary rests on Boltz-2 alone.
- **Redocking control.** The docking setup is validated against PDB 1OIR, chosen because
  its ligand HDY is InChIKey-identical to evaluation lead CHEMBL102926 -- the only lead
  with a crystal structure, found by scanning all 539 CDK2 structures at 2.5 A or better.
  Redocking from scratch (not from the bound pose) recovers the crystal pose: over five
  Vina seeds the top-scored pose has **median core RMSD 0.24 A** (range 0.20-1.28) on the
  24 core atoms of 31. The whole-molecule RMSD is 1.39 A and is tail-dominated -- HDY's
  solvent-exposed `-OCH2CH(OH)CH2N(CH3)2` is 8 of 31 heavy atoms, one carbon of which has
  no protein atom within 5 A -- so the core figure is the one that speaks to whether the
  scaffold is placed correctly.

  Two setup choices turned out to dominate, and both are easy to get wrong silently.
  **Vina treats `--seed 0` as "pick a random seed"**, so a run pinned to 0 is not
  reproducible at all; the apparent ~0.4 A "CPU-count sensitivity" first attributed to
  threading was simply this.

  And **box size dominates everything else tried.** A 5 seeds x {protonated, neutral} x
  {2.5, 5.0 A padding} grid, 20 runs:

  | box | charge | core RMSD, top pose | core RMSD, best of 20 | top score |
  |---|---|---|---|---|
  | 2.5 A/side (2,857 A^3) | protonated | **0.24 A** | 0.24 A | -8.19 |
  | 2.5 A/side | neutral | **0.28 A** | 0.23 A | -7.99 |
  | 5.0 A/side (7,165 A^3) | protonated | **2.22 A** | 0.24 A | -8.77 |
  | 5.0 A/side | neutral | **2.23 A** | 0.29 A | -8.71 |

  Medians over five seeds. The informative column is the fourth: best-of-20 core RMSD is
  ~0.24 A in *every* cell, so the correct pose is always generated. The wide box only
  mis-*ranks* it -- and does so while reporting a **better** score (-8.77 against -8.19).
  That is an off-site pocket caught in the act: the box that scores better is the box
  that is wrong, which is why score alone cannot validate a docking setup and a
  pose-level control is required.

  Ligand charge state, the initial hypothesis for the near-miss, turned out not to
  matter: 0.24 A against 0.28 A in the tight box, 2.22 against 2.23 in the wide one. The
  control refuted the reason it was written for, which is the useful outcome -- the box
  was the cause.
- **The GRPO loop runs.** Verified end to end on one lead with the real reward
  (`results/grpo_slice_84347`, 30 updates at G=8): 97.9% of completions decode to valid
  molecules, and reward scoring is 0.045% of wall time, so generation is the bottleneck.
  Core retention was 80% on unscreened prompts, which turned out to be deterministic in
  the SAFE encoding -- 9 of 12 encodings retain the core on every sample and 3 on none --
  so `scripts/screen_prompts.py` screens them on the frozen policy first.
- **Why the schedule should matter, as a number.** At the measured gate pass rates a
  group is dead -- every reward zero, every within-group advantage zero, no gradient --
  for **10.9% of updates at G=8** on average, and 16.8% for the hardest lead
  (measured on `bestofn_final`, a generation-2 run — pending recompute against
  `bestofn_final2`, which will widen the spread; see `results/README.md`). Group size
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
src/baseline/     Graph-GA, the external non-RL control.
scripts/          Entry points.
slurm/            Cluster submission scripts and the unattended drivers.
results/<run_id>/ Outputs, each with a copy of the config that produced it.
                  See results/README.md for which generation may be quoted.
docs/             Project context and design reasoning.
writeup/          Report sources. numbers.tex is generated, never hand-typed.
notebooks/        Exploration only. Nothing load-bearing.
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
python scripts/train_surrogate.py --run-id surrogate_notautomer

# the no-training arm
python scripts/best_of_n.py --n 2000 --gen-batch 500 \
    --surrogate-run surrogate_notautomer --run-id bestofn_final2

# reward weights, derived from that run's component distributions. Weights are a
# FIXED POINT: derived from a best-of-N that already ran at (3.25, 1, 2.0), the
# derivation re-recommends (3.25, 1, 2.0). Re-derive whenever the surrogate changes.
python scripts/derive_weights.py --bestofn results/bestofn_final2

# GRPO: screen prompts once on the frozen policy, then run the arms.
# configs/prompts.yaml is COMMITTED, so this step is only needed if you change
# the cores or the policy -- run_arm.py refuses to start without it, and core
# retention is deterministic in the SAFE encoding rather than random.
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

Read in this order. `00` and `01` are the reasoning; `04` is the live record.

- [`docs/00-project-overview.md`](docs/00-project-overview.md) — why each component is
  what it is
- [`docs/01-design-decisions.md`](docs/01-design-decisions.md) — what changed from the
  original proposal and the evidence behind each change
- [`docs/02-build-plan.md`](docs/02-build-plan.md) — phase plan
- [`docs/03-open-questions.md`](docs/03-open-questions.md) — decisions still open, and
  verification items
- [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) — the conventions this repo holds
  itself to: every parameter in a config, every result beside the config that produced it
- [`results/README.md`](results/README.md) — **which generation of runs may be quoted.**
  Superseded runs are committed too, and their config copies disagree with `configs/`
- [`docs/04-endgame-plan.md`](docs/04-endgame-plan.md) — **the operative plan**, and the
  engineering record of what each measurement actually showed. Supersedes `docs/02`'s
  post-milestone section wherever the two compete for time. The longest document here;
  read it when you want to know *why* something is the way it is.

## Data

CDK2 bioactivity from [ChEMBL](https://www.ebi.ac.uk/chembl/) (target `CHEMBL301`,
CC BY-SA 3.0). BindingDB was in the original plan but is **not** used: ChEMBL alone
supplied 2,043 curated IC50 compounds, and adding a second source would have meant
reconciling two curation conventions for no clear gain. IC50 and Ki are kept as separate
endpoints rather than pooled. Splits are Bemis-Murcko scaffold-disjoint,
so reported error measures generalization to unfamiliar chemistry.

## Built on

[Chemprop](https://github.com/chemprop/chemprop) ·
[SAFE](https://github.com/datamol-io/safe) ·
[RDKit](https://www.rdkit.org/) ·
[TRL](https://github.com/huggingface/trl) ·
[Boltz](https://github.com/jwohlwend/boltz) ·
[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina) ·
[Meeko](https://github.com/forlilab/Meeko) ·
[mol_ga](https://github.com/AustinT/mol_ga) (Graph-GA, Jensen 2019)

The receptor is [PDB 1OIR](https://www.rcsb.org/structure/1OIR) from the RCSB PDB,
fetched at runtime rather than vendored.

## License

Code in this repository is MIT licensed — see [LICENSE](LICENSE). Data derived from
ChEMBL under `data/` remains CC BY-SA 3.0, as ChEMBL requires.

## Author

Kavin Varadharajulu
