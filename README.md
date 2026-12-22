# Similarity Schedules for RL Lead Optimization

Reinforcement learning that improves a drug molecule without losing what made it worth
improving.

**Kavin Varadharajulu** · Stanford CS230 (Deep Learning) final project · Fall 2026

[![verify](https://github.com/kvaradh/cs230-similarity-schedules/actions/workflows/verify.yml/badge.svg)](https://github.com/kvaradh/cs230-similarity-schedules/actions/workflows/verify.yml)

That badge is the project's own controls, not a build: on every push it re-checks that
the 800 runs were controlled comparisons, that the schedule functions behave, and that
every reported number still regenerates from the committed artifacts.

I post-trained **SAFE-GPT**, an 87M-parameter transformer that generates molecules, with reinforcement learning (**GRPO + LoRA** in PyTorch) to improve starting drug molecules ("leads") against CDK2, a cancer target. The question was whether a similarity constraint that **tightens during training** produces better molecules than the same constraint **held fixed**. I answered it with **800 controlled training runs** on a GPU cluster (8 setups × 10 random seeds × 10 leads).

### What I built

- **The reward**: activity predicted by a graph neural network ensemble (Chemprop D-MPNN), combined with drug-likeness and ease of synthesis, and gated by similarity to the starting lead.
- **A stress test of the reward**: I tried to game it with 20 hand-built molecules and closed the loophole they exposed.
- **Independent judges, checked before use**: each scoring model was tested on molecules of known activity first. Boltz-2 co-folding passed; AutoDock Vina docking failed and was dropped as a judge.
- **Baselines**: a no-training sampling baseline and a standard genetic algorithm (Graph-GA) given at least the same evaluation budget.
- **Controls you can run**: a script confirms that all 100 comparisons differ only in the schedule, 25 unit tests cover the core logic, and every number below is regenerated from committed results.

### What I found

- **The tightening schedule did not beat a fixed constraint** on the endpoint I set before training (+0.013, p = 0.13). It is reported as a null result.
- **It did fix the training problem it was designed for**: wasted updates, where every sample in a batch fails and the model learns nothing, were 8.6× rarer than under a tight fixed constraint (p = 0.002). A looser fixed constraint gets the same benefit.
- **The genetic algorithm scored higher on the reward but abandoned the lead's core structure** in 92 of 100 runs, while RL kept it in all 100. A similarity score alone was doing less to protect the lead than assumed.

**Built with:** Python, PyTorch, Hugging Face TRL and PEFT (LoRA), Chemprop, RDKit, Boltz-2, AutoDock Vina, SLURM GPU cluster.

**Go deeper:** the full write-up starts at [The project in full](#the-project-in-full). [How the question got tested](#how-the-question-got-tested) walks through the project in the order it happened, and [Reproducing](#reproducing) checks the numbers from a clone in minutes without a GPU.

---

## The project in full

**Short answer: no, not measurably — and the control that says so is more interesting
than the schedule.** 800 GRPO runs (8 configurations x 10 seeds x 10 held-out leads).
The scheduled floor beats the fixed floor on the pre-registered primary endpoint by
**+0.0133** per-lead mean rank change under Boltz-2, 95% CI **[-0.0001, +0.0269]**,
paired Wilcoxon **p = 0.131**, favouring the schedule on 6 of 10 leads. That is a
directional null, and 45.8% of the paired test's variance is seed noise rather than
signal.

**The absolute result, which that difference hides: no arm out-ranked its own starting
lead.** Under Boltz-2 every arm's molecules rank *below* the lead they were derived from
— mean rank change **-0.3340** for `curriculum-linear`, **-0.3473** for `fixed@p0.25` and
**-0.3209** for best-of-N (`results/endpoint_primary/rank_change.csv`). Graph-GA is
negative too, at **-0.2536**, but that figure comes from the separate pool that includes
its molecules (`results/graphga_contrast/contrast.json`), where every arm's percentile
shifts and `curriculum-linear` reads -0.3798; the two pools are not interchangeable, and
`results/README.md` explains why. The +0.0133 above is a difference between two
negatives. Part of that shared sign is structural — Boltz-2 places the leads at median
percentile 0.9612 and at the ceiling on 3 of 10, leaving little room to score above them
— but best-of-N trained on nothing and is negative too, so training is shown neither to
help nor to hurt. The schedule moves the optimization and not the molecules.

Two things did reach significance, and both are findings about the method rather than
about the schedule:

- **The schedule's proposed mechanism is real.** Dead GRPO groups — where every sample
  fails the gate, so every within-group advantage is zero and the update is wasted — are
  **8.57x rarer** than under a tight fixed floor (p = 0.0020, 10 of 10 leads). But
  against a *matched* looser fixed floor it is a wash, so the gradient signal a schedule
  buys is signal that simply choosing a looser constant floor also buys.
- **A Tanimoto floor does not enforce scaffold retention.** Graph-GA optimizes the
  identical reward and beats every RL arm on it (**-0.1772**, p = 0.0020, 0 of 10 leads)
  — while its best molecules abandon the committed core in **92 of 100** cells where the
  RL arms retain it in **100 of 100**, at *matched* similarity to the lead. The
  constraint the whole design rests on was doing less work than assumed.

Full numbers, caveats and the power analysis are in [Results](#results). Every figure
above is generated from a committed artifact, never typed by hand — see
[Reproducing](#reproducing). If you are here to check the work rather than read the
result, [**How the question got tested**](#how-the-question-got-tested) is the project's
reasoning in the order it happened, and names the artifact that settled each step.

### Why the null is worth believing

A null is only informative if the experiment could have detected an effect and the
comparison was fair. Three things here are checkable rather than asserted:

- **The endpoint was pre-registered, and revised before any arm ran.** The primary moved
  to per-lead mean rank change on **2026-11-27, before a single training run had
  executed**, for a measured reason: five of the ten leads already saturate a top-k
  counter at 25/25 in best-of-N, so such a counter cannot separate the arms on half the
  leads. The wording it moved to was already in `docs/01` as a pre-registered secondary.
- **The arms are verified identical apart from the schedule.**
  `scripts/verify_arms.py --expect-seeds 10` reports **100/100 cells are
  controlled comparisons**, mechanically, from committed fingerprints — not by
  configuration discipline and good intentions.
- **All three candidate judges were put through the same gate, and two failed.** Boltz-2 passed
  (ρ = −0.4380, p = 0.0047 on 40 held-out molecules of known activity); **AutoDock Vina
  failed** (+0.0702, p = 0.667 — the wrong sign). Vina was kept for pose generation and
  demoted as a judge, and the endpoint that depended on it is reported as compromised
  rather than quietly dropped.

The experiment also carries a **negative control by design**: a `loosening` arm whose
floor *falls* over training, which tests whether tightening matters or merely movement.

### On losing to a genetic algorithm

That Graph-GA wins is consistent with the literature rather than an embarrassment, and
the comparison was run deliberately. [Tripp & Hernández-Lobato
(2023)](https://arxiv.org/abs/2310.09267) propose a **"GA criterion"**: a new molecular
generation method should demonstrate a clear advantage over a genetic algorithm to be
taken seriously. This project ran that test against itself, using **their own `mol_ga`
implementation with the operators unmodified** — a hand-rolled GA that underperforms is
indistinguishable from evidence that GRPO wins — and reports that it did not clear the
bar. [Gao et al. (2022)](https://arxiv.org/abs/2206.12411) found the same thing at scale:
across 25 algorithms and 23 tasks under a fixed oracle budget, Graph-GA was among the top
performers, ahead of much newer methods.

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
to before being confined. And because Group Relative Policy Optimization computes
advantages within a sampled group, a loose early floor keeps samples inside the gate and
preserves reward variance, where a tight floor can zero out an entire group and starve
the update of signal.

## How the question got tested

This is the project's reasoning in the order it happened, which is the order to read it
in if you want to check the work rather than just the result. **Seven of these fifteen
steps changed the design instead of confirming it** — those are the ones marked
*changed*, and they are where the interesting failures are. Each step names the artifact
that settled it.

1. **The assumption.** A hard Tanimoto floor to the starting lead, raised on a schedule
   during GRPO, should beat the same floor held fixed. Two mechanisms are claimed: early
   freedom lets the policy learn what the reward responds to before it is confined, and a
   loose early floor keeps samples inside the gate, where GRPO still has within-group
   reward variance to compute an advantage from.
   [`docs/00-project-overview.md`](docs/00-project-overview.md)

2. **Curate the data.** 4,902 raw ChEMBL records for CDK2 (`CHEMBL301`) down to 2,043
   unique IC50 compounds, split Bemis-Murcko scaffold-disjoint 1,594 / 204 / 205. IC50
   and Ki are kept as separate endpoints rather than pooled, and BindingDB was dropped
   from the original plan so that one endpoint comes from one curation convention.
   [`results/data_notautomer/summary.md`](results/data_notautomer/summary.md)

3. **Train the reward model — then check it against simpler models.** A 5-member D-MPNN
   ensemble, test RMSE 0.9305 / Spearman 0.6330. ECFP4 baselines are competitive and a
   random forest is in fact *ahead* on the test split; a paired bootstrap crosses zero on
   every comparison, so neither is significantly better. The ensemble is kept for two
   stated reasons: it is the best of the four on the near-lead analogs, which is the
   regime the reward actually operates in, and the design needs a per-molecule
   uncertainty estimate. [`results/surrogate_notautomer`](results/surrogate_notautomer)

4. **Calibrate the uncertainty term — *changed*.** The reward was designed as
   `mean - λ·std`. Ensemble disagreement does predict error on the test split
   (ρ = +0.2965, p < 0.0001) but not on near-lead analogs (ρ = +0.0670, p = 0.73), which
   is the regime that matters. **λ was set to zero** and the term replaced with a flat
   penalty above the measured top uncertainty quintile, where mean absolute error really
   is 1.60x that of the lower four. The threshold in `configs/reward.yaml` is 0.3400
   because that is where the quintile starts on this surrogate, not because it is round.
   [`docs/01`, change 2](docs/01-design-decisions.md)

5. **Derive the reward weights instead of choosing them.** Weights are fitted so that the
   three scored components contribute a target share of reward variance on real sampled
   molecules, not assigned by taste. They are a fixed point: derived from a best-of-N run
   that itself used them, the derivation re-recommends the same `(3.25, 1, 2.0)`, and two
   independent derivations over 5,295 and 5,379 molecules agree to three decimals.
   [`scripts/derive_weights.py`](scripts/derive_weights.py),
   [`results/weights_final2`](results/weights_final2)

6. **Probe whether a floor can bind at all — *changed*.** Before committing to any
   schedule, 22 distinct lead/core configurations were sampled 2,000 times each from the
   frozen policy to measure what fraction of samples clear a floor. **5 of 22 put every
   sample below it** — GRPO would see no gradient whatsoever — and 3 never bind. The
   usable window turned out to be lead-specific, so the floor was redefined as **a fixed
   quantile of each lead's own similarity distribution** rather than one shared number.
   The quantile is common across leads and arms; the numeric value is not. A single
   shared numeric floor is retained as a secondary robustness check.
   [`docs/01`, change 4](docs/01-design-decisions.md),
   [`results/phase3_combined/summary.md`](results/phase3_combined/summary.md)

7. **Lose a lead to that probe — *changed*.** `CHEMBL211514` had **no usable floor at any
   core** and was disqualified, replaced by `CHEMBL84347`. Every one of the 22 candidate
   backups sat in the surrogate's training split, so the swap **forced a full surrogate
   retrain** to keep `held_out_from_surrogate` honest rather than nominal. The retrain
   moved nothing qualitatively, and it is why the live artifact chain is named
   `_notautomer` / `final2` and the earlier generations are superseded.
   [`results/README.md`](results/README.md),
   [`docs/04`, Phase 0 results](docs/04-endgame-plan.md)

8. **Establish the no-training baseline.** best-of-N at N = 2,000 per lead across all ten
   leads: what the frozen policy achieves with no RL at all, which is what the trained
   arms have to beat. It also confirmed the per-lead floor calibration — realized pass
   rates 0.1315–0.3600, mean **0.2690** against a 0.25 target.
   [`results/bestofn_final2`](results/bestofn_final2)

9. **Try to break the reward — *changed*.** 20 hand-built implausible molecules were
   scored against it, judged against the median reward of *gate-passing* samples (the
   only non-degenerate bar, since a floor calibrated to 25% pass makes the median over
   all samples structurally zero). **3 of 8 eligible beat it, all three Michael
   acceptors.** The fix is a second hard gate — a targeted electrophile filter rejecting
   2.6% of sampled molecules, against 15.9% for the full Brenk catalog at the same
   exploit coverage — and after it, 0 of 5 survive.
   [`docs/01`, change 5](docs/01-design-decisions.md),
   [`results/reward_fix/summary.md`](results/reward_fix/summary.md)

10. **Pre-register the endpoint, then revise it before any arm ran — *changed*.** The
    original primary was a top-k counter. best-of-N showed that **five of the ten leads
    already saturate it at 25/25**, so it cannot separate the arms on half the leads. On
    **2026-11-27, before a single training run executed**, the primary moved to per-lead
    mean rank change — wording already pre-registered in `docs/01` as a secondary — and
    the agreement-conditioned fraction was demoted to confirmatory.
    [`docs/01`, change 1](docs/01-design-decisions.md)

11. **Run one vertical slice end to end before building the array.** One lead, the real
    reward, 30 updates. 97.9% of completions decode to valid molecules and reward scoring
    is **0.045% of wall time**, so generation is the bottleneck and optimizing the reward
    would be wasted work. It also exposed that core retention is *deterministic in the
    SAFE encoding* — 9 of 12 encodings retain the core on every sample, 3 on none —
    which is why prompts are screened on the frozen policy first.
    [`results/grpo_slice_84347`](results/grpo_slice_84347),
    [`scripts/screen_prompts.py`](scripts/screen_prompts.py)

12. **Validate the docking setup against a crystal structure — *changed*.** PDB 1OIR was
    chosen because its ligand is InChIKey-identical to one evaluation lead, found by
    scanning all 539 CDK2 structures at 2.5 Å or better. Redocking from scratch recovers
    the crystal pose at median core RMSD 0.24 Å. A 5 seeds x {protonated, neutral} x
    {2.5, 5.0 Å} grid showed the hypothesized cause — ligand charge state — **did not
    matter**, and that box size dominated instead: the wide box mis-ranks the correct
    pose while reporting a *better* score. Two silent traps fell out of it, and
    `--seed 0` meaning "pick a random seed" in Vina is the worse one.
    [the redocking control](#what-was-measured-on-the-way),
    `results/rg_{prot,neut}_p{2.5,5.0}_s4{2..6}`

13. **Gate the judges, and fail two of three — *changed*.** A scorer that cannot rank
    molecules of *known* activity cannot be trusted on molecules of unknown activity, so
    all three candidate judges were run against the same 40 held-out molecules.
    **Boltz-2 passed** (ρ = −0.4380, p = 0.0047). **Vina failed** (+0.0702, p = 0.667 —
    the wrong sign) and was demoted to pose generation. **MM-GBSA also failed**, across
    four protocol variants (ρ = −0.0156 to −0.1023, none approaching significance), and
    is a documented dead end. The endpoint that depended on Vina is reported as *compromised*
    rather than quietly dropped. [`docs/01`, changes 3, 6 and 8](docs/01-design-decisions.md),
    [`results/boltz_gate40`](results/boltz_gate40),
    [`results/vina_gate_p2.5`](results/vina_gate_p2.5)

14. **Run the array, and prove it was controlled.** 800 runs — 8 configurations x 10
    seeds x 10 leads, 139.1 GPU-hours. `verify_arms.py` then confirms from committed
    per-run fingerprints that **100 of 100 (lead, seed) cells differ only in the floor
    schedule**. That check is mechanical and runs from a clone in seconds, so "the arms
    were identical apart from the schedule" is not a claim resting on good intentions.
    [`scripts/verify_arms.py`](scripts/verify_arms.py)

15. **Compute the endpoint — and the control that bounds it.** The primary is a null
    (+0.0133, CI [-0.0001, +0.0269], p = 0.131). The mechanism the schedule was supposed
    to exploit is real but is *also* bought by a matched constant floor. And Graph-GA,
    optimizing the identical reward, beats every arm on it while **abandoning the
    committed core in 92 of 100 cells** at matched Tanimoto — so the Tanimoto floor was
    never the scaffold constraint the design assumed it was. That last finding limits the
    claim more than the null does. [Results](#results)

**Where it ends up.** The schedule does not measurably help; two of the project's three
significant findings are about the method rather than the hypothesis; and the sharpest
one undermines a premise the design was built on. The steps above are what makes that
readable as a result rather than as a failed run.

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
+0.1221 (p = 0.453) in the wide one — the wrong sign, nowhere near significance, and the
wrong sign survives when heavy-atom count is partialled out. What Vina does track is
*size*: ρ(heavy atoms, Vina score) = −0.4079 (p = 0.0090). So Boltz-2 carries the
primary claim alone, and Vina is kept for pose generation and as a size-confound
detector rather than as an independent judge. The agreement-conditioned endpoint is
therefore reported as compromised, not as corroboration
(`docs/01-design-decisions.md`, change 6).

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
caches and pays only for distinct molecules. The match is on the distinct count, the more
generous reading for the baseline, and both are reported -- over its 100 runs Graph-GA spends a
median 19,678 distinct evaluations of 20,000 while *proposing* a median 62,065, i.e.
2.2-6.2x GRPO's budget. It is at least as well resourced under either convention.

Ten seeds x ten held-out evaluation leads x eight configurations (two fixed floors,
three curriculum shapes, three loosening shapes) = 800 runs. Everything except the floor
schedule is held identical between the two GRPO arms, and `scripts/verify_arms.py`
checks that claim mechanically: it compares a fingerprint over the config, a content hash
of the seventeen source files in the training path, the library versions and the GPU
model, and reports how many (lead, seed) cells are controlled comparisons.

## Results

All 800 runs completed: 8 configurations x 10 seeds x 10 leads, 10.4 min/run, **139.1
GPU-hours**. `scripts/verify_arms.py` confirms **100 of 100** (lead, seed) cells are
controlled comparisons — identical config, content hash over the seventeen source files,
library versions and GPU model, differing only in the floor schedule. That check runs
from a clone in seconds and is the cheapest way to confirm the experiment was actually
controlled.

### The primary endpoint

Per-lead mean rank change under Boltz-2, `curriculum-linear` against `fixed@p0.25`,
paired across the ten evaluation leads (`results/endpoint_primary/endpoint.json`):

| | value |
|---|---|
| mean difference | **+0.0133** |
| bootstrap 95% CI | [-0.0001, +0.0269] |
| paired Wilcoxon | p = 0.131 |
| leads favouring the schedule | 6 of 10 |

The interval's lower edge sits one ten-thousandth below zero. That is a null, and
calling it "trending" would be reporting the same number twice.

Both sides of that difference are negative: `curriculum-linear` at -0.3340 against
`fixed@p0.25` at -0.3473. The endpoint asks which arm loses less ground to its lead, not
which one gains.

**Why ten leads, and why not more.** 45.8% of the paired test's variance is seed noise
rather than lead-to-lead signal (per-lead SD 0.0233 over ten seeds each). At the observed
effect size (Cohen's d_z = 0.571), **24 leads** would be needed for 80% power. More leads
are not merely expensive, they are *blocked*: every remaining molecule meeting the lead
criteria already sits in the surrogate's training split, so adding one would void the
held-out guarantee the whole evaluation depends on.

### The mechanism, which did reach significance

A GRPO group is *dead* when every sample in it scores zero — so every within-group
advantage is zero and the update carries no gradient. Measured over all 800 runs
(`results/arms/summaries.jsonl`):

| arm | dead-group rate |
|---|---|
| `curriculum-linear` | 0.32% |
| `fixed@p0.25` (tight) | 2.74% |
| `fixed@p0.5` (matched) | 0.22% |
| `loosening-linear` | 1.26% |

Against the tight fixed floor the schedule is **8.57x better, p = 0.0020, on 10 of 10
leads**. Against the *matched* floor it is a wash (0.69x, p = 0.57). The honest reading
is the second one: the mechanism is real, and it is not unique to scheduling — a looser
constant floor buys the same gradient signal. This contrast was a pre-registered
secondary; the between-arm comparisons of it were not, and are descriptive.

### The baseline control, which bounds the claim

This is the sharpest result in the project. Graph-GA (Jensen 2019, via `mol_ga`)
optimizes the identical reward at the identical per-lead floor, and beats every RL arm on
it: **-0.1772, p = 0.0020, 0 of 10 leads** favouring the arms. It still wins when
subsampled to the arms' distinct-molecule count (-0.1696, 200 replicates), so it is not a
budget artifact — and under either budget convention it is at least as well resourced.

But its best molecules **abandon the committed core in 92 of 100 (lead, seed) cells**,
where the RL arms retain it in **100 of 100** — at *matched* mean Tanimoto to the lead
(0.517 against 0.522). So a molecule can clear a Tanimoto floor while discarding the
scaffold that floor exists to protect, and part of the Graph-GA margin is a larger search
space rather than a better optimizer. A similarity floor is not a scaffold constraint.
`scripts/graphga_contrast.py`, `results/graphga_contrast/summary.md`.

### What was measured on the way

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
  passes** (`scripts/boltz_gate.py`): Spearman -0.4380 (p=0.0047). The subset split is *not* informative -- leads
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
- **Why the schedule should matter, predicted in advance.** Before the arms ran, the
  dead-group rate was predicted from the measured gate pass rates as `(1-p)^G`: **10.9%
  of updates at G=8** on average and 16.8% for the hardest lead, with group size the
  cheapest lever on it (32.5% at G=4, 1.3% at G=16) — which is why the array ran at
  G=16. The arms then measured 0.22-2.74% depending on the floor, so the prediction held
  in shape and the mechanism is real; the surprise was that a matched *constant* floor
  captures it too. See [the mechanism result](#the-mechanism-which-did-reach-significance).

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
tests/            Unit tests for the pure functions (stdlib unittest).
results/<run_id>/ Outputs, each with a copy of the config that produced it.
                  See results/README.md for which generation may be quoted.
results/arms/     The 800 training runs as two JSON Lines tables rather than
                  1,600 files; results/graphga/ the 100 baseline runs.
docs/             Project context and design reasoning.
writeup/          Report sources. numbers.tex is generated, never hand-typed.
```

`src/eval/` holds the oracle plumbing — receptor preparation, pose conversion,
protonation, reusable Vina, Boltz-2 — but the endpoint statistics themselves live in
`scripts/compute_endpoint.py`, not in a `src/eval/metrics.py`.

### Where to start, by claim

Every headline number traces to one file. If you only want to check one thing, check the
first row — it is the cheapest and it is the claim everything else depends on.

| To check | Open or run |
|---|---|
| **the arms were actually controlled** | `python scripts/verify_arms.py --expect-seeds 10` → `100/100` |
| the primary endpoint (the null) | [`results/endpoint_primary/endpoint.json`](results/endpoint_primary/endpoint.json), per-lead rows in `rank_change.csv` |
| the Graph-GA control, and the limit it puts on the claim | [`results/graphga_contrast/summary.md`](results/graphga_contrast/summary.md) |
| the mechanism (dead GRPO groups) | `dead_group_frac` per run in [`results/arms/summaries.jsonl`](results/arms/summaries.jsonl); contrasts in `results/contrast_{level,direction,movement}/` |
| that the floor really moved, per arm | the `floor` column printed by `verify_arms.py`, and `trace.csv` on a run you do yourself |
| the reward model and its honest comparison to ECFP4 | [`results/surrogate_notautomer/summary.md`](results/surrogate_notautomer/summary.md) |
| which judge earned the job | [`results/boltz_gate40/boltz_gate.json`](results/boltz_gate40/boltz_gate.json) (passed) against [`results/vina_gate_p2.5/vina_gate.json`](results/vina_gate_p2.5/vina_gate.json) (failed) |
| the docking setup is sane | `rmsd_core_top_pose` in `results/rg_prot_p2.5_s4*/redock_control.json` — 0.24 Å median; the full box x charge grid is the other fifteen `results/rg_*` |
| the no-training baseline | [`results/bestofn_final2/verdict.json`](results/bestofn_final2/verdict.json) |
| that the weights were derived, not chosen | [`results/weights_final2/weight_shares.json`](results/weights_final2/weight_shares.json) |
| **which generation of artifacts may be quoted** | [`results/README.md`](results/README.md) — superseded runs are committed too, and their config copies disagree with `configs/` |

## Reproducing

Honest summary first: **the headline numbers can be checked from a clone, but the run
that produced them cannot be repeated without a cluster, and the frozen reward model's
weights no longer exist.** Both limits are stated precisely below rather than left for
you to discover. What a clone does give you is every result artifact the reported numbers
are computed from, so each one is traceable to a file.

### Tier 0 — from a clone, in minutes, no GPU and no data

**Python 3.11 or newer** — `peft==0.22.0` requires it, and on 3.10 pip fails with a
resolver error about peft rather than about the Python version.

```bash
pip install -r requirements.txt          # or: uv pip install -r requirements.txt
# requirements.lock pins all 121 transitive packages if you want the exact
# analysis environment. requirements.txt is the readable one and says why each
# version is pinned -- `safe` depends on transformers internals, so
# transformers/peft/trl are load-bearing rather than decorative.

# Confirm the experiment was actually controlled. Reads the committed per-run
# fingerprints: config, a content hash over the seventeen source files in the
# training path, library versions and GPU model -- everything that must match
# between arms, with the floor schedule deliberately excluded.
python scripts/verify_arms.py --expect-seeds 10
#   -> 100/100 cells are controlled comparisons
#      and the floor column visibly moves: curriculum 0.4576 -> 0.5132,
#      fixed flat, loosening 0.5132 -> 0.4576

# Unit-test the pure functions the contribution rests on. Stdlib unittest, so
# no extra dependency; 25 tests, about a millisecond. These assert properties,
# not just values -- that `fixed` never moves, that `loosening` is the exact
# mirror of `curriculum`, and that both arms finish at the same floor, which is
# what makes the headline contrast a comparison of paths rather than heights.
python -m unittest discover -s tests
#   -> Ran 25 tests ... OK

# Regenerate every number in the report from the committed artifacts.
python scripts/emit_numbers.py        # -> writeup/numbers.tex
python scripts/emit_tables.py         # -> writeup/tables_refloor.tex
```

Both commands are checked against a fresh clone: `emit_numbers.py` reproduces the
committed `writeup/numbers.tex` **byte for byte**, with no placeholders. Each
macro carries the artifact it came from in a comment beside it, so "which run produced
this number" is answerable by grep. No number in the report is typed by hand — that
discipline exists because an earlier draft quoted a surrogate RMSE that three upstream
changes had silently replaced, and every one of those numbers was correct when typed.

The reward's central design premise is also checkable in one line, with no data:

```python
from src.reward.compose import weighted_geometric_mean
weighted_geometric_mean({"activity": [0.9, 0.9], "qed": [0.9, 0.9], "sa": [0.0, 0.5]},
                        {"activity": 3.25, "qed": 1.0, "sa": 2.0})
# -> array([0.        , 0.74568483])
```

A single zero component zeroes the reward; the second molecule, identical but for a
non-zero SA score, is unaffected. That is the whole argument for a geometric rather than
arithmetic mean, and it is why `scripts/derive_weights.py` measures spread only over
molecules with all components positive — one molecule sitting near zero once tripled the
apparent activity spread and inverted the derived weights.

### Tier 1 — laptop plus network, hours

```bash
python scripts/prepare_data.py       # re-fetches ChEMBL; verify against
                                     # results/data_notautomer/summary.md
python scripts/select_leads.py
python scripts/redock_control.py     # docking setup validation, needs vina + meeko
```

`prepare_data.py` pins the source: `data/raw/CHEMBL301_provenance.json` records
`ChEMBL_37` and a sha256, and the fetch **hard-fails on checksum mismatch**. But it reads
the live API with no release pin, so once ChEMBL 38 ships a re-fetch returns a different
dump and every downstream number shifts. The checksum makes that *detectable* rather than
silent, which is the part that matters.

### Tier 2 — one GPU, about a day

```bash
# Reward model. It will NOT be identical to the frozen one -- see the limitation below.
python scripts/train_surrogate.py --run-id my_surrogate

python scripts/bindingness_probe.py --leads configs/evaluation_leads.txt
# one process per lead: the probe leaks ~6.8 GB across configurations

python scripts/best_of_n.py --n 2000 --gen-batch 500 \
    --surrogate-run my_surrogate --run-id my_bestofn
python scripts/derive_weights.py --bestofn results/my_bestofn

python scripts/screen_prompts.py                     # -> configs/prompts.yaml (committed)
python scripts/grpo_slice.py --lead CHEMBL84347 --updates 30 \
    --surrogate-run my_surrogate                     # vertical slice
python scripts/run_arm.py --arm curriculum --lead CHEMBL84347 --seed 0 \
    --surrogate-run my_surrogate --group-size 16 --updates 1250
```

**The mechanism result is spot-checkable at this tier.** One run takes ~10 minutes and
writes its own `dead_group_frac`; run a curriculum arm and a `fixed@p0.25` arm on the
same lead and the gap is visible without the full array.

`--group-size 16` and `--updates 1250` are what the 800 runs used; the script's defaults
are smaller. `--surrogate-run` must name the surrogate you actually trained — pointing it
at a different generation is the one mistake here that produces a plausible-looking run
that is not comparable to anything.

### Tier 3 — needs a cluster. Cannot be rerun; the artifacts are committed instead

The 800 training runs are **139.1 GPU-hours**; Boltz-2 scoring is another **41–58
GPU-hours**; Vina scoring is a 200-task CPU sweep at ~47 s/molecule. See
[`slurm/README.md`](slurm/README.md) for what to change for your own cluster.

```bash
sbatch slurm/run_arms.sbatch                      # 800 runs
sbatch slurm/run_graphga.sbatch                   # 100 baseline runs
sbatch slurm/sample_candidates.sbatch              # adapters -> candidates
sbatch slurm/score_vina.sbatch                     # offline oracle 1
sbatch slurm/score_boltz.sbatch                    # offline oracle 2
sbatch slurm/finish_endpoint.sbatch                # the pre-registered endpoints
sbatch slurm/contrasts.sbatch                      # the mechanism contrasts
```

Rather than ask you to take the outputs on trust, the artifacts those produce **are
committed** — `results/*/endpoint.json`, `rank_change.csv`, `contrast.json`, both oracle
gates, and every one of the 800 runs' `summary.json` and `fingerprint.json` --
folded into two tables, `results/arms/summaries.jsonl` and
`results/arms/fingerprints.jsonl`, rather than 1,600 committed files. About
4 MB in all. `scripts/consolidate_runs.py --check` proves the fold is lossless
against the per-run directories, and `src/results_store.py` reads either form,
so a reader who runs `run_arm.py` themselves still gets directories that work.
The adapters (large) and the per-run config copies (~1,800 duplicates, no
information) are not committed.

### Known limitations, stated rather than left to be found

- **The frozen surrogate's weights no longer exist.** `results/surrogate_notautomer/`
  carries its config, split, test metrics and calibration, but not
  `members/member_{0..4}.pt` — those lived on cluster scratch, which was released on
  2026-11-29. So the exact reward function used by all 800 runs cannot be reloaded, and
  no new molecule can be scored against it. Retraining from the committed config lands
  **within about ±0.04 test RMSE and no closer**: the surrogate is not bit-reproducible,
  identical seeds move RMSE by up to that much, and the sign of the near-lead calibration
  statistic can flip. Numbers already reported are unaffected; re-deriving them from
  scratch is not possible.
- **Boltz-2's validation is an optimistic ceiling.** It passed its gate at Spearman
  −0.4380 (p = 0.0047) on 40 held-out molecules — but all 40 are measured compounds,
  hence in ChEMBL, hence in Boltz-2's own training corpus. For novel generated molecules
  −0.44 is a best case, not an estimate.
- **Vina failed its gate and is not an independent judge.** +0.0702 (p = 0.667) — wrong
  sign, nowhere near significance. It is retained for pose generation and as a
  size-confound detector (it tracks heavy-atom count at ρ = −0.4079, p = 0.0090). The
  agreement-conditioned endpoint is therefore reported as compromised, not as
  corroboration.
- **`scripts/mmgbsa_gate.py` needs a separate conda environment.** It imports `openmm`,
  `pdbfixer`, `openff-toolkit` and `openmmforcefields`, which come from conda-forge and
  not PyPI, so they are deliberately absent from `requirements.txt`. MM-GBSA also failed
  its validation gate, so this is a documented dead end rather than a path to a reported
  number.
- **`results/boltz_msa/` has no build script.** `src/eval/boltz.py` hard-fails without it
  and tells you to build it on a login node. The input (`src/eval/assets/cdk2_1oir.yaml`)
  is committed; the six-line wrapper is not yet written.
- **The tests cover the pure functions only.** `tests/` holds 25 unit tests over the
  schedule functions and the reward composition — the code the contribution rests on and
  the code that cannot be re-run to check. Nothing exercises the training loop, the
  oracles or the data pipeline: those rest on `verify_arms.py`, `check_frozen.py`, the
  redocking control and the oracle gates, which are real checks but are not unit tests.
  CI runs only what a clone can run without a GPU or a network.
- **`check_frozen.py` reports that frozen inputs have changed, and that is expected.**
  It hashes the files that feed each run's fingerprint, so that a change to the reward or
  the data pipeline mid-array cannot go unnoticed. Several of those files have since been
  edited — comments, docstrings, one argument default, and replacing four duplicated
  copies of one function with an import — all after the array had finished. The hash is
  over whole files and cannot tell a comment from a computation, so it
  reports them. The manifest is deliberately **not** re-recorded: it is the record of
  what the 800 runs actually ran against, and resetting it to match the current tree
  would destroy exactly the provenance it exists to provide. `results/arms/summaries.jsonl`
  carries each run's own `fingerprint_sha256`, which is the authoritative per-run record.

`choose_cores.py` must be given exactly the probe runs listed in `configs/cores.yaml`
`_provenance.runs`, or the committed per-lead floors can shift. `best_of_n.py` needs
`--gen-batch` below `--n` so the draw spans several seeds. Every run writes to
`results/<run_id>/` together with a copy of its config; seeds are config fields and are
fixed.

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
