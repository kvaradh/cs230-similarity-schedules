# Open questions

Decisions that are **not** the agent's to make. Each one determines the shape of the
code, so settling them mid-build means rewriting. Each one is also a judgment call where
a plausible-looking wrong answer quietly breaks the experiment.

Agent: if a task requires one of these and it is still marked OPEN, stop and ask.

---

## 1. The ten evaluation leads — RESOLVED 2026-11-09

Which CDK2 actives, drawn from which congeneric series, and why those.

Everything downstream keys off this list. They must be held out of surrogate training
— at which granularity is settled below.

Criteria to decide against:
- Spread across several distinct scaffolds, not ten analogs of one thing
- Measured activity in a range that leaves headroom to improve (not already
  sub-nanomolar)
- Co-crystal structure availability helps for the docking and Boltz-2 passes
- Clean, non-contradictory activity records

**Decision:** Leads are held out **individually, not by scaffold family**. The lead
compound itself is excluded from surrogate training; its family analogs remain in the
training set.

This supersedes the "held out entirely" phrasing in `docs/02-build-plan.md` phase 1,
which left the granularity ambiguous.

**Date:** 2026-11-09

**Reasoning:** A real lead-optimization campaign has SAR around its lead. The medicinal
chemist starting from a lead has already measured its analogs, and a surrogate trained
in that setting would know the chemotype. Holding out the whole family would model a
situation that does not occur in practice, and would also make the task artificially
hard in a way that is not what this project is measuring.

So a surrogate that knows the chemotype is the **realistic condition, not a leak**. The
thing that must not happen is the surrogate having seen the lead's own measured
activity, because the reward would then be partly recall of a label rather than a
prediction. Excluding the lead row alone achieves that.

Consequence expected when this was written: predicted activity near a lead is
interpolation within a known series, so surrogate error there should be *lower* than the
scaffold-disjoint test RMSE.

**MEASURED 2026-11-09, and this prediction was wrong.** On the near-lead set the
5-member ensemble reaches RMSE 0.963 against 0.952 on the scaffold-disjoint test split —
no better, slightly worse. The surrogate is **no more accurate inside a lead's own
series than on unfamiliar chemistry**.

This is a substantive finding for this project rather than a footnote. The whole
hypothesis concerns a policy exploiting surrogate error, and the result says the reward
model is roughly as wrong where the policy will operate as where it was benchmarked. So
overoptimization pressure here is a measured condition, not a hypothetical one, and the
scaffold-disjoint RMSE is a reasonable error bar at the leads after all — not the
optimistic one it was assumed to be.

**Likely mechanism: activity cliffs.** Within a congeneric series, small structural
changes can move potency by orders of magnitude, and those are exactly the pairs a
graph model trained on MSE smooths over. The near-lead analogs were deliberately chosen
to span each family's full activity range (spans of 1.90 to 4.73 log units), so the set
is enriched for cliff pairs rather than for the easy middle of a series. "Same
chemotype" therefore does not imply "easy to predict": a 4.73-log spread inside one
scaffold family is a cliff-dense neighbourhood by construction.

Caveats to state with it: n = 30, and the paired bootstrap on model comparisons at this
size is inconclusive in every direction, so the claim is "no better", not "worse". A
larger near-lead set, or a cliff-pair analysis (matched-pair activity differences versus
predicted differences), would test the mechanism directly and is remaining work.

### The ten compounds (decided 2026-11-09)

Applied to the split via `configs/evaluation_leads.txt`; 22 backups in
`configs/evaluation_leads_backups.txt`. Reproduce with
`python scripts/select_leads.py`.

| Lead | pAct | indep records | analogs | family spread | HAC | core | side |
|---|---|---|---|---|---|---|---|
| CHEMBL3655762 | 8.00 | 4 | 17 | 2.41 | 29 | 18 | 11 |
| CHEMBL211514 | 5.89 | 4 | 16 | 1.98 | 33 | 20 | 13 |
| CHEMBL102926 | 8.00 | 3 | 11 | 3.79 | 31 | 22 | 9 |
| CHEMBL3960677 | 6.72 | 3 | 27 | 2.77 | 30 | 19 | 11 |
| CHEMBL3648123 | 7.93 | 2 | 66 | 2.69 | 26 | 18 | 8 |
| CHEMBL5950534 | 7.73 | 2 | 74 | 2.26 | 34 | 26 | 8 |
| CHEMBL5562769 | 7.35 | 2 | 4 | 2.06 | 34 | 24 | 10 |
| CHEMBL101801 | 7.47 | 1 | 6 | 4.73 | 27 | 21 | 6 |
| CHEMBL361348 | 7.23 | 1 | 16 | 3.74 | 33 | 23 | 10 |
| CHEMBL418985 | 6.22 | 1 | 7 | 3.42 | 24 | 18 | 6 |

Ten distinct scaffold families, max pairwise ECFP4 Tanimoto **0.36**. Seven of
the ten have two or more independent measurements.

### Why replication is a preference and not a requirement (Option A)

The first attempt gated on two *independent* measurements, where independence
is counted by distinct `document_chembl_id` after dropping ChEMBL's
`potential_duplicate` records. That gate is why ten leads initially looked
impossible: it cut 97 scaffold families to 23 and capped the pool at seven
chemotype-distinct leads. Relaxing anything else was worth nothing — widening
the activity window, the size window, the family-spread requirement or the
diversity threshold each bought zero or one additional lead.

So the gate was examined rather than relaxed, and it is in the wrong place.
What it protects is the precision of the lead's own measured pActivity. That
number is **not used by the primary endpoint**: the endpoint asks whether
candidates outrank the starting lead according to Boltz-2 and docking, both of
which re-score the lead's *structure* (`docs/01` change 1). The lead is also
held out of surrogate training, so its label is not a training target either.
The label is used once, to check the lead has headroom to improve.

Two further points settled it:

* An unreplicated record is **not** a duplicate. The duplicate problem found
  earlier was *fake* replication — one experiment re-deposited across papers,
  in the worst case 170 nM appearing eleven times and presenting as eighteen
  independent assays. A single clean record is merely unreplicated, which is
  the ordinary state of 1596 of the 2041 curated IC50 compounds. Of the ten
  adopted, nine have no redeposited records at all.
* Label noise on a lead costs statistical **power**, not **validity**, because
  all three arms start from the same lead. A noisy lead weakens the signal it
  contributes; it cannot bias the comparison between arms.

What is gated instead is label *quality* — at least one clean, non-redeposited,
exact-relation record with no validity comment — with replication used to
**rank**. That is why seven of the ten are replicated even though replication
is not required: the ten are drawn from the replicated compounds first and
topped up from clean single records.

### What stayed gated

`implied_side_hac >= 6`, the decoration room left once the core is fixed, is
load-bearing and was not relaxed. It is the only criterion that determines
whether a similarity floor can bind at all, so trading it for lead count would
buy leads that cannot host the experiment. Relaxing it to 5 would have yielded
ten leads while keeping the replication gate, and was rejected for that reason.

An earlier `scaffold_fraction <= 0.70` gate was **removed**: decoration room is
tested directly on the implied core, so the fraction test double-counted it
while additionally excluding scaffold-dominated leads that still leave six or
more atoms to rewrite. It is retained as a reported column.

PAINS exclusion and the reactive-chemistry exclusions (two imine indoles and a
Michael-acceptor chromone) were kept. Those protect what the label *means*
rather than how precisely it was measured.

A separate **near-lead test set** of 2-3 family analogs per lead is held out alongside,
to measure surrogate error in exactly the chemical neighbourhood the policy will
explore. These are additional to the scaffold-disjoint test split, which keeps its own
role as the unfamiliar-chemistry estimate.

---

## 2. Core and attachment-point decomposition — RESOLVED 2026-11-09

Which atoms form the fixed core for each lead, and where the attachment points go.

This is the bindingness question in concrete form and it is the single decision most
likely to kill the project. A large core structurally guarantees high Tanimoto to the
lead, so the similarity floor never binds, all three arms coincide, and the result is a
null that says nothing about curricula.

**Resolved.** One core per lead is committed in `configs/cores.yaml`, chosen from the
probe by `scripts/choose_cores.py`. The "start small" instinct below was measured and
found backwards.

### Measured rule from the feasibility probe (2026-11-09)

22 distinct core configurations across all ten leads, 2,000 samples each. (An earlier
count of 23, and a later one of 27, came from deduping probe frames on `core_label`
rather than `core_smiles`; a core re-probed in a later run carries a new label for the
same physical core. Fixed 2026-11-10.)

* core fraction **<= 0.66** -> no signal. Zero samples clear any floor from 0.35 up, so
  every reward is zero and every GRPO advantage within a group is zero.
* core fraction **>= 0.69 with >= 2 attachment points** -> usable.
* **exactly 1 attachment point** -> the floor never binds, whatever the fraction. All
  three never-binds configurations sit at fractions 0.77-0.79, inside the usable band,
  and are separated from usable configurations only by attachment-point count.

So core size alone does not determine whether the constraint binds. "Start small" turns
out to be the wrong instinct: the smallest cores are the ones that kill the experiment,
by making every sample fail the gate rather than by making the gate toothless.

### CHEMBL211514 is disqualified; replacement pending

The structural-alert gate adopted in `docs/01` change 5 rejects CHEMBL211514 for an
alpha-aminonitrile (Brenk reports it as "cyanamide"; the group is actually N-CH2-C#N).
A lead the reward rejects cannot clear its own reward and so cannot host the experiment.

It is **retained for the Nov 10 milestone**, where the lead set is not load-bearing and
the tables are about tested assumptions rather than final results. Its replacement from
`configs/evaluation_leads_backups.txt` (22 candidates) is **pending**.

**Deadline: before phase 4+ training runs begin.** A swap is nearly free until then -- it
costs a core probe, a split rerun and a best-of-N rerun. Once arms train against the
lead set, it is not free, because every run keys to it.

This is also the second independent check to flag this lead. It was questioned on
chemistry grounds when selected, since by the standard that dropped two imine indoles and
a Michael-acceptor chromone a covalent warhead is hard to defend in a starting lead. Two
unrelated criteria pointing at the same compound is the signal, not a coincidence.

### Fragility on record before cores are committed

**CHEMBL101801 yields only ONE distinct core.** Its scaffold occupies enough of the
molecule that the 0.45 and 0.62 fraction targets both clamp to the same atom set. That
single core is usable (floors 0.40-0.55, median Tanimoto 0.456), so the lead is viable
today — but it is the only lead in the set with **no alternative decomposition**. If the
committed core choice changes, or if that core turns out to behave differently at
best-of-N scale, there is nothing to fall back to short of replacing the lead from
`configs/evaluation_leads_backups.txt`.

Recorded here deliberately, before cores are committed, so this is a known risk rather
than a surprise discovered in phase 4.

**Decision:**
**Date:**
**Reasoning:**

---

## 3. The final similarity floor — RESOLVED 2026-11-09, values measured 2026-11-10

**Values are in `configs/cores.yaml`** under `floor_by_pass_fraction`, one mapping per
lead from target pass fraction to the Tanimoto achieving it. At the 25% target the ten
floors span 0.430-0.530, inside the 0.35-0.55 feasible window the probe found. Each was
verified on 2026-11-10 to reproduce 0.22-0.29 pass on the probe samples it was fitted
to, so the rule delivers equal tightness in probability as intended.

**Decision:** The floor is **not a single number shared across leads**. It is defined
per lead as a fixed **quantile of the frozen policy's own similarity distribution** for
that lead and core — the Tanimoto at which a stated fraction of best-of-N samples pass.
The quantile is a config field, identical for every lead and every arm; the numeric
floor it resolves to is per lead.

The curriculum schedule runs in the same quantile space, so both arms share one schedule
shape and differ only in whether it moves. Numeric floors are recorded per lead in
`results/<run_id>/` and reported as a table.

Full rationale, and the secondary common-numeric-floor robustness check that accompanies
it, are in `docs/01-design-decisions.md` change 4.

**Date:** 2026-11-09

**Reasoning:** The phase 3 probe shows the usable window is **lead-specific**. A single
numeric floor would be a loose constraint for one lead and unsatisfiable for another, so
"the same floor" would describe ten different experiments wearing one number. Matching
the quantile instead makes the constraint equally tight *in probability* across leads,
which is the quantity the comparison actually depends on.

This is compatible with the primary endpoint because the floor must be common **across
arms within a lead**, not across leads: the paired test compares arms on per-lead
numbers, and the floor is a within-lead nuisance parameter. Calibration uses the frozen
policy before any training, so it cannot be tuned to a result.

---

## 4. Docking program and receptor — OPEN

smina is the pragmatic choice. Still needed: which CDK2 PDB structure, how the box is
defined, and which redocking control validates it.

**Decision:**
**Date:**
**Reasoning:**

---

## 5. The curriculum schedule shape — OPEN, needed before phase 4+

Linear versus step. The final report ablates both, so this is a question of which is the
primary arm. Also open: the starting floor value and over how many updates it rises.
`docs/02` proposes a five-shape ablation (fixed, linear, two-stage, staircase,
loosening).

**Partly decided 2026-11-10:** a **loosening** arm is in, whatever the primary shape
turns out to be. Without it, a curriculum arm beating a fixed arm shows that moving the
floor helps, not that tightening it helps, and that is the claim. Recorded in the arms
tables in `CLAUDE.md` and the README.

**Still open:** primary shape, starting floor, number of updates.

---

## 6. Reward weights — OPEN, derived not guessed

Starting point roughly 3 for activity, 1 each for QED and SA, but these should be set
from the component distributions observed in the phase 4 best-of-N run. A component that
sits at 0.9 for every molecule the model produces contributes nothing regardless of
weight.

Also open: lambda, the coefficient on the ensemble standard deviation penalty.

**Decision:**
**Date:**
**Reasoning:**

---

## Verification items (not decisions, but must happen early)

- [x] **Ensemble standard deviation predicts test error.** Checked 2026-11-09: it
      barely does. Spearman(sigma, |error|) = 0.219, 95% CI [0.081, 0.347], and mean
      absolute error is flat across the lower four sigma-quintiles. The linear
      `mu - lambda*sigma` penalty was replaced with a threshold penalty engaging only
      above the top quintile.
- [x] **Reward is not trivially hackable.** Checked 2026-11-09: it was. The check
      builds two decorations per lead, a Michael acceptor and a lipophilic chain, so
      20 in all; four beat their lead's median, three of them Michael acceptors. A targeted electrophile gate was added (2.6% collateral
      against Brenk's 15.9%) and re-running best-of-N leaves no Michael acceptor
      surviving. One residual hole: the gate does not catch lipophilic chains.
- [ ] **Restate the hackability criterion against gate-passing samples.** "Beats the
      sampled median" is degenerate at a 25% pass target, where three quarters of
      samples score zero and the median is zero whatever the policy does. The three
      surviving lipophilic chains all beat a median of zero, so the current check
      cannot tell a real exploit from an artefact of the gate.
- [ ] **Fix best-of-N's sampling before quoting its pass rates.** `best_of_n.py` draws
      all `--n` samples in one generation batch under one seed, so realized pass rates
      scatter 0.16-0.71 around a 0.25 target. See `docs/02` step 5b.
- [ ] Boltz-2 runs on the actual CDK2 complex. The 24GB question is moot now that
      compute is not limited to one A10G; what matters is runtime per complex, since
      that sets how much of the candidate distribution can be scored.
- [ ] A trivial descriptor baseline (logP alone) does not reproduce most of the
      cross-scorer agreement. If it does, the primary metric is measuring the wrong
      thing.
