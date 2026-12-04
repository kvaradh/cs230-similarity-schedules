# Open questions

Decisions that could not be settled by writing code. Each one determines the shape of
the code, so settling it mid-build means rewriting. Each one is also a judgment call
where a plausible-looking wrong answer quietly breaks the experiment.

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
the tables are about tested assumptions rather than final results.

**RESOLVED 2026-11-25: replaced by CHEMBL84347.** All 22 backups were scored through the
adopted `reactive` gate; 20 are clean, and CHEMBL233554 and CHEMBL4777844 are disqualified
for the same alpha-aminonitrile/Michael-acceptor reason as the lead they would replace.
`select_leads.py` writes backups in rank order, so CHEMBL84347 is the next-ranked clean
candidate (rank 11, pActivity 6.53) and was taken on that basis. Choosing differently
now, on a criterion formed after seeing the list, would repeat the post-hoc selection
problem `docs/01` change 5 had to disclose about the SMARTS set. CHEMBL211514 is **not**
returned to the backup pool; it is disqualified, not deprioritized.

**The claim that a swap is "nearly free" was wrong, and this is the correction.** It was
costed at a core probe, a split rerun and a best-of-N rerun. It also costs a **surrogate
retrain**, because `held_out_from_surrogate: true` with `holdout_granularity: individual`
requires the lead's own row to be outside surrogate training, and **all 22 backups sit in
the `train` split**. There was no replacement that avoided this. Promoting one without
retraining would hand the policy a reward model that had memorized the new lead's
activity, in a project whose subject is surrogate exploitation.

Mitigating, and verified: the split diff is exactly 8 rows -- the two leads trading
places and three near-lead analogs following each -- and `val` and `test` are unchanged,
so the retrained surrogate is scored on the same test molecules as the published one.
What does change is every surrogate number in the milestone, since the surrogate is not
reproducible to better than ~0.04 RMSE. Watch the Spearman(sigma, |error|) = 0.219
calibration in particular: it is the whole justification for the threshold uncertainty
penalty, so if a retrain moves it the penalty design needs re-examining rather than
inheriting.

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

## 4. Docking program and receptor — PARTLY RESOLVED 2026-11-25

smina is the pragmatic choice. Still needed: which CDK2 PDB structure, how the box is
defined, and which redocking control validates it.

**Decision:** **AutoDock Vina**, with Boltz-2 as the second, mechanistically different
scorer. The receptor structure and box are **still open**.
**Date:** 2026-11-25
**Reasoning:**

smina is not installable on the development machine without a source build against Boost
and OpenBabel: there is no Homebrew formula and no conda or mamba present. `vina==1.2.7`
resolves cleanly from pip. Vina is the program smina forked from, so the mechanistic
contrast with Boltz-2 -- physics against learned, which is the whole point of pairing
them -- is unaffected, and the Warren et al. caveat about ranking close analogs applies
equally to both.

Rosetta was considered and rejected. It is a **third physics-based** scorer, so agreement
between Rosetta and Vina would be much weaker evidence than agreement between Vina and
Boltz-2; it costs minutes to hours per complex against Vina's seconds; and Warren et al.
gives no reason to expect it to be the exception on congeneric series. It belongs in
Future Work for selectivity or interface-energy analysis, not as an endpoint scorer.

Boltz-2 is **in**, not a stretch, and this is now sourced rather than asserted. See
`docs/01` change 1 as revised 2026-11-26: the cluster's published hardware table lists
the `gpu` partition's 42 GPUs as dual L40 (48 GB), single H100 NVL and dual RTX 6000
Blackwell nodes, so the smallest card available meets the NIM container's 48 GB minimum
and the memory risk in change 3 is closed. The oracle's time cost is immaterial against
a cluster with no per-user allocation. The primary endpoint therefore remains
agreement-conditioned rather than falling back to a single scorer.

**Still open, and the next thing to do in `src/eval/`:** which CDK2 PDB structure, how the
box is defined around the bound ligand, and the redocking control. `docs/04` Track B is
unambiguous that the redocking RMSD comes first -- a docking setup that cannot reproduce a
known crystal pose is not measuring binding, and nothing downstream of it means anything.
Add to that the 40-molecule oracle validation specified in `docs/01` change 1: the 10
leads and 30 near-lead analogs have measured pActivity spanning 4.23 to 9.48 and are held
out of surrogate training, so each scorer's competence on this target can be measured
before it adjudicates anything generated.

---

## 5. The curriculum schedule shape — RESOLVED 2026-11-25

Linear versus step. The final report ablates both, so this is a question of which is the
primary arm. Also open: the starting floor value and over how many updates it rises.
`docs/02` proposes a five-shape ablation (fixed, linear, two-stage, staircase,
loosening).

**Partly decided 2026-11-10:** a **loosening** arm is in, whatever the primary shape
turns out to be. Without it, a curriculum arm beating a fixed arm shows that moving the
floor helps, not that tightening it helps, and that is the claim. Recorded in the arms
table in the README.

**Resolved 2026-11-25.** Implemented in `src/policy/schedules.py`.

**Primary shape: linear.** It assumes the least. `cosine` and `step` are implemented
behind `--shape` so the ablation remains cheap if time allows, but `docs/04` cut the
five-shape ablation and three arms already answer the question being asked.

**Schedules move in pass-fraction space, not Tanimoto space.** This is the substantive
part. The floor that admits 25% of a lead's samples is a different Tanimoto number for
every lead (change 4 above), so interpolating Tanimoto directly would mean a different
constraint *tightness* per lead at the same point in training -- precisely the
comparability failure change 4 exists to prevent. The schedule interpolates the target
pass fraction and maps it through each lead's own measured `floor_by_pass_fraction`, so
the constraint is equally tight **in probability** across leads throughout the run.

**Starting floor: `p_start = 0.75`**, tightening to `p_end = 0.25` (the configured
`floor_pass_fraction`). Reasoning, and it is the dead-group argument rather than taste:
at G=8 a 75% pass rate leaves `(1-0.75)^8` = 0.0015% of groups dead, so the curriculum
starts with essentially the whole learning signal intact and arrives at the ~10% dead
rate the fixed arm pays for the entire run. 0.90 would start looser still, but it sits at
the edge of what the probe actually measured, so its floor would rest on the least
supported end of the interpolation; `floor_for_pass_fraction` clamps rather than
extrapolates for the same reason. 0.75 is interior to the measured range on every lead.

**Number of updates: the full run**, i.e. the floor traverses the interval across all
`--updates` steps rather than reaching the final floor early and holding. Holding at the
end would make the arm a hybrid of curriculum and fixed and blur what is being compared.

**`fixed` and `curriculum` end at the same floor**, so the comparison is between paths,
not destinations (`docs/00` section 7). `loosening` is `curriculum` reversed over the
same interval, which is what isolates direction from mere movement.

One asymmetry to state in the writeup rather than hide: `loosening` finishes training
under a looser constraint than the evaluation filter it is judged against, while
`curriculum` finishes matched to it. That is not a flaw in the control, it is the
hypothesis -- ending tight is the thing claimed to matter -- but a reader will notice it,
so name it first.

---

## 6. Reward weights — RESOLVED 2026-11-25, derived not guessed

Starting point roughly 3 for activity, 1 each for QED and SA, but these should be set
from the component distributions observed in the phase 4 best-of-N run. A component that
sits at 0.9 for every molecule the model produces contributes nothing regardless of
weight.

Also open: lambda, the coefficient on the ensemble standard deviation penalty.

**Decision (2026-11-24), SUPERSEDED:** `(activity, qed, sa) = (2, 1, 1.75)`, replacing
the `(3,1,1)` placeholder. **The committed weights are now `(3.25, 1, 2.0)`** --
re-derived 2026-11-27 against the retrained surrogate, and a fixed point under their
own derivation. `configs/reward.yaml` is authoritative; this line is the record of
what was decided at the time, not the current value.
**Date:** 2026-11-25. Numbers provisional pending the best-of-N re-run.
**Reasoning:** see `scripts/derive_weights.py`, which reproduces all of this.

The premise above turns out to be false, and that is the first finding. **No component
sits near its ceiling.** Across gate-passing phase 4 samples, 0.0% exceed 0.9 on activity,
QED or SA. So "weight is wasted on a saturated component" applies to none of them and
cannot be the basis for the derivation.

The right basis follows from the reward being a weighted **geometric** mean. Since
`log R = sum_k w_k log x_k / sum_k w_k`, component k's share of the variance of log R is
`(w_k/W)^2 Var(log x_k)`: **weight acts on spread in log space, not on the raw value.**

Spreads are measured on **gate-passing molecules only**. A gate failure scores zero
whatever its components say, so the weights shape only the variation among molecules that
clear the gates. Measured on all 1,000 samples instead, SA's log-spread inflates from
0.20 to 0.70 on a tail of near-zero values that the reward never distinguishes anyway,
which inverts the conclusion. The population matters more than the statistic here.

| component | sd(log x), gate-passing (n=501) |
|---|---|
| activity | 0.352 |
| QED | 0.455 |
| SA | **0.203** |

Share of log-reward variance:

| weights (act, qed, sa) | activity | QED | SA |
|---|---|---|---|
| (1,1,1) equal | 33.3% | **55.6%** | 11.1% |
| **(3,1,1) current** | **81.8%** | 15.2% | **3.0%** |
| (4,1,1) | 88.9% | 9.3% | 1.9% |
| **(2,1,1.75) solved** | **59.8%** | **25.0%** | **15.3%** |

Two things are wrong with the current placeholder. At `(3,1,1)` predicted activity takes
**82%** of the gradient and synthetic accessibility **3%**, so SA is very nearly inert:
the policy has almost no incentive to improve it, and the geometric mean protects only
against SA collapsing to zero, not against it drifting poorly. At equal weights the
opposite happens and QED takes 56%.

Since share is proportional to `(w_k sd_k)^2`, target shares `s_k` are delivered by
`w_k` proportional to `sqrt(s_k)/sd_k`. Asking for 60/25/15 -- activity as the objective,
the other two as live constraints -- gives **`(2, 1, 1.75)`**, achieving 59.8/25.0/15.3.

The counterintuitive part is that **SA needs more weight than QED**, because its
log-spread is the narrowest of the three. Equal weights do not mean equal influence under
a geometric mean, and that is the whole content of this question.

**Applied to `configs/reward.yaml` 2026-11-25**, with the derivation recorded there.
The 60/25/15 target is a judgement about what the reward should value -- activity as the
objective, QED and SA as live constraints -- and the data only converts that target into
weights. That judgement was signed off rather than derived.

**Still to re-verify.** The spreads rest on `bestofn_phase4`, which carries the
single-seed sampling bug and the pre-swap surrogate; both move the activity component.
**Rerun `derive_weights.py` after the best-of-N re-run and confirm activity still lands
near 60%.** If it has drifted far, the weights follow the data, not the other way round.

Lambda remains 0 with a threshold penalty instead (`docs/01` change 2, revised), resting
on the Spearman(sigma, |error|) calibration that the retrain may move.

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
- [x] **Hackability criterion restated against gate-passing samples.** Done
      2026-11-27: "beats the sampled median" is degenerate at a 25% pass target,
      where three quarters of samples score zero and the median is zero whatever the
      policy does. Against *gate-passing* samples the count is **3 of 8 eligible**
      before the electrophile gate and **0 of 5 after**, and the degenerate
      lipophilic-chain cases drop out as artefacts of a zero median. See `docs/04`,
      "The hackability criterion was degenerate".
- [x] **best-of-N's sampling fixed before its pass rates were quoted.** Done
      2026-11-25: `best_of_n.py` drew all `--n` samples in one generation batch under
      one seed, so realized pass rates scattered 0.16-0.71 around a 0.25 target. With
      `--gen-batch` the spread collapses from sd 0.311 to sd 0.041 around the target,
      and no floor was changed to achieve it. See `docs/02` step 5b.
- [x] Boltz-2 runs on the actual CDK2 complex. Confirmed: memory was never the
      binding constraint, and runtime per complex is what set coverage. It came in
      cheap enough to score every eval-filter survivor rather than a subset
      (`docs/01` change 7).
- [x] A trivial descriptor baseline (logP alone) does not reproduce most of the
      cross-scorer agreement. Checked: logP correlates with both scorers
      (rho 0.521 with Boltz-2, -0.558 with Vina), but partialling it out leaves
      -0.305 of the -0.507 cross-scorer correlation, so most of the agreement is not
      lipophilicity. `scripts/compute_endpoint.py: logp_baseline_agreement`.
