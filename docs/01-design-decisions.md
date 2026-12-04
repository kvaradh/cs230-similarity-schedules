# Design decisions and what changed since the proposal

The proposal was submitted Oct 13 2026. A design review in early November changed four
things. Each change is recorded here with its reasoning, because the CS230 milestone
template requires stating what changed and why, and because a change made in response to
a tested assumption is evidence of good practice rather than indecision.

## Change 1: the primary metric

**Was:** per-lead docking-score improvement over the starting lead.

**Now (revised 2026-11-27, before any arm has run):** per-lead **mean rank change**
relative to the starting lead, computed separately for each scorer, with paired tests
across leads and bootstrap confidence intervals. This is the quantity already named in
"Pre-registered secondaries" below, verbatim. The **agreement-conditioned fraction** --
the share per lead ranked above the lead by **both** Boltz-2 and docking -- is retained
as the **confirmatory** endpoint.

Rank change, not raw score delta, and deliberately so: Vina carries 0.3-0.6 kcal/mol
run-to-run variation (see the Warren et al. discussion below) and its score distribution
has a long tail, so a mean of raw deltas is both noisy and outlier-sensitive. A mean of
ranks is neither, and it is what was pre-registered. Raw score deltas remain secondary
descriptive metrics, as before.

**Coverage differs by scorer, and the primary respects that.** Vina is CPU-cheap and
scores *every* candidate clearing the lead's evaluation floor; Boltz-2 is scored on
top-k 25 only. So each scorer's per-lead mean is taken over the candidates that scorer
actually saw, and the two are reported side by side rather than pooled. The confirmatory
agreement endpoint is necessarily computed on the top-k 25 intersection, since that is
the only set both scorers cover.

**Why the primary moved from a fraction to a mean.** The agreement-conditioned fraction
is a rare-event proportion, and conditioning on two scorers makes it rarer
multiplicatively: at a per-scorer improvement rate q the joint rate is q^2, so q = 0.25
gives 6.25% and the empirically observed q ~ 0.13 gives 1.7%. Estimating a 2-6%
proportion from 25 candidates per lead, across 10 leads, leaves most per-lead values at
or near zero -- and a paired signed-rank test over mostly-tied pairs has very little
power. `results/bestofn_final2` shows this concretely rather than theoretically: the
count of top-25 candidates beating their own lead across the first five leads is
1, 25, 0, 0, 0.

A mean over the same candidates uses each one's magnitude instead of binarising at a
threshold where events are rare, so it extracts far more information from identical
experiments. Nothing about what is measured, scored or run changes.

**Why this is not metric-shopping.** Three reasons, and they matter more than the
statistics. The mean per-lead rank/score change was ALREADY pre-registered in this
document as a secondary (see "Pre-registered secondaries" below); this promotes an
existing commitment rather than inventing a metric after seeing results. The change is
dated and recorded **before any arm has been trained** -- the 800-run array had not been
submitted when this was written. And the agreement condition is not discarded: it stays
as the confirmatory endpoint, so the specificity argument that motivated it in the first
place is still tested, just not asked to carry the primary claim on 1.7% of candidates.

**What this costs.** Specificity. A mean improvement under one scorer is weaker evidence
than two mechanistically different scorers agreeing on the same molecule. That is the
trade, it is deliberate, and both numbers get reported.

**Why.** Docking is poor at rank-ordering within a congeneric series, which is exactly
what a tight similarity floor produces. Warren et al. (2006), evaluating 10 programs and
37 scoring functions on closely related analogs, found that no program or scoring
function made a useful prediction of binding affinity. Meanwhile Vina's own run-to-run
and pose-sampling variation sits around 0.3 to 0.6 kcal/mol, and the between-arm effect
we are trying to detect plausibly sits inside that band.

Building the primary endpoint on raw docking deltas therefore risks a result that cannot
distinguish "the schedule does not help" from "the instrument cannot see the difference."
A null result would be uninterpretable, which is the worst property an experiment can
have.

The agreement framing also converts a known weakness into part of the measured
phenomenon, since surrogate-versus-oracle disagreement **is** the overoptimization signal
this project is about.

**Watch out for:** two scorers can agree for boring reasons, for example both tracking
molecular weight or lipophilicity. Before relying on the agreement metric, compute the
agreement a trivial descriptor baseline (logP alone) would produce on the same molecules.
If logP reproduces most of it, the metric is not measuring what we think.

### Confirmed 2026-11-25, with the scorers named and top-k raised

The endpoint stands as written, and both counts that made Boltz-2 a stretch are
answered by the published hardware inventory rather than by assertion.

**Time: immaterial.** The cluster publishes no per-user compute allocation and schedules
by Slurm fair share, with priority decaying as a user consumes (the cluster's
documentation on its access model, read 2026-11-26). The oracle's 15-37 GPU-hours cost
queue position and nothing else.

**Memory: closed, by a wider margin than first claimed.** The cluster's published
hardware table lists the `gpu` partition as 24 nodes and 42 GPUs in three flavours --
12 nodes with dual **NVIDIA L40**, 6 with a single **H100 NVL**, 6 with dual **RTX 6000
Blackwell Server Edition**, every node with 384 GB of host RAM. The smallest card there
is the L40 at 48 GB, so an untyped `--gres=gpu:1` on `gpu` lands on at least 48 GB and
meets the NIM container's stated minimum; the other two are near 94-96 GB. Card
capacities are manufacturer specifications rather than published figures, so
`nvidia-smi` at the head of each job prints the real number.

Two corrections to this note, both recorded rather than quietly folded in. The 2026-11-25
version read "L40 nodes with 48 GB, above the 48 GB minimum", which was right about the
card and wrong in its arithmetic -- 48 GB *meets* a 48 GB minimum, it is not above it. A
revision on 2026-11-26 then over-corrected and withdrew the L40 claim entirely, reasoning
that the cluster's documentation named no GPU model for `gpu`; that was absence of
evidence in the tutorial pages, and the hardware table names all three. The original
claim was substantially correct and is reinstated.

**Scorers: AutoDock Vina** (physics-based, CPU, pip-installable) **and Boltz-2** (learned).
smina, specified originally, is not installable on the development machine without a
source build against Boost and OpenBabel; Vina is what smina forked from and the
mechanistic contrast with Boltz-2, which is the point of the pairing, is unaffected.
Rosetta was considered and rejected: it is a *third physics-based* scorer, so agreement
between it and Vina would be far weaker evidence than agreement between Vina and
Boltz-2, and it costs minutes to hours per complex for no gain on the claim.

**top-k raised from 10 to 25.** This is the substantive change and it addresses a power
problem the endpoint had as written. Agreement-conditioning takes an intersection: if each
scorer independently ranks roughly a quarter of top-10 candidates above the lead, the
intersection is about 6%, or **0.6 events per lead out of 10 candidates**. The per-lead
numbers entering the paired test would be tiny integers and the test would have almost no
power -- producing a null that means "the endpoint could not see it" rather than "the
curriculum does not work", which is the same uninterpretable-null failure this change was
made to avoid in the first place. At top-k 25 Boltz costs about 37 GPU-hours and the
resolution roughly doubles. Vina is CPU and effectively free, so it scores **every**
gate-passing candidate, not just the top-k.

**Validate both scorers before trusting either.** 40 molecules have measured CDK2
pActivity spanning 4.23 to 9.48 -- the 10 evaluation leads and their 30 near-lead analogs
-- and all are held out of surrogate training. Report each scorer's Spearman against
measured activity on that set, overall and within each lead's own family, before it
adjudicates anything generated. Three reasons: it is a gate, since a scorer that cannot
rank molecules whose activity is known cannot rank molecules whose activity is not; it is
a finding either way, because Warren et al. found docking poor at ranking close analogs,
so a weak Vina result on the near-lead families *supports* agreement-conditioning rather
than undermining it; and it partially addresses the memorization caveat in `docs/00`
section 8, which cannot be disproved but can be reported alongside measured performance
on this specific held-out set.

**Pre-registered secondaries**, so a sparse primary cannot leave the study with nothing:
each scorer's own rank-improvement fraction reported separately; per-lead mean rank change
under each scorer; the inter-scorer agreement rate, which is of interest in itself; and
the dead-group trace, which is mechanism evidence independent of the oracles entirely.

**Pre-registered controls:** Vina redocking RMSD on the crystal ligand, before anything
else, since a docking setup that cannot reproduce a known pose is not measuring binding;
the 40-molecule oracle validation above; and the logP-only baseline named in the paragraph
above this section.

**Pre-registered fallback:** if Boltz-2 fails validation or cannot be run, the primary
becomes Vina-only rank improvement, stated plainly as a deviation from this document
rather than quietly substituted.

Writing the secondaries, controls and fallback down **before any arm runs** is what
separates this from metric-shopping after the fact, and the commit date above is the
evidence of when it was fixed.

## Change 2: uncertainty-aware reward

**Was:** single D-MPNN, predicted activity entered directly.

**Now:** five-member D-MPNN ensemble, predicted activity entered as
`mean - lambda * std`.

**Why.** Reward model ensembles with conservative optimization are a published
mitigation for overoptimization (Coste et al., 2023), and the project's whole subject is
surrogate exploitation. A reward built without any defense against the pathology being
studied is internally inconsistent. The surrogate is small and frozen, so the ensemble is
cheap.

**This requires verification, not assumption.** Bin test-set predictions by ensemble
standard deviation and plot actual error per bin. If disagreement predicts error, the
penalty does real work. If it does not, the penalty is injecting noise and we need to
know before building a reward around it.

## Change 3: Boltz-2 promoted

**Was:** a spot check on the final top-k only.

**Now:** the primary held-out scorer, applied to top-k at initial, middle, and final
checkpoints, with docking as the second, mechanistically different scorer.

**Why.** On the protein-ligand benchmark subset that includes CDK2, Boltz-2 reaches
Pearson R around 0.66 at roughly 20 GPU-seconds per complex, comparable to open FEP and
far better than raw docking at ranking close analogs.

**Open practical risk.** NVIDIA's packaged NIM container states a 48GB minimum. The
open-source `boltz` pip package lists 24GB as its minimum with 80GB recommended. A CDK2
monomer plus a small ligand is a short sequence and should fit, but we are at the floor.
**Verify Boltz-2 runs within 24GB on the actual CDK2 complex in week 1**, before the
evaluation design depends on it. Fallback: rent an L40S (48GB) for the oracle passes
only, which total a handful of hours across the whole project.

## Change 4: the final floor is quantile-matched per lead, not one shared number

**Was:** a single final similarity floor, common to every lead and every arm. The
primary endpoint was phrased as "candidates satisfying the common final similarity
floor."

**Now:** the floor is a fixed **quantile** of the frozen policy's own similarity
distribution for each lead and core — the ECFP4 Tanimoto at which a stated fraction of
best-of-N samples pass. The quantile is one config value shared by every lead and every
arm; the numeric floor it resolves to differs per lead.

**Why.** The phase 3 bindingness probe shows the usable window is **lead-specific**
rather than a property of the target. Across leads at their best core, the floors that
neither admit nearly everything nor reject nearly everything spanned roughly 0.35 to
0.55, and at least one lead had no usable floor at any core size.

A single numeric floor therefore does not deliver the comparability it appears to. At
0.45 the constraint would be trivially loose for one lead and unsatisfiable for another:
some leads would be running an unconstrained optimization and others would receive zero
reward on every sample, which is the GRPO signal-starvation failure described in
`docs/00` section 6. Calling that "the same floor" would hide ten different experiments
behind one number. Matching the quantile instead equalizes how tight the constraint is
**in probability**, which is the quantity the arms' behaviour actually depends on.

**Why this does not weaken the primary endpoint.** The floor appears in two distinct
roles, and only one of them needs to be common:

1. *Training constraint* — the gate inside the reward during GRPO. This is the
   independent variable: fixed in one arm, rising in the other.
2. *Evaluation filter* — which candidates are admitted to oracle scoring.

For the comparison to be controlled, role 2 must be identical **across arms within a
lead**. It need not be identical across leads, because the paired test compares arms on
per-lead numbers (the fraction of candidates improved per lead), so the floor is a
within-lead nuisance parameter that cancels in the pairing.

Three properties keep this from becoming a free parameter:

* **Arm-independent.** Calibration runs on the frozen policy before any training, so it
  cannot be influenced by, or tuned to, an arm's outcome.
* **Pre-registered.** The quantile is fixed in the config and the probe supplies the
  quantile-to-Tanimoto mapping before the runs. Choosing a floor after seeing arm
  results would be a different and illegitimate procedure.
* **Fixed during the run.** The pass fraction at a fixed floor drifts as the policy
  trains. That drift *is* the mechanism this project studies, so floors are fixed from
  the frozen-model calibration and never recalibrated mid-run.

**Secondary robustness check (report both).** The primary analysis uses quantile-matched
floors. Alongside it, repeat the analysis with a **single common numeric floor** on the
subset of leads for which that floor is usable, and report the two results together. If
the conclusion holds under both, the parameterization did not manufacture it; if they
disagree, that disagreement is a finding about how sensitive the effect is to constraint
tightness and is reported as such rather than resolved by choosing the friendlier
number. State the number of leads each analysis rests on, since the common-floor subset
will be smaller and correspondingly less powered.

**Consequence to act on.** A lead with no usable floor at any core size cannot host the
experiment. Such leads are re-cored or replaced from the backup pool
(`configs/evaluation_leads_backups.txt`) rather than carried with a floor that cannot
bind, and the substitution is recorded.

## Change 6: Vina failed its own validation gate, so Boltz-2 carries the primary

**Dated 2026-11-27. Recorded before any arm result has been looked at.** The 800-run
array was still executing and no candidate had been scored when this was written. What
follows is a statement about the *instrument*, measured on held-out molecules with known
activity, and is independent of the arms by construction.

**The measurement.** Change 3's gate -- *a scorer that cannot rank molecules whose
activity is known cannot rank molecules whose activity is not* -- applied to Vina on the
same 40 held-out molecules Boltz-2 passed on (10 `eval_lead` + 30 `near_lead`, pActivity
4.23-9.48), at exhaustiveness 32, at both candidate boxes:

| box | Spearman(Vina, pActivity) | p | partial rho, size controlled | p |
|---|---|---|---|---|
| 2.5 A/side (2,857 A^3) | **+0.0702** | 0.667 | +0.0475 | 0.771 |
| 5.0 A/side (7,165 A^3) | **+0.1221** | 0.453 | +0.1029 | 0.528 |

A working scorer gives a *negative* rho here, since more negative Vina means tighter
binding. Both are positive, both are far from significance, and both survive to the
partial correlation. **Vina cannot rank these molecules by activity.** For comparison,
Boltz-2 on the identical set: **-0.4380, p = 0.0047**.

**What Vina does track: size.** rho(heavy atoms, Vina score) is -0.4079 (p = 0.0090) in
the tight box and -0.5514 (p = 0.0002) in the wide one, while rho(heavy atoms,
pActivity) is -0.0661 (p = 0.69). Vina's scores are substantially a function of how many
atoms a molecule has, and molecular size does not predict activity in this series. A
reward or endpoint leaning on Vina's magnitudes would partly be rewarding size.

**This is not a broken setup, and that distinction is the whole reason the redocking
control exists.** At this exact box the control reproduces the crystal pose to a median
**core RMSD of 0.24 A** over five seeds. Pose prediction works; affinity ranking does
not. That is a well-documented property of docking scoring functions rather than a
defect here, and both halves are now measured rather than assumed.

**It is also the pre-registered risk, materialising.** Change 1 already said it, citing
Warren et al. (2006) on 10 programs and 37 scoring functions over closely related
analogs: no program or scoring function made a useful prediction of binding affinity.
The reason Change 1 moved the primary off raw docking deltas was exactly this -- that
"a null result would be uninterpretable, which is the worst property an experiment can
have." The instrument has now been measured and the prediction was right.

**What changes.** Nothing about what is computed. `scripts/compute_endpoint.py` already
computes the primary separately per scorer, as Change 1 requires. What changes is what
may be *claimed*:

1. **Boltz-2 carries the primary claim.** It is the only scorer that passed its gate.
2. **The Vina arm of the primary is reported but explicitly uninterpretable as evidence
   about activity.** It is not deleted -- suppressing a pre-registered endpoint because
   it came out uninformative would be worse than reporting it -- but no conclusion rests
   on it, and its size dependence is reported beside it.
3. **The confirmatory agreement endpoint is reported as compromised.** Agreement between
   a working scorer and an uninformative one does not add specificity; it adds noise and
   a size bias. Change 1's "Watch out for" anticipated the mechanism (two scorers
   agreeing for boring reasons) and `compute_endpoint.py` computes the logP baseline for
   it. The agreement number is reported with that caveat attached, not as support.
4. **Vina keeps two honest, narrower roles**: generating poses, which it demonstrably
   does well (0.24 A), and serving as a size-confound detector, since its strong,
   measured size dependence makes it a useful probe of whether a result tracks atom
   count.

**Why this is legitimate and not metric-shopping.** The decision is dated, it is
recorded before any arm output was examined, and it rests on a scorer-validation
experiment run on molecules with *measured* activity that are not part of the
comparison. Discovering before an experiment that one of two thermometers does not
respond to temperature is not a choice about the hypothesis. The pre-registered endpoint
is unchanged; only the weight placed on each scorer's version of it changes, and the
reason is published here with the numbers.

**What it costs, stated plainly.** The specificity that made the agreement endpoint
attractive in the first place is gone, and the study now rests on a single working
oracle whose own limitations are documented in Change 3 -- including that all 40
validation molecules are measured compounds, hence in ChEMBL, hence in Boltz-2's
training corpus, which makes -0.4380 an optimistic ceiling for novel generated
molecules. The honest summary is that this project can report a per-lead rank change
under one validated scorer with a known leakage caveat, not a two-scorer consensus.

## Change 5: a structural-alert validity gate, and what it disqualifies

**Was:** four reward components combined as a weighted geometric mean, gated only
by the similarity floor.

**Now:** a second validity gate on structural alerts, applied exactly like the
similarity floor. A flagged molecule scores zero. This is a gate, not a fifth weighted
component: there is nothing here the policy can trade off against predicted activity,
so the four-component limit in CLAUDE.md stands.

**Why.** The phase 4 hackability check found the reward preferring hand-built Michael
acceptors to its own sampled median on three of ten leads. Reweighting cannot fix that.
Each weighted component independently rated those molecules acceptable -- the surrogate
read the extended conjugation as potency, SA correctly called a vinyl ketone easy to
make, QED tolerated it -- so the geometric mean had no near-zero term to collapse and no
weight vector would have rejected them.

Measured over the 1000 best-of-N samples:

| Gate | Hacks beating median | Legit. rejected | Leads rejected |
|---|---|---|---|
| none | 4 | 0.0% | 0 |
| PAINS | 4 | 2.4% | 0 |
| Brenk | 0 | 15.9% | 1 |
| PAINS + Brenk | 0 | 17.2% | 1 |
| **targeted electrophiles** | 1 | **2.6%** | 1 |

Full Brenk closes the hole but costs six times the collateral, because it also flags
what is merely unfashionable (long chains, nitro groups) rather than reactive. The
adopted set targets covalent-warhead chemistry directly: Michael acceptor, acyl halide,
alkyl halide, epoxide, aldehyde, isocyanate, aziridine, cyanamide, alpha-aminonitrile.

**On how this filter was built, stated plainly.** The SMARTS set was written *after*
seeing that Brenk rejected CHEMBL211514, and its first version omitted that lead's
warhead. A filter designed after learning which lead a stricter filter rejects, omitting
that lead's group, invites exactly the suspicion it would have to defuse. The omission
was chemically arbitrary -- the set already contained epoxide and aziridine -- so the
class was added rather than justified.

Adding it required getting the chemistry right rather than the label. Brenk reports the
hit as "cyanamide", but the group in CHEMBL211514 is N-CH2-C#N, an **alpha-aminonitrile**,
not N-C#N. A literal cyanamide SMARTS does not match it, so a filter extended on the
strength of Brenk's label alone would have left the lead standing. Both classes are
included; a general nitrile match is deliberately excluded, since aryl nitriles are
common and benign and matching them would flag 9.7% of samples and reject a second
lead for an ordinary nitrile.

**Consequence: CHEMBL211514 is disqualified.** It cannot clear its own reward, so it
cannot host the experiment. It is retained for the milestone, where the lead set is not
load-bearing, and its replacement from `configs/evaluation_leads_backups.txt` is
**pending**. The deadline is firm: a swap is nearly free until phase 4+ training runs
begin, because those key to the lead set. After that it is not.

**Residual limitation.** One construct still beats its lead's median, a lipophilic chain
scoring 0.165 against a median of 0.000. That comparison is degenerate: at a floor
calibrated to 25% pass, over half of each lead's samples fail the gate, so any non-zero
reward beats the median. The criterion in `docs/02` should be restated against
gate-passing samples before it is used again.

## Change 8: a third scorer was added and also failed its gate

**Dated 2026-11-29. The epistemic position here is weaker than Change 6's and the
difference matters.** Change 6 was recorded before any arm result had been looked at,
which is what makes it a statement about an instrument. This one is not: MM-GBSA was
added *after* the primary endpoint had been computed and read, specifically to try to
repair the agreement-conditioned endpoint that Change 6 left compromised. A scorer
introduced to rescue a result is a scorer with a motive, so what protects this entry is
that the gate was fixed in advance --- the same 40 held-out molecules, the same
one-sided test at alpha 0.05, the same size-confound check --- and that the outcome is
reported whichever way it fell. It fell against us.

**Why MM-GBSA and not something else.** Vina failed at affinity ranking while
reproducing the crystal pose to 0.24 A median core RMSD. Good poses with a useless score
is the situation rescoring exists for, and the poses were already paid for. It also
mattered that MM-GBSA is physics: `vina_gate.py` already notes that the 40 gate
molecules are measured compounds, hence in ChEMBL, hence in Boltz-2's training corpus,
which makes Boltz's -0.4380 an optimistic ceiling. The leg that was supposed to be
leakage-free was the one that failed, and a physics rescorer would have restored it.

**The measurement.** Single-trajectory MM-GBSA on Vina's own top pose: dG = G_complex -
G_receptor - G_ligand, all three evaluated at one minimised complex geometry so that
protein- and ligand-internal terms cancel exactly. GAFF-2.11 with AM1-BCC charges,
ff14SB protein, OBC2 implicit solvent, receptor heavy atoms restrained at 10
kcal/mol/A^2, no entropy term.

| | Spearman vs pActivity | p | n | unscored |
|---|---|---|---|---|
| Boltz-2 | **-0.4380** | 0.0047 | 40 | - |
| Vina (2.5 A box) | +0.0702 | 0.667 | 40 | 0 |
| MM-GBSA, Vina's top pose only | -0.0330 | 0.840 | 40 | 0 |
| MM-GBSA, best of 10 poses | **-0.1023** | 0.530 | 40 | 0 |

The first MM-GBSA row is **superseded and reported only for the comparison**; see the
pose-selection subsection below. Neither row passes.

Partial rho controlling for heavy-atom count is -0.0247 (p 0.880), so unlike Vina there
is no size confound to blame --- and no signal either. rho(heavy atoms, MM-GBSA dG) is
+0.1294 (p 0.426).

**The two failed scorers do not agree with each other.** rho(Vina, MM-GBSA) = -0.0467 on
*identical poses*. That is worth stating because it rules out the tidier explanation:
they are not both measuring one shared wrong thing such as molecular size, they are
independently uninformative about this series.

**The first MM-GBSA run had a defect, and correcting it mattered.** It scored only
Vina's *top* pose. Vina's ranking is the thing that failed this same gate, so that handed
the rescorer a geometry chosen by an instrument already measured to be uninformative --
a flaw in the test rather than in the method. Rescoring the best of ten poses per
molecule instead:

| | Spearman vs pActivity | p |
|---|---|---|
| Vina's top pose only | +0.0257 | 0.875 |
| best of 10 poses | **-0.1023** | 0.530 |
| best of 10, restrained re-run | -0.0737 | 0.651 |
| best of 10, unrestrained | -0.0156 | 0.924 |

Vina's top pose was **not** the best MM-GBSA pose for **26 of 40** molecules, and
correcting it moved the correlation from the wrong sign to the right one.

**A figure quoted here earlier is withdrawn.** This entry previously reported -0.4924 on
the ten `eval_lead` molecules and called it comparable to Boltz-2's -0.4380. Re-running
the identical protocol gave -0.1337, and the unrestrained arm -0.1033. The original
number was noise on ten points and should not have been stated. What follows is why it
moved.

**The gate still fails, and the pose spread is the reason to distrust the method here
regardless of the correlation.** Across ten plausible poses of the *same* molecule the dG
spread is a median of **18.46 kcal/mol** and a maximum of 33.81. A calculation whose
answer moves by 18 kcal/mol depending on which pose it is handed does not have a stable
per-molecule number, whatever rank correlation it achieves on 40 of them. That is a
stronger objection to using it as an oracle than the p-value is.

**The credit for this belongs to the question that prompted it**, which was whether the
*test* rather than the scorers was at fault. Three ways it could have been were checked
and two are cleanly ruled out: the gate is not a narrow-dynamic-range problem (within-
family activity spread is a median of 3.01 log units) and not primarily a
cross-chemotype one (the spread of family means is 0.48 sd, so most of the range is
within-series, the easier regime). Label noise is real but not the explanation: median
replicate std is 0.518 log units against ~3 log units of signal, and restricting to the
13 molecules with repeat measurements does not rescue either scorer. Pose selection was
the one real defect of the four, and it was mine.

**The scorer is not reproducible, and that is the reason to stop.** Two runs at
identical settings -- same flags, same seed, same ten poses -- on 40 molecules:

| | |
|---|---|
| Vina top score identical | 40/40 |
| same best pose chosen | 32/40 |
| median \|dG\| difference | 0.35 kcal/mol |
| max \|dG\| difference | **7.01 kcal/mol** |

Docking is deterministic, so the input is fixed; the energies are not. The minimiser
reaches different local minima because the surface is rough, and different thread counts
and CPU models are enough to change which. The gate statistic consequently moves from
-0.1023 to -0.0737 overall, and from -0.4924 to -0.1337 on the ten leads -- further than
any effect it is meant to resolve. This is the same class of limitation already recorded
for the surrogate, whose test RMSE moves by up to 0.04 under identical seeds.

**The decomposition says which half fails, and it replicates.** Splitting dG into the
gas-phase interaction energy and the solvation change, in two arms differing only in the
receptor restraint:

| arm | rho(dG) | gas-phase | solvation | size | receptor RMSD |
|---|---|---|---|---|---|
| restrained, 10 kcal/mol/A^2 | -0.0737 | **-0.1773** | **+0.1147** | -0.0555 | 0.30 A |
| unrestrained | -0.0156 | **-0.2162** | **+0.1933** | -0.2975 | 0.76 A |

The interaction energy carries what signal exists and the solvation term carries the
opposite sign, so adding them cancels. Both arms agree on direction and magnitude, which
is what makes this a finding rather than another single-run number.

**Relaxing the receptor makes it worse.** The unrestrained arm moves the protein 0.76 A
-- real induced fit, not a wrecked structure -- and that relaxation lets larger ligands
carve out more favourable pockets, so the score starts tracking molecular size
(-0.2975, p 0.062) where the restrained arm had no size dependence (-0.0555, p 0.73).
That is the failure mode Vina already has.

**This is where the physics work stopped, by decision.** Not because a p-value missed,
but because the method is irreproducible at the precision required, the failing component
is identified, and the fix the diagnosis points to is not more sampling: ensemble
averaging reduces variance from point-sampling a rough surface and cannot remove a
systematic sign error in a solvation model. A different solvation treatment (MM-PBSA,
another GB variant) is the indicated direction and is left to future work.

**What this does and does not license.** It bounds the protocol, not the method. This was
the cheapest MM-GBSA there is: one minimised snapshot, implicit solvent, no entropy,
ten of Vina's twenty poses, and a receptor restrained at 10 kcal/mol/A^2 that cannot
relax into an induced fit. An
ensemble protocol over short MD typically does better, and alchemical FEP is a different
accuracy tier again --- CDK2 is itself a standard FEP benchmark target. The honest claim
is "cheap physics does not rank this series", not "physics cannot".

**What changes.** Nothing about the primary, which was already Boltz-2 alone. The
agreement-conditioned confirmatory endpoint stays compromised and is still reported as
such; it now has two failed candidate partners rather than one. The report states the
scoreboard as three scorers through one gate with one pass, which is a more useful fact
about structure-based scoring on close analogs than a single failure was.

**Cost, for the record.** One afternoon, one 16-core CPU job, and a smoke test that
earned its place by catching three defects before the full run: pose recovery silently
returning None through `Chem.MolFromPDBBlock` (Vina names every carbon `" C  "`), GBn2
rejecting a trimethylsilyl group for a radius outside its neck table, and the runtime
being dominated by parameterisation rather than minimisation, which decided CPU over GPU.
See `scripts/mmgbsa_gate.py`.

## Change 7: Boltz-2 scores every survivor, not a 25-molecule subset

Decided **2026-11-27**, and the date is load-bearing. At the time of this change the
production arm array was at 151 of 800 runs and **no production Boltz score had been
read**. The only Boltz output in existence was the 71-molecule cell-0 pipeline check,
whose purpose and limits are recorded in `docs/04` ("one cell, no test"). This change
is therefore pre-results in the sense that matters: it cannot have been chosen because
of how the arms were ordering.

**Was:** Boltz-2 on a reproducible random 25 candidates per (lead, arm), seeds pooled
-- about 2,010 complexes and ~13 GPU-hours. Per-seed coverage, 25 per (lead, arm,
seed), was costed at roughly 20,000 complexes and ~128 GPU-hours and rejected as
unaffordable.

**Now:** Boltz-2 scores **every distinct eval-filter survivor**. There is no subset.

**Why the old budget was wrong.** It scaled cost with *sampled rows*. Scoring is
deduplicated on canonical SMILES, so cost scales with *distinct molecules*, and the
policy's mode collapse makes those two quantities differ by more than an order of
magnitude. Measured over the first 151 runs (2 seeds x 10 leads):

| quantity | value |
|---|---|
| surviving candidate rows, all 3 checkpoints | 147,347 |
| distinct survivor molecules | **2,417** |
| distinct, initial / middle / final | 918 / 1,581 / 1,156 |
| new molecules contributed per run | 0.9 to 25.9 |
| distinct survivors per (lead, arm), final | mean 59.4, median 56, max 143 |

Extrapolating to 800 runs with saturation gives roughly **5,000-8,000 distinct
molecules**. At the rate measured in the cell-0 run (71 complexes in 18.6 min, ~16 s
each) that is about **22-36 GPU-hours**, or 3 to 5 hours across the 8 GPUs the per-user
cap allows. Full coverage is still cheaper than the per-seed subset estimate it
replaces, and it covers all three checkpoints rather than the final one only.

The distinct count is what to budget against, not the row count: the eval-filter
survivor rows number 147,347 across the three checkpoints, 61 times the distinct
molecule count. Scoring is deduplicated on canonical SMILES, so the oracle sees each
molecule once however many runs, arms, seeds and checkpoints produced it.

**What it buys, in order of importance.**

1. **Subset selection stops existing.** The previous unit had to answer "which 25?",
   and answering it wrong was actively harmful: top-k by surrogate reward sent a third
   as many distinct molecules to the oracle and made the arms *less* distinguishable
   (mean pairwise Jaccard 0.54 against 0.31 for a random draw), because it conditioned
   selection on the very quantity the policy over-optimised. The random draw was the
   fix. Scoring everything removes the question rather than answering it.
2. **Per-seed resolution, free.** Every seed's survivors are scored, so between-seed
   variance within a (lead, arm) becomes measurable instead of pooled away. The paired
   test over the ten leads goes from ten single numbers to ten numbers with known
   noise, and the seed and arm variance components can be separated.
3. **It matches the coverage standard already granted the other scorer.** This document
   already says Vina, being CPU, scores every gate-passing candidate rather than a
   top-k. Boltz now does the same -- which matters because Change 6 left Boltz carrying
   the primary alone.

**The honesty conditions, both mandatory.** The pre-registered pooled random-25
endpoint is still computed and still reported, as a strict subset of the scored set and
at no extra cost. Reporting both is what distinguishes a coverage upgrade from endpoint
shopping: if the two disagree, that is a finding about estimator variance and it gets
said. And the change is recorded here, dated, ahead of the scores, rather than
reconstructed afterwards.

**What coverage cannot fix.** Distinct survivors per lead range from **14**
(CHEMBL418985, across 15 runs) and 18 (CHEMBL3648123) to 228 (CHEMBL5950534). Oracle
budget cannot manufacture diversity the policy never generated. Those leads stay thin
at any coverage, their per-lead estimates rest on very few molecules, and that is a
result about mode collapse under a similarity floor -- not a budget artifact. It is
reported as such, and it is a reason the per-lead paired test is the right test: a lead
that collapsed contributes one weak observation rather than silently dominating a pooled
average.

## Why the curriculum is needed, as a number

`docs/00` section 6 argues that a tight similarity floor starves GRPO of signal: if every
member of a group fails the gate, every reward is zero, every advantage within the group
is zero, and the update teaches nothing. The phase 3 and phase 4 measurements turn that
argument into a quantity.

For group size `G` and gate pass probability `p`, a group is dead with probability
`(1 - p)^G`:

| pass rate `p` | G=4 | G=8 | G=16 |
|---|---|---|---|
| 0.90 | 0.0% | 0.0% | 0.0% |
| 0.50 | 6.2% | 0.4% | 0.0% |
| 0.25 | 31.6% | 10.0% | 1.0% |
| 0.16 | 49.8% | 24.8% | 6.1% |
| 0.10 | 65.6% | 43.0% | 18.5% |
| 0.05 | 81.5% | 66.3% | 44.0% |

> **These rates are SUPERSEDED and are not recomputed here.** They derive from the
> single-seed best-of-N pass rates, which `docs/04` showed were a sampling artifact: the
> committed multi-seed baseline (`bestofn_final2`, N=2000/lead) gives pass rates of
> 0.1315-0.3600, mean 0.2690, against the 0.16-0.71 scatter these assumed. The mean
> dead-group rate survives roughly; **the range widens**, because the worst lead's pass
> rate is lower than assumed here. The figures below are left as the record of what the
> argument was built on, and the number quoted in the report is regenerated from
> `bestofn_final2` by `scripts/emit_numbers.py` rather than typed from here.

At the measured best-of-N pass rates, at a group size of 8 (this project's planned
setting and the TRL default; DeepSeekMath itself uses 64), dead-group rates
run from 0.0% (CHEMBL3648123, p=0.92) to **36.0%** (CHEMBL5950534, p=0.12), averaging
8.6% across the ten leads. So at a floor tight enough to bind, more than a third of
updates would carry no gradient at all for the hardest lead.

This is the quantitative case for the curriculum, and it is stronger than the
exploration argument. A floor that starts loose keeps `p` high and groups alive while the
policy learns what the reward responds to; tightening later works because by then the
policy produces molecules that pass anyway. The fixed-floor arm pays the dead-group tax
for the whole run. Reporting this table alongside the arms' results makes the mechanism
checkable rather than asserted.

## Novelty position (state this plainly, do not oversell)

Guo et al. (2022, Nature Machine Intelligence) already used a Tanimoto similarity
curriculum in REINVENT. Theirs is a **discrete two-stage** design: the agent must reach a
Tanimoto score threshold (0.5 "low" or 0.8 "high") as its objective before advancing to
the production docking objective.

The delta here is:

1. A hard **gating floor** that tightens continuously inside a single GRPO objective,
   rather than a scoring objective passed in discrete stages.
2. Instantiated in GRPO on a SAFE chemistry language model, rather than REINVENT's RNN
   with REINFORCE.
3. Framed and measured as a surrogate-overoptimization question against held-out scorers.

The direction is also arguably opposite: Guo trains for similarity first and then
releases to the real objective; this project explores first and then constrains.

Cite Guo and state the delta explicitly. Do not let a reviewer find it first.

Related work that must also be cited: RePO (ICLR 2026), which uses vanilla GRPO as an
RLVR baseline it outperforms and notes GRPO yields sparse rewards under similarity
constraints; the REINVENT / LibINVENT / Link-INVENT scaffold-decoration line; and the
RLVR-for-molecules line.

**Baseline strength caveat.** Because RePO reports beating vanilla GRPO, "fixed-threshold
GRPO" is a baseline stronger methods are known to beat. In this design it is not a
strawman, it is the matched control isolating the single variable of interest, and that
is the right comparison for the hypothesis. But if the pilot shows plain GRPO stalling
under the constraint, consider testing the schedule on top of a reference-guided
optimizer instead.

## Deliberately excluded

**An anti-target (CDK1) term in the reward.** Selectivity over CDK1 is the real
medicinal chemistry challenge for this target class, and a realistic reward would include
it. It is excluded because it is orthogonal to the hypothesis, it adds a confound (a
curriculum win would become hard to attribute), and every added component is another
surface for the policy to game.

**Instead:** train the CDK1 surrogate anyway, since it reuses the entire pipeline, and
report predicted selectivity as a secondary *evaluation* outcome. Whether selectivity
degrades under single-objective optimization is interesting either way.

General principle: things the policy should achieve go in the reward; things we want to
know about go in the evaluation.

## References for these decisions

- Warren et al., *A Critical Assessment of Docking Programs and Scoring Functions*,
  J. Med. Chem. 2006, 49, 5912-5931.
- Coste, Anwar, Kirk, Krueger, *Reward Model Ensembles Help Mitigate Overoptimization*,
  arXiv:2310.02743.
- Guo et al., *Improving de novo molecular design with curriculum learning*,
  Nat. Mach. Intell. 2022, 4, 555-563.
- Gao, Schulman, Hilton, *Scaling Laws for Reward Model Overoptimization*,
  arXiv:2210.10760.
- Passaro, Corso, Wohlwend et al., *Boltz-2*, bioRxiv 2025.
- Noutahi et al., *Gotta be SAFE*, Digital Discovery 2024, 3, 796-804.
- Shao et al., *DeepSeekMath* (GRPO), arXiv:2402.03300.
- RePO, *Reference-guided Policy Optimization for Molecular Optimization via LLM
  Reasoning*, arXiv:2603.05900 (ICLR 2026).
