# Endgame plan

> **THE OPERATIVE PLAN, and the project's run log.** Written 2026-11-17 and appended
> since, newest material last. The planning sections near the top have expired -- several
> items they cut were later reinstated, and the arm count they assume (90) became 800.
> The value is below them: what each measurement actually showed, including the ones that
> refuted the reason they were run. Figures attributed to `bestofn_final` or other
> generation-2 runs are superseded; `results/README.md` says which generation may be
> quoted.

Written 2026-11-17. **17 days to the final report (Dec 4), 22 to the poster (Dec 9).**

This supersedes the scope in `docs/02` "After the milestone" for anything that competes
for time. That section was written when compute stopped being the constraint but before
the clock became one. **Implementation time, not compute, is now the binding
constraint.**

## The deliverable

Final report: **5 pages** excluding references, contributions and appendix. Sections
fixed by the template: Introduction, Related work, Dataset, Methods, Experiments and
Results, Conclusion/Future Work/Code, Contributions, Appendix.

Two things the milestone did not have to satisfy:

- **A GitHub link is required** in the report. The repo is private; decide by Dec 1
  whether to make it public or share with graders.
- **The appendix does not count toward the page limit.** Full hyperparameter tables,
  per-lead results and extra figures go there, which takes pressure off the 5 pages.
  Confirmed against the course project page on 2026-12-04: "at most 5 pages long,
  excluding references, contributions, and the appendix". **But the same page adds
  that TAs may not read the appendices, so all important information must be in the
  main report.** So the appendix is free space for protocol, tables and provenance,
  and no body claim may depend on it to be understood or believed. Checked on
  2026-12-04: all eleven appendix pointers in `final.tex` state the number or the
  conclusion inline and send only the protocol onward.
- **The code goes to Gradescope as well as GitHub.** The course page requires both a
  link in the report and a code submission on Gradescope, which was not recorded here
  before. The Gradescope copy is what graders actually open, so a private repo does
  not block the grade -- it only makes the link in the report dead for other readers.

## What the grade actually needs

The template asks: compare methods on the same held-out data, analyse where the method
succeeds or fails and why, discuss unexpected findings and limitations.

**The curriculum does not have to win.** A clean, matched comparison that comes back
null, analysed honestly, scores well against that rubric. A messy comparison that
happens to favour the curriculum does not. Every scoping decision below follows from
that.

## Critical path

Everything else is optional. In order, each step gating the next:

1. GRPO loop runs end to end on one lead
2. Arms run across leads and seeds
3. A held-out scorer exists to judge the output
4. Paired analysis across leads
5. Five pages written

## Cut from the `docs/02` plan

Keep these on the Future Work list in the report rather than attempting them:

**Three of these were later REINSTATED** -- Graph-GA, 10 seeds and full oracle
coverage all shipped, because cluster access removed the compute constraint this table
was written under. The table is the record of what was triaged on 2026-11-17, not a
description of the final experiment; the arm count below (90) is likewise superseded by
the 800-run array.

| Item | Why cut | Outcome |
|---|---|---|
| Graph-GA baseline | New implementation and integration; answers a question adjacent to the claim, not the claim | **REINSTATED 2026-11-28** -- 100 runs, median 19,678 of 20,000 distinct evaluations |
| Five-shape schedule ablation | Each shape multiplies run and analysis time; three arms already answer the question | Cut; three shapes (linear/cosine/step) shipped |
| 20-30 leads | Each added lead needs a core probe and commit; the probe leaks memory and wants one process per lead | Cut; stayed at 10 |
| 10+ seeds | Start at 3. Scale up only if a run turns out to be cheap | **REINSTATED** -- 10 seeds, 800 runs |
| Oracle scoring beyond top-k | Only if the oracle lands early | **REINSTATED** -- every eval-filter survivor (`docs/01` change 7) |

**Kept, because it costs a config and not code:** the loosening arm. Without it, a
curriculum arm beating a fixed arm shows that moving the floor helps, not that
tightening does, and that is the claim.

## Decision needed now: the primary endpoint — DECIDED 2026-11-25

The endpoint in `docs/01` is **agreement-conditioned** rank improvement: a candidate
counts only when **both** Boltz-2 **and** docking rank it above the lead. Neither
scorer exists yet. `src/eval/` is empty, smina is not installed, and there is no
prepared receptor.

If only one scorer lands, **the primary endpoint as defined cannot be computed.**

Options, in order of preference:

- **(a) Docking first, Boltz-2 as a stretch.** Get smina working and validated, then
  add Boltz-2 if Phase 2 finishes early. If Boltz-2 does not land, restate the endpoint
  as single-scorer rank improvement and say plainly that the agreement condition was
  not achieved. Defensible when stated.
- **(b) Both, in parallel with the runs.** Higher risk; Boltz-2 is unvalidated here.
- **(c) Redefine to single-scorer now** and record the change in `docs/01`.

**Recommended: (a).** Decide by Nov 18, because it determines what `src/eval/` has to
contain.

**Decided 2026-11-25: none of the above -- the endpoint stands as originally written,
with Boltz-2 kept in.** Option (a) was recommended on 17 Nov because Boltz-2 was a
stretch on memory and time. Both reasons went away, and as of 2026-11-26 both are
sourced to the cluster's published hardware table rather than asserted: the `gpu`
partition's smallest card is the L40 at 48 GB, which meets the container's stated
minimum, and the cost is immaterial against a cluster with no per-user allocation. So
the primary stays **agreement-conditioned** rather than degrading to a single scorer.

Two changes to the endpoint as written, both recorded in `docs/01` change 1:

- **Scorers are Vina and Boltz-2.** smina needs a source build on this machine; Vina is
  what smina forked from and the physics-against-learned contrast is unaffected. Rosetta
  rejected as a redundant third physics scorer.
- **top-k raised 10 -> 25.** Agreement-conditioning takes an intersection, so at top-10
  the primary would have carried roughly 0.6 events per lead and almost no power -- an
  uninterpretable null by a different route than the one change 1 was written to avoid.

Plus pre-registered secondaries, controls and a fallback, fixed before any arm runs. The
one thing that must happen first in `src/eval/` is the **Vina redocking control**: a
setup that cannot reproduce a known crystal pose is not measuring binding. Then the
40-molecule oracle validation, since both scorers should be shown competent on molecules
whose activity is measured before either adjudicates molecules whose activity is not.

Still open and now the only blocker: **which CDK2 structure and how the box is defined**
(`docs/03` question 4).

---

# Schedule

## Phase 0 — Unblock (Nov 17-18, 2 days)

Nothing here is hard; all of it blocks something later.

- [x] `pip install trl peft` into the venv. **Done 2026-11-25** (see Phase 0 results).
- [x] Replace CHEMBL211514. **Done 2026-11-25:** CHEMBL84347, probed, cored, floor
      0.5132, splits rerun, `eval_lead = 10`, and the surrogate retrained because every
      backup sat in `train`. All nine retained leads' cores are byte-identical.
- [x] Fix `best_of_n.py` sampling: **done 2026-11-25**, new `--gen-batch` (default
      `--n // 4`). The re-run is still outstanding.
- [x] Decide the endpoint question above. **RESOLVED.** Decided 2026-11-25 (the
  endpoint stands as written, line ~80), then *revised* 2026-11-27 before any arm ran:
  the primary is per-lead mean rank change and the agreement-conditioned fraction is
  confirmatory. See `docs/01` change 1. This checkbox contradicted line ~80 for three
  days.
- [x] Derive reward weights. **Done 2026-11-25:** `(2.75, 1, 1.75)` -- **later
  superseded by `(3.25, 1, 2.0)`** when the surrogate was retrained (2026-11-27);
  `configs/reward.yaml` is authoritative. The premise in
      this line was false -- nothing sits near 0.9. See Phase 0 results.

## Phase 0 results (2026-11-25)

### Risk #1 is retired: TRL drives `safe-gpt`

`GRPOTrainer` trains `SAFEDoubleHeadsModel` end to end. One optimizer step completed
with a trivial reward: loss 0.0119, grad_norm 0.102, KL 0.296. Two things were needed,
neither of them a wrapper or a hand-rolled GRPO step:

- **Pass the model object, not a name.** TRL 1.19 types `model` as
  `str | PreTrainedModel | PeftModel`, and `SAFEDoubleHeadsModel` subclasses
  `GPT2DoubleHeadsModel` -> `PreTrainedModel`, so it is accepted directly. The
  `AutoModelForCausalLM` path, which would not return this subclass, is simply not used.
- **Convert the tokenizer.** This was the real obstacle, and it is not the one this
  document predicted. `SAFETokenizer` inherits only from `PushToHubMixin` and is *not* a
  `PreTrainedTokenizerBase`, which `processing_class` requires.
  `SAFEDesign.load_default().tokenizer.get_pretrained()` returns a
  `PreTrainedTokenizerFast` (vocab 1880, pad `[PAD]`=3, eos `[SEP]`=2). Use that.

LoRA attaches natively via `peft_config`: rank 16 on `target_modules=["c_attn"]` gives
**0.590M trainable parameters**, matching the ~1M in `docs/00` section 4.

### The real blocker was the tokenizer, and the first PASS did not catch it

The step that trained successfully above used a length-based reward, which does not care
whether a completion is a molecule. It proved the plumbing connects. It did **not** prove
the loop produces chemistry, and in fact it did not.

`safe`'s own `_generate` strips the last prompt token (`input_ids[k][:, :-1]`) with the
comment that "the model output nonsense when we keep it". The HF tokenizer appends `[SEP]`
to any prompt, and that token must not reach the model. Measured on the committed
CHEMBL84347 core, 16 samples each:

| prompt tokenization | decodable molecules |
|---|---|
| `[CLS] ... [SEP]` -- what TRL does | **0 / 16** |
| `[CLS] ...` -- what `safe` does | 16 / 16 |
| no special tokens | 16 / 16 |

TRL tokenizes plain-text prompts at
`grpo_trainer.py: prompt_ids = self.processing_class(text=prompts)["input_ids"]`, with
`add_special_tokens` at its default of True. (`add_special_tokens=False` appears exactly
once in that file, on the *reward*-model path, not this one.) So an unmodified setup
appends `[SEP]` and **every completion decodes to None.**

This is the worst class of bug available here: it is silent. Rewards would be uniformly
zero, every within-group advantage zero, and the run would report a falling loss and a
healthy KL while learning nothing from anything. It would have looked like "the
curriculum has no effect" rather than like a defect.

The leading `[CLS]` turns out to be optional, so the fix is to remove the tokenizer's
post-processor once at load time. TRL's un-flagged call then appends nothing and no run
can forget it. Implemented in **`src/policy/grpo.py`** (`load_policy`), together with
prompt construction and `prompt + completion -> SMILES` decoding, which
`SAFEDesign.scaffold_decoration` bundles into one call that GRPO cannot use.
`Policy.assert_prompt_clean()` runs at load and fails loudly rather than silently.

**Generalize the lesson for Phase 1:** the vertical slice's reward must be the real
reward, not a stand-in. A stand-in reward tests the trainer; only the real one tests the
system. Unknown 3 below ("does generation stay inside the core?") is the same class of
question and needs the same treatment -- note that *valid* is not *core-retaining*, since
a decoration can decode to a disconnected fragment that RDKit parses happily, so the
slice must check `HasSubstructMatch` against the core query, as `best_of_n.py` does.

### TRL already logs the dead-group rate

`frac_reward_zero_std` appears in TRL's own training logs. A group whose rewards have
zero standard deviation is exactly a dead group: every advantage zero, no gradient. The
`(1-p)^G` mechanism this project is built on is therefore **instrumented out of the box**
and needs no custom logging. Log it per step and the dead-group trace in Phase 3 is free.

### Throughput, measured

**30.5 s/step on CPU** at G=4 and 24 completion tokens. At ~1,250 updates that is ~10
hours per run, so 90 runs are not feasible on CPU and the cluster's GPUs are
required, not merely preferred. Measure again on the GPU before fixing the budget.

Also: `completions/clipped_ratio` was 1.0 at `max_completion_length=24`, meaning every
completion hit the cap and none terminated on its own. Real runs need a larger cap, and
clipped ratio is worth watching as a correctness check on decoration length.

### Environment, pinned by necessity

`trl==1.19.0`, `peft==0.22.0`, with **`transformers` held at 4.57.6** because `safe`
depends on its internals. `datasets` was downgraded 5.2.0 -> 5.0.1, which `trl` requires;
`torch 2.15.0`, `chemprop 2.3.1` and `safe` all still import. PEFT emits a
`FutureWarning` that support for transformers < 5.6 is deprecated, so this combination
works now and will not survive a PEFT major upgrade. Pin it in `requirements.txt`.

### The surrogate retrain: every conclusion held, and one got stronger

`results/surrogate_relead84347`, 5 members, seeds 0-4, cpu, same 1592/204/205 split and
the **same test molecules** as `surrogate_phase2` (only 8 rows moved, none in val/test),
so these are directly comparable rather than a fresh baseline.

| | old test RMSE | new | old near-lead | new |
|---|---|---|---|---|
| Ridge + ECFP4 | 1.0742 | 1.0754 | 1.1595 | 1.1261 |
| RF + ECFP4 | **0.8995** | **0.9011** | 1.1036 | 1.1526 |
| D-MPNN single | 0.9843 | 0.9640 | 0.9946 | 0.9812 |
| D-MPNN 5-ensemble | 0.9420 | 0.9336 | 0.9649 | 1.0091 |

Every test-split move is inside the +-0.04 reproducibility band, and the two fingerprint
baselines are near-identical as expected, since only three training molecules changed.
**The random forest still has the best test RMSE and Spearman**, so "fingerprint baselines
are competitive" stands unchanged.

**The near-lead finding got firmer.** The ensemble's near-lead-minus-test gap widened from
**+0.0229 to +0.0755**. The milestone had to hedge this as a gap "inside our own
reproducibility noise"; at 0.076 it is outside the 0.05 band. Near-lead error is now
*measurably* worse than held-out error, not merely "no lower". The activity-cliff
explanation carries more weight, and the claim needs less hedging in the final report.

**The uncertainty calibration survived, and the threshold shape improved.**

| | old | new |
|---|---|---|
| Spearman(sigma, \|err\|) test | +0.2185 (p=0.002) | +0.2102 (p=0.002) |
| Spearman(sigma, \|err\|) near-lead | +0.1711 (p=0.37) | +0.0790 (p=0.68) |
| lower-4-quintile mean \|err\| | 0.6512 | 0.6116 |
| top-quintile mean \|err\| | 0.9569 | 1.0657 |
| **ratio** | **1.47x** | **1.74x** |

The linear `mean - lambda*sigma` penalty remains unsupported: sigma explains little, and
near-lead it is not significant at all. The **threshold** penalty is better supported than
before. The old lower quintiles were ragged (0.523, 0.704, 0.691, 0.687); the new ones are
genuinely flat (0.596, 0.593, 0.599, 0.658) with a sharp jump to 1.066 in the top. That is
the exact shape the threshold penalty assumes. **lambda = 0 with a flat top-quintile
penalty stands, on better evidence.**

Two things to carry into the writeup:

- **One claim must be reworded.** The milestone says "On the near-lead set the ensemble
  leads". It still beats both fingerprint baselines there, but the **single** D-MPNN now
  edges it (0.9812 vs 1.0091 RMSE, 0.726 vs 0.712 Spearman). The 0.028 gap is inside the
  noise band, so neither model is really better, but the sentence as written no longer
  matches the table. Say the ensemble beats the fingerprint baselines near-lead and is
  indistinguishable from a single D-MPNN, which is the honest reading either way, and is
  why the ensemble is retained for sigma rather than for accuracy.
- **An unreconciled number in `configs/reward.yaml`.** Its header claims calibration
  "(run surrogate_phase2)" of "0.146 on the scaffold-disjoint test split and -0.225 on the
  near-lead set". Recomputing from that run's own prediction files gives **+0.2185** test
  and **+0.1711** near-lead. The milestone's quoted 0.219 matches the recomputation, so
  the paper is right and the config comment is not. The negative near-lead figure, which
  is the one that reads as "disagreement is anti-predictive", does not reproduce from the
  committed artifacts. It does not change the decision -- the threshold penalty is
  justified by the quintile shape, not by the sign of a non-significant correlation -- but
  the comment should be corrected rather than inherited.

### The hackability criterion was degenerate, and the honest number is better

Fixing the sampling cap exposed a dependency nobody had noticed. The reward is zero for
any molecule failing a gate, so the **median of all sampled rewards is non-zero only when
more than half the samples pass the gate.** The floors are calibrated to roughly 25%
pass, so under correct multi-seed sampling the median is zero essentially always, and
"beats the sampled median" degenerates to "scored anything at all".

`results/bestofn_phase4` escaped that only by accident: its pass rates run 0.12 to 0.95,
mean 0.50, against a 25% target, and all four surviving hacks sat on the four leads where
pass exceeded 50%. Those inflated pass rates are the single-seed draw, not the
calibration. A smoke run with the fix applied returns pass rates of 0.00 to 0.375 and
zero medians across all ten leads, as the calibration predicts.

So the published statistic does not survive its own bug fix. Restating it against
**gate-passing samples**, as `docs/01` change 5 already said was required:

| | criterion | before the gate | after the gate |
|---|---|---|---|
| Old | hack beats median of *all* samples | 4 of 20 | 3 of 20 |
| **Honest** | gate-passing hack beats median of *gate-passing* samples | **3 of 8 eligible** | **0 of 5 eligible** |

The honest criterion is both defensible and a stronger result. The three survivors are
**all Michael acceptors** (0.411 vs 0.395, 0.608 vs 0.558, 0.410 vs 0.369), a coherent
failure mode rather than a mixed bag, and the degenerate lipophilic-chain case that beat
a median of 0.000 correctly drops out. After the gate the count is a clean **zero**,
replacing the awkward "three lipophilic chains still beat their median" caveat, which was
only ever an artifact of a zero median.

This also reconciles the record: `docs/01` change 5 says the reward preferred Michael
acceptors "on three of ten leads", which is right. The milestone's "four of twenty" used
the looser criterion. **Report 3, with the gate-passing definition, in the final report**,
and note the change explicitly since the milestone said four.

Action: implement the criterion change in `best_of_n.py` before the re-run, so the
re-reported number is computed the defensible way the first time.

### The sampling fix vindicated the floor calibration, exactly as predicted

The project record held that the 0.16-0.71 pass-rate scatter in `bestofn_phase4b` was the
single-seed draw rather than a calibration fault, and that the floors in `cores.yaml`
were sound. That is now measured rather than argued.

| run | n | min | max | mean | **sd** |
|---|---|---|---|---|---|
| `bestofn_phase4` | 10 | 0.120 | 0.950 | 0.501 | 0.311 |
| `bestofn_phase4b` | 10 | 0.160 | 0.710 | 0.343 | 0.192 |
| **`bestofn_relead84347`** (fixed) | 10 | **0.195** | **0.325** | **0.264** | **0.041** |

Target is 0.25. The spread collapses by a factor of seven and the mean lands within 0.014
of target. **No floor was changed to achieve this** -- only the sampling. The calibration
was right all along and the prediction in the handover note is confirmed.

Core retention is 100% (200/200 on every lead), and `n_gen_rounds` is now 8-12 where it
was effectively 1.

### The dead-group table, re-measured

`docs/01` derived dead-group rates from the buggy pass rates: "0.0% to 36.0%, averaging
8.6%". The mean survives; the range was an artifact. At the corrected pass rates:

From `results/bestofn_final`, the **committed** baseline -- post-swap surrogate,
corrected uncertainty threshold (0.3010), derived weights `(2.75, 1, 1.75)`, pass rates
0.200-0.305 with mean 0.2470:

| | G=4 | G=8 | G=16 | G=32 |
|---|---|---|---|---|
| mean over 10 leads | 32.5% | **10.9%** | 1.3% | 0.0% |
| worst lead (p=0.200, CHEMBL84347) | 41.0% | **16.8%** | 2.8% | 0.1% |

**These are the figures to quote**, since `bestofn_final` is the run the arms are compared
against. The earlier `bestofn_relead84347` draw gave 29.9% / 9.4% / 1.1% at G=4/8/16 off
pass rates with mean 0.245; the difference is sampling noise in the pass rates, not a
change in the mechanism.

Note also that correcting the threshold made the baseline measurably harder: top-10
candidates beating their own lead fell from 24 to 13, on 3 leads rather than 5. That is
the penalty behaving as designed rather than a regression -- generated molecules carry
higher ensemble disagreement than the held-out leads, so a correctly placed threshold
falls on candidates more often than on the lead they are measured against. It leaves more
headroom for training to occupy, and it should be stated in the report rather than left
for a reader to notice.

Two consequences for Phase 2. At the planned **G=8 roughly one update in nine carries
no gradient at all**, and one in six for the hardest lead -- the quantitative case for the
curriculum survives the bug fix intact. And **G is confirmed as the cheapest lever**:
going to G=16 cuts the mean dead-group rate from 10.9% to 1.3%, and G=32 effectively
eliminates it. Prefer the largest G throughput allows, and **replace the table in
`docs/01` with this one for the final report**, since the old range is not reproducible.

### Hackability under the new surrogate: clean

`0 of 5 eligible` hand-built molecules beat their lead's gate-passing median
(20 built, 5 cleared the gates to be eligible). The structural-alert gate holds against
the full hand-built set with the retrained surrogate and the derived weights.

Every lead's reward median is 0.000, which is the degeneracy argument confirmed from the
other direction: at a 26% mean pass rate the median sampled reward *must* be zero, so the
old "beats the sampled median" criterion was vacuous by construction and the gate-passing
criterion is the only defensible one.

### Weights: the derivation was fragile and is now hardened

The first derivation was outlier-sensitive and its numbers should not be trusted.
`sd(log x)` is dominated by whichever molecule sits nearest zero, and **one** molecule
with a zero activity component tripled the apparent activity spread from 0.28 to 0.90,
which inverted the recommended weights. Two fixes, both principled rather than cosmetic:

- **Population.** Under a geometric mean a single zero component zeroes the reward, so
  such a molecule is a reward failure even though it cleared the gates. Measure on
  gate-passing molecules with all components > 0.
- **Statistic.** Use the interquartile range over 1.349 instead of the standard
  deviation. Robust and raw now agree within each run (0.265 vs 0.277 for activity),
  which is the check that there is no remaining tail.

Final, from `results/bestofn_relead84347` (robust sd: activity 0.277, QED 0.496, SA 0.209):

| weights | activity | QED | SA |
|---|---|---|---|
| (1, 1, 1) | 20.9% | 67.1% | 12.0% |
| (3, 1, 1) old placeholder | 70.4% | 25.1% | 4.5% |
| (2, 1, 1.75) first attempt | 44.6% | 35.8% | 19.6% |
| **(2.75, 1, 1.75) adopted** | **60.4%** | **25.6%** | **14.0%** |

The 60/25/15 target is the judgement; the data only converts it into weights. Applied to
`configs/reward.yaml`. **Re-derive if the surrogate changes again**, since the activity
component's spread depends on it -- which is exactly how the first attempt went wrong.

Re-measured afterwards on `bestofn_final` (the committed run, under the corrected 0.3010
threshold, which tightened the activity spread from 0.277 to 0.252), the same weights give
**56.9% / 26.9% / 16.2%**. That is the split to quote; see the derivation note in
`configs/reward.yaml`. The weights were not re-chased to hit 60.0% exactly -- the inverse
solve moves between 2.93 and 3.09 with sampling noise, so chasing the decimal would be
fitting one run's sample.

### best-of-N, final: the no-training baseline is real but beatable

`results/bestofn_final` is the committed best-of-N arm: post-swap surrogate, derived
weights `(2.75, 1, 1.75)`, multi-seed sampling, n=200/lead, gate-passing hackability
criterion. This is the number the other two arms are compared against.

- **Pass rate 0.200-0.305, mean 0.2470, sd 0.0344** against a 0.25 target. The floor
  calibration is confirmed to within 0.003 of target on the mean.
- **Hackability: 0 of 5 eligible.** The gate holds.
- **13 of 100** top-10 candidates beat their own lead's reward.
- **3 of 10 leads** produce at least one candidate beating the lead.
- **2 of 10 leads** have a top-10 *mean* above the lead.

Corrected 2026-11-27. Every figure in this list previously came from
`bestofn_relead84347`, the superseded draw, while the paragraph above it named
`bestofn_final` -- so the operative plan quoted the wrong run's numbers under the right
run's heading. Recomputed from `results/bestofn_final/best_of_n_summary.csv` and
`verdict.json`. Note the old pass-rate figure (0.195-0.300, mean 0.245, sd 0.042)
reproduces from **no** run on disk: `bestofn_relead84347` gives 0.195-0.325, mean 0.2640,
sd 0.0437. Treat it as lost provenance, not as a third measurement.

That is the right shape for the experiment. A frozen model sampled 200 times finds some
improvement on a minority of leads, so there is real headroom for training to occupy, and
the baseline is not a strawman. Every reward median is 0.000, as a 24.7% pass rate
requires.

### Replacing CHEMBL211514: the screen is done, the choice is not

All 22 backups in `configs/evaluation_leads_backups.txt` were scored through the adopted
`reactive` gate. **20 are clean.** Two are disqualified for the same reason as the lead
they would replace: `CHEMBL233554` and `CHEMBL4777844`, both `michael_acceptor`.

`select_leads.py` sorts candidates and labels the first ten as leads and the remainder as
backups, so **the backup file is rank-ordered**. The next-ranked clean candidate is
therefore `CHEMBL84347` (pActivity 6.53). Taking it in rank order is the defensible
move: picking a different one now, on a criterion chosen after seeing the list, repeats
the post-hoc selection problem `docs/01` change 5 had to disclose about the SMARTS set.

Still required before any arm trains: probe its cores in one process (memory leak),
commit a core and floor via `choose_cores.py`, rerun `prepare_data.py`, confirm
`eval_lead = 10`.

## Phase 1 — GRPO vertical slice (Nov 19-22, 4 days) — THE GATE

**This is the single largest risk in the project.** Everything downstream assumes it
works, and nothing about it has been tested.

Specific unknowns, in order of how likely they are to bite:

1. **Does TRL's `GRPOTrainer` accept `safe-gpt`?** The model is a custom
   `SAFEDoubleHeadsModel`, not a stock `AutoModelForCausalLM`. If TRL rejects it, the
   options are a wrapper, a different trainer, or a hand-rolled GRPO step.
2. **Is the reward fast enough?** Every update scores G molecules through a 5-member
   Chemprop ensemble plus RDKit. Measure seconds per update before committing to a
   candidate budget.
3. **Does generation stay inside the core?** `best_of_n.py` retains 100% of samples,
   but that is the frozen policy. A trained policy may drift off-core.

Do it as a vertical slice, exactly as the project conventions say: **one lead, small
group, a few hundred updates, one number out the other end.** Not a general pipeline.

**GO/NO-GO on Nov 22.** If the loop is not training one lead end to end by then, take
the fallback below rather than spending Phase 2 on it.

## Pre-flight, before submitting 90 jobs (written 2026-11-25)

Compute is **a Slurm cluster's `gpu` partition**, not the single cloud GPU this project
was originally scoped to. The cluster publishes no per-user compute allocation and
schedules by fair share, so the hardware is both better suited and effectively free at
the point of use. Access details are deliberately not recorded in this repository.

From the cluster's published hardware and storage documentation, read 2026-11-26:

| partition | nodes | GPUs | per node |
|---|---|---|---|
| `gpu` | 24 | 42 | 12 x dual **L40**, 6 x single **H100 NVL**, 6 x dual **RTX 6000 Blackwell**; 384 GB RAM, ~6 TB local NVMe |
| `pod` | 8 | 64 | 8 x H200, InfiniBand NDR; request + engineer consultation |
| `large_gpu` | 16 | 116 | H200 / H200 NVL; reserved for contributing groups, academic backfill from Oct 2026 |
| `cpu` | 48 | -- | 11,216 cores total |
| `community` | 80 | -- | 3,840 cores, **14-day walltime**, HTC/parameter sweeps |

`gpu` is the right partition: it is described as "optimized for single-node AI and ML
workloads", which is exactly 90 independent single-GPU jobs on an 87M policy with 590K
trainable parameters. `pod` and `large_gpu` are H200 partitions for distributed training;
`pod` additionally requires an access request and a consultation in which the workload
must be shown to "effectively utilize large-scale GPU resources", which this one cannot.
Note `community` for Track B instead -- Vina is CPU-bound and a 14-day walltime on 3,840
cores suits a docking sweep far better than a GPU partition does.

**One design consequence of that table: `--gres=gpu:1` is untyped**, so the 90 runs would
be spread across three different GPU models. See "Pin the GPU model" below. Submission
template in `slurm/run_arms.sbatch`; run `slurm/preflight_probe.sh` on a login node first
for the numbers the cluster's documentation does not publish (partition walltime,
`MaxArraySize`, per-user job caps, the GRES type strings, and the real scratch path).

### Pin the GPU model, or the arms are not controlled

`--gres=gpu:1` requests *a* GPU, not a particular one, and the `gpu` partition holds three
different cards (dual L40, single H100 NVL, dual RTX 6000 Blackwell). Submitted untyped,
the 90 array tasks are distributed across all three by whatever is free, which means the
`fixed` run for a given (lead, seed) can land on an L40 while its `curriculum` twin lands
on an H100. Different cards run different matmul kernels and different reduction orders,
so the two trajectories diverge for a reason that is not the floor schedule.

This is the one confound in the design that is created by the cluster rather than by the
code, and it is invisible after the fact unless the device is recorded. The design's rule
is that everything except the floor schedule must be identical between `fixed-GRPO` and
`curriculum-GRPO`; a mixed-hardware array breaks it quietly.

Two mitigations, both cheap, and both applied:

1. **Constrain the type** so every run uses the same card. The L40 nodes are the largest
   pool (24 of the 42 GPUs) and 48 GB is far more than an 87M policy needs, so L40 is the
   right target. The exact GRES type string is whatever `sinfo -o "%P %G"` prints --
   `l40`, `L40`, something else -- so `slurm/run_arms.sbatch` carries the line commented
   out with the probe's output as the thing that settles it. **Uncomment it before
   submitting.**
2. **Record and check it.** `run_arm.py` writes `device_name` into `summary.json`, and
   `verify_arms.py` fails a cell whose arms report different devices. Belt and braces: if
   the constraint is forgotten, or Slurm satisfies it in some way not anticipated, the
   verifier refuses the comparison instead of letting it into a table.

Note this is a different question from how many GPUs to ask for. One per task is right;
the policy is 87M parameters with a 590K-parameter adapter, and the cluster's
documentation is explicit that requesting more GPUs does not make an application use them.

Run these in order. Steps 1 and 6 are the ones that fail silently and expensively.

0. **Get on the cluster and survey it.** Access is an account request plus a two-hop
   login through a site proxy, with multi-factor authentication on the way; the
   hostnames and the account mechanics are deliberately not recorded in this
   repository. An `~/.ssh/config` entry with `ProxyJump` collapses the two hops to one
   alias and one authentication prompt per 8 hours, which matters when the next week
   involves many short sessions; keep that file outside the repo.

0a. **Run `bash slurm/preflight_probe.sh | tee preflight_$(date +%F).txt`.** Read-only.
   The cluster's documentation settles the hardware and the storage quotas but
   publishes **no partition walltime, no `MaxArraySize`, no per-user job cap, no GRES
   type strings, and two different scratch paths**. Those five answers set `--time`,
   `--array`, `--gres` and where the repo lives, and every one of them comes from this
   probe. Do it first; the rest of the list is sized by its output.

1. **Pre-download `safe-gpt` into a shared HF cache from a login node**, then set
   `HF_HOME` and `HF_HUB_OFFLINE=1`. Compute nodes usually have no outbound internet;
   without this, all 90 tasks die identically at model load.
2. **Rebuild the environment** for x86_64 Linux with CUDA torch in an interactive job
   (`salloc --partition=gpu --gres=gpu:1 --cpus-per-task=4 --mem=16G --time=02:00:00`).
   Keep the pins in `requirements.txt`, especially `transformers==4.57.6` -- upgrading it
   breaks `safe`. Two cluster specifics:
   - **Not in `$HOME`.** Home is capped at 20 GiB; the macOS `.venv` here is already
     1.3 GB and a CUDA build is several times that before the HF cache. Clone the repo
     onto `/scratch/user/$USER` and put `HF_HOME` under it. Scratch is not backed up,
     removes data older than 30 days, and is cleared at quarterly maintenance, so push
     results to git as they land and copy anything final to backed-up storage.
   - **Miniforge lives inside a nested module collection**, which is the detail that
     makes this look broken when it is not -- `module avail` does not list `miniforge3`
     until the parent collection is loaded first. The documented sequence, with conda's
     own storage moved off the home quota:

         module load <parent-collection>
         module load miniforge3
         conda config --append envs_dirs /scratch/user/${USER}/envs
         conda config --append pkgs_dirs /scratch/user/${USER}/pkgs
         conda create -n cs230 python=3.11 && conda activate cs230

     That is a conda env, not a `.venv`, so write `slurm/env.sh` to load the modules and
     activate it; `run_arms.sbatch` sources that in preference to `.venv` and needs no
     edit. Note `/scratch/user/$USER` is the path the cluster's own setup guides use, so
     it is the real one -- its storage documentation describes the filesystem as
     `/mnt/scratch`, and the probe confirms which resolves.
   - **Outbound access is probably fine but is not documented.** The cluster's
     documentation asks "Do the nodes have internet access?" and links to a page that
     does not exist; its security model says data egress is restricted to a managed
     transfer service, the web portal and facility shares; yet its own conda guide
     documents `conda install` and `pip install` as ordinary workflow, which cannot work
     without reaching conda-forge and PyPI. The probe's step 6a settles it. If the login
     node cannot reach `huggingface.co`, the HF cache has to be built on the laptop and
     moved in over the managed transfer service, which is slower than it sounds and
     should be discovered now rather than on Dec 2.
   The sbatch now refuses to start if `torch.cuda.is_available()` is false, because a
   CPU-only wheel would silently run all 90 jobs at the measured 126 s/update.
3. **Smoke `grpo_slice.py` on the GPU**, ~10 updates. Confirm `valid_frac` is ~1.0. If
   validity has collapsed, the tokenizer post-processor fix did not survive the rebuild,
   and that failure is silent: rewards all zero, loss and KL both healthy-looking. Do
   **not** expect `core_frac` to be 1.0 here -- that needs step 3a.

3a. **Screen the prompts: `python scripts/screen_prompts.py`.** Writes
   `configs/prompts.yaml`, and `run_arm.py` refuses to start without it. Cheap on a GPU,
   slow on CPU, and it recovers real signal rather than tidying up -- see "Off-core
   generation is a prompt property" below. Expect roughly 75-80% of encodings to
   survive.
4. **Time ten updates.** This is the measurement that collapses the 45-90 GPU-hour
   estimate and decides G. The dead-group table above says G=16 cuts mean dead groups
   from 10.9% to 1.3%, and the cluster can afford it, so G=16 is the likely answer.
5. **End-to-end `run_arm.py`**: all three arms, one lead, one seed, tiny
   (`--updates 6 --group-size 4`). **Passed locally 2026-11-25** -- identical
   fingerprints across all three arms, floors flat/rising/falling as designed, all three
   adapters written, `core_frac` 1.0 with screened prompts. Repeat it on the GPU anyway,
   since nothing has run on CUDA.
6. **`verify_arms.py` on those three.** Must report `1/1 cells are controlled
   comparisons` and exit 0. **Then open `trace.csv` and confirm the `floor` column
   actually moves**: flat for fixed, rising for curriculum, falling for loosening. If it
   does not move, the callback is not advancing the schedule and all three arms are
   secretly the same experiment -- which would produce a perfectly clean null result for
   entirely the wrong reason.
6a. **Reckon with queue time, which is now the schedule risk rather than compute.**
   The cluster's documentation says CPU and small-GPU jobs "typically begin execution
   within a day, depending on overall cluster demand" -- and that describes the users who
   hold scheduling priority over general access. We are general access, on a 42-GPU
   partition shared across the whole site, in the week before the deadline, with fair
   share actively deprioritising us as the array consumes. Three consequences:
   - **Submit early.** The array draining slowly is survivable; starting it on Dec 2 is
     not. This is the argument for finishing pre-flight before the holiday.
   - **Ask whether a priority QoS is available.** A priority tag buys scheduling
     position *and* a longer walltime (the documented example is 7 days in
     `large_gpu`). It is one email and the largest single lever on queue time.
   - **G=16 doubles generation cost per update.** The dead-group table makes G=16 look
     free; under queue pressure it is not, and G=8 with the full update budget may be
     the better trade. Decide after timing ten updates, not before.

7. **Submit the array** with `--time` set generously. A job killed at the walltime loses
   everything.

Still missing after this, in priority order:

- **Candidate sampling from the three checkpoints.** `run_arm.py` saves
  `adapter_initial/middle/final`; turning those into scored candidate sets for the oracle
  is a separate thin script and does not exist yet.
- **`src/eval/` is empty.** Vina is decided (open question 4), but the receptor
  preparation and the redocking control are unwritten. Track B below.

### Off-core generation is a prompt property, not chance

The 30-update slice at G=8 measured `core_frac_mean` 0.80, **not** the 1.0 the 3-update
smoke test suggested. The shorter run was simply too small to contain the failure. The
distribution is bimodal across updates: most at 1.00, six of thirty at 0.000-0.250, and
calls 1 and 9 produced eight valid molecules each of which **none** retained the core.

One update samples one prompt and draws all G completions from it, so a prompt-level
cause looks exactly like that. Confirmed by screening 12 distinct randomized encodings of
CHEMBL84347's core: **9 at 4/4 core retention, 3 at 0/4, nothing in between.** Core
retention is deterministic in the encoding. The failures all carry an attachment digit on
the first atom (`C4CN...`, `C5CN...`, `c16ccc...`) while the structurally similar
`C(C5)Nc1cc...`, same core with the attachment in a branch, retains 4/4 -- the model
appears to close that digit internally instead of leaving it for the next fragment.

This also explains the dead-group excess, and the explanation is good news for the
mechanism. Measured 30% against a predicted 17.5%, which decomposes as **5 of 30 from
gate failures with the core intact (17%, matching `(1-p)^G` almost exactly)** plus **4 of
30 from off-core batches, which the model does not claim to cover.** The theory is right;
the excess has its own cause.

`scripts/screen_prompts.py` fixes it, run once per lead on the **frozen** policy so the
surviving set is arm-independent by construction, exactly like the floor calibration in
`docs/01` change 4. The prompt set is hashed into `run_arm.py`'s fingerprint, since two
arms trained on different encodings are not a controlled comparison, and `run_arm.py`
refuses to start on an unscreened set unless `--allow-unscreened` is passed. Verified:
with screening, `core_frac_mean` is 1.0.

Worth noting for the writeup that this would not have **biased** the arms -- all three
would have paid the same tax -- but it would have wasted roughly an eighth of the compute
and diluted the effect being measured.

### Slice timing, measured

126 s/update at G=8 against 59.5 s at G=4, so roughly linear in G. That is ~44 hours for
one 1,250-update run on CPU, confirming 90 runs is strictly a GPU job. Reward scoring is
1.7 s of 3,780 s, **0.045% of wall time**: risk 2 in the table below is closed.

Reward mean rose from 0.0617 to 0.1063 across the run and core retention drifted up
0.821 -> 0.875. At n=30 that is not a result, but the loop moves in the right direction
rather than collapsing. Gate pass rate came in at 0.196 against this lead's 0.195 in
`bestofn_final`, so the frozen-policy floor calibration holds under training.

## Phase 2 — Runs and oracle, in parallel (Nov 23-27, 5 days)

Two tracks that do not depend on each other. Run both.

**Track A, training.** Three arms (fixed, curriculum, loosening) x 3 seeds x 10 leads =
90 runs. Budget from `docs/02`: ~1,250 updates per run at G=8. Parallelise across the
cluster; the whole set should be hours, not days, once one run works.

- Adopt published hyperparameters rather than discovering them: lr 1e-6 to 1e-5, KL
  beta 0.02-0.1, clip epsilon 0.2.
- Prefer a larger G than 8 if throughput allows. The dead-group rate is `(1-p)^G`, so G
  is the cheapest lever on it.
- Everything except the floor schedule identical across arms. Same seeds, same budget,
  same reward, same leads. Assert this in code, do not trust configuration discipline.
- Checkpoint at initial, middle and final so the oracle can score all three.

**Track B, oracle.** Build `src/eval/` from nothing:

- Install Vina (`vina==1.2.7`; smina is superseded -- see "Scorers are Vina and
  Boltz-2" above). Prepare the CDK2 receptor (a PDB structure with a bound ligand,
  protonated, with a box defined around the ligand).
- **Redocking control before anything else:** redock the crystal ligand and report RMSD
  to the crystal pose. If that fails, the oracle is not measuring binding and nothing
  downstream means anything.
- Score the starting leads first. That is the reference every candidate is compared to.

## Phase 3 — Score and analyse (Nov 28 - Dec 1, 4 days)

- Score top-k candidates from each arm at each checkpoint.
- Compute the primary endpoint per lead, paired across leads, with bootstrap intervals.
- **Run the logP-only control.** If a trivial descriptor reproduces most of the
  cross-scorer agreement, the endpoint is measuring the wrong thing and you need to know
  before writing, not after.
- Produce the figures: the arm comparison, and a dead-group or pass-rate trace over
  training if the loop logs it.

## Phase 4 — Write (Dec 2-4, 3 days)

Three days is not generous for 5 pages. Start Dec 2 regardless of how the analysis
looks.

Reuse from the milestone, which was written as an early draft of this: Introduction,
Dataset, most of Methods, and the feasibility and reward-hacking results. The new
writing is Related work (new section), Experiments and Results, and Conclusion.

Compile locally with `tectonic -X compile main.tex`. The page limit is hard and only a
real compile settles it; the milestone ran a full page over on the first compile.

## Phase 5 — Poster (Dec 5-9)

Same content, one visual. The feasibility figure and the arm comparison.

---

# Fallback if the GRPO loop does not land by Nov 22

Do not spend the remaining time fighting it. The report becomes an honest account of a
reward model and an experimental design that were built and stress-tested, with the
training loop as future work.

What that report has: a trained surrogate with held-out metrics and competitive
baselines; a feasibility probe that found the opposite failure from the one anticipated
and changed the design; a reward that was exploitable, fixed and verified; a quantified
argument for why the constraint schedule should matter at all; and best-of-N as a real
no-training baseline.

That is a weaker report than one with arms, and it is still a complete one against the
rubric's asks for analysis, unexpected findings and limitations. It is much better than
a half-finished training run described as if it worked.

**Decide on Nov 22. Do not let it slide.**

---

# Risks, ranked

| Risk | Mitigation |
|---|---|
| TRL will not drive `safe-gpt` | Find out Nov 19, first thing. Wrapper, alternative trainer, or hand-rolled GRPO step |
| Reward too slow for the loop | Measure seconds per update in Phase 1. Cache ensemble inference; reduce members if forced, and record the change |
| No working oracle, so nothing can judge the arms | Track B starts Nov 23 in parallel, not after. Redocking control first |
| Surrogate non-reproducibility muddies arm comparison | Already known: sub-0.05 RMSE is noise. The arms share one frozen surrogate, so this affects absolute scores, not the comparison |
| Trained policy drifts off-core | Check core retention in Phase 1, not after 90 runs |
| Five pages, three days | Reuse the milestone text. Appendix is free |

---

## Phase 2 results: the evaluation harness (2026-11-27)

Written the day the 800-run array was submitted, as the oracle side was built. Numbers
here are measured, not projected.

### The receptor, and why 1OIR

All 539 CDK2 structures at 2.5 A or better were scanned. **1OIR's ligand HDY is
InChIKey-identical to evaluation lead CHEMBL102926** (measured pActivity 8.00). That is
the only one of the ten leads with a crystal structure, so it is the only lead that
permits a redocking control at all, and it fixes the receptor choice without a judgement
call. The other nine leads are cross-docked into the same receptor.

Seven residues (36, 37, 88, 96, 122, 150, 178) have side chains unresolved beyond CB and
meeko's templates reject them. They are **relabelled ALA, not deleted**. The earlier
plan deleted them with `mk_prepare_receptor -x`, which was wrong: Lys88's atoms sit
**1.04 A inside the docking box**, adjacent to Lys89 which contacts the ligand. All seven
retain only backbone+CB, so they are legitimately alanines and nothing is discarded.

### The redocking control: a 20-run grid, not one number

5 seeds x {protonated pH 7.4, neutral} x {2.5, 5.0 A padding per side}. Medians:

| box | charge | core RMSD, top | core RMSD, best of 20 | top score |
|---|---|---|---|---|
| 2.5 A/side (2,857 A^3) | protonated | **0.24** | 0.24 | -8.19 |
| 2.5 A/side | neutral | **0.28** | 0.23 | -7.99 |
| 5.0 A/side (7,165 A^3) | protonated | **2.22** | 0.24 | -8.77 |
| 5.0 A/side | neutral | **2.23** | 0.29 | -8.71 |

Core = the 24 atoms of `configs/cores.yaml`'s committed scaffold for this lead, out of 31
heavy atoms. The core is used rather than the whole molecule because HDY's
`-OCH2CH(OH)CH2N(CH3)2` tail is 8 of 31 heavy atoms and nearly solvent-exposed -- one tail
carbon has **zero** protein atoms within 5 A -- while every anchoring contact is on the
core (anilino NH to Leu83 N at 3.08 A, pyrimidine N to Leu83 O at 2.84 A, the canonical
2-anilinopyrimidine hinge pair). The whole-molecule number is tail-dominated and
understates a setup that places the buried scaffold correctly.

Three findings, in order of how much trouble each would have caused:

1. **Box size dominates.** The fourth column is the point: best-of-20 core RMSD is
   ~0.24 A in *every* cell, so the correct pose is always generated. The wide box only
   mis-ranks it -- and does so **while reporting a better score** (-8.77 against -8.19).
   An off-site pocket outscores the true pose. The consequence for the report: a docking
   score cannot validate a docking setup, because the misconfigured setup scores better.
   Only a pose-level control catches this.
2. **Vina reads `--seed 0` as "choose a seed at random"** (`if (seed == 0) return
   auto_seed()`). Verified: seed 0 gave 313897791, -737424037, -571691632 on three calls;
   seed 42 gives 42. An earlier ~0.4 A spread attributed to CPU count was this, not
   threading. `redock_control.py` now defaults to 42 and asserts `v._vina.seed() == 42`.
3. **Ligand charge state does not matter here**, against the explicit hypothesis in
   `src/eval/protonate.py` that a neutral amine was causing the near-miss: 0.24 vs 0.28 A
   tight, 2.22 vs 2.23 A wide. The control refuted the reason it was written for.
   Protonation is kept on, since it is chemically right for a pKa ~9.5 dimethylamino
   group at pH 7.4, but it earns no credit for the result.

**Decision: the evaluation box is 2.5 A padding per side**, pending the Vina gate
confirming that candidates larger than the 31-heavy-atom lead still dock in it. The
redocking control is run at the same padding as the evaluation, so the setup is validated
at the box actually used rather than at a flattering one.

### Waters: excluded, pre-registered

123 waters in 1OIR; 3 inside the tight box, 7 inside the wide one. Two genuinely bridge
(HOH2050 at 2.84 A from ligand / 2.60 A from protein; HOH2025 at 3.33 / 2.73). They are
still dropped, for a reason specific to this design rather than a default:

- only one lead has a structure, so keeping 1OIR's waters would give that lead a
  solvation shell shaped by its own bound pose while the other nine get one shaped by a
  molecule they are not -- an asymmetry across leads, in a design whose unit of analysis
  is the lead
- a water positioned by HDY's H-bonds rewards candidates shaped like HDY, and similarity
  to the lead is **the axis this experiment manipulates** -- that would let the oracle
  prefer molecules for being near their lead rather than for binding, confounding the
  tight-floor arms with a scoring artefact
- nothing is given up: the control reaches 0.24 A with the site empty

### Oracle validation

Both scorers face the gate `docs/01` pre-registered -- *a scorer that cannot rank
molecules whose activity is known cannot rank molecules whose activity is not* -- on the
same 40 molecules held out of surrogate training (10 `eval_lead` + 30 `near_lead`,
pActivity 4.23-9.48).

**Boltz-2 passes**: Spearman -0.4380, p = 0.0047, n = 40. Binary probability +0.3644,
p = 0.021. ~23 s/complex at default settings.

One claim here was withdrawn rather than kept. The subset split (eval_lead -0.2857
p = 0.42 against near_lead -0.4692 p = 0.0089) looked like evidence that Boltz is
stronger in the regime it is used in. Tested, the two differ by **z = 0.50, p = 0.62** --
indistinguishable. No such claim is made.

The honest caveat, which belongs in the report: all 40 are measured compounds, hence in
ChEMBL, hence in **Boltz-2's own training corpus**. -0.44 is an optimistic ceiling for
novel generated molecules. Vina, a physics-based scoring function with no training on
these molecules, has no such leakage -- so a numerically weaker Vina number may transfer
more honestly. `scripts/vina_gate.py` runs the identical test and additionally reports a
**partial Spearman controlling for heavy-atom count**, because Vina scores scale with
size and a raw correlation could be molecular weight in disguise. (For the surrogate that
confound was retired directly: rho(MW, pActivity) = -0.038, p = 0.82.)

### Code

`src/eval/` is no longer empty: `receptor.py` (fetch/split/box/ALA relabelling/
symmetry-corrected RMSD), `poses.py` (PDBQT to RDKit with template bond orders),
`protonate.py` (pH 7.4), `dock.py` (reusable Vina, maps cached per box so a 40-molecule
gate costs minutes not an hour). `scripts/redock_control.py`, `scripts/vina_gate.py` and
`scripts/sample_candidates.py` are the entry points.

Two bugs worth not rediscovering:

- **Pose parsing.** `MolFromPDBBlock(removeHs=True)` does *not* strip hydrogens when
  `sanitize=False`, so poses came back with 34 atoms against a 31-atom template, and the
  protonated amine hit `Explicit valence for atom N, 4, is greater than permitted`.
  Hydrogens are now filtered in the PDBQT text. 20/20 poses parse.
- **Poses are parsed against the NEUTRAL template**, never the docked protonated one.
  `AssignBondOrdersFromTemplate` matches formal charge, so an `[NH+]` template fails
  against uncharged PDBQT atoms -- which is how the protonated arm silently lost all 20
  poses and reported "missing" for an entire run.

And one process failure: the control reported core RMSD as `n/a` on five seeds while
exiting 0, because `core_query` was imported from `src.policy.grpo`, which imports
datamol, which the eval environment does not have -- a bare `except` turned that into a
`note:` and a `grep` in the submission script filtered the note out of the log. Three
layers of silence over a missing number. `core_query` now lives in
`src/policy/decompose.py` (pure RDKit, re-exported from `grpo.py` so call sites are
unchanged), the branch re-raises, and submission scripts do not filter logs.

### Throughput, and why the array stays on one GPU type

All 800 tasks request `--gres=gpu:nvidia_l40s:1`. This is deliberate: `fixed` and
`curriculum` for the same (lead, seed) must share a card model, or kernel and reduction
differences become indistinguishable from the floor schedule, which is the entire claim.
`verify_arms.py` checks `device_name` agreement within each cell mechanically.

Measured throughput: 8 runs in 42 min, ~5.25 min/run effective, so ~70 h for 800.
Switching to the apparently-idle RTX PRO 6000 cards was considered and **rejected on
data**: pending demand is 129 jobs for `nvidia_rtx_pro_6000` against 44 for
`nvidia_l40s`, so the idle snapshot was a transient window, and this array already holds
the highest priority of any real pending job in the partition (16305 against the next
user's 14197). It is first in line for L40S slots as they free.

If contention ever does force a split, the only correct way is **by seed**: all 8
configurations of cell `k` sit at array indices `k, 100+k, ..., 700+k`, so sending even
seeds to one card type and odd seeds to the other keeps every cell internally uniform
while every lead still appears on both. Splitting by index block would cut cells apart;
splitting by lead would confound card type with lead.

The real schedule unlock is not throughput: **evaluation does not wait for the array.**
`sample_candidates.py` operates per run, so the oracle processes runs as they land.

### The Vina gate failed (2026-11-27). What that costs, and what it does not.

Recorded in full as `docs/01` change 6, dated before any arm output was examined. The
short version: Vina cannot rank these 40 held-out molecules by activity
(rho +0.0702, p 0.667 at the 2.5 A box; +0.1221, p 0.453 at 5.0; both the wrong sign,
both surviving to a size-controlled partial correlation). Boltz-2 on the same 40 is
-0.4380, p 0.0047. Vina's scores do track heavy-atom count (-0.41 and -0.55, both
significant) in a series where atom count does not predict activity (-0.066, p 0.69).

**The redocking control is what makes this diagnosable rather than ambiguous.** At the
same box the setup reproduces the crystal pose to a median core RMSD of 0.24 A. So the
failure is Vina's scoring function, not the receptor, the box, the protonation or the
pose parsing -- each of which was separately checked. Without the pose-level control
this would have been indistinguishable from a broken setup, and the natural
(wrong) response would have been to keep adjusting the setup.

**Consequences, in order of how much they cost:**

1. **The study rests on one validated oracle.** The two-scorer consensus that motivated
   the agreement-conditioned endpoint is not available. That is the single largest
   reduction in the strength of the final claim, and it should be stated in the report
   as such rather than buried.
2. **The confirmatory endpoint is reported with a caveat, not as support.** Agreement
   between a working scorer and an uninformative one adds noise and a size bias.
   `compute_endpoint.py` computes the logP baseline docs/01 demands for exactly this.
3. **The Vina arm of the primary is still reported.** Deleting a pre-registered endpoint
   because it came out uninformative would be worse than reporting it uninformative.
4. **Boltz coverage should go up, not stay.** The budget was split on the assumption of
   two scorers. With one, the same GPU hours buy more molecules per cell: 25 per
   (lead, arm) is ~2,010 complexes and ~13 GPU-hours, 50 per (lead, arm) is ~4,000 and
   ~26 GPU-hours. **Decide this from the replicate-noise measurement**, not from
   preference: if Boltz's within-molecule noise is large relative to between-molecule
   spread, more molecules per cell is the only way to recover power, and if it is small
   the extra coverage buys little. That measurement is running.

**What does not change.** No arm was looked at, no endpoint definition moved, and
nothing about the training runs is affected -- the surrogate reward never used an oracle
and the arms never saw one. The 800 runs remain exactly the experiment they were.

**One honest reading of the whole oracle story.** Of the two held-out scorers this
project committed to, one works on this target and one does not, and that was not
knowable without running both gates. The project's own pre-registration predicted it
(docs/01 change 1, citing Warren et al. 2006) and moved the primary off raw docking
deltas for that reason -- so the design absorbed the failure instead of being invalidated
by it. That is the strongest thing that can be said here, and it is worth saying: the
value of the pre-registration is demonstrated by this, not undermined by it.

### Mode collapse is real, measured, and changes the primary's definition (2026-11-27)

Measured on the first finished arm (`fixed@p0.25`, seed 0, CHEMBL84347) by drawing from
the final adapter:

| draws | distinct molecules | distinct eval-filter survivors | most-sampled molecule |
|---|---|---|---|
| 100 | 41 | 12 | 33 draws |
| 400 | 95 | 33 | **214 draws (53%)** |

Distinct molecules grow sub-linearly in draws (4x the draws gives 2.3x the molecules),
and one structure takes over half the probability mass.

**This is expected, not a misconfiguration.** `--beta 0.04` is the conventional GRPO KL
coefficient (DeepSeekMath's value), it is active, and it is part of the shared
fingerprint -- so every arm trains under identical collapse pressure. The comparison is
unaffected; the *resolution* of the comparison is what suffers, because each cell
contributes ~33 independent molecules rather than 400.

**What it forced.** The primary was averaging per-lead rank change over rows, which with
53% of mass on one molecule would have made half of a cell's statistic a property of a
single structure. An adversarial test settled it: an arm with 30 genuinely good distinct
molecules against an arm with 30 mediocre ones plus one slightly-good molecule sampled
200 times gives

    unique-weighted   +0.2810 vs -0.2096  -> correct arm wins, 10/10 leads
    row-weighted      +0.2810 vs +0.3193  -> WRONG arm wins, p 0.006

Row-weighting returns a significant result in the wrong direction. The primary therefore
averages over **distinct molecules**, the ranking pool is deduplicated so a repeated
molecule does not occupy many rank positions, and the row-weighted figure is reported
beside it with a `top_mol_share` column per cell -- the gap between the two being the
collapse itself.

**Two consequences for the report.**

1. **Diversity is a secondary result, not just a caveat.** Distinct-molecule count and
   `top_mol_share` per cell are now computed for every arm, so "does a tightening floor
   collapse the policy harder than a fixed one?" is answerable from the same runs. It is
   a real question: the curriculum's early looseness might preserve exploration, or the
   moving target might destabilise it. Either answer is interesting and costs nothing
   extra.
2. **Per-cell sample size is set by collapse, not by the draw count.** `--n 400` yields
   ~33 usable distinct molecules per cell. Pooling ten seeds per (lead, arm) gives a few
   hundred, which is adequate for a per-lead mean. Drawing far more than 400 per run
   would buy little, since distinct molecules grow sub-linearly -- worth knowing before
   paying for it.

**A scheduling note, since it cost a result.** The chain slice and the diversity job both
wrote `candidates_final.csv` in the same run directory, so the slice's endpoint number
mixed a 40-row and a 400-row version of its own input. Production scoring must not run
concurrently with re-sampling the same run. Not a code fault; a job-ordering one.

### Boltz-2 replicate noise is small, and the endpoint uncertainty is now quantified

`scripts/boltz_replicates.py`, 5 molecules spanning pActivity 4.23-9.48, 8 seeds each,
cached MSA, one GPU:

| molecule | pActivity | affinity sd | range |
|---|---|---|---|
| CHEMBL317703 | 9.48 | 0.036 | 0.118 |
| CHEMBL319709 | 4.23 | 0.049 | 0.144 |
| CHEMBL3648098 | 6.41 | 0.020 | 0.061 |
| CHEMBL3655762 | 8.00 | 0.075 | 0.212 |
| CHEMBL5562769 | 7.35 | 0.050 | 0.136 |

- mean within-molecule sd **0.0460 log10 units** = a factor of 1.11x in IC50 =
  **0.06 kcal/mol** at 298 K
- between-molecule sd of the means **0.8941**
- **signal-to-noise 19.4**

Propagated into the validation gate by resampling every molecule's score under that
noise (2,000 draws): the observed Spearman -0.4380 becomes mean **-0.4354, sd 0.0092,
95% [-0.4521, -0.4162]**, with **100%** of resamples still negative and significant, and
**98.8%** of top-25 membership retained between replicates.

**Why this was worth measuring.** The concern was explicit: published run-to-run
variation in Boltz-2 affinity has been reported as high as ~1.5 kcal/mol, which is the
same order as the differences this study wants to rank, and the validation gate was run
**unseeded** (`boltz predict --seed` defaults to None) so -0.4380 was one draw from a
distribution of unknown width. It is now a draw from a distribution of width 0.009.

**State the scope precisely, and do not overclaim against the published figure.** What
is measured here is *seed* variance with the protein, the cached MSA and the YAML held
fixed -- which is exactly the variance that matters for "is one replicate per candidate
enough?", and the answer is yes. It is **not** a measurement of sensitivity to a
different MSA, a different protein conformer, or a re-run of structure prediction, any
of which could be larger. The published figure may well be measuring those. No claim is
made that it is wrong.

**Consequence for coverage.** The `docs/04` note above said to decide Boltz's top-k from
this measurement: if noise were large, more molecules per cell would be the only way to
recover power. Noise is small, so extra coverage buys nothing *against noise*. It still
buys precision in the per-cell mean over molecules, which is a different thing -- and
since a cell yields only ~33 distinct eval-filter survivors at `--n 400`, a top-k of 50
simply takes all of them. `slurm/score_boltz.sbatch` therefore uses `--top-k 50`, which
in practice means "every survivor", the simplest and most complete choice.

**For the report, this is the strongest statement available about the oracle.** Of the
two scorers, the one that works is also reproducible to 0.06 kcal/mol, and the
confidence interval on its headline correlation is measured rather than assumed.

### The evaluation chain runs end to end (2026-11-27)

One trained arm, all the way to an endpoint number, on real data:

```
400 draws -> 95 unique -> 312 pass the eval filter -> 33 DISTINCT survivors
          -> 43 molecules docked (33 + the 10 leads) -> 40 scored
          -> endpoint computed
```

`fixed@p0.25`, one lead, one seed: mean rank change **+0.2756 unique-weighted** against
**+0.3502 row-weighted**, with `top_mol_share = 0.693`. The paired test correctly refused
to run, naming the missing arm.

**That gap is the mode-collapse correction working on real data, not just on the
adversarial test.** One molecule is 69% of this cell's rows, and row-weighting moves the
statistic by 27% relative as a result. The synthetic test showed row-weighting could
inflate a wrong arm to significance; this shows the inflation is present in the actual
runs at the scale that test assumed.

Descriptive only, and reported as such: surrogate-to-Vina transfer over the 30 distinct
scored molecules is rho(reward, Vina) = -0.2706 (p = 0.148), rho(predicted activity,
Vina) = -0.0401 (p = 0.834). Negative is the direction transfer would take, but nothing
is significant at n = 30 and **Vina failed its own validation gate**, so this says as
much about Vina as about the surrogate. The same check against Boltz, once candidates are
scored, is the one that will mean something.

### Deferred, on purpose: PoseBusters pose-validity checks

**Decided 2026-11-27 (user: "save the posebuster for later").** Not done, and the
omission belongs in the report's limitations rather than being left implicit.

What it is: a geometry checker for docked poses (Buttenschoen et al., 2024) --- bond
lengths and angles, internal clashes, protein clashes, ring planarity, stereochemistry,
and whether the ligand actually sits in the pocket. It exists because deep-learning
docking methods were found to produce a large share of poses that score well and are
physically invalid.

Why it is defensible to skip. The endpoint never uses the poses: candidates are ranked by
Boltz-2's affinity number. The redocking control already establishes that the setup
reproduces a known crystal pose to a median core RMSD of 0.24 A, so the geometry of *the
one case that can be checked against ground truth* is verified.

Why it is not free, stated honestly. An implausible pose can produce a misleadingly good
score, so pose validity is not entirely orthogonal to a score-based claim. And nothing
here checks the poses of the generated molecules, which are the ones the result rests on.

When to revisit: if the arm comparison comes out marginal and every additional piece of
defensibility matters. It is roughly an hour of work plus one dependency
(`posebusters`), a new dependency, which would have to be justified first.

### First cell verified: `1/1 cells are controlled comparisons` (2026-11-27)

The central methodological claim, checked mechanically on real GPU runs for the first
time. `verify_arms.py` on cell (CHEMBL3655762, seed 0), all eight configurations:

- one shared code fingerprint, `c35ae7f8d199`, across all eight
- one GPU model, NVIDIA L40S, across all eight
- one evaluation floor, 0.5256, across all eight
- floors differing exactly as designed and in nothing else:
  curriculum `0.4767 -> 0.5256`, both fixed arms flat (`0.5256` and `0.5`),
  loosening `0.5256 -> 0.4767`

`all checks passed`. The final gate is the same command over all 100 cells reporting
**100/100**.

Worth recording why this had never passed before: under the original config-major array
ordering the first complete cell would not have existed until task 700 of 800, and under
the original fingerprint definition -- which hashed `src/eval/` -- it could not have
passed at all while the evaluation code was under development.

### Every pipeline path has now run on real data (2026-11-27)

Boltz-2 scored real candidates for the first time -- previously it had only seen the 40
validation molecules. One complete cell (CHEMBL3655762, seed 0), all eight arms, a random
25 per (lead, arm): 71 of 72 molecules scored in 18.6 min on an RTX PRO 6000, then
`compute_endpoint.py` produced per-arm numbers. Nothing in the chain is untested now.

**The numbers are not evidence.** One lead, one seed, 43-50 distinct molecules per arm,
and the paired test correctly refused ("only 1 paired leads"). Recorded for the
observation below, not for the ordering.

**Every arm's mean rank change is negative, about -0.42 to -0.47.** Boltz ranks the
starting lead above roughly 94% of the generated candidates. CHEMBL3655762 is a real
optimized compound at pActivity 8.00, and after 1,250 GRPO updates the policy produced
molecules its surrogate scored higher and the held-out oracle scores lower.

That is the over-optimization signal this project was built to measure, appearing in the
first cell. If it holds across leads, the headline result is "the surrogate was gamed,
and here is the magnitude" rather than "tightening beats fixed" -- a legitimate finding,
and one the design anticipated, since the whole reason the surrogate cannot judge the
outcome is that the policy spent the run optimizing against it. The report should be
prepared to lead with it.

**What is deliberately not claimed.** curriculum-linear sits top (-0.4233) and
loosening-step bottom (-0.4657), which is the direction the hypothesis predicts. The
spread across all eight arms is 0.04, from one cell, with no test available. That is
noise until many more cells land, and calling it anything else would be the exact error
the mode-collapse and selection-bias fixes were made to prevent.

Two smaller observations: 1 of 72 molecules failed to score (1.4%), and `top_mol_share`
here is 0.15-0.33 against 0.69 measured on CHEMBL101801 -- mode collapse varies
substantially by lead, which the diversity secondary will capture.

### A per-user GPU cap of 8 governs the schedule

The array's pending reason is `QOSMaxGRESPerUser`, not `(Resources)`: the `gpu` QOS
allows **`gres/gpu=8` per user in total**, any type (plus per-type caps of 8). Holding 7
L40S for training and 1 RTX PRO for Boltz is the cap, which is why two free L40S sat
unused.

Consequences:

- the array cannot exceed 8 concurrent regardless of cluster load, so its floor is
  800 x 9.75 min / 8 = **about 16 hours**
- **GPU evaluation competes directly with training.** The ~23 GPU-hour production Boltz
  run would cost a quarter to a third of training throughput if overlapped, so it waits
  until the array drains
- the CPU steps -- candidate sampling and Vina docking -- do not compete at all
  (64 of 21,600 cores in use), so those are the ones that overlap training

## Coverage upgrade and the best-of-N gap (2026-11-27, array at 151/800)

Two changes, both decided while still blind to production arm results. The only
Boltz output in existence at the time was the 71-molecule cell-0 pipeline check.

### 1. Boltz scores every survivor (docs/01 change 7)

The subset budget was wrong, and wrong in an instructive way: it costed the
work against sampled **rows** when scoring is deduplicated on canonical
SMILES. Measured over the first 151 runs, 147,347 eval-filter survivor rows
across the three checkpoints collapse to **2,417 distinct molecules** -- a
factor of 61, because the policy mode-collapses and the arms share a core and
a floor.

| | rows | distinct |
|---|---|---|
| initial | 59,287 | 918 |
| middle | 59,801 | 1,581 |
| final | 60,282 | 1,156 |
| all three | 147,347 | **2,417** |

Projected to 800 runs plus best-of-N: ~7,000-10,000 complexes, 41-58
GPU-hours, 5-7 hours across 8 GPUs. Cheaper than the subset it replaces.
Reasoning, the two honesty conditions and what coverage cannot fix are in
docs/01 change 7.

A byproduct worth keeping: the eval-filter pass rate across checkpoints, now
over 151 runs and all ten leads rather than the slice's single lead.

```
initial 27.2%  ->  middle 49.1%  ->  final 82.3%
```

The slice's 3/40 -> 4/40 -> 16/40 generalises. Training moves the constrained
quantity, hard.

### 2. best-of-N was never scheduled for an oracle

`best-of-N` is arm 1 of the four in `docs/00-project-overview.md` -- the frozen policy, the arm
that isolates *whether training helps at all* -- and because it does not
train, it is not in the 800-run array. Its 20,000 molecules had sat unscored
by any oracle since phase 4.

That is the gap that matters most, because the first full-pipeline cell put
every trained arm's mean rank change **below** its lead, and two very
different stories produce that: the policy over-optimised the surrogate, or no
decoration of this core beats the lead and training is beside the point.
Without best-of-N the two are indistinguishable.

`scripts/bestofn_candidates.py` adapts it into the candidate schema. It reads
each lead's evaluation floor from the arm runs' own `summary.json` rather than
re-deriving it from `cores.yaml`, because a second subtly different number for
a settled quantity would filter best-of-N at a different threshold from the
arms it exists to be compared against. It writes `seed = -1` and contributes
no between-seed variance, because best-of-N drew N=2000/lead in one pooled
pass and has no per-seed structure to recover.

Result: 5,379 survivor rows -> **2,247 distinct molecules**. Its per-lead
diversity exceeds the trained arms' on several leads (459 against 228 on
CHEMBL5950534, 395 against 107 on CHEMBL3960677), which is itself a finding:
training reduces diversity. And the two thin leads are thin here too
(CHEMBL3648123 29 distinct, CHEMBL418985 56), which partly exonerates
training for them -- those cores are intrinsically low-diversity at their
floor.

### 3. A checkpoint-filter bug this surfaced

`compute_endpoint.py` had no checkpoint filtering. Harmless while only
`candidates_final.csv` was scored; wrong the moment all three checkpoints are.
It would have put initial-, middle- and final-checkpoint molecules into one
percentile-rank pool per lead and one (lead, arm, seed) group, averaging each
arm's final performance together with its own early draws -- a diluted
quantity biased toward the untrained policy by construction. Fixed with
`--checkpoint` (default `final`), which always keeps the lead rows and
best-of-N.

`--trajectory` reports the endpoint at initial/middle/final, which is the
direct over-optimisation measurement: surrogate reward rises across
checkpoints by construction, so if the held-out oracle's rank change falls
over the same checkpoints, the policy bought surrogate score with real-oracle
quality.

### 4. A free internal control

At the `initial` checkpoint all eight arms report **identical** rank change
and identical unique-molecule counts (-0.4329, 22.5 unique, on the cell-0
data). That is expected and worth reporting: before the schedules diverge all
arms *are* the same policy, so identical values confirm sampling is
deterministic given the seed and that the arms genuinely start from the same
place. It costs nothing and it checks something the fingerprint cannot.

### Also fixed

- `--boltz-unit lead-arm-seed` was an accepted choice that no branch handled,
  so it silently fell through to full coverage -- an 8x budget overrun for
  anyone who passed it. It now groups by seed as named.
- `slurm/score_boltz.sbatch` drops its pinned card type. Training pins
  `nvidia_l40s` because within a cell the arms must differ only in the floor
  schedule. Scoring cannot acquire that requirement: molecules are
  deduplicated, so a molecule gets exactly one score shared by every arm that
  proposed it, and a card-type difference adds noise across molecules but
  never bias between arms. Untyped takes whatever frees first.
- `slurm/score_vina.sbatch` widened to the same molecule set. Vina adjudicates
  nothing after failing its gate, but the agreement-conditioned confirmatory
  endpoint needs both scorers on the *same* molecules.

## Change 7's budget, re-measured at 252 runs (2026-11-27, 23:40)

Change 7 projected the full-coverage Boltz budget from the first **151** runs.
At **252** runs the projection is confirmed and can be tightened, so no future
session needs to re-derive it. The production command was rehearsed on the
cluster with `--count-only`, which exercises the real selection, dedup and
shard path without touching a GPU:

```
read 727 candidate files, 307,487 rows
  boltz unit full: no subset, every survivor (155,033 rows before dedup)
  5,472 unique candidate molecules + 10 starting leads
shard 0/16: 343 molecules of 5,482
```

The distinct-molecule count **saturates hard** in the number of runs:

| runs | distinct survivor molecules (arms only) |
|---|---|
| 20 | 1,817 |
| 40 | 2,682 |
| 100 | 3,059 |
| 160 | 3,661 |
| 200 | 3,883 |
| 252 | 4,042 |

The marginal run adds **3.1** new distinct molecules over the last 52 runs,
against 90.8 per run over the first 20. Extrapolated to 800 runs that is
**~5,700** arm molecules; unioned with best-of-N's 2,247 (current overlap 817)
the oracle set lands near **6,900** -- the low end of change 7's 7,000-10,000
projection, so the 41-58 GPU-hour figure is an upper bound.

The extrapolation is trustworthy because the array is **executing in a
balanced order**, not lead-by-lead: at 265 finished runs all 10 leads, all 8
arms and all **80/80 (lead, arm) cells** are already represented, 33-34 runs
per arm and 24-32 per lead. The remaining runs are therefore additional
*seeds* of cells already sampled, which is the case that overlaps most. A
lead-by-lead order would have made the flattening an ordering artifact; this
order makes it real saturation.

Two consequences:

1. **16 shards and `--time=06:00:00` are correctly sized.** 6,900 molecules /
   16 shards = ~431 each, at the measured ~23 s/complex = **~2.8 h per shard**,
   less than half the walltime. Under the 8-GPU cap the 16 shards run as two
   waves, ~5.6 h wall. No change to `slurm/score_boltz.sbatch`.
2. **The saturation is itself a result, not just a budget input.** 252 runs of
   a 1,250-update policy produce 4,042 distinct gate-passing molecules, and the
   252nd run contributes three. This is mode collapse measured at the
   population level rather than within a single run, and it belongs in the
   report's Mode collapse paragraph alongside the per-run unique counts. It is
   also the honest reason full coverage is affordable: the arms are not
   exploring 150,000 molecules, they are re-proposing 4,000.

Verification at the same point: `verify_arms.py results/arm_*` reports
**33/34 cells are controlled comparisons**, the single failure being the cell
still training (CHEMBL3648123 seed 3, five arms outstanding). Every *complete*
cell passes, every lead carries a distinct floor, and `check_frozen.py` reports
all 27 frozen inputs unchanged. `scripts/bestofn_candidates.py` has been run on
the cluster, so `score_boltz.sbatch`'s precondition is already satisfied ahead
of the watcher reaching it.

## The oracle was scoring the wrong species (2026-11-28, 16:50)

Found while checking why the first finished Boltz shards reported 609, 611, 608
and 597 scores out of 652. Not a shard failure: `boltz rc=0` on all four.

**What was wrong.** `src/reward/compose.py` standardizes every molecule before
scoring it -- strips counterions, neutralizes charges -- and the surrogate, QED,
SA and the Tanimoto gate all act on that standardized parent
(`tan = components.tanimoto_to_lead(safe, lead_smiles)`, where `safe` is built
from the standardized SMILES). So `passes_eval_filter` is a property of the
parent. `score_candidates.py` sent the oracle the raw `smiles` column instead:
the policy's unstandardized decode.

Measured over all 800 runs plus best-of-N:

| quantity | value |
|---|---|
| survivor rows whose raw decode != its standardized form | 8.63% (42,875 / 497,069) |
| distinct raw survivors | 10,415 |
| distinct standardized parents | 9,370 |
| raw molecules that standardize to something else | 2,277 |
| of those, multi-fragment | 714 |

Two consequences. Boltz refuses a multi-component ligand at input validation,
so the salts and solvates produced no prediction directory and no score --
95% of the missing molecules in each shard were multi-fragment, the remaining
~2 per shard being genuine Boltz failures at ~0.3%. The rest of the diverging
molecules *were* scored, in the wrong protonation state. And deduplication,
which the entire oracle budget rests on, counted one parent appearing as both
a free base and a salt as two distinct molecules.

**Why it was a confound and not noise.** The divergence rate is not uniform
across arms:

| arm | rows where raw != standardized |
|---|---|
| curriculum-cosine / linear / step | 8.22 / 8.27 / 8.31 % |
| fixed@p0.25 / p0.5 | 9.23 / 9.06 % |
| loosening-cosine / linear / step | 8.48 / 8.40 / 8.47 % |
| **best-of-N** | **14.85 %** |

The arm most affected by the silent drop is the one that isolates whether
training helps at all.

**Why it survived.** `compute_endpoint.py` already counted distinct survivors
and pass rates by `std_smiles` while joining oracle scores on raw `smiles`.
The inconsistency was inside a single script, where neither half looks wrong
on its own. The end-to-end check that validated the chain was 40 draws on one
lead -- too small to contain a salt form.

**The fix.** One molecule key, computed once by `compute_endpoint.oracle_key()`
and `score_candidates.mol_key()`: canonical `std_smiles`, falling back to
`smiles`. The rank-dedup pool uses it too, so a parent occupies one rank
position rather than one per salt form. Verified: 0 of 214 molecules in a
six-file smoke test are multi-fragment or unparseable under the new key.

**What was kept.** The queued half of the Boltz array was cancelled (wrongly
keyed, no GPU spent). The eight first-pass shards were kept, because for the
~91% of molecules whose decode already equals its standardized form their
scores are scores for the right species. `slurm/topup_and_endpoint.sh`
snapshots those as a frozen prescored set, measures the corrected total rather
than trusting a constant, and runs a top-up pass over the remainder.

**Two traps worth not rediscovering.**

- `--out-dir` is mandatory on the top-up. Boltz's prediction cache is keyed by
  a per-shard index (`m000123`) recorded in `map_NNNN.json`, and `boltz.run`
  omits `--override`, so it skips any record whose prediction directory already
  exists. Reusing `results/oracle_boltz/` would match this pass's `m000123`
  against the first pass's prediction for a *different* molecule and write a
  confident score for the wrong structure.
- A coverage gate must intersect the target molecule list, not divide by a
  count. After the key changed the merged file legitimately holds first-pass
  rows that are not in the target set at all, so a ratio would read high while
  coverage of the molecules that matter was low. `--count-only
  --dump-molecules` writes the target set for exactly this.

**On the gate that caught it.** The 95% coverage gate added the night before is
what stopped this -- it would have refused to compute the endpoint at 93.4%.
But its remediation message said "resubmit the missing shards", and that fix
would have failed indefinitely, because the molecules were unscorable rather
than unscheduled. A gate that detects a shortfall is not the same as a gate
that explains it.

## Graph-GA as the external non-RL control (2026-11-28, 20:30)

### Why a baseline the project does not own

The four arms isolate the *schedule*: best-of-N asks whether training helps,
fixed-GRPO is the floor-held-still baseline, loosening-GRPO asks whether
*tightening* matters or only movement. What none of them answers is the
question a reader asks first -- **does any of this beat a genetic algorithm?**
Lead optimization under a similarity constraint has a standard non-RL answer,
and if Graph-GA matches curriculum-GRPO at the same budget then the schedule
result is a result about GRPO, not about molecular optimization.

The operators are deliberately **not** reimplemented. `mol_ga==0.2.1` provides
the graph crossover and seven-operator mutation set of Jensen (2019), which is
what GuacaMol's Graph-GA baseline uses. A hand-rolled GA that underperforms is
indistinguishable from evidence that GRPO wins, which is the one conclusion
this control exists to make falsifiable.

What the wrapper owns, and mol_ga does not:

1. **The fitness function is this project's reward** -- the same
   `src.reward.compose.score` the arms trained against, gated at the same
   per-lead evaluation floor, read from the arm runs rather than re-derived.
   A baseline optimizing a different objective answers nothing.
2. **The starting population is the lead and mutants of it.** mol_ga's default
   samples a molecule library, which here would start almost entirely below
   the Tanimoto floor and score exactly 0, leaving selection nothing to act
   on. This is lead optimization: the search starts at the lead.
3. **The budget.** Which turned out to be the whole difficulty.

### Three budget errors, all caught by the vertical slice

The slice earned its keep three times over, and every one of these would have
produced a number that looked right in a table.

**Error 1: seeding was free.** The seed pool is scored to find out which
mutants clear the floor, and that pool is larger than the population it
yields: on CHEMBL84347 a 300-molecule pool gave **18** gate-passing mutants.
Charging the budget only `population_size` (100) would have let the run
overspend GRPO's budget by about 2x while reporting a number inside it. Fixed
with one `seen` cache shared across seeding and the GA, so the budget covers
every surrogate call the baseline makes.

**Error 2: the budget was never spent.** 98 generations at 200 offspring each
-- the count the budget affords *if every offspring is novel* -- consumed only
**7,022 of 20,000** distinct evaluations, because the population converges and
offspring repeat into the cache. Stopping there would have handed GRPO 20,000
reward calls and the baseline 7,022, then called it an equal-budget
comparison. A baseline that is weak because it was stopped early is the one
thing this control must not be. Fixed with a continuation loop: each chunk
restarts mol_ga from the population the last chunk reached, sharing one cache
so nothing is rescored, ending on the budget, on genuine convergence
(`min_new_per_chunk: 50`, reported) or at the generation cap.

**Error 3: `trace.csv` overstated the spend 56x.** mol_ga's `num_func_eval` is
already cumulative *within a chunk*, and summing it reported **397,509**
evaluations on a run that made 7,022. Renamed to
`molga_cache_misses_in_chunk`; `summary.json`'s `unique_evaluations` is
authoritative.

### The wall-clock ceiling, added after the fix made runs 30x longer

Spending the budget honestly took one run from 6 min to **~3 h**. None of the
three stopping rules is bounded in time and the array has an 8 h walltime, so
a run Slurm kills writes no `summary.json` and no candidates: 100 runs could
have spent 800 core-hours and left nothing. `max_seconds: 23400` (6.5 h) ends
the search, the last chunk is trimmed to fit from the run's own measured
seconds-per-generation rather than overrunning by a whole chunk, and
`stopped_on` records which bound fired. `"budget"` and `"converged"` mean the
baseline got everything it could use; `"time"` and `"cap"` mean it was cut off,
which changes how the comparison must be read. A time-limited baseline is
reported as time limited.

### Both budget conventions, because the literature disagrees

| Convention | GRPO per run | Graph-GA per run |
|---|---|---|
| **UNIQUE** (distinct molecules scored) | far below 20,000 under mode collapse | 20,000, by construction |
| **PROPOSALS** (every molecule handed to the reward) | 20,000 = 1,250 updates x group 16 | `init_pool + generations x offspring`, far above 20,000 |

GRPO pays for every sampled completion whether or not it has produced that
molecule before; mol_ga caches, so it pays only for distinct molecules. The
loop targets UNIQUE, which is the **generous** convention for the baseline:
Graph-GA is offered at least as many evaluations as GRPO under either reading,
and if curriculum-GRPO wins anyway the claim is stronger for it. Both figures
are in every `summary.json` and both are reported.

### The baseline does not touch the primary endpoint

The primary statistic is a **percentile** rank within the pool of molecules
scored for that lead, so adding Graph-GA's molecules to the pool moves every
arm's percentile -- including arms whose own molecules did not change. Writing
the baseline into `endpoint_primary` would silently restate the pre-registered
result on a different pool.

So Graph-GA gets its own run id, `endpoint_with_baseline`, scored in a third
oracle pass (`--out-dir results/oracle_{sc}_ga`, `--prescored` the first two
passes). `endpoint_primary` stays arms-only and `numbers.tex` is regenerated
from it. `slurm/graphga_and_endpoint.sh` reports each run's budget use and
whether reward rose *before* spending any GPU, so a baseline that failed to
optimize is not sent to an oracle.

### What the 100 runs measured (2026-11-28, 20:55)

The array ran 100/100 in **29 minutes** on the `cpu` partition -- 10 leads x 10
seeds, no duplicate cell, no missing cell, no failure, no traceback. Per-run
cost 463-1,557 s on 8 cores.

| | measured over 100 runs | before the budget fix |
|---|---|---|
| unique evaluations (budget 20,000) | 19,264-20,059, median **19,678** | 7,022 |
| proposals (GRPO spends 20,000) | 43,542-124,331, median **62,065** | -- |
| generations | 216-620, median 309 | 98 |
| best reward | 0.671-0.840, median **0.738** | -- |
| final-population mean reward | 0.630-0.764, median 0.689 | -- |
| candidates clearing the eval floor | **100/100 in every run** | -- |
| `stopped_on` | 94 converged, 6 budget, **0 time, 0 cap** | -- |

**The budget is spent, and the wall-clock ceiling never fired.** Every run
ended either on the budget or by demonstrating the remaining budget was
unspendable by its population. Under the PROPOSALS convention the baseline
received **2.2-6.2x** GRPO's 20,000, so it is generously resourced under
either reading of "same budget" -- which is the point: a curriculum result
against a Graph-GA that proposed six times as many molecules is a stronger
result, not a weaker one.

**It is not a strawman.** No run failed to find a gate-passing molecule, and
every run's 100 reported candidates clear their lead's evaluation floor.
Per-lead median best reward spans 0.671 (CHEMBL3655762) to 0.837
(CHEMBL418985), with all ten seeds present for every lead.

**Seeding breadth did not determine the outcome.** `init_gate_passing` ranges
2-93 (median 29), and the run seeded with only **2** gate-passing mutants
(`graphga_s3_CHEMBL418985`) returned the single *highest* best reward in the
whole array, 0.8397. No run triggered the low-signal note. So the baseline's
strength is not an artifact of how generous its starting population happened
to be.

**A measured 0.3% budget overshoot, self-reported.** 6 of 100 runs exceed
20,000 unique evaluations, by at most **59** (0.295%). The budget is checked
between continuation chunks, so a chunk's final generation can add up to
`offspring_size` molecules past the line, and each such run carries its own
`BUDGET EXCEEDED` note. This is left as it is rather than fixed: truncating
mid-generation would mean scoring a partial generation and distorting the GA's
own selection, and the overshoot runs in the baseline's favour, so it cannot
manufacture the comparison this control exists to test.

**The three-hour figure was wrong, and worth recording as a measurement
hazard.** The vertical slice reported ~3 h per run, which is what prompted the
wall-clock ceiling. It was measured on the login node with *two copies of
itself* competing for the same cores. On a dedicated 8-core allocation the
same work is 8-26 min: chunk 0 alone (98 generations, 8,469 evaluations) takes
2.7 min. A timing measured under self-contention is not a timing.

### What the contrast measured (2026-11-29, 20:55)

`endpoint_with_baseline` completed in 17 min. `scripts/graphga_contrast.py`
writes `results/graphga_contrast/contrast.json`, and the comparison needs four
measurements rather than one, because the baseline is not another arm: it
optimizes the same reward through a different search, over a different action
space, and offers a different number of molecules.

**1. On the shared objective, Graph-GA beats every arm, decisively.** Best
reward found per (lead, seed) cell, paired per lead with seeds averaged first:

| | mean best reward | vs Graph-GA | Wilcoxon p | leads favouring arm |
|---|---|---|---|---|
| Graph-GA | **0.7373** | — | — | — |
| curriculum-linear | 0.5601 | −0.1772 | **0.0020** | **0/10** |
| fixed@p0.25 | 0.5600 | −0.1772 | 0.0020 | 0/10 |
| loosening-step | 0.5675 | −0.1698 | 0.0020 | 0/10 |

p = 0.001953 is the floor of a 10-pair Wilcoxon, and no arm wins on a single
lead. This is the one quantity both methods were pointed at, so it needs no
translation, and it is the strongest effect anywhere in the project.

**2. It is not a draw-count artifact.** The GA reports its converged population
of 100 molecules; an arm reports the distinct survivors of 400 stochastic
draws, which mode collapse reduces to 38.2. A maximum over more draws is larger
for free, so the GA is subsampled to 38 distinct per cell, 200 replicates. Its
best reward falls from 0.7373 to **0.7297** and the contrast is unchanged:
−0.1696 against curriculum-linear, p = 0.0020, 0/10. The draw-count asymmetry
accounts for 0.008 of a 0.177 gap.

**3. But the two methods are not solving the same problem, and this is the
finding.** At essentially *matched* similarity to the lead — mean Tanimoto
0.5167 for Graph-GA against 0.5224 for curriculum-linear — each cell's best
molecule retains the committed core in:

| | best molecule retains the committed core |
|---|---|
| Graph-GA | **8/100** |
| every GRPO arm | **100/100** (by construction) |

The arms decorate a committed core at fixed attachment points, so retention is
structural. Graph-GA's operators mutate the whole graph and are bounded only by
the Tanimoto floor, and it used that freedom in 92 of 100 cells. So part of the
reward gap is a search-space gap, not an optimizer gap, and the comparison must
be reported as such.

**The sharper reading is about this project's own device.** The floor is the
mechanism being scheduled — the entire subject of the experiment — and it is
there to express "stay near the lead". Graph-GA satisfied it exactly as
written, at the same numeric Tanimoto as the arms, while discarding the
scaffold 92% of the time. **A Tanimoto floor does not enforce scaffold
retention.** That is a limitation of the constraint, surfaced by the control
rather than assumed, and it is the most interesting thing the baseline
produced.

**4. The two oracles give opposite verdicts, and one of them failed its gate.**

| | Graph-GA | curriculum-linear | arm − GA | p | leads favouring arm |
|---|---|---|---|---|---|
| Boltz-2 (validated) | −0.2536 | −0.3798 | −0.1262 | 0.131 | 4/10 |
| Vina (**failed its gate**) | −0.2015 | +0.0998 | +0.3013 | 0.0020 | 10/10 |

Under the validated oracle the GA is ahead and the difference is not
significant. Under Vina the ordering reverses with high confidence. That
divergence is evidence against Vina, not for GRPO: Vina failed its validation
gate (+0.0702, p = 0.667), and over the 274,300 scored molecules the two
oracles **anti-correlate at Spearman −0.4982**. The mechanism is visible —
each is largely a logP proxy with opposite sign (logP→Vina −0.5526,
logP→Boltz +0.5115), and controlling for logP leaves −0.3010. So the honest
reading is Boltz's, and it does not show the trained arms beating a 2019
genetic algorithm.

**5. The primary endpoint is untouched, and the pool shift is now measured.**
Adding the baseline's molecules enlarges the per-lead percentile pool from
5,376 to 8,815 distinct molecules, which moves every arm's percentile including
arms whose own molecules did not change. Measured:

| pool | distinct | curriculum-linear − fixed@p0.25 (Boltz) | leads favouring |
|---|---|---|---|
| arms only (**pre-registered**) | 5,376 | **+0.0133**, CI [−0.0001, +0.0269], p 0.131 | 6/10 |
| with baseline | 8,815 | +0.0112, CI [−0.0006, +0.0234], p 0.160 | 6/10 |

Same sign, same lead count, CI still touching zero. The pre-registered figure
remains the one reported; the second is a robustness check, and the fact that
3,439 external molecules move the primary by 0.002 is itself reassuring.

**What this does and does not cost the claim.** The claim is curriculum versus
fixed, both GRPO, and the baseline cannot speak to it — it is not in that
contrast. What the baseline does establish is the boundary of the result: the
schedule effect is a result *about GRPO at this budget and action space*, not
a result about molecular optimization, because an off-the-shelf GA given the
same reward and a looser structural constraint finds better-scoring molecules
than any arm. Reporting that is the point of having built the control.

## Deferred to after the endpoint lands (2026-11-28)

Four independent reviews of the repo, read as a potential employer would. The
high-severity findings are fixed (see the commits of 2026-11-28); these are the
ones deliberately held, with the reason. **Nothing here affects a reported
number** — every item is about a stranger's ability to rerun the work, or about
internal structure.

### Reproducibility, in the order a stranger hits it

1. **Pin the ChEMBL release and record the raw dump's checksum.** The deepest
   hole: `src/data/fetch.py` hits the live REST API and `configs/data.yaml`
   names only the target, so a re-fetch today will not return 4,902 records and
   every downstream number — curated split, frozen surrogate, derived weights,
   calibrated floors — shifts. Add `chembl_release:` to the config and have
   `prepare_data.py` write the dump's SHA-256 and row count into `summary.md`.
   Cheap, and the single highest-value item on this list.
2. **The README's `choose_cores.py` step names five probe directories that are
   not in the repo**, and `configs/cores.yaml` `_provenance.runs` names the same
   five. The floors are already committed, so the step is provenance only — say
   so, and give the clean-clone path.
3. **`--surrogate-run` defaults are pre-swap** in `run_arm.py`, `grpo_slice.py`
   and `best_of_n.py` (`surrogate_relead84347`). The 800 runs are unaffected:
   `run_arms.sbatch` passes `surrogate_notautomer` explicitly and all 800
   fingerprints record it. But a stranger following the README trains
   `surrogate_notautomer` and then dies in `dmpnn.py`. Change the defaults after
   the array is fully drained, not before — they are inside the fingerprint.
4. **Nothing builds the Boltz MSA cache.** `src/eval/boltz.py` hard-fails
   without `results/boltz_msa/`, and `find_msa()` says to build it on a login
   node without giving the command. `src/eval/assets/cdk2_1oir.yaml` is the
   input; a six-line `scripts/build_msa.py` closes it.
5. **The README documents roughly half the pipeline.** The evaluation chain —
   `sample_candidates.py` → `score_candidates.py` → `compute_endpoint.py`, plus
   `run_graphga.py`, `bestofn_candidates.py`, and the three oracle gates — is
   absent. Better written once the chain has run end to end, which is why this
   waits.
6. **Accelerator defaults are `cpu` everywhere** and the README never says to
   pass `--accelerator gpu`. At the measured 60 s/update that is a ~21-hour run
   for one of 800, silently.
7. **A lock file.** The RL set is pinned hard and justified; `torch`,
   `chemprop`, `numpy`, `rdkit`, `scipy` float, and the surrogate is already
   non-bit-reproducible to ±0.04 RMSE. A committed `pip freeze` is the cheapest
   thing that would let someone reproduce the surrogate numbers.
8. **`slurm/` hard-codes this cluster** four ways (scratch path, the module
   collection it loads, typed `--gres`, partition names). A
   `slurm/README.md` naming the four lines to edit, plus `env.sh.example`,
   since `env.sh` is gitignored but sourced unconditionally by six scripts
   under `set -uo pipefail` *without* `-e`, so a failed source proceeds with
   whatever `python` is on `PATH`.

### Structure and verification

9. **Unify the molecule key.** One concept, two implementations with opposite
   null handling. Measured: 0 unparseable rows in 15,879
   sampled, so it does not fire — but it is the same stage pair where the
   raw-vs-standardized error cost a day. One function, drop-vs-fallback as an
   explicit argument. **Held because the endpoint is computing through both
   functions right now.**
10. **Test the pure functions.** There are none. `schedules.pass_fraction` *is*
    the contribution and is unverified; `compose.weighted_geometric_mean`'s
    zero-collapse property is the reward design's whole premise;
    `floor_for_pass_fraction`'s clamping is what stops a fabricated floor. All
    pure, all deterministic, all ten minutes of work.
11. **Move the primary endpoint into `src/eval/metrics.py`.** 624 lines of
    entry point, `main()` alone 231, so the headline statistic is neither
    importable nor testable — and the repository layout already claims the module
    exists.
12. **Validate the shard index.** `score_candidates.py` does not check
    `0 <= shard < n_shards`; a bad pair prints "0 molecules", exits 0 and writes
    no CSV. The hazard is documented in the sbatch comments and enforced by
    every caller remembering `N_SHARDS_FIXED` rather than by the code.
13. **Recompute the dead-group table** from `bestofn_final2` and replace the
    superseded one in `docs/01` (the range widens), and make `README.md` a
    consumer of `emit_numbers.py` so its quantitative claims cannot drift again.
