# Endgame plan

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

| Item | Why cut |
|---|---|
| Graph-GA baseline | New implementation and integration; answers a question adjacent to the claim, not the claim |
| Five-shape schedule ablation | Each shape multiplies run and analysis time; three arms already answer the question |
| 20-30 leads | Each added lead needs a core probe and commit; the probe leaks memory and wants one process per lead |
| 10+ seeds | Start at 3. Scale up only if a run turns out to be cheap |
| Oracle scoring beyond top-k | Only if the oracle lands early |

**Kept, because it costs a config and not code:** the loosening arm. Without it, a
curriculum arm beating a fixed arm shows that moving the floor helps, not that
tightening does, and that is the claim.

## Decision needed now: the primary endpoint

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

---

# Schedule

## Phase 0 — Unblock (Nov 17-18, 2 days)

Nothing here is hard; all of it blocks something later.

- [ ] `pip install trl peft` into the venv. Both are in `requirements.txt` and neither
      is installed.
- [ ] Replace CHEMBL211514 from `configs/evaluation_leads_backups.txt`. Needs: pick the
      replacement, probe its cores (one process, memory leak), commit a core and floor
      via `choose_cores.py`, rerun `prepare_data.py`, confirm `eval_lead = 10`.
- [ ] Fix `best_of_n.py` sampling: cap `n_samples_per_trial` below `--n` so the loop
      draws across several seeds. Re-run best-of-N and re-report pass rates.
- [ ] Decide the endpoint question above.
- [ ] Derive reward weights from the best-of-N component distributions, replacing the
      `(3,1,1)` placeholder. A component sitting at 0.9 for everything contributes
      nothing regardless of weight.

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

## Phase 2 — Runs and oracle, in parallel (Nov 23-27, 5 days)

Two tracks that do not depend on each other. Run both.

**Track A, training.** Three arms (fixed, curriculum, loosening) x 3 seeds x 10 leads =
90 runs. Budget from `docs/02`: ~1,250 updates per run at G=8. Parallelise across the
allocation; the whole set should be hours, not days, once one run works.

- Adopt published hyperparameters rather than discovering them: lr 1e-6 to 1e-5, KL
  beta 0.02-0.1, clip epsilon 0.2.
- Prefer a larger G than 8 if throughput allows. The dead-group rate is `(1-p)^G`, so G
  is the cheapest lever on it.
- Everything except the floor schedule identical across arms. Same seeds, same budget,
  same reward, same leads. Assert this in code, do not trust configuration discipline.
- Checkpoint at initial, middle and final so the oracle can score all three.

**Track B, oracle.** Build `src/eval/` from nothing:

- Install smina. Prepare the CDK2 receptor (a PDB structure with a bound ligand,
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
