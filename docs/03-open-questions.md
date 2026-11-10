# Open questions

Decisions that are **not** the agent's to make. Each one determines the shape of the
code, so settling them mid-build means rewriting. Each one is also a judgment call where
a plausible-looking wrong answer quietly breaks the experiment.

Agent: if a task requires one of these and it is still marked OPEN, stop and ask.

---

## 1. The ten evaluation leads — holdout granularity RESOLVED, list still OPEN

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

Consequence to keep in view: predicted activity near a lead is interpolation within a
known series, not extrapolation, so surrogate error there will be *lower* than the
scaffold-disjoint test RMSE reported in phase 2. The held-out test number is the honest
estimate for unfamiliar chemistry; it is not the error bar that applies at the leads.
This matters for the overoptimization framing and belongs in the writeup rather than
being discovered later.

The ten specific compounds are still **OPEN**: candidates are shortlisted from
`data/processed/CHEMBL301_IC50.csv` and the final pick is the author's.

A separate **near-lead test set** of 2-3 family analogs per lead is held out alongside,
to measure surrogate error in exactly the chemical neighbourhood the policy will
explore. These are additional to the scaffold-disjoint test split, which keeps its own
role as the unfamiliar-chemistry estimate.

---

## 2. Core and attachment-point decomposition — OPEN

Which atoms form the fixed core for each lead, and where the attachment points go.

This is the bindingness question in concrete form and it is the single decision most
likely to kill the project. A large core structurally guarantees high Tanimoto to the
lead, so the similarity floor never binds, all three arms coincide, and the result is a
null that says nothing about curricula.

Start small: a deliberately minimal core with two or three attachment points. Verify
empirically in phase 3 before committing.

**Decision:**
**Date:**
**Reasoning:**

---

## 3. The final similarity floor — OPEN, resolved by phase 3

Cannot be set until the bindingness probe shows where the empirical distribution sits.
Leave it as a config field and let phase 3 fill it in.

Expected to land somewhere in the 0.4-0.7 ECFP4 Tanimoto range. If the answer comes out
above 0.8, re-examine the core decomposition rather than accepting it.

**Decision:**
**Date:**
**Reasoning:**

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

**Decision:**
**Date:**
**Reasoning:**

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

- [ ] Boltz-2 runs within 24GB on the actual CDK2 complex. If not, plan an L40S rental
      for the oracle passes.
- [ ] Ensemble standard deviation actually predicts test error (calibration check).
      If it does not, the uncertainty penalty is injecting noise.
- [ ] A trivial descriptor baseline (logP alone) does not reproduce most of the
      cross-scorer agreement. If it does, the primary metric is measuring the wrong
      thing.
- [ ] Reward is not trivially hackable (five hand-built implausible molecules do not
      beat the sampled median).
