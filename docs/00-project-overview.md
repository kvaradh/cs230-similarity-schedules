# Project overview

Conceptual walkthrough of each component, in the order a molecule moves through the
system. This exists so that design choices are legible rather than arbitrary.

## The problem

Lead optimization means improving a molecule you already have, not inventing a new one.
That creates a tension: improving it requires changing it, but every change moves away
from the thing that was worth optimizing. Far enough away and you have lost the
properties that made it a lead.

So generative models in this setting always carry a constraint: generated molecules must
stay within some similarity distance of the starting lead. Standard practice sets that
distance once and leaves it fixed for the whole run.

This project asks whether moving it helps.

## 1. The data

ChEMBL (target `CHEMBL301`) supplies molecules with measured activity
(BindingDB was in the original plan and is **not** used: one endpoint, one source)
against CDK2.

IC50 and Ki are different kinds of measurement. IC50 depends on assay conditions
(substrate concentration in particular); Ki is closer to a thermodynamic constant.
Pooling them injects noise into the labels, so they are kept as separate endpoints.

Activity is converted to pActivity (negative log molar), so larger is more potent and
the scale is roughly linear in binding free energy.

The split is **scaffold-disjoint** (Bemis-Murcko). Test molecules have different core
structures from training molecules, so reported error measures generalization to
unfamiliar chemistry rather than interpolation within a family. A random split would
flatter the model and mislead us about where it fails, which matters because the whole
project is about what happens when a policy exploits exactly those failures.

## 2. The surrogate (D-MPNN)

A molecule is a graph: atoms are nodes, bonds are edges. The network assigns each piece
a hidden vector and passes messages between neighbors for several rounds. After round
one an atom knows its immediate neighbors; after round two, everything two bonds away.
Atom vectors are pooled into one molecule vector, and a feedforward head predicts
activity. Trained with MSE.

The "directed" part: in a plain MPNN messages live on atoms, so information reflects
back along the bond it arrived on and gets double-counted. A D-MPNN puts messages on
directed bonds, avoiding that immediate backtracking. This is what Chemprop implements.

Why a GNN rather than a Morgan fingerprint plus random forest: a fingerprint is a fixed,
hand-designed substructure count, while the GNN learns which substructures matter for
this property. **This should be verified, not assumed** — on a few thousand molecules,
fingerprint plus random forest is often competitive. Baselines are part of the plan.

**The ensemble.** Five members with different seeds. Where they disagree, we are off the
training distribution. That disagreement becomes the uncertainty penalty in the reward,
which is a published mitigation for exactly the overoptimization pathology this project
studies.

## 3. The representation (SAFE)

SMILES writes a molecule as one string, but it is brittle to edit: change a character
and you usually get something invalid or unrecognizably different.

SAFE rewrites the molecule as a sequence of fragments, so the string's structure mirrors
chemical structure. That makes "hold this core fixed, rewrite this piece" a natural
token-level operation, which is exactly what scaffold decoration needs.

## 4. The policy (safe-gpt)

`datamol-io/safe-gpt` is an 87M-parameter GPT-2-style transformer pretrained on roughly
1.1 billion SAFE strings, so it already knows what plausible chemistry looks like.

It is not retrained. LoRA inserts small trainable matrices alongside the frozen weights,
so roughly a million parameters update instead of 87 million. That is what fits the run
on a 24GB card and keeps iteration fast.

## 5. The reward

Components are on wildly different native scales (pActivity roughly 4-10, QED 0-1,
SA 1-10), so each is transformed to [0,1] before any weighting. Only then do weights
mean anything.

They are combined as a **weighted geometric mean**, not an arithmetic one. Under an
arithmetic mean, excellent predicted activity can mask terrible synthetic accessibility.
Under a geometric mean, any component near zero drags the whole score to zero. In lead
optimization every property has to be acceptable, not just the average, and the
arithmetic mean actively invites the degenerate solution we are trying to avoid.

Weights should be **derived from the best-of-N diagnostic**, not guessed. That run shows
which components already sit near their ceiling (weight is wasted on them) and which
actually vary across samples (those drive the gradient).

**The similarity gate is different in kind.** It is a hard condition applied on top:
below the floor, the reward collapses regardless of everything else.

## 6. GRPO

For each lead, sample a group of eight molecules and score them. Each molecule's
advantage is its reward relative to that group's own mean. Push the policy toward the
above-average members and away from the below-average ones.

Why GRPO rather than PPO: PPO needs a separate value network to estimate state value,
roughly doubling memory. GRPO uses the group as its own baseline, so there is no critic.
On a 24GB card that matters.

A KL penalty to the starting checkpoint keeps the policy anchored, which is what prevents
drift into degenerate output.

**Known failure mode worth designing against:** advantage is computed within the group.
If all eight members fail the similarity gate and receive zero, every advantage is zero
and the step teaches nothing. Published work has flagged that GRPO produces sparse
rewards under tight similarity constraints.

## 7. The hypothesis

Everything above is machinery. The contribution is one line of it: **the floor moves.**

In the control arm the floor is fixed from first step to last. In the curriculum arm it
starts low and rises on a schedule. Both arms finish at the same floor, so the comparison
is between paths, not destinations.

Two mechanisms are claimed, and the second is the stronger argument:

1. Early freedom lets the policy learn what the reward actually responds to; late
   tightening forces it to apply that knowledge near the lead.
2. A loose early floor keeps most samples inside the gate, so groups retain reward
   variance and the learning signal stays alive. Tightening later works because by then
   the policy produces molecules that pass anyway. **The curriculum is not only about
   exploration, it is about not starving GRPO of signal.**

## 8. Evaluation

The surrogate cannot judge the outcome. The policy spent the entire run optimizing
against it and may have found its errors rather than real chemistry. Grading with the
reward is grading the exam we wrote.

So final judgment comes from scorers the policy never saw: Boltz-2 (learned structure
and affinity) and docking (physics-based). These are mechanistically different from each
other, which is the point.

And the metric is not "did the score go up." It is "do two independent scorers agree this
beats the starting lead." Agreement is much harder to fake than any single number.

**Honest caveat to state in the writeup:** Boltz-2 is an independent *scorer*, not
independent ground truth. Its affinity head saw public data and CDK2 is heavily
represented there, so some agreement may be shared memorization rather than shared truth.

## 9. What the arms isolate

- **best-of-N** (frozen model, sample widely, keep the best): does training buy anything
  at all?
- **fixed-floor GRPO**: trains, but no schedule.
- **curriculum GRPO**: the method.
- **loosening GRPO** (added after this doc was written): does *tightening* matter, or
  only movement? A loosening floor moves just as much in the opposite direction.
- **Graph-GA** (added 2026-11-28): does any of this beat a genetic algorithm at the same
  budget? An external, non-RL control; see `docs/results-in-depth.md`.

The gap between fixed-floor and curriculum is the entire claim. Every other setting
between them must be identical, and `scripts/verify_arms.py` checks that mechanically
rather than by assertion.
