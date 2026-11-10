# Design decisions and what changed since the proposal

The proposal was submitted Oct 13 2026. A design review in early November changed three
things. Each change is recorded here with its reasoning, because the CS230 milestone
template requires stating what changed and why, and because a change made in response to
a tested assumption is evidence of good practice rather than indecision.

## Change 1: the primary metric

**Was:** per-lead docking-score improvement over the starting lead.

**Now:** agreement-conditioned rank improvement. Among candidates satisfying the common
final similarity floor, the fraction per lead ranked better than the starting lead by
**both** an independent scorer (Boltz-2) **and** a mechanistically different docking
scorer, with paired tests across leads and bootstrap confidence intervals. Raw docking
deltas are retained as secondary descriptive metrics.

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
