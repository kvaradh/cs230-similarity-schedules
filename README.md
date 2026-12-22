# Similarity Schedules for RL Lead Optimization

Reinforcement learning that improves a drug molecule without losing what made it worth
improving — and an honest measurement of whether the idea works.

**Kavin Varadharajulu** · Stanford CS230 (Deep Learning) final project · Fall 2026

[![verify](https://github.com/kvaradh/cs230-similarity-schedules/actions/workflows/verify.yml/badge.svg)](https://github.com/kvaradh/cs230-similarity-schedules/actions/workflows/verify.yml)

That badge is not a build. On every push it re-checks that the 800 training runs were
controlled comparisons, that the schedule functions behave, and that every number this
project reports still regenerates from the committed result files.

**[Read the report (PDF)](writeup/final.pdf)** — five pages, plus appendices. This page is the
short version; the sections below link the artifact behind every number in it.

## The question, and the answer

Lead optimization means improving a molecule you already have. Improving it requires
changing it, but every change moves away from the thing worth optimizing. So generative
models in this setting carry a **similarity constraint** to the starting molecule (the
"lead"), and standard practice fixes that constraint for the whole training run.

**What if it tightened instead** — loose early, so the model can explore, tight late, so
it is forced into genuine local optimization? Both settings finish at the same
constraint, so the comparison is between *training paths*, not endpoints.

**Answer: no, not measurably.** The schedule beat a fixed constraint by +0.013 on the
endpoint I registered before training (95% CI [-0.0001, +0.0269], p = 0.13, 6 of 10
molecules). That is a null, and I report it as one. The two findings that *did* reach
significance are both about the method rather than the hypothesis, and the sharper of
them undermines a premise the design was built on.

## How it works

I post-trained **SAFE-GPT** — an 87M-parameter transformer that writes molecules — with
**GRPO + LoRA** (PyTorch, TRL, PEFT) to improve ten starting molecules against CDK2, a
cancer drug target. A graph neural network scores what the policy produces; a similarity
gate decides what counts; scorers held out of training judge the result.

```mermaid
flowchart LR
  subgraph reward["Reward model (frozen during RL)"]
    C["ChEMBL CDK2<br/>2,043 compounds"] --> D["D-MPNN ensemble<br/>5 members"]
  end
  subgraph rl["GRPO training loop, 800 runs"]
    L["Starting lead<br/>+ its frozen core"] --> P["SAFE-GPT 87M<br/>+ LoRA r=16"]
    P --> M["Generated molecules"]
    M --> G{"Similarity floor<br/>+ alert filter"}
    G -->|"passes"| R["Reward:<br/>activity x QED x SA"]
    G -->|"fails"| Z["zero"]
    R --> A["GRPO advantage<br/>within group"]
    Z --> A
    A -->|"LoRA update"| P
  end
  D -.->|"predicts activity"| R
  M --> J["Held-out judges:<br/>Boltz-2 co-folding"]
  J --> E["Pre-registered<br/>endpoint"]
```

The floor schedule is the only thing that differs between arms. `fixed` holds it at the
final value; `curriculum` raises it to that value over training; `loosening` lowers it,
as a negative control that tests whether *tightening* matters or merely *movement*.

## What I found

Eight configurations x 10 random seeds x 10 held-out leads = **800 training runs**,
139.1 GPU-hours. Rank change is per-lead mean percentile change against the starting
lead under Boltz-2, the one judge that passed its validation gate; higher is better.

| Arm | Floor | What it isolates | Rank change | Dead groups |
|---|---|---|---|---|
| best-of-N | fixed, no training | whether training helps at all | -0.3209 | — |
| `fixed@p0.25` | fixed, tight | the matched control | -0.3473 | 2.74% |
| `fixed@p0.5` | fixed, looser | a matched *constant* alternative | -0.3322 | 0.22% |
| **`curriculum-linear`** | **rises** | **the contribution** | **-0.3340** | **0.32%** |
| `loosening-linear` | falls | tightening, or only movement? | -0.3427 | 1.26% |
| Graph-GA | fixed, not RL | whether any of this beats a GA | *(separate pool)* | n/a |

The `cosine` and `step` shapes land within 0.004 of their `linear` siblings; all nine
rows are in [`docs/results-in-depth.md`](docs/results-in-depth.md).

**1. The schedule did not help.** +0.0133 over the matched tight control, p = 0.131.
45.8% of the paired test's variance is seed noise rather than signal, and 24 leads would
be needed for 80% power at this effect size — but more leads are *blocked*, not merely
expensive: every remaining qualifying molecule already sits in the reward model's
training split, so adding one would void the held-out guarantee.

**2. Read the column, not the difference: no arm beat its own starting molecule.** Every
rank change above is negative. The +0.0133 headline is a difference between two
negatives. best-of-N trained on nothing and is negative too, so training here is shown
neither to help nor to hurt.

**3. The mechanism is real, and scheduling is not what buys it.** A GRPO group is *dead*
when every sample in it fails the gate, so every within-group advantage is zero and the
update teaches the model nothing. The schedule has **8.57x fewer** dead groups than the
tight fixed floor (p = 0.0020, 10 of 10 leads) — but against the *matched looser* fixed
floor it is a wash (0.69x, p = 0.57). A looser constant floor buys the same gradient
signal, with no schedule.

**4. The sharpest result is the one that undercuts the premise.** Graph-GA — a standard
genetic algorithm, optimizing the identical reward at the identical floor — beats every
RL arm on that reward (-0.1772, p = 0.0020, 0 of 10 leads). More importantly, its best
molecules **abandon the lead's core structure in 92 of 100 runs**, where the RL arms keep
it in **100 of 100**, at *matched* similarity to the lead (0.517 against 0.522). A
molecule can clear a similarity floor while discarding the scaffold that floor exists to
protect. The constraint this whole study treats as its instrument is doing less work than
the design assumed.

Losing to a genetic algorithm is the expected outcome, not an embarrassment: that is
[the GA criterion](https://arxiv.org/abs/2310.09267) applied honestly to my own method,
using the authors' own implementation with the operators unmodified.
[Gao et al. (2022)](https://arxiv.org/abs/2206.12411) found the same at scale.

## What this project demonstrates

| | Where to see it |
|---|---|
| **RL post-training of a language model** — GRPO + LoRA (r=16) on an 87M transformer, 800 runs | [`src/policy/grpo.py`](src/policy/grpo.py), [`scripts/run_arm.py`](scripts/run_arm.py) |
| **Reward modelling** — 5-member D-MPNN ensemble, weights *derived* from measured variance shares rather than chosen, uncertainty term calibrated and then withdrawn when the data did not support it | [`src/reward/`](src/reward), [`scripts/derive_weights.py`](scripts/derive_weights.py) |
| **Reward hacking, found and closed** — 20 hand-built molecules attacked the reward; 3 of 8 eligible beat it, all Michael acceptors; a targeted filter rejecting 2.6% of samples closed it, against 15.9% for the off-the-shelf catalog | [`results/reward_fix/summary.md`](results/reward_fix/summary.md) |
| **Experimental design** — pre-registered endpoint, matched control, a negative-control arm, and a power analysis that says what the design cannot see | [`docs/01-design-decisions.md`](docs/01-design-decisions.md) |
| **Verification in code, not discipline** — one command proves all 100 comparison cells differ only in the schedule, from committed per-run fingerprints | [`scripts/verify_arms.py`](scripts/verify_arms.py) |
| **Evaluation you can trust** — all three candidate judges went through the same gate on molecules of known activity; two failed and are reported as failures | [`results/boltz_gate40`](results/boltz_gate40), [`results/vina_gate_p2.5`](results/vina_gate_p2.5) |
| **Reproducibility engineering** — every reported number is generated from a committed artifact, and CI asserts the regenerated file matches byte for byte | [`scripts/emit_numbers.py`](scripts/emit_numbers.py), [`.github/workflows/verify.yml`](.github/workflows/verify.yml) |
| **Cluster engineering** — 800 GPU runs and three resumable, sharded oracle passes, with the run order and cost written down | [`slurm/README.md`](slurm/README.md) |
| **Scientific honesty** — a null reported as a null, two of three scorers failed in public, and the finding that limits the claim given the most prominent place | this page |

## How the result was kept honest

A null is only worth anything if the experiment could have detected an effect and the
comparison was fair. Three things here are checkable rather than asserted.

- **The endpoint was registered before training, and revised before training.** The
  original endpoint was a top-k counter. best-of-N showed five of the ten leads already
  saturate it at 25/25, so it cannot separate the arms on half the data. The endpoint
  moved to per-lead mean rank change on **2026-11-27, before a single arm had run** —
  wording already registered as a secondary — and the change is dated in the repository.
- **The arms are verified identical apart from the schedule.** Not by configuration
  discipline: `verify_arms.py` compares a per-run fingerprint over the config, a content
  hash of the seventeen source files in the training path, the library versions and the
  GPU model, and reports **100/100 controlled cells**.
- **The judges were gated before they were trusted.** A scorer that cannot rank molecules
  of *known* activity cannot rank molecules of unknown activity. Boltz-2 passed
  (ρ = −0.4380, p = 0.0047 on 40 held-out compounds). **AutoDock Vina failed** (+0.0702,
  p = 0.667 — the wrong sign) and was demoted to pose generation. The endpoint that
  depended on Vina is reported as compromised rather than quietly dropped. A third
  scorer, **MM-GBSA, also failed** across four protocol variants — and that record is
  the weaker one, because it was added *after* the primary had been read, to try to
  repair what Vina's failure had compromised. Its gate was fixed in advance and the
  outcome reported whichever way it fell; `docs/01` says exactly that, in those terms.

Seven of the fifteen steps in
[how the question got tested](docs/results-in-depth.md#how-the-question-got-tested)
*changed* the design instead of confirming it — a lead disqualified by its own
pre-registered probe, a reward term withdrawn after calibration, a docking box that
scored *better* while placing the molecule wrong. Those are the interesting ones.

## Check it yourself

From a clone, in minutes, with no GPU and no data download:

```bash
pip install -r requirements.txt
python scripts/verify_arms.py --expect-seeds 10   # -> 100/100 controlled cells
python -m unittest discover -s tests              # -> Ran 25 tests ... OK
python scripts/emit_numbers.py                    # -> writeup/numbers.tex, 488 macros
```

`emit_numbers.py` regenerates every number in the report from the committed artifacts and
reproduces the committed file byte for byte; each macro names the run it came from, so
"which run produced this number" is answerable by grep. [`docs/reproducing.md`](docs/reproducing.md)
has all four tiers, from this one up to the cluster, and states plainly what cannot be
re-run.

### Where to start, by claim

Every headline number traces to one file. If you check one thing, check the first row —
it is the cheapest, and it is the claim everything else depends on.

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

## What this project cannot tell you

Stated here rather than left to be discovered; the full list, with numbers, is in
[`docs/reproducing.md`](docs/reproducing.md#known-limitations-stated-rather-than-left-to-be-found).

- **The frozen reward model's weights no longer exist.** Cluster scratch was released on
  2026-11-29. Reported numbers are unaffected and every result artifact is committed, but
  no new molecule can be scored against the exact reward the 800 runs used, and
  retraining lands within about ±0.04 test RMSE and no closer.
- **Boltz-2's validation is an optimistic ceiling.** All 40 gate molecules have measured
  activity, so they are in ChEMBL, so they are in Boltz-2's training corpus.
- **One working judge, not two.** Vina and MM-GBSA failed their gates, so the
  agreement-conditioned endpoint is compromised rather than corroborating.
- **The tests cover the pure functions only** — 25 unit tests over the schedules and the
  reward composition. The training loop, the oracles and the data pipeline rest on
  `verify_arms.py`, the redocking control and the oracle gates instead.
- **`check_frozen.py` reports that frozen inputs have changed, and that is expected.** It
  is the record of what the 800 runs ran against; re-recording it to match the current
  tree would destroy the provenance it exists to provide.

## Repository layout

```
configs/          YAML run configs. All parameters live here.
src/data/         Curation, standardization, scaffold splitting.
src/surrogate/    D-MPNN training and inference.
src/policy/       safe-gpt loading, SAFE decoration, GRPO, the floor schedules.
src/reward/       Reward components and composition.
src/eval/         Docking, Boltz-2, pose handling.
src/baseline/     Graph-GA, the external non-RL control.
scripts/          Entry points.
slurm/            Cluster submission scripts. See slurm/README.md for the run order.
tests/            Unit tests for the pure functions (stdlib unittest).
results/<run_id>/ Outputs, each beside a copy of the config that produced it.
results/arms/     The 800 runs as two JSON Lines tables rather than 1,600 files.
docs/             The reasoning, the detail, and the engineering log.
writeup/          The report, final.pdf, and its source. numbers.tex is generated.
```

`data/` is gitignored and re-fetched by `scripts/prepare_data.py`, which pins the source
by checksum and hard-fails on a mismatch.

## Documentation

- [`docs/results-in-depth.md`](docs/results-in-depth.md) — **every result with its
  caveats**, the architecture, the evaluation, the design, and the fifteen-step account
  of how the question got tested
- [`docs/reproducing.md`](docs/reproducing.md) — the four tiers, and the limitations
- [`docs/00-project-overview.md`](docs/00-project-overview.md) — why each component is
  what it is
- [`docs/01-design-decisions.md`](docs/01-design-decisions.md) — the eight changes from
  the original proposal, each dated, with the evidence behind it
- [`docs/03-open-questions.md`](docs/03-open-questions.md) — every question that was open
  at some point, and how each was settled
- [`docs/04-endgame-plan.md`](docs/04-endgame-plan.md) — the engineering log: what each
  measurement showed, in the order it happened. The longest document here, and the one
  that answers "why is it like that?"
- [`results/README.md`](results/README.md) — which generation of runs may be quoted
- [`docs/CONTRIBUTING.md`](docs/CONTRIBUTING.md) — the conventions this repo holds itself
  to: every parameter in a config, every result beside the config that produced it
- [`slurm/README.md`](slurm/README.md) — what ran, in what order, and what it cost
- [`writeup/final.pdf`](writeup/final.pdf) — the report as submitted, with the full
  statistical treatment and the appendices

## Data

CDK2 bioactivity from [ChEMBL](https://www.ebi.ac.uk/chembl/) (target `CHEMBL301`,
CC BY-SA 3.0): 4,902 raw records curated to 2,043 unique IC50 compounds, split
Bemis-Murcko scaffold-disjoint 1,594 / 204 / 205, so reported error measures
generalization to unfamiliar chemistry. BindingDB was in the original plan and is **not**
used: adding a second source would have meant reconciling two curation conventions for no
clear gain. IC50 and Ki are kept as separate endpoints rather than pooled.

## Built on

[Chemprop](https://github.com/chemprop/chemprop) ·
[SAFE](https://github.com/datamol-io/safe) ·
[RDKit](https://www.rdkit.org/) ·
[TRL](https://github.com/huggingface/trl) ·
[PEFT](https://github.com/huggingface/peft) ·
[Boltz](https://github.com/jwohlwend/boltz) ·
[AutoDock Vina](https://github.com/ccsb-scripps/AutoDock-Vina) ·
[Meeko](https://github.com/forlilab/Meeko) ·
[mol_ga](https://github.com/AustinT/mol_ga) (Graph-GA, Jensen 2019)

The receptor is [PDB 1OIR](https://www.rcsb.org/structure/1OIR), fetched at runtime
rather than vendored.

## License

Code in this repository is MIT licensed — see [LICENSE](LICENSE). Data derived from
ChEMBL under `data/` remains CC BY-SA 3.0, as ChEMBL requires.

## Author

Kavin Varadharajulu
