# Reproducing

Honest summary first: **the headline numbers can be checked from a clone, but the run
that produced them cannot be repeated without a cluster, and the frozen reward model's
weights no longer exist.** Both limits are stated precisely below rather than left for
you to discover. What a clone does give you is every result artifact the reported numbers
are computed from, so each one is traceable to a file.

Four tiers, cheapest first. [Tier 0](#tier-0--from-a-clone-in-minutes-no-gpu-and-no-data)
is the one worth running: it re-checks the experiment's controls and regenerates every
reported number, from a clone, in minutes.

## Where to start, by claim

Every headline number traces to one file. If you check one thing, check the first row:
it is the cheapest, and it is the claim everything else depends on.

| To check | Open or run |
|---|---|
| **the arms were actually controlled** | `python scripts/verify_arms.py --expect-seeds 10` → `100/100` |
| the primary endpoint (the null) | [`results/endpoint_primary/endpoint.json`](../results/endpoint_primary/endpoint.json), per-lead rows in `rank_change.csv` |
| the Graph-GA control, and the limit it puts on the claim | [`results/graphga_contrast/summary.md`](../results/graphga_contrast/summary.md) |
| the mechanism (dead GRPO groups) | `dead_group_frac` per run in [`results/arms/summaries.jsonl`](../results/arms/summaries.jsonl); contrasts in `results/contrast_{level,direction,movement}/` |
| that the floor really moved, per arm | the `floor` column printed by `verify_arms.py`, and `trace.csv` on a run you do yourself |
| the reward model and its honest comparison to ECFP4 | [`results/surrogate_notautomer/summary.md`](../results/surrogate_notautomer/summary.md) |
| which judge earned the job | [`results/boltz_gate40/boltz_gate.json`](../results/boltz_gate40/boltz_gate.json) (passed) against [`results/vina_gate_p2.5/vina_gate.json`](../results/vina_gate_p2.5/vina_gate.json) (failed) |
| the docking setup is sane | `rmsd_core_top_pose` in `results/rg_prot_p2.5_s4*/redock_control.json`, 0.24 Å median; the full box x charge grid is the other fifteen `results/rg_*` |
| the no-training baseline | [`results/bestofn_final2/verdict.json`](../results/bestofn_final2/verdict.json) |
| that the weights were derived, not chosen | [`results/weights_final2/weight_shares.json`](../results/weights_final2/weight_shares.json) |
| **which generation of artifacts may be quoted** | [`results/README.md`](../results/README.md), since superseded runs are committed too and their config copies disagree with `configs/` |

## Tier 0 — from a clone, in minutes, no GPU and no data

**Python 3.11 or 3.12.** `peft==0.22.0` requires 3.11 or newer, and on 3.10 pip fails
with a resolver error about peft rather than about the Python version. `boltz==2.2.1`
declares `<3.13`, so on 3.13 or newer pip offers only boltz up to 2.0.3 and the install
fails with what looks like a missing version rather than a Python ceiling. CI runs 3.11
and 3.12, so it exercises the supported range but cannot catch a break above it.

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

Both emit commands are checked against a fresh clone, on every push: `emit_numbers.py`
reproduces the committed `writeup/numbers.tex` **byte for byte**, with no placeholders.
The install step above is not covered by that check, because CI installs five packages
directly rather than `requirements.txt`. Each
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

## Tier 1 — laptop plus network, hours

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

## Tier 2 — one GPU, about a day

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

## Tier 3 — needs a cluster. Cannot be rerun; the artifacts are committed instead

The 800 training runs are **139.1 GPU-hours**; Boltz-2 scoring is another **41–58
GPU-hours**; Vina scoring is a 200-task CPU sweep at ~47 s/molecule. See
[`slurm/README.md`](../slurm/README.md) for what to change for your own cluster.

```bash
sbatch slurm/run_arms.sbatch           # 1. the 800 training runs
sbatch slurm/sample_candidates.sbatch  # 2. trained adapters -> candidate molecules
sbatch slurm/score_boltz.sbatch        # 4. first oracle pass
sbatch slurm/score_vina.sbatch         #    (step 3 is verify_arms.py + bestofn_candidates.py)
bash   slurm/topup_and_endpoint.sh     # 5. second oracle pass, on the corrected molecule key
sbatch slurm/finish_endpoint.sbatch    # 6. the pre-registered endpoints
sbatch slurm/contrasts.sbatch          # 7. the mechanism contrasts
```

**Submit them in that order, not in the order they are listed in a directory.**
`finish_endpoint.sbatch` reads the target list and top-up shards that
`topup_and_endpoint.sh` produces, so running it first produces an endpoint over the wrong
molecule key. The full ten-step sequence, including the Graph-GA pass and why there were
three oracle passes at all, is the table in
[`slurm/README.md`](../slurm/README.md).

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

## Known limitations, stated rather than left to be found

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
  hence in ChEMBL, which makes overlap with Boltz-2's own training corpus likely. No
  molecule-level membership check was run against that corpus, so the overlap is possible
  rather than established. For novel generated molecules −0.44 is a best case, not an
  estimate.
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

## Smaller traps worth knowing

`choose_cores.py` must be given exactly the probe runs listed in `configs/cores.yaml`
`_provenance.runs`, or the committed per-lead floors can shift. `best_of_n.py` needs
`--gen-batch` below `--n` so the draw spans several seeds. Every run writes to
`results/<run_id>/` together with a copy of its config; seeds are config fields and are
fixed.
