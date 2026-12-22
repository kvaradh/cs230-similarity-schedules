# `results/` — what is current, and what is superseded

Each run directory holds **a copy of the config that produced it**, so "which
settings produced this number" is answerable from the directory alone. Bulk
outputs (checkpoints, per-molecule CSVs, adapters) are gitignored; the summary
tables and config copies are committed.

That has one consequence worth stating plainly, because it will otherwise look
like a mistake: **superseded runs are committed too, and their config copies
disagree with `configs/`.** That is the point of a config copy. The table below
says which generation is which.

## Lineage

The reported numbers come from **one** generation of runs, and only those runs
are committed:

| committed | what it is |
|---|---|
| `data_notautomer` | the curated dataset and its splits |
| `surrogate_notautomer` | the frozen reward model (config, splits, metrics, calibration -- not its weights) |
| `bestofn_final2` | the no-training baseline, and the input the reward weights were derived from |
| `weights_final2` | the derived weights, and the variance shares they achieve |
| `grpo_slice_84347` | the vertical slice that proved the GRPO loop |
| `phase3_combined`, `probe_*` | the bindingness probe behind the per-lead floors |
| `reward_fix` | the structural-alert gate's decision |

**Two earlier generations existed and are no longer committed** (removed
2026-12-04): `data_phase1`, `surrogate_phase2`, `bestofn_phase4`,
`bestofn_phase4b`, `weights_bestofn_phase4` from phases 1-4, and
`data_relead_84347`, `surrogate_relead84347`, `bestofn_relead84347`,
`weights_relead84347`, `weights_bestofn_relead84347`, `bestofn_final`,
`weights_final` from after the lead swap. No reported number came from any of
them, no script read them, and nothing in the root README cited them -- what
they were for is the next section, which is the part that carries the meaning.
They are in git history.

Comments in `configs/reward.yaml`, `scripts/best_of_n.py`,
`scripts/derive_weights.py`, `scripts/emit_tables.py`,
`scripts/test_reward_fix.py` and `docs/04` still name some of them, because
those comments record where a measurement was taken and that remains true.
Reading one does not mean the directory should be here.

Note the naming trap, which is why those names appear at all: **`bestofn_final`
and `weights_final` were *not* final.** They predate the chemistry audit;
`bestofn_final2` and `weights_final2` replaced them. The `_final` names were
committed before the audit happened.

## Evaluation and endpoint runs (2026-11-27 to 29)

These are not a fourth generation --- they consume generation 3 rather than
replacing it --- but there are now enough of them that which one answers which
question needs saying.

| run | what it is | quotable as |
|---|---|---|
| `endpoint_primary` | **the pre-registered primary**, final checkpoint, arms only | the headline result |
| `endpoint_trajectory` | `--checkpoint all`, for the initial/middle **trajectory** | its TRAJECTORY section only |
| `endpoint_ck_initial`, `endpoint_ck_middle` | one run per checkpoint | absolute rank change at that checkpoint |
| `contrast_movement`, `contrast_direction`, `contrast_level` | the three mechanism contrasts from `run_arms.sbatch`'s design block | paired tests for those pairs |
| `endpoint_with_baseline` | the same leads with Graph-GA in the ranking pool | the baseline comparison, **not** the primary |
| `oracle_boltz`, `oracle_boltz_std`, `oracle_boltz_ga` | the three oracle passes, shard dirs | merged into `oracle_boltz.csv` |
| `vina_gate_p2.5`, `mmgbsa_gate_p2.5` | validation gates for the second and third scorers | both **failed**; see `docs/01` changes 6 and 8 |
| `graphga_s*_CHEMBL*` | the 100 Graph-GA baseline runs | the baseline itself |
| `graphga_contrast` | the four-way baseline contrast, from the candidates and `endpoint_with_baseline`'s `rank_change.csv` | **every baseline-vs-arm claim** |

Four traps in that table, all of which have already caused a wrong number
once or come close to it:

1. **`endpoint_trajectory` has a `primary_boltz` block and it must not be
   quoted.** It was run with `--checkpoint all`, which pools initial-, middle-
   and final-checkpoint molecules into one percentile pool per lead, so every
   arm's percentile is diluted. Only its `trajectory` section is valid. The
   pre-registered primary is `endpoint_primary` and nothing else.
2. **`endpoint_with_baseline` is not a better primary.** The statistic is a
   percentile rank within the pool scored for that lead, so adding Graph-GA's
   molecules moves every arm's number even where the arm is unchanged. It
   answers where the baseline places, not whether the arms differ.
3. **A single mean cannot settle the baseline comparison**, which is why
   `graphga_contrast` exists. Graph-GA beats every arm on the shared reward,
   but its best molecules abandon the committed core in 92 of 100 cells where
   the arms retain it in 100 of 100, at *matched* Tanimoto to the lead --- so
   it is optimizing over a larger action space, not merely optimizing better.
   It also offers 100 distinct molecules per cell against the arms' 38, so the
   contrast is reported both raw and with the baseline subsampled. Quote the
   artifact, not one row of the table.
4. **A Boltz re-run must never point at an existing `--out-dir`.** The
   prediction cache is keyed by a per-shard `m000123` index, so a re-run whose
   molecule list differs will match its own index against the previous run's
   prediction for a different molecule and record a confident score for the
   wrong structure. Each pass has its own directory for this reason.

`writeup/numbers.tex` is generated from these by `scripts/emit_numbers.py`,
and every macro carries the run it came from in a trailing comment --- so the
answer to "which run produced this number in the report" is in the file that
defines it.

## Supporting controls, probes and dead ends

Everything not in the two tables above. None of these is a generation --- each is a
control, a calibration, or a documented dead end --- and they are listed so that **no
directory in `results/` is unexplained**. A directory a reader cannot account for is
indistinguishable from one left behind by mistake, which is the thing this file exists
to prevent.

| run(s) | what it is | quotable as |
|---|---|---|
| `boltz_gate40` | Boltz-2 through the pre-registered scorer gate, 40 held-out molecules of known activity | the gate Boltz **passed**, ρ = −0.4380 (p = 0.0047) |
| `boltz_replicates` | 8 repeats over 5 molecules, to size the oracle's own run-to-run noise | the oracle SNR, and the noise band on the gate statistic |
| `vina_gate_p5.0` | Vina through the identical gate in the wide box | the second of Vina's two failures (+0.1221, p = 0.453) |
| `rg_prot_*`, `rg_neut_*` (20 dirs) | the 1OIR redocking control as a 5 seeds x {protonated, neutral} x {2.5, 5.0 Å padding} grid | **every redocking number**: median core RMSD 0.24 Å at `rg_prot_p2.5_s4*`, the box-size table in `docs/results-in-depth.md`, and that box size dominates |
| `probe_phase3`, `probe_phase3b` | the bindingness probe --- 22 distinct cores, 2,000 samples each | floor usability per core, and the 5-of-22 no-gradient finding |
| `probe_refloor` | re-probe after the floor became a per-lead quantile | that the committed floors realize their target pass rate |
| `probe_84347` | the probe for the replacement lead | that `CHEMBL84347` has a usable floor |
| `probe_211514_recore` | the attempt to rescue the lead that was disqualified, by re-coring it | that it could **not** be rescued; the swap was necessary |
| `mmgbsa_unrestrained_p2.5`, `mmgbsa_restrained_p2.5`, `mmgbsa_multipose_p2.5` | the variants tried before concluding MM-GBSA could not be gated | **the dead end itself**, not a result; `docs/01` change 8 |

**Removed 2026-12-04.** Four more directories --- `endpoint_plumbing`,
`endpoint_slice`, `endpoint_cell0` and `endpoint_chain2` --- used to sit here.
Each held a single `endpoint.json` containing no measurement at all, only an
error such as `"only 1 paired leads"` or `"missing arm: curriculum-linear"`:
endpoint-pipeline checks run before enough data existed to compute an endpoint.
Nothing in the repository referenced them and no reported number depends on
them, so they are deleted rather than indexed. They remain in git history if
the fact that the pipeline refuses to compute on insufficient data is ever
worth demonstrating.

### One inconsistency a reader will hit

`phase3_combined/summary.md` reports **23** core configurations where every other document
reports **22**. 22 is right: that probe frame has 23 rows but **22 distinct
`core_smiles`**, because a core re-probed in a later run is given a fresh label for the
same physical core, and label-based dedup double-counts it. The fix landed in
`emit_tables`, `choose_cores` and `combine_probe`. This one summary was
generated before the fix and is **left as written rather than regenerated**, because it
is the record of what that run produced --- the same reason superseded config copies are
left alone.

### Three config copies cite a file that is not in this repository

`reward.yaml` inside `bestofn_final2`, `grpo_slice_84347` and `weights_final2`
carries a comment ending *"so CLAUDE.md's four-component limit stands."* `CLAUDE.md` was Claude Code's instruction file; it held the
project's design rules alongside several hundred lines of session state, and it
is no longer tracked. The rule it is cited for is real and is stated in
[`docs/00-project-overview.md`](../docs/00-project-overview.md) section 5; the
live `configs/reward.yaml` says so directly.

These three copies are **left exactly as the runs wrote them**: a config copy
is the record of what produced a number, and editing one to tidy a reference
would make it a record of something that never ran.

### Keeping this index complete

```bash
# Every *committed* run directory should be accounted for in this file.
# Deliberately `git ls-files`, not `ls`: an untracked scratch run in a working
# tree is nobody else's problem, and a committed one that nothing explains is.
for d in $(git ls-files results/ | awk -F/ 'NF>2{print $2}' | sort -u); do
  case "$d" in arm_*|graphga_s*|rg_prot_*|rg_neut_*) continue;; esac
  grep -q -- "$d" results/README.md || echo "UNINDEXED: $d"
done
```

Two families are skipped by that check because one table row covers each:
`rg_prot_*` and `rg_neut_*`, the 20-run docking grid. The `arm_*` and
`graphga_s*_CHEMBL*` patterns are still skipped because `run_arm.py` and
`run_graphga.py` write such directories locally, but none is committed any
more -- see below.

## The 800 arm runs and the 100 baseline runs are two tables, not 1,700 files

`run_arm.py` writes one directory per run, which is the right output format and
the wrong commit format: 800 runs x `summary.json` + `fingerprint.json` is 1,600
committed files holding 2.3 MB, and 100 more for the baseline. The file tree
became unreadable in exchange for nothing a table does not hold.

The committed form is three JSON Lines files:

| file | rows | what each row is |
|---|---|---|
| [`arms/summaries.jsonl`](arms/summaries.jsonl) | 800 | one run's `summary.json`, verbatim |
| [`arms/fingerprints.jsonl`](arms/fingerprints.jsonl) | 800 | `{run_id, sha256, shared}` from one run's `fingerprint.json` |
| [`graphga/summaries.jsonl`](graphga/summaries.jsonl) | 100 | one Graph-GA run's `summary.json`, verbatim |

**Nothing is aggregated, rounded or renamed on the way in** -- each line is the
object its run wrote, sorted by `run_id` so the files are stable. That is what
makes the fold safe to do after the numbers were reported, and it is checkable
rather than asserted:

```bash
python scripts/consolidate_runs.py --check   # against the per-run directories
python scripts/verify_arms.py --expect-seeds 10
```

`src/results_store.py` reads either form, preferring the table and falling back
to `results/arm_*/`, so a reader who runs `run_arm.py` themselves gets
directories that still work with `verify_arms.py`. The per-run directories are
gitignored, not deleted.

## What invalidated the earlier generations

Four changes, in the order they landed. Each one moved numbers, so a figure
from generation 1 or 2 is not comparable with one from generation 3.

1. **A lead was disqualified** (2026-11-25). `CHEMBL211514` failed its
   screening criteria and was replaced by `CHEMBL84347`. Every one of its 22
   candidate backups sat in the surrogate's `train` split, so the swap forced a
   **surrogate retrain** to keep the held-out-from-surrogate guarantee honest.
2. **Tautomer canonicalization was removed from curation.** RDKit's tautomer
   scorer prefers an aromatic form that relocated real CDK2 inhibitors to a
   different parent. Generations 1 and 2 were curated with it; generation 3 is
   not — hence `_notautomer`. See `src/data/curate.py`.
3. **Two inverted core stereocentres were corrected.** `CHEMBL5950534`'s
   α-methyl centre was the enantiomer of its lead's, and `CHEMBL361348`'s
   second ring centre flipped a 1,4-diaminocyclohexane from *cis* to *trans*.
   Both are real SAR determinants.
4. **The reward weights were re-derived** against the corrected surrogate,
   landing on `(3.25, 1, 2.0)` — which is a fixed point: derived from a
   best-of-N that already ran at those weights, the derivation re-recommends
   them.

### What the stereo correction changed, written out

`configs/cores.yaml` is correct, and so is the copy archived in
`bestofn_final2/`. The generation-2 copy was not. That copy is no longer
committed, so the two cores are recorded here rather than left to be diffed:

| lead | correct, in `configs/cores.yaml` and `bestofn_final2/` | the old generation-2 core |
|---|---|---|
| `CHEMBL5950534` | `C[C@@H](*)N` | `C[C@H](*)N` — enantiomer |
| `CHEMBL361348` | `[C@H]3CC[C@H](*)` | `[C@H]3CC[C@@H](*)` — *cis*/*trans* |

Nothing in the pipeline could have caught this: the Morgan fingerprint
generator is built with `includeChirality=False`, so the Tanimoto similarity of
an enantiomer pair is exactly 1.0000 and the similarity gate was blind to it.
It was found by reading structures against their source papers. The per-lead
floors did not change as a result, and that is not an oversight — the gate
never saw the stereocentre in the first place.

## Reproducing a generation-3 number

The committed config copy is the input; the entry point is in
[`docs/reproducing.md`](../docs/reproducing.md). Bulk artifacts are not in git, and no longer exist anywhere: the frozen
surrogate ensemble (`members/*.pt`) and the per-molecule score tables were on
the cluster scratch released on 2026-11-29 (see the section below). A figure
that depends on them cannot be read back, and retraining the surrogate does not
reproduce it exactly — `docs/reproducing.md`, "Known limitations".

## What `fingerprint.json`'s `git_commit` is, and is not

Every one of the 800 fingerprint records in `results/arms/fingerprints.jsonl`
carries

```
code.git_commit   e14db4635bea7d9b7f6b40ec59a6c845c449baac
code.git_dirty    true
code.source_sha256 7333a4c86eca...   (17 files)
```

**That commit does not exist in this repository, and never did.** It resolves
in neither the current history, nor the pre-rewrite backup, nor the original
remote before it was replaced. The array ran from a working copy staged onto
the cluster, which kept its own local commits; the cluster was released on
2026-11-29 and those commits went with it.

This is recorded rather than corrected, for two reasons.

**It was never the record of what ran.** `git_dirty` is `true` for all 800
runs, so even a resolvable `git_commit` would have named a commit the runs did
not execute. The field that actually identifies the code is
`code.source_sha256` — a hash of the 17 source files in the training path,
content and relative path both — and it is byte-identical across all 800 runs.

**`verify_arms.py` does not depend on it.** It compares the whole `shared`
dict key by key between the arms of each (lead, seed) cell and reports a cell
controlled only if every key agrees. That is a statement about the arms being
identical to *each other*, which is the claim the experiment needs; it does
not require any key to resolve against an external system. `100/100` holds on
a fresh clone with no GPU and no data, and it would hold if the git field were
absent entirely.

So the dead SHA costs a reader one thing: they cannot `git show` the exact
tree the array ran. `source_sha256` is the check that remains, and
`scripts/run_arm.py` recomputes it, so a clone can confirm whether its own
`src/` matches what ran.

It does not. The current tree hashes to `df105d88b0bf` over the same 17 files,
against `7333a4c86eca` for the array — the file *set* is unchanged and the
contents are not. Work on the training path continued after the array
finished, `scripts/run_arm.py`'s default `--surrogate-run` among it, and
restoring that one default alone does not recover the hash, so more than it
changed. `src/eval/` is not in the comparison at all; it is excluded from the
hash on purpose, because nothing in the training path imports it and every
oracle commit would otherwise invalidate all 800 runs.

The hash is therefore reported, not asserted. A clone cannot claim to hold the
code the array ran, and `verify_arms.py` does not need it to: what it checks is
that the arms of each cell match each other, and all 800 fingerprints still
carry the `7333a4c86eca` the runs were made with.
