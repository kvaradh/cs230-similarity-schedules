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

Three generations. **Only generation 3 may be quoted.**

| generation | runs | status |
|---|---|---|
| **3 — current** | `data_notautomer`, `surrogate_notautomer`, `bestofn_final2`, `weights_final2`, `grpo_slice_84347` | **quote these** |
| 2 — after the lead swap | `data_relead_84347`, `surrogate_relead84347`, `bestofn_relead84347`, `weights_relead84347`, `weights_bestofn_relead84347`, `bestofn_final`, `weights_final` | superseded |
| 1 — phases 1–4 | `data_phase1`, `surrogate_phase2`, `phase3_combined`, `bestofn_phase4`, `bestofn_phase4b`, `weights_bestofn_phase4`, `reward_fix` | superseded |

Note the naming trap: **`bestofn_final` and `weights_final` are *not* final.**
They predate the chemistry audit; `bestofn_final2` and `weights_final2`
replace them. The `_final` names were committed before the audit happened.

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

### The stereo correction is visible in these files, on purpose

`configs/cores.yaml` is correct. The generation-2 copy is not:

| lead | `configs/cores.yaml` and `bestofn_final2/` | `bestofn_final/cores.yaml` |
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

The committed config copy is the input; the entry point is in `README.md`'s
Reproducing section. Bulk artifacts are not in git — the frozen surrogate
ensemble (`members/*.pt`) and the per-molecule score tables live on the
cluster, so a figure that depends on them is rerun rather than read back.

## What `fingerprint.json`'s `git_commit` is, and is not

Every one of the 800 `results/arm_*/fingerprint.json` files records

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

It does not. The current tree hashes to `20cdb204574d` over the same 17 files,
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
