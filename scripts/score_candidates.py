#!/usr/bin/env python
"""Score candidate molecules with a held-out oracle. Sharded and resumable.

    # one shard of a Vina array
    python scripts/score_candidates.py --scorer vina --select passes_eval_filter \
        --candidates results/arm_*/candidates_final.csv --shard $I --n-shards 200

    # Boltz over EVERY survivor, all three checkpoints (docs/01 change 7)
    python scripts/score_candidates.py --scorer boltz \
        --select passes_eval_filter --boltz-unit full \
        --candidates results/arm_*/candidates_*.csv --shard $I --n-shards 8

    # then merge the shards into what compute_endpoint.py reads
    python scripts/score_candidates.py --merge --scorer vina

This is the only link between trained adapters and the endpoint, and it is
built around three facts about the scale.

**Deduplicate by molecule, not by row.** The same decoration recurs across
seeds and arms -- the arms share a core and a floor, and the decoration space
is finite -- so the row count badly overstates the work. Scoring is keyed on
canonical SMILES and every row referring to that molecule reuses the score.
A molecule's oracle score does not depend on which arm proposed it, so this
is free, and it is also what makes the arms comparable: an identical molecule
cannot receive two different scores because it happened to appear twice.

**Shard deterministically.** Unique SMILES are sorted and split by index
modulo `--n-shards`, so a shard's contents depend only on the molecule set and
not on filesystem order or scheduling. Re-running a shard reproduces it.

**Resume.** Each shard appends to its own CSV and skips molecules already
present, so a job that hits its walltime loses only the molecule it was on.
With tens of thousands of dockings this is the difference between a restart
and starting over.

Budget, from measured costs (Vina ~47 s at exhaustiveness 32 on 16 cores;
Boltz ~23 s on an L40S):

- Vina over every eval-filter survivor is affordable -- the `cpu` partition
  had 16,802 idle cores when this was written -- so docs/01's "Vina scores
  every candidate clearing the floor" is honoured rather than narrowed.
- Boltz scores every eval-filter survivor as well, across all three
  checkpoints. The earlier budget here -- "25 per (lead, arm, seed) is ~128
  GPU-hours and is not affordable" -- was wrong, and wrong in a way worth
  recording: it costed the work against sampled ROWS when scoring is
  deduplicated on canonical SMILES. Measured over the first 151 production
  runs, 147,347 survivor rows collapse to 2,417 distinct molecules, a factor
  of 61. Projected to 800 runs that is 5,000-8,000 molecules, 22-36
  GPU-hours, 3-5 hours across the 8 GPUs the per-user cap allows -- cheaper
  than the subset it replaces. docs/01 change 7 has the reasoning and the
  two conditions attached to it. `--boltz-unit` still reproduces the
  superseded subset units, because one of those conditions is that the
  pre-registered pooled random-25 endpoint stays computable.

The box is 2.5 A padding per side and the exhaustiveness matches the
redocking control, because a setup is only validated at the settings it was
validated at.

Reads: the candidate CSVs named by --candidates, the cached MSA for Boltz, the
receptor assets for Vina, and any file given to --prescored. Writes, into
--out-dir (results/oracle_<scorer>/ by default): shard_NNNN.csv per shard, plus
map_NNNN.json and the in_NNNN/ and pred_NNNN/ directories for a Boltz shard.
`--merge` collapses every shard, and any --merge-dirs given, into
**results/oracle_<scorer>.csv**, dropping unscored rows and deduplicating on
SMILES; that merged file is the one compute_endpoint.py reads by name.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def canonical(s: str) -> str | None:
    m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
    return None if m is None else Chem.MolToSmiles(m)


def load_candidates(patterns: list[str]) -> pd.DataFrame:
    files = sorted({f for p in patterns for f in glob.glob(p)})
    if not files:
        raise SystemExit(f"no candidate files matched {patterns}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"read {len(files)} candidate files, {len(df)} rows")
    return df


def lead_molecules() -> dict[str, str]:
    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"])))
    cores = yaml.safe_load((REPO / "configs/cores.yaml").read_text())["leads"]
    D = D.set_index("molecule_chembl_id")
    return {k: D.loc[k, "smiles"] for k in cores if k in D.index}


def mol_key(d: pd.DataFrame) -> list[str]:
    """Canonical STANDARDIZED SMILES: the species the oracle should score.

    The reward, the surrogate and the Tanimoto gate all act on the
    standardized molecule, so `passes_eval_filter` is a property of the
    standardized parent. `smiles` is the policy's raw decode, and for 8.6% of
    survivor rows it is a different species -- a counterion, a solvate or
    another charge state. Boltz refuses a multi-component ligand, so sending
    the raw decode returned no score at all for ~6.6% of molecules, at an
    uneven rate across arms (8.2-9.2% of rows for the trained arms, 14.9% for
    best-of-N). Keying on the standardized parent also collapses 10,415 raw
    survivors to 9,370 real molecules, so it is cheaper as well as correct.
    """
    raw = d["smiles"]
    if "std_smiles" not in d:
        return [canonical(x) for x in raw]
    return [canonical(t if isinstance(t, str) and t else x)
            for x, t in zip(raw, d["std_smiles"])]


def select_molecules(df: pd.DataFrame, select: str, scorer: str,
                     boltz_unit: str, top_k: int) -> list[str]:
    """Canonical SMILES to score, including every starting lead."""
    d = df
    if select == "passes_eval_filter":
        d = d[d.passes_eval_filter.fillna(False)]
    elif select == "oracle_sample":
        d = d[d.oracle_sample.fillna(False)]
    # Drop anything the structural-alert gate rejected: it is not a
    # candidate. Done PER MOLECULE, not per row. The alert is a deterministic
    # function of the structure, so a molecule flagged in one row and clear in
    # another means something upstream is inconsistent -- that is reported
    # loudly rather than silently resolved, and the molecule is excluded
    # either way, because a row-wise filter would let it through on the
    # strength of its unflagged copies.
    if "structural_alert" in d:
        d = d.assign(_canon=mol_key(d))
        d = d[d._canon.notna()]
        flagged = d.groupby("_canon").structural_alert.max().fillna(False)
        clear = d.groupby("_canon").structural_alert.min().fillna(False)
        inconsistent = flagged[flagged & ~clear.astype(bool)]
        if len(inconsistent):
            print(f"  [warn] {len(inconsistent)} molecules carry "
                  "structural_alert in some rows and not others; excluding "
                  "them. Check the reward's alert gate for nondeterminism.")
        d = d[~d._canon.map(flagged).fillna(False).astype(bool)]
        d = d.drop(columns=["_canon"])

    if scorer == "boltz" and boltz_unit == "full":
        # No subset. Every distinct eval-filter survivor goes to the oracle.
        # This is docs/01 change 7, decided 2026-11-27 before any production
        # Boltz score was read, and it is cheaper than the subset it replaces
        # because scoring is deduplicated on canonical SMILES while the
        # subset budget was costed against sampled ROWS. Measured over the
        # first 151 runs: 147,347 survivor rows across the three checkpoints
        # collapse to 2,417 distinct molecules -- a factor of 61. Scoring
        # everything removes the "which 25?" question rather than answering
        # it, and gives per-seed resolution for free.
        print(f"  boltz unit full: no subset, every survivor "
              f"({len(d)} rows before dedup)")
    elif scorer == "boltz" and boltz_unit in ("lead-arm", "lead-arm-seed"):
        # Pool seeds, then take a REPRODUCIBLE RANDOM subset per (lead, arm).
        #
        # NOT top-k by surrogate reward, which is what this did first and which
        # is actively harmful here. Measured on cell (CHEMBL3655762, seed 0),
        # eval-filter survivors across the eight arms:
        #
        #   selection             unique   mean/arm   mean pairwise Jaccard
        #   all survivors           158      78.9            0.52
        #   top-25 by reward         17       8.1            0.54
        #   top-50 by reward         23      12.5            0.60
        #   random, 25 per run       50      14.6            0.31
        #
        # Top-k sends a third as many distinct molecules to the oracle and
        # makes the arms LESS distinguishable, because every arm converges on
        # the same surrogate-favoured handful -- so the oracle is shown
        # precisely the molecules on which the arms agree. It also conditions
        # selection on the quantity the policy over-optimised, which is the
        # bias sample_candidates.py draws its subset at random to avoid; doing
        # it here would have undone that.
        #
        # Retained because docs/01 change 7 requires the pre-registered
        # pooled random-25 endpoint to stay computable as a strict subset of
        # the full scored set, so the coverage upgrade can be checked for
        # having changed the conclusion rather than merely assumed not to
        # have. compute_endpoint.py reconstructs it from the scored set; this
        # path is what reproduces the original scoring unit directly.
        #
        # "lead-arm-seed" used to be an accepted choice that no branch
        # handled, so it fell through to full coverage while reporting
        # nothing -- a silent 8x budget overrun if anyone had passed it.
        keys = ["lead", "arm_label"]
        if boltz_unit == "lead-arm-seed":
            keys = keys + ["seed"]
        d = (d.sample(frac=1.0, random_state=20261127)
              .groupby(keys, group_keys=False).head(top_k))
        print(f"  boltz unit {boltz_unit}: {len(d)} rows after a random "
              f"{top_k} per ({', '.join(keys)})")

    smis = set(mol_key(d))
    smis.discard(None)
    leads = {canonical(s) for s in lead_molecules().values()}
    leads.discard(None)
    print(f"  {len(smis)} unique candidate molecules "
          f"+ {len(leads)} starting leads")
    return sorted(smis | leads)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scorer", choices=("vina", "boltz"), required=True)
    ap.add_argument("--candidates", nargs="*", default=[])
    ap.add_argument("--select", default="passes_eval_filter",
                    choices=("all", "passes_eval_filter", "oracle_sample"))
    ap.add_argument("--boltz-unit", default="full",
                    choices=("full", "lead-arm", "lead-arm-seed"),
                    help="full (default, docs/01 change 7) scores every "
                         "survivor; the other two reproduce the superseded "
                         "random-subset units")
    ap.add_argument("--top-k", type=int, default=25)
    ap.add_argument("--dump-molecules", default=None, type=Path,
                    help="with --count-only, also write the target molecule "
                         "list, one SMILES per line, so a coverage gate can "
                         "intersect rather than divide")
    ap.add_argument("--prescored", nargs="*", default=[], type=Path,
                    help="CSVs of molecules already scored elsewhere (any "
                         "file with a `smiles` column). Their molecules are "
                         "skipped. Used for a top-up pass after the molecule "
                         "key changed, so earlier GPU time is not re-spent.")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--merge-dirs", nargs="*", default=[], type=Path,
                    help="with --merge, additional shard directories to "
                         "include. Used when scoring ran in more than one "
                         "submission -- e.g. a top-up pass in its own "
                         "out-dir, which it must have, because the boltz "
                         "prediction cache is keyed by a per-shard m-index "
                         "and reusing a directory would map cached "
                         "predictions onto different molecules.")
    ap.add_argument("--padding", type=float, default=2.5)
    ap.add_argument("--exhaustiveness", type=int, default=32)
    ap.add_argument("--n-poses", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--merge", action="store_true",
                    help="combine shard CSVs into oracle_<scorer>.csv")
    ap.add_argument("--count-only", action="store_true",
                    help="report how many molecules would be scored, then stop")
    ap.add_argument("--cache", default=None, help="BOLTZ_CACHE")
    ap.add_argument("--accelerator", default="gpu")
    args = ap.parse_args()

    out_dir = Path(args.out_dir or (REPO / f"results/oracle_{args.scorer}"))
    out_dir.mkdir(parents=True, exist_ok=True)
    col = f"{args.scorer}_score"

    if args.merge:
        parts = sorted(out_dir.glob("shard_*.csv"))
        for extra in args.merge_dirs:
            found = sorted(Path(extra).glob("shard_*.csv"))
            print(f"  + {len(found)} shards from {extra}")
            parts += found
        if not parts:
            print(f"no shards in {out_dir}")
            return 1
        df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
        before = len(df)
        df = df.dropna(subset=[col]).drop_duplicates("smiles")
        dest = REPO / f"results/oracle_{args.scorer}.csv"
        df.to_csv(dest, index=False)
        print(f"merged {len(parts)} shards: {before} rows -> {len(df)} "
              f"unique scored molecules -> {dest}")
        return 0

    df = load_candidates(args.candidates)
    todo_all = select_molecules(df, args.select, args.scorer,
                                args.boltz_unit, args.top_k)
    todo = [s for i, s in enumerate(todo_all)
            if i % args.n_shards == args.shard]
    print(f"shard {args.shard}/{args.n_shards}: {len(todo)} molecules "
          f"of {len(todo_all)}")

    if args.count_only:
        # The molecule LIST, not just the count. A coverage gate that divides
        # scored rows by a total cannot tell a molecule that was scored from
        # one that merely sits in the same merged file -- and after the key
        # changed, the merged file holds first-pass rows keyed on the raw
        # decode that are not in the target set at all. Writing the target set
        # lets the gate intersect instead of divide.
        rec = {"unique_total": len(todo_all), "this_shard": len(todo),
               "select": args.select, "scorer": args.scorer}
        if args.dump_molecules:
            Path(args.dump_molecules).write_text(
                "\n".join(todo_all) + "\n")
            rec["molecules_file"] = str(args.dump_molecules)
        print(json.dumps(rec, indent=2))
        return 0

    dest = out_dir / f"shard_{args.shard:04d}.csv"
    done: set[str] = set()
    if dest.exists():
        prev = pd.read_csv(dest)
        done = set(prev.smiles.dropna())
        print(f"  resuming: {len(done)} already scored in {dest.name}")
    todo = [s for s in todo if s not in done]

    # Molecules already scored by an EARLIER submission, in any shard. Kept
    # separate from `done`, which also decides whether this shard's CSV is
    # appended to or written fresh.
    if args.prescored:
        pre: set[str] = set()
        for f in args.prescored:
            if not Path(f).exists():
                print(f"  [warn] prescored file missing: {f}")
                continue
            q = pd.read_csv(f)
            k = "smiles" if "smiles" in q else q.columns[0]
            pre |= {canonical(x) for x in q[k].dropna()}
        pre.discard(None)
        before = len(todo)
        todo = [s for s in todo if s not in pre]
        print(f"  prescored elsewhere: {len(pre)} molecules known, "
              f"{before - len(todo)} of this shard's already covered")

    print(f"  {len(todo)} left to score")
    if not todo:
        return 0

    if args.scorer == "vina":
        from src.eval.dock import Docker
        d = Docker(out_dir / f"prep_{args.shard:04d}", padding=args.padding,
                   seed=args.seed, exhaustiveness=args.exhaustiveness,
                   n_poses=args.n_poses, protonate=True).prepare()
        print(f"  box volume {d.box.size[0]*d.box.size[1]*d.box.size[2]:.0f} A^3")
        rows = []
        for i, smi in enumerate(todo, 1):
            r = d.dock(smi)
            rows.append({"smiles": smi, col: r.top_score,
                         "error": r.error,
                         "net_charge": r.protonation.get("net_charge")})
            if i % 10 == 0 or i == len(todo):
                pd.DataFrame(rows).to_csv(
                    dest, mode="a" if done else "w",
                    header=not done or not dest.exists(), index=False)
                done |= {x["smiles"] for x in rows}
                rows = []
                print(f"  [{i}/{len(todo)}] scored", flush=True)
    else:
        import os
        from src.eval import boltz
        cache = Path(args.cache or os.environ.get(
            "BOLTZ_CACHE", str(REPO / ".boltz_cache")))
        msa = boltz.find_msa()
        # Names must be filesystem-safe and map back to the SMILES, so they
        # are indices into this shard's list and the mapping is written out.
        #
        # THE INDEX IS POSITIONAL, AND `todo` IS NOT STABLE. It shrinks when
        # this shard resumes from its own CSV and again when --prescored
        # removes molecules scored elsewhere, so m000123 means a different
        # molecule on a second invocation than it did on the first. Boltz keys
        # its prediction cache by that name and does not re-predict a name it
        # already has (src/eval/boltz.py), so a pass pointed at an out-dir an
        # earlier pass filled would read the earlier molecule's affinity and
        # record it here as this molecule's -- a confident number for the wrong
        # structure, undetectable downstream. boltz.run refuses a non-empty
        # prediction directory for exactly this reason; the recovery is a new
        # --out-dir, or deleting pred_<shard>/ and rescoring it. Note that the
        # Vina branch above appends and resumes safely, and this one does not:
        # it rewrites `dest` outright, so a boltz shard is rescored whole.
        items = {f"m{i:06d}": s for i, s in enumerate(todo)}
        (out_dir / f"map_{args.shard:04d}.json").write_text(
            json.dumps(items, indent=2) + "\n")
        inp = boltz.write_inputs(out_dir / f"in_{args.shard:04d}", items, msa)
        res = boltz.run(inp, out_dir / f"pred_{args.shard:04d}", cache,
                        seed=args.seed, accelerator=args.accelerator)
        print(f"  boltz rc={res.returncode} in {res.seconds/60:.1f} min")
        if res.returncode != 0:
            print(res.stderr_tail)
        got = boltz.parse_affinities(out_dir / f"pred_{args.shard:04d}")
        rows = [{"smiles": items[k], col: v["affinity"],
                 "boltz_p_binary": v["p_binary"]}
                for k, v in got.items() if k in items]
        pd.DataFrame(rows).to_csv(dest, index=False)
        print(f"  {len(rows)}/{len(todo)} scored -> {dest}")

    print(f"wrote {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
