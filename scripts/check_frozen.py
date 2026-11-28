#!/usr/bin/env python
"""Guard the inputs the running array's fingerprint depends on.

    python scripts/check_frozen.py --record    # once, when the array starts
    python scripts/check_frozen.py             # before every rsync to the cluster

Why this exists. `run_arm.py`'s fingerprint is what proves the arms differ only
in the floor schedule, and `verify_arms.py` refuses to call a cell a controlled
comparison unless every run in it agrees. So if any fingerprint input changes
while the 800-run array is draining, runs before and after the change stop
being comparable and the array has to be restarted.

That already happened twice on 2026-11-27 -- once for the array ordering, once
because the code hash covered `src/eval/`, which training never imports but
which was under active development. The second restart was avoidable. This
script makes the frozen set explicit so an edit that would force a third one is
caught *before* it is synced, rather than discovered by a failing cell.

What is frozen, and why each item matters:

  the 17 fingerprinted source modules   -> `code.source_sha256`
  configs/reward.yaml                   -> `reward_config_sha256`
  configs/cores.yaml                    -> `core_smiles`, `floor_by_pass_fraction`
  configs/prompts.yaml                  -> `prompts_sha256`, `n_prompts_used`
  configs/evaluation_leads.txt          -> which leads the sbatch iterates
  slurm/run_arms.sbatch                 -> the GRPO knob values and eval quantile
  results/<surrogate>/members/*.pt      -> `surrogate_run`; new weights, new rewards

Editing anything NOT in this set -- docs, the writeup, src/eval/, the analysis
scripts, the scoring sbatch files -- is safe while the array runs, which is the
point of having the list.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "configs/frozen_manifest.json"

SOURCE_DIRS = ("data", "policy", "reward", "surrogate")
EXTRA = (
    "src/__init__.py",
    "scripts/run_arm.py",
    "configs/reward.yaml",
    "configs/cores.yaml",
    "configs/prompts.yaml",
    "configs/evaluation_leads.txt",
    "slurm/run_arms.sbatch",
)


def frozen_files(surrogate: str) -> tuple[list[Path], list[str]]:
    """(files present, inputs that SHOULD exist and do not).

    The missing list is returned rather than quietly skipped. Two fingerprint
    inputs live only on the cluster -- configs/prompts.yaml, generated there by
    screen_prompts.py, and the surrogate's member weights -- so a manifest
    recorded on a laptop silently covers 21 of 23 inputs and would pass while
    either of them changed. Silently omitting an input is how a guard becomes
    worse than no guard: it reports OK and means "I did not look".
    """
    out = [q for d in SOURCE_DIRS for q in (REPO / "src" / d).rglob("*.py")]
    out += [REPO / p for p in EXTRA]
    members = sorted((REPO / "results" / surrogate / "members").glob("*.pt"))
    out += members
    missing = [p.relative_to(REPO).as_posix() for p in (REPO / q for q in EXTRA)
               if not p.exists()]
    if not members:
        missing.append(f"results/{surrogate}/members/*.pt")
    return sorted(p for p in out if p.exists()), missing


def digest(paths: list[Path]) -> dict[str, str]:
    d = {}
    for p in paths:
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        d[p.relative_to(REPO).as_posix()] = h
    return d


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--record", action="store_true",
                    help="write the manifest; use when an array is launched")
    ap.add_argument("--surrogate", default="surrogate_notautomer")
    ap.add_argument("--note", default="",
                    help="recorded alongside, e.g. the slurm job id")
    args = ap.parse_args()

    files, missing = frozen_files(args.surrogate)
    now = digest(files)
    if missing:
        print("INCOMPLETE COVERAGE -- these fingerprint inputs are not on this")
        print("machine, so nothing here can tell whether they changed:")
        for m in missing:
            print(f"  absent  {m}")
        print("Run this on the CLUSTER copy, which is what the array reads.\n")

    if args.record:
        MANIFEST.write_text(json.dumps(
            {"surrogate": args.surrogate, "note": args.note,
             "n_files": len(now), "files": now}, indent=2, sort_keys=True) + "\n")
        print(f"recorded {len(now)} frozen files -> "
              f"{MANIFEST.relative_to(REPO)}")
        if args.note:
            print(f"  note: {args.note}")
        return 0

    if not MANIFEST.exists():
        print(f"no manifest at {MANIFEST.relative_to(REPO)}. "
              "Run with --record when an array is launched.")
        return 2

    man = json.loads(MANIFEST.read_text())
    was = man["files"]
    changed = sorted(k for k in set(was) & set(now) if was[k] != now[k])
    added = sorted(set(now) - set(was))

    # An input absent from THIS machine is "not visible", not "removed". The
    # authoritative manifest is recorded on the cluster and covers 27 inputs,
    # two of which (the generated prompts, the surrogate weights) never exist
    # on a laptop -- reporting those as deletions is a false alarm, and a guard
    # that cries wolf is one that gets ignored.
    import fnmatch
    def unseen(k: str) -> bool:
        return any(k == m or fnmatch.fnmatch(k, m) for m in missing)
    gone = sorted(set(was) - set(now))
    removed = [k for k in gone if not unseen(k)]
    not_visible = [k for k in gone if unseen(k)]
    if not_visible:
        print(f"({len(not_visible)} manifest entries not present here, "
              "as expected on this machine)\n")

    if not (changed or removed or added):
        verdict = "OK" if not missing else "PARTIAL"
        print(f"{verdict}: the {len(now)} frozen inputs visible here are "
              f"unchanged since the array launched"
              f"{(' (' + man['note'] + ')') if man.get('note') else ''}.")
        if missing:
            print("But coverage is incomplete (see above), so this is not a "
                  "clean bill of health.")
            return 3
        print("Syncing to the cluster will not invalidate the running array.")
        return 0

    print("FROZEN INPUTS HAVE CHANGED. Syncing this would make runs before and")
    print("after the change incomparable, and the array would need restarting.")
    for label, items in (("modified", changed), ("removed", removed),
                         ("added", added)):
        for k in items:
            print(f"  {label:<9} {k}")
    print("\nIf the change is NOT needed for the experiment, revert it before")
    print("syncing. If it is, the array must be restarted and the manifest")
    print("re-recorded -- that is a deliberate decision, not a side effect.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
