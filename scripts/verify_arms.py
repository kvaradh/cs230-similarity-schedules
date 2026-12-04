#!/usr/bin/env python
"""Refuse a set of arm runs whose only difference is not the schedule.

    python scripts/verify_arms.py                  # the committed 800 runs
    python scripts/verify_arms.py results/arm_*    # run directories you made

docs/04: "Everything except the floor schedule identical across arms. Same
seeds, same budget, same reward, same leads. Assert this in code, do not trust
configuration discipline." This is that assertion, run after the fact.

Each run writes a fingerprint over everything that must match, excluding `arm`
and `shape`. Within a (lead, seed) cell every arm must carry the same hash. If
two differ, the comparison between them is not controlled and the cell is
unusable -- which is worth knowing before it becomes a number in a paper, not
after.

Exits non-zero if anything fails, so it can gate the analysis step in a script.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.results_store import arm_fingerprints, arm_summaries  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # Optional: with no arguments this reads the committed store
    # (results/arms/*.jsonl), which is the whole 800-run array and is what the
    # README's documented invocation uses. Pass directories to check runs you
    # produced yourself -- run_arm.py still writes one directory per run.
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--expect-arms",
                    default="fixed@p0.25,fixed@p0.5,"
                            "curriculum-linear,curriculum-cosine,curriculum-step,"
                            "loosening-linear,loosening-cosine,loosening-step",
                    help="arm_label values that must all be present in a cell")
    # 10, matching the design (10 leads x 10 seeds = the 100 cells the final
    # gate reports). The old default of 3 meant the documented invocation would
    # report "all checks passed" on a three-seed subset, which is exactly the
    # kind of silent partial pass this script exists to prevent.
    ap.add_argument("--expect-seeds", type=int, default=10)
    args = ap.parse_args()
    expect_arms = set(args.expect_arms.split(","))

    cells: dict[tuple, dict] = defaultdict(dict)
    missing, problems = [], []

    # (fingerprint, summary) pairs, however they were supplied.
    pairs: list[tuple[dict, dict, str]] = []
    if args.runs:
        for r in args.runs:
            f, s = r / "fingerprint.json", r / "summary.json"
            if not f.exists() or not s.exists():
                missing.append(str(r)); continue
            pairs.append((json.loads(f.read_text()),
                          json.loads(s.read_text()), r.name))
        source = f"{len(args.runs)} run directories"
    else:
        sums, ssrc = arm_summaries(REPO)
        fps, fsrc = arm_fingerprints(REPO)
        by_run = {r["run_id"]: r for r in fps}
        for sm in sums:
            fp = by_run.get(sm["run_id"])
            if fp is None:
                missing.append(sm["run_id"]); continue
            pairs.append(({"sha256": fp["sha256"], "shared": fp["shared"]},
                          sm, sm["run_id"]))
        source = f"{ssrc} + {fsrc}"
        if not pairs:
            print(f"no runs found: neither {ssrc} nor a run directory argument")
            return 1

    for fp, sm, name in pairs:
        # arm_label, not arm: the design carries two fixed arms (the tight
        # baseline and the mean-matched p=0.50 control) and three shapes for
        # each moving arm, so `arm` is no longer a unique key within a cell.
        label = sm.get("arm_label") or sm["arm"]
        cells[(sm["lead"], sm["seed"])][label] = {
            "run": name, "sha": fp["sha256"], "shared": fp["shared"],
            "floor_first": sm.get("floor_first"), "floor_last": sm.get("floor_last"),
            "eval_floor": sm.get("evaluation_filter_floor"),
            "device": sm.get("device_name"),
        }

    if missing:
        problems.append(f"{len(missing)} run(s) missing fingerprint/summary: "
                        + ", ".join(missing[:5]))

    print(f"checked {len(pairs)} runs across {len(cells)} (lead, seed) cells"
          f"\n  source: {source}\n")
    ok_cells = 0
    for (lead, seed), arms in sorted(cells.items()):
        shas = {a: v["sha"] for a, v in arms.items()}
        agree = len(set(shas.values())) == 1
        absent = expect_arms - set(arms)
        tag = "OK " if agree and not absent else "BAD"
        print(f"[{tag}] {lead} seed={seed}  arms={sorted(arms)}")
        if absent:
            problems.append(f"{lead} seed={seed}: missing arm(s) {sorted(absent)}")
        if not agree:
            problems.append(f"{lead} seed={seed}: fingerprints disagree")
            keys = set().union(*(set(v["shared"]) for v in arms.values()))
            for k in sorted(keys):
                vals = {a: v["shared"].get(k) for a, v in arms.items()}
                if len(set(map(repr, vals.values()))) > 1:
                    print(f"        DIFFERS {k}: {vals}")
        else:
            # The evaluation filter must also be common within the lead, whatever
            # path each arm took (docs/01 change 4, role 2).
            ef = {a: v["eval_floor"] for a, v in arms.items()}
            dv = {a: v["device"] for a, v in arms.items()}
            if len(set(map(repr, ef.values()))) > 1:
                problems.append(f"{lead} seed={seed}: evaluation floors differ {ef}")
            elif len(set(map(repr, dv.values()))) > 1:
                # The gpu partition mixes L40, H100 NVL and RTX 6000 Blackwell
                # cards. Two arms on different cards diverge for a reason that
                # is not the floor schedule, so the cell is not controlled.
                # Pin the GRES type (docs/04 "Pin the GPU model") and re-run.
                problems.append(f"{lead} seed={seed}: arms trained on different "
                                f"GPU models {dv}")
            elif not absent:
                # A cell is only a controlled comparison if it is also complete:
                # agreeing fingerprints across two arms says nothing about the
                # third arm that never ran.
                ok_cells += 1
        for a in sorted(arms):
            v = arms[a]
            print(f"        {a:11s} floor {v['floor_first']} -> {v['floor_last']}"
                  f"   eval {v['eval_floor']}   {v['sha'][:12]}"
                  f"   {v['device'] or 'device?'}")

    seeds = {s for _, s in cells}
    if cells and len(seeds) < args.expect_seeds:
        problems.append(f"only {len(seeds)} seed(s) present, expected "
                        f"{args.expect_seeds}")

    print(f"\n{ok_cells}/{len(cells)} cells are controlled comparisons")
    if problems:
        print("\nPROBLEMS")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
