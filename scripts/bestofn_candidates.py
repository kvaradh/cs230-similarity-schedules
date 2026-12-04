#!/usr/bin/env python
"""Turn the best-of-N run into a candidate set the oracles can score.

    python scripts/bestofn_candidates.py --bestofn results/bestofn_final2

best-of-N is arm 1 of the four in docs/00-project-overview.md -- the frozen policy, no training,
floor fixed at its final value -- and it is the arm that isolates *whether
training helps at all*. It is not part of the 800-run array, because it does
not train; it ran once in phase 4 and its molecules have sat unscored by any
oracle since.

That gap matters more than it looks. The first full-pipeline cell put every
trained arm's mean rank change BELOW its starting lead, and two very different
stories produce that: the policy over-optimised the surrogate, or no
decoration of this core beats the lead and training is beside the point.
Scoring best-of-N separates them. If it lands below the lead by the same
margin, over-optimisation is the wrong reading. If the trained arms land below
best-of-N, training actively degraded oracle-judged quality -- a sharp
negative result, and one the design was built to be able to state.

Two things this script does NOT do.

It does not re-derive the evaluation floor. Each lead's floor is read from an
arm run's own `summary.json` (`evaluation_filter_floor`), which is the value
the trained arms were actually filtered at and which verify_arms.py has
already checked for agreement across every arm in a cell. Re-deriving it from
cores.yaml's floor_by_pass_fraction would risk a second, subtly different
number for a settled quantity, and then best-of-N would be filtered at a
different threshold from the arms it exists to be compared against.

It does not invent a seed axis. best-of-N drew N=2000 per lead in one pooled
multi-seed sampling pass, so there is no per-seed structure to recover; `seed`
is written as -1 and the arm simply contributes no between-seed variance.
Treating its draws as pseudo-seeds would manufacture replicates that do not
exist.

Reads: the best-of-N run's all_scored.csv, and results/arm_*/summary.json for
each lead's evaluation floor. Writes one file: candidates_bestofn.csv, in the
best-of-N run directory unless --out says otherwise, in the same schema an arm
writes so score_candidates.py and compute_endpoint.py consume it as an arm
under arm_label "best-of-N".
"""
from __future__ import annotations

import argparse
import json
import glob
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]

# the schema sample_candidates.py writes, which score_candidates.py and
# compute_endpoint.py both read
NEEDED = ["run_id", "arm_label", "checkpoint", "lead", "seed", "smiles",
          "valid", "std_smiles", "reject_reason", "activity_pred_mean",
          "activity_pred_std", "tanimoto", "passes_gate",
          "component_activity", "component_qed", "component_sa",
          "combined_ungated", "structural_alert", "alert_reason", "reward",
          "passes_eval_filter", "eval_filter_floor", "oracle_sample"]


def eval_floors() -> dict[str, float]:
    """Each lead's evaluation filter floor, read from the arm runs."""
    out: dict[str, list[float]] = {}
    for f in sorted(glob.glob(str(REPO / "results/arm_*/summary.json"))):
        try:
            s = json.loads(Path(f).read_text())
        except json.JSONDecodeError:
            continue
        lead, fl = s.get("lead"), s.get("evaluation_filter_floor")
        if lead is None or fl is None:
            continue
        out.setdefault(lead, []).append(float(fl))
    floors = {}
    for lead, vals in out.items():
        uniq = sorted(set(round(v, 6) for v in vals))
        if len(uniq) != 1:
            raise SystemExit(
                f"FAILED: {lead} has {len(uniq)} different evaluation floors "
                f"across its arm runs: {uniq}. best-of-N must be filtered at "
                "the same floor as the arms it is compared against, so this "
                "is not something to pick a winner from. Run "
                "scripts/verify_arms.py and resolve it there first.")
        floors[lead] = uniq[0]
    return floors


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bestofn", default="results/bestofn_final2")
    ap.add_argument("--label", default="best-of-N")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    run = REPO / a.bestofn
    d = pd.read_csv(run / "all_scored.csv")
    print(f"{len(d):,} best-of-N rows over {d.lead.nunique()} leads "
          f"from {run.name}")

    floors = eval_floors()
    if not floors:
        raise SystemExit(
            "FAILED: no arm run has an evaluation_filter_floor yet, so there "
            "is nothing to filter best-of-N at. Score it after the array has "
            "produced at least one run per lead.")
    missing = sorted(set(d.lead) - set(floors))
    if missing:
        raise SystemExit(
            f"FAILED: no arm run yet for {len(missing)} of best-of-N's "
            f"leads: {missing}. Filtering those at a guessed floor would "
            "make them incomparable with the arms; wait for the array.")

    d["eval_filter_floor"] = d.lead.map(floors)
    d["passes_eval_filter"] = d.tanimoto >= d.eval_filter_floor
    d["run_id"] = run.name
    d["arm_label"] = a.label
    d["checkpoint"] = "frozen"
    d["seed"] = -1
    # every survivor is scored now (docs/01 change 7), so there is no subset
    # to draw; the column exists because the readers expect the schema
    d["oracle_sample"] = d.passes_eval_filter
    for c in NEEDED:
        if c not in d:
            d[c] = pd.NA
    d = d[NEEDED]

    out = Path(a.out) if a.out else run / "candidates_bestofn.csv"
    d.to_csv(out, index=False)

    surv = d[d.passes_eval_filter.fillna(False).astype(bool)]
    print(f"floors used: " +
          ", ".join(f"{k} {v:.4f}" for k, v in sorted(floors.items())))
    print(f"{len(surv):,} survivor rows -> "
          f"{surv.std_smiles.nunique():,} distinct molecules")
    print("per lead:")
    g = surv.groupby("lead").agg(rows=("std_smiles", "size"),
                                 distinct=("std_smiles", "nunique"))
    print(g.to_string())
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
