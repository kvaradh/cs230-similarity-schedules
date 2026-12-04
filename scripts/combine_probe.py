#!/usr/bin/env python
"""Assemble the phase 3 table across every lead, from one or more probe runs.

    python scripts/combine_probe.py results/probe_phase3 results/probe_phase3b

The probe runs in batches, so the figure and table that go in the writeup are
assembled here rather than inside any single run. Reports, per lead and core:
median Tanimoto and pass fractions at each floor; then per lead, the range of
floors that are usable at some core, and a flag for any lead where no floor is
usable at any core.

"Usable" means the floor neither admits nearly everything nor rejects nearly
everything: a pass fraction strictly inside [0.10, 0.90]. Outside that band the
floor either never binds (all three arms coincide) or nothing clears it (every
reward is zero and GRPO has no signal).

Reads: probe_results.csv from each run directory given as an argument. Writes,
into --out (results/phase3_combined/ by default): per_core.csv (one row per
(lead, core) configuration), per_lead.csv (the usable floor range per lead,
with the no-usable-floor flag) and summary.md.

Configurations are deduped on `core_smiles`, NOT on `core_label`. A core
re-probed in a later run gets a fresh label for the same physical core, and
label-based dedup counted five cores twice and reported 27 configurations where
there are 22 (results/README.md). Do not reintroduce it, here or in the three other
scripts that were fixed alongside this one.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
FLOORS = (0.35, 0.40, 0.45, 0.50, 0.55)
LO, HI = 0.10, 0.90


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in r] for r in df.itertuples(index=False, name=None)]
    w = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c)
         for i, c in enumerate(cols)]
    head = "| " + " | ".join(c.ljust(x) for c, x in zip(cols, w)) + " |"
    rule = "|" + "|".join("-" * (x + 2) for x in w) + "|"
    body = ["| " + " | ".join(v.ljust(x) for v, x in zip(r, w)) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--leads", type=Path, default=REPO / "configs/evaluation_leads.txt")
    ap.add_argument("--out", type=Path, default=REPO / "results/phase3_combined")
    args = ap.parse_args()

    frames = []
    for run in args.runs:
        f = (run if run.is_absolute() else REPO / run) / "probe_results.csv"
        if not f.exists():
            print(f"  skipping {run}: no probe_results.csv yet")
            continue
        d = pd.read_csv(f)
        d["run"] = Path(run).name
        frames.append(d)
    if not frames:
        raise SystemExit("no probe results found")
    res = pd.concat(frames, ignore_index=True)
    # Runs can overlap: a top-up pass over all ten leads will re-probe some a
    # batch already covered. Without this, a (lead, core) pair appears twice and
    # cores_probed double-counts.
    before = len(res)
    # A core re-probed in a later run carries a different core_label for the same
    # physical core, so deduping on the label keeps both copies and the same
    # configuration is counted twice. The core SMILES is the identity.
    res = res.drop_duplicates(subset=["lead", "core_smiles"], keep="first")
    if len(res) < before:
        print(f"  dropped {before - len(res)} duplicate (lead, core) rows "
              "across overlapping runs")

    leads = [l.strip() for l in args.leads.read_text().splitlines() if l.strip()]
    covered = [c for c in leads if c in set(res.lead)]
    absent = [c for c in leads if c not in set(res.lead)]
    extra = sorted(set(res.lead) - set(leads))

    pass_cols = [f"pass_{f:.2f}" for f in FLOORS]
    res["usable_floors"] = res.apply(
        lambda r: [f for f in FLOORS if LO <= r[f"pass_{f:.2f}"] <= HI], axis=1
    )
    res["core_verdict"] = res.apply(
        lambda r: "never binds" if r["pass_0.55"] > HI
        else "no signal" if r["pass_0.35"] < LO
        else "usable", axis=1
    )

    per_core = res[["lead", "core_hac", "side_hac", "core_fraction",
                    "attachment_points", "n_core_retained", "T_median",
                    *pass_cols, "core_verdict"]].copy()
    per_core = per_core.sort_values(["lead", "core_hac"])
    per_core.columns = ["lead", "core", "side", "frac", "APs", "kept", "medT",
                        *[f"≥{f:.2f}" for f in FLOORS], "verdict"]

    rows = []
    for cid in covered:
        sub = res[res.lead == cid]
        union = sorted({f for u in sub.usable_floors for f in u})
        best = sub.loc[sub.usable_floors.map(len).idxmax()]
        rows.append({
            "lead": cid,
            "cores_probed": len(sub),
            "usable_cores": int((sub.core_verdict == "usable").sum()),
            "usable_floor_range": (f"{min(union):.2f}-{max(union):.2f}"
                                   if union else "NONE"),
            "best_core_hac": int(best.core_hac) if union else None,
            "best_core_medT": round(float(best.T_median), 3) if union else None,
            "FLAG": "" if union else "NO USABLE FLOOR",
        })
    per_lead = pd.DataFrame(rows)

    args.out.mkdir(parents=True, exist_ok=True)
    per_core.to_csv(args.out / "per_core.csv", index=False)
    per_lead.to_csv(args.out / "per_lead.csv", index=False)

    unusable = per_lead[per_lead.FLAG != ""].lead.tolist()
    lines = [
        "# Phase 3 bindingness probe -- combined", "",
        f"- runs: {', '.join(sorted(set(res.run)))}",
        f"- leads covered: {len(covered)} of {len(leads)}",
        f"- core configurations: {len(res)}",
        f"- samples requested per configuration: "
        f"{int(res.n_requested.max()) if 'n_requested' in res else 'n/a'}",
        "",
        "A floor is *usable* when its pass fraction is inside [0.10, 0.90]. "
        "Above that the floor never binds and all three arms coincide; below it "
        "nothing clears the gate, every reward is zero and GRPO has no signal.",
        "",
    ]
    if absent:
        lines += [f"> Leads not yet probed: {', '.join(absent)}", ""]
    if extra:
        lines += [f"> Probed but not in the final ten: {', '.join(extra)}", ""]
    if unusable:
        lines += [
            f"> **{len(unusable)} lead(s) with NO usable floor at any core: "
            f"{', '.join(unusable)}.** Re-core or replace from "
            "`configs/evaluation_leads_backups.txt` (docs/01 change 4).", "",
        ]
    lines += ["## Per lead", "", md_table(per_lead), "",
              "## Per lead and core", "", md_table(per_core), ""]
    (args.out / "summary.md").write_text("\n".join(lines))

    print(per_lead.to_string(index=False))
    print()
    print(per_core.to_string(index=False))
    if unusable:
        print(f"\nNO USABLE FLOOR: {unusable}")
    print(f"\nwrote {(args.out / 'summary.md').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
