#!/usr/bin/env python
"""Commit one core per lead, chosen from the phase 3 probe. Resolves open question 2.

    python scripts/choose_cores.py results/probe_phase3 results/probe_211514_recore

Writes configs/cores.yaml with, per lead: the chosen core SMILES, its size and
attachment-point count, and the quantile-to-floor mapping measured on that
core's own sample distribution.

The choice is made from measurements, not from the plan's "start small"
instinct, which the probe showed to be backwards: the smallest cores put every
sample below the floor, so every reward is zero and GRPO has no signal.

Selection rule, in order:
  1. the core must be usable -- some floor in 0.35..0.55 has a pass fraction
     inside [0.10, 0.90];
  2. prefer the core with the most usable floors, which leaves the curriculum
     the most room to move;
  3. tie-break on median Tanimoto closest to 0.475, the middle of the band
     where a floor both binds and is clearable.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
FLOORS = (0.35, 0.40, 0.45, 0.50, 0.55)
LO, HI = 0.10, 0.90
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--leads", type=Path, default=REPO / "configs/evaluation_leads.txt")
    ap.add_argument("--out", type=Path, default=REPO / "configs/cores.yaml")
    args = ap.parse_args()

    frames, samples = [], []
    for run in args.runs:
        base = run if run.is_absolute() else REPO / run
        f = base / "probe_results.csv"
        if not f.exists():
            print(f"  skipping {run}: no probe_results.csv")
            continue
        frames.append(pd.read_csv(f))
        ps = base / "per_sample_tanimoto.csv"
        if ps.exists():
            samples.append(pd.read_csv(ps))
    # A core re-probed in a later run carries a different core_label for the same
    # physical core, so deduping on the label keeps both copies and the same
    # configuration is counted twice. The core SMILES is the identity.
    res = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["lead", "core_smiles"], keep="last"
    )
    per_sample = pd.concat(samples, ignore_index=True) if samples else None
    # Resolve samples by CORE SIZE, not by label. A core re-probed at a
    # different target fraction gets a different core_label for the same
    # physical core, so matching on the label silently found nothing and the
    # lead fell back to the default floor while its data sat on disk.
    if per_sample is not None:
        label_to_hac = (res[["lead", "core_label", "core_hac"]]
                        .drop_duplicates()
                        .set_index(["lead", "core_label"])["core_hac"])
        per_sample["core_hac"] = per_sample.set_index(
            ["lead", "core_label"]).index.map(label_to_hac)

    leads = [l.strip() for l in args.leads.read_text().splitlines() if l.strip()]
    chosen, unusable = {}, []

    for cid in leads:
        sub = res[res.lead == cid].copy()
        if sub.empty:
            unusable.append((cid, "not probed"))
            continue
        sub["usable"] = sub.apply(
            lambda r: [f for f in FLOORS if LO <= r[f"pass_{f:.2f}"] <= HI], axis=1
        )
        ok = sub[sub.usable.map(len) > 0]
        if ok.empty:
            unusable.append((cid, "no usable floor at any probed core"))
            continue
        ok = ok.assign(
            n_usable=ok.usable.map(len),
            closeness=(ok.T_median - 0.475).abs(),
        ).sort_values(["n_usable", "closeness"], ascending=[False, True])
        best = ok.iloc[0]

        entry = {
            "core_smiles": str(best.core_smiles),
            "core_hac": int(best.core_hac),
            "side_hac": int(best.side_hac),
            "core_fraction": float(round(best.core_fraction, 3)),
            "attachment_points": int(best.attachment_points),
            "tanimoto_median": float(round(best.T_median, 4)),
            "usable_floors": [float(f) for f in best.usable],
            "pass_fractions": {f"{f:.2f}": float(best[f"pass_{f:.2f}"])
                               for f in FLOORS},
        }
        # Quantile-to-floor mapping, measured on this core's own distribution.
        # The floor is defined as a quantile of the frozen policy's similarity
        # distribution (docs/01 change 4), so the numeric value is per lead.
        if per_sample is not None:
            s = per_sample[(per_sample.lead == cid)
                           & (per_sample.core_hac == best.core_hac)]
            if len(s):
                entry["floor_by_pass_fraction"] = {
                    f"{q:.2f}": float(round(np.quantile(s.tanimoto, 1 - q), 4))
                    for q in QUANTILES
                }
        chosen[cid] = entry

    doc = {
        "_provenance": {
            "runs": [str(r) for r in args.runs],
            "rule": "usable = some floor in 0.35-0.55 with pass fraction in "
                    "[0.10, 0.90]; prefer most usable floors, tie-break on "
                    "median Tanimoto nearest 0.475",
            "note": "floor_by_pass_fraction maps a target pass fraction to the "
                    "Tanimoto that achieves it on THIS core's frozen-policy "
                    "distribution. Quantile is shared across leads; the numeric "
                    "floor is not (docs/01 change 4).",
        },
        "leads": chosen,
    }
    if unusable:
        doc["_unusable"] = {cid: why for cid, why in unusable}

    args.out.write_text(yaml.safe_dump(doc, sort_keys=False, width=88))
    print(f"chose cores for {len(chosen)}/{len(leads)} leads")
    for cid, e in chosen.items():
        fl = e.get("floor_by_pass_fraction", {})
        print(f"  {cid:<15} core={e['core_hac']:<3} side={e['side_hac']:<3} "
              f"APs={e['attachment_points']} medT={e['tanimoto_median']:.3f} "
              f"usable={e['usable_floors']}"
              + (f"  floor@25%pass={fl.get('0.25')}" if fl else ""))
    for cid, why in unusable:
        print(f"  {cid:<15} EXCLUDED: {why}")
    print(f"\nwrote {args.out.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
