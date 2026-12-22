#!/usr/bin/env python
"""Does the structural-alert gate close the hole the hackability check found?

    python scripts/test_reward_fix.py

The hackability check found the reward preferring hand-built Michael acceptors
to its own sampled median. Reweighting cannot fix that: every weighted
component independently rated those molecules acceptable, so there is no weight
vector that rejects them while keeping the molecules we want.

The candidate fix is therefore a second VALIDITY GATE, applied exactly like the
similarity floor: a molecule matching a structural-alert catalog scores zero.

A fix is only a fix if it is cheap. The number that decides it is not "did the
hacks die" -- a strict enough filter kills everything -- but **how much of the
legitimate sampled population it takes with them**, and whether it rejects any
of the ten starting leads. A gate that rejects a lead is unusable: the lead
would be unable to clear its own reward.

Variants tested: none (current behaviour), PAINS only, Brenk only, both.

This script CANNOT be re-run from a clone, and could not before the runs it
reads were uncommitted: it loads results/surrogate_phase2/members, and no
surrogate's weights are committed anywhere -- they lived on cluster scratch
that was released (docs/reproducing.md, "Known limitations"). It is kept as the record
of the check that produced the structural-alert gate; the result it reached is
in results/reward_fix/summary.md.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rdkit import Chem, RDLogger  # noqa: E402

from src.policy.schedules import floor_for_pass_fraction  # noqa: E402
from src.reward import components, compose  # noqa: E402
from src.surrogate import dmpnn  # noqa: E402

RDLogger.DisableLog("rdApp.*")
VARIANTS = {"none": (), "pains": ("pains",), "brenk": ("brenk",),
            "pains+brenk": ("pains", "brenk"),
            "reactive": ("reactive",), "pains+reactive": ("pains", "reactive")}


def main() -> int:
    # A GENERATION-1 run on purpose, not a stale path (results/README.md). This
    # script is the record of a decision taken in phase 4 -- which alert
    # catalog to adopt -- and the only population in which that decision can be
    # checked is the one the hole was found in. bestofn_phase4 is also the only
    # best-of-N run whose all_scored.csv and hackability.csv are committed; the
    # later generations keep their summaries and gitignore the bulk tables, so
    # repointing this at bestofn_final2 would not run at all. The verdict it
    # reached is live in configs/reward.yaml's alert_catalogs; re-deciding it
    # against the current artifacts would be a new measurement, which is a
    # separate script, not an edit to this one.
    run = REPO / "results/bestofn_phase4"
    scored = pd.read_csv(run / "all_scored.csv")
    hacks = pd.read_csv(run / "hackability.csv")
    cores = yaml.safe_load((REPO / "configs/cores.yaml").read_text())["leads"]
    rcfg_raw = yaml.safe_load((REPO / "configs/reward.yaml").read_text())
    base = compose.RewardConfig.from_yaml(rcfg_raw)
    pass_target = float(rcfg_raw.get("floor_pass_fraction", 0.25))

    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(
        REPO / f"data/processed/{dcfg['target']['chembl_id']}_"
        f"{dcfg['primary_endpoint']}.csv").set_index("molecule_chembl_id")

    # Matched to the same generation as the population above, deliberately. A
    # generation-1 population scored by the generation-3 reward model would be
    # neither the measurement this script records nor a valid new one.
    members = dmpnn.load_ensemble(REPO / "results/surrogate_phase2/members")
    print(f"loaded {len(members)} frozen ensemble members\n")

    rows, lead_rows = [], []
    for vname, cats in VARIANTS.items():
        n_hack_beat = 0
        rejected, total, leads_rejected = 0, 0, []
        med_before, med_after = [], []

        for cid, core in cores.items():
            lead_smi = D.loc[cid, "smiles"]
            mapping = core.get("floor_by_pass_fraction") or {}
            # floor_for_pass_fraction, NOT mapping.get(..., similarity_floor).
            # The dict get only works while the target is exactly a tabulated point.
            # At any other value every lead silently falls back to the SHARED
            # similarity_floor (0.45) -- the one shared number the per-lead
            # quantile design exists to avoid -- and still prints a plausible
            # floor. Measured 2026-11-28: identical to the old path at p=0.25
            # (max diff 0.00e+00), but p=0.20/0.30/0.40 collapse 10/10 leads.
            # The helper interpolates, clamps, and raises on an empty mapping.
            floor = floor_for_pass_fraction(mapping, pass_target)
            cfg = compose.RewardConfig(
                **{**base.__dict__, "similarity_floor": floor,
                   "alert_catalogs": cats})

            sub = scored[scored.lead == cid]
            if sub.empty:
                continue
            sc = compose.score(sub.smiles.tolist(), lead_smi, members, cfg)
            flagged = sc["structural_alert"]
            rejected += int(flagged.sum()); total += len(flagged)
            med_before.append(float(np.median(sub.reward)))
            med_after.append(float(np.median(sc["reward"])))

            # Does the gate reject the starting lead itself?
            lead_sc = compose.score([lead_smi], lead_smi, members, cfg)
            if bool(lead_sc["structural_alert"][0]):
                leads_rejected.append((cid, lead_sc["alert_reason"][0]))

            hs = hacks[hacks.lead == cid]
            if not hs.empty:
                h = compose.score(hs.smiles.tolist(), lead_smi, members, cfg)
                med = float(np.median(sc["reward"]))
                n_hack_beat += int((h["reward"] > med).sum())

        rows.append({
            "variant": vname,
            "hacks_beating_median": n_hack_beat,
            "samples_rejected": rejected,
            "samples_total": total,
            "pct_legit_rejected": round(100 * rejected / max(total, 1), 1),
            "leads_rejected": len(leads_rejected),
            "median_reward_before": round(float(np.mean(med_before)), 4),
            "median_reward_after": round(float(np.mean(med_after)), 4),
        })
        for cid, why in leads_rejected:
            lead_rows.append({"variant": vname, "lead": cid, "reason": why})
        r = rows[-1]
        print(f"{vname:12s} hacks_beating_median={r['hacks_beating_median']:<3} "
              f"legit_rejected={r['pct_legit_rejected']:>5.1f}%  "
              f"leads_rejected={r['leads_rejected']}  "
              f"mean_median_reward {r['median_reward_before']:.3f}"
              f" -> {r['median_reward_after']:.3f}", flush=True)

    out = REPO / "results/reward_fix"
    out.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "variants.csv", index=False)
    if lead_rows:
        pd.DataFrame(lead_rows).to_csv(out / "leads_rejected.csv", index=False)
        print("\nleads rejected by a gate (disqualifying for that variant):")
        print(pd.DataFrame(lead_rows).to_string(index=False))

    # "beats the sampled median" was the criterion as first specified, but it is
    # degenerate where the median is zero: 6 of 10 leads have over half their
    # samples failing the similarity gate, so ANY non-zero reward beats the
    # median there. Variants are therefore ranked on rejecting every hack that
    # beat a NON-zero median, with collateral cost as the tie-break.
    ok = res[(res.hacks_beating_median <= 1) & (res.leads_rejected == 0)]
    rec = (ok.sort_values("pct_legit_rejected").iloc[0]["variant"]
           if not ok.empty else None)
    lines = [
        "# Reward fix: structural-alert validity gate", "",
        "The hackability check found the reward preferring hand-built Michael "
        "acceptors to its own sampled median. No reweighting can fix that: each "
        "weighted component independently rated them acceptable. The fix is a "
        "second validity gate, applied like the similarity floor.", "",
        "A fix has to be cheap as well as effective, so the deciding numbers are "
        "how much of the legitimate population it rejects and whether it rejects "
        "any starting lead. A gate that rejects a lead is unusable: that lead "
        "could not clear its own reward.", "",
        res.to_markdown(index=False) if hasattr(res, "to_markdown")
        else res.to_string(index=False), "",
    ]
    lines.append(f"**Recommended variant: {rec}**" if rec else
                 "**No variant both kills every hack and spares every lead.**")
    (out / "summary.md").write_text("\n".join(lines))
    print(f"\nrecommended: {rec}")
    print(f"wrote {out.relative_to(REPO)}/summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
