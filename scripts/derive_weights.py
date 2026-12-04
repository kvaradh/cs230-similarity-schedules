#!/usr/bin/env python
"""Derive reward component weights from a best-of-N run (open question 6).

    python scripts/derive_weights.py --bestofn results/my_bestofn

This needs the run's per-sample `all_scored.csv`, which is NOT committed for any
run -- it is hundreds of thousands of rows. So it cannot be run against
`results/bestofn_final2` from a clone; point it at a best-of-N run you generated
yourself. The committed result of the derivation that set the live weights is
`results/weights_final2/weight_shares.json`.

docs/00 section 5 says weights should come from the best-of-N diagnostic rather
than be guessed, on the reasoning that a component sitting near its ceiling
earns no weight. That premise does not hold here -- no component saturates --
so the derivation rests on a different property of the reward.

The reward is a weighted GEOMETRIC mean, so

    log R = sum_k w_k log x_k / sum_k w_k

and component k's share of the variance of log R is (w_k/W)^2 Var(log x_k).
Weight therefore acts on each component's spread IN LOG SPACE, not on its raw
value. Components with narrow log-spread need more weight to carry the same
influence. This script measures those spreads and reports what share of the
log-reward variation each candidate weighting gives each component.

Rerun this after any change to the surrogate or to sampling: both move the
activity component's distribution, and the weights follow from it.

Reads: a best-of-N run's all_scored.csv, and configs/reward.yaml. Writes, into
results/<run_id>/: weight_shares.json (the measured log-spreads, the variance
share each candidate weighting achieves, and `recommended_weights` /
`recommended_achieves` -- which emit_numbers.py reads, and which it
cross-checks against configs/reward.yaml before emitting any macro, so a
derivation that has drifted from the live config omits the numbers instead of
printing stale ones), component_distributions.csv (one row per component:
percentiles, the saturation fraction, and both the plain and the robust
log-spread), and a copy of reward.yaml.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
COMPONENTS = ("component_activity", "component_qed", "component_sa")
EPS = 1e-9

# Candidates reported for comparison. (activity, qed, sa). The committed triple is
# listed so the table shows what configs/reward.yaml actually holds; the others are
# earlier candidates, kept for contrast and superseded.
CANDIDATES = {
    "(3.25,1,2) committed": (3.25, 1, 2.0),
    "(1,1,1) equal": (1, 1, 1),
    "(3,1,1) superseded": (3, 1, 1),
    "(2,1,1.75) superseded": (2, 1, 1.75),
    "(2.75,1,1.75) superseded": (2.75, 1, 1.75),
    "(3,1.5,1)": (3, 1.5, 1),
    "(4,1,1)": (4, 1, 1),
    "(5,2,1)": (5, 2, 1),
}


def variance_shares(weights, sds):
    w = np.asarray(weights, dtype=float)
    share = (w / w.sum()) ** 2 * np.asarray(sds) ** 2
    return share / share.sum()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # bestofn_final2, the committed baseline: it is the run the committed
    # weights were derived from, and the only best-of-N run whose archived
    # cores.yaml matches the repo's. The earlier generations are no longer
    # committed (results/README.md).
    ap.add_argument("--bestofn", type=Path,
                    default=REPO / "results/bestofn_final2")
    ap.add_argument("--reward-config", type=Path, default=REPO / "configs/reward.yaml")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--target-shares", default="0.60,0.25,0.15",
                    help="desired share of log-reward variance for "
                         "(activity, qed, sa); the script solves for the weights "
                         "that deliver it")
    args = ap.parse_args()

    scored = pd.read_csv(args.bestofn / "all_scored.csv")
    run_id = args.run_id or f"weights_{args.bestofn.name}"
    out_dir = REPO / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / args.reward_config.name).write_text(args.reward_config.read_text())

    # Gate failures score zero and would dominate any log-space statistic, so
    # the spreads are measured on the population the weights actually act on.
    # That means gate-passing AND non-zero reward: under a geometric mean a
    # single zero component zeroes the reward, so such a molecule is a reward
    # failure even though it cleared the gates, and log(0) would otherwise
    # dominate the statistic. One such molecule in bestofn_relead84347 tripled
    # the measured sd(log activity) from ~0.25 to 0.90 on its own.
    passing = scored[scored.passes_gate.astype(bool)]
    for c in COMPONENTS:
        passing = passing[passing[c] > 0]
    print(f"best-of-N run: {args.bestofn.name}")
    print(f"  samples: {len(scored)}   gate-passing: {len(passing)}")
    if len(passing) < 50:
        print("  WARNING: fewer than 50 gate-passing samples; spreads are unreliable")

    rows, sds = [], []
    for c in COMPONENTS:
        v = passing[c].dropna().values
        lv = np.log(np.clip(v, EPS, None))
        # Robust spread, not the standard deviation. sd(log x) is dominated by
        # whichever molecule sits closest to zero; the interquartile range
        # rescaled by 1.349 estimates the same quantity for a roughly normal
        # bulk while ignoring the tail. The two agree when there is no tail,
        # and where they disagree the robust one is the honest summary.
        q25, q75 = np.percentile(lv, [25, 75])
        sd_robust = float((q75 - q25) / 1.349)
        sds.append(sd_robust)
        rows.append({
            "component": c, "n": int(len(v)),
            "mean": round(float(v.mean()), 4),
            "sd": round(float(v.std()), 4),
            "p10": round(float(np.percentile(v, 10)), 4),
            "p50": round(float(np.percentile(v, 50)), 4),
            "p90": round(float(np.percentile(v, 90)), 4),
            "frac_above_0.9": round(float((v > 0.9).mean()), 4),
            "sd_log": round(float(lv.std()), 4),
            "sd_log_robust": round(sd_robust, 4),
        })
    dist = pd.DataFrame(rows)
    print("\ncomponent distributions (gate-passing samples)")
    print(dist.to_string(index=False))

    saturated = dist[dist["frac_above_0.9"] > 0.5].component.tolist()
    print("\nsaturated components (>50% above 0.9):", saturated or "NONE")
    if not saturated:
        print("  -> the ceiling argument in docs/00 section 5 does not apply;")
        print("     weights follow from log-spread instead.")

    print("\nshare of log-reward variance by candidate weighting")
    print(f"{'weights':20s}" + "".join(f"{c.split('_')[1]:>10s}" for c in COMPONENTS))
    shares = {}
    for name, w in CANDIDATES.items():
        sh = variance_shares(w, sds)
        shares[name] = {c: round(float(x), 4) for c, x in zip(COMPONENTS, sh)}
        print(f"{name:20s}" + "".join(f"{x:9.1%} " for x in sh))

    # Inverse solve. share_k proportional to (w_k sd_k)^2, so for target shares
    # s_k the weights are w_k proportional to sqrt(s_k)/sd_k. This is the actual
    # answer to open question 6: state what the reward should value, and the
    # measured spreads determine the weights that deliver it.
    tgt = np.array([float(x) for x in args.target_shares.split(",")], dtype=float)
    tgt = tgt / tgt.sum()
    w = np.sqrt(tgt) / np.asarray(sds)
    w = w / w.min()
    achieved = variance_shares(w, sds)
    print(f"\ntarget shares {dict(zip([c.split('_')[1] for c in COMPONENTS], tgt.round(3)))}")
    print("  -> weights " + ", ".join(
        f"{c.split('_')[1]}={x:.2f}" for c, x in zip(COMPONENTS, w)))
    print("     achieving " + ", ".join(
        f"{c.split('_')[1]}={x:.1%}" for c, x in zip(COMPONENTS, achieved)))
    rounded = np.round(w * 4) / 4          # quarter steps keep the config readable
    print("  -> rounded  " + ", ".join(
        f"{c.split('_')[1]}={x:.2f}" for c, x in zip(COMPONENTS, rounded))
        + "  achieving " + ", ".join(
        f"{x:.1%}" for x in variance_shares(rounded, sds)))

    dist.to_csv(out_dir / "component_distributions.csv", index=False)
    (out_dir / "weight_shares.json").write_text(json.dumps({
        "bestofn_run": args.bestofn.name,
        "n_samples": int(len(scored)), "n_gate_passing": int(len(passing)),
        "sd_log": dict(zip(COMPONENTS, [round(x, 4) for x in sds])),
        "saturated_components": saturated,
        "variance_shares": shares,
        "target_shares": dict(zip(COMPONENTS, [round(float(x), 4) for x in tgt])),
        "solved_weights": dict(zip(COMPONENTS, [round(float(x), 3) for x in w])),
        "recommended_weights": dict(zip(COMPONENTS, [float(x) for x in rounded])),
        "recommended_achieves": dict(zip(
            COMPONENTS, [round(float(x), 4) for x in variance_shares(rounded, sds)])),
    }, indent=2))
    print(f"\nwrote {out_dir.relative_to(REPO)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
