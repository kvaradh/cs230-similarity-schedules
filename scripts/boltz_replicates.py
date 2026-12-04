#!/usr/bin/env python
"""How much does Boltz-2's affinity head move between identical runs?

    python scripts/boltz_replicates.py --molecules 5 --replicates 6

Why this is needed. The pre-registered validation gate reported Spearman
-0.4380 (p=0.0047, n=40) for Boltz affinity against measured pActivity. That
run was **unseeded** -- `boltz predict --seed` defaults to None -- so it is one
draw from a distribution whose width nobody has measured. Published reports of
run-to-run variation in Boltz-2 affinity reach ~1.5 kcal/mol, which is the
same order as the differences between molecules this study wants to rank. If
that is true here, a single-replicate score is not a measurement.

What this measures, and what it is for. A handful of molecules spanning the
activity range, each predicted several times under different seeds. Two
outputs:

1. the per-molecule spread of `affinity_pred_value` and of the binary
   probability -- the scorer's own noise floor
2. what that noise does to the ENDPOINT, by resampling: perturb every
   molecule's score by the measured noise and recompute the rank correlation
   many times. The resulting spread of rho is the honest uncertainty on the
   -0.4380 headline, and the rank-stability figure bounds how much a top-k
   selection can be trusted when it is drawn on a single replicate.

This is deliberately a small, cheap measurement (~23 s/complex, so 5 x 6 is
about 12 minutes) placed before the large one, rather than a post-hoc excuse
after the candidate scoring is done.

Reads: configs/data.yaml, the processed activity table (the held-out splits
given by --splits), the cached MSA, and results/boltz_gate40/ if it is on disk
-- the 40-molecule gate, used to propagate the measured noise into the
endpoint rather than reporting it in the abstract. Writes, into
results/<run_id>/: replicates.csv (one row per molecule per seed, rewritten
after each seed so an interrupted run still reports what it has) and
replicates.json (the noise summary and, when the gate was available, the
resampled spread of rho and the top-k retention figure), alongside the Boltz
input and prediction directories in_seed*/ and pred_seed*/.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402

from src.eval import boltz  # noqa: E402


def pick_spanning(df: pd.DataFrame, k: int) -> pd.DataFrame:
    """k molecules spread evenly across the measured-activity range."""
    d = df.sort_values("p_activity").reset_index(drop=True)
    idx = np.unique(np.linspace(0, len(d) - 1, k).round().astype(int))
    return d.loc[idx]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="boltz_replicates")
    ap.add_argument("--molecules", type=int, default=5)
    ap.add_argument("--replicates", type=int, default=6)
    ap.add_argument("--seed0", type=int, default=1000)
    ap.add_argument("--cache", default=None,
                    help="BOLTZ_CACHE; default from the environment")
    ap.add_argument("--accelerator", default="gpu")
    ap.add_argument("--splits", nargs="+", default=["eval_lead", "near_lead"])
    args = ap.parse_args()

    import os
    cache = Path(args.cache or os.environ.get(
        "BOLTZ_CACHE", str(REPO / ".boltz_cache")))
    out = REPO / "results" / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"])))
    held = D[D.split.isin(args.splits)]
    sel = pick_spanning(held, args.molecules)
    print("molecules (spanning the activity range):")
    for _, r in sel.iterrows():
        print(f"  {r.molecule_chembl_id:<16} p={r.p_activity:.2f}  {r.split}")

    msa = boltz.find_msa()
    print(f"cached MSA: {msa}")
    items = {r.molecule_chembl_id: r.smiles for _, r in sel.iterrows()}

    rows = []
    for k in range(args.replicates):
        seed = args.seed0 + k
        inp = out / f"in_seed{seed}"
        boltz.write_inputs(inp, items, msa)
        # allow_existing is safe HERE and nowhere else in the repo: `items` is
        # keyed by molecule_chembl_id, so a cached prediction under that name
        # is a prediction of that molecule whatever list it came from, and a
        # re-run of this script at the same --run-id reuses rather than
        # misattributes. See src/eval/boltz.py's fourth load-bearing note.
        res = boltz.run(inp, out / f"pred_seed{seed}", cache, seed=seed,
                        accelerator=args.accelerator, allow_existing=True)
        got = boltz.parse_affinities(out / f"pred_seed{seed}")
        print(f"  seed {seed}: {len(got)}/{len(items)} scored "
              f"in {res.seconds:.0f}s  rc={res.returncode}", flush=True)
        if res.returncode != 0 and not got:
            print("  boltz stderr tail:\n" + res.stderr_tail)
        for name, v in got.items():
            rows.append({"molecule_chembl_id": name, "seed": seed,
                         "affinity": v["affinity"], "p_binary": v["p_binary"]})
        pd.DataFrame(rows).to_csv(out / "replicates.csv", index=False)

    df = pd.DataFrame(rows)
    if df.empty:
        print("\nFAILED: no affinities parsed; nothing to report")
        return 1
    df = df.merge(sel[["molecule_chembl_id", "p_activity"]],
                  on="molecule_chembl_id", how="left")
    df.to_csv(out / "replicates.csv", index=False)

    print("\n######## per-molecule spread across seeds ########")
    print("  Boltz affinity_pred_value is log10(IC50 in uM): 1.0 unit = 10x")
    g = df.groupby("molecule_chembl_id")
    summ = g.agg(n=("seed", "size"),
                 p_activity=("p_activity", "first"),
                 aff_mean=("affinity", "mean"),
                 aff_sd=("affinity", "std"),
                 aff_min=("affinity", "min"),
                 aff_max=("affinity", "max"),
                 pb_sd=("p_binary", "std")).reset_index()
    summ["aff_range"] = summ.aff_max - summ.aff_min
    print(summ.to_string(index=False,
                         float_format=lambda v: f"{v:.4f}"))

    noise_sd = float(np.nanmean(summ.aff_sd))
    print(f"\n  mean within-molecule sd of affinity: {noise_sd:.4f} log10 units")
    print(f"  = a factor of {10**noise_sd:.2f}x in IC50, i.e. "
          f"{1.364*noise_sd:.2f} kcal/mol at 298 K")
    between_sd = float(np.nanstd(summ.aff_mean))
    print(f"  between-molecule sd of the means:   {between_sd:.4f}")
    if noise_sd > 0:
        print(f"  signal-to-noise (between/within):   {between_sd/noise_sd:.2f}")
        print("  Below ~1 means replicate noise is as large as the differences")
        print("  being ranked, and single-replicate scores cannot rank these")
        print("  molecules at all.")

    rec = {"run_id": args.run_id, "n_molecules": int(summ.shape[0]),
           "replicates": args.replicates,
           "mean_within_molecule_sd_log10": noise_sd,
           "kcal_per_mol": 1.364 * noise_sd,
           "between_molecule_sd": between_sd,
           "snr": (between_sd / noise_sd) if noise_sd else None}

    # What the noise does to the endpoint. Uses the FULL 40-molecule gate if it
    # is on disk, since that is the statistic the noise would be corrupting.
    gate = REPO / "results/boltz_gate40"
    truth = held.set_index("molecule_chembl_id").p_activity
    got = boltz.parse_affinities(gate) if gate.exists() else {}
    pairs = [(v["affinity"], truth[k]) for k, v in got.items()
             if k in truth.index and v["affinity"] is not None]
    if len(pairs) > 10 and noise_sd > 0:
        a = np.array([p[0] for p in pairs], float)
        m = np.array([p[1] for p in pairs], float)
        r0, p0 = stats.spearmanr(a, m)
        rng = np.random.default_rng(0)
        rs, kept = [], []
        top_k = 25
        base_top = set(np.argsort(a)[:top_k])   # lower affinity = tighter
        for _ in range(2000):
            rs.append(stats.spearmanr(a + rng.normal(0, noise_sd, a.size), m)[0])
            pert_top = set(np.argsort(a + rng.normal(0, noise_sd, a.size))[:top_k])
            kept.append(len(base_top & pert_top) / top_k)
        rs = np.array(rs)
        print("\n######## what that noise does to the endpoint ########")
        print(f"  observed gate Spearman (n={len(a)}): {r0:+.4f}  p={p0:.4g}")
        print(f"  under replicate noise: mean {rs.mean():+.4f}  "
              f"sd {rs.std():.4f}  95% [{np.percentile(rs,2.5):+.4f}, "
              f"{np.percentile(rs,97.5):+.4f}]")
        print(f"  fraction of resamples still significant at rho<0: "
              f"{(rs < 0).mean():.3f}")
        print(f"  top-{top_k} membership retained across a replicate: "
              f"{np.mean(kept):.3f} (sd {np.std(kept):.3f})")
        print("  The last line is the one that matters for selection: it is the")
        print("  expected overlap between the top-k chosen on one replicate and")
        print("  the top-k chosen on another.")
        rec.update(gate_spearman_observed=float(r0),
                   gate_spearman_noise_sd=float(rs.std()),
                   gate_spearman_ci=[float(np.percentile(rs, 2.5)),
                                     float(np.percentile(rs, 97.5))],
                   frac_resamples_negative=float((rs < 0).mean()),
                   topk=top_k, topk_retained=float(np.mean(kept)))
    else:
        print("\n(no 40-molecule gate on disk, or zero noise: "
              "skipping the endpoint propagation)")

    (out / "replicates.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nwrote {out/'replicates.csv'} and {out/'replicates.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
