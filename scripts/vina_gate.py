#!/usr/bin/env python
"""docs/01's pre-registered oracle validation, applied to Vina.

    python scripts/vina_gate.py --padding 5.0 --run-id vina_gate_p5

Boltz-2 has faced this gate (Spearman -0.438, p=0.0047, n=40). Vina has not,
and it is the scorer that covers EVERY candidate while Boltz covers only the
top-k -- so the primary endpoint leans on Vina more heavily than on Boltz. An
unvalidated Vina setup would put the whole evaluation on one validated leg.

The test, unchanged from the Boltz gate so the two are comparable: dock the 40
molecules held out of surrogate training (10 `eval_lead` + 30 `near_lead`,
pActivity spanning 4.23-9.48) and rank-correlate the top Vina score against
measured pActivity. More negative Vina = better predicted binding, so a
scorer that works gives a NEGATIVE Spearman.

Pre-registered expectation, stated before the run: docking scores correlate
with affinity far more weakly than people assume. Published retrospective
Vina work on kinase sets typically lands in rho -0.2 to -0.5, and
enrichment-style metrics usually beat rank correlation. So the gate is
one-sided and modest: rho significantly below 0 at alpha 0.05. A result near
zero does NOT invalidate the primary endpoint -- the endpoint is
agreement-conditioned rank CHANGE between arms on the same lead, not absolute
affinity prediction -- but it must be reported, because it bounds how much any
single-scorer claim can carry.

One asymmetry worth stating plainly: these 40 molecules are measured
compounds, so they are in ChEMBL, so they are in Boltz-2's training corpus.
That makes Boltz's -0.44 an optimistic ceiling. Vina is a physics-based
scoring function with no training on these molecules, so Vina's number here
has no such leakage and transfers to generated molecules more honestly, even
if it is numerically weaker.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from src.eval.dock import Docker, box_volume  # noqa: E402


def _n_heavy(smiles: str) -> int | None:
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else m.GetNumHeavyAtoms()


def spearman(x, y) -> tuple[float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan"), int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="vina_gate")
    ap.add_argument("--padding", type=float, default=5.0,
                    help="box padding per side; must match the padding the "
                         "redocking control was validated at")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--n-poses", type=int, default=20)
    ap.add_argument("--no-protonate", action="store_true")
    ap.add_argument("--splits", nargs="+", default=["eval_lead", "near_lead"])
    args = ap.parse_args()

    out = REPO / "results" / args.run_id
    out.mkdir(parents=True, exist_ok=True)

    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"])))
    held = D[D.split.isin(args.splits)].reset_index(drop=True)
    print(f"held-out molecules: {len(held)}  "
          f"pActivity {held.p_activity.min():.2f}-{held.p_activity.max():.2f}")
    print(f"  by split: {held.split.value_counts().to_dict()}")

    d = Docker(out / "prep", padding=args.padding, seed=args.seed,
               exhaustiveness=args.exhaustiveness, n_poses=args.n_poses,
               protonate=not args.no_protonate).prepare()
    print(f"  box centre {tuple(round(c, 2) for c in d.box.center)}  "
          f"size {tuple(round(s, 2) for s in d.box.size)}  "
          f"volume {box_volume(d.box):.0f} A^3")

    rows, t0 = [], time.time()
    for i, r in held.iterrows():
        res = d.dock(r.smiles)
        rows.append({"molecule_chembl_id": r.molecule_chembl_id,
                     "split": r.split, "p_activity": float(r.p_activity),
                     "vina_top": res.top_score, "error": res.error,
                     "net_charge": res.protonation.get("net_charge"),
                     "n_heavy": _n_heavy(r.smiles)})
        flag = "" if res.error is None else f"  !! {res.error}"
        print(f"  [{i+1:>2}/{len(held)}] {r.molecule_chembl_id:<16} "
              f"p={r.p_activity:.2f}  vina="
              f"{'n/a' if res.top_score is None else f'{res.top_score:.2f}'}"
              f"{flag}", flush=True)
        # Written every molecule, not once at the end. 40 molecules is ~30
        # minutes of docking, and a crash in the statistics section would
        # otherwise discard all of it -- which is exactly what happened on the
        # first attempt, where a bug in Docker.prepare() threw away the run
        # two seconds in while Slurm reported COMPLETED 0:0.
        pd.DataFrame(rows).to_csv(out / "vina_gate.csv", index=False)
    dt = time.time() - t0

    df = pd.DataFrame(rows)
    df.to_csv(out / "vina_gate.csv", index=False)
    nfail = int(df.vina_top.isna().sum())
    print(f"\ndocked {len(df)-nfail}/{len(df)} in {dt/60:.1f} min "
          f"({dt/max(1,len(df)):.1f} s/molecule)"
          + (f"   {nfail} FAILED" if nfail else ""))

    rec = {"run_id": args.run_id, "padding": args.padding, "seed": args.seed,
           "exhaustiveness": args.exhaustiveness, "n_poses": args.n_poses,
           "protonate": not args.no_protonate,
           "box_center": list(d.box.center), "box_size": list(d.box.size),
           "box_volume": box_volume(d.box), "n": len(df), "n_failed": nfail,
           "seconds": round(dt, 1)}

    print("\n######## Spearman: Vina score vs measured pActivity ########")
    print("  (negative = works; more negative Vina means better binding)")
    for name, sub in [("all", df)] + [(s, df[df.split == s])
                                      for s in sorted(df.split.unique())]:
        r, p, n = spearman(sub.vina_top, sub.p_activity)
        rec[f"spearman_{name}"] = r
        rec[f"p_{name}"] = p
        rec[f"n_{name}"] = n
        verdict = ""
        if name == "all" and np.isfinite(r):
            verdict = "   <-- GATE: " + ("PASS" if (r < 0 and p < 0.05)
                                         else "does not reach p<0.05")
        print(f"  {name:<12} rho {r:+.4f}   p {p:.4f}   n {n}{verdict}")

    # Size confound: Vina scores scale with heavy-atom count, so a correlation
    # could be molecular weight in disguise. Boltz was checked the same way
    # and came back clean (rho(MW, pActivity) = -0.038, p = 0.82).
    r_sz, p_sz, _ = spearman(df.n_heavy, df.vina_top)
    r_pa, p_pa, _ = spearman(df.n_heavy, df.p_activity)
    rec["spearman_size_vs_vina"] = r_sz
    rec["spearman_size_vs_pactivity"] = r_pa
    print(f"\n  size confound: rho(heavy atoms, vina) {r_sz:+.4f} p {p_sz:.4f}")
    print(f"                 rho(heavy atoms, pAct)  {r_pa:+.4f} p {p_pa:.4f}")
    print("  Vina scores DO scale with size; pActivity does not. So if the")
    print("  gate passes, check that it is not size leaking through -- a")
    print("  partial correlation is reported below.")

    # Partial Spearman of vina vs pActivity controlling for heavy-atom count,
    # via residuals of the rank variables.
    sub = df.dropna(subset=["vina_top"])
    if len(sub) > 4:
        rv = stats.rankdata(sub.vina_top)
        rp = stats.rankdata(sub.p_activity)
        rs = stats.rankdata(sub.n_heavy)
        ev = rv - np.polyval(np.polyfit(rs, rv, 1), rs)
        ep = rp - np.polyval(np.polyfit(rs, rp, 1), rs)
        r_par, p_par = stats.pearsonr(ev, ep)
        rec["partial_spearman_controlling_size"] = float(r_par)
        rec["partial_p"] = float(p_par)
        print(f"\n  partial rho (size controlled) {r_par:+.4f}  p {p_par:.4f}"
              f"   n {len(sub)}")

    (out / "vina_gate.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nwrote {out/'vina_gate.csv'} and {out/'vina_gate.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
