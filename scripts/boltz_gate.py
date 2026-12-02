#!/usr/bin/env python
"""docs/01's pre-registered oracle validation, applied to Boltz-2.

    python scripts/boltz_gate.py

This is the counterpart to `vina_gate.py`, and it exists for a provenance
reason rather than a scientific one. The Boltz-2 gate RAN -- its 40
predictions are on disk under `results/boltz_gate40/` -- but it never wrote a
summary artifact, so its headline numbers (Spearman -0.4380, p=0.0047, n=40)
were typed into `writeup/final.tex` by hand. That is the exact failure the
macro system in `emit_numbers.py` was built to prevent, and it was the only
headline number in the report outside the generated chain.

So this script does NOT re-run Boltz. It re-reads the predictions already on
disk, joins them to the measured pActivity of the same 40 held-out molecules,
and writes `boltz_gate.json` in the same shape `vina_gate.py` writes -- which
`emit_numbers.py` already knows how to read.

The test, identical to the one Vina faced: take the 40 molecules held out of
surrogate training (10 `eval_lead` + 30 `near_lead`) and rank-correlate the
Boltz-2 affinity head against measured pActivity. `affinity_pred_value` is
log10(IC50 in uM), so LOWER means tighter binding and a scorer that works
gives a NEGATIVE Spearman.

The size confound is reported for the same reason it is reported for Vina: if
the correlation is really molecular weight in disguise it tells us nothing
about binding. Unlike Vina, Boltz has a second, independent head
(`affinity_probability_binary`, higher = more likely a binder), so that is
correlated too as a consistency check -- it should come out POSITIVE.

One asymmetry, restated here because it bounds the number this script
produces: these 40 molecules are measured compounds, so they are in ChEMBL,
so they are in Boltz-2's training corpus. The Spearman below is an optimistic
ceiling for novel generated molecules, not an estimate of performance on them.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from scipy import stats

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.eval import boltz  # noqa: E402


def _n_heavy(smiles: str) -> int | None:
    m = Chem.MolFromSmiles(smiles)
    return None if m is None else m.GetNumHeavyAtoms()


def spearman(x, y) -> tuple[float, float, int]:
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan"), int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="boltz_gate40",
                    help="results/<run-id>/ holding the Boltz predictions")
    ap.add_argument("--splits", nargs="+", default=["eval_lead", "near_lead"])
    args = ap.parse_args()

    out = REPO / "results" / args.run_id
    if not out.exists():
        print(f"no such run directory: {out}", file=sys.stderr)
        return 1

    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"])))
    held = D[D.split.isin(args.splits)].reset_index(drop=True)
    print(f"held-out molecules: {held.shape[0]}")
    print(f"  by split: {held.split.value_counts().to_dict()}")

    got = boltz.parse_affinities(out)
    print(f"parsed affinities: {len(got)} from {out}")

    rows = []
    for _, r in held.iterrows():
        v = got.get(r.molecule_chembl_id)
        if v is None or v.get("affinity") is None:
            continue
        rows.append({"molecule_chembl_id": r.molecule_chembl_id,
                     "split": r.split,
                     "p_activity": float(r.p_activity),
                     "boltz_affinity": float(v["affinity"]),
                     "boltz_p_binary": v.get("p_binary"),
                     "n_heavy": _n_heavy(r.smiles)})
    df = pd.DataFrame(rows)
    if df.empty:
        print("no molecule matched a held-out row", file=sys.stderr)
        return 1
    df.to_csv(out / "boltz_gate.csv", index=False)

    rec = {"run_id": args.run_id,
           "source_predictions": str(out.relative_to(REPO)),
           "splits": list(args.splits),
           "n_held_out": int(held.shape[0]),
           "n_scored": int(df.shape[0]),
           "n_unscored": int(held.shape[0] - df.shape[0]),
           "p_activity_min": float(df.p_activity.min()),
           "p_activity_max": float(df.p_activity.max())}

    print("\n######## the gate ########")
    for name, sub in [("all", df)] + [(s, df[df.split == s])
                                      for s in sorted(df.split.unique())]:
        r, p, n = spearman(sub.boltz_affinity, sub.p_activity)
        rec[f"spearman_{name}"] = r
        rec[f"p_{name}"] = p
        rec[f"n_{name}"] = n
        print(f"  {name:<12} rho {r:+.4f}  p {p:.4g}  n {n}")
    print("  Negative is CORRECT: affinity_pred_value is log10(IC50 in uM).")

    # Second head, opposite sign. A consistency check, not the gate.
    r_b, p_b, n_b = spearman(df.boltz_p_binary, df.p_activity)
    rec["spearman_pbinary_all"] = r_b
    rec["p_pbinary_all"] = p_b
    rec["n_pbinary_all"] = n_b
    print(f"\n  p_binary head rho {r_b:+.4f}  p {p_b:.4g}  n {n_b} "
          "(POSITIVE is correct here)")

    # Size confound, reported for the same reason as in vina_gate.py.
    r_sz, p_sz, _ = spearman(df.n_heavy, df.boltz_affinity)
    r_pa, p_pa, _ = spearman(df.n_heavy, df.p_activity)
    rec["spearman_size_vs_boltz"] = r_sz
    rec["spearman_size_vs_pactivity"] = r_pa
    print(f"\n  size confound: rho(heavy atoms, boltz) {r_sz:+.4f} p {p_sz:.4f}")
    print(f"                 rho(heavy atoms, pAct)  {r_pa:+.4f} p {p_pa:.4f}")

    sub = df.dropna(subset=["n_heavy"])
    if sub.shape[0] > 4:
        ra = stats.rankdata(sub.boltz_affinity)
        rp = stats.rankdata(sub.p_activity)
        rs = stats.rankdata(sub.n_heavy)
        ea = ra - np.poly1d(np.polyfit(rs, ra, 1))(rs)
        ep = rp - np.poly1d(np.polyfit(rs, rp, 1))(rs)
        r_par, p_par = stats.pearsonr(ea, ep)
        rec["partial_spearman_controlling_size"] = float(r_par)
        rec["partial_p"] = float(p_par)
        print(f"\n  partial rho (size controlled) {r_par:+.4f}  p {p_par:.4f}")

    (out / "boltz_gate.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nwrote {out/'boltz_gate.json'} and {out/'boltz_gate.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
