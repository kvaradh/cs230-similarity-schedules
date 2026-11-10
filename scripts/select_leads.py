#!/usr/bin/env python
"""Shortlist candidate evaluation leads. Read-only with respect to the split.

    python scripts/select_leads.py --config configs/data.yaml

The ten leads are a recorded decision (docs/03-open-questions.md item 1), so the
shortlist that informed it has to be reproducible rather than ad hoc.

Reliability is measured against the RAW dump, not the curated table, because
the curated `n_measurements` / `n_assays` counts overstate independence:
ChEMBL mints a fresh assay_chembl_id per document, so one experiment
re-deposited across several papers looks like several independent assays. This
script instead drops records flagged `potential_duplicate` and counts distinct
`document_chembl_id` values among what remains.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Descriptors, FilterCatalog, QED, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
REPO = Path(__file__).resolve().parents[1]

# Dropped by the author for reactive chemistry: two imine indoles and a
# Michael-acceptor chromone. Recorded here so the exclusion is auditable.
REACTIVE_SCAFFOLDS = {
    "C(=Nc1ccccc1)c1c[nH]c2ccccc12",
    "O=C1C(=Cc2ccccc2)Oc2c1cccc2C1CCNCC1",
    "C(=Nc1ccccc1)c1c[nH]c2ccc3ncsc3c12",
}
MAX_PAIRWISE_TANIMOTO = 0.40   # ten different things, not ten analogs of one


def independence(raw: pd.DataFrame, endpoint: str) -> pd.DataFrame:
    """Per-compound independent-evidence counts from the raw activity dump."""
    r = raw[(raw.standard_type == endpoint) & (raw.standard_units == "nM")
            & (raw.standard_relation == "=")].copy()
    r["standard_value"] = pd.to_numeric(r["standard_value"], errors="coerce")
    r = r[r.standard_value.notna() & r.data_validity_comment.isna()]
    r["p"] = -np.log10(r.standard_value * 1e-9)
    # ChEMBL's own flag for a record that duplicates another deposit.
    indep = r[r.potential_duplicate.fillna(0).astype(int) == 0]
    g = indep.groupby("molecule_chembl_id").agg(
        n_indep_records=("p", "size"),
        n_indep_docs=("document_chembl_id", "nunique"),
        p_indep_median=("p", "median"),
        p_indep_std=("p", "std"),
        n_distinct_values=("standard_value", "nunique"),
    )
    g["n_dropped_as_duplicate"] = (
        r.groupby("molecule_chembl_id").size() - g.n_indep_records
    ).fillna(0).astype(int)
    return g.reset_index()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO / "configs/data.yaml")
    ap.add_argument("--endpoint", default="IC50")
    ap.add_argument("--out", type=Path, default=REPO / "results/lead_selection")
    args = ap.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    target = cfg["target"]["chembl_id"]

    D = pd.read_csv(REPO / f"data/processed/{target}_{args.endpoint}.csv")
    raw = pd.read_csv(REPO / f"data/raw/{target}_activities_raw.csv")
    D = D.merge(independence(raw, args.endpoint), on="molecule_chembl_id", how="left")
    D[["n_indep_records", "n_indep_docs"]] = (
        D[["n_indep_records", "n_indep_docs"]].fillna(0).astype(int)
    )

    fam = D.scaffold.value_counts()
    D["n_analogs"] = D.scaffold.map(fam) - 1
    mols = {s: Chem.MolFromSmiles(s) for s in D.smiles}
    D["hac"] = D.smiles.map(lambda s: mols[s].GetNumHeavyAtoms())
    D["mw"] = D.smiles.map(lambda s: Descriptors.MolWt(mols[s]))
    D["qed"] = D.smiles.map(lambda s: QED.qed(mols[s]))
    D["nonscaffold_hac"] = [
        r.hac - (Chem.MolFromSmiles(r.scaffold).GetNumHeavyAtoms()
                 if Chem.MolFromSmiles(r.scaffold) else 0)
        for r in D.itertuples()
    ]

    def catalog(which):
        p = FilterCatalog.FilterCatalogParams(); p.AddCatalog(which)
        return FilterCatalog.FilterCatalog(p)
    PAINS = catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS)
    BRENK = catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK)
    D["pains"] = D.smiles.map(
        lambda s: "; ".join(sorted({e.GetDescription() for e in PAINS.GetMatches(mols[s])})) or "-")
    D["brenk"] = D.smiles.map(
        lambda s: "; ".join(sorted({e.GetDescription() for e in BRENK.GetMatches(mols[s])})[:2]) or "-")

    # Does the family show SAR the arms could demonstrate movement along? A flat
    # series contributes an identical null to every arm.
    spread = (D.groupby("scaffold").p_activity.agg(lambda s: s.max() - s.min())
              .rename("family_spread"))
    D = D.merge(spread, on="scaffold", how="left")

    gates = (
        (D.n_analogs >= 2)
        & D.p_activity.between(5.8, 8.0)
        & D.hac.between(20, 34)
        & (D.nonscaffold_hac >= 5)
        & (D.pains == "-")
        & (~D.scaffold.isin(REACTIVE_SCAFFOLDS))
        & (D.n_indep_records >= 2)        # replicated after duplicates removed
        & (D.n_indep_docs >= 2)           # by at least two separate papers
        & (D.family_spread >= 0.75)       # family has real SAR
    )
    # Any std filter must gate on replication explicitly: NaN comparisons are
    # False, so a bare `std <= x` silently drops unreplicated rows instead of
    # keeping them, and a bare `std > x` silently keeps them.
    gates &= ~((D.n_indep_records >= 2) & (D.p_indep_std > 0.80))

    g = D[gates].copy()
    print(f"candidates passing gates: {len(g)} across {g.scaffold.nunique()} families")

    def z(s):
        s = s.astype(float)
        return (s - s.mean()) / (s.std() if s.std() else 1)
    g["rel"] = (1.0 * z(np.minimum(g.n_indep_docs, 4))
                + 0.8 * z(-g.p_indep_std.fillna(0.8))
                + 0.4 * z(np.minimum(g.n_analogs, 12))
                + 0.3 * z(g.family_spread.clip(upper=3))
                + 0.25 * z(g.brenk.eq("-").astype(float)))
    g["room_tier"] = pd.cut(g.nonscaffold_hac, [4, 8, 11, 99],
                            labels=["low 5-8", "mid 9-11", "high 12+"])
    g = g.sort_values(["room_tier", "rel"], ascending=[False, False])
    best = g.groupby("scaffold", sort=False).head(1).copy()

    # Greedy pick enforcing chemotype diversity: Murcko-distinct is not
    # chemotype-distinct, so the constraint is on fingerprint similarity.
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = {r.molecule_chembl_id: gen.GetFingerprint(mols[r.smiles])
           for r in best.itertuples()}
    chosen: list[str] = []
    for r in best.itertuples():
        cid = r.molecule_chembl_id
        if all(DataStructs.TanimotoSimilarity(fps[cid], fps[c]) <= MAX_PAIRWISE_TANIMOTO
               for c in chosen):
            chosen.append(cid)
    sel = best[best.molecule_chembl_id.isin(chosen)].copy()
    sel["pick"] = ["lead" if i < 10 else "backup" for i in range(len(sel))]

    args.out.mkdir(parents=True, exist_ok=True)
    cols = ["pick", "molecule_chembl_id", "p_activity", "n_indep_records", "n_indep_docs",
            "p_indep_std", "n_dropped_as_duplicate", "n_analogs", "family_spread",
            "nonscaffold_hac", "room_tier", "hac", "mw", "qed", "brenk", "scaffold", "smiles"]
    sel[cols].round({"p_activity": 2, "p_indep_std": 3, "family_spread": 2,
                     "mw": 1, "qed": 2}).to_csv(args.out / "shortlist.csv", index=False)
    leads = sel[sel.pick == "lead"].molecule_chembl_id.tolist()
    (args.out / "leads.txt").write_text("\n".join(leads) + "\n")

    if chosen:
        worst = max((DataStructs.TanimotoSimilarity(fps[a], fps[b]), a, b)
                    for a, b in itertools.combinations(leads, 2))
        print(f"max pairwise ECFP4 among the ten: {worst[0]:.2f} ({worst[1]} / {worst[2]})")
    print(sel[cols[:11]].head(16).round(2).to_string(index=False))
    print(f"\nwrote {args.out/'shortlist.csv'} and {args.out/'leads.txt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
