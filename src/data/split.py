"""Bemis-Murcko scaffold-disjoint splitting.

A random split would let close analogs of a training compound appear in the test
set, which flatters the model and hides exactly the failure mode this project is
about: a policy exploiting the surrogate off its training distribution. Scaffold
splitting puts whole chemical series on one side of the line, so test error
measures generalization to unfamiliar chemistry.

Scaffold sets are assigned largest-first, which is the standard deterministic
construction (as in MoleculeNet / Chemprop) and keeps big series in train.
"""
from __future__ import annotations

from collections import defaultdict

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=include_chirality
        )
    except Exception:
        return None


def scaffold_groups(smiles_list: list[str]) -> dict[str, list[int]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for idx, smi in enumerate(smiles_list):
        scaf = murcko_scaffold(smi)
        groups[scaf if scaf is not None else f"__unparsed_{idx}"].append(idx)
    return dict(groups)


def scaffold_split(
    df: pd.DataFrame,
    smiles_col: str = "smiles",
    frac_train: float = 0.8,
    frac_val: float = 0.1,
    frac_test: float = 0.1,
) -> pd.DataFrame:
    """Add a 'split' column. No scaffold appears in more than one split."""
    total = frac_train + frac_val + frac_test
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f"split fractions must sum to 1, got {total}")

    groups = scaffold_groups(df[smiles_col].tolist())
    # Largest scaffold sets first: deterministic, and keeps big series in train.
    ordered = sorted(groups.values(), key=lambda idxs: (-len(idxs), idxs[0]))

    n = len(df)
    n_train, n_val = int(frac_train * n), int(frac_val * n)

    assignment = [""] * n
    counts = {"train": 0, "val": 0, "test": 0}
    for idxs in ordered:
        if counts["train"] + len(idxs) <= n_train:
            bucket = "train"
        elif counts["val"] + len(idxs) <= n_val:
            bucket = "val"
        else:
            bucket = "test"
        for i in idxs:
            assignment[i] = bucket
        counts[bucket] += len(idxs)

    out = df.copy()
    out["scaffold"] = [murcko_scaffold(s) for s in out[smiles_col]]
    out["split"] = assignment

    print(f"  scaffold groups: {len(groups)}")
    for b in ("train", "val", "test"):
        sub = out[out["split"] == b]
        print(
            f"  {b:<6s} {len(sub):>6d} compounds  "
            f"{sub['scaffold'].nunique():>5d} scaffolds"
        )

    overlap = (
        set(out.loc[out.split == "train", "scaffold"])
        & set(out.loc[out.split == "test", "scaffold"])
    )
    assert not overlap, f"scaffold leakage between train and test: {len(overlap)}"

    return out


def hold_out_leads(df: pd.DataFrame, lead_ids: list[str]) -> pd.DataFrame:
    """Mark evaluation leads so they are excluded from surrogate training.

    The leads are what the policy will optimize. If the surrogate trained on
    them, its predictions near those leads would be memorization and the whole
    evaluation would be compromised.
    """
    if not lead_ids:
        return df
    out = df.copy()
    mask = out["molecule_chembl_id"].isin(lead_ids)
    out.loc[mask, "split"] = "eval_lead"
    print(f"  held out {int(mask.sum())} evaluation leads from surrogate training")
    missing = set(lead_ids) - set(out["molecule_chembl_id"])
    if missing:
        print(f"  WARNING: {len(missing)} requested lead ids not found: {sorted(missing)[:5]}")
    return out
