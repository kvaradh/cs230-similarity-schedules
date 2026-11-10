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

import numpy as np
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
    """Map Bemis-Murcko scaffold SMILES -> row indices.

    Two cases need their own keys rather than being lumped together:
    unparseable SMILES (no scaffold can be computed) and acyclic molecules, for
    which RDKit returns the empty string. Lumping every acyclic compound into a
    single '' group would hand them all to whichever split that group lands in
    and distort the fractions. They share no scaffold, so they get one group
    each.
    """
    groups: dict[str, list[int]] = defaultdict(list)
    n_acyclic = 0
    n_unparsed = 0
    for idx, smi in enumerate(smiles_list):
        scaf = murcko_scaffold(smi)
        if scaf is None:
            key = f"__unparsed_{idx}"
            n_unparsed += 1
        elif scaf == "":
            key = f"__acyclic_{idx}"
            n_acyclic += 1
        else:
            key = scaf
        groups[key].append(idx)
    if n_acyclic or n_unparsed:
        print(
            f"  note: {n_acyclic} acyclic (no Murcko scaffold), "
            f"{n_unparsed} unparseable; each treated as its own scaffold"
        )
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
    # Reuse the grouping keys instead of recomputing, so the reported scaffold
    # column and the groups the assignment was built from cannot disagree.
    scaffold_of = [""] * n
    for key, idxs in groups.items():
        for i in idxs:
            scaffold_of[i] = key
    out["scaffold"] = scaffold_of
    out["split"] = assignment

    print(f"  scaffold groups: {len(groups)}")
    for b in ("train", "val", "test"):
        sub = out[out["split"] == b]
        print(
            f"  {b:<6s} {len(sub):>6d} compounds ({len(sub) / n:5.1%})  "
            f"{sub['scaffold'].nunique():>5d} scaffolds"
        )

    # Check every pair, not just train/test: a val set sharing scaffolds with
    # train would make early stopping optimistic, which is how an over-confident
    # surrogate gets shipped into the reward.
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = set(out.loc[out.split == a, "scaffold"]) & set(
            out.loc[out.split == b, "scaffold"]
        )
        if overlap:
            raise RuntimeError(
                f"scaffold leakage between {a} and {b}: {len(overlap)} shared scaffolds"
            )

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


def hold_out_near_leads(
    df: pd.DataFrame,
    lead_ids: list[str],
    n_per_lead: int = 3,
    smiles_col: str = "smiles",
) -> pd.DataFrame:
    """Hold out a few family analogs per lead as a 'near_lead' test set.

    The scaffold-disjoint test split measures error on unfamiliar chemistry.
    That is the right number to report for generalization, but it is the wrong
    number for the reward: the policy operates in a lead's own series, where the
    surrogate is interpolating within a family it has seen. Those two regimes
    have to be measured separately, so a handful of analogs per lead are held
    out alongside the leads themselves (docs/03 item 1).

    Analogs are chosen to span the family's activity range rather than to be the
    most reliable ones. A near-lead set clustered at one potency would not
    characterize the reward surface the policy actually moves along.

    This deliberately does NOT hold out the whole family: the holdout decision
    is individual, so the remaining analogs stay in train and the surrogate is
    expected to know the chemotype.
    """
    if not lead_ids or n_per_lead <= 0:
        return df
    out = df.copy()
    if "scaffold" not in out.columns:
        raise ValueError("hold_out_near_leads must run after scaffold_split")

    chosen: list[str] = []
    for lead in lead_ids:
        row = out[out["molecule_chembl_id"] == lead]
        if row.empty:
            continue
        scaffold = row.iloc[0]["scaffold"]
        # Only compounds still available for training may be reassigned: never
        # take from val or test, which would quietly shrink the held-out sets.
        family = out[
            (out["scaffold"] == scaffold)
            & (out["molecule_chembl_id"] != lead)
            & (out["split"] == "train")
        ].sort_values(["p_activity", "molecule_chembl_id"])
        if family.empty:
            print(f"  note: {lead} has no train-split analogs to hold out")
            continue
        k = min(n_per_lead, len(family))
        # Evenly spaced across the sorted activity range: lowest, middle(s),
        # highest. Deterministic, and no seed is involved.
        idx = np.linspace(0, len(family) - 1, k).round().astype(int)
        chosen.extend(family.iloc[sorted(set(idx))]["molecule_chembl_id"].tolist())

    mask = out["molecule_chembl_id"].isin(chosen)
    out.loc[mask, "split"] = "near_lead"
    n_leads_covered = sum(
        1 for lead in lead_ids
        if not out[(out.molecule_chembl_id == lead)].empty
        and (out[(out.split == "near_lead")
                 & (out.scaffold == out.loc[out.molecule_chembl_id == lead,
                                            "scaffold"].iloc[0])].shape[0] > 0)
    )
    print(f"  held out {int(mask.sum())} near-lead analogs across "
          f"{n_leads_covered} leads")
    return out
