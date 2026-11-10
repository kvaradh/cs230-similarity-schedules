"""Curate raw ChEMBL activity records into a modelling-ready table.

Design notes that matter for this project:

* IC50 and Ki are NEVER pooled. They are different measurements (IC50 depends on
  assay conditions such as substrate concentration; Ki is closer to a
  thermodynamic constant) and pooling them injects label noise.
* Only exact-value relations ('=') are kept. Censored records ('>', '<') cannot
  be turned into a regression target without inventing information.
* Deduplication is by InChIKey with median aggregation, so one compound measured
  many times contributes one label rather than dominating the loss.
* Every filtering stage reports how many rows it removed. Those counts go
  straight into the milestone's Dataset section.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")

# Above this the value is almost certainly a unit error or an inactive placeholder.
MAX_NM = 1e9
MIN_NM = 1e-4


@dataclass
class StageCounts:
    """Row counts after each curation stage, for the Dataset section."""

    stages: list[tuple[str, int]] = field(default_factory=list)

    def record(self, name: str, n: int) -> None:
        self.stages.append((name, n))
        print(f"  {name:<42s} {n:>7d}")

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame(self.stages, columns=["stage", "n_rows"])
        df["removed"] = df["n_rows"].shift(1) - df["n_rows"]
        return df


def _build_standardizer():
    """Salt stripping, charge neutralization, canonical tautomer."""
    remover = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    enumerator = rdMolStandardize.TautomerEnumerator()
    return remover, uncharger, enumerator


def standardize_smiles(smiles: str, tools=None) -> tuple[str | None, str | None]:
    """Return (canonical SMILES, InChIKey), or (None, None) if unparseable."""
    if not isinstance(smiles, str) or not smiles:
        return None, None
    remover, uncharger, enumerator = tools or _build_standardizer()

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        mol = remover.choose(mol)
        mol = uncharger.uncharge(mol)
        mol = enumerator.Canonicalize(mol)
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None

    try:
        key = inchi.MolToInchiKey(mol)
    except Exception:
        key = None
    return Chem.MolToSmiles(mol), key


def to_p_activity(value_nm: float) -> float:
    """nM -> pActivity (negative log10 molar). Larger is more potent."""
    return -np.log10(value_nm * 1e-9)


def curate(
    raw_csv: Path,
    endpoint: str,
    drop_flagged: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Curate one endpoint. Returns (curated frame, stage counts frame)."""
    counts = StageCounts()
    print(f"\nCurating endpoint: {endpoint}")

    df = pd.read_csv(raw_csv)
    counts.record("raw records", len(df))

    df = df[df["standard_type"] == endpoint]
    counts.record(f"standard_type == {endpoint}", len(df))

    df = df[df["standard_units"] == "nM"]
    counts.record("units == nM", len(df))

    df = df[df["standard_relation"] == "="]
    counts.record("relation == '=' (drop censored)", len(df))

    df = df[df["standard_value"].notna()]
    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"].notna()]
    counts.record("numeric value present", len(df))

    df = df[(df["standard_value"] > MIN_NM) & (df["standard_value"] < MAX_NM)]
    counts.record("value in plausible range", len(df))

    if drop_flagged:
        df = df[df["data_validity_comment"].isna()]
        counts.record("no data_validity_comment", len(df))

    df = df[df["canonical_smiles"].notna()]
    counts.record("SMILES present", len(df))

    tools = _build_standardizer()
    std = df["canonical_smiles"].map(lambda s: standardize_smiles(s, tools))
    df = df.assign(
        std_smiles=[s for s, _ in std],
        inchikey=[k for _, k in std],
    )
    df = df[df["std_smiles"].notna() & df["inchikey"].notna()]
    counts.record("standardized successfully", len(df))

    df["p_activity"] = df["standard_value"].map(to_p_activity)

    # One row per compound: median across replicate measurements, with the
    # spread retained so noisy compounds can be inspected later.
    grouped = (
        df.groupby("inchikey")
        .agg(
            smiles=("std_smiles", "first"),
            molecule_chembl_id=("molecule_chembl_id", "first"),
            p_activity=("p_activity", "median"),
            n_measurements=("p_activity", "size"),
            p_activity_std=("p_activity", "std"),
            n_assays=("assay_chembl_id", "nunique"),
        )
        .reset_index()
    )
    grouped["p_activity_std"] = grouped["p_activity_std"].fillna(0.0)
    grouped["endpoint"] = endpoint
    counts.record("unique compounds (median aggregated)", len(grouped))

    return grouped, counts.to_frame()
