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
    """Salt stripping and charge neutralization. NOT tautomer canonicalization.

    Tautomer canonicalization was removed on 2026-11-27, and the reason is
    measured rather than stylistic. RDKit's tautomer scorer prefers an aromatic
    hydroxy-heteroarene over the corresponding lactam:

        ScoreTautomer(oxindole   O=C1Nc2ccccc2C1)      = 255
        ScoreTautomer(indoxyl    Oc1c[nH]c2ccccc12)    = 350

    so `Canonicalize` rewrote every 3-substituted oxindole as a 3-hydroxyindole
    plus an exocyclic imine, and every hydroxamic acid as an imidic acid. On the
    4,019 unique raw CHEMBL301 SMILES it destroyed an amide or lactam in **247
    molecules -- 11.6% of every amide-bearing compound, 6.15% of the dataset**:

        O=C1Nc2ccccc2C1                     ->  Oc1cc2ccccc2[nH]1
        O=C(/C=C/c1ccc(Cl)o1)NO             ->  ON=C(O)/C=C/c1ccc(Cl)o1

    Oxindoles and indirubins are a canonical CDK2 chemotype (SU9516), so this
    landed on the target's own chemistry, and the surrogate is a reward model --
    it would have been learning structure-activity relationships for molecules
    that were not the molecules measured.

    What the step bought: **3 compounds merged, out of 4,019.** InChIKey is
    itself tautomer-normalizing, so the dedup key barely moves without it.
    3 merges against 247 rewrites is not a trade worth making.

    It also defeated the electrophile gate it feeds: compounds matching
    `michael_acceptor` as drawn matched nothing after canonicalization, because
    the enone had been aromatized away.

    `tautomerRemoveSp3Stereo = False` is kept on the parameters even though no
    enumerator is constructed here now: `Cleanup` reads the same
    CleanupParameters, and the flag's original justification stands -- RDKit's
    default strips defined sp3 stereocentres near a tautomeric system, which on
    this dataset flattened 105 of 611 stereo-bearing compounds and
    median-aggregated enantiomers onto one InChIKey.
    """
    params = rdMolStandardize.CleanupParameters()
    params.tautomerRemoveSp3Stereo = False
    remover = rdMolStandardize.LargestFragmentChooser()
    uncharger = rdMolStandardize.Uncharger()
    return remover, uncharger


def standardize_smiles(smiles: str, tools=None) -> tuple[str | None, str | None]:
    """Return (canonical SMILES, InChIKey), or (None, None) on any failure."""
    if not isinstance(smiles, str) or not smiles:
        return None, None
    remover, uncharger = tools or _build_standardizer()

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None, None
    try:
        # Cleanup() runs normalization (e.g. pentavalent-N nitro groups rewritten
        # to the charge-separated form), reionization and stereo perception. The
        # draft skipped it, so functional groups drawn differently in different
        # papers stayed different molecules downstream.
        mol = rdMolStandardize.Cleanup(mol)
        mol = remover.choose(mol)
        mol = uncharger.uncharge(mol)
        # NO enumerator.Canonicalize(mol) here -- see _build_standardizer.
        Chem.SanitizeMol(mol)
    except Exception:
        return None, None

    if mol is None or mol.GetNumAtoms() == 0:
        return None, None

    try:
        key = inchi.MolToInchiKey(mol)
    except Exception:
        key = None
    std = Chem.MolToSmiles(mol)
    # RDKit signals InChI failure with an empty string, not an exception, and an
    # empty key would survive a .notna() filter and collide with every other
    # failure in the groupby.
    if not std or not key:
        return None, None
    return std, key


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

    required = {
        "standard_type",
        "standard_units",
        "standard_relation",
        "standard_value",
        "canonical_smiles",
        "molecule_chembl_id",
        "assay_chembl_id",
        "data_validity_comment",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{raw_csv} is missing required columns: {sorted(missing)}")

    df = df[df["standard_type"] == endpoint].copy()
    counts.record(f"standard_type == {endpoint}", len(df))
    if df.empty:
        raise ValueError(
            f"no rows with standard_type == {endpoint!r} in {raw_csv}; "
            "was this endpoint in the fetch config?"
        )

    df = df[df["standard_units"] == "nM"].copy()
    counts.record("units == nM", len(df))

    df = df[df["standard_relation"] == "="].copy()
    counts.record("relation == '=' (drop censored)", len(df))

    # ChEMBL returns standard_value as a string in JSON; coerce before the
    # range filter so non-numeric text becomes NaN rather than comparing wrong.
    df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
    df = df[df["standard_value"].notna()].copy()
    counts.record("numeric value present", len(df))

    df = df[(df["standard_value"] > MIN_NM) & (df["standard_value"] < MAX_NM)].copy()
    counts.record("value in plausible range", len(df))

    if drop_flagged:
        df = df[df["data_validity_comment"].isna()].copy()
        counts.record("no data_validity_comment", len(df))

    df = df[df["canonical_smiles"].notna()].copy()
    counts.record("SMILES present", len(df))

    # Standardize once per unique input SMILES rather than once per row: the
    # tautomer enumerator is the slowest step here and the raw table repeats the
    # same compound across assays.
    tools = _build_standardizer()
    uniq = df["canonical_smiles"].unique()
    cache = {s: standardize_smiles(s, tools) for s in uniq}
    df = df.assign(
        std_smiles=df["canonical_smiles"].map(lambda s: cache[s][0]),
        inchikey=df["canonical_smiles"].map(lambda s: cache[s][1]),
    )
    df = df[df["std_smiles"].notna() & df["inchikey"].notna()].copy()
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
            # Replicates from one paper are not independent evidence. n_documents
            # distinguishes "measured three times by three groups" from "one
            # experiment deposited three times", and n_potential_duplicate
            # carries ChEMBL's own flag for the latter.
            n_documents=("document_chembl_id", "nunique"),
            n_potential_duplicate=("potential_duplicate", "sum"),
        )
        .reset_index()
    )
    # p_activity_std stays NaN where n_measurements == 1. It previously filled
    # 0.0, which made a single unreplicated record look like perfect agreement
    # and let singletons pass any std-based reliability filter. NaN is the
    # honest value: the spread is undefined, not zero. Any std filter must
    # therefore require n_measurements >= 2 explicitly rather than relying on
    # the comparison, since NaN comparisons are False and would silently drop
    # or keep rows depending on the direction of the test.
    grouped["endpoint"] = endpoint
    counts.record("unique compounds (median aggregated)", len(grouped))

    return grouped, counts.to_frame()


def run(raw_csv: Path, cfg: dict) -> dict[str, tuple[pd.DataFrame, pd.DataFrame]]:
    """Curate every configured endpoint separately.

    IC50 and Ki are never pooled (docs/00), so each endpoint gets its own
    curated table, its own stage counts and its own split downstream. Writing is
    the caller's job, so that every artifact lands in one results/<run_id>/.
    """
    return {
        endpoint: curate(raw_csv, endpoint, drop_flagged=True)
        for endpoint in cfg["endpoints"]
    }
