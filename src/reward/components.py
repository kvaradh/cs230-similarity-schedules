"""The four reward components, each on its native scale.

Transformation to [0,1] and combination happen in compose.py. Keeping them
apart matters because the components are on wildly different native scales
(pActivity roughly 4-10, QED 0-1, SA 1-10) and weights only mean something
after the transform (docs/00 section 5).

CLAUDE.md fixes the component list at exactly four. Nothing is added here --
an anti-target (CDK1) term in particular is deliberately excluded from the
reward and belongs in evaluation only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, RDConfig, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# RDKit ships the synthetic-accessibility scorer as a Contrib script rather
# than an importable module, so its directory has to go on the path. This is
# RDKit's own code, not a new dependency.
_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path:
    sys.path.append(_SA_DIR)
import sascorer  # noqa: E402

_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def ecfp4(mol: Chem.Mol):
    return _FPGEN.GetFingerprint(mol)


def tanimoto_to_lead(mols: list[Chem.Mol], lead_smiles: str) -> np.ndarray:
    """ECFP4 Tanimoto to the starting lead -- the gate variable.

    This is the only component that is not weighted and combined. It is a hard
    condition applied on top: below the floor the reward collapses regardless
    of everything else (CLAUDE.md).
    """
    lead = Chem.MolFromSmiles(lead_smiles)
    if lead is None:
        raise ValueError(f"unparseable lead SMILES: {lead_smiles!r}")
    lead_fp = ecfp4(lead)
    return np.array(
        [DataStructs.TanimotoSimilarity(lead_fp, ecfp4(m)) for m in mols],
        dtype=float,
    )


def qed(mols: list[Chem.Mol]) -> np.ndarray:
    """Drug-likeness, natively already in [0,1]."""
    out = np.empty(len(mols))
    for i, m in enumerate(mols):
        try:
            out[i] = QED.qed(m)
        except Exception:
            out[i] = 0.0
    return out


def synthetic_accessibility(mols: list[Chem.Mol]) -> np.ndarray:
    """Raw SA score, 1 (easy) to 10 (hard). Inverted in compose.py."""
    out = np.empty(len(mols))
    for i, m in enumerate(mols):
        try:
            out[i] = sascorer.calculateScore(m)
        except Exception:
            out[i] = 10.0
    return out


def predicted_activity(
    members, smiles: list[str], accelerator: str = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    """Ensemble (mean, std) predicted pActivity from the frozen surrogate.

    Information flows one way: the policy generates, the surrogate scores. The
    surrogate is never updated by anything the policy does (CLAUDE.md).
    """
    from src.surrogate import dmpnn

    return dmpnn.predict_ensemble(members, smiles, accelerator=accelerator)
