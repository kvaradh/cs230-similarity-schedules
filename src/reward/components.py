"""The four reward components, each on its native scale.

Transformation to [0,1] and combination happen in compose.py. Keeping them
apart matters because the components are on wildly different native scales
(pActivity roughly 4-10, QED 0-1, SA 1-10) and weights only mean something
after the transform (docs/00 section 5).

The design fixes the component list at exactly four (docs/00-project-overview.md, section 5).
Nothing is added here --
an anti-target (CDK1) term in particular is deliberately excluded from the
reward and belongs in evaluation only.
"""
from __future__ import annotations

import os
import sys

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import FilterCatalog, QED, RDConfig, rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")

# RDKit ships the synthetic-accessibility scorer as a Contrib script rather
# than an importable module, so its directory has to go on the path. This is
# RDKit's own code, not a new dependency.
_SA_DIR = os.path.join(RDConfig.RDContribDir, "SA_Score")
if _SA_DIR not in sys.path:
    sys.path.append(_SA_DIR)
import sascorer  # noqa: E402

# includeChirality is left at its default of False, so this fingerprint cannot
# see stereochemistry: the Tanimoto of an enantiomer pair is exactly 1.0000.
# That is not a tuning choice to revisit casually -- it is the reason two cores
# shipped with inverted stereocentres and the similarity gate scored them at
# full credit (configs/cores.yaml). Anything relying on tanimoto_to_lead() as a
# chemistry check, rather than as a shape/topology constraint, is relying on
# something this does not provide.
_FPGEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def ecfp4(mol: Chem.Mol):
    return _FPGEN.GetFingerprint(mol)


def tanimoto_to_lead(mols: list[Chem.Mol], lead_smiles: str) -> np.ndarray:
    """ECFP4 Tanimoto to the starting lead -- the gate variable.

    This is the only component that is not weighted and combined. It is a hard
    condition applied on top: below the floor the reward collapses regardless
    of everything else.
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
    surrogate is never updated by anything the policy does (docs/00-project-overview.md, section 2).
    """
    from src.surrogate import dmpnn

    return dmpnn.predict_ensemble(members, smiles, accelerator=accelerator)


def _catalog(which):
    p = FilterCatalog.FilterCatalogParams()
    p.AddCatalog(which)
    return FilterCatalog.FilterCatalog(p)


# A targeted electrophile set, as an alternative to the whole Brenk catalog.
# Brenk closes the hole but rejects 16% of legitimate samples, because it also
# flags things that are merely unfashionable (long chains, nitro groups) rather
# than reactive. These SMARTS target the covalent-warhead chemistry that
# actually beat the sampled median.
_REACTIVE_SMARTS = {
    "michael_acceptor": "[CX3]=[CX3][CX3]=[OX1]",
    "acyl_halide": "[CX3](=[OX1])[F,Cl,Br,I]",
    "alkyl_halide": "[CX4][Cl,Br,I]",
    "epoxide": "[OX2r3]1[#6r3][#6r3]1",
    "aldehyde": "[CX3H1](=O)[#6]",
    "isocyanate": "[NX2]=[CX2]=[OX1]",
    "aziridine": "[NX3r3]1[#6r3][#6r3]1",
    # Added after the omission was challenged. Brenk flags CHEMBL211514 under
    # the label "cyanamide", but the group is actually an alpha-aminonitrile:
    # N-CH2-C#N, not N-C#N. Adding a literal cyanamide SMARTS would not have
    # matched it, so the lead would have survived a filter supposedly extended
    # to cover it. Both classes are listed; both are genuine reversible
    # covalent warheads (the alpha-aminonitrile is the warhead in the DPP-4
    # inhibitor series).
    #
    # Deliberately NOT a general nitrile match: aryl nitriles are common and
    # benign, and matching [CX2]#[NX1] would flag 9.7% of sampled molecules and
    # reject a second lead, CHEMBL5562769, for a perfectly ordinary nitrile.
    "cyanamide": "[NX3][CX2]#[NX1]",
    "alpha_aminonitrile": "[NX3][CX4][CX2]#[NX1]",
}
_REACTIVE_COMPILED = None


def _reactive_hits(mol):
    global _REACTIVE_COMPILED
    if _REACTIVE_COMPILED is None:
        _REACTIVE_COMPILED = [(n, Chem.MolFromSmarts(s))
                              for n, s in _REACTIVE_SMARTS.items()]
    return [n for n, q in _REACTIVE_COMPILED
            if q is not None and mol.HasSubstructMatch(q)]


_CATALOGS = {
    "pains": lambda: _catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.PAINS),
    "brenk": lambda: _catalog(FilterCatalog.FilterCatalogParams.FilterCatalogs.BRENK),
}
_CACHE: dict = {}


def structural_alerts(mols: list[Chem.Mol], catalogs: tuple[str, ...]):
    """Flag molecules matching the targeted reactive SMARTS and/or the PAINS and
    Brenk catalogs, per `alert_catalogs` in the config (committed: reactive only).

    This is a VALIDITY GATE, not a fifth reward component: it returns a boolean
    per molecule, to be applied the way the similarity floor is applied.
    The component list is fixed at four, and this does not add a
    weighted term or anything the policy can trade off against activity.

    It exists because the hackability check found the reward preferring Michael
    acceptors to its own sampled median: every weighted component independently
    rated them acceptable, so no reweighting could have caught them.
    """
    cats, use_reactive = [], False
    for name in catalogs:
        if name == "reactive":
            use_reactive = True
            continue
        if name not in _CACHE:
            _CACHE[name] = _CATALOGS[name]()
        cats.append(_CACHE[name])
    flagged, reasons = [], []
    for m in mols:
        hits = sorted({e.GetDescription() for c in cats for e in c.GetMatches(m)})
        if use_reactive:
            hits = sorted(set(hits) | set(_reactive_hits(m)))
        flagged.append(bool(hits))
        reasons.append("; ".join(hits[:3]))
    return np.array(flagged, dtype=bool), reasons
