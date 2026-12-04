"""Minimal, explicit protonation at physiological pH for docking.

Why this exists. The 1OIR redocking control came back at 2.65 A on the
top-scored pose and 1.99 A on the best of 20 -- Vina finding the crystal pose
but not ranking it first. The most common cause of exactly that near-miss is a
wrong ligand charge state: a neutral amine makes none of the electrostatic
contacts a protonated one does, so the scoring function ranks the wrong pose.
1OIR's ligand HDY carries a dimethylamino group on an alkyl chain (pKa ~9.5),
which is protonated at pH 7.4 and almost certainly cationic in the crystal.

Why it is hand-rolled rather than dimorphite-dl or a pKa predictor. Those are
better in general and are another dependency with another opinion; here only
two transformations matter for CDK2 ligand chemistry, both are unambiguous at
pH 7.4, and writing them out means the rule applied to every molecule is
inspectable rather than delegated. A new dependency here would have to be
justified, and writing the rules out avoids needing one.

Rules, applied once:
  protonate   aliphatic amines (sp3 N whose neighbours are all sp3 C or H)
  deprotonate carboxylic acids
Deliberately NOT touched: anilines and other N bonded to aromatic carbon
(pKa ~4-5, neutral at 7.4), amides and sulfonamides (not basic), aromatic ring
nitrogens such as pyrimidine or imidazole (pKa ~1-7, and getting these wrong
would be worse than leaving them), tetrazoles and phenols.
"""
from __future__ import annotations

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

_ACID = Chem.MolFromSmarts("[CX3](=O)[OX2H1]")


def _is_aliphatic_amine(atom: Chem.Atom) -> bool:
    """sp3 nitrogen, neutral, whose heavy neighbours are all sp3 carbon.

    Excludes amides and sulfonamides (a neighbour C or S bearing a double bond
    to O/N/S), anything bonded to an aromatic atom, and N-N / N-O.
    """
    if atom.GetSymbol() != "N" or atom.GetFormalCharge() != 0:
        return False
    if atom.GetHybridization() != Chem.HybridizationType.SP3:
        return False
    if atom.GetIsAromatic() or atom.GetTotalNumHs() + atom.GetDegree() > 4:
        return False
    for nb in atom.GetNeighbors():
        if nb.GetSymbol() == "H":
            continue
        if nb.GetIsAromatic() or nb.GetSymbol() != "C":
            return False
        if nb.GetHybridization() != Chem.HybridizationType.SP3:
            return False
        # amide / thioamide / amidine: neighbour carbon double-bonded to O/N/S
        for b in nb.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                other = b.GetOtherAtom(nb)
                if other.GetSymbol() in ("O", "N", "S"):
                    return False
    return True


def protonate_for_ph74(smiles: str) -> tuple[str, dict]:
    """Return (SMILES at pH 7.4, what changed).

    The report is returned rather than logged so the caller can record it
    alongside the docking result: a charge state applied silently is a charge
    state nobody can check later.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable SMILES {smiles!r}")

    changes = {"amines_protonated": 0, "acids_deprotonated": 0}

    rw = Chem.RWMol(mol)
    for atom in rw.GetAtoms():
        if _is_aliphatic_amine(atom):
            atom.SetFormalCharge(+1)
            atom.SetNumExplicitHs(atom.GetTotalNumHs() + 1)
            atom.SetNoImplicit(True)
            changes["amines_protonated"] += 1

    for match in rw.GetSubstructMatches(_ACID):
        o = rw.GetAtomWithIdx(match[2])
        if o.GetFormalCharge() == 0 and o.GetTotalNumHs() == 1:
            o.SetFormalCharge(-1)
            o.SetNumExplicitHs(0)
            o.SetNoImplicit(True)
            changes["acids_deprotonated"] += 1

    out = rw.GetMol()
    Chem.SanitizeMol(out)
    changes["net_charge"] = Chem.GetFormalCharge(out)
    changes["smiles_in"] = Chem.MolToSmiles(mol)
    changes["smiles_out"] = Chem.MolToSmiles(out)
    changes["changed"] = changes["smiles_in"] != changes["smiles_out"]
    return changes["smiles_out"], changes
