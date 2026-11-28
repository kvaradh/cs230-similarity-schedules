"""Reading docked poses back out of PDBQT.

Vina writes poses as PDBQT, which carries AutoDock atom types and no bond
orders. RDKit will not infer a chemically correct molecule from that on its
own, so poses are reconstructed by assigning the known template's bond orders
onto the docked coordinates. Without this the RMSD comparison would be against
a molecule with the wrong graph, and a symmetry-corrected RMSD needs the graph
to be right.
"""
from __future__ import annotations

from pathlib import Path

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def split_pdbqt_models(pdbqt: Path) -> list[str]:
    """Split a multi-MODEL PDBQT into per-pose blocks of ATOM/HETATM lines."""
    models, cur = [], []
    for line in Path(pdbqt).read_text().splitlines():
        if line.startswith("MODEL"):
            cur = []
        elif line.startswith("ENDMDL"):
            if cur:
                models.append("\n".join(cur))
            cur = []
        elif line.startswith(("ATOM", "HETATM")):
            # Drop hydrogens here, in the text, rather than relying on
            # MolFromPDBBlock(removeHs=True) -- which does NOT strip them when
            # sanitize=False. Leaving them in breaks parsing for a protonated
            # ligand: meeko writes the polar H on a cationic amine, RDKit reads
            # a 4-valent neutral N under sanitize=False, and
            # AssignBondOrdersFromTemplate dies with "Explicit valence for atom
            # N, 4, is greater than permitted". Measured on 1OIR: 34 atoms
            # (23 C, 6 N, 2 O, 3 H) against a 31-heavy-atom template.
            #
            # Hydrogen is identified from the atom-name field: in a drug-like
            # ligand any name beginning with H is hydrogen, and PDBQT writes
            # polar H as H/HD.
            name = line[12:16].strip()
            if name[:1].upper() == "H":
                continue
            # PDBQT columns match PDB for 1-54; the trailing AutoDock type and
            # partial charge are what RDKit chokes on, so truncate.
            cur.append(line[:54])
    if cur:
        models.append("\n".join(cur))
    return models


def pdbqt_poses_to_mols(pdbqt: Path, template_smiles: str) -> list[Chem.Mol]:
    """Each pose as an RDKit Mol with the template's bond orders applied."""
    template = Chem.MolFromSmiles(template_smiles)
    if template is None:
        raise ValueError(f"unparseable template SMILES {template_smiles!r}")
    template = Chem.RemoveHs(template)

    out = []
    for block in split_pdbqt_models(pdbqt):
        m = Chem.MolFromPDBBlock(block + "\nEND\n", removeHs=True,
                                 sanitize=False)
        if m is None:
            continue
        try:
            from rdkit.Chem import AllChem
            m = AllChem.AssignBondOrdersFromTemplate(template, m)
        except Exception:
            # Fall back to the raw geometry: a symmetry-corrected RMSD against
            # a graph-mismatched molecule is meaningless, so skip rather than
            # report a number that looks fine and is not.
            continue
        out.append(m)
    return out
