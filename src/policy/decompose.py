"""Derive a fixed core with attachment points from a lead molecule.

This is the machinery behind open question 2, not an answer to it. It produces
cores at a requested size so the phase 3 probe can measure where the similarity
floor actually binds; which core is adopted per lead is a decision taken from
that evidence.

The core always contains the whole Bemis-Murcko ring system. Cutting into a
fused aromatic system would leave open valences inside a ring, which is not a
scaffold-decoration problem any generative model can be asked to solve. So the
Murcko scaffold is the floor on core size, and growth proceeds outward from it
along substituents, adding any ring encountered whole.
"""
from __future__ import annotations

from dataclasses import dataclass

from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")


@dataclass
class Core:
    smiles: str                 # core SMILES carrying '*' attachment points
    n_attachment_points: int
    core_hac: int               # heavy atoms excluding the dummies
    lead_hac: int
    label: str

    @property
    def side_hac(self) -> int:
        return self.lead_hac - self.core_hac

    @property
    def core_fraction(self) -> float:
        return self.core_hac / self.lead_hac


def _scaffold_atoms(mol: Chem.Mol) -> set[int]:
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    if scaffold is None or scaffold.GetNumHeavyAtoms() == 0:
        return set()
    match = mol.GetSubstructMatch(scaffold)
    if match:
        return set(match)
    # Fall back to every ring atom plus the linkers between rings. A Murcko
    # scaffold that will not match its own molecule happens when sanitization
    # alters the scaffold, and silently returning an empty set would make the
    # core collapse to a single atom.
    return {a.GetIdx() for a in mol.GetAtoms() if a.IsInRing()}


def _grow(mol: Chem.Mol, seed: set[int], target_hac: int) -> set[int]:
    """Grow the atom set outward from `seed` until it reaches target_hac."""
    atoms = set(seed)
    ring_info = [set(r) for r in mol.GetRingInfo().AtomRings()]
    while len(atoms) < target_hac:
        frontier = {
            nb.GetIdx()
            for idx in atoms
            for nb in mol.GetAtomWithIdx(idx).GetNeighbors()
            if nb.GetIdx() not in atoms
        }
        if not frontier:
            break
        # Deterministic: lowest index first, so a core is reproducible.
        pick = min(frontier)
        add = {pick}
        for ring in ring_info:          # never add half a ring
            if pick in ring:
                add |= ring
        atoms |= add
    return _close_multiple_bonds(mol, atoms, ring_info)


def _close_multiple_bonds(
    mol: Chem.Mol, atoms: set[int], ring_info: list[set[int]]
) -> set[int]:
    """Absorb anything attached by a bond that cannot be cut.

    An attachment point replaces a single bond. Cutting a double or triple bond
    and capping it with a single-bonded dummy changes the valence and yields a
    core that is not even a substructure of its own lead -- which is how a
    sulfoximine S(=N)(=O) first came back as S(*)(*). So the core keeps growing
    until every bond crossing its boundary is single.
    """
    changed = True
    while changed:
        changed = False
        for bond in mol.GetBonds():
            a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
            if (a in atoms) == (b in atoms):
                continue
            if bond.GetBondType() == Chem.BondType.SINGLE:
                continue
            outside = b if a in atoms else a
            add = {outside}
            for ring in ring_info:
                if outside in ring:
                    add |= ring
            atoms |= add
            changed = True
    return atoms


def core_from_atoms(mol: Chem.Mol, atoms: set[int], label: str) -> Core | None:
    """Build a core SMILES with '*' at every bond leaving the atom set."""
    rw = Chem.RWMol(mol)
    # Mark the boundary first: each bond from a kept atom to a dropped one
    # becomes an attachment point.
    dummies: list[tuple[int, int]] = []
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if (a in atoms) != (b in atoms):
            if bond.GetBondType() != Chem.BondType.SINGLE:
                # Caller should have closed these; refuse rather than emit a
                # core whose valences do not match the lead.
                return None
            dummies.append((a if a in atoms else b, bond.GetIdx()))
    for keep_idx, _ in dummies:
        d = rw.AddAtom(Chem.Atom(0))
        rw.AddBond(keep_idx, d, Chem.BondType.SINGLE)
    drop = sorted(
        (i for i in range(mol.GetNumAtoms()) if i not in atoms), reverse=True
    )
    for i in drop:
        rw.RemoveAtom(i)
    try:
        core = rw.GetMol()
        Chem.SanitizeMol(core)
        smi = Chem.MolToSmiles(core)
    except Exception:
        return None
    if not smi or Chem.MolFromSmiles(smi) is None:
        return None
    n_ap = sum(a.GetAtomicNum() == 0 for a in Chem.MolFromSmiles(smi).GetAtoms())
    return Core(
        smiles=smi,
        n_attachment_points=n_ap,
        core_hac=len(atoms),
        lead_hac=mol.GetNumHeavyAtoms(),
        label=label,
    )


def cores_for_lead(
    smiles: str, fractions: tuple[float, ...] = (0.45, 0.62, 0.78)
) -> list[Core]:
    """Three cores bracketing the regime where the floor was seen to bind.

    0.62 is where the smoke test put median ECFP4 Tanimoto at 0.45 on
    CHEMBL3655762; 0.45 and 0.78 bracket it on either side. Each target is
    clamped up to the Murcko scaffold, so a scaffold-dominated lead simply
    cannot be given a small core and its cores will coincide -- which is itself
    the finding, not a bug to paper over.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"unparseable lead SMILES: {smiles!r}")
    hac = mol.GetNumHeavyAtoms()
    seed = _scaffold_atoms(mol)
    if not seed:
        raise ValueError(f"no ring system to anchor a core: {smiles!r}")

    out: list[Core] = []
    seen: set[str] = set()
    for f in fractions:
        target = max(len(seed), int(round(f * hac)))
        atoms = _grow(mol, seed, target)
        core = core_from_atoms(mol, atoms, label=f"frac{f:.2f}")
        if core is None or core.smiles in seen:
            continue
        seen.add(core.smiles)
        out.append(core)
    return out


def verify(core: Core, lead_smiles: str) -> bool:
    """A core must be a substructure of its own lead, dummies as wildcards."""
    core_mol = Chem.MolFromSmiles(core.smiles)
    lead = Chem.MolFromSmiles(lead_smiles)
    if core_mol is None or lead is None:
        return False
    params = Chem.AdjustQueryParameters.NoAdjustments()
    params.makeDummiesQueries = True
    return lead.HasSubstructMatch(Chem.AdjustQueryProperties(core_mol, params))


def core_query(core_smiles: str):
    """Substructure query for a core, with its attachment points as wildcards."""
    m = Chem.MolFromSmiles(core_smiles)
    par = Chem.AdjustQueryParameters.NoAdjustments()
    par.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(m, par)
