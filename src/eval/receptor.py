"""CDK2 receptor preparation and the redocking control.

The receptor is **PDB 1OIR at 1.91 A**, and the choice is not arbitrary: its
co-crystal ligand HDY is InChIKey-identical to evaluation lead CHEMBL102926
(measured pActivity 8.00, i.e. 10 nM). Verified 2026-11-27 by scanning all 539
CDK2 structures at <=2.5 A -- it is the only one of the ten leads with a solved
structure. See docs/03 open question 4.

That makes the redocking control far stronger than the generic version docs/04
specifies. Instead of "can Vina reproduce some crystal pose", the question is
"can Vina reproduce the experimental pose of a molecule from our own evaluation
set" -- i.e. validation on exactly the chemistry the oracle will be asked to
judge. If this fails, the oracle is not measuring binding and nothing
downstream of it means anything (docs/01 pre-registered controls).

Nothing here is on the reward path. Docking is offline evaluation only
(docs/01-design-decisions.md: minutes per complex against tens of thousands of
reward calls).
"""
from __future__ import annotations

import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[2]
PDB_ID = "1OIR"
LIGAND_CODE = "HDY"          # == evaluation lead CHEMBL102926
ASSETS = REPO / "src" / "eval" / "assets"


@dataclass
class Box:
    """Docking box, in Angstroms, centred on the crystal ligand."""
    center: tuple[float, float, float]
    size: tuple[float, float, float]

    def as_vina_kwargs(self) -> dict:
        """Keyword form for `Vina.compute_vina_maps`.

        Its signature is (center, box_size, spacing, force_even_voxels) -- a
        pair of 3-lists, NOT the center_x/size_x form the Vina command line
        uses. Checked against the installed vina==1.2.7 rather than assumed.
        """
        return {"center": list(self.center), "box_size": list(self.size)}


def fetch_pdb(pdb_id: str = PDB_ID, dest: Path | None = None) -> Path:
    """Return the cached asymmetric unit, downloading only if necessary.

    MUST be primed from a login node. The compute nodes have no outbound
    internet -- proven 2026-11-27, they fail with `No route to host` against
    the site proxy -- so a job that reaches for RCSB dies instantly. The structure never changes, so caching it under
    src/eval/assets/ is both correct and the only thing that works on a
    compute node.
    """
    dest = dest or (ASSETS / f"{pdb_id.lower()}.pdb")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    url = f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb"
    try:
        with urllib.request.urlopen(url, timeout=60) as r:
            dest.write_bytes(r.read())
    except Exception as e:
        raise RuntimeError(
            f"could not fetch {pdb_id} and no cached copy at {dest}.\n"
            f"Compute nodes have no internet: prime the cache from a LOGIN "
            f"node with\n"
            f"  python -c 'from src.eval.receptor import fetch_pdb; "
            f"fetch_pdb(\"{pdb_id}\")'\n"
            f"original error: {e}") from e
    return dest


def split_pdb(pdb: Path, ligand_code: str = LIGAND_CODE
              ) -> tuple[list[str], list[str]]:
    """Return (protein ATOM lines, ligand HETATM lines for `ligand_code`).

    Waters, ions and cryoprotectants are dropped with everything else that is
    not the protein or the named ligand. Altloc B+ atoms are dropped so each
    position appears once.

    Dropping the waters is a pre-registered choice, not an oversight, and two
    of 1OIR's waters really do bridge: HOH2050 sits 2.84 A from the crystal
    ligand and 2.60 A from the protein, HOH2025 at 3.33 / 2.73 A. Retaining
    bridging waters often helps docking accuracy, so the reason for dropping
    them is specific to this experiment:

    1. Only ONE of the ten evaluation leads has a crystal structure
       (CHEMBL102926 == HDY in 1OIR). The other nine are cross-docked into the
       same receptor. Keeping 1OIR's ligand-positioned waters would give that
       one lead a solvation shell shaped by its own bound pose while the other
       nine get a shell shaped by a molecule they are not -- an asymmetry
       across leads, in a comparison whose unit of analysis IS the lead.
    2. Worse, a water held in place by HDY's H-bond geometry rewards
       candidates shaped like HDY. Similarity to the lead is the exact axis
       this experiment manipulates, so that would make the oracle prefer
       molecules for being near the lead rather than for binding -- confounding
       the tight-floor arms with a scoring artefact.
    3. There is no accuracy deficit to repair: the redocking control reaches
       median core RMSD 0.24 A with the site empty, so nothing is being given
       up by leaving the waters out.
    """
    protein, ligand = [], []
    for line in pdb.read_text().splitlines():
        if line.startswith("ATOM"):
            if line[16] in (" ", "A"):
                protein.append(line)
        elif line.startswith("HETATM") and line[17:20].strip() == ligand_code:
            if line[16] in (" ", "A"):
                ligand.append(line)
    if not protein:
        raise ValueError(f"no protein ATOM records in {pdb}")
    if not ligand:
        raise ValueError(f"ligand {ligand_code!r} not found in {pdb}")
    return protein, ligand


def ligand_coords(ligand_lines: list[str], heavy_only: bool = True) -> np.ndarray:
    """Coordinates from PDB HETATM lines, in file order."""
    out = []
    for line in ligand_lines:
        elem = (line[76:78].strip() or line[12:16].strip()[:1]).upper()
        if heavy_only and elem == "H":
            continue
        out.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return np.asarray(out, dtype=float)


def box_from_ligand(ligand_lines: list[str], padding: float = 5.0,
                    min_size: float = 0.0) -> Box:
    """Box centred on the crystal ligand, padded for a decoration to grow into.

    `padding` is per side beyond the ligand's own extent. 5 A is the usual
    choice for a redocking control.

    `min_size` now defaults to 0, i.e. NO floor. It was 20 A, and that was the
    single largest cause of this control's poor top-pose RMSD. A 20 A floor
    inflated 1OIR's box from ~2,900 to 9,200 A^3, and in that volume Vina finds
    an off-site pocket that scores BETTER than the native pose -- so the search
    succeeds and the ranking fails. Measured on 1OIT, varying only the box:
    tight (1,978 A^3) gave a 1.10 A top pose; a 20 A floor (8,000 A^3) gave
    7.55 A; a 25 A cube (15,625 A^3) gave 7.66 A. Vina's own FAQ notes larger
    search spaces need more exhaustiveness.

    A floor may still be wanted when SCORING generated molecules, which are
    larger than the lead -- but then it should be set from the generated size
    distribution, not guessed, and the redocking control should not inherit it.
    """
    xyz = ligand_coords(ligand_lines)
    lo, hi = xyz.min(axis=0), xyz.max(axis=0)
    center = tuple(((lo + hi) / 2.0).round(3))
    size = tuple(np.maximum(hi - lo + 2 * padding, min_size).round(3))
    return Box(center=center, size=size)


# Atoms an alanine has. A residue whose side chain is unresolved beyond CB is
# geometrically indistinguishable from alanine, so relabelling it is honest and
# keeps its backbone.
_ALA_ATOMS = frozenset(("N", "CA", "C", "O", "CB", "OXT"))


def truncate_to_alanine(protein_lines: list[str], residues: set[int],
                        chain: str = "A") -> tuple[list[str], list[int]]:
    """Relabel residues whose side chain is modelled no further than CB as ALA.

    Why this exists rather than deleting them. meeko's templates reject any
    residue with missing side-chain heavy atoms -- in 1OIR that is seven
    residues (36, 37, 88, 96, 122, 150, 178), all truncated to backbone + CB.
    `-x/--delete_bad_res` removes them wholesale, and for six of the seven that
    is harmless: they sit 5.8 to 16.6 A OUTSIDE the docking box.

    Lys88 is the exception and the reason this function exists. All five of its
    modelled atoms (N, CA, C, O, CB) lie INSIDE the box, 1.04 A in, and it is
    adjacent to Lys89 whose NZ makes the ligand's only tail polar contact.
    Deleting it punches a hole in the receptor inside the search volume that a
    docked ligand can then occupy, and introduces a chain break. Relabelling to
    ALA keeps every atom, satisfies the template, and is exactly what the
    crystallographic model supports -- the side chain beyond CB was never
    observed. Report it as "residues with side chains unresolved beyond CB were
    modelled as alanine", which is ordinary practice.

    Returns (rewritten lines, residues actually relabelled).
    """
    by_res: dict[int, list[str]] = {}
    for line in protein_lines:
        if line[21] != chain:
            continue
        by_res.setdefault(int(line[22:26]), []).append(line)

    relabelled = []
    for rn in sorted(residues):
        lines = by_res.get(rn, [])
        if not lines:
            continue
        names = {ln[12:16].strip() for ln in lines}
        if names and names <= _ALA_ATOMS:
            relabelled.append(rn)

    if not relabelled:
        return list(protein_lines), []

    targets = set(relabelled)
    out = []
    for line in protein_lines:
        if line[21] == chain and int(line[22:26]) in targets:
            line = line[:17] + "ALA" + line[20:]
        out.append(line)
    return out, relabelled


def write_receptor_pdb(protein_lines: list[str], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(protein_lines) + "\nEND\n")
    return dest


def write_ligand_pdb(ligand_lines: list[str], dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text("\n".join(ligand_lines) + "\nEND\n")
    return dest


def symmetry_corrected_rmsd(ref: Chem.Mol, probe: Chem.Mol) -> float:
    """Heavy-atom RMSD, minimised over the molecule's own symmetry.

    Plain atom-order RMSD is wrong for a redocking control: a phenyl ring
    flipped 180 degrees is the same pose, and naive matching would score it as
    a failure. RDKit's GetBestRMS enumerates substructure matches, which is the
    standard definition used when people quote "redocking RMSD".
    """
    from rdkit.Chem import rdMolAlign
    r = Chem.RemoveHs(Chem.Mol(ref))
    p = Chem.RemoveHs(Chem.Mol(probe))
    return float(rdMolAlign.GetBestRMS(p, r))


def have(cmd: str) -> bool:
    return subprocess.run(["bash", "-lc", f"command -v {cmd}"],
                          capture_output=True).returncode == 0
