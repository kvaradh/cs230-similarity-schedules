"""Reusable AutoDock Vina docking against a prepared CDK2 receptor.

Factored out of scripts/redock_control.py so that the redocking control and
the scorer-validation gate dock through exactly the same code path. If they
did not, the control would validate a setup the gate does not use, which is
the one thing a control must not do.

The receptor PDBQT and the Vina affinity maps are built ONCE per box and
reused across ligands. Map computation dominates a single-ligand run, so for
a 40-molecule gate this is the difference between minutes and an hour. The
maps depend only on the receptor and the box, never on the ligand, so reusing
them changes no result -- verified by docking the same ligand through a fresh
Docker and a reused one and comparing scores.

Box policy. One box is used for ALL evaluation docking: the gate, and later
the generated candidates. It is defined from the crystal ligand's extent plus
`padding` per side. The redocking control is run AT THAT SAME PADDING, so the
setup is validated at the box actually used rather than at a flattering one.
A too-large box lets Vina find off-site pockets that outscore the true pose; a
too-small box cannot hold a decorated candidate larger than the lead. See
scripts/redock_control.py and the grid in docs/04.
"""
from __future__ import annotations

import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

REPO = Path(__file__).resolve().parents[2]

# 1OIR residues whose side chains are incomplete in the crystal and which
# meeko's templates therefore reject. They are relabelled ALA (all are
# backbone+CB only, so they are legitimately alanines) rather than deleted:
# Lys88's atoms sit 1.04 A INSIDE the docking box, next to Lys89 which
# contacts the ligand, so deleting them would quietly change the pocket.
DEFAULT_TRUNCATE = frozenset({36, 37, 88, 96, 122, 150, 178})


@dataclass
class DockResult:
    smiles: str
    smiles_docked: str
    top_score: float | None
    all_scores: list[float] = field(default_factory=list)
    poses_pdbqt: Path | None = None
    error: str | None = None
    protonation: dict = field(default_factory=dict)


class Docker:
    """A prepared receptor plus precomputed maps, ready to dock many ligands."""

    def __init__(self, workdir: Path, padding: float = 5.0, seed: int = 42,
                 exhaustiveness: int = 8, n_poses: int = 20,
                 protonate: bool = True,
                 truncate_residues: frozenset[int] = DEFAULT_TRUNCATE):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.padding = padding
        self.seed = seed
        self.exhaustiveness = exhaustiveness
        self.n_poses = n_poses
        self.protonate = protonate
        self.truncate_residues = set(truncate_residues)
        self._v = None
        self.box = None
        self.relabelled: list[int] = []

    # -- setup ----------------------------------------------------------
    def prepare(self) -> "Docker":
        from vina import Vina

        from src.eval.receptor import (box_from_ligand, fetch_pdb, split_pdb,
                                       truncate_to_alanine,
                                       write_receptor_pdb)

        pdb = fetch_pdb()
        protein, ligand = split_pdb(pdb)
        self.box = box_from_ligand(ligand, padding=self.padding)
        # Returns (lines, relabelled) -- unpack it. Capturing the tuple
        # made write_receptor_pdb fail with "expected str instance, list
        # found", and the sbatch's trailing echo reset $? so Slurm still
        # reported COMPLETED 0:0.
        protein, self.relabelled = truncate_to_alanine(
            protein, self.truncate_residues)

        rec_pdb = write_receptor_pdb(protein, self.workdir / "receptor.pdb")
        rec_pdbqt = self.workdir / "receptor.pdbqt"
        if not rec_pdbqt.exists():
            r = subprocess.run(
                ["mk_prepare_receptor.py", "--read_pdb", str(rec_pdb),
                 "-o", str(rec_pdbqt.with_suffix("")), "-p",
                 "--box_center", *[str(c) for c in self.box.center],
                 "--box_size", *[str(s) for s in self.box.size]],
                capture_output=True, text=True)
            if r.returncode != 0 or not rec_pdbqt.exists():
                raise RuntimeError("mk_prepare_receptor.py failed: "
                                   + (r.stderr or r.stdout).strip()[:400])

        v = Vina(sf_name="vina", seed=self.seed, verbosity=0)
        # Vina treats seed 0 as "pick a random one", and a wrong seed fails
        # silently -- same failure class as the tokenizer [SEP] bug.
        eff = v._vina.seed()
        if eff != self.seed:
            raise RuntimeError(f"Vina seed is {eff}, not {self.seed}")
        v.set_receptor(str(rec_pdbqt))
        v.compute_vina_maps(**self.box.as_vina_kwargs())
        self._v = v
        return self

    # -- docking --------------------------------------------------------
    def dock(self, smiles: str, keep_poses: Path | None = None) -> DockResult:
        if self._v is None:
            raise RuntimeError("call prepare() first")
        from meeko import MoleculePreparation, PDBQTWriterLegacy

        prot: dict = {}
        smi_dock = smiles
        if self.protonate:
            from src.eval.protonate import protonate_for_ph74
            try:
                smi_dock, prot = protonate_for_ph74(smiles)
            except Exception as e:
                return DockResult(smiles, smiles, None,
                                  error=f"protonation failed: {e}")

        m = Chem.MolFromSmiles(smi_dock)
        if m is None:
            return DockResult(smiles, smi_dock, None, error="unparseable")
        m = Chem.AddHs(m)
        # Conformer seed is tied to the docking seed so a rerun reproduces.
        if AllChem.EmbedMolecule(m, randomSeed=self.seed) != 0:
            return DockResult(smiles, smi_dock, None, error="embed failed")
        try:
            AllChem.MMFFOptimizeMolecule(m)
        except Exception:
            pass  # a molecule MMFF cannot type still docks fine

        try:
            setups = MoleculePreparation().prepare(m)
            pdbqt_str, ok, err = PDBQTWriterLegacy.write_string(setups[0])
            if not ok:
                return DockResult(smiles, smi_dock, None,
                                  error=f"meeko: {err}")
        except Exception as e:
            return DockResult(smiles, smi_dock, None, error=f"meeko: {e}")

        try:
            self._v.set_ligand_from_string(pdbqt_str)
            self._v.dock(exhaustiveness=self.exhaustiveness,
                         n_poses=self.n_poses)
            # energy_range defaults to 3.0 and silently drops poses beyond it.
            energies = self._v.energies(n_poses=self.n_poses,
                                        energy_range=99.0)
        except Exception as e:
            return DockResult(smiles, smi_dock, None, error=f"vina: {e}")

        scores = [float(e[0]) for e in energies]
        dest = None
        if keep_poses is not None:
            dest = Path(keep_poses)
            self._v.write_poses(str(dest), n_poses=self.n_poses,
                                energy_range=99.0, overwrite=True)
        return DockResult(smiles, smi_dock, scores[0] if scores else None,
                          scores, dest, None, prot)


def box_volume(box) -> float:
    return float(box.size[0] * box.size[1] * box.size[2])
