#!/usr/bin/env python
"""docs/01's pre-registered oracle validation, applied to MM-GBSA.

    python scripts/mmgbsa_gate.py --padding 2.5 --run-id mmgbsa_gate_p2.5

The four committed runs, all with `--padding 2.5 --platform CPU
--max-iterations 500` in the separate conda environment docs/reproducing.md describes:

    mmgbsa_gate_p2.5            (defaults: Vina's top pose only)
    mmgbsa_multipose_p2.5       --n-rescore 10
    mmgbsa_restrained_p2.5      --n-rescore 10 --restrain 10
    mmgbsa_unrestrained_p2.5    --n-rescore 10 --restrain 0

The last three ran as job arrays with --shard/--n-shards (20, 40 and 40 tasks)
and were combined with --merge. OUTCOME: the scorer failed this gate in every
variant, and is a documented dead end (docs/01 change 8).

WHY A THIRD SCORER. Boltz-2 passed this gate (rho -0.4380, p 0.0047, n 40);
Vina failed it (+0.0702, p 0.667) while reproducing the crystal pose to 0.24 A
median core RMSD. Good poses with a useless score is the one situation
rescoring is for, and this script reuses Vina's poses rather than re-deriving
them. A physics-based second opinion is also the only way to repair the
agreement-conditioned confirmatory endpoint, which is currently compromised
because Vina is not a working scorer.

It matters that this is physics and not another trained model. vina_gate.py's
docstring makes the point for Vina and it applies here: the 40 gate molecules
are measured compounds, so they are in ChEMBL, so they are in Boltz-2's
training corpus, which makes Boltz's -0.44 an optimistic ceiling. MM-GBSA has
no training on these molecules, so whatever it scores here transfers to
generated molecules on the same terms.

THE METHOD: single-trajectory MM-GBSA, one minimised snapshot.

  dG = G_complex - G_receptor - G_ligand,  all three evaluated at the SAME
  (minimised complex) geometry.

Single-trajectory is not a shortcut, it is the variance argument. Minimising
the receptor separately would let a 300-residue protein relax differently for
each of 40 ligands, and its internal energy would move by hundreds of
kcal/mol between molecules -- swamping a binding signal worth a few. Evaluated
at one shared geometry, every protein-internal and ligand-internal term
appears in both the complex and its component and cancels exactly, leaving
interaction energy plus the solvation change. That is the quantity worth
ranking.

NO ENTROPY TERM, so the absolute numbers are not free energies and are not
comparable to experiment. Normal-mode or quasi-harmonic entropy costs more
than the rest of the calculation and is routinely omitted for *ranking*, which
is all this gate tests. The reported scalar is an interaction-plus-desolvation
energy in kcal/mol; more negative = better predicted binding, so a scorer that
works gives a NEGATIVE Spearman against pActivity, exactly as for Vina.

PRE-REGISTERED EXPECTATION, stated before the run. Retrospective MM-GBSA on
congeneric kinase series typically lands around rho -0.4 to -0.6, better than
docking and well short of FEP. The gate is the same one-sided, modest test the
other two scorers faced: rho significantly below 0 at alpha 0.05. The failure
mode to watch is not a weak rho but an uneven one -- AM1-BCC charge assignment
through antechamber fails on some structures, and a scorer that silently drops
molecules is how the first Boltz pass came to cover arms unevenly. Failures
are counted and reported, never skipped quietly.

Reads: the processed activity table and the receptor assets under
src/eval/assets/. Writes, into results/<run_id>/: mmgbsa_gate.csv (per-molecule
MM-GBSA dG, the Vina score on the same poses, heavy-atom count and any failure
reason, rewritten after every molecule) and summary.json (the run settings and
every correlation reported above), plus the docking and trajectory
intermediates under prep*/, poses*/ and mm*/. Under --n-shards those two become
mmgbsa_gate_NN.csv and summary_NN.json, and --merge collapses the shard CSVs
back into mmgbsa_gate.csv and summary.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402
from scipy import stats  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")

from src.eval.dock import Docker, box_volume  # noqa: E402
from src.eval.receptor import fetch_pdb as _fetch  # noqa: E402,F401
from src.eval.receptor import fetch_pdb, split_pdb, write_receptor_pdb  # noqa: E402

KCAL = 4.184  # kJ/mol per kcal/mol


def poses_from_pdbqt(pq: Path) -> Chem.Mol | None:
    """Every docked pose as conformers of one RDKit Mol, read through meeko.

    NOT src.eval.poses.pdbqt_poses_to_mols, and the reason is measured.
    That function routes the PDBQT through Chem.MolFromPDBBlock, which
    returns None for every one of the three smoke-test ligands -- silently,
    because poses.py disables RDKit's logger. Vina's write_poses names every
    carbon " C  ", so a 26-atom ligand carries 5 distinct atom names across
    26 atoms; making them unique does not fix it either, so the PDB text
    route is simply the wrong tool here.

    meeko reads its own format: one Mol, one conformer per pose, bond orders
    and stereochemistry intact (verified: 26 heavy atoms, 20 conformers, and
    a SMILES that round-trips). Pose 0 is the top-scored one.
    """
    from meeko import PDBQTMolecule, RDKitMolCreate
    try:
        pm = PDBQTMolecule.from_file(str(pq), skip_typing=True)
        mols = RDKitMolCreate.from_pdbqt_mol(pm)
    except Exception:
        return None
    if not mols or mols[0] is None or mols[0].GetNumConformers() == 0:
        return None
    return mols[0]          # one Mol, one conformer per pose, pose 0 best


def spearman(x, y) -> tuple[float, float, int]:
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3:
        return float("nan"), float("nan"), int(ok.sum())
    r, p = stats.spearmanr(x[ok], y[ok])
    return float(r), float(p), int(ok.sum())


class MMGBSA:
    """Receptor prepared once; one call per posed ligand."""

    def __init__(self, workdir: Path, restrain: float = 10.0,
                 max_iterations: int = 500, platform: str | None = None,
                 solvent: str = "implicit/obc2.xml"):
        self.workdir = Path(workdir)
        self.workdir.mkdir(parents=True, exist_ok=True)
        self.restrain = restrain
        self.max_iterations = max_iterations
        self.platform_name = platform
        # OBC2, not GBn2, and this is a coverage decision rather than an
        # accuracy one. GBn2 is the better model but its neck lookup needs
        # radii in 1-2 A, which excludes Si, Se, I and B -- and
        # _ALLOWED_ELEMENTS in src/reward/compose.py permits all four, so
        # generated molecules can carry them. Measured on the gate set: GBn2
        # fails on CHEMBL3648098 for one trimethylsilyl group. Dropping such
        # molecules would remove them unevenly across arms, which is the bias
        # that made the first Boltz pass unusable. One uniform solvent model
        # keeps every dG on the same scale.
        self.solvent = solvent

    def prepare(self) -> "MMGBSA":
        import openmm
        from openmm import app, unit
        from pdbfixer import PDBFixer
        self.openmm, self.app, self.unit = openmm, app, unit

        rec_pdb = self.workdir / "receptor_raw.pdb"
        if not rec_pdb.exists():
            protein, _lig = split_pdb(fetch_pdb())
            write_receptor_pdb(protein, rec_pdb)

        fixed = self.workdir / "receptor_fixed.pdb"
        if not fixed.exists():
            # Docking tolerates missing hydrogens and truncated side chains; a
            # force field does not. PDBFixer adds both, and the heavy-atom
            # positions it does not touch are the ones the box was built on.
            f = PDBFixer(filename=str(rec_pdb))
            f.findMissingResidues()
            f.missingResidues = {}          # no loop building: it would invent
            f.findNonstandardResidues()     # geometry the box never saw
            f.replaceNonstandardResidues()
            f.removeHeterogens(keepWater=False)
            f.findMissingAtoms()
            f.addMissingAtoms()
            f.addMissingHydrogens(7.4)
            with open(fixed, "w") as fh:
                app.PDBFile.writeFile(f.topology, f.positions, fh,
                                      keepIds=True)
        self.rec = app.PDBFile(str(fixed))
        self.n_rec_atoms = self.rec.topology.getNumAtoms()

        # The receptor-only system does not depend on the ligand, so build it
        # once. Rebuilt per molecule it was a quarter of the runtime, and the
        # smoke test measured 540 s/molecule with minimisation capped at 100
        # iterations -- i.e. the cost is system construction and charge
        # assignment, not the minimiser.
        from openmmforcefields.generators import SystemGenerator
        sg_rec = SystemGenerator(
            forcefields=["amber14/protein.ff14SB.xml", self.solvent],
            forcefield_kwargs={"constraints": None, "rigidWater": False,
                               "removeCMMotion": False})
        self._sys_rec = sg_rec.create_system(self.rec.topology)
        # Reference receptor geometry, for the RMSD guard above.
        import numpy as _np0
        self._rec_heavy = _np0.array(
            [a.index for a in self.rec.topology.atoms()
             if a.element is not None and a.element.symbol != "H"])
        self._rec_heavy_xyz = _np0.array(
            self.rec.positions.value_in_unit(unit.nanometer),
            dtype=float)[self._rec_heavy]

        self._sys_rec_vac = sg_rec.create_system(self.rec.topology)
        n = self._strip_gb(self._sys_rec_vac)
        if n == 0:
            raise RuntimeError(
                "no GB force found in the receptor system, so the gas-phase "
                "decomposition would silently equal the solvated one")
        return self

    @staticmethod
    def _strip_gb(system) -> int:
        """Remove the implicit-solvent force, leaving the gas-phase system.

        Cheaper and less error-prone than parameterising a second time: the
        solvated and vacuum systems then differ by exactly one force, so
        dE_gas and dG_total are guaranteed to come from identical force field
        terms otherwise. Returns how many forces were removed, so a silent
        zero cannot be mistaken for a vacuum system.
        """
        idx = [i for i in range(system.getNumForces())
               if "GB" in type(system.getForce(i)).__name__]
        for i in reversed(idx):
            system.removeForce(i)
        return len(idx)

    def _platform(self):
        if self.platform_name:
            return self.openmm.Platform.getPlatformByName(self.platform_name)
        for name in ("CUDA", "OpenCL", "CPU"):
            try:
                return self.openmm.Platform.getPlatformByName(name)
            except Exception:
                continue
        return None

    def _energy(self, system, topology, positions) -> float:
        integrator = self.openmm.VerletIntegrator(
            0.001 * self.unit.picoseconds)
        plat = self._platform()
        ctx = (self.openmm.Context(system, integrator, plat) if plat
               else self.openmm.Context(system, integrator))
        ctx.setPositions(positions)
        e = ctx.getState(getEnergy=True).getPotentialEnergy()
        val = e.value_in_unit(self.unit.kilojoule_per_mole) / KCAL
        del ctx, integrator
        return float(val)

    def score_poses(self, mol: Chem.Mol, n_poses: int = 1) -> dict:
        """dG over the first `n_poses` conformers; the best one wins.

        WHY MORE THAN ONE POSE. Vina picks the pose it scores best, and Vina's
        scoring failed its validation gate -- so trusting its top pose means
        handing MM-GBSA a geometry chosen by an instrument we have measured to
        be uninformative. Rescoring several poses and keeping the best dG is
        the standard protocol and removes that dependency.

        It is nearly free here because the expensive work is per MOLECULE, not
        per pose: AM1-BCC charge assignment, the SystemGenerator, and all three
        systems are built once and reused, so N poses cost roughly one
        parameterisation plus N minimisations rather than N of everything.
        Charges come from the first conformer, which is standard -- AM1-BCC is
        assigned once per molecule, not per geometry.
        """
        app, unit, openmm = self.app, self.unit, self.openmm
        from openff.toolkit import Molecule
        from openmmforcefields.generators import SystemGenerator

        # meeko returns poses with explicit hydrogens already placed; a second
        # AddHs would add a duplicate shell.
        if not any(a.GetAtomicNum() == 1 for a in mol.GetAtoms()):
            mol = Chem.AddHs(mol, addCoords=True)
        n_avail = mol.GetNumConformers()
        if n_avail == 0:
            return {"error": "no conformers"}
        n_use = max(1, min(n_poses, n_avail))

        try:
            off = Molecule.from_rdkit(mol, allow_undefined_stereo=True)
        except Exception as e:
            return {"error": f"openff: {type(e).__name__}: {e}"[:160]}
        try:
            sg = SystemGenerator(
                forcefields=["amber14/protein.ff14SB.xml", self.solvent],
                small_molecule_forcefield="gaff-2.11",
                molecules=[off],
                forcefield_kwargs={"constraints": None, "rigidWater": False,
                                   "removeCMMotion": False})
        except Exception as e:
            return {"error": f"systemgen: {type(e).__name__}: {e}"[:160]}

        lig_top = off.to_topology().to_openmm()
        model = app.Modeller(self.rec.topology, self.rec.positions)
        model.add(lig_top, off.conformers[0].to_openmm())
        cplx_top = model.topology
        base_pos = model.positions

        try:
            sys_c = sg.create_system(cplx_top)
            sys_r = self._sys_rec
            sys_l = sg.create_system(lig_top)
        except Exception as e:
            return {"error": f"params: {type(e).__name__}: {e}"[:160]}

        # Restrain receptor heavy atoms. Built once: the receptor's reference
        # coordinates are identical for every pose, only the ligand moves.
        restraint_index = None
        if self.restrain > 0:
            force = openmm.CustomExternalForce(
                "k*periodicdistance(x,y,z,x0,y0,z0)^2")
            force.addGlobalParameter(
                "k", self.restrain * KCAL
                * unit.kilojoule_per_mole / unit.angstrom**2)
            for q in ("x0", "y0", "z0"):
                force.addPerParticleParameter(q)
            for atom in self.rec.topology.atoms():
                if atom.element is not None and atom.element.symbol != "H":
                    force.addParticle(atom.index,
                                      base_pos[atom.index].value_in_unit(
                                          unit.nanometer))
            restraint_index = sys_c.addForce(force)

        integrator = openmm.VerletIntegrator(0.001 * unit.picoseconds)
        plat = self._platform()
        sim = (app.Simulation(cplx_top, sys_c, integrator, plat) if plat
               else app.Simulation(cplx_top, sys_c, integrator))

        # A clean copy for the energy subtraction: the restraint is a bias on
        # the minimiser, not part of the energy. It is removed from a SECOND
        # system rather than from sys_c, because sys_c is bound to the
        # Simulation that every pose reuses.
        sys_c_clean = sg.create_system(cplx_top)
        # Gas-phase twins, for the decomposition. dG_total lumps the
        # interaction energy and the solvation change together; splitting them
        # says WHICH half is failing, and it is common for GB solvation to be
        # the noise source while raw interaction energy ranks better.
        sys_c_vac = sg.create_system(cplx_top)
        sys_l_vac = sg.create_system(lig_top)
        if not (self._strip_gb(sys_c_vac) and self._strip_gb(sys_l_vac)):
            return {"error": "no GB force to strip; decomposition invalid"}
        nrec = self.n_rec_atoms
        import numpy as _np

        # Modeller.positions is a Quantity that may wrap either a list of Vec3
        # or an ndarray depending on how the topology was assembled, so go
        # through value_in_unit rather than unpacking .x/.y/.z.
        base_arr = _np.array(base_pos.value_in_unit(unit.nanometer),
                             dtype=float)

        results, errs = [], []
        for i in range(n_use):
            conf = mol.GetConformer(i)
            lig_xyz = conf.GetPositions() / 10.0          # A -> nm
            pos = base_arr.copy()
            pos[nrec:] = lig_xyz
            sim.context.setPositions(pos * unit.nanometer)
            try:
                sim.minimizeEnergy(maxIterations=self.max_iterations)
                mpos = sim.context.getState(
                    getPositions=True).getPositions(asNumpy=True)
                g_c = self._energy(sys_c_clean, cplx_top, mpos)
                g_r = self._energy(sys_r, self.rec.topology, mpos[:nrec])
                g_l = self._energy(sys_l, lig_top, mpos[nrec:])
                e_c = self._energy(sys_c_vac, cplx_top, mpos)
                e_r = self._energy(self._sys_rec_vac, self.rec.topology,
                                   mpos[:nrec])
                e_l = self._energy(sys_l_vac, lig_top, mpos[nrec:])
            except Exception as e:
                errs.append(f"pose {i}: {type(e).__name__}")
                continue
            dg = g_c - g_r - g_l
            de = e_c - e_r - e_l
            # How far the receptor moved. Without this an unrestrained run is
            # uninterpretable: a changed dG could be better physics (induced
            # fit) or a protein the minimiser has wrecked, and the energy
            # alone cannot tell those apart. Heavy atoms only, since hydrogens
            # were added by PDBFixer and are expected to move.
            mv = _np.asarray(mpos.value_in_unit(unit.nanometer)
                             if hasattr(mpos, "value_in_unit") else mpos,
                             dtype=float)[:nrec][self._rec_heavy]
            rec_rmsd = float(
                _np.sqrt(((mv - self._rec_heavy_xyz) ** 2).sum(axis=1).mean())
                * 10.0)
            results.append({"pose": i, "dg": dg, "de_gas": de,
                            "dg_solv": dg - de, "receptor_rmsd": rec_rmsd,
                            "g_complex": g_c, "g_receptor": g_r,
                            "g_ligand": g_l})
        del sim, integrator
        if not results:
            return {"error": ("all poses failed: " + "; ".join(errs))[:160]}

        best = min(results, key=lambda r: r["dg"])
        # The decomposition is reported for the pose dG chose, so all three
        # numbers describe one geometry rather than three different ones.
        return {"dg": best["dg"], "de_gas": best["de_gas"],
                "dg_solv": best["dg_solv"],
                "receptor_rmsd": best["receptor_rmsd"],
                "receptor_rmsd_max": max(r["receptor_rmsd"]
                                         for r in results),
                "g_complex": best["g_complex"],
                "g_receptor": best["g_receptor"],
                "g_ligand": best["g_ligand"],
                "best_pose": best["pose"], "n_poses_scored": len(results),
                "dg_top_pose": next((r["dg"] for r in results
                                     if r["pose"] == 0), None),
                "dg_spread": max(r["dg"] for r in results) - best["dg"]}


def report(df, out: Path, rec: dict, name: str = "summary.json") -> int:
    """The gate statistics. Shared by a single run and by --merge, so a
    sharded run reports exactly what an unsharded one does.

    `name` exists because every shard used to write the SHARED summary.json.
    Each finishing task overwrote it with its own 2-molecule statistics, so
    until the merge ran there was a file called summary.json holding n=2 and
    spearman nan, sitting where the gate verdict belongs. That is the same
    failure class as the raw-vs-standardized molecule key: a real artifact in
    the right place, saying something other than what it appears to say. A
    shard now writes summary_<NN>.json and only --merge writes summary.json.
    """
    print("\n######## Spearman: MM-GBSA dG vs measured pActivity ########")
    print("  (negative = works; more negative dG means better binding)")
    # NOT `name`: that is this function's output-filename parameter, and using
    # it as the loop variable here shadowed it, so the summary was written to a
    # file called "near_lead" -- the last split visited.
    for label, sub in [("all", df)] + [(sp, df[df.split == sp])
                                       for sp in sorted(df.split.unique())]:
        r, p, n = spearman(sub.mmgbsa_dg, sub.p_activity)
        rec[f"spearman_{label}"], rec[f"p_{label}"], rec[f"n_{label}"] = r, p, n
        verdict = ""
        if label == "all" and np.isfinite(r):
            verdict = "   <-- GATE: " + ("PASS" if (r < 0 and p < 0.05)
                                         else "does not reach p<0.05")
        print(f"  {label:<12} rho {r:+.4f}   p {p:.4f}   n {n}{verdict}")

    # Same size confound Vina failed on, and the same partial correlation.
    r_sz, p_sz, _ = spearman(df.n_heavy, df.mmgbsa_dg)
    r_pa, p_pa, _ = spearman(df.n_heavy, df.p_activity)
    rec["spearman_size_vs_mmgbsa"] = r_sz
    rec["spearman_size_vs_pactivity"] = r_pa
    print(f"\n  size confound: rho(heavy atoms, dG)   {r_sz:+.4f} p {p_sz:.4f}")
    print(f"                 rho(heavy atoms, pAct) {r_pa:+.4f} p {p_pa:.4f}")

    sub = df.dropna(subset=["mmgbsa_dg"])
    if len(sub) > 4:
        rv = stats.rankdata(sub.mmgbsa_dg)
        rp = stats.rankdata(sub.p_activity)
        rs = stats.rankdata(sub.n_heavy)
        ev = rv - np.polyval(np.polyfit(rs, rv, 1), rs)
        ep = rp - np.polyval(np.polyfit(rs, rp, 1), rs)
        r_par, p_par = stats.pearsonr(ev, ep)
        rec["partial_spearman_controlling_size"] = float(r_par)
        rec["partial_p"] = float(p_par)
        print(f"\n  partial rho (size controlled) {r_par:+.4f}  p {p_par:.4f}")

    # Which HALF of the calculation carries signal, if either.
    if "receptor_rmsd" in df:
        print(f"\n  receptor heavy-atom RMSD after minimisation: "
              f"median {df.receptor_rmsd.median():.2f} A, "
              f"max {df.receptor_rmsd_max.max():.2f} A")
        rec["receptor_rmsd_median"] = float(df.receptor_rmsd.median())
        rec["receptor_rmsd_max"] = float(df.receptor_rmsd_max.max())

    for col, nm in (("de_gas", "gas-phase interaction"),
                    ("dg_solv", "solvation change")):
        if col in df:
            r_h, p_h, n_h = spearman(df[col], df.p_activity)
            rec[f"spearman_{col}"], rec[f"p_{col}"] = r_h, p_h
            print(f"\n  {nm:<22} rho {r_h:+.4f} p {p_h:.4f} n {n_h}")

    # Head-to-head with Vina on the identical poses, which is the comparison
    # that says whether rescoring bought anything.
    r_v, p_v, n_v = spearman(df.vina_top, df.p_activity)
    rec["spearman_vina_same_poses"] = r_v
    rec["p_vina_same_poses"] = p_v
    r_vm, p_vm, _ = spearman(df.vina_top, df.mmgbsa_dg)
    rec["spearman_vina_vs_mmgbsa"] = r_vm
    print(f"\n  Vina on these same poses: rho {r_v:+.4f} p {p_v:.4f} n {n_v}")
    print(f"  rho(Vina, MM-GBSA)        {r_vm:+.4f} p {p_vm:.4f}")

    (out / name).write_text(json.dumps(rec, indent=2) + "\n")
    print(f"\nwrote {out}/mmgbsa_gate.csv and {name}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run-id", default="mmgbsa_gate")
    ap.add_argument("--padding", type=float, default=2.5,
                    help="box padding; must match the padding the redocking "
                         "control was validated at")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--exhaustiveness", type=int, default=8)
    ap.add_argument("--n-poses", type=int, default=20)
    ap.add_argument("--restrain", type=float, default=10.0,
                    help="harmonic restraint on receptor heavy atoms, "
                         "kcal/mol/A^2; 0 minimises the receptor freely")
    ap.add_argument("--max-iterations", type=int, default=500)
    ap.add_argument("--platform", default=None)
    ap.add_argument("--solvent", default="implicit/obc2.xml",
                    help="implicit solvent XML; obc2 covers every element the "
                         "reward whitelist allows, gbn2 does not")
    ap.add_argument("--n-rescore", type=int, default=1,
                    help="how many of Vina's poses to rescore per molecule, "
                         "keeping the best dG. 1 trusts Vina's ranking, which "
                         "failed its own gate; higher removes that dependency "
                         "at roughly one extra minimisation per pose")
    ap.add_argument("--limit", type=int, default=None,
                    help="score only the first N molecules (a smoke test)")
    ap.add_argument("--splits", nargs="+", default=["eval_lead", "near_lead"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1,
                    help="split the molecules across array tasks. Measured at "
                         "35.6 min/molecule for 5 poses, so 40 molecules x 10 "
                         "poses is ~24 h serially and a few hours sharded. "
                         "CPU is enough; no GPU is needed.")
    ap.add_argument("--merge", action="store_true",
                    help="concatenate the shard CSVs and compute the gate; "
                         "runs no physics")
    args = ap.parse_args()

    out = REPO / "results" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    csv_name = ("mmgbsa_gate.csv" if args.n_shards == 1
                else f"mmgbsa_gate_{args.shard:02d}.csv")

    if args.merge:
        parts = sorted(out.glob("mmgbsa_gate_*.csv"))
        if not parts:
            print(f"no shard CSVs in {out}")
            return 1
        df = pd.concat([pd.read_csv(f) for f in parts], ignore_index=True)
        df = df.drop_duplicates("molecule_chembl_id")
        df.to_csv(out / "mmgbsa_gate.csv", index=False)
        print(f"merged {len(parts)} shards -> {len(df)} molecules")
        # The merged summary has to record the protocol, or results/<run>/
        # holds a number with no statement of what produced it -- the one
        # thing this project's conventions are explicit about. Prefer the
        # shards' own summaries; fall back to what the data itself proves.
        rec = {"run_id": args.run_id, "merged_shards": len(parts),
               "n": len(df), "n_failed": int(df.mmgbsa_dg.isna().sum())}
        shard_sums = sorted(out.glob("summary_[0-9]*.json"))
        if shard_sums:
            first = json.loads(shard_sums[0].read_text())
            for k in ("padding", "seed", "exhaustiveness",
                      "restrain_kcal_per_A2", "n_rescore", "max_iterations",
                      "solvent", "protein_ff", "ligand_ff", "entropy_term",
                      "box_center", "box_volume"):
                if k in first:
                    rec[k] = first[k]
            rec["protocol_source"] = f"{shard_sums[0].name} ({len(shard_sums)} shards)"
        else:
            # No shard summaries: the array predates per-shard summaries. Take
            # what the CSV proves and label the rest as the script's defaults
            # rather than asserting values nothing recorded.
            if "n_poses_scored" in df:
                rec["n_rescore"] = int(df.n_poses_scored.median())
                rec["n_rescore_source"] = "median of n_poses_scored in the CSV"
            rec.update({"solvent": args.solvent, "protein_ff": "amber14/ff14SB",
                        "ligand_ff": "gaff-2.11", "entropy_term": False,
                        "restrain_kcal_per_A2": args.restrain,
                        "max_iterations": args.max_iterations})
            rec["protocol_source"] = (
                "no per-shard summary on disk; force fields and solvent are "
                "this script's defaults at merge time, not values read back "
                "from the run. n_rescore is derived from the CSV.")
        return report(df, out, rec)

    dcfg = yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"])))
    held = D[D.split.isin(args.splits)].reset_index(drop=True)
    if args.limit:
        held = held.head(args.limit)
    if args.n_shards > 1:
        held = held.iloc[args.shard::args.n_shards].reset_index(drop=True)
    print(f"held-out molecules: {len(held)}  "
          f"pActivity {held.p_activity.min():.2f}-{held.p_activity.max():.2f}")
    print(f"  by split: {held.split.value_counts().to_dict()}")

    # Per-shard prep directories. Both Docker.prepare() and MMGBSA.prepare()
    # write a receptor file behind an `if not exists` check, which is a race
    # when 20 array tasks start together: one task can read a half-written
    # receptor.pdbqt and dock against a truncated protein without erroring.
    # The duplicated prep costs seconds per task.
    tag = "" if args.n_shards == 1 else f"_{args.shard:02d}"
    d = Docker(out / f"prep{tag}", padding=args.padding, seed=args.seed,
               exhaustiveness=args.exhaustiveness,
               n_poses=args.n_poses).prepare()
    print(f"  box centre {tuple(round(c, 2) for c in d.box.center)}  "
          f"volume {box_volume(d.box):.0f} A^3")

    scorer = MMGBSA(out / f"mm{tag}", restrain=args.restrain,
                    max_iterations=args.max_iterations,
                    platform=args.platform, solvent=args.solvent).prepare()
    print(f"  receptor prepared: {scorer.n_rec_atoms} atoms "
          f"(hydrogens added, pH 7.4)")

    poses_dir = out / f"poses{tag}"
    poses_dir.mkdir(exist_ok=True)
    rows, t0 = [], time.time()
    for i, r in held.iterrows():
        rec = {"molecule_chembl_id": r.molecule_chembl_id, "split": r.split,
               "p_activity": float(r.p_activity), "mmgbsa_dg": None,
               "vina_top": None, "error": None}
        m = Chem.MolFromSmiles(r.smiles)
        rec["n_heavy"] = None if m is None else m.GetNumHeavyAtoms()

        pq = poses_dir / f"{r.molecule_chembl_id}.pdbqt"
        res = d.dock(r.smiles, keep_poses=pq)
        rec["vina_top"] = res.top_score
        if res.error is not None:
            rec["error"] = f"dock: {res.error}"
        else:
            poses = poses_from_pdbqt(pq)
            if poses is None:
                rec["error"] = "no pose recoverable from pdbqt"
            else:
                got = scorer.score_poses(poses, args.n_rescore)
                if "error" in got:
                    rec["error"] = got["error"]
                else:
                    rec.update({k: (round(v, 3) if isinstance(v, float)
                                    else v) for k, v in got.items()})
                    rec["mmgbsa_dg"] = rec.pop("dg")
        rows.append(rec)
        flag = "" if rec["error"] is None else f"  !! {rec['error']}"
        dg = rec["mmgbsa_dg"]
        print(f"  [{i+1:>2}/{len(held)}] {r.molecule_chembl_id:<16} "
              f"p={r.p_activity:.2f}  dG="
              f"{'n/a' if dg is None else f'{dg:9.2f}'}{flag}", flush=True)
        # Written every molecule, for the reason vina_gate.py gives.
        pd.DataFrame(rows).to_csv(out / csv_name, index=False)
    dt = time.time() - t0

    df = pd.DataFrame(rows)
    df.to_csv(out / csv_name, index=False)
    nfail = int(df.mmgbsa_dg.isna().sum())
    print(f"\nscored {len(df)-nfail}/{len(df)} in {dt/60:.1f} min "
          f"({dt/max(1,len(df)):.1f} s/molecule)"
          + (f"   {nfail} FAILED" if nfail else ""))
    if nfail:
        print("  failures by cause:")
        for cause, k in df[df.mmgbsa_dg.isna()].error.value_counts().items():
            print(f"    {k:3d}  {cause}")

    rec = {"run_id": args.run_id, "padding": args.padding, "seed": args.seed,
           "exhaustiveness": args.exhaustiveness,
           "restrain_kcal_per_A2": args.restrain,
           "n_rescore": args.n_rescore,
           "max_iterations": args.max_iterations,
           "solvent": args.solvent, "protein_ff": "amber14/ff14SB",
           "ligand_ff": "gaff-2.11", "entropy_term": False,
           "box_center": list(d.box.center), "box_volume": box_volume(d.box),
           "n": len(df), "n_failed": nfail, "seconds": round(dt, 1)}

    return report(df, out, rec,
                  "summary.json" if args.n_shards == 1
                  else f"summary_{args.shard:02d}.json")


if __name__ == "__main__":
    raise SystemExit(main())
