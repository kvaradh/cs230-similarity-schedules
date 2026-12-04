#!/usr/bin/env python
"""The redocking control: can Vina reproduce a known CDK2 crystal pose?

    python scripts/redock_control.py

docs/01 pre-registers this as the FIRST control, and docs/04 Track B is
unambiguous that it comes before anything else: "if that fails, the oracle is
not measuring binding and nothing downstream means anything."

The receptor is 1OIR at 1.91 A and its crystal ligand HDY is InChIKey-identical
to evaluation lead CHEMBL102926, so this validates the oracle on a molecule
from the evaluation set itself rather than on an unrelated structure.

Reported: symmetry-corrected heavy-atom RMSD of the top-scored redocked pose to
the crystal pose, plus RMSD of the best pose among all returned modes. The
field's conventional pass mark is <= 2.0 A on the top pose; docs/01 commits only
to "report RMSD" and sets no threshold, so this script reports rather than
judges, and prints the conventional bands so the number can be read against
them.

Reads: the receptor assets under src/eval/assets/. Writes, into
results/<run_id>/: redock_control.json (the RMSDs, the box, and the run
settings -- the quotable artifact), plus the intermediates the RMSD was
computed from, kept so the number can be re-checked rather than only re-run:
receptor.pdb, crystal_ligand.pdb, receptor.pdbqt and redocked_poses.pdbqt.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rdkit import Chem, RDLogger  # noqa: E402
from rdkit.Chem import AllChem  # noqa: E402

from src.eval.receptor import (  # noqa: E402
    PDB_ID, LIGAND_CODE, Box, box_from_ligand, fetch_pdb, ligand_coords,
    split_pdb, symmetry_corrected_rmsd, truncate_to_alanine,
    write_ligand_pdb, write_receptor_pdb,
)

RDLogger.DisableLog("rdApp.*")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pdb", default=PDB_ID)
    ap.add_argument("--ligand-code", default=LIGAND_CODE)
    ap.add_argument("--padding", type=float, default=2.5,
                    help="Angstroms per side beyond the ligand extent. 2.5 "
                         "(i.e. span+5 total) is the configuration measured to "
                         "recover the native pose; 5.0/side gives 7,163 A^3 on "
                         "1OIR against 2,857 at 2.5, and larger boxes let Vina "
                         "find off-site pockets that outscore the true pose. "
                         "NOTE: scoring GENERATED molecules may need a larger "
                         "box, since decorated candidates exceed the lead -- "
                         "size that from the generated distribution, and do not "
                         "let this control inherit it.")
    ap.add_argument("--exhaustiveness", type=int, default=32,
                    help="Vina default is 8; 32 for a control, since a pose "
                         "failure must mean the setup is wrong and not that "
                         "the search was starved")
    ap.add_argument("--n-poses", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42,
                    help="MUST BE NONZERO. Vina's generate_seed() treats 0 as "
                         "a request for an OS-entropy seed -- `if (seed == 0) "
                         "{ return auto_seed(); }` -- and the python wrapper's "
                         "own docstring says 'default: 0; ramdomly choosed'. "
                         "Verified: passing 0 three times gave effective seeds "
                         "313897791, -737424037, -571691632; passing 42 gave "
                         "42 every time. A default of 0 silently unfixed the "
                         "seed, and the resulting 2.36-3.06 A spread in this "
                         "control was mistaken for CPU-count nondeterminism.")
    ap.add_argument("--bad-res-radius", type=float, default=8.0,
                    help="delete template-unmatched residues only if their "
                         "centre of mass is further than this from the box; "
                         "anything closer fails loudly rather than being "
                         "quietly removed from the binding site")
    ap.add_argument("--truncate-residues", type=int, nargs="*",
                    default=[36, 37, 88, 96, 122, 150, 178],
                    help="residues whose side chains are unresolved beyond CB; "
                         "modelled as ALA rather than deleted. These are the "
                         "seven meeko rejects in 1OIR.")
    ap.add_argument("--ligand-lead", default="CHEMBL102926",
                    help="the evaluation lead that IS this crystal ligand; its "
                         "curated SMILES is authoritative for bond orders")
    ap.add_argument("--ligand-smiles", default=None,
                    help="override the lead lookup")
    ap.add_argument("--no-protonate", action="store_true",
                    help="dock the neutral form, for comparison")
    ap.add_argument("--run-id", default="redock_control")
    args = ap.parse_args()

    out = REPO / "results" / args.run_id
    out.mkdir(parents=True, exist_ok=True)
    rec = {"pdb": args.pdb, "ligand_code": args.ligand_code,
           "exhaustiveness": args.exhaustiveness, "n_poses": args.n_poses,
           "seed": args.seed, "padding": args.padding}

    print(f"=== redocking control: {args.pdb} / {args.ligand_code} ===")
    pdb = fetch_pdb(args.pdb)
    print(f"  structure: {pdb.relative_to(REPO)} ({pdb.stat().st_size/1e3:.0f} kB)")

    protein, ligand = split_pdb(pdb, args.ligand_code)
    print(f"  protein atoms (altloc A/blank): {len(protein)}")
    print(f"  ligand atoms: {len(ligand)}  heavy: {len(ligand_coords(ligand))}")

    box = box_from_ligand(ligand, padding=args.padding)
    print(f"  box centre {box.center}  size {box.size}")
    rec["box_center"], rec["box_size"] = list(box.center), list(box.size)

    # Residues whose side chains are unresolved beyond CB become ALA rather
    # than being deleted. meeko flags seven in 1OIR; six are far outside the
    # box, but Lys88's five modelled atoms are 1.04 A INSIDE it, next to the
    # Lys89 that contacts the ligand. Deleting it would open a hole in the
    # receptor inside the search volume. See truncate_to_alanine.
    flagged = set(args.truncate_residues)
    protein, relabelled = truncate_to_alanine(protein, flagged)
    if relabelled:
        print(f"  modelled as ALA (side chain unresolved beyond CB): "
              f"{relabelled}")
    rec["truncated_to_ala"] = relabelled

    rec_pdb = write_receptor_pdb(protein, out / "receptor.pdb")
    lig_pdb = write_ligand_pdb(ligand, out / "crystal_ligand.pdb")

    # The ligand's identity is KNOWN -- 1OIR's HDY is InChIKey-identical to
    # evaluation lead CHEMBL102926 -- so take the structure from the curated
    # dataset and use the PDB for coordinates only.
    #
    # The earlier version inferred SMILES from the PDB with sanitize=False.
    # A PDB HETATM block carries no bond orders, so every bond read as single,
    # the pyrimidine and imidazopyridine ring nitrogens looked like sp3
    # aliphatic amines, and pH-7.4 protonation charged SIX of them (+6) instead
    # of the one dimethylamino group. An authoritative SMILES removes that
    # whole class of error rather than patching the symptom.
    import pandas as pd
    import yaml as _yaml
    dcfg = _yaml.safe_load((REPO / "configs/data.yaml").read_text())
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        dcfg["target"]["chembl_id"], dcfg["primary_endpoint"]))
    ).set_index("molecule_chembl_id")
    smi = args.ligand_smiles or D.loc[args.ligand_lead, "smiles"]
    print(f"  ligand from {args.ligand_lead}: {smi}")
    template = Chem.MolFromSmiles(smi)
    if template is None:
        print(f"  FAILED: unparseable ligand SMILES {smi!r}")
        return 1

    # Crystal pose as the RMSD reference: coordinates from the PDB, bond orders
    # from the known template.
    ref_raw = Chem.MolFromPDBFile(str(lig_pdb), removeHs=True, sanitize=False)
    if ref_raw is None:
        print("  FAILED: RDKit could not read the crystal ligand")
        return 1
    try:
        ref = AllChem.AssignBondOrdersFromTemplate(Chem.RemoveHs(template),
                                                   ref_raw)
    except Exception as e:
        print(f"  FAILED: crystal ligand does not match {args.ligand_lead}: {e}")
        print(f"    PDB heavy atoms {ref_raw.GetNumAtoms()}, "
              f"template heavy atoms {Chem.RemoveHs(template).GetNumAtoms()}")
        return 1
    print(f"  crystal reference: {ref.GetNumAtoms()} heavy atoms, "
          f"bond orders from {args.ligand_lead}")

    try:
        from vina import Vina
    except Exception as e:  # pragma: no cover
        print(f"  FAILED: vina not importable ({e}).")
        print("  Install with: pip install vina==1.2.7  (needs a Linux wheel;")
        print("  on macOS arm64 it wants a Boost source build -- use the cluster)")
        return 1

    try:
        from meeko import MoleculePreparation, PDBQTWriterLegacy
    except Exception as e:  # pragma: no cover
        print(f"  FAILED: meeko not importable ({e})")
        return 1

    # Receptor PDBQT. Vina needs a prepared receptor; mk_prepare_receptor is
    # meeko's CLI for this and is the supported route.
    rec_pdbqt = out / "receptor.pdbqt"
    if not rec_pdbqt.exists():
        import subprocess
        # No -x: nothing is deleted. The seven template-unmatched residues are
        # relabelled ALA above, which preserves every modelled atom -- the one
        # that matters, Lys88, sits inside the docking box. The comment below
        # records the geometry that established this.
        # 1OIR has disordered side chains with missing heavy atoms (A36 ARG
        # heavy_miss=6, A37 LEU) which meeko's templates reject. Those two are
        # 13.1 A and 15.9 A from the crystal ligand -- outside the box -- so
        # dropping them cannot affect the pose. The radius form deletes only
        # unmatched residues that far out, so a broken residue LINING the
        # pocket would still fail loudly instead of silently disappearing from
        # the receptor. For reference, the nearest real contacts are Leu83 at
        # 2.84 A (the canonical CDK2 hinge), Lys89, Glu81, Ala31, Ile10.
        r = subprocess.run(
            ["mk_prepare_receptor.py", "--read_pdb", str(rec_pdb),
             "-o", str(rec_pdbqt.with_suffix("")), "-p",
             "--box_center", *[str(c) for c in box.center],
             "--box_size", *[str(s) for s in box.size]],
            capture_output=True, text=True)
        if r.returncode != 0 or not rec_pdbqt.exists():
            print("  mk_prepare_receptor.py failed:")
            print("   ", (r.stderr or r.stdout).strip()[:500])
            return 1
    print(f"  receptor pdbqt: {rec_pdbqt.stat().st_size/1e3:.0f} kB")

    # Ligand PDBQT, built from the crystal ligand's own SMILES with fresh 3D
    # coordinates. Deliberately NOT from the crystal coordinates: redocking a
    # ligand from its own bound pose is a much easier problem and would not
    # test the setup. This is the "re-dock from scratch" form of the control.

    # Charge state at pH 7.4 before embedding. HDY's dimethylamino group
    # (pKa ~9.5) is cationic at physiological pH; docking it neutral removes
    # the electrostatic contacts that distinguish the true pose, which is the
    # classic cause of "finds the pose but does not rank it first".
    from src.eval.protonate import protonate_for_ph74
    smi_dock, prot = (smi, {}) if args.no_protonate else protonate_for_ph74(smi)
    rec["protonation"] = prot
    if prot.get("changed"):
        print(f"  protonated at pH 7.4: {prot['amines_protonated']} amine(s), "
              f"{prot['acids_deprotonated']} acid(s), net charge "
              f"{prot['net_charge']:+d}")
        print(f"    {smi_dock}")
    else:
        print("  protonation: no change")

    probe = Chem.MolFromSmiles(smi_dock)
    if probe is None:
        print(f"  FAILED: could not rebuild ligand from SMILES {smi_dock!r}")
        return 1
    probe = Chem.AddHs(probe)
    if AllChem.EmbedMolecule(probe, randomSeed=args.seed) != 0:
        print("  FAILED: could not embed a 3D conformer for the ligand")
        return 1
    AllChem.MMFFOptimizeMolecule(probe)
    rec["ligand_smiles"] = smi
    rec["ligand_smiles_docked"] = smi_dock

    prep = MoleculePreparation()
    setups = prep.prepare(probe)
    pdbqt_str, ok, err = PDBQTWriterLegacy.write_string(setups[0])
    if not ok:
        print(f"  FAILED: meeko could not write ligand pdbqt: {err}")
        return 1

    v = Vina(sf_name="vina", seed=args.seed, verbosity=0)
    # Assert the seed took. It fails silently otherwise, which is the same
    # failure class as the tokenizer [SEP] bug: plausible output, no error.
    eff = v._vina.seed()
    assert eff == args.seed, (
        f"Vina seed is {eff}, not {args.seed}: results will not reproduce")
    rec["effective_seed"] = eff
    v.set_receptor(str(rec_pdbqt))
    v.set_ligand_from_string(pdbqt_str)
    v.compute_vina_maps(**box.as_vina_kwargs())

    t0 = time.time()
    v.dock(exhaustiveness=args.exhaustiveness, n_poses=args.n_poses)
    dt = time.time() - t0
    print(f"  docked in {dt:.1f}s  (exhaustiveness {args.exhaustiveness})")
    rec["seconds"] = round(dt, 2)

    poses_pdbqt = out / "redocked_poses.pdbqt"
    # energy_range defaults to 3.0 kcal/mol in both calls and silently drops
    # poses outside it; widened so "best of N poses" really is best of N.
    v.write_poses(str(poses_pdbqt), n_poses=args.n_poses, energy_range=99.0,
                  overwrite=True)
    energies = v.energies(n_poses=args.n_poses, energy_range=99.0)
    rec["top_score"] = float(energies[0][0])
    print(f"  top Vina score: {rec['top_score']:.2f} kcal/mol")

    # RMSD of each returned pose to the crystal pose.
    from src.eval.poses import pdbqt_poses_to_mols
    # Parse poses against the NEUTRAL template, not the docked (protonated)
    # one. AssignBondOrdersFromTemplate matches heavy-atom graphs including
    # formal charge, so a [NH+] template fails against uncharged PDBQT atoms --
    # which is how the protonated arm silently lost all 20 poses. The charge
    # belongs in the docking; the RMSD only needs positions and a consistent
    # graph, and protonation does not change the heavy-atom skeleton.
    mols = pdbqt_poses_to_mols(poses_pdbqt, template_smiles=smi)
    if not mols:
        print("  FAILED: could not parse redocked poses")
        return 1
    rmsds = []
    for i, m in enumerate(mols):
        try:
            rmsds.append(symmetry_corrected_rmsd(ref, m))
        except Exception as e:
            print(f"    pose {i}: RMSD failed ({e})")
            rmsds.append(float("nan"))
    # Core RMSD alongside whole-molecule RMSD. HDY has 8 rotatable bonds and
    # its -OCH2CH(OH)CH2N(CH3)2 tail is 8 of 31 heavy atoms (26%), nearly
    # solvent-exposed -- one tail carbon has ZERO protein atoms within 5 A. The
    # crystal's anchoring contacts are all on the core: the anilino NH to
    # Leu83 N (3.08 A) and the pyrimidine N to Leu83 O (2.84 A), the canonical
    # 2-anilinopyrimidine hinge pair. Arithmetic on the crystal geometry: core
    # at 0.5 A with the tail off by 5-6 A gives a whole-molecule RMSD of
    # 2.6-3.1 A, which is the range this control kept reporting. So the
    # whole-molecule number is tail-dominated and understates a setup that
    # places the buried scaffold correctly.
    #
    # The core is NOT invented here: it is configs/cores.yaml's committed core
    # for this lead, the same scaffold the policy decorates. Using the
    # project's own definition keeps the control aligned with the experiment.
    core_rmsds = []
    try:
        import yaml as _y
        from src.policy.decompose import core_query
        _cores = _y.safe_load((REPO / "configs/cores.yaml").read_text())["leads"]
        core_smi = _cores[args.ligand_lead]["core_smiles"]
        q = core_query(core_smi)
        ref_core_match = ref.GetSubstructMatch(q)
        if ref_core_match:
            from rdkit.Chem import rdMolAlign
            for m in mols:
                mm = m.GetSubstructMatch(q)
                if not mm or len(mm) != len(ref_core_match):
                    core_rmsds.append(float("nan")); continue
                # sub-molecules restricted to the committed core
                a = Chem.RWMol(ref); b = Chem.RWMol(m)
                keep_a, keep_b = set(ref_core_match), set(mm)
                for mol_rw, keep in ((a, keep_a), (b, keep_b)):
                    for idx in sorted(set(range(mol_rw.GetNumAtoms())) - keep,
                                      reverse=True):
                        mol_rw.RemoveAtom(idx)
                try:
                    core_rmsds.append(float(rdMolAlign.GetBestRMS(
                        b.GetMol(), a.GetMol())))
                except Exception:
                    core_rmsds.append(float("nan"))
            rec["core_smiles"] = core_smi
            rec["core_n_atoms"] = len(ref_core_match)
            rec["rmsd_core_all"] = core_rmsds
            good = [r for r in core_rmsds if r == r]
            if good:
                rec["rmsd_core_top_pose"] = core_rmsds[0]
                rec["rmsd_core_best_pose"] = min(good)
        else:
            print(f"  note: committed core does not match the crystal ligand; "
                  f"skipping core RMSD")
    except Exception as e:
        # Loud, not a note. This branch once swallowed
        # ModuleNotFoundError('datamol') and quietly dropped core RMSD from
        # every seed of the control while the job still exited 0.
        print(f"  FAILED: core RMSD unavailable ({type(e).__name__}: {e})")
        raise

    rec["rmsd_top_pose"] = rmsds[0]
    rec["rmsd_best_pose"] = min(r for r in rmsds if r == r)
    rec["rmsd_all"] = rmsds
    rec["scores_all"] = [float(e[0]) for e in energies[:len(rmsds)]]

    print()
    print("  === THE CONTROL ===")
    print(f"  whole-molecule RMSD, top-scored : {rec['rmsd_top_pose']:.2f} A")
    print(f"  whole-molecule RMSD, best of {len(rmsds)}  : {rec['rmsd_best_pose']:.2f} A")
    if "rmsd_core_top_pose" in rec:
        print(f"  CORE RMSD ({rec['core_n_atoms']} atoms), top-scored : "
              f"{rec['rmsd_core_top_pose']:.2f} A")
        print(f"  CORE RMSD, best of {len(rmsds)}              : "
              f"{rec['rmsd_core_best_pose']:.2f} A")
        print("    core = configs/cores.yaml's committed scaffold for this lead;")
        print("    the whole-molecule figure is dominated by a solvent-exposed tail")
    print()
    print("  conventional reading (docs/01 sets no threshold; this reports):")
    print("    <= 2.0 A  the setup reproduces the crystal pose")
    print("    2-3  A    marginal; box or protonation worth revisiting")
    print("    >  3.0 A  the setup is not measuring binding")

    (out / "redock_control.json").write_text(json.dumps(rec, indent=2))
    print(f"\n  wrote {(out / 'redock_control.json').relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
