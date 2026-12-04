#!/usr/bin/env python
"""Phase 3: does the similarity constraint have room to operate?

    python scripts/bindingness_probe.py --leads results/lead_selection/leads.txt

For every lead and every candidate core size, sample decorations from the
frozen safe-gpt policy and measure ECFP4 Tanimoto to the parent. The question
is not "is similarity high" but "does a floor in the intended range separate
the samples at all":

* if nearly everything sits ABOVE the floor, the constraint never binds, all
  three arms coincide and the experiment measures nothing (docs/02 gate);
* if nearly everything sits BELOW it, every reward is zero, every GRPO
  advantage within a group is zero, and training has no signal at all
  (docs/00 section 6).

Both failures are reported, because the first was the one anticipated and the
second is the one the smoke test actually found.

Whole-molecule Tanimoto is dominated by the fixed core, so a second measure is
computed on the decoration only -- what the policy actually controls.

Reads: configs/data.yaml, the processed activity table, and the lead list.
Writes, into results/<run_id>/: probe_results.csv (one row per (lead, core)
configuration with its median Tanimoto and pass fraction at each probed floor,
APPENDED after every configuration, because a run is tens of minutes of
sampling and an interrupted one used to lose all of it -- combine_probe.py and
figure_phase3.py both read it by name), per_sample_tanimoto.csv (every
individual sample's similarity, merged with earlier passes rather than
overwritten), verdicts.csv, leads.txt and meta.json.

Run ONE PROCESS PER LEAD. The probe leaks about 6.8 GB across a few
configurations (CLAUDE.md), so a single process sweeping every lead will be
killed partway -- which is survivable only because probe_results.csv appends.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from rdkit import Chem, DataStructs, RDLogger  # noqa: E402
from rdkit.Chem import rdFingerprintGenerator  # noqa: E402

from src.policy import decompose  # noqa: E402

RDLogger.DisableLog("rdApp.*")
FLOORS = (0.35, 0.40, 0.45, 0.50, 0.55)


def core_query(core_smiles: str):
    m = Chem.MolFromSmiles(core_smiles)
    p = Chem.AdjustQueryParameters.NoAdjustments()
    p.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(m, p)


def decoration_fp(mol, query, gen):
    """Fingerprint of the sidechains only, with the core removed."""
    try:
        rest = Chem.ReplaceCore(mol, query, labelByIndex=True)
    except Exception:
        return None
    if rest is None:
        return None
    smi = Chem.MolToSmiles(rest)
    if not smi:
        return None
    frag = Chem.MolFromSmiles(smi)
    return gen.GetFingerprint(frag) if frag is not None else None


def sample_core(designer, core, n_target, batch, max_rounds, seed):
    """Sample until n_target raw strings are collected, or rounds run out."""
    got: list[str] = []
    rounds = 0
    t0 = time.perf_counter()
    while len(got) < n_target and rounds < max_rounds:
        out = designer.scaffold_decoration(
            scaffold=core.smiles,
            n_samples_per_trial=batch,
            n_trials=1,
            sanitize=True,
            do_not_fragment_further=True,
            random_seed=seed + rounds,
        )
        got.extend(s for s in out if s)
        rounds += 1
    return got[:n_target], time.perf_counter() - t0, rounds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--leads", type=Path,
                    default=REPO_ROOT / "results/lead_selection/leads.txt")
    ap.add_argument("--data-config", type=Path, default=REPO_ROOT / "configs/data.yaml")
    ap.add_argument("--n-samples", type=int, default=2000)
    ap.add_argument("--batch", type=int, default=500)
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fractions", default=None,
                    help="comma-separated core fractions, e.g. 0.697; "
                         "default is the bracketing set in decompose")
    ap.add_argument("--skip-done", action="store_true",
                    help="skip (lead, core) pairs already in probe_results.csv")
    args = ap.parse_args()

    import yaml
    dcfg = yaml.safe_load(args.data_config.read_text())
    target, endpoint = dcfg["target"]["chembl_id"], dcfg["primary_endpoint"]
    D = pd.read_csv(REPO_ROOT / f"data/processed/{target}_{endpoint}.csv").set_index(
        "molecule_chembl_id"
    )
    lead_ids = [l.strip() for l in args.leads.read_text().splitlines() if l.strip()]
    missing = [c for c in lead_ids if c not in D.index]
    if missing:
        raise ValueError(f"lead ids absent from the curated set: {missing}")

    run_id = args.run_id or f"probe_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir = REPO_ROOT / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "leads.txt").write_text("\n".join(lead_ids) + "\n")

    from safe import SAFEDesign
    t0 = time.perf_counter()
    designer = SAFEDesign.load_default(verbose=False)
    print(f"loaded safe-gpt in {time.perf_counter() - t0:.1f}s", flush=True)

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    rows, per_sample = [], []
    done: set[tuple[str, str]] = set()
    existing = out_dir / "probe_results.csv"
    if args.skip_done and existing.exists():
        prev = pd.read_csv(existing)
        done = set(zip(prev.lead, prev.core_label))
        rows.extend(prev.to_dict("records"))
        print(f"resuming: {len(done)} configurations already done")

    for li, cid in enumerate(lead_ids, 1):
        lead_smi = D.loc[cid, "smiles"]
        lead_mol = Chem.MolFromSmiles(lead_smi)
        lead_fp = gen.GetFingerprint(lead_mol)
        cores = (decompose.cores_for_lead(
                     lead_smi,
                     fractions=tuple(float(x) for x in args.fractions.split(",")))
                 if args.fractions else decompose.cores_for_lead(lead_smi))
        print(f"\n[{li}/{len(lead_ids)}] {cid}  leadHAC={lead_mol.GetNumHeavyAtoms()}  "
              f"{len(cores)} distinct core(s)", flush=True)

        for core in cores:
            if not decompose.verify(core, lead_smi):
                print(f"   SKIP {core.label}: core is not a substructure of its lead")
                continue
            if (cid, core.label) in done:
                print(f"   {core.label}: already done, skipping")
                continue
            q = core_query(core.smiles)
            lead_dec_fp = decoration_fp(lead_mol, q, gen)
            raw, elapsed, rounds = sample_core(
                designer, core, args.n_samples, args.batch, args.max_rounds, args.seed
            )
            sims, dec_sims, n_valid, n_core = [], [], 0, 0
            for s in raw:
                m = Chem.MolFromSmiles(s)
                if m is None:
                    continue
                n_valid += 1
                if not m.HasSubstructMatch(q):
                    continue
                n_core += 1
                sims.append(DataStructs.TanimotoSimilarity(lead_fp, gen.GetFingerprint(m)))
                dfp = decoration_fp(m, q, gen)
                if dfp is not None and lead_dec_fp is not None:
                    dec_sims.append(DataStructs.TanimotoSimilarity(lead_dec_fp, dfp))
            if not sims:
                print(f"   {core.label}: no core-retaining samples"); continue
            a = np.array(sims)
            rec = {
                "lead": cid, "core_label": core.label, "core_smiles": core.smiles,
                "core_hac": core.core_hac, "side_hac": core.side_hac,
                "core_fraction": round(core.core_fraction, 3),
                "attachment_points": core.n_attachment_points,
                "n_requested": args.n_samples, "n_returned": len(raw),
                "n_valid": n_valid, "n_core_retained": n_core,
                "n_unique": len(set(raw)),
                "T_min": round(float(a.min()), 4),
                "T_p25": round(float(np.percentile(a, 25)), 4),
                "T_median": round(float(np.median(a)), 4),
                "T_p75": round(float(np.percentile(a, 75)), 4),
                "T_max": round(float(a.max()), 4),
                "T_decoration_median": (round(float(np.median(dec_sims)), 4)
                                        if dec_sims else None),
                "seconds": round(elapsed, 1),
                "ms_per_sample": round(elapsed / max(len(raw), 1) * 1000, 1),
            }
            for f in FLOORS:
                rec[f"pass_{f:.2f}"] = round(float((a >= f).mean()), 4)
            rows.append(rec)
            # Append after every configuration. A run is tens of minutes of
            # sampling and an interrupted one previously lost everything,
            # because results were written only at the end.
            partial = out_dir / "probe_results.csv"
            pd.DataFrame([rec]).to_csv(
                partial, mode="a", header=not partial.exists(), index=False
            )
            per_sample.append(pd.DataFrame({
                "lead": cid, "core_label": core.label, "tanimoto": a}))
            print(f"   {core.label} core={core.core_hac:<3} APs={core.n_attachment_points} "
                  f"kept={n_core:<5} medT={rec['T_median']:.3f} "
                  + " ".join(f"{f:.2f}:{rec[f'pass_{f:.2f}']:.0%}" for f in FLOORS)
                  + f"  {elapsed:.0f}s", flush=True)

    res = pd.DataFrame(rows)
    if res.empty:
        raise SystemExit("no configurations produced results")
    res.to_csv(out_dir / "probe_results.csv", index=False)
    if per_sample:
        # Merge with anything a previous pass wrote. Overwriting here silently
        # discarded earlier configurations' samples on a resumed run.
        ps_path = out_dir / "per_sample_tanimoto.csv"
        new = pd.concat(per_sample)
        if ps_path.exists():
            old = pd.read_csv(ps_path)
            keep = old[~old.set_index(["lead", "core_label"]).index.isin(
                new.set_index(["lead", "core_label"]).index)]
            new = pd.concat([keep, new], ignore_index=True)
        new.to_csv(ps_path, index=False)

    # A floor is usable for a (lead, core) when it neither admits nearly
    # everything nor rejects nearly everything.
    verdicts = []
    for _, r in res.iterrows():
        usable = [f for f in FLOORS if 0.10 <= r[f"pass_{f:.2f}"] <= 0.90]
        verdicts.append({
            "lead": r.lead, "core_label": r.core_label,
            "core_fraction": r.core_fraction, "T_median": r.T_median,
            "usable_floors": ",".join(f"{f:.2f}" for f in usable) or "none",
            "verdict": ("floor never binds" if r["pass_0.55"] > 0.90
                        else "no signal: all rewards zero" if r["pass_0.35"] < 0.10
                        else "usable"),
        })
    vd = pd.DataFrame(verdicts)
    vd.to_csv(out_dir / "verdicts.csv", index=False)
    (out_dir / "meta.json").write_text(json.dumps({
        "run_id": run_id, "n_samples_requested": args.n_samples,
        "n_leads": len(lead_ids), "n_core_configs": len(res),
        "total_seconds": round(float(res.seconds.sum()), 1), "seed": args.seed,
    }, indent=2))
    print("\n" + vd.to_string(index=False))
    print(f"\nwrote {(out_dir / 'probe_results.csv').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
