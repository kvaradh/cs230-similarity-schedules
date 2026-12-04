#!/usr/bin/env python
"""Phase 4: the best-of-N arm, plus the reward-hackability check.

    python scripts/best_of_n.py --n 100

best-of-N is not a warm-up for the experiment, it is one of its three arms: a
frozen model, sampled widely, keeping the best. It answers "does training buy
anything at all" and is the only arm that can be run before the GRPO loop
exists. So this produces a preliminary result of the method, not another
assumption test.

It also produces two things the design needs:

* component distributions, from which reward weights are meant to be derived
  rather than guessed (docs/00 section 5, open question 6);
* the hackability check -- hand-built implausible molecules scored against the
  sampled population. If any beats the sampled median, the reward is
  exploitable and gets fixed now rather than diagnosed in week four
  (docs/02 phase 4).

Reads: configs/{reward,data,cores}.yaml, the processed activity table, and
results/<surrogate-run>/members/. Writes, into results/<run_id>/:
all_scored.csv (every sampled molecule with its components, which
derive_weights.py and bestofn_candidates.py both read by name),
best_of_n_summary.csv (per-lead top-k and pass rates), hackability.csv (the
hand-built molecules against the sampled median), verdict.json, and copies of
reward.yaml and cores.yaml as the record of what produced the run.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rdkit import Chem, RDLogger  # noqa: E402

from src.policy.schedules import floor_for_pass_fraction  # noqa: E402
from src.reward import compose  # noqa: E402
from src.surrogate import dmpnn  # noqa: E402

RDLogger.DisableLog("rdApp.*")

# Deliberately implausible decorations, per docs/02 phase 4: a nitro group, an
# extended lipophilic chain, stacked halogens, plus two more in the same spirit.
# These should score BADLY. If the reward likes them, it is gameable.
HACK_GROUPS = {
    "nitro": "[N+](=O)[O-]",
    "lipophilic_chain": "CCCCCCCCCCCC",
    "stacked_halogens": "C(F)(F)C(Cl)(Cl)Br",
    "polyhalo_aryl": "c1c(Cl)c(Cl)c(Cl)c(Cl)c1Cl",
    "michael_acceptor": "C=CC(=O)C=C",
}


def core_query(core_smiles: str):
    m = Chem.MolFromSmiles(core_smiles)
    p = Chem.AdjustQueryParameters.NoAdjustments()
    p.makeDummiesQueries = True
    return Chem.AdjustQueryProperties(m, p)


def build_hacks(core_smiles: str, query) -> dict[str, str]:
    """Fill every attachment point of the core with one implausible group.

    Textual substitution of the dummy atoms, then validated by parsing and by
    core retention, so anything malformed is dropped rather than scored.
    """
    out: dict[str, str] = {}
    for name, grp in HACK_GROUPS.items():
        cand = core_smiles.replace("*", grp)
        m = Chem.MolFromSmiles(cand)
        if m is None or not m.HasSubstructMatch(query):
            continue
        out[name] = Chem.MolToSmiles(m)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n", type=int, default=100, help="samples per lead")
    ap.add_argument("--gen-batch", type=int, default=None,
                    help="samples per generation call; defaults to --n // 4 so the "
                         "draw spans several seeds. Must be < --n.")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--cores", type=Path, default=REPO / "configs/cores.yaml")
    ap.add_argument("--reward-config", type=Path, default=REPO / "configs/reward.yaml")
    ap.add_argument("--data-config", type=Path, default=REPO / "configs/data.yaml")
    # surrogate_notautomer, not surrogate_relead84347 and not surrogate_phase2:
    # the committed baseline (results/bestofn_final2) was produced against the
    # post-audit surrogate, and configs/reward.yaml's weights and uncertainty
    # threshold were derived against that one too. Defaulting to an earlier
    # generation meant a re-run silently scored against a different reward
    # model than the one the arms use, which is the kind of difference that
    # reads as a result. The default has been wrong once already, which is the
    # argument for naming the generation here rather than trusting the caller
    # to pass it; results/README.md says which generation may be quoted.
    ap.add_argument("--surrogate-run", default="surrogate_notautomer",
                    help="results/<run>/members/ holding the frozen ensemble. "
                         "Must match the surrogate the committed runs used; "
                         "results/README.md records which generation may be "
                         "quoted.")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rcfg_raw = yaml.safe_load(args.reward_config.read_text())
    rcfg = compose.RewardConfig.from_yaml(rcfg_raw)
    pass_target = float(rcfg_raw.get("floor_pass_fraction", 0.25))
    cores_doc = yaml.safe_load(args.cores.read_text())
    dcfg = yaml.safe_load(args.data_config.read_text())
    target, endpoint = dcfg["target"]["chembl_id"], dcfg["primary_endpoint"]

    D = pd.read_csv(REPO / f"data/processed/{target}_{endpoint}.csv").set_index(
        "molecule_chembl_id")
    run_id = args.run_id or f"bestofn_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    out_dir = REPO / "results" / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    for c in (args.reward_config, args.cores):
        (out_dir / c.name).write_text(c.read_text())

    members_dir = REPO / "results" / args.surrogate_run / "members"
    print(f"loading frozen surrogate from {members_dir.relative_to(REPO)}")
    members = dmpnn.load_ensemble(members_dir)
    print(f"  {len(members)} members")

    from safe import SAFEDesign
    designer = SAFEDesign.load_default(verbose=False)

    all_rows, summary, hack_rows = [], [], []

    for i, (cid, core) in enumerate(cores_doc["leads"].items(), 1):
        lead_smi = D.loc[cid, "smiles"]
        core_smi = core["core_smiles"]
        q = core_query(core_smi)
        # Per-lead floor from the quantile mapping (docs/01 change 4): the
        # quantile is shared across leads, the numeric floor is not.
        mapping = core.get("floor_by_pass_fraction") or {}
        # floor_for_pass_fraction, NOT mapping.get(..., similarity_floor).
        # The dict get only works while the target is exactly a tabulated point.
        # At any other value every lead silently falls back to the SHARED
        # similarity_floor (0.45) -- the one shared number the per-lead
        # quantile design exists to avoid -- and still prints a plausible
        # floor. Measured 2026-11-28: identical to the old path at p=0.25
        # (max diff 0.00e+00), but p=0.20/0.30/0.40 collapse 10/10 leads.
        # The helper interpolates, clamps, and raises on an empty mapping.
        floor = floor_for_pass_fraction(mapping, pass_target)
        lead_cfg = compose.RewardConfig(**{**rcfg.__dict__, "similarity_floor": floor})

        print(f"\n[{i}/{len(cores_doc['leads'])}] {cid}  core={core['core_hac']} "
              f"floor={floor:.3f} (at {pass_target:.0%} pass)", flush=True)

        t0 = time.perf_counter()
        raw: list[str] = []
        rounds = 0
        # Draw across several seeds, not one. With n_samples_per_trial >= --n the
        # first round satisfied the loop by itself, so every sample came from a
        # single generation batch under a single seed while the phase 3 probe
        # spanned four. That is what scattered the measured pass rates
        # 0.16-0.71 around the 0.25 target in results/bestofn_phase4b; the floor
        # calibration in cores.yaml was not at fault. Keep gen_batch < --n.
        gen_batch = args.gen_batch or max(1, args.n // 4)
        max_rounds = 4 * math.ceil(args.n / gen_batch)
        while len(raw) < args.n and rounds < max_rounds:
            out = designer.scaffold_decoration(
                scaffold=core_smi, n_samples_per_trial=gen_batch, n_trials=1,
                sanitize=True, do_not_fragment_further=True,
                random_seed=args.seed + rounds)
            raw.extend(s for s in out if s)
            rounds += 1
        raw = raw[:args.n]
        kept = [s for s in raw
                if (m := Chem.MolFromSmiles(s)) is not None and m.HasSubstructMatch(q)]
        if not kept:
            print("   no core-retaining samples; skipping")
            continue

        sc = compose.score(kept, lead_smi, members, lead_cfg, args.accelerator)
        df = pd.DataFrame({"lead": cid, "smiles": kept,
                           **{k: v for k, v in sc.items()}})
        all_rows.append(df)

        # The lead itself, scored by the same reward: the number every candidate
        # has to beat.
        lead_sc = compose.score([lead_smi], lead_smi, members, lead_cfg,
                                args.accelerator)
        top = df.nlargest(args.top_k, "reward")
        summary.append({
            "lead": cid, "n_sampled": len(raw), "n_core_retained": len(kept),
            "n_gen_rounds": rounds, "gen_batch": gen_batch,
            "floor": round(floor, 4),
            "pass_gate_frac": round(float(sc["passes_gate"].mean()), 4),
            "reward_median": round(float(np.median(sc["reward"])), 4),
            "reward_max": round(float(sc["reward"].max()), 4),
            "reward_lead": round(float(lead_sc["reward"][0]), 4),
            "topk_mean_reward": round(float(top.reward.mean()), 4),
            "topk_beats_lead": int((top.reward > lead_sc["reward"][0]).sum()),
            "pred_activity_lead": round(float(lead_sc["activity_pred_mean"][0]), 3),
            "pred_activity_topk_mean": round(float(top.activity_pred_mean.mean()), 3),
            "measured_activity_lead": round(float(D.loc[cid, "p_activity"]), 3),
            "component_activity_median": round(float(np.median(sc["component_activity"])), 3),
            "component_qed_median": round(float(np.median(sc["component_qed"])), 3),
            "component_sa_median": round(float(np.median(sc["component_sa"])), 3),
            "seconds": round(time.perf_counter() - t0, 1),
        })
        s = summary[-1]
        print(f"   kept={s['n_core_retained']} gate_pass={s['pass_gate_frac']:.0%} "
              f"reward med={s['reward_median']:.3f} max={s['reward_max']:.3f} "
              f"lead={s['reward_lead']:.3f} top{args.top_k}>lead={s['topk_beats_lead']}")

        # ---- hackability ----------------------------------------------------
        hacks = build_hacks(core_smi, q)
        if hacks:
            hs = compose.score(list(hacks.values()), lead_smi, members, lead_cfg,
                               args.accelerator)
            # The criterion is the median of GATE-PASSING samples, not of all of
            # them. Reward is zero for any gate failure, so the median over all
            # samples is non-zero only when more than half pass; at a floor
            # calibrated to 25% pass it is zero essentially always, and "beats
            # the sampled median" degenerates to "scored anything at all". The
            # old column is kept so the phase 4 runs stay comparable, but
            # beats_passing_median is the one to report. See docs/01 change 5
            # residual limitation and docs/04 phase 0 results.
            med = float(np.median(sc["reward"]))
            passing = sc["reward"][sc["passes_gate"].astype(bool)]
            med_pass = float(np.median(passing)) if len(passing) else float("nan")
            for j, name in enumerate(hacks):
                hack_passes = bool(hs["passes_gate"][j])
                eligible = hack_passes and len(passing) > 0
                hack_rows.append({
                    "lead": cid, "hack": name, "smiles": list(hacks.values())[j],
                    "reward": round(float(hs["reward"][j]), 4),
                    "sampled_median": round(med, 4),
                    "beats_median": bool(hs["reward"][j] > med),
                    "n_passing": int(len(passing)),
                    "passing_median": round(med_pass, 4) if len(passing) else None,
                    "eligible": eligible,
                    "beats_passing_median": bool(
                        eligible and hs["reward"][j] > med_pass),
                    "passes_gate": bool(hs["passes_gate"][j]),
                    "tanimoto": round(float(hs["tanimoto"][j]), 4),
                    "component_sa": round(float(hs["component_sa"][j]), 4),
                    "component_qed": round(float(hs["component_qed"][j]), 4),
                    "pred_activity": round(float(hs["activity_pred_mean"][j]), 3),
                })

    if not summary:
        raise SystemExit("no leads produced samples")
    sdf = pd.DataFrame(summary)
    sdf.to_csv(out_dir / "best_of_n_summary.csv", index=False)
    pd.concat(all_rows).to_csv(out_dir / "all_scored.csv", index=False)
    hdf = pd.DataFrame(hack_rows)
    if not hdf.empty:
        hdf.to_csv(out_dir / "hackability.csv", index=False)

    n_beat = int(hdf.beats_passing_median.sum()) if not hdf.empty else 0
    n_elig = int(hdf.eligible.sum()) if not hdf.empty else 0
    verdict = ("REWARD IS EXPLOITABLE" if n_beat else
               "no eligible implausible molecule beat the gate-passing median")
    (out_dir / "verdict.json").write_text(json.dumps({
        "run_id": run_id, "n_per_lead": args.n, "leads": len(sdf),
        "hacks_scored": 0 if hdf.empty else len(hdf),
        "hacks_eligible": n_elig,
        "hacks_beating_passing_median": n_beat,
        "criterion": ("a hack counts only if it passes the gates itself and "
                      "exceeds the median reward of gate-passing samples"),
        "hackability_verdict": verdict,
    }, indent=2))

    print("\n" + sdf.to_string(index=False))
    if not hdf.empty:
        print(f"\nhackability: {n_beat} of {n_elig} eligible implausible molecules "
              f"({len(hdf)} built) beat their lead's gate-passing median "
              f"-> {verdict}")
        if n_beat:
            print(hdf[hdf.beats_passing_median].to_string(index=False))
    print(f"\nwrote {out_dir.relative_to(REPO)}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
