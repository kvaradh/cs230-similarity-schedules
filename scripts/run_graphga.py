#!/usr/bin/env python
"""One Graph-GA baseline run: one lead, one seed, the project's own reward.

    python scripts/run_graphga.py --lead CHEMBL84347 --seed 0

WHY THIS BASELINE EXISTS. best-of-N isolates whether TRAINING helps, using the
same generator the arms start from. It cannot say whether an RL policy is the
right tool at all. Graph-GA is a different family of optimizer -- no policy, no
pretraining, no gradients -- and the standard strong baseline in this
literature. If it matches curriculum-GRPO at equal oracle budget, the schedule
result is a claim about GRPO rather than about lead optimization, and the
report should say so.

WHAT IS HELD IDENTICAL to the trained arms:

  * the lead, from configs/evaluation_leads.txt via data/processed
  * the reward: src.reward.compose.score, same weights, same uncertainty
    penalty, same structural-alert gate
  * the similarity gate, at the SHARED EVALUATION FLOOR read from the arm
    runs' summary.json -- the same quantile fixed@p0.25 trains at, so Graph-GA
    is that arm's external counterpart
  * the oracle budget: 20,000 reward evaluations, GRPO's 1,250 updates x group
    size 16. mol_ga caches on SMILES so its 20,000 are DISTINCT molecules
    while GRPO's include duplicates; the budget is generous to the baseline on
    purpose.
  * the candidate schema, so compute_endpoint.py consumes this run exactly as
    it consumes an arm, under arm_label "Graph-GA"

WHAT IS NOT HELD IDENTICAL, and must not be: there is no floor SCHEDULE. Graph
-GA is the non-RL control, not a ninth arm.

Reads: configs/graphga.yaml, configs/data.yaml, the reward config the graphga
config names, the processed activity table, the frozen surrogate ensemble, and
results/arm_*/summary.json -- for the shared evaluation floor, which is read
rather than re-derived (see eval_floor_for below). Writes, into
results/<run_id>/: candidates_<checkpoint_label>.csv in the same schema an arm
writes, so compute_endpoint.py and graphga_contrast.py consume it as an arm;
trace.csv (the GA's per-generation best and population statistics);
summary.json; and copies of graphga.yaml and reward.yaml as the record of what
produced the run.
"""

from __future__ import annotations

import argparse
import glob
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.baseline import graph_ga  # noqa: E402
from src.reward import compose  # noqa: E402
from src.surrogate import dmpnn  # noqa: E402


def eval_floor_for(lead: str) -> float:
    """The lead's shared evaluation floor, read from the arm runs.

    Read rather than re-derived, for the reason bestofn_candidates.py reads it:
    the floor is a quantile of a sampled distribution, so re-deriving it here
    would produce a floor that differs from the one the arms were judged at by
    a little, and every cross-arm comparison would then be at two thresholds.
    """
    vals: list[float] = []
    for f in sorted(glob.glob(str(REPO / "results/arm_*/summary.json"))):
        try:
            s = json.loads(Path(f).read_text())
        except json.JSONDecodeError:
            continue
        if s.get("lead") == lead and s.get("evaluation_filter_floor") is not None:
            vals.append(float(s["evaluation_filter_floor"]))
    if not vals:
        raise SystemExit(
            f"FAILED: no arm run reports an evaluation_filter_floor for {lead}. "
            "Graph-GA must be gated at the same floor the arms are judged at, "
            "and inventing one here would make every comparison a comparison "
            "at two thresholds.")
    uniq = sorted({round(v, 6) for v in vals})
    if len(uniq) > 1:
        raise SystemExit(
            f"FAILED: arm runs disagree on {lead}'s evaluation floor: {uniq}. "
            "That is a real inconsistency upstream, not something to average.")
    return uniq[0]


def lead_smiles(lead: str, data_cfg: dict) -> str:
    D = pd.read_csv(REPO / ("data/processed/%s_%s.csv" % (
        data_cfg["target"]["chembl_id"], data_cfg["primary_endpoint"])))
    D = D.set_index("molecule_chembl_id")
    if lead not in D.index:
        raise SystemExit(f"FAILED: {lead} is not in data/processed")
    return str(D.loc[lead, "smiles"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--lead", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--config", type=Path, default=REPO / "configs/graphga.yaml")
    ap.add_argument("--surrogate-run", default=None,
                    help="overrides the config; the config is the record")
    ap.add_argument("--accelerator", default="cpu")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--max-seconds", type=int, default=None,
                    help="override the config's wall-clock ceiling; used to "
                         "prove the ceiling fires and still writes artifacts")
    ap.add_argument("--max-evaluations", type=int, default=None,
                    help="override the config's budget. For smoke tests only; "
                         "summary.json records the value actually used, so a "
                         "slice cannot be mistaken for a production run.")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    gacfg = graph_ga.GAConfig.from_yaml(cfg)
    if args.max_evaluations is not None:
        gacfg.max_evaluations = args.max_evaluations
    if args.max_seconds is not None:
        gacfg.max_seconds = args.max_seconds
    rcfg_path = REPO / cfg["reward_config"]
    dcfg = yaml.safe_load((REPO / cfg["data_config"]).read_text())
    rcfg = compose.RewardConfig.from_yaml(yaml.safe_load(rcfg_path.read_text()))
    sur = args.surrogate_run or cfg["surrogate_run"]

    run_id = args.run_id or f"graphga_s{args.seed}_{args.lead}"
    out = REPO / "results" / run_id
    out.mkdir(parents=True, exist_ok=True)

    floor = eval_floor_for(args.lead)
    lead_smi = lead_smiles(args.lead, dcfg)
    members = dmpnn.load_ensemble(REPO / "results" / sur / "members")

    # The reward Graph-GA optimizes IS the arms' reward, gated at the shared
    # evaluation floor. Nothing about the objective differs.
    rcfg_eval = compose.RewardConfig(
        **{**rcfg.__dict__, "similarity_floor": floor})

    n_calls = {"batches": 0, "molecules": 0}

    def reward_fn(smis):
        smis = list(smis)
        if not smis:
            return []
        n_calls["batches"] += 1
        n_calls["molecules"] += len(smis)
        sc = compose.score(smis, lead_smi, members, rcfg_eval, args.accelerator)
        return [float(x) for x in sc["reward"]]

    print(f"[graphga] {args.lead} s{args.seed}  floor {floor:.4f}  "
          f"budget {gacfg.max_evaluations} evals "
          f"(pop {gacfg.population_size}, offspring "
          f"{gacfg.offspring_size}/generation; generations derived from the "
          "measured cost of seeding)")
    t0 = time.time()
    res = graph_ga.run(lead_smi, reward_fn, gacfg, args.seed)
    secs = time.time() - t0
    for n in res.notes:
        print(f"  [warn] {n}")

    # --- trace ---------------------------------------------------------------
    tr = pd.DataFrame(res.generations)
    tr.insert(0, "generation", range(len(tr)))
    # NOT a cumsum of num_func_eval. mol_ga's num_func_eval is ALREADY
    # cumulative within a chunk, so summing it produced 397,509 "evaluations"
    # on a run that made 7,022 -- a number that would have gone into the report
    # as evidence the budget was spent. It is also mol_ga's own cache count,
    # which excludes the seeding calls, so it is renamed rather than reused as
    # the budget figure. summary.json's unique_evaluations is authoritative.
    tr = tr.rename(columns={"num_func_eval": "molga_cache_misses_in_chunk"})
    tr.to_csv(out / "trace.csv", index=False)

    # --- candidates, in the arms' schema -------------------------------------
    # The final population, not a reward-ranked subset of it: conditioning the
    # candidate set on the quantity being over-optimized is the mistake
    # docs/01 change 7 records for the oracle subset.
    pop = [s for _, s in res.population]
    sc = compose.score(pop, lead_smi, members, rcfg_eval, args.accelerator)
    df = pd.DataFrame({"smiles": pop, **{k: v for k, v in sc.items()}})
    df.insert(0, "run_id", run_id)
    df.insert(1, "arm_label", "Graph-GA")
    df.insert(2, "checkpoint", cfg["candidates"]["checkpoint_label"])
    df.insert(3, "lead", args.lead)
    df.insert(4, "seed", args.seed)
    df["passes_eval_filter"] = df["tanimoto"] >= floor
    df["eval_filter_floor"] = floor

    # Same reproducible random oracle subset the arms get, so the superseded
    # pooled random-25 endpoint stays computable for this baseline too (that
    # robustness check is a condition of docs/01 change 7).
    df["oracle_sample"] = False
    elig = df.index[df.passes_eval_filter & df.valid & ~df.structural_alert]
    if len(elig):
        rng = np.random.default_rng(args.seed * 7919 + 2 * 104729)
        pick = rng.choice(elig, size=min(25, len(elig)), replace=False)
        df.loc[pick, "oracle_sample"] = True
    df.to_csv(out / f"candidates_{cfg['candidates']['checkpoint_label']}.csv",
              index=False)

    # --- summary + a copy of every config that produced it -------------------
    best = max((v for v, _ in res.population), default=0.0)
    summary = {
        "run_id": run_id, "arm": "graph-ga", "arm_label": "Graph-GA",
        "lead": args.lead, "seed": args.seed,
        "implementation": cfg["implementation"],
        "evaluation_filter_floor": round(floor, 4),
        "similarity_floor": round(floor, 4),
        "budget_evaluations": gacfg.max_evaluations,
        "unique_evaluations": res.unique_evaluations,
        "seed_population_evaluations": res.seed_cost,
        "generations_run": res.planned_generations,
        "continuation_chunks": res.chunks,
        # Which bound actually ended the search. "budget" / "converged" mean
        # the baseline was given everything it could use; "time" or "cap" mean
        # it was cut off, which changes how the comparison must be read.
        "stopped_on": res.stopped_on,
        "ga_seconds": res.seconds,
        "max_seconds": gacfg.max_seconds,
        "reward_proposals_incl_duplicates": res.proposals,
        "budget_fraction_used": round(
            res.unique_evaluations / max(gacfg.max_evaluations, 1), 4),
        "reward_fn_batches": n_calls["batches"],
        "reward_fn_molecules_incl_duplicates": n_calls["molecules"],
        "generations": len(res.generations),
        "population_size": gacfg.population_size,
        "offspring_size": gacfg.offspring_size,
        "init_population_size": res.init_size,
        "init_gate_passing": res.init_gate_pass,
        "best_reward": float(best),
        "mean_reward_final_population": float(
            np.mean([v for v, _ in res.population])) if res.population else 0.0,
        "pass_rate_final_population": float(
            np.mean([v > 0 for v, _ in res.population])) if res.population else 0.0,
        "n_candidates": int(len(df)),
        "n_passing_eval_filter": int(df.passes_eval_filter.sum()),
        "n_distinct_candidates": int(df.smiles.nunique()),
        "surrogate_run": sur,
        "seconds": round(secs, 1),
        "notes": res.notes,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    shutil.copy(args.config, out / "graphga.yaml")
    shutil.copy(rcfg_path, out / "reward.yaml")

    print(f"[ok] {args.lead} s{args.seed}: {res.unique_evaluations} unique "
          f"evals of {gacfg.max_evaluations}, best reward {best:.4f}, "
          f"{summary['n_passing_eval_filter']}/{len(df)} pass the eval filter, "
          f"{secs:.0f}s -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
