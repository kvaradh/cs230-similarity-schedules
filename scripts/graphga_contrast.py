#!/usr/bin/env python
"""Contrast the Graph-GA control against the trained arms, four ways.

    python scripts/graphga_contrast.py \
        --candidates 'results/arm_*/candidates_final.csv' \
                     'results/graphga_s*_CHEMBL*/candidates_final.csv' \
        --rank-change results/endpoint_with_baseline/rank_change.csv \
        --endpoint-with-baseline results/endpoint_with_baseline/endpoint.json \
        --endpoint-primary results/endpoint_primary/endpoint.json

The two endpoint arguments are different runs and are not interchangeable:
--endpoint-with-baseline is the pool that contains Graph-GA's molecules, which
is the only pool in which the baseline has a rank at all, and
--endpoint-primary is the arms-only pre-registered run, carried here so the
shift between the two pools is visible rather than silent. Passing the same
file twice would report a zero shift that is an artifact of the arguments.

`compute_endpoint.py` answers the pre-registered question (curriculum vs fixed,
under a held-out oracle). It does not answer the question a reader asks about
the *baseline*, because the baseline is not another arm: it optimizes the same
reward through a different search, over a different action space, and offers a
different number of molecules. Reporting "the GA won" or "the GA lost" from a
single mean would be wrong in either direction.

So this script measures the four things that decide how the comparison reads,
and writes them into one artifact:

1. **The shared objective.** Best reward found per (lead, seed) cell. This is
   the one quantity both methods were pointed at, so it is the comparison that
   needs no translation. Paired per lead, seeds averaged first.

2. **The draw-count correction.** The GA reports its converged population of
   `population_size` molecules; an arm reports the distinct survivors of 400
   stochastic draws, which mode collapse reduces to ~38. A maximum over more
   draws is larger for free, so the GA is subsampled to the arms' distinct
   count and the contrast recomputed. If the gap survives, it is not a
   draw-count artifact.

3. **The action space.** The arms decorate a committed core at fixed attachment
   points, so core retention is 100% by construction. The GA's operators mutate
   the whole graph and are bounded only by the Tanimoto floor. Core retention of
   each cell's best molecule says whether the GA used that freedom -- i.e.
   whether the two methods were solving the same problem at all.

4. **The oracle.** Mean rank change per arm under each scorer, paired against
   the baseline, read from an endpoint run's `rank_change.csv` rather than
   recomputed, so this script cannot disagree with the endpoint.

Nothing here restates the primary endpoint. The primary is arms-only by
design (docs/04: adding the baseline's molecules moves every arm's percentile),
and the two pools are reported side by side so the shift is visible rather than
silent.

Reads: the candidate CSVs matched by --candidates (globbed internally, so
quote the patterns), the endpoint run's rank_change.csv and the two
endpoint.json files, configs/cores.yaml and configs/graphga.yaml. Writes, into
<results-root>/<run_id>/: contrast.json (all four measurements -- this is the
artifact every baseline-vs-arm claim should be quoted from, not a single row of
the table), summary.md (the same thing readable), and copies of cores.yaml and
graphga.yaml.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import shutil
import statistics
import random
from collections import defaultdict
from pathlib import Path


def _truthy(s: str) -> bool:
    return str(s).strip().lower() in {"true", "1", "yes"}


def load_cells(patterns: list[str], checkpoint: str) -> dict:
    """(arm, lead, seed) -> {std_smiles: reward} for eval-filter survivors.

    Keyed on `std_smiles`, not `smiles`: the Tanimoto gate acts on the
    standardized parent, so `passes_eval_filter` is a property of that parent
    and the raw decode would count one molecule twice (docs/04).
    """
    cells: dict = defaultdict(dict)
    extra: dict = defaultdict(lambda: defaultdict(list))
    files: list[str] = []
    for p in patterns:
        files.extend(sorted(glob.glob(p)))
    if not files:
        raise SystemExit(f"no candidate files matched: {patterns}")
    for path in files:
        with open(path) as fh:
            for r in csv.DictReader(fh):
                if r["checkpoint"] != checkpoint:
                    continue
                if not _truthy(r["passes_eval_filter"]):
                    continue
                key = (r["arm_label"], r["lead"], r["seed"])
                cells[key][r["std_smiles"]] = float(r["reward"])
                extra[r["arm_label"]]["tanimoto"].append(float(r["tanimoto"]))
                extra[r["arm_label"]]["reward"].append(float(r["reward"]))
    return cells, extra, len(files)


def core_patterns(cores_yaml: Path) -> dict:
    """lead -> SMARTS for the committed core, dummy atoms matching any atom.

    Parsed as SMARTS, not SMILES: the committed cores carry `*` attachment
    points, and as SMARTS a `*` matches any atom, which is the same convention
    the reward's core-retention check uses.
    """
    import yaml
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    cfg = yaml.safe_load(open(cores_yaml))
    out = {}
    for lead, v in cfg["leads"].items():
        m = Chem.MolFromSmarts(v["core_smiles"])
        if m is None:
            raise SystemExit(f"core for {lead} will not parse as SMARTS")
        out[lead] = m
    return out


def paired(per_arm: dict, baseline: str) -> dict:
    """Wilcoxon on per-lead differences, arm minus baseline. Seeds averaged first."""
    from scipy import stats
    leads = sorted(per_arm[baseline])
    out = {}
    for arm in sorted(per_arm):
        if arm == baseline:
            continue
        if set(per_arm[arm]) != set(leads):
            out[arm] = {"error": "lead set mismatch"}
            continue
        d = [per_arm[arm][l] - per_arm[baseline][l] for l in leads]
        out[arm] = {
            "n_leads": len(d),
            "mean_difference": statistics.mean(d),
            "median_difference": statistics.median(d),
            "wilcoxon_p": float(stats.wilcoxon(d).pvalue),
            "leads_favouring_arm": sum(x > 0 for x in d),
            "per_lead_difference": {l: per_arm[arm][l] - per_arm[baseline][l]
                                    for l in leads},
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--candidates", nargs="+", required=True)
    ap.add_argument("--rank-change", required=True,
                    help="rank_change.csv from the endpoint run that INCLUDES the baseline")
    ap.add_argument("--endpoint-with-baseline", required=True,
                    help="endpoint.json from that same run")
    ap.add_argument("--endpoint-primary", required=True,
                    help="endpoint.json from the arms-only pre-registered run")
    ap.add_argument("--cores", default="configs/cores.yaml")
    ap.add_argument("--graphga-config", default="configs/graphga.yaml")
    ap.add_argument("--baseline-arm", default="Graph-GA")
    ap.add_argument("--reference-arm", default="curriculum-linear",
                    help="arm whose distinct-molecule count the baseline is subsampled to")
    ap.add_argument("--checkpoint", default="final")
    ap.add_argument("--subsample-reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--run-id", default="graphga_contrast")
    ap.add_argument("--results-root", default="results")
    args = ap.parse_args()

    from rdkit import Chem

    out_dir = Path(args.results_root) / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    cells, extra, n_files = load_cells(args.candidates, args.checkpoint)
    patt = core_patterns(Path(args.cores))
    base = args.baseline_arm

    arms = sorted({a for a, _, _ in cells})
    if base not in arms:
        raise SystemExit(f"baseline arm {base!r} not present; saw {arms}")

    # --- 1. shared objective: best reward per cell -------------------------
    best_by_lead: dict = defaultdict(lambda: defaultdict(list))
    distinct: dict = defaultdict(list)
    for (arm, lead, seed), d in cells.items():
        best_by_lead[arm][lead].append(max(d.values()))
        distinct[arm].append(len(d))
    best_per_lead = {a: {l: statistics.mean(v) for l, v in d.items()}
                     for a, d in best_by_lead.items()}

    # --- 2. draw-count correction ------------------------------------------
    target = int(round(statistics.mean(distinct[args.reference_arm])))
    rng = random.Random(args.seed)
    sub_acc: dict = defaultdict(list)
    for _ in range(args.subsample_reps):
        per_lead: dict = defaultdict(list)
        for (arm, lead, seed), d in cells.items():
            if arm != base:
                continue
            vals = list(d.values())
            k = min(target, len(vals))
            per_lead[lead].append(max(rng.sample(vals, k)))
        for lead, v in per_lead.items():
            sub_acc[lead].append(statistics.mean(v))
    sub_base = {l: statistics.mean(v) for l, v in sub_acc.items()}
    best_sub = {a: v for a, v in best_per_lead.items() if a != base}
    best_sub[base] = sub_base

    # --- 3. action space: core retention of each cell's best molecule ------
    retention: dict = defaultdict(lambda: [0, 0])
    for (arm, lead, seed), d in cells.items():
        smi = max(d, key=d.get)
        mol = Chem.MolFromSmiles(smi)
        # HasSubstructMatch, not validity, and here that is the finding itself:
        # a molecule RDKit parses fine can have lost the committed core
        # (CLAUDE.md), and the GA's graph operators do exactly that while
        # staying above the Tanimoto floor. So this line is what shows a
        # Tanimoto floor does not enforce scaffold retention. It must stay a
        # substructure test on the per-lead core query -- counting parseable
        # molecules, or testing similarity again, would report 100% retention
        # for both methods and erase the result.
        ok = bool(mol is not None and mol.HasSubstructMatch(patt[lead]))
        retention[arm][0] += ok
        retention[arm][1] += 1

    # --- 4. oracle: mean rank change, read from the endpoint ---------------
    rc_rows = list(csv.DictReader(open(args.rank_change)))
    rc: dict = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for r in rc_rows:
        rc[r["scorer"]][r["arm_label"]][r["lead"]].append(float(r["rank_change"]))
    oracle = {}
    for scorer in sorted(rc):
        per_arm = {a: {l: statistics.mean(v) for l, v in d.items()}
                   for a, d in rc[scorer].items()}
        oracle[scorer] = {
            "mean_rank_change": {a: statistics.mean(d.values())
                                 for a, d in per_arm.items()},
            "paired_vs_baseline": paired(per_arm, base),
        }

    ep_base = json.load(open(args.endpoint_with_baseline))
    ep_prim = json.load(open(args.endpoint_primary))

    report = {
        "run_id": args.run_id,
        "baseline_arm": base,
        "checkpoint": args.checkpoint,
        "n_candidate_files": n_files,
        "n_cells": {a: len(distinct[a]) for a in arms},
        "distinct_molecules_per_cell": {a: statistics.mean(distinct[a]) for a in arms},
        "mean_tanimoto_to_lead": {a: statistics.mean(extra[a]["tanimoto"]) for a in arms},
        "mean_reward_all_survivors": {a: statistics.mean(extra[a]["reward"]) for a in arms},
        "shared_objective": {
            "mean_best_reward_per_cell": {
                a: statistics.mean(x for v in best_by_lead[a].values() for x in v)
                for a in arms},
            "paired_vs_baseline": paired(best_per_lead, base),
        },
        "draw_count_corrected": {
            "subsampled_to_n_distinct": target,
            "reference_arm": args.reference_arm,
            "replicates": args.subsample_reps,
            "baseline_best_reward_subsampled": statistics.mean(sub_base.values()),
            "baseline_best_reward_full": statistics.mean(
                x for v in best_by_lead[base].values() for x in v),
            "paired_vs_baseline": paired(best_sub, base),
        },
        "action_space": {
            "best_molecule_retains_committed_core": {
                a: {"n": retention[a][1], "retained": retention[a][0],
                    "fraction": retention[a][0] / retention[a][1]}
                for a in arms},
        },
        "oracle": oracle,
        "oracle_agreement": ep_base.get("logp_baseline"),
        "pool_shift": {
            "note": ("the primary is a percentile within the pool scored for that "
                     "lead, so adding the baseline's molecules moves every arm's "
                     "percentile; both pools are reported so the shift is visible"),
            "arms_only": {
                "distinct_total": ep_prim.get("coverage_distinct_total"),
                "primary_boltz": ep_prim.get("primary_boltz"),
                "primary_vina": ep_prim.get("primary_vina"),
            },
            "with_baseline": {
                "distinct_total": ep_base.get("coverage_distinct_total"),
                "primary_boltz": ep_base.get("primary_boltz"),
                "primary_vina": ep_base.get("primary_vina"),
            },
        },
    }

    (out_dir / "contrast.json").write_text(json.dumps(report, indent=2))
    for src in (args.graphga_config, args.cores):
        if Path(src).exists():
            shutil.copy(src, out_dir / Path(src).name)

    # human-readable summary alongside the JSON
    lines = [f"# Graph-GA contrast ({args.run_id})", "",
             f"baseline arm: {base}   checkpoint: {args.checkpoint}", ""]
    lines.append(f"{'arm':22s} {'cells':>5s} {'distinct':>8s} {'tanimoto':>9s} "
                 f"{'best rew':>9s} {'core kept':>10s}")
    for a in arms:
        lines.append(
            f"{a:22s} {len(distinct[a]):5d} "
            f"{statistics.mean(distinct[a]):8.1f} "
            f"{statistics.mean(extra[a]['tanimoto']):9.4f} "
            f"{report['shared_objective']['mean_best_reward_per_cell'][a]:9.4f} "
            f"{100.0 * retention[a][0] / retention[a][1]:9.1f}%")
    lines += ["", "## paired per-lead, arm minus baseline", ""]
    for label, block in (("best reward", report["shared_objective"]["paired_vs_baseline"]),
                         (f"best reward, subsampled to n={target}",
                          report["draw_count_corrected"]["paired_vs_baseline"])):
        lines.append(f"### {label}")
        for a, v in block.items():
            if "error" in v:
                lines.append(f"  {a:22s} {v['error']}")
                continue
            lines.append(f"  {a:22s} {v['mean_difference']:+9.4f}  p={v['wilcoxon_p']:.4f}  "
                         f"leads favouring arm {v['leads_favouring_arm']}/{v['n_leads']}")
        lines.append("")
    for scorer, blk in oracle.items():
        lines.append(f"### rank change, {scorer}")
        for a, v in sorted(blk["mean_rank_change"].items()):
            lines.append(f"  {a:22s} {v:+9.4f}")
        lines.append("")
        for a, v in blk["paired_vs_baseline"].items():
            if "error" in v:
                continue
            lines.append(f"  {a:22s} {v['mean_difference']:+9.4f}  p={v['wilcoxon_p']:.4f}  "
                         f"leads favouring arm {v['leads_favouring_arm']}/{v['n_leads']}")
        lines.append("")
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[ok] wrote {out_dir}/contrast.json and summary.md")


if __name__ == "__main__":
    main()
