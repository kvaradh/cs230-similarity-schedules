#!/usr/bin/env python
"""Screen each lead's core SAFE encodings for whether the policy can decorate them.

    python scripts/screen_prompts.py --accelerator gpu

Writes configs/prompts.yaml: the surviving randomized SAFE encodings per lead.
Run this ONCE, before any arm, on the frozen policy. The surviving set is then
identical across arms by construction and cannot be tuned to an arm's outcome,
exactly like the floor calibration in docs/01 change 4.

Why it exists. Whether generation stays inside the core is a property of the
encoding, not of chance: on CHEMBL84347's core, 12 distinct encodings split 9
at 4/4 core retention and 3 at 0/4, with nothing between. A GRPO update samples
one prompt and draws G completions from it, so a bad encoding zeroes the entire
group. In the 30-update slice that wasted 4 of 30 updates and pushed the
dead-group rate from the predicted 17% to a measured 30%. Screening recovers
that, leaving only the gate-driven dead groups the (1-p)^G argument predicts.

Cheap on a GPU and slow on CPU, so it belongs in the pre-flight step on the
cluster rather than in each run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import yaml

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from rdkit import RDLogger  # noqa: E402

from src.policy.grpo import load_policy, screen_prompts  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cores", type=Path, default=REPO / "configs/cores.yaml")
    ap.add_argument("--out", type=Path, default=REPO / "configs/prompts.yaml")
    ap.add_argument("--leads", nargs="*", default=None,
                    help="default: every lead in cores.yaml")
    ap.add_argument("--n-candidates", type=int, default=64)
    ap.add_argument("--n-probe", type=int, default=4)
    ap.add_argument("--max-new-tokens", type=int, default=72)
    ap.add_argument("--threshold", type=float, default=1.0,
                    help="required core-retention fraction; 1.0 because the "
                         "measured split is 4/4 or 0/4, not graded")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-kept", type=int, default=8,
                    help="fail loudly rather than train on too few prompts")
    ap.add_argument("--run-id", default="prompt_screen")
    args = ap.parse_args()

    cores = yaml.safe_load(args.cores.read_text())["leads"]
    leads = args.leads or list(cores)
    out_dir = REPO / "results" / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    policy = load_policy()
    doc: dict = {
        "_provenance": {
            "script": "scripts/screen_prompts.py",
            "cores": str(args.cores.relative_to(REPO)),
            "n_candidates": args.n_candidates, "n_probe": args.n_probe,
            "threshold": args.threshold, "seed": args.seed,
            "note": ("Surviving randomized SAFE encodings per lead, screened on "
                     "the FROZEN policy for core retention. Identical across "
                     "arms by construction. Regenerate if cores.yaml changes."),
        },
        "leads": {},
    }
    report, failures = [], []
    for i, cid in enumerate(leads, 1):
        if cid not in cores:
            failures.append(f"{cid} not in cores.yaml"); continue
        t0 = time.perf_counter()
        res = screen_prompts(policy, cores[cid]["core_smiles"],
                             n_candidates=args.n_candidates,
                             n_probe=args.n_probe,
                             max_new_tokens=args.max_new_tokens,
                             threshold=args.threshold, seed=args.seed)
        dt = time.perf_counter() - t0
        frac = res["n_kept"] / max(res["n_distinct"], 1)
        print(f"[{i}/{len(leads)}] {cid}: kept {res['n_kept']}/{res['n_distinct']} "
              f"({frac:.0%}) in {dt:.0f}s", flush=True)
        if res["n_kept"] < args.min_kept:
            failures.append(f"{cid}: only {res['n_kept']} usable prompts "
                            f"(min {args.min_kept})")
        doc["leads"][cid] = {"prompts": res["kept"], "n_kept": res["n_kept"],
                             "n_distinct": res["n_distinct"]}
        report.append({"lead": cid, **{k: res[k] for k in
                       ("n_distinct", "n_kept", "n_rejected")},
                       "kept_frac": round(frac, 3), "seconds": round(dt, 1),
                       "rejected": res["rejected"]})

    def shown(path: Path) -> str:
        """Repo-relative where possible; --out may point outside it."""
        try:
            return str(path.relative_to(REPO))
        except ValueError:
            return str(path)

    (out_dir / "screen_report.json").write_text(json.dumps(report, indent=2))
    args.out.write_text(yaml.safe_dump(doc, sort_keys=False, width=100))
    print(f"\nwrote {shown(args.out)} and {shown(out_dir / 'screen_report.json')}")
    if failures:
        print("\nPROBLEMS")
        for f in failures:
            print(f"  - {f}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
