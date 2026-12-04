#!/usr/bin/env python
"""Phase 2 entry point: train the surrogate and its baselines, evaluate held out.

    python scripts/train_surrogate.py --config configs/surrogate.yaml

Trains a 5-member Chemprop D-MPNN ensemble plus ECFP4 ridge and ECFP4 random
forest on the scaffold-disjoint split, then reports RMSE and Spearman on the
test split and the ensemble uncertainty calibration table.

The surrogate is the reward model and is frozen after this (docs/00-project-overview.md). It
never sees policy output and nothing the policy does updates it.

Outputs land in results/<run_id>/ with a copy of the config.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.surrogate import baselines, dmpnn, evaluate  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in r] for r in df.itertuples(index=False, name=None)]
    w = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c)
         for i, c in enumerate(cols)]
    head = "| " + " | ".join(c.ljust(x) for c, x in zip(cols, w)) + " |"
    rule = "|" + "|".join("-" * (x + 2) for x in w) + "|"
    body = ["| " + " | ".join(v.ljust(x) for v, x in zip(r, w)) + " |" for r in rows]
    return "\n".join([head, rule, *body])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/surrogate.yaml")
    ap.add_argument("--data-config", type=Path, default=REPO_ROOT / "configs/data.yaml")
    ap.add_argument("--endpoint", default=None, help="default: data.yaml primary_endpoint")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--accelerator", default="cpu", choices=["cpu", "gpu", "mps"])
    ap.add_argument(
        "--smoke",
        action="store_true",
        help="short run for wiring checks: few epochs, small ensemble, small forest",
    )
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    dcfg = yaml.safe_load(args.data_config.read_text())
    endpoint = args.endpoint or dcfg["primary_endpoint"]
    target = dcfg["target"]["chembl_id"]

    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)

    run_id = args.run_id or f"surrogate_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"
    results_dir = REPO_ROOT / "results" / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    for c in (args.config, args.data_config):
        (results_dir / c.name).write_text(c.read_text())

    data_path = REPO_ROOT / f"data/processed/{target}_{endpoint}.csv"
    if not data_path.exists():
        raise FileNotFoundError(
            f"{data_path} not found -- run scripts/prepare_data.py first"
        )
    df = pd.read_csv(data_path)

    if (df.split == "eval_lead").sum() == 0:
        print(
            "  WARNING: no eval_lead rows in this split. The evaluation leads are\n"
            "  not held out yet (docs/03-open-questions.md item 1), so these numbers\n"
            "  are a wiring check, not the milestone result."
        )

    parts = {k: df[df.split == k] for k in ("train", "val", "test")}
    for k, v in parts.items():
        if v.empty:
            raise ValueError(f"split '{k}' is empty in {data_path}")
    # The near-lead set is the regime the reward actually operates in: analogs
    # of the evaluation leads, held out alongside them. Separate from the
    # scaffold-disjoint test split, which measures unfamiliar chemistry.
    near = df[df.split == "near_lead"]
    print(f"run_id {run_id} | endpoint {endpoint} | "
          + " ".join(f"{k}={len(v)}" for k, v in parts.items()))

    Xs = {k: v.smiles.tolist() for k, v in parts.items()}
    ys = {k: v.p_activity.to_numpy(dtype=float) for k, v in parts.items()}
    if not near.empty:
        Xs["near_lead"] = near.smiles.tolist()
        ys["near_lead"] = near.p_activity.to_numpy(dtype=float)
        print(f"  near-lead set: {len(near)} analogs of the evaluation leads")

    ens_size = 2 if args.smoke else int(cfg["ensemble_size"])
    mcfg = dmpnn.DMPNNConfig.from_yaml(cfg)
    if args.smoke:
        mcfg.epochs, mcfg.patience = 3, 2

    rows: list[dict] = []

    # ---- baselines ----------------------------------------------------------
    print("\n[1/3] ECFP4 baselines")
    fps = {k: baselines.ecfp4(v) for k, v in Xs.items()}
    near_rows: list[dict] = []
    ridge = baselines.fit_ridge(fps["train"], ys["train"], seed)
    rows.append({"method": "Ridge + ECFP4",
                 **evaluate.metrics(ys["test"], ridge.predict(fps["test"]))})
    rf = baselines.fit_random_forest(
        fps["train"], ys["train"], seed, n_estimators=50 if args.smoke else 500
    )
    rows.append({"method": "Random forest + ECFP4",
                 **evaluate.metrics(ys["test"], rf.predict(fps["test"]))})
    if "near_lead" in fps:
        near_rows.append({"method": "Ridge + ECFP4",
            **evaluate.metrics(ys["near_lead"], ridge.predict(fps["near_lead"]))})
        near_rows.append({"method": "Random forest + ECFP4",
            **evaluate.metrics(ys["near_lead"], rf.predict(fps["near_lead"]))})
    for r in rows:
        print(f"    {r['method']:<24} RMSE {r['rmse']:.3f}  Spearman {r['spearman']:.3f}")

    # ---- D-MPNN ensemble ----------------------------------------------------
    print(f"\n[2/3] D-MPNN ensemble ({ens_size} members)")
    seeds = [seed + i for i in range(ens_size)]
    members = dmpnn.train_ensemble(
        Xs["train"], ys["train"], Xs["val"], ys["val"], mcfg, seeds, args.accelerator
    )
    per_member = [dmpnn.predict(m, Xs["test"], args.accelerator) for m in members]
    single = evaluate.metrics(ys["test"], per_member[0])
    rows.append({"method": "D-MPNN, single", **single})
    mean = np.mean(per_member, axis=0)
    std = np.std(per_member, axis=0)
    rows.append({"method": f"D-MPNN, {ens_size}-ensemble",
                 **evaluate.metrics(ys["test"], mean)})
    near_mean = near_std = None
    if "near_lead" in Xs:
        near_per = [dmpnn.predict(m, Xs["near_lead"], args.accelerator)
                    for m in members]
        near_mean = np.mean(near_per, axis=0)
        near_std = np.std(near_per, axis=0)
        near_rows.append({"method": "D-MPNN, single",
            **evaluate.metrics(ys["near_lead"], near_per[0])})
        near_rows.append({"method": f"D-MPNN, {ens_size}-ensemble",
            **evaluate.metrics(ys["near_lead"], near_mean)})
    for r in rows[-2:]:
        print(f"    {r['method']:<24} RMSE {r['rmse']:.3f}  Spearman {r['spearman']:.3f}")

    # Persist the frozen reward model so phase 4 scores with THIS surrogate
    # rather than retraining a different one.
    dmpnn.save_ensemble(members, results_dir / "members")
    print(f"    saved {ens_size} members to {results_dir.name}/members/")

    # ---- calibration --------------------------------------------------------
    print("\n[3/3] uncertainty calibration")
    cal = evaluate.calibration_table(ys["test"], mean, std)
    summary = evaluate.calibration_summary(ys["test"], mean, std)
    print(cal.to_string(index=False))
    print(f"    Spearman(ensemble std, |error|) = "
          f"{summary['spearman_std_vs_abs_error']}  -> {summary['verdict']}")

    table = pd.DataFrame(rows)[["method", "rmse", "mae", "spearman", "n"]]
    table.to_csv(results_dir / "held_out_metrics.csv", index=False)
    near_table = None
    if near_rows:
        near_table = pd.DataFrame(near_rows)[["method", "rmse", "mae", "spearman", "n"]]
        near_table.to_csv(results_dir / "near_lead_metrics.csv", index=False)
        print("\n  near-lead set (analogs of the evaluation leads):")
        for r in near_rows:
            print(f"    {r['method']:<24} RMSE {r['rmse']:.3f}  "
                  f"Spearman {r['spearman']:.3f}")
        pd.DataFrame({
            "molecule_chembl_id": near.molecule_chembl_id.tolist(),
            "smiles": Xs["near_lead"], "y_true": ys["near_lead"],
            "y_pred_mean": near_mean, "y_pred_std": near_std,
        }).to_csv(results_dir / "near_lead_predictions.csv", index=False)
    cal.to_csv(results_dir / "calibration.csv", index=False)
    pd.DataFrame({
        "smiles": Xs["test"], "y_true": ys["test"],
        "y_pred_mean": mean, "y_pred_std": std,
    }).to_csv(results_dir / "test_predictions.csv", index=False)
    (results_dir / "calibration_summary.json").write_text(json.dumps(summary, indent=2))

    provisional = args.smoke or (df.split == "eval_lead").sum() == 0
    lines = [
        f"# Surrogate held-out performance -- run `{run_id}`", "",
        f"- endpoint: **{endpoint}** (scaffold-disjoint split)",
        f"- train/val/test: {len(parts['train'])}/{len(parts['val'])}/{len(parts['test'])}",
        f"- ensemble members: {ens_size} | seeds {seeds}",
        f"- accelerator: {args.accelerator}",
        f"- eval leads held out: {int((df.split == 'eval_lead').sum())}",
        "",
    ]
    if provisional:
        lines += [
            "> **PROVISIONAL.** "
            + ("Smoke run (reduced epochs/ensemble). " if args.smoke else "")
            + ("Evaluation leads are not held out yet, so the training set still "
               "contains them. " if (df.split == 'eval_lead').sum() == 0 else "")
            + "Not a milestone result.", "",
        ]
    lines += ["## Held-out metrics (scaffold-disjoint test split)", "",
              "Unfamiliar chemistry: no scaffold here appears in training.", "",
              md_table(table), "",]
    if near_table is not None:
        lines += [
            "## Near-lead metrics (analogs of the evaluation leads)", "",
            f"{len(near)} analogs, 3 per lead, spanning each family's activity "
            "range and held out alongside the leads. This is the regime the "
            "reward operates in: the policy explores inside a lead's own series, "
            "where the surrogate interpolates within a chemotype it has seen. "
            "Expect lower error here than on the scaffold-disjoint split; that "
            "gap is the point of reporting both.", "",
            md_table(near_table), "",
        ]
    lines += [
              "## Ensemble uncertainty calibration", "",
              "Test predictions binned by ensemble standard deviation "
              "(equal-count bins).", "", md_table(cal), "",
              f"Spearman(ensemble std, |error|) = "
              f"**{summary['spearman_std_vs_abs_error']}** -- {summary['verdict']}", ""]
    (results_dir / "summary.md").write_text("\n".join(lines))

    print("\n" + table.to_string(index=False))
    print(f"\nwrote {(results_dir / 'summary.md').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
