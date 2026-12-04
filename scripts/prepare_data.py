#!/usr/bin/env python
"""Phase 1 entry point: fetch -> curate -> split, driven entirely by a YAML config.

    python scripts/prepare_data.py --config configs/data.yaml

Thin by design: every decision lives in the config or in
src/data/, and this script only sequences the stages and writes the artifacts.

Outputs
-------
data/raw/<target>_activities_raw.csv       immutable network dump, reused on rerun
data/processed/<target>_<endpoint>.csv      curated + split, one file per endpoint
results/<run_id>/data.yaml                 copy of the config that produced them
results/<run_id>/stage_counts_<endpoint>.csv
results/<run_id>/summary.md                the table that goes in the writeup

IC50 and Ki are curated and split independently and never pooled.
"""
from __future__ import annotations

import argparse
import random
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data import curate, fetch, split  # noqa: E402


def md_table(df: pd.DataFrame) -> str:
    """Minimal markdown table, so the pipeline needs no extra dependency."""
    cols = [str(c) for c in df.columns]
    rows = [[str(v) for v in rec] for rec in df.itertuples(index=False, name=None)]
    widths = [max(len(c), *(len(r[i]) for r in rows)) if rows else len(c)
              for i, c in enumerate(cols)]
    head = "| " + " | ".join(c.ljust(w) for c, w in zip(cols, widths)) + " |"
    rule = "|" + "|".join("-" * (w + 2) for w in widths) + "|"
    body = [
        "| " + " | ".join(v.ljust(w) for v, w in zip(r, widths)) + " |" for r in rows
    ]
    return "\n".join([head, rule, *body])


def load_config(path: Path) -> dict:
    with path.open() as fh:
        return yaml.safe_load(fh)


def resolve_evaluation_leads(cfg: dict) -> list[str]:
    """Return the held-out lead ChEMBL ids, or [] while the decision is open.

    docs/03-open-questions.md item 1 is OPEN and is explicitly not the agent's
    to make, so an unset source is a legitimate state, not an error. It is
    reported loudly because the surrogate must not be trained until the leads
    are held out.
    """
    leads_cfg = cfg.get("evaluation_leads") or {}
    source = leads_cfg.get("source")
    if source is None:
        print(
            "\n  NOTE: evaluation_leads.source is null (docs/03-open-questions.md "
            "item 1 is still OPEN).\n"
            "  No leads are held out. This split is NOT yet safe to train the "
            "surrogate on;\n"
            "  rerun this script once the ten leads are chosen."
        )
        return []

    src_path = Path(source)
    if not src_path.is_absolute():
        src_path = REPO_ROOT / src_path
    if not src_path.exists():
        raise FileNotFoundError(f"evaluation_leads.source does not exist: {src_path}")
    ids = [
        line.strip()
        for line in src_path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    print(f"  evaluation leads: {len(ids)} ids from {src_path}")
    return ids


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "configs/data.yaml")
    ap.add_argument(
        "--run-id",
        default=None,
        help="results/<run_id>/ directory name (default: data_<UTC timestamp>)",
    )
    ap.add_argument(
        "--refetch",
        action="store_true",
        help="re-pull from ChEMBL even if the raw dump already exists",
    )
    args = ap.parse_args()

    cfg = load_config(args.config)

    seed = int(cfg.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)

    target_id = cfg["target"]["chembl_id"]
    run_id = args.run_id or f"data_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}"

    raw_dir = REPO_ROOT / "data/raw"
    processed_dir = REPO_ROOT / "data/processed"
    results_dir = REPO_ROOT / "results" / run_id
    results_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    # Config copy first: if a later stage dies, the run directory still records
    # exactly which settings were attempted.
    shutil.copy2(args.config, results_dir / args.config.name)

    print(f"run_id: {run_id}   seed: {seed}   target: {target_id}")

    # --- Stage 1: fetch -------------------------------------------------------
    print("\n[1/3] fetch")
    raw_csv = fetch.run(cfg, raw_dir, force=args.refetch)

    # --- Stage 2: curate (per endpoint, never pooled) -------------------------
    print("\n[2/3] curate")
    curated = curate.run(raw_csv, cfg)

    # --- Stage 3: split -------------------------------------------------------
    print("\n[3/3] scaffold-disjoint split")
    lead_ids = resolve_evaluation_leads(cfg)

    near_lead_n = (cfg.get("evaluation_leads") or {}).get("near_lead_per_lead", 0)
    split_cfg = cfg["split"]
    if split_cfg.get("method") != "scaffold":
        raise ValueError(
            f"split.method must be 'scaffold' (got {split_cfg.get('method')!r}); "
            "a random split is explicitly forbidden, see docs/00-project-overview.md"
        )

    summary_rows: list[dict] = []
    for endpoint, (df, stages) in curated.items():
        print(f"\n  {endpoint}:")
        out = split.scaffold_split(
            df,
            smiles_col="smiles",
            frac_train=float(split_cfg["train"]),
            frac_val=float(split_cfg["val"]),
            frac_test=float(split_cfg["test"]),
        )
        out = split.hold_out_leads(out, lead_ids)
        out = split.hold_out_near_leads(
            out, lead_ids, n_per_lead=int(near_lead_n), smiles_col="smiles"
        )

        out_path = processed_dir / f"{target_id}_{endpoint}.csv"
        out.to_csv(out_path, index=False)
        stages.to_csv(results_dir / f"stage_counts_{endpoint}.csv", index=False)
        print(f"  wrote {out_path.relative_to(REPO_ROOT)}")

        counts = out["split"].value_counts().to_dict()
        summary_rows.append(
            {
                "endpoint": endpoint,
                "compounds": len(out),
                "scaffolds": out["scaffold"].nunique(),
                "train": counts.get("train", 0),
                "val": counts.get("val", 0),
                "test": counts.get("test", 0),
                "eval_lead": counts.get("eval_lead", 0),
                "near_lead": counts.get("near_lead", 0),
                "p_activity_min": round(float(out["p_activity"].min()), 2),
                "p_activity_median": round(float(out["p_activity"].median()), 2),
                "p_activity_max": round(float(out["p_activity"].max()), 2),
            }
        )

    summary = pd.DataFrame(summary_rows)

    # --- Writeup artifact -----------------------------------------------------
    lines = [
        f"# Dataset summary — run `{run_id}`",
        "",
        f"- target: `{target_id}` ({cfg['target']['name']})",
        f"- config: `{args.config.name}` (copied into this directory)",
        f"- seed: {seed}",
        f"- raw dump: `{raw_csv.relative_to(REPO_ROOT)}`",
        f"- endpoints curated separately (never pooled): {', '.join(curated)}",
        f"- evaluation leads held out: {len(lead_ids)}",
        "",
        "## Final split sizes",
        "",
        md_table(summary),
        "",
        "## Stage-by-stage curation counts",
        "",
    ]
    for endpoint, (_, stages) in curated.items():
        lines += [f"### {endpoint}", "", md_table(stages), ""]
    (results_dir / "summary.md").write_text("\n".join(lines))

    print("\n" + summary.to_string(index=False))
    print(f"\nwrote {(results_dir / 'summary.md').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
