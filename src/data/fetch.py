"""Fetch raw bioactivity records for a single target from ChEMBL.

Network-only step. Writes an untouched dump to data/raw/ which is never edited
afterwards; all cleaning happens in curate.py so the raw pull stays reproducible
and auditable.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import pandas as pd
import requests

CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"

# Fields we keep from the activity endpoint. Everything else is dropped at the
# fetch boundary to keep the raw file legible.
ACTIVITY_FIELDS = [
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "assay_chembl_id",
    "assay_description",
    "assay_type",
    "target_chembl_id",
    "document_chembl_id",
    "data_validity_comment",
    "potential_duplicate",
]


def fetch_target_activities(
    target_chembl_id: str,
    endpoints: list[str],
    page_size: int = 1000,
    pause: float = 0.2,
    max_pages: int | None = None,
) -> pd.DataFrame:
    """Page through the ChEMBL activity endpoint for one target.

    Filters server-side on standard_type so we do not download the entire
    activity table. Returns one row per activity record, unmodified apart from
    column selection.
    """
    rows: list[dict] = []

    for endpoint in endpoints:
        url = f"{CHEMBL_BASE}/activity.json"
        params = {
            "target_chembl_id": target_chembl_id,
            "standard_type": endpoint,
            "limit": page_size,
            "offset": 0,
        }
        page = 0
        while True:
            resp = requests.get(url, params=params, timeout=60)
            resp.raise_for_status()
            payload = resp.json()

            batch = payload.get("activities", [])
            if not batch:
                break
            rows.extend({k: rec.get(k) for k in ACTIVITY_FIELDS} for rec in batch)

            page += 1
            print(
                f"  {endpoint}: page {page}, {len(batch)} records "
                f"(running total {len(rows)})",
                flush=True,
            )
            if max_pages is not None and page >= max_pages:
                break

            meta = payload.get("page_meta", {})
            if not meta.get("next"):
                break
            params["offset"] += page_size
            time.sleep(pause)

    return pd.DataFrame(rows)


def fetch_target_metadata(target_chembl_id: str) -> dict:
    resp = requests.get(f"{CHEMBL_BASE}/target/{target_chembl_id}.json", timeout=60)
    resp.raise_for_status()
    return resp.json()


def run(cfg: dict, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_id = cfg["target"]["chembl_id"]
    endpoints = cfg["endpoints"]

    meta = fetch_target_metadata(target_id)
    print(f"Target {target_id}: {meta.get('pref_name')} ({meta.get('organism')})")

    df = fetch_target_activities(target_id, endpoints)
    print(f"Fetched {len(df)} raw activity records across {endpoints}")

    out = raw_dir / f"{target_id}_activities_raw.csv"
    df.to_csv(out, index=False)
    (raw_dir / f"{target_id}_target_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {out}")
    return out
