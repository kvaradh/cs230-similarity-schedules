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
    "activity_id",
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
    "target_organism",
    "document_chembl_id",
    "data_validity_comment",
    "potential_duplicate",
    "standard_flag",
]

# ChEMBL returns 5xx / 429 intermittently on multi-page pulls. The whole dataset
# is only a handful of pages, so a plain bounded retry is enough; a failure
# halfway through would otherwise write a silently truncated raw dump.
MAX_RETRIES = 5
BACKOFF_BASE = 2.0


def _get_json(url: str, params: dict | None = None, timeout: int = 60) -> dict:
    """GET with bounded exponential backoff on transient failures."""
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, params=params, timeout=timeout)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise requests.HTTPError(
                    f"transient {resp.status_code}", response=resp
                )
            resp.raise_for_status()
            return resp.json()
        except (requests.RequestException, ValueError) as exc:
            last_exc = exc
            if attempt == MAX_RETRIES - 1:
                break
            wait = BACKOFF_BASE**attempt
            print(f"  request failed ({exc}); retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"ChEMBL request failed after {MAX_RETRIES} attempts") from last_exc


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
    url = f"{CHEMBL_BASE}/activity.json"

    for endpoint in endpoints:
        params = {
            "target_chembl_id": target_chembl_id,
            "standard_type": endpoint,
            "limit": page_size,
            "offset": 0,
        }
        page = 0
        n_before = len(rows)
        expected: int | None = None

        while True:
            payload = _get_json(url, params=params)
            meta = payload.get("page_meta", {})
            if expected is None:
                expected = meta.get("total_count")

            batch = payload.get("activities", [])
            if not batch:
                break
            rows.extend({k: rec.get(k) for k in ACTIVITY_FIELDS} for rec in batch)

            page += 1
            print(
                f"  {endpoint}: page {page}, {len(batch)} records "
                f"({len(rows) - n_before}/{expected} for this endpoint)",
                flush=True,
            )
            if max_pages is not None and page >= max_pages:
                break
            if not meta.get("next"):
                break
            params["offset"] += page_size
            time.sleep(pause)

        # A short pull is a silently corrupt dataset, so fail loudly instead.
        got = len(rows) - n_before
        if max_pages is None and expected is not None and got != expected:
            raise RuntimeError(
                f"{endpoint}: fetched {got} records but ChEMBL reports "
                f"total_count={expected}; refusing to write a truncated dump"
            )

    return pd.DataFrame(rows)


def fetch_target_metadata(target_chembl_id: str) -> dict:
    return _get_json(f"{CHEMBL_BASE}/target/{target_chembl_id}.json")


def run(cfg: dict, raw_dir: Path, force: bool = False) -> Path:
    """Fetch the raw dump, or reuse the existing one unless force=True.

    data/raw/ is treated as immutable once written (see CLAUDE.md), so reruns of
    the pipeline do not re-pull the network by default.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_id = cfg["target"]["chembl_id"]
    endpoints = cfg["endpoints"]
    out = raw_dir / f"{target_id}_activities_raw.csv"

    if out.exists() and not force:
        print(f"Reusing existing raw dump {out} (use --refetch to re-pull)")
        return out

    meta = fetch_target_metadata(target_id)
    print(f"Target {target_id}: {meta.get('pref_name')} ({meta.get('organism')})")

    df = fetch_target_activities(target_id, endpoints)
    print(f"Fetched {len(df)} raw activity records across {endpoints}")

    df.to_csv(out, index=False)
    (raw_dir / f"{target_id}_target_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Wrote {out}")
    return out
