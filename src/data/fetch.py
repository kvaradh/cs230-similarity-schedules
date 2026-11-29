"""Fetch raw bioactivity records for a single target from ChEMBL.

Network-only step. Writes an untouched dump to data/raw/ which is never edited
afterwards; all cleaning happens in curate.py so the raw pull stays reproducible
and auditable.
"""
from __future__ import annotations

import datetime as dt
import hashlib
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


def fetch_release() -> dict:
    """The ChEMBL release this pull came from.

    The fetch hits a live API, so "ChEMBL" is not a dataset -- it is whatever
    ChEMBL happened to contain on the day. Without this, a re-fetch moves every
    number downstream (curation counts, the surrogate, the floors, the reward
    weights) with nothing in the repo recording that the inputs changed.
    """
    try:
        st = _get_json(f"{CHEMBL_BASE}/status.json")
    except Exception as e:                                  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    return {k: st.get(k) for k in
            ("chembl_db_version", "chembl_release_date", "activities",
             "compound_records", "targets")}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run(cfg: dict, raw_dir: Path, force: bool = False) -> Path:
    """Fetch the raw dump, or reuse the existing one unless force=True.

    data/raw/ is treated as immutable once written (see CLAUDE.md), so reruns of
    the pipeline do not re-pull the network by default.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    target_id = cfg["target"]["chembl_id"]
    endpoints = cfg["endpoints"]
    out = raw_dir / f"{target_id}_activities_raw.csv"

    prov_path = raw_dir / f"{target_id}_provenance.json"

    if out.exists() and not force:
        print(f"Reusing existing raw dump {out} (use --refetch to re-pull)")
        # An immutable input is only immutable if someone checks. A dump whose
        # bytes have moved since it was recorded is the failure this guard
        # exists for, and it is silent otherwise.
        if prov_path.exists():
            prov = json.loads(prov_path.read_text())
            want = prov.get("raw_sha256")
            got = sha256_of(out)
            if want and want != got:
                raise RuntimeError(
                    f"{out} does not match the checksum recorded in "
                    f"{prov_path.name}:\n  recorded {want}\n  on disk  {got}\n"
                    "data/raw/ is immutable by convention. Either restore the "
                    "original dump or re-pull with --refetch, which will "
                    "record a new release and checksum."
                )
            print(f"  checksum matches provenance ({got[:12]}...), "
                  f"ChEMBL {prov.get('chembl', {}).get('chembl_db_version')}")
        else:
            print(f"  NOTE: no {prov_path.name}; this dump predates provenance "
                  "recording, so the ChEMBL release behind it is unknown. "
                  "Write one with: python -c \"from src.data.fetch import "
                  "backfill_provenance as b; b()\"")
        return out

    meta = fetch_target_metadata(target_id)
    print(f"Target {target_id}: {meta.get('pref_name')} ({meta.get('organism')})")

    df = fetch_target_activities(target_id, endpoints)
    print(f"Fetched {len(df)} raw activity records across {endpoints}")

    df.to_csv(out, index=False)
    (raw_dir / f"{target_id}_target_meta.json").write_text(json.dumps(meta, indent=2))

    release = fetch_release()
    prov_path.write_text(json.dumps({
        "target": target_id,
        "endpoints": endpoints,
        "api_base": CHEMBL_BASE,
        "fetched_utc": dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"),
        "n_raw_records": int(len(df)),
        "raw_csv": out.name,
        "raw_sha256": sha256_of(out),
        "chembl": release,
    }, indent=2) + "\n")
    print(f"Wrote {out}")
    print(f"Wrote {prov_path.name}: ChEMBL "
          f"{release.get('chembl_db_version')}, "
          f"sha256 {sha256_of(out)[:12]}...")
    return out


def backfill_provenance(raw_dir: Path | None = None,
                        target_id: str = "CHEMBL301",
                        fetched: str = "2026-11-09") -> Path:
    """Record a checksum, and infer the release, for a pre-provenance dump.

    The release is not stored anywhere, but it is recoverable by interval. The
    API reports the CURRENT release and its date. If that release was published
    on or before the fetch date and is still current now, then it was current
    throughout the window containing the fetch -- so it is the release the dump
    came from. The inference fails only if a later release appeared and was
    withdrawn, which ChEMBL does not do.

    When the dates do not support the inference, the field is left null and the
    reasoning is recorded, rather than writing today's release beside older
    bytes and implying they match.
    """
    raw_dir = raw_dir or (Path(__file__).resolve().parents[2] / "data/raw")
    out = raw_dir / f"{target_id}_activities_raw.csv"
    if not out.exists():
        raise FileNotFoundError(out)
    prov_path = raw_dir / f"{target_id}_provenance.json"
    digest = sha256_of(out)
    cur = fetch_release()
    rel_date = cur.get("chembl_release_date")
    today = dt.date.today().isoformat()
    inferred, how = None, None
    if rel_date and rel_date <= fetched <= today:
        inferred = cur.get("chembl_db_version")
        how = (f"inferred: {inferred} was released {rel_date} and is still "
               f"current on {today}, so it was current on the fetch date "
               f"{fetched}. Not read from the dump, which records no release.")
    else:
        how = (f"not inferable: current release {cur.get('chembl_db_version')} "
               f"is dated {rel_date}, which does not bracket the fetch date "
               f"{fetched}. A later release may have intervened.")
    prov_path.write_text(json.dumps({
        "target": target_id,
        "raw_csv": out.name,
        "raw_sha256": digest,
        "n_raw_records": sum(1 for _ in open(out)) - 1,
        "fetched_utc": fetched,
        "backfilled_utc": dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"),
        "chembl": {"chembl_db_version": inferred,
                   "chembl_release_date": rel_date if inferred else None,
                   "provenance": how},
        "current_release_at_backfill": cur,
    }, indent=2) + "\n")
    print(f"wrote {prov_path} (sha256 {digest[:12]}...)")
    return prov_path
