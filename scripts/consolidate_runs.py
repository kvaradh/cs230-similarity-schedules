"""Fold the per-run JSON of the 800-run array into committed JSON Lines tables.

    python scripts/consolidate_runs.py            # build, then verify
    python scripts/consolidate_runs.py --check    # verify only, build nothing

Why: a Slurm array naturally writes one directory per run, and 800 runs x 2
files is 1,600 committed files holding 2.3 MB. That is an unreadable file tree
and it carries no information two tables would not. Nothing is aggregated here
-- each output line is the input object verbatim -- so the transform cannot
change a reported number, and --check proves that rather than asserting it.

The per-run directories stay the output format of `run_arm.py`; this only
changes what the repository commits. `src/results_store.py` reads either.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.results_store import (ARM_GLOB, ARMS_FINGERPRINTS,  # noqa: E402
                               ARMS_SUMMARIES, GRAPHGA_GLOB,
                               GRAPHGA_SUMMARIES)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, sort_keys=True) + "\n")


def collect() -> dict[str, list[dict]]:
    """Read the per-run directories. Sorted by run_id so output is stable."""
    summaries, fingerprints = [], []
    for s in sorted(REPO.glob(ARM_GLOB)):
        summaries.append(json.loads(s.read_text()))
        f = s.parent / "fingerprint.json"
        if not f.exists():
            raise SystemExit(f"{s.parent.name}: summary without fingerprint")
        fp = json.loads(f.read_text())
        fingerprints.append({"run_id": s.parent.name,
                             "sha256": fp["sha256"], "shared": fp["shared"]})
    ga = [json.loads(p.read_text()) for p in sorted(REPO.glob(GRAPHGA_GLOB))]
    return {ARMS_SUMMARIES: summaries,
            ARMS_FINGERPRINTS: fingerprints,
            GRAPHGA_SUMMARIES: ga}


def check(built: dict[str, list[dict]]) -> int:
    """Every stored line must equal the object the run wrote. No tolerance."""
    bad = []
    for rel, rows in built.items():
        path = REPO / rel
        if not path.exists():
            bad.append(f"{rel}: not written"); continue
        with path.open() as fh:
            stored = [json.loads(line) for line in fh if line.strip()]
        if len(stored) != len(rows):
            bad.append(f"{rel}: {len(stored)} stored against {len(rows)} on disk")
            continue
        for a, b in zip(stored, rows):
            if a != b:
                bad.append(f"{rel}: {a.get('run_id', '?')} differs")
                break
        print(f"  [ok] {rel}: {len(stored)} rows, identical to the per-run files")
    for b in bad:
        print(f"  [BAD] {b}")
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true",
                    help="verify the committed store against the per-run "
                         "directories without rewriting it")
    args = ap.parse_args()

    built = collect()
    if not any(built.values()):
        print("no per-run directories found -- nothing to do "
              "(the committed store is already the only copy)")
        return 0
    if not args.check:
        for rel, rows in built.items():
            _write_jsonl(REPO / rel, rows)
            print(f"wrote {rel}: {len(rows)} rows")
    return check(built)


if __name__ == "__main__":
    raise SystemExit(main())
