"""Reading the committed per-run records of the 800-run array.

The array wrote two JSON files per run -- `summary.json` and
`fingerprint.json` -- into `results/arm_<label>_s<seed>_<lead>/`. That is the
natural shape for a Slurm array to *produce* and a bad shape to *commit*: 1,600
files holding 2.3 MB, which makes the repository's file tree unreadable and
tells a browser nothing it could not learn from two tables.

So the committed form is two JSON Lines files per family:

    results/arms/summaries.jsonl        800 lines, one summary.json each
    results/arms/fingerprints.jsonl     800 lines, {run_id, sha256, shared}
    results/graphga/summaries.jsonl     100 lines, the baseline runs

`scripts/consolidate_runs.py` built them and checks the transform is lossless.
Nothing is summarized or rounded on the way in: each line is the original
object, so every number these scripts read is the number its run wrote.

Each loader falls back to the per-run directories when the consolidated file is
absent, because a Tier-2 reader who runs `run_arm.py` themselves gets
directories, not a store, and `verify_arms.py` has to work on those too.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

ARMS_SUMMARIES = "results/arms/summaries.jsonl"
ARMS_FINGERPRINTS = "results/arms/fingerprints.jsonl"
GRAPHGA_SUMMARIES = "results/graphga/summaries.jsonl"

ARM_GLOB = "results/arm_*/summary.json"
GRAPHGA_GLOB = "results/graphga_s*_CHEMBL*/summary.json"


def _read_jsonl(path: Path) -> list[dict]:
    with path.open() as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _glob_json(repo: Path, pattern: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(repo.glob(pattern))]


def arm_summaries(repo: Path = REPO) -> tuple[list[dict], str]:
    """Every arm run's summary, newest committed form first.

    Returns (rows, source) -- `source` names where they came from, because
    emit_numbers.py records the provenance of every macro it writes.
    """
    store = repo / ARMS_SUMMARIES
    if store.exists():
        return _read_jsonl(store), ARMS_SUMMARIES
    return _glob_json(repo, ARM_GLOB), ARM_GLOB


def arm_fingerprints(repo: Path = REPO) -> tuple[list[dict], str]:
    """Every arm run's fingerprint as {run_id, sha256, shared}."""
    store = repo / ARMS_FINGERPRINTS
    if store.exists():
        return _read_jsonl(store), ARMS_FINGERPRINTS
    rows = []
    for s in sorted(repo.glob(ARM_GLOB)):
        f = s.parent / "fingerprint.json"
        if not f.exists():
            continue
        fp = json.loads(f.read_text())
        rows.append({"run_id": s.parent.name,
                     "sha256": fp["sha256"], "shared": fp["shared"]})
    return rows, "results/arm_*/fingerprint.json"


def graphga_summaries(repo: Path = REPO) -> tuple[list[dict], str]:
    """Every Graph-GA baseline run's summary."""
    store = repo / GRAPHGA_SUMMARIES
    if store.exists():
        return _read_jsonl(store), GRAPHGA_SUMMARIES
    return _glob_json(repo, GRAPHGA_GLOB), GRAPHGA_GLOB
