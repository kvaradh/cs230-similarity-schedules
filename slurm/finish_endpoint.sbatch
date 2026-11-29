#!/bin/bash
#SBATCH --job-name=cs230-endpoint
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/finish_endpoint_%j.out
#SBATCH --error=logs/finish_endpoint_%j.err
#
# Steps 5-6 of topup_and_endpoint.sh, resumable on their own.
#
# WHY THIS EXISTS, and why it is a batch job rather than a login-node loop:
# topup_and_endpoint.sh and graphga_and_endpoint.sh were both SIGTERMed on the
# login node at 03:22 on 2026-11-29, inside their polling loops, two minutes
# apart -- a periodic sweep of long-lived login-node processes, not a crash of
# either script (the node had been up 23 days; all 116 oracle jobs COMPLETED).
# Every oracle score survived; only the merge-gate-compute tail was lost.
# A long-running driver on a login node is therefore not a safe place for it.
#
# This script RESUBMITS NOTHING. It starts after the arrays are already done,
# and it keeps the original gates at their original thresholds: a missing
# shard or coverage under 95% stops it rather than quietly narrowing the pool
# the primary endpoint is computed over.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

LOCK=.topup_endpoint.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another copy holds $LOCK"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }

CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv"
N_BOLTZ_SHARDS=16
TARGETS=results/target_molecules.txt

EXPECTED=$(grep -c . "$TARGETS" 2>/dev/null || echo 0)
if ! [ "${EXPECTED:-0}" -gt 1000 ] 2>/dev/null; then
  say "STOP: the target molecule list is missing or implausibly short ($EXPECTED)."
  exit 2
fi
say "target list: $EXPECTED distinct standardized molecules"

# --- 5a. completeness ----------------------------------------------------------
say "--- completeness ---"
bad=""
for i in $(seq 0 $((N_BOLTZ_SHARDS - 1))); do
  csv="results/oracle_boltz_std/shard_$(printf %04d "$i").csv"
  [ -s "$csv" ] && continue
  if grep -qhE "^  0 left to score" logs/topupboltz_*_${i}.out 2>/dev/null; then
    say "  shard $i: nothing left to score (fully prescored)"
    continue
  fi
  bad="$bad $i"
done
if [ -n "$bad" ]; then
  say "STOP: Boltz shard(s)$bad produced neither a CSV nor a clean"
  say "'nothing left to score'. Read logs/topupboltz_*_<shard>.out first."
  exit 2
fi
say "  all $N_BOLTZ_SHARDS Boltz shards accounted for"

# --- 5b. merge both passes -----------------------------------------------------
say "--- merging both passes ---"
python scripts/score_candidates.py --merge --scorer boltz \
  --out-dir results/oracle_boltz_std --merge-dirs results/oracle_boltz 2>&1 | tail -3
python scripts/score_candidates.py --merge --scorer vina \
  --out-dir results/oracle_vina_std --merge-dirs results/oracle_vina 2>&1 | tail -3
[ -s results/oracle_boltz.csv ] || { say "STOP: no merged boltz CSV"; exit 2; }

# --- 5c. coverage --------------------------------------------------------------
scored=$(python - <<'PY'
import pandas as pd
from pathlib import Path
d = pd.read_csv("results/oracle_boltz.csv")
want = {l.strip() for l in
        Path("results/target_molecules.txt").read_text().splitlines()
        if l.strip()}
assert want, "empty target list"
print(len(set(d.smiles.dropna()) & want))
PY
)
pct=$(( 100 * scored / EXPECTED ))
say "boltz coverage: $scored / $EXPECTED molecules (${pct}%)"
if [ "$pct" -lt 95 ]; then
  say "STOP: coverage below 95%. The primary endpoint would rest on a subset"
  say "nobody selected. Check how many molecules boltz REFUSED."
  exit 2
fi

# --- 6. the endpoint -----------------------------------------------------------
say "--- primary endpoint ---"
python scripts/compute_endpoint.py \
  --candidates $CAND \
  --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
  --run-id endpoint_primary --checkpoint final --trajectory 2>&1 | tail -80

[ -s results/endpoint_primary/endpoint.json ] || { say "STOP: no endpoint.json"; exit 2; }

say "--- regenerating numbers.tex and tables ---"
python scripts/emit_numbers.py --endpoint endpoint_primary 2>&1 | tail -4
python scripts/emit_tables.py 2>&1 | tail -3
say "done. results/endpoint_primary/ holds endpoint.json."
