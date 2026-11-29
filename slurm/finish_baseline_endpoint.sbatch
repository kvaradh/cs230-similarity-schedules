#!/bin/bash
#SBATCH --job-name=cs230-gaendpoint
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/finish_baseline_%j.out
#SBATCH --error=logs/finish_baseline_%j.err
#
# Steps 3 and 5-6 of graphga_and_endpoint.sh, as a job that DEPENDS on the
# pass-3 arrays instead of polling for them.
#
# WHY: graphga_and_endpoint.sh was SIGTERMed on the login node at 03:24 on
# 2026-11-29 while waiting in its poll loop -- the same sweep that killed
# topup_and_endpoint.sh two minutes earlier. A --dependency=afterok chain
# needs no process to stay alive, so the queue does the waiting.
#
# WHAT MOVED: the original measured target_molecules_ga.txt BEFORE submitting
# the arrays. It is measured here instead, because nothing in the arrays reads
# it -- each task derives its own shard from the candidates glob, and the file
# is used only by the coverage gate below. Measuring it here let the GPU
# arrays enter the queue ~30 minutes earlier, which is the scarce resource.
# The snapshot it also did IS a prerequisite (the arrays refuse to start
# without oracle_boltz_passes12.csv) and was taken before submission.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }

CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv results/graphga_s*_CHEMBL*/candidates_final.csv"
N_BOLTZ_SHARDS=16

for sc in boltz vina; do
  [ -s "results/oracle_${sc}_passes12.csv" ] || {
    say "STOP: results/oracle_${sc}_passes12.csv missing."; exit 2; }
done

# --- 3. the total, now including Graph-GA --------------------------------------
say "--- measuring the molecule total with Graph-GA included ---"
python scripts/score_candidates.py \
  --scorer boltz --select passes_eval_filter --boltz-unit full \
  --candidates $CAND --shard 0 --n-shards 16 --count-only \
  --dump-molecules results/target_molecules_ga.txt 2>&1 | tail -4
EXPECTED=$(grep -c . results/target_molecules_ga.txt 2>/dev/null || echo 0)
if ! [ "${EXPECTED:-0}" -gt 1000 ] 2>/dev/null; then
  say "STOP: the target molecule list is missing or implausibly short ($EXPECTED)."
  exit 2
fi
PRE_N=$(( $(wc -l < results/oracle_boltz_passes12.csv) - 1 ))
say "target $EXPECTED molecules; $PRE_N already scored"

# --- 5a. completeness ----------------------------------------------------------
say "--- completeness ---"
bad=""
for i in $(seq 0 $((N_BOLTZ_SHARDS - 1))); do
  csv="results/oracle_boltz_ga/shard_$(printf %04d "$i").csv"
  [ -s "$csv" ] && continue
  grep -qhE "^  0 left to score" logs/gaboltz_*_${i}.out 2>/dev/null && {
    say "  shard $i: nothing left to score (fully prescored)"; continue; }
  bad="$bad $i"
done
if [ -n "$bad" ]; then
  say "STOP: Boltz shard(s)$bad produced neither a CSV nor a clean"
  say "'nothing left to score'. Read logs/gaboltz_*_<shard>.out."
  exit 2
fi
say "  all $N_BOLTZ_SHARDS Boltz shards accounted for"

# --- 5b. merge all three passes ------------------------------------------------
say "--- merging all three passes ---"
python scripts/score_candidates.py --merge --scorer boltz \
  --out-dir results/oracle_boltz_ga \
  --merge-dirs results/oracle_boltz results/oracle_boltz_std 2>&1 | tail -4
python scripts/score_candidates.py --merge --scorer vina \
  --out-dir results/oracle_vina_ga \
  --merge-dirs results/oracle_vina results/oracle_vina_std 2>&1 | tail -4

scored=$(python - <<'PY'
import pandas as pd
from pathlib import Path
d = pd.read_csv("results/oracle_boltz.csv")
want = {l.strip() for l in
        Path("results/target_molecules_ga.txt").read_text().splitlines()
        if l.strip()}
assert want, "empty target list"
print(len(set(d.smiles.dropna()) & want))
PY
)
pct=$(( 100 * scored / EXPECTED ))
say "boltz coverage: $scored / $EXPECTED molecules (${pct}%)"
if [ "$pct" -lt 95 ]; then
  say "STOP: coverage below 95%; the comparison would rest on a subset."
  exit 2
fi

# --- 6. the combined endpoint --------------------------------------------------
# SEPARATE RUN ID, AND THE PRIMARY IS NOT RECOMPUTED. The primary statistic is
# a PERCENTILE rank within the pool scored for that lead, so adding Graph-GA's
# molecules moves every arm's percentile even where the arm is unchanged. The
# arms-only endpoint stays exactly as computed; this answers the separate
# question of where the baseline places in a pool that contains it.
say "--- endpoint with Graph-GA included (SEPARATE from the primary) ---"
python scripts/compute_endpoint.py \
  --candidates $CAND \
  --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
  --run-id endpoint_with_baseline --checkpoint final --trajectory 2>&1 | tail -90

[ -s results/endpoint_with_baseline/endpoint.json ] || { say "STOP: no endpoint.json"; exit 2; }

# numbers.tex is re-emitted from the ARMS-ONLY primary, so a macro file left
# on disk cannot disagree with the pre-registered result.
say "--- regenerating numbers.tex from the ARMS-ONLY primary ---"
python scripts/emit_numbers.py --endpoint endpoint_primary 2>&1 | tail -4
python scripts/emit_tables.py 2>&1 | tail -3

say "done."
say "  results/endpoint_primary/        arms only, the pre-registered primary"
say "  results/endpoint_with_baseline/  the same leads with Graph-GA in the pool"
