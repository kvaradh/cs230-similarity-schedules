#!/bin/bash
# Finish the oracles on the CORRECTED molecule key, then compute the endpoint.
#
#   setsid nohup bash slurm/topup_and_endpoint.sh > logs/topup_and_endpoint.log 2>&1 &
#
# Replaces heal_oracles.sh, which was written for a different problem (shards
# dying on walltime) and would have resubmitted shards under the new key into
# the old prediction cache -- mapping cached predictions onto different
# molecules. See topup_boltz.sbatch for why --out-dir is mandatory.
#
# THE SEQUENCE
#   1. wait for the first pass to leave the queue
#   2. snapshot its scores as the prescored set, FROZEN before submission so
#      the top-up's shard split is reproducible
#   3. measure the corrected molecule total (no hardcoded constant: the last
#      one drifted when the key changed)
#   4. submit the top-up arrays
#   5. gate on completeness, then on coverage, then compute
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

LOCK=.topup_endpoint.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another copy holds $LOCK"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }
q() { squeue -u "$USER" -h -n "$1" 2>/dev/null | wc -l | tr -d ' '; }
drain() {  # drain <jobname> [jobname...]
  while :; do
    local t=0 n
    for n in "$@"; do t=$(( t + $(q "$n") )); done
    [ "$t" -eq 0 ] && break
    say "  waiting: $t job(s) still queued or running ($*)"
    sleep 300
  done
}

CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv"
N_BOLTZ_SHARDS=16

# --- 1. the first pass ---------------------------------------------------------
say "waiting for the first oracle pass to finish"
drain cs230-scoreboltz cs230-scorevina
say "first pass has left the queue"

# --- 2. freeze the prescored snapshots ----------------------------------------
say "--- snapshotting first-pass scores as the prescored set ---"
python scripts/score_candidates.py --merge --scorer boltz 2>&1 | tail -2
cp results/oracle_boltz.csv results/oracle_boltz_wave1.csv
python scripts/score_candidates.py --merge --scorer vina 2>&1 | tail -2
cp results/oracle_vina.csv results/oracle_vina_wave1.csv
for f in results/oracle_boltz_wave1.csv results/oracle_vina_wave1.csv; do
  [ -s "$f" ] || { say "STOP: $f is empty; nothing to reuse."; exit 2; }
  say "  $f: $(( $(wc -l < "$f") - 1 )) molecules"
done

# --- 3. the corrected total ----------------------------------------------------
# The TARGET LIST is the measurement, and its line count is the total. Parsing
# the script's JSON was the first attempt and it failed: --count-only prints
# human progress lines to stdout before the JSON object, and redirecting both
# into one file left something that is not valid JSON, so the gate stopped the
# run on its own output format. The list is needed anyway -- the coverage gate
# intersects against it -- so counting it keeps one artifact authoritative
# instead of two that can disagree.
TARGETS=results/target_molecules.txt
if [ -s "$TARGETS" ]; then
  say "reusing the target list already measured at $TARGETS"
  say "  (delete it to force a re-measure; it takes about 30 minutes)"
else
  say "--- measuring the corrected molecule total ---"
  python scripts/score_candidates.py \
    --scorer boltz --select passes_eval_filter --boltz-unit full \
    --candidates $CAND --shard 0 --n-shards 16 --count-only \
    --dump-molecules "$TARGETS" 2>&1 | tail -4
fi
EXPECTED=$(grep -c . "$TARGETS" 2>/dev/null || echo 0)
if ! [ "${EXPECTED:-0}" -gt 1000 ] 2>/dev/null; then
  say "STOP: the target molecule list is missing or implausibly short"
  say "($EXPECTED lines). Nothing downstream can be trusted without it."
  exit 2
fi
say "corrected total: $EXPECTED distinct standardized molecules"

# --- 4. the top-up arrays ------------------------------------------------------
jb=$(sbatch --parsable slurm/topup_boltz.sbatch)
say "submitted Boltz top-up as $jb"
jv=$(sbatch --parsable slurm/topup_vina.sbatch)
say "submitted Vina top-up as $jv"
sleep 60
drain cs230-topupboltz cs230-topupvina
say "top-up arrays have left the queue"

# --- 5a. completeness ----------------------------------------------------------
# A shard whose molecules were ALL covered by the prescored set exits 0 without
# writing a CSV. That is success, not failure, so the gate accepts a shard that
# says so in its log and only stops on one that is genuinely unaccounted for.
say "--- completeness ---"
bad=""
for i in $(seq 0 $((N_BOLTZ_SHARDS - 1))); do
  csv="results/oracle_boltz_std/shard_$(printf %04d "$i").csv"
  [ -s "$csv" ] && continue
  if grep -qE "^  0 left to score" logs/topupboltz_${jb}_${i}.out 2>/dev/null; then
    say "  shard $i: nothing left to score (fully prescored)"
    continue
  fi
  bad="$bad $i"
done
if [ -n "$bad" ]; then
  say "STOP: Boltz shard(s)$bad produced neither a CSV nor a clean"
  say "'nothing left to score'. Merging now would compute the primary"
  say "endpoint over a biased subset with every arm still present to"
  say "disguise it. Read logs/topupboltz_${jb}_<shard>.out first."
  exit 2
fi

# --- 5b. merge both passes -----------------------------------------------------
say "--- merging both passes ---"
python scripts/score_candidates.py --merge --scorer boltz \
  --out-dir results/oracle_boltz_std --merge-dirs results/oracle_boltz 2>&1 | tail -3
python scripts/score_candidates.py --merge --scorer vina \
  --out-dir results/oracle_vina_std --merge-dirs results/oracle_vina 2>&1 | tail -3
[ -s results/oracle_boltz.csv ] || { say "STOP: no merged boltz CSV"; exit 2; }

# --- 5c. coverage --------------------------------------------------------------
# Counted against molecules the oracle was actually ASKED about, so a scorer
# that returned nothing cannot hide behind a large merged file.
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
  say "nobody selected. Check how many molecules boltz REFUSED rather than"
  say "how many shards ran -- that was the 2026-11-28 failure."
  exit 2
fi

# --- 6. the endpoints ----------------------------------------------------------
say "--- primary endpoint ---"
python scripts/compute_endpoint.py \
  --candidates $CAND \
  --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
  --run-id endpoint_primary --checkpoint final --trajectory 2>&1 | tail -70

say "--- regenerating numbers.tex and tables ---"
python scripts/emit_numbers.py --endpoint endpoint_primary 2>&1 | tail -4
python scripts/emit_tables.py 2>&1 | tail -3
say "done. results/endpoint_primary/ holds endpoint.json."
