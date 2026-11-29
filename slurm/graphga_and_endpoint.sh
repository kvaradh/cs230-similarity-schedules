#!/bin/bash
# The Graph-GA leg: wait for its runs, score what they found, recompute the
# endpoint with the baseline included.
#
#   setsid nohup bash slurm/graphga_and_endpoint.sh > logs/graphga_endpoint.log 2>&1 &
#
# This runs AFTER topup_and_endpoint.sh has produced results/endpoint_primary.
# The arm-vs-arm result does not depend on Graph-GA and should not wait for it:
# Graph-GA answers a different question -- whether an RL policy is the right
# tool at all -- and the report can state the schedule result without it.
# The combined endpoint is written to a SEPARATE run id so the arms-only
# primary stays on disk exactly as it was computed, rather than being
# overwritten by a later run with more arms in it.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

LOCK=.graphga_endpoint.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another copy holds $LOCK"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }
q() { squeue -u "$USER" -h -n "$1" 2>/dev/null | wc -l | tr -d ' '; }
drain() {
  while :; do
    local t=0 n
    for n in "$@"; do t=$(( t + $(q "$n") )); done
    [ "$t" -eq 0 ] && break
    say "  waiting: $t job(s) in flight ($*)"
    sleep 300
  done
}

N_RUNS=100
N_BOLTZ_SHARDS=16
CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv results/graphga_*/candidates_final.csv"

# --- 1. the Graph-GA runs ------------------------------------------------------
say "waiting for the Graph-GA array"
drain cs230-graphga
done_runs=$(ls -d results/graphga_s*_CHEMBL*/summary.json 2>/dev/null | wc -l | tr -d ' ')
say "Graph-GA runs complete: $done_runs/$N_RUNS"
if [ "$done_runs" -ne "$N_RUNS" ]; then
  say "STOP: $((N_RUNS - done_runs)) Graph-GA run(s) did not finish. The"
  say "baseline is compared per lead against 10 seeds; a missing cell makes"
  say "that comparison unbalanced in a way the paired test would hide."
  say "Resubmit: sbatch slurm/run_graphga.sbatch  (it skips finished runs)"
  exit 2
fi

# A baseline that did not optimize is not a baseline. Report the budget it
# actually used and whether reward rose, before anything is scored.
python - <<'PY'
import glob, json
import numpy as np
rows = [json.load(open(f)) for f in sorted(glob.glob("results/graphga_s*_CHEMBL*/summary.json"))]
uniq = np.array([r["unique_evaluations"] for r in rows])
prop = np.array([r["reward_proposals_incl_duplicates"] for r in rows])
best = np.array([r["best_reward"] for r in rows])
mean = np.array([r["mean_reward_final_population"] for r in rows])
print(f"  unique evaluations : {uniq.min()}-{uniq.max()} (median {int(np.median(uniq))})")
print(f"  proposals          : {prop.min()}-{prop.max()} (median {int(np.median(prop))})")
print(f"  best reward        : {best.min():.4f}-{best.max():.4f} (median {np.median(best):.4f})")
print(f"  final pop. mean    : {mean.min():.4f}-{mean.max():.4f} (median {np.median(mean):.4f})")
stalled = [r["run_id"] for r in rows if r["best_reward"] <= 0]
if stalled:
    print(f"  [warn] {len(stalled)} run(s) never found a gate-passing molecule: {stalled[:5]}")
PY

# --- 2. freeze the prescored snapshot ------------------------------------------
say "--- snapshotting passes 1+2 as the prescored set ---"
for sc in boltz vina; do
  src="results/oracle_${sc}.csv"
  [ -s "$src" ] || { say "STOP: $src missing; run topup_and_endpoint.sh first."; exit 2; }
  cp "$src" "results/oracle_${sc}_passes12.csv"
  say "  oracle_${sc}_passes12.csv: $(( $(wc -l < "results/oracle_${sc}_passes12.csv") - 1 )) molecules"
done

# --- 3. the corrected total, now including Graph-GA ---------------------------
say "--- measuring the molecule total with Graph-GA included ---"
python scripts/score_candidates.py \
  --scorer boltz --select passes_eval_filter --boltz-unit full \
  --candidates $CAND --shard 0 --n-shards 16 --count-only \
  --dump-molecules results/target_molecules_ga.txt \
  > results/expected_molecules_ga.json 2>&1
EXPECTED=$(python -c "import json;print(json.load(open('results/expected_molecules_ga.json'))['unique_total'])" 2>/dev/null)
if ! [ "${EXPECTED:-0}" -gt 1000 ] 2>/dev/null; then
  say "STOP: could not measure the molecule total. Output was:"; tail -5 results/expected_molecules_ga.json; exit 2
fi
PRE_N=$(( $(wc -l < results/oracle_boltz_passes12.csv) - 1 ))
say "target $EXPECTED molecules; $PRE_N already scored, so roughly"
say "$(( EXPECTED > PRE_N ? EXPECTED - PRE_N : 0 )) new ones from Graph-GA"

# --- 4. score them -------------------------------------------------------------
jb=$(sbatch --parsable slurm/score_ga_boltz.sbatch); say "Boltz pass 3: $jb"
jv=$(sbatch --parsable slurm/score_ga_vina.sbatch);  say "Vina pass 3:  $jv"
sleep 60
drain cs230-gaboltz cs230-gavina
say "pass 3 has left the queue"

# --- 5a. completeness ----------------------------------------------------------
bad=""
for i in $(seq 0 $((N_BOLTZ_SHARDS - 1))); do
  csv="results/oracle_boltz_ga/shard_$(printf %04d "$i").csv"
  [ -s "$csv" ] && continue
  grep -qE "^  0 left to score" logs/gaboltz_${jb}_${i}.out 2>/dev/null && continue
  bad="$bad $i"
done
if [ -n "$bad" ]; then
  say "STOP: Boltz shard(s)$bad produced neither a CSV nor a clean"
  say "'nothing left to score'. Read logs/gaboltz_${jb}_<shard>.out."
  exit 2
fi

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
# SEPARATE RUN ID, AND THE PRIMARY IS NOT RECOMPUTED. This is not filing
# tidiness; the two endpoints measure different things.
#
# The primary statistic is a PERCENTILE rank within the pool of molecules
# scored for that lead, so adding Graph-GA's molecules to the pool moves every
# arm's percentile -- an arm whose molecules are unchanged gets a different
# number because the pool grew. The arms-only endpoint is the pre-registered
# primary and stays exactly as it was computed; this run answers the separate
# question of how the baseline places among them, in a pool that contains it.
#
# numbers.tex is therefore NOT regenerated here. Pointing emit_numbers.py at
# this run would restate the pre-registered primary from a pool it was not
# registered over, and the report would cite baseline-inflected numbers as the
# headline without anything saying so.
say "--- endpoint with Graph-GA included (SEPARATE from the primary) ---"
python scripts/compute_endpoint.py \
  --candidates $CAND \
  --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
  --run-id endpoint_with_baseline --checkpoint final --trajectory 2>&1 | tail -80

# The arms-only primary, re-emitted from the run it was registered over, so a
# macro file left on disk from any earlier state cannot disagree with it.
say "--- regenerating numbers.tex from the ARMS-ONLY primary ---"
python scripts/emit_numbers.py --endpoint endpoint_primary 2>&1 | tail -4
python scripts/emit_tables.py 2>&1 | tail -3

say "done."
say "  results/endpoint_primary/        arms only, the pre-registered primary"
say "  results/endpoint_with_baseline/  the same leads with Graph-GA in the pool"
say "numbers.tex carries the primary. The baseline comparison needs its own"
say "macros and its own sentence in the report, which is a writing step."
