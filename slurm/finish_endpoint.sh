#!/bin/bash
# The last leg: wait for both oracles, merge their shards, and compute the
# pre-registered endpoints. Runs on the login node under setsid+nohup for the
# same reason finish_pipeline.sh does -- it must not depend on a laptop or an
# SSH connection staying up.
#
#   setsid nohup bash slurm/finish_endpoint.sh > logs/finish_endpoint.log 2>&1 &
#
# COMPLETENESS IS GATED, because --merge is happy to merge whatever it finds.
# If shards died, merging silently yields a smaller scored set and the endpoint
# is then computed over a biased subset of molecules -- biased in a way nobody
# would notice, because the arms would all still be present. So: every Boltz
# shard must have produced a CSV before anything is computed. Boltz carries
# the primary claim (it is the scorer that passed its validation gate, docs/01
# change 6), so its coverage is not negotiable. Vina is confirmatory only and
# is reported but does not block.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

LOCK=.finish_endpoint.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another copy holds $LOCK"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }
q() { squeue -u "$USER" -h -n "$1" 2>/dev/null | wc -l | tr -d ' '; }

N_BOLTZ_SHARDS=16
# Measured 2026-11-28 with score_candidates.py --count-only over all 800 runs
# plus best-of-N: 10,425 distinct eval-filter survivors, 652 per shard. This
# is just above docs/01 change 7's projected 7,000-10,000, so the change's
# pre-registered range held; the tightening to ~6,900 made from the first 252
# runs did not, because later seeds kept contributing more distinct molecules
# than that window's marginal rate implied.
EXPECTED_MOLECULES=10425
CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv"

say "waiting for the oracles"
while :; do
  b=$(q cs230-scoreboltz); v=$(q cs230-scorevina)
  nb=$(ls results/oracle_boltz/shard_*.csv 2>/dev/null | wc -l | tr -d ' ')
  nv=$(ls results/oracle_vina/shard_*.csv  2>/dev/null | wc -l | tr -d ' ')
  say "boltz jobs=$b shards_done=$nb/$N_BOLTZ_SHARDS | vina jobs=$v shards_done=$nv"
  [ "$b" -eq 0 ] && [ "$v" -eq 0 ] && break
  sleep 300
done
say "both oracle jobs have left the queue"

# --- completeness gate -------------------------------------------------------
nb=$(ls results/oracle_boltz/shard_*.csv 2>/dev/null | wc -l | tr -d ' ')
say "boltz shard CSVs: $nb/$N_BOLTZ_SHARDS"
if [ "$nb" -ne "$N_BOLTZ_SHARDS" ]; then
  say "STOP: $((N_BOLTZ_SHARDS - nb)) Boltz shard(s) produced no CSV."
  say "Merging now would compute the primary endpoint over a silently biased"
  say "subset of molecules. Resubmit the missing shards instead:"
  for i in $(seq 0 $((N_BOLTZ_SHARDS - 1))); do
    [ -s "results/oracle_boltz/shard_$(printf %04d "$i").csv" ] || echo "  missing shard $i"
  done
  exit 2
fi

# --- merge -------------------------------------------------------------------
say "--- merging shards ---"
python scripts/score_candidates.py --merge --scorer boltz 2>&1 | tail -2
python scripts/score_candidates.py --merge --scorer vina  2>&1 | tail -2
[ -s results/oracle_boltz.csv ] || { say "STOP: no merged boltz CSV"; exit 2; }

# Coverage against the measured total, so a shard that exited 0 having scored
# nothing cannot pass unnoticed.
scored=$(( $(wc -l < results/oracle_boltz.csv) - 1 ))
pct=$(( 100 * scored / EXPECTED_MOLECULES ))
say "boltz coverage: $scored / $EXPECTED_MOLECULES molecules (${pct}%)"
if [ "$pct" -lt 95 ]; then
  say "STOP: coverage below 95%. The primary endpoint would rest on a subset"
  say "nobody selected, with every arm still present to disguise it."
  exit 2
fi

# --- the endpoints -----------------------------------------------------------
# --checkpoint final is the primary; --trajectory adds initial/middle, which is
# what measures over-optimisation directly rather than by inference.
say "--- primary endpoint ---"
python scripts/compute_endpoint.py \
  --candidates $CAND \
  --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
  --run-id endpoint_primary --checkpoint final --trajectory 2>&1 | tail -60

# --- generated macros (numbers only, no prose) --------------------------------
say "--- regenerating numbers.tex and tables ---"
python scripts/emit_numbers.py --endpoint endpoint_primary 2>&1 | tail -4
python scripts/emit_tables.py 2>&1 | tail -3
say "done. results/endpoint_primary/ holds endpoint.json."
