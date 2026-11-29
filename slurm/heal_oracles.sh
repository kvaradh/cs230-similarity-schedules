#!/bin/bash
# Boltz shards that run out of walltime, resubmitted automatically, and only
# then the endpoint.
#
#   setsid nohup bash slurm/heal_oracles.sh > logs/heal_oracles.log 2>&1 &
#
# WHY THIS EXISTS. finish_endpoint.sh gates on all 16 Boltz shard CSVs and
# stops if any are missing -- correct, because merging a short set computes the
# primary endpoint over a biased subset with every arm still present to
# disguise it. But stopping is not finishing, and the shards do not run at the
# same speed: measured 2026-11-28, the seven shards on RTX PRO 6000 Blackwell
# cards scored ~3.2 molecules/min while the one that landed on an H100 NVL
# managed 1.37, which over 652 molecules is ~8 hours against a 6-hour
# walltime. Untyped --gres is deliberate (see score_boltz.sbatch: a molecule is
# scored once and shared by every arm proposing it, so card type cannot bias
# the comparison), and the fix for the slow draw is to resubmit it, not to pin
# the cards and queue behind one type.
#
# A resubmitted shard resumes rather than restarts: boltz is invoked without
# --override, so it skips input records whose prediction directory already
# exists, and the shard's molecule list is deterministic (`i % n_shards`), so
# the m-indices in in_NNNN/ map to the same SMILES as the first attempt.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

LOCK=.heal_oracles.lock
if ! mkdir "$LOCK" 2>/dev/null; then echo "another copy holds $LOCK"; exit 0; fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }
q() { squeue -u "$USER" -h -n "$1" 2>/dev/null | wc -l | tr -d ' '; }

N_BOLTZ_SHARDS=16
MAX_ROUNDS=4          # a shard that fails four times is not a walltime problem

missing() {
  local i out=""
  for i in $(seq 0 $((N_BOLTZ_SHARDS - 1))); do
    [ -s "results/oracle_boltz/shard_$(printf %04d "$i").csv" ] || out="$out,$i"
  done
  echo "${out#,}"
}

for round in $(seq 1 "$MAX_ROUNDS"); do
  say "round $round: waiting for the Boltz array to drain"
  while :; do
    b=$(q cs230-scoreboltz); v=$(q cs230-scorevina)
    nb=$(ls results/oracle_boltz/shard_*.csv 2>/dev/null | wc -l | tr -d ' ')
    say "  boltz jobs=$b shards_done=$nb/$N_BOLTZ_SHARDS | vina jobs=$v"
    [ "$b" -eq 0 ] && [ "$v" -eq 0 ] && break
    sleep 300
  done

  m=$(missing)
  if [ -z "$m" ]; then
    say "all $N_BOLTZ_SHARDS shards have a CSV"
    break
  fi
  say "missing shards: $m"

  if [ "$round" -eq "$MAX_ROUNDS" ]; then
    say "STOP: still missing $m after $MAX_ROUNDS rounds. Not a walltime"
    say "problem -- read logs/boltz_*_<shard>.out before resubmitting again."
    exit 2
  fi

  # N_SHARDS_FIXED is mandatory, not tuning: without it the resubmitted array
  # has task count 1, n_shards becomes 1, and `i % 1 == 3` selects nothing.
  jid=$(sbatch --parsable --array="$m" \
          --export=ALL,N_SHARDS_FIXED="$N_BOLTZ_SHARDS" \
          slurm/score_boltz.sbatch 2>&1)
  say "resubmitted shards $m as job $jid (resumes from existing predictions)"
  sleep 60
done

say "handing over to finish_endpoint.sh"
exec bash slurm/finish_endpoint.sh
