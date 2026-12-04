#!/bin/bash
# Drive everything between "the arm array is still training" and "both oracles
# are submitted", unattended, FROM THE LOGIN NODE.
#
# WHY THIS EXISTS. The first version of this loop ran on the laptop and reached
# the cluster over SSH. The multiplexed connection expired after about nine
# hours (2026-11-28 02:04) and took the loop with it, exit 255, while the array
# itself carried on training perfectly well under Slurm. Reconnecting needs an
# interactive auth prompt, so a drop at 2am means nothing happens until someone
# wakes up. Run from the login node under setsid+nohup this loop has no
# dependency on the laptop at all: close the lid, lose the network, it keeps
# going. Launch it with
#
#   setsid nohup bash slurm/finish_pipeline.sh > logs/finish_pipeline.log 2>&1 &
#
# It is deliberately cheap on the login node -- it sleeps, calls squeue, and
# submits sbatch jobs. No computation happens here.
#
# IDEMPOTENT AND RESUMABLE. Safe to launch at any point, including after the
# array has already finished, or after a previous copy died. Sampling skips
# runs that already have candidates; best-of-N overwrites its own CSV;
# verification is read-only. A lock file prevents two copies racing.
#
# THE ORDER IS LOAD-BEARING, not convenience:
#   1. sampling finishes COMPLETELY before scoring starts. Scoring reads
#      candidates_final.csv and sampling writes it; overlapping them once
#      produced an endpoint computed from a mixture of a 40-row and a 400-row
#      version of its own input (docs/04).
#   2. verification gates scoring. Scoring an array that is not a set of
#      controlled comparisons spends 40+ GPU-hours answering nothing, so a
#      verification failure exits 2 and submits NOTHING.
#   3. scoring waits for the array to drain. The per-user cap is gres/gpu=8
#      across all card types, so every GPU scoring takes is one the array
#      does not get.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

LOCK=.finish_pipeline.lock
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "another copy holds $LOCK -- exiting rather than racing it"; exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null' EXIT

say() { echo "[$(date +%m-%d\ %H:%M)] $*"; }
n_arms()    { ls -d results/arm_*/ 2>/dev/null | wc -l | tr -d ' '; }
n_done()    { for d in results/arm_*/; do [ -s "$d/summary.json" ] && echo x; done | wc -l | tr -d ' '; }
n_sampled() { ls results/arm_*/candidates_final.csv 2>/dev/null | wc -l | tr -d ' '; }
q()         { squeue -u "$USER" -h -n "$1" 2>/dev/null | wc -l | tr -d ' '; }

say "driver started on $(hostname)"

# ---------------------------------------------------------------- 1. sampling
# Keep candidate sampling in step with training so it is not one long serial
# tail at the end, then submit the remainder once training is complete. The
# ">=8 waiting" threshold batches the work; the "array done" clause is what
# releases a tail of 1-7 runs, which an earlier version could deadlock on by
# waiting forever for a batch that would never fill.
while :; do
  arr=$(q cs230-arms); smp=$(q cs230-sample)
  trained=$(n_done); sampled=$(n_sampled); todo=$((trained - sampled))
  say "array=$arr sampling=$smp trained=$trained/800 sampled=$sampled/800"

  if [ "$arr" -eq 0 ] && [ "$smp" -eq 0 ] && [ "$todo" -le 0 ] && [ "$trained" -ge 1 ]; then
    say "training complete ($trained runs) and every run sampled"
    break
  fi
  if [ "$smp" -eq 0 ] && { [ "$todo" -ge 8 ] || { [ "$arr" -eq 0 ] && [ "$todo" -gt 0 ]; }; }; then
    jid=$(sbatch --parsable slurm/sample_candidates.sbatch 2>&1)
    say "  $todo runs need candidates -> submitted $jid"
  fi
  sleep 300
done

# ------------------------------------------------------------ 2. verification
say "--- verification gate ---"
python scripts/check_frozen.py 2>&1 | tail -2

v=$(python scripts/verify_arms.py results/arm_* 2>&1)
echo "$v" | tail -25
if ! echo "$v" | grep -qE '^100/100 cells are controlled comparisons'; then
  say "STOP: verification did not report 100/100. Submitting no scoring."
  say "Every GPU-hour spent scoring an uncontrolled array answers nothing."
  exit 2
fi
if ! echo "$v" | grep -q 'all checks passed'; then
  say "STOP: 100/100 cells, but a check still failed. Submitting no scoring."
  exit 2
fi
say "verification passed: 100/100 cells are controlled comparisons"

# ---------------------------------------------------------------- 3. best-of-N
# The arm that isolates whether training helps at all. Without it scored,
# "the policy over-optimised the surrogate" and "no decoration of this core
# beats the lead" are indistinguishable.
say "--- best-of-N candidate set ---"
python scripts/bestofn_candidates.py 2>&1 | tail -4
BESTOFN=results/bestofn_final2/candidates_bestofn.csv
if [ ! -s "$BESTOFN" ]; then
  say "STOP: $BESTOFN missing after bestofn_candidates.py. Submitting no scoring."
  exit 2
fi

# ------------------------------------------------------------------ 4. scoring
say "--- submitting oracles ---"
jb=$(sbatch --parsable slurm/score_boltz.sbatch 2>&1); say "boltz $jb"
jv=$(sbatch --parsable slurm/score_vina.sbatch  2>&1); say "vina  $jv"
say "done. squeue -u $USER to watch; logs/boltz_* and logs/vina_* for progress."
