#!/bin/bash
#SBATCH --job-name=cs230-sample
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=24G
#SBATCH --time=08:00:00
#SBATCH --array=0-39
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/sample_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/sample_%A_%a.out
#
# Turn trained adapters into scored candidate sets. This is the step between
# the arm array and the oracles, and it must run before either scoring job.
#
# On CPU deliberately. Measured: 400 draws takes ~26 s per checkpoint on 16
# cores, so all three checkpoints over 800 runs is roughly 17 CPU-hours --
# nothing, against 16,802 idle cores -- and it leaves every GPU to the arm
# array rather than competing with it.
#
# ONLY FINISHED RUNS. A run directory is created when training starts, so
# directory existence means nothing; summary.json means the run completed.
# Sampling a half-trained adapter would silently produce candidates from a
# policy that never finished.
#
# Resumable: a run whose candidates_final.csv already exists is skipped, so
# this can be re-submitted as more cells finish rather than waiting for all 800.
#
# All three checkpoints are sampled because it is cheap, and the
# initial/middle sets answer the diversity question (does a tightening floor
# collapse the policy harder than a fixed one?) from runs already paid for.
# Only candidates_final.csv is sent to the oracles -- that is where the cost is.
#
# DO NOT run this while an oracle scoring job is reading candidates_final.csv.
# Doing so once produced an endpoint computed from a mixture of two versions of
# its own input (docs/04).
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh

# THREAD CAP -- not tuning, a hang fix. Measured 2026-11-28: sampling shard 18
# of 40 livelocked for 2 hours on gcpu2-05, 34 threads at 354% CPU writing
# nothing. gdb put every thread in gomp_team_barrier_wait_end underneath
# torch.topk (HuggingFace's default top_k=50 sampling warper) -- OpenMP threads
# busy-waiting at a barrier, not computing. The node has 336 cores and Slurm
# gave the job 16, and torch sizes its pool from the machine rather than the
# cgroup, so the barrier is contended by threads that cannot all be scheduled.
# 39 of 40 shards survived it, which is what a thread race looks like.
#   OMP_NUM_THREADS matches the pool to the allocation.
#   OMP_WAIT_POLICY=passive makes waiting threads sleep instead of spin, so a
#   contended barrier cannot burn an entire walltime.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_WAIT_POLICY=passive

N_SHARDS="${SLURM_ARRAY_TASK_COUNT:-40}"
I="${SLURM_ARRAY_TASK_ID:-0}"
echo "node $(hostname)  shard ${I}/${N_SHARDS}  $(date)"

# Finished runs, deterministically ordered, sharded by index.
mapfile -t ALL < <(for d in results/arm_*/; do
                     [ -s "$d/summary.json" ] && echo "$d"
                   done | sort)
echo "finished runs available: ${#ALL[@]}"

MINE=()
for ((k=I; k<${#ALL[@]}; k+=N_SHARDS)); do
  d="${ALL[$k]}"
  if [ -s "${d}candidates_final.csv" ]; then continue; fi   # already done
  MINE+=("$d")
done
echo "this shard will sample: ${#MINE[@]}"

if [ "${#MINE[@]}" -eq 0 ]; then
  echo "nothing to do"; exit 0
fi

# One invocation for the whole shard: sample_candidates.py loads the frozen
# policy ONCE and reuses it across runs, so batching avoids 20 model loads.
python scripts/sample_candidates.py \
  --run "${MINE[@]}" \
  --checkpoint all --n 400 --oracle-n 25 --accelerator cpu 2>&1
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
