#!/bin/bash
#SBATCH --job-name=cs230-scorevina
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-199
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/vina_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/vina_%A_%a.out
#
# Vina over every candidate clearing its lead's evaluation floor, which is the
# coverage docs/01 specifies. Sharded because the molecule count is large and
# the `cpu` partition is not the constraint: 16,802 of 21,600 cores were idle
# when this was written.
#
# Sizing, from measured costs. A docking at exhaustiveness 32 on 16 cores takes
# ~47 s, i.e. ~0.21 core-hours. Candidate dedup matters a great deal here: the
# arms share a core and a floor, so the same decoration recurs across seeds and
# arms, and on the first finished arm 400 draws gave 95 distinct molecules.
# Run with --count-only FIRST to get the real unique total, then set the array
# width so each task handles a few hundred molecules:
#
#   python scripts/score_candidates.py --scorer vina --select passes_eval_filter \
#       --candidates 'results/arm_*/candidates_*.csv' \
#         results/bestofn_final2/candidates_bestofn.csv --count-only
#
# Each task is resumable: it appends to its own shard CSV and skips molecules
# already there, so hitting the walltime costs one molecule rather than a shard.
#
# Coverage widened 2026-11-27 to all three checkpoints and best-of-N, to
# match what Boltz now scores (docs/01 change 7). Vina failed its validation
# gate (change 6) so it adjudicates nothing on its own, but the
# agreement-conditioned CONFIRMATORY endpoint needs both scorers on the SAME
# molecules -- scoring a narrower set here would silently shrink that
# endpoint's intersection to the final checkpoint. Vina is CPU and the cpu
# partition had 16,802 idle cores, so the wider set is close to free.
#
# NOTE: do not run this while anything is re-sampling candidates_final.csv.
# Doing so once gave an endpoint computed from a mixture of two versions of its
# own input (docs/04).
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230eval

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

# N_SHARDS must stay at the ORIGINAL array width when individual shards are
# resubmitted. The shard split is `i % n_shards == shard`, so a resubmit of
# `--array=3` alone would set SLURM_ARRAY_TASK_COUNT=1, make n_shards 1, and
# then `i % 1 == 3` matches nothing: the job prints "0 molecules", exits 0 and
# writes no CSV, which looks exactly like the failure it was sent to repair.
# heal_oracles.sh therefore passes N_SHARDS_FIXED, which wins over the
# array-derived value.
N_SHARDS="${N_SHARDS_FIXED:-${SLURM_ARRAY_TASK_COUNT:-200}}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"

python scripts/score_candidates.py \
  --scorer vina --select passes_eval_filter \
  --candidates results/arm_*/candidates_*.csv \
    results/bestofn_final2/candidates_bestofn.csv \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --padding 2.5 --exhaustiveness 32 --seed 42 2>&1 | grep -vE "^WARNING: At low"
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
