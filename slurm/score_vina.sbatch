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
#       --candidates 'results/arm_*/candidates_final.csv' --count-only
#
# Each task is resumable: it appends to its own shard CSV and skips molecules
# already there, so hitting the walltime costs one molecule rather than a shard.
#
# NOTE: do not run this while anything is re-sampling candidates_final.csv.
# Doing so once gave an endpoint computed from a mixture of two versions of its
# own input (docs/04).
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load SITE_MODULES && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230eval

N_SHARDS="${SLURM_ARRAY_TASK_COUNT:-200}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"

python scripts/score_candidates.py \
  --scorer vina --select passes_eval_filter \
  --candidates results/arm_*/candidates_final.csv \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --padding 2.5 --exhaustiveness 32 --seed 42 2>&1 | grep -vE "^WARNING: At low"
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
