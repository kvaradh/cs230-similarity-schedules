#!/bin/bash
#SBATCH --job-name=cs230-scoreboltz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_rtx_pro_6000:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-19
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/boltz_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/boltz_%A_%a.out
#
# Boltz-2 over the candidate subset. Boltz is the only scorer that passed its
# validation gate (docs/01 change 6: -0.4380 p 0.0047, against Vina's +0.0702
# p 0.667), so it carries the primary claim and its coverage is the budget that
# matters.
#
# Measured at ~21 s/complex on one GPU. Unit is (lead, arm) with seeds pooled
# -- docs/01 says "top-k 25" without naming a unit, so score_candidates.py
# takes it as an explicit flag and records it:
#   50 per (lead, arm)        ~4,000 complexes  ~23 GPU-hours
# With Vina uninformative, the GPU hours once split across two oracles now buy
# coverage for one, so 50 rather than 25. Replicate noise is small (0.06
# kcal/mol, SNR 19.4), so the extra coverage buys sampling precision rather
# than noise averaging.
#
# The subset is drawn at RANDOM, not as top-k by surrogate reward. Measured on
# one complete cell, top-25 by reward sends 17 distinct molecules to the oracle
# against 50 for a random draw of the same per-arm size, and RAISES the mean
# pairwise Jaccard between arms from 0.31 to 0.54 -- it shows the oracle
# precisely the molecules the arms agree on, and conditions selection on the
# quantity the policy over-optimised.
#
# Deliberately a different GPU type from the arm array: the 800-task array
# holds a higher priority on its own type for the same user, so a request for
# that type here would wait behind all of it.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load SITE_MODULES && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230eval
export BOLTZ_CACHE=/scratch/user/$USER/.boltz_cache

N_SHARDS="${SLURM_ARRAY_TASK_COUNT:-20}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"

python scripts/score_candidates.py \
  --scorer boltz --select passes_eval_filter --boltz-unit lead-arm --top-k 50 \
  --candidates results/arm_*/candidates_final.csv \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --accelerator gpu --seed 42 2>&1
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
