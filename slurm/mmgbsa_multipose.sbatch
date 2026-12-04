#!/bin/bash
#SBATCH --job-name=cs230-mmgbsaM
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --array=0-19
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/mmgbsaM_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/mmgbsaM_%A_%a.out
#
# The MM-GBSA gate again, letting the scorer pick its own pose.
#
# WHY: the first run scored only Vina's top pose, and Vina's ranking failed its
# own validation gate -- so MM-GBSA was handed a geometry chosen by an
# instrument measured to be uninformative. The 2-molecule smoke test showed
# that matters: neither molecule's best pose was Vina's first (pose 2 and pose
# 1 won), and the dG spread across 5 poses was 15.83 and 7.74 kcal/mol, an
# order of magnitude more than any binding signal.
#
# WHY AN ARRAY: measured 35.6 min/molecule for 5 poses, so 40 x 10 poses is
# ~24 h serially. 20 tasks of 2 molecules is a couple of hours, and the `cpu`
# partition had 16,802 idle cores while `gpu` had 349 jobs pending.
#
# 10 of Vina's 20 poses, not all 20. That is a budget decision and is stated as
# a limitation rather than described as exhaustive.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230mmgbsa
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

N_SHARDS="${SLURM_ARRAY_TASK_COUNT:-20}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"

python scripts/mmgbsa_gate.py --run-id mmgbsa_multipose_p2.5 \
  --padding 2.5 --platform CPU --max-iterations 500 --n-rescore 10 \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" 2>&1 \
  | grep -vE "^WARNING: At low"
echo "=== done $(date) ==="
