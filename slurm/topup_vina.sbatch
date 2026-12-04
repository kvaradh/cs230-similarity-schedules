#!/bin/bash
#SBATCH --job-name=cs230-topupvina
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --array=0-199
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/topupvina_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/topupvina_%A_%a.out
#
# Vina's second pass, for the same reason as topup_boltz.sbatch: the first pass
# was keyed on the policy's raw decode rather than the standardized parent the
# reward actually scored. Vina is confirmatory only -- it failed its validation
# gate at +0.0702 p=0.667 against Boltz's -0.4380 p=0.0047 (docs/01 change 6)
# -- so this does not gate the endpoint. It is topped up anyway because the
# agreement-conditioned confirmatory statistic compares the two scorers over
# the same molecules, and CPU is not the constraint.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230eval

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_WAIT_POLICY=passive

N_SHARDS="${N_SHARDS_FIXED:-${SLURM_ARRAY_TASK_COUNT:-200}}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"

PRE=results/oracle_vina_wave1.csv
if [ ! -s "$PRE" ]; then
  echo "FAILED: $PRE missing; the driver must snapshot the first pass first."
  exit 1
fi

python scripts/score_candidates.py \
  --scorer vina --select passes_eval_filter \
  --candidates results/arm_*/candidates_*.csv \
    results/bestofn_final2/candidates_bestofn.csv \
  --out-dir results/oracle_vina_std --prescored "$PRE" \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --padding 2.5 --exhaustiveness 32 --seed 42 2>&1 | grep -vE "^WARNING: At low"
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
