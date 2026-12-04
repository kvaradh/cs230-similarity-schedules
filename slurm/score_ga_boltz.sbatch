#!/bin/bash
#SBATCH --job-name=cs230-gaboltz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/gaboltz_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/gaboltz_%A_%a.out
#
# The third oracle pass: Graph-GA's candidates, scored by the same oracle, at
# the same settings, keyed the same way.
#
# WHY A THIRD PASS rather than folding Graph-GA into the second. The top-up
# pass freezes its prescored set and its shard split before submission, which
# is what makes it reproducible; Graph-GA's runs did not exist then. Adding
# candidates to a submitted array would have changed the molecule list under
# the shards already running, and for boltz that is not merely wasteful -- the
# prediction cache is keyed by a per-shard m-index, so the same index would
# have mapped to a different molecule. Separate submission, separate out-dir.
#
# --prescored is the merged result of the first two passes, so only molecules
# Graph-GA found that no arm proposed are scored. The arms and Graph-GA share
# a core and a floor, so the overlap is real and worth not paying for twice.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230eval

# Thread cap -- a hang fix, see score_boltz.sbatch for the gdb evidence.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_WAIT_POLICY=passive
export BOLTZ_CACHE=/scratch/user/$USER/.boltz_cache

N_SHARDS="${N_SHARDS_FIXED:-${SLURM_ARRAY_TASK_COUNT:-16}}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"

PRE=results/oracle_boltz_passes12.csv
if [ ! -s "$PRE" ]; then
  echo "FAILED: $PRE missing. The driver must snapshot the first two passes"
  echo "before this array runs, or every molecule is scored a second time."
  exit 1
fi
if ! ls results/graphga_s*_CHEMBL*/candidates_final.csv >/dev/null 2>&1; then
  echo "FAILED: no Graph-GA candidates. Run slurm/run_graphga.sbatch first."
  exit 1
fi

python scripts/score_candidates.py \
  --scorer boltz --select passes_eval_filter --boltz-unit full --accelerator gpu \
  --candidates results/arm_*/candidates_*.csv \
    results/bestofn_final2/candidates_bestofn.csv \
    results/graphga_s*_CHEMBL*/candidates_final.csv \
  --out-dir results/oracle_boltz_ga --prescored "$PRE" \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --seed 42 2>&1 | grep -vE "^WARNING: At low"
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
