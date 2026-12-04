#!/bin/bash
#SBATCH --job-name=cs230-mmgu
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-39
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/mmgu_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/mmgu_%A_%a.out
#
# MM-GBSA gate, unrestrained receptor, with the gas-phase/solvation decomposition.
#
# TWO ARMS, SUBMITTED TOGETHER, because the restraint is the variable under
# test and the previous restrained run predates the decomposition code. Only
# --restrain differs between this file and its twin, so the comparison is
# controlled the same way the arm array is.
#
# --restrain 0 kcal/mol/A^2. The restrained arm pins receptor heavy atoms and
# so cannot show induced fit; the unrestrained arm can, and is ~5x slower
# because 4,665 protein atoms are free. Both record receptor heavy-atom RMSD
# after minimisation, which is what says whether a changed dG is better
# physics or a protein the minimiser wrecked -- the energy alone cannot
# distinguish those.
#
# ONE MOLECULE PER TASK. Measured ~10 min/pose unrestrained, so 10 poses is
# ~100 min per molecule and 40 molecules is ~67 h serially. The `cpu`
# partition had 16,802 idle cores.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230mmgbsa
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

N_SHARDS="${SLURM_ARRAY_TASK_COUNT:-40}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  restrain=0  $(date)"

python scripts/mmgbsa_gate.py --run-id mmgbsa_unrestrained_p2.5 \
  --padding 2.5 --platform CPU --max-iterations 500 --n-rescore 10 \
  --restrain 0 \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" 2>&1 \
  | grep -vE "^WARNING: At low"
echo "=== done $(date) ==="
