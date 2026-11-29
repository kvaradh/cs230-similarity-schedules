#!/bin/bash
#SBATCH --job-name=cs230-mmgbsa
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=logs/mmgbsa_gate_%j.out
#SBATCH --error=logs/mmgbsa_gate_%j.err
#
# docs/01's oracle validation gate, third scorer: MM-GBSA.
#
# CPU and not GPU, deliberately. The smoke test measured 540 s/molecule with
# minimisation capped at 100 iterations and 460 s at 200, i.e. the minimiser is
# not the cost -- parameterisation and AM1-BCC charge assignment are, and
# neither is GPU-accelerated. The `cpu` partition also had 16,802 idle cores
# while `gpu` had 349 jobs pending behind the Graph-GA pass, so this runs now
# instead of queueing behind work that actually needs a card.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load SITE_MODULES && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230mmgbsa
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

python scripts/mmgbsa_gate.py --run-id mmgbsa_gate_p2.5 \
  --padding 2.5 --platform CPU --max-iterations 500 2>&1 \
  | grep -vE "^WARNING: At low"
echo "=== done $(date) ==="
