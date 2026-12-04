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
# CPU and not GPU. The reason is availability, not a claim about where the time
# goes: the `cpu` partition had 16,802 idle cores while `gpu` had 349 jobs
# pending behind the Graph-GA pass, so this starts now instead of queueing
# behind work that actually needs a card.
#
# CORRECTION. This comment previously argued that minimisation was not the cost
# -- parameterisation and AM1-BCC were -- citing 540 s/molecule at 100
# minimiser iterations against 460 s at 200. Those were two noisy
# single-molecule timings and the inference was wrong: the multi-pose run,
# which reuses one parameterisation across ten poses, spends roughly 2 min per
# additional pose, so minimisation is a large share. GPUs would help; they were
# simply not free. See slurm/mmgbsa_multipose.sbatch.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230mmgbsa
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-16}"

python scripts/mmgbsa_gate.py --run-id mmgbsa_gate_p2.5 \
  --padding 2.5 --platform CPU --max-iterations 500 2>&1 \
  | grep -vE "^WARNING: At low"
echo "=== done $(date) ==="
