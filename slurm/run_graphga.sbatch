#!/bin/bash
#SBATCH --job-name=cs230-graphga
#SBATCH --partition=cpu
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --array=0-99
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/graphga_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/graphga_%A_%a.out
#
# The Graph-GA baseline: 10 seeds x 10 leads = 100 runs, matching the arms'
# seed and lead coverage exactly so the comparison is paired per lead the same
# way every other comparison in this study is.
#
# 8h walltime, not 4h: the run continues from its own population until the
# evaluation budget is spent or a chunk stops finding new molecules, so the
# generation count is not known in advance. 374 s per 98 generations against a
# 2,000-generation cap is ~2.1 h worst case; 8 h leaves room for a slow node
# without risking the array on an estimate.
#
# CPU, NOT GPU, and this is a measurement rather than a preference. In GRPO
# generation is 99.9% of wall time and the reward 0.1%; here there is no
# generator at all, so the reward IS the work -- a 5-member D-MPNN ensemble
# plus RDKit over 20,000 molecules. Measured on one lead, 98 generations took
# 374 s, and
# the `cpu` partition had 16,802 idle cores. Taking a GPU would compete with
# the oracle scoring for the one resource that is capped (gres/gpu=8 per user).
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230

# Thread cap -- the same hang fix as the scoring arrays. See
# score_boltz.sbatch for the gdb evidence; this job runs torch on a node whose
# core count is far larger than its allocation, which is the condition that
# triggered it.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_WAIT_POLICY=passive

mapfile -t LEADS < configs/evaluation_leads.txt
if [ "${#LEADS[@]}" -ne 10 ]; then
  echo "expected 10 leads, found ${#LEADS[@]}" >&2; exit 1
fi

i="${SLURM_ARRAY_TASK_ID}"
seed=$(( i / 10 ))
lead="${LEADS[$(( i % 10 ))]}"
RUN_ID="graphga_s${seed}_${lead}"

# Idempotent, like the arm array: a resubmission fills gaps rather than
# redoing finished work.
if [ -s "results/$RUN_ID/summary.json" ]; then
  echo "task $i -> results/$RUN_ID already complete; skipping"
  exit 0
fi

# PRECONDITION: the arm runs must exist, because run_graphga.py READS each
# lead's evaluation floor from their summary.json rather than re-deriving it.
# A re-derived floor would differ from the one the arms were judged at by a
# little, and every Graph-GA-vs-arm comparison would then be a comparison at
# two thresholds. The script fails loudly if the floor is missing, so this is
# a note rather than a check.

echo "task $i -> seed=$seed lead=$lead on $(hostname)  $(date)"
srun python scripts/run_graphga.py \
  --lead "$lead" --seed "$seed" --accelerator cpu 2>&1
rc=$?
echo "=== done $(date)  exit $rc ==="
exit $rc
