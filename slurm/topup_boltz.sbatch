#!/bin/bash
#SBATCH --job-name=cs230-topupboltz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/topupboltz_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/topupboltz_%A_%a.out
#
# The second Boltz pass, after the molecule key was corrected on 2026-11-28.
#
# WHY A SECOND PASS. The first submission sent the oracle the RAW `smiles`
# column -- the policy's unstandardized decode. The reward, the surrogate and
# the Tanimoto gate all act on the STANDARDIZED parent (src/reward/compose.py
# builds its fingerprints from the standardized SMILES), so
# `passes_eval_filter` is a property of that parent, and the raw decode is a
# different species for 8.6% of survivor rows: a counterion, a solvate, or
# another charge state. Boltz refuses a multi-component ligand outright, so
# those returned no score at all -- 43/652, 41/652, 44/652 and 55/652 missing
# in the four shards that finished, 95% of them multi-fragment. Keying on the
# raw string also double-counted one parent that appeared as both a free base
# and a salt: 10,415 raw survivors are 9,370 real molecules.
#
# --out-dir IS MANDATORY, not hygiene. The boltz prediction cache is keyed by
# a per-shard index (`m000123`) recorded in map_NNNN.json, and boltz runs
# without --override so it skips any record whose prediction directory already
# exists. Reusing results/oracle_boltz/ would therefore match THIS pass's
# m000123 against the FIRST pass's prediction for a different molecule, and
# write a confident score for the wrong structure. Separate directory, no
# overlap.
#
# --prescored reuses the first pass's work: for the ~91% of molecules whose raw
# decode already equals its standardized form, the score on disk is a score for
# the right species, so it is not recomputed.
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
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

PRE=results/oracle_boltz_wave1.csv
if [ ! -s "$PRE" ]; then
  echo "FAILED: $PRE missing. The driver must snapshot the first pass's"
  echo "scores before this array is submitted, or every molecule is rescored."
  exit 1
fi

python scripts/score_candidates.py \
  --scorer boltz --select passes_eval_filter --boltz-unit full \
  --candidates results/arm_*/candidates_*.csv \
    results/bestofn_final2/candidates_bestofn.csv \
  --out-dir results/oracle_boltz_std --prescored "$PRE" \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --accelerator gpu --seed 42 2>&1
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
