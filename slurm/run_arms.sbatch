#!/bin/bash
# 90 arm runs as one array: 3 arms x 3 seeds x 10 leads.
#
#   sbatch slurm/run_arms.sbatch
#
# Target the `gpu` partition, not `pod` or `large_gpu`. the cluster describes `gpu`
# as optimized for single-node AI/ML work, which is exactly this: 90 independent
# single-GPU jobs on an 87M-parameter policy with ~590K trainable parameters.
# The H200 partitions are built for distributed training and would waste the
# card while queueing behind jobs that need the interconnect.
#
# Prefer the L40 nodes. The L40 has 48 GB, which closes the open practical risk
# in docs/01 change 3 (Boltz-2 wants 48 GB; 24 GB was "at the floor") in
# hardware rather than in budget.
#
# BEFORE SUBMITTING, see docs/04 "Pre-flight". In particular, pre-download
# safe-gpt into a shared HF cache: compute nodes typically have no outbound
# internet, and without it all 90 tasks die identically at model load.

#SBATCH --job-name=cs230-arms
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-89
#SBATCH --output=logs/arm_%A_%a.out
#SBATCH --error=logs/arm_%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# No outbound internet on compute nodes: point at a cache populated from a
# login node and refuse to reach the network.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# .venv is gitignored, so it does not arrive with the repo: it must be rebuilt
# on the cluster for x86_64 + CUDA at exactly this path. Fail with a readable
# message rather than 90 array tasks dying on a missing interpreter.
if [ ! -x .venv/bin/python ]; then
  echo "no .venv at $PWD/.venv -- rebuild it on the cluster first (docs/04 pre-flight step 2)" >&2
  exit 1
fi
source .venv/bin/activate

if [ ! -f configs/prompts.yaml ]; then
  echo "configs/prompts.yaml missing -- run scripts/screen_prompts.py first (docs/04 pre-flight step 3a)" >&2
  exit 1
fi

ARMS=(fixed curriculum loosening)
mapfile -t LEADS < configs/evaluation_leads.txt
if [ "${#LEADS[@]}" -ne 10 ]; then
  echo "expected 10 leads, found ${#LEADS[@]}" >&2; exit 1
fi

i="${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}"
arm="${ARMS[$(( i / 30 ))]}"
seed=$(( (i / 10) % 3 ))
lead="${LEADS[$(( i % 10 ))]}"

echo "task $i -> arm=$arm seed=$seed lead=$lead on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

srun python scripts/run_arm.py \
  --arm "$arm" --seed "$seed" --lead "$lead" \
  --updates "${UPDATES:-1250}" \
  --group-size "${GROUP_SIZE:-8}" \
  --surrogate-run surrogate_relead84347 \
  --accelerator gpu \
  --run-id "arm_${arm}_s${seed}_${lead}"
