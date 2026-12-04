#!/bin/bash
#SBATCH --job-name=cs230-scoreboltz
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --array=0-15
#SBATCH --output=/scratch/user/%u/cs230-similarity-schedules/logs/boltz_%A_%a.out
#SBATCH --error=/scratch/user/%u/cs230-similarity-schedules/logs/boltz_%A_%a.out
#
# Boltz-2 over EVERY eval-filter survivor, all three checkpoints, plus
# best-of-N. Boltz is the only scorer that passed its validation gate
# (docs/01 change 6: -0.4380 p 0.0047, against Vina's +0.0702 p 0.667), so it
# carries the primary claim and its coverage is the budget that matters.
#
# COVERAGE (docs/01 change 7, decided 2026-11-27 before any production score
# was read). This used to score a random 50 per (lead, arm) with seeds pooled.
# That budget was costed against sampled ROWS, and scoring is deduplicated on
# canonical SMILES, so it overstated the work by a factor of 61: measured over
# the first 151 runs, 147,347 survivor rows across the three checkpoints
# collapse to 2,417 distinct molecules. Projected to 800 runs plus best-of-N's
# 2,247, that is roughly 7,000-10,000 complexes, 41-58 GPU-hours, 5-7 hours
# across the 8 GPUs the per-user cap allows. Scoring everything is cheaper
# than the subset it replaces, and it removes the "which subset?" question
# rather than answering it -- a question that was answered WRONG once already
# (top-k by surrogate reward sent a third as many distinct molecules and
# raised inter-arm Jaccard from 0.31 to 0.54, showing the oracle precisely the
# molecules the arms agree on).
#
# PRECONDITION: results/bestofn_final2/candidates_bestofn.csv must exist.
#   python scripts/bestofn_candidates.py
# It needs at least one finished arm run per lead, because it reads each
# lead's evaluation floor from the runs rather than re-deriving it.
#
# RUN THIS ONLY AFTER THE ARM ARRAY HAS DRAINED. The per-user cap is
# gres/gpu=8 across ALL card types (QOS MaxTRESPU: gres/gpu=8), so every GPU
# this takes is one the array does not get.
#
# UNTYPED --gres on purpose, unlike the arm array which pins nvidia_l40s.
# Training pins a card type because within a (lead, seed) cell the arms must
# differ only in the floor schedule, so two arms on different kernels would
# confound the one manipulated variable. Scoring has no such requirement, and
# cannot acquire one: molecules are deduplicated, so a molecule gets exactly
# ONE score that every arm proposing it then shares. A card-type difference
# therefore cannot differ between arms for the same molecule -- it adds noise
# across molecules, never bias between arms. Taking whatever frees first is
# strictly faster, and the device is recorded per shard below for audit.
#
# DO NOT run two scoring jobs writing the same out-dir concurrently. That
# happened once: two jobs wrote candidates_final.csv at the same time and the
# endpoint silently mixed a 40-row and a 400-row version of its own input.
# Shards are disjoint by construction; separate SUBMISSIONS are not.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh -- see slurm/env.sh.example}" && module load miniforge3
source "$_CONDA_ROOT/etc/profile.d/conda.sh"
conda activate cs230eval

# THREAD CAP -- not tuning, a hang fix. Measured 2026-11-28: sampling shard 18
# of 40 livelocked for 2 hours on gcpu2-05, 34 threads at 354% CPU writing
# nothing. gdb put every thread in gomp_team_barrier_wait_end underneath
# torch.topk (HuggingFace's default top_k=50 sampling warper) -- OpenMP threads
# busy-waiting at a barrier, not computing. The node has 336 cores and Slurm
# gave the job 16, and torch sizes its pool from the machine rather than the
# cgroup, so the barrier is contended by threads that cannot all be scheduled.
# 39 of 40 shards survived it, which is what a thread race looks like.
#   OMP_NUM_THREADS matches the pool to the allocation.
#   OMP_WAIT_POLICY=passive makes waiting threads sleep instead of spin, so a
#   contended barrier cannot burn an entire walltime.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_WAIT_POLICY=passive
export BOLTZ_CACHE=/scratch/user/$USER/.boltz_cache

# N_SHARDS must stay at the ORIGINAL array width when individual shards are
# resubmitted. The shard split is `i % n_shards == shard`, so a resubmit of
# `--array=3` alone would set SLURM_ARRAY_TASK_COUNT=1, make n_shards 1, and
# then `i % 1 == 3` matches nothing: the job prints "0 molecules", exits 0 and
# writes no CSV, which looks exactly like the failure it was sent to repair.
# heal_oracles.sh therefore passes N_SHARDS_FIXED, which wins over the
# array-derived value.
N_SHARDS="${N_SHARDS_FIXED:-${SLURM_ARRAY_TASK_COUNT:-16}}"
echo "node $(hostname)  shard ${SLURM_ARRAY_TASK_ID}/${N_SHARDS}  $(date)"
nvidia-smi --query-gpu=name --format=csv,noheader | head -1

BESTOFN=results/bestofn_final2/candidates_bestofn.csv
if [ ! -s "$BESTOFN" ]; then
  echo "FAILED: $BESTOFN missing. Run scripts/bestofn_candidates.py first."
  echo "best-of-N is the arm that isolates whether training helps at all;"
  echo "scoring the trained arms without it cannot answer that."
  exit 1
fi

python scripts/score_candidates.py \
  --scorer boltz --select passes_eval_filter --boltz-unit full \
  --candidates results/arm_*/candidates_*.csv "$BESTOFN" \
  --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" \
  --accelerator gpu --seed 42 2>&1
rc=${PIPESTATUS[0]}
echo "=== done $(date)  exit $rc ==="
exit $rc
