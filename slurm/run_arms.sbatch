#!/bin/bash
# The full design as one array: 8 configurations x 10 seeds x 10 leads = 800 runs.
# (Was 90 = 3 arms x 3 seeds x 10 leads before 2026-11-27; see the configuration
#  table below for what the eight are and why.)
#
#   sbatch slurm/run_arms.sbatch
#
# Partition. the cluster has five: `cpu`, `gpu`, `pod`, `large_gpu` and `community`
# ("Compute Hardware ()", read 2026-11-26). `gpu` is the right one -- the
# wiki describes it as "optimized for single-node AI and ML workloads", which is
# exactly 90 independent single-GPU jobs on an 87M-parameter policy with ~590K
# trainable parameters. `pod` (64 H200) and `large_gpu` (116 H200 / H200 NVL)
# are built for distributed training; `pod` also needs an access request plus a
# consultation in which the workload must be shown to "effectively utilize
# large-scale GPU resources", which this one cannot, and `large_gpu` is contributing-group
# customers first with academic backfill. `community` is CPU-only but has a
# 14-day walltime on 3,840 cores -- that is where the Vina docking sweep
# belongs, not here.
#
# The `gpu` partition holds 34 GPUs across 20 nodes, in three flavours.
# Measured with `sinfo` on a login node 2026-11-26 -- BOTH wiki hardware tables
# were wrong, in different directions, so trust this:
#   7 nodes  gpu:nvidia_l40s:2          (14 GPUs, 48 GB each)
#   7 nodes  gpu:nvidia_rtx_pro_6000:2  (14 GPUs, ~96 GB)
#   6 nodes  gpu:nvidia_h100_nvl:1      ( 6 GPUs, ~94 GB)
# Capacities are manufacturer specs; the CUDA check below prints what the job
# actually got. Partition walltime is 4 days, so --time is not binding.
#
# THE TYPED --gres IS MANDATORY, NOT TUNING. Untyped, Slurm would spread the 90
# tasks over all three cards, so the `fixed` run for a (lead, seed) could train
# on an L40S while its `curriculum` twin trained on an H100 NVL. Different
# kernels, different reduction orders: divergence that is NOT the floor
# schedule, which is the one thing CLAUDE.md requires to be identical between
# those two arms. See docs/04 "Pin the GPU model".
#
# `nvidia_l40s` is the pin: 14 of the 34 GPUs, tied for the largest pool, and
# 48 GB is far more than an 87M-parameter policy with a 590K-parameter adapter
# needs. run_arm.py records `device_name` in summary.json and verify_arms.py
# fails a cell whose arms disagree on it, so a wrong pin is caught rather than
# silently averaged into a result.
#
# `logs/` MUST EXIST AT SUBMIT TIME. Slurm opens --output/--error before the
# job body runs, so the `mkdir -p logs` below is too late to help: with no
# logs/ directory every array task fails instantly on "unable to open output
# file", which reads like a cluster fault rather than a missing directory.
# logs/.gitkeep keeps it in the repo; an rsync that excludes logs/ drops it.
#
# BEFORE SUBMITTING, see docs/04 "Pre-flight". Two storage traps:
#   - Home is capped at 20 GiB. A CUDA torch environment alone is several GB
#     before the HF cache. Keep the repo, the environment and HF_HOME on
#     scratch, not in $HOME.
#   - Scratch is NOT backed up, data older than 30 days is removed
#     automatically, and everything is cleared at quarterly maintenance. Push
#     results to git or copy them to backed-up storage as they land.

#SBATCH --job-name=cs230-arms
#SBATCH --partition=gpu
#SBATCH --gres=gpu:nvidia_l40s:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --array=0-799
#SBATCH --output=logs/arm_%A_%a.out
#SBATCH --error=logs/arm_%A_%a.err

# No throttling, and this is measured rather than assumed. 2026-11-26:
# `sacctmgr show assoc` returns EMPTY MaxJobs/MaxSubmit/MaxWall for account
# the scheduler account, and MaxArraySize is 5000 -- so there is no per-user concurrency cap
# to work around, despite the wiki's Quickstart table claiming 4 jobs per user.
# Concurrency is bounded only by free nvidia_l40s GPUs, shared with other users.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$PWD}"
mkdir -p logs

# No outbound internet on compute nodes: point at a cache populated from a
# login node and refuse to reach the network.
export HF_HOME="${HF_HOME:-$PWD/.hf_cache}"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# How Python gets onto PATH is cluster-specific and does not belong in the array
# script. On the cluster the documented route is `module load miniforge3` plus a
# conda env, not a venv. If slurm/env.sh exists it is sourced and is responsible
# for putting the right `python` first on PATH; otherwise fall back to the local
# .venv layout. .venv is gitignored, so it does not arrive with the repo.
if [ -f slurm/env.sh ]; then
  source slurm/env.sh
elif [ -x .venv/bin/python ]; then
  source .venv/bin/activate
else
  echo "no slurm/env.sh and no $PWD/.venv -- build the environment on the cluster" >&2
  echo "first and, if it is not a .venv, write slurm/env.sh to activate it" >&2
  echo "(docs/04 pre-flight step 2)" >&2
  exit 1
fi

if [ ! -f configs/prompts.yaml ]; then
  echo "configs/prompts.yaml missing -- run scripts/screen_prompts.py first (docs/04 pre-flight step 3a)" >&2
  exit 1
fi

# A CPU-only torch wheel is the expensive silent failure here: --accelerator gpu
# would fall back to CPU, every job would take ~30x longer, and the logs would
# look healthy. Measured on CPU: 126 s/update. Refuse rather than burn the
# array.
python - <<'PYCHECK'
import sys
import torch
if not torch.cuda.is_available():
    sys.exit("torch reports no CUDA device: this is a CPU-only install, and the "
             "run would silently fall back to CPU at ~30x the wall time. Rebuild "
             "with a CUDA wheel.")
print(f"cuda ok: {torch.cuda.get_device_name(0)}, "
      f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB", flush=True)
PYCHECK

# Eight configurations: (arm, shape, p_end). Shape is inert for a fixed arm,
# which is why there are 8 and not 12.
#
#   0  fixed      -         p=0.25   tight baseline, at the evaluation quantile
#   1  fixed      -         p=0.50   MEAN-MATCHED control (added 2026-11-27)
#   2  curriculum linear    0.75 -> 0.25
#   3  curriculum cosine    0.75 -> 0.25
#   4  curriculum step      0.75 -> 0.25
#   5  loosening  linear    0.25 -> 0.75
#   6  loosening  cosine    0.25 -> 0.75
#   7  loosening  step      0.25 -> 0.75
#
# Why fixed@0.50 exists. `curriculum vs fixed@0.25` is confounded: curriculum
# traverses p 0.75->0.25 for a MEAN pass fraction of 0.50, against the tight
# arm's 0.25, so it trains at half the average constraint. The dead-group
# mechanism this project rests on predicts "looser average -> more live
# gradient" and is AGNOSTIC TO DIRECTION, so it predicts curriculum ~
# loosening > fixed -- exactly the pattern a mean-constraint confound produces.
# fixed@0.50 is mean-matched to both moving arms and separates the two:
#
#   curriculum vs fixed@0.50   movement, at matched mean constraint
#   curriculum vs loosening    DIRECTION, at matched mean constraint
#   fixed@0.25 vs fixed@0.50   constraint LEVEL, with no movement at all
#
# The three shapes restore docs/04's cut "five-shape schedule ablation"; linear,
# cosine and step are already implemented in src/policy/schedules.py. 10 seeds
# restores the other cut, whose own condition was "scale up only if a run turns
# out to be cheap" -- measured 0.62 s/update at G=16, so ~13 min per run.
CFG_ARM=(fixed      fixed      curriculum curriculum curriculum loosening  loosening  loosening)
CFG_SHAPE=(linear   linear     linear     cosine     step       linear     cosine     step)
CFG_PEND=(0.25      0.50       0.25       0.25       0.25       0.25       0.25       0.25)

mapfile -t LEADS < configs/evaluation_leads.txt
if [ "${#LEADS[@]}" -ne 10 ]; then
  echo "expected 10 leads, found ${#LEADS[@]}" >&2; exit 1
fi
if [ "${#CFG_ARM[@]}" -ne 8 ] || [ "${#CFG_SHAPE[@]}" -ne 8 ] || [ "${#CFG_PEND[@]}" -ne 8 ]; then
  echo "configuration table is not 8 wide" >&2; exit 1
fi

i="${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID}"

# CELL-MAJOR ordering, changed 2026-11-27. Consecutive tasks are the eight
# configurations of ONE (seed, lead) cell, so a cell completes every 8 tasks.
#
# The previous config-major mapping (c = i / 100) ran all 100 cells of
# configuration 0, then all of 1, and so on -- which means no cell is complete,
# and therefore NO controlled comparison exists, until task 700 of 800. At the
# measured ~5.25 min/run of effective throughput that is about 61 hours before
# the first comparable pair, with nothing to score or sanity-check until then.
# Cell-major gives the first complete cell in under an hour and a new one
# roughly every 45 minutes, so oracle scoring and the endpoint overlap training
# instead of queueing behind all of it. The 800 runs are identical either way;
# only the order changes, and each run is independent.
c=$(( i % 8 ))                   # configuration
cell=$(( i / 8 ))                # 0..99, one (seed, lead) cell
seed=$(( cell / 10 ))            # 0..9
lead="${LEADS[$(( cell % 10 ))]}"
arm="${CFG_ARM[$c]}"
shape="${CFG_SHAPE[$c]}"
pend="${CFG_PEND[$c]}"

# Skip a run that already finished, so the array can be resubmitted (after a
# reordering, or to fill gaps) without redoing completed work. The label must
# match run_arm.py's arm_label exactly: "%g" turns 0.50 into 0.5, which is what
# verify_arms.py expects as fixed@p0.5.
if [ "$arm" = "fixed" ]; then
  label="fixed@p$(printf '%g' "$pend")"
else
  label="$arm-$shape"
fi
RUN_ID="arm_${label}_s${seed}_${lead}"
if [ -s "results/$RUN_ID/summary.json" ]; then
  echo "task $i -> results/$RUN_ID already complete; skipping"
  exit 0
fi

echo "task $i -> arm=$arm shape=$shape p_end=$pend seed=$seed lead=$lead on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

# --eval-pass-fraction is passed explicitly and IDENTICALLY for every
# configuration. It is the evaluation filter quantile (docs/01 change 4, role
# 2), which must be shared across arms within a lead even though the training
# trajectories differ, and it is deliberately NOT derived from --p-end -- doing
# that would hand fixed@0.50 a different filter from every other arm and make
# its cell an uncontrolled comparison.
#
# run-id is left to run_arm.py, which builds it from arm_label so the two fixed
# arms and the three shapes do not collide in results/.
srun python scripts/run_arm.py \
  --arm "$arm" --shape "$shape" --p-end "$pend" \
  --eval-pass-fraction 0.25 \
  --seed "$seed" --lead "$lead" \
  --updates "${UPDATES:-1250}" \
  --group-size "${GROUP_SIZE:-16}" \
  --surrogate-run surrogate_notautomer \
  --accelerator gpu
