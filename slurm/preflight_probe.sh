#!/bin/bash
# Read-only survey of what the cluster's documentation does not publish.
#
# Run on a cluster LOGIN node, from anywhere:
#
#     bash slurm/preflight_probe.sh | tee preflight_$(date +%F).txt
#
# Submits nothing, writes nothing outside the current directory, changes
# nothing. Every command here is a query.
#
# The quickstart guide's collapsed computational-capability section is
# the authoritative limits table, and it says:
#
#   partition   max run time   GPU type/node                  max jobs per user
#   cpu         48 hours       n/a                            n/a (1024 CPUs)
#   pod         48 hours       gpu:nvidia_h200:8              2
#   gpu         48 hours       gpu:nvidia_l40s:2              4
#   gpu         48 hours       gpu:nvidia_h100_nvl:1          4   (up to 8 GPUs/class)
#
# This probe CONFIRMS those rather than discovering them, and settles four
# things the documentation genuinely leaves open:
#
#   1. whether MaxJobsPerUser on gpu is still 4 -- it sets the schedule
#   2. the real GRES strings. The published hardware table and the quickstart
#      DISAGREE: 24 nodes / 42 GPUs with L40 + H100 NVL + RTX 6000 Blackwell,
#      versus 13 nodes with L40S + H100 NVL and no Blackwell. sinfo decides, and
#      a wrong --gres type pends forever instead of failing loudly.
#   3. whether the login node can reach PyPI and HuggingFace
#   4. which scratch path resolves: /scratch/user/$USER or /mnt/scratch/$USER

set -uo pipefail   # not -e: a missing command should not abort the survey

hr() { printf '\n==== %s ====\n' "$1"; }
have() { command -v "$1" >/dev/null 2>&1; }

hr "who and where"
echo "user:      $(whoami)"
echo "host:      $(hostname)"
echo "date:      $(date)"
echo "home:      $HOME"

if ! have sinfo; then
  echo
  echo "!! No sinfo on PATH: this is not a cluster login node."
  echo "!! Connect first (VPN -> jump host -> login node). The hostnames are in"
  echo "!! your cluster's own documentation and are not recorded in this repo."
  exit 1
fi

hr "1. partitions, walltime limits and job sizes"
# Expect TIMELIMIT 48:00:00 on gpu per the Quickstart table. DEFAULTTIME is what
# you get if you omit --time, which is usually much shorter.
sinfo -o "%20P %10a %12l %12L %8D %10s %N" || true

hr "2. GPU inventory and the GRES type strings"
# %G is the GRES column. Its type field is what goes in --gres=gpu:<type>:1.
# Expect nvidia_l40s and nvidia_h100_nvl per the Quickstart table -- but
# The published hardware table claims plain L40 plus RTX 6000 Blackwell. Whatever
# prints here is the truth; copy it exactly.
sinfo -p gpu -o "%20N %10t %8c %10m %40G" || true
echo
echo "-- distinct GRES strings on gpu --"
sinfo -h -p gpu -o "%G" | tr ',' '\n' | sed 's/(.*)//' | sort -u || true

hr "3. per-user and QoS limits"
# MaxJobs / MaxSubmit / MaxWall here override anything the partition allows.
# The access model page says compute is "not limited by user", which is true of
# ALLOCATION and false of CONCURRENCY: the Quickstart table caps gpu at 4 jobs
# per user. Confirm that number -- it decides whether 90 runs fit before Dec 4.
sacctmgr -p show assoc where user="$USER" \
  format=Cluster,Account,User,Partition,QOS,GrpTRES,MaxJobs,MaxSubmit,MaxWall 2>/dev/null \
  || echo "(sacctmgr show assoc unavailable)"
echo
sacctmgr -p show qos \
  format=Name,Priority,MaxWall,MaxJobsPU,MaxSubmitPU,MaxTRESPU,GrpTRES 2>/dev/null \
  || echo "(sacctmgr show qos unavailable)"

hr "4. array limits"
# MaxArraySize caps --array. 90 tasks is small, but MaxSubmitJobs can still
# reject the submission outright.
scontrol show config 2>/dev/null \
  | grep -iE 'MaxArraySize|MaxJobCount|MaxSubmitJobs|DefMemPerCPU|MaxMemPerNode|SchedulerType|PriorityType|PriorityDecayHalfLife|FairShare' \
  || echo "(scontrol show config unavailable)"

hr "5. storage: which paths exist, and how full"
for d in "$HOME" /mnt/scratch /mnt/scratch/"$USER" /scratch /scratch/user/"$USER"; do
  if [ -d "$d" ]; then
    printf '%-34s EXISTS  %s\n' "$d" "$(df -h "$d" 2>/dev/null | awk 'NR==2{print $2" total, "$4" avail ("$5" used)"}')"
  else
    printf '%-34s absent\n' "$d"
  fi
done
echo
echo "-- quota (home is 20 GiB; scratch is 50 TiB) --"
quota -s 2>/dev/null || echo "(quota unavailable)"
echo
echo "-- home usage right now --"
du -sh "$HOME" 2>/dev/null || true

hr "6. software: python, cuda, modules"
# Miniforge lives in a *nested* module collection, so `module avail` does not
# list miniforge3 until that parent collection is loaded. Getting this wrong
# looks exactly like "conda is not installed here". The collection's name is
# site-specific: set MODULE_COLLECTION in slurm/env.sh (see env.sh.example).
echo "-- before loading the module collection --"
module avail 2>&1 | tr -s ' ' '\n' | grep -iE '^(miniforge|cuda|cudnn|python|gcc)' | sort -u \
  || echo "(nothing matched)"
echo
echo "-- after loading the module collection --"
module load "${MODULE_COLLECTION:?set MODULE_COLLECTION in slurm/env.sh}" 2>/dev/null \
  && echo "(collection loaded)" || echo "(module load failed)"
module avail 2>&1 | tr -s ' ' '\n' | grep -iE '^(miniforge|cuda|cudnn|python|gcc)' | sort -u \
  || echo "(nothing matched)"
echo
echo "-- what is already on PATH --"
for c in python python3 conda mamba nvcc git rsync globus; do
  printf '%-8s %s\n' "$c" "$(command -v $c 2>/dev/null || echo '-')"
done
echo
echo "-- conda storage config (must point at scratch, not \$HOME) --"
cat ~/.condarc 2>/dev/null || echo "(no ~/.condarc yet -- see docs/04 pre-flight step 2)"

hr "6a. outbound network from this login node"
# The documentation asks "Do the nodes have internet access?" and links to a page
# that does not exist yet. The Miniforge guide documents `conda install` and
# `pip install` as normal workflow, which implies login nodes can reach
# conda-forge and PyPI -- but the Security Model says data egress is restricted
# to Globus / Open OnDemand / FAC shares. Settle it rather than assume: if
# these fail, the HF cache and the Python environment must be built on the
# laptop and moved in over Globus.
for host in pypi.org conda.anaconda.org huggingface.co github.com; do
  if curl -sS --max-time 8 -o /dev/null -w '%{http_code}' "https://$host" >/tmp/.probe_$$ 2>/dev/null; then
    printf '%-26s HTTP %s\n' "$host" "$(cat /tmp/.probe_$$)"
  else
    printf '%-26s UNREACHABLE\n' "$host"
  fi
  rm -f /tmp/.probe_$$
done
echo
echo "NOTE: compute nodes are a separate question. To test one:"
echo "  salloc -p gpu --gres=gpu:1 -c 4 --mem=8G -t 00:10:00"
echo "  curl -sS -o /dev/null -w '%{http_code}\\n' https://huggingface.co"

hr "6b. fair-share standing and queue priority"
# Queue time is the schedule risk, not compute. The documentation says CPU and
# small-GPU jobs "typically begin execution within a day" -- and that is for
# contributing groups, who hold priority over general access. These say where
# you sit.
sshare -U -u "$USER" 2>/dev/null || echo "(sshare unavailable)"
echo
echo "-- your pending jobs' priority, if any --"
sprio -u "$USER" 2>/dev/null || echo "(no pending jobs, or sprio unavailable)"
echo
echo "-- does your account hold a priority QoS? (priority + longer walltime) --"
sacctmgr -p show assoc where user="$USER" format=Account,QOS,Partition 2>/dev/null \
  || echo "(sacctmgr unavailable)"

hr "7. current load, to gauge the queue"
sinfo -p gpu -o "%10P %8t %6D %N" || true
echo
echo "-- your jobs --"
squeue -u "$USER" 2>/dev/null || true
echo
echo "-- gpu partition queue depth --"
squeue -p gpu -h -o "%t" 2>/dev/null | sort | uniq -c || true

hr "what to do with this"
cat <<'NOTES'
  TIMELIMIT (1)       -> expect 48:00:00, so --time is NOT the binding limit;
                         set it from measured s/update x updates with headroom
                         anyway, since a job killed at the walltime keeps only
                         adapter_initial/middle and is UNUSABLE for the arm
                         comparison, which needs every arm trained to the same
                         number of updates.
  MaxJobs (3)         -> THE schedule number. At 4 concurrent, 90 runs is 22.5
                         sequential rounds: ~1.3 days at 4 s/update, ~2.6 at 8,
                         ~3.9 at 12. Throttle the array to match (--array=0-89%4)
                         so the queue state stays readable.
  GRES type (2)       -> uncomment the typed --gres line in run_arms.sbatch, so
                         all 90 runs share one card model. docs/04 "Pin the GPU
                         model" says why this is not optional.
  MaxJobs/Submit (3)  -> if capped below 90, throttle with --array=0-89%<N>.
  MaxArraySize (4)    -> must exceed 89.
  scratch path (5)    -> clone the repo there and put HF_HOME under it. Home is
                         20 GiB and a CUDA torch env plus the HF cache will not
                         fit comfortably. Scratch is not backed up and is
                         cleared quarterly, so push results to git as they land.
  miniforge3 (6)      -> the documented env route is the module collection then
                         `module load miniforge3`, with envs_dirs and pkgs_dirs
                         pointed at scratch. Since that is conda and not a
                         .venv, write slurm/env.sh to activate it;
                         run_arms.sbatch sources that in preference to .venv.
  egress (6a)         -> if pypi/huggingface are reachable from the login node,
                         build the env and populate HF_HOME there. If not,
                         build on the laptop and move it in over Globus.
  fair share (6b)     -> if your group contributes nodes you may be
                         entitled to a QoS tag worth priority and a longer
                         walltime. Worth one email to the PI; it is the largest
                         single lever on queue time, and queue time is the
                         schedule risk.
NOTES
