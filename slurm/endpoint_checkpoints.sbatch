#!/bin/bash
#SBATCH --job-name=cs230-ckpts
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/endpoint_checkpoints_%j.out
#SBATCH --error=logs/endpoint_checkpoints_%j.err
#
# Per-checkpoint runs, so ABSOLUTE rank change at initial and middle lives in
# an artifact instead of a log.
#
# WHY: the over-optimisation claim needs the oracle's rank change at each
# checkpoint, not the arm difference. endpoint_trajectory was run with
# --checkpoint all, whose rank_change.csv carries no checkpoint column, so the
# per-checkpoint arm means it printed are recoverable only from stdout --- and
# "do not type a number into the writeup" means a number in a log is a number
# that cannot be cited. One run per checkpoint gives one rank_change.csv per
# checkpoint.
#
# Neither of these is the pre-registered primary, which stays
# results/endpoint_primary/ on the final checkpoint.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv"

for ck in initial middle; do
  echo "######## checkpoint $ck ########"
  python scripts/compute_endpoint.py \
    --candidates $CAND \
    --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
    --run-id "endpoint_ck_${ck}" --checkpoint "$ck" 2>&1 | tail -25
done
echo "=== done $(date) ==="
