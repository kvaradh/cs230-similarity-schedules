#!/bin/bash
#SBATCH --job-name=cs230-traj
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/trajectory_%j.out
#SBATCH --error=logs/trajectory_%j.err
#
# The over-optimisation trajectory, which the primary run could not produce.
#
# WHY A SECOND RUN: compute_endpoint.py --checkpoint final filters the
# candidate frame to the final checkpoint BEFORE the trajectory loop runs, so
# the loop finds nothing at initial and middle and says so. The oracle scores
# for those checkpoints already exist -- the target list was built from
# candidates_*.csv, all three checkpoints -- so this needs no new oracle work.
#
# --checkpoint all is required for the trajectory and WRONG for the primary:
# it pools initial-, middle- and final-checkpoint molecules into one
# percentile-rank pool per lead, which dilutes an arm's final-checkpoint
# performance (select_checkpoint's own docstring says so). Hence a SEPARATE
# run id, and hence numbers.tex is NOT regenerated here. Read only the
# TRAJECTORY section of this run; the pre-registered primary stays in
# results/endpoint_primary/.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv"

python scripts/compute_endpoint.py \
  --candidates $CAND \
  --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
  --run-id endpoint_trajectory --checkpoint all --trajectory
echo "done. Read ONLY the TRAJECTORY section of results/endpoint_trajectory/."
