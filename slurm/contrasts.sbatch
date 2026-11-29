#!/bin/bash
#SBATCH --job-name=cs230-contrasts
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=03:00:00
#SBATCH --output=logs/contrasts_%j.out
#SBATCH --error=logs/contrasts_%j.err
#
# The three contrasts run_arms.sbatch's design block defines, each with the
# paired test and bootstrap CI the arm summary table does not carry.
#
# The arm table reports a mean per arm, so a difference read off it is an
# unpaired difference of means across ten leads. The pre-registered claim is
# PAIRED across leads, and only the registered pair gets that treatment in the
# primary run. These three runs supply the same statistics for the contrasts
# that separate the mechanism:
#
#   curriculum vs fixed@p0.50   MOVEMENT, at matched mean constraint
#   curriculum vs loosening     DIRECTION, at matched mean constraint
#   fixed@p0.25 vs fixed@p0.50  constraint LEVEL, with no movement at all
#
# Each writes its own run id. None of them is the pre-registered primary and
# none regenerates numbers.tex: the primary is curriculum-linear vs
# fixed@p0.25 and stays in results/endpoint_primary/. These decompose it.
set -uo pipefail
cd /scratch/user/$USER/cs230-similarity-schedules
source slurm/env.sh >/dev/null 2>&1

CAND="results/arm_*/candidates_*.csv results/bestofn_final2/candidates_bestofn.csv"

run() {  # run <run-id> <arm-a> <arm-b>
  echo
  echo "################ $2  vs  $3 ################"
  python scripts/compute_endpoint.py \
    --candidates $CAND \
    --boltz results/oracle_boltz.csv --vina results/oracle_vina.csv \
    --run-id "$1" --checkpoint final --primary-arms "$2" "$3" 2>&1 | tail -45
}

run contrast_movement  curriculum-linear fixed@p0.5
run contrast_direction curriculum-linear loosening-linear
run contrast_level     fixed@p0.25       fixed@p0.5

echo
echo "done. Three run dirs; the pre-registered primary is untouched."
