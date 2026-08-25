#!/usr/bin/env bash
#SBATCH --job-name=duffing-paper-chain
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:05:00
#SBATCH --exclude=node3806
#SBATCH --output=outputs/nonautonomous_duffing_paper_match/final/slurm/chain_%j.out
#SBATCH --error=outputs/nonautonomous_duffing_paper_match/final/slurm/chain_%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly FINAL_SCRIPT=scripts/slurm/run_forced_duffing_paper_final.sbatch
readonly CHAIN_SCRIPT=scripts/slurm/chain_forced_duffing_paper_finals.sbatch
STAGE=${STAGE:?STAGE is required}

cd "$REPO_DIR"

case "$STAGE" in
  5)
    final_job_id=$(
      sbatch --parsable \
        --export=ALL,NOISE=0.05,LAMBDA_LOOP=1.0e-6 \
        "$FINAL_SCRIPT"
    )
    next_job_id=$(
      sbatch --parsable \
        --dependency="afterok:${final_job_id}" \
        --export=ALL,STAGE=10 \
        "$CHAIN_SCRIPT"
    )
    echo "submitted noise=0.05 final_job_id=$final_job_id next_chain_job_id=$next_job_id"
    ;;
  10)
    final_job_id=$(
      sbatch --parsable \
        --export=ALL,NOISE=0.1,LAMBDA_LOOP=1.0e-6 \
        "$FINAL_SCRIPT"
    )
    echo "submitted noise=0.1 final_job_id=$final_job_id"
    ;;
  *)
    echo "STAGE must be 5 or 10, got $STAGE" >&2
    exit 2
    ;;
esac
