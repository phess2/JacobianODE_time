#!/usr/bin/env bash
#SBATCH --job-name=linear-forced-eval
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=outputs/linear_forced_oscillator/baseline/slurm/%j.out
#SBATCH --error=outputs/linear_forced_oscillator/baseline/slurm/%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly CHECKPOINT=${CHECKPOINT:?CHECKPOINT is required}
readonly WANDB_RUN_ID=${WANDB_RUN_ID:?WANDB_RUN_ID is required}

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-eval-mpl-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

srun python scripts/evaluate_linear_forced_baseline.py \
  --checkpoint "$CHECKPOINT" \
  --run-id "$WANDB_RUN_ID"
