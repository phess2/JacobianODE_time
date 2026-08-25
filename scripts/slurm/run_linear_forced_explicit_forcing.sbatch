#!/usr/bin/env bash
#SBATCH --job-name=linear-forced-input
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=outputs/linear_forced_oscillator/explicit_forcing/slurm/%A_%a.out
#SBATCH --error=outputs/linear_forced_oscillator/explicit_forcing/slurm/%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-input-mpl-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
export PYTHONUNBUFFERED=1

echo "condition=explicit_forcing process_noise=0 observation_noise=0 run_number=${SLURM_ARRAY_TASK_ID} model_seed=$((42 + SLURM_ARRAY_TASK_ID))"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=linear_forced_explicit_forcing \
  training.run_number="${SLURM_ARRAY_TASK_ID}"
