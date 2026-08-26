#!/usr/bin/env bash
#SBATCH --job-name=lf-fourier-phase
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-4
#SBATCH --output=outputs/linear_forced_oscillator/fourier_phase/slurm/%A_phase_%a.out
#SBATCH --error=outputs/linear_forced_oscillator/fourier_phase/slurm/%A_phase_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-fourier-phase-mpl-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
export XDG_CACHE_HOME=/tmp/rphess-fourier-phase-cache-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

echo "condition=periodic_phase forcing_seed=2026 omega_0=0.8 run_number=${SLURM_ARRAY_TASK_ID} model_seed=$((42 + SLURM_ARRAY_TASK_ID))"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=linear_forced_fourier_phase \
  training.run_number="${SLURM_ARRAY_TASK_ID}"
