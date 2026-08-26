#!/usr/bin/env bash
#SBATCH --job-name=lf-fourier-sanity
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --output=outputs/linear_forced_oscillator/fourier_phase/slurm/%j_sanity.out
#SBATCH --error=outputs/linear_forced_oscillator/fourier_phase/slurm/%j_sanity.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-fourier-phase-sanity-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/rphess-fourier-phase-sanity-cache-${SLURM_JOB_ID}
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

echo "condition=fourier_periodic_phase_sanity forcing_seed=2026 omega_0=0.8 model_seed=42"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=linear_forced_fourier_phase_sanity
