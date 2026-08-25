#!/usr/bin/env bash
#SBATCH --job-name=linear-forced-resets
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/linear_forced_oscillator/short_resets/slurm/%j.out
#SBATCH --error=outputs/linear_forced_oscillator/short_resets/slurm/%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-resets-mpl-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

echo "condition=short_resets process_noise=0 observation_noise=0 run_number=0 model_seed=42"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=linear_forced_short_resets
