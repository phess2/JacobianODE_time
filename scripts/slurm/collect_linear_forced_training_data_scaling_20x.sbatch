#!/usr/bin/env bash
#SBATCH --job-name=linear-data-collect
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/linear_forced_oscillator/training_data_scaling/slurm/%j_20x_collect.out
#SBATCH --error=outputs/linear_forced_oscillator/training_data_scaling/slurm/%j_20x_collect.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-data-scale-collect-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/rphess-linear-data-scale-cache-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

python scripts/collect_linear_forced_training_data_scaling.py
python scripts/plot_linear_forced_training_data_scaling_components.py
