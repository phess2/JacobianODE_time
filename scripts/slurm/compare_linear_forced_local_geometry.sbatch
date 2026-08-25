#!/usr/bin/env bash
#SBATCH --job-name=compare-linear-geometry
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --output=outputs/linear_forced_oscillator/geometry_compare_%j.out
#SBATCH --error=outputs/linear_forced_oscillator/geometry_compare_%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-geometry-compare-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/rphess-linear-forced-geometry-compare-cache-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

srun python scripts/compare_linear_forced_local_geometry.py --device cuda --seeds 0 1 2
