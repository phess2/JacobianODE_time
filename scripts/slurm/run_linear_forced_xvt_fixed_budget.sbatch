#!/usr/bin/env bash
#SBATCH --job-name=linear-forced-xvt-fixed
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/linear_forced_oscillator/xvt_fixed_budget_%j.out
#SBATCH --error=outputs/linear_forced_oscillator/xvt_fixed_budget_%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly RUN_NUMBER=1
readonly RESULT_PATH="outputs/linear_forced_oscillator/geometry/xvt_fixed_budget/seed_${RUN_NUMBER}/results.json"

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-xvt-fixed-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/rphess-linear-forced-xvt-fixed-cache-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

if [[ -f "$RESULT_PATH" ]]; then
  echo "refusing to overwrite completed result ${RESULT_PATH}"
  exit 1
fi

echo "experiment=linear_forced_geometry_xvt_fixed_budget run_number=${RUN_NUMBER} model_seed=$((42 + RUN_NUMBER)) train_batches=50000"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=linear_forced_geometry_xvt_fixed_budget \
  training.run_number="${RUN_NUMBER}"
