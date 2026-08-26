#!/usr/bin/env bash
#SBATCH --job-name=linear-forced-xvt-long
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/linear_forced_oscillator/xvt_long_12period_fixed_budget_%j.out
#SBATCH --error=outputs/linear_forced_oscillator/xvt_long_12period_fixed_budget_%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly EXPERIMENT=linear_forced_geometry_xvt_long_trajectories_fixed_budget
readonly RUN_NUMBER=1
readonly RESULT_PATH="outputs/linear_forced_oscillator/geometry/xvt_long_12period_fixed_budget/seed_${RUN_NUMBER}/results.json"

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-xvt-long-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/rphess-linear-forced-xvt-long-cache-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

if [[ -f "$RESULT_PATH" ]]; then
  echo "refusing to overwrite completed result ${RESULT_PATH}"
  exit 1
fi

echo "experiment=${EXPERIMENT} run_number=${RUN_NUMBER} model_seed=$((42 + RUN_NUMBER)) periods=12 train_batches=50000"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment="${EXPERIMENT}" \
  training.run_number="${RUN_NUMBER}"
