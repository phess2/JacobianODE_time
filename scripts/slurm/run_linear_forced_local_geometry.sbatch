#!/usr/bin/env bash
#SBATCH --job-name=linear-forced-geometry
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-2%3
#SBATCH --output=outputs/linear_forced_oscillator/geometry_%A_%a.out
#SBATCH --error=outputs/linear_forced_oscillator/geometry_%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly CONDITIONS=(
  linear_forced_geometry_passive
  linear_forced_geometry_xv
  linear_forced_geometry_xvt
)
readonly CONDITION_DIRS=(passive xv xvt)
readonly RUN_NUMBER=${SLURM_ARRAY_TASK_ID}

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-forced-geometry-mpl-${SLURM_JOB_ID}
export XDG_CACHE_HOME=/tmp/rphess-linear-forced-geometry-cache-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

for CONDITION_INDEX in "${!CONDITIONS[@]}"; do
  EXPERIMENT=${CONDITIONS[$CONDITION_INDEX]}
  RESULT_PATH="outputs/linear_forced_oscillator/geometry/${CONDITION_DIRS[$CONDITION_INDEX]}/seed_${RUN_NUMBER}/results.json"
  if [[ -f "$RESULT_PATH" ]]; then
    echo "skipping completed result ${RESULT_PATH}"
    continue
  fi
  echo "experiment=${EXPERIMENT} run_number=${RUN_NUMBER} model_seed=$((42 + RUN_NUMBER))"
  srun python -m JacobianODE.jacobians.run_jacobians \
    +experiment="${EXPERIMENT}" \
    training.run_number="${RUN_NUMBER}"
done
