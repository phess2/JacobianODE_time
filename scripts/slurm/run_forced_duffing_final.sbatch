#!/usr/bin/env bash
#SBATCH --job-name=duffing-final
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-14%15
#SBATCH --output=outputs/nonautonomous_duffing/final/slurm/%A_%a.out
#SBATCH --error=outputs/nonautonomous_duffing/final/slurm/%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
NOISES=(0.01 0.05 0.1)
LAMBDAS=(0.0001 1.0 1.0)

TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
if (( TASK_ID < 0 || TASK_ID >= 15 )); then
  echo "SLURM_ARRAY_TASK_ID must be in [0, 14], got $TASK_ID" >&2
  exit 2
fi

CONDITION_INDEX=$((TASK_ID / 5))
RUN_NUMBER=$((TASK_ID % 5))
NOISE=${NOISES[$CONDITION_INDEX]}
LAMBDA_LOOP=${LAMBDAS[$CONDITION_INDEX]}

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-duffing-final-mpl-${SLURM_JOB_ID}-${TASK_ID}
export PYTHONUNBUFFERED=1

echo "task_id=$TASK_ID noise=$NOISE lambda_loop=$LAMBDA_LOOP run_number=$RUN_NUMBER model_seed=$((42 + RUN_NUMBER))"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=forced_duffing_final \
  data.postprocessing.obs_noise="$NOISE" \
  training.lightning.loop_closure_weight="$LAMBDA_LOOP" \
  training.run_number="$RUN_NUMBER"
