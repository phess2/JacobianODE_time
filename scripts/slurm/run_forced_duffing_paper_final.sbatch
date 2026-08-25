#!/usr/bin/env bash
#SBATCH --job-name=duffing-paper-final
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-4%5
#SBATCH --exclude=node3806
#SBATCH --output=outputs/nonautonomous_duffing_paper_match/final/slurm/%A_%a.out
#SBATCH --error=outputs/nonautonomous_duffing_paper_match/final/slurm/%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

TASK_ID=${SLURM_ARRAY_TASK_ID:?SLURM_ARRAY_TASK_ID is required}
NOISE=${NOISE:?NOISE is required}
LAMBDA_LOOP=${LAMBDA_LOOP:?LAMBDA_LOOP is required}
if (( TASK_ID < 0 || TASK_ID >= 5 )); then
  echo "SLURM_ARRAY_TASK_ID must be in [0, 4], got $TASK_ID" >&2
  exit 2
fi

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-duffing-paper-final-mpl-${SLURM_JOB_ID}-${TASK_ID}
export PYTHONUNBUFFERED=1

echo "task_id=$TASK_ID noise=$NOISE lambda_loop=$LAMBDA_LOOP run_number=$TASK_ID model_seed=$((42 + TASK_ID))"
srun python -m JacobianODE.jacobians.run_jacobians \
  +experiment=forced_duffing_paper_final \
  data.postprocessing.obs_noise="$NOISE" \
  training.lightning.loop_closure_weight="$LAMBDA_LOOP" \
  training.run_number="$TASK_ID"
