#!/usr/bin/env bash
#SBATCH --job-name=duffing-paper-select
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --exclude=node3806
#SBATCH --array=0-2
#SBATCH --output=outputs/nonautonomous_duffing_paper_match/tuning/selection/slurm/%A_%a.out
#SBATCH --error=outputs/nonautonomous_duffing_paper_match/tuning/selection/slurm/%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly TUNING_ROOT="$REPO_DIR/outputs/nonautonomous_duffing_paper_match/tuning"
readonly SELECTION_ROOT="$TUNING_ROOT/selection"
NOISES=(0.01 0.05 0.1)

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
if (( TASK_ID < 0 || TASK_ID >= ${#NOISES[@]} )); then
  echo "SLURM_ARRAY_TASK_ID must be in [0, 2], got $TASK_ID" >&2
  exit 2
fi

NOISE=${NOISES[$TASK_ID]}
NOISE_ROOT="$TUNING_ROOT/noise_$NOISE"
OUTPUT="$SELECTION_ROOT/noise_$NOISE.json"

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-duffing-paper-selection-mpl-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

echo "noise=$NOISE noise_root=$NOISE_ROOT output=$OUTPUT"
srun python scripts/select_forced_duffing_lambda.py \
  "$NOISE_ROOT" \
  --batches 100 \
  --device cuda \
  --output "$OUTPUT"
