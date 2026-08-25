#!/usr/bin/env bash
#SBATCH --job-name=linear-data-lane
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-2%3
#SBATCH --output=outputs/linear_forced_oscillator/training_data_scaling/slurm/%A_lane_%a.out
#SBATCH --error=outputs/linear_forced_oscillator/training_data_scaling/slurm/%A_lane_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly SCALES=(2 3 5 10)
readonly RUN_NUMBER=$SLURM_ARRAY_TASK_ID

cd "$REPO_DIR"

for SCALE in "${SCALES[@]}"; do
  NUM_ICS=$((312 * SCALE))
  srun bash scripts/slurm/run_linear_forced_training_data_scaling_worker.sh \
    "$SCALE" "$NUM_ICS" "$RUN_NUMBER"
done
