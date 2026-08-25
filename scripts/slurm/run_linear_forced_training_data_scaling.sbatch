#!/usr/bin/env bash
#SBATCH --job-name=linear-data-scale
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --array=0-14%2
#SBATCH --output=outputs/linear_forced_oscillator/training_data_scaling/slurm/%A_%a.out
#SBATCH --error=outputs/linear_forced_oscillator/training_data_scaling/slurm/%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly SCALES=(1 2 3 5 10)
readonly RUNS_PER_SCALE=3
readonly SCALE_INDEX=$((SLURM_ARRAY_TASK_ID / RUNS_PER_SCALE))
readonly RUN_NUMBER=$((SLURM_ARRAY_TASK_ID % RUNS_PER_SCALE))
readonly SCALE=${SCALES[$SCALE_INDEX]}
readonly NUM_ICS=$((312 * SCALE))

cd "$REPO_DIR"

srun bash scripts/slurm/run_linear_forced_training_data_scaling_worker.sh \
  "$SCALE" "$NUM_ICS" "$RUN_NUMBER"
