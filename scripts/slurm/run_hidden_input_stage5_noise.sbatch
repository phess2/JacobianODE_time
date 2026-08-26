#!/usr/bin/env bash
#SBATCH --job-name=hidden-input-noise
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --array=0-39
#SBATCH --output=outputs/hidden_input/linear/slurm/%A_noise_%a.out
#SBATCH --error=outputs/hidden_input/linear/slurm/%A_noise_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly NOISE_INDEX=$((SLURM_ARRAY_TASK_ID / 20))
readonly WITHIN_NOISE=$((SLURM_ARRAY_TASK_ID % 20))
readonly CONDITION_INDEX=$((WITHIN_NOISE / 5))
readonly MODEL_SEED=$((42 + WITHIN_NOISE % 5))
readonly NOISE_LEVELS=(0.01 0.05)
readonly CONDITIONS=(oracle hidden_known_direction hidden_unknown_direction autonomous)
readonly NOISE_LEVEL=${NOISE_LEVELS[$NOISE_INDEX]}
readonly CONDITION=${CONDITIONS[$CONDITION_INDEX]}

cd "$REPO_DIR"
source .venv/bin/activate
mkdir -p outputs/hidden_input/linear/slurm
export MPLCONFIGDIR=/tmp/rphess-hidden-input-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
export WANDB_CACHE_DIR=/tmp/rphess-hidden-input-wandb-cache-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
export WANDB_DATA_DIR=/tmp/rphess-hidden-input-wandb-data-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}
export PYTHONUNBUFFERED=1

echo "stage=5 condition=${CONDITION} noise=${NOISE_LEVEL} model_seed=${MODEL_SEED} data_seed=1729"
srun python -m JacobianODE.jacobians.run_hidden_input \
  condition="${CONDITION}" \
  data.observation_noise="${NOISE_LEVEL}" \
  model_seed="${MODEL_SEED}"
