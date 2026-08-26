#!/usr/bin/env bash
#SBATCH --job-name=hidden-input-smoke
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --output=outputs/hidden_input/linear/slurm/%j_smoke.out
#SBATCH --error=outputs/hidden_input/linear/slurm/%j_smoke.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-hidden-input-${SLURM_JOB_ID}
export WANDB_CACHE_DIR=/tmp/rphess-hidden-input-wandb-cache-${SLURM_JOB_ID}
export WANDB_DATA_DIR=/tmp/rphess-hidden-input-wandb-data-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

srun python -m JacobianODE.jacobians.run_hidden_input \
  condition=hidden_known_direction \
  model_seed=42 \
  data.duration=6.283185307179586 \
  data.points_per_period=20 \
  'model.hidden_dims=[16,16]' \
  training.trajectory_limit=4 \
  training.sequence_length=4 \
  training.batch_size=4 \
  training.outer_rounds=1 \
  training.minimum_outer_rounds=1 \
  training.latent_steps_per_round=20 \
  training.validation_latent_steps_per_round=10 \
  training.jacobian_epochs_per_round=1 \
  training.jacobian_steps_per_epoch=5 \
  training.validation_batches=2 \
  training.evaluation_batches=2 \
  training.evaluation_loops=8 \
  training.n_loops=2 \
  training.n_loop_points=3 \
  training.test_latent_steps=20 \
  training.half_test_latent_steps=20 \
  hydra.run.dir=outputs/hidden_input/linear/smoke/slurm-online-${SLURM_JOB_ID}
