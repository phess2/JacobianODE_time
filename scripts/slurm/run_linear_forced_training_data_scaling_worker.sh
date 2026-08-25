#!/usr/bin/env bash

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly SCALE=$1
readonly NUM_ICS=$2
readonly RUN_NUMBER=$3

cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/rphess-linear-data-scale-mpl-${SLURM_ARRAY_JOB_ID}-${SLURM_ARRAY_TASK_ID}-${RUN_NUMBER}
export PYTHONUNBUFFERED=1

echo "condition=training_data_scaling scale=${SCALE} num_ics=${NUM_ICS} observation_noise=0 run_number=${RUN_NUMBER} model_seed=$((42 + RUN_NUMBER))"
python -m JacobianODE.jacobians.run_jacobians \
  +experiment=linear_forced_training_data_scaling \
  data_scale_multiplier="$SCALE" \
  data.training_sampling.trajectory_params.num_ics="$NUM_ICS" \
  training.run_number="$RUN_NUMBER"
