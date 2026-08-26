#!/usr/bin/env bash
#SBATCH --job-name=lf-fourier-lane
#SBATCH --partition=ou_bcs_normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=outputs/linear_forced_oscillator/fourier_phase/slurm/%j_lane.out
#SBATCH --error=outputs/linear_forced_oscillator/fourier_phase/slurm/%j_lane.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly CONDITION=${1:?Expected condition argument: periodic_phase or raw_time}

case "$CONDITION" in
  periodic_phase)
    readonly EXPERIMENT=linear_forced_fourier_phase
    readonly CONDITION_DIR=periodic_phase
    ;;
  raw_time)
    readonly EXPERIMENT=linear_forced_fourier_raw_time
    readonly CONDITION_DIR=raw_time
    ;;
  *)
    echo "Unknown condition: $CONDITION" >&2
    exit 2
    ;;
esac

cd "$REPO_DIR"
source .venv/bin/activate
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1

for RUN_NUMBER in 0 1 2 3 4; do
  RESULT_PATH="outputs/linear_forced_oscillator/fourier_phase/${CONDITION_DIR}/seed_${RUN_NUMBER}/results.json"
  if [[ -f "$RESULT_PATH" ]]; then
    echo "condition=${CONDITION} run_number=${RUN_NUMBER} status=skip_existing"
    continue
  fi
  export MPLCONFIGDIR="/tmp/rphess-fourier-${CONDITION}-mpl-${SLURM_JOB_ID}-${RUN_NUMBER}"
  export XDG_CACHE_HOME="/tmp/rphess-fourier-${CONDITION}-cache-${SLURM_JOB_ID}-${RUN_NUMBER}"
  echo "condition=${CONDITION} forcing_seed=2026 omega_0=0.8 run_number=${RUN_NUMBER} model_seed=$((42 + RUN_NUMBER))"
  srun python -m JacobianODE.jacobians.run_jacobians \
    +experiment="${EXPERIMENT}" \
    training.run_number="${RUN_NUMBER}"
done
