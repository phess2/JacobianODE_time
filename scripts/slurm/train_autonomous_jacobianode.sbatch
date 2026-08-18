#!/usr/bin/env bash
#SBATCH --job-name=jacode-autonomous
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --array=0-74
#SBATCH --output=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time/outputs/autonomous_benchmark/training/jacobianode/slurm/%A_%a.out
#SBATCH --error=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time/outputs/autonomous_benchmark/training/jacobianode/slurm/%A_%a.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly CACHE_DIR="$REPO_DIR/outputs/autonomous_benchmark/data"
readonly OUTPUT_ROOT="$REPO_DIR/outputs/autonomous_benchmark/training/jacobianode"
readonly REQUIRED_PATH_TOKEN=rphess

readonly WANDB_ENTITY_VALUE=phess2-massac
readonly WANDB_PROJECT_VALUE=JacobianODE-autonomous-benchmark

SYSTEM_NAMES=(
  van_der_pol
  lorenz
  lorenz96_12
  lorenz96_32
  lorenz96_64
)
FLOW_TARGETS=(
  JacobianODE.dysts_sim.flows.VanDerPol
  JacobianODE.dysts_sim.flows.Lorenz
  JacobianODE.dysts_sim.flows.Lorenz96Small
  JacobianODE.dysts_sim.flows.Lorenz96n32
  JacobianODE.dysts_sim.flows.Lorenz96n64
)
NOISE_LEVELS=(0.01 0.05 0.10)

# Indexed by system * 3 + noise. Values follow the paper's 1% / 5% / 10% table.
LOOP_WEIGHTS=(
  1e-3 1e-4 1e-2
  1e-3 1e-2 1e-2
  1e-3 1e-3 1e-2
  1e-2 1e-3 1e-4
  1e-3 1e-4 1e-3
)

TASK_ID=${SLURM_ARRAY_TASK_ID:-0}
if (( TASK_ID < 0 || TASK_ID >= 75 )); then
  echo "SLURM_ARRAY_TASK_ID must be in [0, 74], got $TASK_ID" >&2
  exit 2
fi

SEED_INDEX=$((TASK_ID % 5))
CELL_INDEX=$((TASK_ID / 5))
NOISE_INDEX=$((CELL_INDEX % 3))
SYSTEM_INDEX=$((CELL_INDEX / 3))
WEIGHT_INDEX=$((SYSTEM_INDEX * 3 + NOISE_INDEX))

SYSTEM_NAME=${SYSTEM_NAMES[$SYSTEM_INDEX]}
FLOW_TARGET=${FLOW_TARGETS[$SYSTEM_INDEX]}
NOISE_LEVEL=${NOISE_LEVELS[$NOISE_INDEX]}
LOOP_WEIGHT=${LOOP_WEIGHTS[$WEIGHT_INDEX]}
RUN_DIR="$OUTPUT_ROOT/$SYSTEM_NAME/noise_$NOISE_LEVEL/seed_$SEED_INDEX"

for TARGET in "$REPO_DIR" "$CACHE_DIR" "$OUTPUT_ROOT" "$RUN_DIR"; do
  RESOLVED_TARGET=$(realpath -m "$TARGET")
  case "$RESOLVED_TARGET" in
    *"$REQUIRED_PATH_TOKEN"*) ;;
    *)
      echo "Refusing unsafe path without '$REQUIRED_PATH_TOKEN': $RESOLVED_TARGET" >&2
      exit 2
      ;;
  esac
done

COMMAND=(
  python -m JacobianODE.jacobians.run_jacobians
  data=dysts
  model=mlp
  "data.flow._target_=$FLOW_TARGET"
  "data.cache_dir=$CACHE_DIR"
  "data.postprocessing.obs_noise=$NOISE_LEVEL"
  data.train_test_params.seq_length=25
  "training.run_number=$SEED_INDEX"
  training.lightning.direct=true
  training.lightning.loop_closure_training=true
  "training.lightning.loop_closure_weight=$LOOP_WEIGHT"
  training.lightning.jac_penalty=0
  "training.logger.save_dir=$RUN_DIR/artifacts"
  training.logger.log_model=true
  +training.logger.group=jacobianode-final
  +training.logger.job_type=training
  "hydra.run.dir=$RUN_DIR/hydra"
)

echo "task_id=$TASK_ID system=$SYSTEM_NAME noise=$NOISE_LEVEL seed=$SEED_INDEX loop_weight=$LOOP_WEIGHT"
echo "run_dir=$RUN_DIR"

if [[ ${DRY_RUN:-0} == 1 ]]; then
  printf 'command='
  printf '%q ' "${COMMAND[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "$RUN_DIR/artifacts" "$RUN_DIR/hydra"
cd "$REPO_DIR"
source .venv/bin/activate

export WANDB_ENTITY=$WANDB_ENTITY_VALUE
export WANDB_PROJECT=$WANDB_PROJECT_VALUE
export HYDRA_FULL_ERROR=1
export MPLCONFIGDIR=/tmp/rphess-matplotlib-cache
export PYTHONUNBUFFERED=1

srun "${COMMAND[@]}"
