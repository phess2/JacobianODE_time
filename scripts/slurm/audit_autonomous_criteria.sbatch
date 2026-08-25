#!/usr/bin/env bash
#SBATCH --job-name=jacode-criteria
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=outputs/autonomous_benchmark/evaluation/criteria_audit/slurm/%j.out
#SBATCH --error=outputs/autonomous_benchmark/evaluation/criteria_audit/slurm/%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly TRAIN_ROOT="$REPO_DIR/outputs/autonomous_benchmark/training/jacobianode"
readonly AUDIT_ROOT="$REPO_DIR/outputs/autonomous_benchmark/evaluation/criteria_audit"

SYSTEMS=(lorenz lorenz96_12 lorenz96_32 lorenz96_64 van_der_pol)
NOISES=(0.01 0.01 0.01 0.01 0.01)
SEEDS=(2 4 2 3 0)
RUN_IDS=(6wey6x24 bblew4u0 4nyobb77 nll6niye ba9toohw)

mkdir -p "$AUDIT_ROOT/slurm"
cd "$REPO_DIR"
source .venv/bin/activate
export MPLCONFIGDIR=/tmp/jacobianode-criteria-mpl-${SLURM_JOB_ID}
export PYTHONUNBUFFERED=1

for TASK_ID in "${!SYSTEMS[@]}"; do
  SYSTEM=${SYSTEMS[$TASK_ID]}
  NOISE=${NOISES[$TASK_ID]}
  SEED=${SEEDS[$TASK_ID]}
  RUN_ID=${RUN_IDS[$TASK_ID]}
  RUN_DIR="$TRAIN_ROOT/$SYSTEM/noise_$NOISE/seed_$SEED"
  OUTPUT="$AUDIT_ROOT/${SYSTEM}_noise_${NOISE}_seed_${SEED}.json"

  echo "Auditing system=$SYSTEM noise=$NOISE seed=$SEED"
  srun python scripts/audit_autonomous_criteria.py \
    "$RUN_DIR" \
    --run-id "$RUN_ID" \
    --batches 100 \
    --device cuda \
    --output "$OUTPUT"
done
