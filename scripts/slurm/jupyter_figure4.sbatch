#!/usr/bin/env bash
#SBATCH --job-name=jacode-jupyter
#SBATCH --partition=ou_bcs_high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time/outputs/autonomous_benchmark/evaluation/figure4/jupyter/slurm/%j.out
#SBATCH --error=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time/outputs/autonomous_benchmark/evaluation/figure4/jupyter/slurm/%j.err

set -euo pipefail

readonly REPO_DIR=/orcd/data/jhm/001/om2/rphess/projects/github.com/JacobianODE_time
readonly JUPYTER_ROOT="$REPO_DIR/outputs/autonomous_benchmark/evaluation/figure4/jupyter"
readonly PREFLIGHT_ROOT="$JUPYTER_ROOT/preflight"
readonly REQUIRED_PATH_TOKEN=rphess

for target in "$REPO_DIR" "$JUPYTER_ROOT" "$PREFLIGHT_ROOT"; do
  resolved_target=$(realpath -m "$target")
  case "$resolved_target" in
    *"$REQUIRED_PATH_TOKEN"*) ;;
    *)
      echo "Refusing unsafe path without '$REQUIRED_PATH_TOKEN': $resolved_target" >&2
      exit 2
      ;;
  esac
done

mkdir -p \
  "$JUPYTER_ROOT/slurm" \
  "$JUPYTER_ROOT/runtime/$SLURM_JOB_ID" \
  "$JUPYTER_ROOT/config/$SLURM_JOB_ID" \
  "$JUPYTER_ROOT/ipython/$SLURM_JOB_ID" \
  "$PREFLIGHT_ROOT"

cd "$REPO_DIR"
source .venv/bin/activate

export JUPYTER_RUNTIME_DIR="$JUPYTER_ROOT/runtime/$SLURM_JOB_ID"
export JUPYTER_CONFIG_DIR="$JUPYTER_ROOT/config/$SLURM_JOB_ID"
export IPYTHONDIR="$JUPYTER_ROOT/ipython/$SLURM_JOB_ID"
export MPLCONFIGDIR=/tmp/rphess-matplotlib-cache
export XDG_CACHE_HOME=/tmp/rphess-cache
export PYTHONUNBUFFERED=1

echo "job_id=$SLURM_JOB_ID"
echo "compute_host=$(hostname -f)"
echo "repository=$REPO_DIR"
echo "started_at=$(date --iso-8601=seconds)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
python -c 'import torch; print(f"torch={torch.__version__} cuda_available={torch.cuda.is_available()} devices={torch.cuda.device_count()}")'

echo "Starting JupyterLab"
jupyter lab \
  --no-browser \
  --ip=0.0.0.0 \
  --port=8888 \
  --ServerApp.port_retries=50 \
  --ServerApp.root_dir="$REPO_DIR" &
jupyter_pid=$!

for _ in $(seq 1 60); do
  if ! kill -0 "$jupyter_pid" 2>/dev/null; then
    wait "$jupyter_pid"
    exit $?
  fi
  if python -c 'import socket; socket.create_connection(("127.0.0.1", 8888), timeout=1).close()' 2>/dev/null; then
    echo "JupyterLab is accepting connections"
    break
  fi
  sleep 2
done

(
  echo "Running Figure 4 inventory notebook preflight"
  if timeout 15m jupyter nbconvert \
    --to notebook \
    --execute "$REPO_DIR/_jupyter/figure4/00_inventory.ipynb" \
    --output "00_inventory-$SLURM_JOB_ID.ipynb" \
    --output-dir "$PREFLIGHT_ROOT" \
    --ExecutePreprocessor.timeout=600 \
    --ExecutePreprocessor.kernel_name=python3; then
    echo "Notebook preflight complete"
  else
    echo "Notebook preflight failed or timed out; JupyterLab remains available" >&2
  fi
) &

wait "$jupyter_pid"
