#!/usr/bin/env bash
# Launch or attach the Surya container on a DGX Spark.
# Usage:
#   ./docker_run.sh              # interactive shell in the container
#   ./docker_run.sh setup        # clone/install Surya inside the container
#   ./docker_run.sh smoke
#   ./docker_run.sh forecast
#   ./docker_run.sh web          # http://<host>:8089
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="${SURYA_IMAGE:-nvcr.io/nvidia/pytorch:25.11-py3}"
NAME="${SURYA_CONTAINER:-spark-spaceweather}"
HOST_PROJ="${SURYA_HOST_PROJ:-$SCRIPT_DIR}"
CACHE_HF="${HF_HOME:-$HOME/.cache/huggingface}"
PORT="${SPARK_SPACEWEATHER_PORT:-8089}"

mkdir -p "$HOST_PROJ" "$CACHE_HF" "$HOST_PROJ/data/sdo" "$HOST_PROJ/data/surya-model" "$HOST_PROJ/outputs"

ensure_container() {
  if docker ps -a --format '{{.Names}}' | grep -qx "$NAME"; then
    if ! docker ps --format '{{.Names}}' | grep -qx "$NAME"; then
      echo "Starting existing container $NAME"
      docker start "$NAME" >/dev/null
    fi
    return
  fi
  echo "Creating container $NAME from $IMAGE"
  docker run -d \
    --name "$NAME" \
    --gpus=all \
    --net=host \
    --ipc=host \
    --ulimit memlock=-1 \
    --ulimit stack=67108864 \
    -e HF_HOME=/root/.cache/huggingface \
    -e TORCH_CUDA_ARCH_LIST=12.1 \
    -e SURYA_ROOT=/workspace/vendor/Surya \
    -e PYTHONPATH=/workspace/vendor/Surya \
    -e SPARK_SPACEWEATHER_PORT="$PORT" \
    -v "$HOST_PROJ":/workspace \
    -v "$CACHE_HF":/root/.cache/huggingface \
    -w /workspace \
    "$IMAGE" \
    sleep infinity
}

exec_in() {
  docker exec -it \
    -e HF_HOME=/root/.cache/huggingface \
    -e TORCH_CUDA_ARCH_LIST=12.1 \
    -e SURYA_ROOT=/workspace/vendor/Surya \
    -e PYTHONPATH=/workspace/vendor/Surya \
    -w /workspace \
    "$NAME" \
    bash -lc "$*"
}

exec_in_ni() {
  docker exec \
    -e HF_HOME=/root/.cache/huggingface \
    -e TORCH_CUDA_ARCH_LIST=12.1 \
    -e SURYA_ROOT=/workspace/vendor/Surya \
    -e PYTHONPATH=/workspace/vendor/Surya \
    -w /workspace \
    "$NAME" \
    bash -lc "$*"
}

cmd="${1:-shell}"
shift || true
ensure_container

case "$cmd" in
  setup)
    exec_in_ni 'bash /workspace/setup_inside_container.sh'
    ;;
  smoke)
    exec_in_ni "python run_surya.py --smoke $* && python extract_surya.py --outdir outputs/latest"
    ;;
  forecast)
    exec_in_ni "python run_surya.py $* && python extract_surya.py --outdir outputs/latest"
    ;;
  web)
    exec_in_ni 'python -c "import flask" >/dev/null 2>&1 || uv pip install --system --break-system-packages flask'
    exec_in_ni 'if [ -f /workspace/outputs/web.pid ]; then kill "$(cat /workspace/outputs/web.pid)" 2>/dev/null || true; rm -f /workspace/outputs/web.pid; fi'
    docker exec -d \
      -e HF_HOME=/root/.cache/huggingface \
      -e TORCH_CUDA_ARCH_LIST=12.1 \
      -e SURYA_ROOT=/workspace/vendor/Surya \
      -e PYTHONPATH=/workspace/vendor/Surya \
      -e SPARK_SPACEWEATHER_PORT="$PORT" \
      -w /workspace \
      "$NAME" \
      bash -lc 'mkdir -p /workspace/outputs; python -u /workspace/web/app.py >> /workspace/outputs/web.log 2>&1 & echo $! > /workspace/outputs/web.pid; wait'
    echo "Spark Space Weather is starting in $NAME"
    echo "  http://$(hostname):$PORT   (spark-weather keeps 8088; this app uses $PORT)"
    echo "  logs: $0 web-logs"
    ;;
  web-stop)
    exec_in_ni 'if [ -f /workspace/outputs/web.pid ]; then kill "$(cat /workspace/outputs/web.pid)" 2>/dev/null || true; rm -f /workspace/outputs/web.pid; fi'
    echo "stopped Spark Space Weather"
    ;;
  web-logs)
    exec_in_ni 'tail -n 80 /workspace/outputs/web.log'
    ;;
  shell)
    exec_in 'exec bash'
    ;;
  *)
    echo "unknown command: $cmd" >&2
    echo "usage: $0 [setup|smoke|forecast|web|web-stop|web-logs|shell]" >&2
    echo "  smoke uses the canned 2014-10-23 Surya-bench hour (1-hour rollout)." >&2
    echo "  forecast uses the newest hour in nasa-surya-bench (or --start / --end)." >&2
    exit 2
    ;;
esac
