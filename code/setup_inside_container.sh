#!/usr/bin/env bash
# Run once inside the NGC PyTorch container on the Spark.
set -euo pipefail

export DEBIAN_FRONTEND=noninteractive
unset PIP_CONSTRAINT || true

echo "=== system packages ==="
# Ubuntu Noble (the 25.11 NGC image) dropped the awscli apt package.
# Surya easy_inference still shells out to `aws s3 ls/cp --no-sign-request`,
# so the CLI is installed via uv/pip below — not apt.
apt-get update
apt-get install -y --no-install-recommends \
  git curl ca-certificates unzip \
  python3-dev build-essential

echo "=== uv ==="
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  # shellcheck disable=SC1091
  source "$HOME/.local/bin/env"
fi
# shellcheck disable=SC1091
source "$HOME/.local/bin/env" 2>/dev/null || true
export PATH="$HOME/.local/bin:$PATH"

echo "=== python / torch ==="
python - <<'PY'
import sys, torch
print("python", sys.version)
print("torch", torch.__version__, "cuda", torch.version.cuda)
print("cuda available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("device", torch.cuda.get_device_name(0))
    print("arch", torch.cuda.get_arch_list())
    print("capability", torch.cuda.get_device_capability(0))
PY

SURYA_ROOT="${SURYA_ROOT:-/workspace/vendor/Surya}"
SURYA_REF="${SURYA_REF:-main}"
mkdir -p "$(dirname "$SURYA_ROOT")" /workspace/data/sdo /workspace/data/surya-model /workspace/outputs

echo "=== clone Surya @ ${SURYA_REF} → ${SURYA_ROOT} ==="
if [[ ! -d "$SURYA_ROOT/.git" ]]; then
  git clone --depth 1 --branch "$SURYA_REF" https://github.com/NASA-IMPACT/Surya.git "$SURYA_ROOT"
else
  git -C "$SURYA_ROOT" fetch --depth 1 origin "$SURYA_REF"
  git -C "$SURYA_ROOT" checkout -f FETCH_HEAD
fi

echo "=== Surya Python deps (keep NGC torch; do not reinstall it) ==="
# Surya's pyproject wants torch from the cu126 index. The NGC image already
# has a matching torch built for this card — leave it alone.
uv pip install --system --break-system-packages \
  einops timm hdf5plugin 'numpy>=1.21' pandas xarray \
  pyyaml packaging numba scikit-image huggingface-hub \
  h5netcdf matplotlib hf-transfer flask awscli wandb astropy

hash -r
if ! command -v aws >/dev/null 2>&1; then
  echo "ERROR: aws CLI is not on PATH after pip install" >&2
  exit 1
fi
aws --version

echo "=== verify Surya import path ==="
python - <<PY
import os, sys
root = os.environ.get("SURYA_ROOT", "/workspace/vendor/Surya")
if root not in sys.path:
    sys.path.insert(0, root)
import surya
print("surya package", getattr(surya, "__file__", root))
from surya.models.helio_spectformer import HelioSpectFormer
from surya.datasets.helio import transform as helio_transform
import wandb
print("HelioSpectFormer", HelioSpectFormer)
print("helio_transform", helio_transform)
print("wandb", wandb.__version__)
PY

echo "setup_inside_container.sh done"
echo "Next: ./docker_run.sh smoke    # canned 2014-10-23 hour"
echo "      ./docker_run.sh web      # http://\$(hostname):8089"
