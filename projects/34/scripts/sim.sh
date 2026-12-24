#!/bin/bash
set -eo pipefail
root="$(cd "$(dirname "$0")"/.. && pwd)"
if [ -z "$ISAAC_PYTHON" ]; then
    ISAAC_PYTHON="$(command -v python)"
fi
cd "$root"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="${3:-2}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
exec "$ISAAC_PYTHON" -u "$root/scripts/stack34/isaac34.py" "$@"
