#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)/../../pydeps"
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
index="$1"
shift
if [ "$index" != "cpu" ]; then
    export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)"
    nvidia-smi -i "$index" --query-gpu=uuid,name,memory.free,utilization.gpu --format=csv
fi
exec <WORKSTATION_PATH> -u "$@"
