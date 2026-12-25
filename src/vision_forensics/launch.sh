#!/bin/bash
set -eu
if [ "$#" -lt 2 ]; then
    echo "Usage: bash launch.sh cpu|GPU_INDEX_OR_UUID SCRIPT [ARGS...]" >&2
    exit 2
fi
python="${PACE_PYTHON:-python3}"
case "$python" in
    /*) ;;
    */*) python="$PWD/$python" ;;
esac
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/../../pydeps${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
index="$1"
shift
if [ "$index" = "cpu" ]; then
    export CUDA_VISIBLE_DEVICES=""
else
    # Resolve a single physical selector and respect any inherited GPU allocation.
    uuid_pattern='^GPU-[[:xdigit:]]{8}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{4}-[[:xdigit:]]{12}$'
    if ! [[ "$index" =~ ^[0-9]+$ || "$index" =~ $uuid_pattern ]]; then
        echo "Select exactly one NVIDIA device." >&2
        exit 2
    fi
    uuid=$(nvidia-smi -i "$index" --query-gpu=uuid --format=csv,noheader)
    if ! [[ "$uuid" =~ $uuid_pattern ]]; then
        echo "Expected one full GPU identifier from nvidia-smi." >&2
        exit 1
    fi
    if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
        # CUDA ordinals can differ from nvidia-smi indices. Check the allocation
        # in a separate process before changing the device order or visibility.
        "$python" -c '
import sys, torch
for i in range(torch.cuda.device_count()):
    identity = str(torch.cuda.get_device_properties(i).uuid).removeprefix("GPU-")
    if identity.lower() == sys.argv[1][4:].lower():
        break
else:
    sys.exit("Requested GPU is outside CUDA_VISIBLE_DEVICES.")
' "$uuid"
    fi
    export CUDA_VISIBLE_DEVICES="$uuid"
    nvidia-smi -i "$uuid" --query-gpu=name,memory.free,utilization.gpu --format=csv
fi
export CUDA_DEVICE_ORDER=PCI_BUS_ID
exec "$python" -u "$@"
