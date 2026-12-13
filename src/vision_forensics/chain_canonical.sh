#!/bin/bash
set -eu
: "${PACE_GPU:?Set PACE_GPU to the assigned NVIDIA index or UUID}"
if [ "$PACE_GPU" = cpu ]; then
    echo "The canonical intervention requires a GPU." >&2
    exit 2
fi
cd "$(dirname "$0")/.."
pid="$(cat logs/canonical.pid)"
while [ -d "/proc/$pid" ] && [ "$(awk '{print $3}' /proc/"$pid"/stat 2>/dev/null || true)" != Z ]; do sleep 20; done
count="$(find predictions -name '*.receipt.json' | grep -Ev 'ConvNeXt-Tiny|Swin-Tiny|ViT-B16' | wc -l)"
test "$count" -eq 400
bash code/launch.sh "$PACE_GPU" code/fits.py canonical_causal
