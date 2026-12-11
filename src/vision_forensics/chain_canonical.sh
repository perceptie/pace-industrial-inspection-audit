#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
pid="$(cat logs/canonical.pid)"
while [ -d "/proc/$pid" ] && [ "$(awk '{print $3}' /proc/"$pid"/stat 2>/dev/null || true)" != Z ]; do sleep 20; done
count="$(find predictions -name '*.receipt.json' | grep -Ev 'ConvNeXt-Tiny|Swin-Tiny|ViT-B16' | wc -l)"
test "$count" -eq 400
bash code/launch.sh 0 code/fits.py canonical_causal
