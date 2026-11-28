#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
kind="${1:-s1}"
case "$kind" in
 s1) model=models/S1_384.onnx; reference=models/S1_384.reference.npz; engine=artifacts/jetson/s1/S1_384_fp32.engine; alignment=artifacts/jetson/s1/alignment ;;
 v4) model=adaptation/partial-occlusion-region-v4/S1_occlusion_region_v4_384.onnx; reference=adaptation/partial-occlusion-region-v4/S1_occlusion_region_v4_384.reference.npz; engine=artifacts/jetson/v4/candidate_v4_fp32.engine; alignment=artifacts/jetson/v4/alignment ;;
 *) echo 'Usage: bash deployment/build_jetson.sh s1|v4' >&2; exit 2 ;;
esac
test -f "$model" && test -f "$reference" || { echo 'Download the runtime models from the submission release first.' >&2; exit 1; }
mkdir -p "$(dirname "$engine")" "$alignment"
"$PYTHON" nano.py build --onnx "$model" --engine "$engine" --precision fp32
"$PYTHON" nano.py verify --engine "$engine" --reference "$reference" --out "$alignment"
