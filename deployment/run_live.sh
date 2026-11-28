#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
kind="${1:-s1}"
if [ "$#" -gt 0 ]; then shift; fi
case "$kind" in
 s1) exec "$PYTHON" deployment/usb_camera_live.py --engine "$ROOT/artifacts/jetson/s1/S1_384_fp32.engine" --alignment "$ROOT/artifacts/jetson/s1/alignment/alignment.json" "$@" ;;
 v4) exec "$PYTHON" deployment/usb_camera_experimental_v4.py --experiment-dir "$ROOT/artifacts/jetson/v4" "$@" ;;
 preview) exec "$PYTHON" deployment/usb_camera_live.py --mode preview "$@" ;;
 *) echo 'Usage: bash deployment/run_live.sh s1|v4|preview [camera options]' >&2; exit 2 ;;
esac
