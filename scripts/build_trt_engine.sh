#!/usr/bin/env bash
# Build a TensorRT engine from the exported ONNX embedding model, using JetPack's trtexec.
#
# Usage: scripts/build_trt_engine.sh classification_results/<run_dir> [fp16|fp32]
#
# Dynamic batch: min 1 (single query), opt 8, max 32 (gallery indexing).
# Writes <run_dir>/export/embedding_<backbone>_<precision>.engine and a build log next to it;
# the backbone (resnet50, resnet101, ...) is read from the run's config.json.
# An engine is specific to the GPU and TensorRT version it was built with: rebuild it per device.
set -euo pipefail

RUN_DIR=${1:?usage: $0 <run_dir> [fp16|fp32]}
PRECISION=${2:-fp16}
TRTEXEC=${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}
EXPORT="$RUN_DIR/export"
NETWORK=$(python3 -c "import json,sys; print(json.load(open(sys.argv[1])).get('appearance_network', 'resnet50'))" "$RUN_DIR/config.json" 2>/dev/null || echo resnet50)
ONNX="$EXPORT/embedding_${NETWORK}.onnx"
ENGINE="$EXPORT/embedding_${NETWORK}_${PRECISION}.engine"
LOG="$EXPORT/build_${PRECISION}.log"

[[ -f "$ONNX" ]] || { echo "missing $ONNX (run scripts/export_onnx.py first)" >&2; exit 1; }
FLAGS=()
[[ "$PRECISION" == "fp16" ]] && FLAGS+=(--fp16)

"$TRTEXEC" --onnx="$ONNX" --saveEngine="$ENGINE" "${FLAGS[@]}" \
  --minShapes=image:1x3x224x224 --optShapes=image:8x3x224x224 --maxShapes=image:32x3x224x224 \
  --memPoolSize=workspace:1024M --skipInference 2>&1 | tee "$LOG" | grep -E "Engine built|ERROR|FAILED|PASSED" || true

[[ -f "$ENGINE" ]] || { echo "engine build failed, see $LOG" >&2; exit 1; }
echo "engine: $ENGINE ($(du -h "$ENGINE" | cut -f1))"
