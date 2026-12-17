#!/usr/bin/env bash
# Batch ModelOpt Explicit Q/DQ INT8 PTQ quantization & TRT10 dynamic-batch FP16-IO engine builder.
#
# Recommended hybrid deployment (default):
#   Quantizes detect (yolo26s), segment (yolo26n-seg), pose (yolo26n-pose), and obb (yolo26n-obb)
#   to ModelOpt INT8 while keeping depth (yolo26n-depth) in lossless FP16-IO for metric accuracy.
#   Pass --include-depth to also quantize yolo26n-depth.
#
# Example usage:
#   MODELOPT_PYTHON=~/anaconda3/envs/cuda/bin/python \
#   TRTEXEC=/path/to/TensorRT-10/bin/trtexec \
#   bash scripts/quantize_all_yolo26.sh --bag bags/nuscenes_6cam_sample.bag
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PKG_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

MODELOPT_PYTHON="${MODELOPT_PYTHON:-python3}"
ROS_PYTHON="${ROS_PYTHON:-/usr/bin/python3}"
TRTEXEC="${TRTEXEC:-trtexec}"
BAG_PATH="$PKG_DIR/bags/nuscenes_6cam_sample.bag"
WORK_DIR="$PKG_DIR/workspace/modelopt_ptq"
IMAGE_LIST=""
INCLUDE_DEPTH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --bag)           BAG_PATH="$2"; shift 2 ;;
    --image-list)    IMAGE_LIST="$2"; shift 2 ;;
    --work-dir)      WORK_DIR="$2"; shift 2 ;;
    --include-depth) INCLUDE_DEPTH=1; shift ;;
    -h|--help)
      sed -n '2,15p' "$0"
      exit 0 ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1 ;;
  esac
done

mkdir -p "$WORK_DIR"

# Step 1: Extract 6-camera calibration JPEGs from ROS 1 bag if --image-list not provided
if [[ -z "$IMAGE_LIST" ]]; then
  if [[ ! -f "$BAG_PATH" ]]; then
    echo "ERROR: Bag not found at $BAG_PATH (pass --bag <path> or --image-list <txt>)" >&2
    exit 1
  fi
  CALIB_IMG_DIR="$WORK_DIR/calib_imgs"
  "$ROS_PYTHON" "$SCRIPT_DIR/quantize_modelopt_ptq.py" \
    --bag "$BAG_PATH" \
    --extract-dir "$CALIB_IMG_DIR" \
    --max-images 240 \
    --extract-only
  IMAGE_LIST="$CALIB_IMG_DIR/calib_list.txt"
fi

# Step 2: Quantize recommended 4 models (det/seg/pose/obb) with ModelOpt Explicit Q/DQ INT8
run_task() {
  local task="$1" onnx_rel="$2" eng_rel="$3" imgsz="$4" max_imgs="$5" preset="$6"
  echo "=================================================================="
  echo "[ModelOpt PTQ] task=$task imgsz=$imgsz preset=$preset"
  echo "=================================================================="
  "$MODELOPT_PYTHON" "$SCRIPT_DIR/quantize_modelopt_ptq.py" \
    --onnx "$PKG_DIR/onnx/$onnx_rel" \
    --task "$task" \
    --imgsz "$imgsz" \
    --image-list "$IMAGE_LIST" \
    --calib-npy "$WORK_DIR/calib_${imgsz}.npy" \
    --max-images "$max_imgs" \
    --protect-preset "$preset" \
    --output-onnx "$WORK_DIR/${task}_modelopt_int8.onnx" \
    --build-engine "$PKG_DIR/engine/$eng_rel" \
    --trtexec "$TRTEXEC"
}

run_task detect  "detect/yolo26s/yolo26s.onnx"              "detect/yolo26s/yolo26s_modelopt_int8_fp16io_trt10.engine"              640  240 full_head
run_task segment "segment/yolo26n-seg/yolo26n-seg.onnx"     "segment/yolo26n-seg/yolo26n-seg_modelopt_int8_fp16io_trt10.engine"     640  240 full_head
run_task pose    "pose/yolo26n-pose/yolo26n-pose.onnx"      "pose/yolo26n-pose/yolo26n-pose_modelopt_int8_fp16io_trt10.engine"      640  240 surgical
run_task obb     "obb/yolo26n-obb/yolo26n-obb.onnx"         "obb/yolo26n-obb/yolo26n-obb_modelopt_int8_fp16io_trt10.engine"         1024 120 surgical

if [[ "$INCLUDE_DEPTH" -eq 1 ]]; then
  run_task depth "depth/yolo26n-depth/yolo26n-depth.onnx"   "depth/yolo26n-depth/yolo26n-depth_modelopt_int8_fp16io_trt10.engine"   768  150 surgical
else
  echo "[Info] Skipping depth INT8 (keeping lossless FP16-IO for metric ranging; pass --include-depth to quantize)."
fi

echo "ALL_MODELOPT_PTQ_BUILDS_COMPLETE"
