# Multi-Task Multi-Model YOLO TensorRT (TRT8 & TRT10) Core & ROS 1 Node

A high-performance C++/CUDA inference framework for **Ultralytics YOLO** models built on **TensorRT 8 & TensorRT 10**, featuring full GPU-accelerated preprocessing/postprocessing, multi-model concurrent execution with shared GPU image upload, and a 6-camera surround-view **ROS 1** node.

---

## Features

- **TensorRT 8 & TensorRT 10 Dual Compatibility**: Unified runtime abstraction (`src/infer.hpp`, `src/infer.cu`) seamlessly switching between TRT 8 (`enqueueV2` / Binding API) and TRT 10 (`enqueueV3` / IOTensor API) at compile time with version `static_assert` guards.
- **Five Vision Tasks in One Unified API (`ITaskInfer`)**:
  - **Detect**: `YOLOv3`, `YOLOv5`, `YOLOv8`, `YOLOv10`, `YOLO11`, `YOLOv12`, `YOLOv13`, `YOLO26` (+ legacy `YoloX`)
  - **Segment (Instance Segmentation)**: `YOLOv8-Seg`, `YOLO11-Seg`, `YOLO26-Seg`
  - **Pose (17-Keypoint Estimation)**: `YOLOv8-Pose`, `YOLO11-Pose`, `YOLO26-Pose`
  - **OBB (Oriented Bounding Box)**: `YOLOv8-OBB`, `YOLO11-OBB`, `YOLO26-OBB`
  - **Depth (Metric Monocular Depth)**: `YOLO26-Depth`
- **Full CUDA Preprocessing & Postprocessing**:
  - Fused single-kernel Letterbox WarpAffine + Bilinear Interpolation + BGR→RGB + Normalization + HWC→CHW (`src/core/preprocess.cu`).
  - Zero-duplicate H2D upload across concurrent models via `Image::from_gpu(...)`.
  - Automatic `[B, N, C]` / `[B, C, N]` output layout detection (`OutputLayout::Auto`) — supports both native Ultralytics ONNX exports and transposed ONNX models without extra configuration.
  - Rank-based automatic binding resolution for Segment (`det` 3D + `proto` 4D), immune to TRT8/TRT10 output ordering differences.
  - GPU AABB FastNMS & branchless GPU Gaussian ProbIoU OBB NMS (`src/core/nms.cu`).
  - GPU bilinear unletterbox depth reconstruction (`src/tasks/depth_task.cu`) preserving metric depth accuracy.
- **Multi-Model Concurrent Scheduling**: Per-model thread-safe `cpm::Instance` (`src/cpm.hpp`) paired with independent non-blocking CUDA streams (`cudaStreamNonBlocking`).
- **Built-in Per-Stage CUDA Event Timing**: Zero-extra-sync `InferTiming` (`preprocess_ms`, `infer_ms`, `postprocess_ms`, `total_ms`) exposed via `ITaskInfer::last_timing()`.
- **100% Backward Compatible**: Legacy `yolo::load(engine_file, yolo::Type, conf, nms)` API (`src/yolo.hpp`, `src/yolo.cu`) remains intact.

---

## Directory Structure

```text
src/
├── infer.hpp / infer.cu          # TensorRT 8/10 unified runtime & GPU/Pinned-Host memory allocator
├── cpm.hpp                       # Thread-safe producer-consumer async batching engine
├── yolo.hpp / yolo.cu            # Backward-compatible legacy Detect API adapter
├── detect.cpp                    # ROS 1 6-camera node (single-model & multi-model YAML concurrent)
├── core/
│   ├── preprocess.cuh / .cu      # Fused CUDA Letterbox + Normalize kernel & affine matrix utils
│   └── nms.cuh / .cu             # GPU AABB FastNMS & OBB ProbIoU NMS kernels
├── tasks/
│   ├── yolo_types.hpp            # ModelVersion, TaskType, ModelConfig, FrameResult, InferTiming, ITaskInfer
│   ├── task_creators.hpp         # Internal task factory declarations
│   ├── yolo_factory.cpp          # Strict model × task compatibility validator & task router
│   ├── task_base.cuh             # Shared YoloTaskBase (dynamic batching, CUDA event timing)
│   ├── detect_task.cu            # Detect GPU decode kernels (V5 / V8 / E2E V10-V26)
│   ├── segment_task.cu           # Segment box decode + GPU ROI mask decoding kernel
│   ├── pose_task.cu              # Pose box decode + GPU keypoint affine projection kernel
│   ├── obb_task.cu               # OBB decode (V8/V11 ProbIoU NMS & YOLO26 E2E)
│   └── depth_task.cu             # YOLO26-Depth GPU unletterbox bilinear reconstruction
└── ros/
    └── visualizer.hpp / .cpp     # Unified visualization for all 5 tasks + CV_32FC1 raw depth helper
```

---

## Architecture

```mermaid
flowchart TD
    IN["Input Images (Host BGR8 or Shared GPU BGR8)"] --> SCHED["Per-Model cpm::Instance + Non-Blocking cudaStream_t"]
    SCHED --> FAC["yolo::load(ModelConfig) Matrix Validator & Router"]
    FAC --> T1["DetectTask"]
    FAC --> T2["SegmentTask"]
    FAC --> T3["PoseTask"]
    FAC --> T4["ObbTask"]
    FAC --> T5["DepthTask"]
    T1 & T2 & T3 & T4 & T5 --> BASE["YoloTaskBase (Dynamic Batch + CUDA Event Timing)"]
    BASE --> PRE["CUDA Fused Letterbox Preprocess"]
    BASE --> TRT["TensorRT 8 (enqueueV2) / TensorRT 10 (enqueueV3)"]
    BASE --> NMS["CUDA Decode + FastNMS / ProbIoU NMS / ROI Mask / Unletterbox Depth"]
    NMS --> OUT["FrameResult (Objects / Masks / Keypoints / OBB / Metric Depth)"]
```

---

## Strict Supported Model × Task Matrix

| Task | Supported YOLO Models | Head Type | Expected Outputs |
| :--- | :--- | :--- | :--- |
| **Detect** | YOLOv3, YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLO12, YOLO13, YOLO26 (+ YoloX) | `V5` / `X` / `V8` / `V26` | 1 tensor (`[B, N, C]` or `[B, C, N]`) |
| **Segment** | YOLOv8-Seg, YOLO11-Seg, YOLO26-Seg | `V8` / `V26` | 2 tensors (`det` 3D + `proto` 4D) |
| **Pose** | YOLOv8-Pose, YOLO11-Pose, YOLO26-Pose | `V8` / `V26` | 1 tensor (`[B, N, 4+nc+3K]` or `[B, 300, 57]`) |
| **OBB** | YOLOv8-OBB, YOLO11-OBB, YOLO26-OBB | `V8` / `V26` | 1 tensor (`[B, N, 4+nc+1]` or `[B, 300, 7]`) |
| **Depth** | YOLO26-Depth | `Dense` | 1 tensor (`[B, 1, H, W]`, metric meters) |

Unsupported combinations are rejected immediately at load time by `yolo::is_model_task_supported(...)`.

---

## Quick Usage (C++ API)

```cpp
#include "tasks/yolo_types.hpp"
#include "ros/visualizer.hpp"

yolo::ModelConfig cfg;
cfg.engine_file = "yolo26n-seg.engine";
cfg.version = yolo::ModelVersion::V26;
cfg.task = yolo::TaskType::Segment;
cfg.layout = yolo::OutputLayout::Auto;  // Auto-detects [B,N,C] and [B,C,N]
cfg.confidence_threshold = 0.25f;
cfg.nms_threshold = 0.45f;

auto infer = yolo::load(cfg);

// Host input (single-model) or shared GPU input (multi-model zero-duplicate H2D):
yolo::Image img(bgr_mat.data, bgr_mat.cols, bgr_mat.rows);
// yolo::Image gpu_img = yolo::Image::from_gpu(d_bgr_ptr, w, h);

yolo::FrameResult res = infer->forward(img, cuda_stream);
yolo::InferTiming timing = infer->last_timing();

// Visualize Detect / Segment / Pose / OBB in-place:
yolo::draw_frame_result(bgr_mat, res);

// Or for Depth:
// cv::Mat raw_meters_32fc1 = yolo::depth_to_raw_mat(*res.depth);
// cv::Mat color_vis_bgr8   = yolo::depth_to_color_mat(*res.depth);
```

### ROS 1 Node (`src/detect.cpp`)

- **Subscribed topics** (6 synchronized `sensor_msgs/CompressedImage` streams via `ApproximateTime`):
  - `front_120/src_rgb/compressed`, `left_front/src_rgb/compressed`, `left_rear/src_rgb/compressed`, `rear/src_rgb/compressed`, `right_front/src_rgb/compressed`, `right_rear/src_rgb/compressed`
- **Published topics**:
  - `<output_topic_prefix>_{1..6}` (`sensor_msgs/Image`, `bgr8`)
  - `<depth_raw_topic_prefix>_{1..6}` (`sensor_msgs/Image`, `32FC1`, metric meters for Depth)
  - `combined_result_{1..6}` (`sensor_msgs/Image`, `bgr8`, when `combine_overlay: true`)
- Supports both single-model ROS params (`engine_file`, `yolo_type`, `task_type`, `confidence_threshold`, `nms_threshold`) and multi-model YAML `models:` list configuration.

---

## Build Notes

- **Dependencies**: C++17, CUDA (11.6+ or 12.x), TensorRT (8.6+ or 10.x), OpenCV 4, ROS 1 (`roscpp`, `cv_bridge`, `sensor_msgs`, `image_transport`, `message_filters` — required only for `src/detect.cpp`; the core inference library `src/infer.cu`, `src/core/*`, `src/tasks/*`, `src/yolo.cu` has **zero ROS dependency**).
- **Compile Macros**: Define `YOLO_CUDA_VERSION_MAJOR` and `YOLO_TENSORRT_VERSION_MAJOR` matching the linked CUDA/TensorRT headers (checked via `static_assert` in `src/infer.cu`).
- **CUDA 11.6 + GCC 11 Note**: Keep `<future>`, `<functional>`, `<algorithm>`, and `cpm.hpp` out of `.cu` translation units to stay compatible with `nvcc 11.6`.

---

## Verified Benchmark Results

Measured on **NVIDIA GeForce RTX 4060 Laptop GPU** across 14 test images (`500×806` to `1920×1080`, 5 rounds averaged after warmup, FP16 engines unless noted, CUDA Event per-stage timing):

### Batch = 1 (ms, TRT8 8.6.1.6 / TRT10 10.10.0.31)

| Task | Model | Preprocess (ms) | Infer (ms) | Postprocess (ms) | Total (ms) | FPS |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Detect** | `yolo26s` (FP32) | 0.966 / 0.915 | 4.783 / 4.778 | 0.025 / 0.027 | **5.798 / 5.759** | 172.5 / 173.7 |
| **Segment** | `yolo26n-seg` | 0.541 / 0.566 | 1.607 / 1.374 | 0.533 / 0.485 | **2.696 / 2.445** | 371.0 / 408.9 |
| **Pose** | `yolo26n-pose` | 0.672 / 0.688 | 1.335 / 1.276 | 0.037 / 0.037 | **2.058 / 2.020** | 485.8 / 494.9 |
| **OBB** | `yolo26n-obb` (`1024`) | 0.880 / 1.325 | 1.966 / 1.941 | 0.035 / 0.033 | **2.897 / 3.330** | 345.1 / 300.3 |
| **Depth** | `yolo26n-depth` (`768`) | 0.670 / 0.645 | 2.037 / 2.037 | 1.004 / 0.968 | **3.739 / 3.681** | 267.5 / 271.7 |
| **Detect** | `yolov8n` (`[B,8400,84]`) | 0.719 / 0.705 | 1.304 / 1.316 | 0.038 / 0.039 | **2.076 / 2.080** | 481.7 / 480.8 |
| **Detect** | `yolov8n_raw` (`[B,84,8400]`) | 0.624 / 0.612 | 1.091 / 1.095 | 0.030 / 0.033 | **1.758 / 1.759** | 568.8 / 568.5 |
| **Segment** | `yolov8n-seg` | 0.520 / 0.542 | 1.018 / 1.008 | 0.395 / 0.404 | **1.945 / 1.966** | 514.2 / 508.6 |
| **Detect** | `yolov10s` (E2E) | 0.731 / 0.759 | 1.939 / 1.896 | 0.020 / 0.019 | **2.707 / 2.695** | 369.4 / 371.0 |
| **Detect** | `yolo11n` | 0.613 / 0.552 | 1.193 / 1.162 | 0.032 / 0.034 | **1.853 / 1.768** | 539.6 / 565.5 |
| **Segment** | `yolo11n-seg` (raw `[1,116,8400]`) | 0.533 / 0.529 | 1.155 / 1.134 | 0.361 / 0.347 | **2.060 / 2.036** | 485.4 / 491.1 |
| **Detect** | `yolov12s` | 0.675 / 0.616 | 3.949 / 3.398 | 0.039 / 0.041 | **4.683 / 4.079** | 213.5 / 245.2 |
| **Detect** | `yolov13s` | 0.614 / 0.689 | 5.497 / 4.017 | 0.043 / 0.043 | **6.177 / 4.776** | 161.9 / 209.4 |

### End-to-End 6-Camera ROS 1 Validation

Verified with real 6-camera `1600×900` nuScenes surround-view ROS 1 bag playback across TRT8 single-model, TRT10 single-model, and TRT10 5-task concurrent mode (42 simultaneous published topics including `bgr8` visualizations, `32FC1` metric depth maps, and multi-task `combined_result_1..6` overlays).
