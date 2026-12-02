# `yolo-trt-ros` 多任务多模型 TensorRT (TRT8 & TRT10) 高性能感知推理框架

面向自动驾驶 6 路环视与通用视觉感知场景的 **C++ / CUDA / TensorRT 8 & TensorRT 10** 统一推理框架，支持 **Ultralytics YOLO 五大视觉任务**、**全流程 CUDA 加速前后处理**、**多模型并发共享显存上传**，以及完整的 **ROS 1** 多相机同步推理节点。

---

## 核心特性

- **TensorRT 8 & TensorRT 10 双版本统一封装**：在 [`src/infer.hpp`](src/infer.hpp) / [`src/infer.cu`](src/infer.cu) 中通过编译宏自动切换 TRT 8（`enqueueV2` / Binding API）与 TRT 10（`enqueueV3` / IOTensor API），并内置头文件版本 `static_assert` 强校验。
- **五大视觉任务统一接口 (`ITaskInfer`)**：严格校验 YOLO 模型与任务支持矩阵（不包含分类 Cls、语义分割 Sem、YOLOv6/v7/v9 及非 YOLO 模型）：
  - **目标检测 (Detect)**：`YOLOv3`、`YOLOv5`、`YOLOv8`、`YOLOv10`、`YOLO11`、`YOLO12`、`YOLO13`、`YOLO26`（+ 兼容 `YoloX`）
  - **实例分割 (Segment)**：`YOLOv8-Seg`、`YOLOv11-Seg`、`YOLO26-Seg`
  - **姿态估计 (Pose)**：`YOLOv8-Pose`、`YOLOv11-Pose`、`YOLO26-Pose`
  - **旋转目标框 (OBB)**：`YOLOv8-OBB`、`YOLOv11-OBB`、`YOLO26-OBB`
  - **深度估计 (Depth)**：`YOLO26-Depth`（米制单目深度）
- **全流程 CUDA 加速预处理与后处理**：
  - 单核融合预处理（[`src/core/preprocess.cu`](src/core/preprocess.cu)）：Letterbox 仿射变换 + 双线性插值 + BGR→RGB + 归一化 + HWC→CHW。
  - 多模型共享显存输入：通过 `Image::from_gpu(...)` 让 6 路原图仅执行 **1 次** H2D 上传，N 个并发模型直接复用同一份显存原图。
  - 输出布局自动识别（`OutputLayout::Auto`）：原生未转置 `[B, C, N]` 与转置后 `[B, N, C]` 均无需额外配置即可自动推理。
  - Segment 双输出按张量秩自动绑定（3D `det` + 4D `proto`），自动屏蔽 TRT 8 与 TRT 10 输出顺序相反的差异。
  - GPU 并行 AABB FastNMS 与无分支 GPU 高斯协方差 ProbIoU 旋转 NMS（[`src/core/nms.cu`](src/core/nms.cu)）。
  - Depth GPU 双线性反 Letterbox 还原（[`src/tasks/depth_task.cu`](src/tasks/depth_task.cu)），完整保留米制深度精度。
- **多模型并发调度**：每个模型槽位绑定独立线程安全的 `cpm::Instance`（[`src/cpm.hpp`](src/cpm.hpp)）与独立非阻塞 `cudaStream_t`。
- **内置分阶段 CUDA Event 计时**：不引入额外流同步，直接通过 `ITaskInfer::last_timing()` 获取 `preprocess_ms`、`infer_ms`、`postprocess_ms`、`total_ms`。
- **100% 向后兼容**：保留旧版单检测接口 `yolo::load(engine_file, yolo::Type, conf, nms)`（[`src/yolo.hpp`](src/yolo.hpp) / [`src/yolo.cu`](src/yolo.cu)）。

---

## 目录结构

```text
src/
├── infer.hpp / infer.cu          # TensorRT 8/10 统一推理引擎封装与 GPU/锁页内存增长缓存
├── cpm.hpp                       # 线程安全生产者-消费者异步合批框架
├── yolo.hpp / yolo.cu            # 旧版 Detect API 兼容适配层
├── detect.cpp                    # ROS 1 6 路环视主节点（支持单模型与多模型 YAML 并发）
├── core/
│   ├── preprocess.cuh / .cu      # 共享 CUDA 融合 Letterbox 预处理核与仿射矩阵计算
│   └── nms.cuh / .cu             # GPU AABB FastNMS 与 OBB ProbIoU NMS 核函数
├── tasks/
│   ├── yolo_types.hpp            # 统一枚举、ModelConfig、FrameResult、InferTiming、ITaskInfer
│   ├── task_creators.hpp         # 内部任务构造声明
│   ├── yolo_factory.cpp          # 严格模型 × 任务支持矩阵校验与任务工厂路由
│   ├── task_base.cuh             # YoloTaskBase（动态批处理、I/O 校验、CUDA Event 计时）
│   ├── detect_task.cu            # Detect GPU 解码核（V5 / V8 / E2E V10-V26）
│   ├── segment_task.cu           # Segment 框解码 + GPU ROI 掩码解码核
│   ├── pose_task.cu              # Pose 框解码 + GPU 17 关键点逆仿射映射核
│   ├── obb_task.cu               # OBB 旋转框解码（V8/V11 ProbIoU NMS 与 YOLO26 E2E）
│   └── depth_task.cu             # YOLO26-Depth GPU 双线性反 Letterbox 深度还原核
└── ros/
    └── visualizer.hpp / .cpp     # 五大任务统一可视化与 CV_32FC1 原始深度转换工具
```

---

## 系统架构

```mermaid
flowchart TD
    IN["输入图像 (Host BGR8 或共享显存 GPU BGR8)"] --> SCHED["独立模型槽位: cpm::Instance + 非阻塞 cudaStream_t"]
    SCHED --> FAC["yolo::load(ModelConfig) 严格矩阵校验与路由"]
    FAC --> T1["DetectTask"]
    FAC --> T2["SegmentTask"]
    FAC --> T3["PoseTask"]
    FAC --> T4["ObbTask"]
    FAC --> T5["DepthTask"]
    T1 & T2 & T3 & T4 & T5 --> BASE["YoloTaskBase (动态 Batch + CUDA Event 分阶段计时)"]
    BASE --> PRE["CUDA 单核融合 Letterbox 预处理"]
    BASE --> TRT["TensorRT 8 (enqueueV2) / TensorRT 10 (enqueueV3)"]
    BASE --> POST["CUDA 解码 + FastNMS / ProbIoU NMS / ROI Mask / Unletterbox Depth"]
    POST --> OUT["FrameResult (检测框 / 实例掩码 / 关键点 / 旋转框 / 米制深度图)"]
```

---

## 模型 × 任务支持矩阵

| 任务 (`TaskType`) | 支持的 YOLO 模型 | 解码头 (`HeadType`) | 引擎输出结构 |
| :--- | :--- | :--- | :--- |
| **目标检测 (Detect)** | `YOLOv3`, `YOLOv5`, `YOLOv8`, `YOLOv10`, `YOLO11`, `YOLO12`, `YOLO13`, `YOLO26` (+ `YoloX`) | `V5` / `X` / `V8` / `V26` | 1 个张量（`[B, N, C]` 或 `[B, C, N]`；E2E 为 `[B, 300, 6]`） |
| **实例分割 (Segment)** | `YOLOv8-Seg`, `YOLOv11-Seg`, `YOLO26-Seg` | `V8` / `V26` | 2 个张量（3D `det` + 4D `proto`，绑定顺序无关） |
| **姿态估计 (Pose)** | `YOLOv8-Pose`, `YOLOv11-Pose`, `YOLO26-Pose` | `V8` / `V26` | 1 个张量（`[B, N, 4+nc+3K]` 或 E2E `[B, 300, 57]`） |
| **旋转框 (OBB)** | `YOLOv8-OBB`, `YOLOv11-OBB`, `YOLO26-OBB` | `V8` / `V26` | 1 个张量（`[B, N, 4+nc+1]` 或 E2E `[B, 300, 7]`） |
| **深度估计 (Depth)** | `YOLO26-Depth` | `Dense` | 1 个张量（`[B, 1, H, W]`，单位：米） |

> 不在矩阵内的模型与任务组合（如分类、语义分割、v6/v7/v9 等）会在 `yolo::load()` 时直接报错拦截。

---

## 快速使用

### 1. C++ 独立推理调用（核心推理库零 ROS 依赖）

```cpp
#include "tasks/yolo_types.hpp"
#include "ros/visualizer.hpp"

yolo::ModelConfig cfg;
cfg.engine_file = "yolo26n-seg.engine";
cfg.version = yolo::ModelVersion::V26;
cfg.task = yolo::TaskType::Segment;
cfg.layout = yolo::OutputLayout::Auto;  // 自动兼容 [B,N,C] 与 [B,C,N]
cfg.confidence_threshold = 0.25f;
cfg.nms_threshold = 0.45f;

auto infer = yolo::load(cfg);

// 单模型直接传 Host BGR8；多模型并发可传共享显存 yolo::Image::from_gpu(d_bgr, w, h)
yolo::Image img(bgr_mat.data, bgr_mat.cols, bgr_mat.rows);
yolo::FrameResult res = infer->forward(img, cuda_stream);
yolo::InferTiming timing = infer->last_timing();  // pre / infer / post / total (ms)

// Detect / Segment / Pose / OBB 原地绘制：
yolo::draw_frame_result(bgr_mat, res);

// Depth 原始米制浮点图与伪彩可视化：
// cv::Mat raw_meters_32fc1 = yolo::depth_to_raw_mat(*res.depth);
// cv::Mat color_vis_bgr8   = yolo::depth_to_color_mat(*res.depth);
```

### 2. ROS 1 6 路环视节点（[`src/detect.cpp`](src/detect.cpp)）

- **订阅话题**（`ApproximateTime` 6 路同步压缩图像 `sensor_msgs/CompressedImage`）：
  - `front_120/src_rgb/compressed`、`left_front/src_rgb/compressed`、`left_rear/src_rgb/compressed`
  - `rear/src_rgb/compressed`、`right_front/src_rgb/compressed`、`right_rear/src_rgb/compressed`
- **发布话题**：
  - `<output_topic_prefix>_{1..6}`（`sensor_msgs/Image`，`bgr8` 可视化图）
  - `<depth_raw_topic_prefix>_{1..6}`（`sensor_msgs/Image`，`32FC1` 原始米制深度图）
  - `combined_result_{1..6}`（`sensor_msgs/Image`，`bgr8`，开启 `combine_overlay: true` 时叠加所有非深度任务）
- **配置模式**：同时支持单模型 ROS 参数启动（`engine_file` / `yolo_type` / `task_type` 等）与多模型 YAML `models:` 列表并发启动。

---

## 编译说明

- **核心依赖**：C++17、CUDA（11.6+ 或 12.x）、TensorRT（8.6+ 或 10.x）、OpenCV 4；仅 `src/detect.cpp` 依赖 ROS 1（`roscpp`、`cv_bridge`、`sensor_msgs`、`image_transport`、`message_filters`），其余推理库源码可完全脱离 ROS 独立编译。
- **版本编译宏**：编译时需传入与所链接头文件一致的 `YOLO_CUDA_VERSION_MAJOR` 与 `YOLO_TENSORRT_VERSION_MAJOR` 宏（在 `src/infer.cu` 中通过 `static_assert` 校验防错配）。
- **CUDA 11.6 + GCC 11 注意事项**：请勿在 `.cu` 文件及其包含的头文件中引入 `<future>`、`<functional>`、`<algorithm>` 或 `cpm.hpp`。

---

## 实机性能测试

测试硬件：**NVIDIA GeForce RTX 4060 Laptop GPU**；测试集：14 张多分辨率图像（`500×806` ~ `1920×1080`，预热后 5 轮均值，除标注 FP32 外均为 FP16 引擎，CUDA Event 分阶段计时）：

### Batch = 1 耗时对比（ms，TensorRT 8.6.1.6 / TensorRT 10.10.0.31）

| 任务 | 模型 | 预处理 (ms) | 推理 (ms) | 后处理 (ms) | 整体耗时 (ms) | FPS |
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
| **Segment** | `yolo11n-seg` (未转置 `[1,116,8400]`) | 0.533 / 0.529 | 1.155 / 1.134 | 0.361 / 0.347 | **2.060 / 2.036** | 485.4 / 491.1 |
| **Detect** | `yolov12s` | 0.675 / 0.616 | 3.949 / 3.398 | 0.039 / 0.041 | **4.683 / 4.079** | 213.5 / 245.2 |
| **Detect** | `yolov13s` | 0.614 / 0.689 | 5.497 / 4.017 | 0.043 / 0.043 | **6.177 / 4.776** | 161.9 / 209.4 |

### ROS 1 6 路自动驾驶实测验证

已通过真实开源 **nuScenes v1.0-mini 6 路环视相机（`1600×900`）ROS 1 Bag** 验证全链路：
- TRT 8 / TRT 10 单模型 6 路环视稳定收发与 `frame_id` 完整保留；
- TRT 10 五大任务并发模式同时发布 **42 路 ROS 话题**（五大任务可视化 + `32FC1` 原始米制深度 + `combined_result_1..6` 多任务叠加输出），端到端验证通过。
