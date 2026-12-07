# `yolo-trt-ros` 极简 6 文件多任务 TensorRT (TRT8 & TRT10) 高性能感知推理框架

面向自动驾驶 6 路环视与通用视觉感知场景的 **C++ / CUDA / TensorRT 8 & TensorRT 10** 统一推理框架。整个源码采用 **零子目录、极简 6 文件扁平结构**（核心推理仅需包含单个头文件 [`src/yolo.hpp`](src/yolo.hpp)），支持 **Ultralytics YOLO 五大视觉任务**、**Plan-A CUDA Graph 推理加速**、**全流程 CUDA 加速前后处理**、**多模型并发共享显存上传**，以及完整的 **ROS 1** 多相机同步推理节点。

---

## 核心特性

- **极简 6 文件扁平架构（零子目录）**：
  - 核心推理库与 ROS 节点全部收口为 6 个扁平文件（~5,000 行），对外仅暴露单一公开头文件 [`src/yolo.hpp`](src/yolo.hpp)（200 行，`ModelConfig` 仅 7 个字段，内置 `ITaskInfer` / `IGpuJpegDecoder` / `IGpuGridRenderer` 统一接口），只认标准 Ultralytics YOLO 官方格式，阅读、集成与二次开发零心智负担。
- **TensorRT 8 & TensorRT 10 双版本统一封装**：
  - 在 [`src/infer.hpp`](src/infer.hpp) / [`src/infer.cu`](src/infer.cu) 中通过编译宏自动切换 TRT 8（`enqueueV2` / Binding API）与 TRT 10（`enqueueV3` / IOTensor API），并内置头文件版本 `static_assert` 强校验。
- **Plan-A CUDA Graph 加速与自动回退**：
  - 针对固定相机分辨率 / 固定批大小场景，在 [`src/infer.cu`](src/infer.cu) 中原生支持 CUDA Graph 捕获与回放（`ModelConfig::use_cuda_graph = true`）。
  - 使用私有非阻塞捕获流 + `cudaStreamCaptureModeThreadLocal`，按 `(input_dims, bindings)` 缓存最多 8 组 `cudaGraphExec_t`（自动兼容 Batch=1 与 Batch=6 混跑），遇不支持动态算子自动透明回退到标准 `enqueueV2/V3`。
- **五大视觉任务统一接口 (`ITaskInfer`)**：严格校验 YOLO 模型与任务支持矩阵（不包含分类 Cls、语义分割 Sem、YOLOv6/v7/v9 及非 YOLO 模型）：
  - **目标检测 (Detect)**：`YOLOv3`、`YOLOv5`、`YOLOv8`、`YOLOv10`、`YOLO11`、`YOLO12`、`YOLO13`、`YOLO26`
  - **实例分割 (Segment)**：`YOLOv8-Seg`、`YOLOv11-Seg`、`YOLO26-Seg`
  - **姿态估计 (Pose)**：`YOLOv8-Pose`、`YOLOv11-Pose`、`YOLO26-Pose`
  - **旋转目标框 (OBB)**：`YOLOv8-OBB`、`YOLOv11-OBB`、`YOLO26-OBB`
  - **深度估计 (Depth)**：`YOLO26-Depth`（米制单目深度）
- **全流程 CUDA 加速（[`src/yolo.cu`](src/yolo.cu)）**：
  - **6 通道并行 `nvJPEG` GPU 直接解码（三缓冲显存槽）**：通过 `yolo::create_gpu_jpeg_decoder(6, 3)` 为 6 路相机分配独立高优先级 `(nvjpegHandle, nvjpegJpegState, cudaStream)` 通道，支持 6 线程无锁并行解码直出显存 BGR8（支持非 JPEG 自动回退，亦可通过 `use_nvjpeg: false` 切换 6 线程 CPU 解码 + Copy Engine DMA 上传）。
  - **单核融合预处理 & 仿射矩阵缓存**：Letterbox 仿射变换 + 双线性插值 + BGR→RGB + 归一化 + HWC→CHW 融合在单一 GPU Kernel 内完成，固定分辨率下自动跳过冗余仿射矩阵 H2D 拷贝。
  - **多模型共享显存输入**：通过 `yolo::Image::from_gpu(...)` 让 6 路原图仅执行 **1 次** 显存生成/上传，N 个并发模型直接复用同一份显存原图。
  - **输出布局自动识别**：原生未转置 `[B, C, N]` 与转置后 `[B, N, C]` 均零配置自动识别推理。
  - **Segment 双输出按张量秩自动绑定 & 单核批量掩码解码**：自动区分 3D `det` + 4D `proto`，屏蔽 TRT 8 与 TRT 10 输出绑定顺序相反的差异；使用单次 3D 核函数 `decode_batch_masks_kernel` 并发解码全部实例 ROI 掩码。
  - **GPU 并行 NMS**：内置 AABB FastNMS 与无分支高斯协方差 ProbIoU 旋转 NMS。
  - **Depth GPU 双线性反 Letterbox 还原 & 懒拷贝**：裁除灰边并无畸变还原原始分辨率米制深度图（对比 PyTorch 参考均值误差 `< 0.01 m`）；支持 `ModelConfig::depth_host_copy = false` 将原始深度保留在显存，仅当订阅 `depth_raw` 时懒拷贝到 CPU。
  - **GPU 6 路 3×2 拼图 / Segment 掩码混合 / Depth Turbo LUT 伪彩渲染**：通过 `yolo::create_gpu_grid_renderer()` 直接在 GPU 完成 6 路区域缩略拼图、Segment 掩码融合、每路深度 Min/Max 归一化与常量内存 Turbo LUT 着色，仅回传紧凑拼图（`960×810`）给 CPU 绘制细框/骨架/标签。
- **多模型并发调度 & 分阶段计时**：
  - 每个模型槽位绑定独立线程安全的 `cpm::Instance`（[`src/cpm.hpp`](src/cpm.hpp)）与独立非阻塞 `cudaStream_t`。
  - 内置 4 点 CUDA Event 分阶段计时，不引入额外流同步，直接通过 `ITaskInfer::last_timing()` 获取 `preprocess_ms`、`infer_ms`、`postprocess_ms`、`total_ms`。

---

## 目录结构（极简 6 文件）

```text
src/
├── infer.hpp      # TensorRT 8/10 统一推理接口、Memory<T> 增长缓存、Timer 与 CUDA Graph 控制
├── infer.cu       # TensorRT 8/10 实现 + Plan-A CUDA Graph 捕获/缓存/回放与自动回退
├── cpm.hpp        # 线程安全生产者-消费者异步合批框架
├── yolo.hpp       # 唯一公开头文件（5 任务统一类型/API、严格支持矩阵、GPU 解码与拼图接口）
├── yolo.cu        # 全套 CUDA 算子实现（6 通道 nvJPEG、融合 Letterbox、NMS、批量掩码、GPU 拼图/Turbo LUT）
└── detect.cpp     # ROS 1 6 路环视主节点（三阶段三缓冲异步流水线 + 多模型 YAML 并发 + 按需可视化）
```

---

## 系统架构

```mermaid
flowchart TD
    IN["ROS 1 6 路同步压缩图像 (ApproximateTime)"] --> S0["Stage 0 (回调): 零拷贝暂存最新帧，超载丢帧前置零 GPU 浪费"]
    S0 --> S1["Stage 1 (按需 1 帧预解码): 6 线程并行 nvJPEGx6 高优先级流 / CPUx6 + DMA -> 三缓冲显存槽"]
    S1 --> S2["Stage 2 (多模型并发推理): N 个独立 cpm::Instance + 非阻塞 cudaStream_t"]
    S2 --> PRE["yolo.cu: 单核融合 Letterbox + 固定分辨率仿射 H2D 缓存"]
    PRE --> TRT["infer.cu: TRT 8 (enqueueV2) / TRT 10 (enqueueV3) + Plan-A CUDA Graph"]
    TRT --> POST["yolo.cu: CUDA 解码 + FastNMS / ProbIoU NMS / 单核批量 ROI Mask / Unletterbox Depth"]
    POST --> GVIS["yolo.cu: GPU 3x2 区域缩略拼图 + Segment 掩码融合 + 深度 Min/Max & 常量内存 Turbo LUT"]
    GVIS --> S3["Stage 3 (独立 CPU 发布线程): 细框 / 骨架 / 文字标签绘制 + 按需 ROS 发布 (combined_grid / depth_grid / 单路话题)"]
```

---

## 模型 × 任务支持矩阵

| 任务 (`TaskType`) | 支持的 YOLO 模型 | 解码模式 | 引擎输出结构 |
| :--- | :--- | :--- | :--- |
| **目标检测 (Detect)** | `YOLOv3`, `YOLOv5`, `YOLOv8`, `YOLOv10`, `YOLO11`, `YOLO12`, `YOLO13`, `YOLO26` | `V5` / `V8` / `V26` | 1 个张量（`[B, N, C]` 或 `[B, C, N]`；E2E 为 `[B, 300, 6]`） |
| **实例分割 (Segment)** | `YOLOv8-Seg`, `YOLOv11-Seg`, `YOLO26-Seg` | `V8` / `V26` | 2 个张量（3D `det` + 4D `proto`，绑定顺序无关） |
| **姿态估计 (Pose)** | `YOLOv8-Pose`, `YOLOv11-Pose`, `YOLO26-Pose` | `V8` / `V26` | 1 个张量（`[B, N, 4+nc+3K]` 或 E2E `[B, 300, 57]`） |
| **旋转框 (OBB)** | `YOLOv8-OBB`, `YOLOv11-OBB`, `YOLO26-OBB` | `V8` / `V26` | 1 个张量（`[B, N, 4+nc+1]` 或 E2E `[B, 300, 7]`） |
| **深度估计 (Depth)** | `YOLO26-Depth` | `Dense` | 1 个张量（`[B, 1, H, W]`，单位：米） |

> 不在矩阵内的模型与任务组合（如分类、语义分割、v6/v7/v9 等）会在 `yolo::load()` 时直接报错拦截。

---

## 快速使用

### 1. C++ 独立推理调用（核心库零 ROS / 零 OpenCV 依赖）

仅需包含单一头文件 [`src/yolo.hpp`](src/yolo.hpp) 并链接 `infer.cu` + `yolo.cu`：

```cpp
#include "yolo.hpp"

yolo::ModelConfig cfg;
cfg.engine_file = "yolo26n-seg.engine";
cfg.version = yolo::ModelVersion::V26;
cfg.task = yolo::TaskType::Segment;
cfg.confidence_threshold = 0.25f;
cfg.nms_threshold = 0.45f;
cfg.use_cuda_graph = true;              // 固定分辨率场景推荐开启 Plan-A CUDA Graph
cfg.depth_host_copy = true;             // Depth 任务设为 false 可保留深度在显存，避免无谓 D2H

auto infer = yolo::load(cfg);

// 1) 单模型直接传 Host BGR8；多模型并发可配合 create_gpu_jpeg_decoder(6, 3) 直接传显存指针
yolo::Image img(bgr_data, width, height);
yolo::FrameResult res = infer->forward(img, cuda_stream);
yolo::InferTiming timing = infer->last_timing();     // pre / infer / post / total (ms)
bool cg_active = infer->cuda_graph_active();         // 确认 CUDA Graph 已捕获激活

// 2) 可选：6 路 GPU 并行解码与 GPU 3x2 拼图/掩码/Turbo 深度着色（同样零 ROS / 零 OpenCV 依赖）
auto jpeg_dec = yolo::create_gpu_jpeg_decoder(6, 3);
auto grid_ren = yolo::create_gpu_grid_renderer();
```

### 2. ROS 1 6 路环视节点（[`src/detect.cpp`](src/detect.cpp)）

- **订阅话题**（`ApproximateTime` 6 路同步压缩图像 `sensor_msgs/CompressedImage`）：
  - `front_120/src_rgb/compressed`、`left_front/src_rgb/compressed`、`left_rear/src_rgb/compressed`
  - `rear/src_rgb/compressed`、`right_front/src_rgb/compressed`、`right_rear/src_rgb/compressed`
- **发布话题（严格按需订阅渲染 `getNumSubscribers() > 0`，无人订阅的话题零渲染开销）**：
  - `<output_topic_prefix>_{1..6}`（`sensor_msgs/Image`，`bgr8` 单任务可视化图）
  - `<depth_raw_topic_prefix>_{1..6}`（`sensor_msgs/Image`，`32FC1` 原始米制深度图）
  - `combined_result_{1..6}`（`sensor_msgs/Image`，`bgr8`，默认 `combine_overlay: true` 统一叠加 1~4 个非深度任务；单非深度任务时零拷贝复用原图消息）
  - `combined_grid` / `depth_grid`（`sensor_msgs/Image`，`bgr8`，`960×810` 6 路 3×2 拼接总览图，左侧叠加 4 任务、右侧 Turbo 伪彩深度，适配 RViz 左右分屏实时监控）
- **三阶段三缓冲异步流水线 & 配置模式**：
  - `Stage 1（按需 1 帧预解码，6 线程并行 nvJPEGx6 / CPUx6）` ⇄ `Stage 2（5 模型独立流并发推理 + ~1.2ms GPU 拼图/深度伪彩）` ⇄ `Stage 3（CPU 细框/骨架/标签绘制 + ROS 发布）`，超载丢帧前置在解码之前零 GPU 浪费；
  - 统一通过 YAML `models:` 列表配置 **1 个或多个** 并发模型（支持 `use_nvjpeg`、`use_cuda_graph`、`confidence_threshold`、`nms_threshold` 等）；内置 `[6-Cam Perf]` 分阶段耗时统计；可视化类别名与骨架通过 ROS 参数配置，源码中零硬编码标签表与本机路径。

---

## 编译说明

- **核心推理库（零 ROS / 零 OpenCV 依赖）**：仅需编译 `src/infer.cu` + `src/yolo.cu`（依赖 C++17、CUDA 11.6+/12.x 含 `libnvjpeg`、TensorRT 8.6+/10.x）。
- **ROS 1 节点**：编译 `src/detect.cpp` 并链接核心库、OpenCV 4 与 ROS 1（`roscpp`、`cv_bridge`、`sensor_msgs`、`image_transport`、`message_filters`）。
- **版本编译宏**：编译时需传入与所链接头文件一致的 `YOLO_CUDA_VERSION_MAJOR` 与 `YOLO_TENSORRT_VERSION_MAJOR` 宏（在 `src/infer.cu` 中通过 `static_assert` 校验防错配）。
- **CUDA 11.6 + GCC 11 注意事项**：请勿在 `.cu` 文件及其包含的头文件中引入 `<future>`、`<functional>`、`<algorithm>` 或 `cpm.hpp`。

---

## 实机性能测试

测试硬件：**NVIDIA GeForce RTX 4060 Laptop GPU**；所有引擎均为 **FP16**；CUDA Event 分阶段计时，实测全部 10 个核心模型（含五大任务）在 TRT 8.6.1.6 与 TRT 10.10.0.31 上均达到 **100% 比特级一致**（`depth_mae = 0.000000 m`）。

### Plan-A CUDA Graph A/B 加速对比（固定 `1280×720`，Batch = 1，40 轮均值 / P95，单位：ms）

| 任务 | 模型 (FP16) | TRT10 推理 OFF → ON (P95) | TRT10 加速 | TRT8 推理 OFF → ON (P95) | TRT8 加速 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Detect** | `yolo26s` | `2.854 → 1.897` (`3.859 → 1.953`) | **-33.5%** | `3.394 → 1.925` (`4.059 → 1.973`) | **-43.3%** |
| **Segment** | `yolo26n-seg` | `1.367 → 1.200` (`1.433 → 1.254`) | **-12.2%** | `1.430 → 1.271` (`1.474 → 1.310`) | **-11.1%** |
| **Pose** | `yolo26n-pose` | `1.278 → 1.120` (`1.322 → 1.165`) | **-12.4%** | `1.329 → 1.159` (`1.372 → 1.199`) | **-12.8%** |
| **OBB** | `yolo26n-obb` (`1024`) | `1.912 → 1.818` (`2.010 → 1.902`) | **-4.9%** | `1.927 → 1.790` (`2.012 → 1.870`) | **-7.1%** |
| **Depth** | `yolo26n-depth` (`768`) | `2.127 → 1.889` (`3.346 → 1.959`) | **-11.2%** | `2.097 → 1.884` (`3.236 → 1.978`) | **-10.2%** |
| **Detect** | `yolov8n` | `1.064 → 0.966` (`1.103 → 1.014`) | **-9.2%** | `1.062 → 0.962` (`1.110 → 1.011`) | **-9.4%** |
| **Detect** | `yolov10s` (E2E) | `1.927 → 1.816` (`2.000 → 1.870`) | **-5.8%** | `1.944 → 1.841` (`2.013 → 1.904`) | **-5.3%** |
| **Detect** | `yolo11n` | `1.179 → 1.032` (`1.224 → 1.074`) | **-12.5%** | `1.195 → 1.054` (`1.238 → 1.096`) | **-11.8%** |
| **Detect** | `yolov12s` | `3.914 → 3.573` (`5.062 → 4.612`) | **-8.7%** | `4.216 → 4.065` (`4.865 → 4.655`) | **-3.6%** |
| **Detect** | `yolov13s` | `4.165 → 4.040` (`4.861 → 4.449`) | **-3.0%** | `5.635 → 5.098` (`6.299 → 6.118`) | **-9.5%** |

### ROS 1 6 路自动驾驶实测验证（nuScenes v1.0-mini，6 × `1600×900`）

已通过真实开源 **nuScenes v1.0-mini 6 路环视相机（`1600×900`，原始 `11.5 Hz`）ROS 1 Bag** 验证 TRT 8.6.1.6 与 TRT 10.10.0.31 全链路：
- TRT 8 / TRT 10 单模型与 5 模型并发全量 **42 路全尺寸 ROS 话题**（含 `32FC1` 原始米制深度懒拷贝）端到端回归全部通过，`depth_raw` 均值误差 `0.00 m`；全 42 路并发发布帧率亦由初版 `2.9 fps` 提升至 **`8.2 fps`**。
- **5 模型并发（Detect + Segment + Pose + OBB + Depth）× 6 路 `1600×900` 性能演进（RTX 4060 Laptop 55W）**：

| 优化阶段 / 运行模式 | 解码 / 上传 | 5 模型推理 | 可视化与拼图 | 实测帧率 / 端到端延迟 |
| :--- | :---: | :---: | :---: | :---: |
| 初版（`Debug -O0` + 全话题无条件渲染） | CPU 串行 | `~75 ms` | `~220 ms` | `~2.9 fps`（`~340 ms`） |
| `Release -O3` + 按需订阅渲染 + SIMD 深度着色 | `38 + 2.5 ms` | `~72 ms` | `~52 ms` | `~6.2 fps`（**2.1×**） |
| CUDA v1（`nvJPEG` + GPU 拼图/掩码/Turbo LUT + 深度懒拷贝） | `13 + 0.0 ms` | `~62 ms` | `~3.2 ms` | `~13.0 fps`（**4.5×**，跑满原始 bag） |
| **本轮 1× 实机 RViz（`nvJPEGx6` + 三阶段三缓冲流水线）** | **`3.7 ~ 4.5 ms`** | **`44 ~ 47 ms`** | GPU `1.3 ms` + CPU `1.5 ms` | **`e2e = 50.5 ms`，流水线容量 `21 ~ 22 fps`（`drop = 0`）** |
| **本轮 `2.5x` 饱和压测（`use_nvjpeg: true`，`nvJPEGx6`）** | 重叠隐藏 | `59 ~ 65 ms` | GPU `1.2 ms` + CPU `1.8 ms` | TRT10 峰值 **`15.8 fps`** / TRT8 峰值 **`16.0 fps`**（持续 `14.7 ~ 15.1 fps`） |
| **本轮 `2.5x` 饱和压测（`use_nvjpeg: false`，`CPUx6 + DMA`）** | `6.5 ~ 10 ms`（零 GPU 抢占） | `56 ~ 63 ms` | GPU `1.2 ms` + CPU `1.7 ms` | TRT10 峰值 **`16.0 fps`** / TRT8 峰值 **`16.1 fps`**（持续 `15.2 ~ 15.4 fps`，容量 `17.5 fps`） |
