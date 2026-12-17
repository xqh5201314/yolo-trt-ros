# `yolo-trt-ros` 极简 6 文件多任务 TensorRT (TRT8 & TRT10) 高性能感知推理框架

面向自动驾驶 6 路环视与通用视觉感知场景的 **C++ / CUDA / TensorRT 8 & TensorRT 10** 统一推理框架。整个源码采用 **零子目录、极简 6 文件扁平结构**（核心推理仅需包含单个头文件 [`src/yolo.hpp`](src/yolo.hpp)），支持 **Ultralytics YOLO 五大视觉任务**、**整图 End-to-End CUDA Graph 加速**、**自动 FP16/FP32 输入 I/O 零转换融合预处理**、**同分辨率多模型共享 GPU 预处理**、**全流程 CUDA 加速前后处理**，以及完整的 **ROS 1** 多相机异步流水线节点。

---

## 核心特性

- **极简 6 文件扁平架构（零子目录）**：
  - 核心推理库与 ROS 节点全部收口为 6 个扁平文件（~6,585 行），对外仅暴露单一公开头文件 [`src/yolo.hpp`](src/yolo.hpp)（323 行，`ModelConfig` 仅 7 个字段，内置 `ITaskInfer` 同步与 3-Pass 异步流水线接口、`IGpuJpegDecoder`、3-Slot 异步零拷贝 `IGpuGridRenderer`、`preprocess_batch_gpu` 统一接口），只认标准 Ultralytics YOLO 官方格式，阅读、集成与二次开发零心智负担。
- **TensorRT 8 & TensorRT 10 双版本统一封装 + 维度脏标记缓存**：
  - 在 [`src/infer.hpp`](src/infer.hpp) / [`src/infer.cu`](src/infer.cu) 中通过编译宏自动切换 TRT 8（`enqueueV2` / Binding API）与 TRT 10（`enqueueV3` / IOTensor API），内置头文件版本 `static_assert` 强校验；CUDA 11.8+/12.x 自动编入原生 Ada `sm_89` 架构（CUDA 11.6 自动回退 `sm_86`）。
  - `InferImpl` 内置 `is_input` / `static_dims` / `run_dims` 脏标记缓存，稳态 Batch 不变时零开销跳过 `setInputShape`/`getTensorShape` 重复调用。
- **整图 End-to-End CUDA Graph 加速 & 自动回退**：
  - 在 [`src/yolo.cu`](src/yolo.cu) 的 `YoloTaskBase::run_e2e_gpu_stage` 中，将 **`[可选预处理] + TensorRT forward_direct + 后处理解码 / NMS / 关键点 / 反 Letterbox + Pinned D2H 拷贝`** 整体捕获进单张 `cudaGraphExec_t`（支持动态 Batch `1..6` 与三缓冲轮转显存指针，每模型最多缓存 8 组整图）。
  - 捕获阶段使用 `cudaStreamCaptureModeThreadLocal` 与按 `batch_size` 预热机制，单次 `cudaGraphLaunch` 即可触发整条 GPU 推理链路；若引擎含不支持捕获的动态算子，自动透明回退到 Plan-A（仅 TRT 引擎图）或标准 `enqueueV2/V3`。
- **FP16-IO / FP32-IO 自动识别与直写融合预处理**：
  - 运行时自动探测 TensorRT 引擎输入张量精度（`trt::DType::HALF` vs `FLOAT`），默认兼容所有动态 Batch `1..6` 的 `FP32-IO` 引擎与 `--inputIOFormats=fp16:chw` 构建的 `FP16-IO` 引擎，无需修改任何模型结构或业务代码。
  - 模板化 3D 核函数 `warp_affine_batch_kernel<OutT>` 将 Letterbox 仿射变换 + 双线性插值 + BGR→RGB + 归一化 + HWC→CHW 融合在单一 Kernel 中，面对 `FP16-IO` 引擎直接输出 `__half` 张量，消除 TRT 内部 `FP32→FP16` Cast 层并减半输入显存带宽（米制深度均值误差仅 `0.00 ~ 0.01 m`）。
- **同分辨率多模型共享 GPU 预处理**：
  - 提供独立公开接口 `yolo::preprocess_batch_gpu(...)` 与 `yolo::Image::from_gpu_tensor(...)`；在 [`src/detect.cpp`](src/detect.cpp) 中自动将输入 `(width, height, fp16)` 相同的并发模型聚合成 `SharedPreprocGroup`（例如 `det` / `seg` / `pose` 三模型共享 **1 次** `6×3×640×640` 预处理），在高优先级流完成后通过 `cudaEventDisableTiming` 跨流零等待分发。
- **五大视觉任务统一接口 (`ITaskInfer`)**：严格校验 YOLO 模型与任务支持矩阵（不包含分类 Cls、语义分割 Sem、YOLOv6/v7/v9 及非 YOLO 模型）：
  - **目标检测 (Detect)**：`YOLOv3`、`YOLOv5`、`YOLOv8`、`YOLOv10`、`YOLO11`、`YOLO12`、`YOLO13`、`YOLO26`
  - **实例分割 (Segment)**：`YOLOv8-Seg`、`YOLOv11-Seg`、`YOLO26-Seg`
  - **姿态估计 (Pose)**：`YOLOv8-Pose`、`YOLOv11-Pose`、`YOLO26-Pose`
  - **旋转目标框 (OBB)**：`YOLOv8-OBB`、`YOLOv11-OBB`、`YOLO26-OBB`
  - **深度估计 (Depth)**：`YOLO26-Depth`（米制单目深度）
- **全流程 CUDA 加速（[`src/yolo.cu`](src/yolo.cu)）**：
  - **6 通道并行 `nvJPEG` GPU 直接解码（三缓冲显存槽）**：通过 `yolo::create_gpu_jpeg_decoder(6, 3)` 为 6 路相机分配独立高优先级 `(nvjpegHandle, nvjpegJpegState, cudaStream)` 通道，支持 6 线程无锁并行解码直出显存 BGR8（支持非 JPEG 自动回退，亦可通过 `use_nvjpeg: false` 切换 6 线程 CPU 解码 + Copy Engine DMA 上传）。
  - **多模型共享显存输入**：通过 `yolo::Image::from_gpu(...)` 让 6 路原图仅执行 **1 次** 显存生成/上传，N 个并发模型直接复用同一份显存原图（同尺寸模型更进一步直接复用 `from_gpu_tensor(...)` 预处理张量）。
  - **输出布局自动识别**：原生未转置 `[B, C, N]` 与转置后 `[B, N, C]` 均零配置自动识别推理。
  - **Segment 双输出按张量秩自动绑定 & 单核批量掩码解码**：自动区分 3D `det` + 4D `proto`，屏蔽 TRT 8 与 TRT 10 输出绑定顺序相反的差异；使用单次 3D 核函数 `decode_batch_masks_kernel` 并发解码全部实例 ROI 掩码。
  - **GPU 并行 NMS & 单核计数清零**：内置 AABB FastNMS、无分支高斯协方差 ProbIoU 旋转 NMS，以及图内捕获友好的单核 `reset_boxarray_counts_kernel`。
  - **Depth 按需零上采样直渲染 & 单核 3D 反 Letterbox 还原**：提供 `ITaskInfer::set_depth_full_res(bool)` 动态切换——仅订阅 `/depth_grid` 时直接通过单次 3D 核 `downsample_raw_depth_and_minmax_kernel`（`110 µs`）从 `768×768` 原始深度张量去 letterbox 并下采样拼图，彻底跳过 `unletterbox_depth_batch_kernel`（免 `364 µs` 计算与 `34.56 MB` 显存写入）；当有订阅者接入 `/depth_raw` 或 `/depth_vis` 时通过 E2E CUDA Graph 自动无感切回全分辨率 `unletterbox_depth_batch_kernel`（对比 PyTorch 参考均值误差 `< 0.01 m`，`depth_host_copy = false` 懒拷贝）。
  - **Pose 关键点 D2H 拷贝收紧**：按 `min(kMaxImageBoxes, num_anchors)` 自动收紧每帧关键点 D2H 拷贝上限（`YOLO26-Pose` 从 `1024 → 300`，拷贝量 **`-70.7%`**）。
  - **异步 3-Slot 零拷贝 GPU 6 路 3×2 拼图 / Segment 掩码混合 / Depth Turbo LUT 伪彩渲染**：`yolo::create_gpu_grid_renderer()` 内置 3 组独立 GPU/Pinned 槽位与 `cudaEventBlockingSync` 事件，直接合流到单流推理流尾部异步入队并由 Stage 3 零拷贝 `cv::Mat` 包装发布（BGR→Depth Grid 间隔 `805 → 10.8 µs`，帧尾到下帧预处理间隔 `332 → 15.5 µs`，Stage 2 `gpu_vis` 降至 `0.1 ~ 0.2 ms`）。
- **单流免中间同步连续提交、自动错帧调度 & BlockingSync 极低 CPU 调度**：
  - 默认启用 **`serial_gpu_execution: true`**（单流顺序执行）与 **`cudaDeviceScheduleBlockingSync` + `cudaEventBlockingSync`** 双阻塞同步：彻底消除多流并发造成的 24 MB L2 缓存冲刷（2.5× 饱和吞吐 **`+11% ~ +25%`**），同时根除同步忙等自旋，5 模型满载下整个 ROS 节点 CPU 占用仅 **`0.43` 核**（`-91%`）。
  - `ITaskInfer` 提供 `enqueue_forwards()` / `prepare_stage2()` / `collect_forwards()` 异步 3-Pass 接口：单流一次性连续入队全部 5 个整图 E2E CUDA Graph 与异步 Grid 渲染（帧内模型间空泡 **`15.5 µs`**，整图 GPU Busy **`95.37%`**），前序模型 CPU 解包与 `Segment` 掩码排队完全重叠在后续模型 GPU 计算期间；支持按模型配置 **`infer_interval` / `infer_phase`**（对 OBB/Depth 等慢变任务可一键设 `2` 自动错帧复用缓存，无损提速 **`+49.3%`**）；亦可设 `serial_gpu_execution: false` 回切独立 `cpm::Instance`（[`src/cpm.hpp`](src/cpm.hpp)）多流并发模式。
  - 内置 CUDA Event 分阶段计时，不引入额外流同步，直接通过 `ITaskInfer::last_timing()` 获取 `preprocess_ms`、`infer_ms`、`postprocess_ms`、`total_ms`。

---

## 目录结构（极简 6 文件源码 + 性能文档）

```text
├── docs/
│   └── PERFORMANCE.md          # 完整性能优化历程与每一步量化提升报告（Stage 0 → Stage 8，含 xprobe 与 ModelOpt PTQ 实证）
├── scripts/
│   ├── quantize_modelopt_ptq.py # NVIDIA ModelOpt 显式 Q/DQ INT8 PTQ 单模型量化与 TRT10 序列化工具（支持 rosbag/目录校准）
│   └── quantize_all_yolo26.sh   # 一键批量量化推荐组合（det/seg/pose/obb ModelOpt INT8，depth 保持无损 FP16-IO）
└── src/
    ├── infer.hpp      # TensorRT 8/10 统一推理接口（含 forward_direct）、Memory<T> 增长缓存、Timer 与 CUDA Graph 控制
    ├── infer.cu       # TensorRT 8/10 实现 + set_run_dims/run_dims 脏标记缓存 + Plan-A CUDA Graph 捕获/回放
    ├── cpm.hpp        # 线程安全生产者-消费者异步合批框架（多流并发可选模式）
    ├── yolo.hpp       # 唯一公开头文件（5 任务同步/3-Pass 异步 API、FP16/FP32 探测、共享预处理、GPU 解码与 3-Slot 异步拼图接口）
    ├── yolo.cu        # 全套 CUDA 算子（6 通道 nvJPEG、FP16/FP32 融合 Letterbox、整图 E2E Graph、BlockingSync Event、NMS、Pose D2H 收紧、批量掩码、按需零上采样 Depth Grid 与 3-Slot 异步拼图/Turbo LUT）
    └── detect.cpp     # ROS 1 6 路环视主节点（BlockingSync + 三阶段三缓冲异步流水线 + 单流 3-Pass 零空泡连续提交 + 异步零拷贝 Grid + 动态 Depth 全分辨率切换 + 按模型 infer_interval/infer_phase 自动错帧调度）
```

---

## 系统架构

```mermaid
flowchart TD
    IN["ROS 1 6 路同步压缩图像 (ApproximateTime)"] --> S0["Stage 0 (回调): 零拷贝暂存最新帧，超载丢帧前置零 GPU 浪费"]
    S0 --> S1["Stage 1 (按需 1 帧预解码): 6 线程并行 nvJPEGx6 高优先级流 / CPUx6 + DMA -> 三缓冲显存槽"]
    S1 --> GRP["SharedPreprocGroup: 同尺寸同精度模型共享 1 次 3D 融合 Letterbox (直写 FP16 / FP32)"]
    GRP --> S2["Stage 2 (单流 3-Pass 零中间同步连续提交, BlockingSync): Pass1 全模型 E2E Graph 连续入队 -> Pass2 Segment Stage-B 提前排队 -> Pass3 随算随解包"]
    S2 --> E2E["E2E CUDA Graph (yolo.cu + infer.cu): [独立预处理] + TRT8/10 forward_direct + GPU 解码/NMS/3D反Letterbox + Pinned D2H (帧内空泡 0.015 ms)"]
    E2E --> GVIS["yolo.cu: GPU 3x2 区域缩略拼图 + Segment 掩码融合 + 深度 Min/Max & 常量内存 Turbo LUT"]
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

### 1. 构建动态 Batch `FP16-IO` 引擎（可选加速，完全兼容原 `FP32-IO` 引擎）

保持模型结构与动态 Batch（`1..6`）不变，在 `trtexec` 序列化时增加 `--inputIOFormats=fp16:chw` 即可让框架自动启用 `__half` 直写预处理：

```bash
trtexec --onnx=yolo26s.onnx --saveEngine=yolo26s_fp16io.engine --fp16 \
  --inputIOFormats=fp16:chw \
  --minShapes=images:1x3x640x640 --optShapes=images:6x3x640x640 --maxShapes=images:6x3x640x640
```

### 2. C++ 独立推理调用（核心库零 ROS / 零 OpenCV 依赖）

仅需包含单一头文件 [`src/yolo.hpp`](src/yolo.hpp) 并链接 `infer.cu` + `yolo.cu`：

```cpp
#include "yolo.hpp"

yolo::ModelConfig cfg;
cfg.engine_file = "yolo26n-seg_fp16io.engine";   // 同时自动兼容 FP32-IO 与 FP16-IO 引擎
cfg.version = yolo::ModelVersion::V26;
cfg.task = yolo::TaskType::Segment;
cfg.confidence_threshold = 0.25f;
cfg.nms_threshold = 0.45f;
cfg.use_cuda_graph = true;                       // 自动捕获整图 E2E CUDA Graph（支持动态 Batch）
cfg.depth_host_copy = true;                      // Depth 任务设为 false 可保留深度在显存，避免无谓 D2H

auto infer = yolo::load(cfg);
bool fp16_in = infer->input_is_fp16();           // 自动探测引擎输入精度 (FP16 / FP32)

// 1) 单模型直接传 Host BGR8；多模型并发可配合 create_gpu_jpeg_decoder(6, 3) 直接传显存原图
yolo::Image img(bgr_data, width, height);
yolo::FrameResult res = infer->forward(img, cuda_stream);
yolo::InferTiming timing = infer->last_timing(); // pre / infer / post / total (ms)
bool cg_active = infer->cuda_graph_active();     // 确认整图 E2E CUDA Graph 已捕获激活

// 2) 可选：同尺寸多模型共享 1 次预处理（例如 det / seg / pose 共享 640x640 FP16 张量）
//    yolo::preprocess_batch_gpu(gpu_imgs, shared_tensor_dev, d2i_dev, 640, 640, fp16_in, pre_stream);
//    yolo::Image pre_img = yolo::Image::from_gpu_tensor(tensor_i, orig_w, orig_h, 640, 640, fp16_in, inv_affine_i);

// 3) 可选：6 路 GPU 并行解码与 GPU 3x2 拼图/掩码/Turbo 深度着色（同样零 ROS / 零 OpenCV 依赖）
auto jpeg_dec = yolo::create_gpu_jpeg_decoder(6, 3);
auto grid_ren = yolo::create_gpu_grid_renderer();
```

### 3. ROS 1 6 路环视节点（[`src/detect.cpp`](src/detect.cpp)）

- **订阅话题**（`ApproximateTime` 6 路同步压缩图像 `sensor_msgs/CompressedImage`）：
  - `front_120/src_rgb/compressed`、`left_front/src_rgb/compressed`、`left_rear/src_rgb/compressed`
  - `rear/src_rgb/compressed`、`right_front/src_rgb/compressed`、`right_rear/src_rgb/compressed`
- **发布话题（严格按需订阅渲染 `getNumSubscribers() > 0`，无人订阅的话题零渲染开销）**：
  - `<output_topic_prefix>_{1..6}`（`sensor_msgs/Image`，`bgr8` 单任务可视化图）
  - `<depth_raw_topic_prefix>_{1..6}`（`sensor_msgs/Image`，`32FC1` 原始米制深度图）
  - `combined_result_{1..6}`（`sensor_msgs/Image`，`bgr8`，默认 `combine_overlay: true` 统一叠加 1~4 个非深度任务；单非深度任务时零拷贝复用原图消息）
  - `combined_grid` / `depth_grid`（`sensor_msgs/Image`，`bgr8`，`960×810` 6 路 3×2 拼接总览图，左侧叠加 4 任务、右侧 Turbo 伪彩深度，适配 RViz 左右分屏实时监控）
- **三阶段三缓冲异步流水线 & 单流零空泡连续提交**：
  - `Stage 1（按需 1 帧预解码，默认 6 线程并行 nvJPEGx6 / 可选 CPUx6）` ⇄ `Stage 2（同尺寸模型共享预处理组 + 默认单流 3-Pass 零中间同步连续提交 5 模型整图 E2E CUDA Graph + ~1.8 ms GPU 拼图/深度伪彩）` ⇄ `Stage 3（CPU 细框/骨架/标签绘制 + ROS 发布）`，超载丢帧前置在解码之前零 GPU 浪费；
  - 统一通过 YAML `models:` 列表配置 **1 个或多个** 并发模型（支持 `serial_gpu_execution`、`use_nvjpeg`、`use_cuda_graph`、`confidence_threshold`、`nms_threshold` 等）；内置 `[6-Cam Perf]` 分阶段耗时统计；可视化类别名与骨架通过 ROS 参数配置，源码中零硬编码标签表与本机路径。

---

## 编译说明

- **核心推理库（零 ROS / 零 OpenCV 依赖）**：仅需编译 `src/infer.cu` + `src/yolo.cu`（依赖 C++17、CUDA 11.6+/12.x 含 `libnvjpeg`、TensorRT 8.6+/10.x）。
- **GPU 架构编译**：CUDA 11.8+/12.x 推荐 `CUDA_ARCHITECTURES "86;89"`（同时原生覆盖 Ampere 与 Ada Lovelace）；CUDA 11.6 使用 `CUDA_ARCHITECTURES 86`。
- **ROS 1 节点**：编译 `src/detect.cpp` 并链接核心库、OpenCV 4 与 ROS 1（`roscpp`、`cv_bridge`、`sensor_msgs`、`image_transport`、`message_filters`）。
- **版本编译宏**：编译时需传入与所链接头文件一致的 `YOLO_CUDA_VERSION_MAJOR` 与 `YOLO_TENSORRT_VERSION_MAJOR` 宏（在 `src/infer.cu` 中通过 `static_assert` 校验防错配）。
- **CUDA 11.6 + GCC 11 注意事项**：请勿在 `.cu` 文件及其包含的头文件中引入 `<future>`、`<functional>`、`<algorithm>` 或 `cpm.hpp`。

---

## 实机性能测试

> 完整 **9 阶段优化历程（Stage 0 → Stage 8）**、每一步量化提速幅度、`xprobe` 硬件级剖析证据、**NVIDIA ModelOpt 显式 Q/DQ INT8 PTQ 实证（含 Depth 分距离段误差）**及功耗墙分析请参阅 **[`docs/PERFORMANCE.md`](docs/PERFORMANCE.md)**。

测试硬件：**NVIDIA GeForce RTX 4060 Laptop GPU（55W TDP 功耗墙，Ada `sm_89`）**；所有引擎均为 **动态 Batch (`1..6`) FP16**；CUDA Event 分阶段计时，全部 10 个核心模型（含五大任务）在 TRT 8.6.1.6 与 TRT 10.10.0.31 上均达到 **100% 比特级一致**（`depth_mae = 0.000000 m`），启用 `FP16-IO` 后对比 `FP32-IO` 深度均值误差仅 **`0.00 ~ 0.01 m`**。

### 单模型 CUDA Graph A/B 加速对比（固定 `1280×720`，Batch = 1，40 轮均值 / P95，单位：ms）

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

已通过真实开源 **nuScenes v1.0-mini 6 路环视相机（`1600×900`，原始 `11.5 Hz`）ROS 1 Bag** 验证 TRT 8.6.1.6 与 TRT 10.10.0.31 全链路（全部 6 组端到端回归测试含单模型、5 模型 `FP32-IO` / `FP16-IO` 全量 42 路全尺寸话题与 `32FC1` 原始深度全部通过）：

- **5 模型并发（Detect + Segment + Pose + OBB + Depth）× 6 路 `1600×900` 性能演进（RTX 4060 Laptop 55W，动态 Batch `1..6`）**：

| 优化阶段 / 运行模式 | 解码 / 上传 | 5 模型推理 | 可视化与拼图 | 实测吞吐 / 关键收益 |
| :--- | :---: | :---: | :---: | :---: |
| 初版（`Debug -O0` + 全话题无条件渲染） | CPU 串行 | `~75 ms` | `~220 ms` | `~2.9 fps`（`~340 ms`） |
| `Release -O3` + 按需订阅渲染 + SIMD 深度着色 | `38 + 2.5 ms` | `~72 ms` | `~52 ms` | `~6.2 fps`（**2.1×**） |
| CUDA v1（`nvJPEG` + GPU 拼图/掩码/Turbo LUT + 深度懒拷贝） | `13 + 0.0 ms` | `~62 ms` | `~3.2 ms` | `~13.0 fps`（**4.5×**，跑满原始 bag） |
| CUDA v2（`nvJPEGx6` + 三阶段三缓冲流水线，1× RViz 实机） | `3.7 ~ 4.5 ms` | `44 ~ 47 ms` | GPU `1.3 ms` + CPU `1.5 ms` | `e2e = 50.5 ms`，流水线容量 **`21 ~ 22 fps`**（`drop = 0`） |
| **CUDA v3 饱和压测（`sm_89` + 共享预处理 + 整图 E2E Graph + `FP16-IO`，`nvJPEGx6`）** | **`4.3 ~ 6.6 ms`**（满载阻塞 **-10×**） | `59.5 ~ 67.5 ms` | GPU `1.4 ~ 1.8 ms` + CPU `1.8 ~ 2.3 ms` | TRT10 峰值 `15.0 fps` / TRT8 峰值 **`16.4 fps`**（持续 `14.3 ~ 14.6 fps`） |
| **CUDA v3 饱和压测（5 流并发 + `sm_89` + 共享预处理 + E2E Graph + `FP16-IO`，`CPUx6+DMA`）** | `5.3 ~ 10.4 ms` | `57.4 ~ 59.2 ms` | GPU `1.2 ~ 2.0 ms` + CPU `1.8 ~ 2.4 ms` | TRT10 持续 `15.58` / TRT8 `14.94 fps`（峰值容量 `16.9~17.0 fps`） |
| **CUDA v4 饱和压测（`BlockingSync` + 单流去 L2 冲刷 + `set_run_dims` 缓存 + 3-Pass 零中间同步）** | **`nvJPEGx6` `4.5 ~ 6.8 ms`**（CPU 仅 **`0.43` 核**） | **`50.3 ~ 52.5 ms`**（模型间空泡 **`0.015 ms`**） | GPU `1.4 ~ 2.3 ms` + CPU `1.7 ~ 2.9 ms` | TRT10 最高 **`17.99 fps`** / TRT8 最高 **`18.15 fps`**（稳态 **`18.5 ~ 19.6 fps`**，容量 **`20.3 ~ 20.5 fps`**，GPU Busy **`95.37%`**） |
| **CUDA v4 全量 42 路全尺寸 ROS 话题并发（1× bag，`nvJPEGx6` + 单流零空泡）** | `nvJPEGx6` | 5 模型整图 E2E Graph | 全 42 路含 6 路 `32FC1` 深度 | **TRT10 `9.2 ~ 9.3 fps`**（`depth_raw 8.9 fps`）；**TRT8 `9.2 ~ 9.4 fps`**（`depth_raw 8.1 fps`），较 v3 再提 **`+11% ~ +14%`** |
| **CUDA v5 帧尾零空泡 + 按需直渲染 + 自动错帧（Stage 7，全套 TRT10/TRT8 验证通过）** | `nvJPEGx6`（事件保护零拷贝） | 省去 `unletterbox_depth`（`43→0` 发射）；Pose D2H `-70.7%` | **Stage 2 `gpu_vis` `0.1 ~ 0.2 ms`（`-92%`）**；免 `2×2.33 MB` CPU 拷贝 | Grid 间空泡 **`805 → 10.8 µs`（`-98.7%`）**、帧间空泡 **`332 → 15.5 µs`（`-95.3%`）**；可选 `OBB/Depth` `infer_interval=2` 无损错帧再提 **`+49.3%`** |
| **ModelOpt 显式 Q/DQ INT8 混合部署（Stage 8：`det/seg/pose/obb` INT8 + `depth` 无损 `FP16-IO`，55W 满血）** | `nvJPEGx6` `5.1 ~ 6.7 ms` | **`48.8 ~ 55.0 ms`**（全 5 INT8 **`43.9 ~ 49.3 ms`**） | `gpu_vis 0.1 ~ 0.2 ms` | 55W 持续 **`18.68 fps`**（峰值 **`19.5`** / 容量 **`20.4 fps`**，错帧 **`25.97 fps`**）；全 5 INT8 首破 **`20.13 fps`**（错帧 **`27.24 fps`** / 峰值 **`29.4`**）；**`depth_raw` 0.00 m 零误差** |

> **当前推荐混合部署说明**：主配置 [`config/multi_task.yaml`](config/multi_task.yaml) 已切换为 **“前 4 模型（`det/seg/pose/obb`）NVIDIA ModelOpt 显式 Q/DQ INT8 + `depth` 保留无损 `FP16-IO`”**（可通过 [`scripts/quantize_all_yolo26.sh`](scripts/quantize_all_yolo26.sh) 基于任意 `.bag` 图像一键复现）；55W 满血全帧率持续 **`18.68 fps`**（容量 **`20.4 fps`**），在 YAML 中为 `obb`/`depth` 设 `infer_interval: 2` 可直接跃升至 **`25.97 fps`**（峰值 **`27.1 fps`**，且 `depth_raw` 单帧仍 100% 无损）。
