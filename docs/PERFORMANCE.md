# `yolo-trt-ros` 性能优化全过程与量化提升报告

本文档系统记录 `yolo-trt-ros` 从初版基线（**`~2.9 fps` / `~340 ms`**）演进至全流程 CUDA 加速 + 三阶段异步流水线 + 整图 E2E CUDA Graph + FP16-IO 共享预处理 + **`xprobe` 驱动的单流零中间同步连续提交与 BlockingSync 低占用调度** + **Stage 7 帧尾零空泡与自动错帧** + **Stage 8 NVIDIA Model-Optimizer (ModelOpt) 显式 Q/DQ INT8 PTQ 混合部署（前 4 模型 ModelOpt INT8 + Depth 保留无损 FP16-IO）**的完整优化历程，逐阶段给出**瓶颈定位、代码改造、单步提升幅度、累计加速比**以及**精度回归验证结果**。

---

## 1. 测试平台与统一基准口径

| 项目 | 配置与测试口径 |
| :--- | :--- |
| **测试硬件** | NVIDIA GeForce RTX 4060 Laptop GPU（Ada Lovelace `sm_89`，24 SMs，24 MB L2，128-bit GDDR6，**55W TDP 功耗墙**，8 GiB VRAM） |
| **双版本工具链** | **TRT8**：CUDA 11.6 + TensorRT 8.6.1.6；**TRT10**：CUDA 12.8 + TensorRT 10.10.0.31 |
| **剖析工具** | **`xprobe` v0.7.3**（CUPTI 逐核/整图回放/流内时间线 + 999 Hz Native CPU Callchain + NVML Triage） |
| **核心测试负载** | 开源 **nuScenes v1.0-mini 6 路环视相机**（`6 × 1600×900` JPEG，原始帧率 `11.5 Hz`），**5 个动态 Batch (`1..6`) 模型同时运行**：`yolo26s (Detect, 640)` + `yolo26n-seg (Segment, 640)` + `yolo26n-pose (Pose, 640)` + `yolo26n-obb (OBB, 1024)` + `yolo26n-depth (Depth, 768)` |
| **测试模式 A（1× 实机流）** | 1.0× 实时回放 + RViz 双屏订阅 `/combined_grid` 与 `/depth_grid`，衡量真实部署端到端延迟 `e2e`、零丢帧能力 `drop` 与流水线理论容量 `pipe_cap` |
| **测试模式 B（2.5× 饱和压测）** | `rosbag play -r 2.5 -l`（输入 `~28.8 Hz`），持续顶满 GPU 55W 功耗墙，衡量极限持续帧率 `sustained_fps`、稳态推理耗时、GPU Busy/Idle 与稳态窗口峰值帧率 |
| **测试模式 C（全量 42 路 E2E）** | 同时订阅全部 **42 路 `1600×900` 全尺寸话题**（含 6 路 `32FC1` 原始米制深度 `depth_raw_{1..6}`），检验懒拷贝路径、满话题极限帧率与深度数值精度 |

---

## 2. 全局优化演进总览（每一步提升多少）

### 2.1 九阶段端到端性能演进总表（5 模型 × 6 路 `1600×900`）

| 优化阶段 | 核心优化动作 | 对应阶段 | 解码 + 上传 (`decode/upload`) | 5 模型推理 (`infer`) | 渲染与发布 (`vis_pub`) | 实测帧率 / 关键延迟 | 单步提升 | 相对初版累计 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 0（初版基线）** | `Debug (-O0)` + 全 42 路无条件 CPU 渲染 + 串行 CPU 解码 + `yolo26s` FP32 | `2111d15` | CPU 串行 (`~45 ms`) | `~75 ms`（FP16 化后基准） | `~220 ms`（`~180 MB/帧` CPU 拷贝） | `~340 ms/帧`（**`~2.9 fps`**） | — | `1.0×` |
| **Stage 1（推理引擎基座）** | `yolo26s` FP32→FP16 + **Plan-A CUDA Graph**（单引擎图捕获）+ 原生 `[B,C,N]` 免转置 | `88f560e` | — | 单模型 Batch=1 降 **`3.0%~43.3%`**；`yolo26s` 降 **`60%`** | — | `yolo26s` B1 `4.783 → 1.897 ms`（P95 抖动 **`-50%`**） | 单模型推理 **`+4% ~ +152%`** | 推理引擎基座就绪 |
| **Stage 2（CPU 侧减负）** | 切换 **`Release (-O3)`** + **按需订阅渲染**（`getNumSubscribers()>0`）+ **SIMD 深度着色** + 3×2 网格话题 | `417b103` | `36 ~ 39 ms` + `2.5 ms` | `69 ~ 74 ms` | `49 ~ 53 ms`（**`-77%`**） | `~160 ms/帧`（**`6.0 ~ 6.3 fps`**） | 吞吐 **`+114%`（2.1×）**；耗时 **`-53%`** | **`2.1×`** |
| **Stage 3（CUDA v1 全链路 GPU 化）** | **`nvJPEG` 6 路批量 GPU 解码** + **GPU 3×2 拼图 / Segment 掩码混合 / 常量内存 Turbo LUT** + **深度懒拷贝**（免 `34.5 MB` D2H） | `44f9776` | **`11.7 ~ 14.0 ms`** + **`0.0 ms`** | `57.3 ~ 65.9 ms`（**`-13%`**） | **`2.5 ~ 3.8 ms`**（**`-94%` / 16×**） | `~76 ms/帧`（**`12.4 ~ 13.7 fps`**，首破 11.5 Hz 满帧） | 吞吐 **`+110%`（2.1×）**；耗时 **`-52%`** | **`4.5×`** |
| **Stage 4（CUDA v2 并发流水线重构）** | **6 通道独立 `nvJPEGx6`** + **三阶段三缓冲异步流水线**（超载前置丢帧）+ **单核 3D 批量掩码** + **仿射 H2D 缓存** + `use_nvjpeg` 开关 | `b662991` | **1× 实机 `3.7 ~ 4.5 ms`**（**`-68%`**） | 1× 实机 `44 ~ 47 ms`；2.5× 压测 `56 ~ 65 ms` | GPU `1.2~1.3 ms` + CPU `1.5~1.8 ms` | **1× 实机 `e2e = 50.5 ms` / 容量 `21~22 fps` (`drop=0`)**；2.5× 持续 `15.2~15.4 fps`；42 路 `7.3~7.7 fps` | 1× `e2e` **`-34%`** / 容量 **`+65%`**；42 路 **`+65%`** | 1× 容量 **`7.4×`**；饱和 **`5.3×`** |
| **Stage 5（CUDA v3 中等收益深度优化）** | **原生 `sm_89` 编译** + **`FP16-IO` 自动直写 `__half` 融合预处理** + **3 模型共享预处理组** + **整图 E2E CUDA Graph**（动态 Batch `1..6`） | `04c5c71` | **饱和 `nvJPEGx6` `4.3 ~ 6.6 ms`**（满载阻塞 **`-90%` / 10×**） | `CPUx6+DMA` 稳态 **`57.4 ~ 59.2 ms`**（比 FP32-IO 快 **`~6 ms`**） | GPU `1.2~1.8 ms` + CPU `1.8~2.4 ms` | 2.5× 容量 **`16.9~17.0 fps`**（持续 `14.4~15.6 fps`）；**全 42 路 `7.8~8.4 fps`**（TRT10）/`7.7~8.3 fps`（TRT8） | 满载解码阻塞 **`-90%`**；稳态推理 **`-10%`**；42 路 **`+9%~+11%`** | 饱和 **`5.4×`**；42 路 **`2.9×`** |
| **Stage 6（CUDA v4 `xprobe` 深度剖析 + 单流零空泡调度）** | **`BlockingSync`（设备+事件双阻塞）** + **单流顺序执行（`serial_gpu_execution: true` 消 L2 冲刷）** + **`set_run_dims` 脏标记缓存** + **单流 3-Pass 零中间同步连续提交** | `43de860` | **`nvJPEGx6` `4.5 ~ 6.8 ms`**（默认开启，进程总 CPU 仅 **`0.43` 核**） | 5 模型整图 GPU 耗时 **`50.3 ~ 52.5 ms`**（模型间空泡 **`0.015 ms`**） | GPU `1.4~2.3 ms` + CPU `1.7~2.9 ms` | 2.5× 持续最高 **`17.99` (TRT10) / `18.15 fps` (TRT8)**（稳态窗口 **`18.5~19.6 fps`**，容量 **`20.3~20.5 fps`**）；**全 42 路 `9.2~9.4 fps`**；**GPU Busy `95.37%`** | **CPU `-91%`**；2.5× 饱和 **`+11%~+25%`**；模型间空泡 **`-97%`**；GPU Idle **`-35%`**；42 路 **`+11%~+14%`** | 饱和 **`6.2×`**；42 路 **`3.2×`** |
| **Stage 7（CUDA v5 帧尾零空泡 + 按需直渲染 + 错帧调度）** | **异步 3-Slot 零拷贝 Grid** + **Depth Grid 零上采样直渲染**（动态切全分辨率）+ **Pose D2H 收紧 `-70.7%`** + **按模型 `infer_interval`/`infer_phase` 自动错帧** | `b6bbea7` | `nvJPEGx6`（事件保护三缓冲零拷贝） | 省去 `unletterbox_depth`（`43→0` 发射 / `34.56 MB` 显存写）；Pose D2H `-70.7%` | **Stage 2 `gpu_vis` `2.2~2.8 ms → 0.1~0.2 ms`（`-92%`）**；免 `2×2.33 MB` CPU 拷贝 | Grid 间空泡 **`805→10.8 µs`（`-98.7%`）**；帧间空泡 **`332→15.5 µs`（`-95.3%`）**；同 30W 下错帧 **`+49.3%`**（全无损） | `gpu_vis` **`-92%`**；帧尾空泡 **`-95%~-99%`**；`runqueue` **`-61%`** | 全链路空泡压至 **`~15 µs`** |
| **Stage 8（ModelOpt 显式 Q/DQ INT8 PTQ 混合部署）** | 基于 `NVIDIA/Model-Optimizer` + rosbag 真实图像校准，对 `det/seg/pose/obb` 实施**显式 Q/DQ INT8 + 外科敏感层排除**，**`depth` 保留无损 `FP16-IO`** | 本地已验证 | `nvJPEGx6` `4.0 ~ 6.7 ms` | 55W 满血推荐混合 **`48.8 ~ 55.0 ms`**（全 5 INT8 **`43.9 ~ 49.3 ms`**） | `gpu_vis 0.1~0.2 ms` | **55W 满血实测**：推荐混合全帧率 **`18.68 fps`**（峰值 **`19.5`** / 容量 **`20.4 fps`**）、错帧 **`25.97 fps`**（峰值 **`27.1`**）；全 5 INT8 全帧率首破 **`20.13 fps`**（峰值 **`22.2`**）、错帧 **`27.24 fps`**（峰值 **`29.4`**） | 55W 全帧率 **`+13.9% ~ +22.7%`**；错帧 **`+58.4% ~ +66.1%`**；**`depth_raw` 0.00 m 零误差** | 全帧率 **`6.4× ~ 6.9×`**；错帧 **`9.0× ~ 9.4×`** |

### 2.2 端到端吞吐与全量 42 路并发演进图

```mermaid
xychart-beta
    title "2.5x 饱和压测 5 模型 x 6 路持续吞吐演进 (FPS，越高越好)"
    x-axis ["Stage 0 基线", "Stage 2 Release", "Stage 3 CUDA v1", "Stage 4 CUDA v2", "Stage 5 CUDA v3", "Stage 6 单流+零空泡"]
    y-axis "饱和持续吞吐 (FPS)" 0 --> 20
    bar [2.9, 6.2, 13.0, 15.2, 15.6, 18.0]
    line [2.9, 6.2, 13.0, 15.2, 15.6, 18.0]
```

```mermaid
xychart-beta
    title "全量 42 路全尺寸 ROS 话题并发实测吞吐演进 (FPS，越高越好)"
    x-axis ["Stage 0 基线", "Stage 3 CUDA v1", "Stage 4 CUDA v2", "Stage 5 FP16-IO", "Stage 6 单流+零空泡"]
    y-axis "42 路并发帧率 (FPS)" 0 --> 10.5
    bar [2.9, 4.5, 7.5, 8.4, 9.4]
    line [2.9, 4.5, 7.5, 8.4, 9.4]
```

---

## 3. 各阶段优化详述与实测收益

### Stage 1：推理引擎基座 — FP16 化、Plan-A CUDA Graph 与免转置布局（`88f560e`）

- **核心瓶颈**：
  1. 原有 `yolo26s` 为 FP32 引擎，Batch=1 推理 `4.783 ms`、Batch=6 推理高达 `34.7 ~ 37.7 ms`，拖累 5 模型并发整体节奏。
  2. TensorRT 每帧 `enqueueV2/V3` 包含数十至上百次细粒度 CUDA Kernel Launch，Host 发射开销导致小 Batch 延迟高、P95 尾部抖动大。
  3. 传统部署流程强制对 YOLOv8/v11 ONNX 尾部插 `Transpose`（`[B, C, N] → [B, N, C]`），反而增加额外算子耗时。
- **关键改动**（[`src/infer.cu`](../src/infer.cu)、[`src/yolo.cu`](../src/yolo.cu)、[`src/detect.cpp`](../src/detect.cpp)）：
  - **全 CUDA 核心算子底座**：单核融合 Letterbox（仿射变换 + 双线性插值 + BGR→RGB + 归一化 + HWC→CHW）、GPU 并行 AABB FastNMS / 无分支高斯协方差 ProbIoU 旋转 NMS（Detect/Pose/OBB 后处理压至 **`0.019 ~ 0.043 ms`**）；
  - **多模型共享显存上传 & 零拷贝复用**（`2111d15` / `d6f85f1`）：通过 `Image::from_gpu(...)` 使 6 路原图仅执行 **1 次** H2D 供 N 个并发模型共享（上传带宽降为 **`1/N`**）；单非深度任务时 `combined_result` 零拷贝复用原图 ROS 消息；
  - 统一所有模型引擎至 FP16；
  - 在 `InferImpl` 中实现 **Plan-A CUDA Graph**：使用私有非阻塞流 + `cudaStreamCaptureModeThreadLocal`，按 `(input_dims, bindings)` 缓存最多 8 组 `cudaGraphExec_t`，遇动态算子自动透明回退；
  - 解码核自动识别 `[B, C, N]` 与 `[B, N, C]`，跳过冗余 `Transpose`。
- **实测单步收益**：
  - **`yolo26s` FP32 → FP16**：Batch=1 推理从 `4.783 ms` 降至 `2.854 ms`（**-40.3%**），开启 CUDA Graph 后进一步降至 **`1.897 ms`**（累计 **`-60.3%` / 2.52×**）。
  - **免转置 `[B, C, N]` 布局**：`yolov8n` 单图总耗时由 `2.076 ms` 降至 **`1.758 ms`**（**-15.3%**），检出目标 0 差异。
  - **Plan-A CUDA Graph 全量 10 模型 A/B 对比（固定 `1280×720`，Batch = 1，40 轮均值 / P95，单位：ms）**：

| 任务 | 模型 (FP16) | TRT10 推理 OFF → ON (P95) | TRT10 提速 | TRT8 推理 OFF → ON (P95) | TRT8 提速 |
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

---

### Stage 2：CPU 侧减负 — `Release (-O3)`、按需订阅渲染与 SIMD 深度着色（`417b103`）

- **核心瓶颈**：
  - 5 模型并发 GPU 推理仅需 `~75 ms`，但实际 ROS 节点只有 **`~2.9 fps`（`~340 ms/帧`）**，多余 `~250 ms` 全消耗在 CPU：
    1. 构建模式仍为 `Debug (-g -O0)`，864 万像素/帧的掩码混合与深度伪彩循环比 `-O3` 慢 5~10 倍；
    2. 即使 RViz 仅订阅 2 路总览话题，仍对全部 42 路 `1600×900` 图像无条件执行 `clone() + 绘制 + 序列化`（约 `180 MB/帧`）；
    3. 深度伪彩使用标量双层 `for` 循环逐像素归一化。
- **关键改动**（[`src/detect.cpp`](../src/detect.cpp)、`CMakeLists.txt`）：
  - 切换 `CMAKE_BUILD_TYPE=Release` + `nvcc -O3`；
  - 严格按需订阅渲染（`getNumSubscribers() > 0`），新增紧凑 `960×810` 双总览话题 `/combined_grid` 与 `/depth_grid`；
  - 深度伪彩改用 OpenCV SIMD `cv::minMaxLoc` + `Mat::convertTo(CV_8UC1)`，`/depth_grid` 先缩略再着色；新增 `[6-Cam Perf]` 分阶段计时日志。
- **实测单步收益**：

| 指标 | Stage 0 (`Debug -O0`) | Stage 2 (`Release -O3` + 按需渲染) | 单步变化 |
| :--- | :---: | :---: | :---: |
| `decode`（6 路 JPEG 解码） | CPU 串行 | `36 ~ 39 ms` | 瓶颈暴露 |
| `upload`（6 路共享 H2D） | — | `2.5 ms` | 1 次共享上传 |
| `infer`（5 模型 × 6 路） | `~75 ms` | `69 ~ 74 ms` | `-5%` |
| `vis_pub`（渲染 / 缩放 / 拼图） | `~220 ms` | **`49 ~ 53 ms`** | **`-77%`（4.2×）** |
| **总耗时 / 帧率** | `~340 ms`（`2.9 fps`） | **`~160 ms`（`6.0 ~ 6.3 fps`）** | **`-53%`（+114% / 2.1×）** |

---

### Stage 3：CUDA v1 全链路 GPU 化 — `nvJPEG` 解码、GPU 拼图/掩码/Turbo LUT 与深度懒拷贝（`44f9776`）

- **核心瓶颈**：
  - Stage 2 之后，`infer` 占 `~72 ms`，而 **`decode (38 ms)` + `upload (2.5 ms)` + `vis_pub (52 ms)` = `92.5 ms`**（占整帧 **58%**），全部仍在 CPU 上做大像素搬运与解码；
  - `DepthTask` 每帧将 `6 × 1600×900 float32`（`34.5 MB`）无条件 D2H 拷贝至 CPU `std::vector`，即便无人订阅 `depth_raw`。
- **关键改动**（[`src/yolo.hpp`](../src/yolo.hpp)、[`src/yolo.cu`](../src/yolo.cu)、[`src/detect.cpp`](../src/detect.cpp)）：
  - 新增 `IGpuJpegDecoder`（`nvjpegDecodeBatched`）将 6 路 JPEG 直接解码至显存 `BGR8`，消除 CPU 解码与 H2D 上传；
  - `DepthTask` 新增 `ModelConfig::depth_host_copy = false`，深度张量留存显存，仅订阅 `depth_raw_{1..6}` 时懒拷贝回 CPU；
  - 新增 `IGpuGridRenderer`：`downsample_bgr_to_grid_kernel`（区域平均缩略）+ `blend_grid_masks_kernel`（单核无竞争实例掩码半透明叠加）+ `downsample_depth_and_minmax_kernel`（共享内存 Min/Max 规约）+ `depth_tiles_to_turbo_grid_kernel`（256×3 `__constant__` Turbo LUT），仅回传 `2.3 MB` 的 `960×810` 拼图给 CPU 绘制清晰细框/骨架/文字。
- **实测单步收益**：

| 指标 | Stage 2 (`Release` + CPU) | Stage 3 (`CUDA v1`) | 单步变化 |
| :--- | :---: | :---: | :---: |
| `decode` | `36 ~ 39 ms` (CPU) | **`11.7 ~ 14.0 ms` (`nvJPEG`)** | **`-66%`（2.9×）** |
| `upload` | `2.5 ms` | **`0.0 ms`** | **`-100%`** |
| `infer` (5 模型 × 6 路) | `69 ~ 74 ms` | **`57.3 ~ 65.9 ms`**（免深度 `34.5 MB` D2H） | **`-13%`** |
| `vis_pub` | `49 ~ 53 ms` | **`2.5 ~ 3.8 ms`** | **`-94%`（~16×）** |
| **总耗时 / 帧率** | `~160 ms`（`6.2 fps`） | **`~76 ms`（`12.4 ~ 13.7 fps`）** | **`-52%`（+110% / 2.1×，首次跑满 11.5 Hz）** |
| 全 42 路全尺寸 E2E | `~2.9 fps` | `~4.5 fps` | **`+55%`** |

---

### Stage 4：CUDA v2 并发架构重构 — 6 通道 `nvJPEGx6`、三阶段三缓冲流水线与 `CPUx6+DMA` 开关（`b662991`）

- **核心瓶颈**：
  1. `Stage 3` 的 `decode → infer → vis_pub` 仍运行在单回调线程内串行执行，解码（`13 ms`）与 CPU 绘制发布（`3.5 ms`）无法与 GPU 推理重叠；
  2. `nvjpegDecodeBatched` 单句柄串行解析 6 路 Huffman 码流，无法利用多核并行；
  3. `SegmentTask` 对每个检测实例循环单独发射 1 次 `decode_single_mask_kernel`；`YoloTaskBase` 每帧重复 H2D 拷贝 30 次固定不变的仿射矩阵。
- **关键改动**（[`src/yolo.hpp`](../src/yolo.hpp)、[`src/yolo.cu`](../src/yolo.cu)、[`src/detect.cpp`](../src/detect.cpp)）：
  - `IGpuJpegDecoder` 升级为 **6 路独立高优先级 `(nvjpegHandle, nvjpegJpegState, cudaStream)` 通道 + 3 缓冲显存槽**，配合常驻 6 线程 `ParallelDecodePool` 实现无锁真并行解码；
  - 构建 **三阶段三缓冲异步流水线**：`Stage 0（零拷贝暂存，超载丢帧前置零 GPU 浪费）` → `Stage 1（按需 1 帧预解码）` ⇄ `Stage 2（5 模型推理 + GPU 拼图/深度伪彩）` ⇄ `Stage 3（独立 CPU 发布线程绘制细框/骨架/标签）`；
  - `SegmentTask` 合并为单次 3D 核函数 `decode_batch_masks_kernel`；`YoloTaskBase` 增加固定分辨率仿射矩阵 H2D 缓存；
  - 新增 `use_nvjpeg` 开关（`false` 时切至 `CPUx6 + 高优先级 Copy Engine DMA`）。
- **实测单步收益**：

| 测试场景 | Stage 3 (`CUDA v1`) | Stage 4 (`CUDA v2`) | 单步变化 |
| :--- | :---: | :---: | :---: |
| **1× 实机 RViz `decode`** | `11.7 ~ 14.0 ms` (`nvJPEG`) | **`3.7 ~ 4.5 ms` (`nvJPEGx6`)** | **`-68%`（3.1×）** |
| **1× 实机 RViz `e2e` / 容量** | `~76 ms` / `13.0 fps` | **`50.5 ms` / `21 ~ 22 fps`（`drop = 0`）** | `e2e` **`-34%`** / 容量 **`+65%`** |
| **2.5× 饱和压测 (`nvJPEGx6`)** | 串行上限 `~13.0 fps` | 峰值 **`15.8` (TRT10) / `16.0` (TRT8)**（持续 `14.7 ~ 15.1 fps`） | **`+22%`** |
| **2.5× 饱和压测 (`CPUx6+DMA`)** | — | 峰值 **`16.0` (TRT10) / `16.1` (TRT8)**（持续 `15.2 ~ 15.4 fps`，容量 `17.5 fps`） | 释放 GPU SM/功耗，再提 **`+3%`** |
| **全量 42 路全尺寸 E2E** | `~4.5 fps` | **`7.1 ~ 7.7 fps`**（高水位可达 `8.2 fps`） | **`+65%`** |

---

### Stage 5：CUDA v3 深度榨干 — 原生 `sm_89`、`FP16-IO`、共享预处理与整图 E2E CUDA Graph（`04c5c71`）

- **核心瓶颈**：
  1. CUDA 12.8 构建仍只编入 `sm_86` PTX/cubin，未生成 RTX 40 系 Ada 原生 `sm_89` 指令；
  2. `det / seg / pose` 三个 `640×640` 模型对同一批 6 路原图重复执行 **3 次** Letterbox 融合预处理；
  3. 原引擎输入绑定为 `FP32`（`6×3×640×640×4B`），预处理先写 FP32 再由 TRT 首层转 FP16，浪费双倍显存带宽；
  4. Plan-A 仅捕获 TensorRT 内部子图，预处理、清零、解码/NMS、3D Depth 反 Letterbox 与 Pinned D2H 仍为散落 Host 发射——在 2.5× 饱和压测下造成流发射竞争，曾导致 `nvJPEGx6` 解码阻塞拉长至 `60~63 ms`。
- **关键改动**（全部保持 **动态 Batch `1..6`**，[`src/infer.hpp`](../src/infer.hpp)、[`src/infer.cu`](../src/infer.cu)、[`src/yolo.hpp`](../src/yolo.hpp)、[`src/yolo.cu`](../src/yolo.cu)、[`src/detect.cpp`](../src/detect.cpp)、`CMakeLists.txt`）：
  1. **原生 `sm_89`**：CUDA ≥ 11.8/12.x 编入 `86;89`（`cuobjdump` 验证双 cubin）；
  2. **自动 `FP16-IO` 预处理**：`warp_affine_batch_kernel<OutT>` 根据引擎 `trt::DType::HALF / FLOAT` 自动直写 `__half` 或 `float`，配套使用 `--inputIOFormats=fp16:chw` 构建动态 Batch `1..6` 引擎；
  3. **同尺寸多模型共享预处理**：新增 `yolo::preprocess_batch_gpu(...)`、`Image::from_gpu_tensor(...)` 与 `SharedPreprocGroup`，`[det, seg, pose]` 自动聚合成组，3 次 `640×640` 预处理合并为 **1 次**；
  4. **整图 E2E CUDA Graph**：新增 `trt::Infer::forward_direct(...)`、`YoloTaskBase::run_e2e_gpu_stage`、单核计数清零 `reset_boxarray_counts_kernel` 与单核 3D `unletterbox_depth_batch_kernel`，将 5 大任务的 `[可选预处理] + TRT + 后处理 + D2H` 整体捕获进单张 `cudaGraphExec_t`（按 `batch_size` 预热以兼容三缓冲轮转指针，TRT10 & TRT8 全部 5 模型 100% 捕获、0 回退）。
- **实测单步收益**：

#### （1）2.5× 饱和压测 8 组全矩阵 A/B 对比（动态 Batch `1..6`，5 流并发基线）

| 版本与模式 | 解码耗时 | 5 模型稳态推理 | 流水线峰值容量 (`pipe_cap`) | 稳态窗口 / 持续帧率 | 对比变化 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **TRT10** `FP32-IO` + `nvJPEGx6` | `4.1 ~ 6.1 ms` | `66.0 ~ 67.5 ms` | `15.0 fps` | `14.8` / `14.26 fps` | 满载解码阻塞较 Stage 4 降 **`10×`** |
| **TRT10** `FP16-IO` + `nvJPEGx6` | `4.5 ~ 6.6 ms` | `65.1 ~ 67.5 ms` | `15.0 fps` | `14.9` / `14.25 fps` | 55W 功耗墙 + L2 缓存争抢 |
| **TRT10** `FP32-IO` + `CPUx6+DMA` | `9.0 ~ 13.6 ms` | `58.4 ~ 66.0 ms` | `16.7 fps` | `15.5` / `14.45 fps` | 较 `nvJPEGx6` 释放 SM/功耗 |
| **TRT10** `FP16-IO` + `CPUx6+DMA` | `5.3 ~ 10.4 ms` | **`57.7 ~ 59.2 ms`** | **`16.9 fps`** | `15.3` / `14.49 fps` | **稳态推理较 FP32-IO 降 `~6 ms`（-10%）** |
| **TRT8** `FP32-IO` + `nvJPEGx6` | `4.5 ~ 6.1 ms` | `63.0 ~ 65.5 ms` | `15.7 fps` | `15.3` / `14.82 fps` | 满载解码阻塞较 Stage 4 降 **`10×`** |
| **TRT8** `FP16-IO` + `nvJPEGx6` | **`4.3 ~ 5.8 ms`** | `59.5 ~ 65.0 ms` | **`16.4 fps`** | `15.3` / `14.63 fps` | 峰值容量 **`+4.5%`** |
| **TRT8** `FP32-IO` + `CPUx6+DMA` | `7.6 ~ 14.4 ms` | `57.6 ~ 66.4 ms` | `16.9 fps` | `15.6` / `14.51 fps` | 基准对照组 |
| **TRT8** `FP16-IO` + `CPUx6+DMA` | `6.8 ~ 10.3 ms` | **`57.4 ~ 58.6 ms`** | **`17.0 fps`** | **`15.9`** / **`14.96 fps`** | **稳态推理降 `~6 ms`（-10%）；持续 `+3.1%`** |

#### （2）全量 42 路全尺寸 ROS 话题并发 A/B（1× bag，含 6 路 `32FC1` 原始深度）

| 推理后端 | `FP32-IO` 42 路吞吐 (`depth_raw`) | `FP16-IO` 42 路吞吐 (`depth_raw`) | 单步提升 | `depth_raw` 均值误差 (`FP16-IO` vs `FP32-IO`) |
| :--- | :---: | :---: | :---: | :---: |
| **TRT10** (CUDA 12.8 + `sm_89`) | `7.3 ~ 7.7 fps` (`5.9 fps`) | **`7.8 ~ 8.4 fps`** (`6.2 fps`) | **`+9%`** | **`0.00 ~ 0.01 m`**（`22.44→22.45m` / `11.51→11.51m` / `19.57→19.57m`） |
| **TRT8** (CUDA 11.6 + `sm_86`) | `7.1 ~ 7.5 fps` (`5.5 fps`) | **`7.7 ~ 8.3 fps`** (`6.3 fps`) | **`+11%`** | **`0.00 ~ 0.04 m`**（`11.68→11.68m` / `13.60→13.59m`） |

---

### Stage 6：CUDA v4 `xprobe` 深度剖析驱动 — BlockingSync、单流去 L2 冲刷、`set_run_dims` 缓存与 3-Pass 零中间同步（`43de860`）

借助 **`xprobe` v0.7.3**（CUPTI 逐核/整图回放/流内时间线 + 999 Hz Native CPU Callchain + NVML Triage）对 Stage 5 系统进行了端到端深度剖析，定位并连续消除了 **4 个隐藏极深的系统级与调度级瓶颈**：

#### 6.1 瓶颈 1：5 线程 `cudaStreamSynchronize` 自旋空转吞噬 5 颗 CPU 核 → `BlockingSync`（CPU **`-86% ~ -92%`**）
- **`xprobe --cpu-sample` 实证**：Stage 5 下进程 CPU 高达 **`5.01 ~ 5.33` 核**，其中 **`84.5% ~ 93.0%`** 的 CPU 采样全部浪费在 `cudaStreamSynchronize_ptsz` 默认 Spin-Wait 忙等自旋中。
- **改造**（[`src/detect.cpp`](../src/detect.cpp)）：在初始化首个 CUDA 上下文前调用 `cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync)`。
- **单步收益**：
  - `CPUx6+DMA` 进程总 CPU：**`5.33 → 0.76` 核（`-85.7%`）**；
  - `nvJPEGx6` 进程总 CPU：**`5.01 → 0.40 ~ 0.43` 核（`-91.4%`）**，调度排队 `runqueue` 降 **`-79.6%`**，GPU 温度下降 **`5°C`**。

#### 6.2 瓶颈 2：5 流并发严重冲刷 24 MB L2 缓存 → 单流顺序执行 `serial_gpu_execution: true`（吞吐 **`+11% ~ +25%`**）
- **逐模型单独 vs 并发 `xprobe` 剖析（Batch=6，`1600×900` FP16-IO，TRT10）**：

| 运行模式 | 单帧耗时 / 吞吐 | NVML `SM%` / `Mem%` | `Conv/GEMM(XMMA)` | `cuTensor(Perm)` 均值 | `Pointwise` 均值 | 关键发现 |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Detect 单独** (`yolo26s`, 640) | `11.54 ms` | `42% / 23%` (`55.2W`) | `74.0%` | `28.1 µs` | `25.4 µs` | 单模型 Batch=6 已触达 55W 墙 |
| **Segment 单独** (`yolo26n-seg`, 640) | `7.00 ms` | `32% / 21%` (`57.6W`) | `68.6%` | `16.3 µs` | `13.7 µs` | 同上 |
| **Pose 单独** (`yolo26n-pose`, 640) | `5.60 ms` | `29% / 19%` (`55.0W`) | `66.6%` | `14.7 µs` | `11.3 µs` | 同上 |
| **OBB 单独** (`yolo26n-obb`, 1024) | `14.62 ms` | `23% / 18%` (`56.2W`) | `59.4%` | `62.5 µs` | `26.7 µs` | 高分辨率 `cuTensor` 占比最高 (`17.7%`) |
| **Depth 单独** (`yolo26n-depth`, 768) | `17.58 ms` | `93% / 65%` (`55.1W`) | `79.3%` | `26.8 µs` | — | 5 模型中唯一显存+算力双高核 |
| **5 模型单流顺序 (`all5_seq`)** | **`56.23 ms` (`17.8 fps`)** | **`100% / 62.0%`** | `70.1%` | **`32.6 µs`** | **`21.1 µs`** | 等于 5 模型独立之和 (`56.34 ms`)，零额外开销 |
| **5 模型 5 流并发 (`all5_conc`)** | `65.75 ms` (`15.2 fps`) | `92% / 73.2%` | `66.6%` | `51.4 µs` (**`+57.7%`**) | `44.0 µs` (**`+108.5%`**) | **24 MB L2 缓存严重冲刷，白白变慢 `17%`！** |

- **改造**（[`src/detect.cpp`](../src/detect.cpp)）：新增 `serial_gpu_execution: true`（默认开启）并恢复默认 `use_nvjpeg: true`。单流模式下直接经由单一非阻塞 `serial_infer_stream_` 顺序调度共享预处理组与 5 模型，彻底省去 5 个 `cpm::Instance` 工作线程（总线程数 `24 → 19`）。
- **真实 ROS 1 6 路 `2.5×` 饱和压测 A/B 收益**：

| 后端与解码模式 | 5 流并发 (`serial=false`) | 单流顺序 (`serial=true`) | 单步提速 | 显存带宽占比 (`Mem%`) / 稳态峰值 |
| :--- | :---: | :---: | :---: | :--- |
| **TRT10 `nvJPEGx6`** | `14.40 fps` | **`17.99 fps`** | **`+24.9%`** | `Mem%`: `76.0% → 59.0%`；稳态 `18.4~19.2 fps`，容量 **`20.3 fps`** |
| **TRT10 `CPUx6+DMA`** | `15.58 fps` | **`17.30 fps`** | **`+11.0%`** | `Mem%`: `80.3% → 61.1%`；稳态 `18.2 fps` |
| **TRT8 `CPUx6+DMA`** | `14.94 fps` | **`17.06 ~ 18.15 fps`** | **`+14.2% ~ +21.5%`** | 稳态 `18.5 ~ 19.6 fps`，`infer` 低至 **`46.7 ms`**（容量 **`20.5 fps`**） |
| **TRT8 `nvJPEGx6`** | `14.63 fps` | **`17.22 ~ 17.53 fps`** | **`+17.7% ~ +19.8%`** | 稳态 `18.2 ~ 18.5 fps`，CPU 仅 `~0.43` 核 |

#### 6.3 瓶颈 3 & 4：`set_run_dims` 重复调用 + 单流模型间 `0.54~1.48 ms` 同步空泡 → 脏标记缓存 + 3-Pass 零中间同步连续提交 + `cudaEventBlockingSync`
- **`xprobe` 复测定位**：切到单流后，`G1_graphs` 显示 5 模型整图回放总和仅 **`51.12 ms`（理论上限 `19.56 fps`）**，但 GPU 仍有 **`7.13%`（`~3.8 ms/帧`）** 的空闲空泡——其中帧内 4 次模型切换产生 `164` 次 `0.2~2.0 ms`（均值 `0.541 ms`）的同步间隙，且最大空泡 CPU 切片 **100% 命中 `trt::InferImpl::set_run_dims()`**。
- **关键改动**（[`src/infer.cu`](../src/infer.cu)、[`src/yolo.hpp`](../src/yolo.hpp)、[`src/yolo.cu`](../src/yolo.cu)、[`src/detect.cpp`](../src/detect.cpp)）：
  1. **脏标记缓存跳过**：`InferImpl` 缓存 `is_input` / `static_dims` / `run_dims`，`YoloTaskBase::begin_batch` 缓存 `last_batch_size_`，batch 不变时完全跳过 TRT `setInputShape`/`getTensorShape`；
  2. **3-Pass 零中间同步连续提交**：`ITaskInfer` 拆分 `enqueue_forwards()`、`prepare_stage2()`、`collect_forwards()`。`detect.cpp` 先 **Pass 1** 连续将 5 个 E2E CUDA Graph 一次性排入 `serial_infer_stream_`（零中间 `cudaStreamSynchronize`）；**Pass 2** 尽早响应 `Segment` Stage-A 事件，在 GPU 执行 Pose/OBB/Depth 期间将 `decode_batch_masks_kernel` 追加至流尾；**Pass 3a/3b** 按各自 `cudaEventSynchronize` 随算随解包；
  3. **`cudaEventBlockingSync` 避坑**：`xprobe` 999 Hz 采样实时捕获到默认 `cudaEventCreate` 会忽略设备级 `cudaDeviceScheduleBlockingSync` 导致 `cuEventSynchronize` 空转 `+0.92` 核 CPU；将 `ev_post_` 与 `ev_mask_done_` 显式改为 `cudaEventCreateWithFlags(..., cudaEventBlockingSync)` 后 CPU 立即回归 **`0.43` 核**。
- **`xprobe` 最终前后量化对比（TRT10 `Serial1Stream + nvJPEGx6`，`2.5×` 饱和包）**：

| 指标 | 单流初版（每模型同步 + 未缓存 dims） | 单流终版（脏标记 + 3-Pass 零中间同步 + BlockingSync Event） | 变化 |
| :--- | :---: | :---: | :---: |
| **帧内模型间空泡**（216/216 次切换） | `164` 次 `0.2~2.0 ms`（均值 **`0.541 ms`**） | **216/216 全部 `<0.2 ms`，均值 `0.015 ms`（15 µs）** | **`-97.2%`**（近乎归零） |
| **整图 CUDA Graph GPU Busy / Idle**（`G1`, 3000 ms） | `92.84%` / `7.16%`（`2785.7 ms` 有效 GPU 图） | **`95.37%` / `4.63%`**（**`2843.9 ms`** 有效 GPU 图） | **Idle `-35.3%`** |
| **流内逐核 GPU Busy / Idle**（`S3`, 1000 ms） | `92.87%` / `7.13%` | **`94.95%` / `5.05%`** | **Idle `-29.2%`** |
| **`cudaGraphLaunch → graph_start` 排队深度**（`G2`） | `p50=0.146 ms` / `max=1.056 ms` | **`p50=17.08 ms` / `p95=37.67 ms` / `max=38.85 ms`** | 5 模型一次连续入队实证 |
| **`set_run_dims` / `setInputShape` CPU 命中** | 最大空泡切片 `100%` 命中 | **`0` 命中** | 完全消除 |
| **进程 CPU 占用 / 调度排队 (`runqueue`)** | `0.41~0.45` 核 / `44.2 ms` | **`0.43~0.46` 核 / `7.0 ms`** | **`runqueue -84.2%`** |
| **全量 42 路全尺寸 E2E 回归（1× bag）** | TRT10 `7.8~8.4` / TRT8 `7.7~8.3 fps` | **TRT10 `9.2~9.3 fps` (`depth_raw 8.9`) / TRT8 `9.2~9.4 fps` (`depth_raw 8.1`)** | **`+11% ~ +14%`** |

---

### Stage 7：CUDA v5 帧尾零空泡与弹性吞吐扩展 — 异步 3-Slot 零拷贝 Grid、零上采样 Depth Grid、Pose D2H 收紧、自动错帧调度与引擎级实证

在 Stage 6 将帧内 5 模型间空泡压至 `0.015 ms` 后，我们针对帧尾仅存的 `~2.5 ms` GPU 拼图/深度上采样同步气泡，以及在**不修改模型输入分辨率**前提下的弹性调度与引擎量化空间，落地了 **4 项零精度损失代码优化**，并完成了 **`optLevel=5` 与真实图像 INT8 混合精度校准**的完整 A/B 实证：

#### 7.1 四项无损代码级改造（TRT10 + TRT8 双版本默认生效）
1. **异步 3-Slot 零拷贝 `IGpuGridRenderer`**（[`src/yolo.hpp`](../src/yolo.hpp)、[`src/yolo.cu`](../src/yolo.cu)、[`src/detect.cpp`](../src/detect.cpp)）：
   - `GpuGridRendererImpl` 升级为 `kNumGridSlots = 3` 组独立 GPU/Pinned 槽位与 `cudaEventBlockingSync | cudaEventDisableTiming` 事件；`infer_loop` 直接将 `enqueue_bgr_grid` + `enqueue_depth_grid_raw` + `record_grid_slot` 追加至 `serial_infer_stream_` 尾部，消除 BGR/Depth Grid 间的同步等待与 Stage 2/3 间每帧 `2 × 2.33 MB` 主机 `memcpy`（`vis_loop` 直接以零拷贝 `cv::Mat` 包装 `pinned_bgr_grid`/`pinned_depth_grid`），同时通过 `pipe_read_done_ev_` 保护三缓冲原图槽位复用。
2. **Depth Grid 零上采样直渲染（动态按需切换全分辨率）**：
   - 新增 `ITaskInfer::set_depth_full_res(bool)` 与单次发射 3D 核 `downsample_raw_depth_and_minmax_kernel`，当仅订阅 `/depth_grid` 且无需全分辨率 `/depth_raw`、`/depth_vis` 时，直接跳过 `unletterbox_depth_batch_kernel`（免 `364 µs` 计算与 `34.56 MB` 显存写入），从 `[raw_h, raw_w]`（`768×768`）直接去 letterbox 并下采样至 `[tile_h, tile_w]` + 共享内存 Min/Max 规约。
   - `E2EGraphKey::extra_flag = run_full_res` 让运行时有新订阅者接入 `/depth_raw` 或 `/depth_vis` 时毫秒级无感切回全分辨率 E2E Graph。
3. **Pose 关键点 D2H 拷贝收紧 `-70.7%`**：
   - `PoseTask` 将每帧关键点 D2H 拷贝上限由 `kMaxImageBoxes (1024)` 收紧至 `min(kMaxImageBoxes, layout_.num_anchors)`（`YOLO26-Pose` 降至 `300`，D2H 拷贝量 `1.25 MB → 0.367 MB/帧`）。
4. **按模型 `infer_interval` / `infer_phase` 自动错帧调度**：
   - `ModelSlotConfig` 新增 `infer_interval`（默认 `1` 全帧率）与 `infer_phase`（默认 `-1`，对 `infer_interval > 1` 的慢变模型如 `OBB`/`Depth` 自动均分错开相位）；跳过帧复用 `cached_results` 且当共享预处理组内所有成员均跳过时免除预处理，动态切全分辨率深度时自动强制重算以防缓存缺失 `gpu_data`。

- **Stage 7 代码优化 `xprobe` 实证（TRT10，与 Stage 6 同口径对比）**：

| 细粒度指标 | Stage 6 | Stage 7（异步 Grid + 直渲染 Depth + Pose 收紧） | 变化 |
| :--- | :---: | :---: | :---: |
| `unletterbox_depth_batch_kernel` 发射次数（仅订阅 Grid） | `43` 次 / 窗口（`364 µs/帧` + `34.56 MB` 显存写） | **`0` 次（`0.00 ms`）** | **`-100%`** |
| Depth Grid 下采样+归约核 | `6` 次独立发射（`221 µs`） | 单次 3D 核 `downsample_raw_depth_and_minmax` **`110.3 µs`** | 合并为 1 核 |
| BGR Grid D2H → Depth Grid H2D 间隔 | `805.2 µs` | **`10.8 µs`** | **`-98.7%`** |
| Depth Grid D2H → 下一帧 `warp_affine` 间隔 | `331.9 µs` | **`15.5 µs`** | **`-95.3%`** |
| Stage 2 `gpu_vis` 主线程阻塞 | `2.2 ~ 2.8 ms` | **`0.1 ~ 0.2 ms`** | **`-92%`** |
| 调度排队 `runqueue` | `7.0 ms` | **`2.7 ms`** | **`-61.4%`** |
| 42 话题全分辨率 E2E 回归（TRT10 & TRT8） | PASS | **PASS**（动态切回 `set_depth_full_res(true)`，`depth_raw` 误差 `0.00 m`） | 100% 无损兼容 |

#### 7.2 引擎级实证：`--builderOptimizationLevel=5` 与真实图像 INT8 混合精度校准
1. **TRT10 `--builderOptimizationLevel=5` A/B 验证（结论：不推荐）**：
   - `yolo26s` 构建耗时飙升至 `785 s`（13 分钟/模型），Batch=6 实测 p50 耗时 `22.78 → 23.04 ms`（`-1.1%`，均值仅 `+4.4%`），投入产出比过低，保留默认 `optLevel=3`。
2. **240 张真实 nuScenes 6 路图像 INT8 混合精度校准发现（关键避坑 + 逐模型实测）**：
   - **Letterbox 灰边直方图尖峰根因**：`1600×900` 图像 letterbox 至 `640×640` 后有 **43.75% 像素恒为 `114/255 = 0.447059`**，`IInt8EntropyCalibrator2`（KL 散度）受灰边尖峰误导将输入张量 `images` 量化上限直接截断至 `0.447510`，导致高亮像素全部饱和，`yolo26s` 召回骤降至 `40.5%`；改用 **`IInt8MinMaxCalibrator` + 锁定 Stem / C2PSA / Head 为 FP16** 后，`images` 动态范围恢复精确 `1.000`，精度大幅回升（且对比发现无灰边 `Entropy2` 仍会截断 YOLO26 one-to-one NMS-free 头部中心峰值响应，`R=68.8%/P=77.5%`，弱于 `MinMax`）。
   - **5 模型 Batch=6 精度与耗时对齐实测（同 30W 功耗墙对比 FP16-IO）**：

| 模型 | 推理耗时（FP16-IO → INT8-Mix） | 精度对齐（vs FP16-IO） | 工程决策 |
| :--- | :---: | :--- | :--- |
| **`yolo26s` (Detect, 640)** | `23.07 → 9.89 ms`（**-57.1% / 2.33×**） | `R=83.4% / P=97.7% / mIoU=0.940 / \|dConf\|=0.076`（边缘低分小目标略有掉召回） | 仅作可选加速档（主默认仍推荐无损 FP16-IO） |
| **`yolo26n-pose` (Pose, 640)** | `11.67 → 7.62 ms`（**-34.7% / 1.53×**） | `R=93.8% / P=83.3% / mIoU=0.945 / \|dConf\|=0.061` | 仅作可选加速档 |
| **`yolo26n-obb` (OBB, 1024)** | `25.98 → 16.24 ms`（-37.5%） | 航拍图 `obb_sample.jpg` 召回骤降至 `1.6%`（路面图跨域校准 DOTA 模型） | **淘汰**，保留无损 FP16-IO |
| **`yolo26n-depth` (Depth, 768)** | `36.26 → 29.38 ms`（-19.0%） | `MAE=0.949 m / RMSE=1.346 m / AbsRel=6.63%` | **淘汰**，保留无损 FP16-IO |
| **`yolo26n-seg` (Seg, 640)** | TRT10 隐式 INT8 对直连 FP32 输出的 `proto/cv3` 融合核报错（`Error Code 10`） | — | 保留无损 FP16-IO |

#### 7.3 四档运行模式同功耗横评（RTX 4060 Laptop **30W `sw_power_cap` 省电功耗墙**实测）

> 注：本轮 4 档横评期间主机 GPU 受 30W 省电功耗墙限制（`nvidia-smi` 实测 `28.8 ~ 29.9 W`、`1365 ~ 1485 MHz`、`GPU 100%`），用于严格同口径衡量不同部署档位的相对加速比与折中关系。

| 档位 | 配置方案 | 30W 实测持续 FPS（6 路 × 5 模型） | 单帧 `infer` 均值 | 相对 A 档提速 | 精度与时间同步说明 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **A 档（默认推荐）** | 全 5 模型 `FP16-IO` + Stage 7 全套无损代码优化（`interval=1`） | **`10.95 fps`**（55W 满血约 `18+ fps`） | `83.5 ~ 85.5 ms` | 基准 | **5 模型 100% 数值无损、零时间滞后** |
| **B 档（混合精度全帧率）** | `Det + Pose` INT8-Mix + `Seg/OBB/Depth` `FP16-IO`（`interval=1`） | **`13.18 fps`**（`xprobe` 5 图总耗时 `95.64 → 68.48 ms`，`-28.4%`） | `70.0 ~ 76.5 ms` | **`+20.4%`** | `Seg/OBB/Depth` 100% 无损（42 话题 E2E PASS）；`Det` 低分小目标召回微降 |
| **C 档（无损错帧）** | 全 5 模型 `FP16-IO` + `OBB/Depth` 自动错帧 `infer_interval=2` | **`16.35 fps`** | `56.1 ~ 60.0 ms` | **`+49.3%`** | **5 模型 100% 单帧无损**；OBB/Depth 复用帧滞后 1 帧 |
| **D 档（极限吞吐）** | `Det + Pose` INT8-Mix + `OBB/Depth` 自动错帧 `infer_interval=2` | **`19.01 fps`**（峰值 `20.2 fps`，`pipe_cap=22.7 fps`） | `44.0 ~ 54.0 ms` | **`+73.6%`** | 同时带有 `Det/Pose` 轻度 INT8 误差与 OBB/Depth 1 帧滞后 |

---

### Stage 8：NVIDIA Model-Optimizer (ModelOpt) 显式 Q/DQ INT8 PTQ 量化与混合精度部署

Stage 7 中发现 TensorRT 10 废弃的隐式 `--calib` API 存在三大硬伤：① 静默忽略融合 `Conv+SiLU` 敏感层的 FP16 约束（`20~25` 层退回 INT8）；② `yolo26n-seg` 直连 FP32 输出的 `proto/cv3` 直接报 `Error Code 10` 无法构建；③ 精度退化明显（`yolo26s` mIoU `0.940`、`obb` 航拍召回 `1.6%`、`depth` `MAE=0.949 m`）。

本阶段参考 [DataXujing/YOLO26-TensorRT](https://github.com/DataXujing/YOLO26-TensorRT) 与 [NVIDIA/Model-Optimizer](https://github.com/NVIDIA/Model-Optimizer)（`nvidia-modelopt==0.49.0` + `onnxruntime-gpu==1.22.0`），基于 **`bags/nuscenes_6cam_sample.bag`** 真实 6 路环视图像（按 Ultralytics letterbox `114` + BGR→RGB + `/255` + NCHW 构建 `calib_640.npy` 240 张、`calib_768.npy` 150 张、`calib_1024.npy` 120 张），实现了**显式 `QuantizeLinear`/`DequantizeLinear` (Q/DQ) ONNX PTQ 量化流水线**，并将完整可复现脚本收口到 [`scripts/quantize_modelopt_ptq.py`](../scripts/quantize_modelopt_ptq.py) 与 [`scripts/quantize_all_yolo26.sh`](../scripts/quantize_all_yolo26.sh)。

#### 8.1 关键方法：显式 Q/DQ + 按任务外科敏感层排除
- 调用 `python -m modelopt.onnx.quantization --quantize_mode=int8 --calibration_method=entropy --high_precision_dtype=fp32 --disable_mha_qdq --nodes_to_exclude ...` 在 ONNX 图中显式插入 Q/DQ 节点，排除层不插 Q/DQ、由 `trtexec --fp16 --int8 --inputIOFormats=fp16:chw` 严格以 **FP16** 执行（零 `Error Code 10`、零静默回退）：
  - **`full_head` 策略**（适用于 `yolo26s`、`yolo26n-seg`）：排除首层 Stem (`/model.0`)、双 `C2PSA` 注意力 (`/model.10`、`/model.22`) 与任务头 (`/model.23`)，兼顾最高精度与零 `proto/cv3` 冲突；
  - **`surgical` 外科排除策略**（适用于 `yolo26n-pose`、`yolo26n-obb`、`yolo26n-depth`）：仅排除首层 Stem (`/model.0`)、注意力 `MatMul`（`--disable_mha_qdq`）及 `/model.23` **最末层 1×1 输出投影卷积**（`one2one_cv*.2/Conv`、`_kpts/Conv`、`head.2/3`），将量化节点数从 `~91` 提升至 `128~148`，消除大量 INT8↔FP16 Reformatting 拷贝屏障。

#### 8.2 五大模型逐一精度与速度对齐实测（Batch=6，对比同功耗 `FP16-IO`）

| 模型（输入分辨率） | 排除策略 | 旧版 TRT10 隐式 INT8 | **ModelOpt 显式 Q/DQ 精度（vs FP16-IO）** | 单测耗时（FP16→INT8） | 部署选型 |
| :--- | :---: | :--- | :--- | :---: | :---: |
| **`yolo26s` (Detect, 640)** | `full_head` | `R=83.4% / P=97.7% / mIoU=0.940 / \|dConf\|=0.076` | **`R=90.2% / P=94.9% / mIoU=0.972 / \|dConf\|=0.040`** | `p50 21.09 → 10.76 ms` (**`-49.0%` / 1.96×**) | **启用 ModelOpt INT8** |
| **`yolo26n-seg` (Seg, 640)** | `full_head` (`v1`) | 崩溃失败（`Error Code 10`） | **`R=97.8% / P=92.9% / mIoU=0.968 / \|dConf\|=0.037`** | `11.94 → 11.00 ms` (**`-7.8%`**) | **启用 ModelOpt INT8** |
| **`yolo26n-pose` (Pose, 640)** | `surgical` (`v2`) | `R=93.8% / P=83.3% / mIoU=0.945 / \|dConf\|=0.061` | **`R=93.8% / P=100.0% / mIoU=0.956 / \|dConf\|=0.040`** | `9.56 → 8.68 ms` (**`-9.2%`**) | **启用 ModelOpt INT8** |
| **`yolo26n-obb` (OBB, 1024)** | `surgical` (`v2`) | 航拍图 `R=1.6%`（彻底失效） | 航拍图 **`R=85.6% / P=93.9% / mIoU=0.955 / \|dConf\|=0.078`** | `27.19 → 18.58 ms` (**`-31.7%` / 1.46×**) | **启用 ModelOpt INT8** |
| **`yolo26n-depth` (Depth, 768)** | `surgical` (`v2`) | `MAE=0.949 m / AbsRel=6.63% / δ<1.05=41.1%` | `MAE=0.578 m / AbsRel=3.56% / δ<1.10=96.0%`（`v1` `0.482 m`） | `35.44 → 32.68 ms` (`-7.8%`) | **保留无损 `FP16-IO`** |

#### 8.3 `yolo26n-depth` 分距离段量化误差剖析（为何推荐 Depth 保留 `FP16-IO`）

对 48 张真实 nuScenes 6 路图像做逐像素分距离段统计（`ModelOpt INT8 v2` vs `FP16-IO`；`FP16-IO` 相对 `FP32-IO` 误差仅 `0.00 ~ 0.01 m`）：

| 距离区间 | 像素占比 | `MAE` | `Bias (INT8 - FP16)` | `RMSE` | `P95` 误差 | `AbsRel` | `δ < 1.05` | `δ < 1.10` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0 - 10 m`（近场）** | `40.3%` | `0.222 m` | `+0.116 m` | `0.321 m` | `0.646 m` | `3.26%` | `78.9%` | `96.7%` |
| **`10 - 20 m`（中近场）** | `32.5%` | `0.525 m` | `-0.128 m` | `0.682 m` | `1.357 m` | `3.64%` | `71.8%` | `96.5%` |
| **`20 - 40 m`（中远场）** | `22.7%` | `1.076 m` | `-0.209 m` | `1.404 m` | `2.496 m` | `3.99%` | `67.9%` | `94.2%` |
| **`40+ m`（远场）** | `4.5%` | `1.644 m` | `+0.619 m` | `2.412 m` | `4.457 m` | `3.54%` | `76.0%` | `94.9%` |
| **全距离汇总 (`ALL`)** | `100.0%` | **`0.578 m`** | **`-0.014 m`** | `0.950 m` | `1.894 m` | **`3.56%`** | `74.0%` | **`96.0%`** |

可见 ModelOpt INT8 深度图视觉几乎无差（`Bias = -0.014 m`、`96%` 像素误差 `<10%`），但近场 `P95 = 0.65 m`、中距 `P95 = 1.36 m` 且单测提速仅 `+7.8%`，若用于下游米制测距或避障不划算。因此最终选定 **“前 4 模型（`det/seg/pose/obb`）ModelOpt INT8 + `depth` 保留无损 `FP16-IO`”** 的混合部署组合。

#### 8.4 ROS 1 6 路 5 模型端到端实测与 `xprobe` 对比（55W 满血 `P0` & 30W 功耗墙双口径）

| 部署组合 | **55W 满血持续 FPS**（稳态峰值 / `pipe_cap`） | 55W 单帧 `infer` | 55W 相对全 FP16 | 30W 持续 FPS（`xprobe` 5 图 GPU 总耗时） | 42 话题全分辨率 E2E & `depth_raw` |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **全 5 模型 `FP16-IO`（A 档全无损）** | `16.40 fps`（`18.4` / `18.4 fps`，`1950 MHz`） | `54.2 ~ 63.7 ms` | 基准 | `11.54 fps`（`95.64 ms`，空泡 `15.0 µs`） | PASS（`depth_raw_1 mean=22.45 m`） |
| **推荐混合部署（4×ModelOpt INT8 + Depth `FP16-IO`，全帧率）** | **`18.68 fps`**（**`19.5`** / **`20.4 fps`**，`2100 MHz`） | **`48.8 ~ 55.0 ms`** | **`+13.9%`** | `12.92 fps`（**`71.95 ms` / `-24.8%`**，空泡 `15.4 µs`） | **PASS（`depth_raw_1 mean=22.45 m`，0.00 m 比特级一致！）** |
| **推荐混合部署 + `OBB/Depth` 错帧 `infer_interval=2`** | **`25.97 fps`**（**`27.1`** / **`27.6 fps`**，`2010 MHz`） | **`36.1 ~ 41.1 ms`** | **`+58.4%`** | `17.88 fps`（`+54.9%`） | `depth_raw` 单帧 100% 无损 |
| **全 5 模型 ModelOpt INT8（全帧率）** | **`20.13 fps`**（**`22.2`** / **`22.8 fps`**，`2130 MHz`） | **`43.9 ~ 49.3 ms`** | **`+22.7%`** | `14.19 fps`（**`61.77 ms` / `-35.4%`**，空泡 `15.1 µs`） | PASS（Depth `MAE=0.578 m`） |
| **全 5 模型 ModelOpt INT8 + `OBB/Depth` 错帧 `infer_interval=2`** | **`27.24 fps`**（**`29.4`** / **`29.8 fps`**，`2130 MHz`） | **`33.5 ~ 39.7 ms`** | **`+66.1%`** | `19.59 fps`（`+65.7%`） | 逼近 30 fps（6 路 × 5 模型） |

#### 8.5 量化脚本一键复现说明
```bash
# 推荐：一键量化 det / seg / pose / obb 四个 ModelOpt INT8 动态 Batch (1..6) FP16-IO 引擎（depth 保持无损 FP16-IO）
MODELOPT_PYTHON=~/anaconda3/envs/cuda/bin/python \
TRTEXEC=/path/to/TensorRT-10/bin/trtexec \
bash scripts/quantize_all_yolo26.sh --bag bags/nuscenes_6cam_sample.bag

# 单模型自定义量化示例（支持 --bag / --image-dir / --image-list / --calib-npy）
~/anaconda3/envs/cuda/bin/python scripts/quantize_modelopt_ptq.py \
  --onnx onnx/detect/yolo26s/yolo26s.onnx --task detect --imgsz 640 \
  --image-list workspace/modelopt_ptq/calib_imgs/calib_list.txt \
  --output-onnx workspace/modelopt_ptq/det_modelopt_int8.onnx \
  --build-engine engine/detect/yolo26s/yolo26s_modelopt_int8_fp16io_trt10.engine \
  --trtexec /path/to/TensorRT-10/bin/trtexec
```

---

## 4. 精度一致性与回归验证清单

全部优化过程均以**“双版本严格兼容、关键测距零误差”**为红线，以下回归均实测通过：

1. **TRT8 vs TRT10 精度对齐**：全部 10 个核心模型（涵盖 Detect / Segment / Pose / OBB / Depth）逐图比对目标数与框坐标 **100% 一致**，`YOLO26-Depth` 米制深度误差 `depth_mae = 0.000000 m`。
2. **`FP16-IO` vs `FP32-IO` 精度对齐**：6 路 nuScenes 实测 `depth_raw` 均值差仅 `0.00 ~ 0.01 m`。
3. **ModelOpt 显式 Q/DQ INT8 精度对齐**：`yolo26s` (`R=90.2%/P=94.9%/mIoU=0.972`)、`yolo26n-seg` (`R=97.8%/mIoU=0.968`)、`yolo26n-pose` (`R=93.8%/P=100%/mIoU=0.956`)、`yolo26n-obb` 航拍图 (`R=85.6%/P=93.9%/mIoU=0.955`) 均远超旧版隐式量化。
4. **双版本 42 话题全量 E2E 回归 + 视觉核查**：Stage 7/8 改造后分别在全 `FP16-IO`（TRT10 & TRT8）、**推荐混合部署（4×ModelOpt INT8 + Depth `FP16-IO`）**以及全 5 模型 ModelOpt INT8 上跑通全部 42 路全分辨率话题回归（`VERIFICATION_RESULT=PASS`），推荐混合部署实测 `depth_raw_1`（`min=5.58m / mean=22.45m / max=52.69m`）与全无损 `FP16-IO` 逐位 `0.00 m` 一致，全部 5 模型 100% 捕获整图 E2E CUDA Graph、0 回退。

---

## 5. 当前瓶颈分析与下一阶段提速空间

经过 Stage 1 → Stage 8 的系统化优化与 `xprobe` 硬件级核验，**软件侧（主机 CPU、驱动同步、L2 缓存争抢、Kernel 发射、帧内+帧尾同步气泡、显存拷贝）开销已榨干至物理极限**，并已完成主流 PTQ 量化落地：
- **进程总 CPU 仅 `0.43` 核**（0 忙等自旋，调度排队 `runqueue` 低至 **`2.7 ms`**）；
- **帧内模型间空泡 `15.4 µs`、帧尾 Grid 间空泡 `10.8 µs`、帧间衔接空泡 `15.5 µs`**，Stage 2 `gpu_vis` 阻塞仅 `0.1 ~ 0.2 ms`，GPU 满载忙碌率 **`100%`**；
- 当前主配置 [`config/multi_task.yaml`](../config/multi_task.yaml) 采用 **推荐混合部署组合（`det/seg/pose/obb` ModelOpt 显式 Q/DQ INT8 + `depth` 无损 `FP16-IO`）**，在兼顾 `depth_raw` 零测距误差的同时释放 INT8 算力与功耗红利。

如需进一步突破当前硬件算力/功耗墙，后续可选方向：

| 方向 | 实测 / 预计收益 | 权衡与适用场景 |
| :--- | :---: | :--- |
| **开启内置错帧调度（`OBB`/`Depth` `infer_interval: 2`）** | **已实测 `+54.9%`**（混合部署 `12.92 → 17.88 fps` @30W） | `depth_raw` 单帧 100% 无损，OBB/Depth 复用帧滞后 1 帧，1 行 YAML 配置即生效 |
| **QAT 量化感知训练（针对 `yolo26s` / `depth`）** | `yolo26s` 召回拉回 **`97%+`**，Depth 误差再降 2~3× | 需微调训练数据与数个 epoch QAT 训练 |
| **适度下调 OBB (`1024→768/640`) / Depth (`768→512`) 输入分辨率** | **`+20% ~ +35%`** | 需权衡训练分辨率与小目标/远距细节 |
| **部署至高 TDP 桌面级/车载 GPU（如 RTX 4080/4090、Orin AGX）** | **线性释放全套无损架构 + ModelOpt INT8 全部红利** | 脱离 30W/55W 笔记本功耗墙后，帧率随算力线性放大 |
