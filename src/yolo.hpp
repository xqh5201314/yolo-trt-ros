#ifndef __YOLO_HPP__
#define __YOLO_HPP__

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace yolo {

enum class ModelVersion : int {
  Unknown = -1,
  V3 = 0,
  V5 = 1,
  V8 = 4,
  V10 = 6,
  V11 = 7,
  V12 = 8,
  V13 = 9,
  V26 = 10,
};

enum class TaskType : int {
  Detect = 0,
  Segment = 1,
  Pose = 2,
  OBB = 3,
  Depth = 4,
};

struct Image {
  const void *bgrptr = nullptr;
  int width = 0, height = 0;
  const void *gpu_bgrptr = nullptr;      // Optional pre-uploaded GPU BGR8 pointer for multi-model sharing
  const void *gpu_tensor_ptr = nullptr;  // Optional pre-built NCHW planar input slice (FP32 or FP16)

  Image() = default;
  Image(const void *bgrptr, int width, int height, const void *gpu_bgrptr = nullptr,
        const void *gpu_tensor_ptr = nullptr)
      : bgrptr(bgrptr),
        width(width),
        height(height),
        gpu_bgrptr(gpu_bgrptr),
        gpu_tensor_ptr(gpu_tensor_ptr) {}

  static Image from_gpu(const void *gpu_bgrptr, int width, int height) {
    return Image(nullptr, width, height, gpu_bgrptr, nullptr);
  }

  static Image from_gpu_tensor(const void *gpu_tensor_ptr, int width, int height,
                               const void *gpu_bgrptr = nullptr) {
    return Image(nullptr, width, height, gpu_bgrptr, gpu_tensor_ptr);
  }
};

struct Keypoint {
  float x = 0.0f;
  float y = 0.0f;
  float confidence = 0.0f;
};

struct MaskROI {
  int left = 0, top = 0, right = 0, bottom = 0;  // ROI in original image coordinates
  int width = 0, height = 0;                     // Proto-resolution mask dimensions
  std::vector<uint8_t> data;                     // Probability map scaled to [0, 255]
};

struct ObjectResult {
  // Axis-aligned bounding box (enclosing AABB for OBB)
  float left = 0.0f, top = 0.0f, right = 0.0f, bottom = 0.0f;

  // Oriented bounding box parameters (OBB, angle in radians)
  float cx = 0.0f, cy = 0.0f, width = 0.0f, height = 0.0f, angle = 0.0f;

  float confidence = 0.0f;
  int class_label = -1;

  std::shared_ptr<MaskROI> mask;
  std::vector<Keypoint> keypoints;
};

struct DepthResult {
  int width = 0, height = 0;
  std::vector<float> data;              // Row-major H x W float32 metric depth (meters)
  const float *gpu_data = nullptr;      // Full-res unletterboxed device pointer (when full-res enabled)
  const float *raw_gpu_data = nullptr;  // Model-resolution [raw_height x raw_width] device pointer
  int raw_width = 0, raw_height = 0;
  int net_width = 0, net_height = 0;
  float i2d[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
};

struct FrameResult {
  TaskType task = TaskType::Detect;
  std::vector<ObjectResult> objects;
  std::shared_ptr<DepthResult> depth;
};

struct ModelConfig {
  std::string engine_file;
  ModelVersion version = ModelVersion::V26;
  TaskType task = TaskType::Detect;
  float confidence_threshold = 0.25f;
  float nms_threshold = 0.45f;
  bool use_cuda_graph = false;
  bool depth_host_copy = true;  // false skips full-res D2H copy in DepthTask (keeps depth on GPU)
};

struct InferTiming {
  float preprocess_ms = 0.0f;
  float infer_ms = 0.0f;
  float postprocess_ms = 0.0f;
  float total_ms = 0.0f;
};

class ITaskInfer {
 public:
  virtual ~ITaskInfer() = default;
  virtual TaskType task_type() const = 0;
  virtual FrameResult forward(const Image &image, void *stream = nullptr) = 0;
  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) = 0;

  // Pipelined async batch API for zero-mid-sync single-stream multi-model execution: 流水线异步批处理API，用于零中间同步单流多模型执行
  //   1) enqueue_forwards() enqueues Pre + TRT + Post + D2H onto stream without syncing. 没有同步地排队Pre + TRT + Post + D2H到流上。
  //   2) prepare_stage2()   (only when needs_stage2() is true, e.g., Segment mask decode)
  //      waits on Stage-A's completion event and enqueues Stage-B GPU work without syncing.
  //   3) collect_forwards() waits on this task's completion event and unpacks CPU results.
  virtual bool enqueue_forwards(const std::vector<Image> &images, void *stream = nullptr) {
    (void)images;
    (void)stream;
    return false;
  }
  virtual bool needs_stage2() const { return false; }
  virtual void prepare_stage2(void *stream = nullptr) { (void)stream; }
  virtual std::vector<FrameResult> collect_forwards(void *stream = nullptr) {
    (void)stream;
    return {};
  }

  virtual InferTiming last_timing() const { return InferTiming{}; }
  virtual bool cuda_graph_active() const { return false; }
  virtual int input_width() const { return 0; }
  virtual int input_height() const { return 0; }
  virtual bool input_is_fp16() const { return false; }
  // For DepthTask: when false (and depth_host_copy is false), skips full-res unletterbox upsample
  // while keeping DepthResult::raw_gpu_data valid for zero-upsample GPU grid rendering.
  virtual void set_depth_full_res(bool enable) { (void)enable; }
};

std::shared_ptr<ITaskInfer> load(const ModelConfig &config);

// Runs the Ultralytics fused Letterbox preprocess kernel once for a batch of GPU BGR8 images,
// writing a contiguous [B, 3, net_h, net_w] planar tensor (FP32 or FP16) into out_gpu_tensor.
bool preprocess_batch_gpu(const std::vector<Image> &images, int net_w, int net_h,
                          bool output_fp16, void *out_gpu_tensor, void *stream = nullptr);

// Strict Ultralytics YOLO model x task matrix:
//   Detect  : YOLOv3, YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLOv12, YOLOv13, YOLO26
//   Segment : YOLOv8-Seg, YOLO11-Seg, YOLO26-Seg
//   Pose    : YOLOv8-Pose, YOLO11-Pose, YOLO26-Pose
//   OBB     : YOLOv8-OBB, YOLO11-OBB, YOLO26-OBB
//   Depth   : YOLO26-Depth
bool is_model_task_supported(ModelVersion version, TaskType task);
std::string supported_models_for_task(TaskType task);

const char *version_name(ModelVersion version);
const char *task_name(TaskType task);

bool parse_model_version(const std::string &str, ModelVersion &out);
bool parse_task_type(const std::string &str, TaskType &out);
bool parse_model_spec(const std::string &str, ModelVersion &out_version, TaskType &out_task,
                      bool &out_task_specified);

// ============================================================================
// GPU-Accelerated Batch JPEG Decode (nvJPEG) & Multi-Camera Grid Rendering
// ============================================================================

struct DecodedGpuImage {
  uint8_t *gpu_bgr = nullptr;  // Device BGR8 pointer owned by decoder until next decode_batch()
  int width = 0;
  int height = 0;
};

class IGpuJpegDecoder {
 public:
  virtual ~IGpuJpegDecoder() = default;

  // Number of independent ring-buffer slots (for overlapping decode with inference).
  virtual int num_buffers() const = 0;

  // Thread-safe single-camera GPU JPEG decode into (buf_idx, cam_idx) slot.
  // Each cam_idx owns an independent nvJPEG handle/state/CUDA stream, so callers may invoke
  // decode_camera() concurrently across cam_idx = 0..max_batch-1 from parallel CPU threads.
  virtual bool decode_camera(int buf_idx, int cam_idx, const uint8_t *bitstream, size_t length,
                             DecodedGpuImage &out_image) = 0;

  // Decodes a batch of compressed JPEG bitstreams directly to device BGR8 buffers (slot 0).
  // Returns false if any bitstream is unsupported (caller may fall back to CPU decode).
  virtual bool decode_batch(const std::vector<const uint8_t *> &bitstreams,
                            const std::vector<size_t> &lengths,
                            std::vector<DecodedGpuImage> &out_images,
                            void *stream = nullptr) = 0;
};

std::shared_ptr<IGpuJpegDecoder> create_gpu_jpeg_decoder(int max_batch = 6, int num_buffers = 1);

struct GridMaskOverlay {
  int cam_index = 0;
  int src_w = 0, src_h = 0;
  int roi_l = 0, roi_t = 0, roi_r = 0, roi_b = 0;
  int mask_w = 0, mask_h = 0;
  const uint8_t *mask_data = nullptr;
  uint8_t b = 0, g = 0, r = 0;
  uint8_t threshold_u8 = 128;
  uint8_t alpha_u8 = 115;
};
//  这个类用于渲染GPU上的BGR8图像和深度图，并将它们组合成一个网格图像。
//  它提供了两个方法：render_bgr_grid和render_depth_grid，分别用于渲染BGR8图像和深度图。
//  render_bgr_grid方法将多个GPU BGR8图像和Segment掩码渲染成一个网格图像，并将结果复制到host_grid_bgr中。
//  render_depth_grid方法将多个GPU深度图渲染成一个网格图像，并将结果复制到host_grid_bgr中。

struct RawDepthGridInput {
  const float *raw_gpu_data = nullptr;
  int raw_w = 0, raw_h = 0;
  int net_w = 0, net_h = 0;
  int src_w = 0, src_h = 0;
  float i2d[6] = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f};
};

class IGpuGridRenderer {
 public:
  virtual ~IGpuGridRenderer() = default;

  // Downscales N GPU BGR8 cameras into a (grid_rows * tile_h) x (grid_cols * tile_w) BGR8 grid,
  // blends Segment masks directly on GPU, and copies the compact mosaic into host_grid_bgr.
  virtual bool render_bgr_grid(const std::vector<Image> &gpu_images,
                               const std::vector<GridMaskOverlay> &masks, int grid_cols,
                               int grid_rows, int tile_w, int tile_h, uint8_t *host_grid_bgr,
                               void *stream = nullptr) = 0;

  // Downscales N GPU float32 depth maps on GPU, normalizes per camera (or clips to
  // [depth_min, depth_max] when depth_max > depth_min), applies Turbo colormap via constant-memory
  // LUT on GPU, and copies the compact BGR8 mosaic into host_grid_bgr.
  virtual bool render_depth_grid(const std::vector<const float *> &gpu_depths,
                                 const std::vector<int> &src_widths,
                                 const std::vector<int> &src_heights, float depth_min,
                                 float depth_max, int grid_cols, int grid_rows, int tile_w,
                                 int tile_h, uint8_t *host_grid_bgr,
                                 void *stream = nullptr) = 0;

  // Async ring-buffered API: enqueue BGR + Depth grids back-to-back without mid-sync or host
  // memcpy on the inference thread, then sync_grid_slot() + zero-copy read on the publish thread.
  virtual int num_grid_slots() const { return 1; }
  virtual bool enqueue_bgr_grid(int slot, const std::vector<Image> &gpu_images,
                                const std::vector<GridMaskOverlay> &masks, int grid_cols,
                                int grid_rows, int tile_w, int tile_h, void *stream = nullptr) {
    (void)slot;
    (void)gpu_images;
    (void)masks;
    (void)grid_cols;
    (void)grid_rows;
    (void)tile_w;
    (void)tile_h;
    (void)stream;
    return false;
  }
  virtual bool enqueue_depth_grid(int slot, const std::vector<const float *> &gpu_depths,
                                  const std::vector<int> &src_widths,
                                  const std::vector<int> &src_heights, float depth_min,
                                  float depth_max, int grid_cols, int grid_rows, int tile_w,
                                  int tile_h, void *stream = nullptr) {
    (void)slot;
    (void)gpu_depths;
    (void)src_widths;
    (void)src_heights;
    (void)depth_min;
    (void)depth_max;
    (void)grid_cols;
    (void)grid_rows;
    (void)tile_w;
    (void)tile_h;
    (void)stream;
    return false;
  }
  virtual bool enqueue_depth_grid_raw(int slot, const std::vector<RawDepthGridInput> &raw_depths,
                                      float depth_min, float depth_max, int grid_cols,
                                      int grid_rows, int tile_w, int tile_h,
                                      void *stream = nullptr) {
    (void)slot;
    (void)raw_depths;
    (void)depth_min;
    (void)depth_max;
    (void)grid_cols;
    (void)grid_rows;
    (void)tile_w;
    (void)tile_h;
    (void)stream;
    return false;
  }
  virtual bool record_grid_slot(int slot, void *stream = nullptr) {
    (void)slot;
    (void)stream;
    return false;
  }
  virtual bool sync_grid_slot(int slot) {
    (void)slot;
    return false;
  }
  virtual uint8_t *pinned_bgr_grid(int slot) {
    (void)slot;
    return nullptr;
  }
  virtual uint8_t *pinned_depth_grid(int slot) {
    (void)slot;
    return nullptr;
  }
};

std::shared_ptr<IGpuGridRenderer> create_gpu_grid_renderer();

}  // namespace yolo

#endif  // __YOLO_HPP__
