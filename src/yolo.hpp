#ifndef __YOLO_HPP__
#define __YOLO_HPP__

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

namespace yolo {

// ============================================================================
// Unified Multi-Task YOLO Types & API
// ============================================================================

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
  X = 11,  // Legacy YoloX detection compatibility
};

enum class TaskType : int {
  Detect = 0,
  Segment = 1,
  Pose = 2,
  OBB = 3,
  Depth = 4,
};

enum class HeadType : int {
  V5 = 0,     // Anchor + objectness: [cx, cy, w, h, obj, cls...] (V3 / V5)
  X = 1,      // YOLOX: Norm::None + [cx, cy, w, h, obj, cls...]
  V8 = 2,     // Anchor-free: [cx, cy, w, h, cls..., extra...] (V8 / V11 / V12 / V13)
  V26 = 3,    // End-to-End NMS-free: [box4, conf, cls, extra...] (V10 / V26)
  Dense = 4,  // Dense metric depth map head (YOLO26-Depth)
};

enum class OutputLayout : int {
  Auto = 0,          // Automatically infer AnchorFirst vs ChannelFirst from dims
  AnchorFirst = 1,   // [B, N, C] (transposed or end2end [B, 300, C])
  ChannelFirst = 2,  // [B, C, N] (native Ultralytics ONNX export)
};

enum class ObbE2ELayout : int {
  XYWH_CONF_CLS_ANGLE = 0,  // [cx, cy, w, h, confidence, class_label, angle] (YOLO26-OBB default)
  XYWH_ANGLE_CONF_CLS = 1,  // [cx, cy, w, h, angle, confidence, class_label]
  XYWH_ANGLE_CLS_CONF = 2,  // [cx, cy, w, h, angle, class_label, confidence]
};

struct Image {
  const void *bgrptr = nullptr;
  int width = 0, height = 0;
  const void *gpu_bgrptr = nullptr;  // Optional pre-uploaded GPU BGR8 pointer for multi-model sharing

  Image() = default;
  Image(const void *bgrptr, int width, int height, const void *gpu_bgrptr = nullptr)
      : bgrptr(bgrptr), width(width), height(height), gpu_bgrptr(gpu_bgrptr) {}

  static Image from_gpu(const void *gpu_bgrptr, int width, int height) {
    return Image(nullptr, width, height, gpu_bgrptr);
  }
};

struct Keypoint {
  float x = 0.0f;
  float y = 0.0f;
  float confidence = 0.0f;
};

struct MaskROI {
  int left = 0;    // ROI left in original image coordinates
  int top = 0;     // ROI top in original image coordinates
  int right = 0;   // ROI right in original image coordinates
  int bottom = 0;  // ROI bottom in original image coordinates
  int width = 0;   // Mask buffer width (proto-resolution ROI width)
  int height = 0;  // Mask buffer height (proto-resolution ROI height)
  std::vector<uint8_t> data;  // Probability map scaled to [0, 255]
};

struct ObjectResult {
  // Axis-aligned bounding box (Detect / Segment / Pose; enclosing AABB for OBB)
  float left = 0.0f;
  float top = 0.0f;
  float right = 0.0f;
  float bottom = 0.0f;

  // Oriented bounding box parameters (OBB, angle in radians)
  float cx = 0.0f;
  float cy = 0.0f;
  float width = 0.0f;
  float height = 0.0f;
  float angle = 0.0f;

  float confidence = 0.0f;
  int class_label = -1;

  // Task-specific payloads
  std::shared_ptr<MaskROI> mask;
  std::vector<Keypoint> keypoints;
};

struct DepthResult {
  int width = 0;
  int height = 0;
  bool is_metric = true;     // true: metric depth in meters (YOLO26-Depth)
  std::vector<float> data;   // Row-major H x W float32 depth map
};

struct FrameResult {
  TaskType task = TaskType::Detect;
  std::vector<ObjectResult> objects;   // Detect / Segment / Pose / OBB
  std::shared_ptr<DepthResult> depth;  // Depth (YOLO26-Depth)
};

struct ModelConfig {
  std::string engine_file;
  ModelVersion version = ModelVersion::Unknown;  // Enforces strict YOLO model x task matrix when set
  TaskType task = TaskType::Detect;
  HeadType head = HeadType::V26;
  OutputLayout layout = OutputLayout::Auto;
  ObbE2ELayout obb_e2e_layout = ObbE2ELayout::XYWH_CONF_CLS_ANGLE;

  float confidence_threshold = 0.25f;
  float nms_threshold = 0.45f;
  float mask_threshold = 0.5f;
  float keypoint_threshold = 0.5f;

  int num_classes = -1;    // -1: auto-infer from engine output shape (for Pose raw defaults to 1)
  int num_keypoints = -1;  // -1: auto-infer from engine output shape
  int keypoint_dim = 3;    // 3: (x, y, conf), 2: (x, y)

  int depth_output_width = 0;   // 0: restore to original image width
  int depth_output_height = 0;  // 0: restore to original image height
  bool depth_is_metric = true;

  bool use_cuda_graph = false;  // Enable Plan-A CUDA Graph capture/replay for TensorRT forward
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
  virtual InferTiming last_timing() const { return InferTiming{}; }
  virtual bool cuda_graph_active() const { return false; }
};

std::shared_ptr<ITaskInfer> load(const ModelConfig &config);

// Strict YOLO model x task support matrix:
//   Detect  : YOLOv3, YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLOv12, YOLOv13, YOLO26 (+ legacy X)
//   Segment : YOLOv8-Seg, YOLO11-Seg, YOLO26-Seg
//   Pose    : YOLOv8-Pose, YOLO11-Pose, YOLO26-Pose
//   OBB     : YOLOv8-OBB, YOLO11-OBB, YOLO26-OBB
//   Depth   : YOLO26-Depth
bool is_model_task_supported(ModelVersion version, TaskType task);
std::string supported_models_for_task(TaskType task);
bool resolve_head_for_model(ModelVersion version, TaskType task, HeadType &out_head);

const char *version_name(ModelVersion version);
const char *task_name(TaskType task);
const char *head_name(HeadType head);

bool parse_model_version(const std::string &str, ModelVersion &out);
bool parse_model_spec(const std::string &str, ModelVersion &out_version, TaskType &out_task,
                      bool &out_task_specified);
bool parse_task_type(const std::string &str, TaskType &out);
bool parse_head_type(const std::string &str, HeadType &out);
bool parse_output_layout(const std::string &str, OutputLayout &out);
bool parse_obb_e2e_layout(const std::string &str, ObbE2ELayout &out);

// ============================================================================
// Backward-Compatible Legacy Detection-Only API
// ============================================================================

enum class Type : int {
  V5 = 0,
  X = 1,
  V3 = 2,
  V8 = 5,
  V10 = 7,
  V11 = 8,
  V12 = 9,
  V13 = 10,
  V26 = 11,
};

struct Box {
  float left, top, right, bottom, confidence;
  int class_label;
  Box() = default;
  Box(float left, float top, float right, float bottom, float confidence, int class_label)
      : left(left),
        top(top),
        right(right),
        bottom(bottom),
        confidence(confidence),
        class_label(class_label) {}
};

typedef std::vector<Box> BoxArray;

class Infer {
 public:
  virtual ~Infer() = default;
  virtual BoxArray forward(const Image &image, void *stream = nullptr) = 0;
  virtual std::vector<BoxArray> forwards(const std::vector<Image> &images,
                                         void *stream = nullptr) = 0;
};

std::shared_ptr<Infer> load(const std::string &engine_file, Type type,
                            float confidence_threshold = 0.25f, float nms_threshold = 0.5f);

const char *type_name(Type type);
std::tuple<uint8_t, uint8_t, uint8_t> hsv2bgr(float h, float s, float v);
std::tuple<uint8_t, uint8_t, uint8_t> random_color(int id);

}  // namespace yolo

#endif  // __YOLO_HPP__
