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
  std::vector<float> data;  // Row-major H x W float32 metric depth (meters)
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

}  // namespace yolo

#endif  // __YOLO_HPP__
