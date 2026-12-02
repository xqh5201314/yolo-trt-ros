#include "tasks/task_creators.hpp"
#include "tasks/yolo_types.hpp"

#include <algorithm>
#include <cctype>

#include "infer.hpp"

namespace yolo {

static std::string to_lower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return s;
}

bool is_model_task_supported(ModelVersion version, TaskType task) {
  switch (task) {
    case TaskType::Detect:
      switch (version) {
        case ModelVersion::V3:
        case ModelVersion::V5:
        case ModelVersion::V8:
        case ModelVersion::V10:
        case ModelVersion::V11:
        case ModelVersion::V12:
        case ModelVersion::V13:
        case ModelVersion::V26:
        case ModelVersion::X:
          return true;
        default:
          return false;
      }

    case TaskType::Segment:
    case TaskType::Pose:
    case TaskType::OBB:
      return version == ModelVersion::V8 || version == ModelVersion::V11 ||
             version == ModelVersion::V26;

    case TaskType::Depth:
      return version == ModelVersion::V26;

    default:
      return false;
  }
}

std::string supported_models_for_task(TaskType task) {
  switch (task) {
    case TaskType::Detect:
      return "YOLOv3, YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLOv12, YOLOv13, YOLO26";
    case TaskType::Segment:
      return "YOLOv8-Seg, YOLO11-Seg, YOLO26-Seg";
    case TaskType::Pose:
      return "YOLOv8-Pose, YOLO11-Pose, YOLO26-Pose";
    case TaskType::OBB:
      return "YOLOv8-OBB, YOLO11-OBB, YOLO26-OBB";
    case TaskType::Depth:
      return "YOLO26-Depth";
    default:
      return "";
  }
}

bool resolve_head_for_model(ModelVersion version, TaskType task, HeadType &out_head) {
  if (!is_model_task_supported(version, task)) return false;

  if (task == TaskType::Depth) {
    out_head = HeadType::Dense;
    return true;
  }

  switch (version) {
    case ModelVersion::V3:
    case ModelVersion::V5:
      out_head = HeadType::V5;
      return true;
    case ModelVersion::X:
      out_head = HeadType::X;
      return true;
    case ModelVersion::V8:
    case ModelVersion::V11:
    case ModelVersion::V12:
    case ModelVersion::V13:
      out_head = HeadType::V8;
      return true;
    case ModelVersion::V10:
    case ModelVersion::V26:
      out_head = HeadType::V26;
      return true;
    default:
      return false;
  }
}

std::shared_ptr<ITaskInfer> load(const ModelConfig &config) {
  ModelConfig effective = config;

  // Enforce strict YOLO model x task compatibility matrix when ModelVersion is provided
  if (effective.version != ModelVersion::Unknown) {
    if (!is_model_task_supported(effective.version, effective.task)) {
      INFO("Model %s does not support task %s. Supported YOLO models for %s: %s",
           version_name(effective.version), task_name(effective.task), task_name(effective.task),
           supported_models_for_task(effective.task).c_str());
      return nullptr;
    }
    resolve_head_for_model(effective.version, effective.task, effective.head);
  }

  switch (effective.task) {
    case TaskType::Detect:
      return create_detect_task(effective);
    case TaskType::Segment:
      return create_segment_task(effective);
    case TaskType::Pose:
      return create_pose_task(effective);
    case TaskType::OBB:
      return create_obb_task(effective);
    case TaskType::Depth:
      return create_depth_task(effective);
    default:
      INFO("Unsupported YOLO task type: %d", static_cast<int>(effective.task));
      return nullptr;
  }
}

const char *version_name(ModelVersion version) {
  switch (version) {
    case ModelVersion::V3:
      return "YOLOv3";
    case ModelVersion::V5:
      return "YOLOv5";
    case ModelVersion::V8:
      return "YOLOv8";
    case ModelVersion::V10:
      return "YOLOv10";
    case ModelVersion::V11:
      return "YOLO11";
    case ModelVersion::V12:
      return "YOLOv12";
    case ModelVersion::V13:
      return "YOLOv13";
    case ModelVersion::V26:
      return "YOLO26";
    case ModelVersion::X:
      return "YoloX";
    default:
      return "Unknown";
  }
}

const char *task_name(TaskType task) {
  switch (task) {
    case TaskType::Detect:
      return "Detect";
    case TaskType::Segment:
      return "Segment";
    case TaskType::Pose:
      return "Pose";
    case TaskType::OBB:
      return "OBB";
    case TaskType::Depth:
      return "Depth";
    default:
      return "Unknown";
  }
}

const char *head_name(HeadType head) {
  switch (head) {
    case HeadType::V5:
      return "V5";
    case HeadType::X:
      return "YoloX";
    case HeadType::V8:
      return "V8";
    case HeadType::V26:
      return "V26";
    case HeadType::Dense:
      return "Dense";
    default:
      return "Unknown";
  }
}

bool parse_model_version(const std::string &str, ModelVersion &out) {
  std::string s = to_lower(str);
  if (s == "v3" || s == "yolov3") {
    out = ModelVersion::V3;
    return true;
  }
  if (s == "v5" || s == "yolov5") {
    out = ModelVersion::V5;
    return true;
  }
  if (s == "v8" || s == "yolov8") {
    out = ModelVersion::V8;
    return true;
  }
  if (s == "v10" || s == "yolov10") {
    out = ModelVersion::V10;
    return true;
  }
  if (s == "v11" || s == "yolo11" || s == "yolov11") {
    out = ModelVersion::V11;
    return true;
  }
  if (s == "v12" || s == "yolo12" || s == "yolov12") {
    out = ModelVersion::V12;
    return true;
  }
  if (s == "v13" || s == "yolo13" || s == "yolov13") {
    out = ModelVersion::V13;
    return true;
  }
  if (s == "v26" || s == "yolo26" || s == "yolov26") {
    out = ModelVersion::V26;
    return true;
  }
  if (s == "x" || s == "yolox") {
    out = ModelVersion::X;
    return true;
  }
  return false;
}

bool parse_model_spec(const std::string &str, ModelVersion &out_version, TaskType &out_task,
                      bool &out_task_specified) {
  std::string s = to_lower(str);
  out_task_specified = false;

  // Support explicit suffixed names like "YOLOv8-Seg", "YOLO11-Pose", "YOLO26-OBB", "YOLO26-Depth"
  size_t dash = s.find('-');
  if (dash == std::string::npos) dash = s.find('_');
  if (dash != std::string::npos) {
    std::string ver_part = s.substr(0, dash);
    std::string task_part = s.substr(dash + 1);
    ModelVersion ver = ModelVersion::Unknown;
    TaskType t = TaskType::Detect;
    if (parse_model_version(ver_part, ver) && parse_task_type(task_part, t)) {
      out_version = ver;
      out_task = t;
      out_task_specified = true;
      return true;
    }
  }

  if (parse_model_version(s, out_version)) {
    out_task = TaskType::Detect;
    out_task_specified = false;
    return true;
  }
  return false;
}

bool parse_task_type(const std::string &str, TaskType &out) {
  std::string s = to_lower(str);
  if (s == "detect" || s == "det" || s == "detection") {
    out = TaskType::Detect;
    return true;
  }
  if (s == "segment" || s == "seg" || s == "segmentation" || s == "instance_segment") {
    out = TaskType::Segment;
    return true;
  }
  if (s == "pose" || s == "keypoint" || s == "keypoints") {
    out = TaskType::Pose;
    return true;
  }
  if (s == "obb" || s == "oriented" || s == "rotated") {
    out = TaskType::OBB;
    return true;
  }
  if (s == "depth" || s == "depth_map") {
    out = TaskType::Depth;
    return true;
  }
  return false;
}

bool parse_head_type(const std::string &str, HeadType &out) {
  std::string s = to_lower(str);
  if (s == "v3" || s == "v5" || s == "yolov3" || s == "yolov5") {
    out = HeadType::V5;
    return true;
  }
  if (s == "x" || s == "yolox") {
    out = HeadType::X;
    return true;
  }
  if (s == "v8" || s == "v11" || s == "v12" || s == "v13" || s == "yolov8" || s == "yolo11" ||
      s == "yolov11" || s == "yolo12" || s == "yolov12" || s == "yolo13" || s == "yolov13" ||
      s == "anchor_free") {
    out = HeadType::V8;
    return true;
  }
  if (s == "v10" || s == "v26" || s == "yolov10" || s == "yolo26" || s == "yolov26" ||
      s == "e2e" || s == "end2end") {
    out = HeadType::V26;
    return true;
  }
  if (s == "dense" || s == "depth") {
    out = HeadType::Dense;
    return true;
  }
  return false;
}

bool parse_output_layout(const std::string &str, OutputLayout &out) {
  std::string s = to_lower(str);
  if (s.empty() || s == "auto") {
    out = OutputLayout::Auto;
    return true;
  }
  if (s == "anchor_first" || s == "bnc" || s == "transposed") {
    out = OutputLayout::AnchorFirst;
    return true;
  }
  if (s == "channel_first" || s == "bcn" || s == "native") {
    out = OutputLayout::ChannelFirst;
    return true;
  }
  return false;
}

bool parse_obb_e2e_layout(const std::string &str, ObbE2ELayout &out) {
  std::string s = to_lower(str);
  if (s.empty() || s == "xywh_conf_cls_angle") {
    out = ObbE2ELayout::XYWH_CONF_CLS_ANGLE;
    return true;
  }
  if (s == "xywh_angle_conf_cls") {
    out = ObbE2ELayout::XYWH_ANGLE_CONF_CLS;
    return true;
  }
  if (s == "xywh_angle_cls_conf") {
    out = ObbE2ELayout::XYWH_ANGLE_CLS_CONF;
    return true;
  }
  return false;
}

}  // namespace yolo
