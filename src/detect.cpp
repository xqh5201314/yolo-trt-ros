#include <cuda_runtime.h>
#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <message_filters/subscriber.h>
#include <message_filters/sync_policies/approximate_time.h>
#include <message_filters/synchronizer.h>
#include <ros/package.h>
#include <ros/ros.h>
#include <sensor_msgs/CompressedImage.h>
#include <sensor_msgs/Image.h>
#include <xmlrpcpp/XmlRpcValue.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <memory>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include "cpm.hpp"
#include "infer.hpp"
#include "yolo.hpp"

namespace {

constexpr int kNumCameras = 6;

// ============================================================================
// 5-Task OpenCV Visualizer (Detect / Segment / Pose / OBB / Depth)
// ============================================================================

std::tuple<uint8_t, uint8_t, uint8_t> hsv2bgr(float h, float s, float v) {
  const int h_i = static_cast<int>(h * 6);
  const float f = h * 6 - h_i;
  const float p = v * (1 - s);
  const float q = v * (1 - f * s);
  const float t = v * (1 - (1 - f) * s);
  float r, g, b;
  switch (h_i) {
    case 0: r = v; g = t; b = p; break;
    case 1: r = q; g = v; b = p; break;
    case 2: r = p; g = v; b = t; break;
    case 3: r = p; g = q; b = v; break;
    case 4: r = t; g = p; b = v; break;
    case 5: r = v; g = p; b = q; break;
    default: r = 1; g = 1; b = 1; break;
  }
  return std::make_tuple(static_cast<uint8_t>(b * 255), static_cast<uint8_t>(g * 255),
                         static_cast<uint8_t>(r * 255));
}

std::tuple<uint8_t, uint8_t, uint8_t> random_color(int id) {
  float h_plane = ((((unsigned int)id << 2) ^ 0x937151) % 100) / 100.0f;
  float s_plane = ((((unsigned int)id << 3) ^ 0x315793) % 100) / 100.0f;
  return hsv2bgr(h_plane, s_plane, 1);
}

struct VisualizeOptions {
  float mask_threshold = 0.5f;
  float mask_alpha = 0.45f;
  float keypoint_threshold = 0.5f;
  float depth_min = 0.0f;  // If depth_max > depth_min, clip to [depth_min, depth_max]
  float depth_max = 0.0f;  // Otherwise auto min-max normalize per frame
  int depth_colormap = cv::COLORMAP_TURBO;
};

const char *kCocoLabels[] = {
    "person",        "bicycle",      "car",           "motorcycle",    "airplane",
    "bus",           "train",        "truck",         "boat",          "traffic light",
    "fire hydrant",  "stop sign",    "parking meter", "bench",         "bird",
    "cat",           "dog",          "horse",         "sheep",         "cow",
    "elephant",      "bear",         "zebra",         "giraffe",       "backpack",
    "umbrella",      "handbag",      "tie",           "suitcase",      "frisbee",
    "skis",          "snowboard",    "sports ball",   "kite",          "baseball bat",
    "baseball glove","skateboard",   "surfboard",     "tennis racket", "bottle",
    "wine glass",    "cup",          "fork",          "knife",         "spoon",
    "bowl",          "banana",       "apple",         "sandwich",      "orange",
    "broccoli",      "carrot",       "hot dog",       "pizza",         "donut",
    "cake",          "chair",        "couch",         "potted plant",  "bed",
    "dining table",  "toilet",       "tv",            "laptop",        "mouse",
    "remote",        "keyboard",     "cell phone",    "microwave",     "oven",
    "toaster",       "sink",         "refrigerator",  "book",          "clock",
    "vase",          "scissors",     "teddy bear",    "hair drier",    "toothbrush"};

constexpr int kNumCocoLabels = sizeof(kCocoLabels) / sizeof(kCocoLabels[0]);

const char *kDotaLabels[] = {
    "plane",            "ship",              "storage tank", "baseball diamond",
    "tennis court",     "basketball court",  "ground track field", "harbor",
    "bridge",           "large vehicle",     "small vehicle", "helicopter",
    "roundabout",       "soccer ball field", "swimming pool"};

constexpr int kNumDotaLabels = sizeof(kDotaLabels) / sizeof(kDotaLabels[0]);

// Standard COCO 17-keypoint skeleton (0-based indices)
const int kCocoSkeleton[][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12},
    {5, 6},   {5, 7},   {6, 8},   {7, 9},   {8, 10},  {1, 2},  {0, 1},
    {0, 2},   {1, 3},   {2, 4},   {3, 5},   {4, 6}};

constexpr int kNumCocoSkeleton = sizeof(kCocoSkeleton) / sizeof(kCocoSkeleton[0]);

std::string get_label_name(yolo::TaskType task, int class_label) {
  if (task == yolo::TaskType::OBB) {
    if (class_label >= 0 && class_label < kNumDotaLabels) return kDotaLabels[class_label];
  } else {
    if (class_label >= 0 && class_label < kNumCocoLabels) return kCocoLabels[class_label];
  }
  return "class_" + std::to_string(class_label);
}

void draw_label_tag(cv::Mat &image, int x, int y, const std::string &caption,
                    const cv::Scalar &color) {
  int baseline = 0;
  cv::Size text_size = cv::getTextSize(caption, cv::FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
  int top = std::max(0, y - text_size.height - 8);
  int left = std::max(0, std::min(image.cols - 1, x));
  int right = std::min(image.cols - 1, left + text_size.width + 8);
  int bottom = std::min(image.rows - 1, top + text_size.height + 8);
  cv::rectangle(image, cv::Point(left, top), cv::Point(right, bottom), color, -1);
  cv::putText(image, caption, cv::Point(left + 4, std::max(text_size.height, bottom - 4)),
              cv::FONT_HERSHEY_SIMPLEX, 0.7, cv::Scalar(0, 0, 0), 2, cv::LINE_AA);
}

void draw_detect_or_seg_or_pose(cv::Mat &image, const yolo::FrameResult &result,
                                const VisualizeOptions &opts) {
  const uint8_t mask_thresh_u8 =
      static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, opts.mask_threshold * 255.0f)));
  const float alpha = std::max(0.0f, std::min(1.0f, opts.mask_alpha));

  for (const auto &obj : result.objects) {
    uint8_t b, g, r;
    std::tie(b, g, r) = random_color(obj.class_label);
    cv::Scalar color(b, g, r);

    // 1. Instance segmentation mask overlay (if present)
    if (obj.mask && obj.mask->width > 0 && obj.mask->height > 0 && !obj.mask->data.empty()) {
      int x1 = std::max(0, std::min(image.cols - 1, obj.mask->left));
      int y1 = std::max(0, std::min(image.rows - 1, obj.mask->top));
      int x2 = std::max(0, std::min(image.cols, obj.mask->right));
      int y2 = std::max(0, std::min(image.rows, obj.mask->bottom));
      int roi_w = x2 - x1;
      int roi_h = y2 - y1;
      if (roi_w > 0 && roi_h > 0) {
        cv::Mat raw_mask(obj.mask->height, obj.mask->width, CV_8UC1,
                         const_cast<uint8_t *>(obj.mask->data.data()));
        cv::Mat resized_mask;
        cv::resize(raw_mask, resized_mask, cv::Size(roi_w, roi_h), 0, 0, cv::INTER_LINEAR);

        cv::Mat roi = image(cv::Rect(x1, y1, roi_w, roi_h));
        for (int row = 0; row < roi_h; ++row) {
          const uint8_t *mptr = resized_mask.ptr<uint8_t>(row);
          cv::Vec3b *iptr = roi.ptr<cv::Vec3b>(row);
          for (int col = 0; col < roi_w; ++col) {
            if (mptr[col] >= mask_thresh_u8) {
              iptr[col][0] = static_cast<uint8_t>(iptr[col][0] * (1.0f - alpha) + b * alpha);
              iptr[col][1] = static_cast<uint8_t>(iptr[col][1] * (1.0f - alpha) + g * alpha);
              iptr[col][2] = static_cast<uint8_t>(iptr[col][2] * (1.0f - alpha) + r * alpha);
            }
          }
        }
      }
    }

    // 2. Bounding box & label
    cv::rectangle(image, cv::Point(static_cast<int>(obj.left), static_cast<int>(obj.top)),
                  cv::Point(static_cast<int>(obj.right), static_cast<int>(obj.bottom)), color, 3);
    std::string name = get_label_name(result.task, obj.class_label);
    std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
    draw_label_tag(image, static_cast<int>(obj.left), static_cast<int>(obj.top), caption, color);

    // 3. Pose keypoints & skeleton (if present)
    if (!obj.keypoints.empty()) {
      const int num_kpts = static_cast<int>(obj.keypoints.size());
      if (num_kpts >= 17) {
        for (int e = 0; e < kNumCocoSkeleton; ++e) {
          int idx_a = kCocoSkeleton[e][0];
          int idx_b = kCocoSkeleton[e][1];
          if (idx_a < num_kpts && idx_b < num_kpts) {
            const auto &ka = obj.keypoints[idx_a];
            const auto &kb = obj.keypoints[idx_b];
            if (ka.confidence >= opts.keypoint_threshold &&
                kb.confidence >= opts.keypoint_threshold) {
              uint8_t lb, lg, lr;
              std::tie(lb, lg, lr) = random_color(e + 100);
              cv::line(image, cv::Point(static_cast<int>(ka.x), static_cast<int>(ka.y)),
                       cv::Point(static_cast<int>(kb.x), static_cast<int>(kb.y)),
                       cv::Scalar(lb, lg, lr), 2, cv::LINE_AA);
            }
          }
        }
      }
      for (int k = 0; k < num_kpts; ++k) {
        const auto &kp = obj.keypoints[k];
        if (kp.confidence >= opts.keypoint_threshold) {
          uint8_t kb, kg, kr;
          std::tie(kb, kg, kr) = random_color(k + 200);
          cv::circle(image, cv::Point(static_cast<int>(kp.x), static_cast<int>(kp.y)), 4,
                     cv::Scalar(kb, kg, kr), -1, cv::LINE_AA);
        }
      }
    }
  }
}

void draw_obb(cv::Mat &image, const yolo::FrameResult &result) {
  for (const auto &obj : result.objects) {
    uint8_t b, g, r;
    std::tie(b, g, r) = random_color(obj.class_label);
    cv::Scalar color(b, g, r);

    float angle_deg = obj.angle * 180.0f / static_cast<float>(CV_PI);
    cv::RotatedRect rrect(cv::Point2f(obj.cx, obj.cy), cv::Size2f(obj.width, obj.height),
                          angle_deg);
    cv::Point2f pts[4];
    rrect.points(pts);
    std::vector<cv::Point> poly(4);
    float min_x = pts[0].x, min_y = pts[0].y;
    for (int i = 0; i < 4; ++i) {
      poly[i] = cv::Point(static_cast<int>(std::lround(pts[i].x)),
                          static_cast<int>(std::lround(pts[i].y)));
      min_x = std::min(min_x, pts[i].x);
      min_y = std::min(min_y, pts[i].y);
    }
    cv::polylines(image, poly, true, color, 3, cv::LINE_AA);

    std::string name = get_label_name(yolo::TaskType::OBB, obj.class_label);
    std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
    draw_label_tag(image, static_cast<int>(min_x), static_cast<int>(min_y), caption, color);
  }
}

cv::Mat depth_to_raw_mat(const yolo::DepthResult &depth) {
  if (depth.width <= 0 || depth.height <= 0 ||
      depth.data.size() < static_cast<size_t>(depth.width) * depth.height) {
    return cv::Mat();
  }
  cv::Mat mat(depth.height, depth.width, CV_32FC1);
  std::memcpy(mat.data, depth.data.data(),
              static_cast<size_t>(depth.width) * depth.height * sizeof(float));
  return mat;
}

cv::Mat depth_to_color_mat(const yolo::DepthResult &depth,
                           const VisualizeOptions &opts = VisualizeOptions()) {
  if (depth.width <= 0 || depth.height <= 0 ||
      depth.data.size() < static_cast<size_t>(depth.width) * depth.height) {
    return cv::Mat();
  }

  float dmin = opts.depth_min;
  float dmax = opts.depth_max;
  if (!(dmax > dmin)) {
    dmin = std::numeric_limits<float>::max();
    dmax = std::numeric_limits<float>::lowest();
    for (float v : depth.data) {
      if (std::isfinite(v)) {
        dmin = std::min(dmin, v);
        dmax = std::max(dmax, v);
      }
    }
    if (!(dmax > dmin)) {
      dmin = 0.0f;
      dmax = 1.0f;
    }
  }

  float inv_range = 255.0f / (dmax - dmin);
  cv::Mat norm_u8(depth.height, depth.width, CV_8UC1);
  for (int y = 0; y < depth.height; ++y) {
    uint8_t *dst = norm_u8.ptr<uint8_t>(y);
    const float *src = depth.data.data() + static_cast<size_t>(y) * depth.width;
    for (int x = 0; x < depth.width; ++x) {
      float v = src[x];
      if (!std::isfinite(v)) {
        dst[x] = 0;
      } else {
        float scaled = (v - dmin) * inv_range;
        scaled = std::max(0.0f, std::min(255.0f, scaled));
        dst[x] = static_cast<uint8_t>(scaled + 0.5f);
      }
    }
  }

  cv::Mat color_bgr;
  cv::applyColorMap(norm_u8, color_bgr, opts.depth_colormap);
  return color_bgr;
}

void draw_frame_result(cv::Mat &image, const yolo::FrameResult &result,
                       const VisualizeOptions &opts = VisualizeOptions()) {
  if (image.empty()) return;
  if (result.task == yolo::TaskType::Depth) {
    if (result.depth) {
      cv::Mat color_depth = depth_to_color_mat(*result.depth, opts);
      if (!color_depth.empty()) {
        if (color_depth.size() != image.size()) {
          cv::resize(color_depth, image, image.size(), 0, 0, cv::INTER_LINEAR);
        } else {
          image = color_depth;
        }
      }
    }
    return;
  }

  if (result.task == yolo::TaskType::OBB) {
    draw_obb(image, result);
  } else {
    draw_detect_or_seg_or_pose(image, result, opts);
  }
}

struct ModelSlotConfig {
  std::string name = "default";
  yolo::ModelConfig model;
  VisualizeOptions vis;
  std::string output_topic_prefix = "detection_result";
  std::string depth_raw_topic_prefix = "depth_raw";
};

struct ModelSlot {
  ModelSlotConfig cfg;
  cudaStream_t stream = nullptr;
  cpm::Instance<yolo::FrameResult, yolo::Image, yolo::ITaskInfer> cpm;
  std::vector<ros::Publisher> vis_pubs;
  std::vector<ros::Publisher> depth_raw_pubs;

  ~ModelSlot() {
    cpm.stop();
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

bool xmlrpc_get_string(XmlRpc::XmlRpcValue &dict, const std::string &key, std::string &out) {
  if (!dict.hasMember(key)) return false;
  if (dict[key].getType() != XmlRpc::XmlRpcValue::TypeString) return false;
  out = static_cast<std::string>(dict[key]);
  return true;
}

bool xmlrpc_get_double(XmlRpc::XmlRpcValue &dict, const std::string &key, double &out) {
  if (!dict.hasMember(key)) return false;
  auto t = dict[key].getType();
  if (t == XmlRpc::XmlRpcValue::TypeDouble) {
    out = static_cast<double>(dict[key]);
    return true;
  }
  if (t == XmlRpc::XmlRpcValue::TypeInt) {
    out = static_cast<double>(static_cast<int>(dict[key]));
    return true;
  }
  return false;
}

bool xmlrpc_get_int(XmlRpc::XmlRpcValue &dict, const std::string &key, int &out) {
  if (!dict.hasMember(key)) return false;
  if (dict[key].getType() != XmlRpc::XmlRpcValue::TypeInt) return false;
  out = static_cast<int>(dict[key]);
  return true;
}

bool xmlrpc_get_bool(XmlRpc::XmlRpcValue &dict, const std::string &key, bool &out) {
  if (!dict.hasMember(key)) return false;
  if (dict[key].getType() != XmlRpc::XmlRpcValue::TypeBoolean) return false;
  out = static_cast<bool>(dict[key]);
  return true;
}

std::string default_topic_prefix(yolo::TaskType task, const std::string &name, bool multi_model) {
  if (!multi_model && task == yolo::TaskType::Detect) return "detection_result";
  if (!name.empty() && name != "default") return name + "_result";
  switch (task) {
    case yolo::TaskType::Detect:
      return "detection_result";
    case yolo::TaskType::Segment:
      return "segment_result";
    case yolo::TaskType::Pose:
      return "pose_result";
    case yolo::TaskType::OBB:
      return "obb_result";
    case yolo::TaskType::Depth:
      return "depth_vis";
    default:
      return "detection_result";
  }
}

// Resolves (yolo_type / model_spec, optional explicit task_str) against the strict YOLO matrix.
bool resolve_version_and_task(const std::string &model_str, bool has_explicit_task,
                              const std::string &task_str, yolo::ModelVersion &out_version,
                              yolo::TaskType &out_task, yolo::HeadType &out_head,
                              const std::string &ctx_label) {
  yolo::TaskType explicit_task = yolo::TaskType::Detect;
  if (has_explicit_task && !yolo::parse_task_type(task_str, explicit_task)) {
    ROS_ERROR("%s has unknown task_type: %s", ctx_label.c_str(), task_str.c_str());
    return false;
  }

  yolo::ModelVersion ver = yolo::ModelVersion::Unknown;
  yolo::TaskType spec_task = yolo::TaskType::Detect;
  bool spec_has_task = false;
  if (yolo::parse_model_spec(model_str, ver, spec_task, spec_has_task)) {
    out_version = ver;
    if (spec_has_task) {
      if (has_explicit_task && explicit_task != spec_task) {
        ROS_ERROR("%s task conflict: task='%s' vs model='%s' (%s)", ctx_label.c_str(),
                  task_str.c_str(), model_str.c_str(), yolo::task_name(spec_task));
        return false;
      }
      out_task = spec_task;
    } else {
      out_task = has_explicit_task ? explicit_task : yolo::TaskType::Detect;
    }
  } else if (has_explicit_task && explicit_task == yolo::TaskType::Depth &&
             (model_str == "dense" || model_str == "depth")) {
    out_version = yolo::ModelVersion::V26;
    out_task = yolo::TaskType::Depth;
  } else {
    ROS_ERROR("%s has unknown yolo_type/model: %s", ctx_label.c_str(), model_str.c_str());
    return false;
  }

  if (!yolo::resolve_head_for_model(out_version, out_task, out_head)) {
    ROS_ERROR("%s: Model %s does not support task %s. Supported YOLO models for %s: %s",
              ctx_label.c_str(), yolo::version_name(out_version), yolo::task_name(out_task),
              yolo::task_name(out_task), yolo::supported_models_for_task(out_task).c_str());
    return false;
  }
  return true;
}

bool parse_slot_from_xmlrpc(XmlRpc::XmlRpcValue &entry, size_t idx, ModelSlotConfig &out) {
  if (entry.getType() != XmlRpc::XmlRpcValue::TypeStruct) {
    ROS_ERROR("models[%zu] must be a YAML map/struct.", idx);
    return false;
  }

  out = ModelSlotConfig();
  out.name = "model_" + std::to_string(idx);
  xmlrpc_get_string(entry, "name", out.name);
  std::string ctx = "models[" + std::to_string(idx) + "] (" + out.name + ")";

  if (!xmlrpc_get_string(entry, "engine_file", out.model.engine_file) ||
      out.model.engine_file.empty()) {
    ROS_ERROR("%s is missing 'engine_file'.", ctx.c_str());
    return false;
  }

  std::string task_str;
  bool has_task = xmlrpc_get_string(entry, "task", task_str) ||
                  xmlrpc_get_string(entry, "task_type", task_str);

  std::string model_str = "YOLO26";
  if (!xmlrpc_get_string(entry, "model", model_str) &&
      !xmlrpc_get_string(entry, "yolo_type", model_str) &&
      !xmlrpc_get_string(entry, "head_type", model_str)) {
    model_str = "YOLO26";
  }

  if (!resolve_version_and_task(model_str, has_task, task_str, out.model.version, out.model.task,
                                out.model.head, ctx)) {
    return false;
  }

  std::string layout_str = "auto";
  if (xmlrpc_get_string(entry, "output_layout", layout_str)) {
    if (!yolo::parse_output_layout(layout_str, out.model.layout)) {
      ROS_ERROR("%s has unknown output_layout: %s", ctx.c_str(), layout_str.c_str());
      return false;
    }
  }

  std::string obb_layout_str = "xywh_conf_cls_angle";
  if (xmlrpc_get_string(entry, "obb_e2e_layout", obb_layout_str)) {
    if (!yolo::parse_obb_e2e_layout(obb_layout_str, out.model.obb_e2e_layout)) {
      ROS_ERROR("%s has unknown obb_e2e_layout: %s", ctx.c_str(), obb_layout_str.c_str());
      return false;
    }
  }

  double v = 0.0;
  if (xmlrpc_get_double(entry, "confidence_threshold", v))
    out.model.confidence_threshold = static_cast<float>(v);
  else
    out.model.confidence_threshold = 0.3f;

  if (xmlrpc_get_double(entry, "nms_threshold", v))
    out.model.nms_threshold = static_cast<float>(v);
  else
    out.model.nms_threshold = 0.45f;

  if (xmlrpc_get_double(entry, "mask_threshold", v)) {
    out.model.mask_threshold = static_cast<float>(v);
    out.vis.mask_threshold = static_cast<float>(v);
  }
  if (xmlrpc_get_double(entry, "mask_alpha", v)) out.vis.mask_alpha = static_cast<float>(v);

  if (xmlrpc_get_double(entry, "keypoint_threshold", v)) {
    out.model.keypoint_threshold = static_cast<float>(v);
    out.vis.keypoint_threshold = static_cast<float>(v);
  }

  if (xmlrpc_get_double(entry, "depth_min", v)) out.vis.depth_min = static_cast<float>(v);
  if (xmlrpc_get_double(entry, "depth_max", v)) out.vis.depth_max = static_cast<float>(v);

  xmlrpc_get_int(entry, "num_classes", out.model.num_classes);
  xmlrpc_get_int(entry, "num_keypoints", out.model.num_keypoints);
  xmlrpc_get_int(entry, "keypoint_dim", out.model.keypoint_dim);
  xmlrpc_get_int(entry, "depth_output_width", out.model.depth_output_width);
  xmlrpc_get_int(entry, "depth_output_height", out.model.depth_output_height);
  xmlrpc_get_bool(entry, "depth_is_metric", out.model.depth_is_metric);
  xmlrpc_get_bool(entry, "use_cuda_graph", out.model.use_cuda_graph);

  out.output_topic_prefix = default_topic_prefix(out.model.task, out.name, true);
  xmlrpc_get_string(entry, "output_topic_prefix", out.output_topic_prefix);
  out.depth_raw_topic_prefix = (out.name != "default") ? (out.name + "_raw") : "depth_raw";
  xmlrpc_get_string(entry, "depth_raw_topic_prefix", out.depth_raw_topic_prefix);

  return true;
}

}  // namespace

class YoloDetectNode {
 public:
  YoloDetectNode(const std::vector<ModelSlotConfig> &slot_configs, bool save_output,
                 bool combine_overlay)
      : nh_(),
        it_(nh_),
        save_output_(save_output),
        combine_overlay_(combine_overlay),
        single_model_mode_(slot_configs.size() == 1) {
    if (slot_configs.empty()) {
      ROS_ERROR("No models configured.");
      ros::shutdown();
      return;
    }

    if (cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking) != cudaSuccess) {
      ROS_ERROR("Failed to create CUDA upload stream.");
      ros::shutdown();
      return;
    }
    shared_gpu_inputs_.clear();
    shared_gpu_inputs_.reserve(kNumCameras);
    for (int c = 0; c < kNumCameras; ++c) {
      shared_gpu_inputs_.push_back(std::make_unique<trt::Memory<uint8_t>>());
    }

    for (const auto &cfg : slot_configs) {
      auto slot = std::make_unique<ModelSlot>();
      slot->cfg = cfg;
      if (cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking) != cudaSuccess) {
        ROS_ERROR("Failed to create CUDA stream for model '%s'.", cfg.name.c_str());
        slots_.clear();
        ros::shutdown();
        return;
      }

      const yolo::ModelConfig model_cfg = cfg.model;
      bool started =
          slot->cpm.start([model_cfg]() { return yolo::load(model_cfg); }, kNumCameras, slot->stream);
      if (!started) {
        ROS_ERROR("Failed to load model '%s' (task=%s, head=%s, engine=%s).", cfg.name.c_str(),
                  yolo::task_name(cfg.model.task), yolo::head_name(cfg.model.head),
                  cfg.model.engine_file.c_str());
        slots_.clear();
        ros::shutdown();
        return;
      }

      slot->vis_pubs.reserve(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        std::string topic = cfg.output_topic_prefix + "_" + std::to_string(c + 1);
        slot->vis_pubs.push_back(nh_.advertise<sensor_msgs::Image>(topic, 1));
      }
      if (cfg.model.task == yolo::TaskType::Depth) {
        slot->depth_raw_pubs.reserve(kNumCameras);
        for (int c = 0; c < kNumCameras; ++c) {
          std::string topic = cfg.depth_raw_topic_prefix + "_" + std::to_string(c + 1);
          slot->depth_raw_pubs.push_back(nh_.advertise<sensor_msgs::Image>(topic, 1));
        }
      }

      ROS_INFO("Loaded model '%s': model=%s, task=%s, head=%s, engine=%s, vis_topic=%s_{1..6}",
               cfg.name.c_str(), yolo::version_name(cfg.model.version),
               yolo::task_name(cfg.model.task), yolo::head_name(cfg.model.head),
               cfg.model.engine_file.c_str(), cfg.output_topic_prefix.c_str());
      slots_.push_back(std::move(slot));
    }

    if (combine_overlay_) {
      combined_pubs_.reserve(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        combined_pubs_.push_back(
            nh_.advertise<sensor_msgs::Image>("combined_result_" + std::to_string(c + 1), 1));
      }
    }

    // 初始化六个图像主题的订阅者，订阅的是压缩图像类型
    sub1_.subscribe(nh_, "front_120/src_rgb/compressed", 1);
    sub2_.subscribe(nh_, "left_front/src_rgb/compressed", 1);
    sub3_.subscribe(nh_, "left_rear/src_rgb/compressed", 1);
    sub4_.subscribe(nh_, "rear/src_rgb/compressed", 1);
    sub5_.subscribe(nh_, "right_front/src_rgb/compressed", 1);
    sub6_.subscribe(nh_, "right_rear/src_rgb/compressed", 1);

    // 设置同步器去同步六个图像主题
    sync_.reset(new Sync(MySyncPolicy(10), sub1_, sub2_, sub3_, sub4_, sub5_, sub6_));
    sync_->registerCallback(boost::bind(&YoloDetectNode::callback, this, _1, _2, _3, _4, _5, _6));
    initialized_ = true;
  }

  ~YoloDetectNode() {
    sync_.reset();
    slots_.clear();
    shared_gpu_inputs_.clear();
    if (upload_stream_ != nullptr) {
      cudaStreamDestroy(upload_stream_);
      upload_stream_ = nullptr;
    }
  }

  bool is_ok() const { return initialized_ && !slots_.empty(); }

  void callback(const sensor_msgs::CompressedImageConstPtr &img1,
                const sensor_msgs::CompressedImageConstPtr &img2,
                const sensor_msgs::CompressedImageConstPtr &img3,
                const sensor_msgs::CompressedImageConstPtr &img4,
                const sensor_msgs::CompressedImageConstPtr &img5,
                const sensor_msgs::CompressedImageConstPtr &img6) {
    if (!is_ok()) return;

    const std::vector<sensor_msgs::CompressedImageConstPtr> input_images = {
        img1, img2, img3, img4, img5, img6};
    std::vector<cv::Mat> images;
    images.reserve(kNumCameras);

    try {
      for (size_t i = 0; i < input_images.size(); ++i) {
        const auto &img = input_images[i];
        if (!img) {
          ROS_WARN("Received null image pointer at camera index %zu", i);
          return;
        }
        cv_bridge::CvImagePtr cv_ptr =
            cv_bridge::toCvCopy(img, sensor_msgs::image_encodings::BGR8);
        if (!cv_ptr || cv_ptr->image.empty()) {
          ROS_WARN("Decoded empty image at camera index %zu", i);
          return;
        }
        images.push_back(cv_ptr->image.isContinuous() ? cv_ptr->image : cv_ptr->image.clone());
      }
    } catch (cv_bridge::Exception &e) {
      ROS_ERROR("cv_bridge exception: %s", e.what());
      return;
    }

    if (static_cast<int>(images.size()) != kNumCameras) {
      ROS_WARN("Received %zu images instead of %d", images.size(), kNumCameras);
      return;
    }

    // 共享 GPU 图像上传：6 路原始 BGR8 图像仅上传一次，所有并发模型直接共享显存指针
    std::vector<yolo::Image> yoloimages;
    yoloimages.reserve(kNumCameras);
    for (int i = 0; i < kNumCameras; ++i) {
      size_t nbytes = static_cast<size_t>(images[i].cols) * images[i].rows * 3;
      uint8_t *host_buf = shared_gpu_inputs_[i]->cpu(nbytes);
      uint8_t *gpu_buf = shared_gpu_inputs_[i]->gpu(nbytes);
      std::memcpy(host_buf, images[i].data, nbytes);
      cudaError_t err =
          cudaMemcpyAsync(gpu_buf, host_buf, nbytes, cudaMemcpyHostToDevice, upload_stream_);
      if (err != cudaSuccess) {
        ROS_ERROR("Shared H2D cudaMemcpyAsync failed: %s", cudaGetErrorString(err));
        return;
      }
      yoloimages.emplace_back(images[i].data, images[i].cols, images[i].rows, gpu_buf);
    }
    if (cudaStreamSynchronize(upload_stream_) != cudaSuccess) {
      ROS_ERROR("Shared upload stream synchronize failed.");
      return;
    }

    // 并发派发到所有模型（单模型或 N 模型独立线程 + 独立 CUDA Stream 并行）
    std::vector<std::vector<std::shared_future<yolo::FrameResult>>> all_futures(slots_.size());
    for (size_t s = 0; s < slots_.size(); ++s) {
      all_futures[s] = slots_[s]->cpm.commits(yoloimages);
    }

    // 收集全部模型的推理结果
    std::vector<std::vector<yolo::FrameResult>> all_results(slots_.size());
    for (size_t s = 0; s < slots_.size(); ++s) {
      all_results[s].reserve(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        all_results[s].push_back(all_futures[s][c].get());
      }
    }

    // 按需准备落盘目录（毫秒级时间戳 + 线程安全 localtime_r）
    std::string base_output_dir;
    if (save_output_) {
      auto now = std::chrono::system_clock::now();
      auto ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()) % 1000;
      std::time_t time_now = std::chrono::system_clock::to_time_t(now);
      std::tm tm_now{};
      localtime_r(&time_now, &tm_now);
      std::stringstream ss;
      ss << std::put_time(&tm_now, "%Y-%m-%d_%H-%M-%S") << '_' << std::setw(3)
         << std::setfill('0') << ms.count();

      std::string package_path = ros::package::getPath("yolo_trt_ros");
      if (!package_path.empty()) {
        base_output_dir = package_path + "/output/" + ss.str();
        std::error_code ec;
        std::filesystem::create_directories(base_output_dir, ec);
        if (ec) {
          ROS_WARN("Failed to create output directory %s: %s", base_output_dir.c_str(),
                   ec.message().c_str());
          base_output_dir.clear();
        }
      } else {
        ROS_WARN_ONCE("Could not resolve package path for yolo_trt_ros; skipping image saving.");
      }
    }

    // 逐模型可视化与 ROS 发布
    for (size_t s = 0; s < slots_.size(); ++s) {
      const auto &slot = slots_[s];
      const auto &cfg = slot->cfg;

      std::string slot_save_dir;
      if (!base_output_dir.empty()) {
        slot_save_dir = single_model_mode_ ? base_output_dir : (base_output_dir + "/" + cfg.name);
        if (!single_model_mode_) {
          std::error_code ec;
          std::filesystem::create_directories(slot_save_dir, ec);
          if (ec) slot_save_dir.clear();
        }
      }

      for (int c = 0; c < kNumCameras; ++c) {
        const auto &res = all_results[s][c];
        const auto &header = input_images[c]->header;

        if (cfg.model.task == yolo::TaskType::Depth) {
          if (res.depth) {
            // 1. 发布原始 32FC1 米制深度图
            cv::Mat raw_depth = depth_to_raw_mat(*res.depth);
            if (!raw_depth.empty()) {
              sensor_msgs::ImagePtr raw_msg =
                  cv_bridge::CvImage(header, sensor_msgs::image_encodings::TYPE_32FC1, raw_depth)
                      .toImageMsg();
              slot->depth_raw_pubs[c].publish(raw_msg);
            }
            // 2. 发布伪彩色深度可视化图
            cv::Mat color_depth = depth_to_color_mat(*res.depth, cfg.vis);
            if (!color_depth.empty()) {
              if (!slot_save_dir.empty()) {
                std::string fn = slot_save_dir + "/depth_vis_camera" + std::to_string(c + 1) + ".jpg";
                cv::imwrite(fn, color_depth);
              }
              sensor_msgs::ImagePtr vis_msg =
                  cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, color_depth)
                      .toImageMsg();
              slot->vis_pubs[c].publish(vis_msg);
            }
          }
        } else {
          cv::Mat vis_img = images[c].clone();
          draw_frame_result(vis_img, res, cfg.vis);
          if (!slot_save_dir.empty()) {
            std::string fn =
                slot_save_dir + "/detection_result_camera" + std::to_string(c + 1) + ".jpg";
            cv::imwrite(fn, vis_img);
          }
          sensor_msgs::ImagePtr img_msg =
              cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, vis_img).toImageMsg();
          slot->vis_pubs[c].publish(img_msg);
        }
      }
    }

    // 可选：多模型叠加可视化输出（将所有非 Depth 任务绘制在同一张相机图上）
    if (combine_overlay_ && !combined_pubs_.empty()) {
      for (int c = 0; c < kNumCameras; ++c) {
        cv::Mat combined = images[c].clone();
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
          draw_frame_result(combined, all_results[s][c], slots_[s]->cfg.vis);
        }
        sensor_msgs::ImagePtr combined_msg =
            cv_bridge::CvImage(input_images[c]->header, sensor_msgs::image_encodings::BGR8,
                               combined)
                .toImageMsg();
        combined_pubs_[c].publish(combined_msg);
      }
    }
  }

 private:
  ros::NodeHandle nh_;
  image_transport::ImageTransport it_;

  message_filters::Subscriber<sensor_msgs::CompressedImage> sub1_;
  message_filters::Subscriber<sensor_msgs::CompressedImage> sub2_;
  message_filters::Subscriber<sensor_msgs::CompressedImage> sub3_;
  message_filters::Subscriber<sensor_msgs::CompressedImage> sub4_;
  message_filters::Subscriber<sensor_msgs::CompressedImage> sub5_;
  message_filters::Subscriber<sensor_msgs::CompressedImage> sub6_;

  typedef message_filters::sync_policies::ApproximateTime<
      sensor_msgs::CompressedImage, sensor_msgs::CompressedImage, sensor_msgs::CompressedImage,
      sensor_msgs::CompressedImage, sensor_msgs::CompressedImage, sensor_msgs::CompressedImage>
      MySyncPolicy;
  typedef message_filters::Synchronizer<MySyncPolicy> Sync;
  boost::shared_ptr<Sync> sync_;

  std::vector<std::unique_ptr<ModelSlot>> slots_;
  std::vector<std::unique_ptr<trt::Memory<uint8_t>>> shared_gpu_inputs_;
  cudaStream_t upload_stream_ = nullptr;
  std::vector<ros::Publisher> combined_pubs_;

  bool save_output_ = false;
  bool combine_overlay_ = false;
  bool single_model_mode_ = true;
  bool initialized_ = false;
};

int main(int argc, char **argv) {
  ros::init(argc, argv, "yolo_trt");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");

  auto get_param = [&](const std::string &name, auto &value, const auto &default_value) {
    if (!pnh.getParam(name, value)) {
      nh.param(name, value, default_value);
    }
  };

  bool save_output = false;
  bool combine_overlay = false;
  get_param("save_output", save_output, false);
  get_param("combine_overlay", combine_overlay, false);

  std::vector<ModelSlotConfig> slot_configs;

  // 优先检查多模型配置列表 (~models 或全局 /models)
  XmlRpc::XmlRpcValue models_param;
  bool has_models_list =
      (pnh.getParam("models", models_param) || nh.getParam("models", models_param)) &&
      models_param.getType() == XmlRpc::XmlRpcValue::TypeArray && models_param.size() > 0;

  if (has_models_list) {
    for (int i = 0; i < models_param.size(); ++i) {
      ModelSlotConfig cfg;
      if (!parse_slot_from_xmlrpc(models_param[i], static_cast<size_t>(i), cfg)) {
        return -1;
      }
      slot_configs.push_back(std::move(cfg));
    }
  } else {
    // 单模型向后兼容模式
    ModelSlotConfig cfg;
    std::string task_str = "detect";
    std::string yolo_type_str = "V26";
    std::string layout_str = "auto";
    std::string obb_layout_str = "xywh_conf_cls_angle";
    double confidence_threshold = 0.3;
    double nms_threshold = 0.45;
    double mask_threshold = 0.5;
    double keypoint_threshold = 0.5;
    double depth_min = 0.0;
    double depth_max = 0.0;

    get_param("engine_file", cfg.model.engine_file,
              std::string("engine/detect/yolo26s/yolo26s_trt10.engine"));
    bool has_task_param = pnh.hasParam("task_type") || nh.hasParam("task_type");
    get_param("task_type", task_str, std::string("detect"));
    get_param("yolo_type", yolo_type_str, std::string("V26"));
    get_param("output_layout", layout_str, std::string("auto"));
    get_param("obb_e2e_layout", obb_layout_str, std::string("xywh_conf_cls_angle"));
    get_param("confidence_threshold", confidence_threshold, 0.3);
    get_param("nms_threshold", nms_threshold, 0.45);
    get_param("mask_threshold", mask_threshold, 0.5);
    get_param("keypoint_threshold", keypoint_threshold, 0.5);
    get_param("depth_min", depth_min, 0.0);
    get_param("depth_max", depth_max, 0.0);
    get_param("num_classes", cfg.model.num_classes, -1);
    get_param("num_keypoints", cfg.model.num_keypoints, -1);
    get_param("keypoint_dim", cfg.model.keypoint_dim, 3);
    get_param("depth_output_width", cfg.model.depth_output_width, 0);
    get_param("depth_output_height", cfg.model.depth_output_height, 0);
    get_param("depth_is_metric", cfg.model.depth_is_metric, true);
    get_param("use_cuda_graph", cfg.model.use_cuda_graph, false);

    if (!resolve_version_and_task(yolo_type_str, has_task_param, task_str, cfg.model.version,
                                  cfg.model.task, cfg.model.head, "single_model")) {
      return -1;
    }
    if (!yolo::parse_output_layout(layout_str, cfg.model.layout)) {
      ROS_ERROR("Unknown output_layout: %s", layout_str.c_str());
      return -1;
    }
    if (!yolo::parse_obb_e2e_layout(obb_layout_str, cfg.model.obb_e2e_layout)) {
      ROS_ERROR("Unknown obb_e2e_layout: %s", obb_layout_str.c_str());
      return -1;
    }

    cfg.model.confidence_threshold = static_cast<float>(confidence_threshold);
    cfg.model.nms_threshold = static_cast<float>(nms_threshold);
    cfg.model.mask_threshold = static_cast<float>(mask_threshold);
    cfg.model.keypoint_threshold = static_cast<float>(keypoint_threshold);
    cfg.vis.mask_threshold = static_cast<float>(mask_threshold);
    cfg.vis.keypoint_threshold = static_cast<float>(keypoint_threshold);
    cfg.vis.depth_min = static_cast<float>(depth_min);
    cfg.vis.depth_max = static_cast<float>(depth_max);

    std::string default_vis = default_topic_prefix(cfg.model.task, "default", false);
    get_param("output_topic_prefix", cfg.output_topic_prefix, default_vis);
    get_param("depth_raw_topic_prefix", cfg.depth_raw_topic_prefix, std::string("depth_raw"));

    slot_configs.push_back(std::move(cfg));
  }

  YoloDetectNode yolo_node(slot_configs, save_output, combine_overlay);
  if (!yolo_node.is_ok()) {
    return -1;
  }

  ros::spin();
  return 0;
}
