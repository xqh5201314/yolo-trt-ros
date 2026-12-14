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
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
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
  std::vector<std::string> labels;
  std::vector<std::pair<int, int>> skeleton;
};

std::string get_label_name(const VisualizeOptions &opts, int class_label) {
  if (class_label >= 0 && class_label < static_cast<int>(opts.labels.size())) {
    return opts.labels[class_label];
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
        const int a256 = static_cast<int>(alpha * 256.0f + 0.5f);
        const int ia256 = 256 - a256;
        const int b_term = static_cast<int>(b) * a256;
        const int g_term = static_cast<int>(g) * a256;
        const int r_term = static_cast<int>(r) * a256;
        for (int row = 0; row < roi_h; ++row) {
          const uint8_t *mptr = resized_mask.ptr<uint8_t>(row);
          cv::Vec3b *iptr = roi.ptr<cv::Vec3b>(row);
          for (int col = 0; col < roi_w; ++col) {
            if (mptr[col] >= mask_thresh_u8) {
              iptr[col][0] = static_cast<uint8_t>((iptr[col][0] * ia256 + b_term) >> 8);
              iptr[col][1] = static_cast<uint8_t>((iptr[col][1] * ia256 + g_term) >> 8);
              iptr[col][2] = static_cast<uint8_t>((iptr[col][2] * ia256 + r_term) >> 8);
            }
          }
        }
      }
    }

    // 2. Bounding box & label
    cv::rectangle(image, cv::Point(static_cast<int>(obj.left), static_cast<int>(obj.top)),
                  cv::Point(static_cast<int>(obj.right), static_cast<int>(obj.bottom)), color, 3);
    std::string name = get_label_name(opts, obj.class_label);
    std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
    draw_label_tag(image, static_cast<int>(obj.left), static_cast<int>(obj.top), caption, color);

    // 3. Pose keypoints & skeleton (if present)
    if (!obj.keypoints.empty()) {
      const int num_kpts = static_cast<int>(obj.keypoints.size());
      for (size_t e = 0; e < opts.skeleton.size(); ++e) {
        int idx_a = opts.skeleton[e].first;
        int idx_b = opts.skeleton[e].second;
        if (idx_a >= 0 && idx_b >= 0 && idx_a < num_kpts && idx_b < num_kpts) {
          const auto &ka = obj.keypoints[idx_a];
          const auto &kb = obj.keypoints[idx_b];
          if (ka.confidence >= opts.keypoint_threshold &&
              kb.confidence >= opts.keypoint_threshold) {
            uint8_t lb, lg, lr;
            std::tie(lb, lg, lr) = random_color(static_cast<int>(e) + 100);
            cv::line(image, cv::Point(static_cast<int>(ka.x), static_cast<int>(ka.y)),
                     cv::Point(static_cast<int>(kb.x), static_cast<int>(kb.y)),
                     cv::Scalar(lb, lg, lr), 2, cv::LINE_AA);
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

void draw_obb(cv::Mat &image, const yolo::FrameResult &result, const VisualizeOptions &opts) {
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

    std::string name = get_label_name(opts, obj.class_label);
    std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
    draw_label_tag(image, static_cast<int>(min_x), static_cast<int>(min_y), caption, color);
  }
}

cv::Mat depth_to_raw_view(const yolo::DepthResult &depth) {
  if (depth.width <= 0 || depth.height <= 0 ||
      depth.data.size() < static_cast<size_t>(depth.width) * depth.height) {
    return cv::Mat();
  }
  return cv::Mat(depth.height, depth.width, CV_32FC1, const_cast<float *>(depth.data.data()));
}

cv::Mat depth_mat_to_color(const cv::Mat &depth_32f,
                           const VisualizeOptions &opts = VisualizeOptions()) {
  if (depth_32f.empty()) return cv::Mat();
  double dmin = opts.depth_min;
  double dmax = opts.depth_max;
  if (!(dmax > dmin)) {
    cv::minMaxLoc(depth_32f, &dmin, &dmax);
    if (!(dmax > dmin) || !std::isfinite(dmin) || !std::isfinite(dmax)) {
      dmin = 0.0;
      dmax = 1.0;
    }
  }
  const double scale = 255.0 / (dmax - dmin);
  const double shift = -dmin * scale;
  cv::Mat norm_u8;
  depth_32f.convertTo(norm_u8, CV_8UC1, scale, shift);
  cv::Mat color_bgr;
  cv::applyColorMap(norm_u8, color_bgr, opts.depth_colormap);
  return color_bgr;
}

cv::Mat depth_to_color_mat(const yolo::DepthResult &depth,
                           const VisualizeOptions &opts = VisualizeOptions()) {
  return depth_mat_to_color(depth_to_raw_view(depth), opts);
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
    draw_obb(image, result, opts);
  } else {
    draw_detect_or_seg_or_pose(image, result, opts);
  }
}

constexpr int kGridCols = 2;
constexpr int kGridRows = 3;
constexpr int kGridTileW = 480;
constexpr int kGridTileH = 270;

void draw_grid_chrome(cv::Mat &grid) {
  static const char *kCamTitles[kNumCameras] = {
      "1: FRONT_120", "2: LEFT_FRONT",  "3: LEFT_REAR",
      "4: REAR",      "5: RIGHT_FRONT", "6: RIGHT_REAR"};
  for (int c = 0; c < kNumCameras; ++c) {
    int r = c / kGridCols;
    int col = c % kGridCols;
    cv::Mat roi = grid(cv::Rect(col * kGridTileW, r * kGridTileH, kGridTileW, kGridTileH));
    cv::rectangle(roi, cv::Point(0, 0), cv::Point(155, 22), cv::Scalar(15, 15, 15), -1);
    cv::putText(roi, kCamTitles[c], cv::Point(6, 15), cv::FONT_HERSHEY_SIMPLEX, 0.48,
                cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
    cv::rectangle(roi, cv::Point(0, 0), cv::Point(kGridTileW - 1, kGridTileH - 1),
                  cv::Scalar(70, 70, 70), 1);
  }
}

void draw_compact_label_tag(cv::Mat &image, int x, int y, const std::string &caption,
                            const cv::Scalar &color) {
  int baseline = 0;
  cv::Size text_size = cv::getTextSize(caption, cv::FONT_HERSHEY_SIMPLEX, 0.36, 1, &baseline);
  int top = std::max(0, y - text_size.height - 4);
  int left = std::max(0, std::min(image.cols - 1, x));
  int right = std::min(image.cols - 1, left + text_size.width + 4);
  int bottom = std::min(image.rows - 1, top + text_size.height + 4);
  cv::rectangle(image, cv::Point(left, top), cv::Point(right, bottom), color, -1);
  cv::putText(image, caption, cv::Point(left + 2, std::max(text_size.height, bottom - 2)),
              cv::FONT_HERSHEY_SIMPLEX, 0.36, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
}

// Draws boxes, OBBs, pose skeletons and labels directly onto a downscaled grid tile on CPU
// (Segment masks are already alpha-blended on GPU prior to this step).
void draw_scaled_vectors_on_tile(cv::Mat &tile, const yolo::FrameResult &result,
                                 const VisualizeOptions &opts, float sx, float sy) {
  if (result.task == yolo::TaskType::Depth) return;

  if (result.task == yolo::TaskType::OBB) {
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
      float min_x = pts[0].x * sx, min_y = pts[0].y * sy;
      for (int i = 0; i < 4; ++i) {
        float px = pts[i].x * sx;
        float py = pts[i].y * sy;
        poly[i] = cv::Point(static_cast<int>(std::lround(px)), static_cast<int>(std::lround(py)));
        min_x = std::min(min_x, px);
        min_y = std::min(min_y, py);
      }
      cv::polylines(tile, poly, true, color, 1, cv::LINE_AA);

      std::string name = get_label_name(opts, obj.class_label);
      std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
      draw_compact_label_tag(tile, static_cast<int>(min_x), static_cast<int>(min_y), caption,
                             color);
    }
    return;
  }

  for (const auto &obj : result.objects) {
    uint8_t b, g, r;
    std::tie(b, g, r) = random_color(obj.class_label);
    cv::Scalar color(b, g, r);

    int x1 = static_cast<int>(std::lround(obj.left * sx));
    int y1 = static_cast<int>(std::lround(obj.top * sy));
    int x2 = static_cast<int>(std::lround(obj.right * sx));
    int y2 = static_cast<int>(std::lround(obj.bottom * sy));
    cv::rectangle(tile, cv::Point(x1, y1), cv::Point(x2, y2), color, 1);

    std::string name = get_label_name(opts, obj.class_label);
    std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
    draw_compact_label_tag(tile, x1, y1, caption, color);

    if (!obj.keypoints.empty()) {
      const int num_kpts = static_cast<int>(obj.keypoints.size());
      for (size_t e = 0; e < opts.skeleton.size(); ++e) {
        int idx_a = opts.skeleton[e].first;
        int idx_b = opts.skeleton[e].second;
        if (idx_a >= 0 && idx_b >= 0 && idx_a < num_kpts && idx_b < num_kpts) {
          const auto &ka = obj.keypoints[idx_a];
          const auto &kb = obj.keypoints[idx_b];
          if (ka.confidence >= opts.keypoint_threshold &&
              kb.confidence >= opts.keypoint_threshold) {
            uint8_t lb, lg, lr;
            std::tie(lb, lg, lr) = random_color(static_cast<int>(e) + 100);
            cv::line(tile,
                     cv::Point(static_cast<int>(std::lround(ka.x * sx)),
                               static_cast<int>(std::lround(ka.y * sy))),
                     cv::Point(static_cast<int>(std::lround(kb.x * sx)),
                               static_cast<int>(std::lround(kb.y * sy))),
                     cv::Scalar(lb, lg, lr), 1, cv::LINE_AA);
          }
        }
      }
      for (int k = 0; k < num_kpts; ++k) {
        const auto &kp = obj.keypoints[k];
        if (kp.confidence >= opts.keypoint_threshold) {
          uint8_t kb, kg, kr;
          std::tie(kb, kg, kr) = random_color(k + 200);
          cv::circle(tile,
                     cv::Point(static_cast<int>(std::lround(kp.x * sx)),
                               static_cast<int>(std::lround(kp.y * sy))),
                     2, cv::Scalar(kb, kg, kr), -1, cv::LINE_AA);
        }
      }
    }
  }
}

cv::Mat ensure_depth_host_mat(const yolo::DepthResult &depth, cv::Mat &storage) {
  cv::Mat view = depth_to_raw_view(depth);
  if (!view.empty()) return view;
  if (depth.gpu_data == nullptr || depth.width <= 0 || depth.height <= 0) return cv::Mat();
  storage.create(depth.height, depth.width, CV_32FC1);
  size_t nbytes = static_cast<size_t>(depth.width) * depth.height * sizeof(float);
  if (cudaMemcpy(storage.data, depth.gpu_data, nbytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
    storage.release();
    return cv::Mat();
  }
  return storage;
}

cv::Mat build_camera_grid(const std::vector<cv::Mat> &cams) {
  cv::Mat grid(kGridRows * kGridTileH, kGridCols * kGridTileW, CV_8UC3, cv::Scalar(24, 24, 24));
  for (int c = 0; c < kNumCameras && c < static_cast<int>(cams.size()); ++c) {
    if (cams[c].empty()) continue;
    int r = c / kGridCols;
    int col = c % kGridCols;
    cv::Mat roi = grid(cv::Rect(col * kGridTileW, r * kGridTileH, kGridTileW, kGridTileH));
    if (cams[c].cols == kGridTileW && cams[c].rows == kGridTileH) {
      cams[c].copyTo(roi);
    } else {
      cv::resize(cams[c], roi, cv::Size(kGridTileW, kGridTileH), 0, 0, cv::INTER_AREA);
    }
  }
  draw_grid_chrome(grid);
  return grid;
}

struct ModelSlotConfig {
  std::string name = "default";
  yolo::ModelConfig model;
  VisualizeOptions vis;
  std::string output_topic_prefix = "detection_result";
  std::string depth_raw_topic_prefix = "depth_raw";
  int infer_interval = 1;  // Run inference once every N frames (1 = every frame)
  int infer_phase = -1;    // Optional frame phase in [0, infer_interval-1]; -1 = auto-stagger
};

struct ModelSlot {
  ModelSlotConfig cfg;
  cudaStream_t stream = nullptr;
  int input_w = 0;
  int input_h = 0;
  bool input_fp16 = false;
  int shared_group_idx = -1;
  std::shared_ptr<yolo::ITaskInfer> direct_infer;  // Used in serial_gpu_execution mode
  cpm::Instance<yolo::FrameResult, yolo::Image, yolo::ITaskInfer> cpm;
  std::vector<yolo::FrameResult> cached_results;   // Reused on skipped frames when infer_interval > 1
  bool has_cached_results = false;
  std::vector<ros::Publisher> vis_pubs;
  std::vector<ros::Publisher> depth_raw_pubs;

  ~ModelSlot() {
    cpm.stop();
    direct_infer.reset();
    if (stream != nullptr) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }
};

struct SharedPreprocGroup {
  int net_w = 0;
  int net_h = 0;
  bool is_fp16 = false;
  trt::Memory<uint8_t> tensor_buf;
  cudaEvent_t done_event = nullptr;
  std::vector<size_t> slot_indices;

  ~SharedPreprocGroup() {
    if (done_event != nullptr) {
      cudaEventDestroy(done_event);
      done_event = nullptr;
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

bool xmlrpc_get_bool(XmlRpc::XmlRpcValue &dict, const std::string &key, bool &out) {
  if (!dict.hasMember(key)) return false;
  if (dict[key].getType() != XmlRpc::XmlRpcValue::TypeBoolean) return false;
  out = static_cast<bool>(dict[key]);
  return true;
}

bool parse_string_list(XmlRpc::XmlRpcValue &val, std::vector<std::string> &out) {
  if (val.getType() != XmlRpc::XmlRpcValue::TypeArray) return false;
  out.clear();
  out.reserve(val.size());
  for (int i = 0; i < val.size(); ++i) {
    if (val[i].getType() == XmlRpc::XmlRpcValue::TypeString) {
      out.push_back(static_cast<std::string>(val[i]));
    }
  }
  return !out.empty();
}

bool parse_skeleton_list(XmlRpc::XmlRpcValue &val, std::vector<std::pair<int, int>> &out) {
  if (val.getType() != XmlRpc::XmlRpcValue::TypeArray) return false;
  out.clear();
  out.reserve(val.size());
  for (int i = 0; i < val.size(); ++i) {
    if (val[i].getType() == XmlRpc::XmlRpcValue::TypeArray && val[i].size() == 2 &&
        val[i][0].getType() == XmlRpc::XmlRpcValue::TypeInt &&
        val[i][1].getType() == XmlRpc::XmlRpcValue::TypeInt) {
      out.emplace_back(static_cast<int>(val[i][0]), static_cast<int>(val[i][1]));
    }
  }
  return !out.empty();
}

bool load_xmlrpc_param(ros::NodeHandle &pnh, ros::NodeHandle &nh, const std::string &key,
                       XmlRpc::XmlRpcValue &out) {
  return pnh.getParam(key, out) || nh.getParam(key, out);
}

std::string default_topic_prefix(yolo::TaskType task, const std::string &name) {
  if (!name.empty() && name != "default") return name + "_result";
  switch (task) {
    case yolo::TaskType::Detect:  return "detection_result";
    case yolo::TaskType::Segment: return "segment_result";
    case yolo::TaskType::Pose:    return "pose_result";
    case yolo::TaskType::OBB:     return "obb_result";
    case yolo::TaskType::Depth:   return "depth_vis";
    default:                      return "detection_result";
  }
}

bool resolve_version_and_task(const std::string &model_str, bool has_explicit_task,
                              const std::string &task_str, yolo::ModelVersion &out_version,
                              yolo::TaskType &out_task, const std::string &ctx_label) {
  yolo::TaskType explicit_task = yolo::TaskType::Detect;
  if (has_explicit_task && !yolo::parse_task_type(task_str, explicit_task)) {
    ROS_ERROR("%s has unknown task_type: %s", ctx_label.c_str(), task_str.c_str());
    return false;
  }

  yolo::ModelVersion ver = yolo::ModelVersion::Unknown;
  yolo::TaskType spec_task = yolo::TaskType::Detect;
  bool spec_has_task = false;
  if (!yolo::parse_model_spec(model_str, ver, spec_task, spec_has_task)) {
    ROS_ERROR("%s has unknown yolo_type/model: %s", ctx_label.c_str(), model_str.c_str());
    return false;
  }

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

  if (!yolo::is_model_task_supported(out_version, out_task)) {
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
      !xmlrpc_get_string(entry, "yolo_type", model_str)) {
    model_str = "YOLO26";
  }

  if (!resolve_version_and_task(model_str, has_task, task_str, out.model.version, out.model.task,
                                ctx)) {
    return false;
  }

  double v = 0.0;
  out.model.confidence_threshold =
      xmlrpc_get_double(entry, "confidence_threshold", v) ? static_cast<float>(v) : 0.3f;
  out.model.nms_threshold =
      xmlrpc_get_double(entry, "nms_threshold", v) ? static_cast<float>(v) : 0.45f;
  if (xmlrpc_get_double(entry, "mask_threshold", v)) out.vis.mask_threshold = static_cast<float>(v);
  if (xmlrpc_get_double(entry, "mask_alpha", v)) out.vis.mask_alpha = static_cast<float>(v);
  if (xmlrpc_get_double(entry, "keypoint_threshold", v))
    out.vis.keypoint_threshold = static_cast<float>(v);
  if (xmlrpc_get_double(entry, "depth_min", v)) out.vis.depth_min = static_cast<float>(v);
  if (xmlrpc_get_double(entry, "depth_max", v)) out.vis.depth_max = static_cast<float>(v);
  if (entry.hasMember("labels")) parse_string_list(entry["labels"], out.vis.labels);
  if (entry.hasMember("skeleton")) parse_skeleton_list(entry["skeleton"], out.vis.skeleton);
  xmlrpc_get_bool(entry, "use_cuda_graph", out.model.use_cuda_graph);
  if (xmlrpc_get_double(entry, "infer_interval", v)) {
    out.infer_interval = std::max(1, static_cast<int>(v));
  }
  if (xmlrpc_get_double(entry, "infer_phase", v)) {
    out.infer_phase = static_cast<int>(v);
  }

  out.output_topic_prefix = default_topic_prefix(out.model.task, out.name);
  xmlrpc_get_string(entry, "output_topic_prefix", out.output_topic_prefix);
  out.depth_raw_topic_prefix = (out.name != "default") ? (out.name + "_raw") : "depth_raw";
  xmlrpc_get_string(entry, "depth_raw_topic_prefix", out.depth_raw_topic_prefix);
  return true;
}

constexpr int kNumPipeBufs = 3;

// Persistent worker pool for 6-camera parallel nvJPEG / CPU fallback decoding.
class ParallelDecodePool {
 public:
  explicit ParallelDecodePool(int num_workers) : num_workers_(num_workers) {
    workers_.reserve(num_workers_);
    for (int i = 0; i < num_workers_; ++i) {
      workers_.emplace_back(&ParallelDecodePool::worker_loop, this, i);
    }
  }

  ~ParallelDecodePool() { stop(); }

  void stop() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return;
      stopped_ = true;
    }
    cv_start_.notify_all();
    cv_done_.notify_all();
    for (auto &t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();
  }

  void run_all(const std::function<void(int)> &fn) {
    {
      std::lock_guard<std::mutex> lk(mu_);
      if (stopped_) return;
      task_fn_ = &fn;
      remaining_ = num_workers_;
      ++epoch_;
    }
    cv_start_.notify_all();
    std::unique_lock<std::mutex> lk(mu_);
    cv_done_.wait(lk, [this]() { return remaining_ == 0 || stopped_; });
    task_fn_ = nullptr;
  }

 private:
  void worker_loop(int idx) {
    uint64_t seen_epoch = 0;
    while (true) {
      const std::function<void(int)> *fn = nullptr;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_start_.wait(lk, [this, seen_epoch]() { return stopped_ || epoch_ != seen_epoch; });
        if (stopped_) return;
        seen_epoch = epoch_;
        fn = task_fn_;
      }
      if (fn) (*fn)(idx);
      {
        std::lock_guard<std::mutex> lk(mu_);
        if (--remaining_ == 0) cv_done_.notify_one();
      }
    }
  }

  int num_workers_ = 0;
  std::vector<std::thread> workers_;
  std::mutex mu_;
  std::condition_variable cv_start_;
  std::condition_variable cv_done_;
  const std::function<void(int)> *task_fn_ = nullptr;
  uint64_t epoch_ = 0;
  int remaining_ = 0;
  bool stopped_ = false;
};

struct DecodedFrameSlot {
  int buf_idx = 0;
  std::vector<std_msgs::Header> headers;
  std::vector<yolo::Image> yoloimages;
  std::vector<cv::Mat> host_images;  // Populated only on CPU decode fallback
  bool decoded_on_gpu = false;
  double decode_ms = 0.0;
  double upload_ms = 0.0;
  std::chrono::steady_clock::time_point t_cb_start;
};

struct VisPacket {
  std::vector<std_msgs::Header> headers;
  std::vector<int> src_w;
  std::vector<int> src_h;
  std::vector<std::vector<yolo::FrameResult>> all_results;

  bool need_combined_grid = false;
  bool has_gpu_combined_grid = false;
  cv::Mat combined_grid_bgr;

  bool need_depth_grid = false;
  bool has_gpu_depth_grid = false;
  cv::Mat depth_grid_bgr;

  int async_grid_slot = -1;
  bool async_has_bgr_grid = false;
  bool async_has_depth_grid = false;

  std::vector<cv::Mat> full_host_images;
  std::vector<std::vector<cv::Mat>> full_host_depths;

  bool decoded_on_gpu = false;
  double decode_ms = 0.0;
  double upload_ms = 0.0;
  double infer_ms = 0.0;
  double gpu_vis_ms = 0.0;
  std::chrono::steady_clock::time_point t_cb_start;
};

}  // namespace

class YoloDetectNode {
 public:
  YoloDetectNode(const std::vector<ModelSlotConfig> &slot_configs, bool save_output,
                 bool combine_overlay, bool use_nvjpeg = true, bool serial_gpu_execution = true)
      : nh_(),
        it_(nh_),
        save_output_(save_output),
        combine_overlay_(combine_overlay),
        single_model_mode_(slot_configs.size() == 1),
        serial_gpu_execution_(serial_gpu_execution) {
    if (slot_configs.empty()) {
      ROS_ERROR("No models configured.");
      ros::shutdown();
      return;
    }

    // Use blocking sync so model worker threads sleep instead of busy-spinning
    // CPU cores inside cudaStreamSynchronize while waiting on GPU.
    cudaError_t err_flags = cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);
    const bool blocking_sync_ok = (err_flags == cudaSuccess);
    if (err_flags != cudaSuccess && err_flags != cudaErrorSetOnActiveProcess) {
      ROS_WARN("cudaSetDeviceFlags(BlockingSync) failed: %s", cudaGetErrorString(err_flags));
    }
    (void)cudaGetLastError();

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    cudaError_t err_up =
        cudaStreamCreateWithPriority(&upload_stream_, cudaStreamNonBlocking, greatest_prio);
    cudaError_t err_vis =
        cudaStreamCreateWithPriority(&vis_stream_, cudaStreamNonBlocking, greatest_prio);
    cudaError_t err_pre =
        cudaStreamCreateWithPriority(&preproc_stream_, cudaStreamNonBlocking, greatest_prio);
    cudaError_t err_ser =
        serial_gpu_execution_ ? cudaStreamCreateWithFlags(&serial_infer_stream_, cudaStreamNonBlocking)
                              : cudaSuccess;
    if (err_up != cudaSuccess || err_vis != cudaSuccess || err_pre != cudaSuccess ||
        err_ser != cudaSuccess) {
      ROS_ERROR("Failed to create CUDA streams: upload=%s, vis=%s, preproc=%s, serial=%s",
                cudaGetErrorString(err_up), cudaGetErrorString(err_vis),
                cudaGetErrorString(err_pre), cudaGetErrorString(err_ser));
      ros::shutdown();
      return;
    }
    for (int b = 0; b < kNumPipeBufs; ++b) {
      if (cudaEventCreateWithFlags(&pipe_read_done_ev_[b],
                                   cudaEventBlockingSync | cudaEventDisableTiming) != cudaSuccess) {
        ROS_ERROR("Failed to create pipe_read_done CUDA events.");
        ros::shutdown();
        return;
      }
      pipe_read_pending_[b] = false;
      grid_slot_in_use_[b] = false;
      for (int c = 0; c < kNumCameras; ++c) {
        shared_gpu_inputs_[b][c] = std::make_unique<trt::Memory<uint8_t>>();
      }
      pipe_slots_[b].buf_idx = b;
    }
    decode_pool_ = std::make_unique<ParallelDecodePool>(kNumCameras);
    gpu_jpeg_decoder_ =
        use_nvjpeg ? yolo::create_gpu_jpeg_decoder(kNumCameras, kNumPipeBufs) : nullptr;
    gpu_grid_renderer_ = yolo::create_gpu_grid_renderer();
    ROS_INFO("CUDA pipeline: nvJPEGx%d=%s, triple_buf=%d, gpu_grid_renderer=%s, sync=%s, exec=%s",
             kNumCameras, gpu_jpeg_decoder_ ? "ON" : "OFF (CPUx6 + GPU H2D)", kNumPipeBufs,
             gpu_grid_renderer_ ? "ON" : "OFF (CPU fallback)",
             blocking_sync_ok ? "BlockingSync" : "Default",
             serial_gpu_execution_ ? "Serial1Stream" : "ConcurrentNStreams");

    for (const auto &cfg : slot_configs) {
      auto slot = std::make_unique<ModelSlot>();
      slot->cfg = cfg;

      yolo::ModelConfig model_cfg = cfg.model;
      if (model_cfg.task == yolo::TaskType::Depth) {
        // Keep full-resolution float32 depth on GPU; host D2H happens lazily only when subscribed.
        model_cfg.depth_host_copy = false;
      }

      int net_w = 0, net_h = 0;
      bool net_fp16 = false;
      bool started = false;
      if (serial_gpu_execution_) {
        slot->direct_infer = yolo::load(model_cfg);
        if (slot->direct_infer) {
          net_w = slot->direct_infer->input_width();
          net_h = slot->direct_infer->input_height();
          net_fp16 = slot->direct_infer->input_is_fp16();
          started = true;
        }
      } else {
        if (cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking) != cudaSuccess) {
          ROS_ERROR("Failed to create CUDA stream for model '%s'.", cfg.name.c_str());
          slots_.clear();
          ros::shutdown();
          return;
        }
        started = slot->cpm.start(
            [model_cfg, &net_w, &net_h, &net_fp16]() {
              auto m = yolo::load(model_cfg);
              if (m) {
                net_w = m->input_width();
                net_h = m->input_height();
                net_fp16 = m->input_is_fp16();
              }
              return m;
            },
            kNumCameras, slot->stream);
      }
      if (!started) {
        ROS_ERROR("Failed to load model '%s' (model=%s, task=%s, engine=%s).", cfg.name.c_str(),
                  yolo::version_name(cfg.model.version), yolo::task_name(cfg.model.task),
                  cfg.model.engine_file.c_str());
        slots_.clear();
        ros::shutdown();
        return;
      }
      slot->input_w = net_w;
      slot->input_h = net_h;
      slot->input_fp16 = net_fp16;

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

      ROS_INFO("Loaded model '%s': model=%s, task=%s, input=%dx%d(%s), interval=%d, engine=%s, vis_topic=%s_{1..6}",
               cfg.name.c_str(), yolo::version_name(cfg.model.version),
               yolo::task_name(cfg.model.task), slot->input_w, slot->input_h,
               slot->input_fp16 ? "FP16" : "FP32", cfg.infer_interval,
               cfg.model.engine_file.c_str(), cfg.output_topic_prefix.c_str());
      slots_.push_back(std::move(slot));
    }

    // 为配置了 infer_interval > 1 的模型自动交错分配执行相位，避免多模型同时触发造成帧耗时抖动
    int auto_phase_counter = 0;
    for (size_t s = 0; s < slots_.size(); ++s) {
      auto &cfg = slots_[s]->cfg;
      if (cfg.infer_interval < 1) cfg.infer_interval = 1;
      if (cfg.infer_interval > 1) {
        if (cfg.infer_phase < 0) {
          cfg.infer_phase = (auto_phase_counter++) % cfg.infer_interval;
        } else {
          cfg.infer_phase = ((cfg.infer_phase % cfg.infer_interval) + cfg.infer_interval) %
                            cfg.infer_interval;
        }
        ROS_INFO("Staggered schedule for '%s': infer_interval=%d, infer_phase=%d",
                 cfg.name.c_str(), cfg.infer_interval, cfg.infer_phase);
      } else {
        cfg.infer_phase = 0;
      }
    }

    // 同分辨率、同输入精度的多个模型共享单次 GPU Letterbox 预处理结果（如 det / seg / pose 共享 640x640）
    for (size_t i = 0; i < slots_.size(); ++i) {
      if (slots_[i]->shared_group_idx >= 0 || slots_[i]->input_w <= 0 || slots_[i]->input_h <= 0) {
        continue;
      }
      std::vector<size_t> members = {i};
      for (size_t j = i + 1; j < slots_.size(); ++j) {
        if (slots_[j]->shared_group_idx < 0 && slots_[j]->input_w == slots_[i]->input_w &&
            slots_[j]->input_h == slots_[i]->input_h &&
            slots_[j]->input_fp16 == slots_[i]->input_fp16) {
          members.push_back(j);
        }
      }
      if (members.size() >= 2) {
        auto grp = std::make_unique<SharedPreprocGroup>();
        grp->net_w = slots_[i]->input_w;
        grp->net_h = slots_[i]->input_h;
        grp->is_fp16 = slots_[i]->input_fp16;
        grp->slot_indices = members;
        const size_t elem_bytes = grp->is_fp16 ? 2 : 4;
        const size_t total_bytes =
            static_cast<size_t>(kNumCameras) * grp->net_w * grp->net_h * 3 * elem_bytes;
        grp->tensor_buf.gpu(total_bytes);
        if (cudaEventCreateWithFlags(&grp->done_event, cudaEventDisableTiming) != cudaSuccess) {
          grp->done_event = nullptr;
          continue;
        }
        int gidx = static_cast<int>(shared_preproc_groups_.size());
        std::string names;
        for (size_t k = 0; k < members.size(); ++k) {
          slots_[members[k]]->shared_group_idx = gidx;
          if (k > 0) names += ", ";
          names += slots_[members[k]]->cfg.name;
        }
        ROS_INFO("Shared preprocess group #%d: %dx%d(%s) shared by %zu models [%s]", gidx,
                 grp->net_w, grp->net_h, grp->is_fp16 ? "FP16" : "FP32", members.size(),
                 names.c_str());
        shared_preproc_groups_.push_back(std::move(grp));
      }
    }

    non_depth_slots_ = 0;
    first_depth_slot_ = -1;
    for (size_t s = 0; s < slots_.size(); ++s) {
      if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) {
        if (first_depth_slot_ < 0) first_depth_slot_ = static_cast<int>(s);
      } else {
        ++non_depth_slots_;
      }
    }

    if (combine_overlay_) {
      combined_pubs_.reserve(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        combined_pubs_.push_back(
            nh_.advertise<sensor_msgs::Image>("combined_result_" + std::to_string(c + 1), 1));
      }
      combined_grid_pub_ = nh_.advertise<sensor_msgs::Image>("combined_grid", 1);
    }
    if (first_depth_slot_ >= 0) {
      depth_grid_pub_ = nh_.advertise<sensor_msgs::Image>("depth_grid", 1);
    }

    // 启动异步三阶段流水线：Stage 1（按需零浪费并行解码）⇄ Stage 2（推理 + GPU 拼图）⇄ Stage 3（CPU 绘制 + 发布）
    stop_pipeline_ = false;
    decode_thread_ = std::thread(&YoloDetectNode::decode_loop, this);
    infer_thread_ = std::thread(&YoloDetectNode::infer_loop, this);
    vis_thread_ = std::thread(&YoloDetectNode::vis_loop, this);

    // 初始化六个图像主题的订阅者，订阅的是压缩图像类型（queue_size=4 防止高速倍速播包丢帧）
    sub1_.subscribe(nh_, "front_120/src_rgb/compressed", 4);
    sub2_.subscribe(nh_, "left_front/src_rgb/compressed", 4);
    sub3_.subscribe(nh_, "left_rear/src_rgb/compressed", 4);
    sub4_.subscribe(nh_, "rear/src_rgb/compressed", 4);
    sub5_.subscribe(nh_, "right_front/src_rgb/compressed", 4);
    sub6_.subscribe(nh_, "right_rear/src_rgb/compressed", 4);

    // 设置同步器去同步六个图像主题
    sync_.reset(new Sync(MySyncPolicy(16), sub1_, sub2_, sub3_, sub4_, sub5_, sub6_));
    sync_->registerCallback(boost::bind(&YoloDetectNode::callback, this, _1, _2, _3, _4, _5, _6));
    initialized_ = true;
  }

  ~YoloDetectNode() {
    sync_.reset();
    {
      std::lock_guard<std::mutex> lk(pipe_mu_);
      stop_pipeline_ = true;
    }
    pipe_cv_.notify_all();
    {
      std::lock_guard<std::mutex> lk(vis_mu_);
      stop_vis_ = true;
    }
    vis_cv_.notify_all();
    if (decode_thread_.joinable()) decode_thread_.join();
    if (infer_thread_.joinable()) infer_thread_.join();
    if (vis_thread_.joinable()) vis_thread_.join();
    decode_pool_.reset();
    slots_.clear();
    shared_preproc_groups_.clear();
    gpu_grid_renderer_.reset();
    gpu_jpeg_decoder_.reset();
    for (int b = 0; b < kNumPipeBufs; ++b) {
      if (pipe_read_done_ev_[b] != nullptr) {
        cudaEventDestroy(pipe_read_done_ev_[b]);
        pipe_read_done_ev_[b] = nullptr;
      }
      for (int c = 0; c < kNumCameras; ++c) {
        shared_gpu_inputs_[b][c].reset();
      }
    }
    if (serial_infer_stream_ != nullptr) {
      cudaStreamDestroy(serial_infer_stream_);
      serial_infer_stream_ = nullptr;
    }
    if (preproc_stream_ != nullptr) {
      cudaStreamDestroy(preproc_stream_);
      preproc_stream_ = nullptr;
    }
    if (vis_stream_ != nullptr) {
      cudaStreamDestroy(vis_stream_);
      vis_stream_ = nullptr;
    }
    if (upload_stream_ != nullptr) {
      cudaStreamDestroy(upload_stream_);
      upload_stream_ = nullptr;
    }
  }

  bool is_ok() const { return initialized_ && !slots_.empty(); }

  // Stage 0 (ROS Callback): 零拷贝暂存最新同步 6 路压缩包，超载丢帧发生在解码之前，零 GPU 浪费
  void callback(const sensor_msgs::CompressedImageConstPtr &img1,
                const sensor_msgs::CompressedImageConstPtr &img2,
                const sensor_msgs::CompressedImageConstPtr &img3,
                const sensor_msgs::CompressedImageConstPtr &img4,
                const sensor_msgs::CompressedImageConstPtr &img5,
                const sensor_msgs::CompressedImageConstPtr &img6) {
    if (!is_ok()) return;
    const auto t_cb_start = std::chrono::steady_clock::now();

    std::array<sensor_msgs::CompressedImageConstPtr, kNumCameras> input_images = {
        img1, img2, img3, img4, img5, img6};
    for (int i = 0; i < kNumCameras; ++i) {
      if (!input_images[i] || input_images[i]->data.empty()) {
        ROS_WARN("Received null or empty compressed image at camera index %d", i);
        return;
      }
    }

    {
      std::lock_guard<std::mutex> lk(pipe_mu_);
      if (has_latest_raw_) {
        dropped_decode_frames_.fetch_add(1, std::memory_order_relaxed);
      }
      latest_raw_images_ = std::move(input_images);
      latest_raw_stamp_ = t_cb_start;
      has_latest_raw_ = true;
    }
    pipe_cv_.notify_all();
  }

 private:
  // Stage 1: 仅当 ready_buf_ 空闲时提前解码最新 1 帧（6 线程 + 6 高优先级 nvJPEG 通道并行），
  // 与 Stage 2 推理重叠且绝不解码将被丢弃的冗余帧
  void decode_loop() {
    auto elapsed_ms = [](const auto &a, const auto &b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };

    while (true) {
      std::array<sensor_msgs::CompressedImageConstPtr, kNumCameras> input_images;
      std::chrono::steady_clock::time_point t_cb_start;
      int buf_idx = -1;
      bool wait_pipe_read = false;
      {
        std::unique_lock<std::mutex> lk(pipe_mu_);
        pipe_cv_.wait(lk, [this]() { return stop_pipeline_ || (has_latest_raw_ && ready_buf_ == -1); });
        if (stop_pipeline_) break;
        input_images = std::move(latest_raw_images_);
        t_cb_start = latest_raw_stamp_;
        has_latest_raw_ = false;
        for (int b = 0; b < kNumPipeBufs; ++b) {
          if (b != infer_buf_ && b != ready_buf_) {
            buf_idx = b;
            wait_pipe_read = pipe_read_pending_[b];
            pipe_read_pending_[b] = false;
            break;
          }
        }
      }
      if (buf_idx < 0) continue;
      if (wait_pipe_read) {
        cudaEventSynchronize(pipe_read_done_ev_[buf_idx]);
      }

      const auto t_dec_start = std::chrono::steady_clock::now();
      DecodedFrameSlot &slot = pipe_slots_[buf_idx];
      slot.buf_idx = buf_idx;
      slot.t_cb_start = t_cb_start;
      slot.headers.resize(kNumCameras);
      slot.yoloimages.assign(kNumCameras, yolo::Image());
      slot.host_images.assign(kNumCameras, cv::Mat());
      slot.decoded_on_gpu = false;
      slot.decode_ms = 0.0;
      slot.upload_ms = 0.0;
      for (int c = 0; c < kNumCameras; ++c) {
        slot.headers[c] = input_images[c]->header;
      }

      bool all_gpu_ok = false;
      if (gpu_jpeg_decoder_) {
        std::array<yolo::DecodedGpuImage, kNumCameras> decoded_gpu{};
        std::array<int, kNumCameras> cam_ok{};
        decode_pool_->run_all([&](int c) {
          cam_ok[c] = gpu_jpeg_decoder_->decode_camera(
                          buf_idx, c, input_images[c]->data.data(), input_images[c]->data.size(),
                          decoded_gpu[c])
                          ? 1
                          : 0;
        });
        all_gpu_ok = true;
        for (int c = 0; c < kNumCameras; ++c) {
          if (!cam_ok[c]) {
            all_gpu_ok = false;
            break;
          }
        }
        if (all_gpu_ok) {
          slot.decoded_on_gpu = true;
          for (int c = 0; c < kNumCameras; ++c) {
            slot.yoloimages[c] = yolo::Image::from_gpu(
                decoded_gpu[c].gpu_bgr, decoded_gpu[c].width, decoded_gpu[c].height);
          }
        }
      }

      if (all_gpu_ok) {
        const auto t_decoded = std::chrono::steady_clock::now();
        slot.decode_ms = elapsed_ms(t_dec_start, t_decoded);
        slot.upload_ms = 0.0;
      } else {
        std::array<int, kNumCameras> cam_ok{};
        decode_pool_->run_all([&](int c) {
          try {
            cv_bridge::CvImagePtr cv_ptr =
                cv_bridge::toCvCopy(input_images[c], sensor_msgs::image_encodings::BGR8);
            if (cv_ptr && !cv_ptr->image.empty()) {
              slot.host_images[c] =
                  cv_ptr->image.isContinuous() ? cv_ptr->image : cv_ptr->image.clone();
              cam_ok[c] = 1;
            }
          } catch (cv_bridge::Exception &) {
            cam_ok[c] = 0;
          }
        });
        bool cpu_ok = true;
        for (int c = 0; c < kNumCameras; ++c) {
          if (!cam_ok[c]) {
            ROS_WARN("CPU fallback decode failed at camera index %d", c);
            cpu_ok = false;
            break;
          }
        }
        if (!cpu_ok) continue;
        const auto t_decoded = std::chrono::steady_clock::now();
        slot.decode_ms = elapsed_ms(t_dec_start, t_decoded);

        bool upload_ok = true;
        for (int c = 0; c < kNumCameras; ++c) {
          size_t nbytes =
              static_cast<size_t>(slot.host_images[c].cols) * slot.host_images[c].rows * 3;
          uint8_t *host_buf = shared_gpu_inputs_[buf_idx][c]->cpu(nbytes);
          uint8_t *gpu_buf = shared_gpu_inputs_[buf_idx][c]->gpu(nbytes);
          std::memcpy(host_buf, slot.host_images[c].data, nbytes);
          cudaError_t err =
              cudaMemcpyAsync(gpu_buf, host_buf, nbytes, cudaMemcpyHostToDevice, upload_stream_);
          if (err != cudaSuccess) {
            ROS_ERROR("Shared H2D cudaMemcpyAsync failed: %s", cudaGetErrorString(err));
            upload_ok = false;
            break;
          }
          slot.yoloimages[c] = yolo::Image(slot.host_images[c].data, slot.host_images[c].cols,
                                           slot.host_images[c].rows, gpu_buf);
        }
        if (!upload_ok || cudaStreamSynchronize(upload_stream_) != cudaSuccess) {
          ROS_ERROR("Shared upload stream synchronize failed.");
          continue;
        }
        slot.upload_ms = elapsed_ms(t_decoded, std::chrono::steady_clock::now());
      }

      {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        ready_buf_ = buf_idx;
      }
      pipe_cv_.notify_all();
    }
  }

  // Stage 2: 独立推理线程（5 模型并发推理 + 亚毫秒 GPU 拼图/深度伪彩 -> 移交 Stage 3）
  void infer_loop() {
    auto elapsed_ms = [](const auto &a, const auto &b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };

    while (true) {
      int my_buf = -1;
      {
        std::unique_lock<std::mutex> lk(pipe_mu_);
        pipe_cv_.wait(lk, [this]() { return stop_pipeline_ || ready_buf_ != -1; });
        if (stop_pipeline_) break;
        my_buf = ready_buf_;
        ready_buf_ = -1;
        infer_buf_ = my_buf;
      }
      // 立即唤醒 Stage 1 在当前推理期间提前解码下一帧
      pipe_cv_.notify_all();

      const DecodedFrameSlot &frame = pipe_slots_[my_buf];
      const auto t_infer_start = std::chrono::steady_clock::now();

      VisPacket pkt;
      pkt.headers = frame.headers;
      pkt.src_w.resize(kNumCameras);
      pkt.src_h.resize(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        pkt.src_w[c] = frame.yoloimages[c].width;
        pkt.src_h[c] = frame.yoloimages[c].height;
      }
      pkt.decoded_on_gpu = frame.decoded_on_gpu;
      pkt.decode_ms = frame.decode_ms;
      pkt.upload_ms = frame.upload_ms;
      pkt.t_cb_start = frame.t_cb_start;
      pkt.all_results.resize(slots_.size());

      // 提前探测各 Depth 槽位是否需要全分辨率反 Letterbox（仅订 /depth_grid 时可跳过 34.5MB 放大写）
      std::vector<bool> slot_need_full_depth(slots_.size(), false);
      for (size_t s = 0; s < slots_.size(); ++s) {
        if (slots_[s]->cfg.model.task != yolo::TaskType::Depth) continue;
        bool need_full = save_output_;
        if (!need_full) {
          for (int c = 0; c < kNumCameras; ++c) {
            if (slots_[s]->depth_raw_pubs[c].getNumSubscribers() > 0 ||
                slots_[s]->vis_pubs[c].getNumSubscribers() > 0) {
              need_full = true;
              break;
            }
          }
        }
        if (!need_full && static_cast<int>(s) == first_depth_slot_ && depth_grid_pub_ &&
            depth_grid_pub_.getNumSubscribers() > 0 && !gpu_grid_renderer_) {
          need_full = true;
        }
        slot_need_full_depth[s] = need_full;
        if (serial_gpu_execution_ && slots_[s]->direct_infer) {
          slots_[s]->direct_infer->set_depth_full_res(need_full);
        }
      }

      // 按模型 infer_interval / infer_phase 决定本帧需要实际执行 GPU 推理的槽位
      std::vector<bool> run_slot(slots_.size(), true);
      for (size_t s = 0; s < slots_.size(); ++s) {
        const auto &cfg = slots_[s]->cfg;
        if (cfg.infer_interval <= 1) {
          run_slot[s] = true;
          continue;
        }
        bool force = !slots_[s]->has_cached_results;
        if (!force && cfg.model.task == yolo::TaskType::Depth && slot_need_full_depth[s]) {
          for (int c = 0; c < kNumCameras; ++c) {
            if (c >= static_cast<int>(slots_[s]->cached_results.size()) ||
                !slots_[s]->cached_results[c].depth ||
                (!slots_[s]->cached_results[c].depth->gpu_data &&
                 slots_[s]->cached_results[c].depth->data.empty())) {
              force = true;
              break;
            }
          }
        }
        run_slot[s] =
            force || (static_cast<int>(infer_frame_idx_ %
                                       static_cast<uint64_t>(cfg.infer_interval)) ==
                      cfg.infer_phase);
      }
      ++infer_frame_idx_;

      if (serial_gpu_execution_) {
        // 单流顺序连续提交（免中间同步）：
        // Pass 1 一次性将共享预处理 + 本帧激活模型的 E2E CUDA Graph 连续排入 serial_infer_stream_，
        // 消除模型间 host 同步空泡；Pass 2/3 基于各模型独立 cudaEvent 在 GPU 运行后续模型期间
        // 并行完成 Segment Stage-B 掩码排队与前序模型 CPU 解包。
        std::vector<bool> group_ok(shared_preproc_groups_.size(), false);
        std::vector<std::vector<yolo::Image>> group_imgs(shared_preproc_groups_.size());
        for (size_t g = 0; g < shared_preproc_groups_.size(); ++g) {
          const auto &grp = shared_preproc_groups_[g];
          bool any_active = false;
          for (size_t s : grp->slot_indices) {
            if (run_slot[s]) {
              any_active = true;
              break;
            }
          }
          if (!any_active) continue;
          const size_t elem_bytes = grp->is_fp16 ? 2 : 4;
          const size_t per_cam_bytes =
              static_cast<size_t>(grp->net_w) * grp->net_h * 3 * elem_bytes;
          uint8_t *base_ptr =
              grp->tensor_buf.gpu(static_cast<size_t>(kNumCameras) * per_cam_bytes);
          if (yolo::preprocess_batch_gpu(frame.yoloimages, grp->net_w, grp->net_h, grp->is_fp16,
                                         base_ptr, serial_infer_stream_)) {
            group_imgs[g].reserve(kNumCameras);
            for (int c = 0; c < kNumCameras; ++c) {
              group_imgs[g].push_back(yolo::Image::from_gpu_tensor(
                  base_ptr + static_cast<size_t>(c) * per_cam_bytes, frame.yoloimages[c].width,
                  frame.yoloimages[c].height, frame.yoloimages[c].gpu_bgrptr));
            }
            group_ok[g] = true;
          }
        }

        // Pass 1: 连续提交全部本帧激活模型（无任何中间 cudaStreamSynchronize）
        std::vector<bool> enqueued(slots_.size(), false);
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (!run_slot[s]) continue;
          const int gidx = slots_[s]->shared_group_idx;
          const auto &inputs =
              (gidx >= 0 && group_ok[static_cast<size_t>(gidx)]) ? group_imgs[static_cast<size_t>(gidx)]
                                                                 : frame.yoloimages;
          enqueued[s] =
              slots_[s]->direct_infer->enqueue_forwards(inputs, serial_infer_stream_);
        }

        // Pass 2: 尽早响应 Stage-2 模型（Segment）Stage-A 事件，在其后续模型仍在 GPU 执行时
        // 将 Stage-B 掩码核提前追加至流尾
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (enqueued[s] && slots_[s]->direct_infer->needs_stage2()) {
            slots_[s]->direct_infer->prepare_stage2(serial_infer_stream_);
          }
        }

        // Pass 3a: 按各自完成事件回收非 Stage-2 模型
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (enqueued[s] && !slots_[s]->direct_infer->needs_stage2()) {
            pkt.all_results[s] =
                slots_[s]->direct_infer->collect_forwards(serial_infer_stream_);
          }
        }

        // Pass 3b: 回收 Stage-2 模型（Stage-B 紧随流尾完成）
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (enqueued[s] && slots_[s]->direct_infer->needs_stage2()) {
            pkt.all_results[s] =
                slots_[s]->direct_infer->collect_forwards(serial_infer_stream_);
          }
        }

        for (size_t s = 0; s < slots_.size(); ++s) {
          if (!run_slot[s] && slots_[s]->has_cached_results) {
            pkt.all_results[s] = slots_[s]->cached_results;
          } else if (slots_[s]->cfg.infer_interval > 1) {
            slots_[s]->cached_results = pkt.all_results[s];
            slots_[s]->has_cached_results = true;
          }
          if (pkt.all_results[s].size() < static_cast<size_t>(kNumCameras)) {
            pkt.all_results[s].resize(kNumCameras);
          }
        }
      } else {
        // 多流并发派发：独享尺寸模型立即启动，同尺寸模型共享单次 GPU 预处理
        std::vector<std::vector<std::shared_future<yolo::FrameResult>>> all_futures(slots_.size());
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (run_slot[s] && slots_[s]->shared_group_idx < 0) {
            all_futures[s] = slots_[s]->cpm.commits(frame.yoloimages);
          }
        }
        for (const auto &grp : shared_preproc_groups_) {
          bool any_active = false;
          for (size_t s : grp->slot_indices) {
            if (run_slot[s]) {
              any_active = true;
              break;
            }
          }
          if (!any_active) continue;
          const size_t elem_bytes = grp->is_fp16 ? 2 : 4;
          const size_t per_cam_bytes =
              static_cast<size_t>(grp->net_w) * grp->net_h * 3 * elem_bytes;
          uint8_t *base_ptr =
              grp->tensor_buf.gpu(static_cast<size_t>(kNumCameras) * per_cam_bytes);
          if (yolo::preprocess_batch_gpu(frame.yoloimages, grp->net_w, grp->net_h, grp->is_fp16,
                                         base_ptr, preproc_stream_) &&
              cudaEventRecord(grp->done_event, preproc_stream_) == cudaSuccess) {
            std::vector<yolo::Image> shared_imgs;
            shared_imgs.reserve(kNumCameras);
            for (int c = 0; c < kNumCameras; ++c) {
              shared_imgs.push_back(yolo::Image::from_gpu_tensor(
                  base_ptr + static_cast<size_t>(c) * per_cam_bytes, frame.yoloimages[c].width,
                  frame.yoloimages[c].height, frame.yoloimages[c].gpu_bgrptr));
            }
            for (size_t s : grp->slot_indices) {
              if (!run_slot[s]) continue;
              cudaStreamWaitEvent(slots_[s]->stream, grp->done_event, 0);
              all_futures[s] = slots_[s]->cpm.commits(shared_imgs);
            }
          } else {
            for (size_t s : grp->slot_indices) {
              if (!run_slot[s]) continue;
              all_futures[s] = slots_[s]->cpm.commits(frame.yoloimages);
            }
          }
        }
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (!run_slot[s] && slots_[s]->has_cached_results) {
            pkt.all_results[s] = slots_[s]->cached_results;
            continue;
          }
          pkt.all_results[s].reserve(kNumCameras);
          for (int c = 0; c < kNumCameras; ++c) {
            pkt.all_results[s].push_back(all_futures[s][c].get());
          }
          if (slots_[s]->cfg.infer_interval > 1) {
            slots_[s]->cached_results = pkt.all_results[s];
            slots_[s]->has_cached_results = true;
          }
        }
      }
      const auto t_inferred = std::chrono::steady_clock::now();
      pkt.infer_ms = elapsed_ms(t_infer_start, t_inferred);

      // 异步零中间同步 GPU 拼图（单流下直接排入 serial_infer_stream_，免去两次阻塞同步与 4.66MB CPU memcpy）
      pkt.need_combined_grid =
          combine_overlay_ && combined_grid_pub_ && combined_grid_pub_.getNumSubscribers() > 0;
      pkt.need_depth_grid =
          first_depth_slot_ >= 0 && depth_grid_pub_ && depth_grid_pub_.getNumSubscribers() > 0;
      const bool use_gpu_combined_grid = pkt.need_combined_grid && gpu_grid_renderer_ != nullptr;
      const bool use_gpu_depth_grid = pkt.need_depth_grid && gpu_grid_renderer_ != nullptr;

      bool mark_pipe_read_event = false;
      cudaStream_t grid_stream = serial_gpu_execution_ ? serial_infer_stream_ : vis_stream_;

      if (use_gpu_combined_grid || use_gpu_depth_grid) {
        int grid_slot = -1;
        {
          std::unique_lock<std::mutex> lk(vis_mu_);
          vis_cv_.wait(lk, [&]() {
            if (stop_vis_) return true;
            const int nslots = std::min(kNumPipeBufs, gpu_grid_renderer_->num_grid_slots());
            for (int k = 0; k < nslots; ++k) {
              int idx = (next_grid_slot_ + k) % nslots;
              if (!grid_slot_in_use_[idx]) {
                grid_slot = idx;
                grid_slot_in_use_[idx] = true;
                next_grid_slot_ = (idx + 1) % nslots;
                return true;
              }
            }
            return false;
          });
        }

        if (grid_slot >= 0) {
          bool any_enqueued = false;
          if (use_gpu_combined_grid) {
            std::vector<yolo::GridMaskOverlay> grid_masks;
            for (size_t s = 0; s < slots_.size(); ++s) {
              if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
              const auto &opts = slots_[s]->cfg.vis;
              const uint8_t thresh_u8 = static_cast<uint8_t>(
                  std::max(0.0f, std::min(255.0f, opts.mask_threshold * 255.0f)));
              const uint8_t alpha_u8 = static_cast<uint8_t>(
                  std::max(0.0f, std::min(255.0f, opts.mask_alpha * 256.0f + 0.5f)));
              for (int c = 0; c < kNumCameras; ++c) {
                for (const auto &obj : pkt.all_results[s][c].objects) {
                  if (!obj.mask || obj.mask->width <= 0 || obj.mask->height <= 0 ||
                      obj.mask->data.empty()) {
                    continue;
                  }
                  uint8_t b, g, r;
                  std::tie(b, g, r) = random_color(obj.class_label);
                  yolo::GridMaskOverlay gm;
                  gm.cam_index = c;
                  gm.src_w = pkt.src_w[c];
                  gm.src_h = pkt.src_h[c];
                  gm.roi_l = obj.mask->left;
                  gm.roi_t = obj.mask->top;
                  gm.roi_r = obj.mask->right;
                  gm.roi_b = obj.mask->bottom;
                  gm.mask_w = obj.mask->width;
                  gm.mask_h = obj.mask->height;
                  gm.mask_data = obj.mask->data.data();
                  gm.b = b;
                  gm.g = g;
                  gm.r = r;
                  gm.threshold_u8 = thresh_u8;
                  gm.alpha_u8 = alpha_u8;
                  grid_masks.push_back(gm);
                }
              }
            }
            if (gpu_grid_renderer_->enqueue_bgr_grid(grid_slot, frame.yoloimages, grid_masks,
                                                     kGridCols, kGridRows, kGridTileW, kGridTileH,
                                                     grid_stream)) {
              pkt.has_gpu_combined_grid = true;
              pkt.async_has_bgr_grid = true;
              any_enqueued = true;
              mark_pipe_read_event = true;
            }
          }

          if (use_gpu_depth_grid) {
            bool has_any_raw = false;
            std::vector<yolo::RawDepthGridInput> raw_depths(kNumCameras);
            for (int c = 0; c < kNumCameras; ++c) {
              const auto &dep = pkt.all_results[first_depth_slot_][c].depth;
              if (dep && dep->raw_gpu_data && dep->raw_width > 0 && dep->raw_height > 0 &&
                  dep->net_width > 0 && dep->net_height > 0 && dep->width > 0 && dep->height > 0) {
                raw_depths[c].raw_gpu_data = dep->raw_gpu_data;
                raw_depths[c].raw_w = dep->raw_width;
                raw_depths[c].raw_h = dep->raw_height;
                raw_depths[c].net_w = dep->net_width;
                raw_depths[c].net_h = dep->net_height;
                raw_depths[c].src_w = dep->width;
                raw_depths[c].src_h = dep->height;
                std::memcpy(raw_depths[c].i2d, dep->i2d, sizeof(raw_depths[c].i2d));
                has_any_raw = true;
              }
            }
            const auto &dopts = slots_[first_depth_slot_]->cfg.vis;
            bool depth_ok = false;
            if (has_any_raw) {
              depth_ok = gpu_grid_renderer_->enqueue_depth_grid_raw(
                  grid_slot, raw_depths, dopts.depth_min, dopts.depth_max, kGridCols, kGridRows,
                  kGridTileW, kGridTileH, grid_stream);
            } else {
              std::vector<const float *> gpu_depths(kNumCameras, nullptr);
              std::vector<int> src_w(kNumCameras, 0);
              std::vector<int> src_h(kNumCameras, 0);
              for (int c = 0; c < kNumCameras; ++c) {
                const auto &dep = pkt.all_results[first_depth_slot_][c].depth;
                if (dep && dep->gpu_data && dep->width > 0 && dep->height > 0) {
                  gpu_depths[c] = dep->gpu_data;
                  src_w[c] = dep->width;
                  src_h[c] = dep->height;
                }
              }
              depth_ok = gpu_grid_renderer_->enqueue_depth_grid(
                  grid_slot, gpu_depths, src_w, src_h, dopts.depth_min, dopts.depth_max, kGridCols,
                  kGridRows, kGridTileW, kGridTileH, grid_stream);
            }
            if (depth_ok) {
              pkt.has_gpu_depth_grid = true;
              pkt.async_has_depth_grid = true;
              any_enqueued = true;
            }
          }

          if (any_enqueued && gpu_grid_renderer_->record_grid_slot(grid_slot, grid_stream)) {
            if (mark_pipe_read_event) {
              cudaEventRecord(pipe_read_done_ev_[my_buf], grid_stream);
            }
            if (!serial_gpu_execution_) {
              // 多流模式下确保下一帧 Depth 覆写前完成本次 Depth Grid 读取
              gpu_grid_renderer_->sync_grid_slot(grid_slot);
              mark_pipe_read_event = false;
            }
            pkt.async_grid_slot = grid_slot;
          } else {
            std::lock_guard<std::mutex> lk(vis_mu_);
            grid_slot_in_use_[grid_slot] = false;
            vis_cv_.notify_all();
            pkt.has_gpu_combined_grid = false;
            pkt.has_gpu_depth_grid = false;
            pkt.async_has_bgr_grid = false;
            pkt.async_has_depth_grid = false;
            mark_pipe_read_event = false;
          }
        }
      }

      // 仅当有全尺寸单路订阅或落盘需求时才按需 D2H 拷贝对应相机的原图与深度图
      pkt.full_host_images.resize(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        bool need_full_rgb = save_output_ || (pkt.need_combined_grid && !pkt.has_gpu_combined_grid);
        if (!need_full_rgb && combine_overlay_ && !combined_pubs_.empty() &&
            combined_pubs_[c].getNumSubscribers() > 0) {
          need_full_rgb = true;
        }
        if (!need_full_rgb) {
          for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s]->cfg.model.task != yolo::TaskType::Depth &&
                slots_[s]->vis_pubs[c].getNumSubscribers() > 0) {
              need_full_rgb = true;
              break;
            }
          }
        }
        if (need_full_rgb) {
          if (!frame.host_images[c].empty()) {
            pkt.full_host_images[c] = frame.host_images[c];
          } else if (frame.yoloimages[c].gpu_bgrptr && pkt.src_w[c] > 0 && pkt.src_h[c] > 0) {
            pkt.full_host_images[c].create(pkt.src_h[c], pkt.src_w[c], CV_8UC3);
            size_t nbytes = static_cast<size_t>(pkt.src_w[c]) * pkt.src_h[c] * 3;
            if (cudaMemcpy(pkt.full_host_images[c].data, frame.yoloimages[c].gpu_bgrptr, nbytes,
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
              pkt.full_host_images[c].release();
            }
          }
        }
      }

      pkt.full_host_depths.resize(slots_.size());
      for (size_t s = 0; s < slots_.size(); ++s) {
        if (slots_[s]->cfg.model.task != yolo::TaskType::Depth) continue;
        pkt.full_host_depths[s].resize(kNumCameras);
        for (int c = 0; c < kNumCameras; ++c) {
          const auto &res = pkt.all_results[s][c];
          if (!res.depth) continue;
          const bool need_raw = slots_[s]->depth_raw_pubs[c].getNumSubscribers() > 0;
          const bool need_vis = save_output_ || slots_[s]->vis_pubs[c].getNumSubscribers() > 0;
          const bool need_cpu_grid = pkt.need_depth_grid && !pkt.has_gpu_depth_grid &&
                                     static_cast<int>(s) == first_depth_slot_;
          if (need_raw || need_vis || need_cpu_grid) {
            cv::Mat storage;
            cv::Mat view = ensure_depth_host_mat(*res.depth, storage);
            if (!view.empty()) {
              pkt.full_host_depths[s][c] = storage.empty() ? view.clone() : std::move(storage);
            }
          }
        }
      }

      pkt.gpu_vis_ms = elapsed_ms(t_inferred, std::chrono::steady_clock::now());

      // 立即释放显存槽并移交 Stage 3，Stage 2 马上投入下一帧推理
      {
        std::lock_guard<std::mutex> lk(pipe_mu_);
        if (mark_pipe_read_event) {
          pipe_read_pending_[my_buf] = true;
        }
        infer_buf_ = -1;
      }
      std::vector<int> dropped_grid_slots;
      {
        std::lock_guard<std::mutex> lk(vis_mu_);
        while (vis_queue_.size() >= 2) {
          if (vis_queue_.front().async_grid_slot >= 0) {
            dropped_grid_slots.push_back(vis_queue_.front().async_grid_slot);
          }
          vis_queue_.pop_front();
        }
        vis_queue_.push_back(std::move(pkt));
      }
      if (!dropped_grid_slots.empty()) {
        for (int ds : dropped_grid_slots) {
          if (gpu_grid_renderer_) gpu_grid_renderer_->sync_grid_slot(ds);
        }
        std::lock_guard<std::mutex> lk(vis_mu_);
        for (int ds : dropped_grid_slots) grid_slot_in_use_[ds] = false;
      }
      vis_cv_.notify_all();
    }
  }

  // Stage 3: 独立 CPU 可视化与 ROS 发布线程（细框/骨架/标签 + 发布，与下一帧推理完全重叠）
  void vis_loop() {
    std::deque<std::chrono::steady_clock::time_point> pub_stamps;
    auto elapsed_ms = [](const auto &a, const auto &b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };

    while (true) {
      VisPacket pkt;
      {
        std::unique_lock<std::mutex> lk(vis_mu_);
        vis_cv_.wait(lk, [this]() { return stop_vis_ || !vis_queue_.empty(); });
        if (stop_vis_ && vis_queue_.empty()) break;
        pkt = std::move(vis_queue_.front());
        vis_queue_.pop_front();
      }

      const auto t_cpu_start = std::chrono::steady_clock::now();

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

      std::vector<cv::Mat> combined_grid_frames(
          (pkt.need_combined_grid && !pkt.has_gpu_combined_grid) ? kNumCameras : 0);
      std::vector<cv::Mat> depth_grid_frames(
          (pkt.need_depth_grid && !pkt.has_gpu_depth_grid) ? kNumCameras : 0);

      // 按需发布全尺寸单路话题与落盘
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
          const auto &res = pkt.all_results[s][c];
          const auto &header = pkt.headers[c];

          if (cfg.model.task == yolo::TaskType::Depth) {
            if (s >= pkt.full_host_depths.size() || c >= static_cast<int>(pkt.full_host_depths[s].size()) ||
                pkt.full_host_depths[s][c].empty()) {
              continue;
            }
            const cv::Mat &raw_view = pkt.full_host_depths[s][c];
            const bool need_raw = slot->depth_raw_pubs[c].getNumSubscribers() > 0;
            const bool need_vis = !slot_save_dir.empty() || slot->vis_pubs[c].getNumSubscribers() > 0;
            const bool need_cpu_depth_grid = pkt.need_depth_grid && !pkt.has_gpu_depth_grid &&
                                             static_cast<int>(s) == first_depth_slot_;

            if (need_raw) {
              slot->depth_raw_pubs[c].publish(
                  cv_bridge::CvImage(header, sensor_msgs::image_encodings::TYPE_32FC1, raw_view)
                      .toImageMsg());
            }
            if (need_vis) {
              cv::Mat color_depth = depth_mat_to_color(raw_view, cfg.vis);
              if (!color_depth.empty()) {
                if (!slot_save_dir.empty()) {
                  std::string fn =
                      slot_save_dir + "/depth_vis_camera" + std::to_string(c + 1) + ".jpg";
                  cv::imwrite(fn, color_depth);
                }
                if (slot->vis_pubs[c].getNumSubscribers() > 0) {
                  slot->vis_pubs[c].publish(
                      cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, color_depth)
                          .toImageMsg());
                }
                if (need_cpu_depth_grid) depth_grid_frames[c] = color_depth;
              }
            } else if (need_cpu_depth_grid) {
              cv::Mat small_depth;
              cv::resize(raw_view, small_depth, cv::Size(kGridTileW, kGridTileH), 0, 0,
                         cv::INTER_AREA);
              depth_grid_frames[c] = depth_mat_to_color(small_depth, cfg.vis);
            }
          } else {
            const bool need_vis_pub = slot->vis_pubs[c].getNumSubscribers() > 0;
            const bool need_single_combined_pub =
                combine_overlay_ && !combined_pubs_.empty() && non_depth_slots_ == 1 &&
                combined_pubs_[c].getNumSubscribers() > 0;
            const bool need_cpu_single_grid =
                non_depth_slots_ == 1 && pkt.need_combined_grid && !pkt.has_gpu_combined_grid;
            if (slot_save_dir.empty() && !need_vis_pub && !need_single_combined_pub &&
                !need_cpu_single_grid) {
              continue;
            }
            if (pkt.full_host_images[c].empty()) continue;

            cv::Mat vis_img = pkt.full_host_images[c].clone();
            draw_frame_result(vis_img, res, cfg.vis);
            if (!slot_save_dir.empty()) {
              std::string fn =
                  slot_save_dir + "/detection_result_camera" + std::to_string(c + 1) + ".jpg";
              cv::imwrite(fn, vis_img);
            }
            if (need_vis_pub || need_single_combined_pub) {
              sensor_msgs::ImagePtr img_msg =
                  cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, vis_img)
                      .toImageMsg();
              if (need_vis_pub) slot->vis_pubs[c].publish(img_msg);
              if (need_single_combined_pub) combined_pubs_[c].publish(img_msg);
            }
            if (need_cpu_single_grid) combined_grid_frames[c] = vis_img;
          }
        }
      }

      // 多非深度任务单路全尺寸叠加输出
      if (combine_overlay_ && !combined_pubs_.empty() && non_depth_slots_ != 1) {
        for (int c = 0; c < kNumCameras; ++c) {
          const bool need_cam_pub = combined_pubs_[c].getNumSubscribers() > 0;
          const bool need_cpu_grid = pkt.need_combined_grid && !pkt.has_gpu_combined_grid;
          if (!need_cam_pub && !need_cpu_grid) continue;
          if (pkt.full_host_images[c].empty()) continue;
          cv::Mat combined = pkt.full_host_images[c].clone();
          for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
            draw_frame_result(combined, pkt.all_results[s][c], slots_[s]->cfg.vis);
          }
          if (need_cam_pub) {
            combined_pubs_[c].publish(
                cv_bridge::CvImage(pkt.headers[c], sensor_msgs::image_encodings::BGR8, combined)
                    .toImageMsg());
          }
          if (need_cpu_grid) combined_grid_frames[c] = combined;
        }
      }

      // 若使用异步 GPU 拼图槽位，在此阻塞等待其完成事件（0% CPU 自旋），零拷贝直接绘制与发布
      if (pkt.async_grid_slot >= 0 && gpu_grid_renderer_) {
        if (!gpu_grid_renderer_->sync_grid_slot(pkt.async_grid_slot)) {
          pkt.async_has_bgr_grid = false;
          pkt.async_has_depth_grid = false;
        }
      }

      // 发布 3x2 六路叠加拼图（GPU 已完成原图缩略 + 掩码混合，CPU 仅绘制细框/骨架/文字标签）
      if (pkt.need_combined_grid) {
        cv::Mat grid;
        if (pkt.async_grid_slot >= 0 && pkt.async_has_bgr_grid && gpu_grid_renderer_ &&
            gpu_grid_renderer_->pinned_bgr_grid(pkt.async_grid_slot) != nullptr) {
          grid = cv::Mat(kGridRows * kGridTileH, kGridCols * kGridTileW, CV_8UC3,
                         gpu_grid_renderer_->pinned_bgr_grid(pkt.async_grid_slot));
        } else if (pkt.has_gpu_combined_grid && !pkt.combined_grid_bgr.empty()) {
          grid = std::move(pkt.combined_grid_bgr);
        }
        if (!grid.empty()) {
          for (int c = 0; c < kNumCameras; ++c) {
            if (pkt.src_w[c] <= 0 || pkt.src_h[c] <= 0) continue;
            int row = c / kGridCols;
            int col = c % kGridCols;
            cv::Mat tile_roi =
                grid(cv::Rect(col * kGridTileW, row * kGridTileH, kGridTileW, kGridTileH));
            float sx = static_cast<float>(kGridTileW) / static_cast<float>(pkt.src_w[c]);
            float sy = static_cast<float>(kGridTileH) / static_cast<float>(pkt.src_h[c]);
            for (size_t s = 0; s < slots_.size(); ++s) {
              if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
              draw_scaled_vectors_on_tile(tile_roi, pkt.all_results[s][c], slots_[s]->cfg.vis, sx,
                                          sy);
            }
          }
          draw_grid_chrome(grid);
        } else {
          grid = build_camera_grid(combined_grid_frames);
        }
        combined_grid_pub_.publish(
            cv_bridge::CvImage(pkt.headers[0], sensor_msgs::image_encodings::BGR8, grid)
                .toImageMsg());
      }

      // 发布 3x2 六路深度伪彩拼图（GPU 已完成缩略 + Min/Max + Turbo LUT，CPU 仅加标题栏）
      if (pkt.need_depth_grid) {
        cv::Mat grid;
        if (pkt.async_grid_slot >= 0 && pkt.async_has_depth_grid && gpu_grid_renderer_ &&
            gpu_grid_renderer_->pinned_depth_grid(pkt.async_grid_slot) != nullptr) {
          grid = cv::Mat(kGridRows * kGridTileH, kGridCols * kGridTileW, CV_8UC3,
                         gpu_grid_renderer_->pinned_depth_grid(pkt.async_grid_slot));
        } else if (pkt.has_gpu_depth_grid && !pkt.depth_grid_bgr.empty()) {
          grid = std::move(pkt.depth_grid_bgr);
        }
        if (!grid.empty()) {
          draw_grid_chrome(grid);
        } else {
          grid = build_camera_grid(depth_grid_frames);
        }
        depth_grid_pub_.publish(
            cv_bridge::CvImage(pkt.headers[0], sensor_msgs::image_encodings::BGR8, grid)
                .toImageMsg());
      }

      if (pkt.async_grid_slot >= 0) {
        std::lock_guard<std::mutex> lk(vis_mu_);
        grid_slot_in_use_[pkt.async_grid_slot] = false;
        vis_cv_.notify_all();
      }

      const auto t_done = std::chrono::steady_clock::now();
      pub_stamps.push_back(t_done);
      while (pub_stamps.size() > 2 && elapsed_ms(pub_stamps.front(), t_done) > 2000.0) {
        pub_stamps.pop_front();
      }
      double out_fps = 0.0;
      if (pub_stamps.size() >= 2) {
        double span_s = elapsed_ms(pub_stamps.front(), pub_stamps.back()) / 1000.0;
        if (span_s > 1e-3) out_fps = static_cast<double>(pub_stamps.size() - 1) / span_s;
      }

      const double cpu_vis_ms = elapsed_ms(t_cpu_start, t_done);
      const double e2e_ms = elapsed_ms(pkt.t_cb_start, t_done);
      const double stage1_ms = pkt.decode_ms + pkt.upload_ms;
      const double stage2_ms = pkt.infer_ms + pkt.gpu_vis_ms;
      const double bottleneck_ms = std::max(stage1_ms, std::max(stage2_ms, cpu_vis_ms));
      const double pipe_cap_fps = bottleneck_ms > 0.0 ? (1000.0 / bottleneck_ms) : 0.0;

      ROS_INFO_THROTTLE(
          2.0,
          "[6-Cam Perf] models=%zu decode=%.1fms(%s) infer=%.1fms gpu_vis=%.1fms cpu_vis=%.1fms "
          "e2e=%.1fms pipe_cap=%.1ffps out=%.1ffps drop=%llu",
          slots_.size(), pkt.decode_ms, pkt.decoded_on_gpu ? "nvJPEGx6" : "CPUx6", pkt.infer_ms,
          pkt.gpu_vis_ms, cpu_vis_ms, e2e_ms, pipe_cap_fps, out_fps,
          static_cast<unsigned long long>(dropped_decode_frames_.load(std::memory_order_relaxed)));
    }
  }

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
  std::vector<std::unique_ptr<SharedPreprocGroup>> shared_preproc_groups_;
  std::array<std::array<std::unique_ptr<trt::Memory<uint8_t>>, kNumCameras>, kNumPipeBufs>
      shared_gpu_inputs_;
  std::array<DecodedFrameSlot, kNumPipeBufs> pipe_slots_;
  std::unique_ptr<ParallelDecodePool> decode_pool_;
  std::shared_ptr<yolo::IGpuJpegDecoder> gpu_jpeg_decoder_;
  std::shared_ptr<yolo::IGpuGridRenderer> gpu_grid_renderer_;
  cudaStream_t upload_stream_ = nullptr;
  cudaStream_t vis_stream_ = nullptr;
  cudaStream_t preproc_stream_ = nullptr;
  cudaStream_t serial_infer_stream_ = nullptr;

  std::mutex pipe_mu_;
  std::condition_variable pipe_cv_;
  std::array<sensor_msgs::CompressedImageConstPtr, kNumCameras> latest_raw_images_;
  std::chrono::steady_clock::time_point latest_raw_stamp_;
  bool has_latest_raw_ = false;
  int ready_buf_ = -1;
  int infer_buf_ = -1;
  std::array<cudaEvent_t, kNumPipeBufs> pipe_read_done_ev_{nullptr, nullptr, nullptr};
  std::array<bool, kNumPipeBufs> pipe_read_pending_{false, false, false};
  uint64_t infer_frame_idx_ = 0;
  bool stop_pipeline_ = false;
  std::atomic<uint64_t> dropped_decode_frames_{0};
  std::thread decode_thread_;
  std::thread infer_thread_;

  std::mutex vis_mu_;
  std::condition_variable vis_cv_;
  std::array<bool, kNumPipeBufs> grid_slot_in_use_{false, false, false};
  int next_grid_slot_ = 0;
  std::deque<VisPacket> vis_queue_;
  bool stop_vis_ = false;
  std::thread vis_thread_;

  std::vector<ros::Publisher> combined_pubs_;
  ros::Publisher combined_grid_pub_;
  ros::Publisher depth_grid_pub_;

  int non_depth_slots_ = 0;
  int first_depth_slot_ = -1;
  bool save_output_ = false;
  bool combine_overlay_ = false;
  bool single_model_mode_ = true;
  bool serial_gpu_execution_ = true;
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
  bool combine_overlay = true;
  bool use_nvjpeg = true;
  bool serial_gpu_execution = true;
  get_param("save_output", save_output, false);
  get_param("combine_overlay", combine_overlay, true);
  get_param("use_nvjpeg", use_nvjpeg, true);
  get_param("serial_gpu_execution", serial_gpu_execution, true);

  // 从 multi_task.yaml (ROS 参数) 加载默认类别标签与骨架配置
  std::vector<std::string> default_coco_labels;
  std::vector<std::string> default_dota_labels;
  std::vector<std::pair<int, int>> default_coco_skeleton;
  XmlRpc::XmlRpcValue vis_param;
  if (load_xmlrpc_param(pnh, nh, "coco_labels", vis_param)) {
    parse_string_list(vis_param, default_coco_labels);
  }
  if (load_xmlrpc_param(pnh, nh, "dota_labels", vis_param)) {
    parse_string_list(vis_param, default_dota_labels);
  }
  if (load_xmlrpc_param(pnh, nh, "coco_skeleton", vis_param)) {
    parse_skeleton_list(vis_param, default_coco_skeleton);
  }

  // 从 YAML 加载模型配置列表 (~models 或全局 /models，支持 1 个或多个模型并发)
  XmlRpc::XmlRpcValue models_param;
  if (!load_xmlrpc_param(pnh, nh, "models", models_param) ||
      models_param.getType() != XmlRpc::XmlRpcValue::TypeArray || models_param.size() == 0) {
    ROS_ERROR("Missing or empty 'models' YAML list. Launch via multi_task.launch with multi_task.yaml.");
    return -1;
  }

  std::vector<ModelSlotConfig> slot_configs;
  slot_configs.reserve(models_param.size());
  for (int i = 0; i < models_param.size(); ++i) {
    ModelSlotConfig cfg;
    if (!parse_slot_from_xmlrpc(models_param[i], static_cast<size_t>(i), cfg)) {
      return -1;
    }
    if (cfg.vis.labels.empty()) {
      cfg.vis.labels =
          (cfg.model.task == yolo::TaskType::OBB) ? default_dota_labels : default_coco_labels;
    }
    if (cfg.vis.skeleton.empty() && cfg.model.task == yolo::TaskType::Pose) {
      cfg.vis.skeleton = default_coco_skeleton;
    }
    slot_configs.push_back(std::move(cfg));
  }

  YoloDetectNode yolo_node(slot_configs, save_output, combine_overlay, use_nvjpeg,
                           serial_gpu_execution);
  if (!yolo_node.is_ok()) {
    return -1;
  }

  ros::spin();
  return 0;
}
