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

  out.output_topic_prefix = default_topic_prefix(out.model.task, out.name);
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
    gpu_jpeg_decoder_ = yolo::create_gpu_jpeg_decoder(kNumCameras);
    gpu_grid_renderer_ = yolo::create_gpu_grid_renderer();
    ROS_INFO("CUDA acceleration: nvJPEG=%s, gpu_grid_renderer=%s",
             gpu_jpeg_decoder_ ? "ON" : "OFF (CPU fallback)",
             gpu_grid_renderer_ ? "ON" : "OFF (CPU fallback)");

    for (const auto &cfg : slot_configs) {
      auto slot = std::make_unique<ModelSlot>();
      slot->cfg = cfg;
      if (cudaStreamCreateWithFlags(&slot->stream, cudaStreamNonBlocking) != cudaSuccess) {
        ROS_ERROR("Failed to create CUDA stream for model '%s'.", cfg.name.c_str());
        slots_.clear();
        ros::shutdown();
        return;
      }

      yolo::ModelConfig model_cfg = cfg.model;
      if (model_cfg.task == yolo::TaskType::Depth) {
        // Keep full-resolution float32 depth on GPU; host D2H happens lazily only when subscribed.
        model_cfg.depth_host_copy = false;
      }
      bool started =
          slot->cpm.start([model_cfg]() { return yolo::load(model_cfg); }, kNumCameras, slot->stream);
      if (!started) {
        ROS_ERROR("Failed to load model '%s' (model=%s, task=%s, engine=%s).", cfg.name.c_str(),
                  yolo::version_name(cfg.model.version), yolo::task_name(cfg.model.task),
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

      ROS_INFO("Loaded model '%s': model=%s, task=%s, engine=%s, vis_topic=%s_{1..6}",
               cfg.name.c_str(), yolo::version_name(cfg.model.version),
               yolo::task_name(cfg.model.task), cfg.model.engine_file.c_str(),
               cfg.output_topic_prefix.c_str());
      slots_.push_back(std::move(slot));
    }

    if (combine_overlay_) {
      combined_pubs_.reserve(kNumCameras);
      for (int c = 0; c < kNumCameras; ++c) {
        combined_pubs_.push_back(
            nh_.advertise<sensor_msgs::Image>("combined_result_" + std::to_string(c + 1), 1));
      }
      combined_grid_pub_ = nh_.advertise<sensor_msgs::Image>("combined_grid", 1);
    }
    for (const auto &slot : slots_) {
      if (slot->cfg.model.task == yolo::TaskType::Depth) {
        depth_grid_pub_ = nh_.advertise<sensor_msgs::Image>("depth_grid", 1);
        break;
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
    gpu_grid_renderer_.reset();
    gpu_jpeg_decoder_.reset();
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
    const auto t_cb_start = std::chrono::steady_clock::now();

    const std::vector<sensor_msgs::CompressedImageConstPtr> input_images = {
        img1, img2, img3, img4, img5, img6};
    for (size_t i = 0; i < input_images.size(); ++i) {
      if (!input_images[i] || input_images[i]->data.empty()) {
        ROS_WARN("Received null or empty compressed image at camera index %zu", i);
        return;
      }
    }

    // 优先使用 nvJPEG 在 GPU 上批量直接解码 6 路 JPEG 到显存（省去 CPU 解码与 H2D 上传）
    bool decoded_on_gpu = false;
    std::vector<yolo::DecodedGpuImage> decoded_gpu;
    std::vector<yolo::Image> yoloimages;
    yoloimages.reserve(kNumCameras);
    std::vector<cv::Mat> host_images(kNumCameras);  // 仅在需要全尺寸 CPU 绘制/落盘时懒拷贝

    if (gpu_jpeg_decoder_) {
      std::vector<const uint8_t *> bitstreams(kNumCameras);
      std::vector<size_t> lengths(kNumCameras);
      for (int i = 0; i < kNumCameras; ++i) {
        bitstreams[i] = input_images[i]->data.data();
        lengths[i] = input_images[i]->data.size();
      }
      if (gpu_jpeg_decoder_->decode_batch(bitstreams, lengths, decoded_gpu, upload_stream_) &&
          static_cast<int>(decoded_gpu.size()) == kNumCameras) {
        decoded_on_gpu = true;
        for (int i = 0; i < kNumCameras; ++i) {
          yoloimages.push_back(yolo::Image::from_gpu(decoded_gpu[i].gpu_bgr, decoded_gpu[i].width,
                                                     decoded_gpu[i].height));
        }
      }
    }

    std::chrono::steady_clock::time_point t_decoded;
    std::chrono::steady_clock::time_point t_uploaded;

    if (decoded_on_gpu) {
      t_decoded = std::chrono::steady_clock::now();
      t_uploaded = t_decoded;
    } else {
      // 非 JPEG 或异常编码回退至 OpenCV CPU 解码 + 共享显存 H2D 上传
      try {
        for (int i = 0; i < kNumCameras; ++i) {
          cv_bridge::CvImagePtr cv_ptr =
              cv_bridge::toCvCopy(input_images[i], sensor_msgs::image_encodings::BGR8);
          if (!cv_ptr || cv_ptr->image.empty()) {
            ROS_WARN("Decoded empty image at camera index %d", i);
            return;
          }
          host_images[i] =
              cv_ptr->image.isContinuous() ? cv_ptr->image : cv_ptr->image.clone();
        }
      } catch (cv_bridge::Exception &e) {
        ROS_ERROR("cv_bridge exception: %s", e.what());
        return;
      }
      t_decoded = std::chrono::steady_clock::now();

      for (int i = 0; i < kNumCameras; ++i) {
        size_t nbytes = static_cast<size_t>(host_images[i].cols) * host_images[i].rows * 3;
        uint8_t *host_buf = shared_gpu_inputs_[i]->cpu(nbytes);
        uint8_t *gpu_buf = shared_gpu_inputs_[i]->gpu(nbytes);
        std::memcpy(host_buf, host_images[i].data, nbytes);
        cudaError_t err =
            cudaMemcpyAsync(gpu_buf, host_buf, nbytes, cudaMemcpyHostToDevice, upload_stream_);
        if (err != cudaSuccess) {
          ROS_ERROR("Shared H2D cudaMemcpyAsync failed: %s", cudaGetErrorString(err));
          return;
        }
        yoloimages.emplace_back(host_images[i].data, host_images[i].cols, host_images[i].rows,
                                gpu_buf);
      }
      if (cudaStreamSynchronize(upload_stream_) != cudaSuccess) {
        ROS_ERROR("Shared upload stream synchronize failed.");
        return;
      }
      t_uploaded = std::chrono::steady_clock::now();
    }

    auto get_host_image = [&](int c) -> const cv::Mat & {
      if (!host_images[c].empty()) return host_images[c];
      const auto &im = yoloimages[c];
      if (im.gpu_bgrptr && im.width > 0 && im.height > 0) {
        host_images[c].create(im.height, im.width, CV_8UC3);
        size_t nbytes = static_cast<size_t>(im.width) * im.height * 3;
        if (cudaMemcpy(host_images[c].data, im.gpu_bgrptr, nbytes, cudaMemcpyDeviceToHost) !=
            cudaSuccess) {
          host_images[c].release();
        }
      }
      return host_images[c];
    };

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
    const auto t_inferred = std::chrono::steady_clock::now();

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

    // 统计非深度任务数量与首个深度模型索引
    int non_depth_slots = 0;
    int first_depth_slot = -1;
    for (size_t s = 0; s < slots_.size(); ++s) {
      if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) {
        if (first_depth_slot < 0) first_depth_slot = static_cast<int>(s);
      } else {
        ++non_depth_slots;
      }
    }

    const bool need_combined_grid =
        combine_overlay_ && combined_grid_pub_ && combined_grid_pub_.getNumSubscribers() > 0;
    const bool need_depth_grid =
        first_depth_slot >= 0 && depth_grid_pub_ && depth_grid_pub_.getNumSubscribers() > 0;
    const bool use_gpu_combined_grid = need_combined_grid && gpu_grid_renderer_ != nullptr;
    const bool use_gpu_depth_grid = need_depth_grid && gpu_grid_renderer_ != nullptr;

    std::vector<cv::Mat> combined_grid_frames(
        (need_combined_grid && !use_gpu_combined_grid) ? kNumCameras : 0);
    std::vector<cv::Mat> depth_grid_frames(
        (need_depth_grid && !use_gpu_depth_grid) ? kNumCameras : 0);

    // 逐模型按需全尺寸可视化与 ROS 发布（仅当对应单路话题有订阅或开启落盘时才拷贝到 CPU）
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
          if (!res.depth) continue;
          const bool need_raw = slot->depth_raw_pubs[c].getNumSubscribers() > 0;
          const bool need_vis = !slot_save_dir.empty() || slot->vis_pubs[c].getNumSubscribers() > 0;
          const bool need_cpu_depth_grid =
              need_depth_grid && !use_gpu_depth_grid && static_cast<int>(s) == first_depth_slot;
          if (!need_raw && !need_vis && !need_cpu_depth_grid) continue;

          cv::Mat raw_storage;
          cv::Mat raw_view = ensure_depth_host_mat(*res.depth, raw_storage);
          if (raw_view.empty()) continue;

          if (need_raw) {
            sensor_msgs::ImagePtr raw_msg =
                cv_bridge::CvImage(header, sensor_msgs::image_encodings::TYPE_32FC1, raw_view)
                    .toImageMsg();
            slot->depth_raw_pubs[c].publish(raw_msg);
          }
          if (need_vis) {
            cv::Mat color_depth = depth_mat_to_color(raw_view, cfg.vis);
            if (!color_depth.empty()) {
              if (!slot_save_dir.empty()) {
                std::string fn = slot_save_dir + "/depth_vis_camera" + std::to_string(c + 1) + ".jpg";
                cv::imwrite(fn, color_depth);
              }
              if (slot->vis_pubs[c].getNumSubscribers() > 0) {
                sensor_msgs::ImagePtr vis_msg =
                    cv_bridge::CvImage(header, sensor_msgs::image_encodings::BGR8, color_depth)
                        .toImageMsg();
                slot->vis_pubs[c].publish(vis_msg);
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
              combine_overlay_ && !combined_pubs_.empty() && non_depth_slots == 1 &&
              combined_pubs_[c].getNumSubscribers() > 0;
          const bool need_cpu_single_grid =
              non_depth_slots == 1 && need_combined_grid && !use_gpu_combined_grid;
          if (slot_save_dir.empty() && !need_vis_pub && !need_single_combined_pub &&
              !need_cpu_single_grid) {
            continue;
          }

          const cv::Mat &host_img = get_host_image(c);
          if (host_img.empty()) continue;
          cv::Mat vis_img = host_img.clone();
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

    // 多非深度任务单路全尺寸叠加输出（仅在对应单路 combined_result_{1..6} 被订阅时运行）
    if (combine_overlay_ && !combined_pubs_.empty() && non_depth_slots != 1) {
      for (int c = 0; c < kNumCameras; ++c) {
        const bool need_cam_pub = combined_pubs_[c].getNumSubscribers() > 0;
        const bool need_cpu_grid = need_combined_grid && !use_gpu_combined_grid;
        if (!need_cam_pub && !need_cpu_grid) continue;
        const cv::Mat &host_img = get_host_image(c);
        if (host_img.empty()) continue;
        cv::Mat combined = host_img.clone();
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
          draw_frame_result(combined, all_results[s][c], slots_[s]->cfg.vis);
        }
        if (need_cam_pub) {
          sensor_msgs::ImagePtr combined_msg =
              cv_bridge::CvImage(input_images[c]->header, sensor_msgs::image_encodings::BGR8,
                                 combined)
                  .toImageMsg();
          combined_pubs_[c].publish(combined_msg);
        }
        if (need_cpu_grid) combined_grid_frames[c] = combined;
      }
    }

    // GPU 加速 3x2 六路叠加拼图：显存原图缩略 + GPU Segment 掩码融合 -> 回传紧凑拼图后 CPU 画框/骨架/标签
    if (need_combined_grid) {
      cv::Mat grid;
      if (use_gpu_combined_grid) {
        std::vector<yolo::GridMaskOverlay> grid_masks;
        for (size_t s = 0; s < slots_.size(); ++s) {
          if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
          const auto &opts = slots_[s]->cfg.vis;
          const uint8_t thresh_u8 =
              static_cast<uint8_t>(std::max(0.0f, std::min(255.0f, opts.mask_threshold * 255.0f)));
          const uint8_t alpha_u8 = static_cast<uint8_t>(
              std::max(0.0f, std::min(255.0f, opts.mask_alpha * 256.0f + 0.5f)));
          for (int c = 0; c < kNumCameras; ++c) {
            for (const auto &obj : all_results[s][c].objects) {
              if (!obj.mask || obj.mask->width <= 0 || obj.mask->height <= 0 ||
                  obj.mask->data.empty()) {
                continue;
              }
              uint8_t b, g, r;
              std::tie(b, g, r) = random_color(obj.class_label);
              yolo::GridMaskOverlay gm;
              gm.cam_index = c;
              gm.src_w = yoloimages[c].width;
              gm.src_h = yoloimages[c].height;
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
        grid.create(kGridRows * kGridTileH, kGridCols * kGridTileW, CV_8UC3);
        gpu_grid_renderer_->render_bgr_grid(yoloimages, grid_masks, kGridCols, kGridRows,
                                            kGridTileW, kGridTileH, grid.data, upload_stream_);
        for (int c = 0; c < kNumCameras; ++c) {
          if (yoloimages[c].width <= 0 || yoloimages[c].height <= 0) continue;
          int row = c / kGridCols;
          int col = c % kGridCols;
          cv::Mat tile_roi =
              grid(cv::Rect(col * kGridTileW, row * kGridTileH, kGridTileW, kGridTileH));
          float sx = static_cast<float>(kGridTileW) / static_cast<float>(yoloimages[c].width);
          float sy = static_cast<float>(kGridTileH) / static_cast<float>(yoloimages[c].height);
          for (size_t s = 0; s < slots_.size(); ++s) {
            if (slots_[s]->cfg.model.task == yolo::TaskType::Depth) continue;
            draw_scaled_vectors_on_tile(tile_roi, all_results[s][c], slots_[s]->cfg.vis, sx, sy);
          }
        }
        draw_grid_chrome(grid);
      } else {
        grid = build_camera_grid(combined_grid_frames);
      }
      combined_grid_pub_.publish(
          cv_bridge::CvImage(input_images[0]->header, sensor_msgs::image_encodings::BGR8, grid)
              .toImageMsg());
    }

    // GPU 加速 3x2 六路深度拼图：显存深度缩略 + 每路 Min/Max 归一化 + 常量内存 Turbo LUT 着色
    if (need_depth_grid) {
      cv::Mat grid;
      if (use_gpu_depth_grid) {
        std::vector<const float *> gpu_depths(kNumCameras, nullptr);
        std::vector<int> src_w(kNumCameras, 0);
        std::vector<int> src_h(kNumCameras, 0);
        for (int c = 0; c < kNumCameras; ++c) {
          const auto &dep = all_results[first_depth_slot][c].depth;
          if (dep && dep->gpu_data && dep->width > 0 && dep->height > 0) {
            gpu_depths[c] = dep->gpu_data;
            src_w[c] = dep->width;
            src_h[c] = dep->height;
          }
        }
        const auto &dopts = slots_[first_depth_slot]->cfg.vis;
        grid.create(kGridRows * kGridTileH, kGridCols * kGridTileW, CV_8UC3);
        gpu_grid_renderer_->render_depth_grid(gpu_depths, src_w, src_h, dopts.depth_min,
                                              dopts.depth_max, kGridCols, kGridRows, kGridTileW,
                                              kGridTileH, grid.data, upload_stream_);
        draw_grid_chrome(grid);
      } else {
        grid = build_camera_grid(depth_grid_frames);
      }
      depth_grid_pub_.publish(
          cv_bridge::CvImage(input_images[0]->header, sensor_msgs::image_encodings::BGR8, grid)
              .toImageMsg());
    }

    const auto t_done = std::chrono::steady_clock::now();
    auto ms = [](const auto &a, const auto &b) {
      return std::chrono::duration<double, std::milli>(b - a).count();
    };
    double total_ms = ms(t_cb_start, t_done);
    ROS_INFO_THROTTLE(2.0,
                      "[6-Cam Perf] models=%zu decode=%.1fms(%s) upload=%.1fms infer=%.1fms "
                      "vis_pub=%.1fms total=%.1fms (%.1f fps)",
                      slots_.size(), ms(t_cb_start, t_decoded),
                      decoded_on_gpu ? "nvJPEG" : "CPU", ms(t_decoded, t_uploaded),
                      ms(t_uploaded, t_inferred), ms(t_inferred, t_done), total_ms,
                      total_ms > 0.0 ? 1000.0 / total_ms : 0.0);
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
  std::shared_ptr<yolo::IGpuJpegDecoder> gpu_jpeg_decoder_;
  std::shared_ptr<yolo::IGpuGridRenderer> gpu_grid_renderer_;
  cudaStream_t upload_stream_ = nullptr;
  std::vector<ros::Publisher> combined_pubs_;
  ros::Publisher combined_grid_pub_;
  ros::Publisher depth_grid_pub_;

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
  bool combine_overlay = true;
  get_param("save_output", save_output, false);
  get_param("combine_overlay", combine_overlay, true);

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

  YoloDetectNode yolo_node(slot_configs, save_output, combine_overlay);
  if (!yolo_node.is_ok()) {
    return -1;
  }

  ros::spin();
  return 0;
}
