#include "ros/visualizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <tuple>

#include "yolo.hpp"

namespace yolo {

static const char *kCocoLabels[] = {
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

static constexpr int kNumCocoLabels = sizeof(kCocoLabels) / sizeof(kCocoLabels[0]);

static const char *kDotaLabels[] = {
    "plane",          "ship",             "storage tank", "baseball diamond",
    "tennis court",   "basketball court", "ground track field", "harbor",
    "bridge",         "large vehicle",    "small vehicle", "helicopter",
    "roundabout",     "soccer ball field","swimming pool"};

static constexpr int kNumDotaLabels = sizeof(kDotaLabels) / sizeof(kDotaLabels[0]);

// Standard COCO 17-keypoint skeleton (0-based indices)
static const int kCocoSkeleton[][2] = {
    {15, 13}, {13, 11}, {16, 14}, {14, 12}, {11, 12}, {5, 11}, {6, 12},
    {5, 6},   {5, 7},   {6, 8},   {7, 9},   {8, 10},  {1, 2},  {0, 1},
    {0, 2},   {1, 3},   {2, 4},   {3, 5},   {4, 6}};

static constexpr int kNumCocoSkeleton = sizeof(kCocoSkeleton) / sizeof(kCocoSkeleton[0]);

static std::string get_label_name(TaskType task, int class_label) {
  if (task == TaskType::OBB) {
    if (class_label >= 0 && class_label < kNumDotaLabels) {
      return kDotaLabels[class_label];
    }
  } else {
    if (class_label >= 0 && class_label < kNumCocoLabels) {
      return kCocoLabels[class_label];
    }
  }
  return "class_" + std::to_string(class_label);
}

static void draw_label_tag(cv::Mat &image, int x, int y, const std::string &caption,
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

static void draw_detect_or_seg_or_pose(cv::Mat &image, const FrameResult &result,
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

static void draw_obb(cv::Mat &image, const FrameResult &result) {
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

    std::string name = get_label_name(TaskType::OBB, obj.class_label);
    std::string caption = cv::format("%s %.2f", name.c_str(), obj.confidence);
    draw_label_tag(image, static_cast<int>(min_x), static_cast<int>(min_y), caption, color);
  }
}

cv::Mat depth_to_raw_mat(const DepthResult &depth) {
  if (depth.width <= 0 || depth.height <= 0 ||
      depth.data.size() < static_cast<size_t>(depth.width) * depth.height) {
    return cv::Mat();
  }
  cv::Mat mat(depth.height, depth.width, CV_32FC1);
  std::memcpy(mat.data, depth.data.data(),
              static_cast<size_t>(depth.width) * depth.height * sizeof(float));
  return mat;
}

cv::Mat depth_to_color_mat(const DepthResult &depth, const VisualizeOptions &opts) {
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

void draw_frame_result(cv::Mat &image, const FrameResult &result, const VisualizeOptions &opts) {
  if (image.empty()) return;
  if (result.task == TaskType::Depth) {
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

  if (result.task == TaskType::OBB) {
    draw_obb(image, result);
  } else {
    draw_detect_or_seg_or_pose(image, result, opts);
  }
}

}  // namespace yolo
