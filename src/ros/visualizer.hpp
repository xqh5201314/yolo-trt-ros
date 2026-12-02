#ifndef __YOLO_ROS_VISUALIZER_HPP__
#define __YOLO_ROS_VISUALIZER_HPP__

#include <opencv2/opencv.hpp>

#include "tasks/yolo_types.hpp"

namespace yolo {

struct VisualizeOptions {
  float mask_threshold = 0.5f;
  float mask_alpha = 0.45f;
  float keypoint_threshold = 0.5f;
  float depth_min = 0.0f;  // If depth_max > depth_min, clip to [depth_min, depth_max]
  float depth_max = 0.0f;  // Otherwise auto min-max normalize per frame
  int depth_colormap = cv::COLORMAP_TURBO;
};

// Draws Detect / Segment / Pose / OBB overlays onto an existing BGR8 image in-place.
void draw_frame_result(cv::Mat &image, const FrameResult &result,
                       const VisualizeOptions &opts = VisualizeOptions());

// Converts DepthResult to a raw CV_32FC1 OpenCV matrix (meters when metric).
cv::Mat depth_to_raw_mat(const DepthResult &depth);

// Converts DepthResult to a colorized CV_8UC3 BGR8 visualization matrix.
cv::Mat depth_to_color_mat(const DepthResult &depth,
                           const VisualizeOptions &opts = VisualizeOptions());

}  // namespace yolo

#endif  // __YOLO_ROS_VISUALIZER_HPP__
