#ifndef __YOLO_NMS_CUH__
#define __YOLO_NMS_CUH__

#include <cuda_runtime.h>
#include <cstddef>

namespace yolo {

constexpr int kNumBoxElement = 8;
constexpr int kMaxImageBoxes = 1024;
constexpr size_t kBoxArrayStride = 32 + kMaxImageBoxes * kNumBoxElement;

// AABB FastNMS:
//   Each box in parray + 1 + idx * 8 stores:
//   [left, top, right, bottom, confidence, class_label, keepflag, row_index]
void fast_nms_aabb_invoker(float *bboxes, int max_image_boxes, float threshold,
                           cudaStream_t stream);

// OBB ProbIoU FastNMS (Ultralytics batch_probiou equivalent):
//   Each box in parray + 1 + idx * 8 stores:
//   [cx, cy, width, height, confidence, class_label, keepflag, angle_rad]
void fast_nms_obb_invoker(float *bboxes, int max_image_boxes, float threshold,
                          cudaStream_t stream);

}  // namespace yolo

#endif  // __YOLO_NMS_CUH__
