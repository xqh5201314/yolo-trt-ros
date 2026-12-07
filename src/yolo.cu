#include "yolo.hpp"

#include <cuda_runtime.h>

#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "infer.hpp"

namespace yolo {

// ============================================================================
// 1. Common CUDA Helpers, Affine Letterbox & Tensor Layout
// ============================================================================

#define YOLO_GPU_BLOCK_THREADS 512

#define yoloCheckRuntime(call)                                                             \
  do {                                                                                     \
    auto ___call__ret_code__ = (call);                                                     \
    if (___call__ret_code__ != cudaSuccess) {                                              \
      INFO("CUDA Runtime error💥 %s # %s, code = %s [ %d ]", #call,                         \
           cudaGetErrorString(___call__ret_code__), cudaGetErrorName(___call__ret_code__), \
           ___call__ret_code__);                                                           \
      abort();                                                                             \
    }                                                                                      \
  } while (0)

#define yoloCheckKernel(...)                 \
  do {                                       \
    { (__VA_ARGS__); }                       \
    yoloCheckRuntime(cudaPeekAtLastError()); \
  } while (0)

namespace {

constexpr int kNumBoxElement = 8;
constexpr int kMaxImageBoxes = 1024;
constexpr size_t kBoxArrayStride = 1 + static_cast<size_t>(kMaxImageBoxes) * kNumBoxElement;

// Packed 64-byte affine header inside each per-image GPU preprocess buffer:
//   [0..31]  : d2i[6] (network -> image)
//   [32..63] : i2d[6] (image -> network)
//   [64..]   : optional raw BGR8 bytes (only when image.gpu_bgrptr == nullptr)
constexpr size_t kAffineD2IOffset = 0;
constexpr size_t kAffineI2DOffset = 32;
constexpr size_t kAffineHeaderBytes = 64;

enum class DecodeMode : int {
  V5 = 0,     // [cx, cy, w, h, obj, cls...] (YOLOv3 / YOLOv5)
  V8 = 1,     // [cx, cy, w, h, cls..., extra...] (YOLOv8 / YOLO11 / YOLO12 / YOLO13)
  V26 = 2,    // End-to-End NMS-free [box4, conf, cls, extra...] (YOLOv10 / YOLO26)
  Dense = 3,  // Dense metric depth map [B, 1, H, W] (YOLO26-Depth)
};

template <typename T>
inline T host_min(T a, T b) {
  return a < b ? a : b;
}

template <typename T>
inline T host_max(T a, T b) {
  return a > b ? a : b;
}

inline std::string to_lower_str(std::string s) {
  for (size_t i = 0; i < s.size(); ++i) {
    s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
  }
  return s;
}

inline dim3 make_grid_dims(int num_jobs) {
  if (num_jobs <= 0) return dim3(0);
  int block_threads = num_jobs < YOLO_GPU_BLOCK_THREADS ? num_jobs : YOLO_GPU_BLOCK_THREADS;
  return dim3((num_jobs + block_threads - 1) / block_threads);
}

inline dim3 make_block_dims(int num_jobs) {
  if (num_jobs <= 0) return dim3(0);
  return dim3(num_jobs < YOLO_GPU_BLOCK_THREADS ? num_jobs : YOLO_GPU_BLOCK_THREADS);
}

DecodeMode resolve_decode_mode(ModelVersion version, TaskType task) {
  if (task == TaskType::Depth) return DecodeMode::Dense;
  if (version == ModelVersion::V3 || version == ModelVersion::V5) return DecodeMode::V5;
  if (version == ModelVersion::V10 || version == ModelVersion::V26) return DecodeMode::V26;
  return DecodeMode::V8;
}

struct AffineMatrix {
  float i2d[6];  // image to network, 2x3 matrix
  float d2i[6];  // network to image, 2x3 matrix

  void compute(int src_w, int src_h, int dst_w, int dst_h) {
    float scale = host_min(static_cast<float>(dst_w) / src_w, static_cast<float>(dst_h) / src_h);
    i2d[0] = scale;
    i2d[1] = 0.0f;
    i2d[2] = -scale * src_w * 0.5f + dst_w * 0.5f + scale * 0.5f - 0.5f;
    i2d[3] = 0.0f;
    i2d[4] = scale;
    i2d[5] = -scale * src_h * 0.5f + dst_h * 0.5f + scale * 0.5f - 0.5f;

    double inv_scale = (scale != 0.0f) ? (1.0 / static_cast<double>(scale)) : 0.0;
    d2i[0] = static_cast<float>(inv_scale);
    d2i[1] = 0.0f;
    d2i[2] = static_cast<float>(-inv_scale * i2d[2]);
    d2i[3] = 0.0f;
    d2i[4] = static_cast<float>(inv_scale);
    d2i[5] = static_cast<float>(-inv_scale * i2d[5]);
  }
};

struct TensorLayoutInfo {
  int num_anchors = 0;
  int channel_dim = 0;
  bool channel_first = false;  // true: native [B, C, N], false: transposed/E2E [B, N, C]
};

bool resolve_3d_layout(const std::vector<int> &dims, DecodeMode mode, TensorLayoutInfo &out) {
  if (dims.size() != 3 || dims[1] <= 0 || dims[2] <= 0) return false;
  out.channel_first = (mode == DecodeMode::V8 && dims[1] < dims[2]);
  out.num_anchors = out.channel_first ? dims[2] : dims[1];
  out.channel_dim = out.channel_first ? dims[1] : dims[2];
  return true;
}

__host__ __device__ inline void affine_project(const float *m, float x, float y, float *ox,
                                               float *oy) {
  *ox = m[0] * x + m[1] * y + m[2];
  *oy = m[3] * x + m[4] * y + m[5];
}

__device__ inline float read_tensor_3d(const float *predict, int pos, int ch, int num_anchors,
                                       int channel_dim, bool channel_first) {
  return channel_first ? predict[ch * num_anchors + pos] : predict[pos * channel_dim + ch];
}

// ============================================================================
// 2. CUDA Kernels (Preprocess, Decode, NMS, Mask, Keypoint, Depth)
// ============================================================================

// Standard Ultralytics YOLO Letterbox: bilinear + pad 114 + BGR->RGB + /255 + HWC->CHW
__global__ void warp_affine_bilinear_and_normalize_plane_kernel(
    const uint8_t *src, int src_line_size, int src_width, int src_height, float *dst,
    int dst_width, int dst_height, const float *d2i) {
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  if (dx >= dst_width || dy >= dst_height) return;

  constexpr uint8_t kPad = 114;
  constexpr float kInv255 = 1.0f / 255.0f;
  float src_x = d2i[0] * dx + d2i[1] * dy + d2i[2];
  float src_y = d2i[3] * dx + d2i[4] * dy + d2i[5];
  float c0 = kPad, c1 = kPad, c2 = kPad;

  if (src_x > -1.0f && src_x < src_width && src_y > -1.0f && src_y < src_height) {
    int y_low = static_cast<int>(floorf(src_y));
    int x_low = static_cast<int>(floorf(src_x));
    int y_high = y_low + 1;
    int x_high = x_low + 1;

    uint8_t pad_px[3] = {kPad, kPad, kPad};
    float ly = src_y - y_low, lx = src_x - x_low;
    float hy = 1.0f - ly, hx = 1.0f - lx;
    float w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
    const uint8_t *v1 = pad_px, *v2 = pad_px, *v3 = pad_px, *v4 = pad_px;
    if (y_low >= 0) {
      if (x_low >= 0) v1 = src + y_low * src_line_size + x_low * 3;
      if (x_high < src_width) v2 = src + y_low * src_line_size + x_high * 3;
    }
    if (y_high < src_height) {
      if (x_low >= 0) v3 = src + y_high * src_line_size + x_low * 3;
      if (x_high < src_width) v4 = src + y_high * src_line_size + x_high * 3;
    }

    c0 = floorf(w1 * v1[0] + w2 * v2[0] + w3 * v3[0] + w4 * v4[0] + 0.5f);
    c1 = floorf(w1 * v1[1] + w2 * v2[1] + w3 * v3[1] + w4 * v4[1] + 0.5f);
    c2 = floorf(w1 * v1[2] + w2 * v2[2] + w3 * v3[2] + w4 * v4[2] + 0.5f);
  }

  int area = dst_width * dst_height;
  float *pdst = dst + dy * dst_width + dx;
  pdst[0] = c2 * kInv255;         // R
  pdst[area] = c1 * kInv255;      // G
  pdst[area * 2] = c0 * kInv255;  // B
}

// V3 / V5 Detect: [cx, cy, w, h, obj, cls_0..cls_{nc-1}]
__global__ void decode_aabb_v5_kernel(const float *predict, int num_anchors, int num_classes,
                                      int channel_dim, float confidence_threshold, const float *d2i,
                                      float *parray, int max_image_boxes) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  if (pos >= num_anchors) return;

  const float *row = predict + pos * channel_dim;
  float obj = row[4];
  if (obj < confidence_threshold) return;

  float conf = row[5];
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    if (row[5 + i] > conf) {
      conf = row[5 + i];
      label = i;
    }
  }
  conf *= obj;
  if (conf < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = row[0], cy = row[1], w = row[2], h = row[3];
  float left = cx - w * 0.5f, top = cy - h * 0.5f, right = cx + w * 0.5f, bottom = cy + h * 0.5f;
  affine_project(d2i, left, top, &left, &top);
  affine_project(d2i, right, bottom, &right, &bottom);

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = left;
  pout[1] = top;
  pout[2] = right;
  pout[3] = bottom;
  pout[4] = conf;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = static_cast<float>(pos);
}

// V8 / V11 / V12 / V13 Shared AABB Decode (Detect / Segment / Pose): [cx, cy, w, h, cls..., extra]
__global__ void decode_aabb_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                      int channel_dim, bool channel_first,
                                      float confidence_threshold, const float *d2i, float *parray,
                                      int max_image_boxes) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  if (pos >= num_anchors) return;

  float conf = read_tensor_3d(predict, pos, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_tensor_3d(predict, pos, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > conf) {
      conf = c;
      label = i;
    }
  }
  if (conf < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_tensor_3d(predict, pos, 0, num_anchors, channel_dim, channel_first);
  float cy = read_tensor_3d(predict, pos, 1, num_anchors, channel_dim, channel_first);
  float w = read_tensor_3d(predict, pos, 2, num_anchors, channel_dim, channel_first);
  float h = read_tensor_3d(predict, pos, 3, num_anchors, channel_dim, channel_first);
  float left = cx - w * 0.5f, top = cy - h * 0.5f, right = cx + w * 0.5f, bottom = cy + h * 0.5f;
  affine_project(d2i, left, top, &left, &top);
  affine_project(d2i, right, bottom, &right, &bottom);

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = left;
  pout[1] = top;
  pout[2] = right;
  pout[3] = bottom;
  pout[4] = conf;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = static_cast<float>(pos);
}

// V10 / V26 End2End Shared AABB Decode (Detect / Segment / Pose): [x1, y1, x2, y2, conf, cls, ...]
__global__ void decode_aabb_e2e_kernel(const float *predict, int num_anchors, int channel_dim,
                                       float confidence_threshold, const float *d2i, float *parray,
                                       int max_image_boxes) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  if (pos >= num_anchors) return;

  const float *row = predict + pos * channel_dim;
  float conf = row[4];
  if (conf < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float left = row[0], top = row[1], right = row[2], bottom = row[3];
  affine_project(d2i, left, top, &left, &top);
  affine_project(d2i, right, bottom, &right, &bottom);

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = left;
  pout[1] = top;
  pout[2] = right;
  pout[3] = bottom;
  pout[4] = conf;
  pout[5] = row[5];
  pout[6] = 1.0f;
  pout[7] = static_cast<float>(pos);
}

__device__ float box_iou(float al, float at, float ar, float ab, float bl, float bt, float br,
                         float bb) {
  float c_area = max(min(ar, br) - max(al, bl), 0.0f) * max(min(ab, bb) - max(at, bt), 0.0f);
  if (c_area == 0.0f) return 0.0f;
  float a_area = max(0.0f, ar - al) * max(0.0f, ab - at);
  float b_area = max(0.0f, br - bl) * max(0.0f, bb - bt);
  return c_area / (a_area + b_area - c_area);
}

__global__ void fast_nms_aabb_kernel(float *bboxes, int max_image_boxes, float threshold) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*bboxes), max_image_boxes);
  if (pos >= count) return;

  float *cur = bboxes + 1 + pos * kNumBoxElement;
  for (int i = 0; i < count; ++i) {
    float *item = bboxes + 1 + i * kNumBoxElement;
    if (i == pos || cur[5] != item[5]) continue;
    if (item[4] >= cur[4]) {
      if (item[4] == cur[4] && i < pos) continue;
      if (box_iou(cur[0], cur[1], cur[2], cur[3], item[0], item[1], item[2], item[3]) > threshold) {
        cur[6] = 0.0f;
        return;
      }
    }
  }
}

__device__ void obb_covariance(float w, float h, float r, float &a, float &b, float &c) {
  float w2 = (w * w) / 12.0f, h2 = (h * h) / 12.0f;
  float cos_r = cosf(r), sin_r = sinf(r);
  float cos2 = cos_r * cos_r, sin2 = sin_r * sin_r;
  a = w2 * cos2 + h2 * sin2;
  b = w2 * sin2 + h2 * cos2;
  c = (w2 - h2) * cos_r * sin_r;
}

__device__ float obb_probiou(float x1, float y1, float w1, float h1, float r1, float x2, float y2,
                             float w2, float h2, float r2) {
  constexpr float eps = 1e-7f;
  float a1, b1, c1, a2, b2, c2;
  obb_covariance(w1, h1, r1, a1, b1, c1);
  obb_covariance(w2, h2, r2, a2, b2, c2);

  float dx = x1 - x2, dy = y1 - y2;
  float sa = a1 + a2, sb = b1 + b2, sc = c1 + c2;
  float denom = sa * sb - sc * sc + eps;
  float t1 = 0.25f * ((sa * dy * dy + sb * dx * dx) / denom);
  float t2 = -0.5f * ((sc * dx * dy) / denom);
  float det1 = fmaxf(a1 * b1 - c1 * c1, 0.0f);
  float det2 = fmaxf(a2 * b2 - c2 * c2, 0.0f);
  float t3 = 0.5f * logf(fmaxf(denom / (4.0f * sqrtf(det1 * det2) + eps), eps));
  float bd = fminf(fmaxf(t1 + t2 + t3, eps), 100.0f);
  return 1.0f - sqrtf(fmaxf(1.0f - expf(-bd), 0.0f) + eps);
}

__global__ void fast_nms_obb_kernel(float *bboxes, int max_image_boxes, float threshold) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*bboxes), max_image_boxes);
  if (pos >= count) return;

  float *cur = bboxes + 1 + pos * kNumBoxElement;
  for (int i = 0; i < count; ++i) {
    float *item = bboxes + 1 + i * kNumBoxElement;
    if (i == pos || cur[5] != item[5]) continue;
    if (item[4] >= cur[4]) {
      if (item[4] == cur[4] && i < pos) continue;
      if (obb_probiou(cur[0], cur[1], cur[2], cur[3], cur[7], item[0], item[1], item[2], item[3],
                      item[7]) > threshold) {
        cur[6] = 0.0f;
        return;
      }
    }
  }
}

__global__ void decode_single_mask_kernel(const float *det_predict, int row_index, int coeff_offset,
                                          int num_anchors, int channel_dim, bool channel_first,
                                          const float *proto, int proto_c, int proto_h, int proto_w,
                                          float px1, float py1, float px2, float py2, int mask_w,
                                          int mask_h, uint8_t *mask_out) {
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  if (dx >= mask_w || dy >= mask_h) return;

  float sx = fminf(fmaxf(px1 + (dx + 0.5f) * (px2 - px1) / mask_w - 0.5f, 0.0f), proto_w - 1.0f);
  float sy = fminf(fmaxf(py1 + (dy + 0.5f) * (py2 - py1) / mask_h - 0.5f, 0.0f), proto_h - 1.0f);

  int x0 = static_cast<int>(floorf(sx)), y0 = static_cast<int>(floorf(sy));
  int x1 = min(x0 + 1, proto_w - 1), y1 = min(y0 + 1, proto_h - 1);
  float lx = sx - x0, ly = sy - y0, hx = 1.0f - lx, hy = 1.0f - ly;
  float w00 = hy * hx, w01 = hy * lx, w10 = ly * hx, w11 = ly * lx;

  float sum = 0.0f;
  int proto_area = proto_h * proto_w;
  for (int c = 0; c < proto_c; ++c) {
    float coeff = read_tensor_3d(det_predict, row_index, coeff_offset + c, num_anchors, channel_dim,
                                 channel_first);
    const float *p = proto + c * proto_area;
    sum += coeff * (w00 * p[y0 * proto_w + x0] + w01 * p[y0 * proto_w + x1] +
                    w10 * p[y1 * proto_w + x0] + w11 * p[y1 * proto_w + x1]);
  }
  int val = static_cast<int>((1.0f / (1.0f + expf(-sum))) * 255.0f + 0.5f);
  mask_out[dy * mask_w + dx] = static_cast<uint8_t>(min(max(val, 0), 255));
}

// Standard Ultralytics YOLO-Pose keypoints: K x (x, y, conf)
__global__ void decode_pose_keypoints_kernel(const float *predict, int num_anchors, int channel_dim,
                                             bool channel_first, int kpt_offset, int num_keypoints,
                                             const float *d2i, const float *parray,
                                             int max_image_boxes, float *kpt_out) {
  int box_idx = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*parray), max_image_boxes);
  if (box_idx >= count) return;

  const float *pbox = parray + 1 + box_idx * kNumBoxElement;
  if (pbox[6] == 0.0f) return;

  int row = static_cast<int>(pbox[7]);
  float *dst = kpt_out + static_cast<size_t>(box_idx) * num_keypoints * 3;
  for (int k = 0; k < num_keypoints; ++k) {
    int ch = kpt_offset + k * 3;
    float kx = read_tensor_3d(predict, row, ch + 0, num_anchors, channel_dim, channel_first);
    float ky = read_tensor_3d(predict, row, ch + 1, num_anchors, channel_dim, channel_first);
    float kv = read_tensor_3d(predict, row, ch + 2, num_anchors, channel_dim, channel_first);
    affine_project(d2i, kx, ky, &dst[k * 3 + 0], &dst[k * 3 + 1]);
    dst[k * 3 + 2] = kv;
  }
}

// Standard Ultralytics YOLOv8/11-OBB: [cx, cy, w, h, cls_0..cls_{nc-1}, angle]
__global__ void decode_obb_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                     int channel_dim, bool channel_first,
                                     float confidence_threshold, const float *d2i, float *parray,
                                     int max_image_boxes) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  if (pos >= num_anchors) return;

  float conf = read_tensor_3d(predict, pos, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_tensor_3d(predict, pos, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > conf) {
      conf = c;
      label = i;
    }
  }
  if (conf < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_tensor_3d(predict, pos, 0, num_anchors, channel_dim, channel_first);
  float cy = read_tensor_3d(predict, pos, 1, num_anchors, channel_dim, channel_first);
  float w = read_tensor_3d(predict, pos, 2, num_anchors, channel_dim, channel_first);
  float h = read_tensor_3d(predict, pos, 3, num_anchors, channel_dim, channel_first);
  float angle =
      read_tensor_3d(predict, pos, 4 + num_classes, num_anchors, channel_dim, channel_first);
  affine_project(d2i, cx, cy, &cx, &cy);
  float inv_scale = d2i[0];

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = cx;
  pout[1] = cy;
  pout[2] = w * inv_scale;
  pout[3] = h * inv_scale;
  pout[4] = conf;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = angle;
}

// Standard Ultralytics YOLO26-OBB (End2End): [cx, cy, w, h, conf, cls, angle]
__global__ void decode_obb_e2e_kernel(const float *predict, int num_anchors, int channel_dim,
                                      float confidence_threshold, const float *d2i, float *parray,
                                      int max_image_boxes) {
  int pos = blockDim.x * blockIdx.x + threadIdx.x;
  if (pos >= num_anchors) return;

  const float *row = predict + pos * channel_dim;
  float conf = row[4];
  if (conf < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = row[0], cy = row[1], w = row[2], h = row[3], angle = row[6];
  affine_project(d2i, cx, cy, &cx, &cy);
  float inv_scale = d2i[0];

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = cx;
  pout[1] = cy;
  pout[2] = w * inv_scale;
  pout[3] = h * inv_scale;
  pout[4] = conf;
  pout[5] = row[5];
  pout[6] = 1.0f;
  pout[7] = angle;
}

// Standard Ultralytics YOLO26-Depth: bilinear unletterbox from [H_net, W_net] back to [src_h, src_w]
__global__ void unletterbox_depth_kernel(const float *depth_pred, int depth_w, int depth_h,
                                         int net_w, int net_h, const float *i2d, float *dst_depth,
                                         int src_w, int src_h) {
  int ox = blockDim.x * blockIdx.x + threadIdx.x;
  int oy = blockDim.y * blockIdx.y + threadIdx.y;
  if (ox >= src_w || oy >= src_h) return;

  float net_x = i2d[0] * ox + i2d[1] * oy + i2d[2];
  float net_y = i2d[3] * ox + i2d[4] * oy + i2d[5];
  float dep_x =
      fminf(fmaxf((net_x + 0.5f) * (static_cast<float>(depth_w) / net_w) - 0.5f, 0.0f),
            depth_w - 1.0f);
  float dep_y =
      fminf(fmaxf((net_y + 0.5f) * (static_cast<float>(depth_h) / net_h) - 0.5f, 0.0f),
            depth_h - 1.0f);

  int x0 = static_cast<int>(floorf(dep_x)), y0 = static_cast<int>(floorf(dep_y));
  int x1 = min(x0 + 1, depth_w - 1), y1 = min(y0 + 1, depth_h - 1);
  float lx = dep_x - x0, ly = dep_y - y0, hx = 1.0f - lx, hy = 1.0f - ly;

  float v00 = depth_pred[y0 * depth_w + x0], v01 = depth_pred[y0 * depth_w + x1];
  float v10 = depth_pred[y1 * depth_w + x0], v11 = depth_pred[y1 * depth_w + x1];
  dst_depth[oy * src_w + ox] = hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11);
}

void preprocess_single_image(int ibatch, const Image &image, float *input_buffer_gpu, int net_w,
                             int net_h,
                             const std::shared_ptr<trt::Memory<unsigned char>> &preprocess_buffer,
                             AffineMatrix &affine, cudaStream_t stream) {
  affine.compute(image.width, image.height, net_w, net_h);
  float *input_device = input_buffer_gpu + static_cast<size_t>(ibatch) * net_w * net_h * 3;
  dim3 grid((net_w + 31) / 32, (net_h + 31) / 32), block(32, 32);

  if (image.gpu_bgrptr != nullptr) {
    uint8_t *gpu_ws = preprocess_buffer->gpu(kAffineHeaderBytes);
    uint8_t *cpu_ws = preprocess_buffer->cpu(kAffineHeaderBytes);
    std::memcpy(cpu_ws + kAffineD2IOffset, affine.d2i, sizeof(affine.d2i));
    std::memcpy(cpu_ws + kAffineI2DOffset, affine.i2d, sizeof(affine.i2d));
    yoloCheckRuntime(
        cudaMemcpyAsync(gpu_ws, cpu_ws, kAffineHeaderBytes, cudaMemcpyHostToDevice, stream));
    yoloCheckKernel(warp_affine_bilinear_and_normalize_plane_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t *>(image.gpu_bgrptr), image.width * 3, image.width, image.height,
        input_device, net_w, net_h, reinterpret_cast<const float *>(gpu_ws + kAffineD2IOffset)));
  } else {
    const size_t size_image = static_cast<size_t>(image.width) * image.height * 3;
    const size_t total_bytes = kAffineHeaderBytes + size_image;
    uint8_t *gpu_ws = preprocess_buffer->gpu(total_bytes);
    uint8_t *cpu_ws = preprocess_buffer->cpu(total_bytes);
    std::memcpy(cpu_ws + kAffineD2IOffset, affine.d2i, sizeof(affine.d2i));
    std::memcpy(cpu_ws + kAffineI2DOffset, affine.i2d, sizeof(affine.i2d));
    std::memcpy(cpu_ws + kAffineHeaderBytes, image.bgrptr, size_image);
    yoloCheckRuntime(cudaMemcpyAsync(gpu_ws, cpu_ws, total_bytes, cudaMemcpyHostToDevice, stream));
    yoloCheckKernel(warp_affine_bilinear_and_normalize_plane_kernel<<<grid, block, 0, stream>>>(
        gpu_ws + kAffineHeaderBytes, image.width * 3, image.width, image.height, input_device,
        net_w, net_h, reinterpret_cast<const float *>(gpu_ws + kAffineD2IOffset)));
  }
}

// ============================================================================
// 3. Shared Task Base Class (I/O, Dynamic Batching, AABB Decode, CUDA Timing)
// ============================================================================

class YoloTaskBase : public ITaskInfer {
 public:
  std::shared_ptr<trt::Infer> trt_;
  ModelConfig config_;
  DecodeMode mode_ = DecodeMode::V26;
  int input_binding_index_ = -1;
  std::vector<int> output_binding_indices_;
  int network_input_width_ = 0;
  int network_input_height_ = 0;
  bool isdynamic_model_ = false;

  std::vector<std::shared_ptr<trt::Memory<unsigned char>>> preprocess_buffers_;
  trt::Memory<float> input_buffer_;
  trt::Memory<float> output_boxarray_;

  cudaEvent_t ev_start_ = nullptr, ev_pre_ = nullptr, ev_infer_ = nullptr, ev_post_ = nullptr;
  InferTiming last_timing_;

  virtual ~YoloTaskBase() {
    if (ev_start_) cudaEventDestroy(ev_start_);
    if (ev_pre_) cudaEventDestroy(ev_pre_);
    if (ev_infer_) cudaEventDestroy(ev_infer_);
    if (ev_post_) cudaEventDestroy(ev_post_);
  }

  virtual TaskType task_type() const override { return config_.task; }
  virtual InferTiming last_timing() const override { return last_timing_; }
  virtual bool cuda_graph_active() const override {
    return trt_ && trt_->cuda_graph_enabled() && trt_->cuda_graph_cache_size() > 0;
  }

  virtual FrameResult forward(const Image &image, void *stream = nullptr) override {
    auto out = forwards({image}, stream);
    if (!out.empty()) return out[0];
    FrameResult empty;
    empty.task = config_.task;
    return empty;
  }

 protected:
  bool init_common(const ModelConfig &config, int expected_outputs) {
    config_ = config;
    mode_ = resolve_decode_mode(config.version, config.task);
    if (!ev_start_) yoloCheckRuntime(cudaEventCreate(&ev_start_));
    if (!ev_pre_) yoloCheckRuntime(cudaEventCreate(&ev_pre_));
    if (!ev_infer_) yoloCheckRuntime(cudaEventCreate(&ev_infer_));
    if (!ev_post_) yoloCheckRuntime(cudaEventCreate(&ev_post_));

    trt_ = trt::load(config.engine_file);
    if (trt_ == nullptr) return false;
    trt_->set_cuda_graph(config.use_cuda_graph);
    trt_->print();

    input_binding_index_ = -1;
    output_binding_indices_.clear();
    for (int i = 0; i < trt_->num_bindings(); ++i) {
      if (trt_->is_input(i)) {
        if (input_binding_index_ != -1) return false;
        input_binding_index_ = i;
      } else {
        output_binding_indices_.push_back(i);
      }
    }
    if (input_binding_index_ == -1 ||
        static_cast<int>(output_binding_indices_.size()) != expected_outputs) {
      INFO("Engine I/O mismatch for task %s: input=%d, outputs=%zu (expected %d)",
           task_name(config.task), input_binding_index_, output_binding_indices_.size(),
           expected_outputs);
      return false;
    }

    auto input_dim = trt_->static_dims(input_binding_index_);
    if (input_dim.size() != 4 || input_dim[2] <= 0 || input_dim[3] <= 0) {
      INFO("Unsupported input tensor shape: %s", trt::format_shape(input_dim).c_str());
      return false;
    }
    network_input_height_ = input_dim[2];
    network_input_width_ = input_dim[3];
    isdynamic_model_ = trt_->has_dynamic_dim();
    return true;
  }

  bool begin_batch(const std::vector<Image> &images, int &infer_batch_size) {
    int num_image = static_cast<int>(images.size());
    if (num_image == 0) return false;
    for (int i = 0; i < num_image; ++i) {
      if ((images[i].bgrptr == nullptr && images[i].gpu_bgrptr == nullptr) ||
          images[i].width <= 0 || images[i].height <= 0) {
        return false;
      }
    }

    auto input_dims = trt_->static_dims(input_binding_index_);
    infer_batch_size = input_dims[0];
    if (infer_batch_size != num_image) {
      if (isdynamic_model_) {
        infer_batch_size = num_image;
        input_dims[0] = num_image;
        if (!trt_->set_run_dims(input_binding_index_, input_dims)) return false;
      } else if (infer_batch_size < num_image) {
        INFO("Static shape model batch[%d] < num_image[%d].", infer_batch_size, num_image);
        return false;
      }
    }

    size_t input_numel = static_cast<size_t>(network_input_width_) * network_input_height_ * 3;
    input_buffer_.gpu(static_cast<size_t>(infer_batch_size) * input_numel);
    while (static_cast<int>(preprocess_buffers_.size()) < infer_batch_size) {
      preprocess_buffers_.push_back(std::make_shared<trt::Memory<unsigned char>>());
    }
    return true;
  }

  bool run_preprocess_and_infer(const std::vector<Image> &images,
                                const std::vector<void *> &bindings,
                                std::vector<AffineMatrix> &affines, cudaStream_t stream) {
    yoloCheckRuntime(cudaEventRecord(ev_start_, stream));
    affines.resize(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
      preprocess_single_image(static_cast<int>(i), images[i], input_buffer_.gpu(),
                              network_input_width_, network_input_height_, preprocess_buffers_[i],
                              affines[i], stream);
    }
    yoloCheckRuntime(cudaEventRecord(ev_pre_, stream));
    if (!trt_->forward(bindings, stream)) {
      INFO("%s: TensorRT forward failed.", task_name(config_.task));
      return false;
    }
    yoloCheckRuntime(cudaEventRecord(ev_infer_, stream));
    return true;
  }

  void decode_aabb_batch(const float *predict_gpu, size_t per_img, int num_image,
                         const TensorLayoutInfo &layout, int num_classes, cudaStream_t stream) {
    auto grid = make_grid_dims(layout.num_anchors);
    auto block = make_block_dims(layout.num_anchors);
    auto nms_grid = make_grid_dims(kMaxImageBoxes);
    auto nms_block = make_block_dims(kMaxImageBoxes);

    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_gpu + ib * per_img;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_dev, 0, sizeof(float), stream));

      if (layout.num_anchors <= 0) continue;
      if (mode_ == DecodeMode::V26) {
        yoloCheckKernel(decode_aabb_e2e_kernel<<<grid, block, 0, stream>>>(
            img_pred, layout.num_anchors, layout.channel_dim, config_.confidence_threshold, d2i_dev,
            boxarray_dev, kMaxImageBoxes));
      } else if (mode_ == DecodeMode::V8) {
        yoloCheckKernel(decode_aabb_v8_kernel<<<grid, block, 0, stream>>>(
            img_pred, layout.num_anchors, num_classes, layout.channel_dim, layout.channel_first,
            config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
        yoloCheckKernel(fast_nms_aabb_kernel<<<nms_grid, nms_block, 0, stream>>>(
            boxarray_dev, kMaxImageBoxes, config_.nms_threshold));
      } else {
        yoloCheckKernel(decode_aabb_v5_kernel<<<grid, block, 0, stream>>>(
            img_pred, layout.num_anchors, num_classes, layout.channel_dim,
            config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
        yoloCheckKernel(fast_nms_aabb_kernel<<<nms_grid, nms_block, 0, stream>>>(
            boxarray_dev, kMaxImageBoxes, config_.nms_threshold));
      }
    }
  }

  void finalize_timing(const std::chrono::steady_clock::time_point &wall_start, float cpu_post_ms) {
    float pre_ms = 0.0f, inf_ms = 0.0f, gpu_post_ms = 0.0f;
    yoloCheckRuntime(cudaEventElapsedTime(&pre_ms, ev_start_, ev_pre_));
    yoloCheckRuntime(cudaEventElapsedTime(&inf_ms, ev_pre_, ev_infer_));
    yoloCheckRuntime(cudaEventElapsedTime(&gpu_post_ms, ev_infer_, ev_post_));
    last_timing_.preprocess_ms = pre_ms;
    last_timing_.infer_ms = inf_ms;
    last_timing_.postprocess_ms = gpu_post_ms + cpu_post_ms;
    last_timing_.total_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - wall_start)
            .count();
  }
};

// ============================================================================
// 4. Five Standard Ultralytics YOLO Tasks (Detect / Segment / Pose / OBB / Depth)
// ============================================================================

class DetectTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int num_classes_ = 0;
  trt::Memory<float> predict_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) return false;
    if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(dims, mode_, layout_)) return false;
    if (mode_ == DecodeMode::V26) return layout_.channel_dim >= 6;
    num_classes_ = layout_.channel_dim - (mode_ == DecodeMode::V5 ? 5 : 4);
    return num_classes_ > 0;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 1)) return false;
    output_binding_index_ = output_binding_indices_[0];
    return update_dims(trt_->static_dims(output_binding_index_), !isdynamic_model_);
  }

  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) override {
    auto wall_start = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    if (!begin_batch(images, infer_batch_size)) return {};
    if (isdynamic_model_ && !update_dims(trt_->run_dims(output_binding_index_), true)) return {};

    int num_image = static_cast<int>(images.size());
    const size_t per_img = static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = predict_.gpu();

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    if (!run_preprocess_and_infer(images, bindings, affines, stream_)) return {};

    decode_aabb_batch(predict_.gpu(), per_img, num_image, layout_, num_classes_, stream_);
    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaEventRecord(ev_post_, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Detect;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      results[ib].objects.reserve(count);
      for (int i = 0; i < count; ++i) {
        const float *pbox = parray + 1 + i * kNumBoxElement;
        if (static_cast<int>(pbox[6]) != 1) continue;
        ObjectResult obj;
        obj.left = pbox[0];
        obj.top = pbox[1];
        obj.right = pbox[2];
        obj.bottom = pbox[3];
        obj.confidence = pbox[4];
        obj.class_label = static_cast<int>(pbox[5]);
        results[ib].objects.emplace_back(std::move(obj));
      }
    }
    float cpu_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
            .count();
    finalize_timing(wall_start, cpu_ms);
    return results;
  }
};

class SegmentTask : public YoloTaskBase {
 public:
  int det_binding_index_ = -1, proto_binding_index_ = -1;
  TensorLayoutInfo det_layout_;
  int proto_c_ = 0, proto_h_ = 0, proto_w_ = 0, num_classes_ = 0, coeff_offset_ = 0;
  trt::Memory<float> det_predict_, proto_predict_;
  trt::Memory<uint8_t> mask_buffer_;

  bool update_dims(const std::vector<int> &det_dims, const std::vector<int> &proto_dims,
                   bool require_positive) {
    if (det_dims.size() != 3 || proto_dims.size() != 4) return false;
    if (proto_dims[1] <= 0 || proto_dims[2] <= 0 || proto_dims[3] <= 0) return !require_positive;
    proto_c_ = proto_dims[1];
    proto_h_ = proto_dims[2];
    proto_w_ = proto_dims[3];
    if (det_dims[1] <= 0 || det_dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(det_dims, mode_, det_layout_)) return false;

    if (mode_ == DecodeMode::V26) {
      coeff_offset_ = 6;
      return det_layout_.channel_dim >= 6 + proto_c_;
    }
    num_classes_ = det_layout_.channel_dim - 4 - proto_c_;
    coeff_offset_ = 4 + num_classes_;
    return num_classes_ > 0;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 2)) return false;
    det_binding_index_ = proto_binding_index_ = -1;
    for (int idx : output_binding_indices_) {
      auto d = trt_->static_dims(idx);
      if (d.size() == 3 && det_binding_index_ == -1) det_binding_index_ = idx;
      else if (d.size() == 4 && proto_binding_index_ == -1) proto_binding_index_ = idx;
    }
    if (det_binding_index_ == -1 || proto_binding_index_ == -1) return false;
    return update_dims(trt_->static_dims(det_binding_index_),
                       trt_->static_dims(proto_binding_index_), !isdynamic_model_);
  }

  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) override {
    auto wall_start = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    if (!begin_batch(images, infer_batch_size)) return {};
    if (isdynamic_model_ && !update_dims(trt_->run_dims(det_binding_index_),
                                         trt_->run_dims(proto_binding_index_), true)) {
      return {};
    }

    int num_image = static_cast<int>(images.size());
    const size_t per_det = static_cast<size_t>(det_layout_.num_anchors) * det_layout_.channel_dim;
    const size_t per_proto = static_cast<size_t>(proto_c_) * proto_h_ * proto_w_;
    det_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_det);
    proto_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_proto);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[det_binding_index_] = det_predict_.gpu();
    bindings[proto_binding_index_] = proto_predict_.gpu();

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    if (!run_preprocess_and_infer(images, bindings, affines, stream_)) return {};

    decode_aabb_batch(det_predict_.gpu(), per_det, num_image, det_layout_, num_classes_, stream_);
    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    struct MaskJob {
      int ib, row_index, roi_l, roi_t, roi_r, roi_b, mw, mh;
      size_t obj_idx, byte_offset;
      float px1, py1, px2, py2;
    };

    const float sx_proto = static_cast<float>(proto_w_) / network_input_width_;
    const float sy_proto = static_cast<float>(proto_h_) / network_input_height_;
    std::vector<FrameResult> results(num_image);
    std::vector<MaskJob> mask_jobs;
    size_t total_mask_bytes = 0;

    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Segment;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      results[ib].objects.reserve(count);

      for (int i = 0; i < count; ++i) {
        const float *pbox = parray + 1 + i * kNumBoxElement;
        if (static_cast<int>(pbox[6]) != 1) continue;
        ObjectResult obj;
        obj.left = pbox[0];
        obj.top = pbox[1];
        obj.right = pbox[2];
        obj.bottom = pbox[3];
        obj.confidence = pbox[4];
        obj.class_label = static_cast<int>(pbox[5]);
        int row_index = static_cast<int>(pbox[7]);

        int rx1 = host_max(0, host_min(images[ib].width - 1, static_cast<int>(std::floor(obj.left))));
        int ry1 = host_max(0, host_min(images[ib].height - 1, static_cast<int>(std::floor(obj.top))));
        int rx2 = host_max(0, host_min(images[ib].width, static_cast<int>(std::ceil(obj.right))));
        int ry2 = host_max(0, host_min(images[ib].height, static_cast<int>(std::ceil(obj.bottom))));
        size_t obj_idx = results[ib].objects.size();
        results[ib].objects.emplace_back(std::move(obj));

        if (rx2 > rx1 && ry2 > ry1) {
          float nx1, ny1, nx2, ny2;
          affine_project(affines[ib].i2d, static_cast<float>(rx1), static_cast<float>(ry1), &nx1,
                         &ny1);
          affine_project(affines[ib].i2d, static_cast<float>(rx2), static_cast<float>(ry2), &nx2,
                         &ny2);
          float px1 = nx1 * sx_proto, py1 = ny1 * sy_proto, px2 = nx2 * sx_proto,
                py2 = ny2 * sy_proto;
          int mw = host_max(1, host_min(proto_w_, static_cast<int>(std::lround(px2 - px1))));
          int mh = host_max(1, host_min(proto_h_, static_cast<int>(std::lround(py2 - py1))));
          mask_jobs.push_back({ib, row_index, rx1, ry1, rx2, ry2, mw, mh, obj_idx,
                               total_mask_bytes, px1, py1, px2, py2});
          total_mask_bytes += static_cast<size_t>(mw) * mh;
        }
      }
    }

    float cpu_ms = 0.0f;
    if (!mask_jobs.empty() && total_mask_bytes > 0) {
      uint8_t *mask_gpu = mask_buffer_.gpu(total_mask_bytes);
      uint8_t *mask_cpu = mask_buffer_.cpu(total_mask_bytes);
      for (const auto &job : mask_jobs) {
        dim3 mgrid((job.mw + 15) / 16, (job.mh + 15) / 16), mblock(16, 16);
        yoloCheckKernel(decode_single_mask_kernel<<<mgrid, mblock, 0, stream_>>>(
            det_predict_.gpu() + job.ib * per_det, job.row_index, coeff_offset_,
            det_layout_.num_anchors, det_layout_.channel_dim, det_layout_.channel_first,
            proto_predict_.gpu() + job.ib * per_proto, proto_c_, proto_h_, proto_w_, job.px1,
            job.py1, job.px2, job.py2, job.mw, job.mh, mask_gpu + job.byte_offset));
      }
      yoloCheckRuntime(
          cudaMemcpyAsync(mask_cpu, mask_gpu, total_mask_bytes, cudaMemcpyDeviceToHost, stream_));
      yoloCheckRuntime(cudaEventRecord(ev_post_, stream_));
      yoloCheckRuntime(cudaStreamSynchronize(stream_));

      auto cpu_start = std::chrono::steady_clock::now();
      for (const auto &job : mask_jobs) {
        auto mask = std::make_shared<MaskROI>();
        mask->left = job.roi_l;
        mask->top = job.roi_t;
        mask->right = job.roi_r;
        mask->bottom = job.roi_b;
        mask->width = job.mw;
        mask->height = job.mh;
        size_t nbytes = static_cast<size_t>(job.mw) * job.mh;
        mask->data.assign(mask_cpu + job.byte_offset, mask_cpu + job.byte_offset + nbytes);
        results[job.ib].objects[job.obj_idx].mask = std::move(mask);
      }
      cpu_ms =
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
              .count();
    } else {
      yoloCheckRuntime(cudaEventRecord(ev_post_, stream_));
      yoloCheckRuntime(cudaEventSynchronize(ev_post_));
    }
    finalize_timing(wall_start, cpu_ms);
    return results;
  }
};

class PoseTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int kpt_offset_ = 0, num_keypoints_ = 0;
  trt::Memory<float> predict_, output_keypoints_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) return false;
    if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(dims, mode_, layout_)) return false;
    kpt_offset_ = (mode_ == DecodeMode::V26) ? 6 : 5;  // Standard YOLO-Pose: 1 class (person)
    num_keypoints_ = (layout_.channel_dim - kpt_offset_) / 3;
    return num_keypoints_ > 0 && kpt_offset_ + num_keypoints_ * 3 == layout_.channel_dim;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 1)) return false;
    output_binding_index_ = output_binding_indices_[0];
    return update_dims(trt_->static_dims(output_binding_index_), !isdynamic_model_);
  }

  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) override {
    auto wall_start = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    if (!begin_batch(images, infer_batch_size)) return {};
    if (isdynamic_model_ && !update_dims(trt_->run_dims(output_binding_index_), true)) return {};

    int num_image = static_cast<int>(images.size());
    const size_t per_img = static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    const size_t per_kpt = static_cast<size_t>(kMaxImageBoxes) * num_keypoints_ * 3;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_keypoints_.gpu(static_cast<size_t>(infer_batch_size) * per_kpt);
    output_keypoints_.cpu(static_cast<size_t>(infer_batch_size) * per_kpt);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = predict_.gpu();

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    if (!run_preprocess_and_infer(images, bindings, affines, stream_)) return {};

    decode_aabb_batch(predict_.gpu(), per_img, num_image, layout_, 1, stream_);
    auto kpt_grid = make_grid_dims(kMaxImageBoxes);
    auto kpt_block = make_block_dims(kMaxImageBoxes);
    for (int ib = 0; ib < num_image; ++ib) {
      if (layout_.num_anchors <= 0) continue;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      yoloCheckKernel(decode_pose_keypoints_kernel<<<kpt_grid, kpt_block, 0, stream_>>>(
          predict_.gpu() + ib * per_img, layout_.num_anchors, layout_.channel_dim,
          layout_.channel_first, kpt_offset_, num_keypoints_, d2i_dev,
          output_boxarray_.gpu() + ib * kBoxArrayStride, kMaxImageBoxes,
          output_keypoints_.gpu() + ib * per_kpt));
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaMemcpyAsync(output_keypoints_.cpu(), output_keypoints_.gpu(),
                                     num_image * per_kpt * sizeof(float), cudaMemcpyDeviceToHost,
                                     stream_));
    yoloCheckRuntime(cudaEventRecord(ev_post_, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Pose;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      const float *kpt_base = output_keypoints_.cpu() + ib * per_kpt;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      results[ib].objects.reserve(count);
      for (int i = 0; i < count; ++i) {
        const float *pbox = parray + 1 + i * kNumBoxElement;
        if (static_cast<int>(pbox[6]) != 1) continue;
        ObjectResult obj;
        obj.left = pbox[0];
        obj.top = pbox[1];
        obj.right = pbox[2];
        obj.bottom = pbox[3];
        obj.confidence = pbox[4];
        obj.class_label = static_cast<int>(pbox[5]);
        obj.keypoints.resize(num_keypoints_);
        const float *pk = kpt_base + static_cast<size_t>(i) * num_keypoints_ * 3;
        for (int k = 0; k < num_keypoints_; ++k) {
          obj.keypoints[k] = {pk[k * 3 + 0], pk[k * 3 + 1], pk[k * 3 + 2]};
        }
        results[ib].objects.emplace_back(std::move(obj));
      }
    }
    float cpu_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
            .count();
    finalize_timing(wall_start, cpu_ms);
    return results;
  }
};

class ObbTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int num_classes_ = 0;
  trt::Memory<float> predict_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) return false;
    if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(dims, mode_, layout_)) return false;
    if (mode_ == DecodeMode::V26) return layout_.channel_dim >= 7;
    num_classes_ = layout_.channel_dim - 5;
    return num_classes_ > 0;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 1)) return false;
    output_binding_index_ = output_binding_indices_[0];
    return update_dims(trt_->static_dims(output_binding_index_), !isdynamic_model_);
  }

  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) override {
    auto wall_start = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    if (!begin_batch(images, infer_batch_size)) return {};
    if (isdynamic_model_ && !update_dims(trt_->run_dims(output_binding_index_), true)) return {};

    int num_image = static_cast<int>(images.size());
    const size_t per_img = static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = predict_.gpu();

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    if (!run_preprocess_and_infer(images, bindings, affines, stream_)) return {};

    auto grid = make_grid_dims(layout_.num_anchors);
    auto block = make_block_dims(layout_.num_anchors);
    auto nms_grid = make_grid_dims(kMaxImageBoxes);
    auto nms_block = make_block_dims(kMaxImageBoxes);
    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_.gpu() + ib * per_img;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_dev, 0, sizeof(float), stream_));

      if (layout_.num_anchors <= 0) continue;
      if (mode_ == DecodeMode::V26) {
        yoloCheckKernel(decode_obb_e2e_kernel<<<grid, block, 0, stream_>>>(
            img_pred, layout_.num_anchors, layout_.channel_dim, config_.confidence_threshold,
            d2i_dev, boxarray_dev, kMaxImageBoxes));
      } else {
        yoloCheckKernel(decode_obb_v8_kernel<<<grid, block, 0, stream_>>>(
            img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim, layout_.channel_first,
            config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
        yoloCheckKernel(fast_nms_obb_kernel<<<nms_grid, nms_block, 0, stream_>>>(
            boxarray_dev, kMaxImageBoxes, config_.nms_threshold));
      }
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaEventRecord(ev_post_, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::OBB;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      results[ib].objects.reserve(count);
      for (int i = 0; i < count; ++i) {
        const float *pbox = parray + 1 + i * kNumBoxElement;
        if (static_cast<int>(pbox[6]) != 1) continue;
        ObjectResult obj;
        obj.cx = pbox[0];
        obj.cy = pbox[1];
        obj.width = pbox[2];
        obj.height = pbox[3];
        obj.confidence = pbox[4];
        obj.class_label = static_cast<int>(pbox[5]);
        obj.angle = pbox[7];
        float c = std::fabs(std::cos(obj.angle)), s = std::fabs(std::sin(obj.angle));
        float hw = 0.5f * (obj.width * c + obj.height * s);
        float hh = 0.5f * (obj.width * s + obj.height * c);
        obj.left = obj.cx - hw;
        obj.right = obj.cx + hw;
        obj.top = obj.cy - hh;
        obj.bottom = obj.cy + hh;
        results[ib].objects.emplace_back(std::move(obj));
      }
    }
    float cpu_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
            .count();
    finalize_timing(wall_start, cpu_ms);
    return results;
  }
};

class DepthTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  int depth_h_ = 0, depth_w_ = 0;
  trt::Memory<float> depth_predict_, output_depth_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 4 || (dims[1] != 1 && dims[1] != -1)) return false;
    if (dims[2] <= 0 || dims[3] <= 0) return !require_positive;
    depth_h_ = dims[2];
    depth_w_ = dims[3];
    return true;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 1)) return false;
    output_binding_index_ = output_binding_indices_[0];
    return update_dims(trt_->static_dims(output_binding_index_), !isdynamic_model_);
  }

  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) override {
    auto wall_start = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    if (!begin_batch(images, infer_batch_size)) return {};
    if (isdynamic_model_ && !update_dims(trt_->run_dims(output_binding_index_), true)) return {};

    int num_image = static_cast<int>(images.size());
    const size_t per_pred = static_cast<size_t>(depth_h_) * depth_w_;
    depth_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_pred);

    std::vector<size_t> out_offsets(num_image);
    size_t total_floats = 0;
    for (int ib = 0; ib < num_image; ++ib) {
      out_offsets[ib] = total_floats;
      total_floats += static_cast<size_t>(images[ib].width) * images[ib].height;
    }
    output_depth_.gpu(total_floats);
    output_depth_.cpu(total_floats);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = depth_predict_.gpu();

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    if (!run_preprocess_and_infer(images, bindings, affines, stream_)) return {};

    for (int ib = 0; ib < num_image; ++ib) {
      const float *i2d_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineI2DOffset);
      dim3 grid((images[ib].width + 31) / 32, (images[ib].height + 31) / 32), block(32, 32);
      yoloCheckKernel(unletterbox_depth_kernel<<<grid, block, 0, stream_>>>(
          depth_predict_.gpu() + ib * per_pred, depth_w_, depth_h_, network_input_width_,
          network_input_height_, i2d_dev, output_depth_.gpu() + out_offsets[ib], images[ib].width,
          images[ib].height));
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_depth_.cpu(), output_depth_.gpu(),
                                     total_floats * sizeof(float), cudaMemcpyDeviceToHost,
                                     stream_));
    yoloCheckRuntime(cudaEventRecord(ev_post_, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Depth;
      auto depth = std::make_shared<DepthResult>();
      depth->width = images[ib].width;
      depth->height = images[ib].height;
      const float *src = output_depth_.cpu() + out_offsets[ib];
      depth->data.assign(src, src + static_cast<size_t>(depth->width) * depth->height);
      results[ib].depth = std::move(depth);
    }
    float cpu_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
            .count();
    finalize_timing(wall_start, cpu_ms);
    return results;
  }
};

}  // namespace

// ============================================================================
// 5. Matrix Validator, Factory & Parsers
// ============================================================================

bool is_model_task_supported(ModelVersion version, TaskType task) {
  switch (task) {
    case TaskType::Detect:
      return version == ModelVersion::V3 || version == ModelVersion::V5 ||
             version == ModelVersion::V8 || version == ModelVersion::V10 ||
             version == ModelVersion::V11 || version == ModelVersion::V12 ||
             version == ModelVersion::V13 || version == ModelVersion::V26;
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
    case TaskType::Detect:  return "YOLOv3, YOLOv5, YOLOv8, YOLOv10, YOLO11, YOLOv12, YOLOv13, YOLO26";
    case TaskType::Segment: return "YOLOv8-Seg, YOLO11-Seg, YOLO26-Seg";
    case TaskType::Pose:    return "YOLOv8-Pose, YOLO11-Pose, YOLO26-Pose";
    case TaskType::OBB:     return "YOLOv8-OBB, YOLO11-OBB, YOLO26-OBB";
    case TaskType::Depth:   return "YOLO26-Depth";
    default:                return "";
  }
}

std::shared_ptr<ITaskInfer> load(const ModelConfig &config) {
  if (!is_model_task_supported(config.version, config.task)) {
    INFO("Model %s does not support task %s. Supported YOLO models for %s: %s",
         version_name(config.version), task_name(config.task), task_name(config.task),
         supported_models_for_task(config.task).c_str());
    return nullptr;
  }

  switch (config.task) {
    case TaskType::Detect: {
      auto t = std::make_shared<DetectTask>();
      return t->load(config) ? t : nullptr;
    }
    case TaskType::Segment: {
      auto t = std::make_shared<SegmentTask>();
      return t->load(config) ? t : nullptr;
    }
    case TaskType::Pose: {
      auto t = std::make_shared<PoseTask>();
      return t->load(config) ? t : nullptr;
    }
    case TaskType::OBB: {
      auto t = std::make_shared<ObbTask>();
      return t->load(config) ? t : nullptr;
    }
    case TaskType::Depth: {
      auto t = std::make_shared<DepthTask>();
      return t->load(config) ? t : nullptr;
    }
    default:
      return nullptr;
  }
}

const char *version_name(ModelVersion version) {
  switch (version) {
    case ModelVersion::V3:  return "YOLOv3";
    case ModelVersion::V5:  return "YOLOv5";
    case ModelVersion::V8:  return "YOLOv8";
    case ModelVersion::V10: return "YOLOv10";
    case ModelVersion::V11: return "YOLO11";
    case ModelVersion::V12: return "YOLOv12";
    case ModelVersion::V13: return "YOLOv13";
    case ModelVersion::V26: return "YOLO26";
    default:                return "Unknown";
  }
}

const char *task_name(TaskType task) {
  switch (task) {
    case TaskType::Detect:  return "Detect";
    case TaskType::Segment: return "Segment";
    case TaskType::Pose:    return "Pose";
    case TaskType::OBB:     return "OBB";
    case TaskType::Depth:   return "Depth";
    default:                return "Unknown";
  }
}

bool parse_model_version(const std::string &str, ModelVersion &out) {
  std::string s = to_lower_str(str);
  if (s == "v3" || s == "yolov3") { out = ModelVersion::V3; return true; }
  if (s == "v5" || s == "yolov5") { out = ModelVersion::V5; return true; }
  if (s == "v8" || s == "yolov8") { out = ModelVersion::V8; return true; }
  if (s == "v10" || s == "yolov10") { out = ModelVersion::V10; return true; }
  if (s == "v11" || s == "yolo11" || s == "yolov11") { out = ModelVersion::V11; return true; }
  if (s == "v12" || s == "yolo12" || s == "yolov12") { out = ModelVersion::V12; return true; }
  if (s == "v13" || s == "yolo13" || s == "yolov13") { out = ModelVersion::V13; return true; }
  if (s == "v26" || s == "yolo26" || s == "yolov26") { out = ModelVersion::V26; return true; }
  return false;
}

bool parse_task_type(const std::string &str, TaskType &out) {
  std::string s = to_lower_str(str);
  if (s == "detect" || s == "det" || s == "detection") { out = TaskType::Detect; return true; }
  if (s == "segment" || s == "seg" || s == "segmentation") { out = TaskType::Segment; return true; }
  if (s == "pose" || s == "keypoint" || s == "keypoints") { out = TaskType::Pose; return true; }
  if (s == "obb") { out = TaskType::OBB; return true; }
  if (s == "depth") { out = TaskType::Depth; return true; }
  return false;
}

bool parse_model_spec(const std::string &str, ModelVersion &out_version, TaskType &out_task,
                      bool &out_task_specified) {
  std::string s = to_lower_str(str);
  out_task_specified = false;
  size_t dash = s.find('-');
  if (dash == std::string::npos) dash = s.find('_');
  if (dash != std::string::npos) {
    ModelVersion ver = ModelVersion::Unknown;
    TaskType t = TaskType::Detect;
    if (parse_model_version(s.substr(0, dash), ver) && parse_task_type(s.substr(dash + 1), t)) {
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

}  // namespace yolo
