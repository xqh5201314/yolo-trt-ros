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
#include <tuple>
#include <vector>

#include "infer.hpp"

namespace yolo {

// ============================================================================
// 1. Common CUDA Macros, Host Helpers & Preprocessing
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

// Packed GPU affine header layout inside each preprocess buffer:
//   [0..31]  : d2i[6] (24 bytes, padded to 32)
//   [32..63] : i2d[6] (24 bytes, padded to 32)
//   [64..]   : optional raw BGR8 image bytes (only when image.gpu_bgrptr == nullptr)
constexpr size_t kAffineD2IOffset = 0;
constexpr size_t kAffineI2DOffset = 32;
constexpr size_t kAffineHeaderBytes = 64;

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
  int num_block_threads = num_jobs < YOLO_GPU_BLOCK_THREADS ? num_jobs : YOLO_GPU_BLOCK_THREADS;
  return dim3((num_jobs + num_block_threads - 1) / num_block_threads);
}

inline dim3 make_block_dims(int num_jobs) {
  if (num_jobs <= 0) return dim3(0);
  return dim3(num_jobs < YOLO_GPU_BLOCK_THREADS ? num_jobs : YOLO_GPU_BLOCK_THREADS);
}

enum class NormType : int { None = 0, MeanStd = 1, AlphaBeta = 2 };
enum class ChannelType : int { None = 0, SwapRB = 1 };

struct Norm {
  float mean[3] = {0.0f, 0.0f, 0.0f};
  float std[3] = {1.0f, 1.0f, 1.0f};
  float alpha = 1.0f;
  float beta = 0.0f;
  NormType type = NormType::None;
  ChannelType channel_type = ChannelType::None;

  static Norm alpha_beta(float alpha_val, float beta_val = 0.0f,
                         ChannelType ch_type = ChannelType::None) {
    Norm out;
    out.type = NormType::AlphaBeta;
    out.alpha = alpha_val;
    out.beta = beta_val;
    out.channel_type = ch_type;
    return out;
  }

  static Norm None() { return Norm(); }
};

struct AffineMatrix {
  float i2d[6];  // image to network, 2x3 matrix
  float d2i[6];  // network to image, 2x3 matrix

  void compute(int src_w, int src_h, int dst_w, int dst_h) {
    float scale_x = static_cast<float>(dst_w) / static_cast<float>(src_w);
    float scale_y = static_cast<float>(dst_h) / static_cast<float>(src_h);
    float scale = host_min(scale_x, scale_y);
    i2d[0] = scale;
    i2d[1] = 0.0f;
    i2d[2] = -scale * src_w * 0.5f + dst_w * 0.5f + scale * 0.5f - 0.5f;
    i2d[3] = 0.0f;
    i2d[4] = scale;
    i2d[5] = -scale * src_h * 0.5f + dst_h * 0.5f + scale * 0.5f - 0.5f;

    double D = static_cast<double>(i2d[0]) * i2d[4] - static_cast<double>(i2d[1]) * i2d[3];
    D = D != 0.0 ? 1.0 / D : 0.0;
    double A11 = i2d[4] * D;
    double A22 = i2d[0] * D;
    double A12 = -i2d[1] * D;
    double A21 = -i2d[3] * D;
    double b1 = -A11 * i2d[2] - A12 * i2d[5];
    double b2 = -A21 * i2d[2] - A22 * i2d[5];

    d2i[0] = static_cast<float>(A11);
    d2i[1] = static_cast<float>(A12);
    d2i[2] = static_cast<float>(b1);
    d2i[3] = static_cast<float>(A21);
    d2i[4] = static_cast<float>(A22);
    d2i[5] = static_cast<float>(b2);
  }
};

struct TensorLayoutInfo {
  int num_anchors = 0;
  int channel_dim = 0;
  bool channel_first = false;  // true: [B, C, N], false: [B, N, C]
};

bool resolve_3d_layout(const std::vector<int> &dims, OutputLayout requested, HeadType head,
                       TensorLayoutInfo &out) {
  if (dims.size() != 3 || dims[1] <= 0 || dims[2] <= 0) return false;
  if (requested == OutputLayout::AnchorFirst) {
    out.num_anchors = dims[1];
    out.channel_dim = dims[2];
    out.channel_first = false;
    return true;
  }
  if (requested == OutputLayout::ChannelFirst) {
    out.channel_dim = dims[1];
    out.num_anchors = dims[2];
    out.channel_first = true;
    return true;
  }
  if (head == HeadType::V26 || head == HeadType::V5 || head == HeadType::X) {
    out.num_anchors = dims[1];
    out.channel_dim = dims[2];
    out.channel_first = false;
  } else if (dims[1] < dims[2]) {
    out.channel_dim = dims[1];
    out.num_anchors = dims[2];
    out.channel_first = true;
  } else {
    out.num_anchors = dims[1];
    out.channel_dim = dims[2];
    out.channel_first = false;
  }
  return true;
}

__host__ __device__ inline void affine_project(const float *matrix, float x, float y, float *ox,
                                               float *oy) {
  *ox = matrix[0] * x + matrix[1] * y + matrix[2];
  *oy = matrix[3] * x + matrix[4] * y + matrix[5];
}

__device__ inline float read_tensor_3d(const float *predict, int pos, int ch, int num_anchors,
                                       int channel_dim, bool channel_first) {
  return channel_first ? predict[ch * num_anchors + pos] : predict[pos * channel_dim + ch];
}

// ============================================================================
// 2. CUDA Kernels (Preprocess, Decode, NMS, Mask, Keypoint, Depth)
// ============================================================================

__global__ void warp_affine_bilinear_and_normalize_plane_kernel(
    const uint8_t *src, int src_line_size, int src_width, int src_height, float *dst,
    int dst_width, int dst_height, uint8_t const_value_st, const float *warp_affine_matrix_2_3,
    Norm norm) {
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  if (dx >= dst_width || dy >= dst_height) return;

  float src_x =
      warp_affine_matrix_2_3[0] * dx + warp_affine_matrix_2_3[1] * dy + warp_affine_matrix_2_3[2];
  float src_y =
      warp_affine_matrix_2_3[3] * dx + warp_affine_matrix_2_3[4] * dy + warp_affine_matrix_2_3[5];
  float c0, c1, c2;

  if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
    c0 = c1 = c2 = const_value_st;
  } else {
    int y_low = static_cast<int>(floorf(src_y));
    int x_low = static_cast<int>(floorf(src_x));
    int y_high = y_low + 1;
    int x_high = x_low + 1;

    uint8_t const_value[3] = {const_value_st, const_value_st, const_value_st};
    float ly = src_y - y_low;
    float lx = src_x - x_low;
    float hy = 1.0f - ly;
    float hx = 1.0f - lx;
    float w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
    const uint8_t *v1 = const_value, *v2 = const_value, *v3 = const_value, *v4 = const_value;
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

  if (norm.channel_type == ChannelType::SwapRB) {
    float t = c2;
    c2 = c0;
    c0 = t;
  }

  if (norm.type == NormType::MeanStd) {
    c0 = (c0 * norm.alpha - norm.mean[0]) / norm.std[0];
    c1 = (c1 * norm.alpha - norm.mean[1]) / norm.std[1];
    c2 = (c2 * norm.alpha - norm.mean[2]) / norm.std[2];
  } else if (norm.type == NormType::AlphaBeta) {
    c0 = c0 * norm.alpha + norm.beta;
    c1 = c1 * norm.alpha + norm.beta;
    c2 = c2 * norm.alpha + norm.beta;
  }

  int area = dst_width * dst_height;
  float *pdst_c0 = dst + dy * dst_width + dx;
  *pdst_c0 = c0;
  *(pdst_c0 + area) = c1;
  *(pdst_c0 + area * 2) = c2;
}

// V3 / V5 / X Detect: [cx, cy, w, h, obj, cls_0..cls_{nc-1}]
__global__ void decode_aabb_v5_kernel(const float *predict, int num_anchors, int num_classes,
                                      int channel_dim, bool channel_first,
                                      float confidence_threshold, const float *invert_affine_matrix,
                                      float *parray, int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float objectness = read_tensor_3d(predict, position, 4, num_anchors, channel_dim, channel_first);
  if (objectness < confidence_threshold) return;

  float confidence = read_tensor_3d(predict, position, 5, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_tensor_3d(predict, position, 5 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  confidence *= objectness;
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_tensor_3d(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_tensor_3d(predict, position, 1, num_anchors, channel_dim, channel_first);
  float w = read_tensor_3d(predict, position, 2, num_anchors, channel_dim, channel_first);
  float h = read_tensor_3d(predict, position, 3, num_anchors, channel_dim, channel_first);
  float left = cx - w * 0.5f, top = cy - h * 0.5f, right = cx + w * 0.5f, bottom = cy + h * 0.5f;
  affine_project(invert_affine_matrix, left, top, &left, &top);
  affine_project(invert_affine_matrix, right, bottom, &right, &bottom);

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = left;
  pout[1] = top;
  pout[2] = right;
  pout[3] = bottom;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = static_cast<float>(position);
}

// V8 / V11 / V12 / V13 Shared AABB Decode (Detect, Segment, Pose): [cx, cy, w, h, cls..., extra...]
__global__ void decode_aabb_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                      int channel_dim, bool channel_first,
                                      float confidence_threshold, const float *invert_affine_matrix,
                                      float *parray, int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_tensor_3d(predict, position, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_tensor_3d(predict, position, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_tensor_3d(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_tensor_3d(predict, position, 1, num_anchors, channel_dim, channel_first);
  float w = read_tensor_3d(predict, position, 2, num_anchors, channel_dim, channel_first);
  float h = read_tensor_3d(predict, position, 3, num_anchors, channel_dim, channel_first);
  float left = cx - w * 0.5f, top = cy - h * 0.5f, right = cx + w * 0.5f, bottom = cy + h * 0.5f;
  affine_project(invert_affine_matrix, left, top, &left, &top);
  affine_project(invert_affine_matrix, right, bottom, &right, &bottom);

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = left;
  pout[1] = top;
  pout[2] = right;
  pout[3] = bottom;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = static_cast<float>(position);
}

// V10 / V26 End2End Shared AABB Decode (Detect, Segment, Pose): [x1, y1, x2, y2, conf, cls, ...]
__global__ void decode_aabb_e2e_kernel(const float *predict, int num_anchors, int channel_dim,
                                       bool channel_first, float confidence_threshold,
                                       const float *invert_affine_matrix, float *parray,
                                       int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_tensor_3d(predict, position, 4, num_anchors, channel_dim, channel_first);
  if (confidence < confidence_threshold) return;

  int label = static_cast<int>(
      read_tensor_3d(predict, position, 5, num_anchors, channel_dim, channel_first));

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float left = read_tensor_3d(predict, position, 0, num_anchors, channel_dim, channel_first);
  float top = read_tensor_3d(predict, position, 1, num_anchors, channel_dim, channel_first);
  float right = read_tensor_3d(predict, position, 2, num_anchors, channel_dim, channel_first);
  float bottom = read_tensor_3d(predict, position, 3, num_anchors, channel_dim, channel_first);
  affine_project(invert_affine_matrix, left, top, &left, &top);
  affine_project(invert_affine_matrix, right, bottom, &right, &bottom);

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = left;
  pout[1] = top;
  pout[2] = right;
  pout[3] = bottom;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = static_cast<float>(position);
}

__device__ float box_iou(float aleft, float atop, float aright, float abottom, float bleft,
                         float btop, float bright, float bbottom) {
  float c_area = max(min(aright, bright) - max(aleft, bleft), 0.0f) *
                 max(min(abottom, bbottom) - max(atop, btop), 0.0f);
  if (c_area == 0.0f) return 0.0f;
  float a_area = max(0.0f, aright - aleft) * max(0.0f, abottom - atop);
  float b_area = max(0.0f, bright - bleft) * max(0.0f, bbottom - btop);
  return c_area / (a_area + b_area - c_area);
}

__global__ void fast_nms_aabb_kernel(float *bboxes, int max_image_boxes, float threshold) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*bboxes), max_image_boxes);
  if (position >= count) return;

  float *pcurrent = bboxes + 1 + position * kNumBoxElement;
  for (int i = 0; i < count; ++i) {
    float *pitem = bboxes + 1 + i * kNumBoxElement;
    if (i == position || pcurrent[5] != pitem[5]) continue;
    if (pitem[4] >= pcurrent[4]) {
      if (pitem[4] == pcurrent[4] && i < position) continue;
      if (box_iou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], pitem[0], pitem[1], pitem[2],
                  pitem[3]) > threshold) {
        pcurrent[6] = 0.0f;
        return;
      }
    }
  }
}

__device__ void obb_covariance(float w, float h, float r, float &a, float &b, float &c) {
  float w2 = (w * w) / 12.0f;
  float h2 = (h * h) / 12.0f;
  float cos_r = cosf(r), sin_r = sinf(r);
  float cos2 = cos_r * cos_r, sin2 = sin_r * sin_r;
  a = w2 * cos2 + h2 * sin2;
  b = w2 * sin2 + h2 * cos2;
  c = (w2 - h2) * cos_r * sin_r;
}

__device__ float obb_probiou(float x1, float y1, float w1, float h1, float r1, float x2, float y2,
                             float w2, float h2, float r2) {
  const float eps = 1e-7f;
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
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*bboxes), max_image_boxes);
  if (position >= count) return;

  float *pcurrent = bboxes + 1 + position * kNumBoxElement;
  for (int i = 0; i < count; ++i) {
    float *pitem = bboxes + 1 + i * kNumBoxElement;
    if (i == position || pcurrent[5] != pitem[5]) continue;
    if (pitem[4] >= pcurrent[4]) {
      if (pitem[4] == pcurrent[4] && i < position) continue;
      if (obb_probiou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], pcurrent[7], pitem[0],
                      pitem[1], pitem[2], pitem[3], pitem[7]) > threshold) {
        pcurrent[6] = 0.0f;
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

  float sx = px1 + (dx + 0.5f) * (px2 - px1) / static_cast<float>(mask_w) - 0.5f;
  float sy = py1 + (dy + 0.5f) * (py2 - py1) / static_cast<float>(mask_h) - 0.5f;
  sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(proto_w - 1));
  sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(proto_h - 1));

  int x0 = static_cast<int>(floorf(sx)), y0 = static_cast<int>(floorf(sy));
  int x1 = min(x0 + 1, proto_w - 1), y1 = min(y0 + 1, proto_h - 1);
  float lx = sx - x0, ly = sy - y0, hx = 1.0f - lx, hy = 1.0f - ly;
  float w00 = hy * hx, w01 = hy * lx, w10 = ly * hx, w11 = ly * lx;

  float sum = 0.0f;
  int proto_area = proto_h * proto_w;
  for (int c = 0; c < proto_c; ++c) {
    float coeff = read_tensor_3d(det_predict, row_index, coeff_offset + c, num_anchors, channel_dim,
                                 channel_first);
    const float *pplane = proto + c * proto_area;
    sum += coeff * (w00 * pplane[y0 * proto_w + x0] + w01 * pplane[y0 * proto_w + x1] +
                    w10 * pplane[y1 * proto_w + x0] + w11 * pplane[y1 * proto_w + x1]);
  }
  int val = static_cast<int>((1.0f / (1.0f + expf(-sum))) * 255.0f + 0.5f);
  mask_out[dy * mask_w + dx] = static_cast<uint8_t>(min(max(val, 0), 255));
}

__global__ void decode_pose_keypoints_kernel(const float *predict, int num_anchors, int channel_dim,
                                             bool channel_first, int kpt_offset, int num_keypoints,
                                             int keypoint_dim, const float *invert_affine_matrix,
                                             const float *parray, int max_image_boxes,
                                             float *kpt_out) {
  int box_idx = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*parray), max_image_boxes);
  if (box_idx >= count) return;

  const float *pbox = parray + 1 + box_idx * kNumBoxElement;
  if (pbox[6] == 0.0f) return;

  int row_index = static_cast<int>(pbox[7]);
  float *dst = kpt_out + static_cast<size_t>(box_idx) * num_keypoints * 3;
  for (int k = 0; k < num_keypoints; ++k) {
    int ch_base = kpt_offset + k * keypoint_dim;
    float kx = read_tensor_3d(predict, row_index, ch_base, num_anchors, channel_dim, channel_first);
    float ky =
        read_tensor_3d(predict, row_index, ch_base + 1, num_anchors, channel_dim, channel_first);
    float kv = (keypoint_dim >= 3) ? read_tensor_3d(predict, row_index, ch_base + 2, num_anchors,
                                                    channel_dim, channel_first)
                                   : 1.0f;
    float ox, oy;
    affine_project(invert_affine_matrix, kx, ky, &ox, &oy);
    dst[k * 3 + 0] = ox;
    dst[k * 3 + 1] = oy;
    dst[k * 3 + 2] = kv;
  }
}

__global__ void decode_obb_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                     int channel_dim, bool channel_first,
                                     float confidence_threshold, const float *invert_affine_matrix,
                                     float *parray, int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_tensor_3d(predict, position, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_tensor_3d(predict, position, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_tensor_3d(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_tensor_3d(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_tensor_3d(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_tensor_3d(predict, position, 3, num_anchors, channel_dim, channel_first);
  float angle =
      read_tensor_3d(predict, position, 4 + num_classes, num_anchors, channel_dim, channel_first);
  affine_project(invert_affine_matrix, cx, cy, &cx, &cy);
  float inv_scale = invert_affine_matrix[0];

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = cx;
  pout[1] = cy;
  pout[2] = width * inv_scale;
  pout[3] = height * inv_scale;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = angle;
}

__global__ void decode_obb_e2e_kernel(const float *predict, int num_anchors, int channel_dim,
                                      bool channel_first, int angle_ch, int conf_ch, int cls_ch,
                                      float confidence_threshold, const float *invert_affine_matrix,
                                      float *parray, int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence =
      read_tensor_3d(predict, position, conf_ch, num_anchors, channel_dim, channel_first);
  if (confidence < confidence_threshold) return;

  int label = static_cast<int>(
      read_tensor_3d(predict, position, cls_ch, num_anchors, channel_dim, channel_first));
  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_tensor_3d(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_tensor_3d(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_tensor_3d(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_tensor_3d(predict, position, 3, num_anchors, channel_dim, channel_first);
  float angle =
      read_tensor_3d(predict, position, angle_ch, num_anchors, channel_dim, channel_first);
  affine_project(invert_affine_matrix, cx, cy, &cx, &cy);
  float inv_scale = invert_affine_matrix[0];

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = cx;
  pout[1] = cy;
  pout[2] = width * inv_scale;
  pout[3] = height * inv_scale;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = angle;
}

__global__ void unletterbox_depth_kernel(const float *depth_pred, int depth_w, int depth_h,
                                         int net_w, int net_h, int src_w, int src_h,
                                         const float *i2d, float *dst_depth, int out_w, int out_h) {
  int ox = blockDim.x * blockIdx.x + threadIdx.x;
  int oy = blockDim.y * blockIdx.y + threadIdx.y;
  if (ox >= out_w || oy >= out_h) return;

  float src_x = (ox + 0.5f) * (static_cast<float>(src_w) / out_w) - 0.5f;
  float src_y = (oy + 0.5f) * (static_cast<float>(src_h) / out_h) - 0.5f;
  float net_x = i2d[0] * src_x + i2d[1] * src_y + i2d[2];
  float net_y = i2d[3] * src_x + i2d[4] * src_y + i2d[5];
  float dep_x =
      fminf(fmaxf((net_x + 0.5f) * (static_cast<float>(depth_w) / net_w) - 0.5f, 0.0f),
            static_cast<float>(depth_w - 1));
  float dep_y =
      fminf(fmaxf((net_y + 0.5f) * (static_cast<float>(depth_h) / net_h) - 0.5f, 0.0f),
            static_cast<float>(depth_h - 1));

  int x0 = static_cast<int>(floorf(dep_x)), y0 = static_cast<int>(floorf(dep_y));
  int x1 = min(x0 + 1, depth_w - 1), y1 = min(y0 + 1, depth_h - 1);
  float lx = dep_x - x0, ly = dep_y - y0, hx = 1.0f - lx, hy = 1.0f - ly;

  float v00 = depth_pred[y0 * depth_w + x0], v01 = depth_pred[y0 * depth_w + x1];
  float v10 = depth_pred[y1 * depth_w + x0], v11 = depth_pred[y1 * depth_w + x1];
  dst_depth[oy * out_w + ox] = hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11);
}

void launch_fast_nms_aabb(float *bboxes, int max_image_boxes, float threshold,
                          cudaStream_t stream) {
  if (max_image_boxes <= 0) return;
  yoloCheckKernel(fast_nms_aabb_kernel<<<make_grid_dims(max_image_boxes),
                                         make_block_dims(max_image_boxes), 0, stream>>>(
      bboxes, max_image_boxes, threshold));
}

void launch_fast_nms_obb(float *bboxes, int max_image_boxes, float threshold, cudaStream_t stream) {
  if (max_image_boxes <= 0) return;
  yoloCheckKernel(fast_nms_obb_kernel<<<make_grid_dims(max_image_boxes),
                                        make_block_dims(max_image_boxes), 0, stream>>>(
      bboxes, max_image_boxes, threshold));
}

void preprocess_single_image(int ibatch, const Image &image, float *input_buffer_gpu, int net_w,
                             int net_h, const Norm &norm,
                             const std::shared_ptr<trt::Memory<unsigned char>> &preprocess_buffer,
                             AffineMatrix &affine, cudaStream_t stream) {
  affine.compute(image.width, image.height, net_w, net_h);
  float *input_device =
      input_buffer_gpu + static_cast<size_t>(ibatch) * net_w * net_h * 3;
  dim3 grid((net_w + 31) / 32, (net_h + 31) / 32);
  dim3 block(32, 32);

  if (image.gpu_bgrptr != nullptr) {
    uint8_t *gpu_ws = preprocess_buffer->gpu(kAffineHeaderBytes);
    uint8_t *cpu_ws = preprocess_buffer->cpu(kAffineHeaderBytes);
    std::memcpy(cpu_ws + kAffineD2IOffset, affine.d2i, sizeof(affine.d2i));
    std::memcpy(cpu_ws + kAffineI2DOffset, affine.i2d, sizeof(affine.i2d));
    yoloCheckRuntime(cudaMemcpyAsync(gpu_ws, cpu_ws, kAffineHeaderBytes, cudaMemcpyHostToDevice,
                                     stream));
    yoloCheckKernel(warp_affine_bilinear_and_normalize_plane_kernel<<<grid, block, 0, stream>>>(
        static_cast<const uint8_t *>(image.gpu_bgrptr), image.width * 3, image.width, image.height,
        input_device, net_w, net_h, 114,
        reinterpret_cast<const float *>(gpu_ws + kAffineD2IOffset), norm));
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
        net_w, net_h, 114, reinterpret_cast<const float *>(gpu_ws + kAffineD2IOffset), norm));
  }
}

// ============================================================================
// 3. Shared Task Base Class (I/O, Dynamic Batching, CUDA Event Timing)
// ============================================================================

class YoloTaskBase : public ITaskInfer {
 public:
  std::shared_ptr<trt::Infer> trt_;
  ModelConfig config_;
  Norm normalize_;
  int input_binding_index_ = -1;
  std::vector<int> output_binding_indices_;
  int network_input_width_ = 0;
  int network_input_height_ = 0;
  bool isdynamic_model_ = false;

  std::vector<std::shared_ptr<trt::Memory<unsigned char>>> preprocess_buffers_;
  trt::Memory<float> input_buffer_;

  cudaEvent_t ev_start_ = nullptr;
  cudaEvent_t ev_pre_ = nullptr;
  cudaEvent_t ev_infer_ = nullptr;
  cudaEvent_t ev_post_ = nullptr;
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
    if (out.empty()) {
      FrameResult empty;
      empty.task = config_.task;
      return empty;
    }
    return out[0];
  }

 protected:
  bool init_common(const ModelConfig &config, int expected_outputs) {
    config_ = config;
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
        if (input_binding_index_ != -1) {
          INFO("Only single-input TensorRT engines are supported.");
          return false;
        }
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
    normalize_ = (config.head == HeadType::X)
                     ? Norm::None()
                     : Norm::alpha_beta(1.0f / 255.0f, 0.0f, ChannelType::SwapRB);
    return true;
  }

  bool begin_batch(const std::vector<Image> &images, int &infer_batch_size) {
    int num_image = static_cast<int>(images.size());
    if (num_image == 0) return false;
    for (int i = 0; i < num_image; ++i) {
      if ((images[i].bgrptr == nullptr && images[i].gpu_bgrptr == nullptr) ||
          images[i].width <= 0 || images[i].height <= 0) {
        INFO("Invalid input image at index %d: host=%p, gpu=%p, w=%d, h=%d", i, images[i].bgrptr,
             images[i].gpu_bgrptr, images[i].width, images[i].height);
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
                              network_input_width_, network_input_height_, normalize_,
                              preprocess_buffers_[i], affines[i], stream);
    }
    yoloCheckRuntime(cudaEventRecord(ev_pre_, stream));
    if (!trt_->forward(bindings, stream)) {
      INFO("%s: TensorRT forward failed.", task_name(config_.task));
      return false;
    }
    yoloCheckRuntime(cudaEventRecord(ev_infer_, stream));
    return true;
  }

  void finalize_timing(const std::chrono::steady_clock::time_point &wall_start,
                       float cpu_post_ms) {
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
// 4. Five Task Implementations (Detect / Segment / Pose / OBB / Depth)
// ============================================================================

class DetectTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int num_classes_ = 0;
  trt::Memory<float> bbox_predict_;
  trt::Memory<float> output_boxarray_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) {
      INFO("DetectTask: unsupported output rank %zu (expected 3)", dims.size());
      return false;
    }
    if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(dims, config_.layout, config_.head, layout_)) return false;

    if (config_.head == HeadType::V5 || config_.head == HeadType::X) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : (layout_.channel_dim - 5);
      return num_classes_ > 0 && 5 + num_classes_ <= layout_.channel_dim;
    }
    if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : (layout_.channel_dim - 4);
      return num_classes_ > 0 && 4 + num_classes_ <= layout_.channel_dim;
    }
    if (config_.head == HeadType::V26) return layout_.channel_dim >= 6;
    return false;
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
    bbox_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = bbox_predict_.gpu();

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    if (!run_preprocess_and_infer(images, bindings, affines, stream_)) return {};

    auto grid = make_grid_dims(layout_.num_anchors);
    auto block = make_block_dims(layout_.num_anchors);
    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = bbox_predict_.gpu() + ib * per_img;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_dev, 0, sizeof(float), stream_));

      if (layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_aabb_e2e_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first,
              config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
        } else if (config_.head == HeadType::V8) {
          yoloCheckKernel(decode_aabb_v8_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_dev, boxarray_dev,
              kMaxImageBoxes));
          launch_fast_nms_aabb(boxarray_dev, kMaxImageBoxes, config_.nms_threshold, stream_);
        } else {
          yoloCheckKernel(decode_aabb_v5_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_dev, boxarray_dev,
              kMaxImageBoxes));
          launch_fast_nms_aabb(boxarray_dev, kMaxImageBoxes, config_.nms_threshold, stream_);
        }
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
  int det_binding_index_ = -1;
  int proto_binding_index_ = -1;
  TensorLayoutInfo det_layout_;
  int proto_c_ = 0, proto_h_ = 0, proto_w_ = 0;
  int num_classes_ = 0, coeff_offset_ = 0;
  trt::Memory<float> det_predict_, proto_predict_, output_boxarray_;
  trt::Memory<uint8_t> mask_buffer_;

  bool update_dims(const std::vector<int> &det_dims, const std::vector<int> &proto_dims,
                   bool require_positive) {
    if (det_dims.size() != 3 || proto_dims.size() != 4) return false;
    if (proto_dims[1] <= 0 || proto_dims[2] <= 0 || proto_dims[3] <= 0) return !require_positive;
    proto_c_ = proto_dims[1];
    proto_h_ = proto_dims[2];
    proto_w_ = proto_dims[3];
    if (det_dims[1] <= 0 || det_dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(det_dims, config_.layout, config_.head, det_layout_)) return false;

    if (config_.head == HeadType::V26) {
      coeff_offset_ = 6;
      return det_layout_.channel_dim >= 6 + proto_c_;
    }
    if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes
                                               : (det_layout_.channel_dim - 4 - proto_c_);
      coeff_offset_ = 4 + num_classes_;
      return num_classes_ > 0 && coeff_offset_ + proto_c_ <= det_layout_.channel_dim;
    }
    return false;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 2)) return false;
    det_binding_index_ = -1;
    proto_binding_index_ = -1;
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

    auto grid = make_grid_dims(det_layout_.num_anchors);
    auto block = make_block_dims(det_layout_.num_anchors);
    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_det = det_predict_.gpu() + ib * per_det;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_dev, 0, sizeof(float), stream_));

      if (det_layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_aabb_e2e_kernel<<<grid, block, 0, stream_>>>(
              img_det, det_layout_.num_anchors, det_layout_.channel_dim, det_layout_.channel_first,
              config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
        } else {
          yoloCheckKernel(decode_aabb_v8_kernel<<<grid, block, 0, stream_>>>(
              img_det, det_layout_.num_anchors, num_classes_, det_layout_.channel_dim,
              det_layout_.channel_first, config_.confidence_threshold, d2i_dev, boxarray_dev,
              kMaxImageBoxes));
          launch_fast_nms_aabb(boxarray_dev, kMaxImageBoxes, config_.nms_threshold, stream_);
        }
      }
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    struct MaskJob {
      int ib = 0, row_index = 0, roi_l = 0, roi_t = 0, roi_r = 0, roi_b = 0, mw = 0, mh = 0;
      size_t obj_idx = 0, byte_offset = 0;
      float px1 = 0.0f, py1 = 0.0f, px2 = 0.0f, py2 = 0.0f;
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
          affine_project(affines[ib].i2d, static_cast<float>(rx1), static_cast<float>(ry1), &nx1, &ny1);
          affine_project(affines[ib].i2d, static_cast<float>(rx2), static_cast<float>(ry2), &nx2, &ny2);
          float px1 = nx1 * sx_proto, py1 = ny1 * sy_proto, px2 = nx2 * sx_proto, py2 = ny2 * sy_proto;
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
  int num_classes_ = 1, kpt_offset_ = 0, num_keypoints_ = 0, keypoint_dim_ = 3;
  trt::Memory<float> predict_, output_boxarray_, output_keypoints_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) return false;
    if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(dims, config_.layout, config_.head, layout_)) return false;

    keypoint_dim_ = (config_.keypoint_dim == 2 || config_.keypoint_dim == 3)
                        ? config_.keypoint_dim
                        : 3;
    if (config_.head == HeadType::V26) {
      kpt_offset_ = 6;
    } else if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : 1;
      kpt_offset_ = 4 + num_classes_;
    } else {
      return false;
    }
    num_keypoints_ = (config_.num_keypoints > 0)
                         ? config_.num_keypoints
                         : ((layout_.channel_dim - kpt_offset_) / keypoint_dim_);
    return num_keypoints_ > 0 && kpt_offset_ + num_keypoints_ * keypoint_dim_ <= layout_.channel_dim;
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

    auto det_grid = make_grid_dims(layout_.num_anchors);
    auto det_block = make_block_dims(layout_.num_anchors);
    auto kpt_grid = make_grid_dims(kMaxImageBoxes);
    auto kpt_block = make_block_dims(kMaxImageBoxes);

    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      float *kpt_dev = output_keypoints_.gpu() + ib * per_kpt;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_.gpu() + ib * per_img;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_dev, 0, sizeof(float), stream_));

      if (layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_aabb_e2e_kernel<<<det_grid, det_block, 0, stream_>>>(
              img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first,
              config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
        } else {
          yoloCheckKernel(decode_aabb_v8_kernel<<<det_grid, det_block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_dev, boxarray_dev,
              kMaxImageBoxes));
          launch_fast_nms_aabb(boxarray_dev, kMaxImageBoxes, config_.nms_threshold, stream_);
        }
        yoloCheckKernel(decode_pose_keypoints_kernel<<<kpt_grid, kpt_block, 0, stream_>>>(
            img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first, kpt_offset_,
            num_keypoints_, keypoint_dim_, d2i_dev, boxarray_dev, kMaxImageBoxes, kpt_dev));
      }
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
  int num_classes_ = 0, conf_ch_ = 4, cls_ch_ = 5, angle_ch_ = 6;
  trt::Memory<float> predict_, output_boxarray_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) return false;
    if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
    if (!resolve_3d_layout(dims, config_.layout, config_.head, layout_)) return false;

    if (config_.head == HeadType::V26) {
      if (layout_.channel_dim < 7) return false;
      if (config_.obb_e2e_layout == ObbE2ELayout::XYWH_ANGLE_CONF_CLS) {
        angle_ch_ = 4;
        conf_ch_ = 5;
        cls_ch_ = 6;
      } else if (config_.obb_e2e_layout == ObbE2ELayout::XYWH_ANGLE_CLS_CONF) {
        angle_ch_ = 4;
        cls_ch_ = 5;
        conf_ch_ = 6;
      } else {
        conf_ch_ = 4;
        cls_ch_ = 5;
        angle_ch_ = 6;
      }
      return true;
    }
    if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : (layout_.channel_dim - 5);
      return num_classes_ > 0 && 5 + num_classes_ <= layout_.channel_dim;
    }
    return false;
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
    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_.gpu() + ib * per_img;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_dev, 0, sizeof(float), stream_));

      if (layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_obb_e2e_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first, angle_ch_,
              conf_ch_, cls_ch_, config_.confidence_threshold, d2i_dev, boxarray_dev,
              kMaxImageBoxes));
        } else {
          yoloCheckKernel(decode_obb_v8_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_dev, boxarray_dev,
              kMaxImageBoxes));
          launch_fast_nms_obb(boxarray_dev, kMaxImageBoxes, config_.nms_threshold, stream_);
        }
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
    if (dims.size() == 4) {
      if (dims[1] != 1 && dims[1] != -1) return false;
      if (dims[2] <= 0 || dims[3] <= 0) return !require_positive;
      depth_h_ = dims[2];
      depth_w_ = dims[3];
      return true;
    }
    if (dims.size() == 3) {
      if (dims[1] <= 0 || dims[2] <= 0) return !require_positive;
      depth_h_ = dims[1];
      depth_w_ = dims[2];
      return true;
    }
    return false;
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

    std::vector<int> out_ws(num_image), out_hs(num_image);
    std::vector<size_t> out_offsets(num_image);
    size_t total_floats = 0;
    for (int ib = 0; ib < num_image; ++ib) {
      out_ws[ib] = (config_.depth_output_width > 0) ? config_.depth_output_width : images[ib].width;
      out_hs[ib] =
          (config_.depth_output_height > 0) ? config_.depth_output_height : images[ib].height;
      out_offsets[ib] = total_floats;
      total_floats += static_cast<size_t>(out_ws[ib]) * out_hs[ib];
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
      dim3 grid((out_ws[ib] + 31) / 32, (out_hs[ib] + 31) / 32), block(32, 32);
      yoloCheckKernel(unletterbox_depth_kernel<<<grid, block, 0, stream_>>>(
          depth_predict_.gpu() + ib * per_pred, depth_w_, depth_h_, network_input_width_,
          network_input_height_, images[ib].width, images[ib].height, i2d_dev,
          output_depth_.gpu() + out_offsets[ib], out_ws[ib], out_hs[ib]));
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
      depth->width = out_ws[ib];
      depth->height = out_hs[ib];
      depth->is_metric = config_.depth_is_metric;
      const float *src = output_depth_.cpu() + out_offsets[ib];
      depth->data.assign(src, src + static_cast<size_t>(out_ws[ib]) * out_hs[ib]);
      results[ib].depth = std::move(depth);
    }
    float cpu_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
            .count();
    finalize_timing(wall_start, cpu_ms);
    return results;
  }
};

class LegacyDetectAdapter : public Infer {
 public:
  explicit LegacyDetectAdapter(std::shared_ptr<ITaskInfer> impl) : impl_(std::move(impl)) {}

  virtual BoxArray forward(const Image &image, void *stream = nullptr) override {
    auto out = forwards({image}, stream);
    return out.empty() ? BoxArray{} : out[0];
  }

  virtual std::vector<BoxArray> forwards(const std::vector<Image> &images,
                                         void *stream = nullptr) override {
    auto frames = impl_->forwards(images, stream);
    std::vector<BoxArray> results;
    results.reserve(frames.size());
    for (const auto &frame : frames) {
      BoxArray arr;
      arr.reserve(frame.objects.size());
      for (const auto &obj : frame.objects) {
        arr.emplace_back(obj.left, obj.top, obj.right, obj.bottom, obj.confidence, obj.class_label);
      }
      results.emplace_back(std::move(arr));
    }
    return results;
  }

 private:
  std::shared_ptr<ITaskInfer> impl_;
};

}  // namespace

// ============================================================================
// 5. Matrix Validator, Factory, Parsers & Legacy API
// ============================================================================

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
    case TaskType::Detect: {
      auto t = std::make_shared<DetectTask>();
      return t->load(effective) ? t : nullptr;
    }
    case TaskType::Segment: {
      auto t = std::make_shared<SegmentTask>();
      return t->load(effective) ? t : nullptr;
    }
    case TaskType::Pose: {
      auto t = std::make_shared<PoseTask>();
      return t->load(effective) ? t : nullptr;
    }
    case TaskType::OBB: {
      auto t = std::make_shared<ObbTask>();
      return t->load(effective) ? t : nullptr;
    }
    case TaskType::Depth: {
      auto t = std::make_shared<DepthTask>();
      return t->load(effective) ? t : nullptr;
    }
    default:
      INFO("Unsupported YOLO task type: %d", static_cast<int>(effective.task));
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
    case ModelVersion::X:   return "YoloX";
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

const char *head_name(HeadType head) {
  switch (head) {
    case HeadType::V5:    return "V5";
    case HeadType::X:     return "YoloX";
    case HeadType::V8:    return "V8";
    case HeadType::V26:   return "V26";
    case HeadType::Dense: return "Dense";
    default:              return "Unknown";
  }
}

const char *type_name(Type type) {
  switch (type) {
    case Type::V3:  return "YoloV3";
    case Type::V5:  return "YoloV5";
    case Type::X:   return "YoloX";
    case Type::V8:  return "YoloV8";
    case Type::V10: return "YoloV10";
    case Type::V11: return "YoloV11";
    case Type::V12: return "YoloV12";
    case Type::V13: return "YoloV13";
    case Type::V26: return "YoloV26";
    default:        return "Unknown";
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
  if (s == "x" || s == "yolox") { out = ModelVersion::X; return true; }
  return false;
}

bool parse_task_type(const std::string &str, TaskType &out) {
  std::string s = to_lower_str(str);
  if (s == "detect" || s == "det" || s == "detection") { out = TaskType::Detect; return true; }
  if (s == "segment" || s == "seg" || s == "segmentation" || s == "instance_segment") {
    out = TaskType::Segment; return true;
  }
  if (s == "pose" || s == "keypoint" || s == "keypoints") { out = TaskType::Pose; return true; }
  if (s == "obb" || s == "oriented" || s == "rotated") { out = TaskType::OBB; return true; }
  if (s == "depth" || s == "depth_map") { out = TaskType::Depth; return true; }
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

bool parse_head_type(const std::string &str, HeadType &out) {
  std::string s = to_lower_str(str);
  if (s == "v3" || s == "v5" || s == "yolov3" || s == "yolov5") { out = HeadType::V5; return true; }
  if (s == "x" || s == "yolox") { out = HeadType::X; return true; }
  if (s == "v8" || s == "v11" || s == "v12" || s == "v13" || s == "yolov8" || s == "yolo11" ||
      s == "yolov11" || s == "yolo12" || s == "yolov12" || s == "yolo13" || s == "yolov13" ||
      s == "anchor_free") {
    out = HeadType::V8; return true;
  }
  if (s == "v10" || s == "v26" || s == "yolov10" || s == "yolo26" || s == "yolov26" ||
      s == "e2e" || s == "end2end") {
    out = HeadType::V26; return true;
  }
  if (s == "dense" || s == "depth") { out = HeadType::Dense; return true; }
  return false;
}

bool parse_output_layout(const std::string &str, OutputLayout &out) {
  std::string s = to_lower_str(str);
  if (s.empty() || s == "auto") { out = OutputLayout::Auto; return true; }
  if (s == "anchor_first" || s == "bnc" || s == "transposed") {
    out = OutputLayout::AnchorFirst; return true;
  }
  if (s == "channel_first" || s == "bcn" || s == "native") {
    out = OutputLayout::ChannelFirst; return true;
  }
  return false;
}

bool parse_obb_e2e_layout(const std::string &str, ObbE2ELayout &out) {
  std::string s = to_lower_str(str);
  if (s.empty() || s == "xywh_conf_cls_angle") {
    out = ObbE2ELayout::XYWH_CONF_CLS_ANGLE; return true;
  }
  if (s == "xywh_angle_conf_cls") { out = ObbE2ELayout::XYWH_ANGLE_CONF_CLS; return true; }
  if (s == "xywh_angle_cls_conf") { out = ObbE2ELayout::XYWH_ANGLE_CLS_CONF; return true; }
  return false;
}

std::shared_ptr<Infer> load(const std::string &engine_file, Type type, float confidence_threshold,
                            float nms_threshold) {
  ModelVersion ver = ModelVersion::Unknown;
  switch (type) {
    case Type::V3:  ver = ModelVersion::V3; break;
    case Type::V5:  ver = ModelVersion::V5; break;
    case Type::X:   ver = ModelVersion::X; break;
    case Type::V8:  ver = ModelVersion::V8; break;
    case Type::V10: ver = ModelVersion::V10; break;
    case Type::V11: ver = ModelVersion::V11; break;
    case Type::V12: ver = ModelVersion::V12; break;
    case Type::V13: ver = ModelVersion::V13; break;
    case Type::V26: ver = ModelVersion::V26; break;
    default:
      INFO("Unsupport type %d", static_cast<int>(type));
      return nullptr;
  }

  ModelConfig cfg;
  cfg.engine_file = engine_file;
  cfg.version = ver;
  cfg.task = TaskType::Detect;
  cfg.layout = OutputLayout::Auto;
  cfg.confidence_threshold = confidence_threshold;
  cfg.nms_threshold = nms_threshold;

  auto task = load(cfg);
  return task ? std::make_shared<LegacyDetectAdapter>(std::move(task)) : nullptr;
}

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

}  // namespace yolo
