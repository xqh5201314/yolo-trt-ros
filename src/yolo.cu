#include "yolo.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <nvjpeg.h>

#include <cctype>
#include <chrono>
#include <climits>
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

constexpr int kMaxGraphBatch = 16;

struct BatchPreprocArgs {
  const uint8_t *ptrs[kMaxGraphBatch];
  int src_w[kMaxGraphBatch];
  int src_h[kMaxGraphBatch];
  float d2i[kMaxGraphBatch][6];
  int count;
};

template <typename OutT>
__device__ __forceinline__ OutT cast_norm_pixel(float v);

template <>
__device__ __forceinline__ float cast_norm_pixel<float>(float v) {
  return v;
}

template <>
__device__ __forceinline__ __half cast_norm_pixel<__half>(float v) {
  return __float2half(v);
}

// Standard Ultralytics YOLO Letterbox (Batched 3D, FP32 or FP16 output):
// bilinear + pad 114 + BGR->RGB + /255 + HWC->CHW
template <typename OutT>
__global__ void warp_affine_batch_kernel(BatchPreprocArgs args, OutT *dst_base, int dst_width,
                                         int dst_height) {
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  int ib = blockIdx.z;
  if (ib >= args.count || dx >= dst_width || dy >= dst_height) return;

  const uint8_t *src = args.ptrs[ib];
  const int src_width = args.src_w[ib];
  const int src_height = args.src_h[ib];
  const int src_line_size = src_width * 3;
  const float *d2i = args.d2i[ib];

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

  const size_t area = static_cast<size_t>(dst_width) * dst_height;
  OutT *pdst = dst_base + static_cast<size_t>(ib) * area * 3 + dy * dst_width + dx;
  pdst[0] = cast_norm_pixel<OutT>(c2 * kInv255);         // R
  pdst[area] = cast_norm_pixel<OutT>(c1 * kInv255);      // G
  pdst[area * 2] = cast_norm_pixel<OutT>(c0 * kInv255);  // B
}

__global__ void reset_boxarray_counts_kernel(float *boxarray_base, size_t stride, int num_image) {
  int ib = blockDim.x * blockIdx.x + threadIdx.x;
  if (ib < num_image) {
    boxarray_base[static_cast<size_t>(ib) * stride] = 0.0f;
  }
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

struct GpuSegMaskJob {
  int ib, row_index, mw, mh;
  size_t byte_offset;
  float px1, py1, px2, py2;
};

__global__ void decode_batch_masks_kernel(const float *det_predict, size_t per_det,
                                          int coeff_offset, int num_anchors, int channel_dim,
                                          bool channel_first, const float *proto_base,
                                          size_t per_proto, int proto_c, int proto_h, int proto_w,
                                          const GpuSegMaskJob *jobs, uint8_t *mask_out_base) {
  int job_idx = blockIdx.z;
  const GpuSegMaskJob job = jobs[job_idx];
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  if (dx >= job.mw || dy >= job.mh) return;

  float sx = fminf(fmaxf(job.px1 + (dx + 0.5f) * (job.px2 - job.px1) / job.mw - 0.5f, 0.0f),
                   proto_w - 1.0f);
  float sy = fminf(fmaxf(job.py1 + (dy + 0.5f) * (job.py2 - job.py1) / job.mh - 0.5f, 0.0f),
                   proto_h - 1.0f);

  int x0 = static_cast<int>(floorf(sx)), y0 = static_cast<int>(floorf(sy));
  int x1 = min(x0 + 1, proto_w - 1), y1 = min(y0 + 1, proto_h - 1);
  float lx = sx - x0, ly = sy - y0, hx = 1.0f - lx, hy = 1.0f - ly;
  float w00 = hy * hx, w01 = hy * lx, w10 = ly * hx, w11 = ly * lx;

  const float *det_img = det_predict + static_cast<size_t>(job.ib) * per_det;
  const float *proto = proto_base + static_cast<size_t>(job.ib) * per_proto;
  float sum = 0.0f;
  int proto_area = proto_h * proto_w;
  for (int c = 0; c < proto_c; ++c) {
    float coeff = read_tensor_3d(det_img, job.row_index, coeff_offset + c, num_anchors, channel_dim,
                                 channel_first);
    const float *p = proto + c * proto_area;
    sum += coeff * (w00 * p[y0 * proto_w + x0] + w01 * p[y0 * proto_w + x1] +
                    w10 * p[y1 * proto_w + x0] + w11 * p[y1 * proto_w + x1]);
  }
  int val = static_cast<int>((1.0f / (1.0f + expf(-sum))) * 255.0f + 0.5f);
  mask_out_base[job.byte_offset + dy * job.mw + dx] = static_cast<uint8_t>(min(max(val, 0), 255));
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

struct BatchDepthArgs {
  int src_w[kMaxGraphBatch];
  int src_h[kMaxGraphBatch];
  size_t out_offsets[kMaxGraphBatch];
  float i2d[kMaxGraphBatch][6];
  int count;
};

// Standard Ultralytics YOLO26-Depth (Batched 3D): bilinear unletterbox from [H_net, W_net] to [src_h, src_w]
__global__ void unletterbox_depth_batch_kernel(const float *depth_pred_base, size_t per_pred,
                                               int depth_w, int depth_h, int net_w, int net_h,
                                               BatchDepthArgs args, float *dst_depth_base) {
  int ox = blockDim.x * blockIdx.x + threadIdx.x;
  int oy = blockDim.y * blockIdx.y + threadIdx.y;
  int ib = blockIdx.z;
  if (ib >= args.count) return;
  const int src_w = args.src_w[ib];
  const int src_h = args.src_h[ib];
  if (ox >= src_w || oy >= src_h) return;

  const float *i2d = args.i2d[ib];
  const float *depth_pred = depth_pred_base + static_cast<size_t>(ib) * per_pred;
  float *dst_depth = dst_depth_base + args.out_offsets[ib];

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

struct CachedAffineSlot {
  int src_w = 0;
  int src_h = 0;
  int net_w = 0;
  int net_h = 0;
  uint8_t *gpu_ptr = nullptr;
};

void launch_warp_affine_batch(const std::vector<const uint8_t *> &src_gpu_ptrs,
                              const std::vector<Image> &images,
                              const std::vector<AffineMatrix> &affines, void *dst_tensor_gpu,
                              int net_w, int net_h, bool output_fp16, cudaStream_t stream) {
  const int total = static_cast<int>(images.size());
  const size_t per_img_elems = static_cast<size_t>(net_w) * net_h * 3;
  dim3 block(32, 32);

  for (int base = 0; base < total; base += kMaxGraphBatch) {
    const int chunk = host_min(kMaxGraphBatch, total - base);
    BatchPreprocArgs args{};
    args.count = chunk;
    for (int i = 0; i < chunk; ++i) {
      int idx = base + i;
      args.ptrs[i] = src_gpu_ptrs[idx];
      args.src_w[i] = images[idx].width;
      args.src_h[i] = images[idx].height;
      std::memcpy(args.d2i[i], affines[idx].d2i, sizeof(args.d2i[i]));
    }
    dim3 grid((net_w + 31) / 32, (net_h + 31) / 32, static_cast<unsigned int>(chunk));
    if (output_fp16) {
      __half *dst = static_cast<__half *>(dst_tensor_gpu) + static_cast<size_t>(base) * per_img_elems;
      yoloCheckKernel(warp_affine_batch_kernel<__half><<<grid, block, 0, stream>>>(
          args, dst, net_w, net_h));
    } else {
      float *dst = static_cast<float *>(dst_tensor_gpu) + static_cast<size_t>(base) * per_img_elems;
      yoloCheckKernel(warp_affine_batch_kernel<float><<<grid, block, 0, stream>>>(
          args, dst, net_w, net_h));
    }
  }
}

// ============================================================================
// 3. Shared Task Base Class (FP16/FP32 I/O, Shared Preprocess, E2E CUDA Graph)
// ============================================================================

struct PostprocessStage {
  virtual ~PostprocessStage() = default;
  virtual void enqueue(cudaStream_t stream) const = 0;
};

class YoloTaskBase : public ITaskInfer {
 public:
  static constexpr size_t kMaxE2EGraphs = 8;

  struct E2EGraphKey {
    int batch_size = 0;
    bool shared_tensor = false;
    bool extra_flag = false;
    std::vector<int> src_dims;
    std::vector<void *> ptrs;

    bool operator==(const E2EGraphKey &o) const {
      return batch_size == o.batch_size && shared_tensor == o.shared_tensor &&
             extra_flag == o.extra_flag && src_dims == o.src_dims && ptrs == o.ptrs;
    }
  };

  struct CachedE2EGraph {
    E2EGraphKey key;
    cudaGraphExec_t exec = nullptr;
  };

  std::shared_ptr<trt::Infer> trt_;
  ModelConfig config_;
  DecodeMode mode_ = DecodeMode::V26;
  int input_binding_index_ = -1;
  std::vector<int> output_binding_indices_;
  std::vector<int> static_input_dims_;
  int network_input_width_ = 0;
  int network_input_height_ = 0;
  bool input_is_fp16_ = false;
  bool isdynamic_model_ = false;
  int last_batch_size_ = -1;
  bool pending_ok_ = false;
  int pending_num_image_ = 0;
  std::chrono::steady_clock::time_point pending_wall_start_;

  std::vector<std::shared_ptr<trt::Memory<unsigned char>>> preprocess_buffers_;
  std::vector<CachedAffineSlot> affine_caches_;
  trt::Memory<uint8_t> input_buffer_;
  trt::Memory<float> output_boxarray_;

  std::vector<CachedE2EGraph> e2e_graph_cache_;
  int primed_e2e_batch_ = -1;
  bool e2e_graph_unsupported_ = false;
  cudaStream_t e2e_capture_stream_ = nullptr;

  cudaEvent_t ev_start_ = nullptr, ev_pre_ = nullptr, ev_infer_ = nullptr, ev_post_ = nullptr;
  InferTiming last_timing_;

  virtual ~YoloTaskBase() {
    clear_e2e_graphs();
    if (e2e_capture_stream_) {
      cudaStreamDestroy(e2e_capture_stream_);
      e2e_capture_stream_ = nullptr;
    }
    if (ev_start_) cudaEventDestroy(ev_start_);
    if (ev_pre_) cudaEventDestroy(ev_pre_);
    if (ev_infer_) cudaEventDestroy(ev_infer_);
    if (ev_post_) cudaEventDestroy(ev_post_);
  }

  virtual TaskType task_type() const override { return config_.task; }
  virtual InferTiming last_timing() const override { return last_timing_; }
  virtual int input_width() const override { return network_input_width_; }
  virtual int input_height() const override { return network_input_height_; }
  virtual bool input_is_fp16() const override { return input_is_fp16_; }
  virtual bool cuda_graph_active() const override {
    if (!e2e_graph_cache_.empty()) return true;
    return trt_ && trt_->cuda_graph_enabled() && trt_->cuda_graph_cache_size() > 0;
  }

  virtual FrameResult forward(const Image &image, void *stream = nullptr) override {
    auto out = forwards({image}, stream);
    if (!out.empty()) return out[0];
    FrameResult empty;
    empty.task = config_.task;
    return empty;
  }

  virtual std::vector<FrameResult> forwards(const std::vector<Image> &images,
                                            void *stream = nullptr) override {
    if (!enqueue_forwards(images, stream)) return {};
    if (needs_stage2()) prepare_stage2(stream);
    return collect_forwards(stream);
  }

 protected:
  void clear_e2e_graphs() {
    for (size_t i = 0; i < e2e_graph_cache_.size(); ++i) {
      if (e2e_graph_cache_[i].exec != nullptr) {
        cudaGraphExecDestroy(e2e_graph_cache_[i].exec);
      }
    }
    e2e_graph_cache_.clear();
    primed_e2e_batch_ = -1;
  }

  size_t input_elem_bytes() const { return input_is_fp16_ ? sizeof(__half) : sizeof(float); }

  bool init_common(const ModelConfig &config, int expected_outputs) {
    config_ = config;
    mode_ = resolve_decode_mode(config.version, config.task);
    if (!ev_start_) yoloCheckRuntime(cudaEventCreate(&ev_start_));
    if (!ev_pre_) yoloCheckRuntime(cudaEventCreate(&ev_pre_));
    if (!ev_infer_) yoloCheckRuntime(cudaEventCreate(&ev_infer_));
    if (!ev_post_) yoloCheckRuntime(cudaEventCreateWithFlags(&ev_post_, cudaEventBlockingSync));

    trt_ = trt::load(config.engine_file);
    if (trt_ == nullptr) return false;
    // Outer E2E CUDA Graph captures Pre + TRT + Post + D2H; fallback re-enables TRT-only graph.
    trt_->set_cuda_graph(false);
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
    trt::DType in_dt = trt_->dtype(input_binding_index_);
    if (in_dt != trt::DType::FLOAT && in_dt != trt::DType::HALF) {
      INFO("Unsupported input dtype (%d) for task %s; expected FP32 or FP16.",
           static_cast<int>(in_dt), task_name(config.task));
      return false;
    }
    input_is_fp16_ = (in_dt == trt::DType::HALF);
    static_input_dims_ = input_dim;
    network_input_height_ = input_dim[2];
    network_input_width_ = input_dim[3];
    isdynamic_model_ = trt_->has_dynamic_dim();
    last_batch_size_ = -1;
    return true;
  }

  bool begin_batch(const std::vector<Image> &images, int &infer_batch_size, bool &dims_changed) {
    dims_changed = false;
    int num_image = static_cast<int>(images.size());
    if (num_image == 0) return false;
    for (int i = 0; i < num_image; ++i) {
      if ((images[i].bgrptr == nullptr && images[i].gpu_bgrptr == nullptr &&
           images[i].gpu_tensor_ptr == nullptr) ||
          images[i].width <= 0 || images[i].height <= 0) {
        return false;
      }
    }

    infer_batch_size = static_input_dims_[0];
    if (infer_batch_size != num_image) {
      if (isdynamic_model_) {
        infer_batch_size = num_image;
        if (last_batch_size_ != num_image) {
          std::vector<int> input_dims = static_input_dims_;
          input_dims[0] = num_image;
          if (!trt_->set_run_dims(input_binding_index_, input_dims)) return false;
          last_batch_size_ = num_image;
          dims_changed = true;
        }
      } else if (infer_batch_size < num_image) {
        INFO("Static shape model batch[%d] < num_image[%d].", infer_batch_size, num_image);
        return false;
      }
    } else if (isdynamic_model_ && last_batch_size_ != num_image) {
      last_batch_size_ = num_image;
      dims_changed = true;
    }

    const size_t per_img_bytes =
        static_cast<size_t>(network_input_width_) * network_input_height_ * 3 * input_elem_bytes();
    if (!is_shared_tensor_batch(images)) {
      input_buffer_.gpu(static_cast<size_t>(infer_batch_size) * per_img_bytes);
    }
    while (static_cast<int>(preprocess_buffers_.size()) < infer_batch_size) {
      preprocess_buffers_.push_back(std::make_shared<trt::Memory<unsigned char>>());
      affine_caches_.push_back(CachedAffineSlot{});
    }
    return true;
  }

  bool is_shared_tensor_batch(const std::vector<Image> &images) const {
    if (images.empty() || images[0].gpu_tensor_ptr == nullptr) return false;
    const size_t per_img_bytes =
        static_cast<size_t>(network_input_width_) * network_input_height_ * 3 * input_elem_bytes();
    const uint8_t *base = static_cast<const uint8_t *>(images[0].gpu_tensor_ptr);
    for (size_t i = 1; i < images.size(); ++i) {
      if (images[i].gpu_tensor_ptr != base + i * per_img_bytes) return false;
    }
    return true;
  }

  // Ensures affine headers (and optional host BGR8 inputs) are staged on GPU before graph launch.
  void prepare_inputs_and_affines(const std::vector<Image> &images, std::vector<void *> &bindings,
                                  std::vector<AffineMatrix> &affines,
                                  std::vector<const uint8_t *> &src_gpu_ptrs,
                                  bool &use_shared_tensor, cudaStream_t stream) {
    const size_t n = images.size();
    use_shared_tensor = is_shared_tensor_batch(images);
    affines.resize(n);
    src_gpu_ptrs.assign(n, nullptr);

    for (size_t i = 0; i < n; ++i) {
      affines[i].compute(images[i].width, images[i].height, network_input_width_,
                         network_input_height_);
      auto &cache = affine_caches_[i];
      if (!use_shared_tensor && images[i].gpu_bgrptr == nullptr) {
        const size_t size_image = static_cast<size_t>(images[i].width) * images[i].height * 3;
        const size_t total_bytes = kAffineHeaderBytes + size_image;
        uint8_t *gpu_ws = preprocess_buffers_[i]->gpu(total_bytes);
        uint8_t *cpu_ws = preprocess_buffers_[i]->cpu(total_bytes);
        std::memcpy(cpu_ws + kAffineD2IOffset, affines[i].d2i, sizeof(affines[i].d2i));
        std::memcpy(cpu_ws + kAffineI2DOffset, affines[i].i2d, sizeof(affines[i].i2d));
        std::memcpy(cpu_ws + kAffineHeaderBytes, images[i].bgrptr, size_image);
        yoloCheckRuntime(cudaMemcpyAsync(gpu_ws, cpu_ws, total_bytes, cudaMemcpyHostToDevice, stream));
        cache = {images[i].width, images[i].height, network_input_width_, network_input_height_,
                 gpu_ws};
        src_gpu_ptrs[i] = gpu_ws + kAffineHeaderBytes;
      } else {
        uint8_t *gpu_ws = preprocess_buffers_[i]->gpu(kAffineHeaderBytes);
        if (cache.gpu_ptr != gpu_ws || cache.src_w != images[i].width ||
            cache.src_h != images[i].height || cache.net_w != network_input_width_ ||
            cache.net_h != network_input_height_) {
          uint8_t *cpu_ws = preprocess_buffers_[i]->cpu(kAffineHeaderBytes);
          std::memcpy(cpu_ws + kAffineD2IOffset, affines[i].d2i, sizeof(affines[i].d2i));
          std::memcpy(cpu_ws + kAffineI2DOffset, affines[i].i2d, sizeof(affines[i].i2d));
          yoloCheckRuntime(
              cudaMemcpyAsync(gpu_ws, cpu_ws, kAffineHeaderBytes, cudaMemcpyHostToDevice, stream));
          cache = {images[i].width, images[i].height, network_input_width_, network_input_height_,
                   gpu_ws};
        }
        src_gpu_ptrs[i] = static_cast<const uint8_t *>(images[i].gpu_bgrptr);
      }
    }

    bindings[input_binding_index_] = use_shared_tensor
                                         ? const_cast<void *>(images[0].gpu_tensor_ptr)
                                         : static_cast<void *>(input_buffer_.gpu());
  }

  // Executes [Optional Preprocess] + TRT + Postprocess + D2H, capturing all of it into one
  // whole-pipeline CUDA Graph when use_cuda_graph is enabled (with transparent fallback).
  bool run_e2e_gpu_stage(const std::vector<Image> &images, std::vector<void *> &bindings,
                         std::vector<AffineMatrix> &affines, const PostprocessStage &post_stage,
                         const std::vector<void *> &extra_ptrs, bool extra_flag,
                         cudaStream_t stream) {
    std::vector<const uint8_t *> src_gpu_ptrs;
    bool use_shared_tensor = false;
    prepare_inputs_and_affines(images, bindings, affines, src_gpu_ptrs, use_shared_tensor, stream);

    auto run_direct = [&](cudaStream_t s, bool record_events) -> bool {
      if (record_events) yoloCheckRuntime(cudaEventRecord(ev_start_, s));
      if (!use_shared_tensor) {
        launch_warp_affine_batch(src_gpu_ptrs, images, affines, input_buffer_.gpu(),
                                 network_input_width_, network_input_height_, input_is_fp16_, s);
      }
      if (record_events) yoloCheckRuntime(cudaEventRecord(ev_pre_, s));
      bool ok = record_events ? trt_->forward(bindings, s) : trt_->forward_direct(bindings, s);
      if (!ok) {
        INFO("%s: TensorRT forward failed.", task_name(config_.task));
        return false;
      }
      if (record_events) yoloCheckRuntime(cudaEventRecord(ev_infer_, s));
      post_stage.enqueue(s);
      if (record_events) yoloCheckRuntime(cudaEventRecord(ev_post_, s));
      return true;
    };

    if (!config_.use_cuda_graph || e2e_graph_unsupported_) {
      return run_direct(stream, true);
    }

    E2EGraphKey key;
    key.batch_size = static_cast<int>(images.size());
    key.shared_tensor = use_shared_tensor;
    key.extra_flag = extra_flag;
    key.src_dims.reserve(images.size() * 2);
    for (size_t i = 0; i < images.size(); ++i) {
      key.src_dims.push_back(images[i].width);
      key.src_dims.push_back(images[i].height);
    }
    key.ptrs.reserve(bindings.size() + images.size() * 2 + extra_ptrs.size());
    for (size_t i = 0; i < bindings.size(); ++i) key.ptrs.push_back(bindings[i]);
    if (!use_shared_tensor) {
      for (size_t i = 0; i < src_gpu_ptrs.size(); ++i) {
        key.ptrs.push_back(const_cast<uint8_t *>(src_gpu_ptrs[i]));
      }
    }
    for (size_t i = 0; i < images.size(); ++i) {
      key.ptrs.push_back(preprocess_buffers_[i]->gpu());
    }
    for (size_t i = 0; i < extra_ptrs.size(); ++i) key.ptrs.push_back(extra_ptrs[i]);

    // 1. Fast path: replay cached End-to-End CUDA Graph (Pre + TRT + Post + D2H in 1 launch!)
    for (size_t i = 0; i < e2e_graph_cache_.size(); ++i) {
      if (e2e_graph_cache_[i].key == key) {
        yoloCheckRuntime(cudaEventRecord(ev_start_, stream));
        yoloCheckRuntime(cudaEventRecord(ev_pre_, stream));
        cudaError_t launch_err = cudaGraphLaunch(e2e_graph_cache_[i].exec, stream);
        if (launch_err == cudaSuccess) {
          yoloCheckRuntime(cudaEventRecord(ev_infer_, stream));
          yoloCheckRuntime(cudaEventRecord(ev_post_, stream));
          return true;
        }
        INFO("%s: E2E CUDA Graph launch failed (%s); falling back.", task_name(config_.task),
             cudaGetErrorString(launch_err));
        clear_e2e_graphs();
        e2e_graph_unsupported_ = true;
        trt_->set_cuda_graph(config_.use_cuda_graph);
        return run_direct(stream, true);
      }
    }

    // 2. First invocation for this batch_size: prime TRT context & dynamic shapes once
    //    (keying prime by batch_size ensures rotating triple-buffer pointers capture cleanly!)
    if (primed_e2e_batch_ != key.batch_size) {
      primed_e2e_batch_ = key.batch_size;
      return run_direct(stream, true);
    }

    // 3. Second invocation: sync caller stream, capture full Pre + TRT + Post + D2H on private stream
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
      e2e_graph_unsupported_ = true;
      cudaGetLastError();
      trt_->set_cuda_graph(config_.use_cuda_graph);
      return run_direct(stream, true);
    }
    if (e2e_capture_stream_ == nullptr) {
      if (cudaStreamCreateWithFlags(&e2e_capture_stream_, cudaStreamNonBlocking) != cudaSuccess) {
        e2e_graph_unsupported_ = true;
        cudaGetLastError();
        trt_->set_cuda_graph(config_.use_cuda_graph);
        return run_direct(stream, true);
      }
    }

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaError_t cap_err =
        cudaStreamBeginCapture(e2e_capture_stream_, cudaStreamCaptureModeThreadLocal);
    if (cap_err == cudaSuccess) {
      bool ok = run_direct(e2e_capture_stream_, false);
      cudaError_t end_err = cudaStreamEndCapture(e2e_capture_stream_, &graph);
      if (ok && end_err == cudaSuccess && graph != nullptr) {
#if CUDART_VERSION >= 12000
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0);
#else
        cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
#endif
        cudaGraphDestroy(graph);
        graph = nullptr;
        if (inst_err != cudaSuccess) {
          exec = nullptr;
          cudaGetLastError();
        }
      } else {
        if (graph != nullptr) cudaGraphDestroy(graph);
        cudaGetLastError();
      }
    } else {
      cudaGetLastError();
    }

    if (exec == nullptr) {
      INFO("%s: E2E CUDA Graph capture unsupported; falling back to TRT CUDA Graph.",
           task_name(config_.task));
      e2e_graph_unsupported_ = true;
      trt_->set_cuda_graph(config_.use_cuda_graph);
      return run_direct(stream, true);
    }

    if (e2e_graph_cache_.size() >= kMaxE2EGraphs) {
      cudaGraphExecDestroy(e2e_graph_cache_[0].exec);
      e2e_graph_cache_.erase(e2e_graph_cache_.begin());
    }
    e2e_graph_cache_.push_back({key, exec});
    INFO("%s: Captured E2E CUDA Graph #%zu (batch=%d, shared_preproc=%d, fp16_in=%d).",
         task_name(config_.task), e2e_graph_cache_.size(), key.batch_size,
         key.shared_tensor ? 1 : 0, input_is_fp16_ ? 1 : 0);

    yoloCheckRuntime(cudaEventRecord(ev_start_, stream));
    yoloCheckRuntime(cudaEventRecord(ev_pre_, stream));
    cudaError_t launch_err = cudaGraphLaunch(exec, stream);
    if (launch_err == cudaSuccess) {
      yoloCheckRuntime(cudaEventRecord(ev_infer_, stream));
      yoloCheckRuntime(cudaEventRecord(ev_post_, stream));
      return true;
    }

    INFO("%s: E2E CUDA Graph launch failed after capture (%s); falling back.",
         task_name(config_.task), cudaGetErrorString(launch_err));
    clear_e2e_graphs();
    e2e_graph_unsupported_ = true;
    trt_->set_cuda_graph(config_.use_cuda_graph);
    return run_direct(stream, true);
  }

  void decode_aabb_batch(const float *predict_gpu, size_t per_img, int num_image,
                         const TensorLayoutInfo &layout, int num_classes, cudaStream_t stream) const {
    auto grid = make_grid_dims(layout.num_anchors);
    auto block = make_block_dims(layout.num_anchors);
    auto nms_grid = make_grid_dims(kMaxImageBoxes);
    auto nms_block = make_block_dims(kMaxImageBoxes);

    yoloCheckKernel(reset_boxarray_counts_kernel<<<(num_image + 31) / 32, 32, 0, stream>>>(
        output_boxarray_.gpu(), kBoxArrayStride, num_image));

    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_dev = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_dev =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_gpu + ib * per_img;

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

  void finalize_timing(const std::chrono::steady_clock::time_point &wall_start, float cpu_post_ms,
                       float extra_gpu_post_ms = 0.0f) {
    float pre_ms = 0.0f, inf_ms = 0.0f, gpu_post_ms = 0.0f;
    yoloCheckRuntime(cudaEventElapsedTime(&pre_ms, ev_start_, ev_pre_));
    yoloCheckRuntime(cudaEventElapsedTime(&inf_ms, ev_pre_, ev_infer_));
    yoloCheckRuntime(cudaEventElapsedTime(&gpu_post_ms, ev_infer_, ev_post_));
    last_timing_.preprocess_ms = pre_ms;
    last_timing_.infer_ms = inf_ms;
    last_timing_.postprocess_ms = gpu_post_ms + extra_gpu_post_ms + cpu_post_ms;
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

  virtual bool enqueue_forwards(const std::vector<Image> &images,
                                void *stream = nullptr) override {
    pending_ok_ = false;
    pending_wall_start_ = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    bool dims_changed = false;
    if (!begin_batch(images, infer_batch_size, dims_changed)) return false;
    if (isdynamic_model_ && dims_changed &&
        !update_dims(trt_->run_dims(output_binding_index_), true)) {
      last_batch_size_ = -1;
      return false;
    }

    int num_image = static_cast<int>(images.size());
    const size_t per_img = static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[output_binding_index_] = predict_.gpu();

    struct DetectPost : PostprocessStage {
      const DetectTask *self;
      size_t per_img;
      int num_image;
      void enqueue(cudaStream_t s) const override {
        self->decode_aabb_batch(self->predict_.gpu(), per_img, num_image, self->layout_,
                                self->num_classes_, s);
        yoloCheckRuntime(cudaMemcpyAsync(self->output_boxarray_.cpu(), self->output_boxarray_.gpu(),
                                         num_image * kBoxArrayStride * sizeof(float),
                                         cudaMemcpyDeviceToHost, s));
      }
    };
    DetectPost post;
    post.self = this;
    post.per_img = per_img;
    post.num_image = num_image;

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    std::vector<void *> extra_ptrs = {output_boxarray_.gpu(), output_boxarray_.cpu()};
    if (!run_e2e_gpu_stage(images, bindings, affines, post, extra_ptrs, false, stream_)) {
      return false;
    }
    pending_num_image_ = num_image;
    pending_ok_ = true;
    return true;
  }

  virtual std::vector<FrameResult> collect_forwards(void *stream = nullptr) override {
    (void)stream;
    if (!pending_ok_) return {};
    pending_ok_ = false;
    yoloCheckRuntime(cudaEventSynchronize(ev_post_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(pending_num_image_);
    for (int ib = 0; ib < pending_num_image_; ++ib) {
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
    finalize_timing(pending_wall_start_, cpu_ms);
    return results;
  }
};

class SegmentTask : public YoloTaskBase {
 public:
  struct MaskJob {
    int ib, row_index, roi_l, roi_t, roi_r, roi_b, mw, mh;
    size_t obj_idx, byte_offset;
    float px1, py1, px2, py2;
  };

  int det_binding_index_ = -1, proto_binding_index_ = -1;
  TensorLayoutInfo det_layout_;
  int proto_c_ = 0, proto_h_ = 0, proto_w_ = 0, num_classes_ = 0, coeff_offset_ = 0;
  trt::Memory<float> det_predict_, proto_predict_;
  trt::Memory<uint8_t> mask_buffer_;
  trt::Memory<GpuSegMaskJob> mask_jobs_buffer_;

  cudaEvent_t ev_mask_start_ = nullptr;
  cudaEvent_t ev_mask_done_ = nullptr;
  size_t pending_per_det_ = 0;
  size_t pending_per_proto_ = 0;
  std::vector<int> pending_widths_;
  std::vector<int> pending_heights_;
  std::vector<AffineMatrix> pending_affines_;
  std::vector<FrameResult> pending_results_;
  std::vector<MaskJob> pending_mask_jobs_;
  bool pending_stage2_prepared_ = false;
  bool pending_has_mask_stage2_ = false;
  float pending_stage2_cpu_ms_ = 0.0f;

  virtual ~SegmentTask() {
    if (ev_mask_start_) cudaEventDestroy(ev_mask_start_);
    if (ev_mask_done_) cudaEventDestroy(ev_mask_done_);
  }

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
    if (!ev_mask_start_) yoloCheckRuntime(cudaEventCreate(&ev_mask_start_));
    if (!ev_mask_done_) {
      yoloCheckRuntime(cudaEventCreateWithFlags(&ev_mask_done_, cudaEventBlockingSync));
    }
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

  virtual bool needs_stage2() const override { return true; }

  virtual bool enqueue_forwards(const std::vector<Image> &images,
                                void *stream = nullptr) override {
    pending_ok_ = false;
    pending_stage2_prepared_ = false;
    pending_has_mask_stage2_ = false;
    pending_stage2_cpu_ms_ = 0.0f;
    pending_results_.clear();
    pending_mask_jobs_.clear();
    pending_wall_start_ = std::chrono::steady_clock::now();

    int infer_batch_size = 0;
    bool dims_changed = false;
    if (!begin_batch(images, infer_batch_size, dims_changed)) return false;
    if (isdynamic_model_ && dims_changed &&
        !update_dims(trt_->run_dims(det_binding_index_), trt_->run_dims(proto_binding_index_),
                     true)) {
      last_batch_size_ = -1;
      return false;
    }

    int num_image = static_cast<int>(images.size());
    const size_t per_det = static_cast<size_t>(det_layout_.num_anchors) * det_layout_.channel_dim;
    const size_t per_proto = static_cast<size_t>(proto_c_) * proto_h_ * proto_w_;
    det_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_det);
    proto_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_proto);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[det_binding_index_] = det_predict_.gpu();
    bindings[proto_binding_index_] = proto_predict_.gpu();

    struct SegmentStageAPost : PostprocessStage {
      const SegmentTask *self;
      size_t per_det;
      int num_image;
      void enqueue(cudaStream_t s) const override {
        self->decode_aabb_batch(self->det_predict_.gpu(), per_det, num_image, self->det_layout_,
                                self->num_classes_, s);
        yoloCheckRuntime(cudaMemcpyAsync(self->output_boxarray_.cpu(), self->output_boxarray_.gpu(),
                                         num_image * kBoxArrayStride * sizeof(float),
                                         cudaMemcpyDeviceToHost, s));
      }
    };
    SegmentStageAPost stage_a;
    stage_a.self = this;
    stage_a.per_det = per_det;
    stage_a.num_image = num_image;

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<void *> extra_ptrs = {output_boxarray_.gpu(), output_boxarray_.cpu()};
    if (!run_e2e_gpu_stage(images, bindings, pending_affines_, stage_a, extra_ptrs, false,
                           stream_)) {
      return false;
    }

    pending_num_image_ = num_image;
    pending_per_det_ = per_det;
    pending_per_proto_ = per_proto;
    pending_widths_.resize(num_image);
    pending_heights_.resize(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      pending_widths_[ib] = images[ib].width;
      pending_heights_[ib] = images[ib].height;
    }
    pending_ok_ = true;
    return true;
  }

  virtual void prepare_stage2(void *stream = nullptr) override {
    if (!pending_ok_ || pending_stage2_prepared_) return;
    pending_stage2_prepared_ = true;
    yoloCheckRuntime(cudaEventSynchronize(ev_post_));

    auto cpu_start = std::chrono::steady_clock::now();
    const float sx_proto = static_cast<float>(proto_w_) / network_input_width_;
    const float sy_proto = static_cast<float>(proto_h_) / network_input_height_;
    pending_results_.assign(pending_num_image_, FrameResult{});
    pending_mask_jobs_.clear();
    size_t total_mask_bytes = 0;

    for (int ib = 0; ib < pending_num_image_; ++ib) {
      pending_results_[ib].task = TaskType::Segment;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      pending_results_[ib].objects.reserve(count);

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

        int rx1 =
            host_max(0, host_min(pending_widths_[ib] - 1, static_cast<int>(std::floor(obj.left))));
        int ry1 =
            host_max(0, host_min(pending_heights_[ib] - 1, static_cast<int>(std::floor(obj.top))));
        int rx2 =
            host_max(0, host_min(pending_widths_[ib], static_cast<int>(std::ceil(obj.right))));
        int ry2 =
            host_max(0, host_min(pending_heights_[ib], static_cast<int>(std::ceil(obj.bottom))));
        size_t obj_idx = pending_results_[ib].objects.size();
        pending_results_[ib].objects.emplace_back(std::move(obj));

        if (rx2 > rx1 && ry2 > ry1) {
          float nx1, ny1, nx2, ny2;
          affine_project(pending_affines_[ib].i2d, static_cast<float>(rx1),
                         static_cast<float>(ry1), &nx1, &ny1);
          affine_project(pending_affines_[ib].i2d, static_cast<float>(rx2),
                         static_cast<float>(ry2), &nx2, &ny2);
          float px1 = nx1 * sx_proto, py1 = ny1 * sy_proto, px2 = nx2 * sx_proto,
                py2 = ny2 * sy_proto;
          int mw = host_max(1, host_min(proto_w_, static_cast<int>(std::lround(px2 - px1))));
          int mh = host_max(1, host_min(proto_h_, static_cast<int>(std::lround(py2 - py1))));
          pending_mask_jobs_.push_back({ib, row_index, rx1, ry1, rx2, ry2, mw, mh, obj_idx,
                                        total_mask_bytes, px1, py1, px2, py2});
          total_mask_bytes += static_cast<size_t>(mw) * mh;
        }
      }
    }

    if (!pending_mask_jobs_.empty() && total_mask_bytes > 0) {
      cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
      const size_t num_jobs = pending_mask_jobs_.size();
      uint8_t *mask_gpu = mask_buffer_.gpu(total_mask_bytes);
      uint8_t *mask_cpu = mask_buffer_.cpu(total_mask_bytes);
      GpuSegMaskJob *jobs_cpu = mask_jobs_buffer_.cpu(num_jobs);
      GpuSegMaskJob *jobs_gpu = mask_jobs_buffer_.gpu(num_jobs);
      int max_mw = 1, max_mh = 1;
      for (size_t j = 0; j < num_jobs; ++j) {
        const auto &job = pending_mask_jobs_[j];
        jobs_cpu[j] = {job.ib,          job.row_index, job.mw,  job.mh,  job.byte_offset,
                       job.px1,         job.py1,       job.px2, job.py2};
        if (job.mw > max_mw) max_mw = job.mw;
        if (job.mh > max_mh) max_mh = job.mh;
      }
      pending_stage2_cpu_ms_ =
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
              .count();

      yoloCheckRuntime(cudaEventRecord(ev_mask_start_, stream_));
      yoloCheckRuntime(cudaMemcpyAsync(jobs_gpu, jobs_cpu, num_jobs * sizeof(GpuSegMaskJob),
                                       cudaMemcpyHostToDevice, stream_));
      dim3 mgrid((max_mw + 15) / 16, (max_mh + 15) / 16, static_cast<unsigned int>(num_jobs));
      dim3 mblock(16, 16);
      yoloCheckKernel(decode_batch_masks_kernel<<<mgrid, mblock, 0, stream_>>>(
          det_predict_.gpu(), pending_per_det_, coeff_offset_, det_layout_.num_anchors,
          det_layout_.channel_dim, det_layout_.channel_first, proto_predict_.gpu(),
          pending_per_proto_, proto_c_, proto_h_, proto_w_, jobs_gpu, mask_gpu));
      yoloCheckRuntime(
          cudaMemcpyAsync(mask_cpu, mask_gpu, total_mask_bytes, cudaMemcpyDeviceToHost, stream_));
      yoloCheckRuntime(cudaEventRecord(ev_mask_done_, stream_));
      pending_has_mask_stage2_ = true;
    } else {
      pending_stage2_cpu_ms_ =
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
              .count();
      pending_has_mask_stage2_ = false;
    }
  }

  virtual std::vector<FrameResult> collect_forwards(void *stream = nullptr) override {
    if (!pending_ok_) return {};
    if (!pending_stage2_prepared_) prepare_stage2(stream);
    pending_ok_ = false;

    float cpu_ms = pending_stage2_cpu_ms_;
    float extra_gpu_post_ms = 0.0f;
    if (pending_has_mask_stage2_) {
      yoloCheckRuntime(cudaEventSynchronize(ev_mask_done_));
      yoloCheckRuntime(cudaEventElapsedTime(&extra_gpu_post_ms, ev_mask_start_, ev_mask_done_));

      auto cpu_start = std::chrono::steady_clock::now();
      const uint8_t *mask_cpu = mask_buffer_.cpu();
      for (const auto &job : pending_mask_jobs_) {
        auto mask = std::make_shared<MaskROI>();
        mask->left = job.roi_l;
        mask->top = job.roi_t;
        mask->right = job.roi_r;
        mask->bottom = job.roi_b;
        mask->width = job.mw;
        mask->height = job.mh;
        size_t nbytes = static_cast<size_t>(job.mw) * job.mh;
        mask->data.assign(mask_cpu + job.byte_offset, mask_cpu + job.byte_offset + nbytes);
        pending_results_[job.ib].objects[job.obj_idx].mask = std::move(mask);
      }
      cpu_ms +=
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
              .count();
    }
    finalize_timing(pending_wall_start_, cpu_ms, extra_gpu_post_ms);
    std::vector<FrameResult> out = std::move(pending_results_);
    pending_mask_jobs_.clear();
    return out;
  }
};

class PoseTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int kpt_offset_ = 0, num_keypoints_ = 0;
  trt::Memory<float> predict_, output_keypoints_;
  size_t pending_per_kpt_ = 0;
  int pending_max_kpt_boxes_ = kMaxImageBoxes;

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

  virtual bool enqueue_forwards(const std::vector<Image> &images,
                                void *stream = nullptr) override {
    pending_ok_ = false;
    pending_wall_start_ = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    bool dims_changed = false;
    if (!begin_batch(images, infer_batch_size, dims_changed)) return false;
    if (isdynamic_model_ && dims_changed &&
        !update_dims(trt_->run_dims(output_binding_index_), true)) {
      last_batch_size_ = -1;
      return false;
    }

    int num_image = static_cast<int>(images.size());
    const size_t per_img = static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    const int max_kpt_boxes =
        (layout_.num_anchors > 0 && layout_.num_anchors < kMaxImageBoxes) ? layout_.num_anchors
                                                                           : kMaxImageBoxes;
    const size_t per_kpt = static_cast<size_t>(max_kpt_boxes) * num_keypoints_ * 3;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_keypoints_.gpu(static_cast<size_t>(infer_batch_size) * per_kpt);
    output_keypoints_.cpu(static_cast<size_t>(infer_batch_size) * per_kpt);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[output_binding_index_] = predict_.gpu();

    struct PosePost : PostprocessStage {
      const PoseTask *self;
      size_t per_img, per_kpt;
      int num_image, max_kpt_boxes;
      void enqueue(cudaStream_t s) const override {
        self->decode_aabb_batch(self->predict_.gpu(), per_img, num_image, self->layout_, 1, s);
        auto kpt_grid = make_grid_dims(max_kpt_boxes);
        auto kpt_block = make_block_dims(max_kpt_boxes);
        for (int ib = 0; ib < num_image; ++ib) {
          if (self->layout_.num_anchors <= 0) continue;
          const float *d2i_dev = reinterpret_cast<const float *>(
              self->preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
          yoloCheckKernel(decode_pose_keypoints_kernel<<<kpt_grid, kpt_block, 0, s>>>(
              self->predict_.gpu() + ib * per_img, self->layout_.num_anchors,
              self->layout_.channel_dim, self->layout_.channel_first, self->kpt_offset_,
              self->num_keypoints_, d2i_dev, self->output_boxarray_.gpu() + ib * kBoxArrayStride,
              max_kpt_boxes, self->output_keypoints_.gpu() + ib * per_kpt));
        }
        yoloCheckRuntime(cudaMemcpyAsync(self->output_boxarray_.cpu(), self->output_boxarray_.gpu(),
                                         num_image * kBoxArrayStride * sizeof(float),
                                         cudaMemcpyDeviceToHost, s));
        yoloCheckRuntime(cudaMemcpyAsync(self->output_keypoints_.cpu(), self->output_keypoints_.gpu(),
                                         num_image * per_kpt * sizeof(float),
                                         cudaMemcpyDeviceToHost, s));
      }
    };
    PosePost post;
    post.self = this;
    post.per_img = per_img;
    post.per_kpt = per_kpt;
    post.num_image = num_image;
    post.max_kpt_boxes = max_kpt_boxes;

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    std::vector<void *> extra_ptrs = {output_boxarray_.gpu(), output_boxarray_.cpu(),
                                      output_keypoints_.gpu(), output_keypoints_.cpu()};
    if (!run_e2e_gpu_stage(images, bindings, affines, post, extra_ptrs, false, stream_)) {
      return false;
    }
    pending_num_image_ = num_image;
    pending_per_kpt_ = per_kpt;
    pending_max_kpt_boxes_ = max_kpt_boxes;
    pending_ok_ = true;
    return true;
  }

  virtual std::vector<FrameResult> collect_forwards(void *stream = nullptr) override {
    (void)stream;
    if (!pending_ok_) return {};
    pending_ok_ = false;
    yoloCheckRuntime(cudaEventSynchronize(ev_post_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(pending_num_image_);
    for (int ib = 0; ib < pending_num_image_; ++ib) {
      results[ib].task = TaskType::Pose;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      const float *kpt_base = output_keypoints_.cpu() + ib * pending_per_kpt_;
      int count = host_min(pending_max_kpt_boxes_, static_cast<int>(*parray));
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
    finalize_timing(pending_wall_start_, cpu_ms);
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

  virtual bool enqueue_forwards(const std::vector<Image> &images,
                                void *stream = nullptr) override {
    pending_ok_ = false;
    pending_wall_start_ = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    bool dims_changed = false;
    if (!begin_batch(images, infer_batch_size, dims_changed)) return false;
    if (isdynamic_model_ && dims_changed &&
        !update_dims(trt_->run_dims(output_binding_index_), true)) {
      last_batch_size_ = -1;
      return false;
    }

    int num_image = static_cast<int>(images.size());
    const size_t per_img = static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_img);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[output_binding_index_] = predict_.gpu();

    struct ObbPost : PostprocessStage {
      const ObbTask *self;
      size_t per_img;
      int num_image;
      void enqueue(cudaStream_t s) const override {
        auto grid = make_grid_dims(self->layout_.num_anchors);
        auto block = make_block_dims(self->layout_.num_anchors);
        auto nms_grid = make_grid_dims(kMaxImageBoxes);
        auto nms_block = make_block_dims(kMaxImageBoxes);
        yoloCheckKernel(reset_boxarray_counts_kernel<<<(num_image + 31) / 32, 32, 0, s>>>(
            self->output_boxarray_.gpu(), kBoxArrayStride, num_image));
        for (int ib = 0; ib < num_image; ++ib) {
          float *boxarray_dev = self->output_boxarray_.gpu() + ib * kBoxArrayStride;
          const float *d2i_dev = reinterpret_cast<const float *>(
              self->preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
          const float *img_pred = self->predict_.gpu() + ib * per_img;
          if (self->layout_.num_anchors <= 0) continue;
          if (self->mode_ == DecodeMode::V26) {
            yoloCheckKernel(decode_obb_e2e_kernel<<<grid, block, 0, s>>>(
                img_pred, self->layout_.num_anchors, self->layout_.channel_dim,
                self->config_.confidence_threshold, d2i_dev, boxarray_dev, kMaxImageBoxes));
          } else {
            yoloCheckKernel(decode_obb_v8_kernel<<<grid, block, 0, s>>>(
                img_pred, self->layout_.num_anchors, self->num_classes_, self->layout_.channel_dim,
                self->layout_.channel_first, self->config_.confidence_threshold, d2i_dev,
                boxarray_dev, kMaxImageBoxes));
            yoloCheckKernel(fast_nms_obb_kernel<<<nms_grid, nms_block, 0, s>>>(
                boxarray_dev, kMaxImageBoxes, self->config_.nms_threshold));
          }
        }
        yoloCheckRuntime(cudaMemcpyAsync(self->output_boxarray_.cpu(), self->output_boxarray_.gpu(),
                                         num_image * kBoxArrayStride * sizeof(float),
                                         cudaMemcpyDeviceToHost, s));
      }
    };
    ObbPost post;
    post.self = this;
    post.per_img = per_img;
    post.num_image = num_image;

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    std::vector<AffineMatrix> affines;
    std::vector<void *> extra_ptrs = {output_boxarray_.gpu(), output_boxarray_.cpu()};
    if (!run_e2e_gpu_stage(images, bindings, affines, post, extra_ptrs, false, stream_)) {
      return false;
    }
    pending_num_image_ = num_image;
    pending_ok_ = true;
    return true;
  }

  virtual std::vector<FrameResult> collect_forwards(void *stream = nullptr) override {
    (void)stream;
    if (!pending_ok_) return {};
    pending_ok_ = false;
    yoloCheckRuntime(cudaEventSynchronize(ev_post_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(pending_num_image_);
    for (int ib = 0; ib < pending_num_image_; ++ib) {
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
    finalize_timing(pending_wall_start_, cpu_ms);
    return results;
  }
};

class DepthTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  int depth_h_ = 0, depth_w_ = 0;
  bool depth_full_res_ = true;
  trt::Memory<float> depth_predict_, output_depth_;
  std::vector<int> pending_widths_;
  std::vector<int> pending_heights_;
  std::vector<size_t> pending_out_offsets_;
  std::vector<AffineMatrix> pending_affines_;
  size_t pending_per_pred_ = 0;
  bool pending_full_res_ = true;

  virtual void set_depth_full_res(bool enable) override { depth_full_res_ = enable; }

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

  virtual bool enqueue_forwards(const std::vector<Image> &images,
                                void *stream = nullptr) override {
    pending_ok_ = false;
    pending_wall_start_ = std::chrono::steady_clock::now();
    int infer_batch_size = 0;
    bool dims_changed = false;
    if (!begin_batch(images, infer_batch_size, dims_changed)) return false;
    if (isdynamic_model_ && dims_changed &&
        !update_dims(trt_->run_dims(output_binding_index_), true)) {
      last_batch_size_ = -1;
      return false;
    }

    int num_image = static_cast<int>(images.size());
    const size_t per_pred = static_cast<size_t>(depth_h_) * depth_w_;
    depth_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_pred);

    const bool run_full_res = config_.depth_host_copy || depth_full_res_;
    pending_out_offsets_.resize(num_image);
    pending_widths_.resize(num_image);
    pending_heights_.resize(num_image);
    size_t total_floats = 0;
    for (int ib = 0; ib < num_image; ++ib) {
      pending_out_offsets_[ib] = total_floats;
      pending_widths_[ib] = images[ib].width;
      pending_heights_[ib] = images[ib].height;
      total_floats += static_cast<size_t>(images[ib].width) * images[ib].height;
    }
    if (run_full_res) {
      output_depth_.gpu(total_floats);
      if (config_.depth_host_copy) {
        output_depth_.cpu(total_floats);
      }
    }

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[output_binding_index_] = depth_predict_.gpu();

    struct DepthPost : PostprocessStage {
      const DepthTask *self;
      const std::vector<Image> *images;
      const std::vector<AffineMatrix> *affines;
      const std::vector<size_t> *out_offsets;
      size_t per_pred, total_floats;
      int num_image;
      bool run_full_res;
      void enqueue(cudaStream_t s) const override {
        if (!run_full_res) return;
        dim3 block(32, 32);
        for (int base = 0; base < num_image; base += kMaxGraphBatch) {
          int chunk = host_min(kMaxGraphBatch, num_image - base);
          BatchDepthArgs args{};
          args.count = chunk;
          int max_w = 1, max_h = 1;
          for (int i = 0; i < chunk; ++i) {
            int ib = base + i;
            args.src_w[i] = (*images)[ib].width;
            args.src_h[i] = (*images)[ib].height;
            args.out_offsets[i] = (*out_offsets)[ib];
            std::memcpy(args.i2d[i], (*affines)[ib].i2d, sizeof(args.i2d[i]));
            if (args.src_w[i] > max_w) max_w = args.src_w[i];
            if (args.src_h[i] > max_h) max_h = args.src_h[i];
          }
          dim3 grid((max_w + 31) / 32, (max_h + 31) / 32, static_cast<unsigned int>(chunk));
          yoloCheckKernel(unletterbox_depth_batch_kernel<<<grid, block, 0, s>>>(
              self->depth_predict_.gpu() + static_cast<size_t>(base) * per_pred, per_pred,
              self->depth_w_, self->depth_h_, self->network_input_width_,
              self->network_input_height_, args, self->output_depth_.gpu()));
        }
        if (self->config_.depth_host_copy) {
          yoloCheckRuntime(cudaMemcpyAsync(self->output_depth_.cpu(), self->output_depth_.gpu(),
                                           total_floats * sizeof(float), cudaMemcpyDeviceToHost,
                                           s));
        }
      }
    };

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    DepthPost post;
    post.self = this;
    post.images = &images;
    post.affines = &pending_affines_;
    post.out_offsets = &pending_out_offsets_;
    post.per_pred = per_pred;
    post.total_floats = total_floats;
    post.num_image = num_image;
    post.run_full_res = run_full_res;

    std::vector<void *> extra_ptrs;
    if (run_full_res) {
      extra_ptrs.push_back(output_depth_.gpu());
      if (config_.depth_host_copy) extra_ptrs.push_back(output_depth_.cpu());
    }
    if (!run_e2e_gpu_stage(images, bindings, pending_affines_, post, extra_ptrs, run_full_res,
                           stream_)) {
      return false;
    }
    pending_num_image_ = num_image;
    pending_per_pred_ = per_pred;
    pending_full_res_ = run_full_res;
    pending_ok_ = true;
    return true;
  }

  virtual std::vector<FrameResult> collect_forwards(void *stream = nullptr) override {
    (void)stream;
    if (!pending_ok_) return {};
    pending_ok_ = false;
    yoloCheckRuntime(cudaEventSynchronize(ev_post_));

    auto cpu_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(pending_num_image_);
    for (int ib = 0; ib < pending_num_image_; ++ib) {
      results[ib].task = TaskType::Depth;
      auto depth = std::make_shared<DepthResult>();
      depth->width = pending_widths_[ib];
      depth->height = pending_heights_[ib];
      depth->gpu_data =
          pending_full_res_ ? (output_depth_.gpu() + pending_out_offsets_[ib]) : nullptr;
      depth->raw_gpu_data = depth_predict_.gpu() + static_cast<size_t>(ib) * pending_per_pred_;
      depth->raw_width = depth_w_;
      depth->raw_height = depth_h_;
      depth->net_width = network_input_width_;
      depth->net_height = network_input_height_;
      std::memcpy(depth->i2d, pending_affines_[ib].i2d, sizeof(depth->i2d));
      if (config_.depth_host_copy) {
        const float *src = output_depth_.cpu() + pending_out_offsets_[ib];
        depth->data.assign(src, src + static_cast<size_t>(depth->width) * depth->height);
      }
      results[ib].depth = std::move(depth);
    }
    float cpu_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_start)
            .count();
    finalize_timing(pending_wall_start_, cpu_ms);
    return results;
  }
};

}  // namespace

// ============================================================================
// 5. Matrix Validator, Factory & Parsers
// ============================================================================

bool preprocess_batch_gpu(const std::vector<Image> &images, int net_w, int net_h,
                          bool output_fp16, void *out_gpu_tensor, void *stream) {
  if (images.empty() || net_w <= 0 || net_h <= 0 || out_gpu_tensor == nullptr) return false;
  std::vector<const uint8_t *> src_gpu_ptrs(images.size(), nullptr);
  std::vector<AffineMatrix> affines(images.size());
  for (size_t i = 0; i < images.size(); ++i) {
    if (images[i].gpu_bgrptr == nullptr || images[i].width <= 0 || images[i].height <= 0) {
      return false;
    }
    src_gpu_ptrs[i] = static_cast<const uint8_t *>(images[i].gpu_bgrptr);
    affines[i].compute(images[i].width, images[i].height, net_w, net_h);
  }
  launch_warp_affine_batch(src_gpu_ptrs, images, affines, out_gpu_tensor, net_w, net_h,
                           output_fp16, static_cast<cudaStream_t>(stream));
  return true;
}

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

// ============================================================================
// 6. GPU Batch JPEG Decoder (nvJPEG) & GPU Multi-Camera Grid Renderer
// ============================================================================

namespace {

static __constant__ uint8_t kTurboLutBGR[256][3] = {
    {59,18,48}, {67,21,50}, {74,24,51}, {81,27,52},
    {88,30,53}, {95,33,54}, {102,36,55}, {109,39,56},
    {115,42,57}, {121,45,58}, {128,47,59}, {134,50,60},
    {139,53,61}, {145,56,62}, {151,59,63}, {156,62,63},
    {162,64,64}, {167,67,65}, {172,70,65}, {177,73,66},
    {181,75,66}, {186,78,67}, {191,81,68}, {195,84,68},
    {199,86,68}, {203,89,69}, {207,92,69}, {211,94,69},
    {214,97,70}, {218,100,70}, {221,102,70}, {224,105,70},
    {227,107,70}, {230,110,71}, {233,113,71}, {235,115,71},
    {238,118,71}, {240,120,71}, {242,123,71}, {244,125,70},
    {246,128,70}, {248,130,70}, {250,133,70}, {251,135,70},
    {252,138,69}, {253,140,69}, {254,143,68}, {254,145,67},
    {255,148,66}, {255,150,65}, {255,153,64}, {254,155,62},
    {254,158,61}, {253,160,59}, {252,163,58}, {251,165,56},
    {250,168,55}, {248,171,53}, {247,173,51}, {245,175,49},
    {244,178,47}, {242,180,46}, {240,183,44}, {238,185,42},
    {235,188,40}, {233,190,39}, {231,192,37}, {228,195,35},
    {226,197,34}, {223,199,32}, {221,201,31}, {218,203,30},
    {216,205,28}, {213,208,27}, {210,210,26}, {208,212,26},
    {205,213,25}, {202,215,24}, {200,217,24}, {197,219,24},
    {194,221,24}, {192,222,24}, {189,224,24}, {187,226,25},
    {185,227,25}, {182,228,26}, {180,230,28}, {178,231,29},
    {175,233,31}, {172,234,32}, {170,235,34}, {167,236,37},
    {164,238,39}, {161,239,42}, {158,240,44}, {155,241,47},
    {152,242,50}, {148,243,53}, {145,244,56}, {142,245,60},
    {138,246,63}, {135,247,67}, {132,248,70}, {128,248,74},
    {125,249,78}, {122,250,82}, {118,250,85}, {115,251,89},
    {111,252,93}, {108,252,97}, {105,253,101}, {102,253,105},
    {98,254,109}, {95,254,113}, {92,254,117}, {89,254,121},
    {86,255,125}, {83,255,128}, {81,255,132}, {78,255,136},
    {75,255,139}, {73,255,143}, {71,255,146}, {68,254,150},
    {66,254,153}, {64,254,156}, {63,253,159}, {61,253,161},
    {60,252,164}, {58,252,167}, {57,251,169}, {56,251,172},
    {55,250,175}, {54,249,177}, {54,248,180}, {53,247,183},
    {53,246,185}, {52,245,188}, {52,244,190}, {52,243,193},
    {52,241,195}, {52,240,198}, {52,239,200}, {52,237,203},
    {52,236,205}, {52,234,208}, {53,233,210}, {53,231,212},
    {53,229,215}, {54,228,217}, {54,226,219}, {55,224,221},
    {55,223,223}, {55,221,225}, {56,219,227}, {56,217,229},
    {57,215,231}, {57,213,233}, {57,211,235}, {58,209,236},
    {58,207,238}, {58,205,239}, {58,203,241}, {58,201,242},
    {58,199,244}, {58,197,245}, {58,195,246}, {58,193,247},
    {57,190,248}, {57,188,249}, {57,186,250}, {56,184,251},
    {55,182,251}, {54,179,252}, {54,177,252}, {53,174,253},
    {52,172,253}, {51,169,254}, {50,167,254}, {49,164,254},
    {48,161,254}, {47,158,254}, {45,155,254}, {44,153,254},
    {43,150,254}, {42,147,254}, {41,144,254}, {39,141,253},
    {38,138,253}, {37,135,252}, {35,132,252}, {34,129,251},
    {33,126,251}, {31,123,250}, {30,120,249}, {29,117,249},
    {28,114,248}, {26,111,247}, {25,108,246}, {24,105,245},
    {23,102,244}, {21,99,243}, {20,96,242}, {19,93,241},
    {18,91,240}, {17,88,239}, {16,85,237}, {15,83,236},
    {14,80,235}, {13,78,234}, {12,75,232}, {12,73,231},
    {11,71,229}, {10,69,228}, {10,67,226}, {9,65,225},
    {8,63,223}, {8,61,221}, {7,59,220}, {7,57,218},
    {6,55,216}, {6,53,214}, {5,51,212}, {5,49,210},
    {5,47,208}, {4,45,206}, {4,43,204}, {4,42,202},
    {3,40,200}, {3,38,197}, {3,37,195}, {2,35,193},
    {2,33,190}, {2,32,188}, {2,30,185}, {2,29,183},
    {1,27,180}, {1,26,178}, {1,24,175}, {1,23,172},
    {1,22,169}, {1,20,167}, {1,19,164}, {1,18,161},
    {1,16,158}, {1,15,155}, {1,14,152}, {1,13,149},
    {1,11,146}, {1,10,142}, {2,9,139}, {2,8,136},
    {2,7,133}, {2,6,129}, {2,5,126}, {3,4,122}};

struct GpuMaskDesc {
  int tile_x1, tile_y1, tile_x2, tile_y2;
  float tile_x1_f, tile_y1_f, inv_roi_w_f, inv_roi_h_f;
  int mask_w, mask_h;
  size_t byte_offset;
  uint8_t b, g, r, threshold_u8;
  int alpha_u8;
};

__device__ __forceinline__ int float_to_ordered_int(float f) {
  int bits = __float_as_int(f);
  return (bits >= 0) ? bits : (bits ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
  int bits = (i >= 0) ? i : (i ^ 0x7fffffff);
  return __int_as_float(bits);
}

static __global__ void downsample_bgr_to_grid_kernel(const uint8_t *src_bgr, int src_w, int src_h,
                                                     uint8_t *grid_bgr, int grid_w, int dst_x0,
                                                     int dst_y0, int tile_w, int tile_h) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x;
  int ty = blockIdx.y * blockDim.y + threadIdx.y;
  if (tx >= tile_w || ty >= tile_h) return;

  uint8_t *dst = grid_bgr + (static_cast<size_t>(dst_y0 + ty) * grid_w + (dst_x0 + tx)) * 3;
  const float scale_x = static_cast<float>(src_w) / static_cast<float>(tile_w);
  const float scale_y = static_cast<float>(src_h) / static_cast<float>(tile_h);

  if (src_w > tile_w && src_h > tile_h) {
    int x0 = max(0, static_cast<int>(floorf(tx * scale_x)));
    int x1 = min(src_w, max(x0 + 1, static_cast<int>(ceilf((tx + 1) * scale_x))));
    int y0 = max(0, static_cast<int>(floorf(ty * scale_y)));
    int y1 = min(src_h, max(y0 + 1, static_cast<int>(ceilf((ty + 1) * scale_y))));
    int step_x = max(1, (x1 - x0) / 8);
    int step_y = max(1, (y1 - y0) / 8);
    int sum_b = 0, sum_g = 0, sum_r = 0, cnt = 0;
    for (int sy = y0; sy < y1; sy += step_y) {
      const uint8_t *row = src_bgr + static_cast<size_t>(sy) * src_w * 3;
      for (int sx = x0; sx < x1; sx += step_x) {
        const uint8_t *p = row + sx * 3;
        sum_b += p[0];
        sum_g += p[1];
        sum_r += p[2];
        ++cnt;
      }
    }
    int half = cnt >> 1;
    dst[0] = static_cast<uint8_t>((sum_b + half) / cnt);
    dst[1] = static_cast<uint8_t>((sum_g + half) / cnt);
    dst[2] = static_cast<uint8_t>((sum_r + half) / cnt);
  } else {
    float sx = fminf(fmaxf((tx + 0.5f) * scale_x - 0.5f, 0.0f), static_cast<float>(src_w - 1));
    float sy = fminf(fmaxf((ty + 0.5f) * scale_y - 0.5f, 0.0f), static_cast<float>(src_h - 1));
    int x0 = static_cast<int>(floorf(sx));
    int y0 = static_cast<int>(floorf(sy));
    int x1 = min(x0 + 1, src_w - 1);
    int y1 = min(y0 + 1, src_h - 1);
    float lx = sx - x0, ly = sy - y0;
    float w00 = (1.0f - lx) * (1.0f - ly);
    float w01 = lx * (1.0f - ly);
    float w10 = (1.0f - lx) * ly;
    float w11 = lx * ly;
    const uint8_t *p00 = src_bgr + (static_cast<size_t>(y0) * src_w + x0) * 3;
    const uint8_t *p01 = src_bgr + (static_cast<size_t>(y0) * src_w + x1) * 3;
    const uint8_t *p10 = src_bgr + (static_cast<size_t>(y1) * src_w + x0) * 3;
    const uint8_t *p11 = src_bgr + (static_cast<size_t>(y1) * src_w + x1) * 3;
    for (int ch = 0; ch < 3; ++ch) {
      float v = w00 * p00[ch] + w01 * p01[ch] + w10 * p10[ch] + w11 * p11[ch];
      dst[ch] = static_cast<uint8_t>(min(255, max(0, static_cast<int>(v + 0.5f))));
    }
  }
}

static __global__ void blend_grid_masks_kernel(uint8_t *grid_bgr, int grid_cols, int grid_w,
                                               int tile_w, int tile_h, const int *cam_offsets,
                                               const GpuMaskDesc *descs,
                                               const uint8_t *mask_bytes) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x;
  int ty = blockIdx.y * blockDim.y + threadIdx.y;
  int cam = blockIdx.z;
  if (tx >= tile_w || ty >= tile_h) return;

  int start = cam_offsets[cam];
  int end = cam_offsets[cam + 1];
  if (start >= end) return;

  int dst_x = (cam % grid_cols) * tile_w + tx;
  int dst_y = (cam / grid_cols) * tile_h + ty;
  uint8_t *dst = grid_bgr + (static_cast<size_t>(dst_y) * grid_w + dst_x) * 3;

  bool touched = false;
  int b = 0, g = 0, r = 0;

  for (int i = start; i < end; ++i) {
    const GpuMaskDesc m = descs[i];
    if (tx < m.tile_x1 || tx >= m.tile_x2 || ty < m.tile_y1 || ty >= m.tile_y2) continue;

    float u = ((tx + 0.5f - m.tile_x1_f) * m.inv_roi_w_f) * m.mask_w - 0.5f;
    float v = ((ty + 0.5f - m.tile_y1_f) * m.inv_roi_h_f) * m.mask_h - 0.5f;
    u = fminf(fmaxf(u, 0.0f), static_cast<float>(m.mask_w - 1));
    v = fminf(fmaxf(v, 0.0f), static_cast<float>(m.mask_h - 1));
    int x0 = static_cast<int>(floorf(u));
    int y0 = static_cast<int>(floorf(v));
    int x1 = min(x0 + 1, m.mask_w - 1);
    int y1 = min(y0 + 1, m.mask_h - 1);
    float lx = u - x0, ly = v - y0;

    const uint8_t *mp = mask_bytes + m.byte_offset;
    float m00 = mp[y0 * m.mask_w + x0];
    float m01 = mp[y0 * m.mask_w + x1];
    float m10 = mp[y1 * m.mask_w + x0];
    float m11 = mp[y1 * m.mask_w + x1];
    float prob = (1.0f - ly) * ((1.0f - lx) * m00 + lx * m01) +
                 ly * ((1.0f - lx) * m10 + lx * m11);
    if (prob < static_cast<float>(m.threshold_u8)) continue;

    if (!touched) {
      b = dst[0];
      g = dst[1];
      r = dst[2];
      touched = true;
    }
    int ia = 256 - m.alpha_u8;
    b = (b * ia + static_cast<int>(m.b) * m.alpha_u8) >> 8;
    g = (g * ia + static_cast<int>(m.g) * m.alpha_u8) >> 8;
    r = (r * ia + static_cast<int>(m.r) * m.alpha_u8) >> 8;
  }

  if (touched) {
    dst[0] = static_cast<uint8_t>(b);
    dst[1] = static_cast<uint8_t>(g);
    dst[2] = static_cast<uint8_t>(r);
  }
}

static __global__ void downsample_depth_and_minmax_kernel(const float *src_depth, int src_w,
                                                          int src_h, float *dst_tile, int tile_w,
                                                          int tile_h, int *d_min_int,
                                                          int *d_max_int) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x;
  int ty = blockIdx.y * blockDim.y + threadIdx.y;
  int tid = threadIdx.y * blockDim.x + threadIdx.x;

  __shared__ float smin[256];
  __shared__ float smax[256];

  float local_min = 3.402823466e+38f;
  float local_max = -3.402823466e+38f;

  if (tx < tile_w && ty < tile_h) {
    const float scale_x = static_cast<float>(src_w) / static_cast<float>(tile_w);
    const float scale_y = static_cast<float>(src_h) / static_cast<float>(tile_h);
    float val = 0.0f;
    bool valid = false;

    if (src_w > tile_w && src_h > tile_h) {
      int x0 = max(0, static_cast<int>(floorf(tx * scale_x)));
      int x1 = min(src_w, max(x0 + 1, static_cast<int>(ceilf((tx + 1) * scale_x))));
      int y0 = max(0, static_cast<int>(floorf(ty * scale_y)));
      int y1 = min(src_h, max(y0 + 1, static_cast<int>(ceilf((ty + 1) * scale_y))));
      int step_x = max(1, (x1 - x0) / 8);
      int step_y = max(1, (y1 - y0) / 8);
      float sum = 0.0f;
      int cnt = 0;
      for (int sy = y0; sy < y1; sy += step_y) {
        const float *row = src_depth + static_cast<size_t>(sy) * src_w;
        for (int sx = x0; sx < x1; sx += step_x) {
          float v = row[sx];
          if (isfinite(v)) {
            sum += v;
            ++cnt;
          }
        }
      }
      if (cnt > 0) {
        val = sum / static_cast<float>(cnt);
        valid = true;
      }
    } else {
      float sx = fminf(fmaxf((tx + 0.5f) * scale_x - 0.5f, 0.0f), static_cast<float>(src_w - 1));
      float sy = fminf(fmaxf((ty + 0.5f) * scale_y - 0.5f, 0.0f), static_cast<float>(src_h - 1));
      int x0 = static_cast<int>(floorf(sx));
      int y0 = static_cast<int>(floorf(sy));
      int x1 = min(x0 + 1, src_w - 1);
      int y1 = min(y0 + 1, src_h - 1);
      float lx = sx - x0, ly = sy - y0;
      float v00 = src_depth[static_cast<size_t>(y0) * src_w + x0];
      float v01 = src_depth[static_cast<size_t>(y0) * src_w + x1];
      float v10 = src_depth[static_cast<size_t>(y1) * src_w + x0];
      float v11 = src_depth[static_cast<size_t>(y1) * src_w + x1];
      val = (1.0f - ly) * ((1.0f - lx) * v00 + lx * v01) +
            ly * ((1.0f - lx) * v10 + lx * v11);
      valid = isfinite(val);
    }

    dst_tile[ty * tile_w + tx] = val;
    if (valid) {
      local_min = val;
      local_max = val;
    }
  }

  smin[tid] = local_min;
  smax[tid] = local_max;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smin[tid] = fminf(smin[tid], smin[tid + stride]);
      smax[tid] = fmaxf(smax[tid], smax[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0 && smin[0] <= smax[0]) {
    atomicMin(d_min_int, float_to_ordered_int(smin[0]));
    atomicMax(d_max_int, float_to_ordered_int(smax[0]));
  }
}

struct RawDepthGridBatchArgs {
  const float *raw_ptrs[kMaxGraphBatch];
  int raw_w[kMaxGraphBatch];
  int raw_h[kMaxGraphBatch];
  int net_w[kMaxGraphBatch];
  int net_h[kMaxGraphBatch];
  int src_w[kMaxGraphBatch];
  int src_h[kMaxGraphBatch];
  float i2d[kMaxGraphBatch][6];
  int count;
};

// Direct unletterbox + downsample + Min/Max reduction directly from model-resolution depth
// prediction [raw_h, raw_w] -> compact [tile_h, tile_w], skipping the 34.5 MB full-res upsample.
static __global__ void downsample_raw_depth_and_minmax_kernel(RawDepthGridBatchArgs args,
                                                              float *dst_tiles, size_t tile_pixels,
                                                              int tile_w, int tile_h,
                                                              int *d_min_arr, int *d_max_arr) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x;
  int ty = blockIdx.y * blockDim.y + threadIdx.y;
  int cam = blockIdx.z;
  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  if (cam >= args.count) return;

  const float *raw_depth = args.raw_ptrs[cam];
  const int raw_w = args.raw_w[cam];
  const int raw_h = args.raw_h[cam];
  const int net_w = args.net_w[cam];
  const int net_h = args.net_h[cam];
  const int src_w = args.src_w[cam];
  const int src_h = args.src_h[cam];
  if (!raw_depth || raw_w <= 0 || raw_h <= 0 || net_w <= 0 || net_h <= 0 || src_w <= 0 ||
      src_h <= 0) {
    return;
  }

  __shared__ float smin[256];
  __shared__ float smax[256];

  float local_min = 3.402823466e+38f;
  float local_max = -3.402823466e+38f;

  if (tx < tile_w && ty < tile_h) {
    const float *i2d = args.i2d[cam];
    const float rx_scale = static_cast<float>(raw_w) / static_cast<float>(net_w);
    const float ry_scale = static_cast<float>(raw_h) / static_cast<float>(net_h);
    const float sx_src = static_cast<float>(src_w) / static_cast<float>(tile_w);
    const float sy_src = static_cast<float>(src_h) / static_cast<float>(tile_h);

    const float ox0 = tx * sx_src;
    const float ox1 = (tx + 1) * sx_src;
    const float oy0 = ty * sy_src;
    const float oy1 = (ty + 1) * sy_src;

    const float dx0f = (i2d[0] * ox0 + i2d[1] * oy0 + i2d[2]) * rx_scale;
    const float dx1f = (i2d[0] * ox1 + i2d[1] * oy1 + i2d[2]) * rx_scale;
    const float dy0f = (i2d[3] * ox0 + i2d[4] * oy0 + i2d[5]) * ry_scale;
    const float dy1f = (i2d[3] * ox1 + i2d[4] * oy1 + i2d[5]) * ry_scale;

    float val = 0.0f;
    bool valid = false;
    if ((dx1f - dx0f) > 1.25f && (dy1f - dy0f) > 1.25f) {
      int x0 = max(0, min(raw_w - 1, static_cast<int>(floorf(dx0f))));
      int x1 = min(raw_w, max(x0 + 1, static_cast<int>(ceilf(dx1f))));
      int y0 = max(0, min(raw_h - 1, static_cast<int>(floorf(dy0f))));
      int y1 = min(raw_h, max(y0 + 1, static_cast<int>(ceilf(dy1f))));
      int step_x = max(1, (x1 - x0) / 8);
      int step_y = max(1, (y1 - y0) / 8);
      float sum = 0.0f;
      int cnt = 0;
      for (int sy = y0; sy < y1; sy += step_y) {
        const float *row = raw_depth + static_cast<size_t>(sy) * raw_w;
        for (int sx = x0; sx < x1; sx += step_x) {
          float v = row[sx];
          if (isfinite(v)) {
            sum += v;
            ++cnt;
          }
        }
      }
      if (cnt > 0) {
        val = sum / static_cast<float>(cnt);
        valid = true;
      }
    } else {
      float ox = (tx + 0.5f) * sx_src - 0.5f;
      float oy = (ty + 0.5f) * sy_src - 0.5f;
      float net_x = i2d[0] * ox + i2d[1] * oy + i2d[2];
      float net_y = i2d[3] * ox + i2d[4] * oy + i2d[5];
      float dep_x = fminf(fmaxf((net_x + 0.5f) * rx_scale - 0.5f, 0.0f), raw_w - 1.0f);
      float dep_y = fminf(fmaxf((net_y + 0.5f) * ry_scale - 0.5f, 0.0f), raw_h - 1.0f);
      int x0 = static_cast<int>(floorf(dep_x));
      int y0 = static_cast<int>(floorf(dep_y));
      int x1 = min(x0 + 1, raw_w - 1);
      int y1 = min(y0 + 1, raw_h - 1);
      float lx = dep_x - x0, ly = dep_y - y0;
      float v00 = raw_depth[static_cast<size_t>(y0) * raw_w + x0];
      float v01 = raw_depth[static_cast<size_t>(y0) * raw_w + x1];
      float v10 = raw_depth[static_cast<size_t>(y1) * raw_w + x0];
      float v11 = raw_depth[static_cast<size_t>(y1) * raw_w + x1];
      val = (1.0f - ly) * ((1.0f - lx) * v00 + lx * v01) +
            ly * ((1.0f - lx) * v10 + lx * v11);
      valid = isfinite(val);
    }

    dst_tiles[static_cast<size_t>(cam) * tile_pixels + ty * tile_w + tx] = val;
    if (valid) {
      local_min = val;
      local_max = val;
    }
  }

  smin[tid] = local_min;
  smax[tid] = local_max;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      smin[tid] = fminf(smin[tid], smin[tid + stride]);
      smax[tid] = fmaxf(smax[tid], smax[tid + stride]);
    }
    __syncthreads();
  }

  if (tid == 0 && smin[0] <= smax[0]) {
    atomicMin(d_min_arr + cam, float_to_ordered_int(smin[0]));
    atomicMax(d_max_arr + cam, float_to_ordered_int(smax[0]));
  }
}

static __global__ void depth_tiles_to_turbo_grid_kernel(const float *depth_tiles,
                                                        const int *d_min_int, const int *d_max_int,
                                                        const uint8_t *valid_mask, float fixed_min,
                                                        float fixed_max, uint8_t *grid_bgr,
                                                        int grid_cols, int grid_w, int tile_w,
                                                        int tile_h) {
  int tx = blockIdx.x * blockDim.x + threadIdx.x;
  int ty = blockIdx.y * blockDim.y + threadIdx.y;
  int cam = blockIdx.z;
  if (tx >= tile_w || ty >= tile_h || !valid_mask[cam]) return;

  float dmin = fixed_min;
  float dmax = fixed_max;
  if (!(dmax > dmin)) {
    int imin = d_min_int[cam];
    int imax = d_max_int[cam];
    if (imin == INT_MAX || imax == INT_MIN) {
      dmin = 0.0f;
      dmax = 1.0f;
    } else {
      dmin = ordered_int_to_float(imin);
      dmax = ordered_int_to_float(imax);
      if (!(dmax > dmin) || !isfinite(dmin) || !isfinite(dmax)) {
        dmin = 0.0f;
        dmax = 1.0f;
      }
    }
  }

  float val = depth_tiles[static_cast<size_t>(cam) * tile_w * tile_h + ty * tile_w + tx];
  float scaled = isfinite(val) ? ((val - dmin) * (255.0f / (dmax - dmin))) : 0.0f;
  int idx = max(0, min(255, static_cast<int>(rintf(scaled))));

  int dst_x = (cam % grid_cols) * tile_w + tx;
  int dst_y = (cam / grid_cols) * tile_h + ty;
  uint8_t *dst = grid_bgr + (static_cast<size_t>(dst_y) * grid_w + dst_x) * 3;
  dst[0] = kTurboLutBGR[idx][0];
  dst[1] = kTurboLutBGR[idx][1];
  dst[2] = kTurboLutBGR[idx][2];
}

class GpuJpegDecoderImpl : public IGpuJpegDecoder {
 public:
  struct JpegLane {
    nvjpegHandle_t handle = nullptr;
    nvjpegJpegState_t state = nullptr;
    cudaStream_t stream = nullptr;
    std::vector<std::unique_ptr<trt::Memory<uint8_t>>> bufs;
  };

  GpuJpegDecoderImpl(int max_batch, int num_buffers) {
    const int n_lanes = max_batch > 0 ? max_batch : 6;
    num_buffers_ = num_buffers > 0 ? num_buffers : 1;
    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    lanes_.resize(n_lanes);
    for (int i = 0; i < n_lanes; ++i) {
      auto &lane = lanes_[i];
      if (nvjpegCreateSimple(&lane.handle) != NVJPEG_STATUS_SUCCESS) {
        cleanup();
        return;
      }
      if (nvjpegJpegStateCreate(lane.handle, &lane.state) != NVJPEG_STATUS_SUCCESS) {
        cleanup();
        return;
      }
      if (cudaStreamCreateWithPriority(&lane.stream, cudaStreamNonBlocking, greatest_prio) !=
          cudaSuccess) {
        cleanup();
        return;
      }
      lane.bufs.reserve(num_buffers_);
      for (int b = 0; b < num_buffers_; ++b) {
        lane.bufs.push_back(std::make_unique<trt::Memory<uint8_t>>());
      }
    }
    valid_ = true;
  }

  ~GpuJpegDecoderImpl() override { cleanup(); }

  bool is_valid() const { return valid_; }

  int num_buffers() const override { return num_buffers_; }

  bool decode_camera(int buf_idx, int cam_idx, const uint8_t *bitstream, size_t length,
                     DecodedGpuImage &out_image) override {
    if (!valid_ || buf_idx < 0 || buf_idx >= num_buffers_ || cam_idx < 0 ||
        cam_idx >= static_cast<int>(lanes_.size())) {
      return false;
    }
    if (!bitstream || length < 2 || bitstream[0] != 0xFF || bitstream[1] != 0xD8) {
      return false;
    }

    auto &lane = lanes_[cam_idx];
    int n_comp = 0;
    nvjpegChromaSubsampling_t css = NVJPEG_CSS_UNKNOWN;
    int widths[NVJPEG_MAX_COMPONENT] = {0};
    int heights[NVJPEG_MAX_COMPONENT] = {0};
    if (nvjpegGetImageInfo(lane.handle, bitstream, length, &n_comp, &css, widths, heights) !=
        NVJPEG_STATUS_SUCCESS) {
      return false;
    }
    if (n_comp < 1 || widths[0] <= 0 || heights[0] <= 0 || css == NVJPEG_CSS_UNKNOWN) {
      return false;
    }

    const int w = widths[0];
    const int h = heights[0];
    const size_t nbytes = static_cast<size_t>(w) * h * 3;
    uint8_t *gpu_ptr = lane.bufs[buf_idx]->gpu(nbytes);

    nvjpegImage_t nv_out;
    std::memset(&nv_out, 0, sizeof(nvjpegImage_t));
    nv_out.channel[0] = gpu_ptr;
    nv_out.pitch[0] = static_cast<size_t>(w) * 3;

    if (nvjpegDecode(lane.handle, lane.state, bitstream, length, NVJPEG_OUTPUT_BGRI, &nv_out,
                     lane.stream) != NVJPEG_STATUS_SUCCESS) {
      return false;
    }
    if (cudaStreamSynchronize(lane.stream) != cudaSuccess) {
      return false;
    }

    out_image.gpu_bgr = gpu_ptr;
    out_image.width = w;
    out_image.height = h;
    return true;
  }

  bool decode_batch(const std::vector<const uint8_t *> &bitstreams,
                    const std::vector<size_t> &lengths, std::vector<DecodedGpuImage> &out_images,
                    void *stream = nullptr) override {
    (void)stream;
    if (!valid_ || bitstreams.empty() || bitstreams.size() != lengths.size()) return false;
    const int batch_size = static_cast<int>(bitstreams.size());
    if (batch_size > static_cast<int>(lanes_.size())) return false;

    out_images.resize(batch_size);
    for (int i = 0; i < batch_size; ++i) {
      if (!decode_camera(0, i, bitstreams[i], lengths[i], out_images[i])) return false;
    }
    return true;
  }

 private:
  void cleanup() {
    for (auto &lane : lanes_) {
      lane.bufs.clear();
      if (lane.stream != nullptr) {
        cudaStreamDestroy(lane.stream);
        lane.stream = nullptr;
      }
      if (lane.state != nullptr) {
        nvjpegJpegStateDestroy(lane.state);
        lane.state = nullptr;
      }
      if (lane.handle != nullptr) {
        nvjpegDestroy(lane.handle);
        lane.handle = nullptr;
      }
    }
    lanes_.clear();
    valid_ = false;
  }

  std::vector<JpegLane> lanes_;
  int num_buffers_ = 1;
  bool valid_ = false;
};

class GpuGridRendererImpl : public IGpuGridRenderer {
 public:
  static constexpr int kNumGridSlots = 3;

  struct GridSlot {
    trt::Memory<uint8_t> bgr_grid_buf;
    trt::Memory<uint8_t> depth_grid_buf;
    trt::Memory<float> depth_tiles_buf;
    trt::Memory<int> depth_minmax_buf;
    trt::Memory<uint8_t> depth_valid_buf;
    trt::Memory<int> cam_offsets_buf;
    trt::Memory<GpuMaskDesc> mask_descs_buf;
    trt::Memory<uint8_t> mask_bytes_buf;
    cudaEvent_t done_event = nullptr;
  };

  GpuGridRendererImpl() {
    for (int i = 0; i < kNumGridSlots; ++i) {
      yoloCheckRuntime(cudaEventCreateWithFlags(
          &slots_[i].done_event, cudaEventBlockingSync | cudaEventDisableTiming));
    }
  }

  virtual ~GpuGridRendererImpl() {
    for (int i = 0; i < kNumGridSlots; ++i) {
      if (slots_[i].done_event != nullptr) {
        cudaEventDestroy(slots_[i].done_event);
        slots_[i].done_event = nullptr;
      }
    }
  }

  int num_grid_slots() const override { return kNumGridSlots; }

  bool enqueue_bgr_grid(int slot_idx, const std::vector<Image> &gpu_images,
                        const std::vector<GridMaskOverlay> &masks, int grid_cols, int grid_rows,
                        int tile_w, int tile_h, void *stream = nullptr) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots || grid_cols <= 0 || grid_rows <= 0 ||
        tile_w <= 0 || tile_h <= 0) {
      return false;
    }
    GridSlot &slot = slots_[slot_idx];
    const int max_slots = grid_cols * grid_rows;
    const int num_cams =
        static_cast<int>(gpu_images.size()) < max_slots ? static_cast<int>(gpu_images.size()) : max_slots;
    const int grid_w = grid_cols * tile_w;
    const int grid_h = grid_rows * tile_h;
    const size_t grid_bytes = static_cast<size_t>(grid_w) * grid_h * 3;
    cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    uint8_t *d_grid = slot.bgr_grid_buf.gpu(grid_bytes);
    uint8_t *h_pinned = slot.bgr_grid_buf.cpu(grid_bytes);
    yoloCheckRuntime(cudaMemsetAsync(d_grid, 24, grid_bytes, cuda_stream));

    dim3 block(16, 16);
    dim3 tile_grid((tile_w + 15) / 16, (tile_h + 15) / 16);
    for (int c = 0; c < num_cams; ++c) {
      const auto &im = gpu_images[c];
      if (!im.gpu_bgrptr || im.width <= 0 || im.height <= 0) continue;
      int dst_x0 = (c % grid_cols) * tile_w;
      int dst_y0 = (c / grid_cols) * tile_h;
      yoloCheckKernel(downsample_bgr_to_grid_kernel<<<tile_grid, block, 0, cuda_stream>>>(
          static_cast<const uint8_t *>(im.gpu_bgrptr), im.width, im.height, d_grid, grid_w, dst_x0,
          dst_y0, tile_w, tile_h));
    }

    if (!masks.empty()) {
      std::vector<int> cam_counts(max_slots, 0);
      size_t total_mask_bytes = 0;
      int valid_masks = 0;
      for (size_t i = 0; i < masks.size(); ++i) {
        const auto &m = masks[i];
        if (m.cam_index < 0 || m.cam_index >= max_slots || !m.mask_data || m.mask_w <= 0 ||
            m.mask_h <= 0 || m.src_w <= 0 || m.src_h <= 0 || m.roi_r <= m.roi_l ||
            m.roi_b <= m.roi_t) {
          continue;
        }
        ++cam_counts[m.cam_index];
        ++valid_masks;
        total_mask_bytes += static_cast<size_t>(m.mask_w) * m.mask_h;
      }

      if (valid_masks > 0 && total_mask_bytes > 0) {
        int *h_offsets = slot.cam_offsets_buf.cpu(static_cast<size_t>(max_slots + 1));
        int *d_offsets = slot.cam_offsets_buf.gpu(static_cast<size_t>(max_slots + 1));
        std::vector<int> cam_cursor(max_slots, 0);
        int running = 0;
        for (int c = 0; c < max_slots; ++c) {
          h_offsets[c] = running;
          cam_cursor[c] = running;
          running += cam_counts[c];
        }
        h_offsets[max_slots] = running;

        GpuMaskDesc *h_descs = slot.mask_descs_buf.cpu(static_cast<size_t>(valid_masks));
        GpuMaskDesc *d_descs = slot.mask_descs_buf.gpu(static_cast<size_t>(valid_masks));
        uint8_t *h_mbytes = slot.mask_bytes_buf.cpu(total_mask_bytes);
        uint8_t *d_mbytes = slot.mask_bytes_buf.gpu(total_mask_bytes);

        size_t byte_cursor = 0;
        for (size_t i = 0; i < masks.size(); ++i) {
          const auto &m = masks[i];
          if (m.cam_index < 0 || m.cam_index >= max_slots || !m.mask_data || m.mask_w <= 0 ||
              m.mask_h <= 0 || m.src_w <= 0 || m.src_h <= 0 || m.roi_r <= m.roi_l ||
              m.roi_b <= m.roi_t) {
            continue;
          }
          float sx = static_cast<float>(tile_w) / static_cast<float>(m.src_w);
          float sy = static_cast<float>(tile_h) / static_cast<float>(m.src_h);
          float x1f = m.roi_l * sx;
          float y1f = m.roi_t * sy;
          float x2f = m.roi_r * sx;
          float y2f = m.roi_b * sy;
          float roi_wf = x2f - x1f;
          float roi_hf = y2f - y1f;

          int slot_i = cam_cursor[m.cam_index]++;
          GpuMaskDesc &desc = h_descs[slot_i];
          int ix1 = static_cast<int>(floorf(x1f));
          int iy1 = static_cast<int>(floorf(y1f));
          int ix2 = static_cast<int>(ceilf(x2f));
          int iy2 = static_cast<int>(ceilf(y2f));
          desc.tile_x1 = ix1 < 0 ? 0 : (ix1 > tile_w ? tile_w : ix1);
          desc.tile_y1 = iy1 < 0 ? 0 : (iy1 > tile_h ? tile_h : iy1);
          desc.tile_x2 = ix2 < 0 ? 0 : (ix2 > tile_w ? tile_w : ix2);
          desc.tile_y2 = iy2 < 0 ? 0 : (iy2 > tile_h ? tile_h : iy2);
          desc.tile_x1_f = x1f;
          desc.tile_y1_f = y1f;
          desc.inv_roi_w_f = roi_wf > 1e-6f ? (1.0f / roi_wf) : 0.0f;
          desc.inv_roi_h_f = roi_hf > 1e-6f ? (1.0f / roi_hf) : 0.0f;
          desc.mask_w = m.mask_w;
          desc.mask_h = m.mask_h;
          desc.byte_offset = byte_cursor;
          desc.b = m.b;
          desc.g = m.g;
          desc.r = m.r;
          desc.threshold_u8 = m.threshold_u8;
          desc.alpha_u8 = static_cast<int>(m.alpha_u8);

          size_t mlen = static_cast<size_t>(m.mask_w) * m.mask_h;
          std::memcpy(h_mbytes + byte_cursor, m.mask_data, mlen);
          byte_cursor += mlen;
        }

        yoloCheckRuntime(cudaMemcpyAsync(d_offsets, h_offsets,
                                         static_cast<size_t>(max_slots + 1) * sizeof(int),
                                         cudaMemcpyHostToDevice, cuda_stream));
        yoloCheckRuntime(cudaMemcpyAsync(d_descs, h_descs,
                                         static_cast<size_t>(valid_masks) * sizeof(GpuMaskDesc),
                                         cudaMemcpyHostToDevice, cuda_stream));
        yoloCheckRuntime(cudaMemcpyAsync(d_mbytes, h_mbytes, total_mask_bytes,
                                         cudaMemcpyHostToDevice, cuda_stream));

        dim3 mask_grid((tile_w + 15) / 16, (tile_h + 15) / 16, max_slots);
        yoloCheckKernel(blend_grid_masks_kernel<<<mask_grid, block, 0, cuda_stream>>>(
            d_grid, grid_cols, grid_w, tile_w, tile_h, d_offsets, d_descs, d_mbytes));
      }
    }

    yoloCheckRuntime(
        cudaMemcpyAsync(h_pinned, d_grid, grid_bytes, cudaMemcpyDeviceToHost, cuda_stream));
    return true;
  }

  bool enqueue_depth_grid(int slot_idx, const std::vector<const float *> &gpu_depths,
                          const std::vector<int> &src_widths, const std::vector<int> &src_heights,
                          float depth_min, float depth_max, int grid_cols, int grid_rows,
                          int tile_w, int tile_h, void *stream = nullptr) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots || grid_cols <= 0 || grid_rows <= 0 ||
        tile_w <= 0 || tile_h <= 0) {
      return false;
    }
    if (gpu_depths.size() != src_widths.size() || gpu_depths.size() != src_heights.size()) {
      return false;
    }
    GridSlot &slot = slots_[slot_idx];
    const int max_slots = grid_cols * grid_rows;
    const int num_cams =
        static_cast<int>(gpu_depths.size()) < max_slots ? static_cast<int>(gpu_depths.size()) : max_slots;
    const int grid_w = grid_cols * tile_w;
    const int grid_h = grid_rows * tile_h;
    const size_t grid_bytes = static_cast<size_t>(grid_w) * grid_h * 3;
    const size_t tile_pixels = static_cast<size_t>(tile_w) * tile_h;
    cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    float *d_tiles = slot.depth_tiles_buf.gpu(static_cast<size_t>(max_slots) * tile_pixels);
    int *h_mm = slot.depth_minmax_buf.cpu(static_cast<size_t>(max_slots) * 2);
    int *d_mm = slot.depth_minmax_buf.gpu(static_cast<size_t>(max_slots) * 2);
    uint8_t *h_valid = slot.depth_valid_buf.cpu(static_cast<size_t>(max_slots));
    uint8_t *d_valid = slot.depth_valid_buf.gpu(static_cast<size_t>(max_slots));
    uint8_t *d_grid = slot.depth_grid_buf.gpu(grid_bytes);
    uint8_t *h_pinned = slot.depth_grid_buf.cpu(grid_bytes);

    for (int c = 0; c < max_slots; ++c) {
      h_mm[c] = INT_MAX;
      h_mm[max_slots + c] = INT_MIN;
      h_valid[c] = (c < num_cams && gpu_depths[c] != nullptr && src_widths[c] > 0 &&
                    src_heights[c] > 0)
                       ? 1
                       : 0;
    }
    yoloCheckRuntime(cudaMemcpyAsync(d_mm, h_mm, static_cast<size_t>(max_slots) * 2 * sizeof(int),
                                     cudaMemcpyHostToDevice, cuda_stream));
    yoloCheckRuntime(cudaMemcpyAsync(d_valid, h_valid, static_cast<size_t>(max_slots),
                                     cudaMemcpyHostToDevice, cuda_stream));
    yoloCheckRuntime(cudaMemsetAsync(d_grid, 24, grid_bytes, cuda_stream));

    dim3 block(16, 16);
    dim3 tile_grid((tile_w + 15) / 16, (tile_h + 15) / 16);
    for (int c = 0; c < num_cams; ++c) {
      if (!h_valid[c]) continue;
      yoloCheckKernel(downsample_depth_and_minmax_kernel<<<tile_grid, block, 0, cuda_stream>>>(
          gpu_depths[c], src_widths[c], src_heights[c], d_tiles + static_cast<size_t>(c) * tile_pixels,
          tile_w, tile_h, d_mm + c, d_mm + max_slots + c));
    }

    dim3 color_grid((tile_w + 15) / 16, (tile_h + 15) / 16, max_slots);
    yoloCheckKernel(depth_tiles_to_turbo_grid_kernel<<<color_grid, block, 0, cuda_stream>>>(
        d_tiles, d_mm, d_mm + max_slots, d_valid, depth_min, depth_max, d_grid, grid_cols, grid_w,
        tile_w, tile_h));

    yoloCheckRuntime(
        cudaMemcpyAsync(h_pinned, d_grid, grid_bytes, cudaMemcpyDeviceToHost, cuda_stream));
    return true;
  }

  bool enqueue_depth_grid_raw(int slot_idx, const std::vector<RawDepthGridInput> &raw_depths,
                              float depth_min, float depth_max, int grid_cols, int grid_rows,
                              int tile_w, int tile_h, void *stream = nullptr) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots || grid_cols <= 0 || grid_rows <= 0 ||
        tile_w <= 0 || tile_h <= 0) {
      return false;
    }
    GridSlot &slot = slots_[slot_idx];
    const int max_slots = grid_cols * grid_rows;
    const int num_cams =
        static_cast<int>(raw_depths.size()) < max_slots ? static_cast<int>(raw_depths.size()) : max_slots;
    const int grid_w = grid_cols * tile_w;
    const int grid_h = grid_rows * tile_h;
    const size_t grid_bytes = static_cast<size_t>(grid_w) * grid_h * 3;
    const size_t tile_pixels = static_cast<size_t>(tile_w) * tile_h;
    cudaStream_t cuda_stream = static_cast<cudaStream_t>(stream);

    float *d_tiles = slot.depth_tiles_buf.gpu(static_cast<size_t>(max_slots) * tile_pixels);
    int *h_mm = slot.depth_minmax_buf.cpu(static_cast<size_t>(max_slots) * 2);
    int *d_mm = slot.depth_minmax_buf.gpu(static_cast<size_t>(max_slots) * 2);
    uint8_t *h_valid = slot.depth_valid_buf.cpu(static_cast<size_t>(max_slots));
    uint8_t *d_valid = slot.depth_valid_buf.gpu(static_cast<size_t>(max_slots));
    uint8_t *d_grid = slot.depth_grid_buf.gpu(grid_bytes);
    uint8_t *h_pinned = slot.depth_grid_buf.cpu(grid_bytes);

    for (int c = 0; c < max_slots; ++c) {
      h_mm[c] = INT_MAX;
      h_mm[max_slots + c] = INT_MIN;
      const bool ok =
          (c < num_cams && raw_depths[c].raw_gpu_data != nullptr && raw_depths[c].raw_w > 0 &&
           raw_depths[c].raw_h > 0 && raw_depths[c].net_w > 0 && raw_depths[c].net_h > 0 &&
           raw_depths[c].src_w > 0 && raw_depths[c].src_h > 0);
      h_valid[c] = ok ? 1 : 0;
    }
    yoloCheckRuntime(cudaMemcpyAsync(d_mm, h_mm, static_cast<size_t>(max_slots) * 2 * sizeof(int),
                                     cudaMemcpyHostToDevice, cuda_stream));
    yoloCheckRuntime(cudaMemcpyAsync(d_valid, h_valid, static_cast<size_t>(max_slots),
                                     cudaMemcpyHostToDevice, cuda_stream));
    yoloCheckRuntime(cudaMemsetAsync(d_grid, 24, grid_bytes, cuda_stream));

    dim3 block(16, 16);
    for (int base = 0; base < num_cams; base += kMaxGraphBatch) {
      int chunk = host_min(kMaxGraphBatch, num_cams - base);
      RawDepthGridBatchArgs args{};
      args.count = chunk;
      for (int i = 0; i < chunk; ++i) {
        int c = base + i;
        if (!h_valid[c]) {
          args.raw_ptrs[i] = nullptr;
          continue;
        }
        args.raw_ptrs[i] = raw_depths[c].raw_gpu_data;
        args.raw_w[i] = raw_depths[c].raw_w;
        args.raw_h[i] = raw_depths[c].raw_h;
        args.net_w[i] = raw_depths[c].net_w;
        args.net_h[i] = raw_depths[c].net_h;
        args.src_w[i] = raw_depths[c].src_w;
        args.src_h[i] = raw_depths[c].src_h;
        std::memcpy(args.i2d[i], raw_depths[c].i2d, sizeof(args.i2d[i]));
      }
      dim3 raw_grid((tile_w + 15) / 16, (tile_h + 15) / 16, static_cast<unsigned int>(chunk));
      yoloCheckKernel(downsample_raw_depth_and_minmax_kernel<<<raw_grid, block, 0, cuda_stream>>>(
          args, d_tiles + static_cast<size_t>(base) * tile_pixels, tile_pixels, tile_w, tile_h,
          d_mm + base, d_mm + max_slots + base));
    }

    dim3 color_grid((tile_w + 15) / 16, (tile_h + 15) / 16, max_slots);
    yoloCheckKernel(depth_tiles_to_turbo_grid_kernel<<<color_grid, block, 0, cuda_stream>>>(
        d_tiles, d_mm, d_mm + max_slots, d_valid, depth_min, depth_max, d_grid, grid_cols, grid_w,
        tile_w, tile_h));

    yoloCheckRuntime(
        cudaMemcpyAsync(h_pinned, d_grid, grid_bytes, cudaMemcpyDeviceToHost, cuda_stream));
    return true;
  }

  bool record_grid_slot(int slot_idx, void *stream = nullptr) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots || !slots_[slot_idx].done_event) return false;
    return cudaEventRecord(slots_[slot_idx].done_event, static_cast<cudaStream_t>(stream)) ==
           cudaSuccess;
  }

  bool sync_grid_slot(int slot_idx) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots || !slots_[slot_idx].done_event) return false;
    return cudaEventSynchronize(slots_[slot_idx].done_event) == cudaSuccess;
  }

  uint8_t *pinned_bgr_grid(int slot_idx) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots) return nullptr;
    return slots_[slot_idx].bgr_grid_buf.cpu();
  }

  uint8_t *pinned_depth_grid(int slot_idx) override {
    if (slot_idx < 0 || slot_idx >= kNumGridSlots) return nullptr;
    return slots_[slot_idx].depth_grid_buf.cpu();
  }

  bool render_bgr_grid(const std::vector<Image> &gpu_images,
                       const std::vector<GridMaskOverlay> &masks, int grid_cols, int grid_rows,
                       int tile_w, int tile_h, uint8_t *host_grid_bgr,
                       void *stream = nullptr) override {
    if (!host_grid_bgr) return false;
    if (!enqueue_bgr_grid(0, gpu_images, masks, grid_cols, grid_rows, tile_w, tile_h, stream)) {
      return false;
    }
    if (!record_grid_slot(0, stream) || !sync_grid_slot(0)) return false;
    const size_t grid_bytes = static_cast<size_t>(grid_cols) * tile_w * grid_rows * tile_h * 3;
    std::memcpy(host_grid_bgr, pinned_bgr_grid(0), grid_bytes);
    return true;
  }

  bool render_depth_grid(const std::vector<const float *> &gpu_depths,
                         const std::vector<int> &src_widths, const std::vector<int> &src_heights,
                         float depth_min, float depth_max, int grid_cols, int grid_rows, int tile_w,
                         int tile_h, uint8_t *host_grid_bgr, void *stream = nullptr) override {
    if (!host_grid_bgr) return false;
    if (!enqueue_depth_grid(0, gpu_depths, src_widths, src_heights, depth_min, depth_max, grid_cols,
                            grid_rows, tile_w, tile_h, stream)) {
      return false;
    }
    if (!record_grid_slot(0, stream) || !sync_grid_slot(0)) return false;
    const size_t grid_bytes = static_cast<size_t>(grid_cols) * tile_w * grid_rows * tile_h * 3;
    std::memcpy(host_grid_bgr, pinned_depth_grid(0), grid_bytes);
    return true;
  }

 private:
  GridSlot slots_[kNumGridSlots];
};

}  // namespace

std::shared_ptr<IGpuJpegDecoder> create_gpu_jpeg_decoder(int max_batch, int num_buffers) {
  auto dec = std::make_shared<GpuJpegDecoderImpl>(max_batch, num_buffers);
  return dec->is_valid() ? dec : nullptr;
}

std::shared_ptr<IGpuGridRenderer> create_gpu_grid_renderer() {
  return std::make_shared<GpuGridRendererImpl>();
}

}  // namespace yolo
