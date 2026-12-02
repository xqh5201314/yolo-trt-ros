#include "core/nms.cuh"
#include "core/preprocess.cuh"

#include <cmath>

namespace yolo {

static __device__ float box_iou(float aleft, float atop, float aright, float abottom, float bleft,
                                float btop, float bright, float bbottom) {
  float cleft = max(aleft, bleft);
  float ctop = max(atop, btop);
  float cright = min(aright, bright);
  float cbottom = min(abottom, bbottom);

  float c_area = max(cright - cleft, 0.0f) * max(cbottom - ctop, 0.0f);
  if (c_area == 0.0f) return 0.0f;

  float a_area = max(0.0f, aright - aleft) * max(0.0f, abottom - atop);
  float b_area = max(0.0f, bright - bleft) * max(0.0f, bbottom - btop);
  return c_area / (a_area + b_area - c_area);
}

static __global__ void fast_nms_aabb_kernel(float *bboxes, int max_image_boxes, float threshold) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*bboxes), max_image_boxes);
  if (position >= count) return;

  float *pcurrent = bboxes + 1 + position * kNumBoxElement;
  for (int i = 0; i < count; ++i) {
    float *pitem = bboxes + 1 + i * kNumBoxElement;
    if (i == position || pcurrent[5] != pitem[5]) continue;

    if (pitem[4] >= pcurrent[4]) {
      if (pitem[4] == pcurrent[4] && i < position) continue;

      float iou = box_iou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], pitem[0], pitem[1],
                          pitem[2], pitem[3]);
      if (iou > threshold) {
        pcurrent[6] = 0.0f;
        return;
      }
    }
  }
}

static __device__ void obb_covariance(float w, float h, float r, float &a, float &b, float &c) {
  float w2 = (w * w) / 12.0f;
  float h2 = (h * h) / 12.0f;
  float cos_r = cosf(r);
  float sin_r = sinf(r);
  float cos2 = cos_r * cos_r;
  float sin2 = sin_r * sin_r;
  a = w2 * cos2 + h2 * sin2;
  b = w2 * sin2 + h2 * cos2;
  c = (w2 - h2) * cos_r * sin_r;
}

static __device__ float obb_probiou(float x1, float y1, float w1, float h1, float r1,
                                    float x2, float y2, float w2, float h2, float r2) {
  const float eps = 1e-7f;
  float a1, b1, c1, a2, b2, c2;
  obb_covariance(w1, h1, r1, a1, b1, c1);
  obb_covariance(w2, h2, r2, a2, b2, c2);

  float dx = x1 - x2;
  float dy = y1 - y2;
  float sa = a1 + a2;
  float sb = b1 + b2;
  float sc = c1 + c2;
  float denom = sa * sb - sc * sc + eps;

  float t1 = 0.25f * ((sa * dy * dy + sb * dx * dx) / denom);
  float t2 = -0.5f * ((sc * dx * dy) / denom);

  float det1 = fmaxf(a1 * b1 - c1 * c1, 0.0f);
  float det2 = fmaxf(a2 * b2 - c2 * c2, 0.0f);
  float ratio = denom / (4.0f * sqrtf(det1 * det2) + eps);
  float t3 = 0.5f * logf(fmaxf(ratio, eps));

  float bd = fminf(fmaxf(t1 + t2 + t3, eps), 100.0f);
  float hd = sqrtf(fmaxf(1.0f - expf(-bd), 0.0f) + eps);
  return 1.0f - hd;
}

static __global__ void fast_nms_obb_kernel(float *bboxes, int max_image_boxes, float threshold) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  int count = min(static_cast<int>(*bboxes), max_image_boxes);
  if (position >= count) return;

  // [cx, cy, w, h, conf, label, keepflag, angle]
  float *pcurrent = bboxes + 1 + position * kNumBoxElement;
  for (int i = 0; i < count; ++i) {
    float *pitem = bboxes + 1 + i * kNumBoxElement;
    if (i == position || pcurrent[5] != pitem[5]) continue;

    if (pitem[4] >= pcurrent[4]) {
      if (pitem[4] == pcurrent[4] && i < position) continue;

      float iou = obb_probiou(pcurrent[0], pcurrent[1], pcurrent[2], pcurrent[3], pcurrent[7],
                              pitem[0], pitem[1], pitem[2], pitem[3], pitem[7]);
      if (iou > threshold) {
        pcurrent[6] = 0.0f;
        return;
      }
    }
  }
}

void fast_nms_aabb_invoker(float *bboxes, int max_image_boxes, float threshold,
                           cudaStream_t stream) {
  if (max_image_boxes <= 0) return;
  auto grid = make_grid_dims(max_image_boxes);
  auto block = make_block_dims(max_image_boxes);
  yoloCheckKernel(
      fast_nms_aabb_kernel<<<grid, block, 0, stream>>>(bboxes, max_image_boxes, threshold));
}

void fast_nms_obb_invoker(float *bboxes, int max_image_boxes, float threshold,
                          cudaStream_t stream) {
  if (max_image_boxes <= 0) return;
  auto grid = make_grid_dims(max_image_boxes);
  auto block = make_block_dims(max_image_boxes);
  yoloCheckKernel(
      fast_nms_obb_kernel<<<grid, block, 0, stream>>>(bboxes, max_image_boxes, threshold));
}

}  // namespace yolo
