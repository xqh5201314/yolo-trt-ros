#ifndef __YOLO_PREPROCESS_CUH__
#define __YOLO_PREPROCESS_CUH__

#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include <memory>
#include <tuple>

#include "infer.hpp"
#include "tasks/yolo_types.hpp"

namespace yolo {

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

enum class NormType : int { None = 0, MeanStd = 1, AlphaBeta = 2 };
enum class ChannelType : int { None = 0, SwapRB = 1 };

struct Norm {
  float mean[3] = {0.0f, 0.0f, 0.0f};
  float std[3] = {1.0f, 1.0f, 1.0f};
  float alpha = 1.0f;
  float beta = 0.0f;
  NormType type = NormType::None;
  ChannelType channel_type = ChannelType::None;

  static Norm mean_std(const float mean_val[3], const float std_val[3], float alpha_val = 1.0f / 255.0f,
                       ChannelType ch_type = ChannelType::None) {
    Norm out;
    out.type = NormType::MeanStd;
    out.alpha = alpha_val;
    out.channel_type = ch_type;
    std::memcpy(out.mean, mean_val, sizeof(out.mean));
    std::memcpy(out.std, std_val, sizeof(out.std));
    return out;
  }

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
  float i2d[6];  // image to dst (network), 2x3 matrix
  float d2i[6];  // dst to image, 2x3 matrix

  void compute(const std::tuple<int, int> &from, const std::tuple<int, int> &to);
};

// Packed GPU affine header layout inside each preprocess buffer:
//   [0..31]  : d2i[6] (24 bytes, padded to 32)
//   [32..63] : i2d[6] (24 bytes, padded to 32)
//   [64..]   : optional raw BGR8 image bytes (only when image.gpu_bgrptr == nullptr)
constexpr size_t kAffineD2IOffset = 0;
constexpr size_t kAffineI2DOffset = 32;
constexpr size_t kAffineHeaderBytes = 64;

inline int upbound(int n, int align = 32) { return (n + align - 1) / align * align; }

template <typename T>
inline T host_min(T a, T b) {
  return a < b ? a : b;
}

template <typename T>
inline T host_max(T a, T b) {
  return a > b ? a : b;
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

static __host__ __device__ inline void affine_project(const float *matrix, float x, float y,
                                                      float *ox, float *oy) {
  *ox = matrix[0] * x + matrix[1] * y + matrix[2];
  *oy = matrix[3] * x + matrix[4] * y + matrix[5];
}

void warp_affine_bilinear_and_normalize_plane(const uint8_t *src, int src_line_size, int src_width,
                                              int src_height, float *dst, int dst_width,
                                              int dst_height, const float *matrix_2_3,
                                              uint8_t const_value, const Norm &norm,
                                              cudaStream_t stream);

void preprocess_image(int ibatch, const Image &image, float *input_buffer_gpu,
                      int network_input_width, int network_input_height, const Norm &norm,
                      const std::shared_ptr<trt::Memory<unsigned char>> &preprocess_buffer,
                      AffineMatrix &affine, cudaStream_t stream);

}  // namespace yolo

#endif  // __YOLO_PREPROCESS_CUH__
