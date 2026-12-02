#include "core/preprocess.cuh"

#include <cmath>

namespace yolo {

void AffineMatrix::compute(const std::tuple<int, int> &from, const std::tuple<int, int> &to) {
  float scale_x = std::get<0>(to) / (float)std::get<0>(from);
  float scale_y = std::get<1>(to) / (float)std::get<1>(from);
  float scale = host_min(scale_x, scale_y);
  i2d[0] = scale;
  i2d[1] = 0.0f;
  i2d[2] = -scale * std::get<0>(from) * 0.5f + std::get<0>(to) * 0.5f + scale * 0.5f - 0.5f;
  i2d[3] = 0.0f;
  i2d[4] = scale;
  i2d[5] = -scale * std::get<1>(from) * 0.5f + std::get<1>(to) * 0.5f + scale * 0.5f - 0.5f;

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

static __global__ void warp_affine_bilinear_and_normalize_plane_kernel(
    const uint8_t *src, int src_line_size, int src_width, int src_height, float *dst,
    int dst_width, int dst_height, uint8_t const_value_st, const float *warp_affine_matrix_2_3,
    Norm norm) {
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  if (dx >= dst_width || dy >= dst_height) return;

  float m_x1 = warp_affine_matrix_2_3[0];
  float m_y1 = warp_affine_matrix_2_3[1];
  float m_z1 = warp_affine_matrix_2_3[2];
  float m_x2 = warp_affine_matrix_2_3[3];
  float m_y2 = warp_affine_matrix_2_3[4];
  float m_z2 = warp_affine_matrix_2_3[5];

  float src_x = m_x1 * dx + m_y1 * dy + m_z1;
  float src_y = m_x2 * dx + m_y2 * dy + m_z2;
  float c0, c1, c2;

  if (src_x <= -1 || src_x >= src_width || src_y <= -1 || src_y >= src_height) {
    c0 = const_value_st;
    c1 = const_value_st;
    c2 = const_value_st;
  } else {
    int y_low = floorf(src_y);
    int x_low = floorf(src_x);
    int y_high = y_low + 1;
    int x_high = x_low + 1;

    uint8_t const_value[] = {const_value_st, const_value_st, const_value_st};
    float ly = src_y - y_low;
    float lx = src_x - x_low;
    float hy = 1.0f - ly;
    float hx = 1.0f - lx;
    float w1 = hy * hx, w2 = hy * lx, w3 = ly * hx, w4 = ly * lx;
    const uint8_t *v1 = const_value;
    const uint8_t *v2 = const_value;
    const uint8_t *v3 = const_value;
    const uint8_t *v4 = const_value;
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
  float *pdst_c1 = pdst_c0 + area;
  float *pdst_c2 = pdst_c1 + area;
  *pdst_c0 = c0;
  *pdst_c1 = c1;
  *pdst_c2 = c2;
}

void warp_affine_bilinear_and_normalize_plane(const uint8_t *src, int src_line_size, int src_width,
                                              int src_height, float *dst, int dst_width,
                                              int dst_height, const float *matrix_2_3,
                                              uint8_t const_value, const Norm &norm,
                                              cudaStream_t stream) {
  dim3 grid((dst_width + 31) / 32, (dst_height + 31) / 32);
  dim3 block(32, 32);

  yoloCheckKernel(warp_affine_bilinear_and_normalize_plane_kernel<<<grid, block, 0, stream>>>(
      src, src_line_size, src_width, src_height, dst, dst_width, dst_height, const_value,
      matrix_2_3, norm));
}

void preprocess_image(int ibatch, const Image &image, float *input_buffer_gpu,
                      int network_input_width, int network_input_height, const Norm &norm,
                      const std::shared_ptr<trt::Memory<unsigned char>> &preprocess_buffer,
                      AffineMatrix &affine, cudaStream_t stream) {
  affine.compute(std::make_tuple(image.width, image.height),
                 std::make_tuple(network_input_width, network_input_height));

  const size_t input_numel =
      static_cast<size_t>(network_input_width) * network_input_height * 3;
  float *input_device = input_buffer_gpu + ibatch * input_numel;

  if (image.gpu_bgrptr != nullptr) {
    uint8_t *gpu_workspace = preprocess_buffer->gpu(kAffineHeaderBytes);
    uint8_t *cpu_workspace = preprocess_buffer->cpu(kAffineHeaderBytes);
    std::memcpy(cpu_workspace + kAffineD2IOffset, affine.d2i, sizeof(affine.d2i));
    std::memcpy(cpu_workspace + kAffineI2DOffset, affine.i2d, sizeof(affine.i2d));
    yoloCheckRuntime(cudaMemcpyAsync(gpu_workspace, cpu_workspace, kAffineHeaderBytes,
                                     cudaMemcpyHostToDevice, stream));

    const float *d2i_device = reinterpret_cast<const float *>(gpu_workspace + kAffineD2IOffset);
    const uint8_t *image_device = static_cast<const uint8_t *>(image.gpu_bgrptr);
    warp_affine_bilinear_and_normalize_plane(image_device, image.width * 3, image.width,
                                             image.height, input_device, network_input_width,
                                             network_input_height, d2i_device, 114, norm, stream);
  } else {
    const size_t size_image = static_cast<size_t>(image.width) * image.height * 3;
    const size_t total_bytes = kAffineHeaderBytes + size_image;
    uint8_t *gpu_workspace = preprocess_buffer->gpu(total_bytes);
    uint8_t *cpu_workspace = preprocess_buffer->cpu(total_bytes);

    std::memcpy(cpu_workspace + kAffineD2IOffset, affine.d2i, sizeof(affine.d2i));
    std::memcpy(cpu_workspace + kAffineI2DOffset, affine.i2d, sizeof(affine.i2d));
    std::memcpy(cpu_workspace + kAffineHeaderBytes, image.bgrptr, size_image);

    yoloCheckRuntime(
        cudaMemcpyAsync(gpu_workspace, cpu_workspace, total_bytes, cudaMemcpyHostToDevice, stream));

    const float *d2i_device = reinterpret_cast<const float *>(gpu_workspace + kAffineD2IOffset);
    const uint8_t *image_device = gpu_workspace + kAffineHeaderBytes;
    warp_affine_bilinear_and_normalize_plane(image_device, image.width * 3, image.width,
                                             image.height, input_device, network_input_width,
                                             network_input_height, d2i_device, 114, norm, stream);
  }
}

}  // namespace yolo
