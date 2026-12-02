#include "tasks/task_base.cuh"
#include "tasks/task_creators.hpp"

#include <cmath>

namespace yolo {

// Fused unletterbox + bilinear upsample kernel:
// Maps each output pixel (ox, oy) back to original image space, then via forward affine (i2d)
// into network depth feature map space (stripping all letterbox padding in one pass).
static __global__ void unletterbox_depth_kernel(const float *depth_pred, int depth_w, int depth_h,
                                                int net_w, int net_h, int src_w, int src_h,
                                                const float *i2d, float *dst_depth, int out_w,
                                                int out_h) {
  int ox = blockDim.x * blockIdx.x + threadIdx.x;
  int oy = blockDim.y * blockIdx.y + threadIdx.y;
  if (ox >= out_w || oy >= out_h) return;

  float src_x = (ox + 0.5f) * (static_cast<float>(src_w) / out_w) - 0.5f;
  float src_y = (oy + 0.5f) * (static_cast<float>(src_h) / out_h) - 0.5f;

  float net_x = i2d[0] * src_x + i2d[1] * src_y + i2d[2];
  float net_y = i2d[3] * src_x + i2d[4] * src_y + i2d[5];

  float dep_x = (net_x + 0.5f) * (static_cast<float>(depth_w) / net_w) - 0.5f;
  float dep_y = (net_y + 0.5f) * (static_cast<float>(depth_h) / net_h) - 0.5f;

  dep_x = fminf(fmaxf(dep_x, 0.0f), static_cast<float>(depth_w - 1));
  dep_y = fminf(fmaxf(dep_y, 0.0f), static_cast<float>(depth_h - 1));

  int x0 = static_cast<int>(floorf(dep_x));
  int y0 = static_cast<int>(floorf(dep_y));
  int x1 = min(x0 + 1, depth_w - 1);
  int y1 = min(y0 + 1, depth_h - 1);

  float lx = dep_x - x0;
  float ly = dep_y - y0;
  float hx = 1.0f - lx;
  float hy = 1.0f - ly;

  float v00 = depth_pred[y0 * depth_w + x0];
  float v01 = depth_pred[y0 * depth_w + x1];
  float v10 = depth_pred[y1 * depth_w + x0];
  float v11 = depth_pred[y1 * depth_w + x1];

  dst_depth[oy * out_w + ox] = hy * (hx * v00 + lx * v01) + ly * (hx * v10 + lx * v11);
}

class DepthTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  int depth_h_ = 0;
  int depth_w_ = 0;

  trt::Memory<float> depth_predict_;
  trt::Memory<float> output_depth_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() == 4) {
      if (dims[1] != 1 && dims[1] != -1) {
        INFO("DepthTask: unsupported channel count %d (expected 1)", dims[1]);
        return false;
      }
      if (dims[2] <= 0 || dims[3] <= 0) {
        if (require_positive) {
          INFO("DepthTask: invalid runtime depth shape %s", trt::format_shape(dims).c_str());
          return false;
        }
        return true;
      }
      depth_h_ = dims[2];
      depth_w_ = dims[3];
      return true;
    }
    if (dims.size() == 3) {
      if (dims[1] <= 0 || dims[2] <= 0) {
        if (require_positive) {
          INFO("DepthTask: invalid runtime depth shape %s", trt::format_shape(dims).c_str());
          return false;
        }
        return true;
      }
      depth_h_ = dims[1];
      depth_w_ = dims[2];
      return true;
    }

    INFO("DepthTask: unsupported output rank %zu (expected 3 or 4)", dims.size());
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
    int num_image = static_cast<int>(images.size());
    if (num_image == 0) return {};
    if (!validate_images(images)) return {};

    int infer_batch_size = 0;
    if (!prepare_batch(num_image, infer_batch_size)) return {};
    if (isdynamic_model_) {
      if (!update_dims(trt_->run_dims(output_binding_index_), true)) return {};
    }

    ensure_input_buffers(infer_batch_size);
    const size_t per_image_pred = static_cast<size_t>(depth_h_) * depth_w_;
    depth_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_image_pred);

    std::vector<int> out_ws(num_image);
    std::vector<int> out_hs(num_image);
    std::vector<size_t> out_offsets(num_image);
    size_t total_out_floats = 0;
    for (int ib = 0; ib < num_image; ++ib) {
      out_ws[ib] = (config_.depth_output_width > 0) ? config_.depth_output_width : images[ib].width;
      out_hs[ib] =
          (config_.depth_output_height > 0) ? config_.depth_output_height : images[ib].height;
      out_offsets[ib] = total_out_floats;
      total_out_floats += static_cast<size_t>(out_ws[ib]) * out_hs[ib];
    }

    output_depth_.gpu(total_out_floats);
    output_depth_.cpu(total_out_floats);

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    record_stage_start(stream_);
    std::vector<AffineMatrix> affines;
    run_preprocess_batch(images, affines, stream_);
    record_stage_pre(stream_);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = depth_predict_.gpu();

    if (!trt_->forward(bindings, stream)) {
      INFO("DepthTask: TensorRT forward failed.");
      return {};
    }
    record_stage_infer(stream_);

    for (int ib = 0; ib < num_image; ++ib) {
      const float *img_pred = depth_predict_.gpu() + ib * per_image_pred;
      const float *i2d_device =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineI2DOffset);
      float *dst_depth = output_depth_.gpu() + out_offsets[ib];

      dim3 grid((out_ws[ib] + 31) / 32, (out_hs[ib] + 31) / 32);
      dim3 block(32, 32);
      yoloCheckKernel(unletterbox_depth_kernel<<<grid, block, 0, stream_>>>(
          img_pred, depth_w_, depth_h_, network_input_width_, network_input_height_,
          images[ib].width, images[ib].height, i2d_device, dst_depth, out_ws[ib], out_hs[ib]));
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_depth_.cpu(), output_depth_.gpu(),
                                     total_out_floats * sizeof(float), cudaMemcpyDeviceToHost,
                                     stream_));
    record_stage_post(stream_);
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_post_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Depth;
      auto depth = std::make_shared<DepthResult>();
      depth->width = out_ws[ib];
      depth->height = out_hs[ib];
      depth->is_metric = config_.depth_is_metric;
      size_t count = static_cast<size_t>(out_ws[ib]) * out_hs[ib];
      const float *src = output_depth_.cpu() + out_offsets[ib];
      depth->data.assign(src, src + count);
      results[ib].depth = std::move(depth);
    }
    float cpu_post_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_post_start)
            .count();
    finalize_timing(wall_start, cpu_post_ms);
    return results;
  }
};

std::shared_ptr<ITaskInfer> create_depth_task(const ModelConfig &config) {
  auto task = std::make_shared<DepthTask>();
  if (!task->load(config)) return nullptr;
  return task;
}

}  // namespace yolo
