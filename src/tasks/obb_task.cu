#include "core/nms.cuh"
#include "tasks/task_base.cuh"
#include "tasks/task_creators.hpp"

#include <cmath>

namespace yolo {

static __device__ inline float read_obb(const float *predict, int pos, int ch, int num_anchors,
                                        int channel_dim, bool channel_first) {
  return channel_first ? predict[ch * num_anchors + pos] : predict[pos * channel_dim + ch];
}

// V8 / V11 / V12 / V13 OBB: [cx, cy, w, h, cls_0..cls_{nc-1}, angle]
static __global__ void decode_obb_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                            int channel_dim, bool channel_first,
                                            float confidence_threshold,
                                            const float *invert_affine_matrix, float *parray,
                                            int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_obb(predict, position, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_obb(predict, position, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_obb(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_obb(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_obb(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_obb(predict, position, 3, num_anchors, channel_dim, channel_first);
  float angle =
      read_obb(predict, position, 4 + num_classes, num_anchors, channel_dim, channel_first);

  affine_project(invert_affine_matrix, cx, cy, &cx, &cy);
  float inv_scale = invert_affine_matrix[0];
  width *= inv_scale;
  height *= inv_scale;

  // Layout expected by fast_nms_obb_kernel: [cx, cy, w, h, conf, label, keepflag, angle]
  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = cx;
  pout[1] = cy;
  pout[2] = width;
  pout[3] = height;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = angle;
}

// YOLO26 End2End OBB: configurable tail channel order
// Default (XYWH_ANGLE_CONF_CLS): [cx, cy, w, h, angle, confidence, class_label]
static __global__ void decode_obb_e2e_kernel(const float *predict, int num_anchors,
                                             int channel_dim, bool channel_first, int angle_ch,
                                             int conf_ch, int cls_ch, float confidence_threshold,
                                             const float *invert_affine_matrix, float *parray,
                                             int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_obb(predict, position, conf_ch, num_anchors, channel_dim, channel_first);
  if (confidence < confidence_threshold) return;

  int label = static_cast<int>(
      read_obb(predict, position, cls_ch, num_anchors, channel_dim, channel_first));

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_obb(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_obb(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_obb(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_obb(predict, position, 3, num_anchors, channel_dim, channel_first);
  float angle = read_obb(predict, position, angle_ch, num_anchors, channel_dim, channel_first);

  affine_project(invert_affine_matrix, cx, cy, &cx, &cy);
  float inv_scale = invert_affine_matrix[0];
  width *= inv_scale;
  height *= inv_scale;

  float *pout = parray + 1 + index * kNumBoxElement;
  pout[0] = cx;
  pout[1] = cy;
  pout[2] = width;
  pout[3] = height;
  pout[4] = confidence;
  pout[5] = static_cast<float>(label);
  pout[6] = 1.0f;
  pout[7] = angle;
}

class ObbTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int num_classes_ = 0;
  int conf_ch_ = 4;
  int cls_ch_ = 5;
  int angle_ch_ = 6;

  trt::Memory<float> predict_;
  trt::Memory<float> output_boxarray_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) {
      INFO("ObbTask: unsupported output rank %zu (expected 3)", dims.size());
      return false;
    }
    if (dims[1] <= 0 || dims[2] <= 0) {
      if (require_positive) {
        INFO("ObbTask: invalid runtime output shape %s", trt::format_shape(dims).c_str());
        return false;
      }
      return true;
    }

    if (!resolve_3d_layout(dims, config_.layout, config_.head, layout_)) return false;

    if (config_.head == HeadType::V26) {
      if (layout_.channel_dim < 7) {
        INFO("ObbTask: invalid E2E channel dim %d (expected >= 7)", layout_.channel_dim);
        return false;
      }
      switch (config_.obb_e2e_layout) {
        case ObbE2ELayout::XYWH_ANGLE_CONF_CLS:
          angle_ch_ = 4;
          conf_ch_ = 5;
          cls_ch_ = 6;
          break;
        case ObbE2ELayout::XYWH_ANGLE_CLS_CONF:
          angle_ch_ = 4;
          cls_ch_ = 5;
          conf_ch_ = 6;
          break;
        case ObbE2ELayout::XYWH_CONF_CLS_ANGLE:
        default:
          conf_ch_ = 4;
          cls_ch_ = 5;
          angle_ch_ = 6;
          break;
      }
    } else if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : (layout_.channel_dim - 5);
      if (num_classes_ <= 0 || 5 + num_classes_ > layout_.channel_dim) {
        INFO("ObbTask: invalid V8 channel dim %d for nc=%d", layout_.channel_dim, num_classes_);
        return false;
      }
    } else {
      INFO("ObbTask: unsupported head type %s (expected V8 or V26)", head_name(config_.head));
      return false;
    }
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
    int num_image = static_cast<int>(images.size());
    if (num_image == 0) return {};
    if (!validate_images(images)) return {};

    int infer_batch_size = 0;
    if (!prepare_batch(num_image, infer_batch_size)) return {};
    if (isdynamic_model_) {
      if (!update_dims(trt_->run_dims(output_binding_index_), true)) return {};
    }

    ensure_input_buffers(infer_batch_size);
    const size_t per_image_output =
        static_cast<size_t>(layout_.num_anchors) * layout_.channel_dim;
    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_image_output);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    record_stage_start(stream_);
    std::vector<AffineMatrix> affines;
    run_preprocess_batch(images, affines, stream_);
    record_stage_pre(stream_);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = predict_.gpu();

    if (!trt_->forward(bindings, stream)) {
      INFO("ObbTask: TensorRT forward failed.");
      return {};
    }
    record_stage_infer(stream_);

    auto grid = make_grid_dims(layout_.num_anchors);
    auto block = make_block_dims(layout_.num_anchors);

    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_device = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_device =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_.gpu() + ib * per_image_output;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_device, 0, sizeof(float), stream_));

      if (layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_obb_e2e_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first, angle_ch_,
              conf_ch_, cls_ch_, config_.confidence_threshold, d2i_device, boxarray_device,
              kMaxImageBoxes));
        } else {
          yoloCheckKernel(decode_obb_v8_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_device, boxarray_device,
              kMaxImageBoxes));
          fast_nms_obb_invoker(boxarray_device, kMaxImageBoxes, config_.nms_threshold, stream_);
        }
      }
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    record_stage_post(stream_);
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_post_start = std::chrono::steady_clock::now();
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

        // Also populate enclosing AABB for convenience
        float c = std::fabs(std::cos(obj.angle));
        float s = std::fabs(std::sin(obj.angle));
        float half_w = 0.5f * (obj.width * c + obj.height * s);
        float half_h = 0.5f * (obj.width * s + obj.height * c);
        obj.left = obj.cx - half_w;
        obj.right = obj.cx + half_w;
        obj.top = obj.cy - half_h;
        obj.bottom = obj.cy + half_h;

        results[ib].objects.emplace_back(std::move(obj));
      }
    }
    float cpu_post_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_post_start)
            .count();
    finalize_timing(wall_start, cpu_post_ms);
    return results;
  }
};

std::shared_ptr<ITaskInfer> create_obb_task(const ModelConfig &config) {
  auto task = std::make_shared<ObbTask>();
  if (!task->load(config)) return nullptr;
  return task;
}

}  // namespace yolo
