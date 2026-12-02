#include "core/nms.cuh"
#include "tasks/task_base.cuh"
#include "tasks/task_creators.hpp"

namespace yolo {

static __device__ inline float read_det(const float *predict, int pos, int ch, int num_anchors,
                                        int channel_dim, bool channel_first) {
  return channel_first ? predict[ch * num_anchors + pos] : predict[pos * channel_dim + ch];
}

// V3 / V5 / X: [cx, cy, w, h, obj, cls_0..cls_{nc-1}]
static __global__ void decode_detect_v5_kernel(const float *predict, int num_anchors,
                                               int num_classes, int channel_dim,
                                               bool channel_first, float confidence_threshold,
                                               const float *invert_affine_matrix, float *parray,
                                               int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float objectness = read_det(predict, position, 4, num_anchors, channel_dim, channel_first);
  if (objectness < confidence_threshold) return;

  float confidence = read_det(predict, position, 5, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_det(predict, position, 5 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  confidence *= objectness;
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_det(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_det(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_det(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_det(predict, position, 3, num_anchors, channel_dim, channel_first);
  float left = cx - width * 0.5f;
  float top = cy - height * 0.5f;
  float right = cx + width * 0.5f;
  float bottom = cy + height * 0.5f;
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

// V8 / V11 / V12 / V13: [cx, cy, w, h, cls_0..cls_{nc-1}]
static __global__ void decode_detect_v8_kernel(const float *predict, int num_anchors,
                                               int num_classes, int channel_dim,
                                               bool channel_first, float confidence_threshold,
                                               const float *invert_affine_matrix, float *parray,
                                               int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_det(predict, position, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_det(predict, position, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_det(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_det(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_det(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_det(predict, position, 3, num_anchors, channel_dim, channel_first);
  float left = cx - width * 0.5f;
  float top = cy - height * 0.5f;
  float right = cx + width * 0.5f;
  float bottom = cy + height * 0.5f;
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

// V10 / V26 End2End: [x1, y1, x2, y2, conf, cls]
static __global__ void decode_detect_e2e_kernel(const float *predict, int num_anchors,
                                                int channel_dim, bool channel_first,
                                                float confidence_threshold,
                                                const float *invert_affine_matrix, float *parray,
                                                int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_det(predict, position, 4, num_anchors, channel_dim, channel_first);
  if (confidence < confidence_threshold) return;

  int label = static_cast<int>(
      read_det(predict, position, 5, num_anchors, channel_dim, channel_first));

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float left = read_det(predict, position, 0, num_anchors, channel_dim, channel_first);
  float top = read_det(predict, position, 1, num_anchors, channel_dim, channel_first);
  float right = read_det(predict, position, 2, num_anchors, channel_dim, channel_first);
  float bottom = read_det(predict, position, 3, num_anchors, channel_dim, channel_first);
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
    if (dims[1] <= 0 || dims[2] <= 0) {
      if (require_positive) {
        INFO("DetectTask: invalid runtime output shape %s", trt::format_shape(dims).c_str());
        return false;
      }
      return true;
    }

    if (!resolve_3d_layout(dims, config_.layout, config_.head, layout_)) return false;

    if (config_.head == HeadType::V5 || config_.head == HeadType::X) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : (layout_.channel_dim - 5);
      if (num_classes_ <= 0 || 5 + num_classes_ > layout_.channel_dim) {
        INFO("DetectTask: invalid channel dim %d for V5/X", layout_.channel_dim);
        return false;
      }
    } else if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : (layout_.channel_dim - 4);
      if (num_classes_ <= 0 || 4 + num_classes_ > layout_.channel_dim) {
        INFO("DetectTask: invalid channel dim %d for V8/V11/V12/V13", layout_.channel_dim);
        return false;
      }
    } else if (config_.head == HeadType::V26) {
      if (layout_.channel_dim < 6) {
        INFO("DetectTask: invalid channel dim %d for V10/V26 (expected >= 6)",
             layout_.channel_dim);
        return false;
      }
    } else {
      INFO("DetectTask: unsupported head type %s", head_name(config_.head));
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
    bbox_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_image_output);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    record_stage_start(stream_);
    std::vector<AffineMatrix> affines;
    run_preprocess_batch(images, affines, stream_);
    record_stage_pre(stream_);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = bbox_predict_.gpu();

    if (!trt_->forward(bindings, stream)) {
      INFO("DetectTask: TensorRT forward failed.");
      return {};
    }
    record_stage_infer(stream_);

    float *bbox_output_device = bbox_predict_.gpu();
    auto grid = make_grid_dims(layout_.num_anchors);
    auto block = make_block_dims(layout_.num_anchors);

    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_device = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_device =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = bbox_output_device + ib * per_image_output;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_device, 0, sizeof(float), stream_));

      if (layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_detect_e2e_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first,
              config_.confidence_threshold, d2i_device, boxarray_device, kMaxImageBoxes));
        } else if (config_.head == HeadType::V8) {
          yoloCheckKernel(decode_detect_v8_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_device, boxarray_device,
              kMaxImageBoxes));
          fast_nms_aabb_invoker(boxarray_device, kMaxImageBoxes, config_.nms_threshold, stream_);
        } else {
          yoloCheckKernel(decode_detect_v5_kernel<<<grid, block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_device, boxarray_device,
              kMaxImageBoxes));
          fast_nms_aabb_invoker(boxarray_device, kMaxImageBoxes, config_.nms_threshold, stream_);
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
      results[ib].task = TaskType::Detect;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      results[ib].objects.reserve(count);
      for (int i = 0; i < count; ++i) {
        const float *pbox = parray + 1 + i * kNumBoxElement;
        if (static_cast<int>(pbox[6]) == 1) {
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
    }
    float cpu_post_ms =
        std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_post_start)
            .count();
    finalize_timing(wall_start, cpu_post_ms);
    return results;
  }
};

std::shared_ptr<ITaskInfer> create_detect_task(const ModelConfig &config) {
  auto task = std::make_shared<DetectTask>();
  if (!task->load(config)) return nullptr;
  return task;
}

}  // namespace yolo
