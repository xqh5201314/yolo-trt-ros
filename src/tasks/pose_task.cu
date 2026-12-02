#include "core/nms.cuh"
#include "tasks/task_base.cuh"
#include "tasks/task_creators.hpp"

namespace yolo {

static __device__ inline float read_pose(const float *predict, int pos, int ch, int num_anchors,
                                         int channel_dim, bool channel_first) {
  return channel_first ? predict[ch * num_anchors + pos] : predict[pos * channel_dim + ch];
}

// V8 / V11 / V12 / V13 Pose: [cx, cy, w, h, cls_0..cls_{nc-1}, kpt0_x, kpt0_y, (kpt0_v), ...]
static __global__ void decode_pose_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                             int channel_dim, bool channel_first,
                                             float confidence_threshold,
                                             const float *invert_affine_matrix, float *parray,
                                             int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_pose(predict, position, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_pose(predict, position, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_pose(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_pose(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_pose(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_pose(predict, position, 3, num_anchors, channel_dim, channel_first);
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

// YOLO26 End2End Pose: [x1, y1, x2, y2, conf, cls, kpt0_x, kpt0_y, (kpt0_v), ...]
static __global__ void decode_pose_e2e_kernel(const float *predict, int num_anchors,
                                              int channel_dim, bool channel_first,
                                              float confidence_threshold,
                                              const float *invert_affine_matrix, float *parray,
                                              int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_pose(predict, position, 4, num_anchors, channel_dim, channel_first);
  if (confidence < confidence_threshold) return;

  int label = static_cast<int>(
      read_pose(predict, position, 5, num_anchors, channel_dim, channel_first));

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float left = read_pose(predict, position, 0, num_anchors, channel_dim, channel_first);
  float top = read_pose(predict, position, 1, num_anchors, channel_dim, channel_first);
  float right = read_pose(predict, position, 2, num_anchors, channel_dim, channel_first);
  float bottom = read_pose(predict, position, 3, num_anchors, channel_dim, channel_first);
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

// Decodes K keypoints for every surviving box in the same CUDA stream (zero extra sync).
static __global__ void decode_pose_keypoints_kernel(const float *predict, int num_anchors,
                                                    int channel_dim, bool channel_first,
                                                    int kpt_offset, int num_keypoints,
                                                    int keypoint_dim,
                                                    const float *invert_affine_matrix,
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
    float kx = read_pose(predict, row_index, ch_base, num_anchors, channel_dim, channel_first);
    float ky = read_pose(predict, row_index, ch_base + 1, num_anchors, channel_dim, channel_first);
    float kv = (keypoint_dim >= 3)
                   ? read_pose(predict, row_index, ch_base + 2, num_anchors, channel_dim,
                               channel_first)
                   : 1.0f;
    float ox, oy;
    affine_project(invert_affine_matrix, kx, ky, &ox, &oy);
    dst[k * 3 + 0] = ox;
    dst[k * 3 + 1] = oy;
    dst[k * 3 + 2] = kv;
  }
}

class PoseTask : public YoloTaskBase {
 public:
  int output_binding_index_ = -1;
  TensorLayoutInfo layout_;
  int num_classes_ = 1;
  int kpt_offset_ = 0;
  int num_keypoints_ = 0;
  int keypoint_dim_ = 3;

  trt::Memory<float> predict_;
  trt::Memory<float> output_boxarray_;
  trt::Memory<float> output_keypoints_;

  bool update_dims(const std::vector<int> &dims, bool require_positive) {
    if (dims.size() != 3) {
      INFO("PoseTask: unsupported output rank %zu (expected 3)", dims.size());
      return false;
    }
    if (dims[1] <= 0 || dims[2] <= 0) {
      if (require_positive) {
        INFO("PoseTask: invalid runtime output shape %s", trt::format_shape(dims).c_str());
        return false;
      }
      return true;
    }

    if (!resolve_3d_layout(dims, config_.layout, config_.head, layout_)) return false;

    keypoint_dim_ = (config_.keypoint_dim == 2 || config_.keypoint_dim == 3)
                        ? config_.keypoint_dim
                        : 3;

    if (config_.head == HeadType::V26) {
      kpt_offset_ = 6;
      int rem = layout_.channel_dim - kpt_offset_;
      num_keypoints_ = (config_.num_keypoints > 0) ? config_.num_keypoints : (rem / keypoint_dim_);
      if (num_keypoints_ <= 0 || kpt_offset_ + num_keypoints_ * keypoint_dim_ > layout_.channel_dim) {
        INFO("PoseTask: invalid E2E channel dim %d for keypoint_dim=%d, num_keypoints=%d",
             layout_.channel_dim, keypoint_dim_, num_keypoints_);
        return false;
      }
    } else if (config_.head == HeadType::V8) {
      num_classes_ = (config_.num_classes > 0) ? config_.num_classes : 1;
      kpt_offset_ = 4 + num_classes_;
      int rem = layout_.channel_dim - kpt_offset_;
      num_keypoints_ = (config_.num_keypoints > 0) ? config_.num_keypoints : (rem / keypoint_dim_);
      if (num_keypoints_ <= 0 || kpt_offset_ + num_keypoints_ * keypoint_dim_ > layout_.channel_dim) {
        INFO("PoseTask: invalid V8 channel dim %d for nc=%d, keypoint_dim=%d, num_keypoints=%d",
             layout_.channel_dim, num_classes_, keypoint_dim_, num_keypoints_);
        return false;
      }
    } else {
      INFO("PoseTask: unsupported head type %s (expected V8 or V26)", head_name(config_.head));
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
    const size_t per_image_kpt_floats =
        static_cast<size_t>(kMaxImageBoxes) * num_keypoints_ * 3;

    predict_.gpu(static_cast<size_t>(infer_batch_size) * per_image_output);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_keypoints_.gpu(static_cast<size_t>(infer_batch_size) * per_image_kpt_floats);
    output_keypoints_.cpu(static_cast<size_t>(infer_batch_size) * per_image_kpt_floats);

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    record_stage_start(stream_);
    std::vector<AffineMatrix> affines;
    run_preprocess_batch(images, affines, stream_);
    record_stage_pre(stream_);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[output_binding_index_] = predict_.gpu();

    if (!trt_->forward(bindings, stream)) {
      INFO("PoseTask: TensorRT forward failed.");
      return {};
    }
    record_stage_infer(stream_);

    auto det_grid = make_grid_dims(layout_.num_anchors);
    auto det_block = make_block_dims(layout_.num_anchors);
    auto kpt_grid = make_grid_dims(kMaxImageBoxes);
    auto kpt_block = make_block_dims(kMaxImageBoxes);

    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_device = output_boxarray_.gpu() + ib * kBoxArrayStride;
      float *kpt_device = output_keypoints_.gpu() + ib * per_image_kpt_floats;
      const float *d2i_device =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_pred = predict_.gpu() + ib * per_image_output;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_device, 0, sizeof(float), stream_));

      if (layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_pose_e2e_kernel<<<det_grid, det_block, 0, stream_>>>(
              img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first,
              config_.confidence_threshold, d2i_device, boxarray_device, kMaxImageBoxes));
        } else {
          yoloCheckKernel(decode_pose_v8_kernel<<<det_grid, det_block, 0, stream_>>>(
              img_pred, layout_.num_anchors, num_classes_, layout_.channel_dim,
              layout_.channel_first, config_.confidence_threshold, d2i_device, boxarray_device,
              kMaxImageBoxes));
          fast_nms_aabb_invoker(boxarray_device, kMaxImageBoxes, config_.nms_threshold, stream_);
        }

        yoloCheckKernel(decode_pose_keypoints_kernel<<<kpt_grid, kpt_block, 0, stream_>>>(
            img_pred, layout_.num_anchors, layout_.channel_dim, layout_.channel_first, kpt_offset_,
            num_keypoints_, keypoint_dim_, d2i_device, boxarray_device, kMaxImageBoxes, kpt_device));
      }
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaMemcpyAsync(output_keypoints_.cpu(), output_keypoints_.gpu(),
                                     num_image * per_image_kpt_floats * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    record_stage_post(stream_);
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_post_start = std::chrono::steady_clock::now();
    std::vector<FrameResult> results(num_image);
    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Pose;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      const float *kpt_base = output_keypoints_.cpu() + ib * per_image_kpt_floats;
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
          obj.keypoints[k].x = pk[k * 3 + 0];
          obj.keypoints[k].y = pk[k * 3 + 1];
          obj.keypoints[k].confidence = pk[k * 3 + 2];
        }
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

std::shared_ptr<ITaskInfer> create_pose_task(const ModelConfig &config) {
  auto task = std::make_shared<PoseTask>();
  if (!task->load(config)) return nullptr;
  return task;
}

}  // namespace yolo
