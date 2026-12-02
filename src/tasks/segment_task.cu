#include "core/nms.cuh"
#include "tasks/task_base.cuh"
#include "tasks/task_creators.hpp"

#include <cmath>

namespace yolo {

static __device__ inline float read_seg(const float *predict, int pos, int ch, int num_anchors,
                                        int channel_dim, bool channel_first) {
  return channel_first ? predict[ch * num_anchors + pos] : predict[pos * channel_dim + ch];
}

// V8 / V11 / V12 / V13 Segment: [cx, cy, w, h, cls_0..cls_{nc-1}, mc_0..mc_{nm-1}]
static __global__ void decode_seg_v8_kernel(const float *predict, int num_anchors, int num_classes,
                                            int channel_dim, bool channel_first,
                                            float confidence_threshold,
                                            const float *invert_affine_matrix, float *parray,
                                            int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_seg(predict, position, 4, num_anchors, channel_dim, channel_first);
  int label = 0;
  for (int i = 1; i < num_classes; ++i) {
    float c = read_seg(predict, position, 4 + i, num_anchors, channel_dim, channel_first);
    if (c > confidence) {
      confidence = c;
      label = i;
    }
  }
  if (confidence < confidence_threshold) return;

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float cx = read_seg(predict, position, 0, num_anchors, channel_dim, channel_first);
  float cy = read_seg(predict, position, 1, num_anchors, channel_dim, channel_first);
  float width = read_seg(predict, position, 2, num_anchors, channel_dim, channel_first);
  float height = read_seg(predict, position, 3, num_anchors, channel_dim, channel_first);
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

// YOLO26 End2End Segment: [x1, y1, x2, y2, conf, cls, mc_0..mc_{nm-1}]
static __global__ void decode_seg_e2e_kernel(const float *predict, int num_anchors, int channel_dim,
                                             bool channel_first, float confidence_threshold,
                                             const float *invert_affine_matrix, float *parray,
                                             int max_image_boxes) {
  int position = blockDim.x * blockIdx.x + threadIdx.x;
  if (position >= num_anchors) return;

  float confidence = read_seg(predict, position, 4, num_anchors, channel_dim, channel_first);
  if (confidence < confidence_threshold) return;

  int label = static_cast<int>(
      read_seg(predict, position, 5, num_anchors, channel_dim, channel_first));

  int index = static_cast<int>(atomicAdd(parray, 1.0f));
  if (index >= max_image_boxes) return;

  float left = read_seg(predict, position, 0, num_anchors, channel_dim, channel_first);
  float top = read_seg(predict, position, 1, num_anchors, channel_dim, channel_first);
  float right = read_seg(predict, position, 2, num_anchors, channel_dim, channel_first);
  float bottom = read_seg(predict, position, 3, num_anchors, channel_dim, channel_first);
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

// Bilinear ROI mask decoder in proto space for a single kept instance.
// Outputs probability scaled to [0, 255] for smooth bilinear upscaling on host.
static __global__ void decode_single_mask_kernel(const float *det_predict, int row_index,
                                                 int coeff_offset, int num_anchors,
                                                 int channel_dim, bool channel_first,
                                                 const float *proto, int proto_c, int proto_h,
                                                 int proto_w, float px1, float py1, float px2,
                                                 float py2, int mask_w, int mask_h,
                                                 uint8_t *mask_out) {
  int dx = blockDim.x * blockIdx.x + threadIdx.x;
  int dy = blockDim.y * blockIdx.y + threadIdx.y;
  if (dx >= mask_w || dy >= mask_h) return;

  float sx = px1 + (dx + 0.5f) * (px2 - px1) / static_cast<float>(mask_w) - 0.5f;
  float sy = py1 + (dy + 0.5f) * (py2 - py1) / static_cast<float>(mask_h) - 0.5f;

  sx = fminf(fmaxf(sx, 0.0f), static_cast<float>(proto_w - 1));
  sy = fminf(fmaxf(sy, 0.0f), static_cast<float>(proto_h - 1));

  int x0 = static_cast<int>(floorf(sx));
  int y0 = static_cast<int>(floorf(sy));
  int x1 = min(x0 + 1, proto_w - 1);
  int y1 = min(y0 + 1, proto_h - 1);
  float lx = sx - x0;
  float ly = sy - y0;
  float hx = 1.0f - lx;
  float hy = 1.0f - ly;
  float w00 = hy * hx;
  float w01 = hy * lx;
  float w10 = ly * hx;
  float w11 = ly * lx;

  float sum = 0.0f;
  int proto_area = proto_h * proto_w;
  for (int c = 0; c < proto_c; ++c) {
    float coeff =
        read_seg(det_predict, row_index, coeff_offset + c, num_anchors, channel_dim, channel_first);
    const float *pplane = proto + c * proto_area;
    float pval = w00 * pplane[y0 * proto_w + x0] + w01 * pplane[y0 * proto_w + x1] +
                 w10 * pplane[y1 * proto_w + x0] + w11 * pplane[y1 * proto_w + x1];
    sum += coeff * pval;
  }

  float prob = 1.0f / (1.0f + expf(-sum));
  int val = static_cast<int>(prob * 255.0f + 0.5f);
  mask_out[dy * mask_w + dx] = static_cast<uint8_t>(min(max(val, 0), 255));
}

class SegmentTask : public YoloTaskBase {
 public:
  int det_binding_index_ = -1;
  int proto_binding_index_ = -1;
  TensorLayoutInfo det_layout_;
  int proto_c_ = 0;
  int proto_h_ = 0;
  int proto_w_ = 0;
  int num_classes_ = 0;
  int coeff_offset_ = 0;

  trt::Memory<float> det_predict_;
  trt::Memory<float> proto_predict_;
  trt::Memory<float> output_boxarray_;
  trt::Memory<uint8_t> mask_buffer_;

  bool update_dims(const std::vector<int> &det_dims, const std::vector<int> &proto_dims,
                   bool require_positive) {
    if (det_dims.size() != 3 || proto_dims.size() != 4) {
      INFO("SegmentTask: expected 3D det and 4D proto outputs, got %zuD and %zuD",
           det_dims.size(), proto_dims.size());
      return false;
    }

    if (proto_dims[1] <= 0 || proto_dims[2] <= 0 || proto_dims[3] <= 0) {
      if (require_positive) {
        INFO("SegmentTask: invalid proto shape %s", trt::format_shape(proto_dims).c_str());
        return false;
      }
      return true;
    }
    proto_c_ = proto_dims[1];
    proto_h_ = proto_dims[2];
    proto_w_ = proto_dims[3];

    if (det_dims[1] <= 0 || det_dims[2] <= 0) {
      if (require_positive) {
        INFO("SegmentTask: invalid det shape %s", trt::format_shape(det_dims).c_str());
        return false;
      }
      return true;
    }

    if (!resolve_3d_layout(det_dims, config_.layout, config_.head, det_layout_)) return false;

    if (config_.head == HeadType::V26) {
      coeff_offset_ = 6;
      if (det_layout_.channel_dim < 6 + proto_c_) {
        INFO("SegmentTask: E2E channel dim %d < 6 + proto_c(%d)", det_layout_.channel_dim,
             proto_c_);
        return false;
      }
    } else if (config_.head == HeadType::V8) {
      num_classes_ =
          (config_.num_classes > 0) ? config_.num_classes : (det_layout_.channel_dim - 4 - proto_c_);
      coeff_offset_ = 4 + num_classes_;
      if (num_classes_ <= 0 || coeff_offset_ + proto_c_ > det_layout_.channel_dim) {
        INFO("SegmentTask: invalid det channel dim %d for proto_c=%d, nc=%d",
             det_layout_.channel_dim, proto_c_, num_classes_);
        return false;
      }
    } else {
      INFO("SegmentTask: unsupported head type %s (expected V8 or V26)", head_name(config_.head));
      return false;
    }
    return true;
  }

  bool load(const ModelConfig &config) {
    if (!init_common(config, 2)) return false;

    det_binding_index_ = -1;
    proto_binding_index_ = -1;
    for (int idx : output_binding_indices_) {
      auto d = trt_->static_dims(idx);
      if (d.size() == 3 && det_binding_index_ == -1) {
        det_binding_index_ = idx;
      } else if (d.size() == 4 && proto_binding_index_ == -1) {
        proto_binding_index_ = idx;
      }
    }

    if (det_binding_index_ == -1 || proto_binding_index_ == -1) {
      INFO("SegmentTask: failed to identify 3D det and 4D proto output tensors.");
      return false;
    }

    return update_dims(trt_->static_dims(det_binding_index_),
                       trt_->static_dims(proto_binding_index_), !isdynamic_model_);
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
      if (!update_dims(trt_->run_dims(det_binding_index_), trt_->run_dims(proto_binding_index_),
                       true)) {
        return {};
      }
    }

    ensure_input_buffers(infer_batch_size);
    const size_t per_image_det =
        static_cast<size_t>(det_layout_.num_anchors) * det_layout_.channel_dim;
    const size_t per_image_proto =
        static_cast<size_t>(proto_c_) * proto_h_ * proto_w_;

    det_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_image_det);
    proto_predict_.gpu(static_cast<size_t>(infer_batch_size) * per_image_proto);
    output_boxarray_.gpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);
    output_boxarray_.cpu(static_cast<size_t>(infer_batch_size) * kBoxArrayStride);

    cudaStream_t stream_ = static_cast<cudaStream_t>(stream);
    record_stage_start(stream_);
    std::vector<AffineMatrix> affines;
    run_preprocess_batch(images, affines, stream_);
    record_stage_pre(stream_);

    std::vector<void *> bindings(trt_->num_bindings(), nullptr);
    bindings[input_binding_index_] = input_buffer_.gpu();
    bindings[det_binding_index_] = det_predict_.gpu();
    bindings[proto_binding_index_] = proto_predict_.gpu();

    if (!trt_->forward(bindings, stream)) {
      INFO("SegmentTask: TensorRT forward failed.");
      return {};
    }
    record_stage_infer(stream_);

    auto grid = make_grid_dims(det_layout_.num_anchors);
    auto block = make_block_dims(det_layout_.num_anchors);
    for (int ib = 0; ib < num_image; ++ib) {
      float *boxarray_device = output_boxarray_.gpu() + ib * kBoxArrayStride;
      const float *d2i_device =
          reinterpret_cast<const float *>(preprocess_buffers_[ib]->gpu() + kAffineD2IOffset);
      const float *img_det = det_predict_.gpu() + ib * per_image_det;
      yoloCheckRuntime(cudaMemsetAsync(boxarray_device, 0, sizeof(float), stream_));

      if (det_layout_.num_anchors > 0) {
        if (config_.head == HeadType::V26) {
          yoloCheckKernel(decode_seg_e2e_kernel<<<grid, block, 0, stream_>>>(
              img_det, det_layout_.num_anchors, det_layout_.channel_dim, det_layout_.channel_first,
              config_.confidence_threshold, d2i_device, boxarray_device, kMaxImageBoxes));
        } else {
          yoloCheckKernel(decode_seg_v8_kernel<<<grid, block, 0, stream_>>>(
              img_det, det_layout_.num_anchors, num_classes_, det_layout_.channel_dim,
              det_layout_.channel_first, config_.confidence_threshold, d2i_device, boxarray_device,
              kMaxImageBoxes));
          fast_nms_aabb_invoker(boxarray_device, kMaxImageBoxes, config_.nms_threshold, stream_);
        }
      }
    }

    yoloCheckRuntime(cudaMemcpyAsync(output_boxarray_.cpu(), output_boxarray_.gpu(),
                                     num_image * kBoxArrayStride * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream_));
    yoloCheckRuntime(cudaStreamSynchronize(stream_));

    auto cpu_post1_start = std::chrono::steady_clock::now();
    struct MaskJob {
      int ib = 0;
      size_t obj_idx = 0;
      int row_index = 0;
      float px1 = 0.0f, py1 = 0.0f, px2 = 0.0f, py2 = 0.0f;
      int roi_left = 0, roi_top = 0, roi_right = 0, roi_bottom = 0;
      int mask_w = 0, mask_h = 0;
      size_t byte_offset = 0;
    };

    const float scale_to_proto_x = static_cast<float>(proto_w_) / network_input_width_;
    const float scale_to_proto_y = static_cast<float>(proto_h_) / network_input_height_;

    std::vector<FrameResult> results(num_image);
    std::vector<MaskJob> mask_jobs;
    size_t total_mask_bytes = 0;

    for (int ib = 0; ib < num_image; ++ib) {
      results[ib].task = TaskType::Segment;
      const float *parray = output_boxarray_.cpu() + ib * kBoxArrayStride;
      int count = host_min(kMaxImageBoxes, static_cast<int>(*parray));
      results[ib].objects.reserve(count);

      const int img_w = images[ib].width;
      const int img_h = images[ib].height;
      const float *i2d = affines[ib].i2d;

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

        int rx1 = host_max(0, host_min(img_w - 1, static_cast<int>(std::floor(obj.left))));
        int ry1 = host_max(0, host_min(img_h - 1, static_cast<int>(std::floor(obj.top))));
        int rx2 = host_max(0, host_min(img_w, static_cast<int>(std::ceil(obj.right))));
        int ry2 = host_max(0, host_min(img_h, static_cast<int>(std::ceil(obj.bottom))));

        size_t obj_idx = results[ib].objects.size();
        results[ib].objects.emplace_back(std::move(obj));

        if (rx2 > rx1 && ry2 > ry1) {
          float nx1, ny1, nx2, ny2;
          affine_project(i2d, static_cast<float>(rx1), static_cast<float>(ry1), &nx1, &ny1);
          affine_project(i2d, static_cast<float>(rx2), static_cast<float>(ry2), &nx2, &ny2);

          float px1 = nx1 * scale_to_proto_x;
          float py1 = ny1 * scale_to_proto_y;
          float px2 = nx2 * scale_to_proto_x;
          float py2 = ny2 * scale_to_proto_y;

          int mw = host_max(1, host_min(proto_w_, static_cast<int>(std::lround(px2 - px1))));
          int mh = host_max(1, host_min(proto_h_, static_cast<int>(std::lround(py2 - py1))));

          MaskJob job;
          job.ib = ib;
          job.obj_idx = obj_idx;
          job.row_index = row_index;
          job.px1 = px1;
          job.py1 = py1;
          job.px2 = px2;
          job.py2 = py2;
          job.roi_left = rx1;
          job.roi_top = ry1;
          job.roi_right = rx2;
          job.roi_bottom = ry2;
          job.mask_w = mw;
          job.mask_h = mh;
          job.byte_offset = total_mask_bytes;
          total_mask_bytes += static_cast<size_t>(mw) * mh;
          mask_jobs.push_back(job);
        }
      }
    }

    float cpu_post_ms = 0.0f;
    if (!mask_jobs.empty() && total_mask_bytes > 0) {
      uint8_t *mask_gpu_base = mask_buffer_.gpu(total_mask_bytes);
      uint8_t *mask_cpu_base = mask_buffer_.cpu(total_mask_bytes);

      for (const auto &job : mask_jobs) {
        const float *img_det = det_predict_.gpu() + job.ib * per_image_det;
        const float *img_proto = proto_predict_.gpu() + job.ib * per_image_proto;
        uint8_t *dst_mask = mask_gpu_base + job.byte_offset;

        dim3 mgrid((job.mask_w + 15) / 16, (job.mask_h + 15) / 16);
        dim3 mblock(16, 16);
        yoloCheckKernel(decode_single_mask_kernel<<<mgrid, mblock, 0, stream_>>>(
            img_det, job.row_index, coeff_offset_, det_layout_.num_anchors, det_layout_.channel_dim,
            det_layout_.channel_first, img_proto, proto_c_, proto_h_, proto_w_, job.px1, job.py1,
            job.px2, job.py2, job.mask_w, job.mask_h, dst_mask));
      }

      yoloCheckRuntime(cudaMemcpyAsync(mask_cpu_base, mask_gpu_base, total_mask_bytes,
                                       cudaMemcpyDeviceToHost, stream_));
      record_stage_post(stream_);
      yoloCheckRuntime(cudaStreamSynchronize(stream_));

      auto cpu_post2_start = std::chrono::steady_clock::now();
      for (const auto &job : mask_jobs) {
        auto mask = std::make_shared<MaskROI>();
        mask->left = job.roi_left;
        mask->top = job.roi_top;
        mask->right = job.roi_right;
        mask->bottom = job.roi_bottom;
        mask->width = job.mask_w;
        mask->height = job.mask_h;
        size_t nbytes = static_cast<size_t>(job.mask_w) * job.mask_h;
        mask->data.assign(mask_cpu_base + job.byte_offset,
                          mask_cpu_base + job.byte_offset + nbytes);
        results[job.ib].objects[job.obj_idx].mask = std::move(mask);
      }
      cpu_post_ms =
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_post2_start)
              .count();
    } else {
      record_stage_post(stream_);
      yoloCheckRuntime(cudaEventSynchronize(ev_post_));
      cpu_post_ms =
          std::chrono::duration<float, std::milli>(std::chrono::steady_clock::now() - cpu_post1_start)
              .count();
    }

    finalize_timing(wall_start, cpu_post_ms);
    return results;
  }
};

std::shared_ptr<ITaskInfer> create_segment_task(const ModelConfig &config) {
  auto task = std::make_shared<SegmentTask>();
  if (!task->load(config)) return nullptr;
  return task;
}

}  // namespace yolo
