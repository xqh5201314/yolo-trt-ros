#ifndef __YOLO_TASK_BASE_CUH__
#define __YOLO_TASK_BASE_CUH__

#include <chrono>
#include <memory>
#include <vector>

#include "core/preprocess.cuh"
#include "infer.hpp"
#include "tasks/yolo_types.hpp"

namespace yolo {

struct TensorLayoutInfo {
  int num_anchors = 0;
  int channel_dim = 0;
  bool channel_first = false;  // true: [B, C, N], false: [B, N, C]
};

inline bool resolve_3d_layout(const std::vector<int> &dims, OutputLayout requested, HeadType head,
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
  // Auto detection:
  // End2End (V26/V10) and AnchorObj (V5/X) are always [B, N, C] (e.g. [B, 300, 6/7/38/57] or [B, 25200, 85]).
  // AnchorFree (V8/V11/V12/V13) native ONNX is [B, C, N] (dims[1] < dims[2]), while v8trans.py is [B, N, C].
  if (head == HeadType::V26 || head == HeadType::V5 || head == HeadType::X) {
    out.num_anchors = dims[1];
    out.channel_dim = dims[2];
    out.channel_first = false;
  } else {
    if (dims[1] < dims[2]) {
      out.channel_dim = dims[1];
      out.num_anchors = dims[2];
      out.channel_first = true;
    } else {
      out.num_anchors = dims[1];
      out.channel_dim = dims[2];
      out.channel_first = false;
    }
  }
  return true;
}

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

  virtual ~YoloTaskBase() { destroy_timing_events(); }

  virtual TaskType task_type() const override { return config_.task; }

  virtual InferTiming last_timing() const override { return last_timing_; }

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
  void init_timing_events() {
    if (!ev_start_) yoloCheckRuntime(cudaEventCreate(&ev_start_));
    if (!ev_pre_) yoloCheckRuntime(cudaEventCreate(&ev_pre_));
    if (!ev_infer_) yoloCheckRuntime(cudaEventCreate(&ev_infer_));
    if (!ev_post_) yoloCheckRuntime(cudaEventCreate(&ev_post_));
  }

  void destroy_timing_events() {
    if (ev_start_) {
      cudaEventDestroy(ev_start_);
      ev_start_ = nullptr;
    }
    if (ev_pre_) {
      cudaEventDestroy(ev_pre_);
      ev_pre_ = nullptr;
    }
    if (ev_infer_) {
      cudaEventDestroy(ev_infer_);
      ev_infer_ = nullptr;
    }
    if (ev_post_) {
      cudaEventDestroy(ev_post_);
      ev_post_ = nullptr;
    }
  }

  void record_stage_start(cudaStream_t stream) {
    yoloCheckRuntime(cudaEventRecord(ev_start_, stream));
  }
  void record_stage_pre(cudaStream_t stream) {
    yoloCheckRuntime(cudaEventRecord(ev_pre_, stream));
  }
  void record_stage_infer(cudaStream_t stream) {
    yoloCheckRuntime(cudaEventRecord(ev_infer_, stream));
  }
  void record_stage_post(cudaStream_t stream) {
    yoloCheckRuntime(cudaEventRecord(ev_post_, stream));
  }

  void finalize_timing(const std::chrono::steady_clock::time_point &wall_start,
                       float cpu_post_ms) {
    float pre_ms = 0.0f;
    float inf_ms = 0.0f;
    float gpu_post_ms = 0.0f;
    yoloCheckRuntime(cudaEventElapsedTime(&pre_ms, ev_start_, ev_pre_));
    yoloCheckRuntime(cudaEventElapsedTime(&inf_ms, ev_pre_, ev_infer_));
    yoloCheckRuntime(cudaEventElapsedTime(&gpu_post_ms, ev_infer_, ev_post_));
    auto wall_end = std::chrono::steady_clock::now();
    float wall_ms =
        std::chrono::duration<float, std::milli>(wall_end - wall_start).count();

    last_timing_.preprocess_ms = pre_ms;
    last_timing_.infer_ms = inf_ms;
    last_timing_.postprocess_ms = gpu_post_ms + cpu_post_ms;
    last_timing_.total_ms = wall_ms;
  }

  bool init_common(const ModelConfig &config, int expected_outputs) {
    config_ = config;
    init_timing_events();
    trt_ = trt::load(config.engine_file);
    if (trt_ == nullptr) return false;
    trt_->print();

    int num_bindings = trt_->num_bindings();
    input_binding_index_ = -1;
    output_binding_indices_.clear();
    for (int i = 0; i < num_bindings; ++i) {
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

    if (config.head == HeadType::X) {
      normalize_ = Norm::None();
    } else {
      normalize_ = Norm::alpha_beta(1.0f / 255.0f, 0.0f, ChannelType::SwapRB);
    }
    return true;
  }

  bool validate_images(const std::vector<Image> &images) const {
    for (size_t i = 0; i < images.size(); ++i) {
      if ((images[i].bgrptr == nullptr && images[i].gpu_bgrptr == nullptr) ||
          images[i].width <= 0 || images[i].height <= 0) {
        INFO("Invalid input image at index %zu: host=%p, gpu=%p, w=%d, h=%d", i,
             images[i].bgrptr, images[i].gpu_bgrptr, images[i].width, images[i].height);
        return false;
      }
    }
    return true;
  }

  bool prepare_batch(int num_image, int &infer_batch_size) {
    auto input_dims = trt_->static_dims(input_binding_index_);
    infer_batch_size = input_dims[0];
    if (infer_batch_size != num_image) {
      if (isdynamic_model_) {
        infer_batch_size = num_image;
        input_dims[0] = num_image;
        if (!trt_->set_run_dims(input_binding_index_, input_dims)) return false;
      } else {
        if (infer_batch_size < num_image) {
          INFO("Static shape model batch[%d] < num_image[%d].", infer_batch_size, num_image);
          return false;
        }
      }
    }
    return true;
  }

  void ensure_input_buffers(int batch_size) {
    size_t input_numel =
        static_cast<size_t>(network_input_width_) * network_input_height_ * 3;
    input_buffer_.gpu(static_cast<size_t>(batch_size) * input_numel);
    if (static_cast<int>(preprocess_buffers_.size()) < batch_size) {
      for (int i = static_cast<int>(preprocess_buffers_.size()); i < batch_size; ++i) {
        preprocess_buffers_.push_back(std::make_shared<trt::Memory<unsigned char>>());
      }
    }
  }

  void run_preprocess_batch(const std::vector<Image> &images, std::vector<AffineMatrix> &affines,
                            cudaStream_t stream) {
    affines.resize(images.size());
    for (size_t i = 0; i < images.size(); ++i) {
      preprocess_image(static_cast<int>(i), images[i], input_buffer_.gpu(), network_input_width_,
                       network_input_height_, normalize_, preprocess_buffers_[i], affines[i],
                       stream);
    }
  }
};

}  // namespace yolo

#endif  // __YOLO_TASK_BASE_CUH__
