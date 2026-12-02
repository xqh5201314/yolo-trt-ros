
#include <NvInfer.h>
#include <NvInferVersion.h>
#include <cuda_runtime.h>
#include <stdarg.h>

#include <fstream>
#include <limits>
#include <numeric>
#include <sstream>
#include <unordered_map>

#include "infer.hpp"

namespace trt {

using namespace std;
using namespace nvinfer1;

#if NV_TENSORRT_MAJOR != 8 && NV_TENSORRT_MAJOR != 10
#error "This project supports TensorRT 8 and TensorRT 10 only."
#endif

#ifdef YOLO_TENSORRT_VERSION_MAJOR
static_assert(YOLO_TENSORRT_VERSION_MAJOR == NV_TENSORRT_MAJOR,
              "CMake selected a different TensorRT version than the included headers.");
#endif

#ifdef YOLO_CUDA_VERSION_MAJOR
static_assert(YOLO_CUDA_VERSION_MAJOR == CUDART_VERSION / 1000,
              "CMake selected a different CUDA version than the included headers.");
#endif

#define checkRuntime(call)                                                                 \
  do {                                                                                     \
    auto ___call__ret_code__ = (call);                                                     \
    if (___call__ret_code__ != cudaSuccess) {                                              \
      INFO("CUDA Runtime error💥 %s # %s, code = %s [ %d ]", #call,                         \
           cudaGetErrorString(___call__ret_code__), cudaGetErrorName(___call__ret_code__), \
           ___call__ret_code__);                                                           \
      abort();                                                                             \
    }                                                                                      \
  } while (0)

#define checkKernel(...)                 \
  do {                                   \
    { (__VA_ARGS__); }                   \
    checkRuntime(cudaPeekAtLastError()); \
  } while (0)

#define Assert(op)                 \
  do {                             \
    bool cond = !(!(op));          \
    if (!cond) {                   \
      INFO("Assert failed, " #op); \
      abort();                     \
    }                              \
  } while (0)

#define Assertf(op, ...)                             \
  do {                                               \
    bool cond = !(!(op));                            \
    if (!cond) {                                     \
      INFO("Assert failed, " #op " : " __VA_ARGS__); \
      abort();                                       \
    }                                                \
  } while (0)

static string file_name(const string &path, bool include_suffix) {
  if (path.empty()) return "";

  int p = path.rfind('/');
  int e = path.rfind('\\');
  p = std::max(p, e);
  p += 1;

  // include suffix
  if (include_suffix) return path.substr(p);

  int u = path.rfind('.');
  if (u == -1) return path.substr(p);

  if (u <= p) u = path.size();
  return path.substr(p, u - p);
}

void __log_func(const char *file, int line, const char *fmt, ...) {
  va_list vl;
  va_start(vl, fmt);
  char buffer[2048];
  string filename = file_name(file, true);
  int n = snprintf(buffer, sizeof(buffer), "[%s:%d]: ", filename.c_str(), line);
  vsnprintf(buffer + n, sizeof(buffer) - n, fmt, vl);
  fprintf(stdout, "%s\n", buffer);
}

static std::string format_shape(const Dims &shape) {
  stringstream output;
  for (int i = 0; i < shape.nbDims; ++i) {
    if (i != 0) output << 'x';
    output << shape.d[i];
  }
  return output.str();
}

static std::vector<int> dims_to_vector(const Dims &dims) {
  if (dims.nbDims < 0) return {};

  std::vector<int> output;
  output.reserve(dims.nbDims);
  for (int i = 0; i < dims.nbDims; ++i) {
    auto value = dims.d[i];
    if (value < std::numeric_limits<int>::min() ||
        value > std::numeric_limits<int>::max()) {
      INFO("Tensor dimension is outside the range supported by this application.");
      return {};
    }
    output.emplace_back(static_cast<int>(value));
  }
  return output;
}

static bool vector_to_dims(const std::vector<int> &shape, Dims &dims) {
  if (shape.size() > static_cast<size_t>(Dims::MAX_DIMS)) {
    INFO("Invalid tensor rank: %zu, maximum supported rank is %d.", shape.size(),
         Dims::MAX_DIMS);
    return false;
  }

  dims = Dims{};
  dims.nbDims = static_cast<int32_t>(shape.size());
  for (size_t i = 0; i < shape.size(); ++i) dims.d[i] = shape[i];
  return true;
}

Timer::Timer() {
  checkRuntime(cudaEventCreate((cudaEvent_t *)&start_));
  checkRuntime(cudaEventCreate((cudaEvent_t *)&stop_));
}

Timer::~Timer() {
  checkRuntime(cudaEventDestroy((cudaEvent_t)start_));
  checkRuntime(cudaEventDestroy((cudaEvent_t)stop_));
}

void Timer::start(void *stream) {
  stream_ = stream;
  checkRuntime(cudaEventRecord((cudaEvent_t)start_, (cudaStream_t)stream_));
}

float Timer::stop(const char *prefix, bool print) {
  checkRuntime(cudaEventRecord((cudaEvent_t)stop_, (cudaStream_t)stream_));
  checkRuntime(cudaEventSynchronize((cudaEvent_t)stop_));

  float latency = 0;
  checkRuntime(cudaEventElapsedTime(&latency, (cudaEvent_t)start_, (cudaEvent_t)stop_));

  if (print) {
    printf("[%s]: %.5f ms\n", prefix, latency);
  }
  return latency;
}

BaseMemory::BaseMemory(void *cpu, size_t cpu_bytes, void *gpu, size_t gpu_bytes) {
  reference(cpu, cpu_bytes, gpu, gpu_bytes);
}

void BaseMemory::reference(void *cpu, size_t cpu_bytes, void *gpu, size_t gpu_bytes) {
  release();

  if (cpu == nullptr || cpu_bytes == 0) {
    cpu = nullptr;
    cpu_bytes = 0;
  }

  if (gpu == nullptr || gpu_bytes == 0) {
    gpu = nullptr;
    gpu_bytes = 0;
  }

  this->cpu_ = cpu;
  this->cpu_capacity_ = cpu_bytes;
  this->cpu_bytes_ = cpu_bytes;
  this->gpu_ = gpu;
  this->gpu_capacity_ = gpu_bytes;
  this->gpu_bytes_ = gpu_bytes;

  this->owner_cpu_ = !(cpu && cpu_bytes > 0);
  this->owner_gpu_ = !(gpu && gpu_bytes > 0);
}

BaseMemory::~BaseMemory() { release(); }

void *BaseMemory::gpu_realloc(size_t bytes) {
  if (gpu_capacity_ < bytes) {
    release_gpu();

    gpu_capacity_ = bytes;
    owner_gpu_ = true;
    checkRuntime(cudaMalloc(&gpu_, bytes));
    // checkRuntime(cudaMemset(gpu_, 0, size));
  }
  gpu_bytes_ = bytes;
  return gpu_;
}

void *BaseMemory::cpu_realloc(size_t bytes) {
  if (cpu_capacity_ < bytes) {
    release_cpu();

    cpu_capacity_ = bytes;
    owner_cpu_ = true;
    checkRuntime(cudaMallocHost(&cpu_, bytes));
    Assert(cpu_ != nullptr);
    // memset(cpu_, 0, size);
  }
  cpu_bytes_ = bytes;
  return cpu_;
}

void BaseMemory::release_cpu() {
  if (cpu_) {
    if (owner_cpu_) {
      checkRuntime(cudaFreeHost(cpu_));
    }
    cpu_ = nullptr;
  }
  cpu_capacity_ = 0;
  cpu_bytes_ = 0;
  owner_cpu_ = true;
}

void BaseMemory::release_gpu() {
  if (gpu_) {
    if (owner_gpu_) {
      checkRuntime(cudaFree(gpu_));
    }
    gpu_ = nullptr;
  }
  gpu_capacity_ = 0;
  gpu_bytes_ = 0;
  owner_gpu_ = true;
}

void BaseMemory::release() {
  release_cpu();
  release_gpu();
}

class __native_nvinfer_logger : public ILogger {
 public:
  virtual void log(Severity severity, const char *msg) noexcept override {
    if (severity == Severity::kINTERNAL_ERROR) {
      INFO("NVInfer INTERNAL_ERROR: %s", msg);
      abort();
    } else if (severity == Severity::kERROR) {
      INFO("NVInfer: %s", msg);
    }
    // else  if (severity == Severity::kWARNING) {
    //     INFO("NVInfer: %s", msg);
    // }
    // else  if (severity == Severity::kINFO) {
    //     INFO("NVInfer: %s", msg);
    // }
    // else {
    //     INFO("%s", msg);
    // }
  }
};
static __native_nvinfer_logger gLogger;

template <typename _T>
static void destroy_nvidia_pointer(_T *ptr) {
  if (ptr == nullptr) return;
#if NV_TENSORRT_MAJOR >= 10
  delete ptr;
#else
  ptr->destroy();
#endif
}

static std::vector<uint8_t> load_file(const string &file) {
  ifstream in(file, ios::in | ios::binary);
  if (!in.is_open()) return {};

  in.seekg(0, ios::end);
  std::streampos length = in.tellg();
  if (length <= 0) return {};

  std::vector<uint8_t> data(static_cast<size_t>(length));
  in.seekg(0, ios::beg);
  if (!in.read(reinterpret_cast<char *>(data.data()), length)) return {};
  return data;
}

class __native_engine_context {
 public:
  virtual ~__native_engine_context() { destroy(); }

  bool construct(const void *pdata, size_t size) {
    destroy();

    if (pdata == nullptr || size == 0) return false;

    runtime_ = shared_ptr<IRuntime>(createInferRuntime(gLogger), destroy_nvidia_pointer<IRuntime>);
    if (runtime_ == nullptr) return false;

#if NV_TENSORRT_MAJOR >= 10
    engine_ = shared_ptr<ICudaEngine>(runtime_->deserializeCudaEngine(pdata, size),
                                      destroy_nvidia_pointer<ICudaEngine>);
#else
    engine_ = shared_ptr<ICudaEngine>(runtime_->deserializeCudaEngine(pdata, size, nullptr),
                                      destroy_nvidia_pointer<ICudaEngine>);
#endif
    if (engine_ == nullptr) return false;

    context_ = shared_ptr<IExecutionContext>(engine_->createExecutionContext(),
                                             destroy_nvidia_pointer<IExecutionContext>);
    return context_ != nullptr;
  }

 private:
  void destroy() {
    context_.reset();
    engine_.reset();
    runtime_.reset();
  }

 public:
  shared_ptr<IExecutionContext> context_;
  shared_ptr<ICudaEngine> engine_;
  shared_ptr<IRuntime> runtime_ = nullptr;
};

class InferImpl : public Infer {
 public:
  shared_ptr<__native_engine_context> context_;
  unordered_map<string, int> binding_name_to_index_;
  vector<string> tensor_names_;

  virtual ~InferImpl() = default;

  bool construct(const void *data, size_t size) {
    context_ = make_shared<__native_engine_context>();
    if (!context_->construct(data, size)) {
      return false;
    }

    setup();
    return true;
  }

  bool load(const string &file) {
    auto data = load_file(file);
    if (data.empty()) {
      INFO("An empty file has been loaded. Please confirm your file path: %s", file.c_str());
      return false;
    }
    return this->construct(data.data(), data.size());
  }

  void setup() {
    auto engine = this->context_->engine_;
#if NV_TENSORRT_MAJOR >= 10
    int nbBindings = engine->getNbIOTensors();
#else
    int nbBindings = engine->getNbBindings();
#endif

    binding_name_to_index_.clear();
    tensor_names_.clear();
    tensor_names_.reserve(nbBindings);
    for (int i = 0; i < nbBindings; ++i) {
#if NV_TENSORRT_MAJOR >= 10
      const char *bindingName = engine->getIOTensorName(i);
#else
      const char *bindingName = engine->getBindingName(i);
#endif
      Assertf(bindingName != nullptr, "Invalid TensorRT I/O tensor index: %d", i);
      tensor_names_.emplace_back(bindingName);
      binding_name_to_index_[bindingName] = i;
    }
  }

  const char *tensor_name(int ibinding) const {
    Assertf(ibinding >= 0 && ibinding < static_cast<int>(tensor_names_.size()),
            "Invalid TensorRT I/O tensor index: %d", ibinding);
    return tensor_names_[ibinding].c_str();
  }

  Dims engine_dims(int ibinding) const {
#if NV_TENSORRT_MAJOR >= 10
    return context_->engine_->getTensorShape(tensor_name(ibinding));
#else
    return context_->engine_->getBindingDimensions(ibinding);
#endif
  }

  Dims context_dims(int ibinding) const {
#if NV_TENSORRT_MAJOR >= 10
    return context_->context_->getTensorShape(tensor_name(ibinding));
#else
    return context_->context_->getBindingDimensions(ibinding);
#endif
  }

  virtual int index(const std::string &name) override {
    auto iter = binding_name_to_index_.find(name);
    Assertf(iter != binding_name_to_index_.end(), "Can not found the binding name: %s",
            name.c_str());
    return iter->second;
  }

  virtual bool forward(const std::vector<void *> &bindings, void *stream,
                       void *input_consum_event) override {
    if (bindings.size() != tensor_names_.size()) {
      INFO("Invalid number of TensorRT buffers: got %zu, expected %zu.", bindings.size(),
           tensor_names_.size());
      return false;
    }

#if NV_TENSORRT_MAJOR >= 10
    auto execution_context = this->context_->context_;
    for (size_t i = 0; i < bindings.size(); ++i) {
      if (!execution_context->setTensorAddress(tensor_names_[i].c_str(), bindings[i])) {
        INFO("Failed to set address for TensorRT tensor: %s", tensor_names_[i].c_str());
        return false;
      }
    }

    cudaEvent_t input_event = nullptr;
    if (input_consum_event != nullptr)
      input_event = *static_cast<cudaEvent_t *>(input_consum_event);
    if (!execution_context->setInputConsumedEvent(input_event)) {
      INFO("Failed to set the TensorRT input-consumed event.");
      return false;
    }
    return execution_context->enqueueV3(static_cast<cudaStream_t>(stream));
#else
    return this->context_->context_->enqueueV2(bindings.data(), static_cast<cudaStream_t>(stream),
                                               static_cast<cudaEvent_t *>(input_consum_event));
#endif
  }

  virtual std::vector<int> run_dims(const std::string &name) override {
    return run_dims(index(name));
  }

  virtual std::vector<int> run_dims(int ibinding) override {
    return dims_to_vector(context_dims(ibinding));
  }

  virtual std::vector<int> static_dims(const std::string &name) override {
    return static_dims(index(name));
  }

  virtual std::vector<int> static_dims(int ibinding) override {
    return dims_to_vector(engine_dims(ibinding));
  }

  virtual int num_bindings() override { return static_cast<int>(tensor_names_.size()); }

  virtual bool is_input(int ibinding) override {
#if NV_TENSORRT_MAJOR >= 10
    return this->context_->engine_->getTensorIOMode(tensor_name(ibinding)) ==
           TensorIOMode::kINPUT;
#else
    return this->context_->engine_->bindingIsInput(ibinding);
#endif
  }

  virtual bool set_run_dims(const std::string &name, const std::vector<int> &dims) override {
    return this->set_run_dims(index(name), dims);
  }

  virtual bool set_run_dims(int ibinding, const std::vector<int> &dims) override {
    Dims d{};
    if (!vector_to_dims(dims, d)) return false;
#if NV_TENSORRT_MAJOR >= 10
    if (!is_input(ibinding)) {
      INFO("TensorRT shape can only be set for an input tensor: %s", tensor_name(ibinding));
      return false;
    }
    return this->context_->context_->setInputShape(tensor_name(ibinding), d);
#else
    return this->context_->context_->setBindingDimensions(ibinding, d);
#endif
  }

  virtual int numel(const std::string &name) override { return numel(index(name)); }

  virtual int numel(int ibinding) override {
    auto dim = context_dims(ibinding);
    if (dim.nbDims < 0) return -1;

    int64_t count = 1;
    for (int i = 0; i < dim.nbDims; ++i) {
      if (dim.d[i] < 0) return -1;
      if (dim.d[i] != 0 && count > std::numeric_limits<int>::max() / dim.d[i]) {
        INFO("Tensor element count exceeds the range supported by this application.");
        return -1;
      }
      count *= dim.d[i];
    }
    return static_cast<int>(count);
  }

  virtual DType dtype(const std::string &name) override { return dtype(index(name)); }

  virtual DType dtype(int ibinding) override {
#if NV_TENSORRT_MAJOR >= 10
    auto data_type = this->context_->engine_->getTensorDataType(tensor_name(ibinding));
#else
    auto data_type = this->context_->engine_->getBindingDataType(ibinding);
#endif
    switch (data_type) {
      case DataType::kFLOAT:
        return DType::FLOAT;
      case DataType::kHALF:
        return DType::HALF;
      case DataType::kINT8:
        return DType::INT8;
      case DataType::kINT32:
        return DType::INT32;
      case DataType::kBOOL:
        return DType::BOOL;
      case DataType::kUINT8:
        return DType::UINT8;
      default:
        return DType::UNKNOWN;
    }
  }

  virtual bool has_dynamic_dim() override {
    // check if any input or output bindings have dynamic shapes
    // code from ChatGPT
    for (int i = 0; i < num_bindings(); ++i) {
      nvinfer1::Dims dims = engine_dims(i);
      for (int j = 0; j < dims.nbDims; ++j) {
        if (dims.d[j] == -1) return true;
      }
    }
    return false;
  }

  virtual void print() override {
    INFO("Infer %p [%s]", this, has_dynamic_dim() ? "DynamicShape" : "StaticShape");

    int num_input = 0, num_output = 0;
    for (int i = 0; i < num_bindings(); ++i)
      is_input(i) ? ++num_input : ++num_output;

    INFO("Inputs: %d", num_input);
    for (int i = 0; i < num_bindings(); ++i) {
      if (!is_input(i)) continue;
      INFO("\t%d.%s : shape {%s}", i, tensor_name(i), format_shape(engine_dims(i)).c_str());
    }

    INFO("Outputs: %d", num_output);
    for (int i = 0; i < num_bindings(); ++i) {
      if (is_input(i)) continue;
      INFO("\t%d.%s : shape {%s}", i, tensor_name(i), format_shape(engine_dims(i)).c_str());
    }
  }
};

Infer *loadraw(const std::string &file) {
  InferImpl *impl = new InferImpl();
  if (!impl->load(file)) {
    delete impl;
    impl = nullptr;
  }
  return impl;
}

std::shared_ptr<Infer> load(const std::string &file) {
  return std::shared_ptr<InferImpl>((InferImpl *)loadraw(file));
}

std::string format_shape(const std::vector<int> &shape) {
  stringstream output;
  char buf[64];
  const char *fmts[] = {"%d", "x%d"};
  for (int i = 0; i < (int)shape.size(); ++i) {
    snprintf(buf, sizeof(buf), fmts[i != 0], shape[i]);
    output << buf;
  }
  return output.str();
}
};  // namespace trt
