#include "yolo.hpp"

#include "infer.hpp"

namespace yolo {

using namespace std;

const char *type_name(Type type) {
  switch (type) {
    case Type::V3:
      return "YoloV3";
    case Type::V5:
      return "YoloV5";
    case Type::X:
      return "YoloX";
    case Type::V8:
      return "YoloV8";
    case Type::V10:
      return "YoloV10";
    case Type::V11:
      return "YoloV11";
    case Type::V12:
      return "YoloV12";
    case Type::V13:
      return "YoloV13";
    case Type::V26:
      return "YoloV26";
    default:
      return "Unknown";
  }
}

static bool legacy_type_to_version(Type type, ModelVersion &version) {
  switch (type) {
    case Type::V3:
      version = ModelVersion::V3;
      return true;
    case Type::V5:
      version = ModelVersion::V5;
      return true;
    case Type::X:
      version = ModelVersion::X;
      return true;
    case Type::V8:
      version = ModelVersion::V8;
      return true;
    case Type::V10:
      version = ModelVersion::V10;
      return true;
    case Type::V11:
      version = ModelVersion::V11;
      return true;
    case Type::V12:
      version = ModelVersion::V12;
      return true;
    case Type::V13:
      version = ModelVersion::V13;
      return true;
    case Type::V26:
      version = ModelVersion::V26;
      return true;
    default:
      return false;
  }
}

class LegacyDetectAdapter : public Infer {
 public:
  explicit LegacyDetectAdapter(std::shared_ptr<ITaskInfer> impl) : impl_(std::move(impl)) {}

  virtual BoxArray forward(const Image &image, void *stream = nullptr) override {
    auto out = forwards({image}, stream);
    if (out.empty()) return {};
    return out[0];
  }

  virtual std::vector<BoxArray> forwards(const std::vector<Image> &images,
                                         void *stream = nullptr) override {
    auto frames = impl_->forwards(images, stream);
    std::vector<BoxArray> results;
    results.reserve(frames.size());
    for (const auto &frame : frames) {
      BoxArray arr;
      arr.reserve(frame.objects.size());
      for (const auto &obj : frame.objects) {
        arr.emplace_back(obj.left, obj.top, obj.right, obj.bottom, obj.confidence,
                         obj.class_label);
      }
      results.emplace_back(std::move(arr));
    }
    return results;
  }

 private:
  std::shared_ptr<ITaskInfer> impl_;
};

std::shared_ptr<Infer> load(const std::string &engine_file, Type type, float confidence_threshold,
                            float nms_threshold) {
  ModelVersion version;
  if (!legacy_type_to_version(type, version)) {
    INFO("Unsupport type %d", static_cast<int>(type));
    return nullptr;
  }

  ModelConfig cfg;
  cfg.engine_file = engine_file;
  cfg.version = version;
  cfg.task = TaskType::Detect;
  cfg.layout = OutputLayout::Auto;
  cfg.confidence_threshold = confidence_threshold;
  cfg.nms_threshold = nms_threshold;

  auto task = load(cfg);
  if (!task) return nullptr;
  return std::make_shared<LegacyDetectAdapter>(std::move(task));
}

std::tuple<uint8_t, uint8_t, uint8_t> hsv2bgr(float h, float s, float v) {
  const int h_i = static_cast<int>(h * 6);
  const float f = h * 6 - h_i;
  const float p = v * (1 - s);
  const float q = v * (1 - f * s);
  const float t = v * (1 - (1 - f) * s);
  float r, g, b;
  switch (h_i) {
    case 0:
      r = v, g = t, b = p;
      break;
    case 1:
      r = q, g = v, b = p;
      break;
    case 2:
      r = p, g = v, b = t;
      break;
    case 3:
      r = p, g = q, b = v;
      break;
    case 4:
      r = t, g = p, b = v;
      break;
    case 5:
      r = v, g = p, b = q;
      break;
    default:
      r = 1, g = 1, b = 1;
      break;
  }
  return make_tuple(static_cast<uint8_t>(b * 255), static_cast<uint8_t>(g * 255),
                    static_cast<uint8_t>(r * 255));
}

std::tuple<uint8_t, uint8_t, uint8_t> random_color(int id) {
  float h_plane = ((((unsigned int)id << 2) ^ 0x937151) % 100) / 100.0f;
  float s_plane = ((((unsigned int)id << 3) ^ 0x315793) % 100) / 100.0f;
  return hsv2bgr(h_plane, s_plane, 1);
}

}  // namespace yolo
