#ifndef __YOLO_HPP__
#define __YOLO_HPP__

#include <cstdint>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "tasks/yolo_types.hpp"

namespace yolo {

// Legacy detection-only enum & API preserved for full backward compatibility.
enum class Type : int {
  V5 = 0,
  X = 1,
  V3 = 2,
  V8 = 5,
  V10 = 7,
  V11 = 8,
  V12 = 9,
  V13 = 10,
  V26 = 11,
};

struct Box {
  float left, top, right, bottom, confidence;
  int class_label;
  Box() = default;
  Box(float left, float top, float right, float bottom, float confidence, int class_label)
      : left(left),
        top(top),
        right(right),
        bottom(bottom),
        confidence(confidence),
        class_label(class_label) {}
};

typedef std::vector<Box> BoxArray;

class Infer {
 public:
  virtual ~Infer() = default;
  virtual BoxArray forward(const Image &image, void *stream = nullptr) = 0;
  virtual std::vector<BoxArray> forwards(const std::vector<Image> &images,
                                         void *stream = nullptr) = 0;
};

std::shared_ptr<Infer> load(const std::string &engine_file, Type type,
                            float confidence_threshold = 0.25f, float nms_threshold = 0.5f);

const char *type_name(Type type);
std::tuple<uint8_t, uint8_t, uint8_t> hsv2bgr(float h, float s, float v);
std::tuple<uint8_t, uint8_t, uint8_t> random_color(int id);

}  // namespace yolo

#endif  // __YOLO_HPP__
