#ifndef __YOLO_TASK_CREATORS_HPP__
#define __YOLO_TASK_CREATORS_HPP__

#include <memory>

#include "tasks/yolo_types.hpp"

namespace yolo {

std::shared_ptr<ITaskInfer> create_detect_task(const ModelConfig &config);
std::shared_ptr<ITaskInfer> create_segment_task(const ModelConfig &config);
std::shared_ptr<ITaskInfer> create_pose_task(const ModelConfig &config);
std::shared_ptr<ITaskInfer> create_obb_task(const ModelConfig &config);
std::shared_ptr<ITaskInfer> create_depth_task(const ModelConfig &config);

}  // namespace yolo

#endif  // __YOLO_TASK_CREATORS_HPP__
