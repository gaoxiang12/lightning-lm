#include "core/lio/pointcloud_preprocess.h"

#include <cmath>
#include <iostream>

using namespace lightning;

int main() {
    for (int mode = 0; mode < 3; ++mode) {
        auto msg = std::make_shared<livox_ros_driver2::msg::CustomMsg>();
        msg->point_num = 11;
        msg->points.resize(msg->point_num);
        for (uint32_t i = 0; i < msg->point_num; ++i) {
            msg->points[i].offset_time = i * 10000000;
            msg->points[i].x = i + 1;
        }
        if (mode == 1) msg->points.back().x = 0;  // blind zone
        if (mode == 2) std::swap(msg->points[8].offset_time, msg->points[10].offset_time);

        PointCloudPreprocess preprocess;
        preprocess.Set(LidarType::AVIA, 0.5, 2);
        CloudPtr cloud(new PointCloudType);
        preprocess.Process(msg, cloud);
        const double duration = PointCloudPreprocess::LivoxScanDuration(*msg);
        if (cloud->empty() || cloud->back().time != (mode ? 80 : 100)) return 1;
        std::cout << "last retained (ms)=" << cloud->back().time << " duration (s)=" << duration << std::endl;
        if (std::abs(duration - 0.1) > 1e-9) return 1;
    }
    return 0;
}
