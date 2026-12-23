#include "common/options.h"
#include "core/lightning_math.hpp"
#include "core/lio/imu_processing.hpp"
using namespace lightning;

IMUPtr Sample(double t, double yaw_rate) {
    auto imu = std::make_shared<IMU>();
    imu->timestamp = t;
    imu->angular_velocity.z() = yaw_rate;
    imu->linear_acceleration.z() = G_m_s2;
    return imu;
}

int main() {
    ImuProcess proc;
    ESKF kf;
    CloudPtr out;
    proc.SetAccCov(Vec3d::Constant(0.1));
    proc.SetGyrCov(Vec3d::Constant(0.1));
    MeasureGroup init;
    init.lidar_end_time_ = 1.0;
    for (int i = -20; i <= 0; ++i) init.imu_.push_back(Sample(1.0 + i * 0.005, 0));
    proc.Process(init, kf, out);
    proc.SetUseIMUFilter(false);
    MeasureGroup first;
    first.scan_.reset(new PointCloudType);
    first.lidar_begin_time_ = 1.0;
    first.lidar_end_time_ = 1.1;
    for (int i = 1; i <= 10; ++i) first.imu_.push_back(Sample(1.0 + i * 0.01, 1));
    proc.Process(first, kf, out);
    MeasureGroup m;
    m.lidar_begin_time_ = 1.105;
    m.lidar_end_time_ = 1.125;
    m.imu_ = {Sample(1.110, 1), Sample(1.120, 1)};
    m.scan_.reset(new PointCloudType);
    for (float ms : {0.f, 1.f, 20.f}) {
        PointType p{};
        p.x = 10;
        p.time = ms;
        m.scan_->push_back(p);
    }
    proc.Process(m, kf, out);
    const auto &poses = proc.GetIMUPoses();
    std::cout << "offsets=" << poses.front().offset_time << "," << poses.back().offset_time;
    double max_error = 0;
    for (const auto &p : *out) {
        double angle = (p.time - 20) * 0.001;
        double error = std::hypot(p.x - 10 * std::cos(angle), p.y - 10 * std::sin(angle));
        std::cout << " error_m=" << error;
        max_error = std::max(error, max_error);
    }
    std::cout << std::endl;
    const double start = poses.front().offset_time, end = poses.back().offset_time;
    // Exercise Process directly with an out-of-contract future sample.
    MeasureGroup future;
    future.scan_.reset(new PointCloudType);
    future.lidar_begin_time_ = 1.125;
    future.lidar_end_time_ = 1.140;
    future.imu_ = {Sample(1.130, 1), Sample(1.145, 1)};
    proc.Process(future, kf, out);
    std::cout << "state time=" << kf.GetX().timestamp_ << std::endl;
    return std::abs(kf.GetX().timestamp_ - 1.145) > 1e-9 || max_error > 1e-5 || std::abs(start + 0.005) > 1e-9 ||
           std::abs(end - 0.020) > 1e-9;
}
