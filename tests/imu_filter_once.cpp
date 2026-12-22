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
    proc.SetUseIMUFilter(true);
    IMUFilter reference;
    double previous = reference.Filter(*init.imu_.back()).angular_velocity.z();
    double max_error = 0;
    std::vector<std::pair<IMUPtr, double>> inputs;
    for (int frame = 0; frame < 2; ++frame) {
        MeasureGroup m;
        m.scan_.reset(new PointCloudType);
        m.lidar_begin_time_ = 1.0 + frame * 0.05;
        std::vector<double> rates;
        for (int i = 1; i <= 10; ++i) {
            const double rate = 0.01 * (10 * frame + i);
            auto sample = Sample(m.lidar_begin_time_ + i * 0.005, rate);
            inputs.emplace_back(sample, rate);
            m.imu_.push_back(sample);
            const double current = reference.Filter(*sample).angular_velocity.z();
            rates.push_back(0.5 * (previous + current));
            previous = current;
        }
        m.lidar_end_time_ = m.imu_.back()->timestamp;
        proc.Process(m, kf, out);
        const auto &poses = proc.GetIMUPoses();
        if (poses.size() != rates.size() + 1) return 2;
        for (size_t i = 0; i < rates.size(); ++i)
            max_error = std::max(max_error, std::abs(poses[i+1].gyr.z() - rates[i]));
    }
    int changed = 0;
    for (const auto &[sample, rate] : inputs) changed += sample->angular_velocity.z() != rate;
    std::cout << "changed=" << changed << " max_rate_error=" << max_error << std::endl;
    return changed || max_error > 1e-10;
}
