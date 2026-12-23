#include <glog/logging.h>

#include <cmath>
#include <iostream>

#include "core/lio/imu_filter.h"

using namespace lightning;

int main() {
    IMUFilter filter;
    IMU sample;
    sample.linear_acceleration = Vec3d(1, 2, 3);
    double peak = 0;
    for (int i = 0; i < 120; ++i) {
        sample.timestamp = 1 + i * 0.005;
        sample.angular_velocity = i == 102 ? Vec3d(9, -9, 9) : Vec3d(0, 0, 0);
        const auto out = filter.Filter(sample);
        if (out.timestamp != sample.timestamp || out.linear_acceleration != sample.linear_acceleration ||
            !out.angular_velocity.allFinite()) return 1;
        peak = std::max(peak, out.angular_velocity.cwiseAbs().maxCoeff());
    }

    // A five-point median followed by a three-point mean delays a linear ramp by three samples.
    IMUFilter ramp;
    double error = 0;
    for (int i = 0; i < 200; ++i) {
        sample.timestamp = 2 + i * 0.005;
        sample.angular_velocity = Vec3d(0.005 * i, -0.005 * i, 0.25);
        const auto out = ramp.Filter(sample);
        if (!out.angular_velocity.allFinite()) return 1;
        if (i >= 10) {
            const double expected = (i - 3) * 0.005;
            error = std::max(error, (out.angular_velocity - Vec3d(expected, -expected, 0.25)).cwiseAbs().maxCoeff());
        }
    }

    // A sustained change must eventually pass even when the spike detector is active.
    IMUFilter step;
    int first_response = -1;
    double last = 0, max_delta = 0;
    for (int i = 0; i < 320; ++i) {
        sample.timestamp = 4 + i * 0.005;
        sample.angular_velocity = Vec3d(0, 0, i < 110 ? 0 : 2);
        const auto out = step.Filter(sample);
        if (!out.angular_velocity.allFinite()) return 1;
        max_delta = std::max(max_delta, std::abs(out.angular_velocity.z() - last));
        last = out.angular_velocity.z();
        if (first_response < 0 && last > 0) first_response = i;
    }
    std::cout << "peak=" << peak << " ramp_error=" << error << " step_final=" << last
              << " first_response=" << first_response << " max_delta=" << max_delta << std::endl;
    return first_response != 114 || peak > 1e-12 || error > 1e-12 || std::abs(last - 2) > 1e-12 || max_delta > 0.015000001;
}
