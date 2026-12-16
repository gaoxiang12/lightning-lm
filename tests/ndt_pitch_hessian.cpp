#include "core/localization/lidar_loc/pclomp/ndt_omp.h"

#include <iostream>

class TestNdt : public pclomp::NormalDistributionsTransform<pcl::PointXYZ, pcl::PointXYZ> {
 public:
  bool check(double pitch, Eigen::Vector3d point) {
    Eigen::Matrix<double, 6, 1> pose;
    pose << 0, 0, 0, 0.31, pitch, -0.47;
    computeAngleDerivatives(pose);
    Eigen::Matrix<float, 4, 6> jf;
    Eigen::Matrix<float, 24, 6> hf;
    Eigen::Matrix<double, 3, 6> jd;
    Eigen::Matrix<double, 18, 6> hd;
    computePointDerivatives(point, jf, hf);
    computePointDerivatives(point, jd, hd);

    auto rotate = [&](double y) -> Eigen::Vector3d {
      return Eigen::AngleAxisd(pose[3], Eigen::Vector3d::UnitX()) * Eigen::AngleAxisd(y, Eigen::Vector3d::UnitY()) *
             Eigen::AngleAxisd(pose[5], Eigen::Vector3d::UnitZ()) * point;
    };
    constexpr double h = 1e-4;
    const Eigen::Vector3d expected = (rotate(pitch + h) - 2 * rotate(pitch) + rotate(pitch - h)) / (h * h);
    // Pitch is parameter 4; the float path pads each XYZ block to four rows.
    const double ef = (hf.block<3, 1>(16, 4).cast<double>() - expected).norm();
    const double ed = (hd.block<3, 1>(12, 4) - expected).norm();
    std::cout << "pitch=" << pitch << " float error=" << ef << " double error=" << ed << '\n';
    return ef < 1e-6 && ed < 1e-6;
  }
};

int main() {
  TestNdt ndt;
  const bool positive = ndt.check(0.42, {1.2, -0.7, 2.3});
  const bool negative = ndt.check(-0.64, {-0.8, 1.4, -1.7});
  return positive && negative ? 0 : 1;
}
