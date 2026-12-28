#include <cassert>
#include <cmath>
#include <iostream>
#include <omp.h>
#include "core/localization/lidar_loc/pclomp/ndt_omp_impl.hpp"
#include "core/localization/lidar_loc/pclomp/voxel_grid_covariance_omp_impl.hpp"

namespace {
using Point = pcl::PointXYZ;
using Cloud = pcl::PointCloud<Point>;
using V6 = Eigen::Matrix<double, 6, 1>;
using M6 = Eigen::Matrix<double, 6, 6>;

class Probe : public pclomp::NormalDistributionsTransform<Point, Point> {
 public:
  void CheckSearch(double minimum, double maximum) {
    setNumThreads(1);
    auto target = Cloud::Ptr(new Cloud);
    for (int i = 0; i < 100; ++i) target->push_back(Point(0, 0, 0));
    AddTarget(target);
    ComputeTargetGrids();
    auto source = Cloud::Ptr(new Cloud);
    source->push_back(Point(-.025f, 0, 0));
    setInputSource(source);
    Cloud moved = *source;
    V6 p = V6::Zero(), dir = V6::Unit(0), gradient;
    M6 hessian;
    const double initial = computeDerivatives(gradient, hessian, moved, p, true);
    double score = initial;
    // A 10 cm trial overshoots a target just 2.5 cm away.
    const double step = computeStepLengthMT(p, dir, .1, maximum, minimum, score, gradient, hessian, moved);
    std::cout << "trial step: " << step << ", score: " << initial << " -> " << score << std::endl;
    if (minimum >= .1) assert(step == minimum);
    else assert(step > 0 && step < .05 && score > initial);
    assert(std::abs(moved.front().x - (step - .025)) < 1.e-6);
    V6 check_gradient;
    M6 check_hessian;
    p += dir * step;
    const double check_score = computeDerivatives(check_gradient, check_hessian, moved, p, true);
    assert(std::abs(check_score - score) < 1.e-7);
    assert(gradient.isApprox(check_gradient) && hessian.isApprox(check_hessian));
    assert(hessian.norm() > 0.);
  }
};
}  // namespace

int main() {
  Probe().CheckSearch(.001, .1);
  Probe().CheckSearch(.1, .1);
  Probe().CheckSearch(.1, .2);
}
