// Standalone regression (Ubuntu 24.04, ROS Jazzy), run from the repository root:
// g++ -std=c++17 -I src -I thirdparty -I/usr/include/{eigen3,pcl-1.14} $(printf -- '-I%s ' /opt/ros/jazzy/include/*/) tests/eskf_covariance.cpp src/core/lio/eskf.cc src/common/nav_state.cc -lglog -lfmt -o /tmp/eskf_covariance && /tmp/eskf_covariance
#include "core/lio/eskf.hpp"
#include <Eigen/Eigenvalues>
#include <cmath>
#include <iostream>

int main() {
    using Filter = lightning::ESKF;
    using Cov = Filter::CovType;
    Filter::Options options{};
    options.predict_cov_inflation_ = 1.0;
    const double floor = options.min_cov_diag_;
    bool passed = true;
    auto check = [&](const char* name, double a, double b, double c, double expected_cross) {
        Cov input = Cov::Identity();
        input(0, 0) = a;
        input(1, 1) = b;
        input(0, 1) = input(1, 0) = c;
        Filter filter({}, input);
        filter.Init(options);
        // Zero elapsed time isolates the production covariance limiter.
        filter.Predict(0, Filter::ProcessNoiseType::Zero(), Eigen::Vector3d::Zero(), Eigen::Vector3d::Zero());
        const Cov& p = filter.GetP();
        Cov expected = input;
        expected.diagonal() = input.diagonal().cwiseMax(floor).cwiseMin(100.0);
        expected(0, 1) = expected(1, 0) = expected_cross;
        Eigen::SelfAdjointEigenSolver<Cov> solver(p, Eigen::EigenvaluesOnly);
        const double min_ev = solver.eigenvalues().minCoeff();
        const double rho = p(0, 1) / std::sqrt(p(0, 0) * p(1, 1));
        std::cout << name << ": cross=" << p(0, 1) << " rho=" << rho << " min_ev=" << min_ev << '\n';
        passed &= solver.info() == Eigen::Success && p.allFinite() && min_ev >= -1e-12 &&
                  p.isApprox(p.transpose(), 1e-14) && p.diagonal().maxCoeff() <= 100.0 &&
                  p.diagonal().minCoeff() >= floor && (p - expected).cwiseAbs().maxCoeff() < 1e-12 &&
                  std::abs(rho - c / std::sqrt(a * b)) < 1e-12;
    };
    check("single", 400, 1, 18, 9);
    check("roundoff", 105, 1, 0, 0);
    check("multiple", 400, 900, -300, -50);
    check("unchanged", 100, 4, 3, 3);
    check("singular", 400, 1, 20, 10);
    check("floor", floor / 2, floor, 0, 0);
    return passed ? 0 : 1;
}
