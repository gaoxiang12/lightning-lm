// Standalone regression for the CUDA training rasterizer, without ROS or Torch.
// Compile this with forward.cu, backward.cu and rasterizer_impl.cu in the same binary.
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <tuple>
#include "rasterizer.h"

namespace {
using CudaRasterizer::Rasterizer;
constexpr int W = 32, H = 24, N = W * H, center = W * (H / 2) + W / 2;
constexpr float fx = 25.f, fy = 27.f, tanx = W / (2 * fx), tany = H / (2 * fy);
struct Scene {
    int count = 1;
    float xyz[6] = {0, 0, 5, -0.12f, 0.09f, 6.3f};
    float scales[6] = {std::sqrt(0.144f), 0.22f, 0.20f, 0.25f, 0.49f, 0.14f};
    float rotation[8] = {0.92387953f, 0, -0.38268343f, 0, 0.96592583f, 0.25881905f, 0, 0};
    float opacity[2] = {0.3f, 0.66f};
    float mod = 1.f, shift_x = 0, shift_y = 0, fov_limit = 1.f;
    bool mip = false, rotate_camera = false;
    float depth[N] = {}, distortion[N] = {}, rgb[3 * N] = {};
};
struct Grad {
    float xyz[6], scales[6], rotation[8], opacity[2], screen[6];
    float conic[8], colors[6], cov[12], dc[6];
    float4 plane[2];
};
struct Data {
    Scene scene;
    float view[16], proj[16], background[3], dc[6], eye[3];
    int radii[2];
    float rgb[3 * N], transmission[N], depth[N], distortion[N];
    Grad grad;
};
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(cudaGetErrorString(error));
}
struct Workspace {
    char* ptr = nullptr;
    size_t capacity = 0;
    ~Workspace() { cudaFree(ptr); }
    char* operator()(size_t size) {
        if (size > capacity) {
            check(cudaFree(ptr));
            check(cudaMalloc(&ptr, size));
            capacity = size;
        }
        return ptr;
    }
};
class Runner {
    Workspace geometry, bins, image, samples;
    Data* d = nullptr;
public:
    Runner() { check(cudaMalloc(&d, sizeof(Data))); }
    ~Runner() { cudaFree(d); }
    double run(const Scene& s, Grad* result = nullptr) {
        Data h{};
        h.scene = s;
        // Rotate the camera about z and place the principal ray on an integer pixel.
        const float c = s.rotate_camera ? 0.8f : 1.f, t = s.rotate_camera ? 0.6f : 0.f;
        h.view[0] = h.view[5] = c;
        h.view[1] = t;
        h.view[4] = -t;
        h.view[10] = h.view[15] = 1;
        h.proj[0] = c / tanx;
        h.proj[4] = -t / tanx;
        h.proj[1] = t / tany;
        h.proj[5] = c / tany;
        h.proj[8] = (1.f + 2 * s.shift_x) / W;
        h.proj[9] = (1.f + 2 * s.shift_y) / H;
        h.proj[10] = h.proj[11] = 1;
        check(cudaMemcpy(d, &h, sizeof(h), cudaMemcpyHostToDevice));
        const auto& p = d->scene;
        const float lim = s.fov_limit;
        auto [rendered, buckets] = Rasterizer::forward(
            std::ref(geometry), std::ref(bins), std::ref(image), std::ref(samples),
            s.count, 0, 0, d->background, W, H, p.xyz, d->dc, nullptr, nullptr,
            p.opacity, p.scales, s.mod, p.rotation, nullptr, d->view, d->proj, d->eye,
            tanx, tany, -lim, lim, -lim, lim, false, d->rgb, d->transmission,
            d->depth, d->radii, false, false, true, s.mip, nullptr, d->distortion);
        check(cudaGetLastError());
        if (!rendered || !buckets) {
            check(cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost));
            std::fprintf(stderr, "rendered=%d buckets=%d radius=%d count=%d z=%g depth=%g\n",
                         rendered, buckets, h.radii[0], h.scene.count, h.scene.xyz[2], h.depth[center]);
            throw std::runtime_error("no visible contributors");
        }
        if (result) {
            Grad& g = d->grad;
            Rasterizer::backward(
                s.count, 0, 0, rendered, buckets, d->background, W, H, p.xyz, d->dc,
                nullptr, nullptr, p.opacity, p.scales, s.mod, p.rotation, nullptr,
                d->view, d->proj, d->eye, tanx, tany, -lim, lim, -lim, lim, d->radii,
                geometry.ptr, bins.ptr, image.ptr, samples.ptr, p.rgb, p.depth, nullptr,
                p.distortion, nullptr, nullptr, g.screen, g.conic, g.opacity, g.colors,
                g.xyz, g.cov, g.dc, nullptr, g.scales, g.rotation, g.plane,
                0.f, false, s.mip);
            check(cudaGetLastError());
        }
        check(cudaMemcpy(&h, d, sizeof(h), cudaMemcpyDeviceToHost));
        if (result) *result = h.grad;
        double loss = 0;
        for (int i = 0; i < N; ++i) {
            if (s.depth[i] && h.depth[i] == 0) throw std::runtime_error("test pixel empty");
            loss += double(s.depth[i]) * h.depth[i] + double(s.distortion[i]) * h.distortion[i];
        }
        for (int i = 0; i < 3 * N; ++i) loss += double(s.rgb[i]) * h.rgb[i];
        return loss;
    }
};
int failures = 0, comparisons = 0;
void compare(const char* label, int index, double analytic, double numeric, double& worst) {
    ++comparisons;
    const double diff = std::abs(analytic - numeric);
    worst = std::max(worst, diff);
    // FP32 forward differences include rounding of the normalized depth.
    if (!std::isfinite(diff) || diff > 0.001 + 0.003 * std::abs(numeric)) {
        std::printf("  FAIL %s[%d] backward=%.7g finite_difference=%.7g\n", label, index, analytic, numeric);
        ++failures;
    }
}
void test(Runner& runner, const char* name, Scene s, float min_step = 0.f) {
    Grad g{};
    const auto loss = runner.run(s, &g);
    double worst = 0;
    auto diff = [&](float& parameter, float eps) {
        eps = std::max(eps, min_step);
        const float original = parameter;
        parameter = original + eps;
        const double upper = runner.run(s);
        parameter = original - eps;
        const double lower = runner.run(s);
        parameter = original;
        return (upper - lower) / (2 * eps);
    };
    std::printf("%s loss=%.7g\n", name, loss);
    for (int i = 0; i < s.count; ++i) {
        for (int k = 3 * i; k < 3 * i + 3; ++k) {
            compare("xyz", k, g.xyz[k], diff(s.xyz[k], 0.002f), worst);
            compare("scale", k, g.scales[k], diff(s.scales[k], 0.001f), worst);
        }
        for (int k = 4 * i; k < 4 * i + 4; ++k)
            compare("quaternion", k, g.rotation[k], diff(s.rotation[k], 0.001f), worst);
        compare("opacity", i, g.opacity[i], diff(s.opacity[i], 0.002f), worst);
    }
    double dx = 0, dy = 0;
    for (int i = 0; i < s.count; ++i) {
        dx += 2.0 * g.screen[3 * i] / W;
        dy += 2.0 * g.screen[3 * i + 1] / H;
    }
    const double fd_x = diff(s.shift_x, 0.01f), fd_y = diff(s.shift_y, 0.01f);
    compare("screen", 0, dx, fd_x, worst);
    compare("screen", 1, dy, fd_y, worst);
    std::printf("  pixel_dx=%.7g fd=%.7g pixel_dy=%.7g fd=%.7g max_abs_error=%.7g\n", dx, fd_x, dy, fd_y, worst);
}

// At an identity reference camera, renderer.cpp applies the same left-hand
// pose perturbation to all positions and rotations. Check all six directions.
void testPose(Runner& runner, const Scene& s) {
    Grad g{};
    runner.run(s, &g);
    double worst = 0;
    for (int axis = 0; axis < 3; ++axis) {
        const int b = (axis + 1) % 3, c = (axis + 2) % 3;
        auto perturb = [&](float angle, float shift) {
            Scene x = s;
            const float ca = std::cos(angle), sa = std::sin(angle);
            const float ch = std::cos(angle / 2), sh = std::sin(angle / 2);
            for (int i = 0; i < s.count; ++i) {
                auto p = s.xyz + 3 * i, q = s.rotation + 4 * i;
                auto pos = x.xyz + 3 * i, rot = x.rotation + 4 * i;
                pos[axis] += shift;
                pos[b] = ca * p[b] - sa * p[c];
                pos[c] = ca * p[c] + sa * p[b];
                rot[0] = ch * q[0] - sh * q[axis + 1];
                rot[axis + 1] = ch * q[axis + 1] + sh * q[0];
                rot[b + 1] = ch * q[b + 1] - sh * q[c + 1];
                rot[c + 1] = ch * q[c + 1] + sh * q[b + 1];
            }
            return runner.run(x);
        };
        double angle_grad = 0, shift_grad = 0;
        for (int i = 0; i < s.count; ++i) {
            auto p = s.xyz + 3 * i, q = s.rotation + 4 * i;
            auto dp = g.xyz + 3 * i, dq = g.rotation + 4 * i;
            shift_grad += dp[axis];
            angle_grad += dp[c] * p[b] - dp[b] * p[c] +
                0.5 * (-dq[0] * q[axis + 1] + dq[axis + 1] * q[0]
                       - dq[b + 1] * q[c + 1] + dq[c + 1] * q[b + 1]);
        }
        constexpr float e = 0.001f;
        compare("camera_rotation", axis, angle_grad, (perturb(e, 0) - perturb(-e, 0)) / (2 * e), worst);
        compare("camera_translation", axis, shift_grad, (perturb(0, e) - perturb(0, -e)) / (2 * e), worst);
    }
    std::printf("camera_pose max_abs_error=%.7g\n", worst);
}
}  // namespace

int main() {
    Runner runner;
    Scene s;
    s.depth[center] = 1.f;
    test(runner, "single_center", s);
    s.rotation[0] = 1;
    s.rotation[2] = 0;
    test(runner, "untilted_control", s);
    s = Scene{};
    s.depth[center + W + 1] = 1.f;
    s.rotate_camera = true;
    s.mod = 1.3f;
    test(runner, "off_axis_rotated", s);
    s.count = 2;
    s.xyz[0] = 0.13f;
    s.xyz[1] = -0.08f;
    s.depth[center - W - 1] = -0.4f;
    test(runner, "overlap_multiple_pixels", s);
    s.mip = true;
    test(runner, "overlap_mip", s);
    s.fov_limit = 0.012f;
    test(runner, "clamped_projection", s);
    s.rotate_camera = false;
    s.fov_limit = 1.f;
    testPose(runner, s);
    s = Scene{};
    s.count = 2;
    s.depth[center] = 1.f;
    s.opacity[0] = 1.f;
    test(runner, "capped_alpha", s);
    s = Scene{};
    s.count = 2;
    s.distortion[center + W + 1] = 10.f;
    test(runner, "ordered_distortion", s);
    s.xyz[3] = s.xyz[4] = 0.f;
    s.xyz[5] = 5.1f;
    std::copy_n(s.scales, 3, s.scales + 3);
    std::copy_n(s.rotation, 4, s.rotation + 4);
    s.rotation[6] *= -1;
    if (runner.run(s) != 0) throw std::runtime_error("expected clipped distortion");
    test(runner, "clipped_distortion", s);
    s = Scene{};
    s.count = 2;
    s.rgb[center + 1] = 1.f;
    test(runner, "rgb_control", s);
    for (int sign : {-1, 1}) {
        Scene cap;
        cap.scales[0] = 0.7f;
        cap.scales[2] = 0.04f;
        cap.opacity[0] = 0.9f;
        cap.depth[center + sign * 7] = 1.f;
        // Beyond 2.5 sigma the pixel opacity is about 0.02. Use a wider
        // difference step to avoid amplifying FP32 cancellation in 1 - T.
        test(runner, sign < 0 ? "variance_cap_negative" : "variance_cap_positive", cap, 0.01f);
        cap.scales[0] = 1.4f;
        cap.rotation[0] = 0.8660254f;
        cap.rotation[2] = -0.5f;
        test(runner, sign < 0 ? "center_cap_negative" : "center_cap_positive", cap);
    }
    std::printf("comparisons=%d failures=%d\n", comparisons, failures);
    return failures != 0;
}
