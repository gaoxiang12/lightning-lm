//
// Created for Lightning-LM 3DGS integration
//

#include "core/gs3d/gs_mapping.h"

#include <torch/script.h>
#include <glog/logging.h>
#include <yaml-cpp/yaml.h>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <unordered_map>

#include "core/gs3d/gaussian.h"
#include "core/gs3d/gs_params.h"
#include "core/gs3d/loss_utils.h"
#include "core/gs3d/ndt_anchor.h"
#include "core/gs3d/planar_atlas.h"
#include "core/gs3d/tensor_utils.h"
#include "core/system/async_message_process.h"

namespace lightning::gs3d {

namespace {

std::vector<double> GaussianSmooth1D(const std::vector<double>& arr, double sigma_m, double step_m) {
    const int n = static_cast<int>(arr.size());
    const double sigma_idx = sigma_m / std::max(1e-4, step_m);
    if (sigma_idx < 0.35 || n < 5) return arr;
    const int rad = std::min(n - 1, std::max(1, static_cast<int>(std::ceil(3.0 * sigma_idx))));
    std::vector<double> w(2 * rad + 1);
    double wsum = 0.0;
    for (int k = -rad; k <= rad; ++k) {
        double v = std::exp(-0.5 * (k / sigma_idx) * (k / sigma_idx));
        w[k + rad] = v;
        wsum += v;
    }
    for (double& v : w) v /= wsum;

    std::vector<double> out(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double acc = 0.0;
        for (int k = -rad; k <= rad; ++k) {
            int idx = std::clamp(i + k, 0, n - 1);
            acc += arr[idx] * w[k + rad];
        }
        out[i] = acc;
    }
    return out;
}

double LerpAngle(double a, double b, double t) {
    double d = b - a;
    while (d > M_PI) d -= 2.0 * M_PI;
    while (d < -M_PI) d += 2.0 * M_PI;
    return a + d * t;
}

Eigen::Matrix3d YawPitchToRwc(double yaw, double pitch) {
    const double cp = std::cos(pitch), sp = std::sin(pitch);
    const double cy = std::cos(yaw), sy = std::sin(yaw);
    Eigen::Vector3d fwd(cp * cy, cp * sy, sp);
    Eigen::Vector3d world_up(0.0, 0.0, 1.0);
    Eigen::Vector3d right = fwd.cross(world_up);
    if (right.norm() < 1e-5) {
        right = Eigen::Vector3d(-sy, cy, 0.0);
    } else {
        right.normalize();
    }
    Eigen::Vector3d down = fwd.cross(right).normalized();
    Eigen::Matrix3d R_wc;
    R_wc.col(0) = right;
    R_wc.col(1) = down;
    R_wc.col(2) = fwd;
    return R_wc;
}

struct SmoothTrajPoint {
    Eigen::Vector3d pos;
    double yaw = 0.0;
    double pitch = 0.0;
    double dist = 0.0;
};

std::vector<SmoothTrajPoint> BuildSmoothedTrajectory(const std::vector<Eigen::Vector3d>& raw_pts,
                                                     int max_points = 2000,
                                                     const std::vector<Eigen::Vector3d>& raw_fwds = {}) {
    std::vector<SmoothTrajPoint> out;
    if (raw_pts.size() < 2) return out;
    const bool has_cam_fwds = (raw_fwds.size() == raw_pts.size());

    // 1. Filter near-duplicate stationary points (< 3cm) while keeping camera look vectors aligned
    std::vector<Eigen::Vector3d> clean;
    std::vector<Eigen::Vector3d> clean_fwds;
    clean.reserve(raw_pts.size());
    if (has_cam_fwds) clean_fwds.reserve(raw_fwds.size());
    clean.push_back(raw_pts.front());
    if (has_cam_fwds) {
        Eigen::Vector3d f0 = raw_fwds.front();
        clean_fwds.push_back((f0.norm() > 1e-6) ? f0.normalized() : Eigen::Vector3d::UnitX());
    }
    for (size_t i = 1; i + 1 < raw_pts.size(); ++i) {
        if ((raw_pts[i] - clean.back()).norm() >= 0.03) {
            clean.push_back(raw_pts[i]);
            if (has_cam_fwds) {
                Eigen::Vector3d fi = raw_fwds[i];
                clean_fwds.push_back((fi.norm() > 1e-6) ? fi.normalized() : clean_fwds.back());
            }
        }
    }
    if ((raw_pts.back() - clean.back()).norm() >= 1e-4) {
        clean.push_back(raw_pts.back());
        if (has_cam_fwds) {
            Eigen::Vector3d fl = raw_fwds.back();
            clean_fwds.push_back((fl.norm() > 1e-6) ? fl.normalized() : clean_fwds.back());
        }
    }
    if (clean.size() < 2) return out;

    std::vector<double> cum_raw(clean.size(), 0.0);
    for (size_t i = 1; i < clean.size(); ++i) {
        cum_raw[i] = cum_raw[i - 1] + (clean[i] - clean[i - 1]).norm();
    }
    const double raw_len = cum_raw.back();
    if (raw_len < 1e-3) return out;

    // 2. Uniform arc-length resampling (0.25m step, capped at max_points)
    const double ds = std::max(0.25, raw_len / std::max(2, max_points - 1));
    const int n_uni = std::max(2, std::min(max_points, static_cast<int>(std::ceil(raw_len / ds)) + 1));
    std::vector<double> ux_raw(n_uni), uy_raw(n_uni), uz_raw(n_uni);
    std::vector<Eigen::Vector3d> ufwd_raw;
    if (has_cam_fwds) ufwd_raw.resize(n_uni, Eigen::Vector3d::UnitX());
    size_t seg_idx = 0;
    for (int i = 0; i < n_uni; ++i) {
        double s = (raw_len * i) / std::max(1, n_uni - 1);
        while (seg_idx + 2 < cum_raw.size() && cum_raw[seg_idx + 1] < s) {
            ++seg_idx;
        }
        double denom = std::max(1e-9, cum_raw[seg_idx + 1] - cum_raw[seg_idx]);
        double alpha = std::clamp((s - cum_raw[seg_idx]) / denom, 0.0, 1.0);
        Eigen::Vector3d p = (1.0 - alpha) * clean[seg_idx] + alpha * clean[seg_idx + 1];
        ux_raw[i] = p.x();
        uy_raw[i] = p.y();
        uz_raw[i] = p.z();
        if (has_cam_fwds) {
            Eigen::Vector3d f = (1.0 - alpha) * clean_fwds[seg_idx] + alpha * clean_fwds[seg_idx + 1];
            double fn = f.norm();
            ufwd_raw[i] = (fn > 1e-4) ? (f / fn) : (alpha < 0.5 ? clean_fwds[seg_idx] : clean_fwds[seg_idx + 1]);
        }
    }

    // 3. Gaussian smoothing along arc length (stronger on Z to remove vertical bobbing)
    const double step_uni = raw_len / std::max(1, n_uni - 1);
    const double sigma_xy = std::min(2.2, std::max(0.6, raw_len * 0.03));
    const double sigma_z = std::min(4.5, std::max(1.0, raw_len * 0.05));
    auto sx = GaussianSmooth1D(ux_raw, sigma_xy, step_uni);
    auto sy = GaussianSmooth1D(uy_raw, sigma_xy, step_uni);
    auto sz = GaussianSmooth1D(uz_raw, sigma_z, step_uni);

    std::vector<double> cum(n_uni, 0.0);
    for (int i = 1; i < n_uni; ++i) {
        cum[i] = cum[i - 1] + Eigen::Vector3d(sx[i] - sx[i - 1], sy[i] - sy[i - 1], sz[i] - sz[i - 1]).norm();
    }
    const double total_len = cum.back();
    if (total_len < 1e-3) return out;

    // 4. Heading & pitch: prefer actual camera optical axis (handles sideways/handheld capture like FAST-LIVO2),
    //    falling back to look-ahead trajectory tangent when only 3D positions are provided.
    std::vector<double> hx(n_uni, 1.0), hy(n_uni, 0.0), pitch_raw(n_uni, 0.0);
    if (has_cam_fwds) {
        for (int i = 0; i < n_uni; ++i) {
            const Eigen::Vector3d& f = ufwd_raw[i];
            double horiz = std::hypot(f.x(), f.y());
            if (horiz > 1e-4) {
                hx[i] = f.x() / horiz;
                hy[i] = f.y() / horiz;
            } else if (i > 0) {
                hx[i] = hx[i - 1];
                hy[i] = hy[i - 1];
            }
            pitch_raw[i] = std::clamp(std::asin(std::clamp(f.z(), -0.95, 0.95)), -0.85, 0.85);
        }
    } else {
        const double look_back = std::min(2.0, std::max(0.5, total_len * 0.04));
        const double look_ahead = std::min(4.5, std::max(1.0, total_len * 0.08));
        for (int i = 0; i < n_uni; ++i) {
            double d0 = std::max(0.0, cum[i] - look_back);
            double d1 = std::min(total_len, cum[i] + look_ahead);
            int i0 = static_cast<int>(std::lower_bound(cum.begin(), cum.end(), d0) - cum.begin());
            int i1 = static_cast<int>(std::upper_bound(cum.begin(), cum.end(), d1) - cum.begin()) - 1;
            i0 = std::clamp(i0, 0, n_uni - 1);
            i1 = std::clamp(i1, 0, n_uni - 1);
            if (i1 <= i0) {
                i0 = std::max(0, i - 1);
                i1 = std::min(n_uni - 1, i + 1);
            }
            Eigen::Vector3d dv(sx[i1] - sx[i0], sy[i1] - sy[i0], sz[i1] - sz[i0]);
            double horiz = std::hypot(dv.x(), dv.y());
            if (horiz > 1e-4) {
                hx[i] = dv.x() / horiz;
                hy[i] = dv.y() / horiz;
                pitch_raw[i] = std::clamp(std::atan2(dv.z(), horiz) * 0.35, -0.25, 0.25);
            } else if (i > 0) {
                hx[i] = hx[i - 1];
                hy[i] = hy[i - 1];
                pitch_raw[i] = pitch_raw[i - 1];
            }
        }
    }

    const double sigma_dir = has_cam_fwds ? std::min(2.0, std::max(0.5, total_len * 0.025))
                                          : std::min(3.5, std::max(0.8, total_len * 0.04));
    const double step_s = total_len / std::max(1, n_uni - 1);
    auto hx_s = GaussianSmooth1D(hx, sigma_dir, step_s);
    auto hy_s = GaussianSmooth1D(hy, sigma_dir, step_s);
    auto pitch_s = GaussianSmooth1D(pitch_raw, sigma_dir * 1.5, step_s);

    out.resize(n_uni);
    for (int i = 0; i < n_uni; ++i) {
        out[i].pos = Eigen::Vector3d(sx[i], sy[i], sz[i]);
        if (std::hypot(hx_s[i], hy_s[i]) > 1e-4) {
            out[i].yaw = std::atan2(hy_s[i], hx_s[i]);
        } else {
            out[i].yaw = std::atan2(hy[i], hx[i]);
        }
        out[i].pitch = pitch_s[i];
        out[i].dist = cum[i];
    }
    return out;
}

double EaseInOutCubic(double u) {
    u = std::clamp(u, 0.0, 1.0);
    return (u < 0.5) ? (4.0 * u * u * u) : (1.0 - std::pow(-2.0 * u + 2.0, 3.0) * 0.5);
}

void DrawFrostedPanel(cv::Mat& img, int x, int y, int w, int h,
                      const cv::Scalar& tint_bgr = cv::Scalar(18, 12, 7), double tint_alpha = 0.68,
                      const cv::Scalar& border_bgr = cv::Scalar(215, 185, 45), double border_alpha = 0.45,
                      bool accent_left = false, int corner_len = 9) {
    int x0 = std::max(0, x), y0 = std::max(0, y);
    int x1 = std::min(img.cols, x + w), y1 = std::min(img.rows, y + h);
    if (x1 - x0 < 8 || y1 - y0 < 8) return;
    cv::Rect rect(x0, y0, x1 - x0, y1 - y0);
    cv::Mat roi = img(rect);
    cv::Mat blurred;
    cv::GaussianBlur(roi, blurred, cv::Size(19, 19), 0.0);
    cv::Mat tint(roi.size(), roi.type(), tint_bgr);
    cv::addWeighted(tint, tint_alpha, blurred, 1.0 - tint_alpha, 0.0, roi);

    cv::Mat ov = roi.clone();
    cv::rectangle(ov, cv::Rect(0, 0, rect.width, rect.height), border_bgr, 1, cv::LINE_AA);
    cv::addWeighted(ov, border_alpha, roi, 1.0 - border_alpha, 0.0, roi);

    int cl = std::min({corner_len, rect.width / 3, rect.height / 3});
    const cv::Scalar c_hi(255, 232, 70);
    cv::line(img, {x0, y0}, {x0 + cl, y0}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x0, y0}, {x0, y0 + cl}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x1 - 1, y0}, {x1 - 1 - cl, y0}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x1 - 1, y0}, {x1 - 1, y0 + cl}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x0, y1 - 1}, {x0 + cl, y1 - 1}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x0, y1 - 1}, {x0, y1 - 1 - cl}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x1 - 1, y1 - 1}, {x1 - 1 - cl, y1 - 1}, c_hi, 1, cv::LINE_AA);
    cv::line(img, {x1 - 1, y1 - 1}, {x1 - 1, y1 - 1 - cl}, c_hi, 1, cv::LINE_AA);
    if (accent_left) {
        cv::rectangle(img, cv::Rect(x0, y0 + 2, 3, std::max(1, rect.height - 4)), cv::Scalar(255, 228, 30), -1);
    }
}

void Draw3DTrajectoryOverlay(cv::Mat& img, const std::vector<SmoothTrajPoint>& traj,
                             const Eigen::Matrix3d& R_wc, const Eigen::Vector3d& t_wc,
                             double fx, double fy, double cx, double cy, double cur_dist,
                             double t_sec = 0.0, bool tech_style = true) {
    const int n = static_cast<int>(traj.size());
    if (n < 2) return;
    const int H = img.rows, W = img.cols;
    const Eigen::Matrix3d R_cw = R_wc.transpose();
    constexpr double z_near = 0.28;
    constexpr double z_fade_start = 18.0;
    constexpr double z_max = 62.0;
    const double total_len = std::max(1e-3, traj.back().dist);

    std::vector<Eigen::Vector3d> p_cam(n);
    for (int i = 0; i < n; ++i) {
        p_cam[i] = R_cw * (traj[i].pos - t_wc);
    }

    auto proj = [&](const Eigen::Vector3d& p) -> cv::Point {
        return cv::Point(static_cast<int>(std::lround(fx * p.x() / p.z() + cx)),
                         static_cast<int>(std::lround(fy * p.y() / p.z() + cy)));
    };

    if (!tech_style) {
        for (int i = 0; i + 1 < n; ++i) {
            Eigen::Vector3d p0 = p_cam[i], p1 = p_cam[i + 1];
            if (p0.z() < z_near && p1.z() < z_near) continue;
            if (p0.z() < z_near) {
                double a = (z_near - p0.z()) / std::max(1e-6, p1.z() - p0.z());
                p0 = p0 + a * (p1 - p0);
            } else if (p1.z() < z_near) {
                double a = (z_near - p1.z()) / std::max(1e-6, p0.z() - p1.z());
                p1 = p1 + a * (p0 - p1);
            }
            cv::Point q0 = proj(p0), q1 = proj(p1);
            if (std::max(q0.x, q1.x) < -W || std::min(q0.x, q1.x) > 2 * W ||
                std::max(q0.y, q1.y) < -H || std::min(q0.y, q1.y) > 2 * H) continue;
            double d_mid = 0.5 * (traj[i].dist + traj[i + 1].dist);
            cv::Scalar col = (cur_dist >= 0.0 && d_mid <= cur_dist) ? cv::Scalar(195, 245, 70)
                                                                    : cv::Scalar(248, 189, 56);
            int thick = (cur_dist >= 0.0 && d_mid <= cur_dist) ? 3 : 2;
            cv::line(img, q0, q1, cv::Scalar(12, 16, 22), thick + 2, cv::LINE_AA);
            cv::line(img, q0, q1, col, thick, cv::LINE_AA);
        }
        return;
    }

    // Holographic neon ribbon with depth attenuation + multi-pass additive bloom
    const int gw = std::max(2, W / 2), gh = std::max(2, H / 2);
    cv::Mat glow_half = cv::Mat::zeros(gh, gw, CV_8UC3);
    cv::Mat core_layer = cv::Mat::zeros(H, W, CV_8UC3);
    cv::Mat core_mask = cv::Mat::zeros(H, W, CV_8UC1);

    for (int i = 0; i + 1 < n; ++i) {
        Eigen::Vector3d p0 = p_cam[i], p1 = p_cam[i + 1];
        if ((p0.z() < z_near && p1.z() < z_near) || (p0.z() > z_max && p1.z() > z_max)) continue;
        if (p0.z() < z_near) {
            double a = (z_near - p0.z()) / std::max(1e-6, p1.z() - p0.z());
            p0 = p0 + a * (p1 - p0);
        } else if (p1.z() < z_near) {
            double a = (z_near - p1.z()) / std::max(1e-6, p0.z() - p1.z());
            p1 = p1 + a * (p0 - p1);
        }
        double z_mid = 0.5 * (p0.z() + p1.z());
        if (z_mid > z_max) continue;
        double fade = (z_mid <= z_fade_start) ? 1.0 : std::max(0.0, 1.0 - (z_mid - z_fade_start) / (z_max - z_fade_start));
        if (fade < 0.06) continue;

        cv::Point q0 = proj(p0), q1 = proj(p1);
        if (std::max(q0.x, q1.x) < -W || std::min(q0.x, q1.x) > 2 * W ||
            std::max(q0.y, q1.y) < -H || std::min(q0.y, q1.y) > 2 * H) continue;

        double d_mid = 0.5 * (traj[i].dist + traj[i + 1].dist);
        cv::Scalar glow_col, core_col;
        int thick_g = 3;
        if (d_mid <= cur_dist) {
            glow_col = cv::Scalar(240 * fade, 210 * fade, 20 * fade);
            core_col = cv::Scalar(255 * fade, 248 * fade, 155 * fade);
            thick_g = 4;
        } else {
            double ahead = std::clamp((d_mid - cur_dist) / std::max(40.0, total_len * 0.35), 0.0, 1.0);
            double b = (255.0 - ahead * 10.0) * fade;
            double g = (185.0 - ahead * 60.0) * fade;
            double r = (35.0 + ahead * 125.0) * fade;
            glow_col = cv::Scalar(b, g, r);
            core_col = cv::Scalar(std::min(255.0, b * 1.15), std::min(255.0, g * 1.25),
                                  std::min(255.0, r * 1.25 + 35.0 * fade));
        }
        cv::line(glow_half, {q0.x / 2, q0.y / 2}, {q1.x / 2, q1.y / 2}, glow_col, thick_g, cv::LINE_AA);
        cv::line(core_layer, q0, q1, core_col, 2, cv::LINE_AA);
        cv::line(core_mask, q0, q1, cv::Scalar(static_cast<int>(215 * fade)), 2, cv::LINE_AA);
    }

    // Travelling energy pulses along upcoming path
    for (int k = 0; k < 4; ++k) {
        double d_p = cur_dist + std::fmod(t_sec * 20.0 + k * 17.0, 68.0);
        if (d_p >= total_len) continue;
        auto it = std::lower_bound(traj.begin(), traj.end(), d_p,
                                   [](const SmoothTrajPoint& p, double val) { return p.dist < val; });
        int idx = std::clamp(static_cast<int>(it - traj.begin()), 0, n - 1);
        const auto& p = p_cam[idx];
        if (p.z() > z_near && p.z() < z_max) {
            double fade = (p.z() <= z_fade_start) ? 1.0
                                                  : std::max(0.0, 1.0 - (p.z() - z_fade_start) / (z_max - z_fade_start));
            cv::Point q = proj(p);
            if (q.x >= 0 && q.x < W && q.y >= 0 && q.y < H) {
                int rad = std::max(2, static_cast<int>(std::lround(5.5 * fade)));
                cv::circle(glow_half, {q.x / 2, q.y / 2}, rad, cv::Scalar(255, 240, 130), -1, cv::LINE_AA);
                cv::circle(core_layer, q, rad / 2 + 1, cv::Scalar(255, 255, 235), -1, cv::LINE_AA);
                cv::circle(core_mask, q, rad / 2 + 1, cv::Scalar(static_cast<int>(245 * fade)), -1, cv::LINE_AA);
            }
        }
    }

    cv::Mat glow_blur, glow_up;
    cv::GaussianBlur(glow_half, glow_blur, cv::Size(0, 0), 4.2);
    cv::resize(glow_blur, glow_up, cv::Size(W, H), 0, 0, cv::INTER_LINEAR);
    cv::addWeighted(img, 1.0, glow_up, 0.80, 0.0, img);

    for (int y = 0; y < H; ++y) {
        const uint8_t* m = core_mask.ptr<uint8_t>(y);
        const cv::Vec3b* c = core_layer.ptr<cv::Vec3b>(y);
        cv::Vec3b* dst = img.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            if (m[x] == 0) continue;
            float a = static_cast<float>(m[x]) / 255.0f;
            float keep = 1.0f - a * 0.72f;
            float add = a * 0.92f;
            for (int ch = 0; ch < 3; ++ch) {
                dst[x][ch] = static_cast<uint8_t>(std::min(255.0f, dst[x][ch] * keep + c[x][ch] * add));
            }
        }
    }

    // Floating holographic START / END beacons when within 45m
    auto draw_beacon = [&](int idx, const cv::Scalar& col, const char* lbl) {
        if (p_cam[idx].z() > 0.6 && p_cam[idx].z() < 45.0) {
            cv::Point q = proj(p_cam[idx]);
            if (q.x >= 20 && q.x < W - 70 && q.y >= 45 && q.y < H - 12) {
                int stem_top = std::max(12, q.y - 32);
                cv::line(img, q, {q.x, stem_top}, col, 1, cv::LINE_AA);
                cv::circle(img, q, 8, col, 1, cv::LINE_AA);
                cv::circle(img, q, 3, cv::Scalar(255, 255, 255), -1, cv::LINE_AA);
                cv::Rect pill(q.x + 6, stem_top - 10, std::min(52, W - q.x - 10), 18);
                if (pill.width > 20) {
                    cv::Mat sub = img(pill);
                    cv::Mat dark(sub.size(), sub.type(), cv::Scalar(18, 12, 8));
                    cv::addWeighted(dark, 0.72, sub, 0.28, 0.0, sub);
                    cv::rectangle(img, pill, col, 1, cv::LINE_AA);
                    cv::putText(img, lbl, {pill.x + 6, pill.y + 13}, cv::FONT_HERSHEY_SIMPLEX, 0.38, col, 1,
                                cv::LINE_AA);
                }
            }
        }
    };
    draw_beacon(0, cv::Scalar(140, 245, 75), "START");
    draw_beacon(n - 1, cv::Scalar(105, 115, 255), "END");
}

void DrawBEVMinimapOverlay(cv::Mat& img, const std::vector<SmoothTrajPoint>& traj,
                           const Eigen::Vector3d& cam_pos, double cam_yaw, double cur_dist,
                           double t_sec = 0.0, bool tech_style = true) {
    const int n = static_cast<int>(traj.size());
    if (n < 2) return;
    const int box_sz = tech_style ? std::clamp(std::min(img.cols, img.rows) / 3 - 20, 168, 214)
                                  : std::clamp(std::min(img.cols, img.rows) / 4, 140, 220);
    const int margin = tech_style ? 22 : 14;
    if (img.cols < box_sz + 2 * margin || img.rows < box_sz + 2 * margin) return;

    const int x0 = img.cols - box_sz - margin;
    const int y0 = img.rows - box_sz - margin;
    cv::Rect roi_rect(x0, y0, box_sz, box_sz);

    if (tech_style) {
        DrawFrostedPanel(img, x0, y0, box_sz, box_sz, cv::Scalar(18, 12, 7), 0.72,
                         cv::Scalar(215, 185, 45), 0.52, false, 11);
        cv::Mat grid_ov = img(roi_rect).clone();
        int crx = box_sz / 2, cry = box_sz / 2 + 5;
        for (int rad : {box_sz / 6, box_sz / 3, static_cast<int>(box_sz * 0.45)}) {
            cv::circle(grid_ov, {crx, cry}, rad, cv::Scalar(95, 78, 30), 1, cv::LINE_AA);
        }
        cv::line(grid_ov, {crx, 22}, {crx, box_sz - 6}, cv::Scalar(75, 62, 26), 1);
        cv::line(grid_ov, {6, cry}, {box_sz - 6, cry}, cv::Scalar(75, 62, 26), 1);
        cv::addWeighted(grid_ov, 0.35, img(roi_rect), 0.65, 0.0, img(roi_rect));
    } else {
        cv::Mat roi = img(roi_rect);
        cv::Mat bg(box_sz, box_sz, CV_8UC3, cv::Scalar(16, 12, 8));
        cv::addWeighted(bg, 0.80, roi, 0.20, 0.0, roi);
        cv::rectangle(img, roi_rect, cv::Scalar(70, 60, 50), 1, cv::LINE_AA);
    }

    double min_x = 1e18, max_x = -1e18, min_y = 1e18, max_y = -1e18;
    for (const auto& p : traj) {
        min_x = std::min(min_x, p.pos.x());
        max_x = std::max(max_x, p.pos.x());
        min_y = std::min(min_y, p.pos.y());
        max_y = std::max(max_y, p.pos.y());
    }
    const double pad = tech_style ? 24.0 : 18.0;
    const double span_x = std::max(1e-2, max_x - min_x);
    const double span_y = std::max(1e-2, max_y - min_y);
    const double scale = std::min((box_sz - 2.0 * pad) / span_x, (box_sz - 2.0 * pad - 12.0) / span_y);
    const double ox = x0 + (box_sz - span_x * scale) * 0.5 - min_x * scale;
    const double oy = y0 + 10.0 + (box_sz - 10.0 - span_y * scale) * 0.5 + max_y * scale;

    auto to_px = [&](double wx, double wy) -> cv::Point {
        return cv::Point(static_cast<int>(std::lround(ox + wx * scale)),
                         static_cast<int>(std::lround(oy - wy * scale)));
    };

    std::vector<cv::Point> poly_all, poly_done, loc_all, loc_done;
    poly_all.reserve(n);
    loc_all.reserve(n);
    for (int i = 0; i < n; ++i) {
        cv::Point pt = to_px(traj[i].pos.x(), traj[i].pos.y());
        poly_all.push_back(pt);
        loc_all.emplace_back(pt.x - x0, pt.y - y0);
        if (traj[i].dist <= cur_dist) {
            poly_done.push_back(pt);
            loc_done.emplace_back(pt.x - x0, pt.y - y0);
        }
    }

    if (tech_style) {
        cv::Mat glow = cv::Mat::zeros(box_sz, box_sz, CV_8UC3);
        cv::polylines(glow, loc_all, false, cv::Scalar(220, 145, 35), 3, cv::LINE_AA);
        if (loc_done.size() >= 2) {
            cv::polylines(glow, loc_done, false, cv::Scalar(255, 228, 30), 4, cv::LINE_AA);
        }
        cv::GaussianBlur(glow, glow, cv::Size(0, 0), 3.0);
        cv::addWeighted(img(roi_rect), 1.0, glow, 0.70, 0.0, img(roi_rect));
        cv::polylines(img, poly_all, false, cv::Scalar(230, 165, 55), 1, cv::LINE_AA);
        if (poly_done.size() >= 2) {
            cv::polylines(img, poly_done, false, cv::Scalar(255, 245, 110), 2, cv::LINE_AA);
        }
    } else {
        cv::polylines(img, poly_all, false, cv::Scalar(248, 189, 56), 2, cv::LINE_AA);
        if (poly_done.size() >= 2) {
            cv::polylines(img, poly_done, false, cv::Scalar(195, 245, 70), 3, cv::LINE_AA);
        }
    }

    cv::circle(img, poly_all.front(), 4, cv::Scalar(130, 235, 65), -1, cv::LINE_AA);
    cv::circle(img, poly_all.back(), 4, cv::Scalar(105, 115, 255), -1, cv::LINE_AA);

    cv::Point cp = to_px(cam_pos.x(), cam_pos.y());
    if (tech_style) {
        double ping_phase = std::fmod(t_sec * 0.85, 1.0);
        int ping_r = static_cast<int>(std::lround(5.0 + ping_phase * 22.0));
        double ping_a = (1.0 - ping_phase) * 0.65;
        cv::Mat ping_ov = img(roi_rect).clone();
        cv::circle(ping_ov, {cp.x - x0, cp.y - y0}, ping_r, cv::Scalar(255, 235, 70), 1, cv::LINE_AA);
        cv::addWeighted(ping_ov, ping_a, img(roi_rect), 1.0 - ping_a, 0.0, img(roi_rect));
    }

    const double cone_len = tech_style ? 22.0 : 18.0;
    const double half_fov = 0.50;
    cv::Point c1(static_cast<int>(std::lround(cp.x + cone_len * std::cos(-(cam_yaw - half_fov)))),
                 static_cast<int>(std::lround(cp.y + cone_len * std::sin(-(cam_yaw - half_fov)))));
    cv::Point c2(static_cast<int>(std::lround(cp.x + cone_len * std::cos(-(cam_yaw + half_fov)))),
                 static_cast<int>(std::lround(cp.y + cone_len * std::sin(-(cam_yaw + half_fov)))));
    cv::Mat cone_layer = img(roi_rect).clone();
    std::vector<cv::Point> tri = {cv::Point(cp.x - x0, cp.y - y0), cv::Point(c1.x - x0, c1.y - y0),
                                  cv::Point(c2.x - x0, c2.y - y0)};
    cv::fillConvexPoly(cone_layer, tri, cv::Scalar(255, 230, 55), cv::LINE_AA);
    cv::addWeighted(cone_layer, 0.34, img(roi_rect), 0.66, 0.0, img(roi_rect));

    cv::circle(img, cp, 5, cv::Scalar(14, 10, 6), -1, cv::LINE_AA);
    cv::circle(img, cp, 3, cv::Scalar(255, 250, 175), -1, cv::LINE_AA);

    cv::putText(img, tech_style ? "BEV RADAR" : "BEV Trajectory", cv::Point(x0 + 9, y0 + 16),
                cv::FONT_HERSHEY_SIMPLEX, 0.40, tech_style ? cv::Scalar(255, 238, 105) : cv::Scalar(180, 190, 200), 1,
                cv::LINE_AA);
}

void ApplyCyberDepthScanSweep(cv::Mat& bgr, const torch::Tensor& r_dep, double scan_frac, float max_depth = 35.0f) {
    const int H = bgr.rows, W = bgr.cols;
    const int sx = std::clamp(static_cast<int>(std::lround(scan_frac * W)), 2, W - 3);
    auto d_cpu = r_dep.squeeze(0).to(torch::kCPU).contiguous();
    cv::Mat d_f32(H, W, CV_32FC1, d_cpu.data_ptr<float>());
    cv::Mat d_norm(H, W, CV_8UC1);
    const float inv_d = 1.0f / std::max(1.0f, max_depth);
    for (int y = 0; y < H; ++y) {
        const float* src = d_f32.ptr<float>(y);
        uint8_t* dst = d_norm.ptr<uint8_t>(y);
        for (int x = 0; x < sx; ++x) {
            float v = src[x];
            if (v <= 0.01f || !std::isfinite(v)) {
                dst[x] = 0;
            } else {
                float near_v = std::pow(1.0f - std::clamp(v * inv_d, 0.0f, 1.0f), 1.35f);
                dst[x] = static_cast<uint8_t>(std::clamp(near_v * 254.0f + 1.0f, 1.0f, 255.0f));
            }
        }
        for (int x = sx; x < W; ++x) dst[x] = 0;
    }
    cv::Mat gx, gy, agx, agy, grad;
    cv::Sobel(d_norm(cv::Rect(0, 0, sx, H)), gx, CV_16S, 1, 0, 3);
    cv::Sobel(d_norm(cv::Rect(0, 0, sx, H)), gy, CV_16S, 0, 1, 3);
    cv::convertScaleAbs(gx, agx, 0.5);
    cv::convertScaleAbs(gy, agy, 0.5);
    cv::addWeighted(agx, 0.5, agy, 0.5, 0.0, grad);

    for (int y = 0; y < H; ++y) {
        const uint8_t* m = d_norm.ptr<uint8_t>(y);
        const uint8_t* gr = grad.ptr<uint8_t>(y);
        cv::Vec3b* dst = bgr.ptr<cv::Vec3b>(y);
        const float sm = ((y & 3) == 0) ? 0.90f : 1.0f;
        for (int x = 0; x < sx; ++x) {
            float b = 18.0f, g = 12.0f, r = 8.0f;
            if (m[x] > 0) {
                float t = static_cast<float>(m[x]) / 255.0f;
                if (t < 0.45f) {
                    float s = t / 0.45f;
                    b = 36.0f + s * 129.0f; g = 16.0f + s * 72.0f; r = 10.0f + s * 8.0f;
                } else if (t < 0.82f) {
                    float s = (t - 0.45f) / 0.37f;
                    b = 165.0f + s * 83.0f; g = 88.0f + s * 134.0f; r = 18.0f + s * 24.0f;
                } else {
                    float s = (t - 0.82f) / 0.18f;
                    b = 248.0f + s * 7.0f; g = 222.0f + s * 30.0f; r = 42.0f + s * 173.0f;
                }
                float e = std::clamp((static_cast<float>(gr[x]) - 10.0f) / 42.0f, 0.0f, 1.0f);
                b = std::min(255.0f, b * sm + e * 145.0f);
                g = std::min(255.0f, g * sm + e * 155.0f);
                r = std::min(255.0f, r * sm + e * 110.0f);
            }
            dst[x][0] = static_cast<uint8_t>(std::min(255.0f, b * 0.88f + dst[x][0] * 0.12f));
            dst[x][1] = static_cast<uint8_t>(std::min(255.0f, g * 0.88f + dst[x][1] * 0.12f));
            dst[x][2] = static_cast<uint8_t>(std::min(255.0f, r * 0.88f + dst[x][2] * 0.12f));
        }
    }

    // Glowing vertical laser scan beam + precision ticks
    const int bx0 = std::max(0, sx - 38), bx1 = std::min(W - 1, sx + 38);
    for (int y = 0; y < H; ++y) {
        cv::Vec3b* dst = bgr.ptr<cv::Vec3b>(y);
        for (int x = bx0; x <= bx1; ++x) {
            float f = std::exp(-std::abs(x - sx) / 8.5f) * 0.78f;
            dst[x][0] = static_cast<uint8_t>(std::min(255.0f, dst[x][0] + f * 255.0f));
            dst[x][1] = static_cast<uint8_t>(std::min(255.0f, dst[x][1] + f * 232.0f));
            dst[x][2] = static_cast<uint8_t>(std::min(255.0f, dst[x][2] + f * 45.0f));
        }
    }
    cv::line(bgr, {sx, 0}, {sx, H - 1}, cv::Scalar(255, 252, 220), 2, cv::LINE_AA);
    for (int ty = 48; ty < H - 48; ty += 36) {
        int tick = (ty % 108 == 0) ? 9 : 4;
        cv::line(bgr, {std::max(0, sx - tick), ty}, {std::min(W - 1, sx + tick), ty}, cv::Scalar(255, 240, 120), 1,
                 cv::LINE_AA);
    }
}

}  // namespace

struct GSMapping::Impl {
    explicit Impl(GSMapping::Options opt) : options_(opt) {}

    bool Init(const std::string& yaml_path) {
        YAML::Node root = YAML::LoadFile(yaml_path);
        if (!params_.LoadFromYaml(root)) {
            LOG(ERROR) << "Failed to load gs3d parameters from " << yaml_path;
            return false;
        }

        torch::jit::setGraphExecutorOptimize(false);
        gaussians_ = std::make_shared<GaussianModel>(params_);
        dataset_ = std::make_shared<Dataset>(params_);

        if (options_.online_mode_) {
            frame_proc_.SetName("gs3d_mapping");
            frame_proc_.SetMaxSize(100);
            frame_proc_.SetProcFunc([this](const GSFrame::Ptr& f) { ProcessFrameSync(f); });
            frame_proc_.Start();
        }

        offline_ndt_active_ = (!options_.online_mode_ && params_.offline_ndt_mode);
        initialized_ = true;
        LOG(INFO) << "GSMapping initialized (online=" << options_.online_mode_
                  << ", offline_ndt_mode=" << offline_ndt_active_
                  << ", stage1_only=" << params_.stage1_only
                  << ", depth_completion=" << dataset_->depth_completion_ << ", res=" << params_.width << "x"
                  << params_.height << ")";
        return true;
    }

    bool IsOfflineNDTMode() const { return offline_ndt_active_; }

    void PushFrame(const GSFrame::Ptr& frame) {
        if (!initialized_ || !frame) return;
        if (offline_ndt_active_) {
            // 建图期间仅轻量缓存去畸变图像、稀疏深度与关键帧相对位姿，等建图结束统一做离线 NDT 紧耦合重建
            std::lock_guard<std::mutex> lock(gs_mutex_);
            auto slim = std::make_shared<GSFrame>();
            slim->timestamp_ = frame->timestamp_;
            slim->anchor_kf_id_ = frame->anchor_kf_id_;
            slim->has_anchor_kf_ = frame->has_anchor_kf_;
            slim->T_w_kf_init_ = frame->T_w_kf_init_;
            slim->T_kf_cam_ = frame->T_kf_cam_;
            slim->T_w_cam_ = frame->T_w_cam_;
            slim->cam_twist_ = frame->cam_twist_;
            slim->image_bgr_ = frame->image_bgr_;
            slim->sparse_depth_ = frame->sparse_depth_;
            cached_frames_.push_back(std::move(slim));
            return;
        }
        if (options_.online_mode_) {
            frame_proc_.AddMessage(frame);
        } else {
            ProcessFrameSync(frame);
        }
    }

    void ProcessFrameSync(const GSFrame::Ptr& frame) {
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (frame->has_anchor_kf_ && kf_applied_poses_.find(frame->anchor_kf_id_) == kf_applied_poses_.end()) {
            kf_applied_poses_[frame->anchor_kf_id_] = frame->T_w_kf_init_;
        }

        auto t0 = std::chrono::steady_clock::now();
        dataset_->addFrame(frame);
        torch::cuda::synchronize();
        auto t1 = std::chrono::steady_clock::now();

        if (!dataset_->is_keyframe_current_) {
            return;
        }
        total_adding_time_ += std::chrono::duration<double>(t1 - t0).count();

        if (!gaussians_->is_init_) {
            if (dataset_->pointcloud_.empty()) {
                LOG(WARNING) << "GSMapping: skipping init frame with 0 points";
                return;
            }
            gaussians_->is_init_ = true;
            gaussians_->initialize(dataset_);
            gaussians_->trainingSetup();
        } else {
            auto te0 = std::chrono::steady_clock::now();
            extend(dataset_, gaussians_);
            torch::cuda::synchronize();
            auto te1 = std::chrono::steady_clock::now();
            total_extending_time_ += std::chrono::duration<double>(te1 - te0).count();
        }

        auto tm0 = std::chrono::steady_clock::now();
        double updated_num = optimize(dataset_, gaussians_);
        torch::cuda::synchronize();
        auto tm1 = std::chrono::steady_clock::now();
        total_mapping_time_ += std::chrono::duration<double>(tm1 - tm0).count();

        LOG(INFO) << "[GS3D] Frame " << (dataset_->all_frame_num_ - 1) << ", total GS="
                  << (static_cast<double>(gaussians_->xyz_.size(0)) / 10000.0) << "w, update="
                  << (updated_num / 10000.0) << "w/iter";
    }

    void OnLoopClosed(const std::vector<Keyframe::Ptr>& all_keyframes) {
        if (!initialized_ || offline_ndt_active_) return;
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (!gaussians_->is_init_) return;

        std::unordered_map<unsigned long, SE3> kf_deltas;
        std::unordered_map<unsigned long, SE3> kf_opt_map;
        for (const auto& kf : all_keyframes) {
            if (!kf) continue;
            unsigned long id = kf->GetID();
            SE3 T_opt = kf->GetOptPose();
            kf_opt_map[id] = T_opt;

            auto it = kf_applied_poses_.find(id);
            if (it == kf_applied_poses_.end()) {
                kf_applied_poses_[id] = T_opt;
                continue;
            }
            SE3 delta = T_opt * it->second.inverse();
            double dt = delta.translation().norm();
            double dr = delta.so3().log().norm();
            if (dt > 0.01 || dr > 0.002) {
                kf_deltas[id] = delta;
                it->second = T_opt;
            }
        }

        if (kf_deltas.empty()) return;

        // 1. 刚体更新所有受影响的关键帧锚定高斯球
        gaussians_->applyLoopClosureRigidTransform(kf_deltas);

        // 2. 同步更新训练与测试相机位姿
        auto update_cams = [&](std::vector<std::shared_ptr<Camera>>& cams) {
            for (auto& cam : cams) {
                if (!cam->has_anchor_kf_) continue;
                auto it = kf_opt_map.find(cam->anchor_kf_id_);
                if (it == kf_opt_map.end()) continue;
                SE3 T_kf_cam(cam->R_kf_cam_, cam->t_kf_cam_);
                SE3 T_w_cam_new = it->second * T_kf_cam;
                cam->setPose(T_w_cam_new.rotationMatrix(), T_w_cam_new.translation());
            }
        };
        update_cams(dataset_->train_cameras_);
        update_cams(dataset_->test_cameras_);

        LOG(INFO) << "[GS3D] Loop closure applied to " << kf_deltas.size() << " anchor keyframes.";
    }

    void BuildOfflineFromNDT(const CloudPtr& global_cloud, const std::vector<Keyframe::Ptr>& all_keyframes,
                             const std::string& save_path) {
        if (!initialized_) return;
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (!global_cloud || global_cloud->empty() || cached_frames_.empty()) {
            LOG(WARNING) << "[GS3D-NDT] Skip offline build: cloud_pts="
                         << (global_cloud ? global_cloud->size() : 0)
                         << ", cached_frames=" << cached_frames_.size();
            return;
        }

        auto t_total0 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] Starting offline NDT-Anchored 3DGS reconstruction: global_pts="
                  << global_cloud->size() << ", cached_frames=" << cached_frames_.size()
                  << ", keyframes=" << all_keyframes.size();

        // 1. 使用回环收敛后的最终关键帧位姿，计算全部相机在激光 SLAM 世界系下的精确位姿
        std::unordered_map<unsigned long, SE3> kf_opt_map;
        kf_opt_map.reserve(all_keyframes.size());
        for (const auto& kf : all_keyframes) {
            if (kf) kf_opt_map[kf->GetID()] = kf->GetOptPose();
        }

        std::vector<OfflineView> views;
        views.reserve(cached_frames_.size());
        std::vector<int> train_view_indices;

        const int k_stride = std::max(1, params_.select_every_k_frame);
        for (size_t i = 0; i < cached_frames_.size(); ++i) {
            const auto& f = cached_frames_[i];
            if (!f || f->image_bgr_.empty()) continue;

            OfflineView v;
            v.frame_idx = static_cast<int>(i);
            v.is_train = ((static_cast<int>(i) + 1) % k_stride == 0);
            v.timestamp = f->timestamp_;
            v.width = f->image_bgr_.cols;
            v.height = f->image_bgr_.rows;
            v.fx = params_.fx;
            v.fy = params_.fy;
            v.cx = params_.cx;
            v.cy = params_.cy;

            SE3 T_w_cam = f->T_w_cam_;
            if (f->has_anchor_kf_) {
                auto it = kf_opt_map.find(f->anchor_kf_id_);
                if (it != kf_opt_map.end()) {
                    T_w_cam = it->second * f->T_kf_cam_;
                }
            }
            v.R_wc = T_w_cam.rotationMatrix();
            v.t_wc = T_w_cam.translation();
            v.cam_twist = f->cam_twist_;
            v.image_bgr = f->image_bgr_;
            v.sparse_depth = f->sparse_depth_;

            std::stringstream ss;
            ss << (v.is_train ? "train_" : "test_") << std::setw(4) << std::setfill('0') << i << ".jpg";
            v.image_name = ss.str();

            if (v.is_train) {
                train_view_indices.push_back(static_cast<int>(views.size()));
            }
            views.push_back(std::move(v));
        }
        // 释放缓存指针（cv::Mat 数据已移交 views）
        cached_frames_.clear();

        if (train_view_indices.empty()) {
            LOG(WARNING) << "[GS3D-NDT] No training views selected.";
            return;
        }

        // 导出全部相机位姿与内参（cameras.json），便于后续离线贴图/混合渲染/可视化复用已有建图结果
        {
            std::filesystem::create_directories(save_path);
            std::ofstream ofs(save_path + "/cameras.json");
            if (ofs.is_open()) {
                ofs << std::fixed << std::setprecision(9) << "[\n";
                for (size_t vi = 0; vi < views.size(); ++vi) {
                    const auto& v = views[vi];
                    ofs << "  {\"frame_idx\":" << v.frame_idx
                        << ",\"image_name\":\"" << v.image_name << "\""
                        << ",\"is_train\":" << (v.is_train ? "true" : "false")
                        << ",\"timestamp\":" << v.timestamp
                        << ",\"width\":" << v.width << ",\"height\":" << v.height
                        << ",\"fx\":" << v.fx << ",\"fy\":" << v.fy
                        << ",\"cx\":" << v.cx << ",\"cy\":" << v.cy
                        << ",\"R_wc\":[";
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            ofs << v.R_wc(r, c) << ((r == 2 && c == 2) ? "" : ",");
                        }
                    }
                    ofs << "],\"t_wc\":[" << v.t_wc(0) << "," << v.t_wc(1) << "," << v.t_wc(2) << "]"
                        << ",\"cam_twist\":[";
                    for (int k = 0; k < 6; ++k) {
                        ofs << v.cam_twist(k) << (k == 5 ? "" : ",");
                    }
                    ofs << "]}" << (vi + 1 < views.size() ? ",\n" : "\n");
                }
                ofs << "]\n";
                LOG(INFO) << "[GS3D-NDT] Exported " << views.size() << " camera poses to " << save_path << "/cameras.json";
            }
        }

        // 均匀抽取阶段一可视化帧索引
        std::vector<int> vis_view_indices;
        if (params_.save_stage1_vis && params_.stage1_vis_num_frames > 0) {
            int num_vis = std::min<int>(params_.stage1_vis_num_frames, static_cast<int>(train_view_indices.size()));
            for (int k = 0; k < num_vis; ++k) {
                size_t idx = (num_vis == 1)
                                 ? 0
                                 : static_cast<size_t>(k * (train_view_indices.size() - 1) / (num_vis - 1));
                vis_view_indices.push_back(train_view_indices[idx]);
            }
        }
        std::unordered_map<int, bool> is_vis_view;
        for (int vi : vis_view_indices) is_vis_view[vi] = true;

        // 1.5 可选 SAM 3 语义天空 + 行人/动态目标分割（独立子进程批量运行，退出即释放 100% 显存，自动复用磁盘缓存）
        if (params_.use_sam3_masks) {
            auto t_sam0 = std::chrono::steady_clock::now();
            const std::string sam_root = save_path + "/sam3_cache";
            const std::string frames_dir = sam_root + "/frames";
            const std::string sky_dir = sam_root + "/sky";
            const std::string dyn_dir = sam_root + "/dyn";
            std::filesystem::create_directories(frames_dir);
            std::filesystem::create_directories(sky_dir);
            std::filesystem::create_directories(dyn_dir);

            const bool mask_test = params_.sam3_mask_test_views && !params_.stage1_only;
            int exported_cnt = 0;
            for (const auto& v : views) {
                if (!v.is_train && !mask_test) continue;
                std::string stem = std::filesystem::path(v.image_name).stem().string();
                std::string fpath = frames_dir + "/" + stem + ".jpg";
                if (!std::filesystem::exists(fpath)) {
                    cv::imwrite(fpath, v.image_bgr);
                }
                ++exported_cnt;
            }

            std::ostringstream cmd;
            cmd << "HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "
                << "\"" << params_.sam3_python_bin << "\" "
                << "\"" << params_.sam3_script_path << "\" "
                << "--input_dir \"" << frames_dir << "\" "
                << "--sky_out_dir \"" << sky_dir << "\" "
                << "--dyn_out_dir \"" << dyn_dir << "\" "
                << "--weights \"" << params_.sam3_weights_path << "\" "
                << "--sky_prompts \"" << params_.sam3_sky_prompts << "\" "
                << "--dyn_prompts \"" << params_.sam3_dyn_prompts << "\" "
                << "--batch_size " << std::max(1, params_.sam3_batch_size);

            LOG(INFO) << "[GS3D-SAM3] Running batched SAM 3 on " << exported_cnt << " frames (train"
                      << (mask_test ? "+test" : "-only") << ")...";
            int ret = std::system(cmd.str().c_str());
            if (ret != 0) {
                LOG(WARNING) << "[GS3D-SAM3] SAM 3 worker exited with code " << ret
                             << ", falling back to heuristic sky mask.";
            } else {
                int loaded_sky = 0, loaded_dyn = 0, dyn_hit_frames = 0;
                double sky_pct_sum = 0.0, dyn_pct_sum = 0.0;
                for (auto& v : views) {
                    if (!v.is_train && !mask_test) continue;
                    std::string stem = std::filesystem::path(v.image_name).stem().string();
                    std::string sp = sky_dir + "/" + stem + ".png";
                    std::string dp = dyn_dir + "/" + stem + ".png";
                    if (std::filesystem::exists(sp)) {
                        cv::Mat sm = cv::imread(sp, cv::IMREAD_GRAYSCALE);
                        if (!sm.empty() && sm.rows == v.height && sm.cols == v.width) {
                            v.sky_mask = sm;
                            ++loaded_sky;
                            if (v.is_train) {
                                sky_pct_sum +=
                                    static_cast<double>(cv::countNonZero(sm)) / static_cast<double>(sm.rows * sm.cols);
                            }
                        }
                    }
                    if (std::filesystem::exists(dp)) {
                        cv::Mat dm = cv::imread(dp, cv::IMREAD_GRAYSCALE);
                        if (!dm.empty() && dm.rows == v.height && dm.cols == v.width) {
                            v.dynamic_mask = dm;
                            ++loaded_dyn;
                            int nz = cv::countNonZero(dm);
                            if (v.is_train) {
                                dyn_pct_sum += static_cast<double>(nz) / static_cast<double>(dm.rows * dm.cols);
                                if (nz > 0) ++dyn_hit_frames;
                            }
                        }
                    }
                }
                auto t_sam1 = std::chrono::steady_clock::now();
                double dt_sam = std::chrono::duration<double>(t_sam1 - t_sam0).count();
                LOG(INFO) << "[GS3D-SAM3] Loaded masks in " << std::fixed << std::setprecision(2) << dt_sam
                          << "s (sky=" << loaded_sky << ", dyn=" << loaded_dyn
                          << " | train avg sky=" << std::setprecision(1)
                          << (100.0 * sky_pct_sum / std::max<size_t>(1, train_view_indices.size()))
                          << "%, avg dyn=" << std::setprecision(2)
                          << (100.0 * dyn_pct_sum / std::max<size_t>(1, train_view_indices.size())) << "% across "
                          << dyn_hit_frames << "/" << train_view_indices.size() << " train views)";
            }
        }

        // 2. 构建 0.5m NDT 锚点并渲染 Planar 硬遮挡深度图 + 融合深度图 + 分类可视化
        NDTAnchorOptions ndt_opt;
        ndt_opt.voxel_size = params_.ndt_voxel_size;
        ndt_opt.max_normal_bound = params_.ndt_max_normal_bound;
        ndt_opt.occ_depth_tol = params_.ndt_occ_depth_tol;
        ndt_opt.max_depth = params_.ndt_max_depth;
        ndt_opt.planar_coarse_stride = params_.ndt_planar_coarse_stride;
        ndt_opt.planar_fine_stride = params_.ndt_planar_fine_stride;
        ndt_opt.grad_threshold = params_.ndt_grad_threshold;
        ndt_opt.max_gaussians_per_planar = params_.ndt_max_gs_per_planar;
        ndt_opt.max_pts_per_volumetric = params_.ndt_max_pts_per_volumetric;
        ndt_opt.completion_patch_size = params_.patch_size;
        ndt_opt.completion_max_depth = params_.ndt_completion_max_depth;
        ndt_opt.completion_mv_check = params_.ndt_completion_mv_check;
        ndt_opt.ego_clear_radius = params_.ndt_ego_clear_radius;
        ndt_opt.ego_clear_z_min = params_.ndt_ego_clear_z_min;
        ndt_opt.ego_clear_z_max = params_.ndt_ego_clear_z_max;

        std::vector<Eigen::Vector3d> traj_cam_positions;
        traj_cam_positions.reserve(views.size());
        for (const auto& v : views) {
            traj_cam_positions.push_back(v.t_wc);
        }

        NDTAnchorMap ndt_map(ndt_opt);
        auto t_ndt0 = std::chrono::steady_clock::now();
        ndt_map.BuildFromGlobalCloud(global_cloud, traj_cam_positions);
        ndt_map.RenderViewsOcclusionAndDepth(views, vis_view_indices);
        auto t_ndt1 = std::chrono::steady_clock::now();
        {
            double sky_sum = 0.0;
            for (int vi : train_view_indices) {
                const auto& sm = views[vi].sky_mask;
                if (!sm.empty()) {
                    sky_sum += static_cast<double>(cv::countNonZero(sm)) / static_cast<double>(sm.rows * sm.cols);
                }
            }
            LOG(INFO) << "[GS3D-NDT] NDT build + occlusion rendering done in "
                      << std::chrono::duration<double>(t_ndt1 - t_ndt0).count() << "s (" << train_view_indices.size()
                      << " train views, avg sky_mask=" << std::fixed << std::setprecision(1)
                      << (100.0 * sky_sum / std::max<size_t>(1, train_view_indices.size())) << "%)";
        }

        // 2.5 P0: 2-Pass 外参 + 时标快速预标定（纯 RGB 对齐锁定的 5cm LiDAR NDT 骨架，消除 Stage-1 静态深度图与 RGB 错位打架）
        if (params_.refine_extrinsic && params_.calib_prepass_views > 0 && !params_.stage1_only &&
            train_view_indices.size() >= 8) {
            auto pre_gs = ndt_map.SpawnInitialGaussians(views, /*add_completion_free_gs=*/false);
            if (!pre_gs.empty()) {
                auto pre_params = params_;
                pre_params.depth_completion = false;
                auto pre_ds = std::make_shared<Dataset>(pre_params);
                pre_ds->train_cameras_.reserve(train_view_indices.size());
                for (int vi : train_view_indices) {
                    const auto& v = views[vi];
                    cv::Mat image_rgb;
                    cv::cvtColor(v.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
                    image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);
                    auto cam = std::make_shared<Camera>();
                    cam->original_image_ = tensor_utils::cvMat2TorchTensor_Float32(image_rgb, torch::kCPU, false);
                    if (!v.sky_mask.empty()) {
                        cv::Mat sf;
                        v.sky_mask.convertTo(sf, CV_32FC1, 1.0 / 255.0);
                        cam->sky_mask_ = tensor_utils::cvMat2TorchTensor_Float32(sf, torch::kCPU, false);
                    }
                    if (!v.dynamic_mask.empty()) {
                        cv::Mat df;
                        v.dynamic_mask.convertTo(df, CV_32FC1, 1.0 / 255.0);
                        cam->dynamic_mask_ = tensor_utils::cvMat2TorchTensor_Float32(df, torch::kCPU, false);
                    }
                    cam->setIntrinsic(v.width, v.height, v.fx, v.fy, v.cx, v.cy);
                    cam->setPose(v.R_wc, v.t_wc);
                    cam->cam_twist_6d_ = v.cam_twist;
                    pre_ds->train_cameras_.push_back(std::move(cam));
                }

                auto pre_pc = std::make_shared<GaussianModel>(params_);
                pre_pc->skybox_points_num_ = 0;
                pre_pc->initializeFromNDT(ndt_map, pre_gs);
                pre_pc->is_init_ = true;
                pre_pc->trainingSetup();

                auto calib = calibrateExtrinsicPrepass(pre_ds, pre_pc, params_.calib_prepass_views);
                pre_pc.reset();
                pre_ds.reset();
                pre_gs.clear();
                c10::cuda::CUDACachingAllocator::emptyCache();

                if (calib.significant) {
                    for (auto& v : views) {
                        Eigen::Vector3d d_omega = calib.d_omega - calib.dt_img * v.cam_twist.head<3>();
                        Eigen::Vector3d d_trans = calib.d_trans - calib.dt_img * v.cam_twist.tail<3>();
                        double ang = d_omega.norm();
                        Eigen::Matrix3d dR_c = Eigen::Matrix3d::Identity();
                        if (ang > 1e-8) {
                            dR_c = Eigen::AngleAxisd(ang, d_omega / ang).toRotationMatrix();
                        }
                        Eigen::Matrix3d R_wc_new = v.R_wc * dR_c.transpose();
                        Eigen::Vector3d t_wc_new = v.t_wc - R_wc_new * d_trans;
                        v.R_wc = R_wc_new;
                        v.t_wc = t_wc_new;
                        if (!params_.use_sam3_masks) {
                            v.sky_mask.release();
                        }
                    }
                    auto t_re0 = std::chrono::steady_clock::now();
                    ndt_map.RenderViewsOcclusionAndDepth(views, vis_view_indices);
                    auto t_re1 = std::chrono::steady_clock::now();
                    LOG(INFO) << "[GS3D-NDT] Re-projected Stage-1 5cm map_depth & Planar occlusion with calibrated poses in "
                              << std::fixed << std::setprecision(2)
                              << std::chrono::duration<double>(t_re1 - t_re0).count() << "s";
                }
            }
        }

        // 3. 方案 A 深度补全主流程：
        //    - 若配置了 promptda_engine_path：对全部训练帧运行 PromptDA-Large + 帧级鲁棒米制对齐（12.9ms/帧）
        //      作为稠密锐利深度监督与盲区补全来源；可视化帧额外对比 NDT-Fused Prompt 与 SPNet。
        //    - 否则回退使用原有 SPNet 深度补全。
        const bool has_promptda =
            !params_.promptda_engine_path.empty() && std::filesystem::exists(params_.promptda_engine_path);
        if (has_promptda) {
            try {
                auto t_pda0 = std::chrono::steady_clock::now();
                DepthCompleter promptda_completer(params_.promptda_engine_path, params_.width, params_.height);
                int pda_cnt = 0;
                for (int vi : train_view_indices) {
                    auto& view = views[vi];
                    cv::Mat image_rgb;
                    cv::cvtColor(view.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
                    image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

                    // 屏蔽动态行人像素的激光深度，避免行人单帧测距污染 PromptDA 背景深度
                    auto mask_dyn_depth = [&](const cv::Mat& raw_d) -> cv::Mat {
                        if (raw_d.empty() || view.dynamic_mask.empty() || view.dynamic_mask.rows != raw_d.rows ||
                            view.dynamic_mask.cols != raw_d.cols) {
                            return raw_d;
                        }
                        cv::Mat clean_d = raw_d.clone();
                        clean_d.setTo(0.0f, view.dynamic_mask > 0);
                        return clean_d;
                    };

                    if (params_.ndt_use_map_depth) {
                        const cv::Mat& pda_input = !view.map_depth.empty() ? view.map_depth : view.sparse_depth;
                        if (!pda_input.empty()) {
                            view.promptda_map =
                                promptda_completer.complete(image_rgb, mask_dyn_depth(pda_input), view.sky_mask);
                            pda_cnt++;
                        }
                        if (is_vis_view[vi] && !view.sparse_depth.empty()) {
                            view.promptda_sparse =
                                promptda_completer.complete(image_rgb, mask_dyn_depth(view.sparse_depth), view.sky_mask);
                            pda_cnt++;
                        }
                    } else {
                        if (!view.sparse_depth.empty()) {
                            view.promptda_sparse =
                                promptda_completer.complete(image_rgb, mask_dyn_depth(view.sparse_depth), view.sky_mask);
                            pda_cnt++;
                        }
                    }
                    if (is_vis_view[vi] && !view.fused_depth.empty()) {
                        view.promptda_fused =
                            promptda_completer.complete(image_rgb, mask_dyn_depth(view.fused_depth), view.sky_mask);
                        pda_cnt++;
                    }
                }
                auto t_pda1 = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double>(t_pda1 - t_pda0).count();
                LOG(INFO) << "[GS3D-NDT] Plan-A PromptDA-Large + Robust Alignment done (" << pda_cnt
                          << " inferences in " << dt << "s, " << (dt * 1000.0 / std::max(1, pda_cnt))
                          << " ms/inference)";
            } catch (const std::exception& e) {
                LOG(WARNING) << "[GS3D-NDT] Failed to run PromptDA-Large: " << e.what();
            }
        }

        if (dataset_->depth_completion_ && dataset_->depth_completer_) {
            auto t_dc0 = std::chrono::steady_clock::now();
            // 若已启用 PromptDA 主流程，SPNet 仅在可视化帧上跑对比；否则对全部训练帧运行
            const auto& spnet_targets = has_promptda ? vis_view_indices : train_view_indices;
            for (int vi : spnet_targets) {
                auto& view = views[vi];
                cv::Mat image_rgb;
                cv::cvtColor(view.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
                image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

                if (!view.sparse_depth.empty()) {
                    view.completed_sparse = dataset_->depth_completer_->complete(image_rgb, view.sparse_depth);
                }
                if (is_vis_view[vi] && !view.fused_depth.empty()) {
                    view.completed_fused = dataset_->depth_completer_->complete(image_rgb, view.fused_depth);
                }
            }
            auto t_dc1 = std::chrono::steady_clock::now();
            LOG(INFO) << "[GS3D-NDT] SPNet depth completion (" << spnet_targets.size() << " views) done in "
                      << std::chrono::duration<double>(t_dc1 - t_dc0).count() << "s";
        }

        // 4. 分级生成初始子高斯（Planar 射线求交 + Linear/Volumetric 点云 + 盲区 Free 补全）
        auto t_sp0 = std::chrono::steady_clock::now();
        auto init_gs = ndt_map.SpawnInitialGaussians(views, params_.ndt_add_completion_free_gs);
        auto t_sp1 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] Hierarchical spawning done in "
                  << std::chrono::duration<double>(t_sp1 - t_sp0).count() << "s";

        if (init_gs.empty()) {
            LOG(WARNING) << "[GS3D-NDT] 0 initial Gaussians spawned, aborting.";
            return;
        }

        // 5. 构建 Dataset 训练/测试相机列表（方案 A：优先用鲁棒对齐后的 PromptDA 锐利深度作为深度监督）
        dataset_->train_cameras_.clear();
        dataset_->test_cameras_.clear();
        std::unordered_map<int, std::shared_ptr<Camera>> view_idx_to_cam;
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& v = views[i];
            if (!v.is_train && params_.stage1_only) continue;

            cv::Mat image_rgb;
            cv::cvtColor(v.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
            image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

            auto cam = std::make_shared<Camera>();
            cam->original_image_ = tensor_utils::cvMat2TorchTensor_Float32(image_rgb, torch::kCPU, v.is_train);
            cv::Mat sup_depth = !v.promptda_map.empty()
                                    ? v.promptda_map
                                    : (!v.promptda_sparse.empty()
                                           ? v.promptda_sparse
                                           : (!v.planar_depth.empty() ? v.planar_depth : v.sparse_depth));
            cam->original_depth_ = tensor_utils::cvMat2TorchTensor_Float32(sup_depth, torch::kCPU, v.is_train);

            // Tier-1 metric LiDAR depth (5cm global map + Planar NDT, strictly uncontaminated by PromptDA)
            cv::Mat metric_lidar = !v.fused_depth.empty()
                                       ? v.fused_depth
                                       : (!v.map_depth.empty()
                                              ? v.map_depth
                                              : (!v.planar_depth.empty() ? v.planar_depth : v.sparse_depth));
            if (!metric_lidar.empty()) {
                cam->lidar_depth_ = tensor_utils::cvMat2TorchTensor_Float32(metric_lidar, torch::kCPU, v.is_train);
            }

            // Outdoor sky mask (1.0=sky, 0.0=scene) for sky-free mapping & Non-Sky FG evaluation
            cv::Mat sky_u8 = v.sky_mask;
            if (sky_u8.empty() && params_.mask_sky) {
                sky_u8 = NDTAnchorMap::EstimateSkyMask(v);
            }
            if (!sky_u8.empty()) {
                cv::Mat sky_f32;
                sky_u8.convertTo(sky_f32, CV_32FC1, 1.0 / 255.0);
                cam->sky_mask_ = tensor_utils::cvMat2TorchTensor_Float32(sky_f32, torch::kCPU, v.is_train);
            }
            if (!v.dynamic_mask.empty()) {
                cv::Mat dyn_f32;
                v.dynamic_mask.convertTo(dyn_f32, CV_32FC1, 1.0 / 255.0);
                cam->dynamic_mask_ = tensor_utils::cvMat2TorchTensor_Float32(dyn_f32, torch::kCPU, v.is_train);
            }

            cam->image_name_ = v.image_name;
            cam->timestamp_ = v.timestamp;
            cam->setIntrinsic(v.width, v.height, v.fx, v.fy, v.cx, v.cy);
            cam->setPose(v.R_wc, v.t_wc);
            cam->cam_twist_6d_ = v.cam_twist;

            if (v.is_train) {
                dataset_->train_cameras_.push_back(cam);
                view_idx_to_cam[static_cast<int>(i)] = cam;
            } else {
                dataset_->test_cameras_.push_back(cam);
            }
        }

        // 5.5 若启用混合平面可微贴图（PlanarAtlas）：构建共面大平面 + 热启动 + 自动玻璃镂空，并跳过已被贴图覆盖的平面初始高斯
        if (params_.use_planar_atlas) {
            PlanarAtlasOptions pa_opt;
            pa_opt.include_walls = params_.planar_atlas_include_walls;
            pa_opt.texel_size = params_.planar_atlas_texel_size;
            pa_opt.max_atlas_dim = params_.planar_atlas_max_dim;
            pa_opt.max_rms_m = params_.planar_atlas_max_rms;
            pa_opt.cull_thick_m = params_.planar_atlas_cull_thick;
            pa_opt.min_voxels = params_.planar_atlas_min_voxels;
            pa_opt.warm_epochs = params_.planar_atlas_warm_epochs;
            pa_opt.auto_glass_punch = params_.planar_atlas_auto_glass_punch;
            pa_opt.glass_l1_thresh = params_.planar_atlas_glass_l1_thresh;
            pa_opt.atlas_lr = params_.planar_atlas_lr;
            pa_opt.tv_weight = params_.planar_atlas_tv_weight;
            pa_opt.floater_reg_weight = params_.planar_atlas_floater_reg;
            pa_opt.use_soft_alpha = params_.planar_atlas_use_soft_alpha;
            pa_opt.alpha_lr = params_.planar_atlas_alpha_lr;
            pa_opt.alpha_bin_weight = params_.planar_atlas_alpha_bin_weight;

            std::vector<Eigen::Vector3d> train_cam_pos;
            train_cam_pos.reserve(dataset_->train_cameras_.size());
            for (const auto& cam : dataset_->train_cameras_) {
                Eigen::Matrix3d R_wc = cam->R_cw_.transpose();
                train_cam_pos.push_back(-R_wc * cam->t_cw_);
            }
            auto atlas = std::make_shared<PlanarAtlas>();
            if (atlas->BuildFromNDT(ndt_map, pa_opt, train_cam_pos)) {
                atlas->WarmStartAndAutoPunch(dataset_->train_cameras_);
                std::vector<InitialSubGaussian> filtered_gs;
                filtered_gs.reserve(init_gs.size());
                size_t skipped_planar = 0;
                size_t skipped_completion = 0;
                const double comp_thick = std::max(0.08, pa_opt.cull_thick_m);
                for (auto& g : init_gs) {
                    if (g.source == SubGaussianSource::PLANAR_RAY &&
                        atlas->IsPointOnAtlas(g.pos_world, pa_opt.cull_thick_m)) {
                        ++skipped_planar;
                        continue;
                    }
                    if (g.source == SubGaussianSource::FREE_COMPLETION &&
                        atlas->IsPointOnAtlas(g.pos_world, comp_thick)) {
                        ++skipped_completion;
                        continue;
                    }
                    filtered_gs.push_back(std::move(g));
                }
                LOG(INFO) << "[GS3D-NDT] PlanarAtlas skipped " << (skipped_planar + skipped_completion) << " / "
                          << init_gs.size() << " redundant initial Gaussians (planar=" << skipped_planar
                          << ", completion=" << skipped_completion
                          << ") -> remaining init GS=" << filtered_gs.size();
                init_gs = std::move(filtered_gs);
                gaussians_->planar_atlas_ = atlas;
            }
        }

        // 6. 紧耦合初始化 GaussianModel
        gaussians_->initializeFromNDT(ndt_map, init_gs);
        gaussians_->is_init_ = true;
        gaussians_->trainingSetup();

        // 7. 导出阶段一可视化结果，并保留抽样帧的 Iter-0 渲染供阶段二训练前后对比
        struct VisSnapshot {
            int frame_idx = 0;
            std::string image_name;
            cv::Mat gt_bgr;
            cv::Mat iter0_bgr;
            cv::Mat aligned_depth;
            cv::Mat map_depth_gt;
            std::shared_ptr<Camera> cam;
        };
        std::vector<VisSnapshot> stage2_snapshots;

        std::filesystem::create_directories(save_path);
        if (params_.save_stage1_vis && !vis_view_indices.empty()) {
            std::string vis_dir = save_path + "/stage1_vis";
            std::filesystem::create_directories(vis_dir);
            torch::NoGradGuard no_grad;
            torch::Tensor bg = gaussians_->white_background_ ? torch::ones({3}, torch::kFloat32).cuda()
                                                             : torch::zeros({3}, torch::kFloat32).cuda();

            for (int vi : vis_view_indices) {
                const auto& v = views[vi];
                std::stringstream ss;
                ss << "frame_" << std::setw(4) << std::setfill('0') << v.frame_idx;
                std::string prefix = vis_dir + "/" + ss.str();

                NDTAnchorMap::SaveStage1DepthAndNDTVis(v, prefix + "_depth_ndt.jpg", params_.ndt_completion_max_depth);
                if (!v.promptda_map.empty() || !v.promptda_sparse.empty()) {
                    NDTAnchorMap::SaveStage1MapVsWindowDepthVis(v, prefix + "_map_vs_window_depth.jpg",
                                                                params_.ndt_completion_max_depth);
                }
                if (!v.promptda_sparse.empty() || !v.promptda_fused.empty()) {
                    NDTAnchorMap::SaveStage1SPNetVsPromptDAVis(v, prefix + "_spnet_vs_promptda.jpg",
                                                               params_.ndt_completion_max_depth);
                }

                cv::Mat iter0_bgr, iter0_depth;
                auto cam_it = view_idx_to_cam.find(vi);
                if (cam_it != view_idx_to_cam.end()) {
                    auto render_pkg = render(cam_it->second, gaussians_, bg, false);
                    auto r_img = std::get<0>(render_pkg).clamp(0, 1);
                    auto r_dep = std::get<1>(render_pkg);
                    int H = r_img.size(1), W = r_img.size(2);

                    torch::Tensor rgb_u8 =
                        r_img.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
                    cv::Mat rgb_mat(H, W, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
                    cv::cvtColor(rgb_mat, iter0_bgr, cv::COLOR_RGB2BGR);

                    torch::Tensor dep_cpu = r_dep.to(torch::kCPU).contiguous();
                    iter0_depth = cv::Mat(H, W, CV_32FC1, dep_cpu.data_ptr<float>()).clone();

                    VisSnapshot snap;
                    snap.frame_idx = v.frame_idx;
                    snap.image_name = v.image_name;
                    snap.gt_bgr = v.image_bgr.clone();
                    snap.iter0_bgr = iter0_bgr.clone();
                    snap.aligned_depth = !v.promptda_map.empty()
                                             ? v.promptda_map.clone()
                                             : (!v.promptda_sparse.empty() ? v.promptda_sparse.clone()
                                                                           : v.planar_depth.clone());
                    snap.map_depth_gt = v.map_depth.clone();
                    snap.cam = cam_it->second;
                    stage2_snapshots.push_back(std::move(snap));
                }

                NDTAnchorMap::SaveStage1InitAndRenderVis(v, init_gs, iter0_bgr, iter0_depth,
                                                         prefix + "_init_render.jpg", params_.ndt_completion_max_depth);
            }
            LOG(INFO) << "[GS3D-NDT] Saved " << vis_view_indices.size() << " Stage-1 visualization pairs to "
                      << vis_dir;
        }

        if (params_.stage1_only) {
            gaussians_->saveMap(save_path);
            auto t_total1 = std::chrono::steady_clock::now();
            LOG(INFO) << "[GS3D-NDT] Stage-1 only mode finished in "
                      << std::chrono::duration<double>(t_total1 - t_total0).count()
                      << "s. Check " << save_path << "/stage1_vis/ before enabling full training.";
            return;
        }

        // 释放离线预处理中间帧缓存（cv::Mat 图像与深度图已转存至 Dataset Camera），降低 Stage-2 内存峰值
        views.clear();
        views.shrink_to_fit();
        init_gs.clear();
        init_gs.shrink_to_fit();

        // 8. 离线全局多轮训练（Stage 2）
        auto t_opt0 = std::chrono::steady_clock::now();
        optimizeOfflineNDT(dataset_, gaussians_, params_.offline_total_iters, save_path);
        torch::cuda::synchronize();
        auto t_opt1 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] Offline optimization finished in "
                  << std::chrono::duration<double>(t_opt1 - t_opt0).count() << "s";

        torch::NoGradGuard no_grad;

        // 9. 导出阶段二训练前后 6 宫格对比图（GT / Iter-0 / Final RGB / PromptDA Aligned Depth / Final Depth / Error）
        if (!stage2_snapshots.empty()) {
            std::string vis2_dir = save_path + "/stage2_vis";
            std::filesystem::create_directories(vis2_dir);
            torch::Tensor bg = gaussians_->white_background_ ? torch::ones({3}, torch::kFloat32).cuda()
                                                             : torch::zeros({3}, torch::kFloat32).cuda();

            auto draw_title = [](cv::Mat& img, const std::string& t1, const std::string& t2) {
                int bar_h = t2.empty() ? 28 : 48;
                cv::Mat roi = img(cv::Rect(0, 0, img.cols, std::min(bar_h, img.rows)));
                cv::Mat ov(roi.size(), roi.type(), cv::Scalar(20, 20, 20));
                cv::addWeighted(ov, 0.72, roi, 0.28, 0.0, roi);
                cv::putText(img, t1, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(255, 255, 255), 1,
                            cv::LINE_AA);
                if (!t2.empty()) {
                    cv::putText(img, t2, cv::Point(10, 40), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(190, 235, 255),
                                1, cv::LINE_AA);
                }
            };

            double total_dep_abs = 0.0, total_dep_sq = 0.0;
            int64_t total_dep_cnt = 0;
            for (const auto& snap : stage2_snapshots) {
                auto render_pkg = render(snap.cam, gaussians_, bg, gaussians_->apply_exposure_, false, 1.0f,
                                         torch::Tensor(), snap.cam->exposure_3x4_, snap.cam->bilateral_grid_);
                auto r_img = std::get<0>(render_pkg).clamp(0, 1);
                auto r_dep = std::get<1>(render_pkg);
                auto gt_gpu = snap.cam->original_image_.cuda().clamp(0, 1);
                double psnr_val = loss_utils::psnr(r_img, gt_gpu).mean().item<double>();
                double ssim_val = loss_utils::ssim(r_img, gt_gpu).item<double>();
                double fg_psnr_val = -1.0;
                const bool use_fg_eval =
                    (gaussians_->mask_sky_ && snap.cam->sky_mask_.defined() && snap.cam->sky_mask_.numel() > 0) ||
                    (gaussians_->mask_dynamic_ && snap.cam->dynamic_mask_.defined() && snap.cam->dynamic_mask_.numel() > 0);
                if (use_fg_eval) {
                    auto valid_2d = torch::ones({r_img.size(1), r_img.size(2)},
                                                torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
                    if (gaussians_->mask_sky_ && snap.cam->sky_mask_.defined() && snap.cam->sky_mask_.numel() > 0) {
                        valid_2d = valid_2d & (snap.cam->sky_mask_.cuda().squeeze(0) < 0.5f);
                    }
                    if (gaussians_->mask_dynamic_ && snap.cam->dynamic_mask_.defined() &&
                        snap.cam->dynamic_mask_.numel() > 0) {
                        valid_2d = valid_2d & (snap.cam->dynamic_mask_.cuda().squeeze(0) < 0.5f);
                    }
                    auto fg_m = valid_2d.unsqueeze(0).expand_as(r_img);
                    auto fg_cnt = fg_m.to(torch::kFloat32).sum().item<double>();
                    if (fg_cnt > 10.0) {
                        auto fg_mse = (torch::where(fg_m, (r_img - gt_gpu).pow(2), 0.0f).sum() / fg_cnt)
                                          .clamp_min(1e-10f)
                                          .item<double>();
                        fg_psnr_val = 10.0 * std::log10(1.0 / fg_mse);
                    }
                }

                int H = r_img.size(1), W = r_img.size(2);
                torch::Tensor rgb_u8 =
                    r_img.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
                cv::Mat rgb_mat(H, W, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
                cv::Mat final_bgr;
                cv::cvtColor(rgb_mat, final_bgr, cv::COLOR_RGB2BGR);

                torch::Tensor dep_cpu = r_dep.to(torch::kCPU).contiguous();
                cv::Mat final_depth(H, W, CV_32FC1, dep_cpu.data_ptr<float>());

                // Compute 3D geometric accuracy of final rendered 3DGS depth vs real 5cm LiDAR map_depth
                std::string dep_metric_str = "Tightly-coupled NDT-Anchored geometry";
                float max_d = static_cast<float>(params_.ndt_completion_max_depth);
                if (!snap.map_depth_gt.empty() && snap.map_depth_gt.rows == H && snap.map_depth_gt.cols == W) {
                    double s_abs = 0.0, s_sq = 0.0;
                    int cnt = 0;
                    for (int y = 0; y < H; ++y) {
                        const float* pptr = final_depth.ptr<float>(y);
                        const float* gptr = snap.map_depth_gt.ptr<float>(y);
                        for (int x = 0; x < W; ++x) {
                            float g = gptr[x];
                            float p = pptr[x];
                            if (g > 0.3f && g < max_d && p > 0.1f && std::isfinite(p)) {
                                double e = std::abs(static_cast<double>(p) - static_cast<double>(g));
                                s_abs += e;
                                s_sq += e * e;
                                cnt++;
                            }
                        }
                    }
                    if (cnt > 0) {
                        total_dep_abs += s_abs;
                        total_dep_sq += s_sq;
                        total_dep_cnt += cnt;
                        std::ostringstream doss;
                        doss << std::fixed << std::setprecision(3) << "vs 5cm LiDAR: MAE=" << (s_abs / cnt)
                             << "m | RMSE=" << std::sqrt(s_sq / cnt) << "m";
                        dep_metric_str = doss.str();
                    }
                }

                cv::Mat abs_diff_bgr, abs_gray, err_heat;
                cv::absdiff(final_bgr, snap.gt_bgr, abs_diff_bgr);
                cv::cvtColor(abs_diff_bgr, abs_gray, cv::COLOR_BGR2GRAY);
                abs_gray.convertTo(abs_gray, CV_8UC1, 4.0);
                cv::applyColorMap(abs_gray, err_heat, cv::COLORMAP_INFERNO);

                cv::Mat p1 = snap.gt_bgr.clone();
                draw_title(p1, "1. Ground Truth RGB (" + snap.image_name + ")",
                           std::to_string(W) + "x" + std::to_string(H));
                cv::Mat p2 = snap.iter0_bgr.clone();
                draw_title(p2, "2. Iter-0 NDT-Anchored Init", "Before optimization");

                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2);
                if (fg_psnr_val > 0.0) {
                    oss << "FG-PSNR=" << fg_psnr_val << " dB (Full=" << psnr_val << ") | SSIM=" << std::setprecision(3)
                        << ssim_val;
                } else {
                    oss << "PSNR=" << psnr_val << " dB | SSIM=" << std::setprecision(3) << ssim_val;
                }
                cv::Mat p3 = final_bgr.clone();
                draw_title(p3, "3. Final Trained Render (" + std::to_string(params_.offline_total_iters) + " iters)",
                           oss.str());

                cv::Mat p4 = NDTAnchorMap::ColorizeDepth(snap.aligned_depth, max_d);
                draw_title(p4, "4. PromptDA-Large Aligned Depth",
                           std::string(params_.ndt_use_map_depth ? "5cm Map Prompt" : "Old Window Prompt") + " (0-" +
                               std::to_string(int(max_d)) + "m)");
                cv::Mat p5 = NDTAnchorMap::ColorizeDepth(final_depth, max_d);
                draw_title(p5, "5. Final 3DGS Rendered Depth", dep_metric_str);
                cv::Mat p6 = err_heat;
                draw_title(p6, "6. Abs RGB Error (x4 amplified)", "Dark = accurate, bright = residual");

                cv::Mat r1, r2, grid;
                cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, r1);
                cv::hconcat(std::vector<cv::Mat>{p4, p5, p6}, r2);
                cv::vconcat(r1, r2, grid);

                std::stringstream ss;
                ss << vis2_dir << "/frame_" << std::setw(4) << std::setfill('0') << snap.frame_idx
                   << "_final_compare.jpg";
                cv::imwrite(ss.str(), grid);
            }
            if (total_dep_cnt > 0) {
                LOG(INFO) << "[GS3D-NDT] Final 3DGS Rendered Depth vs 5cm LiDAR (" << stage2_snapshots.size()
                          << " views, " << total_dep_cnt << " pts) | MAE=" << std::fixed << std::setprecision(3)
                          << (total_dep_abs / total_dep_cnt) << " m | RMSE=" << std::sqrt(total_dep_sq / total_dep_cnt)
                          << " m";
            }
            LOG(INFO) << "[GS3D-NDT] Saved " << stage2_snapshots.size() << " Stage-2 comparison sheets to " << vis2_dir;
        }

        if (params_.evaluate_on_save) {
            evaluateVisualQuality(dataset_, gaussians_, save_path, params_.lpips_path, params_.save_render_images);
        }
        gaussians_->saveMap(save_path);
        LOG(INFO) << "[GS3D-NDT] Saved final NDT-Anchored 3DGS map to " << save_path << "/point_cloud.ply";

        if (params_.save_tour_video) {
            // Prefer refined camera positions AND real optical axes (sorted by timestamp) over raw IMU keyframes
            // so handheld/side-looking datasets (e.g. FAST-LIVO2 Retail_Street) follow the true camera viewing direction.
            struct TimedCamPose {
                double ts;
                Eigen::Vector3d pos;
                Eigen::Vector3d fwd;
            };
            std::vector<TimedCamPose> timed_cams;
            if (dataset_) {
                timed_cams.reserve(dataset_->train_cameras_.size() + dataset_->test_cameras_.size());
                auto push_cam = [&](const std::shared_ptr<Camera>& c) {
                    if (!c) return;
                    Eigen::Matrix3d R_wc = c->R_cw_.transpose();
                    timed_cams.push_back({c->timestamp_, -R_wc * c->t_cw_, R_wc.col(2)});
                };
                for (const auto& c : dataset_->train_cameras_) push_cam(c);
                for (const auto& c : dataset_->test_cameras_) push_cam(c);
            }
            std::vector<Eigen::Vector3d> tour_pts;
            std::vector<Eigen::Vector3d> tour_fwds;
            if (timed_cams.size() >= 2) {
                std::sort(timed_cams.begin(), timed_cams.end(),
                          [](const TimedCamPose& a, const TimedCamPose& b) { return a.ts < b.ts; });
                tour_pts.reserve(timed_cams.size());
                tour_fwds.reserve(timed_cams.size());
                for (const auto& tc : timed_cams) {
                    tour_pts.push_back(tc.pos);
                    tour_fwds.push_back(tc.fwd);
                }
            } else {
                tour_pts.reserve(all_keyframes.size());
                for (const auto& kf : all_keyframes) {
                    if (kf) tour_pts.push_back(kf->GetOptPose().translation());
                }
            }
            SaveTourVideo(tour_pts, save_path + "/tour.mp4", tour_fwds);
        }
    }

    void SaveTourVideo(const std::vector<Eigen::Vector3d>& raw_traj_pts,
                       const std::string& video_path,
                       const std::vector<Eigen::Vector3d>& raw_cam_fwds = {}) {
        if (!gaussians_ || !gaussians_->is_init_ || raw_traj_pts.size() < 2) return;
        const bool has_cam_fwds = (raw_cam_fwds.size() == raw_traj_pts.size());
        auto traj = BuildSmoothedTrajectory(raw_traj_pts, 2000, raw_cam_fwds);
        if (traj.size() < 2) {
            LOG(WARNING) << "[GS3D] Trajectory too short for tour video, skipping.";
            return;
        }

        const double total_len = traj.back().dist;
        const int W = std::max(320, (params_.tour_video_width / 2) * 2);
        const int H = std::max(240, (params_.tour_video_height / 2) * 2);
        const int fps = std::clamp(params_.tour_video_fps, 10, 60);
        double speed = std::max(0.5, params_.tour_video_speed);
        if (params_.tour_video_max_sec > 1.0 && (total_len / speed) > params_.tour_video_max_sec) {
            speed = total_len / params_.tour_video_max_sec;
        }
        const double duration_sec = total_len / speed;
        const int num_frames = std::max(2, static_cast<int>(std::ceil(duration_sec * fps)) + 1);

        const double fov_rad = std::clamp(params_.tour_video_fov, 25.0, 120.0) * M_PI / 180.0;
        const double fx = 0.5 * W / std::tan(fov_rad * 0.5);
        const double fy = fx;
        const double cx = 0.5 * W;
        const double cy = 0.5 * H;

        // Open ffmpeg H.264 pipe (fallback to cv::VideoWriter mp4v if ffmpeg unavailable)
        std::string escaped_path;
        for (char c : video_path) {
            if (c == '\'') escaped_path += "'\\''";
            else escaped_path += c;
        }
        std::ostringstream cmd;
        cmd << "ffmpeg -y -loglevel error -f rawvideo -vcodec rawvideo -pix_fmt bgr24 -s " << W << "x" << H
            << " -r " << fps << " -i - -c:v libx264 -pix_fmt yuv420p -preset fast -crf "
            << (params_.tour_video_tech_style ? 18 : 20) << " -movflags +faststart '" << escaped_path << "'";
        FILE* ff_pipe = popen(cmd.str().c_str(), "w");
        cv::VideoWriter cv_writer;
        bool use_ffmpeg = (ff_pipe != nullptr);
        if (!use_ffmpeg) {
            cv_writer.open(video_path, cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps, cv::Size(W, H));
            if (!cv_writer.isOpened()) {
                LOG(WARNING) << "[GS3D] Failed to open video writer for " << video_path;
                return;
            }
        }

        auto t0 = std::chrono::steady_clock::now();
        torch::NoGradGuard no_grad;
        torch::Tensor bg = gaussians_->white_background_ ? torch::ones({3}, torch::kFloat32).cuda()
                                                         : torch::zeros({3}, torch::kFloat32).cuda();
        auto cam = std::make_shared<Camera>();
        cam->setIntrinsic(W, H, fx, fy, cx, cy);

        // Precompute normalized camera rays for subtle daylight sky compositing in sky-free outdoor mode
        const bool composite_outdoor_sky = (gaussians_->mask_sky_ && !gaussians_->white_background_);
        torch::Tensor cam_ray_x, cam_ray_y, cam_ray_z;
        torch::Tensor sky_horizon_rgb, sky_zenith_rgb;
        if (composite_outdoor_sky) {
            auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
            auto xs = (torch::arange(W, opts) + 0.5f - static_cast<float>(cx)) / static_cast<float>(fx);
            auto ys = (torch::arange(H, opts) + 0.5f - static_cast<float>(cy)) / static_cast<float>(fy);
            auto gx = xs.unsqueeze(0).expand({H, W});
            auto gy = ys.unsqueeze(1).expand({H, W});
            auto gz = torch::ones({H, W}, opts);
            auto inv_n = torch::rsqrt(gx * gx + gy * gy + gz * gz);
            cam_ray_x = (gx * inv_n).contiguous();
            cam_ray_y = (gy * inv_n).contiguous();
            cam_ray_z = (gz * inv_n).contiguous();
            sky_horizon_rgb = torch::tensor({0.84f, 0.89f, 0.94f}, opts).view({3, 1, 1});
            sky_zenith_rgb = torch::tensor({0.48f, 0.68f, 0.90f}, opts).view({3, 1, 1});
        }

        // Visual polyline trajectory: sit slightly below camera when height_offset is small so it doesn't slice lens
        std::vector<SmoothTrajPoint> overlay_traj = traj;
        const double overlay_drop = std::max(0.0, 0.45 - params_.tour_video_height_offset);
        if (overlay_drop > 1e-3) {
            for (auto& pt : overlay_traj) pt.pos.z() -= overlay_drop;
        }

        const double dt = 1.0 / fps;
        const double smooth_lvl = std::clamp(params_.tour_video_smooth, 0.0, 0.95);
        const double speed_scale = std::max(1.0, speed / 4.0);
        const double tau_pos = (0.05 + smooth_lvl * smooth_lvl * 1.1) / speed_scale;
        const double tau_ang = (0.08 + smooth_lvl * smooth_lvl * 1.6) / speed_scale;
        const double a_pos = (smooth_lvl > 0.01) ? (1.0 - std::exp(-dt / tau_pos)) : 1.0;
        const double a_ang = (smooth_lvl > 0.01) ? (1.0 - std::exp(-dt / tau_ang)) : 1.0;

        auto sample_traj = [&](double d) -> SmoothTrajPoint {
            d = std::clamp(d, 0.0, total_len);
            auto it = std::lower_bound(traj.begin(), traj.end(), d,
                                       [](const SmoothTrajPoint& p, double val) { return p.dist < val; });
            if (it == traj.begin()) return traj.front();
            if (it == traj.end()) return traj.back();
            const auto& p1 = *it;
            const auto& p0 = *(it - 1);
            double seg = p1.dist - p0.dist;
            double alpha = (seg > 1e-6) ? std::clamp((d - p0.dist) / seg, 0.0, 1.0) : 0.0;
            SmoothTrajPoint res;
            res.pos = (1.0 - alpha) * p0.pos + alpha * p1.pos;
            res.yaw = LerpAngle(p0.yaw, p1.yaw, alpha);
            res.pitch = (1.0 - alpha) * p0.pitch + alpha * p1.pitch;
            res.dist = d;
            return res;
        };

        const double pitch_bias = has_cam_fwds ? 0.0 : -0.04;

        // Precompute subtle filmic S-curve LUT & soft vignette for tech showcase mode
        cv::Mat film_lut(1, 256, CV_8UC3);
        for (int i = 0; i < 256; ++i) {
            double x = i / 255.0;
            double b_val = std::clamp(x - 0.042 * std::sin(2.0 * M_PI * x), 0.0, 1.0);
            film_lut.at<cv::Vec3b>(0, i) = cv::Vec3b(
                static_cast<uint8_t>(std::clamp((b_val + 0.014 * (1.0 - b_val) * b_val) * 255.0, 0.0, 255.0)),
                static_cast<uint8_t>(std::clamp((b_val + 0.004 * (1.0 - b_val) * b_val) * 255.0, 0.0, 255.0)),
                static_cast<uint8_t>(std::clamp((b_val - 0.006 * (1.0 - b_val) * b_val) * 255.0, 0.0, 255.0)));
        }
        cv::Mat vig_mask(H, W, CV_32FC1);
        for (int y = 0; y < H; ++y) {
            float ny = (2.0f * y) / std::max(1, H - 1) - 1.0f;
            float* row = vig_mask.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                float nx = (2.0f * x) / std::max(1, W - 1) - 1.0f;
                float r2 = nx * nx * 0.85f + ny * ny;
                row[x] = std::clamp(1.0f - 0.16f * std::max(0.0f, r2 - 0.35f), 0.80f, 1.0f);
            }
        }
        const int64_t num_gs = gaussians_->xyz_.defined() ? gaussians_->xyz_.size(0) : 0;
        Eigen::Vector3d cur_pos = traj.front().pos + Eigen::Vector3d(0.0, 0.0, params_.tour_video_height_offset);
        double cur_yaw = traj.front().yaw;
        double cur_pitch = std::clamp(traj.front().pitch + pitch_bias, -1.2, 1.2);

        for (int f = 0; f < num_frames; ++f) {
            const double t_sec = static_cast<double>(f) * dt;
            double d = std::min(total_len, t_sec * speed);
            auto target = sample_traj(d);
            Eigen::Vector3d target_pos = target.pos + Eigen::Vector3d(0.0, 0.0, params_.tour_video_height_offset);
            double target_yaw = target.yaw;
            double target_pitch = std::clamp(target.pitch + pitch_bias, -1.2, 1.2);
            if (f == 0) {
                cur_pos = target_pos;
                cur_yaw = target_yaw;
                cur_pitch = target_pitch;
            } else {
                cur_pos += (target_pos - cur_pos) * a_pos;
                cur_yaw = LerpAngle(cur_yaw, target_yaw, a_ang);
                cur_pitch += (target_pitch - cur_pitch) * a_ang;
            }

            Eigen::Matrix3d R_wc = YawPitchToRwc(cur_yaw, cur_pitch);
            cam->setPose(R_wc, cur_pos);
            auto render_pkg = render(cam, gaussians_, bg, false);
            auto r_img = std::get<0>(render_pkg).clamp(0, 1);
            if (composite_outdoor_sky) {
                auto r_T = std::get<2>(render_pkg).squeeze(0).clamp(0.0f, 1.0f);
                // World ray vertical component sin(elevation) = R_wc(2, :) . ray_cam
                auto sin_el = static_cast<float>(R_wc(2, 0)) * cam_ray_x +
                              static_cast<float>(R_wc(2, 1)) * cam_ray_y +
                              static_cast<float>(R_wc(2, 2)) * cam_ray_z;
                auto sky_w = ((sin_el + 0.03f) / 0.08f).clamp(0.0f, 1.0f);
                auto t_el = (sin_el * 1.8f).clamp(0.0f, 1.0f).unsqueeze(0);
                auto sky_rgb = (1.0f - t_el) * sky_horizon_rgb + t_el * sky_zenith_rgb;
                r_img = (r_img + (r_T * sky_w).unsqueeze(0) * sky_rgb).clamp(0.0f, 1.0f);
            }
            auto r_dep = std::get<1>(render_pkg);

            torch::Tensor rgb_u8 =
                r_img.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
            cv::Mat rgb_mat(H, W, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
            cv::Mat bgr_frame;
            cv::cvtColor(rgb_mat, bgr_frame, cv::COLOR_RGB2BGR);

            bool scan_active = false;
            if (params_.tour_video_tech_style) {
                cv::LUT(bgr_frame, film_lut, bgr_frame);
                for (int y = 0; y < H; ++y) {
                    const float* vrow = vig_mask.ptr<float>(y);
                    cv::Vec3b* dst = bgr_frame.ptr<cv::Vec3b>(y);
                    for (int x = 0; x < W; ++x) {
                        float v = vrow[x];
                        dst[x][0] = static_cast<uint8_t>(dst[x][0] * v);
                        dst[x][1] = static_cast<uint8_t>(dst[x][1] * v);
                        dst[x][2] = static_cast<uint8_t>(dst[x][2] * v);
                    }
                }
                if (params_.tour_video_scan_sweep && duration_sec >= 12.0) {
                    double t_start = duration_sec * 0.22;
                    double t_dur = std::min(4.8, duration_sec * 0.12);
                    if (t_sec >= t_start && t_sec <= t_start + t_dur) {
                        double u = (t_sec - t_start) / std::max(1e-3, t_dur);
                        double sfrac = (u < 0.38) ? (0.72 * EaseInOutCubic(u / 0.38))
                                                  : ((u < 0.62) ? 0.72 : (0.72 * (1.0 - EaseInOutCubic((u - 0.62) / 0.38))));
                        if (sfrac > 0.005) {
                            scan_active = true;
                            ApplyCyberDepthScanSweep(bgr_frame, r_dep, sfrac, 35.0f);
                        }
                    }
                }
            }

            if (params_.tour_video_overlay_traj) {
                Draw3DTrajectoryOverlay(bgr_frame, overlay_traj, R_wc, cur_pos, fx, fy, cx, cy, d, t_sec,
                                        params_.tour_video_tech_style);
            }
            if (params_.tour_video_minimap) {
                DrawBEVMinimapOverlay(bgr_frame, traj, cur_pos, cur_yaw, d, t_sec, params_.tour_video_tech_style);
            }

            if (params_.tour_video_tech_style && W >= 640 && H >= 360) {
                // 4-corner framing brackets
                cv::Mat ov = bgr_frame.clone();
                const cv::Scalar bc(235, 215, 110);
                int m = 12, bl = 22;
                cv::line(ov, {m, m}, {m + bl, m}, bc, 1, cv::LINE_AA);
                cv::line(ov, {m, m}, {m, m + bl}, bc, 1, cv::LINE_AA);
                cv::line(ov, {W - 1 - m, m}, {W - 1 - m - bl, m}, bc, 1, cv::LINE_AA);
                cv::line(ov, {W - 1 - m, m}, {W - 1 - m, m + bl}, bc, 1, cv::LINE_AA);
                cv::line(ov, {m, H - 1 - m}, {m + bl, H - 1 - m}, bc, 1, cv::LINE_AA);
                cv::line(ov, {m, H - 1 - m}, {m, H - 1 - m - bl}, bc, 1, cv::LINE_AA);
                cv::line(ov, {W - 1 - m, H - 1 - m}, {W - 1 - m - bl, H - 1 - m}, bc, 1, cv::LINE_AA);
                cv::line(ov, {W - 1 - m, H - 1 - m}, {W - 1 - m, H - 1 - m - bl}, bc, 1, cv::LINE_AA);
                cv::addWeighted(ov, 0.38, bgr_frame, 0.62, 0.0, bgr_frame);

                // Top-left frosted telemetry card
                DrawFrostedPanel(bgr_frame, 24, 22, 368, 74, cv::Scalar(18, 12, 7), 0.68,
                                 cv::Scalar(215, 185, 45), 0.45, true, 9);
                double pulse = 0.55 + 0.45 * std::sin(t_sec * 4.5);
                cv::circle(bgr_frame, {40, 39}, 4, cv::Scalar(255 * pulse, 235 * pulse, 45 * pulse), -1, cv::LINE_AA);
                cv::putText(bgr_frame, "LIGHTNING-LM // 3DGS FLYTHROUGH", {52, 43}, cv::FONT_HERSHEY_SIMPLEX, 0.45,
                            cv::Scalar(255, 238, 105), 1, cv::LINE_AA);
                std::ostringstream s1, s2;
                s1 << std::fixed << std::setprecision(2) << (num_gs / 1e6) << "M GAUSSIANS  |  "
                   << std::setprecision(1) << speed << " m/s";
                s2 << "DIST " << std::fixed << std::setprecision(1) << d << "/" << total_len << "m  ALT "
                   << std::showpos << cur_pos.z() << "m";
                cv::putText(bgr_frame, s1.str(), {38, 64}, cv::FONT_HERSHEY_SIMPLEX, 0.40, cv::Scalar(225, 232, 240),
                            1, cv::LINE_AA);
                cv::putText(bgr_frame, s2.str(), {38, 84}, cv::FONT_HERSHEY_SIMPLEX, 0.42, cv::Scalar(248, 246, 238),
                            1, cv::LINE_AA);

                // Top-right status pill
                DrawFrostedPanel(bgr_frame, W - 216, 22, 192, 32,
                                 scan_active ? cv::Scalar(28, 22, 8) : cv::Scalar(18, 12, 7), 0.70,
                                 scan_active ? cv::Scalar(255, 235, 65) : cv::Scalar(195, 175, 55), 0.60, false, 7);
                cv::circle(bgr_frame, {W - 200, 38}, 4,
                           scan_active ? cv::Scalar(255, 240, 60) : cv::Scalar(155, 245, 75), -1, cv::LINE_AA);
                cv::putText(bgr_frame, scan_active ? "NEURAL DEPTH SCAN" : "3DGS PHOTOREAL", {W - 188, 42},
                            cv::FONT_HERSHEY_SIMPLEX, 0.42,
                            scan_active ? cv::Scalar(255, 245, 105) : cv::Scalar(235, 240, 245), 1, cv::LINE_AA);

                // Bottom-left glowing timeline scrubber
                int bly = H - 60;
                DrawFrostedPanel(bgr_frame, 24, bly, 368, 38, cv::Scalar(18, 12, 7), 0.68,
                                 cv::Scalar(215, 185, 45), 0.42, false, 8);
                double prog = std::clamp(d / std::max(1e-3, total_len), 0.0, 1.0);
                cv::line(bgr_frame, {38, bly + 26}, {378, bly + 26}, cv::Scalar(62, 54, 42), 3, cv::LINE_AA);
                int bcur = static_cast<int>(std::lround(38.0 + 340.0 * prog));
                if (bcur > 38) cv::line(bgr_frame, {38, bly + 26}, {bcur, bly + 26}, cv::Scalar(255, 225, 35), 3, cv::LINE_AA);
                cv::circle(bgr_frame, {bcur, bly + 26}, 4, cv::Scalar(255, 250, 200), -1, cv::LINE_AA);
                std::ostringstream ts;
                ts << "PROGRESS " << static_cast<int>(std::lround(prog * 100.0)) << "%";
                cv::putText(bgr_frame, ts.str(), {38, bly + 16}, cv::FONT_HERSHEY_SIMPLEX, 0.40,
                            cv::Scalar(240, 242, 245), 1, cv::LINE_AA);

                // Smooth fade-in / fade-out
                double fade = 1.0;
                if (t_sec < 0.9) fade = std::min(fade, EaseInOutCubic(t_sec / 0.9));
                if (duration_sec - t_sec < 1.1) fade = std::min(fade, EaseInOutCubic(std::max(0.0, duration_sec - t_sec) / 1.1));
                if (fade < 0.999) bgr_frame.convertTo(bgr_frame, -1, fade, 0.0);
            } else if (W > 340 && H > 50) {
                cv::Rect hud_rect(12, 12, 310, 28);
                cv::Mat roi = bgr_frame(hud_rect);
                cv::Mat ov(roi.size(), roi.type(), cv::Scalar(18, 14, 10));
                cv::addWeighted(ov, 0.72, roi, 0.28, 0.0, roi);
                std::ostringstream oss;
                oss << "3DGS Tour | " << std::fixed << std::setprecision(1) << d << " / " << total_len
                    << " m (" << static_cast<int>(100.0 * d / std::max(1e-3, total_len)) << "%)";
                cv::putText(bgr_frame, oss.str(), cv::Point(20, 31), cv::FONT_HERSHEY_SIMPLEX, 0.50,
                            cv::Scalar(240, 244, 248), 1, cv::LINE_AA);
            }

            if (use_ffmpeg) {
                if (std::fwrite(bgr_frame.data, 1, static_cast<size_t>(W) * H * 3, ff_pipe) !=
                    static_cast<size_t>(W) * H * 3) {
                    LOG(WARNING) << "[GS3D] ffmpeg pipe write failed at frame " << f;
                    break;
                }
            } else {
                cv_writer.write(bgr_frame);
            }
        }

        if (use_ffmpeg) {
            int rc = pclose(ff_pipe);
            if (rc != 0) {
                LOG(WARNING) << "[GS3D] ffmpeg exited with code " << rc;
            }
        } else {
            cv_writer.release();
        }
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        LOG(INFO) << "[GS3D] Saved smoothed tour video (" << num_frames << " frames, " << W << "x" << H << " @ "
                  << fps << "fps, " << std::fixed << std::setprecision(1) << duration_sec << "s) to " << video_path
                  << " in " << elapsed << "s";
    }

    void SaveMap(const std::string& save_path) {
        if (!initialized_) return;
        if (options_.online_mode_) {
            frame_proc_.Quit();
        }
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (!gaussians_ || !gaussians_->is_init_) {
            LOG(WARNING) << "[GS3D] Map not initialized, skip SaveMap.";
            return;
        }

        LOG(INFO) << "[GS3D] Runtime Statistics: TotalMapping=" << total_mapping_time_
                  << "s, Adding=" << total_adding_time_ << "s, Extending=" << total_extending_time_ << "s";

        torch::NoGradGuard no_grad;
        if (params_.evaluate_on_save) {
            evaluateVisualQuality(dataset_, gaussians_, save_path, params_.lpips_path, params_.save_render_images);
        } else {
            std::filesystem::create_directories(save_path);
        }
        gaussians_->saveMap(save_path);
        LOG(INFO) << "[GS3D] Saved 3DGS map to " << save_path << "/point_cloud.ply";

        if (params_.save_tour_video && dataset_ && dataset_->train_cameras_.size() >= 2) {
            std::vector<Eigen::Vector3d> cam_pts;
            std::vector<Eigen::Vector3d> cam_fwds;
            cam_pts.reserve(dataset_->train_cameras_.size());
            cam_fwds.reserve(dataset_->train_cameras_.size());
            for (const auto& c : dataset_->train_cameras_) {
                if (c) {
                    Eigen::Matrix3d R_wc = c->R_cw_.transpose();
                    cam_pts.push_back(-R_wc * c->t_cw_);
                    cam_fwds.push_back(R_wc.col(2));
                }
            }
            SaveTourVideo(cam_pts, save_path + "/tour.mp4", cam_fwds);
        }
    }

    void Quit() {
        if (options_.online_mode_) {
            frame_proc_.Quit();
        }
    }

    GSMapping::Options options_;
    GSParams params_;
    bool initialized_ = false;
    bool offline_ndt_active_ = false;

    std::mutex gs_mutex_;
    std::shared_ptr<GaussianModel> gaussians_;
    std::shared_ptr<Dataset> dataset_;
    std::unordered_map<unsigned long, SE3> kf_applied_poses_;
    std::vector<GSFrame::Ptr> cached_frames_;

    sys::AsyncMessageProcess<GSFrame::Ptr> frame_proc_;

    double total_mapping_time_ = 0.0;
    double total_adding_time_ = 0.0;
    double total_extending_time_ = 0.0;
};

GSMapping::GSMapping() : impl_(std::make_unique<Impl>(Options{})) {}
GSMapping::GSMapping(Options options) : impl_(std::make_unique<Impl>(options)) {}
GSMapping::~GSMapping() = default;

bool GSMapping::Init(const std::string& yaml_path) { return impl_->Init(yaml_path); }
void GSMapping::PushFrame(const GSFrame::Ptr& frame) { impl_->PushFrame(frame); }
void GSMapping::OnLoopClosed(const std::vector<Keyframe::Ptr>& all_keyframes) { impl_->OnLoopClosed(all_keyframes); }
void GSMapping::BuildOfflineFromNDT(const CloudPtr& global_cloud, const std::vector<Keyframe::Ptr>& all_keyframes,
                                    const std::string& save_path) {
    impl_->BuildOfflineFromNDT(global_cloud, all_keyframes, save_path);
}
bool GSMapping::IsOfflineNDTMode() const { return impl_->IsOfflineNDTMode(); }
void GSMapping::SaveMap(const std::string& save_path) { impl_->SaveMap(save_path); }
void GSMapping::Quit() { impl_->Quit(); }

}  // namespace lightning::gs3d
