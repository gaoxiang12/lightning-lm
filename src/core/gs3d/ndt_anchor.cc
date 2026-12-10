//
// Offline 0.5m NDT Anchor Builder, Hard-Occlusion Depth Renderer & Hierarchical Sub-Gaussian Initializer
//

#include "core/gs3d/ndt_anchor.h"

#include <glog/logging.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

#include <Eigen/Eigenvalues>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace lightning::gs3d {

namespace {

inline Eigen::Vector3d SampleBilinearRGB(const cv::Mat& img_bgr, double u, double v) {
    const int W = img_bgr.cols;
    const int H = img_bgr.rows;
    int u0 = std::clamp(static_cast<int>(std::floor(u)), 0, W - 1);
    int v0 = std::clamp(static_cast<int>(std::floor(v)), 0, H - 1);
    int u1 = std::min(u0 + 1, W - 1);
    int v1 = std::min(v0 + 1, H - 1);
    double du = std::clamp(u - u0, 0.0, 1.0);
    double dv = std::clamp(v - v0, 0.0, 1.0);

    const cv::Vec3b c00 = img_bgr.at<cv::Vec3b>(v0, u0);
    const cv::Vec3b c10 = img_bgr.at<cv::Vec3b>(v0, u1);
    const cv::Vec3b c01 = img_bgr.at<cv::Vec3b>(v1, u0);
    const cv::Vec3b c11 = img_bgr.at<cv::Vec3b>(v1, u1);

    auto ch = [&](int k) {
        return ((1.0 - du) * (1.0 - dv) * c00[k] + du * (1.0 - dv) * c10[k] +
                (1.0 - du) * dv * c01[k] + du * dv * c11[k]) /
               255.0;
    };
    // BGR -> RGB [0, 1]
    return Eigen::Vector3d(ch(2), ch(1), ch(0));
}

void DrawPanelTitle(cv::Mat& img, const std::string& title, const std::string& subtitle = "") {
    int bar_h = subtitle.empty() ? 28 : 48;
    cv::Mat roi = img(cv::Rect(0, 0, img.cols, std::min(bar_h, img.rows)));
    cv::Mat overlay(roi.size(), roi.type(), cv::Scalar(20, 20, 20));
    cv::addWeighted(overlay, 0.72, roi, 0.28, 0.0, roi);
    cv::putText(img, title, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.58, cv::Scalar(255, 255, 255), 1,
                cv::LINE_AA);
    if (!subtitle.empty()) {
        cv::putText(img, subtitle, cv::Point(10, 40), cv::FONT_HERSHEY_SIMPLEX, 0.46, cv::Scalar(190, 235, 255), 1,
                    cv::LINE_AA);
    }
}

std::string FormatPct(double ratio) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(1) << (ratio * 100.0) << "%";
    return oss.str();
}

}  // namespace

cv::Mat NDTAnchorMap::ColorizeDepth(const cv::Mat& depth_f32, float max_depth) {
    if (depth_f32.empty()) {
        return cv::Mat();
    }
    cv::Mat norm_u8(depth_f32.rows, depth_f32.cols, CV_8UC1, cv::Scalar(0));
    cv::Mat valid_mask(depth_f32.rows, depth_f32.cols, CV_8UC1, cv::Scalar(0));
    const float inv_max = 1.0f / std::max(1.0f, max_depth);

    for (int y = 0; y < depth_f32.rows; ++y) {
        const float* dptr = depth_f32.ptr<float>(y);
        uint8_t* nptr = norm_u8.ptr<uint8_t>(y);
        uint8_t* mptr = valid_mask.ptr<uint8_t>(y);
        for (int x = 0; x < depth_f32.cols; ++x) {
            float d = dptr[x];
            if (d > 0.05f && std::isfinite(d)) {
                // 近景对比度更丰富：sqrt 压缩远景
                float t = std::clamp(std::sqrt(d * inv_max), 0.0f, 1.0f);
                // 近=暖红/黄，远=深蓝（反转 TURBO 更符合深度直觉）
                nptr[x] = static_cast<uint8_t>((1.0f - t) * 255.0f);
                mptr[x] = 255;
            }
        }
    }

    cv::Mat colored;
    cv::applyColorMap(norm_u8, colored, cv::COLORMAP_TURBO);
    colored.setTo(cv::Scalar(18, 18, 18), valid_mask == 0);
    return colored;
}

bool NDTAnchorMap::IsInEgoCorridor(const Eigen::Vector3d& p) const {
    if (opt_.ego_clear_radius <= 1e-3 || ego_traj_pts_.empty()) return false;
    const double r2 = opt_.ego_clear_radius * opt_.ego_clear_radius;
    const double inv_c = 1.0 / ego_cell_size_;
    const int gx = static_cast<int>(std::floor(p.x() * inv_c));
    const int gy = static_cast<int>(std::floor(p.y() * inv_c));
    for (int dx = -1; dx <= 1; ++dx) {
        for (int dy = -1; dy <= 1; ++dy) {
            auto it = ego_grid_.find(Eigen::Vector2i(gx + dx, gy + dy));
            if (it == ego_grid_.end()) continue;
            for (int idx : it->second) {
                const auto& c = ego_traj_pts_[idx];
                const double dz = p.z() - c.z();
                if (dz < opt_.ego_clear_z_min || dz > opt_.ego_clear_z_max) continue;
                const double rx = p.x() - c.x();
                const double ry = p.y() - c.y();
                if (rx * rx + ry * ry <= r2) return true;
            }
        }
    }
    return false;
}

void NDTAnchorMap::BuildFromGlobalCloud(const CloudPtr& global_cloud,
                                        const std::vector<Eigen::Vector3d>& traj_cam_positions) {
    anchors_.clear();
    planar_anchor_ids_.clear();
    non_planar_anchor_ids_.clear();
    ego_traj_pts_.clear();
    ego_grid_.clear();
    stats_ = NDTStats{};
    if (!global_cloud || global_cloud->empty()) {
        LOG(WARNING) << "[NDTAnchor] Global cloud is empty.";
        return;
    }

    // 构建连续轨迹走廊空间哈希索引（对稀疏关键帧线段做线性加密，防止走廊漏缝）
    if (opt_.ego_clear_radius > 1e-3 && !traj_cam_positions.empty()) {
        ego_cell_size_ = std::max(0.5, opt_.ego_clear_radius);
        const double step_m = std::max(0.10, 0.35 * opt_.ego_clear_radius);
        ego_traj_pts_.reserve(traj_cam_positions.size() * 2);
        for (size_t i = 0; i < traj_cam_positions.size(); ++i) {
            ego_traj_pts_.push_back(traj_cam_positions[i]);
            if (i + 1 < traj_cam_positions.size()) {
                Eigen::Vector3d diff = traj_cam_positions[i + 1] - traj_cam_positions[i];
                double dist = diff.norm();
                if (dist > step_m && dist < 15.0) {
                    int n_sub = static_cast<int>(std::ceil(dist / step_m));
                    for (int k = 1; k < n_sub; ++k) {
                        double a = static_cast<double>(k) / static_cast<double>(n_sub);
                        ego_traj_pts_.push_back(traj_cam_positions[i] + a * diff);
                    }
                }
            }
        }
        const double inv_c = 1.0 / ego_cell_size_;
        ego_grid_.reserve(ego_traj_pts_.size());
        for (int i = 0; i < static_cast<int>(ego_traj_pts_.size()); ++i) {
            Eigen::Vector2i gk(static_cast<int>(std::floor(ego_traj_pts_[i].x() * inv_c)),
                               static_cast<int>(std::floor(ego_traj_pts_[i].y() * inv_c)));
            ego_grid_[gk].push_back(i);
        }
    }

    const double inv_v = 1.0 / opt_.voxel_size;
    std::unordered_map<Eigen::Vector3i, std::vector<Eigen::Vector3d>, GridKeyHash> grid;
    grid.reserve(global_cloud->size() / 8 + 1024);

    size_t ego_carved_pts = 0;
    for (const auto& pt : global_cloud->points) {
        if (!std::isfinite(pt.x) || !std::isfinite(pt.y) || !std::isfinite(pt.z)) continue;
        Eigen::Vector3d p(pt.x, pt.y, pt.z);
        if (IsInEgoCorridor(p)) {
            ++ego_carved_pts;
            continue;
        }
        Eigen::Vector3i key(static_cast<int>(std::floor(p.x() * inv_v)),
                            static_cast<int>(std::floor(p.y() * inv_v)),
                            static_cast<int>(std::floor(p.z() * inv_v)));
        grid[key].push_back(p);
    }
    if (ego_carved_pts > 0) {
        LOG(INFO) << "[NDTAnchor] Carved " << ego_carved_pts << " ego-vehicle/corridor points (r="
                  << opt_.ego_clear_radius << "m, dz=[" << opt_.ego_clear_z_min << ", " << opt_.ego_clear_z_max
                  << "]m across " << ego_traj_pts_.size() << " traj samples)";
    }

    anchors_.reserve(grid.size());
    int next_id = 0;

    for (auto& kv : grid) {
        auto& pts = kv.second;
        if (pts.empty()) continue;

        NDTAnchor anchor;
        anchor.id = next_id++;
        anchor.grid_key = kv.first;
        anchor.num_pts = static_cast<int>(pts.size());

        Eigen::Vector3d mean = Eigen::Vector3d::Zero();
        for (const auto& p : pts) mean += p;
        mean /= static_cast<double>(pts.size());
        anchor.mu = mean;

        if (pts.size() >= 4) {
            Eigen::Matrix3d cov = Eigen::Matrix3d::Zero();
            for (const auto& p : pts) {
                Eigen::Vector3d d = p - mean;
                cov.noalias() += d * d.transpose();
            }
            cov /= static_cast<double>(pts.size() - 1);
            anchor.cov = cov;

            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(cov);
            Eigen::Vector3d raw_evals = solver.eigenvalues();
            Eigen::Matrix3d raw_evecs = solver.eigenvectors();

            double l1 = std::max(raw_evals[2], 1e-8);
            double l2 = std::max(raw_evals[1], 1e-8);
            double l3 = std::max(raw_evals[0], 1e-8);
            anchor.evals = Eigen::Vector3d(l1, l2, l3);

            Eigen::Matrix3d R;
            R.col(0) = raw_evecs.col(2);  // t1
            R.col(1) = raw_evecs.col(1);  // t2
            R.col(2) = raw_evecs.col(0);  // n
            if (R.determinant() < 0.0) {
                R.col(2) = -R.col(2);
            }
            anchor.R = R;
            anchor.q = Eigen::Quaterniond(R);
            anchor.q.normalize();

            double s1 = std::sqrt(l1);
            double s2 = std::sqrt(l2);
            double s3 = std::sqrt(l3);
            double planarity = (s2 - s3) / std::max(s1, 1e-6);
            double linearity = (s1 - s2) / std::max(s1, 1e-6);

            if (anchor.num_pts >= opt_.min_pts_planar && planarity >= opt_.planar_ratio_th &&
                (s3 / std::max(s2, 1e-6)) < opt_.planar_thickness_ratio && s3 < opt_.planar_max_sigma3) {
                anchor.type = NDTType::PLANAR;
                anchor.normal_bound = std::clamp(2.0 * s3, opt_.min_normal_bound, opt_.max_normal_bound);
                stats_.planar_voxels++;
            } else if (anchor.num_pts >= opt_.min_pts_linear && linearity >= opt_.linear_ratio_th &&
                       s2 < opt_.linear_max_sigma2) {
                anchor.type = NDTType::LINEAR;
                anchor.normal_bound = std::clamp(2.0 * s2, opt_.min_normal_bound, 0.12);
                stats_.linear_voxels++;
            } else {
                anchor.type = NDTType::VOLUMETRIC;
                anchor.normal_bound = 0.55 * opt_.voxel_size;
                stats_.volumetric_voxels++;
            }
        } else {
            anchor.type = NDTType::VOLUMETRIC;
            anchor.cov = Eigen::Matrix3d::Identity() * 0.0025;
            anchor.evals = Eigen::Vector3d(0.0025, 0.0025, 0.0025);
            anchor.R = Eigen::Matrix3d::Identity();
            anchor.q = Eigen::Quaterniond::Identity();
            anchor.normal_bound = 0.55 * opt_.voxel_size;
            stats_.volumetric_voxels++;
        }

        // 计算局部坐标系下的点云包络，并对 Planar 体素构建切平面 2D 凸包（消除 0.5m 外接矩形方块锯齿）
        Eigen::Vector3d lmin(1e9, 1e9, 1e9);
        Eigen::Vector3d lmax(-1e9, -1e9, -1e9);
        const Eigen::Matrix3d Rt = anchor.R.transpose();
        std::vector<cv::Point2f> pts_2d;
        if (anchor.type == NDTType::PLANAR) pts_2d.reserve(pts.size());
        for (const auto& p : pts) {
            Eigen::Vector3d pl = Rt * (p - anchor.mu);
            lmin = lmin.cwiseMin(pl);
            lmax = lmax.cwiseMax(pl);
            if (anchor.type == NDTType::PLANAR) {
                pts_2d.emplace_back(static_cast<float>(pl.x()), static_cast<float>(pl.y()));
            }
        }
        anchor.local_min = lmin;
        anchor.local_max = lmax;

        if (anchor.type == NDTType::PLANAR && pts_2d.size() >= 3) {
            std::vector<cv::Point2f> hull_ccw;
            cv::convexHull(pts_2d, hull_ccw, /*clockwise=*/false, /*returnPoints=*/true);
            if (hull_ccw.size() >= 3) {
                Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
                for (const auto& hp : hull_ccw) centroid += Eigen::Vector2d(hp.x, hp.y);
                centroid /= static_cast<double>(hull_ccw.size());

                anchor.planar_hull.reserve(hull_ccw.size());
                const double half_box_lim = 0.56 * opt_.voxel_size;
                for (const auto& hp : hull_ccw) {
                    Eigen::Vector2d v(hp.x, hp.y);
                    Eigen::Vector2d dir = v - centroid;
                    double nrm = dir.norm();
                    if (nrm > 1e-6) {
                        v += dir * (opt_.planar_patch_margin / nrm);
                    }
                    v.x() = std::clamp(v.x(), -half_box_lim, half_box_lim);
                    v.y() = std::clamp(v.y(), -half_box_lim, half_box_lim);
                    anchor.planar_hull.push_back(v);
                }
            }
        }

        // 留存全部 5cm 全局地图点的紧凑局部浮点偏移（仅 12B/点），供离线视锥投影生成高密度防穿墙 map_depth
        anchor.map_pts_local.reserve(pts.size());
        for (const auto& p : pts) {
            anchor.map_pts_local.emplace_back((p - anchor.mu).cast<float>());
        }

        // 仅对 Linear / Volumetric 留存子采样点以控制初始化数量（Planar 靠切平面射线求交，不需留点）
        if (anchor.type != NDTType::PLANAR) {
            if (static_cast<int>(pts.size()) <= opt_.max_pts_per_volumetric) {
                anchor.pts_world = std::move(pts);
            } else {
                anchor.pts_world.reserve(opt_.max_pts_per_volumetric);
                double step = static_cast<double>(pts.size()) / static_cast<double>(opt_.max_pts_per_volumetric);
                for (int i = 0; i < opt_.max_pts_per_volumetric; ++i) {
                    size_t idx = std::min(pts.size() - 1, static_cast<size_t>(i * step));
                    anchor.pts_world.push_back(pts[idx]);
                }
            }
        }

        if (anchor.type == NDTType::PLANAR) {
            planar_anchor_ids_.push_back(anchor.id);
        } else {
            non_planar_anchor_ids_.push_back(anchor.id);
        }
        anchors_.push_back(std::move(anchor));
    }

    stats_.total_voxels = anchors_.size();
    LOG(INFO) << "[NDTAnchor] Built 0.5m NDT map from " << global_cloud->size() << " pts -> "
              << stats_.total_voxels << " voxels (Planar=" << stats_.planar_voxels
              << ", Linear=" << stats_.linear_voxels << ", Volumetric=" << stats_.volumetric_voxels << ")";
}

void NDTAnchorMap::RasterizePlanarForView(OfflineView& view, bool render_class_vis) const {
    const int W = view.width;
    const int H = view.height;
    view.planar_depth = cv::Mat::zeros(H, W, CV_32FC1);
    view.planar_vid = cv::Mat(H, W, CV_32SC1, cv::Scalar(-1));

    const Eigen::Matrix3d R_wc = view.R_wc;
    const Eigen::Vector3d t_wc = view.t_wc;
    const Eigen::Matrix3d R_cw = R_wc.transpose();
    const Eigen::Vector3d t_cw = -R_cw * t_wc;

    const double fx = view.fx, fy = view.fy, cx = view.cx, cy = view.cy;
    const double inv_fx = 1.0 / fx, inv_fy = 1.0 / fy;
    const double margin = opt_.planar_patch_margin;
    const double half_box_limit = 0.62 * opt_.voxel_size;

    const float fx_f = static_cast<float>(fx), fy_f = static_cast<float>(fy);
    const float cx_f = static_cast<float>(cx), cy_f = static_cast<float>(cy);
    const float inv_fx_f = static_cast<float>(inv_fx), inv_fy_f = static_cast<float>(inv_fy);
    const float min_depth_f = static_cast<float>(opt_.min_depth);
    const float max_depth_f = static_cast<float>(opt_.max_depth);
    const float occ_tol_f = static_cast<float>(opt_.occ_depth_tol);

    for (int aid : planar_anchor_ids_) {
        const auto& anchor = anchors_[aid];

        Eigen::Vector3d mu_c = R_cw * anchor.mu + t_cw;
        if (mu_c.z() < opt_.min_depth - opt_.voxel_size || mu_c.z() > opt_.max_depth + opt_.voxel_size) {
            continue;
        }

        // 粗略视锥裁剪
        if (mu_c.z() > 0.2) {
            double pad = opt_.voxel_size * 1.6;
            double ux = fx * mu_c.x() / mu_c.z() + cx;
            double uy = fy * mu_c.y() / mu_c.z() + cy;
            double r_px = std::max(fx, fy) * pad / mu_c.z();
            if (ux + r_px < 0 || ux - r_px >= W || uy + r_px < 0 || uy - r_px >= H) continue;
        }

        // 面向相机的平面法向与掠射角剔除
        Eigen::Vector3d n_w = anchor.R.col(2);
        Eigen::Vector3d view_vec = (t_wc - anchor.mu);
        double dist_to_cam = view_vec.norm();
        if (dist_to_cam < 1e-4) continue;
        double cos_inc = n_w.dot(view_vec) / dist_to_cam;
        if (std::abs(cos_inc) < 0.08) continue;  // 几乎平行视线（< 5度），跳过防拉伸

        const Eigen::Vector3d t1_w = anchor.R.col(0);
        const Eigen::Vector3d t2_w = anchor.R.col(1);
        double u_lo = std::max(-half_box_limit, anchor.local_min.x() - margin);
        double u_hi = std::min(half_box_limit, anchor.local_max.x() + margin);
        double v_lo = std::max(-half_box_limit, anchor.local_min.y() - margin);
        double v_hi = std::min(half_box_limit, anchor.local_max.y() + margin);
        if (u_hi <= u_lo || v_hi <= v_lo) continue;

        // 投影 2D 凸包顶点（或回退四矩形角点）计算紧凑 2D bbox
        double min_x = 1e9, max_x = -1e9, min_y = 1e9, max_y = -1e9;
        int valid_corners = 0;
        const bool use_hull = (anchor.planar_hull.size() >= 3);
        if (use_hull) {
            for (const auto& hv : anchor.planar_hull) {
                Eigen::Vector3d cw = anchor.mu + hv.x() * t1_w + hv.y() * t2_w;
                Eigen::Vector3d cc = R_cw * cw + t_cw;
                if (cc.z() <= 0.1) continue;
                double px = fx * cc.x() / cc.z() + cx;
                double py = fy * cc.y() / cc.z() + cy;
                min_x = std::min(min_x, px);
                max_x = std::max(max_x, px);
                min_y = std::min(min_y, py);
                max_y = std::max(max_y, py);
                valid_corners++;
            }
        } else {
            std::array<Eigen::Vector3d, 4> corners = {
                anchor.mu + u_lo * t1_w + v_lo * t2_w,
                anchor.mu + u_hi * t1_w + v_lo * t2_w,
                anchor.mu + u_hi * t1_w + v_hi * t2_w,
                anchor.mu + u_lo * t1_w + v_hi * t2_w,
            };
            for (const auto& cw : corners) {
                Eigen::Vector3d cc = R_cw * cw + t_cw;
                if (cc.z() <= 0.1) continue;
                double px = fx * cc.x() / cc.z() + cx;
                double py = fy * cc.y() / cc.z() + cy;
                min_x = std::min(min_x, px);
                max_x = std::max(max_x, px);
                min_y = std::min(min_y, py);
                max_y = std::max(max_y, py);
                valid_corners++;
            }
        }
        if (valid_corners < 2) continue;

        int x0 = std::max(0, static_cast<int>(std::floor(min_x)));
        int x1 = std::min(W - 1, static_cast<int>(std::ceil(max_x)));
        int y0 = std::max(0, static_cast<int>(std::floor(min_y)));
        int y1 = std::min(H - 1, static_cast<int>(std::ceil(max_y)));
        if (x0 > x1 || y0 > y1) continue;
        // 避免极近距离单面片爆屏卡顿
        if ((x1 - x0) > W * 0.6 || (y1 - y0) > H * 0.6) continue;

        // 精确射线-平面求交光栅化（float 增量步进 + 切平面 2D 凸包内点判定）
        const Eigen::Vector3f n_c = (R_cw * n_w).cast<float>();
        const Eigen::Vector3f t1_c = (R_cw * t1_w).cast<float>();
        const Eigen::Vector3f t2_c = (R_cw * t2_w).cast<float>();
        const Eigen::Vector3f mu_cf = mu_c.cast<float>();
        const float num = n_c.dot(mu_cf);
        const float u_lo_f = static_cast<float>(u_lo), u_hi_f = static_cast<float>(u_hi);
        const float v_lo_f = static_cast<float>(v_lo), v_hi_f = static_cast<float>(v_hi);
        const float rx0 = (static_cast<float>(x0) - cx_f) * inv_fx_f;
        const float denom_step_x = n_c.x() * inv_fx_f;

        // 预准备 float 凸包边方程（减少内层循环开销）
        float hull_orient = 1.0f;
        const size_t nh = use_hull ? anchor.planar_hull.size() : 0;
        std::vector<float> hx(nh), hy(nh), hdx(nh), hdy(nh);
        if (use_hull) {
            for (size_t e = 0; e < nh; ++e) {
                hx[e] = static_cast<float>(anchor.planar_hull[e].x());
                hy[e] = static_cast<float>(anchor.planar_hull[e].y());
            }
            for (size_t e = 0; e < nh; ++e) {
                size_t en = (e + 1) % nh;
                hdx[e] = hx[en] - hx[e];
                hdy[e] = hy[en] - hy[e];
            }
            float cr0 = hdx[0] * (hy[2] - hy[0]) - hdy[0] * (hx[2] - hx[0]);
            hull_orient = (cr0 >= 0.0f) ? 1.0f : -1.0f;
        }

        for (int y = y0; y <= y1; ++y) {
            float* d_row = view.planar_depth.ptr<float>(y);
            int32_t* vid_row = view.planar_vid.ptr<int32_t>(y);
            const float ry = (static_cast<float>(y) - cy_f) * inv_fy_f;
            float rx = rx0;
            float denom = n_c.x() * rx0 + n_c.y() * ry + n_c.z();
            for (int x = x0; x <= x1; ++x, rx += inv_fx_f, denom += denom_step_x) {
                if (std::abs(denom) < 1e-6f) continue;
                const float t = num / denom;
                if (t < min_depth_f || t > max_depth_f) continue;

                const float cur_d = d_row[x];
                if (cur_d > 0.0f && t >= cur_d) continue;

                const float dx = rx * t - mu_cf.x();
                const float dy = ry * t - mu_cf.y();
                const float dz = t - mu_cf.z();
                const float u_loc = dx * t1_c.x() + dy * t1_c.y() + dz * t1_c.z();
                if (u_loc < u_lo_f || u_loc > u_hi_f) continue;
                const float v_loc = dx * t2_c.x() + dy * t2_c.y() + dz * t2_c.z();
                if (v_loc < v_lo_f || v_loc > v_hi_f) continue;

                if (use_hull) {
                    bool inside = true;
                    for (size_t e = 0; e < nh; ++e) {
                        float cr = hdx[e] * (v_loc - hy[e]) - hdy[e] * (u_loc - hx[e]);
                        if (cr * hull_orient < -1e-5f) {
                            inside = false;
                            break;
                        }
                    }
                    if (!inside) continue;
                }

                d_row[x] = t;
                vid_row[x] = anchor.id;
            }
        }
    }

    // 离线 5cm 全局地图防穿墙投影深度图 view.map_depth（先 Planar 硬遮挡 + 再 5x5 局部双侧可见性滤波防穿缝）
    const Eigen::Matrix3f R_cw_f = R_cw.cast<float>();
    cv::Mat raw_map_depth = cv::Mat::zeros(H, W, CV_32FC1);
    const float voxel_pad_f = static_cast<float>(opt_.voxel_size * 1.6);
    const float max_focal_f = std::max(fx_f, fy_f);
    for (const auto& anchor : anchors_) {
        if (anchor.map_pts_local.empty()) continue;
        Eigen::Vector3f mu_cf = R_cw_f * (anchor.mu - t_wc).cast<float>();
        const float mz = mu_cf.z();
        if (mz < min_depth_f - static_cast<float>(opt_.voxel_size) ||
            mz > max_depth_f + static_cast<float>(opt_.voxel_size)) {
            continue;
        }
        if (mz > 0.2f) {
            float ux = fx_f * mu_cf.x() / mz + cx_f;
            float uy = fy_f * mu_cf.y() / mz + cy_f;
            float r_px = max_focal_f * voxel_pad_f / mz;
            if (ux + r_px < 0.0f || ux - r_px >= static_cast<float>(W) || uy + r_px < 0.0f ||
                uy - r_px >= static_cast<float>(H)) {
                continue;
            }
        }
        for (const auto& p_rel : anchor.map_pts_local) {
            Eigen::Vector3f pc = mu_cf + R_cw_f * p_rel;
            const float d = pc.z();
            if (d < min_depth_f || d > max_depth_f) continue;
            const float inv_d = 1.0f / d;
            const int u = static_cast<int>(std::lround(fx_f * pc.x() * inv_d + cx_f));
            const int v = static_cast<int>(std::lround(fy_f * pc.y() * inv_d + cy_f));
            if (u < 0 || u >= W || v < 0 || v >= H) continue;
            const float pd = view.planar_depth.ptr<float>(v)[u];
            if (pd > 0.0f && d > pd + occ_tol_f) continue;
            float& md = raw_map_depth.ptr<float>(v)[u];
            if (md == 0.0f || d < md) {
                md = d;
            }
        }
    }

    // 5x5 局部双侧可见性滤波：剔除从前景物体/墙体 5cm 点隙间漏出的远景穿墙点，同时保留前景轮廓锐边
    view.map_depth = raw_map_depth.clone();
    for (int y = 2; y < H - 2; ++y) {
        const float* r_cur = raw_map_depth.ptr<float>(y);
        float* dst_row = view.map_depth.ptr<float>(y);
        for (int x = 2; x < W - 2; ++x) {
            const float d = r_cur[x];
            if (d <= 0.0f) continue;
            int closer_cnt = 0;
            bool has_left = false, has_right = false, has_top = false, has_bottom = false;
            for (int dy = -2; dy <= 2; ++dy) {
                const float* r_nb = raw_map_depth.ptr<float>(y + dy);
                for (int dx = -2; dx <= 2; ++dx) {
                    if (dx == 0 && dy == 0) continue;
                    const float dn = r_nb[x + dx];
                    if (dn > 0.0f && dn < d - std::max(0.35f, 0.10f * dn)) {
                        closer_cnt++;
                        if (dx < 0) has_left = true;
                        if (dx > 0) has_right = true;
                        if (dy < 0) has_top = true;
                        if (dy > 0) has_bottom = true;
                    }
                }
            }
            if ((closer_cnt >= 3 && ((has_left && has_right) || (has_top && has_bottom))) || closer_cnt >= 10) {
                dst_row[x] = 0.0f;
            }
        }
    }

    // 生成融合深度图 fused_depth: 以 Planar 硬遮挡深度为基础，叠加前景可见的 5cm 全局地图点与在线稀疏深度
    view.fused_depth = view.planar_depth.clone();
    for (int y = 0; y < H; ++y) {
        const float* mptr = view.map_depth.ptr<float>(y);
        float* fptr = view.fused_depth.ptr<float>(y);
        for (int x = 0; x < W; ++x) {
            float md = mptr[x];
            if (md > 0.0f && (fptr[x] == 0.0f || md < fptr[x])) {
                fptr[x] = md;
            }
        }
    }
    if (!view.sparse_depth.empty()) {
        for (int y = 0; y < H; ++y) {
            const float* sptr = view.sparse_depth.ptr<float>(y);
            const float* pptr = view.planar_depth.ptr<float>(y);
            float* fptr = view.fused_depth.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                float sd = sptr[x];
                if (sd <= 0.0f || sd > static_cast<float>(opt_.max_depth)) continue;
                float pd = pptr[x];
                if (pd > 0.0f && sd > pd + static_cast<float>(opt_.occ_depth_tol)) continue;
                if (fptr[x] == 0.0f || sd < fptr[x]) {
                    fptr[x] = sd;
                }
            }
        }
    }

    // 若存在 SAM 3 语义掩码，先执行 P0-2 几何门控保护（利用已去动态的 5cm 静态全局点云 + 图像照度）：
    //   a) 暗光室内走廊/隧道或存在稠密静态激光回波的天花板/白墙，禁止误判为天空；
    //   b) 与已去动态的静态地图深度高度一致的 "person" 连通域（如广场人物雕像/静物），豁免动态剔除。
    const bool has_sam_sky = (!view.sky_mask.empty() && view.sky_mask.rows == H && view.sky_mask.cols == W);
    const bool has_sam_dyn = (!view.dynamic_mask.empty() && view.dynamic_mask.rows == H && view.dynamic_mask.cols == W);

    if (has_sam_sky && cv::countNonZero(view.sky_mask) > 0) {
        bool cleared_dark = false;
        if (!view.image_bgr.empty()) {
            cv::Scalar bgr_m = cv::mean(view.image_bgr);
            const double luma_m = 0.114 * bgr_m[0] + 0.587 * bgr_m[1] + 0.299 * bgr_m[2];
            if (luma_m < 20.0) {
                view.sky_mask.setTo(0);
                cleared_dark = true;
            }
        }
        if (!cleared_dark) {
            cv::Mat static_hit = cv::Mat::zeros(H, W, CV_32FC1);
            for (int y = 0; y < H; ++y) {
                const float* mptr = view.map_depth.ptr<float>(y);
                const float* pptr = view.planar_depth.ptr<float>(y);
                float* hptr = static_hit.ptr<float>(y);
                for (int x = 0; x < W; ++x) {
                    if ((mptr[x] > 0.3f && mptr[x] < 35.0f) || (pptr[x] > 0.3f && pptr[x] < 35.0f)) {
                        hptr[x] = 1.0f;
                    }
                }
            }
            cv::Mat static_dens;
            cv::boxFilter(static_hit, static_dens, CV_32F, cv::Size(7, 7), cv::Point(-1, -1), true);
            for (int y = 0; y < H; ++y) {
                uint8_t* sp = view.sky_mask.ptr<uint8_t>(y);
                const float* dp = static_dens.ptr<float>(y);
                for (int x = 0; x < W; ++x) {
                    if (sp[x] > 0 && dp[x] >= 0.35f) {
                        sp[x] = 0;
                    }
                }
            }
        }
    }

    if (has_sam_dyn && !view.sparse_depth.empty() && !view.map_depth.empty() &&
        cv::countNonZero(view.dynamic_mask) > 0) {
        cv::Mat labels;
        const int n_comp = cv::connectedComponents(view.dynamic_mask, labels, 8, CV_32S);
        if (n_comp > 1) {
            // Erode by 4px to undo SAM3's 5px silhouette dilation so only interior core pixels are tested
            cv::Mat k_erode = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 9));
            cv::Mat dyn_core;
            cv::erode(view.dynamic_mask, dyn_core, k_erode);

            std::vector<int> scan_hits(n_comp, 0);
            std::vector<int> static_agree(n_comp, 0);
            for (int y = 0; y < H; ++y) {
                const uint8_t* cp = dyn_core.ptr<uint8_t>(y);
                const int* lp = labels.ptr<int>(y);
                const float* sp = view.sparse_depth.ptr<float>(y);
                const float* mp = view.map_depth.ptr<float>(y);
                for (int x = 0; x < W; ++x) {
                    if (cp[x] == 0) continue;
                    const int cid = lp[x];
                    if (cid <= 0 || cid >= n_comp) continue;
                    const float sd = sp[x];
                    if (sd > 0.5f && sd < 35.0f) {
                        scan_hits[cid]++;
                        const float md = mp[x];
                        if (md > 0.5f && md < 35.0f && std::abs(md - sd) < 0.35f) {
                            static_agree[cid]++;
                        }
                    }
                }
            }
            std::vector<uint8_t> exempt(n_comp, 0);
            bool any_exempt = false;
            for (int cid = 1; cid < n_comp; ++cid) {
                if (scan_hits[cid] >= 8 &&
                    static_cast<float>(static_agree[cid]) >= 0.65f * static_cast<float>(scan_hits[cid])) {
                    exempt[cid] = 1;
                    any_exempt = true;
                }
            }
            if (any_exempt) {
                for (int y = 0; y < H; ++y) {
                    const int* lp = labels.ptr<int>(y);
                    uint8_t* dp = view.dynamic_mask.ptr<uint8_t>(y);
                    for (int x = 0; x < W; ++x) {
                        const int cid = lp[x];
                        if (cid > 0 && cid < n_comp && exempt[cid]) {
                            dp[x] = 0;
                        }
                    }
                }
            }
        }
    }

    // 若存在 SAM 3 语义掩码：
    //   1. dynamic_mask（行人）清除其上的 map_depth / fused_depth（防单帧行人点云污染背景深度与 PromptDA）；
    //   2. sky_mask（高置信度语义天空）清除误投影到天空区域的漂浮噪声 Planar/Map 深度（如残留动点/拖尾点云）！
    if (has_sam_dyn) {
        view.map_depth.setTo(0.0f, view.dynamic_mask > 0);
        view.fused_depth.setTo(0.0f, view.dynamic_mask > 0);
    }
    if (has_sam_sky) {
        view.planar_depth.setTo(0.0f, view.sky_mask > 0);
        view.planar_vid.setTo(-1, view.sky_mask > 0);
        view.map_depth.setTo(0.0f, view.sky_mask > 0);
        view.fused_depth.setTo(0.0f, view.sky_mask > 0);
    } else {
        // 若尚未由 SAM 3 注入语义天空掩码，回退至零依赖几何+光度天空估计
        view.sky_mask = EstimateSkyMask(view);
    }

    if (render_class_vis) {
        RasterizeClassVisForView(view);
    }
}

cv::Mat NDTAnchorMap::EstimateSkyMask(const OfflineView& view) {
    const int W = view.width;
    const int H = view.height;
    if (W <= 0 || H <= 0 || view.image_bgr.empty()) {
        return cv::Mat();
    }

    // 1. Build dilated LiDAR validity mask (strictly protects rooflines, poles, trees from false sky labeling)
    cv::Mat lidar_valid = cv::Mat::zeros(H, W, CV_8UC1);
    auto mark_valid = [&](const cv::Mat& dmap) {
        if (dmap.empty() || dmap.rows != H || dmap.cols != W) return;
        for (int y = 0; y < H; ++y) {
            const float* dp = dmap.ptr<float>(y);
            uint8_t* mp = lidar_valid.ptr<uint8_t>(y);
            for (int x = 0; x < W; ++x) {
                if (dp[x] > 0.05f && std::isfinite(dp[x])) mp[x] = 255;
            }
        }
    };
    mark_valid(view.fused_depth);
    mark_valid(view.map_depth);
    mark_valid(view.sparse_depth);

    cv::Mat lidar_dilated;
    cv::dilate(lidar_valid, lidar_dilated, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));

    // 2. Smooth local RGB gradient magnitude (normalized by 0.25 so Sobel reflects per-pixel slope in [0, 1])
    cv::Mat gray_u8, gray_f32, gx, gy, grad_mag, grad_smooth;
    cv::cvtColor(view.image_bgr, gray_u8, cv::COLOR_BGR2GRAY);
    gray_u8.convertTo(gray_f32, CV_32FC1, 1.0 / 255.0);
    cv::Sobel(gray_f32, gx, CV_32F, 1, 0, 3, 0.25);
    cv::Sobel(gray_f32, gy, CV_32F, 0, 1, 3, 0.25);
    cv::magnitude(gx, gy, grad_mag);
    cv::boxFilter(grad_mag, grad_smooth, CV_32F, cv::Size(5, 5));

    // 3. Geometric up-direction check (world +Z if gravity-aligned, else camera -Y)
    const Eigen::Vector3d cam_up_w = -view.R_wc.col(1);
    const bool use_world_z = (cam_up_w.z() > 0.5);
    const float r20 = static_cast<float>(view.R_wc(2, 0));
    const float r21 = static_cast<float>(view.R_wc(2, 1));
    const float r22 = static_cast<float>(view.R_wc(2, 2));
    const float inv_fx = 1.0f / std::max(1.0f, static_cast<float>(view.fx));
    const float inv_fy = 1.0f / std::max(1.0f, static_cast<float>(view.fy));
    const float cx = static_cast<float>(view.cx);
    const float cy = static_cast<float>(view.cy);

    cv::Mat sky_cand = cv::Mat::zeros(H, W, CV_8UC1);
    cv::Mat bright_mask = cv::Mat::zeros(H, W, CV_8UC1);
    constexpr float kInv255 = 1.0f / 255.0f;

    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* bgr_row = view.image_bgr.ptr<cv::Vec3b>(y);
        const uint8_t* lid_row = lidar_dilated.ptr<uint8_t>(y);
        const float* g_row = grad_smooth.ptr<float>(y);
        uint8_t* cand_row = sky_cand.ptr<uint8_t>(y);
        uint8_t* br_row = bright_mask.ptr<uint8_t>(y);
        const float ry = (static_cast<float>(y) - cy) * inv_fy;

        for (int x = 0; x < W; ++x) {
            if (lid_row[x] > 0) continue;

            const float rx = (static_cast<float>(x) - cx) * inv_fx;
            const float inv_n = 1.0f / std::sqrt(rx * rx + ry * ry + 1.0f);
            const float elev = use_world_z ? ((r20 * rx + r21 * ry + r22) * inv_n) : (-ry * inv_n);
            if (elev < -0.02f) continue;

            const float b = bgr_row[x][0] * kInv255;
            const float g = bgr_row[x][1] * kInv255;
            const float r = bgr_row[x][2] * kInv255;
            const float cmax = std::max({r, g, b});
            const float cmin = std::min({r, g, b});
            const float sat = (cmax > 1e-4f) ? ((cmax - cmin) / cmax) : 0.0f;

            if (cmax >= 0.78f) br_row[x] = 255;

            const bool is_overcast_white = (cmax >= 0.72f && sat <= 0.28f && b >= r - 0.06f);
            const bool is_blue_sky = (b >= 0.55f && b >= r + 0.04f && b >= g * 0.94f && cmax >= 0.58f);
            const bool is_smooth = (g_row[x] < 0.050f);

            if ((is_overcast_white || is_blue_sky) && is_smooth) {
                cand_row[x] = 255;
            }
        }
    }

    // 4. Connected-component filtering: keep components anchored to top border or bright upper-sky pockets
    cv::Mat labels, stats, centroids;
    const int num_cc = cv::connectedComponentsWithStats(sky_cand, labels, stats, centroids, 8, CV_32S);
    std::vector<uint8_t> keep_cc(static_cast<size_t>(num_cc), 0);
    std::vector<int> cc_bright_cnt(static_cast<size_t>(num_cc), 0);

    for (int y = 0; y < H; ++y) {
        const int32_t* lp = labels.ptr<int32_t>(y);
        const uint8_t* bp = bright_mask.ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) {
            int lbl = lp[x];
            if (lbl > 0 && bp[x] > 0) cc_bright_cnt[lbl]++;
        }
    }

    for (int c = 1; c < num_cc; ++c) {
        const int top_y = stats.at<int>(c, cv::CC_STAT_TOP);
        const int area = stats.at<int>(c, cv::CC_STAT_AREA);
        const double cy_cc = centroids.at<double>(c, 1);
        const bool touches_top = (top_y <= 2 && area >= 64);
        const bool bright_pocket =
            (cy_cc < 0.45 * static_cast<double>(H) && area >= 250 && cc_bright_cnt[c] * 10 >= area * 8);
        if (touches_top || bright_pocket) {
            keep_cc[c] = 1;
        }
    }

    cv::Mat sky_mask = cv::Mat::zeros(H, W, CV_8UC1);
    for (int y = 0; y < H; ++y) {
        const int32_t* lp = labels.ptr<int32_t>(y);
        uint8_t* sp = sky_mask.ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) {
            int lbl = lp[x];
            if (lbl > 0 && keep_cc[lbl]) sp[x] = 255;
        }
    }

    // Fill 1px JPEG noise inside sky, absorb 2px bright-sky fringe along tree crowns to prevent white halos,
    // and strictly re-exclude dilated LiDAR pixels so foreground geometry silhouettes remain intact.
    cv::morphologyEx(sky_mask, sky_mask, cv::MORPH_CLOSE,
                     cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    cv::Mat sky_grow;
    cv::dilate(sky_mask, sky_grow, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));
    for (int y = 0; y < H; ++y) {
        const uint8_t* gp = sky_grow.ptr<uint8_t>(y);
        const uint8_t* bp = bright_mask.ptr<uint8_t>(y);
        const uint8_t* lp = lidar_dilated.ptr<uint8_t>(y);
        uint8_t* sp = sky_mask.ptr<uint8_t>(y);
        for (int x = 0; x < W; ++x) {
            if (gp[x] > 0 && bp[x] > 0 && lp[x] == 0) {
                sp[x] = 255;
            }
        }
    }
    sky_mask.setTo(0, lidar_dilated > 0);
    return sky_mask;
}

void NDTAnchorMap::RasterizeClassVisForView(OfflineView& view) const {
    const int W = view.width;
    const int H = view.height;
    cv::Mat class_mask(H, W, CV_8UC3, cv::Scalar(0, 0, 0));
    cv::Mat zbuf = view.planar_depth.clone();

    // 1. 先绘制 Planar 像素（绿色）
    for (int y = 0; y < H; ++y) {
        const int32_t* vid_row = view.planar_vid.ptr<int32_t>(y);
        cv::Vec3b* c_row = class_mask.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            if (vid_row[x] >= 0) {
                c_row[x] = cv::Vec3b(60, 220, 60);  // BGR: Green = Planar
            }
        }
    }

    // 2. 叠加前景可见的 Linear（蓝色）和 Volumetric（红色）点云圆点，直观展示三类几何划分
    const Eigen::Matrix3d R_cw = view.R_wc.transpose();
    const Eigen::Vector3d t_cw = -R_cw * view.t_wc;
    const double fx = view.fx, fy = view.fy, cx = view.cx, cy = view.cy;

    for (int aid : non_planar_anchor_ids_) {
        const auto& anchor = anchors_[aid];
        Eigen::Vector3d mu_c = R_cw * anchor.mu + t_cw;
        if (mu_c.z() < opt_.min_depth - opt_.voxel_size || mu_c.z() > opt_.max_depth + opt_.voxel_size) continue;

        cv::Vec3b col = (anchor.type == NDTType::LINEAR) ? cv::Vec3b(255, 140, 40) : cv::Vec3b(50, 60, 245);
        for (const auto& pw : anchor.pts_world) {
            Eigen::Vector3d pc = R_cw * pw + t_cw;
            double d = pc.z();
            if (d < opt_.min_depth || d > opt_.max_depth) continue;
            int u = static_cast<int>(std::round(fx * pc.x() / d + cx));
            int v = static_cast<int>(std::round(fy * pc.y() / d + cy));
            if (u < 1 || u >= W - 1 || v < 1 || v >= H - 1) continue;
            float pd = view.planar_depth.at<float>(v, u);
            if (pd > 0.0f && static_cast<float>(d) > pd + static_cast<float>(opt_.occ_depth_tol)) continue;

            for (int dy = -1; dy <= 1; ++dy) {
                for (int dx = -1; dx <= 1; ++dx) {
                    float& zd = zbuf.at<float>(v + dy, u + dx);
                    if (zd == 0.0f || static_cast<float>(d) <= zd + 0.15f) {
                        zd = static_cast<float>(d);
                        class_mask.at<cv::Vec3b>(v + dy, u + dx) = col;
                    }
                }
            }
        }
    }

    // 与原图半透明混合
    cv::Mat blended = view.image_bgr.clone();
    for (int y = 0; y < H; ++y) {
        const cv::Vec3b* mptr = class_mask.ptr<cv::Vec3b>(y);
        cv::Vec3b* bptr = blended.ptr<cv::Vec3b>(y);
        for (int x = 0; x < W; ++x) {
            if (mptr[x][0] != 0 || mptr[x][1] != 0 || mptr[x][2] != 0) {
                bptr[x][0] = static_cast<uint8_t>(0.45 * bptr[x][0] + 0.55 * mptr[x][0]);
                bptr[x][1] = static_cast<uint8_t>(0.45 * bptr[x][1] + 0.55 * mptr[x][1]);
                bptr[x][2] = static_cast<uint8_t>(0.45 * bptr[x][2] + 0.55 * mptr[x][2]);
            }
        }
    }
    // 叠加天空掩码（淡青色）与动态行人掩码（品红色）便于 Stage-1 核验 SAM 3 分割质量
    if (!view.sky_mask.empty() && view.sky_mask.rows == H && view.sky_mask.cols == W) {
        for (int y = 0; y < H; ++y) {
            const uint8_t* sp = view.sky_mask.ptr<uint8_t>(y);
            cv::Vec3b* bptr = blended.ptr<cv::Vec3b>(y);
            for (int x = 0; x < W; ++x) {
                if (sp[x] > 0) {
                    bptr[x][0] = static_cast<uint8_t>(0.45 * bptr[x][0] + 0.55 * 240);
                    bptr[x][1] = static_cast<uint8_t>(0.45 * bptr[x][1] + 0.55 * 220);
                    bptr[x][2] = static_cast<uint8_t>(0.45 * bptr[x][2] + 0.55 * 40);
                }
            }
        }
    }
    if (!view.dynamic_mask.empty() && view.dynamic_mask.rows == H && view.dynamic_mask.cols == W) {
        for (int y = 0; y < H; ++y) {
            const uint8_t* dp = view.dynamic_mask.ptr<uint8_t>(y);
            cv::Vec3b* bptr = blended.ptr<cv::Vec3b>(y);
            for (int x = 0; x < W; ++x) {
                if (dp[x] > 0) {
                    bptr[x][0] = static_cast<uint8_t>(0.30 * bptr[x][0] + 0.70 * 220);
                    bptr[x][1] = static_cast<uint8_t>(0.30 * bptr[x][1] + 0.70 * 30);
                    bptr[x][2] = static_cast<uint8_t>(0.30 * bptr[x][2] + 0.70 * 255);
                }
            }
        }
    }
    view.ndt_class_vis = blended;
}

void NDTAnchorMap::RenderViewsOcclusionAndDepth(std::vector<OfflineView>& views,
                                                const std::vector<int>& vis_view_indices) {
    std::vector<bool> need_vis(views.size(), false);
    for (int idx : vis_view_indices) {
        if (idx >= 0 && idx < static_cast<int>(views.size())) {
            need_vis[idx] = true;
        }
    }

    const int n_views = static_cast<int>(views.size());
#pragma omp parallel for schedule(dynamic)
    for (int i = 0; i < n_views; ++i) {
        if (!views[i].is_train && !need_vis[i]) continue;
        RasterizePlanarForView(views[i], need_vis[i]);
    }
}

std::vector<InitialSubGaussian> NDTAnchorMap::SpawnInitialGaussians(std::vector<OfflineView>& views,
                                                                    bool add_completion_free_gs) {
    std::vector<InitialSubGaussian> result;
    stats_.visible_planar_voxels = 0;
    stats_.init_planar_gs = 0;
    stats_.init_linear_gs = 0;
    stats_.init_volumetric_gs = 0;
    stats_.init_free_gs = 0;

    if (anchors_.empty() || views.empty()) return result;

    // 收集所有训练视角索引
    std::vector<int> train_indices;
    train_indices.reserve(views.size());
    for (int i = 0; i < static_cast<int>(views.size()); ++i) {
        if (views[i].is_train && !views[i].planar_vid.empty()) {
            train_indices.push_back(i);
        }
    }
    if (train_indices.empty()) return result;

    // =========================================================================
    // 1. Planar NDT 体素：找每个 Planar 锚点的最佳视角 + 图像梯度驱动射线求交采样
    // =========================================================================
    struct BestViewInfo {
        int view_idx = -1;
        double score = -1.0;
    };
    std::vector<BestViewInfo> best_view_for_anchor(anchors_.size());

    // 统计每个 (anchor, view) 的可见像素数（跳过动态行人遮挡像素）
    for (int vi : train_indices) {
        const auto& view = views[vi];
        const bool has_dyn = (!view.dynamic_mask.empty() && view.dynamic_mask.rows == view.height &&
                              view.dynamic_mask.cols == view.width);
        std::unordered_map<int, int> pixel_counts;
        pixel_counts.reserve(2048);
        for (int y = 0; y < view.height; ++y) {
            const int32_t* vid_row = view.planar_vid.ptr<int32_t>(y);
            const uint8_t* dyn_row = has_dyn ? view.dynamic_mask.ptr<uint8_t>(y) : nullptr;
            for (int x = 0; x < view.width; ++x) {
                if (dyn_row != nullptr && dyn_row[x] > 0) continue;
                int vid = vid_row[x];
                if (vid >= 0) pixel_counts[vid]++;
            }
        }
        for (const auto& kv : pixel_counts) {
            int aid = kv.first;
            int cnt = kv.second;
            const auto& anchor = anchors_[aid];
            Eigen::Vector3d dir = (view.t_wc - anchor.mu);
            double dist = std::max(dir.norm(), 0.5);
            double cos_inc = std::abs(anchor.R.col(2).dot(dir) / dist);
            double score = static_cast<double>(cnt) * (0.3 + 0.7 * cos_inc);
            if (score > best_view_for_anchor[aid].score) {
                best_view_for_anchor[aid] = {vi, score};
            }
        }
    }

    // 按最佳视角分组，每帧只算一次 Sobel 梯度（OpenMP 按视角并行，保持确定性归并顺序）
    std::unordered_map<int, std::vector<int>> view_to_planars;
    for (int aid : planar_anchor_ids_) {
        if (best_view_for_anchor[aid].view_idx >= 0) {
            view_to_planars[best_view_for_anchor[aid].view_idx].push_back(aid);
            stats_.visible_planar_voxels++;
        }
    }

    std::vector<int> planar_view_keys;
    planar_view_keys.reserve(view_to_planars.size());
    for (const auto& kv : view_to_planars) {
        planar_view_keys.push_back(kv.first);
    }
    std::sort(planar_view_keys.begin(), planar_view_keys.end());

    std::vector<std::vector<InitialSubGaussian>> planar_per_view(planar_view_keys.size());
#pragma omp parallel for schedule(dynamic)
    for (int idx_v = 0; idx_v < static_cast<int>(planar_view_keys.size()); ++idx_v) {
        const int view_idx = planar_view_keys[idx_v];
        const auto& anchor_ids = view_to_planars.at(view_idx);
        const auto& view = views[view_idx];
        const int W = view.width;
        const int H = view.height;
        const double fx = view.fx, fy = view.fy, cx = view.cx, cy = view.cy;
        const double focal = 0.5 * (fx + fy);

        cv::Mat gray, gx, gy, grad_mag;
        cv::cvtColor(view.image_bgr, gray, cv::COLOR_BGR2GRAY);
        cv::Sobel(gray, gx, CV_32F, 1, 0, 3);
        cv::Sobel(gray, gy, CV_32F, 0, 1, 3);
        cv::magnitude(gx, gy, grad_mag);

        // 收集该帧内属于每个最佳绑定 anchor 的所有像素
        std::unordered_map<int, std::vector<cv::Point>> anchor_pixels;
        anchor_pixels.reserve(anchor_ids.size());
        for (int aid : anchor_ids) {
            anchor_pixels[aid] = {};
        }

        const bool has_dyn = (!view.dynamic_mask.empty() && view.dynamic_mask.rows == H &&
                              view.dynamic_mask.cols == W);
        for (int y = 0; y < H; ++y) {
            const int32_t* vid_row = view.planar_vid.ptr<int32_t>(y);
            const uint8_t* dyn_row = has_dyn ? view.dynamic_mask.ptr<uint8_t>(y) : nullptr;
            for (int x = 0; x < W; ++x) {
                if (dyn_row != nullptr && dyn_row[x] > 0) continue;
                int vid = vid_row[x];
                if (vid >= 0 && best_view_for_anchor[vid].view_idx == view_idx) {
                    anchor_pixels[vid].emplace_back(x, y);
                }
            }
        }

        auto& local_out = planar_per_view[idx_v];
        local_out.reserve(anchor_ids.size() * 8);
        const int fine = std::max(1, opt_.planar_fine_stride);
        const int coarse = std::max(fine, opt_.planar_coarse_stride);

        for (int aid : anchor_ids) {
            const auto& pts_px = anchor_pixels[aid];
            if (pts_px.empty()) continue;
            const auto& anchor = anchors_[aid];
            const Eigen::Matrix3d Rt = anchor.R.transpose();

            // 自适应采样：高梯度像素按 fine_stride，低纹理按 coarse_stride
            std::vector<std::pair<cv::Point, int>> chosen;
            chosen.reserve(opt_.max_gaussians_per_planar);

            for (const auto& pt : pts_px) {
                float g = grad_mag.at<float>(pt.y, pt.x);
                bool high_grad = (g >= opt_.grad_threshold);
                int stride = high_grad ? fine : coarse;
                if ((pt.x % stride == 0) && (pt.y % stride == 0)) {
                    chosen.emplace_back(pt, stride);
                }
            }

            // 兜底：若体素太远导致整除点一个没命中，取质心像素
            if (chosen.empty()) {
                chosen.emplace_back(pts_px[pts_px.size() / 2], coarse);
            }

            // 超出单体素上限时均匀下采样
            if (static_cast<int>(chosen.size()) > opt_.max_gaussians_per_planar) {
                std::vector<std::pair<cv::Point, int>> sub;
                sub.reserve(opt_.max_gaussians_per_planar);
                double step = static_cast<double>(chosen.size()) / static_cast<double>(opt_.max_gaussians_per_planar);
                for (int k = 0; k < opt_.max_gaussians_per_planar; ++k) {
                    size_t idx = std::min(chosen.size() - 1, static_cast<size_t>(k * step));
                    sub.push_back(chosen[idx]);
                }
                chosen.swap(sub);
            }

            for (const auto& item : chosen) {
                int x = item.first.x;
                int y = item.first.y;
                int stride = item.second;
                float d = view.planar_depth.at<float>(y, x);
                if (d <= 0.0f) continue;

                Eigen::Vector3d p_c((x - cx) * d / fx, (y - cy) * d / fy, d);
                Eigen::Vector3d p_w = view.R_wc * p_c + view.t_wc;
                Eigen::Vector3d loc = Rt * (p_w - anchor.mu);
                // 精确投影在父切平面上，w = 0
                loc.z() = 0.0;
                p_w = anchor.mu + anchor.R * loc;

                // 入射角尺度补偿：防止近景低视角地面因透视压缩出现黑缝
                Eigen::Vector3d cam_dir = (view.t_wc - p_w).normalized();
                double cos_inc = std::clamp(std::abs(anchor.R.col(2).dot(cam_dir)), 0.25, 1.0);
                double angle_boost = std::min(1.0 / std::sqrt(cos_inc), 2.0);
                double s_tan = std::clamp(1.05 * static_cast<double>(stride) * d / focal * angle_boost, 0.010, 0.22);
                double s_nor = std::clamp(0.08 * s_tan, 0.001, 0.004);

                InitialSubGaussian g;
                g.parent_ndt_id = aid;
                g.source = SubGaussianSource::PLANAR_RAY;
                g.pos_world = p_w;
                g.local_offset = loc;
                g.color_rgb = SampleBilinearRGB(view.image_bgr, x, y);
                g.scale = Eigen::Vector3d(s_tan, s_tan, s_nor);
                g.opacity = 0.70f;
                local_out.push_back(std::move(g));
            }
        }
    }
    size_t total_planar_gs = 0;
    for (const auto& chunk : planar_per_view) total_planar_gs += chunk.size();
    result.reserve(result.size() + total_planar_gs);
    for (auto& chunk : planar_per_view) {
        stats_.init_planar_gs += chunk.size();
        result.insert(result.end(), std::make_move_iterator(chunk.begin()), std::make_move_iterator(chunk.end()));
    }

    // =========================================================================
    // 2. Linear & Volumetric NDT 体素：用体素内全局点云 + Planar 硬遮挡校验着色（OpenMP 并行）
    // =========================================================================
    std::vector<Eigen::Matrix3d> R_cw_list(views.size());
    std::vector<Eigen::Vector3d> t_cw_list(views.size());
    for (int vi : train_indices) {
        R_cw_list[vi] = views[vi].R_wc.transpose();
        t_cw_list[vi] = -R_cw_list[vi] * views[vi].t_wc;
    }

    const int n_non_planar = static_cast<int>(non_planar_anchor_ids_.size());
    std::vector<std::vector<InitialSubGaussian>> non_planar_per_anchor(n_non_planar);
    size_t linear_cnt = 0, vol_cnt = 0;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : linear_cnt, vol_cnt)
    for (int idx_a = 0; idx_a < n_non_planar; ++idx_a) {
        const auto& anchor = anchors_[non_planar_anchor_ids_[idx_a]];
        if (anchor.pts_world.empty()) continue;

        // 先做体素中心级视锥粗筛选，只保留可能看到该体素的训练帧
        std::vector<int> cand_views;
        cand_views.reserve(16);
        for (int vi : train_indices) {
            Eigen::Vector3d mc = R_cw_list[vi] * anchor.mu + t_cw_list[vi];
            if (mc.z() < opt_.min_depth - opt_.voxel_size || mc.z() > opt_.max_depth + opt_.voxel_size) continue;
            if (mc.z() > 0.2) {
                const auto& v = views[vi];
                double ux = v.fx * mc.x() / mc.z() + v.cx;
                double uy = v.fy * mc.y() / mc.z() + v.cy;
                double r_px = std::max(v.fx, v.fy) * (opt_.voxel_size * 1.6) / mc.z();
                if (ux + r_px < 0 || ux - r_px >= v.width || uy + r_px < 0 || uy - r_px >= v.height) continue;
            }
            cand_views.push_back(vi);
        }
        if (cand_views.empty()) continue;

        auto& local_out = non_planar_per_anchor[idx_a];
        local_out.reserve(anchor.pts_world.size());
        const Eigen::Matrix3d Rt = anchor.R.transpose();
        for (const auto& pw : anchor.pts_world) {
            int best_vi = -1;
            double best_d = 1e9;
            double best_u = 0.0, best_v = 0.0;

            for (int vi : cand_views) {
                const auto& view = views[vi];
                Eigen::Vector3d pc = R_cw_list[vi] * pw + t_cw_list[vi];
                double d = pc.z();
                if (d < opt_.min_depth || d > opt_.max_depth || d >= best_d) continue;

                double u = view.fx * pc.x() / d + view.cx;
                double v = view.fy * pc.y() / d + view.cy;
                int iu = static_cast<int>(std::round(u));
                int iv = static_cast<int>(std::round(v));
                if (iu < 0 || iu >= view.width || iv < 0 || iv >= view.height) continue;

                // 动态目标（行人）与语义天空遮挡剔除：严禁将行人颜色染到背景点，也自动丢弃仅出现在行人/天空区的浮空动点
                if (!view.dynamic_mask.empty() && view.dynamic_mask.rows == view.height &&
                    view.dynamic_mask.cols == view.width && view.dynamic_mask.ptr<uint8_t>(iv)[iu] > 0) {
                    continue;
                }
                if (!view.sky_mask.empty() && view.sky_mask.rows == view.height &&
                    view.sky_mask.cols == view.width && view.sky_mask.ptr<uint8_t>(iv)[iu] > 0) {
                    continue;
                }

                // Planar 硬遮挡校验：被前景墙面挡住的点严禁着色！
                float pd = view.planar_depth.ptr<float>(iv)[iu];
                if (pd > 0.0f && static_cast<float>(d) > pd + static_cast<float>(opt_.occ_depth_tol)) continue;
                // 稀疏雷达（如 Mid-360）Planar 空洞处使用 PromptDA 稠密深度做防穿墙兜底校验
                const cv::Mat& pda_ref = !view.promptda_map.empty() ? view.promptda_map : view.promptda_sparse;
                if (pd <= 0.0f && !pda_ref.empty()) {
                    float pda_d = pda_ref.ptr<float>(iv)[iu];
                    if (pda_d > 0.2f && static_cast<float>(d) > pda_d + std::max(0.35f, 0.12f * pda_d)) continue;
                }

                best_d = d;
                best_vi = vi;
                best_u = u;
                best_v = v;
            }

            if (best_vi < 0) continue;

            const auto& view = views[best_vi];
            double focal = 0.5 * (view.fx + view.fy);
            double s = std::clamp(2.2 * best_d / focal, 0.015, 0.09);

            InitialSubGaussian g;
            g.parent_ndt_id = anchor.id;
            g.source = (anchor.type == NDTType::LINEAR) ? SubGaussianSource::LINEAR_PTS
                                                        : SubGaussianSource::VOLUMETRIC_PTS;
            g.pos_world = pw;
            g.local_offset = Rt * (pw - anchor.mu);
            g.color_rgb = SampleBilinearRGB(view.image_bgr, best_u, best_v);
            if (anchor.type == NDTType::LINEAR) {
                g.scale = Eigen::Vector3d(s * 1.4, s * 0.7, s * 0.7);
                linear_cnt++;
            } else {
                g.scale = Eigen::Vector3d(s, s, s);
                vol_cnt++;
            }
            g.opacity = 0.45f;
            local_out.push_back(std::move(g));
        }
    }
    stats_.init_linear_gs = linear_cnt;
    stats_.init_volumetric_gs = vol_cnt;
    result.reserve(result.size() + linear_cnt + vol_cnt);
    for (auto& chunk : non_planar_per_anchor) {
        result.insert(result.end(), std::make_move_iterator(chunk.begin()), std::make_move_iterator(chunk.end()));
    }

    // =========================================================================
    // 3. 盲区补全 Free Gaussians（仅在 Planar/Fused 均无覆盖的区域补充，OpenMP 并行）
    // =========================================================================
    if (add_completion_free_gs) {
        const int ps = std::max(4, opt_.completion_patch_size);
        const int n_train = static_cast<int>(train_indices.size());
        std::vector<std::vector<InitialSubGaussian>> free_per_view(n_train);
        std::vector<const cv::Mat*> train_comp_ptrs(n_train, nullptr);
        std::vector<Eigen::Matrix3d> train_R_cw(n_train);
        for (int ti = 0; ti < n_train; ++ti) {
            const auto& tv = views[train_indices[ti]];
            const cv::Mat& tc =
                !tv.promptda_map.empty()
                    ? tv.promptda_map
                    : (!tv.promptda_sparse.empty()
                           ? tv.promptda_sparse
                           : (!tv.completed_sparse.empty() ? tv.completed_sparse : tv.completed_fused));
            if (!tc.empty()) train_comp_ptrs[ti] = &tc;
            train_R_cw[ti] = tv.R_wc.transpose();
        }
        std::atomic<size_t> mv_rejected_cnt{0};
#pragma omp parallel for schedule(dynamic)
        for (int ti = 0; ti < n_train; ++ti) {
            const auto& view = views[train_indices[ti]];
            if (train_comp_ptrs[ti] == nullptr) continue;
            const cv::Mat& comp = *train_comp_ptrs[ti];

            cv::Mat dgx, dgy, dedge;
            cv::Sobel(comp, dgx, CV_32F, 1, 0, 3);
            cv::Sobel(comp, dgy, CV_32F, 0, 1, 3);
            cv::magnitude(dgx, dgy, dedge);

            auto& local_out = free_per_view[ti];
            const double focal = 0.5 * (view.fx + view.fy);
            for (int y0 = 0; y0 < view.height; y0 += ps) {
                for (int x0 = 0; x0 < view.width; x0 += ps) {
                    int y1 = std::min(y0 + ps, view.height);
                    int x1 = std::min(x0 + ps, view.width);

                    // 若该 patch 已有 >=25% 像素被 Planar/Fused 雷达深度覆盖，或包含任何天空/动态目标像素，跳过！
                    // （防止 PromptDA 在天空边缘或动态目标边缘产生半空悬浮伪影）
                    const int patch_px = (y1 - y0) * (x1 - x0);
                    int lidar_px = 0;
                    int sky_px = 0;
                    int dyn_px = 0;
                    struct CandPx {
                        float d;
                        int x;
                        int y;
                    };
                    std::vector<CandPx> cands;
                    cands.reserve(patch_px);
                    const bool has_sky = (!view.sky_mask.empty() && view.sky_mask.rows == view.height &&
                                          view.sky_mask.cols == view.width);
                    const bool has_dyn = (!view.dynamic_mask.empty() && view.dynamic_mask.rows == view.height &&
                                          view.dynamic_mask.cols == view.width);
                    for (int y = y0; y < y1; ++y) {
                        const float* fptr = view.fused_depth.ptr<float>(y);
                        const float* cptr = comp.ptr<float>(y);
                        const float* eptr = dedge.ptr<float>(y);
                        const uint8_t* sptr = has_sky ? view.sky_mask.ptr<uint8_t>(y) : nullptr;
                        const uint8_t* dptr = has_dyn ? view.dynamic_mask.ptr<uint8_t>(y) : nullptr;
                        for (int x = x0; x < x1; ++x) {
                            if (dptr != nullptr && dptr[x] > 0) {
                                dyn_px++;
                                continue;
                            }
                            if (fptr[x] > 0.0f) {
                                lidar_px++;
                                continue;
                            }
                            if (sptr != nullptr && sptr[x] > 0) {
                                sky_px++;
                                continue;
                            }
                            float cd = cptr[x];
                            if (cd > static_cast<float>(opt_.min_depth) &&
                                cd < static_cast<float>(opt_.completion_max_depth) &&
                                eptr[x] < std::min(0.25f, 0.08f * cd)) {
                                cands.push_back({cd, x, y});
                            }
                        }
                    }
                    if (lidar_px * 4 >= patch_px || sky_px > 0 || dyn_px > 0 || cands.size() < 4) continue;

                    // 取中位深度像素而非最小深度，避免前景边缘离群点产生半空浮团
                    const size_t mid = cands.size() / 2;
                    std::nth_element(cands.begin(), cands.begin() + mid, cands.end(),
                                     [](const CandPx& a, const CandPx& b) { return a.d < b.d; });
                    const float best_d = cands[mid].d;
                    const int bx = cands[mid].x;
                    const int by = cands[mid].y;

                    Eigen::Vector3d pc((bx - view.cx) * best_d / view.fx, (by - view.cy) * best_d / view.fy, best_d);
                    Eigen::Vector3d pw = view.R_wc * pc + view.t_wc;
                    if (IsInEgoCorridor(pw)) continue;

                    // Multi-view depth consistency & LiDAR free-space conflict check across neighboring training views
                    if (opt_.completion_mv_check && n_train >= 3) {
                        int checked_nb = 0;
                        int consistent_nb = 0;
                        bool hard_reject = false;
                        const int offsets[4] = {-2, -1, 1, 2};
                        for (int off : offsets) {
                            int nb_ti = ti + off;
                            if (nb_ti < 0 || nb_ti >= n_train) continue;
                            const auto& nb = views[train_indices[nb_ti]];
                            Eigen::Vector3d p_nb = train_R_cw[nb_ti] * (pw - nb.t_wc);
                            double z_nb = p_nb.z();
                            if (z_nb <= opt_.min_depth || z_nb > opt_.max_depth) continue;
                            int nu = static_cast<int>(std::lround(nb.fx * p_nb.x() / z_nb + nb.cx));
                            int nv = static_cast<int>(std::lround(nb.fy * p_nb.y() / z_nb + nb.cy));
                            if (nu < 2 || nu >= nb.width - 2 || nv < 2 || nv >= nb.height - 2) continue;

                            // Reject if candidate projects into sky in any neighbor view
                            if (!nb.sky_mask.empty() && nb.sky_mask.rows == nb.height &&
                                nb.sky_mask.cols == nb.width && nb.sky_mask.ptr<uint8_t>(nv)[nu] > 0) {
                                hard_reject = true;
                                break;
                            }
                            if (!nb.dynamic_mask.empty() && nb.dynamic_mask.rows == nb.height &&
                                nb.dynamic_mask.cols == nb.width && nb.dynamic_mask.ptr<uint8_t>(nv)[nu] > 0) {
                                continue;
                            }

                            float nb_lidar = (!nb.fused_depth.empty()) ? nb.fused_depth.ptr<float>(nv)[nu] : 0.0f;
                            if (nb_lidar > 0.3f) {
                                // Hard reject if candidate floats in open air in front of a real LiDAR surface
                                double fs_tol = std::max(0.35, 0.08 * static_cast<double>(nb_lidar));
                                if (z_nb < static_cast<double>(nb_lidar) - fs_tol) {
                                    hard_reject = true;
                                    break;
                                }
                            }
                            float nb_ref = (nb_lidar > 0.3f)
                                               ? nb_lidar
                                               : ((train_comp_ptrs[nb_ti] != nullptr)
                                                      ? train_comp_ptrs[nb_ti]->ptr<float>(nv)[nu]
                                                      : 0.0f);
                            if (nb_ref > 0.3f) {
                                checked_nb++;
                                double rel_tol = std::max(0.35, 0.12 * std::max(z_nb, static_cast<double>(nb_ref)));
                                if (std::abs(z_nb - static_cast<double>(nb_ref)) <= rel_tol) {
                                    consistent_nb++;
                                }
                            }
                        }
                        if (hard_reject || (checked_nb > 0 && consistent_nb == 0)) {
                            mv_rejected_cnt.fetch_add(1, std::memory_order_relaxed);
                            continue;
                        }
                    }

                    double s = std::clamp(0.85 * static_cast<double>(ps) * best_d / focal, 0.025, 0.30);

                    InitialSubGaussian g;
                    g.parent_ndt_id = -1;
                    g.source = SubGaussianSource::FREE_COMPLETION;
                    g.pos_world = pw;
                    g.color_rgb = SampleBilinearRGB(view.image_bgr, bx, by);
                    g.scale = Eigen::Vector3d(s, s, s);
                    g.opacity = 0.40f;
                    local_out.push_back(std::move(g));
                }
            }
        }
        // 空间 5cm 网格去重：在保持高细节密度的同时防止多视角盲区堆叠重复高斯
        struct FreeKey {
            int ix, iy, iz;
            bool operator==(const FreeKey& o) const { return ix == o.ix && iy == o.iy && iz == o.iz; }
        };
        struct FreeKeyHash {
            size_t operator()(const FreeKey& k) const {
                size_t h1 = std::hash<int>{}(k.ix);
                size_t h2 = std::hash<int>{}(k.iy);
                size_t h3 = std::hash<int>{}(k.iz);
                return h1 ^ (h2 * 2654435761u) ^ (h3 * 40503u);
            }
        };
        const double inv_free_res = 1.0 / 0.05;
        std::unordered_map<FreeKey, InitialSubGaussian, FreeKeyHash> dedup_free;
        dedup_free.reserve(65536);
        for (auto& chunk : free_per_view) {
            for (auto& g : chunk) {
                FreeKey key{static_cast<int>(std::floor(g.pos_world.x() * inv_free_res)),
                            static_cast<int>(std::floor(g.pos_world.y() * inv_free_res)),
                            static_cast<int>(std::floor(g.pos_world.z() * inv_free_res))};
                auto it = dedup_free.find(key);
                if (it == dedup_free.end() || g.scale.x() < it->second.scale.x()) {
                    dedup_free[key] = std::move(g);
                }
            }
        }
        stats_.init_free_gs = dedup_free.size();
        result.reserve(result.size() + dedup_free.size());
        for (auto& kv : dedup_free) {
            result.push_back(std::move(kv.second));
        }
        if (opt_.completion_mv_check) {
            LOG(INFO) << "[NDTAnchor] Multi-view PromptDA consistency check rejected " << mv_rejected_cnt.load()
                      << " inconsistent/floating completion candidates (kept " << dedup_free.size() << ").";
        }
    }

    LOG(INFO) << "[NDTAnchor] Spawned " << result.size() << " initial Gaussians: "
              << "PlanarRay=" << stats_.init_planar_gs << " (" << stats_.visible_planar_voxels << " visible voxels), "
              << "LinearPts=" << stats_.init_linear_gs << ", VolumetricPts=" << stats_.init_volumetric_gs
              << ", FreeCompletion=" << stats_.init_free_gs;
    return result;
}

void NDTAnchorMap::SaveStage1DepthAndNDTVis(const OfflineView& view, const std::string& out_path,
                                            double max_vis_depth) {
    const int W = view.width;
    const int H = view.height;
    const float max_d = static_cast<float>(max_vis_depth);
    const double total_px = static_cast<double>(W * H);

    auto valid_ratio = [&](const cv::Mat& m) -> double {
        if (m.empty()) return 0.0;
        return static_cast<double>(cv::countNonZero(m > 0.05f)) / total_px;
    };

    // Panel 1: Original RGB
    cv::Mat p1 = view.image_bgr.clone();
    DrawPanelTitle(p1, "1. Original RGB (" + view.image_name + ")",
                   "Res: " + std::to_string(W) + "x" + std::to_string(H));

    // Panel 2: Sparse LiDAR Depth (dilated 1px for visibility)
    cv::Mat sparse_vis_depth;
    if (!view.sparse_depth.empty()) {
        cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
        cv::dilate(view.sparse_depth, sparse_vis_depth, kernel);
    }
    cv::Mat p2 = sparse_vis_depth.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(20, 20, 20))
                                          : ColorizeDepth(sparse_vis_depth, max_d);
    DrawPanelTitle(p2, "2. Sparse LiDAR Depth (3x3 dilated)",
                   "Raw coverage: " + FormatPct(valid_ratio(view.sparse_depth)) +
                       " | Range: 0-" + std::to_string(static_cast<int>(max_d)) + "m");

    // Panel 3: 0.5m NDT Classification Overlay
    cv::Mat p3 = view.ndt_class_vis.empty() ? view.image_bgr.clone() : view.ndt_class_vis.clone();
    DrawPanelTitle(p3, "3. 0.5m NDT Classification", "Green=Planar | Blue=Linear | Red=Volumetric");

    // Panel 4: Planar NDT Hard Occlusion Depth
    cv::Mat p4 = view.planar_depth.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(20, 20, 20))
                                           : ColorizeDepth(view.planar_depth, max_d);
    DrawPanelTitle(p4, "4. Planar NDT Hard-Occlusion Depth",
                   "Coverage: " + FormatPct(valid_ratio(view.planar_depth)) + " (Volumetric trees non-blocking)");

    // Panel 5: SPNet Completion on Sparse Depth
    cv::Mat p5 = view.completed_sparse.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(30, 30, 30))
                                               : ColorizeDepth(view.completed_sparse, max_d);
    DrawPanelTitle(p5, "5. SPNet Completion (Input: Sparse Depth)",
                   view.completed_sparse.empty() ? "Disabled" : "Dense metric prediction (SPNet)");

    // Panel 6: SPNet Completion on NDT-Fused Depth
    cv::Mat p6 = view.completed_fused.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(30, 30, 30))
                                              : ColorizeDepth(view.completed_fused, max_d);
    DrawPanelTitle(p6, "6. SPNet Completion (Input: NDT-Fused Depth)",
                   view.completed_fused.empty()
                       ? ("Fused coverage: " + FormatPct(valid_ratio(view.fused_depth)))
                       : ("Fused in coverage: " + FormatPct(valid_ratio(view.fused_depth))));

    cv::Mat row1, row2, grid;
    cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, row1);
    cv::hconcat(std::vector<cv::Mat>{p4, p5, p6}, row2);
    cv::vconcat(row1, row2, grid);
    cv::imwrite(out_path, grid);
}

void NDTAnchorMap::SaveStage1SPNetVsPromptDAVis(const OfflineView& view, const std::string& out_path,
                                                double max_vis_depth) {
    const int W = view.width;
    const int H = view.height;
    const float max_d = static_cast<float>(max_vis_depth);

    auto compute_metrics = [&](const cv::Mat& pred, const cv::Mat& gt) -> std::string {
        if (pred.empty() || gt.empty()) return "N/A";
        double sum_abs = 0.0, sum_sq = 0.0;
        int cnt = 0;
        for (int y = 0; y < H; ++y) {
            const float* pptr = pred.ptr<float>(y);
            const float* gptr = gt.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                float g = gptr[x];
                float p = pptr[x];
                if (g > 0.3f && g < max_d && p > 0.1f && std::isfinite(p)) {
                    double e = std::abs(static_cast<double>(p) - static_cast<double>(g));
                    sum_abs += e;
                    sum_sq += e * e;
                    cnt++;
                }
            }
        }
        if (cnt == 0) return "N/A";
        double mae = sum_abs / cnt;
        double rmse = std::sqrt(sum_sq / cnt);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << "vs LiDAR: MAE=" << mae << "m, RMSE=" << rmse << "m";
        return oss.str();
    };

    // Panel 1: Original RGB
    cv::Mat p1 = view.image_bgr.clone();
    DrawPanelTitle(p1, "1. Original RGB (" + view.image_name + ")",
                   "Range: 0-" + std::to_string(static_cast<int>(max_d)) + "m");

    // Panel 2: SPNet (Input: Sparse LiDAR)
    cv::Mat p2 = view.completed_sparse.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25))
                                               : ColorizeDepth(view.completed_sparse, max_d);
    DrawPanelTitle(p2, "2. SPNet (Input: Sparse Depth)", compute_metrics(view.completed_sparse, view.sparse_depth));

    // Panel 3: PromptDA-Large Aligned (Input: Sparse LiDAR -> Dense Low-Res Prompt + Robust Alignment)
    cv::Mat p3 = view.promptda_sparse.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25))
                                              : ColorizeDepth(view.promptda_sparse, max_d);
    DrawPanelTitle(p3, "3. PromptDA-Large + Robust Align (Sparse)",
                   compute_metrics(view.promptda_sparse, view.sparse_depth));

    // Panel 4: PromptDA-Large Aligned (Input: 0.5m NDT-Fused -> Dense Low-Res Prompt + Robust Alignment)
    cv::Mat p4 = view.promptda_fused.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25))
                                             : ColorizeDepth(view.promptda_fused, max_d);
    DrawPanelTitle(p4, "4. PromptDA-Large + Robust Align (NDT-Fused)",
                   compute_metrics(view.promptda_fused, view.sparse_depth));

    // Panel 5: Depth Gradient (Edge Sharpness) of SPNet (Sparse)
    auto depth_edge_vis = [&](const cv::Mat& d) -> cv::Mat {
        if (d.empty()) return cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25));
        cv::Mat gx, gy, mag, u8, col;
        cv::Sobel(d, gx, CV_32F, 1, 0, 3);
        cv::Sobel(d, gy, CV_32F, 0, 1, 3);
        cv::magnitude(gx, gy, mag);
        mag.convertTo(u8, CV_8UC1, 255.0 / 1.5);
        cv::applyColorMap(u8, col, cv::COLORMAP_INFERNO);
        return col;
    };
    cv::Mat p5 = depth_edge_vis(view.completed_sparse);
    DrawPanelTitle(p5, "5. SPNet Depth Edges (Sobel)", "Bright = sharp depth discontinuity");

    // Panel 6: Depth Gradient (Edge Sharpness) of PromptDA (Sparse Prompt)
    cv::Mat p6 = depth_edge_vis(!view.promptda_sparse.empty() ? view.promptda_sparse : view.promptda_fused);
    DrawPanelTitle(p6, "6. PromptDA-Large Depth Edges (Sobel)", "Bright = sharp depth discontinuity");

    cv::Mat row1, row2, grid;
    cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, row1);
    cv::hconcat(std::vector<cv::Mat>{p4, p5, p6}, row2);
    cv::vconcat(row1, row2, grid);
    cv::imwrite(out_path, grid);
}

void NDTAnchorMap::SaveStage1MapVsWindowDepthVis(const OfflineView& view, const std::string& out_path,
                                                 double max_vis_depth) {
    const int W = view.width;
    const int H = view.height;
    const float max_d = static_cast<float>(max_vis_depth);

    auto valid_ratio = [&](const cv::Mat& m) -> double {
        if (m.empty()) return 0.0;
        int cnt = 0;
        for (int y = 0; y < m.rows; ++y) {
            const float* ptr = m.ptr<float>(y);
            for (int x = 0; x < m.cols; ++x) {
                if (ptr[x] > 0.0f) cnt++;
            }
        }
        return static_cast<double>(cnt) / static_cast<double>(m.rows * m.cols);
    };

    auto compute_metrics = [&](const cv::Mat& pred, const cv::Mat& gt) -> std::string {
        if (pred.empty() || gt.empty()) return "N/A";
        double sum_abs = 0.0, sum_sq = 0.0;
        int cnt = 0;
        for (int y = 0; y < H; ++y) {
            const float* pptr = pred.ptr<float>(y);
            const float* gptr = gt.ptr<float>(y);
            for (int x = 0; x < W; ++x) {
                float g = gptr[x];
                float p = pptr[x];
                if (g > 0.3f && g < max_d && p > 0.1f && std::isfinite(p)) {
                    double e = std::abs(static_cast<double>(p) - static_cast<double>(g));
                    sum_abs += e;
                    sum_sq += e * e;
                    cnt++;
                }
            }
        }
        if (cnt == 0) return "N/A";
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << "vs 5cm Map: MAE=" << (sum_abs / cnt)
            << "m, RMSE=" << std::sqrt(sum_sq / cnt) << "m";
        return oss.str();
    };

    // Panel 1: Original RGB
    cv::Mat p1 = view.image_bgr.clone();
    DrawPanelTitle(p1, "1. Original RGB (" + view.image_name + ")",
                   "Range: 0-" + std::to_string(static_cast<int>(max_d)) + "m");

    // Panel 2: Old Online Sliding-Window Sparse Depth (raw 1px + 2x2 dilate for fair display)
    cv::Mat win_vis = view.sparse_depth.clone();
    if (!win_vis.empty()) {
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
        cv::dilate(win_vis, win_vis, k);
    }
    cv::Mat p2 = win_vis.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(20, 20, 20)) : ColorizeDepth(win_vis, max_d);
    DrawPanelTitle(p2, "2. Old Online Sliding-Window Depth",
                   "Raw coverage: " + FormatPct(valid_ratio(view.sparse_depth)) + " (2x2 vis)");

    // Panel 3: New Offline 5cm Global Map Projected Depth (Anti-See-Through, same 2x2 vis)
    cv::Mat map_vis = view.map_depth.clone();
    if (!map_vis.empty()) {
        cv::Mat k = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(2, 2));
        cv::dilate(map_vis, map_vis, k);
    }
    cv::Mat p3 = map_vis.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(20, 20, 20)) : ColorizeDepth(map_vis, max_d);
    DrawPanelTitle(p3, "3. New 5cm Global Map Depth (Anti-See-Through)",
                   "Raw coverage: " + FormatPct(valid_ratio(view.map_depth)) + " (2x2 vis)");

    // Panel 4: PromptDA (Old Window Input)
    cv::Mat p4 = view.promptda_sparse.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25))
                                              : ColorizeDepth(view.promptda_sparse, max_d);
    DrawPanelTitle(p4, "4. PromptDA-Large (Old Window Input)",
                   compute_metrics(view.promptda_sparse, view.map_depth));

    // Panel 5: PromptDA (New 5cm Global Map Input)
    cv::Mat p5 = view.promptda_map.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25))
                                           : ColorizeDepth(view.promptda_map, max_d);
    DrawPanelTitle(p5, "5. PromptDA-Large (New 5cm Map Input)",
                   compute_metrics(view.promptda_map, view.map_depth));

    // Panel 6: Abs Depth Diff |PromptDA(Map) - PromptDA(Window)| (0-3m)
    cv::Mat p6(H, W, CV_8UC3, cv::Scalar(25, 25, 25));
    if (!view.promptda_map.empty() && !view.promptda_sparse.empty()) {
        cv::Mat diff_m, u8;
        cv::absdiff(view.promptda_map, view.promptda_sparse, diff_m);
        diff_m.convertTo(u8, CV_8UC1, 255.0 / 3.0);
        cv::applyColorMap(u8, p6, cv::COLORMAP_INFERNO);
    }
    DrawPanelTitle(p6, "6. Abs Depth Diff |Map - Window| (0-3m)", "Bright = regions corrected by 5cm global map");

    cv::Mat row1, row2, grid;
    cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, row1);
    cv::hconcat(std::vector<cv::Mat>{p4, p5, p6}, row2);
    cv::vconcat(row1, row2, grid);
    cv::imwrite(out_path, grid);
}

void NDTAnchorMap::SaveStage1InitAndRenderVis(const OfflineView& view,
                                              const std::vector<InitialSubGaussian>& init_gs,
                                              const cv::Mat& iter0_rgb_bgr,
                                              const cv::Mat& iter0_depth,
                                              const std::string& out_path,
                                              double max_vis_depth) {
    const int W = view.width;
    const int H = view.height;

    // Panel 1: Projected Initial Sub-Gaussians colored by source
    cv::Mat p1 = view.image_bgr.clone();
    p1 *= 0.45;  // darken background so points stand out clearly

    const Eigen::Matrix3d R_cw = view.R_wc.transpose();
    const Eigen::Vector3d t_cw = -R_cw * view.t_wc;
    int cnt_p = 0, cnt_l = 0, cnt_v = 0, cnt_f = 0;

    for (const auto& g : init_gs) {
        Eigen::Vector3d pc = R_cw * g.pos_world + t_cw;
        double d = pc.z();
        if (d < 0.3 || d > max_vis_depth) continue;
        int u = static_cast<int>(std::round(view.fx * pc.x() / d + view.cx));
        int v = static_cast<int>(std::round(view.fy * pc.y() / d + view.cy));
        if (u < 1 || u >= W - 1 || v < 1 || v >= H - 1) continue;

        float pd = view.planar_depth.at<float>(v, u);
        if (pd > 0.0f && static_cast<float>(d) > pd + 0.25f) continue;

        cv::Scalar col;
        switch (g.source) {
            case SubGaussianSource::PLANAR_RAY:
                col = cv::Scalar(60, 235, 60);  // Green
                cnt_p++;
                break;
            case SubGaussianSource::LINEAR_PTS:
                col = cv::Scalar(255, 160, 40);  // Blue
                cnt_l++;
                break;
            case SubGaussianSource::VOLUMETRIC_PTS:
                col = cv::Scalar(60, 70, 250);  // Red
                cnt_v++;
                break;
            case SubGaussianSource::FREE_COMPLETION:
                col = cv::Scalar(0, 230, 255);  // Yellow
                cnt_f++;
                break;
        }
        cv::circle(p1, cv::Point(u, v), 1, col, -1);
    }
    DrawPanelTitle(p1, "1. Init Sub-Gaussians (Visible)",
                   "G=Planar(" + std::to_string(cnt_p) + ") B=Lin(" + std::to_string(cnt_l) +
                       ") R=Vol(" + std::to_string(cnt_v) + ") Y=Free(" + std::to_string(cnt_f) + ")");

    // Panel 2: Iter-0 Render RGB (before any optimization!)
    cv::Mat p2 = iter0_rgb_bgr.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25)) : iter0_rgb_bgr.clone();
    DrawPanelTitle(p2, "2. Iter-0 Direct Render RGB (No Training)", "Tightly-coupled NDT-Anchored Init");

    // Panel 3: Iter-0 Render Depth
    cv::Mat p3 = iter0_depth.empty() ? cv::Mat(H, W, CV_8UC3, cv::Scalar(25, 25, 25))
                                     : ColorizeDepth(iter0_depth, static_cast<float>(max_vis_depth));
    DrawPanelTitle(p3, "3. Iter-0 Direct Render Depth (No Training)",
                   "Range: 0-" + std::to_string(static_cast<int>(max_vis_depth)) + "m");

    cv::Mat grid;
    cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, grid);
    cv::imwrite(out_path, grid);
}

}  // namespace lightning::gs3d
