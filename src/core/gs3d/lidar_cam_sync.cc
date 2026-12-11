//
// Created for Lightning-LM 3DGS integration
//

#include "core/gs3d/lidar_cam_sync.h"

#include <glog/logging.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <cmath>
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>

namespace lightning::gs3d {

bool LidarCamSync::Init(const std::string& yaml_path) {
    YAML::Node root = YAML::LoadFile(yaml_path);
    if (!root["gs3d"] || !root["gs3d"]["camera"]) {
        LOG(ERROR) << "Missing gs3d.camera section in " << yaml_path;
        return false;
    }

    const auto& gs = root["gs3d"];
    const auto& cam = gs["camera"];

    opt_.width = cam["width"].as<int>();
    opt_.height = cam["height"].as<int>();
    opt_.fx = cam["fx"].as<double>();
    opt_.fy = cam["fy"].as<double>();
    opt_.cx = cam["cx"].as<double>();
    opt_.cy = cam["cy"].as<double>();

    if (cam["d0"]) opt_.d0 = cam["d0"].as<double>();
    if (cam["d1"]) opt_.d1 = cam["d1"].as<double>();
    if (cam["d2"]) opt_.d2 = cam["d2"].as<double>();
    if (cam["d3"]) opt_.d3 = cam["d3"].as<double>();
    if (cam["d4"]) opt_.d4 = cam["d4"].as<double>();
    if (cam["camera_model"]) opt_.camera_model = cam["camera_model"].as<std::string>();

    if (cam["cam_to_imu_R"]) {
        auto r = cam["cam_to_imu_R"].as<std::vector<double>>();
        if (r.size() == 9) {
            opt_.R_imu_cam << r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8];
            // Re-orthogonalize to satisfy Sophus::SO3 strict orthogonality check
            Eigen::JacobiSVD<Mat3d> svd(opt_.R_imu_cam, Eigen::ComputeFullU | Eigen::ComputeFullV);
            Mat3d R_ortho = svd.matrixU() * svd.matrixV().transpose();
            if (R_ortho.determinant() < 0) {
                Mat3d U = svd.matrixU();
                U.col(2) *= -1.0;
                R_ortho = U * svd.matrixV().transpose();
            }
            opt_.R_imu_cam = R_ortho;
        }
    }
    if (cam["cam_to_imu_t"]) {
        auto t = cam["cam_to_imu_t"].as<std::vector<double>>();
        if (t.size() == 3) {
            opt_.t_imu_cam << t[0], t[1], t[2];
        }
    }
    if (cam["img_time_offset"]) opt_.img_time_offset = cam["img_time_offset"].as<double>();
    if (cam["undistort_image"]) opt_.undistort_image = cam["undistort_image"].as<bool>();

    if (gs["depth_window_scans"]) opt_.depth_window_scans = gs["depth_window_scans"].as<int>();
    if (gs["lidar_skip"]) opt_.lidar_skip = gs["lidar_skip"].as<int>();
    if (gs["image_skip"]) opt_.image_skip = std::max(1, gs["image_skip"].as<int>());
    if (gs["min_depth"]) opt_.min_depth = gs["min_depth"].as<double>();
    if (gs["start_delay"]) opt_.start_delay = gs["start_delay"].as<double>();

    has_distortion_ = opt_.undistort_image &&
                      (std::abs(opt_.d0) > 1e-12 || std::abs(opt_.d1) > 1e-12 || std::abs(opt_.d2) > 1e-12 ||
                       std::abs(opt_.d3) > 1e-12 || std::abs(opt_.d4) > 1e-12);

    if (has_distortion_) {
        cv::Mat K = (cv::Mat_<double>(3, 3) << opt_.fx, 0.0, opt_.cx, 0.0, opt_.fy, opt_.cy, 0.0, 0.0, 1.0);
        if (opt_.camera_model == "kb4" || opt_.camera_model == "fisheye") {
            cv::Mat D4 = (cv::Mat_<double>(4, 1) << opt_.d0, opt_.d1, opt_.d2, opt_.d3);
            cv::fisheye::initUndistortRectifyMap(K, D4, cv::Mat::eye(3, 3, CV_64F), K,
                                                 cv::Size(opt_.width, opt_.height), CV_16SC2, map1_, map2_);
        } else {
            cv::Mat D = (cv::Mat_<double>(1, 5) << opt_.d0, opt_.d1, opt_.d2, opt_.d3, opt_.d4);
            cv::initUndistortRectifyMap(K, D, cv::Mat(), K, cv::Size(opt_.width, opt_.height), CV_16SC2, map1_, map2_);
        }
    }

    initialized_ = true;
    LOG(INFO) << "LidarCamSync initialized: " << opt_.width << "x" << opt_.height
              << ", model=" << opt_.camera_model << ", undistort=" << has_distortion_
              << ", image_skip=" << opt_.image_skip << ", time_offset=" << opt_.img_time_offset
              << ", lidar_skip=" << opt_.lidar_skip;
    return true;
}

void LidarCamSync::AddPose(double timestamp, const SE3& T_w_imu) {
    if (!initialized_ || timestamp <= 0.0) return;
    std::lock_guard<std::mutex> lock(mutex_);
    if (!pose_buf_.empty() && timestamp <= pose_buf_.back().timestamp_) {
        // 允许覆盖相同时间戳（例如 LIO 更新后覆盖 IMU 预测）
        if (std::abs(timestamp - pose_buf_.back().timestamp_) < 1e-6) {
            pose_buf_.back().pose_ = T_w_imu;
        }
        return;
    }
    pose_buf_.emplace_back(timestamp, T_w_imu);
    while (pose_buf_.size() > 2000 || (!pose_buf_.empty() && timestamp - pose_buf_.front().timestamp_ > 10.0)) {
        pose_buf_.pop_front();
    }
}

void LidarCamSync::AddScan(double timestamp, const CloudPtr& scan_undist_lidar, const SE3& T_w_imu,
                           const SE3& T_imu_lidar, const Keyframe::Ptr& anchor_kf) {
    if (!initialized_ || !scan_undist_lidar || scan_undist_lidar->empty()) return;

    TimedScan ts;
    ts.timestamp = timestamp;
    if (anchor_kf) {
        ts.has_anchor_kf = true;
        ts.anchor_kf_id = anchor_kf->GetID();
        ts.T_w_kf = anchor_kf->GetOptPose();
    }

    const SE3 T_w_lidar = T_w_imu * T_imu_lidar;
    auto pts_world = std::make_shared<std::vector<Vec3d>>();
    pts_world->reserve(scan_undist_lidar->size());
    for (const auto& pt : scan_undist_lidar->points) {
        Vec3d p_l(pt.x, pt.y, pt.z);
        if (!std::isfinite(p_l.x()) || !std::isfinite(p_l.y()) || !std::isfinite(p_l.z())) continue;
        if (p_l.squaredNorm() < 0.04) continue;
        pts_world->emplace_back(T_w_lidar * p_l);
    }
    ts.points_world = std::move(pts_world);

    std::lock_guard<std::mutex> lock(mutex_);
    if (first_scan_time_ < 0.0) {
        first_scan_time_ = timestamp;
    }
    // 将 LIO 更新后的位姿也加入位姿缓冲
    if (pose_buf_.empty() || timestamp > pose_buf_.back().timestamp_) {
        pose_buf_.emplace_back(timestamp, T_w_imu);
    } else if (std::abs(timestamp - pose_buf_.back().timestamp_) < 1e-6) {
        pose_buf_.back().pose_ = T_w_imu;
    }

    scan_buf_.emplace_back(std::move(ts));
    const size_t max_scans = static_cast<size_t>(std::max(opt_.depth_window_scans + 5, 10));
    while (scan_buf_.size() > max_scans) {
        scan_buf_.pop_front();
    }
}

void LidarCamSync::AddImage(const ImageFrame::Ptr& img) {
    if (!initialized_ || !img || img->image_.empty()) return;
    if (opt_.image_skip > 1 && (image_count_++ % static_cast<size_t>(opt_.image_skip) != 0)) {
        return;
    }

    cv::Mat processed = img->image_;
    if (processed.cols != opt_.width || processed.rows != opt_.height) {
        const int interp = (opt_.width < processed.cols || opt_.height < processed.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(processed, processed, cv::Size(opt_.width, opt_.height), 0.0, 0.0, interp);
    }
    if (has_distortion_) {
        cv::Mat undist;
        cv::remap(processed, undist, map1_, map2_, cv::INTER_LINEAR);
        processed = undist;
    } else {
        processed = processed.clone();
    }

    auto out_img = std::make_shared<ImageFrame>(img->timestamp_, processed);
    std::lock_guard<std::mutex> lock(mutex_);
    img_buf_.push_back(out_img);
    while (img_buf_.size() > 200) {
        img_buf_.pop_front();
    }
}

bool LidarCamSync::InterpolatePose(double t, SE3& out_pose) const {
    if (pose_buf_.size() < 2) return false;
    if (t < pose_buf_.front().timestamp_ || t > pose_buf_.back().timestamp_) return false;

    auto it = std::lower_bound(pose_buf_.begin(), pose_buf_.end(), TimedPose(t, SE3()));
    if (it == pose_buf_.begin()) {
        out_pose = it->pose_;
        return true;
    }
    if (it == pose_buf_.end()) {
        out_pose = pose_buf_.back().pose_;
        return true;
    }

    const auto& p1 = *it;
    const auto& p0 = *(it - 1);
    double dt = p1.timestamp_ - p0.timestamp_;
    if (dt < 1e-9) {
        out_pose = p0.pose_;
        return true;
    }
    double alpha = std::clamp((t - p0.timestamp_) / dt, 0.0, 1.0);
    Vec3d trans = (1.0 - alpha) * p0.pose_.translation() + alpha * p1.pose_.translation();
    Quatd q0 = p0.pose_.unit_quaternion();
    Quatd q1 = p1.pose_.unit_quaternion();
    Quatd q = q0.slerp(alpha, q1);
    q.normalize();
    out_pose = SE3(q, trans);
    return true;
}

void LidarCamSync::PopSyncedFrames(std::vector<GSFrame::Ptr>& out_frames) {
    struct SyncJob {
        GSFrame::Ptr frame;
        std::vector<std::shared_ptr<const std::vector<Vec3d>>> window_scans;
        std::shared_ptr<const std::vector<Vec3d>> ref_scan_pts;
    };
    std::vector<SyncJob> jobs;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!initialized_ || pose_buf_.size() < 2 || scan_buf_.empty() || img_buf_.empty()) {
            return;
        }

        const double latest_pose_t = pose_buf_.back().timestamp_;
        const double earliest_pose_t = pose_buf_.front().timestamp_;
        const double latest_scan_t = scan_buf_.back().timestamp;
        const SE3 T_imu_cam(opt_.R_imu_cam, opt_.t_imu_cam);

        while (!img_buf_.empty()) {
            const auto& img = img_buf_.front();
            const double t_target = img->timestamp_ + opt_.img_time_offset;

            // 丢弃太早的图像（早于 LIO 初始化或位姿缓冲起点）
            if (t_target < earliest_pose_t ||
                (first_scan_time_ > 0 && t_target < first_scan_time_ + opt_.start_delay)) {
                img_buf_.pop_front();
                continue;
            }

            // 尚未被位姿或点云覆盖，等待后续 LIO/IMU 数据
            if (t_target > latest_pose_t || t_target > latest_scan_t) {
                break;
            }

            SE3 T_w_imu;
            if (!InterpolatePose(t_target, T_w_imu)) {
                img_buf_.pop_front();
                continue;
            }

            const SE3 T_w_cam = T_w_imu * T_imu_cam;
            auto frame = std::make_shared<GSFrame>();
            frame->timestamp_ = t_target;
            frame->T_w_cam_ = T_w_cam;
            frame->image_bgr_ = img->image_;

            // 利用 200Hz 高频位姿缓冲计算相机本体瞬时 6D 速度 [omega_c; v_c]（用于离线全局 1-DoF 时间偏移标定）
            {
                const double eps_t = 0.01;
                SE3 T_w_imu_m, T_w_imu_p;
                bool ok_m = InterpolatePose(t_target - eps_t, T_w_imu_m);
                bool ok_p = InterpolatePose(t_target + eps_t, T_w_imu_p);
                if (ok_m && ok_p) {
                    SE3 T_cam_m = T_w_imu_m * T_imu_cam;
                    SE3 T_cam_p = T_w_imu_p * T_imu_cam;
                    SE3 T_rel = T_cam_m.inverse() * T_cam_p;
                    double inv_dt = 1.0 / (2.0 * eps_t);
                    frame->cam_twist_.head<3>() = T_rel.so3().log() * inv_dt;
                    frame->cam_twist_.tail<3>() = T_rel.translation() * inv_dt;
                } else if (ok_m) {
                    SE3 T_cam_m = T_w_imu_m * T_imu_cam;
                    SE3 T_rel = T_cam_m.inverse() * T_w_cam;
                    double inv_dt = 1.0 / eps_t;
                    frame->cam_twist_.head<3>() = T_rel.so3().log() * inv_dt;
                    frame->cam_twist_.tail<3>() = T_rel.translation() * inv_dt;
                } else if (ok_p) {
                    SE3 T_cam_p = T_w_imu_p * T_imu_cam;
                    SE3 T_rel = T_w_cam.inverse() * T_cam_p;
                    double inv_dt = 1.0 / eps_t;
                    frame->cam_twist_.head<3>() = T_rel.so3().log() * inv_dt;
                    frame->cam_twist_.tail<3>() = T_rel.translation() * inv_dt;
                }
            }

            // 找时间最近的扫描作为锚点参考
            int best_scan_idx = static_cast<int>(scan_buf_.size()) - 1;
            double min_dt = 1e9;
            for (int i = 0; i < static_cast<int>(scan_buf_.size()); ++i) {
                double dt = std::abs(scan_buf_[i].timestamp - t_target);
                if (dt < min_dt) {
                    min_dt = dt;
                    best_scan_idx = i;
                }
            }
            const auto& ref_scan = scan_buf_[best_scan_idx];
            if (ref_scan.has_anchor_kf) {
                frame->has_anchor_kf_ = true;
                frame->anchor_kf_id_ = ref_scan.anchor_kf_id;
                frame->T_w_kf_init_ = ref_scan.T_w_kf;
                frame->T_kf_cam_ = ref_scan.T_w_kf.inverse() * T_w_cam;
            }

            SyncJob job;
            job.frame = std::move(frame);
            job.ref_scan_pts = ref_scan.points_world;
            int start_idx = std::max(0, best_scan_idx - opt_.depth_window_scans + 1);
            job.window_scans.reserve(static_cast<size_t>(best_scan_idx - start_idx + 1));
            for (int s = start_idx; s <= best_scan_idx; ++s) {
                if (scan_buf_[s].points_world) {
                    job.window_scans.push_back(scan_buf_[s].points_world);
                }
            }
            jobs.push_back(std::move(job));
            img_buf_.pop_front();
        }
    }

    // 在锁外执行耗时的点云投影与双线性插值着色，避免阻塞高频 IMU/LiDAR 回调
    const int W = opt_.width;
    const int H = opt_.height;
    const float fx = static_cast<float>(opt_.fx);
    const float fy = static_cast<float>(opt_.fy);
    const float cx = static_cast<float>(opt_.cx);
    const float cy = static_cast<float>(opt_.cy);
    const float min_d = static_cast<float>(opt_.min_depth);
    const float max_d = static_cast<float>(opt_.max_depth);
    const int skip = std::max(1, opt_.lidar_skip);
    const bool skip_coloring = opt_.skip_point_coloring;

    for (auto& job : jobs) {
        auto& frame = job.frame;
        const Eigen::Matrix3f R_cw = frame->T_w_cam_.rotationMatrix().transpose().cast<float>();
        const Vec3d& t_wc = frame->T_w_cam_.translation();

        frame->sparse_depth_ = cv::Mat::zeros(H, W, CV_32FC1);

        // 1. 聚合最近 depth_window_scans 帧投影生成稀疏深度图（先在 double 下减相机平移防止大坐标精度损失）
        for (const auto& scan_pts : job.window_scans) {
            for (const auto& pt_w : *scan_pts) {
                Eigen::Vector3f pt_c = R_cw * (pt_w - t_wc).cast<float>();
                const float d = pt_c.z();
                if (d <= min_d || d > max_d) continue;
                const float inv_d = 1.0f / d;
                const int u = static_cast<int>(std::lround(fx * pt_c.x() * inv_d + cx));
                const int v = static_cast<int>(std::lround(fy * pt_c.y() * inv_d + cy));
                if (u < 0 || u >= W || v < 0 || v >= H) continue;
                float& cur_d = frame->sparse_depth_.ptr<float>(v)[u];
                if (cur_d == 0.0f || d < cur_d) {
                    cur_d = d;
                }
            }
        }

        // 2. 对当前最近一帧点云做步长采样并双线性插值着色
        if (!skip_coloring && job.ref_scan_pts) {
            const auto& cur_pts = *job.ref_scan_pts;
            frame->points_world_.reserve(cur_pts.size() / skip + 1);
            frame->colors_rgb_.reserve(cur_pts.size() / skip + 1);
            frame->points_depth_.reserve(cur_pts.size() / skip + 1);

            constexpr double inv_255 = 1.0 / 255.0;
            for (size_t i = 0; i < cur_pts.size(); i += static_cast<size_t>(skip)) {
                const Vec3d& pt_w = cur_pts[i];
                Eigen::Vector3f pt_c = R_cw * (pt_w - t_wc).cast<float>();
                const float d = pt_c.z();
                if (d <= min_d || d > max_d) continue;
                const float inv_d = 1.0f / d;
                const float u = fx * pt_c.x() * inv_d + cx;
                const float v = fy * pt_c.y() * inv_d + cy;
                const int i_u = static_cast<int>(std::lround(u));
                const int i_v = static_cast<int>(std::lround(v));
                if (i_u < 0 || i_u >= W || i_v < 0 || i_v >= H) continue;

                const int u0 = std::clamp(static_cast<int>(std::floor(u)), 0, W - 1);
                const int v0 = std::clamp(static_cast<int>(std::floor(v)), 0, H - 1);
                const int u1 = std::min(u0 + 1, W - 1);
                const int v1 = std::min(v0 + 1, H - 1);
                const double du = std::clamp(static_cast<double>(u - u0), 0.0, 1.0);
                const double dv = std::clamp(static_cast<double>(v - v0), 0.0, 1.0);
                const double w00 = (1.0 - du) * (1.0 - dv) * inv_255;
                const double w10 = du * (1.0 - dv) * inv_255;
                const double w01 = (1.0 - du) * dv * inv_255;
                const double w11 = du * dv * inv_255;

                const cv::Vec3b* row0 = frame->image_bgr_.ptr<cv::Vec3b>(v0);
                const cv::Vec3b* row1 = frame->image_bgr_.ptr<cv::Vec3b>(v1);
                const cv::Vec3b& c00 = row0[u0];
                const cv::Vec3b& c10 = row0[u1];
                const cv::Vec3b& c01 = row1[u0];
                const cv::Vec3b& c11 = row1[u1];

                // BGR -> RGB [0, 1]
                const double r = w00 * c00[2] + w10 * c10[2] + w01 * c01[2] + w11 * c11[2];
                const double g = w00 * c00[1] + w10 * c10[1] + w01 * c01[1] + w11 * c11[1];
                const double b = w00 * c00[0] + w10 * c10[0] + w01 * c01[0] + w11 * c11[0];
                frame->points_world_.emplace_back(pt_w);
                frame->colors_rgb_.emplace_back(r, g, b);
                frame->points_depth_.push_back(d);
            }
        }

        out_frames.push_back(std::move(frame));
    }
}

bool LidarCamSync::MakeExternalFrame(const ImageFrame::Ptr& img,
                                     const std::function<bool(double, SE3&)>& pose_interp_fn,
                                     GSFrame::Ptr& out_frame) {
    if (!initialized_ || !img || img->image_.empty() || !pose_interp_fn) return false;
    if (opt_.image_skip > 1 && (image_count_++ % static_cast<size_t>(opt_.image_skip) != 0)) {
        return false;
    }

    const double t_target = img->timestamp_ + opt_.img_time_offset;
    SE3 T_w_imu;
    if (!pose_interp_fn(t_target, T_w_imu)) {
        return false;
    }

    cv::Mat processed = img->image_;
    if (processed.cols != opt_.width || processed.rows != opt_.height) {
        const int interp = (opt_.width < processed.cols || opt_.height < processed.rows) ? cv::INTER_AREA : cv::INTER_LINEAR;
        cv::resize(processed, processed, cv::Size(opt_.width, opt_.height), 0.0, 0.0, interp);
    }
    if (has_distortion_) {
        cv::Mat undist;
        cv::remap(processed, undist, map1_, map2_, cv::INTER_LINEAR);
        processed = undist;
    } else {
        processed = processed.clone();
    }

    const SE3 T_imu_cam(opt_.R_imu_cam, opt_.t_imu_cam);
    const SE3 T_w_cam = T_w_imu * T_imu_cam;

    auto frame = std::make_shared<GSFrame>();
    frame->timestamp_ = t_target;
    frame->T_w_cam_ = T_w_cam;
    frame->image_bgr_ = std::move(processed);
    frame->has_anchor_kf_ = false;

    // 中心差分估计相机本体瞬时 6D 速度 [omega_c; v_c]（用于离线全局 1-DoF 时间偏移标定）
    const double eps_t = 0.01;
    SE3 T_w_imu_m, T_w_imu_p;
    bool ok_m = pose_interp_fn(t_target - eps_t, T_w_imu_m);
    bool ok_p = pose_interp_fn(t_target + eps_t, T_w_imu_p);
    if (ok_m && ok_p) {
        SE3 T_cam_m = T_w_imu_m * T_imu_cam;
        SE3 T_cam_p = T_w_imu_p * T_imu_cam;
        SE3 T_rel = T_cam_m.inverse() * T_cam_p;
        double inv_dt = 1.0 / (2.0 * eps_t);
        frame->cam_twist_.head<3>() = T_rel.so3().log() * inv_dt;
        frame->cam_twist_.tail<3>() = T_rel.translation() * inv_dt;
    } else if (ok_m) {
        SE3 T_cam_m = T_w_imu_m * T_imu_cam;
        SE3 T_rel = T_cam_m.inverse() * T_w_cam;
        double inv_dt = 1.0 / eps_t;
        frame->cam_twist_.head<3>() = T_rel.so3().log() * inv_dt;
        frame->cam_twist_.tail<3>() = T_rel.translation() * inv_dt;
    } else if (ok_p) {
        SE3 T_cam_p = T_w_imu_p * T_imu_cam;
        SE3 T_rel = T_w_cam.inverse() * T_cam_p;
        double inv_dt = 1.0 / eps_t;
        frame->cam_twist_.head<3>() = T_rel.so3().log() * inv_dt;
        frame->cam_twist_.tail<3>() = T_rel.translation() * inv_dt;
    }

    out_frame = std::move(frame);
    return true;
}

}  // namespace lightning::gs3d
