//
// Native C++/CUDA Differentiable Planar-NDT Texture Atlas Implementation
//

#include "core/gs3d/planar_atlas.h"

#include <glog/logging.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <queue>
#include <random>
#include <unordered_map>

#include <Eigen/Eigenvalues>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "core/gs3d/camera.h"
#include "core/gs3d/loss_utils.h"

namespace lightning::gs3d {

namespace {

struct Vec3iHash {
    size_t operator()(const Eigen::Vector3i& k) const noexcept {
        size_t h = static_cast<size_t>(k.x()) * 73856093u;
        h ^= static_cast<size_t>(k.y()) * 19349663u;
        h ^= static_cast<size_t>(k.z()) * 83492791u;
        return h;
    }
};

inline int roundUp16(int v) { return ((v + 15) / 16) * 16; }

}  // namespace

float PlanarAtlas::TotalAreaM2() const {
    float s = 0.0f;
    for (const auto& p : planes_) s += p.area_m2;
    return s;
}

bool PlanarAtlas::BuildFromNDT(const NDTAnchorMap& ndt_map, const PlanarAtlasOptions& opt,
                               const std::vector<Eigen::Vector3d>& cam_positions) {
    auto t0 = std::chrono::steady_clock::now();
    opt_ = opt;
    planes_.clear();
    valid_ = false;

    const auto& anchors = ndt_map.Anchors();
    std::vector<int> planar_ids;
    planar_ids.reserve(anchors.size());
    std::unordered_map<Eigen::Vector3i, int, Vec3iHash> key_to_local;

    for (size_t i = 0; i < anchors.size(); ++i) {
        const auto& a = anchors[i];
        if (a.type != NDTType::PLANAR || a.num_pts < 6) continue;
        // Require tighter flatness than coarse NDT for textured super-planes
        double s3 = std::sqrt(std::max(a.evals(2), 1e-12));
        if (s3 > 0.05) continue;
        int lid = static_cast<int>(planar_ids.size());
        planar_ids.push_back(static_cast<int>(i));
        key_to_local[a.grid_key] = lid;
    }

    if (planar_ids.empty()) {
        LOG(WARNING) << "[PlanarAtlas] No planar NDT voxels found.";
        return false;
    }

    const int P = static_cast<int>(planar_ids.size());
    std::vector<Eigen::Vector3d> p_n(P);
    std::vector<Eigen::Vector3d> p_mu(P);
    std::vector<int> seed_order(P);
    std::iota(seed_order.begin(), seed_order.end(), 0);
    for (int i = 0; i < P; ++i) {
        const auto& a = anchors[planar_ids[i]];
        Eigen::Vector3d n = a.R.col(2);
        if (n.z() < -0.1 || (std::abs(n.z()) <= 0.1 && n.x() < 0.0)) n = -n;
        p_n[i] = n.normalized();
        p_mu[i] = a.mu;
    }
    std::sort(seed_order.begin(), seed_order.end(), [&](int a, int b) {
        return anchors[planar_ids[a]].num_pts > anchors[planar_ids[b]].num_pts;
    });

    const double cos_th = std::cos(opt_.merge_angle_deg * M_PI / 180.0);
    const double cos_seed_th = std::cos(opt_.merge_angle_deg * 1.5 * M_PI / 180.0);
    std::vector<uint8_t> visited(P, 0);

    for (int seed : seed_order) {
        if (visited[seed]) continue;
        visited[seed] = 1;
        std::queue<int> q;
        q.push(seed);
        std::vector<int> members;
        members.push_back(seed);
        const Eigen::Vector3d& seed_n = p_n[seed];
        const Eigen::Vector3d& seed_mu = p_mu[seed];

        while (!q.empty()) {
            int u = q.front();
            q.pop();
            const Eigen::Vector3i& ku = anchors[planar_ids[u]].grid_key;
            const Eigen::Vector3d& nu = p_n[u];
            const Eigen::Vector3d& muu = p_mu[u];

            for (int dx = -1; dx <= 1; ++dx) {
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dz = -1; dz <= 1; ++dz) {
                        if (dx == 0 && dy == 0 && dz == 0) continue;
                        auto it = key_to_local.find(Eigen::Vector3i(ku.x() + dx, ku.y() + dy, ku.z() + dz));
                        if (it == key_to_local.end()) continue;
                        int v = it->second;
                        if (visited[v]) continue;
                        const Eigen::Vector3d& nv = p_n[v];
                        if (std::abs(nu.dot(nv)) < cos_th || std::abs(seed_n.dot(nv)) < cos_seed_th) continue;
                        Eigen::Vector3d diff = p_mu[v] - muu;
                        if (std::abs(nu.dot(diff)) > opt_.merge_dist_m || std::abs(nv.dot(diff)) > opt_.merge_dist_m)
                            continue;
                        if (std::abs(seed_n.dot(p_mu[v] - seed_mu)) > opt_.merge_dist_m * 1.8) continue;
                        if (opt_.max_plane_span_m > 0.0 && (p_mu[v] - seed_mu).norm() > opt_.max_plane_span_m) continue;
                        visited[v] = 1;
                        q.push(v);
                        members.push_back(v);
                    }
                }
            }
        }

        if (static_cast<int>(members.size()) < opt_.min_voxels) continue;

        // Collect all 5cm global map points belonging to member voxels for exact PCA plane refit
        std::vector<Eigen::Vector3d> mpts;
        size_t est_pts = 0;
        for (int lid : members) {
            const auto& a = anchors[planar_ids[lid]];
            est_pts += !a.map_pts_local.empty() ? a.map_pts_local.size() : a.pts_world.size();
        }
        mpts.reserve(est_pts);
        Eigen::Vector3d sum_p = Eigen::Vector3d::Zero();
        for (int lid : members) {
            const auto& a = anchors[planar_ids[lid]];
            if (!a.map_pts_local.empty()) {
                for (const auto& lp : a.map_pts_local) {
                    Eigen::Vector3d pw = a.mu + lp.cast<double>();
                    mpts.push_back(pw);
                    sum_p += pw;
                }
            } else {
                for (const auto& pw : a.pts_world) {
                    mpts.push_back(pw);
                    sum_p += pw;
                }
            }
        }
        if (mpts.size() < 20) continue;

        Eigen::Vector3d g_mu = sum_p / static_cast<double>(mpts.size());
        Eigen::Matrix3d g_cov = Eigen::Matrix3d::Zero();
        for (const auto& p : mpts) {
            Eigen::Vector3d r = p - g_mu;
            g_cov.noalias() += r * r.transpose();
        }
        g_cov /= static_cast<double>(mpts.size());

        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(g_cov);
        if (eig.info() != Eigen::Success) continue;
        Eigen::Vector3d g_n = eig.eigenvectors().col(0);
        Eigen::Vector3d g_t1 = eig.eigenvectors().col(2);
        if (g_n.z() < -0.1) g_n = -g_n;
        g_n.normalize();
        Eigen::Vector3d g_t2 = g_n.cross(g_t1).normalized();
        g_t1 = g_t2.cross(g_n).normalized();

        double sq_err = 0.0;
        double u_min = 1e9, u_max = -1e9, v_min = 1e9, v_max = -1e9;
        std::vector<double> u_vals(mpts.size()), v_vals(mpts.size());
        for (size_t i = 0; i < mpts.size(); ++i) {
            Eigen::Vector3d r = mpts[i] - g_mu;
            double dn = r.dot(g_n);
            sq_err += dn * dn;
            double u = r.dot(g_t1);
            double v = r.dot(g_t2);
            u_vals[i] = u;
            v_vals[i] = v;
            if (u < u_min) u_min = u;
            if (u > u_max) u_max = u;
            if (v < v_min) v_min = v;
            if (v > v_max) v_max = v;
        }
        double rms = std::sqrt(sq_err / static_cast<double>(mpts.size()));
        if (rms > opt_.max_rms_m) continue;

        bool is_ground = false;
        if (std::abs(g_n.z()) > 0.85) {
            if (!cam_positions.empty()) {
                double best_d2 = std::numeric_limits<double>::max();
                double ref_cam_z = g_mu.z() + 1.0;
                for (const auto& cp : cam_positions) {
                    double dx = cp.x() - g_mu.x();
                    double dy = cp.y() - g_mu.y();
                    double d2 = dx * dx + dy * dy;
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        ref_cam_z = cp.z();
                    }
                }
                // Ground lies below the nearby camera trajectory (adapts to slopes, hills, and elevated plazas)
                is_ground = (g_mu.z() < ref_cam_z + 0.30) && (g_mu.z() > ref_cam_z - 5.0);
            } else {
                is_ground = (g_mu.z() < 0.8);
            }
        }
        std::string kind = is_ground ? "ground" : (std::abs(g_n.z()) < 0.35 ? "wall" : "other");
        if (!opt_.include_walls && kind != "ground") continue;

        const double pad = 0.15;
        u_min -= pad;
        u_max += pad;
        v_min -= pad;
        v_max += pad;
        double span_u = u_max - u_min;
        double span_v = v_max - v_min;
        double eff_ts = std::max({opt_.texel_size, span_u / opt_.max_tex_dim, span_v / opt_.max_tex_dim});
        int W_tex = roundUp16(std::max(16, static_cast<int>(std::ceil(span_u / eff_ts))));
        int H_tex = roundUp16(std::max(16, static_cast<int>(std::ceil(span_v / eff_ts))));
        u_max = u_min + W_tex * eff_ts;
        v_max = v_min + H_tex * eff_ts;

        cv::Mat occ = cv::Mat::zeros(H_tex, W_tex, CV_8UC1);
        for (size_t i = 0; i < mpts.size(); ++i) {
            int iu = std::clamp(static_cast<int>((u_vals[i] - u_min) / eff_ts), 0, W_tex - 1);
            int iv = std::clamp(static_cast<int>((v_vals[i] - v_min) / eff_ts), 0, H_tex - 1);
            occ.at<uint8_t>(iv, iu) = 255;
        }
        int r_dil = std::max(2, static_cast<int>(std::round(0.11 / eff_ts)));
        int r_cls = std::max(3, static_cast<int>(std::round(0.22 / eff_ts)));
        cv::dilate(occ, occ, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r_dil + 1, 2 * r_dil + 1)));
        cv::morphologyEx(occ, occ, cv::MORPH_CLOSE,
                         cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(2 * r_cls + 1, 2 * r_cls + 1)));

        float area_m2 = static_cast<float>(cv::countNonZero(occ)) * static_cast<float>(eff_ts * eff_ts);

        SuperPlane sp;
        sp.kind = kind;
        sp.num_voxels = static_cast<int>(members.size());
        sp.num_pts = static_cast<int>(mpts.size());
        sp.rms_m = static_cast<float>(rms);
        sp.area_m2 = area_m2;
        sp.mu = g_mu.cast<float>();
        sp.t1 = g_t1.cast<float>();
        sp.t2 = g_t2.cast<float>();
        sp.n = g_n.cast<float>();
        sp.u_min = static_cast<float>(u_min);
        sp.u_max = static_cast<float>(u_max);
        sp.v_min = static_cast<float>(v_min);
        sp.v_max = static_cast<float>(v_max);
        sp.texel_size = static_cast<float>(eff_ts);
        sp.W_tex = W_tex;
        sp.H_tex = H_tex;
        sp.occ_mask = std::move(occ);
        planes_.push_back(std::move(sp));
    }

    if (planes_.empty()) {
        LOG(WARNING) << "[PlanarAtlas] 0 flat Super-Planes survived filtering.";
        return false;
    }

    std::sort(planes_.begin(), planes_.end(), [](const SuperPlane& a, const SuperPlane& b) {
        return a.area_m2 > b.area_m2;
    });
    for (size_t i = 0; i < planes_.size(); ++i) planes_[i].id = static_cast<int>(i);

    PackAtlasAndUploadGPU();
    valid_ = true;

    auto t1 = std::chrono::steady_clock::now();
    int n_ground = 0, n_wall = 0;
    for (const auto& p : planes_) {
        if (p.kind == "ground") ++n_ground;
        else if (p.kind == "wall") ++n_wall;
    }
    LOG(INFO) << "[PlanarAtlas] Built " << planes_.size() << " Super-Planes (ground=" << n_ground
              << ", wall=" << n_wall << ", total_area=" << TotalAreaM2() << " m^2), Atlas="
              << W_a_ << "x" << H_a_ << " in " << std::chrono::duration<double>(t1 - t0).count() << "s";
    return true;
}

void PlanarAtlas::PackAtlasAndUploadGPU() {
    const int M = static_cast<int>(planes_.size());
    const int pad = 16;

    std::vector<int> order(M);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return planes_[a].H_tex > planes_[b].H_tex; });

    int max_w = 2048;
    double total_area = 0.0;
    for (const auto& p : planes_) {
        max_w = std::max(max_w, p.W_tex + 2 * pad);
        total_area += static_cast<double>(p.W_tex + 2 * pad) * static_cast<double>(p.H_tex + 2 * pad);
    }

    // Automatic outdoor atlas budget guard: cap single canvas to max_atlas_dim isotropically so huge campuses never OOM
    const double kMaxAtlasCanvasDim = static_cast<double>(std::max(1024, opt_.max_atlas_dim));
    const double est_dim = std::sqrt(total_area * 1.25);
    if (est_dim > kMaxAtlasCanvasDim) {
        const double inv_s = est_dim / kMaxAtlasCanvasDim;
        LOG(INFO) << "[PlanarAtlas] Auto-scaling atlas texel size by " << std::fixed << std::setprecision(2) << inv_s
                  << "x to stay within " << static_cast<int>(kMaxAtlasCanvasDim) << "px canvas budget";
        max_w = 2048;
        total_area = 0.0;
        for (auto& p : planes_) {
            int rw = std::max(1, static_cast<int>(std::round(static_cast<double>(p.W_tex) / inv_s)));
            int rh = std::max(1, static_cast<int>(std::round(static_cast<double>(p.H_tex) / inv_s)));
            int new_w = roundUp16(std::max(16, rw));
            int new_h = roundUp16(std::max(16, rh));
            cv::Mat resized;
            cv::resize(p.occ_mask, resized, cv::Size(rw, rh), 0, 0, cv::INTER_AREA);
            cv::threshold(resized, resized, 1, 255, cv::THRESH_BINARY);
            cv::Mat padded = cv::Mat::zeros(new_h, new_w, CV_8UC1);
            resized.copyTo(padded(cv::Rect(0, 0, rw, rh)));
            p.occ_mask = std::move(padded);
            p.texel_size = static_cast<float>(p.texel_size * inv_s);
            p.W_tex = new_w;
            p.H_tex = new_h;
            p.u_max = p.u_min + p.W_tex * p.texel_size;
            p.v_max = p.v_min + p.H_tex * p.texel_size;
            max_w = std::max(max_w, p.W_tex + 2 * pad);
            total_area += static_cast<double>(p.W_tex + 2 * pad) * static_cast<double>(p.H_tex + 2 * pad);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return planes_[a].H_tex > planes_[b].H_tex; });
    }
    W_a_ = roundUp16(std::max(max_w, static_cast<int>(std::ceil(std::sqrt(total_area * 1.25)))));

    int cur_x = 0, cur_y = 0, shelf_h = 0;
    for (int idx : order) {
        int pw = planes_[idx].W_tex + 2 * pad;
        int ph = planes_[idx].H_tex + 2 * pad;
        if (cur_x + pw > W_a_) {
            cur_x = 0;
            cur_y += shelf_h;
            shelf_h = 0;
        }
        planes_[idx].atlas_x0 = cur_x + pad;
        planes_[idx].atlas_y0 = cur_y + pad;
        cur_x += pw;
        shelf_h = std::max(shelf_h, ph);
    }
    H_a_ = roundUp16(std::max(16, cur_y + shelf_h));

    // Build CPU occupancy canvas & geometry tensors
    atlas_occ_cpu_ = cv::Mat::zeros(H_a_, W_a_, CV_8UC1);
    auto cpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto mu_t = torch::empty({M, 3}, cpu_f32);
    auto t1_t = torch::empty({M, 3}, cpu_f32);
    auto t2_t = torch::empty({M, 3}, cpu_f32);
    auto n_t = torch::empty({M, 3}, cpu_f32);
    auto bounds_t = torch::empty({M, 4}, cpu_f32);
    auto affine_t = torch::empty({M, 4}, cpu_f32);
    auto ts_t = torch::empty({M}, cpu_f32);

    float* mu_p = mu_t.data_ptr<float>();
    float* t1_p = t1_t.data_ptr<float>();
    float* t2_p = t2_t.data_ptr<float>();
    float* n_p = n_t.data_ptr<float>();
    float* b_p = bounds_t.data_ptr<float>();
    float* a_p = affine_t.data_ptr<float>();
    float* ts_p = ts_t.data_ptr<float>();

    for (int i = 0; i < M; ++i) {
        const auto& p = planes_[i];
        p.occ_mask.copyTo(atlas_occ_cpu_(cv::Rect(p.atlas_x0, p.atlas_y0, p.W_tex, p.H_tex)));
        for (int c = 0; c < 3; ++c) {
            mu_p[3 * i + c] = p.mu(c);
            t1_p[3 * i + c] = p.t1(c);
            t2_p[3 * i + c] = p.t2(c);
            n_p[3 * i + c] = p.n(c);
        }
        b_p[4 * i + 0] = p.u_min;
        b_p[4 * i + 1] = p.u_max;
        b_p[4 * i + 2] = p.v_min;
        b_p[4 * i + 3] = p.v_max;
        const float ts = p.texel_size;
        a_p[4 * i + 0] = 2.0f / (ts * static_cast<float>(W_a_));
        a_p[4 * i + 1] = 2.0f * (static_cast<float>(p.atlas_x0) - p.u_min / ts) / static_cast<float>(W_a_) - 1.0f;
        a_p[4 * i + 2] = 2.0f / (ts * static_cast<float>(H_a_));
        a_p[4 * i + 3] = 2.0f * (static_cast<float>(p.atlas_y0) - p.v_min / ts) / static_cast<float>(H_a_) - 1.0f;
        ts_p[i] = ts;
    }

    plane_mu_gpu_ = mu_t.to(torch::kCUDA).contiguous();
    plane_t1_gpu_ = t1_t.to(torch::kCUDA).contiguous();
    plane_t2_gpu_ = t2_t.to(torch::kCUDA).contiguous();
    plane_n_gpu_ = n_t.to(torch::kCUDA).contiguous();
    plane_uv_bounds_gpu_ = bounds_t.to(torch::kCUDA).contiguous();
    plane_uv_affine_gpu_ = affine_t.to(torch::kCUDA).contiguous();
    plane_texel_sizes_gpu_ = ts_t.to(torch::kCUDA).contiguous();
    UploadOccupancyToGPU();

    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    const int H_c = std::max(4, H_a_ / 4);
    const int W_c = std::max(4, W_a_ / 4);
    tex_coarse_ = torch::full({1, 3, H_c, W_c}, 0.45f, gpu_f32).requires_grad_(true);
    tex_fine_ = torch::zeros({1, 3, H_a_, W_a_}, gpu_f32).requires_grad_(true);
    sh1_atlas_ = torch::zeros({1, 9, std::max(4, H_a_ / 16), std::max(4, W_a_ / 16)}, gpu_f32).requires_grad_(true);

    // Build coarse wall mask (1.0 on non-ground walls/other planes, 0.0 on ground planes).
    // Ground planes remain permanently opaque (+4.5 logit => alpha=0.989) for sub-meter road depth;
    // walls have differentiable alpha_logit_ for seamless glass/relief handover to 3DGS.
    cv::Mat wall_mask_full = cv::Mat::zeros(H_a_, W_a_, CV_8UC1);
    for (const auto& p : planes_) {
        if (p.kind != "ground") {
            wall_mask_full(cv::Rect(p.atlas_x0, p.atlas_y0, p.W_tex, p.H_tex)).setTo(255);
        }
    }
    cv::Mat wall_mask_c;
    cv::resize(wall_mask_full, wall_mask_c, cv::Size(W_c, H_c), 0, 0, cv::INTER_AREA);
    cv::Mat wall_mask_cf;
    wall_mask_c.convertTo(wall_mask_cf, CV_32FC1, 1.0f / 255.0f);
    alpha_wall_mask_c_ = (torch::from_blob(wall_mask_cf.data, {1, 1, H_c, W_c},
                                           torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
                              .clone() > 0.25f)
                             .to(torch::kFloat32)
                             .to(torch::kCUDA)
                             .contiguous();
    alpha_logit_ = torch::full({1, 1, H_c, W_c}, 4.5f, gpu_f32).requires_grad_(true);
    atlas_alpha_cpu_ = cv::Mat(H_c, W_c, CV_8UC1, cv::Scalar(255));
    ResetOptimizerState();
}

void PlanarAtlas::SyncAlphaMaskToCPU() {
    if (!valid_ || !alpha_logit_.defined()) return;
    torch::NoGradGuard no_grad;
    auto a_u8 = (torch::sigmoid(alpha_logit_.detach()) * 255.0f)
                    .clamp(0.0f, 255.0f)
                    .to(torch::kUInt8)
                    .squeeze(0)
                    .squeeze(0)
                    .to(torch::kCPU)
                    .contiguous();
    atlas_alpha_cpu_ = cv::Mat(static_cast<int>(a_u8.size(0)), static_cast<int>(a_u8.size(1)), CV_8UC1);
    std::memcpy(atlas_alpha_cpu_.data, a_u8.data_ptr<uint8_t>(),
                static_cast<size_t>(atlas_alpha_cpu_.rows) * atlas_alpha_cpu_.cols);
}

void PlanarAtlas::UploadOccupancyToGPU() {
    auto occ_u8 = torch::from_blob(atlas_occ_cpu_.data, {H_a_, W_a_},
                                   torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU))
                      .clone()
                      .to(torch::kCUDA)
                      .contiguous();
    atlas_occ_u8_gpu_ = occ_u8;
    atlas_occ_f32_gpu_ = (occ_u8 > 0).to(torch::kFloat32).view({1, 1, H_a_, W_a_}).contiguous();
}

bool PlanarAtlas::IsPointOnAtlas(const Eigen::Vector3d& p_world, double thick_m) const {
    if (!valid_) return false;
    const float th = static_cast<float>(thick_m > 0.0 ? thick_m : opt_.cull_thick_m);
    const Eigen::Vector3f pf = p_world.cast<float>();
    const bool check_alpha = (opt_.use_soft_alpha && !atlas_alpha_cpu_.empty() && W_a_ > 0 && H_a_ > 0);
    const uint8_t alpha_u8_th = static_cast<uint8_t>(std::clamp(std::lround(255.0f * opt_.alpha_cull_thresh), 0L, 255L));
    for (const auto& sp : planes_) {
        const Eigen::Vector3f rel = pf - sp.mu;
        if (std::abs(rel.dot(sp.n)) >= th) continue;
        const float u = rel.dot(sp.t1);
        const float v = rel.dot(sp.t2);
        if (u < sp.u_min || u > sp.u_max || v < sp.v_min || v > sp.v_max) continue;
        int iu = static_cast<int>((u - sp.u_min) / sp.texel_size);
        int iv = static_cast<int>((v - sp.v_min) / sp.texel_size);
        if (iu < 0 || iu >= sp.W_tex || iv < 0 || iv >= sp.H_tex) continue;
        if (sp.occ_mask.at<uint8_t>(iv, iu) == 0) continue;
        if (check_alpha && sp.kind != "ground") {
            int ax_c = std::clamp(((sp.atlas_x0 + iu) * atlas_alpha_cpu_.cols) / W_a_, 0, atlas_alpha_cpu_.cols - 1);
            int ay_c = std::clamp(((sp.atlas_y0 + iv) * atlas_alpha_cpu_.rows) / H_a_, 0, atlas_alpha_cpu_.rows - 1);
            if (atlas_alpha_cpu_.at<uint8_t>(ay_c, ax_c) < alpha_u8_th) continue;
        }
        return true;
    }
    return false;
}

PlanarHitResult PlanarAtlas::IntersectRays(const torch::Tensor& R_wc_gpu,
                                           const torch::Tensor& t_wc_gpu,
                                           int W, int H,
                                           float fx, float fy, float cx, float cy) const {
    PlanarHitResult res;
    res.W = W;
    res.H = H;
    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    res.hit_mask = torch::empty({H, W}, gpu_f32);
    res.depth = torch::empty({H, W}, gpu_f32);
    res.uv = torch::empty({1, H, W, 2}, gpu_f32);
    res.dirs_u = torch::empty({1, 3, H, W}, gpu_f32);
    res.mip_fine_w = torch::empty({1, 1, H, W}, gpu_f32);
    res.mip_lod = torch::empty({1, 1, H, W}, gpu_f32);
    res.aniso_duv = torch::empty({1, H, W, 2}, gpu_f32);

    auto R_c = R_wc_gpu.detach().to(torch::kCUDA, torch::kFloat32).contiguous();
    auto t_c = t_wc_gpu.detach().to(torch::kCUDA, torch::kFloat32).contiguous();

    LaunchPlanarIntersectRaysCUDA(
        W, H, fx, fy, cx, cy,
        R_c.data_ptr<float>(), t_c.data_ptr<float>(),
        static_cast<int>(planes_.size()),
        plane_mu_gpu_.data_ptr<float>(),
        plane_t1_gpu_.data_ptr<float>(),
        plane_t2_gpu_.data_ptr<float>(),
        plane_n_gpu_.data_ptr<float>(),
        plane_uv_bounds_gpu_.data_ptr<float>(),
        plane_uv_affine_gpu_.data_ptr<float>(),
        plane_texel_sizes_gpu_.data_ptr<float>(),
        atlas_occ_u8_gpu_.data_ptr<uint8_t>(),
        W_a_, H_a_, opt_.min_depth, opt_.max_depth,
        res.hit_mask.data_ptr<float>(),
        res.depth.data_ptr<float>(),
        res.uv.data_ptr<float>(),
        res.dirs_u.data_ptr<float>(),
        res.mip_fine_w.data_ptr<float>(),
        res.mip_lod.data_ptr<float>(),
        res.aniso_duv.data_ptr<float>());
    return res;
}

torch::Tensor PlanarAtlas::SampleRGB(const PlanarHitResult& hit) const {
    namespace F = torch::nn::functional;
    auto opts = F::GridSampleFuncOptions()
                    .mode(torch::kBilinear)
                    .padding_mode(torch::kBorder)
                    .align_corners(false);

    // P1-3: Fast 4-level Mip + 3-tap grazing-angle anisotropic sampling:
    //   - 3-tap anisotropic filtering on compact 1/4x (tex_coarse_) & 1/8x (avg_pool2(tex_coarse_)) levels (<0.05ms!)
    //   - Single-tap sharp sampling on full-res 1x (tex_fine_) weighted by smooth LOD rolloff (zero blur & zero avg_pool overhead!)
    const bool use_aniso = hit.aniso_duv.defined() && hit.mip_lod.defined();
    torch::Tensor base;
    if (use_aniso) {
        auto uv_3 = torch::cat({hit.uv - hit.aniso_duv, hit.uv, hit.uv + hit.aniso_duv}, 0);  // [3, H, W, 2]
        auto sample_aniso = [&](const torch::Tensor& tex_4d) -> torch::Tensor {
            auto s = F::grid_sample(tex_4d.expand({3, -1, -1, -1}), uv_3, opts);  // [3, C, H, W]
            return 0.25f * s[0] + 0.50f * s[1] + 0.25f * s[2];
        };

        auto lod = hit.mip_lod.squeeze(0);  // [1, H, W] in [0, 3]
        auto w_fine = (1.0f - lod / 1.8f).clamp(0.0f, 1.0f);
        auto w3 = (lod - 2.0f).clamp(0.0f, 1.0f);

        auto c_coarse_2 = sample_aniso(tex_coarse_);  // [3, H, W] (1/4x anisotropic)
        torch::Tensor c_coarse_3 = c_coarse_2;
        if (tex_coarse_.size(2) >= 4 && tex_coarse_.size(3) >= 4) {
            auto tex_mip3 = F::avg_pool2d(tex_coarse_, F::AvgPool2dFuncOptions(2).stride(2));
            c_coarse_3 = sample_aniso(tex_mip3);  // [3, H, W] (1/8x anisotropic)
        }
        auto c_fine_0 = F::grid_sample(tex_fine_, hit.uv, opts).squeeze(0);  // [3, H, W] (1x crisp single-tap)

        // Exact continuous rolloff: lod<=0 -> coarse+fine(1x); lod=1.8..2 -> coarse(1/4x); lod=3 -> coarse(1/8x)
        base = (1.0f - w3) * c_coarse_2 + w3 * c_coarse_3 + w_fine * c_fine_0;
    } else {
        auto c_coarse = F::grid_sample(tex_coarse_, hit.uv, opts);
        auto c_fine = F::grid_sample(tex_fine_, hit.uv, opts);
        base = (c_coarse + hit.mip_fine_w * c_fine).squeeze(0);  // [3, H, W]
    }

    auto sh_c = F::grid_sample(sh1_atlas_, hit.uv, opts);     // [1, 9, H, W]
    auto sh_m = sh_c.squeeze(0).view({3, 3, hit.H, hit.W});   // [3_rgb, 3_dir, H, W]
    auto spec = (sh_m * hit.dirs_u).sum(1);                   // [3, H, W]
    return (base + spec).clamp(0.0f, 1.0f);
}

torch::Tensor PlanarAtlas::SampleAlpha(const PlanarHitResult& hit) const {
    if (!opt_.use_soft_alpha || !alpha_logit_.defined()) {
        return (hit.hit_mask > 0.5f).to(torch::kFloat32);
    }
    namespace F = torch::nn::functional;
    auto opts = F::GridSampleFuncOptions()
                    .mode(torch::kBilinear)
                    .padding_mode(torch::kBorder)
                    .align_corners(false);
    auto logit = F::grid_sample(alpha_logit_, hit.uv, opts).squeeze(0).squeeze(0);  // [H, W]
    return torch::sigmoid(logit) * (hit.hit_mask > 0.5f).to(torch::kFloat32);
}

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> PlanarAtlas::CompositeHybrid(
    const torch::Tensor& c_fg,
    const torch::Tensor& d_fg,
    const torch::Tensor& T_fg,
    const torch::Tensor& c_planar,
    const PlanarHitResult& hit,
    bool early_z_clipped,
    const torch::Tensor& bg_color,
    const torch::Tensor& alpha_plane,
    float alpha_early_z_thresh) {
    // d_fg, T_fg may be [1, H, W] or [H, W]
    auto d_fg_2d = (d_fg.dim() == 3) ? d_fg.squeeze(0) : d_fg;
    auto T_fg_2d = (T_fg.dim() == 3) ? T_fg.squeeze(0) : T_fg;
    auto hit_2d = (hit.hit_mask > 0.5f);
    auto hit_bool = hit_2d.unsqueeze(0);

    const bool has_soft_alpha = alpha_plane.defined() && alpha_plane.numel() == d_fg_2d.numel();
    auto alpha_p = has_soft_alpha
                       ? ((alpha_plane.dim() == 3) ? alpha_plane.squeeze(0) : alpha_plane)
                       : hit_2d.to(torch::kFloat32);

    if (early_z_clipped) {
        // Regime 1 (opaque_cut): pixels where CUDA Early-Z terminated at hit.depth + eps.
        //   c_fg = C_fg_strict + T_fg * bg_color, d_fg = D_fg_raw / (1 - T_fg).
        //   Exact opaque front-to-back compositing:
        //     C_hyb = C_fg_strict + T_fg * C_planar,  D_hyb = (1 - T_fg) * d_fg + T_fg * d_plane,  T_hyb = 0.
        torch::Tensor c_fg_strict = c_fg;
        if (bg_color.defined() && bg_color.numel() == 3) {
            auto bg_311 = bg_color.to(c_fg.device(), c_fg.dtype()).view({3, 1, 1});
            c_fg_strict = c_fg - T_fg_2d.unsqueeze(0) * bg_311;
        }
        auto c_on_opaque = c_fg_strict + T_fg_2d.unsqueeze(0) * c_planar;
        // P1-2: During inference/eval (!GradMode), use exact Hybrid Median Depth (T=0.5):
        //   if foreground already crossed T=0.5 (T_fg < 0.5), surface is foreground median d_fg_2d;
        //   otherwise transmittance crosses 0.5 right at the opaque plane -> exact hit.depth!
        auto d_on_opaque = torch::GradMode::is_enabled()
                               ? ((1.0f - T_fg_2d) * d_fg_2d + T_fg_2d * hit.depth)
                               : torch::where(T_fg_2d < 0.5f, d_fg_2d, hit.depth);
        auto T_on_opaque = torch::zeros_like(T_fg_2d);

        if (!has_soft_alpha) {
            auto c_hyb = torch::where(hit_bool, c_on_opaque, c_fg).clamp(0.0f, 1.0f);
            auto d_hyb = torch::where(hit_2d, d_on_opaque, d_fg_2d).unsqueeze(0);
            auto T_hyb = torch::where(hit_2d, T_on_opaque, T_fg_2d);
            return {c_hyb, d_hyb, T_hyb};
        }

        // Regime 2 (soft wall pixels with alpha_p < alpha_early_z_thresh):
        //   CUDA Early-Z did NOT clip these pixels, so c_fg / d_fg / T_fg contain full 3DGS (foreground + behind-plane).
        //   Foreground splats in front of the plane occlude the plane via w_fg; remaining transmittance T_to_plane
        //   blends the plane with behind-plane 3DGS using differentiable alpha_p!
        auto opaque_cut = hit_2d & (alpha_p.detach() >= alpha_early_z_thresh);
        auto d_fg_det = d_fg_2d.detach();
        auto has_fg = (d_fg_det > 0.05f).to(torch::kFloat32);
        auto w_fg = has_fg * torch::sigmoid((hit.depth + 0.05f - d_fg_det) / 0.025f);
        auto T_to_plane = 1.0f - w_fg * (1.0f - T_fg_2d);
        auto w_plane = (T_to_plane * alpha_p).clamp(0.0f, 1.0f);

        auto c_on_soft = (1.0f - w_plane).unsqueeze(0) * c_fg + w_plane.unsqueeze(0) * c_planar;
        auto d_on_soft = torch::GradMode::is_enabled()
                             ? ((1.0f - w_plane) * d_fg_2d + w_plane * hit.depth)
                             : torch::where((T_to_plane >= 0.5f) & (T_to_plane * (1.0f - alpha_p) < 0.5f),
                                            hit.depth, d_fg_2d);
        auto T_on_soft = T_fg_2d * (1.0f - alpha_p);

        auto on_plane_c = torch::where(opaque_cut.unsqueeze(0), c_on_opaque, c_on_soft);
        auto on_plane_d = torch::where(opaque_cut, d_on_opaque, d_on_soft);
        auto on_plane_T = torch::where(opaque_cut, T_on_opaque, T_on_soft);

        auto c_hyb = torch::where(hit_bool, on_plane_c, c_fg).clamp(0.0f, 1.0f);
        auto d_hyb = torch::where(hit_2d, on_plane_d, d_fg_2d).unsqueeze(0);
        auto T_hyb = torch::where(hit_2d, on_plane_T, T_fg_2d);
        return {c_hyb, d_hyb, T_hyb};
    }

    auto d_fg_det = d_fg_2d.detach();
    auto has_fg = (d_fg_det > 0.05f).to(torch::kFloat32);
    auto w_fg = has_fg * torch::sigmoid((hit.depth + 0.08f - d_fg_det) / 0.025f);
    auto T_eff = 1.0f - w_fg * (1.0f - T_fg_2d);
    auto w_plane = (T_eff * alpha_p).clamp(0.0f, 1.0f);

    auto on_plane = (1.0f - w_plane).unsqueeze(0) * c_fg + w_plane.unsqueeze(0) * c_planar;
    auto c_hyb = torch::where(hit_bool, on_plane, c_fg).clamp(0.0f, 1.0f);

    auto d_on_plane = (1.0f - w_plane) * d_fg_2d + w_plane * hit.depth;
    auto d_hyb = torch::where(hit_2d, d_on_plane, d_fg_2d).unsqueeze(0);
    auto T_hyb = torch::where(hit_2d, T_fg_2d * (1.0f - alpha_p), T_fg_2d);
    return {c_hyb, d_hyb, T_hyb};
}

torch::Tensor PlanarAtlas::TvLoss() const {
    auto m = atlas_occ_f32_gpu_;
    auto dx = (tex_fine_.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(),
                                torch::indexing::Slice(1, torch::indexing::None)}) -
               tex_fine_.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(),
                                torch::indexing::Slice(0, -1)}))
                  .pow(2) *
              (m.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(),
                        torch::indexing::Slice(1, torch::indexing::None)}) *
               m.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(),
                        torch::indexing::Slice(0, -1)}));
    auto dy = (tex_fine_.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                torch::indexing::Slice(1, torch::indexing::None), torch::indexing::Slice()}) -
               tex_fine_.index({torch::indexing::Slice(), torch::indexing::Slice(),
                                torch::indexing::Slice(0, -1), torch::indexing::Slice()}))
                  .pow(2) *
              (m.index({torch::indexing::Slice(), torch::indexing::Slice(),
                        torch::indexing::Slice(1, torch::indexing::None), torch::indexing::Slice()}) *
               m.index({torch::indexing::Slice(), torch::indexing::Slice(),
                        torch::indexing::Slice(0, -1), torch::indexing::Slice()}));
    auto denom = m.sum().clamp_min(1.0f) * 3.0f;
    return (dx.sum() + dy.sum()) / denom + 0.25f * sh1_atlas_.pow(2).mean();
}

void PlanarAtlas::ClampParams() {
    if (!valid_) return;
    torch::NoGradGuard no_grad;
    tex_coarse_.clamp_(0.0f, 1.0f);
    tex_fine_.clamp_(-0.55f, 0.55f);
    sh1_atlas_.clamp_(-0.12f, 0.12f);
    if (alpha_logit_.defined()) {
        alpha_logit_.clamp_(-4.5f, 4.5f);
        if (alpha_wall_mask_c_.defined()) {
            alpha_logit_.copy_(torch::where(alpha_wall_mask_c_ > 0.5f, alpha_logit_,
                                            torch::full_like(alpha_logit_, 4.5f)));
        }
    }
}

void PlanarAtlas::ResetOptimizerState() {
    torch::NoGradGuard no_grad;
    auto init_state = [](const torch::Tensor& p, MaskedAdamState& st) {
        if (!p.defined()) return;
        st.m = torch::zeros_like(p);
        st.v = torch::zeros_like(p);
        st.step = torch::zeros({1, 1, p.size(2), p.size(3)}, p.options());
    };
    init_state(tex_coarse_, opt_coarse_);
    init_state(tex_fine_, opt_fine_);
    init_state(sh1_atlas_, opt_sh1_);
    init_state(alpha_logit_, opt_alpha_);
}

void PlanarAtlas::StepMaskedAdam(double lr_mult, bool update_sh1) {
    if (!valid_) return;
    torch::NoGradGuard no_grad;

    constexpr float kBeta1 = 0.9f;
    constexpr float kBeta2 = 0.999f;
    constexpr float kEps = 1e-5f;

    auto step_one = [](torch::Tensor& param, MaskedAdamState& st, float lr) -> torch::Tensor {
        if (!param.defined() || !param.grad().defined() || lr <= 0.0f) return torch::Tensor();
        auto g = param.grad();
        // Couple RGB/SH channels per texel: only update texels actually observed in the current view/batch
        auto active = (g.abs().sum(1, /*keepdim=*/true) > 1e-12f);
        if (!active.any().item<bool>()) {
            param.mutable_grad().zero_();
            return torch::Tensor();
        }
        auto af = active.to(param.dtype());
        st.step.add_(af);
        st.m.mul_(1.0f - (1.0f - kBeta1) * af).add_(g * ((1.0f - kBeta1) * af));
        st.v.mul_(1.0f - (1.0f - kBeta2) * af).add_(g * g * ((1.0f - kBeta2) * af));
        auto s_clamped = st.step.clamp_min(1.0f);
        auto bc1 = 1.0f - torch::pow(kBeta1, s_clamped);
        auto bc2 = 1.0f - torch::pow(kBeta2, s_clamped);
        auto m_hat = st.m / bc1;
        auto v_hat = st.v / bc2;
        param.sub_(lr * af * m_hat / (v_hat.sqrt() + kEps));
        param.mutable_grad().zero_();
        return af;
    };

    const float lr_c = static_cast<float>(opt_.atlas_lr * lr_mult);
    const float lr_f = static_cast<float>(opt_.atlas_lr * 0.80 * lr_mult);
    const float lr_s = static_cast<float>(opt_.atlas_lr * 0.20 * lr_mult);
    const float lr_a = static_cast<float>(opt_.alpha_lr * lr_mult);

    step_one(tex_coarse_, opt_coarse_, lr_c);
    auto af_fine = step_one(tex_fine_, opt_fine_, lr_f);
    torch::Tensor af_sh1;
    if (update_sh1) {
        af_sh1 = step_one(sh1_atlas_, opt_sh1_, lr_s);
    } else if (sh1_atlas_.defined() && sh1_atlas_.grad().defined()) {
        sh1_atlas_.mutable_grad().zero_();
    }

    torch::Tensor af_alpha;
    if (opt_.use_soft_alpha && update_sh1 && alpha_logit_.defined() && alpha_logit_.grad().defined()) {
        if (alpha_wall_mask_c_.defined()) {
            alpha_logit_.mutable_grad().mul_(alpha_wall_mask_c_);
        }
        af_alpha = step_one(alpha_logit_, opt_alpha_, lr_a);
    } else if (alpha_logit_.defined() && alpha_logit_.grad().defined()) {
        alpha_logit_.mutable_grad().zero_();
    }

    // Visibility-masked proximal Laplacian smoothing & gentle L2 shrinkage:
    // ONLY applied to texels actively observed in this step (af_fine / af_sh1 / af_alpha) so unobserved
    // regions NEVER blur or decay over thousands of steps while active texels remain artifact-free!
    if (opt_.tv_weight > 0.0 && af_fine.defined() && tex_fine_.defined() && atlas_occ_f32_gpu_.defined()) {
        namespace F = torch::nn::functional;
        const float alpha_lap = std::clamp(static_cast<float>(opt_.tv_weight * 0.35), 0.0f, 0.006f);
        auto active_occ = af_fine * atlas_occ_f32_gpu_;
        auto pad = F::pad(tex_fine_, F::PadFuncOptions({1, 1, 1, 1}).mode(torch::kReplicate));
        auto lap = 0.25f * (pad.slice(2, 0, -2).slice(3, 1, -1) + pad.slice(2, 2).slice(3, 1, -1) +
                            pad.slice(2, 1, -1).slice(3, 0, -2) + pad.slice(2, 1, -1).slice(3, 2)) -
                   tex_fine_;
        tex_fine_.add_(alpha_lap * lap * active_occ);
        tex_fine_.mul_(1.0f - 0.0006f * af_fine);
    }
    if (af_sh1.defined() && sh1_atlas_.defined()) {
        sh1_atlas_.mul_(1.0f - 0.003f * af_sh1);
    }
    if (af_alpha.defined() && alpha_logit_.defined() && alpha_wall_mask_c_.defined()) {
        namespace F = torch::nn::functional;
        auto active_wall = af_alpha * alpha_wall_mask_c_;
        auto pad = F::pad(alpha_logit_, F::PadFuncOptions({1, 1, 1, 1}).mode(torch::kReplicate));
        auto lap = 0.25f * (pad.slice(2, 0, -2).slice(3, 1, -1) + pad.slice(2, 2).slice(3, 1, -1) +
                            pad.slice(2, 1, -1).slice(3, 0, -2) + pad.slice(2, 1, -1).slice(3, 2)) -
                   alpha_logit_;
        alpha_logit_.add_(0.015f * lap * active_wall);
    }

    ClampParams();
}

std::shared_ptr<torch::optim::Adam> PlanarAtlas::CreateOptimizer(double lr_scale) {
    std::vector<torch::optim::OptimizerParamGroup> groups;
    groups.emplace_back(std::vector<torch::Tensor>{tex_coarse_},
                        std::make_unique<torch::optim::AdamOptions>(opt_.atlas_lr * lr_scale));
    groups.emplace_back(std::vector<torch::Tensor>{tex_fine_},
                        std::make_unique<torch::optim::AdamOptions>(opt_.atlas_lr * 0.65 * lr_scale));
    groups.emplace_back(std::vector<torch::Tensor>{sh1_atlas_},
                        std::make_unique<torch::optim::AdamOptions>(opt_.atlas_lr * 0.25 * lr_scale));
    return std::make_shared<torch::optim::Adam>(groups, torch::optim::AdamOptions(opt_.atlas_lr * lr_scale));
}

void PlanarAtlas::UpdateOptimizerLR(const std::shared_ptr<torch::optim::Adam>& opt, double lr_mult) const {
    if (!opt || opt->param_groups().size() < 3) return;
    static_cast<torch::optim::AdamOptions&>(opt->param_groups()[0].options()).lr(opt_.atlas_lr * lr_mult);
    static_cast<torch::optim::AdamOptions&>(opt->param_groups()[1].options()).lr(opt_.atlas_lr * 0.65 * lr_mult);
    static_cast<torch::optim::AdamOptions&>(opt->param_groups()[2].options()).lr(opt_.atlas_lr * 0.25 * lr_mult);
}

void PlanarAtlas::WarmStartAndAutoPunch(const std::vector<std::shared_ptr<Camera>>& train_cams) {
    if (!valid_ || train_cams.empty()) return;
    auto t0 = std::chrono::steady_clock::now();
    const int n_cams = static_cast<int>(train_cams.size());
    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);

    // Estimate per-camera GPU cache footprint (~15 MB/cam at 640x512).
    // On large scenes / 8-12GB GPUs, stream IntersectRays (~0.15ms CUDA kernel) on the fly to stay O(1) VRAM.
    size_t est_cache_bytes = 0;
    for (int i = 0; i < n_cams; ++i) {
        const size_t npix = static_cast<size_t>(train_cams[i]->image_width_) * train_cams[i]->image_height_;
        est_cache_bytes += npix * 12 * sizeof(float);  // hit(8) + unocc(1) + rgb(3)
    }
    const bool cache_on_gpu = (est_cache_bytes <= (1536ULL * 1024ULL * 1024ULL));
    if (!cache_on_gpu) {
        LOG(INFO) << "[PlanarAtlas] Streaming WarmStartAndAutoPunch on the fly (n_cams=" << n_cams
                  << ", est_cache=" << (est_cache_bytes / (1024 * 1024)) << " MiB > 1536 MiB limit)";
    }

    auto compute_cam_view = [&](int i, PlanarHitResult& out_hit, torch::Tensor& out_unocc, torch::Tensor& out_gt) {
        const auto& cam = train_cams[i];
        Eigen::Matrix3f R_wc = cam->R_cw_.transpose().cast<float>();
        Eigen::Vector3f t_wc = (-R_wc * cam->t_cw_.cast<float>());
        Eigen::Matrix<float, 3, 3, Eigen::RowMajor> R_row = R_wc;
        auto R_gpu = torch::from_blob(R_row.data(), {3, 3}, torch::kFloat32).to(torch::kCUDA);
        auto t_gpu = torch::from_blob(t_wc.data(), {3}, torch::kFloat32).to(torch::kCUDA);

        out_hit = IntersectRays(R_gpu, t_gpu, cam->image_width_, cam->image_height_,
                                static_cast<float>(cam->fx_), static_cast<float>(cam->fy_),
                                static_cast<float>(cam->cx_), static_cast<float>(cam->cy_));
        out_gt = cam->original_image_.to(torch::kCUDA, /*non_blocking=*/true).clamp(0.0f, 1.0f);

        auto hit_b = out_hit.hit_mask > 0.5f;
        if (cam->original_depth_.defined() && cam->original_depth_.numel() == cam->image_width_ * cam->image_height_) {
            auto gt_d = cam->original_depth_.to(torch::kCUDA, /*non_blocking=*/true)
                            .view({cam->image_height_, cam->image_width_});
            auto not_fg_occ = (gt_d <= 0.1f) | (gt_d >= out_hit.depth - 0.35f);
            hit_b = hit_b & not_fg_occ;
        }
        if (cam->sky_mask_.defined() && cam->sky_mask_.numel() == cam->image_width_ * cam->image_height_) {
            auto sky_m = cam->sky_mask_.to(torch::kCUDA, /*non_blocking=*/true)
                             .view({cam->image_height_, cam->image_width_});
            hit_b = hit_b & (sky_m < 0.5f);
        }
        if (cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() == cam->image_width_ * cam->image_height_) {
            auto dyn_m = cam->dynamic_mask_.to(torch::kCUDA, /*non_blocking=*/true)
                             .view({cam->image_height_, cam->image_width_});
            hit_b = hit_b & (dyn_m < 0.5f);
        }
        out_unocc = hit_b.to(torch::kFloat32);
    };

    // 1. Precompute ray-plane hits & multi-view weighted back-projection initialization of tex_coarse
    std::vector<PlanarHitResult> hits;
    std::vector<torch::Tensor> unocc_masks;
    std::vector<torch::Tensor> gt_imgs_gpu;
    if (cache_on_gpu) {
        hits.resize(n_cams);
        unocc_masks.resize(n_cams);
        gt_imgs_gpu.resize(n_cams);
    }

    {
        torch::NoGradGuard no_grad;
        auto init_sum = torch::zeros({3, static_cast<int64_t>(H_a_) * W_a_}, gpu_f32);
        auto init_w = torch::zeros({1, static_cast<int64_t>(H_a_) * W_a_}, gpu_f32);

        for (int i = 0; i < n_cams; ++i) {
            PlanarHitResult hit_loc;
            torch::Tensor unocc_loc, gt_loc;
            compute_cam_view(i, hit_loc, unocc_loc, gt_loc);

            auto idx = torch::nonzero((unocc_loc > 0.5f).view({-1})).squeeze(1);
            if (idx.numel() > 0) {
                auto uv_h = hit_loc.uv.view({-1, 2}).index_select(0, idx);
                auto ax = (((uv_h.select(1, 0) + 1.0f) * 0.5f * static_cast<float>(W_a_)).to(torch::kInt64))
                              .clamp(0, W_a_ - 1);
                auto ay = (((uv_h.select(1, 1) + 1.0f) * 0.5f * static_cast<float>(H_a_)).to(torch::kInt64))
                              .clamp(0, H_a_ - 1);
                auto flat_t = ay * W_a_ + ax;
                auto dep_h = hit_loc.depth.view({-1}).index_select(0, idx).clamp_min(1.0f);
                auto mw_h = hit_loc.mip_fine_w.view({-1}).index_select(0, idx).clamp_min(0.1f);
                auto w_p = (mw_h / dep_h).unsqueeze(0);
                auto gt_pix = gt_loc.view({3, -1}).index_select(1, idx);
                init_sum.index_add_(1, flat_t, gt_pix * w_p);
                init_w.index_add_(1, flat_t, w_p);
            }

            if (cache_on_gpu) {
                hits[i] = std::move(hit_loc);
                unocc_masks[i] = std::move(unocc_loc);
                gt_imgs_gpu[i] = std::move(gt_loc);
            }
        }

        // Downsample weighted sum and weight separately so unobserved 0.45 padding never bleeds into observed borders
        auto sum_2d = init_sum.view({1, 3, H_a_, W_a_});
        auto w_2d = init_w.view({1, 1, H_a_, W_a_});
        auto coarse_size = std::vector<int64_t>{tex_coarse_.size(2), tex_coarse_.size(3)};
        auto sum_c = torch::nn::functional::interpolate(
            sum_2d, torch::nn::functional::InterpolateFuncOptions().size(coarse_size).mode(torch::kArea));
        auto w_c = torch::nn::functional::interpolate(
            w_2d, torch::nn::functional::InterpolateFuncOptions().size(coarse_size).mode(torch::kArea));
        auto coarse_init = torch::where(w_c > 1e-5f, sum_c / w_c.clamp_min(1e-5f),
                                        torch::full_like(sum_c, 0.45f));
        tex_coarse_.copy_(coarse_init.clamp(0.0f, 1.0f));

        // Also initialize full-resolution tex_fine_ directly from multi-view back-projection residual!
        auto up_c_init = torch::nn::functional::interpolate(
            tex_coarse_, torch::nn::functional::InterpolateFuncOptions()
                             .size(std::vector<int64_t>{H_a_, W_a_})
                             .mode(torch::kBilinear)
                             .align_corners(false));
        auto fine_full = sum_2d / w_2d.clamp_min(1e-5f);
        auto fine_init = torch::where(w_2d > 1e-4f, (fine_full - up_c_init).clamp(-0.45f, 0.45f),
                                      torch::zeros_like(fine_full));
        tex_fine_.copy_(fine_init);
    }

    // 2. Fast Stage-1 warm-start optimization on unoccluded planar pixels (visibility-masked Adam, SH-1 frozen at 0)
    ResetOptimizerState();
    std::vector<int> order(n_cams);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(42);

    for (int ep = 0; ep < opt_.warm_epochs; ++ep) {
        std::shuffle(order.begin(), order.end(), rng);
        for (int ci : order) {
            PlanarHitResult hit_loc;
            torch::Tensor mask_loc, gt_loc;
            const PlanarHitResult* hit_ptr = nullptr;
            const torch::Tensor* mask_ptr = nullptr;
            const torch::Tensor* gt_ptr = nullptr;
            if (cache_on_gpu) {
                hit_ptr = &hits[ci];
                mask_ptr = &unocc_masks[ci];
                gt_ptr = &gt_imgs_gpu[ci];
            } else {
                torch::NoGradGuard ng;
                compute_cam_view(ci, hit_loc, mask_loc, gt_loc);
                hit_ptr = &hit_loc;
                mask_ptr = &mask_loc;
                gt_ptr = &gt_loc;
            }
            auto denom = mask_ptr->sum();
            if (denom.item<float>() < 100.0f) continue;
            auto c_pl = SampleRGB(*hit_ptr);
            auto l1_p = (torch::abs(c_pl - *gt_ptr) * mask_ptr->unsqueeze(0)).sum() / (denom * 3.0f);
            l1_p.backward();
            StepMaskedAdam(1.0, /*update_sh1=*/false);
        }
    }
    ResetOptimizerState();

    // 3. Multi-view residual analysis on walls -> Soft alpha_logit_ init (P1-1) + tight hard punch for extreme glass
    double punched_pct = 0.0;
    double soft_wall_pct = 0.0;
    bool has_walls = false;
    for (const auto& p : planes_) {
        if (p.kind != "ground") {
            has_walls = true;
            break;
        }
    }

    if ((opt_.auto_glass_punch || opt_.use_soft_alpha) && has_walls) {
        torch::NoGradGuard no_grad;
        auto err_sum = torch::zeros({static_cast<int64_t>(H_a_) * W_a_}, gpu_f32);
        auto err_cnt = torch::zeros({static_cast<int64_t>(H_a_) * W_a_}, gpu_f32);

        for (int i = 0; i < n_cams; ++i) {
            PlanarHitResult hit_loc;
            torch::Tensor mask_loc, gt_loc;
            const PlanarHitResult* hit_ptr = nullptr;
            const torch::Tensor* mask_ptr = nullptr;
            const torch::Tensor* gt_ptr = nullptr;
            if (cache_on_gpu) {
                hit_ptr = &hits[i];
                mask_ptr = &unocc_masks[i];
                gt_ptr = &gt_imgs_gpu[i];
            } else {
                compute_cam_view(i, hit_loc, mask_loc, gt_loc);
                hit_ptr = &hit_loc;
                mask_ptr = &mask_loc;
                gt_ptr = &gt_loc;
            }
            auto mask_b = *mask_ptr > 0.5f;
            auto idx = torch::nonzero(mask_b.view({-1})).squeeze(1);
            if (idx.numel() == 0) continue;
            auto c_pl = SampleRGB(*hit_ptr);
            auto pix_l1 = torch::abs(c_pl - *gt_ptr).mean(0).view({-1}).index_select(0, idx);
            auto uv_h = hit_ptr->uv.view({-1, 2}).index_select(0, idx);
            auto ax = (((uv_h.select(1, 0) + 1.0f) * 0.5f * static_cast<float>(W_a_)).to(torch::kInt64))
                          .clamp(0, W_a_ - 1);
            auto ay = (((uv_h.select(1, 1) + 1.0f) * 0.5f * static_cast<float>(H_a_)).to(torch::kInt64))
                          .clamp(0, H_a_ - 1);
            auto flat_t = ay * W_a_ + ax;
            err_sum.index_add_(0, flat_t, pix_l1);
            err_cnt.index_add_(0, flat_t, torch::ones_like(pix_l1));
        }

        auto err_cpu = (err_sum / err_cnt.clamp_min(1.0f)).view({H_a_, W_a_}).to(torch::kCPU).contiguous();
        auto cnt_cpu = err_cnt.view({H_a_, W_a_}).to(torch::kCPU).contiguous();
        cv::Mat err_mat(H_a_, W_a_, CV_32FC1, err_cpu.data_ptr<float>());
        cv::Mat cnt_mat(H_a_, W_a_, CV_32FC1, cnt_cpu.data_ptr<float>());

        cv::Mat obs;
        cv::compare(cnt_mat, 2.0f, obs, cv::CMP_GE);
        cv::Mat obs_f;
        obs.convertTo(obs_f, CV_32FC1, 1.0 / 255.0);

        // Use sharper sigma=5.0 (was 12.0) so glass/recessed regions are localized without chewing clean signage
        cv::Mat num_blur, den_blur;
        cv::GaussianBlur(err_mat.mul(obs_f), num_blur, cv::Size(0, 0), 5.0);
        cv::GaussianBlur(obs_f, den_blur, cv::Size(0, 0), 5.0);

        cv::Mat wall_mask = cv::Mat::zeros(H_a_, W_a_, CV_8UC1);
        for (const auto& p : planes_) {
            if (p.kind != "ground") {
                wall_mask(cv::Rect(p.atlas_x0, p.atlas_y0, p.W_tex, p.H_tex)).setTo(255);
            }
        }

        // P1-1: Initialize differentiable alpha_logit_ [1, 1, H_c, W_c] on walls from multi-view residual:
        //   - Clean flat walls (err <= 0.032): logit = +3.2 (alpha=0.961 >= 0.92 -> immediate Early-Z + no redundant 3DGS)
        //   - Moderate/specular/relief walls (0.032 < err < 1.25*thresh): linear logit [+1.6 .. -1.8] (alpha in [0.14, 0.83] < 0.85
        //     -> keeps initial 3DGS + enables continuous differentiable competition between plane & 3DGS!)
        //   - Extreme glass/parallax (err >= 1.25*thresh): logit = -3.5 (alpha=0.029) + tight hard punch
        if (opt_.use_soft_alpha && alpha_logit_.defined()) {
            const int H_c = static_cast<int>(alpha_logit_.size(2));
            const int W_c = static_cast<int>(alpha_logit_.size(3));
            cv::Mat err_smooth = cv::Mat::zeros(H_a_, W_a_, CV_32FC1);
            cv::Mat valid_obs = cv::Mat::zeros(H_a_, W_a_, CV_32FC1);
            for (int y = 0; y < H_a_; ++y) {
                const uint8_t* occ_r = atlas_occ_cpu_.ptr<uint8_t>(y);
                const uint8_t* wm_r = wall_mask.ptr<uint8_t>(y);
                const float* num_r = num_blur.ptr<float>(y);
                const float* den_r = den_blur.ptr<float>(y);
                float* es_r = err_smooth.ptr<float>(y);
                float* vo_r = valid_obs.ptr<float>(y);
                for (int x = 0; x < W_a_; ++x) {
                    if (occ_r[x] > 0 && wm_r[x] > 0 && den_r[x] > 0.08f) {
                        es_r[x] = num_r[x] / den_r[x];
                        vo_r[x] = 1.0f;
                    }
                }
            }
            cv::Mat es_c, vo_c, wm_c;
            cv::resize(err_smooth.mul(valid_obs), es_c, cv::Size(W_c, H_c), 0, 0, cv::INTER_AREA);
            cv::resize(valid_obs, vo_c, cv::Size(W_c, H_c), 0, 0, cv::INTER_AREA);
            cv::resize(wall_mask, wm_c, cv::Size(W_c, H_c), 0, 0, cv::INTER_AREA);

            cv::Mat logit_c(H_c, W_c, CV_32FC1, cv::Scalar(4.5f));
            const float e_lo = 0.032f;
            const float e_hi = std::max(0.055f, opt_.glass_l1_thresh * 1.25f);
            int wall_c_cnt = 0;
            int soft_c_cnt = 0;
            for (int y = 0; y < H_c; ++y) {
                const float* es_r = es_c.ptr<float>(y);
                const float* vo_r = vo_c.ptr<float>(y);
                const uint8_t* wm_r = wm_c.ptr<uint8_t>(y);
                float* lg_r = logit_c.ptr<float>(y);
                for (int x = 0; x < W_c; ++x) {
                    if (wm_r[x] < 64) {
                        lg_r[x] = 4.5f;  // Ground remains permanently opaque
                        continue;
                    }
                    ++wall_c_cnt;
                    if (vo_r[x] < 0.08f) {
                        lg_r[x] = 3.2f;  // Unobserved wall defaults to clean opaque
                        continue;
                    }
                    const float e = es_r[x] / vo_r[x];
                    if (e <= e_lo) {
                        lg_r[x] = 3.2f;  // alpha = 0.961
                    } else if (e >= e_hi) {
                        lg_r[x] = -3.5f;  // alpha = 0.029
                        ++soft_c_cnt;
                    } else {
                        const float t = (e - e_lo) / (e_hi - e_lo);
                        lg_r[x] = 1.6f * (1.0f - t) + (-1.8f) * t;  // alpha in [0.14, 0.83] < 0.85
                        ++soft_c_cnt;
                    }
                }
            }
            soft_wall_pct = 100.0 * static_cast<double>(soft_c_cnt) / std::max(1, wall_c_cnt);
            auto lg_gpu = torch::from_blob(logit_c.data, {1, 1, H_c, W_c},
                                           torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU))
                              .clone()
                              .to(torch::kCUDA);
            alpha_logit_.copy_(lg_gpu);
            SyncAlphaMaskToCPU();
        }

        if (opt_.auto_glass_punch) {
            const float hard_punch_th = opt_.use_soft_alpha ? (opt_.glass_l1_thresh * 1.30f) : opt_.glass_l1_thresh;
            cv::Mat high_err = cv::Mat::zeros(H_a_, W_a_, CV_8UC1);
            for (int y = 0; y < H_a_; ++y) {
                const uint8_t* occ_r = atlas_occ_cpu_.ptr<uint8_t>(y);
                const uint8_t* wm_r = wall_mask.ptr<uint8_t>(y);
                const float* num_r = num_blur.ptr<float>(y);
                const float* den_r = den_blur.ptr<float>(y);
                uint8_t* out_r = high_err.ptr<uint8_t>(y);
                for (int x = 0; x < W_a_; ++x) {
                    if (occ_r[x] > 0 && wm_r[x] > 0 && den_r[x] > 0.08f) {
                        if ((num_r[x] / den_r[x]) > hard_punch_th) {
                            out_r[x] = 255;
                        }
                    }
                }
            }
            cv::morphologyEx(high_err, high_err, cv::MORPH_OPEN,
                             cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(7, 7)));
            cv::dilate(high_err, high_err, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(11, 11)));

            int orig_valid = cv::countNonZero(atlas_occ_cpu_);
            int punched = 0;
            for (int y = 0; y < H_a_; ++y) {
                uint8_t* occ_r = atlas_occ_cpu_.ptr<uint8_t>(y);
                const uint8_t* wm_r = wall_mask.ptr<uint8_t>(y);
                const uint8_t* he_r = high_err.ptr<uint8_t>(y);
                for (int x = 0; x < W_a_; ++x) {
                    if (occ_r[x] > 0 && wm_r[x] > 0 && he_r[x] > 0) {
                        occ_r[x] = 0;
                        ++punched;
                    }
                }
            }
            punched_pct = 100.0 * static_cast<double>(punched) / std::max(1, orig_valid);

            // Sync back into per-plane occ_mask and upload updated GPU occupancy buffers
            for (auto& p : planes_) {
                atlas_occ_cpu_(cv::Rect(p.atlas_x0, p.atlas_y0, p.W_tex, p.H_tex)).copyTo(p.occ_mask);
                p.area_m2 = static_cast<float>(cv::countNonZero(p.occ_mask)) * (p.texel_size * p.texel_size);
            }
            UploadOccupancyToGPU();
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    LOG(INFO) << "[PlanarAtlas] Warm-start (" << opt_.warm_epochs << " ep) + soft-alpha init ("
              << soft_wall_pct << "% wall cells handed to soft-3DGS) + hard punch ("
              << punched_pct << "% texels) finished in "
              << std::chrono::duration<double>(t1 - t0).count() << "s";
}

bool PlanarAtlas::Save(const std::string& dir_path) const {
    if (!valid_) return false;
    std::filesystem::create_directories(dir_path);

    torch::NoGradGuard no_grad;
    // 1. Save fused full-resolution albedo PNG
    auto up_c = torch::nn::functional::interpolate(
        tex_coarse_, torch::nn::functional::InterpolateFuncOptions()
                         .size(std::vector<int64_t>{H_a_, W_a_})
                         .mode(torch::kBilinear)
                         .align_corners(false));
    auto full_rgb = (up_c + tex_fine_).clamp(0.0f, 1.0f) * atlas_occ_f32_gpu_;
    auto rgb_u8 = (full_rgb.squeeze(0).permute({1, 2, 0}) * 255.0f).clamp(0.0f, 255.0f).to(torch::kUInt8).to(torch::kCPU).contiguous();
    cv::Mat rgb_mat(H_a_, W_a_, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
    cv::Mat bgr_mat;
    cv::cvtColor(rgb_mat, bgr_mat, cv::COLOR_RGB2BGR);
    cv::imwrite(dir_path + "/atlas_albedo.png", bgr_mat);

    // 2. Save occupancy mask PNG & differentiable alpha map PNG (P1-1)
    cv::imwrite(dir_path + "/atlas_occ.png", atlas_occ_cpu_);
    if (opt_.use_soft_alpha && alpha_logit_.defined()) {
        auto a_u8 = (torch::sigmoid(alpha_logit_.detach()) * 255.0f)
                        .clamp(0.0f, 255.0f)
                        .to(torch::kUInt8)
                        .squeeze(0)
                        .squeeze(0)
                        .to(torch::kCPU)
                        .contiguous();
        cv::Mat alpha_mat(static_cast<int>(a_u8.size(0)), static_cast<int>(a_u8.size(1)), CV_8UC1,
                          a_u8.data_ptr<uint8_t>());
        cv::imwrite(dir_path + "/atlas_alpha.png", alpha_mat);
    }

    // 3. Save coarse SH-1 grid as compact fp16 binary
    {
        auto sh_fp16 = sh1_atlas_.detach().to(torch::kCPU, torch::kFloat16).contiguous();
        int32_t dims[4] = {static_cast<int32_t>(sh_fp16.size(0)), static_cast<int32_t>(sh_fp16.size(1)),
                           static_cast<int32_t>(sh_fp16.size(2)), static_cast<int32_t>(sh_fp16.size(3))};
        std::ofstream ofs(dir_path + "/atlas_sh1.bin", std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(dims), sizeof(dims));
        ofs.write(reinterpret_cast<const char*>(sh_fp16.data_ptr()), sh_fp16.numel() * sizeof(c10::Half));
    }

    // 4. Save planes.yaml metadata
    {
        YAML::Emitter out;
        out << YAML::BeginMap;
        out << YAML::Key << "atlas_width" << YAML::Value << W_a_;
        out << YAML::Key << "atlas_height" << YAML::Value << H_a_;
        out << YAML::Key << "min_depth" << YAML::Value << opt_.min_depth;
        out << YAML::Key << "max_depth" << YAML::Value << opt_.max_depth;
        out << YAML::Key << "planes" << YAML::Value << YAML::BeginSeq;
        for (const auto& p : planes_) {
            out << YAML::BeginMap;
            out << YAML::Key << "id" << YAML::Value << p.id;
            out << YAML::Key << "kind" << YAML::Value << p.kind;
            out << YAML::Key << "area_m2" << YAML::Value << p.area_m2;
            out << YAML::Key << "rms_m" << YAML::Value << p.rms_m;
            out << YAML::Key << "mu" << YAML::Value << YAML::Flow << std::vector<float>{p.mu.x(), p.mu.y(), p.mu.z()};
            out << YAML::Key << "t1" << YAML::Value << YAML::Flow << std::vector<float>{p.t1.x(), p.t1.y(), p.t1.z()};
            out << YAML::Key << "t2" << YAML::Value << YAML::Flow << std::vector<float>{p.t2.x(), p.t2.y(), p.t2.z()};
            out << YAML::Key << "n" << YAML::Value << YAML::Flow << std::vector<float>{p.n.x(), p.n.y(), p.n.z()};
            out << YAML::Key << "u_min" << YAML::Value << p.u_min;
            out << YAML::Key << "u_max" << YAML::Value << p.u_max;
            out << YAML::Key << "v_min" << YAML::Value << p.v_min;
            out << YAML::Key << "v_max" << YAML::Value << p.v_max;
            out << YAML::Key << "texel_size" << YAML::Value << p.texel_size;
            out << YAML::Key << "W_tex" << YAML::Value << p.W_tex;
            out << YAML::Key << "H_tex" << YAML::Value << p.H_tex;
            out << YAML::Key << "atlas_x0" << YAML::Value << p.atlas_x0;
            out << YAML::Key << "atlas_y0" << YAML::Value << p.atlas_y0;
            out << YAML::EndMap;
        }
        out << YAML::EndSeq;
        out << YAML::EndMap;
        std::ofstream yfs(dir_path + "/planes.yaml");
        yfs << out.c_str();
    }

    // 5. Export standard textured OBJ + MTL mesh of valid super-plane blocks (for external 3D tools)
    {
        std::ofstream mtl(dir_path + "/planar_mesh.mtl");
        mtl << "newmtl planar_atlas\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\nmap_Kd atlas_albedo.png\n";
        std::ofstream obj(dir_path + "/planar_mesh.obj");
        obj << "mtllib planar_mesh.mtl\nusemtl planar_atlas\n";
        int v_offset = 1;
        const int cell_px = 16;  // ~20cm coarse quad cells only where occ_mask is valid
        for (const auto& p : planes_) {
            for (int y0 = 0; y0 < p.H_tex; y0 += cell_px) {
                int y1 = std::min(p.H_tex, y0 + cell_px);
                for (int x0 = 0; x0 < p.W_tex; x0 += cell_px) {
                    int x1 = std::min(p.W_tex, x0 + cell_px);
                    cv::Mat cell = p.occ_mask(cv::Rect(x0, y0, x1 - x0, y1 - y0));
                    if (cv::countNonZero(cell) < ((x1 - x0) * (y1 - y0)) / 3) continue;
                    float u0 = p.u_min + x0 * p.texel_size;
                    float u1 = p.u_min + x1 * p.texel_size;
                    float v0 = p.v_min + y0 * p.texel_size;
                    float v1 = p.v_min + y1 * p.texel_size;
                    Eigen::Vector3f c00 = p.mu + u0 * p.t1 + v0 * p.t2;
                    Eigen::Vector3f c10 = p.mu + u1 * p.t1 + v0 * p.t2;
                    Eigen::Vector3f c11 = p.mu + u1 * p.t1 + v1 * p.t2;
                    Eigen::Vector3f c01 = p.mu + u0 * p.t1 + v1 * p.t2;
                    float tu0 = static_cast<float>(p.atlas_x0 + x0) / W_a_;
                    float tu1 = static_cast<float>(p.atlas_x0 + x1) / W_a_;
                    // OBJ V coordinate is bottom-up
                    float tv0 = 1.0f - static_cast<float>(p.atlas_y0 + y0) / H_a_;
                    float tv1 = 1.0f - static_cast<float>(p.atlas_y0 + y1) / H_a_;
                    obj << "v " << c00.x() << " " << c00.y() << " " << c00.z() << "\n"
                        << "v " << c10.x() << " " << c10.y() << " " << c10.z() << "\n"
                        << "v " << c11.x() << " " << c11.y() << " " << c11.z() << "\n"
                        << "v " << c01.x() << " " << c01.y() << " " << c01.z() << "\n"
                        << "vt " << tu0 << " " << tv0 << "\n"
                        << "vt " << tu1 << " " << tv0 << "\n"
                        << "vt " << tu1 << " " << tv1 << "\n"
                        << "vt " << tu0 << " " << tv1 << "\n"
                        << "f " << v_offset << "/" << v_offset << " " << (v_offset + 1) << "/" << (v_offset + 1) << " "
                        << (v_offset + 2) << "/" << (v_offset + 2) << "\n"
                        << "f " << v_offset << "/" << v_offset << " " << (v_offset + 2) << "/" << (v_offset + 2) << " "
                        << (v_offset + 3) << "/" << (v_offset + 3) << "\n";
                    v_offset += 4;
                }
            }
        }
    }

    LOG(INFO) << "[PlanarAtlas] Saved " << planes_.size() << " planes + atlas (" << W_a_ << "x" << H_a_
              << ") + textured OBJ mesh to " << dir_path;
    return true;
}

bool PlanarAtlas::Load(const std::string& dir_path) {
    std::string yaml_file = dir_path + "/planes.yaml";
    std::string albedo_file = dir_path + "/atlas_albedo.png";
    std::string occ_file = dir_path + "/atlas_occ.png";
    if (!std::filesystem::exists(yaml_file) || !std::filesystem::exists(albedo_file) ||
        !std::filesystem::exists(occ_file)) {
        return false;
    }

    try {
        YAML::Node root = YAML::LoadFile(yaml_file);
        W_a_ = root["atlas_width"].as<int>();
        H_a_ = root["atlas_height"].as<int>();
        if (root["min_depth"]) opt_.min_depth = root["min_depth"].as<float>();
        if (root["max_depth"]) opt_.max_depth = root["max_depth"].as<float>();

        planes_.clear();
        for (const auto& pn : root["planes"]) {
            SuperPlane sp;
            sp.id = pn["id"].as<int>();
            sp.kind = pn["kind"].as<std::string>();
            sp.area_m2 = pn["area_m2"].as<float>();
            sp.rms_m = pn["rms_m"].as<float>();
            auto mu_v = pn["mu"].as<std::vector<float>>();
            auto t1_v = pn["t1"].as<std::vector<float>>();
            auto t2_v = pn["t2"].as<std::vector<float>>();
            auto n_v = pn["n"].as<std::vector<float>>();
            sp.mu = Eigen::Vector3f(mu_v[0], mu_v[1], mu_v[2]);
            sp.t1 = Eigen::Vector3f(t1_v[0], t1_v[1], t1_v[2]);
            sp.t2 = Eigen::Vector3f(t2_v[0], t2_v[1], t2_v[2]);
            sp.n = Eigen::Vector3f(n_v[0], n_v[1], n_v[2]);
            sp.u_min = pn["u_min"].as<float>();
            sp.u_max = pn["u_max"].as<float>();
            sp.v_min = pn["v_min"].as<float>();
            sp.v_max = pn["v_max"].as<float>();
            sp.texel_size = pn["texel_size"].as<float>();
            sp.W_tex = pn["W_tex"].as<int>();
            sp.H_tex = pn["H_tex"].as<int>();
            sp.atlas_x0 = pn["atlas_x0"].as<int>();
            sp.atlas_y0 = pn["atlas_y0"].as<int>();
            planes_.push_back(std::move(sp));
        }
        if (planes_.empty()) return false;

        cv::Mat bgr = cv::imread(albedo_file, cv::IMREAD_COLOR);
        atlas_occ_cpu_ = cv::imread(occ_file, cv::IMREAD_GRAYSCALE);
        if (bgr.empty() || atlas_occ_cpu_.empty() || bgr.cols != W_a_ || bgr.rows != H_a_) return false;
        for (auto& sp : planes_) {
            atlas_occ_cpu_(cv::Rect(sp.atlas_x0, sp.atlas_y0, sp.W_tex, sp.H_tex)).copyTo(sp.occ_mask);
        }

        // Upload plane geometry & occupancy
        const int M = static_cast<int>(planes_.size());
        auto cpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
        auto mu_t = torch::empty({M, 3}, cpu_f32);
        auto t1_t = torch::empty({M, 3}, cpu_f32);
        auto t2_t = torch::empty({M, 3}, cpu_f32);
        auto n_t = torch::empty({M, 3}, cpu_f32);
        auto bounds_t = torch::empty({M, 4}, cpu_f32);
        auto affine_t = torch::empty({M, 4}, cpu_f32);
        auto ts_t = torch::empty({M}, cpu_f32);
        for (int i = 0; i < M; ++i) {
            const auto& p = planes_[i];
            for (int c = 0; c < 3; ++c) {
                mu_t.data_ptr<float>()[3 * i + c] = p.mu(c);
                t1_t.data_ptr<float>()[3 * i + c] = p.t1(c);
                t2_t.data_ptr<float>()[3 * i + c] = p.t2(c);
                n_t.data_ptr<float>()[3 * i + c] = p.n(c);
            }
            bounds_t.data_ptr<float>()[4 * i + 0] = p.u_min;
            bounds_t.data_ptr<float>()[4 * i + 1] = p.u_max;
            bounds_t.data_ptr<float>()[4 * i + 2] = p.v_min;
            bounds_t.data_ptr<float>()[4 * i + 3] = p.v_max;
            const float ts = p.texel_size;
            affine_t.data_ptr<float>()[4 * i + 0] = 2.0f / (ts * static_cast<float>(W_a_));
            affine_t.data_ptr<float>()[4 * i + 1] = 2.0f * (static_cast<float>(p.atlas_x0) - p.u_min / ts) / static_cast<float>(W_a_) - 1.0f;
            affine_t.data_ptr<float>()[4 * i + 2] = 2.0f / (ts * static_cast<float>(H_a_));
            affine_t.data_ptr<float>()[4 * i + 3] = 2.0f * (static_cast<float>(p.atlas_y0) - p.v_min / ts) / static_cast<float>(H_a_) - 1.0f;
            ts_t.data_ptr<float>()[i] = ts;
        }
        plane_mu_gpu_ = mu_t.to(torch::kCUDA).contiguous();
        plane_t1_gpu_ = t1_t.to(torch::kCUDA).contiguous();
        plane_t2_gpu_ = t2_t.to(torch::kCUDA).contiguous();
        plane_n_gpu_ = n_t.to(torch::kCUDA).contiguous();
        plane_uv_bounds_gpu_ = bounds_t.to(torch::kCUDA).contiguous();
        plane_uv_affine_gpu_ = affine_t.to(torch::kCUDA).contiguous();
        plane_texel_sizes_gpu_ = ts_t.to(torch::kCUDA).contiguous();
        UploadOccupancyToGPU();

        // Upload fused albedo as coarse (1/4 mip) + fine residual (exact lossless reconstruction!)
        cv::Mat rgb_f;
        cv::cvtColor(bgr, rgb_f, cv::COLOR_BGR2RGB);
        rgb_f.convertTo(rgb_f, CV_32FC3, 1.0f / 255.0f);
        auto full_gpu = torch::from_blob(rgb_f.data, {H_a_, W_a_, 3}, cpu_f32)
                            .clone()
                            .permute({2, 0, 1})
                            .unsqueeze(0)
                            .to(torch::kCUDA)
                            .contiguous();
        tex_coarse_ = torch::nn::functional::interpolate(
            full_gpu, torch::nn::functional::InterpolateFuncOptions()
                          .size(std::vector<int64_t>{std::max(4, H_a_ / 4), std::max(4, W_a_ / 4)})
                          .mode(torch::kArea));
        auto up_c = torch::nn::functional::interpolate(
            tex_coarse_, torch::nn::functional::InterpolateFuncOptions()
                             .size(std::vector<int64_t>{H_a_, W_a_})
                             .mode(torch::kBilinear)
                             .align_corners(false));
        tex_fine_ = (full_gpu - up_c).contiguous();

        std::string sh_file = dir_path + "/atlas_sh1.bin";
        if (std::filesystem::exists(sh_file)) {
            std::ifstream ifs(sh_file, std::ios::binary);
            int32_t dims[4] = {0, 0, 0, 0};
            ifs.read(reinterpret_cast<char*>(dims), sizeof(dims));
            auto sh_cpu = torch::empty({dims[0], dims[1], dims[2], dims[3]},
                                       torch::TensorOptions().dtype(torch::kFloat16).device(torch::kCPU));
            ifs.read(reinterpret_cast<char*>(sh_cpu.data_ptr()), sh_cpu.numel() * sizeof(c10::Half));
            sh1_atlas_ = sh_cpu.to(torch::kCUDA, torch::kFloat32).contiguous();
        } else {
            sh1_atlas_ = torch::zeros({1, 9, std::max(4, H_a_ / 16), std::max(4, W_a_ / 16)},
                                      torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        }

        // Load optional differentiable alpha map (P1-1); falls back cleanly to opaque for legacy maps
        std::string alpha_file = dir_path + "/atlas_alpha.png";
        const int H_c = std::max(4, H_a_ / 4);
        const int W_c = std::max(4, W_a_ / 4);
        if (std::filesystem::exists(alpha_file)) {
            atlas_alpha_cpu_ = cv::imread(alpha_file, cv::IMREAD_GRAYSCALE);
            if (!atlas_alpha_cpu_.empty()) {
                cv::Mat a_f;
                atlas_alpha_cpu_.convertTo(a_f, CV_32FC1, 1.0f / 255.0f);
                auto p_gpu = torch::from_blob(a_f.data, {1, 1, a_f.rows, a_f.cols}, cpu_f32)
                                 .clone()
                                 .to(torch::kCUDA)
                                 .clamp(0.01f, 0.99f);
                alpha_logit_ = torch::log(p_gpu / (1.0f - p_gpu)).contiguous();
                opt_.use_soft_alpha = true;
            }
        }
        if (!alpha_logit_.defined()) {
            alpha_logit_ = torch::full({1, 1, H_c, W_c}, 4.5f,
                                       torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
            atlas_alpha_cpu_ = cv::Mat(H_c, W_c, CV_8UC1, cv::Scalar(255));
            opt_.use_soft_alpha = false;
        }

        valid_ = true;
        return true;
    } catch (const std::exception& e) {
        LOG(WARNING) << "[PlanarAtlas] Failed to load from " << dir_path << ": " << e.what();
        valid_ = false;
        return false;
    }
}

}  // namespace lightning::gs3d
