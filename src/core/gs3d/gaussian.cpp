//
// Adapted from Gaussian-LIC for Lightning-LM ROS2 3DGS integration
//

#include "core/gs3d/gaussian.h"
#include "core/gs3d/loss_utils.h"
#include "core/gs3d/ndt_transform.h"
#include "core/gs3d/tensor_utils.h"

#include <cuda_runtime_api.h>
#include <ftw.h>
#include <glog/logging.h>
#include <torch/script.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>

namespace fs = std::filesystem;

static int removeEntryCallback(const char* fpath, const struct stat*, int, struct FTW*) { return ::remove(fpath); }

static void safeRemoveAll(const std::string& path) {
    ::nftw(path.c_str(), removeEntryCallback, 64, FTW_DEPTH | FTW_PHYS);
}

struct PixelPosition {
    int u, v;
};

static std::vector<PixelPosition> selectFromDepthCompletion(const cv::Mat& depth_A, const cv::Mat& depth_B,
                                                            int patch_size = 20) {
    CV_Assert(depth_A.size() == depth_B.size());
    CV_Assert(depth_A.type() == depth_B.type());

    int H = depth_A.rows;
    int W = depth_A.cols;
    std::vector<PixelPosition> result;
    result.reserve((H / patch_size) * (W / patch_size));

    for (int i = 0; i < H; i += patch_size) {
        for (int j = 0; j < W; j += patch_size) {
            int h_end = std::min(i + patch_size, H);
            int w_end = std::min(j + patch_size, W);

            bool has_valid_A = false;
            bool has_valid_B = false;
            float min_val = std::numeric_limits<float>::max();
            PixelPosition min_pos{0, 0};

            for (int y = i; y < h_end; ++y) {
                const float* ptr_A = depth_A.ptr<float>(y);
                const float* ptr_B = depth_B.ptr<float>(y);

                for (int x = j; x < w_end; ++x) {
                    if (ptr_A[x] > 0) {
                        has_valid_A = true;
                        y = h_end;
                        break;
                    }

                    if (ptr_B[x] > 0) {
                        has_valid_B = true;
                        if (ptr_B[x] < min_val) {
                            min_val = ptr_B[x];
                            min_pos = {x, y};
                        }
                    }
                }
            }

            if (has_valid_A || !has_valid_B) {
                continue;
            }

            result.push_back(min_pos);
        }
    }

    return result;
}

void Dataset::addFrame(const lightning::GSFrame::Ptr& cur_frame) {
    /// image (BGR8 -> RGB float32 [0, 1])
    cv::Mat image_rgb;
    cv::cvtColor(cur_frame->image_bgr_, image_rgb, cv::COLOR_BGR2RGB);
    image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

    /// depth (metric float32)
    cv::Mat depth_map = cur_frame->sparse_depth_;

    /// pose
    Eigen::Matrix3d R_wc = cur_frame->T_w_cam_.rotationMatrix();
    Eigen::Vector3d t_wc = cur_frame->T_w_cam_.translation();
    Eigen::Quaterniond q_wc(R_wc);
    R_wc_.push_back(R_wc);
    t_wc_.push_back(t_wc);

    /// point cloud
    const unsigned long anchor_kf = cur_frame->has_anchor_kf_ ? cur_frame->anchor_kf_id_ : 0UL;
    const size_t n_pts = cur_frame->points_world_.size();
    for (size_t i = 0; i < n_pts; ++i) {
        if (cur_frame->points_depth_[i] <= 0.0f) continue;
        pointcloud_.emplace_back(cur_frame->points_world_[i]);
        pointcolor_.emplace_back(cur_frame->colors_rgb_[i]);
        pointdepth_.push_back(cur_frame->points_depth_[i]);
        point_anchor_kf_.push_back(anchor_kf);
    }

    /// train & test split
    int width = image_rgb.cols, height = image_rgb.rows;
    auto setup_cam = [&](std::shared_ptr<Camera>& cam, const std::string& prefix, bool pinned) {
        cam->original_image_ = tensor_utils::cvMat2TorchTensor_Float32(image_rgb, torch::kCPU, pinned);
        cam->original_depth_ = tensor_utils::cvMat2TorchTensor_Float32(depth_map, torch::kCPU, pinned);

        std::stringstream ss;
        ss << std::setw(4) << std::setfill('0') << all_frame_num_;
        cam->image_name_ = prefix + ss.str() + ".jpg";

        cam->setIntrinsic(width, height, fx_, fy_, cx_, cy_);
        cam->setPose(R_wc, t_wc);
        cam->has_anchor_kf_ = cur_frame->has_anchor_kf_;
        cam->anchor_kf_id_ = cur_frame->anchor_kf_id_;
        cam->R_kf_cam_ = cur_frame->T_kf_cam_.rotationMatrix();
        cam->t_kf_cam_ = cur_frame->T_kf_cam_.translation();
    };

    if ((all_frame_num_ + 1) % select_every_k_frame_ == 0) {
        is_keyframe_current_ = true;
        std::shared_ptr<Camera> cam = std::make_shared<Camera>();

        if (depth_completion_ && depth_completer_) {
            cv::Mat completed_depth = depth_completer_->complete(image_rgb, depth_map);

            cv::Mat mask_known = depth_map > 0;
            if (cv::countNonZero(mask_known) > 0) {
                cv::Mat completed_depth_known;
                completed_depth.copyTo(completed_depth_known, mask_known);
                cv::Mat depth_difference = completed_depth_known - depth_map;
                double mean_depth_difference = cv::mean(depth_difference, mask_known)[0];

                if (std::abs(mean_depth_difference) < 0.1) {
                    cv::Mat depth_gradient_x, depth_gradient_y;
                    cv::Sobel(completed_depth, depth_gradient_x, CV_32F, 1, 0, 3);
                    cv::Sobel(completed_depth, depth_gradient_y, CV_32F, 0, 1, 3);
                    cv::Mat depth_edges;
                    cv::magnitude(depth_gradient_x, depth_gradient_y, depth_edges);
                    double edge_threshold = 0.1;
                    cv::Mat mask_not_edges = depth_edges < edge_threshold;
                    completed_depth -= mean_depth_difference;
                    cv::Mat mask = (completed_depth > 0) & mask_not_edges;
                    cv::Mat wanted_depth;
                    completed_depth.copyTo(wanted_depth, mask);

                    std::vector<PixelPosition> new_positions =
                        selectFromDepthCompletion(depth_map, wanted_depth, patch_size_);
                    for (const auto& pt : new_positions) {
                        int u = pt.u, v = pt.v;
                        float depth = wanted_depth.at<float>(v, u);
                        if (depth <= 0.0f || depth > max_depth_) continue;

                        cv::Vec3f color = image_rgb.at<cv::Vec3f>(v, u);
                        Eigen::Vector3d eigen_color(color[0], color[1], color[2]);
                        Eigen::Vector3d cam_point((u - cx_) * depth / fx_, (v - cy_) * depth / fy_, depth);
                        Eigen::Vector3d world_point = q_wc * cam_point + t_wc;

                        pointcloud_.emplace_back(world_point);
                        pointcolor_.emplace_back(eigen_color);
                        pointdepth_.emplace_back(depth);
                        point_anchor_kf_.push_back(anchor_kf);
                    }
                }
            }
        }

        setup_cam(cam, "train_", true);
        train_cameras_.emplace_back(cam);
    } else {
        is_keyframe_current_ = false;
        std::shared_ptr<Camera> cam = std::make_shared<Camera>();
        setup_cam(cam, "test_", false);
        test_cameras_.emplace_back(cam);
    }

    all_frame_num_ += 1;
}

GaussianModel::GaussianModel(const lightning::gs3d::GSParams& prm) {
    sh_degree_ = prm.sh_degree;
    white_background_ = prm.white_background;
    random_background_ = prm.random_background;
    convert_SHs_python_ = prm.convert_SHs_python;
    compute_cov3D_python_ = prm.compute_cov3D_python;
    lambda_erank_ = prm.lambda_erank;
    scaling_scale_ = prm.scaling_scale;

    max_iters_ = prm.max_iters;
    position_lr_ = prm.position_lr;
    feature_lr_ = prm.feature_lr;
    opacity_lr_ = prm.opacity_lr;
    scaling_lr_ = prm.scaling_lr;
    rotation_lr_ = prm.rotation_lr;
    lambda_dssim_ = prm.lambda_dssim;
    optimize_depth_ = prm.optimize_depth;
    lambda_depth_ = prm.lambda_depth;
    lambda_lidar_depth_ = prm.lambda_lidar_depth;
    lambda_distortion_ = prm.lambda_distortion;
    lambda_freespace_ = prm.lambda_freespace;
    freespace_margin_ = prm.freespace_margin;
    lambda_sh_reg_ = prm.lambda_sh_reg;
    lambda_free_opacity_ = prm.lambda_free_opacity;
    use_mip_filter_ = prm.use_mip_filter;
    mip_3d_filter_scale_ = prm.mip_3d_filter_scale;
    use_abs_grad_ = prm.use_abs_grad;
    abs_grad_thresh_ = prm.abs_grad_thresh;
    prune_single_view_free_ = prm.prune_single_view_free;
    blur_downweight_ = prm.blur_downweight;
    calib_prepass_views_ = prm.calib_prepass_views;
    mask_sky_ = prm.mask_sky;
    mask_dynamic_ = prm.mask_dynamic;
    lambda_sky_empty_ = prm.lambda_sky_empty;
    sky_empty_erode_px_ = std::max(0, prm.sky_empty_erode_px);
    max_gaussian_scale_ = prm.max_gaussian_scale;
    max_gaussian_aspect_ = prm.max_gaussian_aspect;
    iteration_decay_ = prm.iteration_decay;

    apply_exposure_ = prm.apply_exposure;
    exposure_lr_ = prm.exposure_lr;
    use_bilateral_grid_ = prm.use_bilateral_grid;
    bilagrid_x_ = std::max(2, prm.bilagrid_x);
    bilagrid_y_ = std::max(2, prm.bilagrid_y);
    bilagrid_w_ = std::max(2, prm.bilagrid_w);
    bilagrid_lr_ = prm.bilagrid_lr;
    bilagrid_tv_weight_ = prm.bilagrid_tv_weight;
    bilagrid_temp_weight_ = prm.bilagrid_temp_weight;
    bilagrid_id_weight_ = prm.bilagrid_id_weight;
    skybox_points_num_ = prm.skybox_points_num;
    skybox_radius_ = prm.skybox_radius;

    offline_max_gaussians_ = prm.offline_max_gaussians;
    offline_min_passes_per_view_ = prm.offline_min_passes_per_view;
    offline_max_total_iters_ = prm.offline_max_total_iters;
    offline_batch_size_ = std::max(1, prm.offline_batch_size);
    offline_spatial_block_size_ = prm.offline_spatial_block_size;
    offline_hard_view_ratio_ = std::clamp(prm.offline_hard_view_ratio, 0.0, 0.8);
    offline_eval_interval_ = prm.offline_eval_interval;
    refine_extrinsic_ = prm.refine_extrinsic;
    refine_cam_poses_ = prm.refine_cam_poses;
    extrinsic_lr_ = prm.extrinsic_lr;
    cam_pose_lr_ = prm.cam_pose_lr;
    planar_atlas_tv_weight_ = prm.planar_atlas_tv_weight;
    planar_atlas_floater_reg_ = prm.planar_atlas_floater_reg;
    planar_atlas_alpha_bin_weight_ = prm.planar_atlas_alpha_bin_weight;

    auto device_type = torch::kCUDA;
    GAUSSIAN_MODEL_INIT_TENSORS(device_type)

    is_init_ = false;
    t_forward_ = 0;
    t_backward_ = 0;
    t_step_ = 0;
    t_optlist_ = 0;
    t_tocuda_ = 0;
}

torch::Tensor GaussianModel::getScaling() { return torch::exp(scaling_); }

torch::Tensor GaussianModel::getRotation() {
    if (!ndt_anchored_mode_ || !parent_ndt_idx_.defined() || parent_ndt_idx_.numel() == 0 ||
        !anchor_q_.defined() || anchor_q_.size(0) == 0) {
        return torch::nn::functional::normalize(rotation_);
    }
    return lightning::gs3d::ndtTransformRotation(rotation_, anchor_q_, parent_ndt_idx_);
}

torch::Tensor GaussianModel::getXYZ() {
    if (!ndt_anchored_mode_ || !parent_ndt_idx_.defined() || parent_ndt_idx_.numel() == 0 ||
        !anchor_mu_.defined() || anchor_mu_.size(0) == 0) {
        return xyz_;
    }
    return lightning::gs3d::ndtTransformXYZ(xyz_, anchor_mu_, anchor_R_, anchor_bound_, parent_ndt_idx_);
}

torch::Tensor GaussianModel::getFeaturesDc() { return features_dc_; }
torch::Tensor GaussianModel::getFeaturesRest() { return features_rest_; }
torch::Tensor GaussianModel::getOpacity() { return torch::sigmoid(opacity_); }
torch::Tensor GaussianModel::getExposure() { return exposure_; }

std::pair<torch::Tensor, torch::Tensor> GaussianModel::getScalingAndOpacityWith3DFilter() {
    auto scales = this->getScaling();
    auto opac = this->getOpacity();
    if (!use_mip_filter_ || mip_3d_filter_scale_ <= 0.0 || !filter_3d_.defined() ||
        filter_3d_.size(0) != scales.size(0)) {
        return {scales, opac};
    }
    auto s2 = scales * scales;
    auto f2 = filter_3d_ * filter_3d_;  // [N, 1]
    torch::Tensor f2_3;
    if (ndt_anchored_mode_ && parent_ndt_idx_.defined() && parent_ndt_idx_.numel() == scales.size(0) &&
        anchor_type_.defined() && anchor_type_.numel() > 0) {
        auto safe_p = torch::clamp_min(parent_ndt_idx_, 0);
        auto is_planar = ((parent_ndt_idx_ >= 0) & (anchor_type_.index_select(0, safe_p) == 0)).unsqueeze(1);
        auto f2_z = torch::where(is_planar, torch::zeros_like(f2), f2);
        f2_3 = torch::cat({f2, f2, f2_z}, 1);
    } else {
        f2_3 = f2.expand_as(s2);
    }
    auto scales_filt = torch::sqrt(s2 + f2_3 + 1e-12f);
    auto ratio = (scales / scales_filt.clamp_min(1e-6f)).prod(1, /*keepdim=*/true);
    auto opac_filt = (opac * ratio).clamp(1e-6f, 1.0f - 1e-6f);
    return {scales_filt, opac_filt};
}

void GaussianModel::compute3DFilter(const std::vector<std::shared_ptr<Camera>>& train_cameras) {
    torch::NoGradGuard no_grad;
    const int64_t N = xyz_.size(0);
    if (!use_mip_filter_ || mip_3d_filter_scale_ <= 0.0 || N == 0 || train_cameras.empty()) {
        filter_3d_ = torch::Tensor();
        return;
    }
    auto world_xyz = this->getXYZ().detach();  // [N, 3]
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(world_xyz.device());
    auto max_rate = torch::zeros({N}, opts);

    for (const auto& cam : train_cameras) {
        if (!cam) continue;
        // world_view_transform_ is transposed T_cw [4, 4] (row-vector convention: p_cam = p_w @ R_cw^T + t_cw)
        auto T_row = cam->world_view_transform_;
        auto R_col = T_row.index({torch::indexing::Slice(0, 3), torch::indexing::Slice(0, 3)});
        auto t_row = T_row.index({3, torch::indexing::Slice(0, 3)});
        auto p_cam = torch::matmul(world_xyz, R_col) + t_row.unsqueeze(0);
        auto z = p_cam.select(1, 2);
        auto valid_z = (z > 0.2f);
        auto inv_z = 1.0f / z.clamp_min(0.2f);
        const float fx = static_cast<float>(cam->fx_);
        const float fy = static_cast<float>(cam->fy_);
        const float cx = static_cast<float>(cam->cx_);
        const float cy = static_cast<float>(cam->cy_);
        const float W = static_cast<float>(cam->image_width_);
        const float H = static_cast<float>(cam->image_height_);
        auto u = fx * p_cam.select(1, 0) * inv_z + cx;
        auto v = fy * p_cam.select(1, 1) * inv_z + cy;
        auto in_frustum = valid_z & (u >= -0.15f * W) & (u <= 1.15f * W) & (v >= -0.15f * H) & (v <= 1.15f * H);
        auto rate = (0.5f * (fx + fy)) * inv_z;
        max_rate = torch::where(in_frustum, torch::maximum(max_rate, rate), max_rate);
    }

    const float c3d = static_cast<float>(mip_3d_filter_scale_);
    auto s_3d = torch::where(max_rate > 1e-3f, (c3d / max_rate.clamp_min(1e-3f)).clamp(0.0f, 0.04f),
                             torch::zeros_like(max_rate));
    if (ndt_anchored_mode_ && parent_ndt_idx_.defined() && parent_ndt_idx_.numel() == N) {
        s_3d = torch::where(parent_ndt_idx_ == -2, torch::zeros_like(s_3d), s_3d);
    }
    filter_3d_ = s_3d.unsqueeze(1).contiguous();
}

torch::Tensor GaussianModel::getCovariance(int scaling_modifier) {
    auto r = this->getRotation();
    auto R = general_utils::build_rotation(r);
    auto s = scaling_modifier * this->getScaling();
    auto L = torch::zeros({s.size(0), 3, 3}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
    L.select(1, 0).select(1, 0).copy_(s.index({torch::indexing::Slice(), 0}));
    L.select(1, 1).select(1, 1).copy_(s.index({torch::indexing::Slice(), 1}));
    L.select(1, 2).select(1, 2).copy_(s.index({torch::indexing::Slice(), 2}));
    L = R.matmul(L);

    auto actual_covariance = L.matmul(L.transpose(1, 2));
    auto symm_uncertainty =
        torch::zeros({actual_covariance.size(0), 6}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
    symm_uncertainty.select(1, 0).copy_(actual_covariance.index({torch::indexing::Slice(), 0, 0}));
    symm_uncertainty.select(1, 1).copy_(actual_covariance.index({torch::indexing::Slice(), 0, 1}));
    symm_uncertainty.select(1, 2).copy_(actual_covariance.index({torch::indexing::Slice(), 0, 2}));
    symm_uncertainty.select(1, 3).copy_(actual_covariance.index({torch::indexing::Slice(), 1, 1}));
    symm_uncertainty.select(1, 4).copy_(actual_covariance.index({torch::indexing::Slice(), 1, 2}));
    symm_uncertainty.select(1, 5).copy_(actual_covariance.index({torch::indexing::Slice(), 2, 2}));
    return symm_uncertainty;
}

void GaussianModel::initialize(const std::shared_ptr<Dataset>& dataset) {
    int num = static_cast<int>(dataset->pointcloud_.size());
    assert(num > 0);
    int deg_2 = (sh_degree_ + 1) * (sh_degree_ + 1);

    // Fill host buffers first and upload in a single H2D transfer (avoids 7*N scalar GPU writes)
    std::vector<float> h_xyz(static_cast<size_t>(num) * 3);
    std::vector<float> h_color(static_cast<size_t>(num) * 3);
    std::vector<float> h_scale(static_cast<size_t>(num));
    const double inv_f = 2.0 / (dataset->fx_ + dataset->fy_);
    for (int i = 0; i < num; ++i) {
        const auto& pt_w = dataset->pointcloud_[i];
        const auto& color = dataset->pointcolor_[i];
        h_xyz[3 * i + 0] = static_cast<float>(pt_w.x());
        h_xyz[3 * i + 1] = static_cast<float>(pt_w.y());
        h_xyz[3 * i + 2] = static_cast<float>(pt_w.z());
        h_color[3 * i + 0] = static_cast<float>(RGB2SH(color.x()));
        h_color[3 * i + 1] = static_cast<float>(RGB2SH(color.y()));
        h_color[3 * i + 2] = static_cast<float>(RGB2SH(color.z()));

        double d = dataset->pointdepth_[i];
        h_scale[i] = static_cast<float>(std::log(std::max(1e-4, scaling_scale_ * d * inv_f)));
    }

    torch::Tensor fused_point_cloud = torch::from_blob(h_xyz.data(), {num, 3}, torch::kFloat32).to(torch::kCUDA);
    torch::Tensor features = torch::zeros({num, 3, deg_2}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    features.index_put_({torch::indexing::Slice(), torch::indexing::Slice(), 0},
                        torch::from_blob(h_color.data(), {num, 3}, torch::kFloat32).to(torch::kCUDA));
    torch::Tensor scales = torch::from_blob(h_scale.data(), {num, 1}, torch::kFloat32).to(torch::kCUDA).repeat({1, 3});
    torch::Tensor rots = torch::zeros({num, 4}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    rots.index({torch::indexing::Slice(), 0}) = 1;
    torch::Tensor opacities = general_utils::inverse_sigmoid(
        0.1f * torch::ones({num, 1}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA)));

    parent_kf_ids_.clear();
    if (skybox_points_num_ > 0) {
        int snum = skybox_points_num_;
        double radius = skybox_radius_;
        torch::Tensor pi = torch::acos(torch::tensor(-1.0, torch::kFloat32).cuda());
        torch::Tensor theta = 2.0 * pi * torch::rand({snum}, torch::kFloat32).cuda();
        torch::Tensor phi = torch::acos(1.0 - 1.4 * torch::rand({snum}, torch::kFloat32).cuda());
        torch::Tensor sky_fused_point_cloud = torch::zeros({snum, 3}, torch::kFloat32).cuda();
        sky_fused_point_cloud.index({torch::indexing::Slice(), 0}) = radius * 10 * torch::cos(theta) * torch::sin(phi);
        sky_fused_point_cloud.index({torch::indexing::Slice(), 1}) = radius * 10 * torch::sin(theta) * torch::sin(phi);
        sky_fused_point_cloud.index({torch::indexing::Slice(), 2}) = radius * 10 * torch::cos(phi);

        torch::Tensor sky_features = torch::zeros({snum, 3, deg_2}, torch::kFloat32).cuda();
        sky_features.index({torch::indexing::Slice(), 0, 0}) = 0.7;
        sky_features.index({torch::indexing::Slice(), 1, 0}) = 0.8;
        sky_features.index({torch::indexing::Slice(), 2, 0}) = 0.95;

        torch::Tensor point_cloud_copy = sky_fused_point_cloud.clone();
        torch::Tensor dist2 = torch::clamp_min(distCUDA2(point_cloud_copy), 0.0000001);
        torch::Tensor sky_scales = torch::log(torch::sqrt(dist2)).unsqueeze(1).repeat({1, 3});
        torch::Tensor sky_rots = torch::zeros({snum, 4}, torch::kFloat32).cuda();
        sky_rots.index({torch::indexing::Slice(), 0}) = 1;
        torch::Tensor sky_opacities =
            general_utils::inverse_sigmoid(0.7f * torch::ones({snum, 1}, torch::kFloat32).cuda());

        fused_point_cloud = torch::cat({sky_fused_point_cloud, fused_point_cloud}, 0);
        features = torch::cat({sky_features, features}, 0);
        scales = torch::cat({sky_scales, scales}, 0);
        rots = torch::cat({sky_rots, rots}, 0);
        opacities = torch::cat({sky_opacities, opacities}, 0);
        parent_kf_ids_.resize(snum, std::numeric_limits<unsigned long>::max());
    }
    parent_kf_ids_.insert(parent_kf_ids_.end(), dataset->point_anchor_kf_.begin(), dataset->point_anchor_kf_.end());

    this->xyz_ = fused_point_cloud.requires_grad_();
    this->features_dc_ = features.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(0, 1)})
                             .transpose(1, 2)
                             .contiguous()
                             .requires_grad_();
    this->features_rest_ =
        features.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(1, features.size(2))})
            .transpose(1, 2)
            .contiguous()
            .requires_grad_();
    this->scaling_ = scales.requires_grad_();
    this->rotation_ = rots.requires_grad_();
    this->opacity_ = opacities.requires_grad_();

    if (apply_exposure_) {
        torch::Tensor exposure = torch::eye(3, torch::kFloat32).cuda();
        exposure = torch::cat({exposure, torch::zeros({3, 1}, torch::kFloat32).cuda()}, 1);
        this->exposure_ = exposure.requires_grad_();
    }

    GAUSSIAN_MODEL_TENSORS_TO_VEC

    LOG(INFO) << "[GS3D] Init Map with " << (static_cast<double>(fused_point_cloud.size(0)) / 10000.0) << "w GS";

    dataset->pointcloud_.clear();
    dataset->pointcolor_.clear();
    dataset->pointdepth_.clear();
    dataset->point_anchor_kf_.clear();
}

void GaussianModel::applyLoopClosureRigidTransform(
    const std::unordered_map<unsigned long, lightning::SE3>& kf_deltas) {
    if (!is_init_ || kf_deltas.empty() || parent_kf_ids_.empty()) return;

    torch::NoGradGuard no_grad;
    const int64_t N = xyz_.size(0);
    if (static_cast<int64_t>(parent_kf_ids_.size()) != N) return;

    torch::Tensor xyz_cpu = xyz_.detach().cpu().contiguous();
    torch::Tensor rot_cpu = rotation_.detach().cpu().contiguous();
    auto xyz_acc = xyz_cpu.accessor<float, 2>();
    auto rot_acc = rot_cpu.accessor<float, 2>();

    int64_t modified = 0;
#pragma omp parallel for reduction(+ : modified)
    for (int64_t i = skybox_points_num_; i < N; ++i) {
        auto it = kf_deltas.find(parent_kf_ids_[i]);
        if (it == kf_deltas.end()) continue;

        const lightning::SE3& delta = it->second;
        Eigen::Vector3d p(xyz_acc[i][0], xyz_acc[i][1], xyz_acc[i][2]);
        Eigen::Vector3d p_new = delta * p;
        xyz_acc[i][0] = static_cast<float>(p_new.x());
        xyz_acc[i][1] = static_cast<float>(p_new.y());
        xyz_acc[i][2] = static_cast<float>(p_new.z());

        // Quaternion order in 3DGS: (w, x, y, z)
        Eigen::Quaterniond q_old(rot_acc[i][0], rot_acc[i][1], rot_acc[i][2], rot_acc[i][3]);
        if (q_old.norm() > 1e-8) {
            q_old.normalize();
            Eigen::Quaterniond q_new = delta.unit_quaternion() * q_old;
            q_new.normalize();
            rot_acc[i][0] = static_cast<float>(q_new.w());
            rot_acc[i][1] = static_cast<float>(q_new.x());
            rot_acc[i][2] = static_cast<float>(q_new.y());
            rot_acc[i][3] = static_cast<float>(q_new.z());
        }
        ++modified;
    }

    if (modified > 0) {
        xyz_.copy_(xyz_cpu.to(xyz_.device()));
        rotation_.copy_(rot_cpu.to(rotation_.device()));
        LOG(INFO) << "[GS3D] Transformed " << modified << " / " << N << " Gaussians after loop closure.";
    }
}

void GaussianModel::initializeFromNDT(const lightning::gs3d::NDTAnchorMap& ndt_map,
                                      const std::vector<lightning::gs3d::InitialSubGaussian>& init_gs) {
    ndt_anchored_mode_ = true;
    const auto& anchors = ndt_map.Anchors();
    const int64_t K = static_cast<int64_t>(anchors.size());
    const int64_t N = static_cast<int64_t>(init_gs.size());
    const double voxel_size = ndt_map.Options().voxel_size;

    // 1. 构建静态 NDT 锚点 GPU 常量表
    std::vector<float> h_mu(std::max<int64_t>(1, K) * 3, 0.0f);
    std::vector<float> h_R(std::max<int64_t>(1, K) * 9, 0.0f);
    std::vector<float> h_q(std::max<int64_t>(1, K) * 4, 0.0f);
    std::vector<float> h_bound(std::max<int64_t>(1, K) * 3, static_cast<float>(0.65 * voxel_size));
    std::vector<int8_t> h_type(std::max<int64_t>(1, K), 2);

    if (K == 0) {
        h_R[0] = h_R[4] = h_R[8] = 1.0f;
        h_q[0] = 1.0f;
    } else {
        for (int64_t k = 0; k < K; ++k) {
            const auto& a = anchors[k];
            h_mu[3 * k + 0] = static_cast<float>(a.mu.x());
            h_mu[3 * k + 1] = static_cast<float>(a.mu.y());
            h_mu[3 * k + 2] = static_cast<float>(a.mu.z());

            // Row-major 3x3 matching torch::bmm(R, local_pos.unsqueeze(2))
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    h_R[9 * k + 3 * r + c] = static_cast<float>(a.R(r, c));
                }
            }

            h_q[4 * k + 0] = static_cast<float>(a.q.w());
            h_q[4 * k + 1] = static_cast<float>(a.q.x());
            h_q[4 * k + 2] = static_cast<float>(a.q.y());
            h_q[4 * k + 3] = static_cast<float>(a.q.z());

            if (a.type == lightning::gs3d::NDTType::PLANAR) {
                float ext_uv = static_cast<float>(1.2 * voxel_size);
                h_bound[3 * k + 0] = ext_uv;
                h_bound[3 * k + 1] = ext_uv;
                h_bound[3 * k + 2] = static_cast<float>(a.normal_bound);
            } else {
                float ext = static_cast<float>(0.65 * voxel_size);
                h_bound[3 * k + 0] = ext;
                h_bound[3 * k + 1] = ext;
                h_bound[3 * k + 2] = ext;
            }
            h_type[k] = static_cast<int8_t>(a.type);
        }
    }

    int64_t K_eff = std::max<int64_t>(1, K);
    anchor_mu_ = torch::from_blob(h_mu.data(), {K_eff, 3}, torch::kFloat32).to(torch::kCUDA);
    anchor_R_ = torch::from_blob(h_R.data(), {K_eff, 3, 3}, torch::kFloat32).to(torch::kCUDA);
    anchor_q_ = torch::from_blob(h_q.data(), {K_eff, 4}, torch::kFloat32).to(torch::kCUDA);
    anchor_bound_ = torch::from_blob(h_bound.data(), {K_eff, 3}, torch::kFloat32).to(torch::kCUDA);
    anchor_type_ = torch::from_blob(h_type.data(), {K_eff}, torch::kInt8).to(torch::kCUDA);

    // 2. 初始化子高斯局部参数（若配置 skybox_points_num_ > 0，额外在远景上半球生成天空穹顶 Free 高斯，tag = -2）
    const int64_t N_sky = (skybox_points_num_ > 0 && skybox_radius_ > 10) ? static_cast<int64_t>(skybox_points_num_) : 0;
    const int64_t N_tot = N + N_sky;
    std::vector<int64_t> h_parent(N_tot, -1);
    std::vector<float> h_xyz(N_tot * 3, 0.0f);
    std::vector<float> h_color(N_tot * 3, 0.0f);
    std::vector<float> h_scale(N_tot * 3, 0.0f);
    std::vector<float> h_rot(N_tot * 4, 0.0f);
    std::vector<float> h_opac(N_tot, 0.5f);

    Eigen::Vector3d scene_center = Eigen::Vector3d::Zero();
    if (K > 0) {
        for (int64_t k = 0; k < K; ++k) scene_center += anchors[k].mu;
        scene_center /= static_cast<double>(K);
    }

    for (int64_t i = 0; i < N; ++i) {
        const auto& g = init_gs[i];
        if (g.parent_ndt_id >= 0 && g.parent_ndt_id < K) {
            int64_t k = g.parent_ndt_id;
            h_parent[i] = k;
            for (int c = 0; c < 3; ++c) {
                double b = std::max<double>(h_bound[3 * k + c], 1e-4);
                double ratio = std::clamp(g.local_offset[c] / b, -0.96, 0.96);
                h_xyz[3 * i + c] = static_cast<float>(std::atanh(ratio));
            }
        } else {
            h_parent[i] = -1;
            h_xyz[3 * i + 0] = static_cast<float>(g.pos_world.x());
            h_xyz[3 * i + 1] = static_cast<float>(g.pos_world.y());
            h_xyz[3 * i + 2] = static_cast<float>(g.pos_world.z());
        }

        h_color[3 * i + 0] = static_cast<float>(g.color_rgb.x());
        h_color[3 * i + 1] = static_cast<float>(g.color_rgb.y());
        h_color[3 * i + 2] = static_cast<float>(g.color_rgb.z());

        h_scale[3 * i + 0] = std::log(std::max(static_cast<float>(g.scale.x()), 1e-4f));
        h_scale[3 * i + 1] = std::log(std::max(static_cast<float>(g.scale.y()), 1e-4f));
        h_scale[3 * i + 2] = std::log(std::max(static_cast<float>(g.scale.z()), 1e-4f));

        // 局部旋转初始化为单位四元数 (1, 0, 0, 0) -> 自动继承父 NDT 姿态 q_anc
        h_rot[4 * i + 0] = 1.0f;
        h_opac[i] = std::clamp(g.opacity, 0.01f, 0.99f);
    }

    if (N_sky > 0) {
        // Fibonacci 上半球天空穹顶（z_dir in [-0.15, 1.0]），覆盖户外开阔天空与地平线远景，parent_ndt_idx = -2（免分裂、免裁剪）
        const double R_sky = static_cast<double>(skybox_radius_);
        const double z_min = -0.15;
        const double golden_angle = M_PI * (3.0 - std::sqrt(5.0));
        // 球冠表面积 = 2*pi*R^2*(1 - z_min)，每个高斯覆盖面积 ~ area / N_sky
        const double sky_s = std::clamp(1.65 * R_sky * std::sqrt(2.0 * (1.0 - z_min) / static_cast<double>(N_sky)),
                                        1.0, 40.0);
        const float log_sky_s = std::log(static_cast<float>(sky_s));
        for (int64_t j = 0; j < N_sky; ++j) {
            int64_t i = N + j;
            double frac = (static_cast<double>(j) + 0.5) / static_cast<double>(N_sky);
            double z_dir = z_min + (1.0 - z_min) * frac;
            double r_xy = std::sqrt(std::max(0.0, 1.0 - z_dir * z_dir));
            double theta = golden_angle * static_cast<double>(j);
            double px = scene_center.x() + R_sky * r_xy * std::cos(theta);
            double py = scene_center.y() + R_sky * r_xy * std::sin(theta);
            double pz = scene_center.z() + R_sky * z_dir;

            h_parent[i] = -2;
            h_xyz[3 * i + 0] = static_cast<float>(px);
            h_xyz[3 * i + 1] = static_cast<float>(py);
            h_xyz[3 * i + 2] = static_cast<float>(pz);
            h_color[3 * i + 0] = 0.68f;
            h_color[3 * i + 1] = 0.76f;
            h_color[3 * i + 2] = 0.86f;
            h_scale[3 * i + 0] = log_sky_s;
            h_scale[3 * i + 1] = log_sky_s;
            h_scale[3 * i + 2] = log_sky_s;
            h_rot[4 * i + 0] = 1.0f;
            h_opac[i] = 0.92f;
        }
        LOG(INFO) << "[GS3D] Added outdoor sky dome: " << N_sky << " Gaussians at R=" << R_sky
                  << "m (scale=" << sky_s << "m, center=" << scene_center.transpose() << ")";
    }

    parent_ndt_idx_ = torch::from_blob(h_parent.data(), {N_tot}, torch::kInt64).to(torch::kCUDA);

    auto colors_gpu = torch::from_blob(h_color.data(), {N_tot, 3}, torch::kFloat32).to(torch::kCUDA);
    auto fused_color = RGB2SH(colors_gpu);
    int deg_2 = (sh_degree_ + 1) * (sh_degree_ + 1);

    this->xyz_ = torch::from_blob(h_xyz.data(), {N_tot, 3}, torch::kFloat32).to(torch::kCUDA).requires_grad_();
    this->features_dc_ = fused_color.unsqueeze(1).contiguous().requires_grad_();
    this->features_rest_ =
        torch::zeros({N_tot, deg_2 - 1, 3}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))
            .requires_grad_();
    this->scaling_ =
        torch::from_blob(h_scale.data(), {N_tot, 3}, torch::kFloat32).to(torch::kCUDA).requires_grad_();
    this->rotation_ =
        torch::from_blob(h_rot.data(), {N_tot, 4}, torch::kFloat32).to(torch::kCUDA).requires_grad_();
    auto opac_gpu = torch::from_blob(h_opac.data(), {N_tot, 1}, torch::kFloat32).to(torch::kCUDA);
    this->opacity_ = general_utils::inverse_sigmoid(opac_gpu).requires_grad_();
    if (apply_exposure_) {
        torch::Tensor exposure = torch::eye(3, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
        exposure = torch::cat(
            {exposure, torch::zeros({3, 1}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA))}, 1);
        this->exposure_ = exposure.requires_grad_();
    }

    parent_kf_ids_.assign(static_cast<size_t>(N_tot), 0UL);
    skybox_points_num_ = 0;  // 天空穹顶已用 parent_ndt_idx = -2 统一管理并完整导出到 PLY

    GAUSSIAN_MODEL_TENSORS_TO_VEC
    LOG(INFO) << "[GS3D] GaussianModel initialized in NDT-Anchored mode: K=" << K << " anchors, N=" << N_tot
              << " sub-Gaussians (incl. " << N_sky << " sky dome).";
}

void GaussianModel::saveMap(const std::string& result_path) {
    fs::create_directories(result_path);
    std::string pc_path = result_path + "/point_cloud.ply";

    torch::NoGradGuard no_grad;
    torch::Tensor world_xyz = this->getXYZ();
    torch::Tensor world_rot = this->getRotation();
    auto [eff_scales, eff_opac] = this->getScalingAndOpacityWith3DFilter();
    torch::Tensor log_eff_scales = torch::log(eff_scales.clamp_min(1e-5f));
    torch::Tensor logit_eff_opac = general_utils::inverse_sigmoid(eff_opac.clamp(1e-5f, 1.0f - 1e-5f));

    torch::Tensor xyz = world_xyz.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu().contiguous();
    torch::Tensor f_dc = this->features_dc_.index({torch::indexing::Slice(skybox_points_num_)})
                             .detach()
                             .transpose(1, 2)
                             .flatten(1)
                             .contiguous()
                             .cpu();
    torch::Tensor f_rest = this->features_rest_.index({torch::indexing::Slice(skybox_points_num_)})
                               .detach()
                               .transpose(1, 2)
                               .flatten(1)
                               .contiguous()
                               .cpu();
    torch::Tensor opacities =
        logit_eff_opac.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu().contiguous();
    torch::Tensor scale =
        log_eff_scales.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu().contiguous();
    torch::Tensor rotation =
        world_rot.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu().contiguous();

    std::filebuf fb_binary;
    fb_binary.open(pc_path, std::ios::out | std::ios::binary);
    std::ostream outstream_binary(&fb_binary);

    tinyply::PlyFile result_file;

    result_file.add_properties_to_element("vertex", {"x", "y", "z"}, tinyply::Type::FLOAT32, xyz.size(0),
                                          reinterpret_cast<uint8_t*>(xyz.data_ptr<float>()), tinyply::Type::INVALID, 0);

    std::size_t n_f_dc = f_dc.size(1);
    std::vector<std::string> property_names_f_dc(n_f_dc);
    for (std::size_t i = 0; i < n_f_dc; ++i) property_names_f_dc[i] = "f_dc_" + std::to_string(i);
    result_file.add_properties_to_element("vertex", property_names_f_dc, tinyply::Type::FLOAT32, f_dc.size(0),
                                          reinterpret_cast<uint8_t*>(f_dc.data_ptr<float>()), tinyply::Type::INVALID, 0);

    std::size_t n_f_rest = f_rest.size(1);
    std::vector<std::string> property_names_f_rest(n_f_rest);
    for (std::size_t i = 0; i < n_f_rest; ++i) property_names_f_rest[i] = "f_rest_" + std::to_string(i);
    result_file.add_properties_to_element("vertex", property_names_f_rest, tinyply::Type::FLOAT32, f_rest.size(0),
                                          reinterpret_cast<uint8_t*>(f_rest.data_ptr<float>()), tinyply::Type::INVALID,
                                          0);

    result_file.add_properties_to_element("vertex", {"opacity"}, tinyply::Type::FLOAT32, opacities.size(0),
                                          reinterpret_cast<uint8_t*>(opacities.data_ptr<float>()),
                                          tinyply::Type::INVALID, 0);

    std::size_t n_scale = scale.size(1);
    std::vector<std::string> property_names_scale(n_scale);
    for (std::size_t i = 0; i < n_scale; ++i) property_names_scale[i] = "scale_" + std::to_string(i);
    result_file.add_properties_to_element("vertex", property_names_scale, tinyply::Type::FLOAT32, scale.size(0),
                                          reinterpret_cast<uint8_t*>(scale.data_ptr<float>()), tinyply::Type::INVALID,
                                          0);

    std::size_t n_rotation = rotation.size(1);
    std::vector<std::string> property_names_rotation(n_rotation);
    for (std::size_t i = 0; i < n_rotation; ++i) property_names_rotation[i] = "rot_" + std::to_string(i);
    result_file.add_properties_to_element("vertex", property_names_rotation, tinyply::Type::FLOAT32, rotation.size(0),
                                          reinterpret_cast<uint8_t*>(rotation.data_ptr<float>()),
                                          tinyply::Type::INVALID, 0);

    result_file.write(outstream_binary, true);
    fb_binary.close();

    if (planar_atlas_ && planar_atlas_->IsValid()) {
        planar_atlas_->Save(result_path + "/planar_atlas");
    }
}

void GaussianModel::trainingSetup() {
    this->sparse_optimizer_.reset(new SparseGaussianAdam(Tensor_vec_xyz_, 0.0, 1e-15));
    sparse_optimizer_->param_groups()[0].options().set_lr(position_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_feature_dc_);
    sparse_optimizer_->param_groups()[1].options().set_lr(feature_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_feature_rest_);
    sparse_optimizer_->param_groups()[2].options().set_lr(feature_lr_ / 20.0);

    sparse_optimizer_->add_param_group(Tensor_vec_opacity_);
    sparse_optimizer_->param_groups()[3].options().set_lr(opacity_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_scaling_);
    sparse_optimizer_->param_groups()[4].options().set_lr(scaling_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_rotation_);
    sparse_optimizer_->param_groups()[5].options().set_lr(rotation_lr_);

    if (apply_exposure_) {
        this->exposure_optimizer_.reset(new torch::optim::Adam(Tensor_vec_exposure_, {}));
        exposure_optimizer_->param_groups()[0].options().set_lr(exposure_lr_);
    }
}

void GaussianModel::densificationPostfix(torch::Tensor& new_xyz, torch::Tensor& new_features_dc,
                                         torch::Tensor& new_features_rest, torch::Tensor& new_opacities,
                                         torch::Tensor& new_scaling, torch::Tensor& new_rotation,
                                         const std::vector<unsigned long>& new_anchor_kfs) {
    if (new_xyz.size(0) == 0) return;

    std::vector<torch::Tensor> optimizable_tensors(6);
    std::vector<torch::Tensor> tensors_dict = {new_xyz,     new_features_dc, new_features_rest,
                                               new_opacities, new_scaling,    new_rotation};
    auto& param_groups = this->sparse_optimizer_->param_groups();
    auto& optimizer_state = this->sparse_optimizer_->get_state();

    for (int group_idx = 0; group_idx < 6; ++group_idx) {
        auto& group = param_groups[group_idx];
        assert(group.params().size() == 1);
        auto& extension_tensor = tensors_dict[group_idx];
        auto& param = group.params()[0];

        auto old_param_impl = param.unsafeGetTensorImpl();
        param = torch::cat({param, extension_tensor}, /*dim=*/0).requires_grad_();
        group.params()[0] = param;
        auto new_param_impl = param.unsafeGetTensorImpl();

        auto state_it = optimizer_state.find(old_param_impl);
        if (state_it != optimizer_state.end()) {
            auto stored_state = state_it->second;
            stored_state.exp_avg = torch::cat({stored_state.exp_avg, torch::zeros_like(extension_tensor)}, 0);
            stored_state.exp_avg_sq =
                torch::cat({stored_state.exp_avg_sq, torch::zeros_like(extension_tensor)}, 0);
            optimizer_state.erase(state_it);
            optimizer_state[new_param_impl] = stored_state;
        } else {
            State new_state;
            new_state.step = 0;
            new_state.exp_avg = torch::zeros_like(param, torch::MemoryFormat::Preserve);
            new_state.exp_avg_sq = torch::zeros_like(param, torch::MemoryFormat::Preserve);
            new_state.initialized = true;
            optimizer_state[new_param_impl] = new_state;
        }

        optimizable_tensors[group_idx] = param;
    }

    this->xyz_ = optimizable_tensors[0];
    this->features_dc_ = optimizable_tensors[1];
    this->features_rest_ = optimizable_tensors[2];
    this->opacity_ = optimizable_tensors[3];
    this->scaling_ = optimizable_tensors[4];
    this->rotation_ = optimizable_tensors[5];
    parent_kf_ids_.insert(parent_kf_ids_.end(), new_anchor_kfs.begin(), new_anchor_kfs.end());

    GAUSSIAN_MODEL_TENSORS_TO_VEC
}

void GaussianModel::densifyAndPruneNDT(const torch::Tensor& avg_grad, float grad_thresh, int64_t max_gaussians,
                                       float min_opacity, int64_t max_add_per_round,
                                       const torch::Tensor& obs_view_count,
                                       const torch::Tensor& edge_view_only) {
    torch::NoGradGuard no_grad;
    const int64_t N = xyz_.size(0);
    if (N == 0) return;

    auto& param_groups = this->sparse_optimizer_->param_groups();
    auto& optimizer_state = this->sparse_optimizer_->get_state();

    auto update_params_cat = [&](const std::vector<torch::Tensor>& ext) {
        std::vector<torch::Tensor> updated(6);
        for (int g = 0; g < 6; ++g) {
            auto& group = param_groups[g];
            auto& param = group.params()[0];
            auto old_impl = param.unsafeGetTensorImpl();
            param = torch::cat({param.detach(), ext[g]}, 0).requires_grad_();
            group.params()[0] = param;
            auto new_impl = param.unsafeGetTensorImpl();

            auto it = optimizer_state.find(old_impl);
            if (it != optimizer_state.end()) {
                auto st = it->second;
                st.exp_avg = torch::cat({st.exp_avg, torch::zeros_like(ext[g])}, 0);
                st.exp_avg_sq = torch::cat({st.exp_avg_sq, torch::zeros_like(ext[g])}, 0);
                optimizer_state.erase(it);
                optimizer_state[new_impl] = st;
            }
            updated[g] = param;
        }
        xyz_ = updated[0];
        features_dc_ = updated[1];
        features_rest_ = updated[2];
        opacity_ = updated[3];
        scaling_ = updated[4];
        rotation_ = updated[5];
        GAUSSIAN_MODEL_TENSORS_TO_VEC
    };

    auto update_params_mask = [&](const torch::Tensor& keep_mask) {
        std::vector<torch::Tensor> updated(6);
        for (int g = 0; g < 6; ++g) {
            auto& group = param_groups[g];
            auto& param = group.params()[0];
            auto old_impl = param.unsafeGetTensorImpl();
            param = param.detach().index({keep_mask}).contiguous().requires_grad_();
            group.params()[0] = param;
            auto new_impl = param.unsafeGetTensorImpl();

            auto it = optimizer_state.find(old_impl);
            if (it != optimizer_state.end()) {
                auto st = it->second;
                st.exp_avg = st.exp_avg.index({keep_mask}).contiguous();
                st.exp_avg_sq = st.exp_avg_sq.index({keep_mask}).contiguous();
                optimizer_state.erase(it);
                optimizer_state[new_impl] = st;
            }
            updated[g] = param;
        }
        xyz_ = updated[0];
        features_dc_ = updated[1];
        features_rest_ = updated[2];
        opacity_ = updated[3];
        scaling_ = updated[4];
        rotation_ = updated[5];
        parent_ndt_idx_ = parent_ndt_idx_.index({keep_mask}).contiguous();
        GAUSSIAN_MODEL_TENSORS_TO_VEC
    };

    // 1. Constrained Split/Clone (inherit parent_ndt_idx_; anisotropic tangent split on Planar edges)
    //    max_gaussians <= 0 and max_add_per_round <= 0 mean UNLIMITED (governed naturally by grad_thresh & min scale).
    int64_t added = 0;
    const bool has_total_cap = (max_gaussians > 0);
    const bool has_round_cap = (max_add_per_round > 0);
    int64_t room = std::numeric_limits<int64_t>::max();
    if (has_total_cap) room = std::min(room, max_gaussians - N);
    if (has_round_cap) room = std::min(room, max_add_per_round);

    if (room > 0) {
        // Natural geometric stopping guard: don't infinitely split sub-2mm noise dust; never split sky dome (-2)
        auto cur_scales = torch::exp(scaling_.detach());
        auto cur_max_tan = torch::maximum(cur_scales.select(1, 0), cur_scales.select(1, 1));
        auto eligible = (avg_grad >= grad_thresh) & (cur_max_tan > 0.002f) & (parent_ndt_idx_ != -2);
        auto cand_idx = torch::nonzero(eligible).squeeze(1);
        if (planar_atlas_ && planar_atlas_->IsValid() && cand_idx.size(0) > 0) {
            // Sync updated GPU alpha_atlas_ mask so wall regions that turned transparent allow 3DGS densification
            planar_atlas_->SyncAlphaMaskToCPU();
            auto cand_wxyz = this->getXYZ().detach().index_select(0, cand_idx).to(torch::kCPU).contiguous();
            auto cand_cpu = cand_idx.to(torch::kCPU).contiguous();
            const float* wp = cand_wxyz.data_ptr<float>();
            const int64_t* cp = cand_cpu.data_ptr<int64_t>();
            std::vector<int64_t> kept_cands;
            kept_cands.reserve(cand_idx.size(0));
            const double suppress_thick = std::max(0.08, planar_atlas_->Options().cull_thick_m);
            for (int64_t i = 0; i < cand_idx.size(0); ++i) {
                Eigen::Vector3d pw(wp[3 * i + 0], wp[3 * i + 1], wp[3 * i + 2]);
                if (!planar_atlas_->IsPointOnAtlas(pw, suppress_thick)) {
                    kept_cands.push_back(cp[i]);
                }
            }
            cand_idx = kept_cands.empty()
                           ? torch::empty({0}, cand_idx.options())
                           : torch::from_blob(kept_cands.data(), {static_cast<int64_t>(kept_cands.size())},
                                              torch::kInt64)
                                 .clone()
                                 .to(torch::kCUDA);
        }
        int64_t n_cand = cand_idx.size(0);
        if (n_cand > 0) {
            if (n_cand > room) {
                auto cand_grads = avg_grad.index_select(0, cand_idx);
                auto topk = std::get<1>(torch::topk(cand_grads, room));
                cand_idx = cand_idx.index_select(0, topk);
                n_cand = room;
            }

            auto new_parent = parent_ndt_idx_.index_select(0, cand_idx);
            auto safe_p = torch::clamp_min(new_parent, 0);
            auto is_planar = (new_parent >= 0) & (anchor_type_.index_select(0, safe_p) == 0);

            auto base_xyz = xyz_.detach().index_select(0, cand_idx);
            auto rnd = torch::randn_like(base_xyz);
            auto jitter = rnd * 0.025f;
            // Planar children split strictly inside tangent plane (zero normal jitter)
            jitter.select(1, 2) = torch::where(is_planar, torch::zeros_like(jitter.select(1, 2)), jitter.select(1, 2));
            auto new_xyz = (base_xyz + jitter).clamp(-3.2f, 3.2f);
            // Free Gaussians (-1) are in world coords: scale split offset proportionally to physical Gaussian scale
            // so coarse 10-35cm blind-zone blobs separate cleanly into sharp building/foliage edges!
            auto is_free = (new_parent < 0).unsqueeze(1);
            auto cand_scales = cur_scales.index_select(0, cand_idx).clamp(0.015f, 0.35f);
            auto free_xyz = base_xyz + rnd * cand_scales * 0.35f;
            new_xyz = torch::where(is_free, free_xyz, new_xyz);

            const float shrink = std::log(1.5f);
            auto base_scale = scaling_.detach().index_select(0, cand_idx);
            auto s0_phys = torch::exp(base_scale.select(1, 0));
            auto s1_phys = torch::exp(base_scale.select(1, 1));
            auto max_tan_phys = torch::maximum(s0_phys, s1_phys);
            // Split larger Gaussians (> 1.8cm); Clone finer seam Gaussians (<= 1.8cm)
            auto do_split = max_tan_phys > 0.018f;
            // For elongated Planar surfels (aspect ratio > 1.3), shrink primarily the longer tangent axis
            // so thin edge-aligned strips naturally sharpen 1-2px seams & text strokes
            auto shrink_s0 = do_split & ((~is_planar) | (s0_phys >= 0.77f * s1_phys));
            auto shrink_s1 = do_split & ((~is_planar) | (s1_phys >= 0.77f * s0_phys));
            auto new_scale = base_scale.clone();
            new_scale.select(1, 0).copy_(
                torch::where(shrink_s0, base_scale.select(1, 0) - shrink, base_scale.select(1, 0)));
            new_scale.select(1, 1).copy_(
                torch::where(shrink_s1, base_scale.select(1, 1) - shrink, base_scale.select(1, 1)));
            new_scale.select(1, 2).copy_(
                torch::where(do_split & (~is_planar), base_scale.select(1, 2) - shrink, base_scale.select(1, 2)));
            scaling_.detach().index_put_({cand_idx}, new_scale);

            auto new_fdc = features_dc_.detach().index_select(0, cand_idx).clone();
            auto new_frest = features_rest_.detach().index_select(0, cand_idx).clone();
            auto new_opac = opacity_.detach().index_select(0, cand_idx).clone();
            auto new_rot = rotation_.detach().index_select(0, cand_idx).clone();

            update_params_cat({new_xyz, new_fdc, new_frest, new_opac, new_scale, new_rot});
            parent_ndt_idx_ = torch::cat({parent_ndt_idx_, new_parent}, 0).contiguous();
            added = n_cand;
        }
    }

    // 2. Prune dead transparent Gaussians + oversized/needle floaters (protect sky dome parent_ndt_idx == -2)
    auto opac_val = torch::sigmoid(opacity_.detach()).squeeze(1);
    auto keep_mask = (opac_val >= min_opacity);
    int64_t scale_pruned_est = 0;
    if (max_gaussian_scale_ > 0.0) {
        auto cur_scales = torch::exp(scaling_.detach());
        auto max_s = std::get<0>(cur_scales.max(1));
        auto min_s = std::get<0>(cur_scales.min(1)).clamp_min(1e-5f);
        auto is_free_g = (parent_ndt_idx_ == -1);
        auto lim_free = static_cast<float>(max_gaussian_scale_);
        auto lim_anc = static_cast<float>(max_gaussian_scale_ * 0.65);
        auto max_lim = torch::where(is_free_g, torch::full_like(max_s, lim_free), torch::full_like(max_s, lim_anc));
        auto scale_ok = (max_s <= max_lim);
        if (max_gaussian_aspect_ > 0.0 && anchor_type_.defined() && anchor_type_.numel() > 0) {
            auto safe_p = torch::clamp_min(parent_ndt_idx_, 0);
            auto is_planar_g = (parent_ndt_idx_ >= 0) & (anchor_type_.index_select(0, safe_p) == 0);
            // Planar surfels are intentionally thin discs; only prune extreme needles on non-Planar Gaussians
            auto aspect_ok = is_planar_g | ((max_s / min_s) <= static_cast<float>(max_gaussian_aspect_));
            scale_ok = scale_ok & aspect_ok;
        }
        scale_pruned_est = (keep_mask & (~scale_ok) & (parent_ndt_idx_ != -2)).sum().item<int64_t>();
        keep_mask = keep_mask & scale_ok;
    }
    int64_t mv_pruned_est = 0;
    if (prune_single_view_free_ && obs_view_count.defined() && obs_view_count.numel() == N) {
        const int64_t N_cur = xyz_.size(0);
        torch::Tensor obs_full = obs_view_count;
        torch::Tensor edge_full = (edge_view_only.defined() && edge_view_only.numel() == N)
                                      ? edge_view_only
                                      : torch::zeros({N}, torch::TensorOptions().dtype(torch::kBool).device(xyz_.device()));
        if (N_cur > N) {
            auto pad_obs = torch::full({N_cur - N}, 2, obs_full.options());
            auto pad_edge = torch::zeros({N_cur - N}, edge_full.options());
            obs_full = torch::cat({obs_full, pad_obs}, 0);
            edge_full = torch::cat({edge_full, pad_edge}, 0);
        }
        // Prune FREE Gaussians that only ever contributed significantly to a SINGLE interior training view
        // across the entire multi-pass ADC window (classic single-view overfitted floaters).
        auto single_view_floater = (parent_ndt_idx_ == -1) & (obs_full == 1) & (~edge_full);
        mv_pruned_est = (keep_mask & single_view_floater).sum().item<int64_t>();
        keep_mask = keep_mask & (~single_view_floater);
    }
    keep_mask = keep_mask | (parent_ndt_idx_ == -2);
    if (planar_atlas_ && planar_atlas_->IsValid()) {
        // Also prune semi-transparent floaters sitting directly on opaque atlas planes
        auto soft_cand = torch::nonzero(keep_mask & (opac_val < 0.04f) & (parent_ndt_idx_ != -2)).squeeze(1);
        if (soft_cand.size(0) > 0) {
            auto sw_cpu = this->getXYZ().detach().index_select(0, soft_cand).to(torch::kCPU).contiguous();
            auto sc_cpu = soft_cand.to(torch::kCPU).contiguous();
            const float* wp = sw_cpu.data_ptr<float>();
            const int64_t* ip = sc_cpu.data_ptr<int64_t>();
            std::vector<int64_t> drop_ids;
            const double prune_thick = std::max(0.06, planar_atlas_->Options().cull_thick_m);
            for (int64_t i = 0; i < soft_cand.size(0); ++i) {
                Eigen::Vector3d pw(wp[3 * i + 0], wp[3 * i + 1], wp[3 * i + 2]);
                if (planar_atlas_->IsPointOnAtlas(pw, prune_thick)) {
                    drop_ids.push_back(ip[i]);
                }
            }
            if (!drop_ids.empty()) {
                auto drop_t = torch::from_blob(drop_ids.data(), {static_cast<int64_t>(drop_ids.size())}, torch::kInt64)
                                  .clone()
                                  .to(torch::kCUDA);
                keep_mask.index_fill_(0, drop_t, false);
            }
        }
    }
    int64_t kept = keep_mask.sum().item<int64_t>();
    int64_t pruned = xyz_.size(0) - kept;
    if (pruned > 0 && kept > 1000) {
        update_params_mask(keep_mask);
    } else {
        pruned = 0;
    }

    if (filter_3d_.defined() && filter_3d_.size(0) != xyz_.size(0)) {
        filter_3d_ = torch::Tensor();  // Refreshed right after ADC by compute3DFilter()
    }
    LOG(INFO) << "[GS3D-NDT] Anchored ADC: +" << added << " split, -" << pruned << " pruned (incl. " << scale_pruned_est
              << " scale/needle, " << mv_pruned_est << " single-view free) -> total N=" << xyz_.size(0);
}

void extend(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc) {
    if (dataset->pointcloud_.empty()) return;

    torch::NoGradGuard no_grad;
    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::Tensor bg = pc->white_background_ ? torch::ones({3}, gpu_f32) : torch::zeros({3}, gpu_f32);
    std::shared_ptr<Camera> viewpoint_cam = dataset->train_cameras_.back();
    auto render_pkg = render(viewpoint_cam, pc, bg, pc->apply_exposure_, true);
    torch::Tensor rendered_alpha_cpu = (1.0f - std::get<2>(render_pkg).squeeze(0)).to(torch::kCPU).contiguous();
    const float* alpha_ptr = rendered_alpha_cpu.data_ptr<float>();

    const int H = viewpoint_cam->image_height_;
    const int W = viewpoint_cam->image_width_;
    const float fx = static_cast<float>(viewpoint_cam->fx_);
    const float fy = static_cast<float>(viewpoint_cam->fy_);
    const float cx = static_cast<float>(viewpoint_cam->cx_);
    const float cy = static_cast<float>(viewpoint_cam->cy_);
    const float inv_focal = 2.0f / (fx + fy);

    const Eigen::Matrix3f R_cw = dataset->R_wc_.back().transpose().cast<float>();
    const Eigen::Vector3d& t_wc = dataset->t_wc_.back();

    // Single-pass CPU projection + flat H*W z-buffer deduplication + alpha filtering
    const int n = static_cast<int>(dataset->pointcloud_.size());
    std::vector<int> best_idx(static_cast<size_t>(H) * W, -1);
    std::vector<float> best_depth(static_cast<size_t>(H) * W, std::numeric_limits<float>::max());
    std::vector<int> touched_pixels;
    touched_pixels.reserve(std::min(n, H * W));

    for (int i = 0; i < n; ++i) {
        if (dataset->pointdepth_[i] <= 0.0f) continue;
        // Subtract t_wc in double precision first to avoid catastrophic cancellation at large world coords
        const Eigen::Vector3f p_c = R_cw * (dataset->pointcloud_[i] - t_wc).cast<float>();
        const float d = p_c.z();
        if (d <= 0.0f) continue;

        const int x = static_cast<int>(std::floor(p_c.x() * fx / d + cx));
        const int y = static_cast<int>(std::floor(p_c.y() * fy / d + cy));
        if (x < 0 || x >= W || y < 0 || y >= H) continue;

        const int pix = y * W + x;
        if (alpha_ptr[pix] >= 0.99f) continue;

        if (best_idx[pix] < 0) {
            touched_pixels.push_back(pix);
            best_idx[pix] = i;
            best_depth[pix] = d;
        } else if (d < best_depth[pix]) {
            best_idx[pix] = i;
            best_depth[pix] = d;
        }
    }

    const int num = static_cast<int>(touched_pixels.size());
    if (num > 0) {
        std::vector<float> h_xyz(static_cast<size_t>(num) * 3);
        std::vector<float> h_color(static_cast<size_t>(num) * 3);
        std::vector<float> h_scale(static_cast<size_t>(num));
        std::vector<unsigned long> new_anchors;
        new_anchors.reserve(num);

        for (int k = 0; k < num; ++k) {
            const int idx = best_idx[touched_pixels[k]];
            const auto& pt_w = dataset->pointcloud_[idx];
            const auto& col = dataset->pointcolor_[idx];
            h_xyz[3 * k + 0] = static_cast<float>(pt_w.x());
            h_xyz[3 * k + 1] = static_cast<float>(pt_w.y());
            h_xyz[3 * k + 2] = static_cast<float>(pt_w.z());
            h_color[3 * k + 0] = static_cast<float>(RGB2SH(col.x()));
            h_color[3 * k + 1] = static_cast<float>(RGB2SH(col.y()));
            h_color[3 * k + 2] = static_cast<float>(RGB2SH(col.z()));
            const float d_rsp = dataset->pointdepth_[idx];
            h_scale[k] = std::log(std::max(1e-4f, static_cast<float>(pc->scaling_scale_) * d_rsp * inv_focal));
            new_anchors.push_back(dataset->point_anchor_kf_[idx]);
        }

        const int deg_2 = (pc->sh_degree_ + 1) * (pc->sh_degree_ + 1);
        torch::Tensor fused_point_cloud = torch::from_blob(h_xyz.data(), {num, 3}, torch::kFloat32).to(torch::kCUDA);
        torch::Tensor features_dc =
            torch::from_blob(h_color.data(), {num, 1, 3}, torch::kFloat32).to(torch::kCUDA);
        torch::Tensor features_rest = torch::zeros({num, deg_2 - 1, 3}, gpu_f32);
        torch::Tensor scales =
            torch::from_blob(h_scale.data(), {num, 1}, torch::kFloat32).to(torch::kCUDA).repeat({1, 3});
        torch::Tensor rots = torch::zeros({num, 4}, gpu_f32);
        rots.index({torch::indexing::Slice(), 0}) = 1;
        torch::Tensor opacities = general_utils::inverse_sigmoid(0.1f * torch::ones({num, 1}, gpu_f32));

        pc->densificationPostfix(fused_point_cloud, features_dc, features_rest, opacities, scales, rots,
                                 new_anchors);
    }

    dataset->pointcloud_.clear();
    dataset->pointcolor_.clear();
    dataset->pointdepth_.clear();
    dataset->point_anchor_kf_.clear();
}

static void decayOptList(int max_iters, const int train_camera_num, const std::shared_ptr<Dataset>& dataset,
                         const std::vector<int>& all_list, std::vector<int>& opt_list) {
    Eigen::Vector3d t0 = dataset->t_wc_[0];
    double dist = (dataset->t_wc_.back() - t0).norm();
    if (dist > 120.0) {
        max_iters /= 2;
        opt_list.clear();
        std::random_device rd;
        std::mt19937 gen(rd());
        int split = train_camera_num * 2 / 3;
        int half = max_iters / 2;
        std::sample(all_list.begin(), all_list.begin() + split, std::back_inserter(opt_list), std::min(half, split),
                    gen);
        std::sample(all_list.begin() + split, all_list.end(), std::back_inserter(opt_list),
                    std::min(half, train_camera_num - split), gen);
    }
}

double optimize(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc) {
    pc->t_start_ = std::chrono::steady_clock::now();
    std::vector<int> opt_list;
    int max_iters = pc->max_iters_;

    int train_camera_num = static_cast<int>(dataset->train_cameras_.size());
    if (train_camera_num == 0) return 0.0;

    std::vector<int> all_list(train_camera_num);
    std::iota(all_list.begin(), all_list.end(), 0);

    std::random_device rd;
    std::mt19937 gen(rd());
    if (train_camera_num <= max_iters) {
        opt_list = all_list;
    } else {
        std::sample(all_list.begin(), all_list.end(), std::back_inserter(opt_list), max_iters, gen);
    }
    if (pc->iteration_decay_) decayOptList(max_iters, train_camera_num, dataset, all_list, opt_list);
    std::shuffle(opt_list.begin(), opt_list.end(), gen);
    pc->t_end_ = std::chrono::steady_clock::now();
    pc->t_optlist_ += std::chrono::duration<double>(pc->t_end_ - pc->t_start_).count();

    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::Tensor bg = pc->white_background_ ? torch::ones({3}, gpu_f32) : torch::zeros({3}, gpu_f32);
    torch::Tensor updated_acc =
        torch::zeros({}, torch::TensorOptions().dtype(torch::kInt64).device(torch::kCUDA));

    const float lambda_dssim = static_cast<float>(pc->lambda_dssim_);
    const float lambda_depth = static_cast<float>(pc->lambda_depth_);
    const int64_t num_gaussians = pc->xyz_.size(0);

    for (int idx : opt_list) {
        const std::shared_ptr<Camera>& viewpoint_cam = dataset->train_cameras_[idx];
        auto gt_image = viewpoint_cam->original_image_.to(torch::kCUDA, /*non_blocking=*/true);
        auto gt_depth = viewpoint_cam->original_depth_.to(torch::kCUDA, /*non_blocking=*/true);

        auto render_pkg = render(viewpoint_cam, pc, bg, pc->apply_exposure_);
        auto rendered_image = std::get<0>(render_pkg);
        auto rendered_depth = std::get<1>(render_pkg);
        auto Ll1 = loss_utils::l1_loss(rendered_image, gt_image);
        torch::Tensor rendered_image_unsq = rendered_image.unsqueeze(0);
        torch::Tensor gt_image_unsq = gt_image.unsqueeze(0);
        torch::Tensor ssim_value = loss_utils::fused_ssim(rendered_image_unsq, gt_image_unsq);
        auto loss = (1.0f - lambda_dssim) * Ll1 + lambda_dssim * (1.0f - ssim_value);
        if (pc->optimize_depth_) {
            // Pure-GPU masked depth L1 avoids per-iter mask.any().item<bool>() stall and 0*NaN propagation
            auto mask = (gt_depth > 0.0f) & (rendered_depth > 0.0f);
            auto denom = mask.to(torch::kFloat32).sum().clamp_min(1.0f);
            auto masked_l1 = torch::where(mask, torch::abs(rendered_depth - gt_depth), 0.0f);
            loss = loss + lambda_depth * (masked_l1.sum() / denom);
        }

        loss.backward();

        auto visible = std::get<4>(render_pkg);
        updated_acc += visible.sum();
        pc->sparse_optimizer_->set_visibility_and_N(visible, num_gaussians);
        pc->sparse_optimizer_->step();
        pc->sparse_optimizer_->zero_grad(true);
        if (pc->apply_exposure_) {
            pc->exposure_optimizer_->step();
            pc->exposure_optimizer_->zero_grad(true);
        }
    }

    const double updated_num = static_cast<double>(updated_acc.item<int64_t>());
    return updated_num / static_cast<double>(opt_list.size());
}

namespace {

// Build safe LiDAR free-space carving cutoff depth [H, W] on GPU:
// excludes sky/dynamic masks and 3x3 depth-discontinuity edges so thin foreground structures are never carved.
torch::Tensor buildFreespaceCutDepth(const torch::Tensor& lidar_depth, const torch::Tensor& sky_mask,
                                     const torch::Tensor& dyn_mask, float margin_m) {
    if (!lidar_depth.defined() || lidar_depth.numel() == 0) return torch::Tensor();
    torch::NoGradGuard no_grad;
    namespace F = torch::nn::functional;
    auto d = (lidar_depth.dim() == 3) ? lidar_depth.squeeze(0) : lidar_depth;  // [H, W]
    auto d4 = d.unsqueeze(0).unsqueeze(0);                                     // [1, 1, H, W]

    auto valid = (d > 0.5f) & (d < 50.0f);
    // 3x3 neighborhood max & min (replace invalid <= 0.3 with sentinel so boundary pixels are automatically masked out)
    auto d_pad = F::pad(d4, F::PadFuncOptions({1, 1, 1, 1}).mode(torch::kReplicate));
    auto d_max = F::max_pool2d(d_pad, F::MaxPool2dFuncOptions(3).stride(1)).squeeze(0).squeeze(0);
    auto d_for_min = torch::where(d > 0.3f, d, torch::full_like(d, 0.0f));
    auto d_min_pad = F::pad((-d_for_min).unsqueeze(0).unsqueeze(0), F::PadFuncOptions({1, 1, 1, 1}).mode(torch::kReplicate));
    auto d_min = (-F::max_pool2d(d_min_pad, F::MaxPool2dFuncOptions(3).stride(1))).squeeze(0).squeeze(0);

    // Every 3x3 neighbor must be valid (> 0.3) and depth jump within 3x3 must be smooth
    auto edge_tol = torch::clamp_min(0.06f * d, 0.35f);
    auto safe = valid & (d_min > 0.3f) & ((d_max - d_min) <= edge_tol);
    if (sky_mask.defined() && sky_mask.numel() == d.numel()) {
        auto sm = (sky_mask.dim() == 3) ? sky_mask.squeeze(0) : sky_mask;
        safe = safe & (sm < 0.5f);
    }
    if (dyn_mask.defined() && dyn_mask.numel() == d.numel()) {
        auto dm = (dyn_mask.dim() == 3) ? dyn_mask.squeeze(0) : dyn_mask;
        safe = safe & (dm < 0.5f);
    }
    auto eff_margin = torch::clamp_min(0.03f * d, margin_m);
    auto d_cut = torch::clamp_min(d - eff_margin, 0.0f);
    return torch::where(safe, d_cut, torch::zeros_like(d)).contiguous();
}

}  // namespace

ExtrinsicCalibResult calibrateExtrinsicPrepass(const std::shared_ptr<Dataset>& dataset,
                                               std::shared_ptr<GaussianModel>& pc, int prepass_views) {
    ExtrinsicCalibResult out;
    const int n_cams = static_cast<int>(dataset->train_cameras_.size());
    if (n_cams < 4 || prepass_views <= 0 || !pc || pc->xyz_.size(0) == 0) return out;

    const auto t0 = std::chrono::steady_clock::now();
    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::Tensor bg = pc->white_background_ ? torch::ones({3}, gpu_f32) : torch::zeros({3}, gpu_f32);

    const int batch_size = std::clamp(pc->offline_batch_size_, 1, std::max(1, std::min(8, n_cams)));
    const int target_views = std::max(prepass_views, std::min(n_cams * 4, 2400));
    const int total_steps = std::max(1, (target_views + batch_size - 1) / batch_size);
    const double lr_scale = std::sqrt(static_cast<double>(batch_size));

    // Preload camera 6D twists
    std::vector<float> h_twists(n_cams * 6, 0.0f);
    for (int i = 0; i < n_cams; ++i) {
        const auto& tw = dataset->train_cameras_[i]->cam_twist_6d_;
        for (int k = 0; k < 6; ++k) h_twists[6 * i + k] = static_cast<float>(tw[k]);
    }
    torch::Tensor cam_twists_gpu = torch::from_blob(h_twists.data(), {n_cams, 6}, torch::kFloat32).clone().cuda();

    // Global 7-DoF spatio-temporal calibration parameters (6-DoF extrinsic + 1-DoF time offset)
    // Pure RGB + SSIM + locked NDT anchors (NO static lidar_depth fighting pose convergence!)
    torch::Tensor ext_delta_6d = torch::zeros({6}, gpu_f32).requires_grad_();
    torch::Tensor dt_img = torch::zeros({1}, gpu_f32).requires_grad_();
    torch::optim::Adam ext_opt(std::vector<torch::Tensor>{ext_delta_6d, dt_img}, pc->extrinsic_lr_ * 1.4 * lr_scale);

    const int orig_sh_deg = pc->sh_degree_;
    pc->sh_degree_ = std::min(1, orig_sh_deg);
    pc->sparse_optimizer_->param_groups()[0].options().set_lr(pc->position_lr_ * 0.5 * lr_scale);
    pc->sparse_optimizer_->param_groups()[1].options().set_lr(pc->feature_lr_ * lr_scale);
    pc->sparse_optimizer_->param_groups()[2].options().set_lr((pc->feature_lr_ / 20.0) * lr_scale);
    pc->sparse_optimizer_->param_groups()[3].options().set_lr(pc->opacity_lr_ * lr_scale);
    pc->sparse_optimizer_->param_groups()[4].options().set_lr(pc->scaling_lr_ * 0.5 * lr_scale);
    pc->sparse_optimizer_->param_groups()[5].options().set_lr(pc->rotation_lr_ * 0.5 * lr_scale);

    const int ext_warmup_views = std::min(std::max(120, n_cams / 2), target_views / 5);
    const float lambda_dssim = static_cast<float>(pc->lambda_dssim_);
    const float inv_bs = 1.0f / static_cast<float>(batch_size);

    std::mt19937 gen(123);
    std::vector<int> queue(n_cams);
    std::iota(queue.begin(), queue.end(), 0);
    std::shuffle(queue.begin(), queue.end(), gen);
    size_t qpos = 0;

    int views_seen = 0;
    for (int step = 1; step <= total_steps; ++step) {
        double frac = static_cast<double>(step - 1) / std::max(1, total_steps - 1);
        ext_opt.param_groups()[0].options().set_lr(pc->extrinsic_lr_ * 1.4 * lr_scale * std::pow(0.15, frac));
        const bool use_ext = (views_seen >= ext_warmup_views);

        torch::Tensor batch_visible;
        for (int b = 0; b < batch_size; ++b) {
            if (qpos >= queue.size()) {
                std::shuffle(queue.begin(), queue.end(), gen);
                qpos = 0;
            }
            const int cam_idx = queue[qpos++];
            const auto& cam = dataset->train_cameras_[cam_idx];
            auto gt_image = cam->original_image_.to(torch::kCUDA, /*non_blocking=*/true);

            torch::Tensor active_delta;
            if (use_ext) {
                active_delta = ext_delta_6d - dt_img * cam_twists_gpu.select(0, cam_idx);
            }
            auto render_pkg = render(cam, pc, bg, false, false, 1.0f, active_delta);
            auto rendered_image = std::get<0>(render_pkg);
            auto visible = std::get<4>(render_pkg);

            // Mask sky & dynamic objects so calibration aligns purely on rigid static structure
            torch::Tensor ignore_2d;
            if (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) {
                ignore_2d = (cam->sky_mask_.to(torch::kCUDA, true) >= 0.5f);
            }
            if (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0) {
                auto dm = (cam->dynamic_mask_.to(torch::kCUDA, true) >= 0.5f);
                ignore_2d = ignore_2d.defined() ? (ignore_2d | dm) : dm;
            }
            torch::Tensor rgb_pred = rendered_image;
            if (ignore_2d.defined()) {
                auto valid3 = (~ignore_2d).unsqueeze(0).expand_as(rendered_image);
                rgb_pred = torch::where(valid3, rendered_image, gt_image);
            }

            auto [Ll1_edge, L_grad] = loss_utils::edge_weighted_l1_and_grad_loss(rgb_pred, gt_image, 0.8f);
            auto r_unsq = rgb_pred.unsqueeze(0);
            auto g_unsq = gt_image.unsqueeze(0);
            auto ssim_val = loss_utils::fused_ssim(r_unsq, g_unsq);
            auto loss = (1.0f - lambda_dssim) * Ll1_edge + lambda_dssim * (1.0f - ssim_val) + 0.05f * L_grad;
            auto scaled_loss = (batch_size > 1) ? (loss * inv_bs) : loss;
            scaled_loss.backward();

            batch_visible = batch_visible.defined() ? (batch_visible | visible) : visible;
            views_seen++;
        }

        pc->sparse_optimizer_->set_visibility_and_N(batch_visible, pc->xyz_.size(0));
        pc->sparse_optimizer_->step();
        pc->sparse_optimizer_->zero_grad(true);
        if (use_ext) {
            ext_opt.step();
            ext_opt.zero_grad(true);
            torch::NoGradGuard no_grad;
            ext_delta_6d.index({torch::indexing::Slice(0, 3)}).clamp_(-0.052f, 0.052f);
            ext_delta_6d.index({torch::indexing::Slice(3, 6)}).clamp_(-0.15f, 0.15f);
            dt_img.clamp_(-0.08f, 0.08f);
        }
    }

    pc->sh_degree_ = orig_sh_deg;
    {
        torch::NoGradGuard no_grad;
        auto d_cpu = ext_delta_6d.detach().cpu();
        auto acc = d_cpu.accessor<float, 1>();
        out.d_omega = Eigen::Vector3d(acc[0], acc[1], acc[2]);
        out.d_trans = Eigen::Vector3d(acc[3], acc[4], acc[5]);
        out.dt_img = static_cast<double>(dt_img.detach().cpu().item<float>());
    }
    const double rot_deg = out.d_omega.norm() * 180.0 / M_PI;
    const double trans_cm = out.d_trans.norm() * 100.0;
    const double dt_ms = std::abs(out.dt_img) * 1000.0;
    out.significant = (rot_deg > 0.05 || trans_cm > 0.5 || dt_ms > 0.8);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    LOG(INFO) << "[GS3D-NDT] Pre-pass 7-DoF calibration (" << views_seen << " views in " << std::fixed
              << std::setprecision(1) << elapsed << "s): rot=" << std::setprecision(3) << rot_deg << " deg ("
              << (out.d_omega.transpose() * 180.0 / M_PI) << "), trans=" << trans_cm << " cm ("
              << (out.d_trans.transpose() * 100.0) << "), dt_img=" << std::setprecision(2) << (out.dt_img * 1000.0)
              << " ms -> significant=" << (out.significant ? "YES (re-projecting Stage-1)" : "NO");
    return out;
}

void optimizeOfflineNDT(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc, int total_iters,
                        const std::string& save_path) {
    const int n_cams = static_cast<int>(dataset->train_cameras_.size());
    if (n_cams == 0 || total_iters <= 0) return;

    const auto t_opt_begin = std::chrono::steady_clock::now();
    auto gpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA);
    torch::Tensor bg = pc->white_background_ ? torch::ones({3}, gpu_f32) : torch::zeros({3}, gpu_f32);

    // -------------------------------------------------------------------------
    // 1. Adaptive Large-Scale View-Render Budget & Multi-View Mini-Batch Setup
    // -------------------------------------------------------------------------
    int target_views = total_iters;
    if (pc->offline_min_passes_per_view_ > 0.0) {
        const int min_views = static_cast<int>(std::ceil(static_cast<double>(n_cams) * pc->offline_min_passes_per_view_));
        target_views = std::max(target_views, min_views);
    }
    if (pc->offline_max_total_iters_ > 0) {
        target_views = std::min(target_views, pc->offline_max_total_iters_);
    }
    const int batch_size = std::clamp(pc->offline_batch_size_, 1, std::max(1, std::min(16, n_cams)));
    const int total_steps = std::max(1, (target_views + batch_size - 1) / batch_size);
    const int actual_target_views = total_steps * batch_size;
    const double lr_scale = std::sqrt(static_cast<double>(batch_size));

    // Preload training images, depths & masks to GPU when total footprint fits within min(8 GiB, 25% free VRAM)
    int64_t total_cache_bytes = 0;
    for (const auto& cam : dataset->train_cameras_) {
        total_cache_bytes += cam->original_image_.nbytes() + cam->original_depth_.nbytes();
        if (cam->lidar_depth_.defined()) total_cache_bytes += cam->lidar_depth_.nbytes();
        if (cam->sky_mask_.defined()) total_cache_bytes += cam->sky_mask_.nbytes();
        if (cam->dynamic_mask_.defined()) total_cache_bytes += cam->dynamic_mask_.nbytes();
    }
    int64_t max_gpu_cache_bytes = 8LL * 1024 * 1024 * 1024;
    size_t free_vram = 0, total_vram = 0;
    if (cudaMemGetInfo(&free_vram, &total_vram) == cudaSuccess) {
        max_gpu_cache_bytes = std::min(max_gpu_cache_bytes, static_cast<int64_t>(free_vram / 4));
    }
    const bool preload_gpu = (total_cache_bytes <= max_gpu_cache_bytes);
    std::vector<torch::Tensor> gpu_images;
    std::vector<torch::Tensor> gpu_depths;
    std::vector<torch::Tensor> gpu_lidar_depths;
    std::vector<torch::Tensor> gpu_sky_masks;
    std::vector<torch::Tensor> gpu_dyn_masks;
    if (preload_gpu) {
        gpu_images.resize(n_cams);
        gpu_depths.resize(n_cams);
        gpu_lidar_depths.resize(n_cams);
        gpu_sky_masks.resize(n_cams);
        gpu_dyn_masks.resize(n_cams);
        for (int i = 0; i < n_cams; ++i) {
            gpu_images[i] = dataset->train_cameras_[i]->original_image_.to(torch::kCUDA, /*non_blocking=*/true);
            gpu_depths[i] = dataset->train_cameras_[i]->original_depth_.to(torch::kCUDA, /*non_blocking=*/true);
            if (dataset->train_cameras_[i]->lidar_depth_.defined()) {
                gpu_lidar_depths[i] = dataset->train_cameras_[i]->lidar_depth_.to(torch::kCUDA, /*non_blocking=*/true);
            }
            if (dataset->train_cameras_[i]->sky_mask_.defined()) {
                gpu_sky_masks[i] = dataset->train_cameras_[i]->sky_mask_.to(torch::kCUDA, /*non_blocking=*/true);
            }
            if (dataset->train_cameras_[i]->dynamic_mask_.defined()) {
                gpu_dyn_masks[i] = dataset->train_cameras_[i]->dynamic_mask_.to(torch::kCUDA, /*non_blocking=*/true);
            }
        }
        LOG(INFO) << "[GS3D-NDT] Preloaded " << n_cams << " training views to GPU ("
                  << (static_cast<double>(total_cache_bytes) / (1024.0 * 1024.0)) << " MB)";
    } else {
        LOG(INFO) << "[GS3D-NDT] Streaming " << n_cams << " training views from pinned CPU RAM ("
                  << (static_cast<double>(total_cache_bytes) / (1024.0 * 1024.0)) << " MB > GPU cache cap "
                  << (static_cast<double>(max_gpu_cache_bytes) / (1024.0 * 1024.0)) << " MB)";
    }

    // -------------------------------------------------------------------------
    // 2. Spatial Trajectory Density + Texture/Gradient/Blur Prior + Spatial Blocking
    // -------------------------------------------------------------------------
    std::mt19937 gen(42);
    std::vector<double> view_grads(n_cams, 1.0);
    std::vector<double> view_lumas(n_cams, 0.5);
    std::vector<double> view_sharpness(n_cams, 1.0);
    std::vector<double> view_ang_vel(n_cams, 0.0);
    {
        torch::NoGradGuard no_grad;
        for (int i = 0; i < n_cams; ++i) {
            torch::Tensor img = preload_gpu ? gpu_images[i] : dataset->train_cameras_[i]->original_image_.cuda();
            auto gx = img.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None)}) -
                      img.index({torch::indexing::Slice(), torch::indexing::Slice(), torch::indexing::Slice(0, -1)});
            auto gy = img.index({torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None), torch::indexing::Slice()}) -
                      img.index({torch::indexing::Slice(), torch::indexing::Slice(0, -1), torch::indexing::Slice()});
            auto luma = img.mean();
            double g_val = 0.5 * (gx.abs().mean().item<double>() + gy.abs().mean().item<double>());
            double l_val = luma.item<double>();
            view_lumas[i] = l_val;
            view_grads[i] = g_val * std::sqrt(std::max(0.02, l_val));

            // 2nd-order Laplacian sharpness proxy (sensitive to motion blur) + instantaneous angular velocity
            auto gray = 0.299f * img.select(0, 0) + 0.587f * img.select(0, 1) + 0.114f * img.select(0, 2);
            auto lap = 4.0f * gray.slice(0, 1, -1).slice(1, 1, -1) - gray.slice(0, 0, -2).slice(1, 1, -1) -
                       gray.slice(0, 2, gray.size(0)).slice(1, 1, -1) - gray.slice(0, 1, -1).slice(1, 0, -2) -
                       gray.slice(0, 1, -1).slice(1, 2, gray.size(1));
            view_sharpness[i] = lap.abs().mean().item<double>();
            view_ang_vel[i] = dataset->train_cameras_[i]->cam_twist_6d_.head<3>().norm();
        }
    }
    std::vector<double> sorted_grads = view_grads;
    std::sort(sorted_grads.begin(), sorted_grads.end());
    const double med_grad = std::max(1e-6, sorted_grads[n_cams / 2]);
    std::vector<double> sorted_sharp = view_sharpness;
    std::sort(sorted_sharp.begin(), sorted_sharp.end());
    const double med_sharp = std::max(1e-6, sorted_sharp[n_cams / 2]);
    std::vector<double> grad_weights(n_cams, 1.0);
    std::vector<bool> is_blurry_or_fast(n_cams, false);
    int blurry_cnt = 0;
    for (int i = 0; i < n_cams; ++i) {
        double lo_w = (view_lumas[i] > 0.15) ? 0.70 : 0.35;
        double hi_w = (view_lumas[i] > 0.15) ? 1.60 : 3.00;
        grad_weights[i] = std::clamp(view_grads[i] / med_grad, lo_w, hi_w);
        if (pc->blur_downweight_ && (view_sharpness[i] < 0.55 * med_sharp || view_ang_vel[i] > 0.45)) {
            is_blurry_or_fast[i] = true;
            grad_weights[i] *= 0.45;
            blurry_cnt++;
        }
    }
    if (pc->blur_downweight_ && blurry_cnt > 0) {
        LOG(INFO) << "[GS3D-NDT] Blur/fast-turn guard flagged " << blurry_cnt << "/" << n_cams
                  << " train views (downweighted & excluded from hard-view boosting).";
    }

    // Compute camera world centers & forward directions for spatial density & block partitioning
    std::vector<Eigen::Vector3d> cam_pos(n_cams, Eigen::Vector3d::Zero());
    std::vector<Eigen::Vector3d> cam_fwd(n_cams, Eigen::Vector3d::UnitZ());
    for (int i = 0; i < n_cams; ++i) {
        const auto& cam = dataset->train_cameras_[i];
        Eigen::Matrix3d R_wc = cam->R_cw_.transpose();
        cam_pos[i] = -R_wc * cam->t_cw_;
        cam_fwd[i] = R_wc.col(2).normalized();
    }

    // Inverse local trajectory density weight: boosts sparse fast-moving segments, down-weights stationary clusters
    std::vector<double> spatial_weights(n_cams, 1.0);
    if (n_cams >= 6) {
        const int k_nn = std::min(4, n_cams - 1);
        std::vector<double> local_spacing(n_cams, 1.0);
        const int stride_j = (n_cams > 4000) ? std::max(1, n_cams / 2000) : 1;
        for (int i = 0; i < n_cams; ++i) {
            std::array<double, 4> best_d = {1e9, 1e9, 1e9, 1e9};
            auto consider = [&](int j) {
                if (j == i) return;
                double dp = (cam_pos[i] - cam_pos[j]).norm();
                double cos_a = std::clamp(cam_fwd[i].dot(cam_fwd[j]), -1.0, 1.0);
                double d_pose = dp + 1.5 * (1.0 - cos_a);
                if (d_pose < best_d[k_nn - 1]) {
                    best_d[k_nn - 1] = d_pose;
                    for (int m = k_nn - 1; m > 0 && best_d[m] < best_d[m - 1]; --m) {
                        std::swap(best_d[m], best_d[m - 1]);
                    }
                }
            };
            if (stride_j == 1) {
                for (int j = 0; j < n_cams; ++j) consider(j);
            } else {
                const int win = 200;
                for (int j = std::max(0, i - win); j <= std::min(n_cams - 1, i + win); ++j) consider(j);
                for (int j = 0; j < n_cams; j += stride_j) consider(j);
            }
            double sum_d = 0.0;
            for (int m = 0; m < k_nn; ++m) sum_d += best_d[m];
            local_spacing[i] = sum_d / static_cast<double>(k_nn);
        }
        std::vector<double> sorted_sp = local_spacing;
        std::sort(sorted_sp.begin(), sorted_sp.end());
        const double med_sp = std::max(1e-4, sorted_sp[n_cams / 2]);
        for (int i = 0; i < n_cams; ++i) {
            spatial_weights[i] = std::clamp(local_spacing[i] / med_sp, 0.50, 2.00);
        }
    }

    std::vector<double> prior_weights(n_cams, 1.0);
    double min_w = 1e9, max_w = 0.0;
    for (int i = 0; i < n_cams; ++i) {
        prior_weights[i] = std::clamp(grad_weights[i] * spatial_weights[i], 0.40, 2.50);
        min_w = std::min(min_w, prior_weights[i]);
        max_w = std::max(max_w, prior_weights[i]);
    }

    // Partition training cameras into XY spatial blocks so multi-view batches share frustum overlap on large scenes
    std::vector<std::vector<int>> spatial_blocks;
    std::vector<int> cam_to_block(n_cams, 0);
    if (pc->offline_spatial_block_size_ > 0.0 && n_cams >= 16) {
        const double bsz = pc->offline_spatial_block_size_;
        std::unordered_map<int64_t, int> key_to_blk;
        for (int i = 0; i < n_cams; ++i) {
            int64_t gx = static_cast<int64_t>(std::floor(cam_pos[i].x() / bsz));
            int64_t gy = static_cast<int64_t>(std::floor(cam_pos[i].y() / bsz));
            int64_t key = (gx << 32) ^ (gy & 0xffffffffLL);
            auto it = key_to_blk.find(key);
            if (it == key_to_blk.end()) {
                int bid = static_cast<int>(spatial_blocks.size());
                key_to_blk[key] = bid;
                spatial_blocks.push_back({i});
            } else {
                spatial_blocks[it->second].push_back(i);
            }
        }
        // Merge tiny boundary blocks (< max(8, batch_size*2)) into spatially nearest neighbor block
        const size_t min_blk_sz = static_cast<size_t>(std::max(8, batch_size * 2));
        while (spatial_blocks.size() > 1) {
            int small_idx = -1;
            size_t small_sz = min_blk_sz;
            for (size_t b = 0; b < spatial_blocks.size(); ++b) {
                if (spatial_blocks[b].size() < small_sz) {
                    small_sz = spatial_blocks[b].size();
                    small_idx = static_cast<int>(b);
                }
            }
            if (small_idx < 0) break;
            Eigen::Vector2d c_small = Eigen::Vector2d::Zero();
            for (int ci : spatial_blocks[small_idx]) c_small += cam_pos[ci].head<2>();
            c_small /= static_cast<double>(spatial_blocks[small_idx].size());

            int best_nb = -1;
            double best_dist = 1e18;
            for (size_t b = 0; b < spatial_blocks.size(); ++b) {
                if (static_cast<int>(b) == small_idx) continue;
                Eigen::Vector2d c_b = Eigen::Vector2d::Zero();
                for (int ci : spatial_blocks[b]) c_b += cam_pos[ci].head<2>();
                c_b /= static_cast<double>(spatial_blocks[b].size());
                double d = (c_b - c_small).norm();
                if (d < best_dist) {
                    best_dist = d;
                    best_nb = static_cast<int>(b);
                }
            }
            if (best_nb < 0) break;
            spatial_blocks[best_nb].insert(spatial_blocks[best_nb].end(), spatial_blocks[small_idx].begin(),
                                           spatial_blocks[small_idx].end());
            spatial_blocks.erase(spatial_blocks.begin() + small_idx);
        }
        for (size_t b = 0; b < spatial_blocks.size(); ++b) {
            for (int ci : spatial_blocks[b]) cam_to_block[ci] = static_cast<int>(b);
        }
    } else {
        spatial_blocks.resize(1);
        spatial_blocks[0].resize(n_cams);
        std::iota(spatial_blocks[0].begin(), spatial_blocks[0].end(), 0);
    }

    size_t min_blk = n_cams, max_blk = 0;
    for (const auto& blk : spatial_blocks) {
        min_blk = std::min(min_blk, blk.size());
        max_blk = std::max(max_blk, blk.size());
    }
    LOG(INFO) << "[GS3D-NDT] Large-scale sampler: " << spatial_blocks.size() << " spatial block(s) (size ["
              << min_blk << ", " << max_blk << "], block_size=" << pc->offline_spatial_block_size_
              << "m), prior weight range [" << std::fixed << std::setprecision(2) << min_w << ", " << max_w
              << "], hard_view_ratio=" << pc->offline_hard_view_ratio_;

    // Stratified epoch-shuffled queue + online loss-aware hard-view importance sampler
    std::vector<int> epoch_queue;
    epoch_queue.reserve(n_cams);
    size_t queue_pos = 0;
    int epoch_idx = 0;
    std::vector<double> view_ema_loss(n_cams, -1.0);
    std::vector<double> active_hard_weights = prior_weights;
    std::discrete_distribution<int> hard_dist(active_hard_weights.begin(), active_hard_weights.end());
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    auto refill_epoch_queue = [&]() {
        epoch_queue.clear();
        // Every 4th epoch (including epoch 0): global shuffle for cross-block & global calibration sync.
        // Other epochs: block-coherent shuffle so multi-view batches observe overlapping 3D geometry.
        if (spatial_blocks.size() <= 1 || (epoch_idx % 4 == 0)) {
            epoch_queue.resize(n_cams);
            std::iota(epoch_queue.begin(), epoch_queue.end(), 0);
            std::shuffle(epoch_queue.begin(), epoch_queue.end(), gen);
        } else {
            std::vector<int> blk_order(spatial_blocks.size());
            std::iota(blk_order.begin(), blk_order.end(), 0);
            std::shuffle(blk_order.begin(), blk_order.end(), gen);
            for (int b : blk_order) {
                std::vector<int> local_v = spatial_blocks[b];
                std::shuffle(local_v.begin(), local_v.end(), gen);
                epoch_queue.insert(epoch_queue.end(), local_v.begin(), local_v.end());
            }
        }
        queue_pos = 0;

        // Refresh online loss-aware hard-view weights once per epoch (zero per-iter overhead)
        std::vector<double> observed_losses;
        observed_losses.reserve(n_cams);
        for (int i = 0; i < n_cams; ++i) {
            if (view_ema_loss[i] > 0.0) observed_losses.push_back(view_ema_loss[i]);
        }
        if (observed_losses.size() >= static_cast<size_t>(std::max(1, n_cams / 2))) {
            std::sort(observed_losses.begin(), observed_losses.end());
            const double med_l = std::max(1e-5, observed_losses[observed_losses.size() / 2]);
            for (int i = 0; i < n_cams; ++i) {
                double raw_ratio = (view_ema_loss[i] > 0.0) ? (view_ema_loss[i] / med_l) : 1.0;
                // Exclude motion-blurred / fast-turning frames from hard-view boosting, and softly cap extreme outliers
                // (> 2.4x median loss) so unmasked moving vehicles or blur frames aren't oversampled into floaters.
                double l_ratio = is_blurry_or_fast[i]
                                     ? std::clamp(raw_ratio, 0.30, 0.85)
                                     : ((raw_ratio > 2.40) ? 1.60 : std::clamp(raw_ratio, 0.50, 2.40));
                active_hard_weights[i] = prior_weights[i] * std::pow(l_ratio, 0.75);
            }
            hard_dist = std::discrete_distribution<int>(active_hard_weights.begin(), active_hard_weights.end());
        }
        ++epoch_idx;
    };
    refill_epoch_queue();

    // -------------------------------------------------------------------------
    // 3. View-Count Scaled Schedule (invariant to n_cams and batch_size)
    // -------------------------------------------------------------------------
    const float lambda_dssim = static_cast<float>(pc->lambda_dssim_);
    const float lambda_depth_init = static_cast<float>(pc->lambda_depth_);
    const float lambda_lidar_init = static_cast<float>(pc->lambda_lidar_depth_);
    const float lambda_sky_empty = static_cast<float>(pc->lambda_sky_empty_);
    const float lambda_distortion_init = static_cast<float>(pc->lambda_distortion_);
    const float lambda_freespace_init = static_cast<float>(pc->lambda_freespace_);
    const float freespace_margin = static_cast<float>(pc->freespace_margin_);
    const float lambda_sh_reg = static_cast<float>(pc->lambda_sh_reg_);
    const float lambda_free_opacity = static_cast<float>(pc->lambda_free_opacity_);
    constexpr float kHuberDelta = 0.25f;
    constexpr float kLambdaFlat = 0.012f;
    constexpr float kBetaEdge = 0.8f;
    constexpr float kLambdaGrad = 0.05f;
    // ADC interval = ~2 full passes through the scene (never truncated below n_cams on large maps!)
    const int kDensifyIntervalViews =
        std::clamp(n_cams * 2, 500, std::max(1000, actual_target_views / 10));
    const int kDensifyStartViews = std::max(500, kDensifyIntervalViews);
    const int kDensifyUntilViews = static_cast<int>(actual_target_views * 0.65);
    int next_densify_views = kDensifyStartViews;
    const int64_t kMaxGaussians = static_cast<int64_t>(pc->offline_max_gaussians_);  // <= 0: unlimited
    const int64_t kMaxAddPerRound = (kMaxGaussians > 0) ? 50000 : 0;                 // 0: unlimited per round
    const float kGradThresh = pc->use_abs_grad_ ? static_cast<float>(pc->abs_grad_thresh_) : 0.00017f;
    constexpr float kMinOpacity = 0.005f;

    const int kExtWarmupViews =
        std::clamp(static_cast<int>(std::ceil(n_cams * 1.5)), 300, std::max(300, actual_target_views / 15));
    const int kFramePoseWarmupViews =
        std::clamp(n_cams * 4, 1000, std::max(1000, actual_target_views / 8));
    const int kExpWarmupViews =
        std::clamp(n_cams * 4, 1000, std::max(1000, actual_target_views / 8));

    LOG(INFO) << "[GS3D-NDT] Schedule: target_views=" << actual_target_views << " (" << std::fixed
              << std::setprecision(1) << (static_cast<double>(actual_target_views) / std::max(1, n_cams))
              << " passes/view, batch_size=" << batch_size << ", steps=" << total_steps << ", lr_scale="
              << std::setprecision(2) << lr_scale << "), ADC=[" << kDensifyStartViews << ", " << kDensifyUntilViews
              << "] every " << kDensifyIntervalViews << " views, warmup(ext/fp/exp)=" << kExtWarmupViews << "/"
              << kFramePoseWarmupViews << "/" << kExpWarmupViews << ", max_gs=" << kMaxGaussians;

    const int target_sh_degree = pc->sh_degree_;
    const double lr_pos_init = pc->position_lr_ * lr_scale;
    const double lr_pos_final = pc->position_lr_ * 0.10 * lr_scale;
    const double lr_scale_init = pc->scaling_lr_ * lr_scale;
    const double lr_scale_final = pc->scaling_lr_ * 0.30 * lr_scale;
    // Scale non-decayed Gaussian param groups consistently with batch_size (restored at exit)
    pc->sparse_optimizer_->param_groups()[1].options().set_lr(pc->feature_lr_ * lr_scale);
    pc->sparse_optimizer_->param_groups()[2].options().set_lr((pc->feature_lr_ / 20.0) * lr_scale);
    pc->sparse_optimizer_->param_groups()[3].options().set_lr(pc->opacity_lr_ * lr_scale);
    pc->sparse_optimizer_->param_groups()[5].options().set_lr(pc->rotation_lr_ * lr_scale);

    // Preload camera instantaneous 6D twists [M, 6] on GPU for global 1-DoF time-offset calibration
    std::vector<float> h_twists(n_cams * 6, 0.0f);
    for (int i = 0; i < n_cams; ++i) {
        const auto& tw = dataset->train_cameras_[i]->cam_twist_6d_;
        for (int k = 0; k < 6; ++k) h_twists[6 * i + k] = static_cast<float>(tw[k]);
    }
    torch::Tensor cam_twists_gpu = torch::from_blob(h_twists.data(), {n_cams, 6}, torch::kFloat32).clone().cuda();

    std::vector<double> train_timestamps(n_cams, 0.0);
    for (int i = 0; i < n_cams; ++i) {
        train_timestamps[i] = dataset->train_cameras_[i]->timestamp_;
    }

    // 1. Per-Frame Exposure: either 3D Bilateral Grid [M, 12, G_l, G_h, G_w] or global Affine [M, 3, 4],
    //    both initialized to exact identity [I_3 | 0] and projected zero-mean for canonical SH albedo.
    const bool use_bilagrid_mode = (pc->apply_exposure_ && pc->use_bilateral_grid_);
    torch::Tensor per_frame_exp;
    torch::Tensor exp_m, exp_v, exp_step;
    torch::Tensor per_frame_bilagrid;
    torch::Tensor eye_bg;
    torch::Tensor bg_m, bg_v, bg_step;
    torch::Tensor eye_3x4 =
        torch::cat({torch::eye(3, torch::kFloat32), torch::zeros({3, 1}, torch::kFloat32)}, 1).cuda();
    if (use_bilagrid_mode) {
        const int64_t gl = pc->bilagrid_w_;
        const int64_t gh = pc->bilagrid_y_;
        const int64_t gw = pc->bilagrid_x_;
        eye_bg = eye_3x4.reshape({12, 1, 1, 1}).expand({12, gl, gh, gw}).contiguous();
        per_frame_bilagrid = eye_bg.unsqueeze(0).repeat({n_cams, 1, 1, 1, 1}).clone().requires_grad_();
        bg_m = torch::zeros_like(per_frame_bilagrid);
        bg_v = torch::zeros_like(per_frame_bilagrid);
        bg_step = torch::zeros({n_cams}, torch::kFloat32).cuda();
        LOG(INFO) << "[GS3D-NDT] Per-frame 3D Bilateral Grid ENABLED: [" << n_cams << ", 12, " << gl << ", " << gh
                  << ", " << gw << "] (lr=" << pc->bilagrid_lr_ << ", tv=" << pc->bilagrid_tv_weight_
                  << ", temp=" << pc->bilagrid_temp_weight_ << ")";
    } else if (pc->apply_exposure_) {
        per_frame_exp = eye_3x4.unsqueeze(0).repeat({n_cams, 1, 1}).clone().requires_grad_();
        exp_m = torch::zeros_like(per_frame_exp);
        exp_v = torch::zeros_like(per_frame_exp);
        exp_step = torch::zeros({n_cams}, torch::kFloat32).cuda();
    }

    // 2. Locked-NDT Global Spatio-Temporal Calibration Refinement (7 global physical params + optional per-frame delta)
    torch::Tensor ext_delta_6d;
    torch::Tensor dt_img;
    std::unique_ptr<torch::optim::Adam> ext_opt;
    if (pc->refine_extrinsic_) {
        ext_delta_6d = torch::zeros({6}, torch::kFloat32).cuda().requires_grad_();
        dt_img = torch::zeros({1}, torch::kFloat32).cuda().requires_grad_();
        ext_opt = std::make_unique<torch::optim::Adam>(std::vector<torch::Tensor>{ext_delta_6d, dt_img},
                                                       pc->extrinsic_lr_ * lr_scale);
    }
    torch::Tensor frame_delta_6d;
    torch::Tensor fp_m, fp_v, fp_step;
    if (pc->refine_cam_poses_) {
        frame_delta_6d = torch::zeros({n_cams, 6}, torch::kFloat32).cuda().requires_grad_();
        fp_m = torch::zeros_like(frame_delta_6d);
        fp_v = torch::zeros_like(frame_delta_6d);
        fp_step = torch::zeros({n_cams}, torch::kFloat32).cuda();
    }

    auto row_sparse_adam_step = [](torch::Tensor& param, torch::Tensor& m, torch::Tensor& v,
                                   torch::Tensor& step_cnt, double lr) {
        if (!param.grad().defined()) return;
        torch::NoGradGuard no_grad;
        constexpr float kBeta1 = 0.9f;
        constexpr float kBeta2 = 0.999f;
        constexpr float kEps = 1e-8f;
        auto g = param.grad();
        auto flat_g = g.reshape({g.size(0), -1});
        auto idx = torch::nonzero(flat_g.abs().sum(1) > 0.0f).squeeze(1);
        if (idx.numel() > 0) {
            auto g_sub = g.index_select(0, idx);
            auto m_sub = m.index_select(0, idx) * kBeta1 + g_sub * (1.0f - kBeta1);
            auto v_sub = v.index_select(0, idx) * kBeta2 + g_sub * g_sub * (1.0f - kBeta2);
            auto t_sub = step_cnt.index_select(0, idx) + 1.0f;
            m.index_copy_(0, idx, m_sub);
            v.index_copy_(0, idx, v_sub);
            step_cnt.index_copy_(0, idx, t_sub);

            std::vector<int64_t> bshape(g_sub.dim(), 1);
            bshape[0] = idx.size(0);
            auto bc1 = (1.0f - torch::pow(kBeta1, t_sub)).view(bshape);
            auto bc2 = (1.0f - torch::pow(kBeta2, t_sub)).view(bshape);
            auto step_sz = static_cast<float>(lr) / bc1;
            auto denom = torch::sqrt(v_sub / bc2) + kEps;
            auto updated = param.index_select(0, idx) - step_sz * (m_sub / denom);
            param.index_copy_(0, idx, updated);
        }
        param.grad().zero_();
    };

    auto build_planar_mask = [&]() -> torch::Tensor {
        if (!pc->ndt_anchored_mode_ || !pc->parent_ndt_idx_.defined() || pc->parent_ndt_idx_.numel() == 0) {
            return torch::Tensor();
        }
        auto safe_idx = torch::clamp_min(pc->parent_ndt_idx_, 0);
        return (pc->parent_ndt_idx_ >= 0) & (pc->anchor_type_.index_select(0, safe_idx) == 0);
    };

    // Initialize 3D Mip-Splatting smoothing filter before training loop
    pc->compute3DFilter(dataset->train_cameras_);

    torch::Tensor is_planar = build_planar_mask();
    torch::Tensor grad_accum = torch::zeros({pc->xyz_.size(0)}, torch::kFloat32).cuda();
    torch::Tensor grad_count = torch::zeros({pc->xyz_.size(0)}, torch::kFloat32).cuda();
    torch::Tensor obs_view_count = torch::zeros({pc->xyz_.size(0)}, torch::kInt32).cuda();
    torch::Tensor last_obs_cam_id = torch::full({pc->xyz_.size(0)}, -1, torch::kInt32).cuda();
    torch::Tensor edge_view_seen = torch::zeros({pc->xyz_.size(0)}, torch::kBool).cuda();

    // -------------------------------------------------------------------------
    // 4. Built-in Training Curve & Read-Only Val-PSNR Telemetry (zero leakage)
    // -------------------------------------------------------------------------
    std::ofstream curve_csv;
    if (!save_path.empty()) {
        std::filesystem::create_directories(save_path);
        curve_csv.open(save_path + "/training_curve.csv", std::ios::out | std::ios::trunc);
        if (curve_csv.is_open()) {
            curve_csv << "step,views_seen,passes,sh_degree,num_gaussians,ema_loss,ema_l1,ema_ssim,ema_depth,"
                         "train_psnr,val_psnr,elapsed_s\n";
        }
    }

    // Build evenly strided monitoring subsets (max 24 train + 24 test views, read-only)
    std::vector<int> eval_train_ids, eval_test_ids;
    const int n_test = static_cast<int>(dataset->test_cameras_.size());
    constexpr int kEvalSubCount = 24;
    if (pc->offline_eval_interval_ >= 0) {
        int tr_n = std::min(kEvalSubCount, n_cams);
        for (int k = 0; k < tr_n; ++k) {
            eval_train_ids.push_back((tr_n == 1) ? 0 : (k * (n_cams - 1)) / (tr_n - 1));
        }
        int te_n = std::min(kEvalSubCount, n_test);
        for (int k = 0; k < te_n; ++k) {
            eval_test_ids.push_back((te_n == 1) ? 0 : (k * (n_test - 1)) / (te_n - 1));
        }
    }

    const int eval_step_interval = (pc->offline_eval_interval_ < 0)
                                       ? (total_steps + 1)
                                       : ((pc->offline_eval_interval_ > 0)
                                              ? std::max(1, pc->offline_eval_interval_ / batch_size)
                                              : std::max(1, total_steps / 10));

    auto eval_subset_psnr = [&](bool use_ext_now, bool use_fp_now, bool use_exp_now) -> std::pair<double, double> {
        torch::NoGradGuard no_grad;
        double tr_psnr = 0.0, te_psnr = 0.0;
        for (int idx : eval_train_ids) {
            const auto& cam = dataset->train_cameras_[idx];
            torch::Tensor gt = preload_gpu ? gpu_images[idx] : cam->original_image_.cuda();
            torch::Tensor d6;
            if (use_ext_now) {
                d6 = ext_delta_6d - dt_img * cam_twists_gpu.select(0, idx);
                if (use_fp_now) d6 = d6 + frame_delta_6d.select(0, idx);
            } else if (use_fp_now) {
                d6 = frame_delta_6d.select(0, idx);
            }
            torch::Tensor e34 = (use_exp_now && !use_bilagrid_mode) ? per_frame_exp.select(0, idx) : torch::Tensor();
            torch::Tensor bg_g = (use_exp_now && use_bilagrid_mode) ? per_frame_bilagrid.select(0, idx) : torch::Tensor();
            auto r_img = std::get<0>(render(cam, pc, bg, use_exp_now, false, 1.0f, d6, e34, bg_g)).clamp(0.0f, 1.0f);
            auto gt_c = gt.clamp(0.0f, 1.0f);
            const bool use_m_tr =
                (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) ||
                (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0);
            if (use_m_tr) {
                auto valid_2d = torch::ones({r_img.size(1), r_img.size(2)},
                                            torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
                if (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) {
                    auto sm = preload_gpu ? gpu_sky_masks[idx] : cam->sky_mask_.cuda();
                    valid_2d = valid_2d & (sm < 0.5f);
                }
                if (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0) {
                    auto dm = preload_gpu ? gpu_dyn_masks[idx] : cam->dynamic_mask_.cuda();
                    valid_2d = valid_2d & (dm < 0.5f);
                }
                auto fg_m = valid_2d.unsqueeze(0).expand_as(r_img);
                auto fg_cnt = fg_m.to(torch::kFloat32).sum().clamp_min(1.0f);
                auto fg_mse = (torch::where(fg_m, (r_img - gt_c).pow(2), 0.0f).sum() / fg_cnt).clamp_min(1e-10f);
                tr_psnr += (10.0 * std::log10(1.0 / fg_mse.item<double>()));
            } else {
                tr_psnr += loss_utils::psnr(r_img, gt_c).mean().item<double>();
            }
        }
        if (!eval_train_ids.empty()) tr_psnr /= static_cast<double>(eval_train_ids.size());

        for (int idx : eval_test_ids) {
            const auto& cam = dataset->test_cameras_[idx];
            auto gt = cam->original_image_.cuda().clamp(0.0f, 1.0f);
            // Leak-free timestamp interpolation of train frame_delta_6d & per_frame_exp
            int i0 = 0, i1 = 0;
            float alpha = 0.0f;
            auto it = std::lower_bound(train_timestamps.begin(), train_timestamps.end(), cam->timestamp_);
            if (it == train_timestamps.begin()) {
                i0 = i1 = 0;
                alpha = 0.0f;
            } else if (it == train_timestamps.end()) {
                i0 = i1 = n_cams - 1;
                alpha = 0.0f;
            } else {
                i1 = static_cast<int>(it - train_timestamps.begin());
                i0 = i1 - 1;
                double denom = train_timestamps[i1] - train_timestamps[i0];
                alpha = (denom > 1e-6) ? static_cast<float>(std::clamp((cam->timestamp_ - train_timestamps[i0]) / denom,
                                                                       0.0, 1.0))
                                       : 0.0f;
            }
            torch::Tensor d6;
            if (use_ext_now) {
                float tw_arr[6];
                for (int k = 0; k < 6; ++k) tw_arr[k] = static_cast<float>(cam->cam_twist_6d_[k]);
                auto tw_t = torch::from_blob(tw_arr, {6}, torch::kFloat32).clone().cuda();
                d6 = ext_delta_6d - dt_img * tw_t;
                if (use_fp_now) {
                    auto fp_i = (1.0f - alpha) * frame_delta_6d.select(0, i0) + alpha * frame_delta_6d.select(0, i1);
                    d6 = d6 + fp_i;
                }
            } else if (use_fp_now) {
                d6 = (1.0f - alpha) * frame_delta_6d.select(0, i0) + alpha * frame_delta_6d.select(0, i1);
            }
            torch::Tensor e34;
            torch::Tensor bg_g;
            if (use_exp_now) {
                if (use_bilagrid_mode) {
                    bg_g = (1.0f - alpha) * per_frame_bilagrid.select(0, i0) + alpha * per_frame_bilagrid.select(0, i1);
                } else {
                    e34 = (1.0f - alpha) * per_frame_exp.select(0, i0) + alpha * per_frame_exp.select(0, i1);
                }
            }
            auto r_img = std::get<0>(render(cam, pc, bg, use_exp_now, false, 1.0f, d6, e34, bg_g)).clamp(0.0f, 1.0f);
            const bool use_m_te =
                (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) ||
                (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0);
            if (use_m_te) {
                auto valid_2d = torch::ones({r_img.size(1), r_img.size(2)},
                                            torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
                if (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) {
                    valid_2d = valid_2d & (cam->sky_mask_.cuda() < 0.5f);
                }
                if (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0) {
                    valid_2d = valid_2d & (cam->dynamic_mask_.cuda() < 0.5f);
                }
                auto fg_m = valid_2d.unsqueeze(0).expand_as(r_img);
                auto fg_cnt = fg_m.to(torch::kFloat32).sum().clamp_min(1.0f);
                auto fg_mse = (torch::where(fg_m, (r_img - gt).pow(2), 0.0f).sum() / fg_cnt).clamp_min(1e-10f);
                te_psnr += (10.0 * std::log10(1.0 / fg_mse.item<double>()));
            } else {
                te_psnr += loss_utils::psnr(r_img, gt).mean().item<double>();
            }
        }
        if (!eval_test_ids.empty()) te_psnr /= static_cast<double>(eval_test_ids.size());
        return {tr_psnr, te_psnr};
    };

    // -------------------------------------------------------------------------
    // 5. Main Large-Scale Optimization Loop
    // -------------------------------------------------------------------------
    const int sh_step_views = std::max(800, actual_target_views / 12);
    const bool has_planar_atlas = (pc->planar_atlas_ && pc->planar_atlas_->IsValid());
    if (has_planar_atlas) {
        pc->planar_atlas_->ResetOptimizerState();
        LOG(INFO) << "[GS3D-NDT] Joint PlanarAtlas optimization ENABLED (visibility-masked Adam): "
                  << pc->planar_atlas_->NumPlanes() << " Super-Planes (" << pc->planar_atlas_->AtlasWidth() << "x"
                  << pc->planar_atlas_->AtlasHeight() << ", area=" << pc->planar_atlas_->TotalAreaM2() << " m^2)";
    }
    // Per-channel clamp limits for 3D Bilateral Grid [3x4]:
    // Allow +/-0.22 diagonal gain & +/-0.18 bias for exposure/WB, but strictly cap off-diagonal
    // cross-channel mixing (R<->G<->B) at +/-0.08 to prevent purple/green hue shifts against PlanarAtlas.
    torch::Tensor bg_delta_lim;
    if (use_bilagrid_mode) {
        const float lim_vals[12] = {0.22f, 0.08f, 0.08f, 0.18f,
                                    0.08f, 0.22f, 0.08f, 0.18f,
                                    0.08f, 0.08f, 0.22f, 0.18f};
        bg_delta_lim = torch::from_blob(const_cast<float*>(lim_vals), {1, 12, 1, 1, 1}, torch::kFloat32)
                           .clone()
                           .cuda();
    }
    int views_seen = 0;
    bool ema_init = false;
    double ema_loss = 0.0, ema_l1 = 0.0, ema_ssim = 0.0, ema_depth = 0.0;
    std::vector<int> batch_cam_ids(batch_size, 0);

    for (int step = 1; step <= total_steps; ++step) {
        // Progressive SH degree schedule (0 -> 1 -> 2 -> 3 over first 25% of view renders)
        int active_sh = target_sh_degree;
        if (actual_target_views >= 6000) {
            active_sh = std::min(target_sh_degree, views_seen / sh_step_views);
        }
        pc->sh_degree_ = active_sh;

        // Exponential decay on position, scaling, and camera/exposure LRs
        double t = static_cast<double>(step - 1) / std::max(1, total_steps - 1);
        double cur_pos_lr = lr_pos_init * std::pow(lr_pos_final / std::max(1e-8, lr_pos_init), t);
        double cur_scale_lr = lr_scale_init * std::pow(lr_scale_final / std::max(1e-8, lr_scale_init), t);
        pc->sparse_optimizer_->param_groups()[0].options().set_lr(cur_pos_lr);
        pc->sparse_optimizer_->param_groups()[4].options().set_lr(cur_scale_lr);
        if (ext_opt) {
            double cur_ext_lr = pc->extrinsic_lr_ * lr_scale * std::pow(0.1, t);
            ext_opt->param_groups()[0].options().set_lr(cur_ext_lr);
        }
        double atlas_lr_mult = 0.0;
        if (has_planar_atlas) {
            atlas_lr_mult = (0.15 + 0.85 * 0.5 * (1.0 + std::cos(M_PI * t))) * lr_scale;
        }
        const double cur_fp_lr = pc->cam_pose_lr_ * lr_scale * std::pow(0.1, t);
        const double cur_exp_lr = pc->exposure_lr_ * lr_scale * std::pow(0.1, t);
        const double cur_bg_lr = pc->bilagrid_lr_ * lr_scale * std::pow(0.15, t);

        const bool use_ext = (pc->refine_extrinsic_ && views_seen >= kExtWarmupViews);
        const bool use_fp = (pc->refine_cam_poses_ && views_seen >= kFramePoseWarmupViews);
        const bool use_exp = (pc->apply_exposure_ && views_seen >= kExpWarmupViews);

        // Select a mini-batch of `batch_size` views (75% epoch-shuffled backbone + 25% hard-view importance)
        const bool use_hard_batch =
            (epoch_idx >= 2 && pc->offline_hard_view_ratio_ > 0.0 && uni01(gen) < pc->offline_hard_view_ratio_);
        if (use_hard_batch) {
            int anchor_v = hard_dist(gen);
            batch_cam_ids[0] = anchor_v;
            const auto& blk = spatial_blocks[cam_to_block[anchor_v]];
            if (batch_size > 1) {
                std::uniform_int_distribution<size_t> blk_uni(0, blk.size() - 1);
                for (int b = 1; b < batch_size; ++b) {
                    int cand = blk[blk_uni(gen)];
                    for (int retry = 0; retry < 3; ++retry) {
                        bool dup = false;
                        for (int p = 0; p < b; ++p) {
                            if (batch_cam_ids[p] == cand) {
                                dup = true;
                                break;
                            }
                        }
                        if (!dup) break;
                        cand = blk[blk_uni(gen)];
                    }
                    batch_cam_ids[b] = cand;
                }
            }
        } else {
            for (int b = 0; b < batch_size; ++b) {
                if (queue_pos >= epoch_queue.size()) {
                    refill_epoch_queue();
                }
                batch_cam_ids[b] = epoch_queue[queue_pos++];
            }
        }

        const float inv_bs = 1.0f / static_cast<float>(batch_size);
        const bool track_adc = (views_seen <= kDensifyUntilViews);
        torch::Tensor batch_visible;
        double step_loss_acc = 0.0, step_l1_acc = 0.0, step_ssim_acc = 0.0, step_depth_acc = 0.0;

        for (int b = 0; b < batch_size; ++b) {
            const int cam_idx = batch_cam_ids[b];
            const auto& cam = dataset->train_cameras_[cam_idx];
            torch::Tensor gt_image =
                preload_gpu ? gpu_images[cam_idx] : cam->original_image_.to(torch::kCUDA, /*non_blocking=*/true);
            torch::Tensor gt_depth =
                preload_gpu ? gpu_depths[cam_idx] : cam->original_depth_.to(torch::kCUDA, /*non_blocking=*/true);
            torch::Tensor lidar_depth;
            if (preload_gpu) {
                lidar_depth = gpu_lidar_depths[cam_idx];
            } else if (cam->lidar_depth_.defined()) {
                lidar_depth = cam->lidar_depth_.to(torch::kCUDA, /*non_blocking=*/true);
            }
            torch::Tensor sky_mask;
            if (preload_gpu) {
                sky_mask = gpu_sky_masks[cam_idx];
            } else if (cam->sky_mask_.defined()) {
                sky_mask = cam->sky_mask_.to(torch::kCUDA, /*non_blocking=*/true);
            }
            torch::Tensor dyn_mask;
            if (preload_gpu) {
                dyn_mask = gpu_dyn_masks[cam_idx];
            } else if (cam->dynamic_mask_.defined()) {
                dyn_mask = cam->dynamic_mask_.to(torch::kCUDA, /*non_blocking=*/true);
            }

            // Compose active camera-space 6D pose delta: dxi = ext_delta_6d - dt_img * twist_c + frame_delta
            torch::Tensor active_delta;
            if (use_ext) {
                active_delta = ext_delta_6d - dt_img * cam_twists_gpu.select(0, cam_idx);
                if (use_fp) {
                    active_delta = active_delta + frame_delta_6d.select(0, cam_idx);
                }
            } else if (use_fp) {
                active_delta = frame_delta_6d.select(0, cam_idx);
            }

            torch::Tensor active_exp;
            torch::Tensor active_bg;
            if (use_exp) {
                if (use_bilagrid_mode) {
                    active_bg = per_frame_bilagrid.select(0, cam_idx);
                } else {
                    active_exp = per_frame_exp.select(0, cam_idx);
                }
            }

            torch::Tensor fs_cut_depth;
            const bool use_freespace_now =
                (pc->optimize_depth_ && lambda_freespace_init > 0.0f && views_seen >= kExtWarmupViews &&
                 lidar_depth.defined() && lidar_depth.numel() > 0);
            if (use_freespace_now) {
                fs_cut_depth = buildFreespaceCutDepth(lidar_depth, sky_mask, dyn_mask, freespace_margin);
            }
            const bool track_mv = (track_adc && pc->prune_single_view_free_);

            auto render_pkg =
                render(cam, pc, bg, use_exp, false, 1.0f, active_delta, active_exp, active_bg, fs_cut_depth, track_mv);
            auto rendered_image = std::get<0>(render_pkg);
            auto rendered_depth_raw = std::get<1>(render_pkg);
            auto rendered_depth =
                (rendered_depth_raw.dim() == 3) ? rendered_depth_raw.squeeze(0) : rendered_depth_raw;
            auto rendered_T_raw = std::get<2>(render_pkg);
            auto rendered_T = (rendered_T_raw.dim() == 3) ? rendered_T_raw.squeeze(0) : rendered_T_raw;
            auto screenspace_pts = std::get<3>(render_pkg);
            auto visible = std::get<4>(render_pkg);
            auto rendered_distortion = std::get<6>(render_pkg);
            auto rendered_freespace = std::get<7>(render_pkg);
            auto view_max_weight = std::get<8>(render_pkg);
            if (track_adc && screenspace_pts.requires_grad() && !screenspace_pts.is_leaf()) {
                screenspace_pts.retain_grad();
            }
            if (track_mv && view_max_weight.defined() && view_max_weight.numel() == obs_view_count.size(0)) {
                torch::NoGradGuard no_grad;
                auto hit = (view_max_weight > 0.04f);
                auto new_v = hit & (last_obs_cam_id != cam_idx);
                obs_view_count.add_(new_v.to(torch::kInt32));
                last_obs_cam_id = torch::where(hit, torch::full_like(last_obs_cam_id, cam_idx), last_obs_cam_id);
                if (cam_idx == 0 || cam_idx == n_cams - 1) {
                    edge_view_seen = edge_view_seen | hit;
                }
            }

            // Sky-free + pedestrian-free supervision (decoupled from 11x11 Fused-SSIM to prevent roofline darkening):
            //   1. Foreground photometric loss (Ll1_edge + 11x11 Fused-SSIM + L_grad):
            //      Mask BOTH sky_bool and dyn_bool with detached gt_image so 11x11 SSIM and edge-weighted L1 never
            //      see an artificial black cliff along bright building rooflines or treetops (which otherwise darkens
            //      a 5px foreground silhouette band).
            //   2. Dedicated per-pixel Sky-Black + Sky-Empty loss strictly on eroded interior sky (pure_sky_eroded):
            //      - Per-pixel L1(rendered_image, 0) crushes any colorful/purple/white SH floaters in the sky;
            //      - Per-pixel (1 - rendered_T) physically prunes floater opacity to 0 rather than painting black blobs;
            //      - Zero 11x11 spatial cross-bleed into foreground rooftops/foliage, and ZERO penalty on pedestrians.
            const bool has_sky_tensor = (sky_mask.defined() && sky_mask.numel() == rendered_depth.numel());
            const bool has_dyn_tensor = (dyn_mask.defined() && dyn_mask.numel() == rendered_depth.numel());
            torch::Tensor sky_bool;
            torch::Tensor dyn_bool;
            torch::Tensor pure_sky;
            torch::Tensor pure_sky_eroded;
            torch::Tensor ignore_rgb_2d;
            if (has_sky_tensor) sky_bool = (sky_mask >= 0.5f);
            if (has_dyn_tensor) dyn_bool = (dyn_mask >= 0.5f);

            if (pc->mask_sky_ && has_sky_tensor) {
                ignore_rgb_2d = sky_bool;
                pure_sky = has_dyn_tensor ? (sky_bool & (~dyn_bool)) : sky_bool;
                pure_sky_eroded = pure_sky;
                const int erode_r = pc->sky_empty_erode_px_;
                if (erode_r > 0) {
                    namespace F = torch::nn::functional;
                    auto neg = (1.0f - pure_sky.to(torch::kFloat32)).unsqueeze(0).unsqueeze(0);
                    auto padded = F::pad(neg, F::PadFuncOptions({erode_r, erode_r, erode_r, erode_r})
                                                  .mode(torch::kReplicate));
                    auto dilated_fg = F::max_pool2d(padded, F::MaxPool2dFuncOptions(2 * erode_r + 1).stride(1));
                    pure_sky_eroded = ((1.0f - dilated_fg).squeeze(0).squeeze(0) > 0.5f);
                }
            }
            if (pc->mask_dynamic_ && has_dyn_tensor) {
                ignore_rgb_2d = ignore_rgb_2d.defined() ? (ignore_rgb_2d | dyn_bool) : dyn_bool;
            }

            torch::Tensor rgb_pred = rendered_image;
            if (ignore_rgb_2d.defined()) {
                auto valid_mask_3 = (~ignore_rgb_2d).unsqueeze(0).expand_as(rendered_image);
                // Replace masked sky/pedestrian pixels with detached GT so 11x11 Fused-SSIM has clean borders & 0 grad
                rgb_pred = torch::where(valid_mask_3, rendered_image, gt_image);
            }

            // Edge-weighted L1 + 1-pixel discrete gradient consistency + Fused-SSIM (strictly on static foreground)
            auto [Ll1_edge, L_grad] = loss_utils::edge_weighted_l1_and_grad_loss(rgb_pred, gt_image, kBetaEdge);
            auto rendered_unsq = rgb_pred.unsqueeze(0);
            auto gt_unsq = gt_image.unsqueeze(0);
            auto ssim_val = loss_utils::fused_ssim(rendered_unsq, gt_unsq);
            auto rgb_loss = (1.0f - lambda_dssim) * Ll1_edge + lambda_dssim * (1.0f - ssim_val) + kLambdaGrad * L_grad;
            auto loss = rgb_loss;

            // Dedicated per-pixel black-sky RGB + empty-sky transmittance loss normalized by total image pixels (H*W)
            // so per-pixel sky gradient stays 1:1 balanced with foreground L1 regardless of sky fraction (2% vs 30%),
            // eliminating colorful sky floaters without ever overpowering or eating building rooflines / tree twigs!
            if (pc->mask_sky_ && has_sky_tensor && lambda_sky_empty > 0.0f) {
                auto sky_f = pure_sky_eroded.to(torch::kFloat32);
                const float total_pix = static_cast<float>(std::max<int64_t>(1, rendered_T.numel()));
                auto sky_l1_rgb = (rendered_image.abs() * sky_f.unsqueeze(0)).sum() / (total_pix * 3.0f);
                auto sky_alpha_pen = ((1.0f - rendered_T) * sky_f).sum() / total_pix;
                loss = loss + (1.0f - lambda_dssim) * sky_l1_rgb + lambda_sky_empty * sky_alpha_pen;
            }

            float dep_scalar = 0.0f;
            if (pc->optimize_depth_) {
                const bool use_dual_tier = (lambda_lidar_init > 0.0f && lidar_depth.defined() &&
                                            lidar_depth.numel() == rendered_depth.numel());
                if (use_dual_tier) {
                    // Tier-1: Exact 5cm LiDAR / Planar metric depth supervision (Log-Depth + Huber, gentle decay)
                    auto lidar_mask = (lidar_depth > 0.3f) & (lidar_depth < 55.0f) & (rendered_depth > 0.1f) &
                                      (rendered_depth < 120.0f);
                    if (has_sky_tensor) lidar_mask = lidar_mask & (~sky_bool);
                    if (pc->mask_dynamic_ && has_dyn_tensor) lidar_mask = lidar_mask & (~dyn_bool);
                    auto log_diff = torch::abs(torch::log(rendered_depth.clamp_min(0.1f)) -
                                               torch::log(lidar_depth.clamp_min(0.1f)));
                    auto abs_diff = torch::abs(rendered_depth - lidar_depth);
                    auto huber_elem = torch::where(abs_diff < kHuberDelta, 0.5f * abs_diff * abs_diff,
                                                   kHuberDelta * (abs_diff - 0.5f * kHuberDelta));
                    auto tier1_elem = torch::where(lidar_mask, 0.65f * log_diff + 0.35f * huber_elem, 0.0f);
                    auto lidar_cnt = lidar_mask.to(torch::kFloat32).sum();
                    auto lidar_term = tier1_elem.sum() / lidar_cnt.clamp_min(1.0f);
                    auto has_lidar = (lidar_cnt > 0.5f).to(torch::kFloat32);
                    float cur_lambda_lidar = lambda_lidar_init * (1.0f - 0.40f * static_cast<float>(t));
                    loss = loss + (cur_lambda_lidar * has_lidar) * lidar_term;
                    dep_scalar = lidar_term.detach().item<float>();

                    // Tier-2: Dense PromptDA prior ONLY on non-LiDAR, non-sky, non-dynamic pixels (weak Log-Depth guidance)
                    if (lambda_depth_init > 0.0f) {
                        auto pda_mask = (lidar_depth <= 0.05f) & (gt_depth > 0.3f) & (gt_depth < 45.0f) &
                                        (rendered_depth > 0.1f) & (rendered_depth < 120.0f);
                        if (has_sky_tensor) pda_mask = pda_mask & (~sky_bool);
                        if (pc->mask_dynamic_ && has_dyn_tensor) pda_mask = pda_mask & (~dyn_bool);
                        auto pda_log = torch::abs(torch::log(rendered_depth.clamp_min(0.1f)) -
                                                  torch::log(gt_depth.clamp_min(0.1f)));
                        auto pda_cnt = pda_mask.to(torch::kFloat32).sum();
                        auto pda_term = torch::where(pda_mask, pda_log, 0.0f).sum() / pda_cnt.clamp_min(1.0f);
                        auto has_pda = (pda_cnt > 0.5f).to(torch::kFloat32);
                        float cur_lambda_pda = (t < 0.6) ? lambda_depth_init : (lambda_depth_init * 0.35f);
                        loss = loss + (cur_lambda_pda * has_pda) * pda_term;
                    }
                } else {
                    float cur_lambda_depth = (t < 0.6) ? lambda_depth_init : (lambda_depth_init * 0.25f);
                    auto mask = (gt_depth > 0.2f) & (gt_depth < 45.0f) & (rendered_depth > 0.1f) &
                                (rendered_depth < 120.0f);
                    if (has_sky_tensor) mask = mask & (~sky_bool);
                    if (pc->mask_dynamic_ && has_dyn_tensor) mask = mask & (~dyn_bool);
                    auto abs_diff = torch::abs(rendered_depth - gt_depth);
                    auto huber_elem = torch::where(abs_diff < kHuberDelta, 0.5f * abs_diff * abs_diff,
                                                   kHuberDelta * (abs_diff - 0.5f * kHuberDelta));
                    auto masked_huber = torch::where(mask, huber_elem, 0.0f);
                    auto denom = mask.to(torch::kFloat32).sum().clamp_min(1.0f);
                    auto depth_term = masked_huber.sum() / denom;
                    loss = loss + cur_lambda_depth * depth_term;
                    dep_scalar = depth_term.detach().item<float>();
                }
            }

            // Contract-space Depth Distortion Loss (2DGS / Mip-NeRF 360): compresses multi-layer floating haze
            if (lambda_distortion_init > 0.0f && rendered_distortion.defined() &&
                rendered_distortion.numel() == rendered_depth.numel()) {
                float dist_ramp = std::clamp(static_cast<float>(t) / 0.15f, 0.25f, 1.0f);
                torch::Tensor dist_term;
                if (ignore_rgb_2d.defined()) {
                    auto fg_m = (~ignore_rgb_2d);
                    auto fg_cnt = fg_m.to(torch::kFloat32).sum().clamp_min(1.0f);
                    dist_term = torch::where(fg_m, rendered_distortion, 0.0f).sum() / fg_cnt;
                } else {
                    dist_term = rendered_distortion.mean();
                }
                loss = loss + (lambda_distortion_init * dist_ramp) * dist_term;
            }

            // LiDAR Free-Space Carving Loss: penalizes floating opacity in empty air strictly in front of 5cm LiDAR surface
            if (use_freespace_now && rendered_freespace.defined() &&
                rendered_freespace.numel() == rendered_depth.numel()) {
                auto fs_valid = (fs_cut_depth > 0.0f);
                auto fs_cnt = fs_valid.to(torch::kFloat32).sum();
                auto fs_term = torch::where(fs_valid, rendered_freespace, 0.0f).sum() / fs_cnt.clamp_min(1.0f);
                auto has_fs = (fs_cnt > 0.5f).to(torch::kFloat32);
                loss = loss + (lambda_freespace_init * has_fs) * fs_term;
            }

            // Planar Flatness & Normal Alignment + SH Higher-Order L2 + Free-Gaussian Opacity L1 Regularizers
            if (b == 0 && is_planar.defined() && is_planar.numel() == pc->xyz_.size(0)) {
                auto scales = pc->getScaling();
                auto thick_pen = torch::relu(scales.select(1, 2) - 0.008f);
                auto q_loc = torch::nn::functional::normalize(pc->rotation_);
                auto tilt_pen = q_loc.select(1, 1).pow(2) + q_loc.select(1, 2).pow(2);
                auto reg_elem = torch::where(is_planar, thick_pen + 0.5f * tilt_pen, 0.0f);
                auto p_denom = is_planar.to(torch::kFloat32).sum().clamp_min(1.0f);
                // Multiply by batch_size before inv_bs division so total flatness weight is batch-size invariant
                loss = loss + (kLambdaFlat * static_cast<float>(batch_size)) * (reg_elem.sum() / p_denom);
            }
            if (b == 0 && lambda_sh_reg > 0.0f && pc->sh_degree_ > 0 && pc->features_rest_.numel() > 0) {
                loss = loss + (lambda_sh_reg * static_cast<float>(batch_size)) * pc->features_rest_.pow(2).mean();
            }
            if (b == 0 && track_adc && lambda_free_opacity > 0.0f && pc->parent_ndt_idx_.defined() &&
                pc->parent_ndt_idx_.numel() == pc->xyz_.size(0)) {
                auto is_free_m = (pc->parent_ndt_idx_ == -1);
                auto free_cnt = is_free_m.to(torch::kFloat32).sum();
                auto has_free = (free_cnt > 0.5f).to(torch::kFloat32);
                auto free_op =
                    torch::where(is_free_m, pc->getOpacity().squeeze(1), 0.0f).sum() / free_cnt.clamp_min(1.0f);
                loss = loss + (lambda_free_opacity * static_cast<float>(batch_size) * has_free) * free_op;
            }
            // Note: PlanarAtlas smoothness is applied via unconditionally-stable explicit proximal Laplacian
            // inside StepMaskedAdam() rather than inside dense Adam, avoiding RGB checkerboard/rainbow divergence.
            if (has_planar_atlas && pc->planar_atlas_floater_reg_ > 0.0 && pc->planar_atlas_->last_floater_reg_.defined()) {
                loss = loss + static_cast<float>(pc->planar_atlas_floater_reg_) * pc->planar_atlas_->last_floater_reg_;
                pc->planar_atlas_->last_floater_reg_ = torch::Tensor();
            }
            if (has_planar_atlas && pc->planar_atlas_alpha_bin_weight_ > 0.0 &&
                pc->planar_atlas_->last_alpha_bin_reg_.defined()) {
                loss = loss +
                       static_cast<float>(pc->planar_atlas_alpha_bin_weight_) * pc->planar_atlas_->last_alpha_bin_reg_;
                pc->planar_atlas_->last_alpha_bin_reg_ = torch::Tensor();
            }

            // Gentle canonical + spatial/luminance TV + temporal-smoothness regularization on exposure & pose jitter
            if (use_exp) {
                if (use_bilagrid_mode) {
                    const float w_tv = static_cast<float>(pc->bilagrid_tv_weight_);
                    const float w_id = static_cast<float>(pc->bilagrid_id_weight_);
                    const float w_tmp = static_cast<float>(pc->bilagrid_temp_weight_);
                    if (w_tv > 0.0f) {
                        auto tv_l = (active_bg.slice(1, 1) - active_bg.slice(1, 0, -1)).pow(2).mean();
                        auto tv_y = (active_bg.slice(2, 1) - active_bg.slice(2, 0, -1)).pow(2).mean();
                        auto tv_x = (active_bg.slice(3, 1) - active_bg.slice(3, 0, -1)).pow(2).mean();
                        loss = loss + w_tv * (tv_l + tv_y + tv_x);
                    }
                    if (w_id > 0.0f) {
                        loss = loss + w_id * (active_bg - eye_bg).pow(2).mean();
                    }
                    if (w_tmp > 0.0f) {
                        if (cam_idx > 0) {
                            loss = loss + w_tmp * (active_bg - per_frame_bilagrid.select(0, cam_idx - 1)).pow(2).mean();
                        }
                        if (cam_idx + 1 < n_cams) {
                            loss = loss + w_tmp * (active_bg - per_frame_bilagrid.select(0, cam_idx + 1)).pow(2).mean();
                        }
                    }
                } else {
                    loss = loss + 0.05f * (active_exp - eye_3x4).pow(2).mean();
                    if (cam_idx > 0) {
                        loss = loss + 0.05f * (active_exp - per_frame_exp.select(0, cam_idx - 1)).pow(2).mean();
                    }
                    if (cam_idx + 1 < n_cams) {
                        loss = loss + 0.05f * (active_exp - per_frame_exp.select(0, cam_idx + 1)).pow(2).mean();
                    }
                }
            }
            if (use_fp) {
                auto fp = frame_delta_6d.select(0, cam_idx);
                loss = loss + 0.05f * fp.pow(2).sum();
                if (cam_idx > 0) {
                    loss = loss + 0.10f * (fp - frame_delta_6d.select(0, cam_idx - 1)).pow(2).sum();
                }
                if (cam_idx + 1 < n_cams) {
                    loss = loss + 0.10f * (fp - frame_delta_6d.select(0, cam_idx + 1)).pow(2).sum();
                }
            }

            auto scaled_loss = (batch_size > 1) ? (loss * inv_bs) : loss;
            scaled_loss.backward();

            // Update per-view online EMA photometric loss for hard-view importance sampling
            const double rgb_l = static_cast<double>(rgb_loss.detach().item<float>());
            view_ema_loss[cam_idx] = (view_ema_loss[cam_idx] < 0.0) ? rgb_l : (0.7 * view_ema_loss[cam_idx] + 0.3 * rgb_l);

            step_loss_acc += static_cast<double>(loss.detach().item<float>());
            step_l1_acc += static_cast<double>(Ll1_edge.detach().item<float>());
            step_ssim_acc += static_cast<double>(ssim_val.detach().item<float>());
            step_depth_acc += static_cast<double>(dep_scalar);

            if (track_adc && screenspace_pts.grad().defined()) {
                torch::NoGradGuard no_grad;
                // Undo 1/batch_size scaling so kGradThresh stays invariant across batch sizes.
                // AbsGS: channel 2 stores exact per-pixel accumulated hypot(|dL/dx|, |dL/dy|).
                auto g2d = pc->use_abs_grad_
                               ? (screenspace_pts.grad().select(1, 2) * static_cast<float>(batch_size))
                               : (screenspace_pts.grad().index({torch::indexing::Slice(), torch::indexing::Slice(0, 2)}).norm(2, 1) *
                                  static_cast<float>(batch_size));
                auto vis_f = visible.to(torch::kFloat32);
                grad_accum.add_(g2d * vis_f);
                grad_count.add_(vis_f);
            }

            batch_visible = batch_visible.defined() ? (batch_visible | visible) : visible;
            views_seen += 1;
        }

        // Single optimizer step over union visibility of all views in the mini-batch
        pc->sparse_optimizer_->set_visibility_and_N(batch_visible, pc->xyz_.size(0));
        pc->sparse_optimizer_->step();
        pc->sparse_optimizer_->zero_grad(true);
        if (has_planar_atlas) {
            pc->planar_atlas_->StepMaskedAdam(atlas_lr_mult, /*update_sh1=*/true);
        }

        if (use_exp && use_bilagrid_mode && per_frame_bilagrid.defined()) {
            row_sparse_adam_step(per_frame_bilagrid, bg_m, bg_v, bg_step, cur_bg_lr);
            torch::NoGradGuard no_grad;
            auto delta_bg = per_frame_bilagrid - eye_bg.unsqueeze(0);
            delta_bg = torch::max(torch::min(delta_bg, bg_delta_lim), -bg_delta_lim);
            delta_bg.sub_(delta_bg.mean(0, /*keepdim=*/true));
            per_frame_bilagrid.copy_(eye_bg.unsqueeze(0) + delta_bg);
        } else if (use_exp && per_frame_exp.defined()) {
            row_sparse_adam_step(per_frame_exp, exp_m, exp_v, exp_step, cur_exp_lr);
            torch::NoGradGuard no_grad;
            auto delta_e = per_frame_exp - eye_3x4.unsqueeze(0);
            delta_e.clamp_(-0.18f, 0.18f);
            delta_e.sub_(delta_e.mean(0, /*keepdim=*/true));
            per_frame_exp.copy_(eye_3x4.unsqueeze(0) + delta_e);
        }
        if (use_ext && ext_opt) {
            ext_opt->step();
            ext_opt->zero_grad(true);
            torch::NoGradGuard no_grad;
            ext_delta_6d.index({torch::indexing::Slice(0, 3)}).clamp_(-0.052f, 0.052f);
            ext_delta_6d.index({torch::indexing::Slice(3, 6)}).clamp_(-0.15f, 0.15f);
            dt_img.clamp_(-0.08f, 0.08f);
        }
        if (use_fp && frame_delta_6d.defined()) {
            row_sparse_adam_step(frame_delta_6d, fp_m, fp_v, fp_step, cur_fp_lr);
            torch::NoGradGuard no_grad;
            auto mean_fp = frame_delta_6d.mean(0, /*keepdim=*/true);
            frame_delta_6d.sub_(mean_fp);
            if (use_ext && ext_delta_6d.defined()) {
                ext_delta_6d.add_(mean_fp.squeeze(0));
            }
            frame_delta_6d.index({torch::indexing::Slice(), torch::indexing::Slice(0, 3)}).clamp_(-0.0105f, 0.0105f);
            frame_delta_6d.index({torch::indexing::Slice(), torch::indexing::Slice(3, 6)}).clamp_(-0.025f, 0.025f);
        }

        // Update EMA telemetry
        const double inv_bs_d = 1.0 / static_cast<double>(batch_size);
        const double cur_loss = step_loss_acc * inv_bs_d;
        const double cur_l1 = step_l1_acc * inv_bs_d;
        const double cur_ssim = step_ssim_acc * inv_bs_d;
        const double cur_dep = step_depth_acc * inv_bs_d;
        if (!ema_init) {
            ema_loss = cur_loss;
            ema_l1 = cur_l1;
            ema_ssim = cur_ssim;
            ema_depth = cur_dep;
            ema_init = true;
        } else {
            constexpr double kEmaAlpha = 0.02;
            ema_loss = (1.0 - kEmaAlpha) * ema_loss + kEmaAlpha * cur_loss;
            ema_l1 = (1.0 - kEmaAlpha) * ema_l1 + kEmaAlpha * cur_l1;
            ema_ssim = (1.0 - kEmaAlpha) * ema_ssim + kEmaAlpha * cur_ssim;
            ema_depth = (1.0 - kEmaAlpha) * ema_depth + kEmaAlpha * cur_dep;
        }

        // Progressive-Quota Anchored ADC triggered on view-render milestones
        if (actual_target_views >= 2000 && views_seen >= next_densify_views && views_seen <= kDensifyUntilViews) {
            auto avg_grad = grad_accum / grad_count.clamp_min(1.0f);
            pc->densifyAndPruneNDT(avg_grad, kGradThresh, kMaxGaussians, kMinOpacity, kMaxAddPerRound, obs_view_count,
                                   edge_view_seen);
            pc->compute3DFilter(dataset->train_cameras_);
            is_planar = build_planar_mask();
            grad_accum = torch::zeros({pc->xyz_.size(0)}, torch::kFloat32).cuda();
            grad_count = torch::zeros({pc->xyz_.size(0)}, torch::kFloat32).cuda();
            obs_view_count = torch::zeros({pc->xyz_.size(0)}, torch::kInt32).cuda();
            last_obs_cam_id = torch::full({pc->xyz_.size(0)}, -1, torch::kInt32).cuda();
            edge_view_seen = torch::zeros({pc->xyz_.size(0)}, torch::kBool).cuda();
            next_densify_views += kDensifyIntervalViews;
        }

        if (step % eval_step_interval == 0 || step == total_steps) {
            const double passes = static_cast<double>(views_seen) / std::max(1, n_cams);
            const double elapsed_s =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t_opt_begin).count();
            auto [tr_psnr, te_psnr] = eval_subset_psnr(use_ext, use_fp, use_exp);
            LOG(INFO) << "[GS3D-NDT] Step " << step << "/" << total_steps << " (views=" << views_seen << "/"
                      << actual_target_views << ", " << std::fixed << std::setprecision(1) << passes << " passes)"
                      << " | SH=" << pc->sh_degree_ << " | N=" << pc->xyz_.size(0) << " | ema_loss="
                      << std::setprecision(4) << ema_loss << " (l1=" << ema_l1 << " ssim=" << std::setprecision(3)
                      << ema_ssim << " dep=" << ema_depth << ")"
                      << " | SubPSNR tr=" << std::setprecision(2) << tr_psnr << " val=" << te_psnr << " | "
                      << std::setprecision(1) << elapsed_s << "s";
            if (curve_csv.is_open()) {
                curve_csv << step << "," << views_seen << "," << std::fixed << std::setprecision(2) << passes << ","
                          << pc->sh_degree_ << "," << pc->xyz_.size(0) << "," << std::setprecision(5) << ema_loss << ","
                          << ema_l1 << "," << ema_ssim << "," << ema_depth << "," << std::setprecision(3) << tr_psnr
                          << "," << te_psnr << "," << std::setprecision(2) << elapsed_s << "\n";
                curve_csv.flush();
            }
        }
    }
    if (curve_csv.is_open()) {
        curve_csv.close();
        LOG(INFO) << "[GS3D-NDT] Saved training curve telemetry to " << save_path << "/training_curve.csv";
    }
    if (has_planar_atlas) {
        pc->planar_atlas_->last_floater_reg_ = torch::Tensor();
        pc->planar_atlas_->last_alpha_bin_reg_ = torch::Tensor();
    }
    pc->sh_degree_ = target_sh_degree;
    // Restore unscaled base LRs on sparse_optimizer_
    pc->sparse_optimizer_->param_groups()[1].options().set_lr(pc->feature_lr_);
    pc->sparse_optimizer_->param_groups()[2].options().set_lr(pc->feature_lr_ / 20.0);
    pc->sparse_optimizer_->param_groups()[3].options().set_lr(pc->opacity_lr_);
    pc->sparse_optimizer_->param_groups()[5].options().set_lr(pc->rotation_lr_);

    // Bake the learned 7-DoF global spatio-temporal calibration (6-DoF extrinsic + 1-DoF time offset)
    // and optional continuous residual trajectory delta(t) into ALL cameras (train + test),
    // keeping NDT-Anchored 3DGS 100% locked in LiDAR SLAM world coordinate frame!
    if ((pc->refine_extrinsic_ && ext_delta_6d.defined()) || (pc->refine_cam_poses_ && frame_delta_6d.defined())) {
        torch::NoGradGuard no_grad;
        Eigen::Vector3d d_omega_ext = Eigen::Vector3d::Zero();
        Eigen::Vector3d d_trans_ext = Eigen::Vector3d::Zero();
        double learned_dt = 0.0;
        if (pc->refine_extrinsic_ && ext_delta_6d.defined()) {
            auto d_cpu = ext_delta_6d.detach().cpu();
            auto acc = d_cpu.accessor<float, 1>();
            d_omega_ext = Eigen::Vector3d(acc[0], acc[1], acc[2]);
            d_trans_ext = Eigen::Vector3d(acc[3], acc[4], acc[5]);
            learned_dt = dt_img.defined() ? static_cast<double>(dt_img.detach().cpu().item<float>()) : 0.0;

            LOG(INFO) << "[GS3D-NDT] Learned global LiDAR-Camera spatio-temporal calibration (NDT locked): "
                      << "rot=" << std::fixed << std::setprecision(3) << (d_omega_ext.norm() * 180.0 / M_PI) << " deg ("
                      << (d_omega_ext.transpose() * 180.0 / M_PI) << "), trans=" << (d_trans_ext.norm() * 100.0)
                      << " cm (" << (d_trans_ext.transpose() * 100.0) << "), dt_img=" << std::setprecision(2)
                      << (learned_dt * 1000.0) << " ms";
        }

        std::vector<Eigen::Matrix<double, 6, 1>> train_fp(n_cams, Eigen::Matrix<double, 6, 1>::Zero());
        std::vector<double> train_ts(n_cams, 0.0);
        const bool has_fp = (pc->refine_cam_poses_ && frame_delta_6d.defined());
        if (has_fp) {
            auto fp_cpu = frame_delta_6d.detach().cpu();
            auto fp_acc = fp_cpu.accessor<float, 2>();
            double avg_rot_deg = 0.0, avg_trans_cm = 0.0;
            for (int i = 0; i < n_cams; ++i) {
                for (int k = 0; k < 6; ++k) train_fp[i][k] = static_cast<double>(fp_acc[i][k]);
                train_ts[i] = dataset->train_cameras_[i]->timestamp_;
                avg_rot_deg += train_fp[i].head<3>().norm() * 180.0 / M_PI;
                avg_trans_cm += train_fp[i].tail<3>().norm() * 100.0;
            }
            LOG(INFO) << "[GS3D-NDT] Learned continuous residual trajectory delta(t): avg rot=" << std::fixed
                      << std::setprecision(3) << (avg_rot_deg / std::max(1, n_cams)) << " deg, avg trans="
                      << (avg_trans_cm / std::max(1, n_cams)) << " cm";
        }

        auto apply_delta_to_cam = [&](const std::shared_ptr<Camera>& cam, const Eigen::Matrix<double, 6, 1>& fp_delta) {
            Eigen::Vector3d d_omega = d_omega_ext - learned_dt * cam->cam_twist_6d_.head<3>() + fp_delta.head<3>();
            Eigen::Vector3d d_trans = d_trans_ext - learned_dt * cam->cam_twist_6d_.tail<3>() + fp_delta.tail<3>();
            double angle = d_omega.norm();
            Eigen::Matrix3d dR_c = Eigen::Matrix3d::Identity();
            if (angle > 1e-8) {
                dR_c = Eigen::AngleAxisd(angle, d_omega / angle).toRotationMatrix();
            }
            Eigen::Matrix3d R_wc = cam->R_cw_.transpose();
            Eigen::Vector3d t_wc = -R_wc * cam->t_cw_;
            Eigen::Matrix3d R_wc_new = R_wc * dR_c.transpose();
            Eigen::Vector3d t_wc_new = t_wc - R_wc_new * d_trans;
            cam->setPose(R_wc_new, t_wc_new);
        };

        for (int i = 0; i < n_cams; ++i) {
            apply_delta_to_cam(dataset->train_cameras_[i], train_fp[i]);
        }
        for (auto& cam : dataset->test_cameras_) {
            Eigen::Matrix<double, 6, 1> fp_interp = Eigen::Matrix<double, 6, 1>::Zero();
            if (has_fp && n_cams > 0) {
                // Continuous timestamp interpolation of residual trajectory correction (zero test-GT leakage)
                auto it = std::lower_bound(train_ts.begin(), train_ts.end(), cam->timestamp_);
                if (it == train_ts.begin()) {
                    fp_interp = train_fp.front();
                } else if (it == train_ts.end()) {
                    fp_interp = train_fp.back();
                } else {
                    int idx1 = static_cast<int>(it - train_ts.begin());
                    int idx0 = idx1 - 1;
                    double denom = train_ts[idx1] - train_ts[idx0];
                    double alpha = (denom > 1e-6) ? std::clamp((cam->timestamp_ - train_ts[idx0]) / denom, 0.0, 1.0) : 0.0;
                    fp_interp = (1.0 - alpha) * train_fp[idx0] + alpha * train_fp[idx1];
                }
            }
            apply_delta_to_cam(cam, fp_interp);
        }
    }

    // Bake zero-mean continuous exposure (3D Bilateral Grid or Affine E(t)) onto train + test cameras
    // (pure timestamp interpolation for unseen Novel Views, zero test-GT leakage; SH & pc->exposure_ remain canonical!)
    if (use_bilagrid_mode && per_frame_bilagrid.defined()) {
        torch::NoGradGuard no_grad;
        auto bg_dev = (per_frame_bilagrid - eye_bg.unsqueeze(0)).abs().mean().item<float>();
        LOG(INFO) << "[GS3D-NDT] Continuous zero-mean 3D Bilateral Grid B(t) avg abs deviation from identity: "
                  << std::fixed << std::setprecision(4) << bg_dev
                  << " (timestamp-interpolated onto unseen Novel Views; SH canonical)";
        pc->exposure_.copy_(eye_3x4);
        auto bg_cpu_all = per_frame_bilagrid.detach().to(torch::kCPU).contiguous();
        std::vector<double> train_ts_exp(n_cams, 0.0);
        for (int i = 0; i < n_cams; ++i) {
            dataset->train_cameras_[i]->bilateral_grid_ = bg_cpu_all.select(0, i).clone();
            train_ts_exp[i] = dataset->train_cameras_[i]->timestamp_;
        }
        for (auto& cam : dataset->test_cameras_) {
            if (n_cams > 0) {
                auto it = std::lower_bound(train_ts_exp.begin(), train_ts_exp.end(), cam->timestamp_);
                if (it == train_ts_exp.begin()) {
                    cam->bilateral_grid_ = bg_cpu_all.select(0, 0).clone();
                } else if (it == train_ts_exp.end()) {
                    cam->bilateral_grid_ = bg_cpu_all.select(0, n_cams - 1).clone();
                } else {
                    int idx1 = static_cast<int>(it - train_ts_exp.begin());
                    int idx0 = idx1 - 1;
                    double denom = train_ts_exp[idx1] - train_ts_exp[idx0];
                    float alpha = (denom > 1e-6)
                                      ? static_cast<float>(std::clamp((cam->timestamp_ - train_ts_exp[idx0]) / denom, 0.0, 1.0))
                                      : 0.0f;
                    cam->bilateral_grid_ = ((1.0f - alpha) * bg_cpu_all.select(0, idx0) +
                                            alpha * bg_cpu_all.select(0, idx1))
                                               .clone();
                }
            }
        }
    } else if (pc->apply_exposure_ && per_frame_exp.defined()) {
        torch::NoGradGuard no_grad;
        auto exp_dev = (per_frame_exp - eye_3x4.unsqueeze(0)).abs().mean().item<float>();
        LOG(INFO) << "[GS3D-NDT] Continuous zero-mean exposure E(t) avg abs deviation from identity: " << std::fixed
                  << std::setprecision(4) << exp_dev << " (interpolated onto unseen Novel Views; SH canonical)";
        pc->exposure_.copy_(eye_3x4);
        std::vector<double> train_ts_exp(n_cams, 0.0);
        for (int i = 0; i < n_cams; ++i) {
            dataset->train_cameras_[i]->exposure_3x4_ = per_frame_exp.select(0, i).detach().clone();
            train_ts_exp[i] = dataset->train_cameras_[i]->timestamp_;
        }
        for (auto& cam : dataset->test_cameras_) {
            if (n_cams > 0) {
                auto it = std::lower_bound(train_ts_exp.begin(), train_ts_exp.end(), cam->timestamp_);
                if (it == train_ts_exp.begin()) {
                    cam->exposure_3x4_ = per_frame_exp.select(0, 0).detach().clone();
                } else if (it == train_ts_exp.end()) {
                    cam->exposure_3x4_ = per_frame_exp.select(0, n_cams - 1).detach().clone();
                } else {
                    int idx1 = static_cast<int>(it - train_ts_exp.begin());
                    int idx0 = idx1 - 1;
                    double denom = train_ts_exp[idx1] - train_ts_exp[idx0];
                    float alpha = (denom > 1e-6)
                                      ? static_cast<float>(std::clamp((cam->timestamp_ - train_ts_exp[idx0]) / denom, 0.0, 1.0))
                                      : 0.0f;
                    cam->exposure_3x4_ = ((1.0f - alpha) * per_frame_exp.select(0, idx0) +
                                          alpha * per_frame_exp.select(0, idx1))
                                             .detach()
                                             .clone();
                }
            }
        }
    }
}

void evaluateVisualQuality(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc,
                           const std::string& result_path, const std::string& lpips_path, bool save_render_images) {
    torch::NoGradGuard no_grad;
    LOG(INFO) << "[GS3D] Evaluate Visual Quality | Final Gaussians: " << pc->xyz_.size(0);

    fs::create_directories(result_path);

    std::string render_dir_path = result_path + "/render";
    std::string render_depth_dir_path = result_path + "/render_depth";
    std::string gt_dir_path = result_path + "/gt";
    if (save_render_images) {
        if (fs::exists(render_dir_path)) safeRemoveAll(render_dir_path);
        if (fs::exists(render_depth_dir_path)) safeRemoveAll(render_depth_dir_path);
        if (fs::exists(gt_dir_path)) safeRemoveAll(gt_dir_path);
        fs::create_directories(render_dir_path);
        fs::create_directories(render_depth_dir_path);
        fs::create_directories(gt_dir_path);
    }

    torch::Tensor bg =
        pc->white_background_ ? torch::ones({3}, torch::kFloat32).cuda() : torch::zeros({3}, torch::kFloat32).cuda();

    bool has_lpips = false;
    torch::jit::script::Module m_lpips;
    std::string lpips_file = lpips_path.empty() ? "" : (lpips_path + "/lpips_alex.pt");
    if (!lpips_file.empty() && fs::exists(lpips_file)) {
        try {
            m_lpips = torch::jit::load(lpips_file);
            m_lpips.to(torch::kCUDA);
            has_lpips = true;
        } catch (const c10::Error& e) {
            LOG(WARNING) << "[GS3D] LPIPS model loading failed: " << e.what();
        }
    }

    auto eval_set = [&](const std::vector<std::shared_ptr<Camera>>& cams, const std::string& tag) {
        if (cams.empty()) return;
        double psnrs = 0.0, fg_psnrs = 0.0, ssims = 0.0, lpipss = 0.0;
        int fg_cnt_views = 0;
        for (const auto& cam : cams) {
            auto render_pkg = render(cam, pc, bg, pc->apply_exposure_, false, 1.0f, torch::Tensor(),
                                     cam->exposure_3x4_, cam->bilateral_grid_);
            auto rendered_image = std::get<0>(render_pkg).clamp(0, 1);
            auto rendered_depth = std::get<1>(render_pkg);
            auto gt_image = cam->original_image_.cuda().clamp(0, 1);
            psnrs += loss_utils::psnr(rendered_image, gt_image).mean().item<double>();
            ssims += loss_utils::ssim(rendered_image, gt_image).item<double>();
            const bool use_fg_m =
                (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) ||
                (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0);
            if (use_fg_m) {
                auto valid_2d = torch::ones({rendered_image.size(1), rendered_image.size(2)},
                                            torch::TensorOptions().dtype(torch::kBool).device(torch::kCUDA));
                if (pc->mask_sky_ && cam->sky_mask_.defined() && cam->sky_mask_.numel() > 0) {
                    valid_2d = valid_2d & (cam->sky_mask_.cuda() < 0.5f);
                }
                if (pc->mask_dynamic_ && cam->dynamic_mask_.defined() && cam->dynamic_mask_.numel() > 0) {
                    valid_2d = valid_2d & (cam->dynamic_mask_.cuda() < 0.5f);
                }
                auto fg_m = valid_2d.unsqueeze(0).expand_as(rendered_image);
                auto n_fg = fg_m.to(torch::kFloat32).sum().item<double>();
                if (n_fg > 10.0) {
                    auto fg_mse = (torch::where(fg_m, (rendered_image - gt_image).pow(2), 0.0f).sum() / n_fg)
                                      .clamp_min(1e-10f)
                                      .item<double>();
                    fg_psnrs += 10.0 * std::log10(1.0 / fg_mse);
                    fg_cnt_views++;
                }
            }
            if (has_lpips) {
                std::vector<torch::jit::IValue> inputs{rendered_image.unsqueeze(0), gt_image.unsqueeze(0)};
                lpipss += m_lpips.forward(inputs).toTensor().item<double>();
            }

            if (save_render_images) {
                int H = rendered_image.size(1), W = rendered_image.size(2);
                torch::Tensor a_cpu =
                    rendered_image.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
                cv::Mat a_img(H, W, CV_8UC3, a_cpu.data_ptr<uint8_t>());
                cv::cvtColor(a_img, a_img, cv::COLOR_RGB2BGR);
                cv::imwrite(render_dir_path + "/" + cam->image_name_, a_img);

                torch::Tensor b_cpu =
                    gt_image.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
                cv::Mat b_img(H, W, CV_8UC3, b_cpu.data_ptr<uint8_t>());
                cv::cvtColor(b_img, b_img, cv::COLOR_RGB2BGR);
                cv::imwrite(gt_dir_path + "/" + cam->image_name_, b_img);

                float dmin = rendered_depth.min().item<float>();
                float dmax = rendered_depth.max().item<float>();
                float denom = std::max(1e-6f, dmax - dmin);
                torch::Tensor depth_norm = ((rendered_depth - dmin) / denom * 255.0f).to(torch::kCPU).contiguous();
                cv::Mat c_img(H, W, CV_32FC1, depth_norm.data_ptr<float>());
                c_img.convertTo(c_img, CV_8UC1);
                cv::applyColorMap(c_img, c_img, cv::COLORMAP_JET);
                cv::imwrite(render_depth_dir_path + "/" + cam->image_name_, c_img);
            }
        }
        const double cnt = static_cast<double>(cams.size());
        std::ostringstream fg_str;
        if (fg_cnt_views > 0) {
            fg_str << " | FG_PSNR(Non-Sky)=" << std::fixed << std::setprecision(2) << (fg_psnrs / fg_cnt_views);
        }
        LOG(INFO) << "[GS3D] " << tag << " (" << cams.size() << " views) | PSNR=" << std::fixed << std::setprecision(2)
                  << (psnrs / cnt) << fg_str.str() << " | SSIM=" << std::setprecision(3) << (ssims / cnt)
                  << (has_lpips ? (" | LPIPS=" + std::to_string(lpipss / cnt)) : "");
    };

    eval_set(dataset->train_cameras_, "Training View");
    eval_set(dataset->test_cameras_, "In-Sequence Novel View");
}

