/*
 * Gaussian-LIC: Real-Time Photo-Realistic SLAM with Gaussian Splatting and LiDAR-Inertial-Camera Fusion
 * Copyright (C) 2025 Xiaolei Lang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "renderer.h"

namespace {

// Differentiable SO(3) exponential map: omega [3] -> unit quaternion [4] (w, x, y, z)
inline torch::Tensor expSO3ToQuat(const torch::Tensor& omega) {
    auto theta_sq = (omega * omega).sum();
    auto theta = torch::sqrt(theta_sq + 1e-12f);
    auto half_theta = 0.5f * theta;
    auto w = torch::cos(half_theta).unsqueeze(0);
    auto scale = torch::sin(half_theta) / theta;
    auto xyz = omega * scale;
    return torch::cat({w, xyz}, 0);  // [4]
}

// Differentiable quaternion [4] (w,x,y,z) -> 3x3 rotation matrix
inline torch::Tensor quatToRotMat(const torch::Tensor& q) {
    auto w = q.select(0, 0);
    auto x = q.select(0, 1);
    auto y = q.select(0, 2);
    auto z = q.select(0, 3);
    auto one = torch::ones({}, q.options());
    auto two = 2.0f;
    auto r00 = one - two * (y * y + z * z);
    auto r01 = two * (x * y - w * z);
    auto r02 = two * (x * z + w * y);
    auto r10 = two * (x * y + w * z);
    auto r11 = one - two * (x * x + z * z);
    auto r12 = two * (y * z - w * x);
    auto r20 = two * (x * z - w * y);
    auto r21 = two * (y * z + w * x);
    auto r22 = one - two * (x * x + y * y);
    return torch::stack({torch::stack({r00, r01, r02}, 0),
                         torch::stack({r10, r11, r12}, 0),
                         torch::stack({r20, r21, r22}, 0)},
                        0);  // [3, 3]
}

// Broadcast Hamilton product: q_single [4] * q_batch [N, 4]
inline torch::Tensor quatMulBroadcast(const torch::Tensor& q1, const torch::Tensor& q2) {
    auto w1 = q1.select(0, 0), x1 = q1.select(0, 1), y1 = q1.select(0, 2), z1 = q1.select(0, 3);
    auto w2 = q2.select(1, 0), x2 = q2.select(1, 1), y2 = q2.select(1, 2), z2 = q2.select(1, 3);
    auto qw = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
    auto qx = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
    auto qy = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
    auto qz = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
    return torch::stack({qw, qx, qy, qz}, 1);
}

// Differentiable 3D Bilateral Grid trilinear slicing (Wang et al. 2024):
//   bilagrid: [12, G_l, G_h, G_w] storing per-vertex 3x4 color affine matrix [A | b]
//   img_chw:  [3, H, W] rendered RGB in [0, 1]
//   alpha_hw: [H, W] effective scene opacity (0 on empty transparent sky -> zero bias bleed)
inline torch::Tensor applyBilateralGrid(const torch::Tensor& img_chw,
                                        const torch::Tensor& bilagrid,
                                        const torch::Tensor& alpha_hw) {
    namespace F = torch::nn::functional;
    const int64_t H = img_chw.size(1);
    const int64_t W = img_chw.size(2);
    auto grid_gpu = (bilagrid.device() == img_chw.device())
                        ? bilagrid
                        : bilagrid.to(img_chw.device(), /*non_blocking=*/true);

    // Cache normalized spatial grid coordinates [H, W] per thread/resolution/device
    thread_local int64_t cached_h = -1, cached_w = -1;
    thread_local torch::Device cached_dev(torch::kCPU);
    thread_local torch::Tensor cached_x, cached_y;
    if (cached_h != H || cached_w != W || cached_dev != img_chw.device() || !cached_x.defined()) {
        auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(img_chw.device());
        auto xs = torch::linspace(-1.0f, 1.0f, W, opts).view({1, W}).expand({H, W}).contiguous();
        auto ys = torch::linspace(-1.0f, 1.0f, H, opts).view({H, 1}).expand({H, W}).contiguous();
        cached_x = xs;
        cached_y = ys;
        cached_h = H;
        cached_w = W;
        cached_dev = img_chw.device();
    }

    // Guidance luminance L in [0, 1] -> z_norm in [-1, 1]
    auto img_clamped = img_chw.clamp(0.0f, 1.0f);
    auto lum = 0.299f * img_clamped.select(0, 0) + 0.587f * img_clamped.select(0, 1) +
               0.114f * img_clamped.select(0, 2);
    auto z_norm = 2.0f * lum - 1.0f;

    // 5D grid_sample expects coords [N=1, D_out=1, H, W, 3] with (x, y, z) indexing (W_g, H_g, G_l)
    auto coords = torch::stack({cached_x, cached_y, z_norm}, -1).unsqueeze(0).unsqueeze(0);
    auto sample_opts = F::GridSampleFuncOptions()
                           .mode(torch::kBilinear)
                           .padding_mode(torch::kBorder)
                           .align_corners(true);
    auto sliced = F::grid_sample(grid_gpu.unsqueeze(0), coords, sample_opts).view({3, 4, H, W});
    auto A = sliced.index({torch::indexing::Slice(), torch::indexing::Slice(0, 3),
                           torch::indexing::Slice(), torch::indexing::Slice()});  // [3, 3, H, W]
    auto b = sliced.index({torch::indexing::Slice(), 3,
                           torch::indexing::Slice(), torch::indexing::Slice()});  // [3, H, W]
    return (A * img_chw.unsqueeze(0)).sum(1) + b * alpha_hw.unsqueeze(0);
}

}  // namespace

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
render(const std::shared_ptr<Camera>& viewpoint_camera,
       std::shared_ptr<GaussianModel> pc,
       torch::Tensor& bg_color,
       bool use_trained_exposure,
       bool no_color,
       float scaling_modifier,
       const torch::Tensor& cam_delta_6d,
       const torch::Tensor& cam_exposure_3x4,
       const torch::Tensor& cam_bilateral_grid,
       const torch::Tensor& freespace_cut_depth,
       bool track_max_weight)
{
    float tanfovx = std::tan(viewpoint_camera->FoVx_ * 0.5f);  // w / (2 * fx)
    float tanfovy = std::tan(viewpoint_camera->FoVy_ * 0.5f);  // h / (2 * fy)
    bool prefiltered = false;
    bool debug = false;

    // Compute transformed means3D once (avoids 3x redundant NDT anchor transforms per iter)
    auto means3D = pc->getXYZ();  // (n, 3)
    auto screenspace_points = torch::GradMode::is_enabled()
                                  ? torch::zeros(means3D.sizes(), means3D.options().requires_grad(true))
                                  : torch::empty({0}, means3D.options());
    auto means2D = screenspace_points;  // (n, 3)
    auto [scales, opacity] = pc->getScalingAndOpacityWith3DFilter();
    auto rotations = pc->getRotation();  // (n, 4)

    // Effective world camera pose (tracks differentiable cam_delta_6d so PlanarAtlas stays locked to 3DGS)
    torch::Tensor R_wc_eff, t_wc_eff;
    const bool use_planar = (!no_color && pc->planar_atlas_ && pc->planar_atlas_->IsValid());
    if (use_planar || (cam_delta_6d.defined() && cam_delta_6d.numel() == 6)) {
        auto T_cw_base = viewpoint_camera->world_view_transform_.t();  // [4, 4]
        auto R_cw_base = T_cw_base.index({torch::indexing::Slice(0, 3), torch::indexing::Slice(0, 3)});
        auto t_cw_base = T_cw_base.index({torch::indexing::Slice(0, 3), 3});
        R_wc_eff = R_cw_base.t();
        t_wc_eff = -torch::matmul(R_wc_eff, t_cw_base);
    }

    // Differentiable camera-frame SE(3) pose delta: T'_cw = dT_c * T_cw  <=>  p'_w = (T_wc * dT_c * T_cw) * p_w
    // Keeps NDT anchors 100% locked in LiDAR SLAM world frame while flowing exact SE(3) gradients into camera delta!
    if (cam_delta_6d.defined() && cam_delta_6d.numel() == 6) {
        auto d_omega = cam_delta_6d.index({torch::indexing::Slice(0, 3)});
        auto d_trans = cam_delta_6d.index({torch::indexing::Slice(3, 6)});
        auto dq_c = expSO3ToQuat(d_omega);
        auto dR_c = quatToRotMat(dq_c);  // [3, 3]

        auto T_cw = viewpoint_camera->world_view_transform_.t();  // [4, 4]
        auto R_cw = T_cw.index({torch::indexing::Slice(0, 3), torch::indexing::Slice(0, 3)});
        auto t_cw = T_cw.index({torch::indexing::Slice(0, 3), 3});
        auto R_wc = R_wc_eff;
        auto t_wc = t_wc_eff;

        // Conjugate delta into world frame: dR_w = R_wc * dR_c * R_cw, dt_w = R_wc * (dR_c * t_cw + d_trans) + t_wc
        auto dR_w = torch::matmul(torch::matmul(R_wc, dR_c), R_cw);
        auto dt_w = torch::matmul(R_wc, torch::matmul(dR_c, t_cw) + d_trans) + t_wc;
        means3D = torch::matmul(means3D, dR_w.t()) + dt_w.unsqueeze(0);

        // Conjugate rotation quaternion: d_omega_w = R_wc * d_omega -> dq_w
        auto dq_w = expSO3ToQuat(torch::matmul(R_wc, d_omega));
        rotations = quatMulBroadcast(dq_w, rotations);

        // Effective perturbed camera pose for PlanarAtlas ray intersection: R'_wc = R_wc * dR_c^T, t'_wc = t_wc - R'_wc * d_trans
        if (use_planar) {
            R_wc_eff = torch::matmul(R_wc, dR_c.t());
            t_wc_eff = t_wc - torch::matmul(R_wc_eff, d_trans);
        }
    }

    // Intersect PlanarAtlas BEFORE rasterizing 3DGS so CUDA Early-Z clips all Gaussians behind opaque planes
    lightning::gs3d::PlanarHitResult planar_hit;
    torch::Tensor plane_cut_depth;
    torch::Tensor planar_hit_mask;
    torch::Tensor planar_alpha;
    const bool use_soft_alpha = use_planar && pc->planar_atlas_->Options().use_soft_alpha;
    const float alpha_ez_thresh = use_planar ? pc->planar_atlas_->Options().alpha_early_z_thresh : 0.92f;
    if (use_planar) {
        planar_hit = pc->planar_atlas_->IntersectRays(
            R_wc_eff, t_wc_eff,
            viewpoint_camera->image_width_, viewpoint_camera->image_height_,
            static_cast<float>(viewpoint_camera->fx_), static_cast<float>(viewpoint_camera->fy_),
            static_cast<float>(viewpoint_camera->cx_), static_cast<float>(viewpoint_camera->cy_));
        planar_hit_mask = planar_hit.hit_mask;
        if (use_soft_alpha) {
            planar_alpha = pc->planar_atlas_->SampleAlpha(planar_hit);
            // Hard-clip behind-plane 3DGS ONLY where plane opacity >= alpha_ez_thresh;
            // semi-transparent / punching wall regions allow background 3DGS to shine through!
            auto opaque_hit = (planar_hit.hit_mask > 0.5f) & (planar_alpha.detach() >= alpha_ez_thresh);
            plane_cut_depth = torch::where(opaque_hit, planar_hit.depth + 0.03f,
                                           torch::zeros_like(planar_hit.depth))
                                  .contiguous();
        } else {
            // +0.03m tolerance allows thin foreground relief sitting right on the plane while culling all behind-plane 3DGS
            plane_cut_depth = torch::where(planar_hit.hit_mask > 0.5f, planar_hit.depth + 0.03f,
                                           torch::zeros_like(planar_hit.depth))
                                  .contiguous();
        }
    }

    GaussianRasterizationSettings raster_settings(
        viewpoint_camera->image_height_,
        viewpoint_camera->image_width_,
        tanfovx,
        tanfovy,
        viewpoint_camera->limx_neg_,
        viewpoint_camera->limx_pos_,
        viewpoint_camera->limy_neg_,
        viewpoint_camera->limy_pos_,
        bg_color,
        scaling_modifier,
        viewpoint_camera->world_view_transform_,
        viewpoint_camera->full_proj_transform_,
        pc->sh_degree_,
        viewpoint_camera->camera_center_,
        prefiltered,
        debug,
        no_color,
        pc->lambda_erank_,
        pc->use_mip_filter_,
        freespace_cut_depth,
        track_max_weight,
        plane_cut_depth
    );
    GaussianRasterizer rasterizer(raster_settings);

    torch::Tensor dc = pc->getFeaturesDc();  // (n, 1, 3)
    torch::Tensor shs = pc->getFeaturesRest();  // (n, 15, 3)
    torch::Tensor colors_precomp; 
    torch::Tensor cov3D_precomp;

    auto rasterizer_result = rasterizer.forward(
                                    means3D,
                                    means2D,
                                    opacity,
                                    dc,
                                    shs,
                                    colors_precomp,
                                    scales,
                                    rotations,
                                    cov3D_precomp);
    auto rendered_image = std::get<0>(rasterizer_result);
    auto radii = std::get<1>(rasterizer_result);
    auto rendered_depth = std::get<2>(rasterizer_result);
    auto rendered_final_T = std::get<3>(rasterizer_result);
    auto rendered_distortion = std::get<4>(rasterizer_result);
    auto rendered_freespace = std::get<5>(rasterizer_result);
    auto max_weight = std::get<6>(rasterizer_result);

    if (use_planar) {
        if (torch::GradMode::is_enabled()) {
            auto d_fg_hw = rendered_depth.detach().squeeze(0);
            auto T_fg_hw = rendered_final_T.squeeze(0);
            auto opaque_mask = use_soft_alpha
                                   ? ((planar_hit.hit_mask > 0.5f) &
                                      (planar_alpha.detach() >= pc->planar_atlas_->Options().alpha_cull_thresh))
                                   : (planar_hit.hit_mask > 0.5f);
            auto near_plane_fg =
                opaque_mask & (d_fg_hw > planar_hit.depth - 0.22f) & (d_fg_hw < planar_hit.depth + 0.05f);
            pc->planar_atlas_->last_floater_reg_ =
                ((1.0f - T_fg_hw) * near_plane_fg.to(torch::kFloat32)).mean();
            if (use_soft_alpha && planar_alpha.defined()) {
                auto hit_f = (planar_hit.hit_mask > 0.5f).to(torch::kFloat32);
                pc->planar_atlas_->last_alpha_bin_reg_ =
                    (planar_alpha * (1.0f - planar_alpha) * hit_f).sum() / hit_f.sum().clamp_min(1.0f);
            }
        }
        auto c_planar = pc->planar_atlas_->SampleRGB(planar_hit);
        auto [c_hyb, d_hyb, T_hyb] = lightning::gs3d::PlanarAtlas::CompositeHybrid(
            rendered_image, rendered_depth, rendered_final_T, c_planar, planar_hit,
            /*early_z_clipped=*/true, bg_color, planar_alpha, alpha_ez_thresh);
        rendered_image = c_hyb;
        rendered_depth = d_hyb;
        rendered_final_T = (rendered_final_T.dim() == 3) ? T_hyb.unsqueeze(0) : T_hyb;
    }

    if (use_trained_exposure && !no_color) {
        auto T_2d = (rendered_final_T.dim() == 3) ? rendered_final_T.squeeze(0) : rendered_final_T;
        auto alpha_eff = (1.0f - T_2d).detach();

        if (cam_bilateral_grid.defined() && cam_bilateral_grid.dim() == 4 && cam_bilateral_grid.size(0) == 12) {
            rendered_image = applyBilateralGrid(rendered_image, cam_bilateral_grid, alpha_eff);
        } else {
            torch::Tensor exp_mat = (cam_exposure_3x4.defined() && cam_exposure_3x4.dim() == 2 &&
                                     cam_exposure_3x4.size(0) == 3 && cam_exposure_3x4.size(1) == 4)
                                        ? cam_exposure_3x4
                                        : pc->exposure_;
            if (exp_mat.defined() && exp_mat.dim() == 2 && exp_mat.size(0) == 3 && exp_mat.size(1) == 4) {
                auto E_mat = exp_mat.index({torch::indexing::Slice(), torch::indexing::Slice(0, 3)});
                auto E_bias = exp_mat.index({torch::indexing::Slice(), torch::indexing::Slice(3, 4)});
                const int64_t H = rendered_image.size(1);
                const int64_t W = rendered_image.size(2);
                auto bias_term = pc->mask_sky_ ? (E_bias * alpha_eff.reshape({1, -1})) : E_bias;
                rendered_image = (torch::matmul(E_mat, rendered_image.reshape({3, -1})) + bias_term).reshape({3, H, W});
            }
        }
    }

    return std::make_tuple(
        rendered_image,
        rendered_depth,   
        rendered_final_T,
        screenspace_points, 
        radii > 0,          
        radii,
        rendered_distortion,
        rendered_freespace,
        max_weight
    );
}