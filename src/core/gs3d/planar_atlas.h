//
// Native C++/CUDA Differentiable Planar-NDT Texture Atlas for Hybrid 3DGS Mapping & Viewing
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Core>
#include <opencv2/core.hpp>
#include <torch/torch.h>

#include "core/gs3d/ndt_anchor.h"

class Camera;

namespace lightning::gs3d {

struct PlanarAtlasOptions {
    bool include_walls = true;       // false: ground-only super-planes; true: ground + flat walls
    double merge_angle_deg = 6.0;    // BFS neighbor normal angle threshold (deg)
    double merge_dist_m = 0.05;      // BFS neighbor coplanar distance threshold (m)
    double max_plane_span_m = 28.0;  // max BFS radial span from seed (splits long gently-sloped campus roads cleanly)
    int min_voxels = 12;             // minimum 0.5m NDT voxels per super-plane (>= 3 m^2)
    double max_rms_m = 0.045;        // maximum point-to-plane RMS thickness (m)
    double texel_size = 0.012;       // target physical texel size (m/px)
    int max_tex_dim = 2048;          // max per-plane texture dimension (px)
    int max_atlas_dim = 5120;        // max total atlas canvas dimension (px)
    double cull_thick_m = 0.06;      // normal band half-thickness for planar Gaussian skipping/culling (m)
    int warm_epochs = 6;             // Stage-1 warm-start epochs before auto glass hole-punching
    bool auto_glass_punch = true;    // automatically punch out high-residual glass/parallax wall patches
    float glass_l1_thresh = 0.068f;  // multi-view smoothed L1 error threshold for wall hole-punching
    double tv_weight = 0.008;        // TV regularization weight on fine texture residual
    double floater_reg_weight = 0.004;
    double atlas_lr = 0.015;
    bool use_soft_alpha = true;       // P1-1: differentiable alpha_atlas_ channel for walls (smooth 3DGS handover)
    double alpha_lr = 0.03;           // masked Adam LR for alpha_logit_
    double alpha_bin_weight = 0.002;  // binarization regularizer mean(alpha * (1 - alpha)) on hit wall pixels
    float alpha_early_z_thresh = 0.92f;  // alpha >= thresh gets hard CUDA Early-Z clipping
    float alpha_cull_thresh = 0.85f;     // alpha >= thresh suppresses redundant 3DGS init/densification
    float min_depth = 0.3f;
    float max_depth = 65.0f;
};

struct SuperPlane {
    int id = -1;
    std::string kind = "other";  // "ground", "wall", "other"
    int num_voxels = 0;
    int num_pts = 0;
    float rms_m = 0.0f;
    float area_m2 = 0.0f;

    Eigen::Vector3f mu = Eigen::Vector3f::Zero();
    Eigen::Vector3f t1 = Eigen::Vector3f::UnitX();
    Eigen::Vector3f t2 = Eigen::Vector3f::UnitY();
    Eigen::Vector3f n = Eigen::Vector3f::UnitZ();

    float u_min = 0.0f, u_max = 0.0f;
    float v_min = 0.0f, v_max = 0.0f;
    float texel_size = 0.012f;
    int W_tex = 0, H_tex = 0;

    // Bin-packed rectangle on single 2D atlas canvas (pixels)
    int atlas_x0 = 0, atlas_y0 = 0;

    // CPU occupancy mask (CV_8UC1: 255=valid, 0=invalid), size H_tex x W_tex
    cv::Mat occ_mask;
};

struct PlanarHitResult {
    int W = 0;
    int H = 0;
    torch::Tensor hit_mask;    // [H, W] float32 (1.0=hit, 0.0=miss)
    torch::Tensor depth;       // [H, W] float32 (1e6 on miss)
    torch::Tensor uv;          // [1, H, W, 2] float32 normalized [-1, 1] for grid_sample
    torch::Tensor dirs_u;      // [1, 3, H, W] float32 unit world ray direction
    torch::Tensor mip_fine_w;  // [1, 1, H, W] float32 footprint/grazing attenuation weight
    torch::Tensor mip_lod;     // [1, 1, H, W] float32 continuous 4-level mip LOD in [0, 3]
    torch::Tensor aniso_duv;   // [1, H, W, 2] float32 normalized major-axis anisotropic tap offset
};

// CUDA kernel launcher (implemented in planar_atlas_kernel.cu)
void LaunchPlanarIntersectRaysCUDA(
    int W, int H,
    float fx, float fy, float cx, float cy,
    const float* R_wc_gpu,
    const float* t_wc_gpu,
    int M,
    const float* plane_mu,
    const float* plane_t1,
    const float* plane_t2,
    const float* plane_n,
    const float* plane_uv_bounds,
    const float* plane_uv_affine,
    const float* plane_texel_sizes,
    const uint8_t* atlas_occ_u8,
    int W_a, int H_a,
    float min_depth, float max_depth,
    float* out_hit_mask,
    float* out_depth,
    float* out_uv,
    float* out_dirs_u,
    float* out_mip_w,
    float* out_mip_lod,
    float* out_aniso_duv);

class PlanarAtlas {
   public:
    PlanarAtlas() = default;

    /// Step 1: Merge coplanar 0.5m Planar NDT voxels into Super-Planes & pack single 2D atlas canvas
    /// Optional cam_positions enables trajectory-relative ground classification on hilly/sloped outdoor campuses.
    bool BuildFromNDT(const NDTAnchorMap& ndt_map, const PlanarAtlasOptions& opt,
                      const std::vector<Eigen::Vector3d>& cam_positions = {});

    /// Step 2: Multi-view back-projection init + fast warm-start + automatic glass/parallax hole-punching
    void WarmStartAndAutoPunch(const std::vector<std::shared_ptr<Camera>>& train_cams);

    /// Check if a 3D world point falls within +/- thick_m of any valid Super-Plane texel
    bool IsPointOnAtlas(const Eigen::Vector3d& p_world, double thick_m = -1.0) const;

    /// Fast GPU ray-plane intersection (<0.15 ms at 640x512 on desktop GPU)
    PlanarHitResult IntersectRays(const torch::Tensor& R_wc_gpu,
                                  const torch::Tensor& t_wc_gpu,
                                  int W, int H,
                                  float fx, float fy, float cx, float cy) const;

    /// Differentiable bilinear sampling of coarse + mip-weighted fine albedo + degree-1 SH residual
    torch::Tensor SampleRGB(const PlanarHitResult& hit) const;

    /// Differentiable bilinear sampling of plane opacity alpha_plane in (0, 1) on hit pixels (0 off-plane) [H, W]
    torch::Tensor SampleAlpha(const PlanarHitResult& hit) const;

    /// Sync GPU sigmoid(alpha_logit_) down to CPU cache for IsPointOnAtlas() densification/culling gating
    void SyncAlphaMaskToCPU();

    /// Differentiable depth-aware hybrid compositing of non-planar 3DGS over planar texture.
    /// When early_z_clipped == true:
    ///   - Pixels with alpha_plane >= alpha_early_z_thresh were hard-clipped by CUDA Early-Z at hit.depth + eps
    ///     and use exact opaque front-to-back compositing: C = C_fg_strict + T_fg * C_planar.
    ///   - Pixels with alpha_plane < alpha_early_z_thresh were NOT clipped, so c_fg contains full 3DGS
    ///     (foreground + behind-plane) and blends smoothly via w_plane = T_to_plane * alpha_plane!
    /// Returns {c_hybrid [3, H, W], d_hybrid [1, H, W], T_hybrid [H, W]}
    static std::tuple<torch::Tensor, torch::Tensor, torch::Tensor> CompositeHybrid(
        const torch::Tensor& c_fg,
        const torch::Tensor& d_fg,
        const torch::Tensor& T_fg,
        const torch::Tensor& c_planar,
        const PlanarHitResult& hit,
        bool early_z_clipped = false,
        const torch::Tensor& bg_color = torch::Tensor(),
        const torch::Tensor& alpha_plane = torch::Tensor(),
        float alpha_early_z_thresh = 0.92f);

    /// Smooth L2 gradient + SH-1 regularization loss (for optional inspection)
    torch::Tensor TvLoss() const;

    /// Clamp atlas parameters to physical bounds to keep occluded texels & SH-1 clean
    void ClampParams();

    /// Reset visibility-masked Adam moment buffers (e.g. between Stage-1 warm-start and Stage-2)
    void ResetOptimizerState();

    /// Visibility-masked Adam step (updates ONLY texels with nonzero photometric grad)
    /// + unconditionally-stable explicit proximal Laplacian smoothing & L2 decay on tex_fine / sh1_atlas
    void StepMaskedAdam(double lr_mult, bool update_sh1 = true);

    /// Legacy dense Adam helpers (retained for API compatibility)
    std::shared_ptr<torch::optim::Adam> CreateOptimizer(double lr_scale = 1.0);
    void UpdateOptimizerLR(const std::shared_ptr<torch::optim::Adam>& opt, double lr_mult) const;

    /// Save planes.yaml, atlas_albedo.png, atlas_occ.png, atlas_sh1.bin, and planar_mesh.obj/mtl
    bool Save(const std::string& dir_path) const;

    /// Load planes.yaml, atlas_albedo.png, atlas_occ.png, atlas_sh1.bin onto GPU for viewing/inference
    bool Load(const std::string& dir_path);

    bool IsValid() const { return valid_ && !planes_.empty(); }
    int NumPlanes() const { return static_cast<int>(planes_.size()); }
    int AtlasWidth() const { return W_a_; }
    int AtlasHeight() const { return H_a_; }
    float TotalAreaM2() const;
    const PlanarAtlasOptions& Options() const { return opt_; }
    const std::vector<SuperPlane>& Planes() const { return planes_; }

    // Differentiable GPU parameters (public for checkpointing / inspection)
    torch::Tensor tex_coarse_;       // [1, 3, H_a/4, W_a/4]
    torch::Tensor tex_fine_;         // [1, 3, H_a, W_a]
    torch::Tensor sh1_atlas_;        // [1, 9, H_a/16, W_a/16]
    torch::Tensor alpha_logit_;      // [1, 1, H_a/4, W_a/4] differentiable opacity logit (walls optimizable, ground opaque)
    torch::Tensor last_floater_reg_; // scalar differentiable floater opacity regularizer from latest render()
    torch::Tensor last_alpha_bin_reg_; // scalar differentiable binarization regularizer mean(alpha*(1-alpha))

   private:
    void PackAtlasAndUploadGPU();
    void UploadOccupancyToGPU();

    PlanarAtlasOptions opt_;
    bool valid_ = false;
    std::vector<SuperPlane> planes_;
    int W_a_ = 0;
    int H_a_ = 0;

    // CPU single-canvas occupancy mask (CV_8UC1, H_a x W_a, 255=valid)
    cv::Mat atlas_occ_cpu_;
    // CPU coarse alpha cache (CV_8UC1, H_a/4 x W_a/4, 0..255 = round(255 * sigmoid(alpha_logit_)))
    cv::Mat atlas_alpha_cpu_;

    // GPU plane geometry buffers
    torch::Tensor plane_mu_gpu_;          // [M, 3]
    torch::Tensor plane_t1_gpu_;          // [M, 3]
    torch::Tensor plane_t2_gpu_;          // [M, 3]
    torch::Tensor plane_n_gpu_;           // [M, 3]
    torch::Tensor plane_uv_bounds_gpu_;   // [M, 4] (u_min, u_max, v_min, v_max)
    torch::Tensor plane_uv_affine_gpu_;   // [M, 4] (u_scale, u_bias, v_scale, v_bias)
    torch::Tensor plane_texel_sizes_gpu_; // [M]
    torch::Tensor atlas_occ_u8_gpu_;      // [H_a, W_a] uint8
    torch::Tensor atlas_occ_f32_gpu_;     // [1, 1, H_a, W_a] float32
    torch::Tensor alpha_wall_mask_c_;     // [1, 1, H_a/4, W_a/4] float32 (1.0 on non-ground walls, 0.0 on ground)

    // Visibility-masked Adam states for tex_coarse_, tex_fine_, sh1_atlas_, alpha_logit_
    struct MaskedAdamState {
        torch::Tensor m;
        torch::Tensor v;
        torch::Tensor step;  // [1, 1, H, W] per-texel update counter
    };
    MaskedAdamState opt_coarse_;
    MaskedAdamState opt_fine_;
    MaskedAdamState opt_sh1_;
    MaskedAdamState opt_alpha_;
};

}  // namespace lightning::gs3d
