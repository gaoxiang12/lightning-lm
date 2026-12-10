//
// Adapted from Gaussian-LIC for Lightning-LM ROS2 3DGS integration
//

#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <c10/cuda/CUDACachingAllocator.h>
#include <torch/torch.h>

#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>

#include "common/eigen_types.h"
#include "common/image_frame.h"
#include "core/gs3d/camera.h"
#include "core/gs3d/depth_completer.h"
#include "core/gs3d/eigen_utils.h"
#include "core/gs3d/general_utils.h"
#include "core/gs3d/gs_params.h"
#include "core/gs3d/ndt_anchor.h"
#include "core/gs3d/optim_utils.h"
#include "core/gs3d/planar_atlas.h"
#include "core/gs3d/rasterizer/renderer.h"
#include "core/gs3d/simple-knn/spatial.h"
#include "core/gs3d/tinyply.h"

const double C0 = 0.28209479177387814;
inline double RGB2SH(double color) { return (color - 0.5) / C0; }
inline torch::Tensor RGB2SH(torch::Tensor& rgb) { return (rgb - 0.5f) / C0; }

class Dataset {
   public:
    explicit Dataset(const lightning::gs3d::GSParams& prm)
        : fx_(prm.fx),
          fy_(prm.fy),
          cx_(prm.cx),
          cy_(prm.cy),
          select_every_k_frame_(prm.select_every_k_frame),
          depth_completion_(prm.depth_completion),
          patch_size_(prm.patch_size),
          max_depth_(prm.max_depth),
          all_frame_num_(0),
          is_keyframe_current_(false) {
        if (depth_completion_ && !prm.engine_path.empty()) {
            depth_completer_ = std::make_unique<DepthCompleter>(prm.engine_path, prm.width, prm.height);
        } else {
            depth_completion_ = false;
        }
    }

    void addFrame(const lightning::GSFrame::Ptr& cur_frame);

   public:
    double fx_ = 0;
    double fy_ = 0;
    double cx_ = 0;
    double cy_ = 0;

    int select_every_k_frame_;
    bool depth_completion_;
    int patch_size_;
    double max_depth_;

    int all_frame_num_;
    bool is_keyframe_current_;

    Eigen::aligned_vector<Eigen::Matrix3d> R_wc_;
    Eigen::aligned_vector<Eigen::Vector3d> t_wc_;

    Eigen::aligned_vector<Eigen::Vector3d> pointcloud_;
    Eigen::aligned_vector<Eigen::Vector3d> pointcolor_;
    std::vector<float> pointdepth_;
    std::vector<unsigned long> point_anchor_kf_;

    std::vector<std::shared_ptr<Camera>> train_cameras_;
    std::vector<std::shared_ptr<Camera>> test_cameras_;

    std::unique_ptr<DepthCompleter> depth_completer_;
};

#define GAUSSIAN_MODEL_TENSORS_TO_VEC                        \
    this->Tensor_vec_xyz_ = {this->xyz_};                    \
    this->Tensor_vec_feature_dc_ = {this->features_dc_};     \
    this->Tensor_vec_feature_rest_ = {this->features_rest_}; \
    this->Tensor_vec_opacity_ = {this->opacity_};            \
    this->Tensor_vec_scaling_ = {this->scaling_};            \
    this->Tensor_vec_rotation_ = {this->rotation_};          \
    this->Tensor_vec_exposure_ = {this->exposure_};

#define GAUSSIAN_MODEL_INIT_TENSORS(device_type)                                        \
    this->xyz_ = torch::empty(0, torch::TensorOptions().device(device_type));           \
    this->features_dc_ = torch::empty(0, torch::TensorOptions().device(device_type));   \
    this->features_rest_ = torch::empty(0, torch::TensorOptions().device(device_type)); \
    this->scaling_ = torch::empty(0, torch::TensorOptions().device(device_type));       \
    this->rotation_ = torch::empty(0, torch::TensorOptions().device(device_type));      \
    this->opacity_ = torch::empty(0, torch::TensorOptions().device(device_type));       \
    this->exposure_ = torch::empty(0, torch::TensorOptions().device(device_type));      \
    GAUSSIAN_MODEL_TENSORS_TO_VEC

class GaussianModel {
   public:
    explicit GaussianModel(const lightning::gs3d::GSParams& prm);

    torch::Tensor getScaling();
    torch::Tensor getRotation();
    torch::Tensor getXYZ();
    torch::Tensor getFeaturesDc();
    torch::Tensor getFeaturesRest();
    torch::Tensor getOpacity();
    /// Returns (filtered_scales, filtered_opacity) with 3D Mip-Splatting smoothing filter when active
    std::pair<torch::Tensor, torch::Tensor> getScalingAndOpacityWith3DFilter();
    /// Recomputes per-Gaussian 3D Mip-Splatting smoothing scale s_3D = c / max_sampling_rate across train cameras
    void compute3DFilter(const std::vector<std::shared_ptr<Camera>>& train_cameras);
    torch::Tensor getCovariance(int scaling_modifier);
    torch::Tensor getExposure();

    void initialize(const std::shared_ptr<Dataset>& dataset);
    void initializeFromNDT(const lightning::gs3d::NDTAnchorMap& ndt_map,
                           const std::vector<lightning::gs3d::InitialSubGaussian>& init_gs);
    void saveMap(const std::string& result_path);
    void trainingSetup();

    void densificationPostfix(torch::Tensor& new_xyz, torch::Tensor& new_features_dc,
                              torch::Tensor& new_features_rest, torch::Tensor& new_opacities,
                              torch::Tensor& new_scaling, torch::Tensor& new_rotation,
                              const std::vector<unsigned long>& new_anchor_kfs);

    /// 紧耦合 NDT-Anchored 受限增密（切平面内各向异性分裂继承 parent_ndt_idx_、渐进配额）与低不透明度/单视角浮尘裁剪
    void densifyAndPruneNDT(const torch::Tensor& avg_grad, float grad_thresh, int64_t max_gaussians,
                             float min_opacity, int64_t max_add_per_round = 38000,
                             const torch::Tensor& obs_view_count = torch::Tensor(),
                             const torch::Tensor& edge_view_only = torch::Tensor());

    /// 回环更新：根据每个关键帧的刚体修正量 ΔT = T_opt * T_prev^{-1} 刚体变换锚定高斯球
    void applyLoopClosureRigidTransform(const std::unordered_map<unsigned long, lightning::SE3>& kf_deltas);

   public:
    int sh_degree_;
    bool white_background_;
    bool random_background_;
    bool convert_SHs_python_;
    bool compute_cov3D_python_;
    double lambda_erank_;
    double scaling_scale_;

    int max_iters_;
    double position_lr_;
    double feature_lr_;
    double opacity_lr_;
    double scaling_lr_;
    double rotation_lr_;
    double lambda_dssim_;
    bool optimize_depth_;
    double lambda_depth_;
    double lambda_lidar_depth_ = 0.08;
    double lambda_distortion_ = 0.005;
    double lambda_freespace_ = 0.05;
    double freespace_margin_ = 0.25;
    double lambda_sh_reg_ = 0.002;
    double lambda_free_opacity_ = 0.0005;
    bool use_mip_filter_ = true;
    double mip_3d_filter_scale_ = 0.15;
    bool use_abs_grad_ = true;
    double abs_grad_thresh_ = 0.00048;
    bool prune_single_view_free_ = true;
    bool blur_downweight_ = true;
    int calib_prepass_views_ = 1500;
    bool mask_sky_ = false;
    bool mask_dynamic_ = true;
    double lambda_sky_empty_ = 0.05;
    int sky_empty_erode_px_ = 2;
    double max_gaussian_scale_ = 0.80;
    double max_gaussian_aspect_ = 45.0;
    bool iteration_decay_;

    bool apply_exposure_;
    double exposure_lr_;
    bool use_bilateral_grid_ = false;
    int bilagrid_x_ = 12;
    int bilagrid_y_ = 8;
    int bilagrid_w_ = 8;
    double bilagrid_lr_ = 0.005;
    double bilagrid_tv_weight_ = 0.05;
    double bilagrid_temp_weight_ = 0.05;
    double bilagrid_id_weight_ = 0.01;
    int skybox_points_num_;
    int skybox_radius_;

    int offline_max_gaussians_ = 650000;
    double offline_min_passes_per_view_ = 55.0;
    int offline_max_total_iters_ = 150000;
    int offline_batch_size_ = 2;
    double offline_spatial_block_size_ = 35.0;
    double offline_hard_view_ratio_ = 0.25;
    int offline_eval_interval_ = 0;
    bool refine_extrinsic_ = true;
    bool refine_cam_poses_ = true;
    double extrinsic_lr_ = 0.0005;
    double cam_pose_lr_ = 0.00025;

    torch::Tensor xyz_;
    torch::Tensor features_dc_;
    torch::Tensor features_rest_;
    torch::Tensor scaling_;
    torch::Tensor rotation_;
    torch::Tensor opacity_;
    torch::Tensor exposure_;

    // 紧耦合 NDT-Anchored 静态锚点表与父索引（ndt_anchored_mode_ == true 时启用）
    bool ndt_anchored_mode_ = false;
    torch::Tensor anchor_mu_;       // [K, 3] 世界系 NDT 均值
    torch::Tensor anchor_R_;        // [K, 3, 3] 局部到世界旋转矩阵
    torch::Tensor anchor_q_;        // [K, 4] 局部到世界四元数 (w, x, y, z)
    torch::Tensor anchor_bound_;    // [K, 3] 局部三轴偏移限幅 (Planar: [ext_uv, ext_uv, delta_k])
    torch::Tensor anchor_type_;     // [K] int8 (0=Planar, 1=Linear, 2=Volumetric)
    torch::Tensor parent_ndt_idx_;  // [N] int64 (-1=Free, >=0=Anchored)
    torch::Tensor filter_3d_;       // [N, 1] float32 3D Mip-Splatting smoothing sigma_3D (m)

    std::vector<unsigned long> parent_kf_ids_;

    std::vector<torch::Tensor> Tensor_vec_xyz_, Tensor_vec_feature_dc_, Tensor_vec_feature_rest_, Tensor_vec_opacity_,
        Tensor_vec_scaling_, Tensor_vec_rotation_, Tensor_vec_exposure_;

    std::shared_ptr<torch::optim::Adam> optimizer_;
    std::shared_ptr<SparseGaussianAdam> sparse_optimizer_;
    std::shared_ptr<torch::optim::Adam> exposure_optimizer_;

    // Optional Differentiable Planar-NDT Texture Atlas for Hybrid 3DGS Rendering & Joint Training
    std::shared_ptr<lightning::gs3d::PlanarAtlas> planar_atlas_;
    double planar_atlas_tv_weight_ = 0.008;
    double planar_atlas_floater_reg_ = 0.006;
    double planar_atlas_alpha_bin_weight_ = 0.002;

    bool is_init_;
    torch::Tensor bg_;

    std::chrono::steady_clock::time_point t_start_;
    std::chrono::steady_clock::time_point t_end_;
    double t_forward_;
    double t_backward_;
    double t_step_;
    double t_optlist_;
    double t_tocuda_;
};

void extend(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc);
double optimize(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc);
struct ExtrinsicCalibResult {
    Eigen::Vector3d d_omega = Eigen::Vector3d::Zero();
    Eigen::Vector3d d_trans = Eigen::Vector3d::Zero();
    double dt_img = 0.0;
    bool significant = false;
};

ExtrinsicCalibResult calibrateExtrinsicPrepass(const std::shared_ptr<Dataset>& dataset,
                                               std::shared_ptr<GaussianModel>& pc, int prepass_views);
void optimizeOfflineNDT(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc, int total_iters,
                        const std::string& save_path = "");
void evaluateVisualQuality(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc,
                           const std::string& result_path, const std::string& lpips_path,
                           bool save_render_images = true);

