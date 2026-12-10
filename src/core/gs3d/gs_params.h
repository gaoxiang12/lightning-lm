//
// Created for Lightning-LM 3DGS integration
//

#ifndef LIGHTNING_GS3D_PARAMS_H
#define LIGHTNING_GS3D_PARAMS_H

#include <string>
#include <yaml-cpp/yaml.h>

namespace lightning::gs3d {

struct GSParams {
    // Camera intrinsics
    int width = 640;
    int height = 512;
    double fx = 646.78472;
    double fy = 646.65775;
    double cx = 313.456795;
    double cy = 261.399612;

    // Frame selection & depth completion
    int select_every_k_frame = 5;
    bool depth_completion = true;
    int patch_size = 10;
    double max_depth = 20.0;
    std::string engine_path = "";
    std::string promptda_engine_path = "";
    std::string lpips_path = "";
    bool evaluate_on_save = true;
    bool save_render_images = true;

    // Gaussian model & rendering
    int sh_degree = 3;
    bool white_background = false;
    bool random_background = false;
    bool convert_SHs_python = false;
    bool compute_cov3D_python = false;
    float lambda_erank = 0.0f;
    double scaling_scale = 1.0;

    // Optimization
    int max_iters = 100;
    double position_lr = 0.00016;
    double feature_lr = 0.0050;
    double opacity_lr = 0.05;
    double scaling_lr = 0.005;
    double rotation_lr = 0.001;
    double lambda_dssim = 0.2;
    bool optimize_depth = true;
    double lambda_depth = 0.005;
    bool iteration_decay = false;

    bool apply_exposure = false;
    double exposure_lr = 0.001;
    int skybox_points_num = 0;
    int skybox_radius = 1000;

    // Offline NDT-Anchored 3DGS parameters
    bool offline_ndt_mode = true;
    bool stage1_only = false;
    bool save_stage1_vis = true;
    int stage1_vis_num_frames = 8;
    double ndt_voxel_size = 0.5;
    double ndt_max_normal_bound = 0.04;
    double ndt_occ_depth_tol = 0.20;
    double ndt_max_depth = 60.0;
    int ndt_planar_coarse_stride = 8;
    int ndt_planar_fine_stride = 3;
    float ndt_grad_threshold = 22.0f;
    int ndt_max_gs_per_planar = 64;
    int ndt_max_pts_per_volumetric = 24;
    bool ndt_add_completion_free_gs = true;
    bool ndt_use_map_depth = true;               // true: 离线 5cm 全局地图防穿墙投影喂给 PromptDA; false: 旧在线滑窗稀疏深度
    double ndt_completion_max_depth = 35.0;
    int offline_total_iters = 5000;
    double offline_min_passes_per_view = 55.0;   // <= 0: disable auto-scaling; > 0: guarantee at least K passes/view
    int offline_max_total_iters = 150000;        // <= 0: unlimited ceiling on total view renders
    int offline_batch_size = 2;                  // multi-view gradient accumulation per optimizer step (>= 1)
    double offline_spatial_block_size = 35.0;    // XY spatial block size (m) for coherent multi-view batches (<= 0: off)
    double offline_hard_view_ratio = 0.25;       // fraction of views drawn from spatial+grad+online-loss importance sampler
    int offline_eval_interval = 0;               // 0: auto ~10 telemetry checkpoints; < 0: disable curve eval
    double offline_global_map_res = 0.05;
    int offline_max_gaussians = 0;  // <= 0: unlimited (no hard ceiling; governed naturally by ADC gradient & pruning)
    bool refine_extrinsic = true;
    bool refine_cam_poses = true;
    double extrinsic_lr = 0.0005;
    double cam_pose_lr = 0.00025;

    // Auto tour video export after 3DGS reconstruction
    bool save_tour_video = true;
    int tour_video_width = 1280;
    int tour_video_height = 720;
    int tour_video_fps = 30;
    double tour_video_fov = 70.0;
    double tour_video_speed = 6.0;
    double tour_video_max_sec = 45.0;
    double tour_video_height_offset = 0.5;
    double tour_video_smooth = 0.60;
    bool tour_video_overlay_traj = true;
    bool tour_video_minimap = true;
    bool tour_video_tech_style = true;
    bool tour_video_scan_sweep = true;

    // Hybrid Planar-NDT Differentiable Texture Atlas parameters
    bool use_planar_atlas = false;
    bool planar_atlas_include_walls = true;
    double planar_atlas_texel_size = 0.012;
    double planar_atlas_max_rms = 0.045;
    double planar_atlas_cull_thick = 0.06;
    int planar_atlas_min_voxels = 12;
    int planar_atlas_warm_epochs = 6;
    bool planar_atlas_auto_glass_punch = true;
    float planar_atlas_glass_l1_thresh = 0.068f;
    double planar_atlas_lr = 0.015;
    double planar_atlas_tv_weight = 0.008;
    double planar_atlas_floater_reg = 0.006;

    bool LoadFromYaml(const YAML::Node& root) {
        if (!root["gs3d"]) {
            return false;
        }
        const auto& gs = root["gs3d"];
        if (gs["camera"]) {
            const auto& cam = gs["camera"];
            if (cam["width"]) width = cam["width"].as<int>();
            if (cam["height"]) height = cam["height"].as<int>();
            if (cam["fx"]) fx = cam["fx"].as<double>();
            if (cam["fy"]) fy = cam["fy"].as<double>();
            if (cam["cx"]) cx = cam["cx"].as<double>();
            if (cam["cy"]) cy = cam["cy"].as<double>();
        }

        if (gs["select_every_k_frame"]) select_every_k_frame = gs["select_every_k_frame"].as<int>();
        if (gs["depth_completion"]) depth_completion = gs["depth_completion"].as<bool>();
        if (gs["patch_size"]) patch_size = gs["patch_size"].as<int>();
        if (gs["max_depth"]) max_depth = gs["max_depth"].as<double>();
        if (gs["engine_path"]) engine_path = gs["engine_path"].as<std::string>();
        if (gs["promptda_engine_path"]) promptda_engine_path = gs["promptda_engine_path"].as<std::string>();
        if (gs["lpips_path"]) lpips_path = gs["lpips_path"].as<std::string>();
        if (gs["evaluate_on_save"]) evaluate_on_save = gs["evaluate_on_save"].as<bool>();
        if (gs["save_render_images"]) save_render_images = gs["save_render_images"].as<bool>();

        if (gs["sh_degree"]) sh_degree = gs["sh_degree"].as<int>();
        if (gs["white_background"]) white_background = gs["white_background"].as<bool>();
        if (gs["random_background"]) random_background = gs["random_background"].as<bool>();
        if (gs["convert_SHs_python"]) convert_SHs_python = gs["convert_SHs_python"].as<bool>();
        if (gs["compute_cov3D_python"]) compute_cov3D_python = gs["compute_cov3D_python"].as<bool>();
        if (gs["lambda_erank"]) lambda_erank = gs["lambda_erank"].as<float>();
        if (gs["scaling_scale"]) scaling_scale = gs["scaling_scale"].as<double>();

        if (gs["max_iters"]) max_iters = gs["max_iters"].as<int>();
        if (gs["position_lr"]) position_lr = gs["position_lr"].as<double>();
        if (gs["feature_lr"]) feature_lr = gs["feature_lr"].as<double>();
        if (gs["opacity_lr"]) opacity_lr = gs["opacity_lr"].as<double>();
        if (gs["scaling_lr"]) scaling_lr = gs["scaling_lr"].as<double>();
        if (gs["rotation_lr"]) rotation_lr = gs["rotation_lr"].as<double>();
        if (gs["lambda_dssim"]) lambda_dssim = gs["lambda_dssim"].as<double>();
        if (gs["optimize_depth"]) optimize_depth = gs["optimize_depth"].as<bool>();
        if (gs["lambda_depth"]) lambda_depth = gs["lambda_depth"].as<double>();
        if (gs["iteration_decay"]) iteration_decay = gs["iteration_decay"].as<bool>();

        if (gs["apply_exposure"]) apply_exposure = gs["apply_exposure"].as<bool>();
        if (gs["exposure_lr"]) exposure_lr = gs["exposure_lr"].as<double>();
        if (gs["skybox_points_num"]) skybox_points_num = gs["skybox_points_num"].as<int>();
        if (gs["skybox_radius"]) skybox_radius = gs["skybox_radius"].as<int>();

        if (gs["offline_ndt_mode"]) offline_ndt_mode = gs["offline_ndt_mode"].as<bool>();
        if (gs["stage1_only"]) stage1_only = gs["stage1_only"].as<bool>();
        if (gs["save_stage1_vis"]) save_stage1_vis = gs["save_stage1_vis"].as<bool>();
        if (gs["stage1_vis_num_frames"]) stage1_vis_num_frames = gs["stage1_vis_num_frames"].as<int>();
        if (gs["ndt_voxel_size"]) ndt_voxel_size = gs["ndt_voxel_size"].as<double>();
        if (gs["ndt_max_normal_bound"]) ndt_max_normal_bound = gs["ndt_max_normal_bound"].as<double>();
        if (gs["ndt_occ_depth_tol"]) ndt_occ_depth_tol = gs["ndt_occ_depth_tol"].as<double>();
        if (gs["ndt_max_depth"]) ndt_max_depth = gs["ndt_max_depth"].as<double>();
        if (gs["ndt_planar_coarse_stride"]) ndt_planar_coarse_stride = gs["ndt_planar_coarse_stride"].as<int>();
        if (gs["ndt_planar_fine_stride"]) ndt_planar_fine_stride = gs["ndt_planar_fine_stride"].as<int>();
        if (gs["ndt_grad_threshold"]) ndt_grad_threshold = gs["ndt_grad_threshold"].as<float>();
        if (gs["ndt_max_gs_per_planar"]) ndt_max_gs_per_planar = gs["ndt_max_gs_per_planar"].as<int>();
        if (gs["ndt_max_pts_per_volumetric"]) ndt_max_pts_per_volumetric = gs["ndt_max_pts_per_volumetric"].as<int>();
        if (gs["ndt_add_completion_free_gs"]) ndt_add_completion_free_gs = gs["ndt_add_completion_free_gs"].as<bool>();
        if (gs["ndt_use_map_depth"]) ndt_use_map_depth = gs["ndt_use_map_depth"].as<bool>();
        if (gs["ndt_completion_max_depth"]) ndt_completion_max_depth = gs["ndt_completion_max_depth"].as<double>();
        if (gs["offline_total_iters"]) offline_total_iters = gs["offline_total_iters"].as<int>();
        if (gs["offline_min_passes_per_view"])
            offline_min_passes_per_view = gs["offline_min_passes_per_view"].as<double>();
        if (gs["offline_max_total_iters"]) offline_max_total_iters = gs["offline_max_total_iters"].as<int>();
        if (gs["offline_batch_size"]) offline_batch_size = gs["offline_batch_size"].as<int>();
        if (gs["offline_spatial_block_size"])
            offline_spatial_block_size = gs["offline_spatial_block_size"].as<double>();
        if (gs["offline_hard_view_ratio"]) offline_hard_view_ratio = gs["offline_hard_view_ratio"].as<double>();
        if (gs["offline_eval_interval"]) offline_eval_interval = gs["offline_eval_interval"].as<int>();
        if (gs["offline_global_map_res"]) offline_global_map_res = gs["offline_global_map_res"].as<double>();
        if (gs["offline_max_gaussians"]) offline_max_gaussians = gs["offline_max_gaussians"].as<int>();
        if (gs["refine_extrinsic"]) refine_extrinsic = gs["refine_extrinsic"].as<bool>();
        if (gs["refine_cam_poses"]) refine_cam_poses = gs["refine_cam_poses"].as<bool>();
        if (gs["extrinsic_lr"]) extrinsic_lr = gs["extrinsic_lr"].as<double>();
        if (gs["cam_pose_lr"]) cam_pose_lr = gs["cam_pose_lr"].as<double>();

        if (gs["save_tour_video"]) save_tour_video = gs["save_tour_video"].as<bool>();
        if (gs["tour_video_width"]) tour_video_width = gs["tour_video_width"].as<int>();
        if (gs["tour_video_height"]) tour_video_height = gs["tour_video_height"].as<int>();
        if (gs["tour_video_fps"]) tour_video_fps = gs["tour_video_fps"].as<int>();
        if (gs["tour_video_fov"]) tour_video_fov = gs["tour_video_fov"].as<double>();
        if (gs["tour_video_speed"]) tour_video_speed = gs["tour_video_speed"].as<double>();
        if (gs["tour_video_max_sec"]) tour_video_max_sec = gs["tour_video_max_sec"].as<double>();
        if (gs["tour_video_height_offset"]) tour_video_height_offset = gs["tour_video_height_offset"].as<double>();
        if (gs["tour_video_smooth"]) tour_video_smooth = gs["tour_video_smooth"].as<double>();
        if (gs["tour_video_overlay_traj"]) tour_video_overlay_traj = gs["tour_video_overlay_traj"].as<bool>();
        if (gs["tour_video_minimap"]) tour_video_minimap = gs["tour_video_minimap"].as<bool>();
        if (gs["tour_video_tech_style"]) tour_video_tech_style = gs["tour_video_tech_style"].as<bool>();
        if (gs["tour_video_scan_sweep"]) tour_video_scan_sweep = gs["tour_video_scan_sweep"].as<bool>();

        if (gs["use_planar_atlas"]) use_planar_atlas = gs["use_planar_atlas"].as<bool>();
        if (gs["planar_atlas_include_walls"])
            planar_atlas_include_walls = gs["planar_atlas_include_walls"].as<bool>();
        if (gs["planar_atlas_texel_size"]) planar_atlas_texel_size = gs["planar_atlas_texel_size"].as<double>();
        if (gs["planar_atlas_max_rms"]) planar_atlas_max_rms = gs["planar_atlas_max_rms"].as<double>();
        if (gs["planar_atlas_cull_thick"]) planar_atlas_cull_thick = gs["planar_atlas_cull_thick"].as<double>();
        if (gs["planar_atlas_min_voxels"]) planar_atlas_min_voxels = gs["planar_atlas_min_voxels"].as<int>();
        if (gs["planar_atlas_warm_epochs"]) planar_atlas_warm_epochs = gs["planar_atlas_warm_epochs"].as<int>();
        if (gs["planar_atlas_auto_glass_punch"])
            planar_atlas_auto_glass_punch = gs["planar_atlas_auto_glass_punch"].as<bool>();
        if (gs["planar_atlas_glass_l1_thresh"])
            planar_atlas_glass_l1_thresh = gs["planar_atlas_glass_l1_thresh"].as<float>();
        if (gs["planar_atlas_lr"]) planar_atlas_lr = gs["planar_atlas_lr"].as<double>();
        if (gs["planar_atlas_tv_weight"]) planar_atlas_tv_weight = gs["planar_atlas_tv_weight"].as<double>();
        if (gs["planar_atlas_floater_reg"]) planar_atlas_floater_reg = gs["planar_atlas_floater_reg"].as<double>();

        return true;
    }
};

}  // namespace lightning::gs3d

#endif  // LIGHTNING_GS3D_PARAMS_H

