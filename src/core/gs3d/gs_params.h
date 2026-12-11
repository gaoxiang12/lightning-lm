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
    double lambda_depth = 0.015;
    double lambda_lidar_depth = 0.08;
    double lambda_distortion = 0.005;
    double lambda_freespace = 0.05;
    double freespace_margin = 0.25;
    double lambda_sh_reg = 0.002;
    double lambda_free_opacity = 0.0005;
    bool use_mip_filter = true;
    double mip_3d_filter_scale = 0.15;
    bool use_abs_grad = true;
    double abs_grad_thresh = 0.00048;
    bool prune_single_view_free = true;
    bool blur_downweight = true;
    int calib_prepass_views = 1500;
    bool ndt_completion_mv_check = true;
    bool mask_sky = false;
    bool mask_dynamic = true;
    double lambda_sky_empty = 0.05;
    int sky_empty_erode_px = 2;
    double max_gaussian_scale = 0.80;
    double max_gaussian_aspect = 45.0;
    bool use_sam3_masks = false;
    bool sam3_mask_test_views = true;
    std::string sam3_python_bin = "/data/gaoxiang/Code/starVLA/.venv-sam3/bin/python";
    std::string sam3_script_path = "./scripts/sam3_mask_worker.py";
    std::string sam3_weights_path = "/data/gaoxiang/Code/starVLA/playground/Pretrained/sam3";
    std::string sam3_sky_prompts = "sky";
    std::string sam3_dyn_prompts = "person";
    int sam3_batch_size = 8;
    bool iteration_decay = false;

    bool apply_exposure = false;
    double exposure_lr = 0.001;
    bool use_bilateral_grid = false;
    int bilagrid_x = 12;
    int bilagrid_y = 8;
    int bilagrid_w = 8;
    double bilagrid_lr = 0.005;
    double bilagrid_tv_weight = 0.05;
    double bilagrid_temp_weight = 0.05;
    double bilagrid_id_weight = 0.01;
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
    double ndt_ego_clear_radius = 0.45;          // 轨迹走廊自车/动态残影水平清理半径 (m), <=0 关闭
    double ndt_ego_clear_z_min = -0.25;          // 相对相机高度下界 (m)
    double ndt_ego_clear_z_max = 0.70;           // 相对相机高度上界 (m)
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
    int planar_atlas_max_dim = 5120;
    double planar_atlas_max_rms = 0.045;
    double planar_atlas_cull_thick = 0.06;
    int planar_atlas_min_voxels = 12;
    int planar_atlas_warm_epochs = 6;
    bool planar_atlas_auto_glass_punch = true;
    float planar_atlas_glass_l1_thresh = 0.068f;
    double planar_atlas_lr = 0.015;
    double planar_atlas_tv_weight = 0.008;
    double planar_atlas_floater_reg = 0.006;
    bool planar_atlas_use_soft_alpha = true;
    double planar_atlas_alpha_lr = 0.03;
    double planar_atlas_alpha_bin_weight = 0.002;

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
        if (gs["lambda_lidar_depth"]) lambda_lidar_depth = gs["lambda_lidar_depth"].as<double>();
        if (gs["lambda_distortion"]) lambda_distortion = gs["lambda_distortion"].as<double>();
        if (gs["lambda_freespace"]) lambda_freespace = gs["lambda_freespace"].as<double>();
        if (gs["freespace_margin"]) freespace_margin = gs["freespace_margin"].as<double>();
        if (gs["lambda_sh_reg"]) lambda_sh_reg = gs["lambda_sh_reg"].as<double>();
        if (gs["lambda_free_opacity"]) lambda_free_opacity = gs["lambda_free_opacity"].as<double>();
        if (gs["use_mip_filter"]) use_mip_filter = gs["use_mip_filter"].as<bool>();
        if (gs["mip_3d_filter_scale"]) mip_3d_filter_scale = gs["mip_3d_filter_scale"].as<double>();
        if (gs["use_abs_grad"]) use_abs_grad = gs["use_abs_grad"].as<bool>();
        if (gs["abs_grad_thresh"]) abs_grad_thresh = gs["abs_grad_thresh"].as<double>();
        if (gs["prune_single_view_free"]) prune_single_view_free = gs["prune_single_view_free"].as<bool>();
        if (gs["blur_downweight"]) blur_downweight = gs["blur_downweight"].as<bool>();
        if (gs["calib_prepass_views"]) calib_prepass_views = gs["calib_prepass_views"].as<int>();
        if (gs["ndt_completion_mv_check"]) ndt_completion_mv_check = gs["ndt_completion_mv_check"].as<bool>();
        if (gs["mask_sky"]) mask_sky = gs["mask_sky"].as<bool>();
        if (gs["mask_dynamic"]) mask_dynamic = gs["mask_dynamic"].as<bool>();
        if (gs["lambda_sky_empty"]) lambda_sky_empty = gs["lambda_sky_empty"].as<double>();
        if (gs["sky_empty_erode_px"]) sky_empty_erode_px = gs["sky_empty_erode_px"].as<int>();
        if (gs["max_gaussian_scale"]) max_gaussian_scale = gs["max_gaussian_scale"].as<double>();
        if (gs["max_gaussian_aspect"]) max_gaussian_aspect = gs["max_gaussian_aspect"].as<double>();
        if (gs["use_sam3_masks"]) use_sam3_masks = gs["use_sam3_masks"].as<bool>();
        if (gs["sam3_mask_test_views"]) sam3_mask_test_views = gs["sam3_mask_test_views"].as<bool>();
        if (gs["sam3_python_bin"]) sam3_python_bin = gs["sam3_python_bin"].as<std::string>();
        if (gs["sam3_script_path"]) sam3_script_path = gs["sam3_script_path"].as<std::string>();
        if (gs["sam3_weights_path"]) sam3_weights_path = gs["sam3_weights_path"].as<std::string>();
        if (gs["sam3_sky_prompts"]) sam3_sky_prompts = gs["sam3_sky_prompts"].as<std::string>();
        if (gs["sam3_dyn_prompts"]) sam3_dyn_prompts = gs["sam3_dyn_prompts"].as<std::string>();
        if (gs["sam3_batch_size"]) sam3_batch_size = gs["sam3_batch_size"].as<int>();
        if (gs["iteration_decay"]) iteration_decay = gs["iteration_decay"].as<bool>();

        if (gs["apply_exposure"]) apply_exposure = gs["apply_exposure"].as<bool>();
        if (gs["exposure_lr"]) exposure_lr = gs["exposure_lr"].as<double>();
        if (gs["use_bilateral_grid"]) use_bilateral_grid = gs["use_bilateral_grid"].as<bool>();
        if (gs["bilagrid_x"]) bilagrid_x = gs["bilagrid_x"].as<int>();
        if (gs["bilagrid_y"]) bilagrid_y = gs["bilagrid_y"].as<int>();
        if (gs["bilagrid_w"]) bilagrid_w = gs["bilagrid_w"].as<int>();
        if (gs["bilagrid_lr"]) bilagrid_lr = gs["bilagrid_lr"].as<double>();
        if (gs["bilagrid_tv_weight"]) bilagrid_tv_weight = gs["bilagrid_tv_weight"].as<double>();
        if (gs["bilagrid_temp_weight"]) bilagrid_temp_weight = gs["bilagrid_temp_weight"].as<double>();
        if (gs["bilagrid_id_weight"]) bilagrid_id_weight = gs["bilagrid_id_weight"].as<double>();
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
        if (gs["ndt_ego_clear_radius"]) ndt_ego_clear_radius = gs["ndt_ego_clear_radius"].as<double>();
        if (gs["ndt_ego_clear_z_min"]) ndt_ego_clear_z_min = gs["ndt_ego_clear_z_min"].as<double>();
        if (gs["ndt_ego_clear_z_max"]) ndt_ego_clear_z_max = gs["ndt_ego_clear_z_max"].as<double>();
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
        if (gs["planar_atlas_max_dim"]) planar_atlas_max_dim = gs["planar_atlas_max_dim"].as<int>();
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
        if (gs["planar_atlas_use_soft_alpha"])
            planar_atlas_use_soft_alpha = gs["planar_atlas_use_soft_alpha"].as<bool>();
        if (gs["planar_atlas_alpha_lr"]) planar_atlas_alpha_lr = gs["planar_atlas_alpha_lr"].as<double>();
        if (gs["planar_atlas_alpha_bin_weight"])
            planar_atlas_alpha_bin_weight = gs["planar_atlas_alpha_bin_weight"].as<double>();

        return true;
    }
};

}  // namespace lightning::gs3d

#endif  // LIGHTNING_GS3D_PARAMS_H

