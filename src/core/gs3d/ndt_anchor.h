//
// Offline 0.5m NDT Anchor Builder, Hard-Occlusion Depth Renderer & Hierarchical Sub-Gaussian Initializer
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <opencv2/core.hpp>

#include "common/eigen_types.h"
#include "common/point_def.h"

namespace lightning::gs3d {

enum class NDTType : uint8_t {
    PLANAR = 0,
    LINEAR = 1,
    VOLUMETRIC = 2,
};

struct NDTAnchor {
    int id = -1;
    Eigen::Vector3i grid_key = Eigen::Vector3i::Zero();
    NDTType type = NDTType::VOLUMETRIC;

    Eigen::Vector3d mu = Eigen::Vector3d::Zero();          // 世界系均值
    Eigen::Matrix3d cov = Eigen::Matrix3d::Identity();     // 世界系协方差
    Eigen::Matrix3d R = Eigen::Matrix3d::Identity();       // 列向量 [t1, t2, n], det(R)=+1
    Eigen::Quaterniond q = Eigen::Quaterniond::Identity(); // 局部到世界的四元数
    Eigen::Vector3d evals = Eigen::Vector3d::Zero();       // lambda_1 >= lambda_2 >= lambda_3
    double normal_bound = 0.04;                            // 法向偏移限幅 delta_k (m)

    Eigen::Vector3d local_min = Eigen::Vector3d::Zero();   // 体素内点在局部系下的最小包络
    Eigen::Vector3d local_max = Eigen::Vector3d::Zero();   // 体素内点在局部系下的最大包络
    std::vector<Eigen::Vector2d> planar_hull;              // Planar 体素切平面点云 2D 凸包（消除 0.5m 矩形锯齿）

    int num_pts = 0;
    std::vector<Eigen::Vector3d> pts_world;                // 保留的体素内点（用于 Linear/Volumetric 初始化）
    std::vector<Eigen::Vector3f> map_pts_local;            // 全部 5cm 全局地图点相对 mu 的局部浮点偏移（用于离线视锥深度投影）
};

struct OfflineView {
    int frame_idx = 0;
    bool is_train = true;
    std::string image_name;
    double timestamp = 0.0;

    int width = 0;
    int height = 0;
    double fx = 0.0, fy = 0.0, cx = 0.0, cy = 0.0;

    Eigen::Matrix3d R_wc = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_wc = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 1> cam_twist = Eigen::Matrix<double, 6, 1>::Zero();

    cv::Mat image_bgr;           // CV_8UC3 去畸变原图
    cv::Mat sparse_depth;        // CV_32FC1 原始在线滑窗雷达稀疏深度图
    cv::Mat map_depth;           // CV_32FC1 离线 5cm 全局地图防穿墙投影深度图
    cv::Mat planar_depth;        // CV_32FC1 0.5m Planar NDT 硬遮挡连续深度图
    cv::Mat planar_vid;          // CV_32SC1 每个像素命中的 Planar NDT ID (-1 表示未命中)
    cv::Mat fused_depth;         // CV_32FC1 Planar NDT + 前景可见点云融合深度图
    cv::Mat ndt_class_vis;       // CV_8UC3  NDT 分类投影可视化图 (仅对抽样帧生成)
    cv::Mat completed_sparse;    // CV_32FC1 SPNet 深度补全结果 (输入 sparse_depth)
    cv::Mat completed_fused;     // CV_32FC1 SPNet 深度补全结果 (输入 fused_depth)
    cv::Mat promptda_sparse;     // CV_32FC1 PromptDA 深度补全结果 (输入在线滑窗 sparse_depth)
    cv::Mat promptda_map;        // CV_32FC1 PromptDA 深度补全结果 (输入离线 5cm 全局地图 map_depth)
    cv::Mat promptda_fused;      // CV_32FC1 PromptDA 深度补全结果 (输入 fused_depth 低分稠密 prompt)
    cv::Mat sky_mask;            // CV_8UC1  天空掩码 (255=天空, 0=真实场景; 优先来自 SAM 3)
    cv::Mat dynamic_mask;        // CV_8UC1  动态行人/目标掩码 (255=动态目标, 0=静态场景; 来自 SAM 3)
};

enum class SubGaussianSource : uint8_t {
    PLANAR_RAY = 0,
    LINEAR_PTS = 1,
    VOLUMETRIC_PTS = 2,
    FREE_COMPLETION = 3,
};

struct InitialSubGaussian {
    int parent_ndt_id = -1;  // >= 0: 绑定至对应 NDTAnchor; -1: Free Gaussian
    SubGaussianSource source = SubGaussianSource::FREE_COMPLETION;

    Eigen::Vector3d pos_world = Eigen::Vector3d::Zero();
    Eigen::Vector3d local_offset = Eigen::Vector3d::Zero();  // 仅 parent_ndt_id >= 0 有效
    Eigen::Vector3d color_rgb = Eigen::Vector3d::Zero();     // [0, 1]
    Eigen::Vector3d scale = Eigen::Vector3d::Constant(0.02); // 初始物理尺度 (m)
    float opacity = 0.5f;
};

struct NDTAnchorOptions {
    double voxel_size = 0.5;
    int min_pts_planar = 6;
    int min_pts_linear = 5;
    double planar_ratio_th = 0.35;       // P = (s2 - s3) / s1
    double planar_thickness_ratio = 0.35; // s3 / s2
    double planar_max_sigma3 = 0.06;     // m
    double linear_ratio_th = 0.55;       // L = (s1 - s2) / s1
    double linear_max_sigma2 = 0.08;     // m
    double max_normal_bound = 0.04;      // Planar 子高斯法向最大偏移 delta_max (m)
    double min_normal_bound = 0.015;     // Planar 子高斯法向最小偏移 (m)
    double planar_patch_margin = 0.032;  // 切平面 2D 凸包外扩余量 (m)，弥合 5cm 点云体素微缝且不鼓边

    double min_depth = 0.3;
    double max_depth = 60.0;
    double occ_depth_tol = 0.20;         // 硬遮挡深度容差 (m)

    // Planar 射线求交自适应采样参数
    int planar_coarse_stride = 8;        // 低纹理区步长 (px)
    int planar_fine_stride = 3;          // 高梯度区步长 (px)
    float grad_threshold = 22.0f;        // Sobel 梯度阈值
    int max_gaussians_per_planar = 64;   // 单个 0.5m Planar 体素上限
    int max_pts_per_volumetric = 24;     // 单个 0.5m Linear/Volumetric 体素上限

    // 盲区深度补全采样参数
    int completion_patch_size = 10;
    double completion_max_depth = 35.0;
    bool completion_mv_check = true;     // 多视角深度一致性与自由空间冲突校验，抑制 PromptDA 浮尘

    // 机器人/自车轨迹走廊自由空间清理（剔除车顶/车身自击点及沿轨迹动态目标残影）
    double ego_clear_radius = 0.45;  // 水平清理半径 (m), <= 0 关闭
    double ego_clear_z_min = -0.25;  // 相对相机高度下界 (m)，应保持在地面上方
    double ego_clear_z_max = 0.70;   // 相对相机高度上界 (m)
};

struct NDTStats {
    size_t total_voxels = 0;
    size_t planar_voxels = 0;
    size_t linear_voxels = 0;
    size_t volumetric_voxels = 0;
    size_t visible_planar_voxels = 0;
    size_t init_planar_gs = 0;
    size_t init_linear_gs = 0;
    size_t init_volumetric_gs = 0;
    size_t init_free_gs = 0;
};

class NDTAnchorMap {
   public:
    explicit NDTAnchorMap(const NDTAnchorOptions& opt = NDTAnchorOptions()) : opt_(opt) {}

    /// Step 1: 从全局点云构建 0.5m NDT 锚点并做 EVD 几何分类（可选按相机轨迹走廊清理自车/动态残影）
    void BuildFromGlobalCloud(const CloudPtr& global_cloud,
                              const std::vector<Eigen::Vector3d>& traj_cam_positions = {});

    /// 判断世界系 3D 点是否落入机器人/自车轨迹扫描走廊（非地面自由空间）
    bool IsInEgoCorridor(const Eigen::Vector3d& p) const;

    /// Step 2: 对所有关键帧渲染 Planar 硬遮挡深度图、体素 ID 图与融合深度图
    void RenderViewsOcclusionAndDepth(std::vector<OfflineView>& views,
                                      const std::vector<int>& vis_view_indices);

    /// Step 3: 分级初始化子高斯（Planar 射线求交 + Linear/Volumetric 体素点云 + 可选盲区深度补全）
    std::vector<InitialSubGaussian> SpawnInitialGaussians(std::vector<OfflineView>& views,
                                                          bool add_completion_free_gs);

    /// 导出阶段一可视化拼图（RGB / 稀疏深度 / NDT分类 / Planar硬遮挡深度 / 补全深度对比）
    static void SaveStage1DepthAndNDTVis(const OfflineView& view, const std::string& out_path, double max_vis_depth);

    /// 导出 SPNet vs PromptDA 同帧深度补全对比拼图（附对 LiDAR 稀疏真值的 MAE/RMSE 定量指标）
    static void SaveStage1SPNetVsPromptDAVis(const OfflineView& view, const std::string& out_path,
                                             double max_vis_depth);

    /// 导出在线滑窗稀疏深度 vs 离线 5cm 全局地图防穿墙投影深度 + PromptDA 补全对比拼图
    static void SaveStage1MapVsWindowDepthVis(const OfflineView& view, const std::string& out_path,
                                              double max_vis_depth);

    /// 导出阶段一初始子高斯分布覆盖 + Iter-0 渲染对比图
    static void SaveStage1InitAndRenderVis(const OfflineView& view,
                                           const std::vector<InitialSubGaussian>& init_gs,
                                           const cv::Mat& iter0_rgb_bgr,
                                           const cv::Mat& iter0_depth,
                                           const std::string& out_path,
                                           double max_vis_depth);

    static cv::Mat ColorizeDepth(const cv::Mat& depth_f32, float max_depth);

    /// 零依赖几何+光度室外天空掩码估计（无激光回波 + 上半空仰角 + 亮/蓝低纹理 + 顶部连通域，255=天空）
    static cv::Mat EstimateSkyMask(const OfflineView& view);

    const std::vector<NDTAnchor>& Anchors() const { return anchors_; }
    const NDTAnchorOptions& Options() const { return opt_; }
    const NDTStats& Stats() const { return stats_; }

   private:
    struct GridKeyHash {
        size_t operator()(const Eigen::Vector3i& k) const noexcept {
            // Large prime spatial hash
            size_t h = static_cast<size_t>(k.x()) * 73856093u;
            h ^= static_cast<size_t>(k.y()) * 19349663u;
            h ^= static_cast<size_t>(k.z()) * 83492791u;
            return h;
        }
    };

    struct GridKey2DHash {
        size_t operator()(const Eigen::Vector2i& k) const noexcept {
            return (static_cast<size_t>(k.x()) * 73856093u) ^ (static_cast<size_t>(k.y()) * 19349663u);
        }
    };

    void RasterizePlanarForView(OfflineView& view, bool render_class_vis) const;
    void RasterizeClassVisForView(OfflineView& view) const;

    NDTAnchorOptions opt_;
    std::vector<NDTAnchor> anchors_;
    std::vector<int> planar_anchor_ids_;
    std::vector<int> non_planar_anchor_ids_;
    NDTStats stats_;

    // 轨迹走廊 2D 空间哈希索引（用于 O(1) 剔除自车自击点与走廊伪影）
    double ego_cell_size_ = 1.0;
    std::vector<Eigen::Vector3d> ego_traj_pts_;
    std::unordered_map<Eigen::Vector2i, std::vector<int>, GridKey2DHash> ego_grid_;
};

}  // namespace lightning::gs3d
