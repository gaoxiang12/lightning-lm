//
// Standalone offline multi-keyframe dynamic point cloud removal (DUFOMap-inspired 3D DDA visibility filter).
// Independent of 3DGS / Torch / CUDA; works for both spinning (Velodyne/Ouster/Hesai) and solid-state (Livox) LiDARs.
//

#ifndef LIGHTNING_CORE_MAPS_DYNAMIC_POINT_FILTER_H
#define LIGHTNING_CORE_MAPS_DYNAMIC_POINT_FILTER_H

#include <cstddef>
#include <vector>

#include "common/eigen_types.h"
#include "common/keyframe.h"
#include "common/point_def.h"

namespace lightning {

class DynamicPointFilter {
   public:
    struct Options {
        bool enable = true;

        /// 静态可见性投票细体素边长（米），建议 0.15~0.20 m
        float voxel_size = 0.15f;

        /// 局部表面法向估计父体素边长（米），用于保护缓坡路面、墙面与停放车顶（适配稀疏 16 线雷达）
        float planar_voxel_size = 1.0f;

        /// 局部地面高程估计 2D 网格分辨率（米）
        float ground_grid_size = 1.0f;

        /// 距局部地面高度 <= ground_protect_height 的底层点（路面/路缘）免受低掠射角穿透误删
        float ground_protect_height = 0.30f;

        /// 仅对距局部地面高度 <= max_dynamic_height 的区域执行动态剔除（保护高空树冠/架空线/高层外墙）
        /// 设为 <= 0 则不限制高度
        float max_dynamic_height = 2.8f;

        /// 参与射线穿透投票的有效测距区间（米）
        float min_range = 0.6f;
        float max_range = 40.0f;

        /// 射线终点回缩安全缓冲：margin = max(hit_margin_base, hit_margin_ratio * range)
        float hit_margin_base = 0.30f;
        float hit_margin_ratio = 0.03f;

        /// 射线到体素点质心的最大垂直距离（米）：射线必须真正穿过点云核心，而非擦过体素外角
        float max_ray_perp_dist = 0.075f;

        /// 平面/曲面体素最小入射角正弦 sin(theta)：射线近似平行掠射表面时不投穿透票（保护地面、墙面与车顶）
        float min_incidence_sin = 0.26f;  // ~sin(15 deg)

        /// 动态核心体素判定阈值
        int min_free_votes = 3;          // 至少被多少个不同关键帧的射线干净穿透
        float free_to_occ_ratio = 2.0f;  // 穿透帧数 / 命中帧数比例下限（保护细杆/停放车辆/静态雕塑）
        int max_static_occ_votes = 4;    // 超过该命中帧数的高频静态物体要求 4.0x 穿透压倒优势才判动态

        /// 是否对已确认动态核心体素的 26-邻域弱支撑非地面体素做 1 步扩展清理（去脚边/尾迹残渣）
        bool enable_cluster_grow = true;

        /// 是否额外导出被剔除的动态点云 global_dynamic_removed.pcd（便于可视化检查）
        bool save_removed_pcd = false;

        /// 并行线程上限（避免 100+ 核机器下线程局部戳数组占用过多缓存）
        int max_threads = 16;
    };

    struct Stats {
        size_t input_points = 0;
        size_t output_points = 0;
        size_t removed_points = 0;
        size_t total_voxels = 0;
        size_t planar_voxels = 0;
        size_t ground_protected_voxels = 0;
        size_t height_protected_voxels = 0;
        size_t dynamic_core_voxels = 0;
        size_t dynamic_grown_voxels = 0;
        size_t processed_keyframes = 0;
        double elapsed_ms = 0.0;
    };

    DynamicPointFilter() = default;
    explicit DynamicPointFilter(const Options& opt) : opt_(opt) {}

    const Options& GetOptions() const { return opt_; }
    void SetOptions(const Options& opt) { opt_ = opt; }

    /**
     * 对全局拼接点云执行离线多关键帧可见性去动态过滤。
     *
     * @param global_cloud      已变换到世界系的全局点云（如 5cm 或 10cm 拼接结果）
     * @param keyframes         全部关键帧（kf->GetCloud() 位于 IMU 系，pose 为 T_w_imu）
     * @param T_imu_lidar       LiDAR 到 IMU 的外参（用于精确计算激光雷达光心在世界系的位置）
     * @param use_lio_pose      true 使用 GetLIOPose()，false 使用回环优化后的 GetOptPose()
     * @param removed_cloud_out 可选输出：被剔除的动态点云（非空时填充）
     * @param stats_out         可选输出：统计信息
     * @return                  剔除动态物体后的静态全局点云
     */
    CloudPtr Filter(const CloudPtr& global_cloud,
                    const std::vector<Keyframe::Ptr>& keyframes,
                    const SE3& T_imu_lidar,
                    bool use_lio_pose,
                    CloudPtr* removed_cloud_out = nullptr,
                    Stats* stats_out = nullptr) const;

   private:
    Options opt_;
};

}  // namespace lightning

#endif  // LIGHTNING_CORE_MAPS_DYNAMIC_POINT_FILTER_H
