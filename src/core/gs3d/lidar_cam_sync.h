//
// Created for Lightning-LM 3DGS integration
//

#ifndef LIGHTNING_GS3D_LIDAR_CAM_SYNC_H
#define LIGHTNING_GS3D_LIDAR_CAM_SYNC_H

#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "common/eigen_types.h"
#include "common/image_frame.h"
#include "common/keyframe.h"
#include "common/point_def.h"
#include "common/timed_pose.h"

namespace lightning::gs3d {

/**
 * 激光-IMU-相机时空同步与数据打包器
 * 职责：
 *  1. 缓存高频 IMU/LIO 位姿序列，按图像时间戳 (+ img_time_offset) 做 SE(3) 插值获取精确相机位姿 T_w_cam；
 *  2. 缓存近 K 帧去畸变点云（世界系），投影至当前相机平面生成稀疏深度图和双线性插值着色点云；
 *  3. 将生成的 GSFrame 锚定到最近的 LIO Keyframe，便于回环后同步更新相机与高斯球位姿。
 */
class LidarCamSync {
   public:
    struct Options {
        int width = 640;
        int height = 512;
        double fx = 646.78472;
        double fy = 646.65775;
        double cx = 313.456795;
        double cy = 261.399612;
        double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0, d4 = 0.0;
        std::string camera_model = "pinhole";  // "pinhole" (radtan) or "kb4" / "fisheye"

        /// 相机到 IMU 外参 T_imu_cam (p_imu = R_ic * p_cam + t_ic)
        Mat3d R_imu_cam = Mat3d::Identity();
        Vec3d t_imu_cam = Vec3d::Zero();

        /// 图像时间戳相对 IMU/LiDAR 的偏移 (t_imu = t_img + img_time_offset)
        double img_time_offset = 0.0;

        /// 投影与采样参数
        int depth_window_scans = 5;   // 用最近几帧去畸变点云投影稀疏深度图
        int lidar_skip = 10;          // 点云着色下采样步长
        int image_skip = 1;           // 输入图像抽帧步长（>=1，大包可设 3~5 控制内存）
        double min_depth = 0.1;       // 最小有效深度 (m)
        double max_depth = 60.0;      // 最大有效深度 (m)
        double start_delay = 1.0;     // LIO 初始化后延迟多少秒开始产出 GSFrame
        bool undistort_image = true;  // 是否使用畸变参数去畸变
        bool skip_point_coloring = false;  // 离线 NDT 模式可选跳过逐帧着色
    };

    LidarCamSync() = default;

    bool Init(const std::string& yaml_path);
    void SetSkipPointColoring(bool skip) { opt_.skip_point_coloring = skip; }

    /// 添加位姿（可来自 LIO 帧尾或高频 IMU 递推）
    void AddPose(double timestamp, const SE3& T_w_imu);

    /// 添加一帧去畸变后的 LiDAR 点云（位于 LiDAR 坐标系）
    void AddScan(double timestamp, const CloudPtr& scan_undist_lidar, const SE3& T_w_imu, const SE3& T_imu_lidar,
                 const Keyframe::Ptr& anchor_kf);

    /// 添加原始图像帧
    void AddImage(const ImageFrame::Ptr& img);

    /// 尝试取出所有已完成时间覆盖与位姿插值的同步 GSFrame
    void PopSyncedFrames(std::vector<GSFrame::Ptr>& out_frames);

    /// 使用外部高精度位姿插值器直接打包 GSFrame（离线复用外部轨迹与全局地图模式）
    bool MakeExternalFrame(const ImageFrame::Ptr& img,
                           const std::function<bool(double, SE3&)>& pose_interp_fn,
                           GSFrame::Ptr& out_frame);

   private:
    struct TimedScan {
        double timestamp = 0.0;
        std::shared_ptr<const std::vector<Vec3d>> points_world;
        unsigned long anchor_kf_id = 0;
        bool has_anchor_kf = false;
        SE3 T_w_kf;
    };

    bool InterpolatePose(double t, SE3& out_pose) const;

    Options opt_;
    bool initialized_ = false;
    bool has_distortion_ = false;
    cv::Mat map1_, map2_;

    mutable std::mutex mutex_;
    double first_scan_time_ = -1.0;
    size_t image_count_ = 0;
    std::deque<TimedPose> pose_buf_;
    std::deque<TimedScan> scan_buf_;
    std::deque<ImageFrame::Ptr> img_buf_;
};

}  // namespace lightning::gs3d

#endif  // LIGHTNING_GS3D_LIDAR_CAM_SYNC_H

