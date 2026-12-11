//
// Created by xiang on 25-5-6.
//

#ifndef LIGHTNING_SLAM_H
#define LIGHTNING_SLAM_H

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <string>

#include "lightning/srv/save_map.hpp"
#include "livox_ros_driver2/msg/custom_msg.hpp"

#include "common/eigen_types.h"
#include "common/image_frame.h"
#include "common/imu.h"
#include "common/keyframe.h"
#include "common/timed_pose.h"
#include "core/maps/dynamic_point_filter.h"

namespace lightning {

class LaserMapping;  //  lio 前端
class LoopClosing;   // 回环检测

namespace ui {
class PangolinWindow;
}

namespace g2p5 {
class G2P5;
}

namespace gs3d {
class GSMapping;
class LidarCamSync;
}  // namespace gs3d

/**
 * SLAM 系统调用接口
 */
class SlamSystem {
   public:
    struct Options {
        Options() {}

        bool online_mode_ = true;  // 在线模式，在线模式下会起一些子线程来做异步处理

        bool with_cc_ = true;               // 是否需要带交叉验证
        bool with_gridmap_ = true;          // 是否需要2D栅格
        bool with_loop_closing_ = true;     // 是否需要回环检测
        bool with_visualization_ = true;    // 是否需要可视化UI
        bool with_2dvisualization_ = true;  // 是否需要2D可视化UI
        bool with_3dgs_ = false;            // 是否开启 3DGS 重建

        bool step_on_kf_ = true;  // 是否在关键帧处暂停
    };

    using SaveMapService = srv::SaveMap;

    SlamSystem(Options options);
    ~SlamSystem();

    /// 初始化
    bool Init(const std::string& yaml_path);

    /// 对外部交互接口
    /// 开始建图，输入地图名称
    void StartSLAM(std::string map_name);

    /// 保存地图，默认保存至./data/地图名/ 下方
    void SaveMap(const std::string& path = "");

    /// 处理IMU
    void ProcessIMU(const lightning::IMUPtr& imu);

    /// 处理点云
    void ProcessLidar(const sensor_msgs::msg::PointCloud2::SharedPtr& cloud);
    void ProcessLidar(const livox_ros_driver2::msg::CustomMsg::SharedPtr& cloud);

    /// 处理图像（用于 3DGS 重建）
    void ProcessImage(const ImageFrame::Ptr& img);

    /// 实时模式下的spin
    void Spin();

    /// 返回当前已生成的关键帧数量
    size_t GetKeyframeCount() const;

    /// 加载外部高精度 TUM 轨迹（timestamp x y z qx qy qz qw，世界系下 IMU 位姿），跳过 LIO 直接用于离线 3DGS
    bool LoadExternalTrajectory(const std::string& tum_file, double max_pose_gap = 1.0);

    /// 使用已加载的外部高精度轨迹处理图像帧
    void ProcessImageExternal(const ImageFrame::Ptr& img);

    /// 返回外部轨迹模式下已同步送入 3DGS 的图像帧数
    size_t GetExternalFrameCount() const { return external_frame_count_; }

    /// 使用外部高精度全局点云 PCD 与外部轨迹保存地图并运行离线 3DGS 重建
    bool SaveMapExternal(const std::string& map_pcd_path, const std::string& path = "");

   private:
    /// ros端保存地图的实现
    void SaveMap(const SaveMapService::Request::SharedPtr request, SaveMapService::Response::SharedPtr response);

    Options options_;
    DynamicPointFilter::Options dynamic_filter_opt_;
    std::atomic_bool running_ = false;

    rclcpp::Service<SaveMapService>::SharedPtr savemap_service_ = nullptr;

    std::string map_name_;  // 地图名

    std::shared_ptr<LaserMapping> lio_ = nullptr;       // lio 前端
    std::shared_ptr<LoopClosing> lc_ = nullptr;         // 回环检测
    std::shared_ptr<ui::PangolinWindow> ui_ = nullptr;  // ui
    std::shared_ptr<g2p5::G2P5> g2p5_ = nullptr;        // 栅格地图
    std::shared_ptr<gs3d::LidarCamSync> lidar_cam_sync_ = nullptr;  // 雷达与图像的同步模块
    std::shared_ptr<gs3d::GSMapping> gs3d_ = nullptr;   // 3DGS 建图模块

    Keyframe::Ptr cur_kf_ = nullptr;

    /// 实时模式下的ros2 node, subscribers
    rclcpp::Node::SharedPtr node_;
    std::string imu_topic_;
    std::string cloud_topic_;
    std::string livox_topic_;
    std::string image_topic_;
    bool image_compressed_ = false;

    rclcpp::Subscription<sensor_msgs::msg::Imu>::SharedPtr imu_sub_ = nullptr;
    rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_ = nullptr;
    rclcpp::Subscription<livox_ros_driver2::msg::CustomMsg>::SharedPtr livox_sub_ = nullptr;
    rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr image_sub_ = nullptr;
    rclcpp::Subscription<sensor_msgs::msg::CompressedImage>::SharedPtr comp_image_sub_ = nullptr;

    void DispatchSyncedGSFrames();

    bool InterpolateExternalPose(double t, SE3& out_pose) const;

    std::vector<TimedPose> external_poses_;
    std::vector<Keyframe::Ptr> external_kfs_;
    double external_max_pose_gap_ = 1.0;
    size_t external_frame_count_ = 0;
};
}  // namespace lightning

#endif  // LIGHTNING_SLAM_H
