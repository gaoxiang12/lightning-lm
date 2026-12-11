//
// Created by xiang on 25-3-18.
//

#include <gflags/gflags.h>
#include <glog/logging.h>
#include <yaml-cpp/yaml.h>

#include "common/options.h"
#include "core/system/slam.h"
#include "ui/pangolin_window.h"
#include "utils/timer.h"
#include "wrapper/bag_io.h"
#include "wrapper/ros_utils.h"

#include "io/yaml_io.h"

DEFINE_string(input_bag, "", "输入数据包");
DEFINE_string(config, "./config/default.yaml", "配置文件");
DEFINE_string(map_path, "", "输出地图目录（留空则优先使用 --output_dir 或配置 system.map_path）");
DEFINE_string(output_dir, "", "地图保存目录（为空时优先使用配置文件 system.map_path，否则为 ./data/new_map/）");
DEFINE_int32(max_keyframes, 0, "最多处理的关键帧数（<=0 表示处理整个数据包）");
DEFINE_string(external_pose_file, "", "外部高精度 TUM 轨迹文件（世界系 IMU 位姿）；指定后跳过 LIO 直接驱动离线 3DGS");
DEFINE_string(external_map_pcd, "", "外部高精度全局点云 PCD 路径（与 external_pose_file 配合使用）");
DEFINE_double(external_max_pose_gap, 1.0, "外部轨迹插值允许的最大相邻位姿时间间隔(s)，超过则跳过静止/断档期图像");

/// 运行一个LIO前端，带可视化
int main(int argc, char** argv) {
    google::InitGoogleLogging(argv[0]);
    FLAGS_colorlogtostderr = true;
    FLAGS_stderrthreshold = google::INFO;

    google::ParseCommandLineFlags(&argc, &argv, true);
    if (FLAGS_input_bag.empty()) {
        LOG(ERROR) << "未指定输入数据";
        return -1;
    }

    using namespace lightning;

    RosbagIO rosbag(FLAGS_input_bag);

    SlamSystem::Options options;
    options.online_mode_ = false;

    SlamSystem slam(options);

    /// 实时模式好像掉帧掉的比较厉害？

    if (!slam.Init(FLAGS_config)) {
        LOG(ERROR) << "failed to init slam";
        return -1;
    }

    slam.StartSLAM("new_map");

    lightning::YAML_IO yaml(FLAGS_config);
    std::string lidar_topic = yaml.GetValue<std::string>("common", "lidar_topic");
    std::string imu_topic = yaml.GetValue<std::string>("common", "imu_topic");
    std::string livox_topic = "/livox/lidar";
    std::string image_topic = "";
    bool image_compressed = false;
    std::string save_path = !FLAGS_map_path.empty() ? FLAGS_map_path : FLAGS_output_dir;
    {
        YAML::Node cfg = YAML::LoadFile(FLAGS_config);
        if (cfg["common"]["livox_lidar_topic"]) {
            livox_topic = cfg["common"]["livox_lidar_topic"].as<std::string>();
        }
        if (cfg["common"]["image_topic"]) {
            image_topic = cfg["common"]["image_topic"].as<std::string>();
        }
        if (cfg["common"]["image_compressed"]) {
            image_compressed = cfg["common"]["image_compressed"].as<bool>();
        }
        if (save_path.empty() && cfg["system"] && cfg["system"]["map_path"]) {
            save_path = cfg["system"]["map_path"].as<std::string>();
        }
    }

    if (!FLAGS_external_pose_file.empty() && !FLAGS_external_map_pcd.empty()) {
        if (image_topic.empty()) {
            LOG(ERROR) << "External pose/map mode requires common.image_topic in config.";
            return -1;
        }
        if (!slam.LoadExternalTrajectory(FLAGS_external_pose_file, FLAGS_external_max_pose_gap)) {
            return -1;
        }
        auto on_img = [&slam](ImageFrame::Ptr img) {
            slam.ProcessImageExternal(img);
            if (FLAGS_max_keyframes > 0 &&
                slam.GetExternalFrameCount() >= static_cast<size_t>(FLAGS_max_keyframes)) {
                LOG(INFO) << "Reached max_keyframes=" << FLAGS_max_keyframes
                          << " external frames, stopping bag playback.";
                lightning::debug::flg_exit = true;
            }
            return true;
        };
        if (!image_compressed) {
            rosbag.AddImageHandle(image_topic, on_img);
        } else {
            rosbag.AddCompressedImageHandle(image_topic, on_img);
        }

        rosbag.Go();
        lightning::debug::flg_exit = false;

        if (!slam.SaveMapExternal(FLAGS_external_map_pcd, save_path)) {
            return -1;
        }
        Timer::PrintAll();
        LOG(INFO) << "done";
        return 0;
    }

    rosbag
        /// IMU 的处理
        .AddImuHandle(imu_topic,
                      [&slam](IMUPtr imu) {
                          slam.ProcessIMU(imu);
                          return true;
                      })

        /// lidar 的处理
        .AddPointCloud2Handle(lidar_topic,
                              [&slam](sensor_msgs::msg::PointCloud2::SharedPtr msg) {
                                  slam.ProcessLidar(msg);
                                  if (FLAGS_max_keyframes > 0 &&
                                      slam.GetKeyframeCount() >= static_cast<size_t>(FLAGS_max_keyframes)) {
                                      LOG(INFO) << "Reached max_keyframes=" << FLAGS_max_keyframes
                                                << ", stopping bag playback.";
                                      lightning::debug::flg_exit = true;
                                  }
                                  return true;
                              })
        /// livox 的处理
        .AddLivoxCloudHandle(livox_topic,
                             [&slam](livox_ros_driver2::msg::CustomMsg::SharedPtr cloud) {
                                 slam.ProcessLidar(cloud);
                                 if (FLAGS_max_keyframes > 0 &&
                                     slam.GetKeyframeCount() >= static_cast<size_t>(FLAGS_max_keyframes)) {
                                     LOG(INFO) << "Reached max_keyframes=" << FLAGS_max_keyframes
                                               << ", stopping bag playback.";
                                     lightning::debug::flg_exit = true;
                                 }
                                 return true;
                             });

    if (!image_topic.empty()) {
        if (!image_compressed) {
            rosbag.AddImageHandle(image_topic, [&slam](ImageFrame::Ptr img) {
                slam.ProcessImage(img);
                return true;
            });
        } else {
            rosbag.AddCompressedImageHandle(image_topic, [&slam](ImageFrame::Ptr img) {
                slam.ProcessImage(img);
                return true;
            });
        }
    }

    rosbag.Go();
    lightning::debug::flg_exit = false;

    slam.SaveMap(save_path);
    Timer::PrintAll();

    LOG(INFO) << "done";

    return 0;
}