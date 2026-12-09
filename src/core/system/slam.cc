//
// Created by xiang on 25-5-6.
//

#include "core/system/slam.h"
#include "core/g2p5/g2p5.h"
#include "core/lio/laser_mapping.h"
#include "core/loop_closing/loop_closing.h"
#include "core/maps/tiled_map.h"
#include "ui/pangolin_window.h"
#include "wrapper/ros_utils.h"
#ifdef LIGHTNING_ENABLE_3DGS
#include "core/gs3d/gs_mapping.h"
#include "core/gs3d/lidar_cam_sync.h"
#endif

#include <yaml-cpp/yaml.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <opencv2/opencv.hpp>

namespace lightning {

SlamSystem::SlamSystem(lightning::SlamSystem::Options options) : options_(options) {
    /// handle ctrl-c
    signal(SIGINT, lightning::debug::SigHandle);
}

bool SlamSystem::Init(const std::string& yaml_path) {
    lio_ = std::make_shared<LaserMapping>();
    if (!lio_->Init(yaml_path)) {
        LOG(ERROR) << "failed to init lio module";
        return false;
    }

    auto yaml = YAML::LoadFile(yaml_path);
    options_.with_loop_closing_ = yaml["system"]["with_loop_closing"].as<bool>();
    options_.with_visualization_ = yaml["system"]["with_ui"].as<bool>();
    options_.with_2dvisualization_ = yaml["system"]["with_2dui"].as<bool>();
    options_.with_gridmap_ = yaml["system"]["with_g2p5"].as<bool>();
    options_.step_on_kf_ = yaml["system"]["step_on_kf"].as<bool>();
    if (yaml["system"]["with_3dgs"]) {
        options_.with_3dgs_ = yaml["system"]["with_3dgs"].as<bool>();
    }

    if (options_.with_loop_closing_) {
        LOG(INFO) << "slam with loop closing";
        LoopClosing::Options options;
        options.online_mode_ = options_.online_mode_;
        lc_ = std::make_shared<LoopClosing>(options);
        lc_->Init(yaml_path);
    }

    if (options_.with_visualization_) {
        LOG(INFO) << "slam with 3D UI";
        ui_ = std::make_shared<ui::PangolinWindow>();
        ui_->Init();

        lio_->SetUI(ui_);
    }

    if (options_.with_gridmap_) {
        g2p5::G2P5::Options opt;
        opt.online_mode_ = options_.online_mode_;

        g2p5_ = std::make_shared<g2p5::G2P5>(opt);
        g2p5_->Init(yaml_path);

        if (options_.with_2dvisualization_) {
            g2p5_->SetMapUpdateCallback([this](g2p5::G2P5MapPtr map) {
                cv::Mat image = map->ToCV();
                cv::imshow("map", image);

                if (options_.step_on_kf_) {
                    cv::waitKey(0);

                } else {
                    cv::waitKey(10);
                }
            });
        }
    }

#ifdef LIGHTNING_ENABLE_3DGS
    if (options_.with_3dgs_) {
        LOG(INFO) << "slam with 3DGS mapping";
        lidar_cam_sync_ = std::make_shared<gs3d::LidarCamSync>();
        if (!lidar_cam_sync_->Init(yaml_path)) {
            LOG(ERROR) << "failed to init LidarCamSync";
            return false;
        }
        gs3d::GSMapping::Options gs_opt;
        gs_opt.online_mode_ = options_.online_mode_;
        gs3d_ = std::make_shared<gs3d::GSMapping>(gs_opt);
        if (!gs3d_->Init(yaml_path)) {
            LOG(ERROR) << "failed to init GSMapping";
            return false;
        }
    }
#else
    if (options_.with_3dgs_) {
        LOG(WARNING) << "with_3dgs is true in config, but lightning was compiled with ENABLE_3DGS=OFF";
        options_.with_3dgs_ = false;
    }
#endif

    if (options_.with_loop_closing_) {
        lc_->SetLoopClosedCB([this]() {
            if (g2p5_) {
                g2p5_->RedrawGlobalMap();
            }
#ifdef LIGHTNING_ENABLE_3DGS
            if (gs3d_ && lio_) {
                gs3d_->OnLoopClosed(lio_->GetAllKeyframes());
            }
#endif
        });
    }

    if (options_.online_mode_) {
        LOG(INFO) << "online mode, creating ros2 node ... ";

        /// subscribers
        node_ = std::make_shared<rclcpp::Node>("lightning_slam");

        imu_topic_ = yaml["common"]["imu_topic"].as<std::string>();
        cloud_topic_ = yaml["common"]["lidar_topic"].as<std::string>();
        livox_topic_ = yaml["common"]["livox_lidar_topic"].as<std::string>();
        if (yaml["common"]["image_topic"]) {
            image_topic_ = yaml["common"]["image_topic"].as<std::string>();
        }
        if (yaml["common"]["image_compressed"]) {
            image_compressed_ = yaml["common"]["image_compressed"].as<bool>();
        }

        rclcpp::QoS qos(10);
        // qos.best_effort();

        imu_sub_ = node_->create_subscription<sensor_msgs::msg::Imu>(
            imu_topic_, qos, [this](sensor_msgs::msg::Imu::SharedPtr msg) {
                IMUPtr imu = std::make_shared<IMU>();
                imu->timestamp = ToSec(msg->header.stamp);
                imu->linear_acceleration =
                    Vec3d(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);
                imu->angular_velocity =
                    Vec3d(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);

                ProcessIMU(imu);
            });

        cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
            cloud_topic_, qos, [this](sensor_msgs::msg::PointCloud2::SharedPtr cloud) {
                Timer::Evaluate([&]() { ProcessLidar(cloud); }, "Proc Lidar", true);
            });

        livox_sub_ = node_->create_subscription<livox_ros_driver2::msg::CustomMsg>(
            livox_topic_, qos, [this](livox_ros_driver2::msg::CustomMsg ::SharedPtr cloud) {
                Timer::Evaluate([&]() { ProcessLidar(cloud); }, "Proc Lidar", true);
            });

        if (options_.with_3dgs_ && !image_topic_.empty()) {
            if (!image_compressed_) {
                image_sub_ = node_->create_subscription<sensor_msgs::msg::Image>(
                    image_topic_, qos, [this](sensor_msgs::msg::Image::SharedPtr msg) {
                        cv::Mat img_bgr;
                        if (msg->encoding == "bgr8") {
                            img_bgr = cv::Mat(msg->height, msg->width, CV_8UC3, msg->data.data(), msg->step).clone();
                        } else if (msg->encoding == "rgb8") {
                            cv::Mat rgb(msg->height, msg->width, CV_8UC3, msg->data.data(), msg->step);
                            cv::cvtColor(rgb, img_bgr, cv::COLOR_RGB2BGR);
                        } else if (msg->encoding == "mono8") {
                            cv::Mat gray(msg->height, msg->width, CV_8UC1, msg->data.data(), msg->step);
                            cv::cvtColor(gray, img_bgr, cv::COLOR_GRAY2BGR);
                        } else {
                            return;
                        }
                        ProcessImage(std::make_shared<ImageFrame>(ToSec(msg->header.stamp), img_bgr));
                    });
            } else {
                comp_image_sub_ = node_->create_subscription<sensor_msgs::msg::CompressedImage>(
                    image_topic_, qos, [this](sensor_msgs::msg::CompressedImage::SharedPtr msg) {
                        cv::Mat img_bgr = cv::imdecode(msg->data, cv::IMREAD_COLOR);
                        if (!img_bgr.empty()) {
                            ProcessImage(std::make_shared<ImageFrame>(ToSec(msg->header.stamp), img_bgr));
                        }
                    });
            }
        }

        savemap_service_ = node_->create_service<SaveMapService>(
            "lightning/save_map", [this](const SaveMapService::Request::SharedPtr& req,
                                         SaveMapService::Response::SharedPtr res) { SaveMap(req, res); });

        LOG(INFO) << "online slam node has been created.";
    }

    return true;
}

SlamSystem::~SlamSystem() {
#ifdef LIGHTNING_ENABLE_3DGS
    if (gs3d_) {
        gs3d_->Quit();
    }
#endif
    if (ui_) {
        ui_->Quit();
    }
}

void SlamSystem::StartSLAM(std::string map_name) {
    map_name_ = map_name;
    running_ = true;
}

void SlamSystem::SaveMap(const SaveMapService::Request::SharedPtr request,
                         SaveMapService::Response::SharedPtr response) {
    map_name_ = request->map_id;
    std::string save_path = "./data/" + map_name_ + "/";

    SaveMap(save_path);
    response->response = 0;
}

void SlamSystem::SaveMap(const std::string& path) {
    std::string save_path = path;
    if (save_path.empty()) {
        save_path = "./data/" + map_name_ + "/";
    }

    LOG(INFO) << "slam map saving to " << save_path;

    if (!std::filesystem::exists(save_path)) {
        std::filesystem::create_directories(save_path);
    } else {
        std::filesystem::remove_all(save_path);
        std::filesystem::create_directories(save_path);
    }

    // auto global_map_no_loop = lio_->GetGlobalMap(true);
    auto global_map = lio_->GetGlobalMap(!options_.with_loop_closing_);
    // auto global_map_raw = lio_->GetGlobalMap(!options_.with_loop_closing_, false, 0.1);

    const auto& all_kfs = lio_->GetAllKeyframes();
    if (all_kfs.empty() || !global_map || global_map->empty()) {
        LOG(ERROR) << "No keyframes or empty global map, skip saving.";
        return;
    }

    TiledMap::Options tm_options;
    tm_options.map_path_ = save_path;

    TiledMap tm(tm_options);
    SE3 start_pose = all_kfs.front()->GetOptPose();
    tm.ConvertFromFullPCD(global_map, start_pose, save_path);

    pcl::io::savePCDFileBinaryCompressed(save_path + "/global.pcd", *global_map);

    // 导出 TUM 格式轨迹（timestamp x y z qx qy qz qw）便于精度评测
    {
        std::ofstream f_opt(save_path + "/traj_opt.txt");
        std::ofstream f_lio(save_path + "/traj_lio.txt");
        f_opt << std::fixed << std::setprecision(9);
        f_lio << std::fixed << std::setprecision(9);
        for (const auto& kf : all_kfs) {
            if (!kf) continue;
            const double ts = kf->GetState().timestamp_;
            auto write_pose = [&](std::ofstream& out, const SE3& pose) {
                const Vec3d t = pose.translation();
                const Quatd q = pose.unit_quaternion();
                out << ts << " " << t.x() << " " << t.y() << " " << t.z() << " " << q.x() << " " << q.y() << " "
                    << q.z() << " " << q.w() << "\n";
            };
            write_pose(f_opt, kf->GetOptPose());
            write_pose(f_lio, kf->GetLIOPose());
        }
    }
    // pcl::io::savePCDFileBinaryCompressed(save_path + "/global_no_loop.pcd", *global_map_no_loop);
    // pcl::io::savePCDFileBinaryCompressed(save_path + "/global_raw.pcd", *global_map_raw);

    if (options_.with_gridmap_) {
        /// 存为ROS兼容的模式
        auto map = g2p5_->GetNewestMap()->ToROS();
        const int width = map.info.width;
        const int height = map.info.height;

        cv::Mat nav_image(height, width, CV_8UC1);
        for (int y = 0; y < height; ++y) {
            const int rowStartIndex = y * width;
            for (int x = 0; x < width; ++x) {
                const int index = rowStartIndex + x;
                int8_t data = map.data[index];
                if (data == 0) {                                   // Free
                    nav_image.at<uchar>(height - 1 - y, x) = 255;  // White
                } else if (data == 100) {                          // Occupied
                    nav_image.at<uchar>(height - 1 - y, x) = 0;    // Black
                } else {                                           // Unknown
                    nav_image.at<uchar>(height - 1 - y, x) = 128;  // Gray
                }
            }
        }

        cv::imwrite(save_path + "/map.pgm", nav_image);

        /// yaml
        std::ofstream yamlFile(save_path + "/map.yaml");
        if (!yamlFile.is_open()) {
            LOG(ERROR) << "failed to write map.yaml";
            return;  // 文件打开失败
        }

        try {
            YAML::Emitter emitter;
            emitter << YAML::BeginMap;
            emitter << YAML::Key << "image" << YAML::Value << "map.pgm";
            emitter << YAML::Key << "mode" << YAML::Value << "trinary";
            emitter << YAML::Key << "width" << YAML::Value << map.info.width;
            emitter << YAML::Key << "height" << YAML::Value << map.info.height;
            emitter << YAML::Key << "resolution" << YAML::Value << float(0.05);
            std::vector<double> orig{map.info.origin.position.x, map.info.origin.position.y, 0};
            emitter << YAML::Key << "origin" << YAML::Value << orig;
            emitter << YAML::Key << "negate" << YAML::Value << 0;
            emitter << YAML::Key << "occupied_thresh" << YAML::Value << 0.65;
            emitter << YAML::Key << "free_thresh" << YAML::Value << 0.25;

            emitter << YAML::EndMap;

            yamlFile << emitter.c_str();
            yamlFile.close();
        } catch (...) {
            yamlFile.close();
            return;
        }
    }

#ifdef LIGHTNING_ENABLE_3DGS
    if (options_.with_3dgs_ && gs3d_) {
        if (gs3d_->IsOfflineNDTMode()) {
            // 离线模式：使用建图与回环收敛后的 5cm 高分辨率全局点云 + 全部关键帧位姿构建 0.5m NDT 紧耦合 3DGS
            auto global_map_gs = lio_->GetGlobalMap(!options_.with_loop_closing_, true, 0.05f);
            gs3d_->BuildOfflineFromNDT(global_map_gs, lio_->GetAllKeyframes(), save_path + "/gs3d");
        } else {
            gs3d_->SaveMap(save_path + "/gs3d");
        }
    }
#endif

    LOG(INFO) << "map saved";
}

size_t SlamSystem::GetKeyframeCount() const {
    return lio_ ? lio_->GetAllKeyframes().size() : 0;
}

void SlamSystem::DispatchSyncedGSFrames() {
#ifdef LIGHTNING_ENABLE_3DGS
    if (!options_.with_3dgs_ || !lidar_cam_sync_ || !gs3d_) return;
    std::vector<GSFrame::Ptr> synced_frames;
    lidar_cam_sync_->PopSyncedFrames(synced_frames);
    for (const auto& f : synced_frames) {
        gs3d_->PushFrame(f);
    }
#endif
}

void SlamSystem::ProcessImage(const ImageFrame::Ptr& img) {
    if (running_ == false) {
        return;
    }
#ifdef LIGHTNING_ENABLE_3DGS
    if (options_.with_3dgs_ && lidar_cam_sync_) {
        lidar_cam_sync_->AddImage(img);
        DispatchSyncedGSFrames();
    }
#endif
}

void SlamSystem::ProcessIMU(const lightning::IMUPtr& imu) {
    if (running_ == false) {
        return;
    }
    lio_->ProcessIMU(imu);
}

void SlamSystem::ProcessLidar(const sensor_msgs::msg::PointCloud2::SharedPtr& cloud) {
    if (running_ == false) {
        return;
    }

    lio_->ProcessPointCloud2(cloud);
    bool lio_ok = lio_->Run();

#ifdef LIGHTNING_ENABLE_3DGS
    if (lio_ok && options_.with_3dgs_ && lidar_cam_sync_) {
        auto state = lio_->GetState();
        auto scan = lio_->GetScanUndist();
        auto anchor_kf = lio_->GetKeyframe();
        if (scan && !scan->empty() && state.timestamp_ > 0) {
            SE3 T_loop_corr;
            if (anchor_kf) {
                // 保持与当前回环优化后的全局坐标系一致
                T_loop_corr = anchor_kf->GetOptPose() * anchor_kf->GetLIOPose().inverse();
            }
            for (const auto& [tk, T_k] : lio_->GetScanIMUPoses()) {
                lidar_cam_sync_->AddPose(tk, T_loop_corr * T_k);
            }
            SE3 T_w_imu = T_loop_corr * state.GetPose();
            lidar_cam_sync_->AddScan(state.timestamp_, scan, T_w_imu, lio_->GetLidarToIMU(), anchor_kf);
            DispatchSyncedGSFrames();
        }
    }
#endif

    auto kf = lio_->GetKeyframe();
    if (kf != cur_kf_) {
        cur_kf_ = kf;
    } else {
        return;
    }

    if (cur_kf_ == nullptr) {
        return;
    }

    if (options_.with_loop_closing_) {
        lc_->AddKF(cur_kf_);
    }

    if (options_.with_gridmap_) {
        g2p5_->PushKeyframe(cur_kf_);
    }

    if (ui_) {
        ui_->UpdateKF(cur_kf_);
    }
}

void SlamSystem::ProcessLidar(const livox_ros_driver2::msg::CustomMsg::SharedPtr& cloud) {
    if (running_ == false) {
        return;
    }

    lio_->ProcessPointCloud2(cloud);
    bool lio_ok = lio_->Run();

#ifdef LIGHTNING_ENABLE_3DGS
    if (lio_ok && options_.with_3dgs_ && lidar_cam_sync_) {
        auto state = lio_->GetState();
        auto scan = lio_->GetScanUndist();
        auto anchor_kf = lio_->GetKeyframe();
        if (scan && !scan->empty() && state.timestamp_ > 0) {
            SE3 T_loop_corr;
            if (anchor_kf) {
                // 保持与当前回环优化后的全局坐标系一致
                T_loop_corr = anchor_kf->GetOptPose() * anchor_kf->GetLIOPose().inverse();
            }
            for (const auto& [tk, T_k] : lio_->GetScanIMUPoses()) {
                lidar_cam_sync_->AddPose(tk, T_loop_corr * T_k);
            }
            SE3 T_w_imu = T_loop_corr * state.GetPose();
            lidar_cam_sync_->AddScan(state.timestamp_, scan, T_w_imu, lio_->GetLidarToIMU(), anchor_kf);
            DispatchSyncedGSFrames();
        }
    }
#endif

    auto kf = lio_->GetKeyframe();
    if (kf != cur_kf_) {
        cur_kf_ = kf;
    } else {
        return;
    }

    if (cur_kf_ == nullptr) {
        return;
    }

    if (options_.with_loop_closing_) {
        lc_->AddKF(cur_kf_);
    }

    if (options_.with_gridmap_) {
        g2p5_->PushKeyframe(cur_kf_);
    }

    if (ui_) {
        ui_->UpdateKF(cur_kf_);
    }
}

void SlamSystem::Spin() {
    if (options_.online_mode_ && node_ != nullptr) {
        spin(node_);
    }
}

}  // namespace lightning
