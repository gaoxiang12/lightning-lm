//
// Created by xiang on 25-5-6.
//

#include "core/system/slam.h"
#include "core/g2p5/g2p5.h"
#include "core/lio/laser_mapping.h"
#include "core/loop_closing/loop_closing.h"
#include "core/maps/dynamic_point_filter.h"
#include "core/maps/tiled_map.h"
#include "ui/pangolin_window.h"
#include "wrapper/ros_utils.h"
#ifdef LIGHTNING_ENABLE_3DGS
#include "core/gs3d/gs_mapping.h"
#include "core/gs3d/lidar_cam_sync.h"
#endif

#include <pcl/filters/voxel_grid.h>
#include <pcl/io/pcd_io.h>
#include <yaml-cpp/yaml.h>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <opencv2/opencv.hpp>
#include <sstream>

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
    if (yaml["system"]["remove_dynamic_points"]) {
        dynamic_filter_opt_.enable = yaml["system"]["remove_dynamic_points"].as<bool>();
    }
    if (yaml["dynamic_filter"]) {
        const auto& df = yaml["dynamic_filter"];
        if (df["enable"]) dynamic_filter_opt_.enable = df["enable"].as<bool>();
        if (df["voxel_size"]) dynamic_filter_opt_.voxel_size = df["voxel_size"].as<float>();
        if (df["planar_voxel_size"]) dynamic_filter_opt_.planar_voxel_size = df["planar_voxel_size"].as<float>();
        if (df["ground_grid_size"]) dynamic_filter_opt_.ground_grid_size = df["ground_grid_size"].as<float>();
        if (df["ground_protect_height"])
            dynamic_filter_opt_.ground_protect_height = df["ground_protect_height"].as<float>();
        if (df["max_dynamic_height"]) dynamic_filter_opt_.max_dynamic_height = df["max_dynamic_height"].as<float>();
        if (df["min_range"]) dynamic_filter_opt_.min_range = df["min_range"].as<float>();
        if (df["max_range"]) dynamic_filter_opt_.max_range = df["max_range"].as<float>();
        if (df["hit_margin_base"]) dynamic_filter_opt_.hit_margin_base = df["hit_margin_base"].as<float>();
        if (df["hit_margin_ratio"]) dynamic_filter_opt_.hit_margin_ratio = df["hit_margin_ratio"].as<float>();
        if (df["max_ray_perp_dist"]) dynamic_filter_opt_.max_ray_perp_dist = df["max_ray_perp_dist"].as<float>();
        if (df["min_incidence_sin"]) dynamic_filter_opt_.min_incidence_sin = df["min_incidence_sin"].as<float>();
        if (df["min_free_votes"]) dynamic_filter_opt_.min_free_votes = df["min_free_votes"].as<int>();
        if (df["free_to_occ_ratio"]) dynamic_filter_opt_.free_to_occ_ratio = df["free_to_occ_ratio"].as<float>();
        if (df["max_static_occ_votes"]) dynamic_filter_opt_.max_static_occ_votes = df["max_static_occ_votes"].as<int>();
        if (df["enable_cluster_grow"]) dynamic_filter_opt_.enable_cluster_grow = df["enable_cluster_grow"].as<bool>();
        if (df["save_removed_pcd"]) dynamic_filter_opt_.save_removed_pcd = df["save_removed_pcd"].as<bool>();
        if (df["max_threads"]) dynamic_filter_opt_.max_threads = df["max_threads"].as<int>();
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

    const auto& all_kfs = lio_->GetAllKeyframes();
    if (all_kfs.empty()) {
        LOG(ERROR) << "No keyframes, skip saving.";
        return;
    }

    const bool use_lio_pose = !options_.with_loop_closing_;
    bool need_hi_res_map = false;
#ifdef LIGHTNING_ENABLE_3DGS
    need_hi_res_map = (options_.with_3dgs_ && gs3d_ && gs3d_->IsOfflineNDTMode());
#endif

    CloudPtr global_map;
    CloudPtr global_map_gs;
    CloudPtr removed_dyn_cloud;
    DynamicPointFilter dyn_filter(dynamic_filter_opt_);

    if (need_hi_res_map) {
        // 离线 3DGS 模式：先生成 5cm 高分辨率全局地图，统一执行一次动态点云剔除后同时供给 global.pcd / TiledMap / 3DGS
        global_map_gs = lio_->GetGlobalMap(use_lio_pose, true, 0.05f);
        if (!global_map_gs || global_map_gs->empty()) {
            LOG(ERROR) << "Empty high-res global map, skip saving.";
            return;
        }
        if (dynamic_filter_opt_.enable) {
            global_map_gs = dyn_filter.Filter(global_map_gs, all_kfs, lio_->GetLidarToIMU(), use_lio_pose,
                                              dynamic_filter_opt_.save_removed_pcd ? &removed_dyn_cloud : nullptr);
        }
        global_map.reset(new PointCloudType);
        pcl::VoxelGrid<PointType> voxel;
        voxel.setLeafSize(0.1f, 0.1f, 0.1f);
        voxel.setInputCloud(global_map_gs);
        voxel.filter(*global_map);
        global_map->is_dense = false;
        global_map->height = 1;
        global_map->width = global_map->size();
    } else {
        global_map = lio_->GetGlobalMap(use_lio_pose);
        if (!global_map || global_map->empty()) {
            LOG(ERROR) << "Empty global map, skip saving.";
            return;
        }
        if (dynamic_filter_opt_.enable) {
            global_map = dyn_filter.Filter(global_map, all_kfs, lio_->GetLidarToIMU(), use_lio_pose,
                                           dynamic_filter_opt_.save_removed_pcd ? &removed_dyn_cloud : nullptr);
        }
    }

    TiledMap::Options tm_options;
    tm_options.map_path_ = save_path;

    TiledMap tm(tm_options);
    SE3 start_pose = all_kfs.front()->GetOptPose();
    tm.ConvertFromFullPCD(global_map, start_pose, save_path);

    pcl::io::savePCDFileBinaryCompressed(save_path + "/global.pcd", *global_map);
    if (dynamic_filter_opt_.save_removed_pcd && removed_dyn_cloud && !removed_dyn_cloud->empty()) {
        pcl::io::savePCDFileBinaryCompressed(save_path + "/global_dynamic_removed.pcd", *removed_dyn_cloud);
        LOG(INFO) << "[DynamicPointFilter] Saved removed dynamic cloud (" << removed_dyn_cloud->size()
                  << " pts) to " << save_path << "/global_dynamic_removed.pcd";
    }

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
            emitter << YAML::Key << "resolution" << YAML::Value << map.info.resolution;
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
            // 离线模式：复用已去动态的 5cm 高分辨率静态全局点云 + 全部关键帧位姿构建 0.5m NDT 紧耦合 3DGS
            if (!global_map_gs || global_map_gs->empty()) {
                global_map_gs = lio_->GetGlobalMap(use_lio_pose, true, 0.05f);
            }
            gs3d_->BuildOfflineFromNDT(global_map_gs, all_kfs, save_path + "/gs3d");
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

bool SlamSystem::LoadExternalTrajectory(const std::string& tum_file, double max_pose_gap) {
    std::ifstream ifs(tum_file);
    if (!ifs.is_open()) {
        LOG(ERROR) << "Failed to open external TUM trajectory file: " << tum_file;
        return false;
    }

    external_poses_.clear();
    external_kfs_.clear();
    external_max_pose_gap_ = max_pose_gap;
    external_frame_count_ = 0;

    std::string line;
    while (std::getline(ifs, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        double ts = 0.0, tx = 0.0, ty = 0.0, tz = 0.0, qx = 0.0, qy = 0.0, qz = 0.0, qw = 1.0;
        if (!(iss >> ts >> tx >> ty >> tz >> qx >> qy >> qz >> qw)) continue;
        Quatd q(qw, qx, qy, qz);
        if (q.norm() < 1e-6) continue;
        q.normalize();
        external_poses_.emplace_back(ts, SE3(q, Vec3d(tx, ty, tz)));
    }

    if (external_poses_.size() < 2) {
        LOG(ERROR) << "External trajectory has fewer than 2 valid poses: " << tum_file;
        return false;
    }

    std::sort(external_poses_.begin(), external_poses_.end());
    external_kfs_.reserve(std::min<size_t>(external_poses_.size(), 4096));
    double last_kf_ts = -1e18;
    for (size_t i = 0; i < external_poses_.size(); ++i) {
        if (i > 0 && i + 1 < external_poses_.size() && (external_poses_[i].timestamp_ - last_kf_ts) < 0.20) {
            continue;
        }
        last_kf_ts = external_poses_[i].timestamp_;
        NavState state;
        state.timestamp_ = external_poses_[i].timestamp_;
        state.pos_ = external_poses_[i].pose_.translation();
        state.rot_ = external_poses_[i].pose_.so3();
        auto kf = std::make_shared<Keyframe>(static_cast<unsigned long>(external_kfs_.size()), nullptr, state);
        kf->SetOptPose(external_poses_[i].pose_);
        external_kfs_.push_back(kf);
    }

    LOG(INFO) << "[ExternalPose] Loaded " << external_poses_.size() << " poses from " << tum_file
              << " (t=[" << std::fixed << std::setprecision(3) << external_poses_.front().timestamp_ << ", "
              << external_poses_.back().timestamp_ << "], max_pose_gap=" << max_pose_gap << "s)";
    return true;
}

bool SlamSystem::InterpolateExternalPose(double t, SE3& out_pose) const {
    if (external_poses_.size() < 2) return false;
    if (t < external_poses_.front().timestamp_ || t > external_poses_.back().timestamp_) return false;

    auto it = std::lower_bound(external_poses_.begin(), external_poses_.end(), TimedPose(t, SE3()));
    if (it == external_poses_.begin()) {
        out_pose = it->pose_;
        return true;
    }
    if (it == external_poses_.end()) {
        out_pose = external_poses_.back().pose_;
        return true;
    }

    const auto& p1 = *it;
    const auto& p0 = *(it - 1);
    double dt = p1.timestamp_ - p0.timestamp_;
    if (dt < 1e-9) {
        out_pose = p0.pose_;
        return true;
    }
    if (external_max_pose_gap_ > 0.0 && dt > external_max_pose_gap_) {
        return false;
    }
    double alpha = std::clamp((t - p0.timestamp_) / dt, 0.0, 1.0);
    Vec3d trans = (1.0 - alpha) * p0.pose_.translation() + alpha * p1.pose_.translation();
    Quatd q = p0.pose_.unit_quaternion().slerp(alpha, p1.pose_.unit_quaternion());
    q.normalize();
    out_pose = SE3(q, trans);
    return true;
}

void SlamSystem::ProcessImageExternal(const ImageFrame::Ptr& img) {
    if (running_ == false || external_poses_.size() < 2) return;
#ifdef LIGHTNING_ENABLE_3DGS
    if (options_.with_3dgs_ && lidar_cam_sync_ && gs3d_) {
        GSFrame::Ptr frame;
        auto interp_fn = [this](double t, SE3& out_pose) { return InterpolateExternalPose(t, out_pose); };
        if (lidar_cam_sync_->MakeExternalFrame(img, interp_fn, frame) && frame) {
            gs3d_->PushFrame(frame);
            ++external_frame_count_;
        }
    }
#endif
}

bool SlamSystem::SaveMapExternal(const std::string& map_pcd_path, const std::string& path) {
    std::string save_path = path;
    if (save_path.empty()) {
        save_path = "./data/" + map_name_ + "/";
    }

    if (external_kfs_.empty()) {
        LOG(ERROR) << "[ExternalPose] No external keyframes loaded.";
        return false;
    }

    pcl::PointCloud<pcl::PointXYZI>::Ptr raw_xyzi(new pcl::PointCloud<pcl::PointXYZI>());
    if (pcl::io::loadPCDFile<pcl::PointXYZI>(map_pcd_path, *raw_xyzi) != 0 || raw_xyzi->empty()) {
        LOG(ERROR) << "[ExternalPose] Failed to load external map PCD: " << map_pcd_path;
        return false;
    }

    CloudPtr global_map_gs(new PointCloudType());
    global_map_gs->reserve(raw_xyzi->size());
    for (const auto& p : raw_xyzi->points) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) continue;
        PointType pt;
        pt.x = p.x;
        pt.y = p.y;
        pt.z = p.z;
        pt.intensity = p.intensity;
        pt.time = 0.0;
        global_map_gs->push_back(pt);
    }
    global_map_gs->is_dense = false;
    global_map_gs->height = 1;
    global_map_gs->width = global_map_gs->size();
    LOG(INFO) << "[ExternalPose] Loaded external global map: " << global_map_gs->size() << " pts from "
              << map_pcd_path << " (synced image frames=" << external_frame_count_ << ")";

    if (!std::filesystem::exists(save_path)) {
        std::filesystem::create_directories(save_path);
    } else {
        std::filesystem::remove_all(save_path);
        std::filesystem::create_directories(save_path);
    }

    // 保存降采样 global.pcd 与外部轨迹 traj_opt.txt
    CloudPtr global_map_10cm(new PointCloudType());
    pcl::VoxelGrid<PointType> voxel;
    voxel.setLeafSize(0.1f, 0.1f, 0.1f);
    voxel.setInputCloud(global_map_gs);
    voxel.filter(*global_map_10cm);
    global_map_10cm->is_dense = false;
    global_map_10cm->height = 1;
    global_map_10cm->width = global_map_10cm->size();
    pcl::io::savePCDFileBinaryCompressed(save_path + "/global.pcd", *global_map_10cm);

    {
        std::ofstream f_opt(save_path + "/traj_opt.txt");
        f_opt << std::fixed << std::setprecision(9);
        for (const auto& kf : external_kfs_) {
            const double ts = kf->GetState().timestamp_;
            const SE3 pose = kf->GetOptPose();
            const Vec3d t = pose.translation();
            const Quatd q = pose.unit_quaternion();
            f_opt << ts << " " << t.x() << " " << t.y() << " " << t.z() << " " << q.x() << " " << q.y() << " "
                  << q.z() << " " << q.w() << "\n";
        }
    }

#ifdef LIGHTNING_ENABLE_3DGS
    if (options_.with_3dgs_ && gs3d_ && gs3d_->IsOfflineNDTMode()) {
        gs3d_->BuildOfflineFromNDT(global_map_gs, external_kfs_, save_path + "/gs3d");
    }
#endif

    LOG(INFO) << "[ExternalPose] map saved to " << save_path;
    return true;
}

}  // namespace lightning
