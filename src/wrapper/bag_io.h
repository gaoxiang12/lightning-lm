//
// Created by xiang on 23-12-14.
//

#ifndef LIGHTNING_BAG_IO_H
#define LIGHTNING_BAG_IO_H

#include <functional>
#include <map>
#include <string>

#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/serialization.hpp>
#include <rclcpp/serialized_message.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <sensor_msgs/msg/compressed_image.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/imu.hpp>
#include <sensor_msgs/msg/laser_scan.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "livox_ros_driver2/msg/custom_msg.hpp"

#include "common/image_frame.h"
#include "common/imu.h"
#include "common/odom.h"
#include "common/point_def.h"
#include "core/lightning_math.hpp"
#include "io/dataset_type.h"
#include "wrapper/ros_utils.h"

namespace lightning {

/**
 * ROSBAG IO
 * 指定一个包名，添加一些回调函数，就可以顺序遍历这个包
 * 现在可以指定ROS2
 */
class RosbagIO {
   public:
    explicit RosbagIO(std::string bag_file, DatasetType dataset_type = DatasetType::NCLT)
        : bag_file_(std::move(bag_file)) {
        /// handle ctrl-c
        signal(SIGINT, lightning::debug::SigHandle);
    }

    using MsgType = std::shared_ptr<rosbag2_storage::SerializedBagMessage>;
    using MessageProcessFunction = std::function<bool(const MsgType &m)>;

    /// 一些方便直接使用的topics, messages
    using Scan2DHandle = std::function<bool(sensor_msgs::msg::LaserScan::SharedPtr)>;

    using PointCloud2Handle = std::function<bool(sensor_msgs::msg::PointCloud2::SharedPtr)>;
    using LivoxCloud2Handle = std::function<bool(livox_ros_driver2::msg::CustomMsg::SharedPtr)>;
    using FullPointCloudHandle = std::function<bool(FullCloudPtr)>;
    using ImuHandle = std::function<bool(IMUPtr)>;
    using OdomHandle = std::function<bool(const OdomPtr &)>;
    using ImageHandle = std::function<bool(ImageFrame::Ptr)>;

    /**
     * 遍历文件内容，调用回调函数
     * @param sleep_usec 每调用一个回调后的等待时间
     */
    void Go(int sleep_usec = 0);

    /// 通用处理函数
    RosbagIO &AddHandle(const std::string &topic_name, MessageProcessFunction func) {
        process_func_.emplace(topic_name, func);
        return *this;
    }

    /// point cloud 2 处理
    RosbagIO &AddPointCloud2Handle(const std::string &topic_name, PointCloud2Handle f) {
        return AddHandle(topic_name, [f, this](const MsgType &m) -> bool {
            auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
            rclcpp::SerializedMessage data(*m->serialized_data);
            seri_cloud2_.deserialize_message(&data, msg.get());

            return f(msg);
        });
    }

    /// livox 处理
    RosbagIO &AddLivoxCloudHandle(const std::string &topic_name, LivoxCloud2Handle f) {
        return AddHandle(topic_name, [f, this](const MsgType &m) -> bool {
            auto msg = std::make_shared<livox_ros_driver2::msg::CustomMsg>();
            rclcpp::SerializedMessage data(*m->serialized_data);
            seri_livox_.deserialize_message(&data, msg.get());

            return f(msg);
        });
    }

    RosbagIO &AddImuHandle(const std::string &topic_name, ImuHandle f) {
        return AddHandle(topic_name, [f, this](const MsgType &m) -> bool {
            auto msg = std::make_shared<sensor_msgs::msg::Imu>();
            rclcpp::SerializedMessage data(*m->serialized_data);
            seri_imu_.deserialize_message(&data, msg.get());

            IMUPtr imu = std::make_shared<IMU>();
            imu->timestamp = ToSec(msg->header.stamp);

            /// NOTE: 如果需要乘重力，请修改此处
            imu->linear_acceleration =
                Vec3d(msg->linear_acceleration.x, msg->linear_acceleration.y, msg->linear_acceleration.z);
            // constant::kGRAVITY;
            imu->angular_velocity = Vec3d(msg->angular_velocity.x, msg->angular_velocity.y, msg->angular_velocity.z);

            return f(imu);
        });
    }

    /// 原始图像 Image 处理（统一转换为 BGR8）
    RosbagIO &AddImageHandle(const std::string &topic_name, ImageHandle f) {
        return AddHandle(topic_name, [f, this](const MsgType &m) -> bool {
            auto msg = std::make_shared<sensor_msgs::msg::Image>();
            rclcpp::SerializedMessage data(*m->serialized_data);
            seri_img_.deserialize_message(&data, msg.get());

            cv::Mat img_bgr;
            if (msg->encoding == "bgr8") {
                img_bgr = cv::Mat(msg->height, msg->width, CV_8UC3, msg->data.data(), msg->step).clone();
            } else if (msg->encoding == "rgb8") {
                cv::Mat rgb(msg->height, msg->width, CV_8UC3, msg->data.data(), msg->step);
                cv::cvtColor(rgb, img_bgr, cv::COLOR_RGB2BGR);
            } else if (msg->encoding == "mono8") {
                cv::Mat gray(msg->height, msg->width, CV_8UC1, msg->data.data(), msg->step);
                cv::cvtColor(gray, img_bgr, cv::COLOR_GRAY2BGR);
            } else if (msg->encoding == "bgra8") {
                cv::Mat bgra(msg->height, msg->width, CV_8UC4, msg->data.data(), msg->step);
                cv::cvtColor(bgra, img_bgr, cv::COLOR_BGRA2BGR);
            } else if (msg->encoding == "rgba8") {
                cv::Mat rgba(msg->height, msg->width, CV_8UC4, msg->data.data(), msg->step);
                cv::cvtColor(rgba, img_bgr, cv::COLOR_RGBA2BGR);
            } else if (msg->encoding == "bayer_rggb8") {
                cv::Mat bayer(msg->height, msg->width, CV_8UC1, msg->data.data(), msg->step);
                cv::cvtColor(bayer, img_bgr, cv::COLOR_BayerBG2BGR);
            } else if (msg->encoding == "bayer_bggr8") {
                cv::Mat bayer(msg->height, msg->width, CV_8UC1, msg->data.data(), msg->step);
                cv::cvtColor(bayer, img_bgr, cv::COLOR_BayerRG2BGR);
            } else if (msg->encoding == "bayer_gbrg8") {
                cv::Mat bayer(msg->height, msg->width, CV_8UC1, msg->data.data(), msg->step);
                cv::cvtColor(bayer, img_bgr, cv::COLOR_BayerGR2BGR);
            } else if (msg->encoding == "bayer_grbg8") {
                cv::Mat bayer(msg->height, msg->width, CV_8UC1, msg->data.data(), msg->step);
                cv::cvtColor(bayer, img_bgr, cv::COLOR_BayerGB2BGR);
            } else {
                return true;
            }

            auto frame = std::make_shared<ImageFrame>(ToSec(msg->header.stamp), img_bgr);
            return f(frame);
        });
    }

    /// 压缩图像 CompressedImage 处理
    RosbagIO &AddCompressedImageHandle(const std::string &topic_name, ImageHandle f) {
        return AddHandle(topic_name, [f, this](const MsgType &m) -> bool {
            auto msg = std::make_shared<sensor_msgs::msg::CompressedImage>();
            rclcpp::SerializedMessage data(*m->serialized_data);
            seri_comp_img_.deserialize_message(&data, msg.get());

            cv::Mat img_bgr = cv::imdecode(msg->data, cv::IMREAD_COLOR);
            if (img_bgr.empty()) return true;
            auto frame = std::make_shared<ImageFrame>(ToSec(msg->header.stamp), img_bgr);
            return f(frame);
        });
    }

    /// odom 处理
    // RosbagIO &AddOdomHandle(const std::string &topic_name, OdomHandle f) {
    //     return AddHandle(topic_name, [f, this](const MsgType &m) -> bool {
    //         auto msg = std::make_shared<nav_msgs::msg::Odometry>();
    //         rclcpp::SerializedMessage data(*m->serialized_data);
    //         seri_odom_.deserialize_message(&data, msg.get());

    //         /// nav_msg 的 odometry 转 odom
    //         return f(msg);
    //     });
    // }

    /// 清除现有的处理函数
    void CleanProcessFunc() { process_func_.clear(); }

   private:
    std::map<std::string, MessageProcessFunction> process_func_;

    /// 序列化
    rclcpp::Serialization<nav_msgs::msg::Odometry> seri_odom_;
    rclcpp::Serialization<sensor_msgs::msg::Imu> seri_imu_;
    rclcpp::Serialization<sensor_msgs::msg::PointCloud2> seri_cloud2_;
    rclcpp::Serialization<livox_ros_driver2::msg::CustomMsg> seri_livox_;
    rclcpp::Serialization<sensor_msgs::msg::Image> seri_img_;
    rclcpp::Serialization<sensor_msgs::msg::CompressedImage> seri_comp_img_;

    std::string bag_file_;
    DatasetType dataset_type_ = DatasetType::NCLT;
};
}  // namespace lightning

#endif  // SLAM_ROS_BAG_IO_H
