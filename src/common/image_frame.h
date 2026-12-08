//
// Created for Lightning-LM 3DGS integration
//

#ifndef LIGHTNING_IMAGE_FRAME_H
#define LIGHTNING_IMAGE_FRAME_H

#include <memory>
#include <vector>

#include <opencv2/core.hpp>

#include "common/eigen_types.h"
#include "common/point_def.h"

namespace lightning {

/// 原始相机图像帧
struct ImageFrame {
    using Ptr = std::shared_ptr<ImageFrame>;

    ImageFrame() = default;
    ImageFrame(double t, const cv::Mat& img) : timestamp_(t), image_(img) {}

    double timestamp_ = 0.0;
    cv::Mat image_;  // BGR8
};

/// 同步完成后送入 3DGS 建图模块的帧数据
struct GSFrame {
    using Ptr = std::shared_ptr<GSFrame>;

    double timestamp_ = 0.0;

    /// 锚定的 LIO Keyframe ID 与相对位姿，用于在回环优化后同步更新相机与高斯球位姿
    unsigned long anchor_kf_id_ = 0;
    bool has_anchor_kf_ = false;
    SE3 T_w_kf_init_;  // 创建该帧时锚点关键帧的世界位姿
    SE3 T_kf_cam_;     // 相机相对锚点关键帧的位姿
    SE3 T_w_cam_;      // 插值得到的相机世界位姿
    Eigen::Matrix<double, 6, 1> cam_twist_ = Eigen::Matrix<double, 6, 1>::Zero();  // 相机系瞬时 6D 速度 [omega_c; v_c]

    cv::Mat image_bgr_;     // 去畸变后的 BGR8 图像
    cv::Mat sparse_depth_;  // 滑窗点云投影得到的稀疏深度图 (CV_32FC1, 单位: m)

    std::vector<Vec3d> points_world_;  // 视野内世界系 3D 点
    std::vector<Vec3d> colors_rgb_;    // 对应归一化 RGB 颜色 [0, 1]
    std::vector<float> points_depth_;  // 对应相机系深度 (m)
};

}  // namespace lightning

#endif  // LIGHTNING_IMAGE_FRAME_H

