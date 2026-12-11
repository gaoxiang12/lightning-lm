/*
 * Gaussian-LIC: Real-Time Photo-Realistic SLAM with Gaussian Splatting and LiDAR-Inertial-Camera Fusion
 * Copyright (C) 2025 Xiaolei Lang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#pragma once

#include <iostream>
#include <string>
#include <fstream>
#include <unordered_map>
#include <cmath>

#include <opencv2/calib3d.hpp>
#include <torch/torch.h>
#include <Eigen/Eigen>

#include "tensor_utils.h"

class Camera
{
public:
    Camera(){}

    void setIntrinsic(double w, double h, 
                      double fx, double fy,
                      double cx, double cy)
    {
        image_width_ = w;
        image_height_ = h;
        fx_ = fx;
        fy_ = fy;
        cx_ = cx;
        cy_ = cy;
        FoVx_ = 2.0 * std::atan(w / (2.0 * fx));
        FoVy_ = 2.0 * std::atan(h / (2.0 * fy));

        limx_neg_ = - 0.15f * image_width_ / fx_ - cx_ / fx_;
        limx_pos_ = 1.15f * image_width_ / fx_ - cx_ / fx_;
        limy_neg_ = - 0.15f * image_height_ / fy_ - cy_ / fy_;
        limy_pos_ = 1.15f * image_height_ / fy_ - cy_ / fy_;

        setProjectionMatrix();
    }

    void setPose(const Eigen::Matrix3d& R_wc, 
                 const Eigen::Vector3d& t_wc)
    {
        R_cw_ = R_wc.transpose();
        t_cw_ = - R_cw_ * t_wc;

        setWorldViewTransform(R_wc, t_wc);
        if (!projection_matrix_.defined()) {
            setProjectionMatrix();
        }
        full_proj_transform_ = torch::matmul(world_view_transform_, projection_matrix_);
    }

    void setWorldViewTransform(const Eigen::Matrix3d& R_wc,
                               const Eigen::Vector3d& t_wc)
    {
        Eigen::Vector3f cam_center = (t_wc.cast<float>() + trans_) * scale_;
        Eigen::Matrix3f R_cw_f = R_cw_.cast<float>();
        Eigen::Vector3f t_cw_f = -R_cw_f * cam_center;

        // Store column-major Tcw^T directly (matches world_view_transform_ layout expected by rasterizer)
        Eigen::Matrix<float, 4, 4, Eigen::RowMajor> Rt_T = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>::Zero();
        Rt_T.topLeftCorner<3, 3>() = R_cw_f.transpose();
        Rt_T.block<1, 3>(3, 0) = t_cw_f.transpose();
        Rt_T(3, 3) = 1.0f;

        world_view_transform_ = torch::from_blob(Rt_T.data(), {4, 4}, torch::kFloat32).to(torch::kCUDA);
        camera_center_ = torch::from_blob(cam_center.data(), {3}, torch::kFloat32).to(torch::kCUDA);
    }

    void setProjectionMatrix()
    {
        float W = static_cast<float>(image_width_);
        float H = static_cast<float>(image_height_);
        float cx = cx_;
        float cy = cy_;
        float znear = znear_;
        float zfar = zfar_;

        // Store P^T directly in row-major memory and upload in one transfer
        Eigen::Matrix<float, 4, 4, Eigen::RowMajor> P_T = Eigen::Matrix<float, 4, 4, Eigen::RowMajor>::Zero();
        P_T(0, 0) = 1.0f / std::tan(FoVx_ * 0.5f);
        P_T(1, 1) = 1.0f / std::tan(FoVy_ * 0.5f);
        P_T(2, 0) = (2.0f * cx - W) / W;
        P_T(2, 1) = (2.0f * cy - H) / H;
        P_T(2, 2) = zfar / (zfar - znear);
        P_T(2, 3) = 1.0f;
        P_T(3, 2) = -(zfar * znear) / (zfar - znear);

        projection_matrix_ = torch::from_blob(P_T.data(), {4, 4}, torch::kFloat32).to(torch::kCUDA);
    }

public:
    std::string image_name_;
    double timestamp_ = 0.0;

    unsigned long anchor_kf_id_ = 0;
    bool has_anchor_kf_ = false;
    Eigen::Matrix3d R_kf_cam_ = Eigen::Matrix3d::Identity();
    Eigen::Vector3d t_kf_cam_ = Eigen::Vector3d::Zero();
    Eigen::Matrix<double, 6, 1> cam_twist_6d_ = Eigen::Matrix<double, 6, 1>::Zero();
    torch::Tensor exposure_3x4_;
    torch::Tensor bilateral_grid_;  // Per-frame 3D Bilateral Grid [12, G_l, G_h, G_w] (stored on CPU after baking)

    int image_width_;              
    int image_height_;
    torch::Tensor original_image_;
    torch::Tensor original_depth_;
    torch::Tensor lidar_depth_;     // Metric 5cm LiDAR map/planar depth [H, W] (0 = invalid)
    torch::Tensor sky_mask_;        // Outdoor sky mask [H, W] float32 (1 = sky, 0 = scene)
    torch::Tensor dynamic_mask_;    // Dynamic object/pedestrian mask [H, W] float32 (1 = dynamic, 0 = static)
          
    float fx_;
    float fy_;
    float cx_; 
    float cy_;   
    float FoVx_; 
    float FoVy_;

    float zfar_ = 100.0f;
    float znear_ = 0.01f;

    Eigen::Vector3f trans_ = Eigen::Vector3f::Zero();
    float scale_ = 1.0;

    Eigen::Matrix3d R_cw_;
    Eigen::Vector3d t_cw_;

    torch::Tensor world_view_transform_; 
    torch::Tensor projection_matrix_;    
    torch::Tensor full_proj_transform_;   
    torch::Tensor camera_center_;      

    float limx_neg_;
    float limx_pos_;
    float limy_neg_;
    float limy_pos_;
};