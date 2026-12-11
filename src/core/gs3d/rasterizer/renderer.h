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

#include <tuple>
#include <torch/torch.h>

#include "camera.h"
#include "gaussian.h"
#include "rasterizer.h"

class GaussianModel;

std::tuple<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor>
render(const std::shared_ptr<Camera>& viewpoint_camera,
       std::shared_ptr<GaussianModel> pc,
       torch::Tensor& bg_color,
       bool use_trained_exposure = false,
       bool no_color = false,
       float scaling_modifier = 1.0,
       const torch::Tensor& cam_delta_6d = torch::Tensor(),
       const torch::Tensor& cam_exposure_3x4 = torch::Tensor(),
       const torch::Tensor& cam_bilateral_grid = torch::Tensor(),
       const torch::Tensor& freespace_cut_depth = torch::Tensor(),
       bool track_max_weight = false);