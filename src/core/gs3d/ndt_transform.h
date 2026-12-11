#pragma once

#include <torch/torch.h>

namespace lightning::gs3d {

/// Fused CUDA autograd op: transforms local/free Gaussian positions to world space using NDT anchors.
/// Inputs:
///   xyz            : [N, 3] float32 CUDA (requires_grad)
///   anchor_mu      : [K, 3] float32 CUDA
///   anchor_R       : [K, 3, 3] float32 CUDA (row-major)
///   anchor_bound   : [K, 3] float32 CUDA
///   parent_ndt_idx : [N] int64 CUDA (-1 = free, >=0 = anchored)
torch::Tensor ndtTransformXYZ(const torch::Tensor& xyz,
                              const torch::Tensor& anchor_mu,
                              const torch::Tensor& anchor_R,
                              const torch::Tensor& anchor_bound,
                              const torch::Tensor& parent_ndt_idx);

/// Fused CUDA autograd op: normalizes local/free quaternions and left-multiplies by anchor_q when anchored.
/// Inputs:
///   rotation       : [N, 4] float32 CUDA (w, x, y, z) (requires_grad)
///   anchor_q       : [K, 4] float32 CUDA (w, x, y, z, unit quaternion)
///   parent_ndt_idx : [N] int64 CUDA (-1 = free, >=0 = anchored)
torch::Tensor ndtTransformRotation(const torch::Tensor& rotation,
                                   const torch::Tensor& anchor_q,
                                   const torch::Tensor& parent_ndt_idx);

}  // namespace lightning::gs3d
