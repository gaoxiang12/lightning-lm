#include "core/gs3d/ndt_transform.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cmath>

namespace lightning::gs3d {

namespace {

constexpr int kThreads = 256;

__global__ void ndtXYZForwardKernel(
    int64_t N,
    int64_t K,
    const float* __restrict__ xyz,
    const float* __restrict__ anchor_mu,
    const float* __restrict__ anchor_R,
    const float* __restrict__ anchor_bound,
    const int64_t* __restrict__ parent_idx,
    float* __restrict__ out_xyz) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float x = xyz[3 * i + 0];
    const float y = xyz[3 * i + 1];
    const float z = xyz[3 * i + 2];
    const int64_t k = parent_idx[i];

    if (k < 0 || k >= K) {
        out_xyz[3 * i + 0] = x;
        out_xyz[3 * i + 1] = y;
        out_xyz[3 * i + 2] = z;
        return;
    }

    const float* b = anchor_bound + 3 * k;
    const float lx = b[0] * tanhf(x);
    const float ly = b[1] * tanhf(y);
    const float lz = b[2] * tanhf(z);

    const float* R = anchor_R + 9 * k;
    const float* mu = anchor_mu + 3 * k;

    out_xyz[3 * i + 0] = mu[0] + R[0] * lx + R[1] * ly + R[2] * lz;
    out_xyz[3 * i + 1] = mu[1] + R[3] * lx + R[4] * ly + R[5] * lz;
    out_xyz[3 * i + 2] = mu[2] + R[6] * lx + R[7] * ly + R[8] * lz;
}

__global__ void ndtXYZBackwardKernel(
    int64_t N,
    int64_t K,
    const float* __restrict__ grad_out,
    const float* __restrict__ xyz,
    const float* __restrict__ anchor_R,
    const float* __restrict__ anchor_bound,
    const int64_t* __restrict__ parent_idx,
    float* __restrict__ grad_xyz) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float gx = grad_out[3 * i + 0];
    const float gy = grad_out[3 * i + 1];
    const float gz = grad_out[3 * i + 2];
    const int64_t k = parent_idx[i];

    if (k < 0 || k >= K) {
        grad_xyz[3 * i + 0] = gx;
        grad_xyz[3 * i + 1] = gy;
        grad_xyz[3 * i + 2] = gz;
        return;
    }

    const float* R = anchor_R + 9 * k;
    const float* b = anchor_bound + 3 * k;

    // local_grad = R^T * grad_out
    const float lgx = R[0] * gx + R[3] * gy + R[6] * gz;
    const float lgy = R[1] * gx + R[4] * gy + R[7] * gz;
    const float lgz = R[2] * gx + R[5] * gy + R[8] * gz;

    const float tx = tanhf(xyz[3 * i + 0]);
    const float ty = tanhf(xyz[3 * i + 1]);
    const float tz = tanhf(xyz[3 * i + 2]);

    grad_xyz[3 * i + 0] = lgx * b[0] * (1.0f - tx * tx);
    grad_xyz[3 * i + 1] = lgy * b[1] * (1.0f - ty * ty);
    grad_xyz[3 * i + 2] = lgz * b[2] * (1.0f - tz * tz);
}

__global__ void ndtRotForwardKernel(
    int64_t N,
    int64_t K,
    const float* __restrict__ rot,
    const float* __restrict__ anchor_q,
    const int64_t* __restrict__ parent_idx,
    float* __restrict__ out_q) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const float rw = rot[4 * i + 0];
    const float rx = rot[4 * i + 1];
    const float ry = rot[4 * i + 2];
    const float rz = rot[4 * i + 3];

    const float norm = sqrtf(rw * rw + rx * rx + ry * ry + rz * rz);
    const float inv_norm = 1.0f / fmaxf(norm, 1e-12f);
    const float w2 = rw * inv_norm;
    const float x2 = rx * inv_norm;
    const float y2 = ry * inv_norm;
    const float z2 = rz * inv_norm;

    const int64_t k = parent_idx[i];
    if (k < 0 || k >= K) {
        out_q[4 * i + 0] = w2;
        out_q[4 * i + 1] = x2;
        out_q[4 * i + 2] = y2;
        out_q[4 * i + 3] = z2;
        return;
    }

    const float* aq = anchor_q + 4 * k;
    const float w1 = aq[0], x1 = aq[1], y1 = aq[2], z1 = aq[3];

    out_q[4 * i + 0] = w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2;
    out_q[4 * i + 1] = w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2;
    out_q[4 * i + 2] = w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2;
    out_q[4 * i + 3] = w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2;
}

__global__ void ndtRotBackwardKernel(
    int64_t N,
    int64_t K,
    const float* __restrict__ grad_out,
    const float* __restrict__ rot,
    const float* __restrict__ anchor_q,
    const int64_t* __restrict__ parent_idx,
    float* __restrict__ grad_rot) {
    int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= N) return;

    float gw = grad_out[4 * i + 0];
    float gx = grad_out[4 * i + 1];
    float gy = grad_out[4 * i + 2];
    float gz = grad_out[4 * i + 3];

    const int64_t k = parent_idx[i];
    float dl_w, dl_x, dl_y, dl_z;
    if (k < 0 || k >= K) {
        dl_w = gw;
        dl_x = gx;
        dl_y = gy;
        dl_z = gz;
    } else {
        // Adjoint of left-multiplication by q1 is left-multiplication by conjugate q1* = (w1, -x1, -y1, -z1)
        const float* aq = anchor_q + 4 * k;
        const float w1 = aq[0], x1 = aq[1], y1 = aq[2], z1 = aq[3];
        dl_w =  w1 * gw + x1 * gx + y1 * gy + z1 * gz;
        dl_x = -x1 * gw + w1 * gx + z1 * gy - y1 * gz;
        dl_y = -y1 * gw - z1 * gx + w1 * gy + x1 * gz;
        dl_z = -z1 * gw + y1 * gx - x1 * gy + w1 * gz;
    }

    const float rw = rot[4 * i + 0];
    const float rx = rot[4 * i + 1];
    const float ry = rot[4 * i + 2];
    const float rz = rot[4 * i + 3];

    const float norm = sqrtf(rw * rw + rx * rx + ry * ry + rz * rz);
    if (norm > 1e-12f) {
        const float inv_norm = 1.0f / norm;
        const float nw = rw * inv_norm;
        const float nx = rx * inv_norm;
        const float ny = ry * inv_norm;
        const float nz = rz * inv_norm;
        const float dot = dl_w * nw + dl_x * nx + dl_y * ny + dl_z * nz;
        grad_rot[4 * i + 0] = (dl_w - dot * nw) * inv_norm;
        grad_rot[4 * i + 1] = (dl_x - dot * nx) * inv_norm;
        grad_rot[4 * i + 2] = (dl_y - dot * ny) * inv_norm;
        grad_rot[4 * i + 3] = (dl_z - dot * nz) * inv_norm;
    } else {
        constexpr float inv_eps = 1e12f;
        grad_rot[4 * i + 0] = dl_w * inv_eps;
        grad_rot[4 * i + 1] = dl_x * inv_eps;
        grad_rot[4 * i + 2] = dl_y * inv_eps;
        grad_rot[4 * i + 3] = dl_z * inv_eps;
    }
}

class NDTTransformXYZFunction : public torch::autograd::Function<NDTTransformXYZFunction> {
   public:
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 torch::Tensor xyz,
                                 torch::Tensor anchor_mu,
                                 torch::Tensor anchor_R,
                                 torch::Tensor anchor_bound,
                                 torch::Tensor parent_ndt_idx) {
        auto xyz_c = xyz.contiguous();
        auto mu_c = anchor_mu.contiguous();
        auto R_c = anchor_R.contiguous();
        auto b_c = anchor_bound.contiguous();
        auto p_c = parent_ndt_idx.contiguous();

        const int64_t N = xyz_c.size(0);
        const int64_t K = mu_c.size(0);
        auto out = torch::empty_like(xyz_c);
        if (N > 0) {
            const int blocks = static_cast<int>((N + kThreads - 1) / kThreads);
            cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
            ndtXYZForwardKernel<<<blocks, kThreads, 0, stream>>>(
                N, K, xyz_c.data_ptr<float>(), mu_c.data_ptr<float>(), R_c.data_ptr<float>(),
                b_c.data_ptr<float>(), p_c.data_ptr<int64_t>(), out.data_ptr<float>());
        }

        ctx->save_for_backward({xyz_c, R_c, b_c, p_c});
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        auto xyz_c = saved[0];
        auto R_c = saved[1];
        auto b_c = saved[2];
        auto p_c = saved[3];
        auto grad_out = grad_outputs[0].contiguous();

        const int64_t N = xyz_c.size(0);
        const int64_t K = R_c.size(0);
        auto grad_xyz = torch::empty_like(xyz_c);
        if (N > 0) {
            const int blocks = static_cast<int>((N + kThreads - 1) / kThreads);
            cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
            ndtXYZBackwardKernel<<<blocks, kThreads, 0, stream>>>(
                N, K, grad_out.data_ptr<float>(), xyz_c.data_ptr<float>(), R_c.data_ptr<float>(),
                b_c.data_ptr<float>(), p_c.data_ptr<int64_t>(), grad_xyz.data_ptr<float>());
        }

        return {grad_xyz, torch::Tensor(), torch::Tensor(), torch::Tensor(), torch::Tensor()};
    }
};

class NDTTransformRotFunction : public torch::autograd::Function<NDTTransformRotFunction> {
   public:
    static torch::Tensor forward(torch::autograd::AutogradContext* ctx,
                                 torch::Tensor rot,
                                 torch::Tensor anchor_q,
                                 torch::Tensor parent_ndt_idx) {
        auto rot_c = rot.contiguous();
        auto q_c = anchor_q.contiguous();
        auto p_c = parent_ndt_idx.contiguous();

        const int64_t N = rot_c.size(0);
        const int64_t K = q_c.size(0);
        auto out = torch::empty_like(rot_c);
        if (N > 0) {
            const int blocks = static_cast<int>((N + kThreads - 1) / kThreads);
            cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
            ndtRotForwardKernel<<<blocks, kThreads, 0, stream>>>(
                N, K, rot_c.data_ptr<float>(), q_c.data_ptr<float>(), p_c.data_ptr<int64_t>(),
                out.data_ptr<float>());
        }

        ctx->save_for_backward({rot_c, q_c, p_c});
        return out;
    }

    static torch::autograd::variable_list backward(torch::autograd::AutogradContext* ctx,
                                                   torch::autograd::variable_list grad_outputs) {
        auto saved = ctx->get_saved_variables();
        auto rot_c = saved[0];
        auto q_c = saved[1];
        auto p_c = saved[2];
        auto grad_out = grad_outputs[0].contiguous();

        const int64_t N = rot_c.size(0);
        const int64_t K = q_c.size(0);
        auto grad_rot = torch::empty_like(rot_c);
        if (N > 0) {
            const int blocks = static_cast<int>((N + kThreads - 1) / kThreads);
            cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
            ndtRotBackwardKernel<<<blocks, kThreads, 0, stream>>>(
                N, K, grad_out.data_ptr<float>(), rot_c.data_ptr<float>(), q_c.data_ptr<float>(),
                p_c.data_ptr<int64_t>(), grad_rot.data_ptr<float>());
        }

        return {grad_rot, torch::Tensor(), torch::Tensor()};
    }
};

}  // namespace

torch::Tensor ndtTransformXYZ(const torch::Tensor& xyz,
                              const torch::Tensor& anchor_mu,
                              const torch::Tensor& anchor_R,
                              const torch::Tensor& anchor_bound,
                              const torch::Tensor& parent_ndt_idx) {
    return NDTTransformXYZFunction::apply(xyz, anchor_mu, anchor_R, anchor_bound, parent_ndt_idx);
}

torch::Tensor ndtTransformRotation(const torch::Tensor& rotation,
                                   const torch::Tensor& anchor_q,
                                   const torch::Tensor& parent_ndt_idx) {
    return NDTTransformRotFunction::apply(rotation, anchor_q, parent_ndt_idx);
}

}  // namespace lightning::gs3d
