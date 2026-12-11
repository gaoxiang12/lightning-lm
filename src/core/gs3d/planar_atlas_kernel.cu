//
// High-speed fused CUDA kernel for per-pixel ray-SuperPlane intersection & Z-buffering
//

#include "core/gs3d/planar_atlas.h"

#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cmath>

namespace lightning::gs3d {

namespace {

__global__ void planarIntersectRaysKernel(
    int W, int H,
    float inv_fx, float inv_fy, float cx, float cy, float fx,
    const float* __restrict__ R_wc,
    const float* __restrict__ t_wc,
    int M,
    const float* __restrict__ plane_mu,
    const float* __restrict__ plane_t1,
    const float* __restrict__ plane_t2,
    const float* __restrict__ plane_n,
    const float* __restrict__ plane_uv_bounds,
    const float* __restrict__ plane_uv_affine,
    const float* __restrict__ plane_texel_sizes,
    const uint8_t* __restrict__ atlas_occ_u8,
    int W_a, int H_a,
    float min_depth, float max_depth,
    float* __restrict__ out_hit_mask,
    float* __restrict__ out_depth,
    float* __restrict__ out_uv,
    float* __restrict__ out_dirs_u,
    float* __restrict__ out_mip_w,
    float* __restrict__ out_mip_lod,
    float* __restrict__ out_aniso_duv) {
    const int pix = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = W * H;
    if (pix >= total) return;

    const int y = pix / W;
    const int x = pix - y * W;

    // Camera-frame ray with z = 1 so ray parameter t equals camera Z-depth directly
    const float dxc = (static_cast<float>(x) + 0.5f - cx) * inv_fx;
    const float dyc = (static_cast<float>(y) + 0.5f - cy) * inv_fy;

    // World-frame ray direction d_w = R_wc * [dxc, dyc, 1]^T
    const float dwx = R_wc[0] * dxc + R_wc[1] * dyc + R_wc[2];
    const float dwy = R_wc[3] * dxc + R_wc[4] * dyc + R_wc[5];
    const float dwz = R_wc[6] * dxc + R_wc[7] * dyc + R_wc[8];

    const float inv_norm = rsqrtf(dwx * dwx + dwy * dwy + dwz * dwz + 1e-12f);
    const float dux = dwx * inv_norm;
    const float duy = dwy * inv_norm;
    const float duz = dwz * inv_norm;

    // Write unit world ray in CHW layout [3, H, W] for direct SH-1 dot product
    out_dirs_u[0 * total + pix] = dux;
    out_dirs_u[1 * total + pix] = duy;
    out_dirs_u[2 * total + pix] = duz;

    const float ox = t_wc[0];
    const float oy = t_wc[1];
    const float oz = t_wc[2];

    float best_depth = 1e6f;
    int best_pid = -1;
    float best_au = -2.0f;
    float best_av = -2.0f;
    float best_denom = 1.0f;
    float best_ts = 0.012f;

    for (int p = 0; p < M; ++p) {
        const float nx = plane_n[3 * p + 0];
        const float ny = plane_n[3 * p + 1];
        const float nz = plane_n[3 * p + 2];

        const float denom = dwx * nx + dwy * ny + dwz * nz;
        // Support low UGV camera grazing angles on outdoor plazas/roads up to max_depth (e.g. 0.6m / 65m ~= 0.009)
        if (fabsf(denom) < 0.008f) continue;

        const float mx = plane_mu[3 * p + 0];
        const float my = plane_mu[3 * p + 1];
        const float mz = plane_mu[3 * p + 2];

        const float numer = (mx - ox) * nx + (my - oy) * ny + (mz - oz) * nz;
        const float t = numer / denom;
        if (t <= min_depth || t >= max_depth || t >= best_depth) continue;

        const float rx = ox + t * dwx - mx;
        const float ry = oy + t * dwy - my;
        const float rz = oz + t * dwz - mz;

        const float u = rx * plane_t1[3 * p + 0] + ry * plane_t1[3 * p + 1] + rz * plane_t1[3 * p + 2];
        const float v = rx * plane_t2[3 * p + 0] + ry * plane_t2[3 * p + 1] + rz * plane_t2[3 * p + 2];

        const float u_min = plane_uv_bounds[4 * p + 0];
        const float u_max = plane_uv_bounds[4 * p + 1];
        const float v_min = plane_uv_bounds[4 * p + 2];
        const float v_max = plane_uv_bounds[4 * p + 3];
        if (u < u_min || u > u_max || v < v_min || v > v_max) continue;

        const float au = u * plane_uv_affine[4 * p + 0] + plane_uv_affine[4 * p + 1];
        const float av = v * plane_uv_affine[4 * p + 2] + plane_uv_affine[4 * p + 3];

        int ax = static_cast<int>((au + 1.0f) * 0.5f * static_cast<float>(W_a));
        int ay = static_cast<int>((av + 1.0f) * 0.5f * static_cast<float>(H_a));
        if (ax < 0) ax = 0;
        if (ax >= W_a) ax = W_a - 1;
        if (ay < 0) ay = 0;
        if (ay >= H_a) ay = H_a - 1;

        if (atlas_occ_u8[ay * W_a + ax] == 0) continue;

        best_depth = t;
        best_pid = p;
        best_au = au;
        best_av = av;
        best_denom = denom;
        best_ts = plane_texel_sizes[p];
    }

    if (best_pid >= 0) {
        out_hit_mask[pix] = 1.0f;
        out_depth[pix] = best_depth;
        out_uv[2 * pix + 0] = best_au;
        out_uv[2 * pix + 1] = best_av;

        // P1-3: Analytic screen-space UV Jacobian J = d(u_tex, v_tex) / d(x, y) for 4-level Mip + 4x Anisotropic EWA!
        const float nx = plane_n[3 * best_pid + 0];
        const float ny = plane_n[3 * best_pid + 1];
        const float nz = plane_n[3 * best_pid + 2];
        const float t1x = plane_t1[3 * best_pid + 0];
        const float t1y = plane_t1[3 * best_pid + 1];
        const float t1z = plane_t1[3 * best_pid + 2];
        const float t2x = plane_t2[3 * best_pid + 0];
        const float t2y = plane_t2[3 * best_pid + 1];
        const float t2z = plane_t2[3 * best_pid + 2];

        const float ddx_x = R_wc[0] * inv_fx;
        const float ddx_y = R_wc[3] * inv_fx;
        const float ddx_z = R_wc[6] * inv_fx;
        const float ddy_x = R_wc[1] * inv_fy;
        const float ddy_y = R_wc[4] * inv_fy;
        const float ddy_z = R_wc[7] * inv_fy;

        const float inv_denom = 1.0f / best_denom;
        const float ddx_n = (ddx_x * nx + ddx_y * ny + ddx_z * nz) * inv_denom;
        const float ddy_n = (ddy_x * nx + ddy_y * ny + ddy_z * nz) * inv_denom;
        const float scale_ts = best_depth / fmaxf(best_ts, 1e-4f);

        const float dpx_x = (ddx_x - ddx_n * dwx) * scale_ts;
        const float dpx_y = (ddx_y - ddx_n * dwy) * scale_ts;
        const float dpx_z = (ddx_z - ddx_n * dwz) * scale_ts;
        const float dpy_x = (ddy_x - ddy_n * dwx) * scale_ts;
        const float dpy_y = (ddy_y - ddy_n * dwy) * scale_ts;
        const float dpy_z = (ddy_z - ddy_n * dwz) * scale_ts;

        const float j00 = dpx_x * t1x + dpx_y * t1y + dpx_z * t1z;
        const float j10 = dpx_x * t2x + dpx_y * t2y + dpx_z * t2z;
        const float j01 = dpy_x * t1x + dpy_y * t1y + dpy_z * t1z;
        const float j11 = dpy_x * t2x + dpy_y * t2y + dpy_z * t2z;

        const float ma = j00 * j00 + j01 * j01;
        const float mb = j00 * j10 + j01 * j11;
        const float mc = j10 * j10 + j11 * j11;
        const float mid = 0.5f * (ma + mc);
        const float diff = 0.5f * (ma - mc);
        const float rad = sqrtf(fmaxf(0.0f, diff * diff + mb * mb));
        const float lam_max = fmaxf(mid + rad, 1e-6f);
        const float lam_min = fmaxf(mid - rad, 1e-6f);
        const float sig_max = sqrtf(lam_max);
        const float sig_min = sqrtf(lam_min);

        // 4x anisotropic budget: minor axis selects mip level, Nyquist-aligned onset at 1.4 texels/px so near
        // facades & ground tiles stay 100% crisp while far grazing roads smoothly transition to 1/4x and 1/8x!
        const float aniso = fminf(sig_max / fmaxf(sig_min, 1e-4f), 4.0f);
        const float sig_eff = fmaxf(sig_min, sig_max * 0.25f);
        const float mip_lod = fminf(3.0f, fmaxf(0.0f, log2f(fmaxf(sig_eff / 1.4f, 1.0f))));
        out_mip_lod[pix] = mip_lod;
        out_mip_w[pix] = fminf(1.0f, fmaxf(0.0f, 1.0f - mip_lod / 1.8f));

        float du_norm = 0.0f;
        float dv_norm = 0.0f;
        if (aniso > 2.0f && rad > 1e-6f) {
            float vx = (ma >= mc) ? (lam_max - mc) : mb;
            float vy = (ma >= mc) ? mb : (lam_max - ma);
            const float inv_vn = rsqrtf(vx * vx + vy * vy + 1e-12f);
            const float eu = vx * inv_vn;
            const float ev = vy * inv_vn;
            // Clamp step to <= 6 texels (< 16px atlas gutter) and verify both tap endpoints stay inside occ_mask
            const float step_tex = fminf(0.26f * sig_max * (1.0f - 1.0f / aniso), 6.0f);
            const float cand_du = eu * step_tex * (2.0f / static_cast<float>(W_a));
            const float cand_dv = ev * step_tex * (2.0f / static_cast<float>(H_a));
            const int ax_p = static_cast<int>((best_au + cand_du + 1.0f) * 0.5f * static_cast<float>(W_a));
            const int ay_p = static_cast<int>((best_av + cand_dv + 1.0f) * 0.5f * static_cast<float>(H_a));
            const int ax_m = static_cast<int>((best_au - cand_du + 1.0f) * 0.5f * static_cast<float>(W_a));
            const int ay_m = static_cast<int>((best_av - cand_dv + 1.0f) * 0.5f * static_cast<float>(H_a));
            if (ax_p >= 0 && ax_p < W_a && ay_p >= 0 && ay_p < H_a &&
                ax_m >= 0 && ax_m < W_a && ay_m >= 0 && ay_m < H_a &&
                atlas_occ_u8[ay_p * W_a + ax_p] > 0 && atlas_occ_u8[ay_m * W_a + ax_m] > 0) {
                du_norm = cand_du;
                dv_norm = cand_dv;
            }
        }
        out_aniso_duv[2 * pix + 0] = du_norm;
        out_aniso_duv[2 * pix + 1] = dv_norm;
    } else {
        out_hit_mask[pix] = 0.0f;
        out_depth[pix] = 1e6f;
        out_uv[2 * pix + 0] = -2.0f;
        out_uv[2 * pix + 1] = -2.0f;
        out_mip_w[pix] = 0.0f;
        out_mip_lod[pix] = 0.0f;
        out_aniso_duv[2 * pix + 0] = 0.0f;
        out_aniso_duv[2 * pix + 1] = 0.0f;
    }
}

}  // namespace

void LaunchPlanarIntersectRaysCUDA(
    int W, int H,
    float fx, float fy, float cx, float cy,
    const float* R_wc_gpu,
    const float* t_wc_gpu,
    int M,
    const float* plane_mu,
    const float* plane_t1,
    const float* plane_t2,
    const float* plane_n,
    const float* plane_uv_bounds,
    const float* plane_uv_affine,
    const float* plane_texel_sizes,
    const uint8_t* atlas_occ_u8,
    int W_a, int H_a,
    float min_depth, float max_depth,
    float* out_hit_mask,
    float* out_depth,
    float* out_uv,
    float* out_dirs_u,
    float* out_mip_w,
    float* out_mip_lod,
    float* out_aniso_duv) {
    const int total = W * H;
    if (total <= 0 || M <= 0) return;
    constexpr int kThreads = 256;
    const int blocks = (total + kThreads - 1) / kThreads;
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream();
    planarIntersectRaysKernel<<<blocks, kThreads, 0, stream>>>(
        W, H, 1.0f / fx, 1.0f / fy, cx, cy, fx,
        R_wc_gpu, t_wc_gpu, M,
        plane_mu, plane_t1, plane_t2, plane_n,
        plane_uv_bounds, plane_uv_affine, plane_texel_sizes,
        atlas_occ_u8, W_a, H_a, min_depth, max_depth,
        out_hit_mask, out_depth, out_uv, out_dirs_u, out_mip_w, out_mip_lod, out_aniso_duv);
}

}  // namespace lightning::gs3d
