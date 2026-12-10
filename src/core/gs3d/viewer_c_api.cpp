// Lightweight C-ABI GPU renderer for interactive remote viewing of 3DGS PLY maps.
// Reuses the exact CUDA diff-gaussian-rasterization kernels from Gaussian-LIC.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Eigen>
#include <opencv2/imgproc.hpp>
#include <torch/library.h>
#include <torch/torch.h>

#include "camera.h"
#include "planar_atlas.h"
#include "rasterizer/rasterizer.h"
#include "tinyply.h"

namespace {

struct GS3DViewerContext {
    std::mutex mtx;
    bool loaded = false;
    int64_t num_pts = 0;
    int sh_degree = 3;

    torch::Tensor means3D;    // [N, 3] CUDA float32
    torch::Tensor dc;         // [N, 1, 3] CUDA float32
    torch::Tensor shs;        // [N, 15, 3] CUDA float32
    torch::Tensor opacities;  // [N, 1] CUDA float32 (post-sigmoid)
    torch::Tensor scales;     // [N, 3] CUDA float32 (post-exp)
    torch::Tensor rotations;  // [N, 4] CUDA float32 (unit quaternion wxyz)
    torch::Tensor bg_color;   // [3] CUDA float32

    // Full backup tensors for non-destructive keep-mask filtering
    int64_t full_num_pts = 0;
    torch::Tensor full_means3D;
    torch::Tensor full_dc;
    torch::Tensor full_shs;
    torch::Tensor full_opacities;
    torch::Tensor full_scales;
    torch::Tensor full_rotations;

    // Optional sibling Planar-NDT Texture Atlas (auto-loaded from <ply_dir>/planar_atlas)
    std::shared_ptr<lightning::gs3d::PlanarAtlas> planar_atlas;
};

inline bool readFloatProp(tinyply::PlyFile& file,
                          const std::string& elem,
                          const std::vector<std::string>& keys,
                          std::shared_ptr<tinyply::PlyData>& out) {
    try {
        out = file.request_properties_from_element(elem, keys);
        return out != nullptr;
    } catch (...) {
        out.reset();
        return false;
    }
}

}  // namespace

extern "C" {

void* gs3d_viewer_create() {
    auto* ctx = new GS3DViewerContext();
    ctx->bg_color = torch::zeros({3}, torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCUDA));
    return static_cast<void*>(ctx);
}

void gs3d_viewer_destroy(void* handle) {
    if (!handle) return;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    delete ctx;
}

int gs3d_viewer_load_ply(void* handle,
                         const char* ply_path,
                         float* out_bbox_min3,
                         float* out_bbox_max3,
                         float* out_centroid3,
                         int* out_num_pts) {
    if (!handle || !ply_path) return -1;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);

    try {
        std::ifstream ss(ply_path, std::ios::binary);
        if (!ss.is_open()) {
            std::cerr << "[GS3DViewer] Failed to open PLY: " << ply_path << std::endl;
            return -2;
        }

        tinyply::PlyFile file;
        file.parse_header(ss);

        std::shared_ptr<tinyply::PlyData> p_xyz, p_dc, p_rest, p_op, p_sc, p_rot;
        if (!readFloatProp(file, "vertex", {"x", "y", "z"}, p_xyz)) return -3;
        if (!readFloatProp(file, "vertex", {"f_dc_0", "f_dc_1", "f_dc_2"}, p_dc)) return -4;

        std::vector<std::string> rest_names;
        rest_names.reserve(45);
        for (int i = 0; i < 45; ++i) rest_names.push_back("f_rest_" + std::to_string(i));
        bool has_rest = readFloatProp(file, "vertex", rest_names, p_rest);

        if (!readFloatProp(file, "vertex", {"opacity"}, p_op)) return -5;
        if (!readFloatProp(file, "vertex", {"scale_0", "scale_1", "scale_2"}, p_sc)) return -6;
        if (!readFloatProp(file, "vertex", {"rot_0", "rot_1", "rot_2", "rot_3"}, p_rot)) return -7;

        file.read(ss);

        const int64_t N = static_cast<int64_t>(p_xyz->count);
        if (N <= 0) return -8;

        torch::NoGradGuard no_grad;
        auto cpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);

        auto xyz_cpu = torch::from_blob(p_xyz->buffer.get(), {N, 3}, cpu_f32).clone();
        auto dc_cpu = torch::from_blob(p_dc->buffer.get(), {N, 3}, cpu_f32)
                          .clone()
                          .view({N, 3, 1})
                          .transpose(1, 2)
                          .contiguous();

        torch::Tensor rest_cpu;
        if (has_rest && p_rest->buffer.size_bytes() == static_cast<size_t>(N) * 45 * sizeof(float)) {
            rest_cpu = torch::from_blob(p_rest->buffer.get(), {N, 45}, cpu_f32)
                           .clone()
                           .view({N, 3, 15})
                           .transpose(1, 2)
                           .contiguous();
            ctx->sh_degree = 3;
        } else {
            rest_cpu = torch::zeros({N, 15, 3}, cpu_f32);
            ctx->sh_degree = 0;
        }

        auto op_cpu = torch::from_blob(p_op->buffer.get(), {N, 1}, cpu_f32).clone();
        auto sc_cpu = torch::from_blob(p_sc->buffer.get(), {N, 3}, cpu_f32).clone();
        auto rot_cpu = torch::from_blob(p_rot->buffer.get(), {N, 4}, cpu_f32).clone();

        // Compute robust bounding box (5% - 95% quantiles) & median centroid on CPU
        if (out_bbox_min3 || out_bbox_max3 || out_centroid3) {
            auto step = std::max<int64_t>(1, N / 50000);
            auto sub = xyz_cpu.index({torch::indexing::Slice(0, N, step)});
            auto q_lo = std::get<0>(sub.kthvalue(std::max<int64_t>(1, sub.size(0) / 20), 0));
            auto q_hi = std::get<0>(sub.kthvalue(std::max<int64_t>(1, (sub.size(0) * 19) / 20), 0));
            auto q_med = std::get<0>(sub.median(0));
            for (int c = 0; c < 3; ++c) {
                if (out_bbox_min3) out_bbox_min3[c] = q_lo[c].item<float>();
                if (out_bbox_max3) out_bbox_max3[c] = q_hi[c].item<float>();
                if (out_centroid3) out_centroid3[c] = q_med[c].item<float>();
            }
        }

        ctx->means3D = xyz_cpu.to(torch::kCUDA);
        ctx->dc = dc_cpu.to(torch::kCUDA);
        ctx->shs = rest_cpu.to(torch::kCUDA);
        ctx->opacities = torch::sigmoid(op_cpu.to(torch::kCUDA));
        ctx->scales = torch::exp(sc_cpu.to(torch::kCUDA));
        ctx->rotations = torch::nn::functional::normalize(
            rot_cpu.to(torch::kCUDA),
            torch::nn::functional::NormalizeFuncOptions().dim(1).eps(1e-8));
        ctx->num_pts = N;

        ctx->full_means3D = ctx->means3D;
        ctx->full_dc = ctx->dc;
        ctx->full_shs = ctx->shs;
        ctx->full_opacities = ctx->opacities;
        ctx->full_scales = ctx->scales;
        ctx->full_rotations = ctx->rotations;
        ctx->full_num_pts = N;
        ctx->planar_atlas.reset();

        // Auto-detect sibling planar_atlas directory next to point_cloud.ply
        {
            std::filesystem::path p(ply_path);
            std::filesystem::path atlas_dir = p.parent_path() / "planar_atlas";
            if (std::filesystem::exists(atlas_dir / "planes.yaml")) {
                auto pa = std::make_shared<lightning::gs3d::PlanarAtlas>();
                if (pa->Load(atlas_dir.string())) {
                    ctx->planar_atlas = pa;
                    std::cout << "[GS3DViewer] Auto-loaded PlanarAtlas: " << pa->NumPlanes()
                              << " Super-Planes (" << pa->AtlasWidth() << "x" << pa->AtlasHeight()
                              << ", area=" << pa->TotalAreaM2() << " m^2)" << std::endl;
                }
            }
        }

        ctx->loaded = true;

        if (out_num_pts) *out_num_pts = static_cast<int>(N);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[GS3DViewer] Exception loading PLY: " << e.what() << std::endl;
        return -9;
    }
}

int gs3d_viewer_render(void* handle,
                       const float* R_wc_row9,
                       const float* t_wc_3,
                       int W,
                       int H,
                       float fx,
                       float fy,
                       float cx,
                       float cy,
                       float scaling_mod,
                       int mode,
                       float max_depth,
                       uint8_t* out_bgr_buf) {
    if (!handle || !R_wc_row9 || !t_wc_3 || !out_bgr_buf || W <= 0 || H <= 0) return -1;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    if (!ctx->loaded) return -2;

    try {
        torch::NoGradGuard no_grad;

        Camera cam;
        cam.setIntrinsic(W, H, fx, fy, cx, cy);

        Eigen::Matrix3d R_wc;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_wc(r, c) = static_cast<double>(R_wc_row9[r * 3 + c]);
            }
        }
        Eigen::Vector3d t_wc(t_wc_3[0], t_wc_3[1], t_wc_3[2]);
        cam.setPose(R_wc, t_wc);

        float tanfovx = std::tan(cam.FoVx_ * 0.5f);
        float tanfovy = std::tan(cam.FoVy_ * 0.5f);
        const bool has_planar = (ctx->planar_atlas && ctx->planar_atlas->IsValid());
        const bool want_3dgs = (mode != 3) || !has_planar;
        const bool want_planar = has_planar && (mode != 4);
        // Always compute color+depth in forward.cu because no_color=true skips depth accumulation!
        bool no_color = false;

        torch::Tensor rendered_image;
        torch::Tensor rendered_depth;
        torch::Tensor rendered_final_T;

        lightning::gs3d::PlanarHitResult hit;
        torch::Tensor plane_cut_depth;
        torch::Tensor planar_alpha;
        const bool use_soft_alpha = want_planar && ctx->planar_atlas->Options().use_soft_alpha;
        const float alpha_ez_thresh = want_planar ? ctx->planar_atlas->Options().alpha_early_z_thresh : 0.92f;
        if (want_planar) {
            auto R_gpu = torch::from_blob(const_cast<float*>(R_wc_row9), {3, 3}, torch::kFloat32).to(torch::kCUDA);
            auto t_gpu = torch::from_blob(const_cast<float*>(t_wc_3), {3}, torch::kFloat32).to(torch::kCUDA);
            hit = ctx->planar_atlas->IntersectRays(R_gpu, t_gpu, W, H, fx, fy, cx, cy);
            if (use_soft_alpha) {
                planar_alpha = ctx->planar_atlas->SampleAlpha(hit);
            }
            if (want_3dgs) {
                auto opaque_hit = use_soft_alpha ? ((hit.hit_mask > 0.5f) & (planar_alpha >= alpha_ez_thresh))
                                                 : (hit.hit_mask > 0.5f);
                plane_cut_depth = torch::where(opaque_hit, hit.depth + 0.03f,
                                               torch::zeros_like(hit.depth))
                                      .contiguous();
            }
        }

        if (want_3dgs) {
            GaussianRasterizationSettings raster_settings(
                cam.image_height_,
                cam.image_width_,
                tanfovx,
                tanfovy,
                cam.limx_neg_,
                cam.limx_pos_,
                cam.limy_neg_,
                cam.limy_pos_,
                ctx->bg_color,
                scaling_mod,
                cam.world_view_transform_,
                cam.full_proj_transform_,
                ctx->sh_degree,
                cam.camera_center_,
                false,
                false,
                no_color,
                0.0f,
                false,
                torch::Tensor(),
                false,
                plane_cut_depth);

            GaussianRasterizer rasterizer(raster_settings);
            torch::Tensor means2D = torch::empty({0}, ctx->means3D.options());
            torch::Tensor colors_precomp;
            torch::Tensor cov3D_precomp;

            auto res = rasterizer.forward(
                ctx->means3D,
                means2D,
                ctx->opacities,
                ctx->dc,
                ctx->shs,
                colors_precomp,
                ctx->scales,
                ctx->rotations,
                cov3D_precomp);

            rendered_image = std::get<0>(res);    // [3, H, W] RGB float [0,1]
            rendered_depth = std::get<2>(res);    // [1, H, W] float meters
            rendered_final_T = std::get<3>(res);  // [1, H, W] float transmittance
        }

        if (want_planar) {
            auto c_planar = no_color ? torch::zeros({3, H, W}, ctx->means3D.options())
                                     : ctx->planar_atlas->SampleRGB(hit);
            if (mode == 3) {
                auto vis_w = use_soft_alpha ? planar_alpha : hit.hit_mask;
                rendered_image = c_planar * vis_w.unsqueeze(0);
                rendered_depth = torch::where(vis_w > 0.1f, hit.depth, torch::zeros_like(hit.depth)).unsqueeze(0);
            } else {
                auto [c_hyb, d_hyb, T_hyb] = lightning::gs3d::PlanarAtlas::CompositeHybrid(
                    rendered_image, rendered_depth, rendered_final_T, c_planar, hit,
                    /*early_z_clipped=*/true, ctx->bg_color, planar_alpha, alpha_ez_thresh);
                rendered_image = c_hyb;
                rendered_depth = d_hyb;
                (void)T_hyb;
            }
        }

        cv::Mat out_bgr(H, W, CV_8UC3, out_bgr_buf);

        auto renderDepthToBgr = [&](cv::Mat& dst) {
            auto d_cpu = rendered_depth.squeeze(0).to(torch::kCPU).contiguous();
            cv::Mat d_f32(H, W, CV_32FC1, d_cpu.data_ptr<float>());
            cv::Mat d_norm(H, W, CV_8UC1);
            float inv_d = 255.0f / std::max(1.0f, max_depth);
            for (int y = 0; y < H; ++y) {
                const float* src_row = d_f32.ptr<float>(y);
                uint8_t* dst_row = d_norm.ptr<uint8_t>(y);
                for (int x = 0; x < W; ++x) {
                    float v = src_row[x];
                    if (v <= 0.01f || !std::isfinite(v)) {
                        dst_row[x] = 0;
                    } else {
                        float t = std::clamp(v * inv_d, 1.0f, 255.0f);
                        dst_row[x] = static_cast<uint8_t>(255.0f - t);
                    }
                }
            }
            cv::applyColorMap(d_norm, dst, cv::COLORMAP_TURBO);
            // Black out invalid pixels
            for (int y = 0; y < H; ++y) {
                const uint8_t* m_row = d_norm.ptr<uint8_t>(y);
                cv::Vec3b* c_row = dst.ptr<cv::Vec3b>(y);
                for (int x = 0; x < W; ++x) {
                    if (m_row[x] == 0) c_row[x] = cv::Vec3b(12, 12, 16);
                }
            }
        };

        auto renderRgbToBgr = [&](cv::Mat& dst) {
            auto rgb_u8 = (rendered_image.clamp(0.0f, 1.0f) * 255.0f)
                              .to(torch::kUInt8)
                              .permute({1, 2, 0})
                              .to(torch::kCPU)
                              .contiguous();
            cv::Mat rgb_mat(H, W, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
            cv::cvtColor(rgb_mat, dst, cv::COLOR_RGB2BGR);
        };

        auto renderCyberDepthToBgr = [&](cv::Mat& dst) {
            auto d_cpu = rendered_depth.squeeze(0).to(torch::kCPU).contiguous();
            cv::Mat d_f32(H, W, CV_32FC1, d_cpu.data_ptr<float>());
            cv::Mat d_norm(H, W, CV_8UC1);
            float inv_d = 255.0f / std::max(1.0f, max_depth);
            for (int y = 0; y < H; ++y) {
                const float* src_row = d_f32.ptr<float>(y);
                uint8_t* dst_row = d_norm.ptr<uint8_t>(y);
                for (int x = 0; x < W; ++x) {
                    float v = src_row[x];
                    if (v <= 0.01f || !std::isfinite(v)) {
                        dst_row[x] = 0;
                    } else {
                        float lin = std::clamp(v * inv_d / 255.0f, 0.0f, 1.0f);
                        float near_v = std::pow(1.0f - lin, 1.35f);
                        dst_row[x] = static_cast<uint8_t>(std::clamp(near_v * 254.0f + 1.0f, 1.0f, 255.0f));
                    }
                }
            }
            // Depth discontinuity edges for glowing 3D wireframe silhouettes
            cv::Mat gx, gy, grad;
            cv::Sobel(d_norm, gx, CV_16S, 1, 0, 3);
            cv::Sobel(d_norm, gy, CV_16S, 0, 1, 3);
            cv::Mat agx, agy;
            cv::convertScaleAbs(gx, agx, 0.5);
            cv::convertScaleAbs(gy, agy, 0.5);
            cv::addWeighted(agx, 0.5, agy, 0.5, 0.0, grad);

            dst.create(H, W, CV_8UC3);
            for (int y = 0; y < H; ++y) {
                const uint8_t* m_row = d_norm.ptr<uint8_t>(y);
                const uint8_t* g_row = grad.ptr<uint8_t>(y);
                cv::Vec3b* c_row = dst.ptr<cv::Vec3b>(y);
                const float scan_mod = ((y & 3) == 0) ? 0.90f : 1.0f;
                for (int x = 0; x < W; ++x) {
                    uint8_t m = m_row[x];
                    if (m == 0) {
                        c_row[x] = cv::Vec3b(18, 12, 8);
                        continue;
                    }
                    float t = static_cast<float>(m) / 255.0f;
                    float b, g, r;
                    if (t < 0.45f) {
                        float s = t / 0.45f;
                        b = 36.0f + s * (165.0f - 36.0f);
                        g = 16.0f + s * (88.0f - 16.0f);
                        r = 10.0f + s * (18.0f - 10.0f);
                    } else if (t < 0.82f) {
                        float s = (t - 0.45f) / 0.37f;
                        b = 165.0f + s * (248.0f - 165.0f);
                        g = 88.0f + s * (222.0f - 88.0f);
                        r = 18.0f + s * (42.0f - 18.0f);
                    } else {
                        float s = (t - 0.82f) / 0.18f;
                        b = 248.0f + s * (255.0f - 248.0f);
                        g = 222.0f + s * (252.0f - 222.0f);
                        r = 42.0f + s * (215.0f - 42.0f);
                    }
                    float e = std::min(1.0f, std::max(0.0f, (static_cast<float>(g_row[x]) - 10.0f) / 42.0f));
                    b = std::min(255.0f, b * scan_mod + e * 145.0f);
                    g = std::min(255.0f, g * scan_mod + e * 155.0f);
                    r = std::min(255.0f, r * scan_mod + e * 110.0f);
                    c_row[x] = cv::Vec3b(static_cast<uint8_t>(b), static_cast<uint8_t>(g), static_cast<uint8_t>(r));
                }
            }
        };

        if (mode == 0 || mode == 3 || mode == 4) {
            renderRgbToBgr(out_bgr);
        } else if (mode == 1) {
            renderDepthToBgr(out_bgr);
        } else if (mode == 5) {
            renderCyberDepthToBgr(out_bgr);
        } else {
            // Split screen: left half RGB, right half Depth
            cv::Mat rgb_bgr, depth_bgr;
            renderRgbToBgr(rgb_bgr);
            renderDepthToBgr(depth_bgr);
            int half = W / 2;
            rgb_bgr(cv::Rect(0, 0, half, H)).copyTo(out_bgr(cv::Rect(0, 0, half, H)));
            depth_bgr(cv::Rect(half, 0, W - half, H)).copyTo(out_bgr(cv::Rect(half, 0, W - half, H)));
            cv::line(out_bgr, cv::Point(half, 0), cv::Point(half, H - 1), cv::Scalar(255, 255, 255), 1);
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[GS3DViewer] Exception rendering: " << e.what() << std::endl;
        return -3;
    }
}

// Query loaded PlanarAtlas metadata (0 planes if legacy pure-3DGS map)
int gs3d_viewer_get_planar_info(void* handle, int* out_num_planes, float* out_area_m2) {
    if (!handle) return -1;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    if (ctx->planar_atlas && ctx->planar_atlas->IsValid()) {
        if (out_num_planes) *out_num_planes = ctx->planar_atlas->NumPlanes();
        if (out_area_m2) *out_area_m2 = ctx->planar_atlas->TotalAreaM2();
    } else {
        if (out_num_planes) *out_num_planes = 0;
        if (out_area_m2) *out_area_m2 = 0.0f;
    }
    return 0;
}

// Retrieve full Gaussian centers [full_num_pts, 3] as float32 on CPU
int gs3d_viewer_get_xyz(void* handle, float* out_xyz_n3) {
    if (!handle || !out_xyz_n3) return -1;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    if (!ctx->loaded) return -2;
    torch::NoGradGuard no_grad;
    auto cpu_xyz = ctx->full_means3D.to(torch::kCPU).contiguous();
    std::memcpy(out_xyz_n3, cpu_xyz.data_ptr<float>(),
                static_cast<size_t>(ctx->full_num_pts) * 3 * sizeof(float));
    return 0;
}

// Filter active Gaussians using a uint8 keep mask of length full_num_pts (null resets to full)
int gs3d_viewer_apply_keep_mask(void* handle, const uint8_t* keep_mask, int n_pts, int* out_kept) {
    if (!handle) return -1;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    if (!ctx->loaded) return -2;
    torch::NoGradGuard no_grad;
    if (!keep_mask || n_pts <= 0) {
        ctx->means3D = ctx->full_means3D;
        ctx->dc = ctx->full_dc;
        ctx->shs = ctx->full_shs;
        ctx->opacities = ctx->full_opacities;
        ctx->scales = ctx->full_scales;
        ctx->rotations = ctx->full_rotations;
        ctx->num_pts = ctx->full_num_pts;
        if (out_kept) *out_kept = static_cast<int>(ctx->num_pts);
        return 0;
    }
    if (n_pts != ctx->full_num_pts) return -3;
    auto mask_cpu = torch::from_blob(const_cast<uint8_t*>(keep_mask), {ctx->full_num_pts},
                                     torch::TensorOptions().dtype(torch::kUInt8).device(torch::kCPU))
                        .to(torch::kBool);
    auto idx = torch::nonzero(mask_cpu).squeeze(1).to(torch::kCUDA);
    ctx->means3D = ctx->full_means3D.index_select(0, idx).contiguous();
    ctx->dc = ctx->full_dc.index_select(0, idx).contiguous();
    ctx->shs = ctx->full_shs.index_select(0, idx).contiguous();
    ctx->opacities = ctx->full_opacities.index_select(0, idx).contiguous();
    ctx->scales = ctx->full_scales.index_select(0, idx).contiguous();
    ctx->rotations = ctx->full_rotations.index_select(0, idx).contiguous();
    ctx->num_pts = idx.size(0);
    if (out_kept) *out_kept = static_cast<int>(ctx->num_pts);
    return 0;
}

// Render float32 RGB [3, H, W], Depth [H, W], Transmittance T [H, W], and exact GPU elapsed ms
int gs3d_viewer_render_rgb_depth_T(void* handle,
                                   const float* R_wc_row9,
                                   const float* t_wc_3,
                                   int W,
                                   int H,
                                   float fx,
                                   float fy,
                                   float cx,
                                   float cy,
                                   float scaling_mod,
                                   float* out_rgb_chw,
                                   float* out_depth_hw,
                                   float* out_T_hw,
                                   float* out_gpu_ms) {
    if (!handle || !R_wc_row9 || !t_wc_3 || W <= 0 || H <= 0) return -1;
    auto* ctx = static_cast<GS3DViewerContext*>(handle);
    std::lock_guard<std::mutex> lock(ctx->mtx);
    if (!ctx->loaded) return -2;

    try {
        torch::NoGradGuard no_grad;
        Camera cam;
        cam.setIntrinsic(W, H, fx, fy, cx, cy);
        Eigen::Matrix3d R_wc;
        for (int r = 0; r < 3; ++r) {
            for (int c = 0; c < 3; ++c) {
                R_wc(r, c) = static_cast<double>(R_wc_row9[r * 3 + c]);
            }
        }
        Eigen::Vector3d t_wc(t_wc_3[0], t_wc_3[1], t_wc_3[2]);
        cam.setPose(R_wc, t_wc);

        float tanfovx = std::tan(cam.FoVx_ * 0.5f);
        float tanfovy = std::tan(cam.FoVy_ * 0.5f);

        GaussianRasterizationSettings raster_settings(
            cam.image_height_, cam.image_width_, tanfovx, tanfovy,
            cam.limx_neg_, cam.limx_pos_, cam.limy_neg_, cam.limy_pos_,
            ctx->bg_color, scaling_mod, cam.world_view_transform_,
            cam.full_proj_transform_, ctx->sh_degree, cam.camera_center_,
            false, false, false, 0.0f);

        GaussianRasterizer rasterizer(raster_settings);
        torch::Tensor means2D = torch::empty({0}, ctx->means3D.options());
        torch::Tensor colors_precomp;
        torch::Tensor cov3D_precomp;

        torch::cuda::synchronize();
        auto t0 = std::chrono::steady_clock::now();
        auto res = rasterizer.forward(
            ctx->means3D, means2D, ctx->opacities, ctx->dc, ctx->shs,
            colors_precomp, ctx->scales, ctx->rotations, cov3D_precomp);
        torch::cuda::synchronize();
        auto t1 = std::chrono::steady_clock::now();

        if (out_gpu_ms) {
            *out_gpu_ms = static_cast<float>(
                std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        if (out_rgb_chw) {
            auto rgb_cpu = std::get<0>(res).to(torch::kCPU).contiguous();
            std::memcpy(out_rgb_chw, rgb_cpu.data_ptr<float>(),
                        static_cast<size_t>(3) * H * W * sizeof(float));
        }
        if (out_depth_hw) {
            auto dep_cpu = std::get<2>(res).squeeze(0).to(torch::kCPU).contiguous();
            std::memcpy(out_depth_hw, dep_cpu.data_ptr<float>(),
                        static_cast<size_t>(H) * W * sizeof(float));
        }
        if (out_T_hw) {
            auto T_cpu = std::get<3>(res).squeeze(0).to(torch::kCPU).contiguous();
            std::memcpy(out_T_hw, T_cpu.data_ptr<float>(),
                        static_cast<size_t>(H) * W * sizeof(float));
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "[GS3DViewer] Exception in render_rgb_depth_T: " << e.what() << std::endl;
        return -3;
    }
}

// Fast LZF decompression for PCL binary_compressed .pcd files
int64_t gs3d_lzf_decompress(const uint8_t* in_data, int64_t in_len, uint8_t* out_data, int64_t out_len) {
    int64_t ip = 0, op = 0;
    while (ip < in_len) {
        uint32_t ctrl = in_data[ip++];
        if (ctrl < (1u << 5)) {
            ++ctrl;
            if (op + ctrl > out_len || ip + ctrl > in_len) return -1;
            std::memcpy(out_data + op, in_data + ip, ctrl);
            op += ctrl;
            ip += ctrl;
        } else {
            uint32_t len = ctrl >> 5;
            int64_t ref = op - ((ctrl & 0x1f) << 8) - 1;
            if (ip >= in_len) return -1;
            if (len == 7) {
                len += in_data[ip++];
                if (ip >= in_len) return -1;
            }
            ref -= in_data[ip++];
            if (ref < 0) return -1;
            len += 2;
            if (op + len > out_len) return -1;
            for (uint32_t k = 0; k < len; ++k) {
                out_data[op++] = out_data[ref++];
            }
        }
    }
    return op;
}

}  // extern "C"

// -----------------------------------------------------------------------------
// Native PyTorch Operator Bindings (Zero-Copy CUDA Forward + Backward w/ final_T)
// -----------------------------------------------------------------------------
namespace {

std::vector<torch::Tensor> torch_load_ply_raw(const std::string& ply_path) {
    std::ifstream ss(ply_path, std::ios::binary);
    TORCH_CHECK(ss.is_open(), "Failed to open PLY: ", ply_path);
    tinyply::PlyFile file;
    file.parse_header(ss);

    std::shared_ptr<tinyply::PlyData> p_xyz, p_dc, p_rest, p_op, p_sc, p_rot;
    TORCH_CHECK(readFloatProp(file, "vertex", {"x", "y", "z"}, p_xyz), "Missing xyz");
    TORCH_CHECK(readFloatProp(file, "vertex", {"f_dc_0", "f_dc_1", "f_dc_2"}, p_dc), "Missing f_dc");
    std::vector<std::string> rest_names;
    rest_names.reserve(45);
    for (int i = 0; i < 45; ++i) rest_names.push_back("f_rest_" + std::to_string(i));
    bool has_rest = readFloatProp(file, "vertex", rest_names, p_rest);
    TORCH_CHECK(readFloatProp(file, "vertex", {"opacity"}, p_op), "Missing opacity");
    TORCH_CHECK(readFloatProp(file, "vertex", {"scale_0", "scale_1", "scale_2"}, p_sc), "Missing scale");
    TORCH_CHECK(readFloatProp(file, "vertex", {"rot_0", "rot_1", "rot_2", "rot_3"}, p_rot), "Missing rot");
    file.read(ss);

    const int64_t N = static_cast<int64_t>(p_xyz->count);
    auto cpu_f32 = torch::TensorOptions().dtype(torch::kFloat32).device(torch::kCPU);
    auto xyz = torch::from_blob(p_xyz->buffer.get(), {N, 3}, cpu_f32).clone();
    auto dc = torch::from_blob(p_dc->buffer.get(), {N, 3}, cpu_f32)
                  .clone().view({N, 3, 1}).transpose(1, 2).contiguous();
    torch::Tensor rest;
    if (has_rest && p_rest->buffer.size_bytes() == static_cast<size_t>(N) * 45 * sizeof(float)) {
        rest = torch::from_blob(p_rest->buffer.get(), {N, 45}, cpu_f32)
                   .clone().view({N, 3, 15}).transpose(1, 2).contiguous();
    } else {
        rest = torch::zeros({N, 15, 3}, cpu_f32);
    }
    auto op = torch::from_blob(p_op->buffer.get(), {N, 1}, cpu_f32).clone();
    auto sc = torch::from_blob(p_sc->buffer.get(), {N, 3}, cpu_f32).clone();
    auto rot = torch::from_blob(p_rot->buffer.get(), {N, 4}, cpu_f32).clone();
    return {xyz, dc, rest, op, sc, rot};
}

int64_t torch_save_ply_raw(const std::string& ply_path,
                           const torch::Tensor& xyz_in,
                           const torch::Tensor& dc_in,
                           const torch::Tensor& shs_in,
                           const torch::Tensor& op_in,
                           const torch::Tensor& sc_in,
                           const torch::Tensor& rot_in) {
    torch::NoGradGuard no_grad;
    auto xyz = xyz_in.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    auto f_dc = dc_in.detach().to(torch::kCPU, torch::kFloat32).transpose(1, 2).flatten(1).contiguous();
    auto f_rest = shs_in.detach().to(torch::kCPU, torch::kFloat32).transpose(1, 2).flatten(1).contiguous();
    auto op = op_in.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    auto sc = sc_in.detach().to(torch::kCPU, torch::kFloat32).contiguous();
    auto rot = rot_in.detach().to(torch::kCPU, torch::kFloat32).contiguous();

    std::filebuf fb;
    fb.open(ply_path, std::ios::out | std::ios::binary);
    TORCH_CHECK(fb.is_open(), "Failed to open output PLY: ", ply_path);
    std::ostream out(&fb);
    tinyply::PlyFile pf;
    pf.add_properties_to_element("vertex", {"x", "y", "z"}, tinyply::Type::FLOAT32, xyz.size(0),
                                 reinterpret_cast<uint8_t*>(xyz.data_ptr<float>()), tinyply::Type::INVALID, 0);
    std::vector<std::string> dc_names = {"f_dc_0", "f_dc_1", "f_dc_2"};
    pf.add_properties_to_element("vertex", dc_names, tinyply::Type::FLOAT32, f_dc.size(0),
                                 reinterpret_cast<uint8_t*>(f_dc.data_ptr<float>()), tinyply::Type::INVALID, 0);
    std::vector<std::string> rest_names(f_rest.size(1));
    for (int64_t i = 0; i < f_rest.size(1); ++i) rest_names[i] = "f_rest_" + std::to_string(i);
    pf.add_properties_to_element("vertex", rest_names, tinyply::Type::FLOAT32, f_rest.size(0),
                                 reinterpret_cast<uint8_t*>(f_rest.data_ptr<float>()), tinyply::Type::INVALID, 0);
    pf.add_properties_to_element("vertex", {"opacity"}, tinyply::Type::FLOAT32, op.size(0),
                                 reinterpret_cast<uint8_t*>(op.data_ptr<float>()), tinyply::Type::INVALID, 0);
    pf.add_properties_to_element("vertex", {"scale_0", "scale_1", "scale_2"}, tinyply::Type::FLOAT32, sc.size(0),
                                 reinterpret_cast<uint8_t*>(sc.data_ptr<float>()), tinyply::Type::INVALID, 0);
    pf.add_properties_to_element("vertex", {"rot_0", "rot_1", "rot_2", "rot_3"}, tinyply::Type::FLOAT32, rot.size(0),
                                 reinterpret_cast<uint8_t*>(rot.data_ptr<float>()), tinyply::Type::INVALID, 0);
    pf.write(out, true);
    fb.close();
    return xyz.size(0);
}

static Camera buildCameraFromTensors(const torch::Tensor& R_wc_t, const torch::Tensor& t_wc_t,
                                     int64_t W, int64_t H, double fx, double fy, double cx, double cy) {
    Camera cam;
    cam.setIntrinsic(static_cast<int>(W), static_cast<int>(H), fx, fy, cx, cy);
    auto R_cpu = R_wc_t.to(torch::kCPU, torch::kFloat64).contiguous();
    auto t_cpu = t_wc_t.to(torch::kCPU, torch::kFloat64).contiguous();
    const double* Rp = R_cpu.data_ptr<double>();
    const double* tp = t_cpu.data_ptr<double>();
    Eigen::Matrix3d R_wc;
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) R_wc(r, c) = Rp[r * 3 + c];
    Eigen::Vector3d t_wc(tp[0], tp[1], tp[2]);
    cam.setPose(R_wc, t_wc);
    return cam;
}

std::vector<torch::Tensor> torch_rasterize_forward(
    const torch::Tensor& means3D,
    const torch::Tensor& opacities,
    const torch::Tensor& dc,
    const torch::Tensor& shs,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& R_wc,
    const torch::Tensor& t_wc,
    int64_t W, int64_t H,
    double fx, double fy, double cx, double cy,
    int64_t sh_degree,
    double scale_modifier,
    bool save_for_backward) {
    Camera cam = buildCameraFromTensors(R_wc, t_wc, W, H, fx, fy, cx, cy);
    float tanfovx = std::tan(cam.FoVx_ * 0.5f);
    float tanfovy = std::tan(cam.FoVy_ * 0.5f);
    auto bg = torch::zeros({3}, means3D.options());
    auto empty_f = torch::empty({0}, means3D.options());

    auto res = RasterizeGaussiansCUDA(
        bg, means3D.contiguous(), empty_f, opacities.contiguous(), scales.contiguous(), rotations.contiguous(),
        static_cast<float>(scale_modifier), empty_f,
        cam.world_view_transform_, cam.full_proj_transform_,
        tanfovx, tanfovy, static_cast<int>(H), static_cast<int>(W),
        cam.limx_neg_, cam.limx_pos_, cam.limy_neg_, cam.limy_pos_,
        dc.contiguous(), shs.contiguous(), static_cast<int>(sh_degree),
        cam.camera_center_, false, false, false, save_for_backward);

    auto meta = torch::tensor({static_cast<int64_t>(std::get<0>(res)), static_cast<int64_t>(std::get<1>(res))},
                              torch::TensorOptions().dtype(torch::kInt64).device(torch::kCPU));
    return {
        std::get<2>(res),  // color [3, H, W]
        std::get<4>(res),  // depth [1, H, W]
        std::get<3>(res),  // final_T [1, H, W]
        std::get<5>(res),  // radii [N]
        meta,
        std::get<6>(res),  // geomBuffer
        std::get<7>(res),  // binningBuffer
        std::get<8>(res),  // imgBuffer
        std::get<9>(res),  // sampleBuffer
    };
}

std::vector<torch::Tensor> torch_rasterize_backward(
    const torch::Tensor& means3D,
    const torch::Tensor& dc,
    const torch::Tensor& shs,
    const torch::Tensor& scales,
    const torch::Tensor& rotations,
    const torch::Tensor& R_wc,
    const torch::Tensor& t_wc,
    int64_t W, int64_t H,
    double fx, double fy, double cx, double cy,
    int64_t sh_degree,
    double scale_modifier,
    const torch::Tensor& radii,
    const torch::Tensor& meta,
    const torch::Tensor& geomBuffer,
    const torch::Tensor& binningBuffer,
    const torch::Tensor& imgBuffer,
    const torch::Tensor& sampleBuffer,
    const torch::Tensor& dL_dcolor,
    const torch::Tensor& dL_ddepth,
    const torch::Tensor& dL_dfinal_T,
    const torch::Tensor& final_T) {
    Camera cam = buildCameraFromTensors(R_wc, t_wc, W, H, fx, fy, cx, cy);
    float tanfovx = std::tan(cam.FoVx_ * 0.5f);
    float tanfovy = std::tan(cam.FoVy_ * 0.5f);
    auto bg = torch::zeros({3}, means3D.options());
    auto empty_f = torch::empty({0}, means3D.options());
    int num_rendered = static_cast<int>(meta[0].item<int64_t>());
    int num_buckets = static_cast<int>(meta[1].item<int64_t>());

    torch::Tensor dL_dT_term;
    if (dL_dfinal_T.defined() && dL_dfinal_T.numel() > 0) {
        dL_dT_term = (dL_dfinal_T.contiguous() * final_T.contiguous()).contiguous();
    }

    auto bres = RasterizeGaussiansBackwardCUDA(
        bg, means3D.contiguous(), radii.contiguous(), empty_f,
        scales.contiguous(), rotations.contiguous(), static_cast<float>(scale_modifier), empty_f,
        cam.world_view_transform_, cam.full_proj_transform_,
        tanfovx, tanfovy,
        cam.limx_neg_, cam.limx_pos_, cam.limy_neg_, cam.limy_pos_,
        dL_dcolor.contiguous(), dL_ddepth.contiguous(),
        dc.contiguous(), shs.contiguous(), static_cast<int>(sh_degree),
        cam.camera_center_,
        geomBuffer, num_rendered, binningBuffer, imgBuffer, num_buckets, sampleBuffer,
        0.0f, false, dL_dT_term);

    return {
        std::get<3>(bres),  // dL_dmeans3D
        std::get<0>(bres),  // dL_dmeans2D
        std::get<2>(bres),  // dL_dopacities
        std::get<5>(bres),  // dL_ddc
        std::get<6>(bres),  // dL_dshs
        std::get<7>(bres),  // dL_dscales
        std::get<8>(bres),  // dL_drotations
    };
}

}  // namespace

TORCH_LIBRARY(lightning_gs3d, m) {
    m.def("load_ply_raw", &torch_load_ply_raw);
    m.def("save_ply_raw", &torch_save_ply_raw);
    m.def("rasterize_forward", &torch_rasterize_forward);
    m.def("rasterize_backward", &torch_rasterize_backward);
}
