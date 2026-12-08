// Lightweight C-ABI GPU renderer for interactive remote viewing of 3DGS PLY maps.
// Reuses the exact CUDA diff-gaussian-rasterization kernels from Gaussian-LIC.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <Eigen/Eigen>
#include <opencv2/imgproc.hpp>
#include <torch/torch.h>

#include "camera.h"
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
        bool no_color = (mode == 1);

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
            0.0f);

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

        auto rendered_image = std::get<0>(res);  // [3, H, W] RGB float [0,1]
        auto rendered_depth = std::get<2>(res);  // [1, H, W] float meters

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

        if (mode == 0) {
            renderRgbToBgr(out_bgr);
        } else if (mode == 1) {
            renderDepthToBgr(out_bgr);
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
