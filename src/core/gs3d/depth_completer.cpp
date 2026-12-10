/*
 * Gaussian-LIC2 / Lightning-LM: Depth Completion TensorRT Wrapper
 * Supports both SPNet (rgb, depth, mask -> pred) and PromptDA (rgb, prompt_depth -> pred).
 */

#include "depth_completer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include "cuda_runtime_api.h"

void DepthCompleter::Logger::log(nvinfer1::ILogger::Severity severity, const char* msg) noexcept {
    if (severity <= nvinfer1::ILogger::Severity::kWARNING) {
        std::cout << "[TensorRT] " << msg << std::endl;
    }
}

template <typename T>
void DepthCompleter::InferDeleter::operator()(T* obj) const {
    if (obj) delete obj;
}

DepthCompleter::DepthCompleter(const std::string& enginePath, int inputWidth, int inputHeight)
    : mInputWidth(inputWidth), mInputHeight(inputHeight), mRgbW(inputWidth), mRgbH(inputHeight) {
    try {
        initEngine(enginePath);
    } catch (...) {
        mContext.reset();
        mEngine.reset();
        mRuntime.reset();
        for (auto& buf : mDeviceBuffers) {
            if (buf) cudaFree(buf);
        }
        for (auto& hbuf : mHostBuffers) {
            if (hbuf) cudaFreeHost(hbuf);
        }
#if NV_TENSORRT_MAJOR >= 10
        if (mStream) cudaStreamDestroy(mStream);
#endif
        throw;
    }
}

DepthCompleter::~DepthCompleter() {
    mContext.reset();
    mEngine.reset();
    mRuntime.reset();

    for (auto& buf : mDeviceBuffers) {
        if (buf) cudaFree(buf);
    }
    for (auto& hbuf : mHostBuffers) {
        if (hbuf) cudaFreeHost(hbuf);
    }
#if NV_TENSORRT_MAJOR >= 10
    if (mStream) cudaStreamDestroy(mStream);
#endif
}

cv::Mat DepthCompleter::buildDensePromptDepth(const cv::Mat& depthImage, int promptH, int promptW,
                                              const cv::Mat& skyMask) {
    cv::Mat low(promptH, promptW, CV_32FC1, cv::Scalar(0.0f));
    if (depthImage.empty() || promptH <= 0 || promptW <= 0) {
        low.setTo(10.0f);
        return low;
    }

    cv::Mat depth_f32 = (depthImage.type() == CV_32FC1) ? depthImage : cv::Mat();
    if (depth_f32.empty()) {
        depthImage.convertTo(depth_f32, CV_32FC1);
    }

    const int H = depth_f32.rows;
    const int W = depth_f32.cols;
    int valid_cells = 0;

    // 1. Min-pooling valid metric depths into low-resolution grid (preserves foreground occlusion boundaries)
    for (int y = 0; y < H; ++y) {
        const float* src = depth_f32.ptr<float>(y);
        const int py = std::min(promptH - 1, (y * promptH) / H);
        float* dst = low.ptr<float>(py);
        for (int x = 0; x < W; ++x) {
            const float d = src[x];
            if (d > 0.05f && std::isfinite(d)) {
                const int px = std::min(promptW - 1, (x * promptW) / W);
                if (dst[px] <= 0.0f) {
                    dst[px] = d;
                    valid_cells++;
                } else if (d < dst[px]) {
                    dst[px] = d;
                }
            }
        }
    }

    if (valid_cells == 0) {
        low.setTo(10.0f);
        return low;
    }

    // Downsample optional skyMask to prompt resolution (majority vote in cell)
    cv::Mat low_sky(promptH, promptW, CV_8UC1, cv::Scalar(0));
    if (!skyMask.empty() && skyMask.rows == H && skyMask.cols == W) {
        cv::Mat sky_f32;
        cv::resize(skyMask, sky_f32, cv::Size(promptW, promptH), 0.0, 0.0, cv::INTER_AREA);
        for (int py = 0; py < promptH; ++py) {
            const uint8_t* sp = sky_f32.ptr<uint8_t>(py);
            uint8_t* dp = low_sky.ptr<uint8_t>(py);
            const float* lp = low.ptr<float>(py);
            for (int px = 0; px < promptW; ++px) {
                if (sp[px] >= 128 && lp[px] <= 0.0f) {
                    dp[px] = 255;
                }
            }
        }
    }

    // Compute robust valid LiDAR depth range & smoothed skyline (median across columns to ignore narrow poles)
    std::vector<float> seed_vals;
    seed_vals.reserve(static_cast<size_t>(valid_cells));
    std::vector<int> col_top_y(promptW, promptH);
    for (int py = 0; py < promptH; ++py) {
        const float* lptr = low.ptr<float>(py);
        for (int px = 0; px < promptW; ++px) {
            if (lptr[px] > 0.05f && std::isfinite(lptr[px])) {
                seed_vals.push_back(lptr[px]);
                if (py < col_top_y[px]) col_top_y[px] = py;
            }
        }
    }
    float d_lo_valid = 0.5f;
    float d_hi_valid = 35.0f;
    if (seed_vals.size() > 16) {
        size_t i_lo = seed_vals.size() / 100;
        size_t i_hi = seed_vals.size() - 1 - std::max<size_t>(1, seed_vals.size() / 50);  // 98th percentile
        std::nth_element(seed_vals.begin(), seed_vals.begin() + i_lo, seed_vals.end());
        d_lo_valid = seed_vals[i_lo];
        std::nth_element(seed_vals.begin(), seed_vals.begin() + i_hi, seed_vals.end());
        d_hi_valid = std::max(d_lo_valid + 1.0f, seed_vals[i_hi]);
    }
    // Far-background fill value for sky/above-skyline voids: keeps PromptDA's internal [min,max] dynamic range intact
    // while preventing 4m lamp-post Voronoi bleed into the sky!
    const float d_far = std::clamp(d_hi_valid * 1.25f, 35.0f, 65.0f);

    std::vector<int> col_top_y_smooth(promptW, promptH);
    const int med_half = std::max(3, promptW / 18);
    std::vector<int> win_buf;
    win_buf.reserve(static_cast<size_t>(2 * med_half + 1));
    for (int px = 0; px < promptW; ++px) {
        win_buf.clear();
        int x0 = std::max(0, px - med_half);
        int x1 = std::min(promptW - 1, px + med_half);
        for (int x = x0; x <= x1; ++x) win_buf.push_back(col_top_y[x]);
        std::nth_element(win_buf.begin(), win_buf.begin() + win_buf.size() / 2, win_buf.end());
        col_top_y_smooth[px] = win_buf[win_buf.size() / 2];
    }

    if (valid_cells == promptH * promptW) {
        return low;
    }

    // 2. Bounded Voronoi nearest-neighbor fill via OpenCV distanceTransform(DIST_LABEL_PIXEL)
    //    Sky cells and far-from-LiDAR cells above the smoothed skyline are assigned d_far instead of nearby pole depth.
    cv::Mat zero_mask(promptH, promptW, CV_8UC1);
    std::vector<float> seed_depths;
    seed_depths.reserve(static_cast<size_t>(valid_cells) + 1);
    seed_depths.push_back(0.0f);  // labels from distanceTransform are 1-based

    for (int py = 0; py < promptH; ++py) {
        const float* lptr = low.ptr<float>(py);
        uint8_t* mptr = zero_mask.ptr<uint8_t>(py);
        for (int px = 0; px < promptW; ++px) {
            if (lptr[px] > 0.0f) {
                mptr[px] = 0;  // seed pixel (distance = 0)
                seed_depths.push_back(lptr[px]);
            } else {
                mptr[px] = 255;  // hole to fill
            }
        }
    }

    cv::Mat dist, labels;
    cv::distanceTransform(zero_mask, dist, labels, cv::DIST_L2, cv::DIST_MASK_PRECISE, cv::DIST_LABEL_PIXEL);

    const float r_max_above = std::max(5.0f, 0.06f * static_cast<float>(std::min(promptH, promptW)));
    const int max_label = static_cast<int>(seed_depths.size()) - 1;
    for (int py = 0; py < promptH; ++py) {
        float* lptr = low.ptr<float>(py);
        const float* dist_ptr = dist.ptr<float>(py);
        const int32_t* lbl_ptr = labels.ptr<int32_t>(py);
        const uint8_t* sky_ptr = low_sky.ptr<uint8_t>(py);
        for (int px = 0; px < promptW; ++px) {
            if (lptr[px] <= 0.0f) {
                if (sky_ptr[px] > 0 || (py < col_top_y_smooth[px] && dist_ptr[px] > r_max_above)) {
                    lptr[px] = d_far;
                } else {
                    int lbl = lbl_ptr[px];
                    if (lbl >= 1 && lbl <= max_label) {
                        lptr[px] = seed_depths[lbl];
                    } else {
                        lptr[px] = d_far;
                    }
                }
            }
        }
    }

    // Light 3x3 median filter + outlier clamping (preserve d_far cleanly on explicit sky cells)
    cv::Mat clean;
    cv::medianBlur(low, clean, 3);
    for (int py = 0; py < promptH; ++py) {
        float* cptr = clean.ptr<float>(py);
        const uint8_t* sky_ptr = low_sky.ptr<uint8_t>(py);
        for (int px = 0; px < promptW; ++px) {
            if (sky_ptr[px] > 0) {
                cptr[px] = d_far;
            }
        }
    }
    const float d_hi_clamp = std::max(d_far, d_hi_valid);
    cv::threshold(clean, clean, d_hi_clamp, d_hi_clamp, cv::THRESH_TRUNC);
    clean = cv::max(clean, d_lo_valid);
    return clean;
}

cv::Mat DepthCompleter::alignMetricDepthRobust(const cv::Mat& predDepth, const cv::Mat& sparseDepth) {
    if (predDepth.empty() || sparseDepth.empty()) return predDepth.clone();
    CV_Assert(predDepth.size() == sparseDepth.size());

    const int H = predDepth.rows;
    const int W = predDepth.cols;

    // 1. Exclude sharp depth discontinuity pixels on predDepth so LiDAR-camera parallax edge points never bias alignment
    cv::Mat gx, gy, gmag;
    cv::Sobel(predDepth, gx, CV_32F, 1, 0, 3);
    cv::Sobel(predDepth, gy, CV_32F, 0, 1, 3);
    cv::magnitude(gx, gy, gmag);

    struct Sample {
        int x, y;
        double p, g;
    };
    std::vector<Sample> samples;
    samples.reserve(20000);
    for (int y = 1; y < H - 1; ++y) {
        const float* pptr = predDepth.ptr<float>(y);
        const float* sptr = sparseDepth.ptr<float>(y);
        const float* eptr = gmag.ptr<float>(y);
        for (int x = 1; x < W - 1; ++x) {
            float g = sptr[x];
            float p = pptr[x];
            if (g > 0.3f && g < 60.0f && p > 0.1f && std::isfinite(p) && eptr[x] < 0.45f) {
                samples.push_back({x, y, static_cast<double>(p), static_cast<double>(g)});
            }
        }
    }
    if (samples.size() < 50) return predDepth.clone();

    // 2. IRLS (Huber) global affine fit: g ≈ a * p + b
    double a = 1.0, b = 0.0;
    const double huber_delta = 0.15;
    for (int iter = 0; iter < 5; ++iter) {
        double sw = 0.0, sp = 0.0, sg = 0.0, spp = 0.0, spg = 0.0;
        for (const auto& s : samples) {
            double r = std::abs(a * s.p + b - s.g);
            double w = (r <= huber_delta) ? 1.0 : (huber_delta / r);
            sw += w;
            sp += w * s.p;
            sg += w * s.g;
            spp += w * s.p * s.p;
            spg += w * s.p * s.g;
        }
        double det = sw * spp - sp * sp;
        if (det > 1e-8) {
            double a_new = (sw * spg - sp * sg) / det;
            double b_new = (spp * sg - sp * spg) / det;
            if (std::isfinite(a_new) && std::isfinite(b_new)) {
                a = std::clamp(a_new, 0.70, 1.40);
                b = std::clamp(b_new, -3.0, 3.0);
            }
        }
    }

    cv::Mat aligned = predDepth * static_cast<float>(a) + static_cast<float>(b);
    aligned = cv::max(aligned, 0.1f);

    // 3. Smooth low-frequency residual field (8x10 coarse grid) to correct mild outdoor sigmoid nonlinearity
    //    without touching any high-frequency object boundaries
    const int GH = 8;
    const int GW = 10;
    std::vector<std::vector<float>> cell_res(GH * GW);
    for (const auto& s : samples) {
        float r = static_cast<float>(s.g - (a * s.p + b));
        if (std::abs(r) > 1.5f) continue;
        int gy_idx = std::clamp(s.y * GH / H, 0, GH - 1);
        int gx_idx = std::clamp(s.x * GW / W, 0, GW - 1);
        cell_res[gy_idx * GW + gx_idx].push_back(r);
    }

    cv::Mat coarse_res(GH, GW, CV_32FC1, cv::Scalar(0.0f));
    cv::Mat coarse_valid(GH, GW, CV_8UC1, cv::Scalar(0));
    for (int gy_i = 0; gy_i < GH; ++gy_i) {
        for (int gx_i = 0; gx_i < GW; ++gx_i) {
            auto& v = cell_res[gy_i * GW + gx_i];
            if (v.size() >= 8) {
                std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
                coarse_res.at<float>(gy_i, gx_i) = std::clamp(v[v.size() / 2], -1.0f, 1.0f);
                coarse_valid.at<uint8_t>(gy_i, gx_i) = 1;
            }
        }
    }
    for (int pass = 0; pass < 4; ++pass) {
        cv::Mat next_res = coarse_res.clone();
        cv::Mat next_val = coarse_valid.clone();
        for (int gy_i = 0; gy_i < GH; ++gy_i) {
            for (int gx_i = 0; gx_i < GW; ++gx_i) {
                if (coarse_valid.at<uint8_t>(gy_i, gx_i)) continue;
                float sum = 0.0f;
                int cnt = 0;
                for (int dy = -1; dy <= 1; ++dy) {
                    for (int dx = -1; dx <= 1; ++dx) {
                        int ny = gy_i + dy, nx = gx_i + dx;
                        if (ny >= 0 && ny < GH && nx >= 0 && nx < GW && coarse_valid.at<uint8_t>(ny, nx)) {
                            sum += coarse_res.at<float>(ny, nx);
                            cnt++;
                        }
                    }
                }
                if (cnt > 0) {
                    next_res.at<float>(gy_i, gx_i) = sum / cnt;
                    next_val.at<uint8_t>(gy_i, gx_i) = 1;
                }
            }
        }
        coarse_res = next_res;
        coarse_valid = next_val;
    }

    cv::Mat smooth_coarse, full_res;
    cv::GaussianBlur(coarse_res, smooth_coarse, cv::Size(3, 3), 0.8);
    cv::resize(smooth_coarse, full_res, cv::Size(W, H), 0, 0, cv::INTER_CUBIC);
    aligned = cv::max(aligned + full_res, 0.1f);
    return aligned;
}

cv::Mat DepthCompleter::complete(const cv::Mat& rgbImage, const cv::Mat& depthImage, const cv::Mat& skyMask) {
    if (mIsPromptDA) {
        prepareInputsPromptDA(rgbImage, depthImage, skyMask);
    } else {
        prepareInputsSPNet(rgbImage, depthImage);
    }

#if NV_TENSORRT_MAJOR >= 10
    if (!mContext->enqueueV3(mStream)) {
        throw std::runtime_error("Failed to execute inference");
    }
#else
    if (!mContext->executeV2(mDeviceBuffers.data())) {
        throw std::runtime_error("Failed to execute inference");
    }
#endif

    cv::Mat out = processOutput();
    if (mIsPromptDA) {
        out = alignMetricDepthRobust(out, depthImage);
    }
    return out;
}

void DepthCompleter::initEngine(const std::string& enginePath) {
    auto engineData = readFile(enginePath);
    mRuntime.reset(nvinfer1::createInferRuntime(mLogger));
    mEngine.reset(mRuntime->deserializeCudaEngine(engineData.data(), engineData.size()));
    if (!mEngine) throw std::runtime_error("Failed to deserialize engine");
    mContext.reset(mEngine->createExecutionContext());
    if (!mContext) throw std::runtime_error("Failed to create execution context");

    allocateBuffers();
}

std::vector<char> DepthCompleter::readFile(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Unable to open file: " + filename);

    size_t size = static_cast<size_t>(file.tellg());
    file.seekg(0, std::ios::beg);

    std::vector<char> buffer(size);
    if (!file.read(buffer.data(), size)) throw std::runtime_error("Failed to read file: " + filename);

    return buffer;
}

void DepthCompleter::allocateBuffers() {
#if NV_TENSORRT_MAJOR >= 10
    if (cudaStreamCreate(&mStream) != cudaSuccess) {
        throw std::runtime_error("CUDA stream creation failed");
    }
    const int numTensors = mEngine->getNbIOTensors();
    mDeviceBuffers.resize(numTensors, nullptr);
    mHostBuffers.resize(numTensors, nullptr);
    mBufferElemCounts.resize(numTensors, 0);

    for (int i = 0; i < numTensors; i++) {
        const char* name = mEngine->getIOTensorName(i);
        std::string nameStr(name);
        if (mEngine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT) {
            nvinfer1::Dims dims = mEngine->getTensorShape(name);
            bool is_dynamic = false;
            for (int d = 0; d < dims.nbDims; ++d) {
                if (dims.d[d] < 0) is_dynamic = true;
            }

            if (nameStr == "rgb") {
                mRgbIdx = i;
                if (!is_dynamic && dims.nbDims >= 4) {
                    mRgbH = static_cast<int>(dims.d[2]);
                    mRgbW = static_cast<int>(dims.d[3]);
                } else {
                    mRgbH = mInputHeight;
                    mRgbW = mInputWidth;
                }
            } else if (nameStr == "depth") {
                mDepthIdx = i;
            } else if (nameStr == "mask") {
                mMaskIdx = i;
            } else if (nameStr == "prompt_depth") {
                mPromptDepthIdx = i;
                mIsPromptDA = true;
                if (!is_dynamic && dims.nbDims >= 4) {
                    mPromptH = static_cast<int>(dims.d[2]);
                    mPromptW = static_cast<int>(dims.d[3]);
                } else {
                    mPromptH = std::max(1, mInputHeight / 4);
                    mPromptW = std::max(1, mInputWidth / 4);
                }
            }

            if (is_dynamic) {
                int channels = (dims.nbDims >= 2 && dims.d[1] > 0) ? static_cast<int>(dims.d[1])
                                                                   : ((nameStr == "rgb") ? 3 : 1);
                nvinfer1::Dims inputDims;
                inputDims.nbDims = 4;
                inputDims.d[0] = 1;
                inputDims.d[1] = channels;
                inputDims.d[2] = (nameStr == "prompt_depth") ? mPromptH : mRgbH;
                inputDims.d[3] = (nameStr == "prompt_depth") ? mPromptW : mRgbW;
                if (!mContext->setInputShape(name, inputDims)) {
                    throw std::runtime_error("Failed to set input shape for tensor: " + nameStr);
                }
            }
        } else {
            mOutIdx = i;
        }
    }

    if (mIsPromptDA) {
        if (mRgbIdx < 0 || mPromptDepthIdx < 0 || mOutIdx < 0) {
            throw std::runtime_error("Unexpected PromptDA TensorRT IO tensor names");
        }
    } else {
        if (mRgbIdx < 0 || mDepthIdx < 0 || mMaskIdx < 0 || mOutIdx < 0) {
            throw std::runtime_error("Unexpected SPNet TensorRT IO tensor names");
        }
    }

    for (int i = 0; i < numTensors; i++) {
        const char* name = mEngine->getIOTensorName(i);
        nvinfer1::Dims dims = mContext->getTensorShape(name);
        size_t elementCount = volume(dims);
        mBufferElemCounts[i] = elementCount;
        if (cudaMallocHost(reinterpret_cast<void**>(&mHostBuffers[i]), elementCount * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("CUDA pinned host memory allocation failed");
        }
        if (cudaMalloc(&mDeviceBuffers[i], elementCount * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("CUDA memory allocation failed");
        }
        if (!mContext->setTensorAddress(name, mDeviceBuffers[i])) {
            throw std::runtime_error("Failed to set tensor address");
        }
    }
#else
    const int numBindings = mEngine->getNbBindings();
    mDeviceBuffers.resize(numBindings, nullptr);
    mHostBuffers.resize(numBindings, nullptr);
    mBufferElemCounts.resize(numBindings, 0);

    for (int i = 0; i < numBindings; i++) {
        nvinfer1::Dims dims = mEngine->getBindingDimensions(i);
        size_t elementCount = volume(dims);
        mBufferElemCounts[i] = elementCount;
        if (cudaMallocHost(reinterpret_cast<void**>(&mHostBuffers[i]), elementCount * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("CUDA pinned host memory allocation failed");
        }
        if (cudaMalloc(&mDeviceBuffers[i], elementCount * sizeof(float)) != cudaSuccess) {
            throw std::runtime_error("CUDA memory allocation failed");
        }
    }
#endif
}

size_t DepthCompleter::volume(const nvinfer1::Dims& dims) {
    size_t v = 1;
    for (int i = 0; i < dims.nbDims; i++) v *= static_cast<size_t>(dims.d[i]);
    return v;
}

void DepthCompleter::prepareInputsSPNet(const cv::Mat& rgbImage, const cv::Mat& depthImage) {
#if NV_TENSORRT_MAJOR >= 10
    const int rgbIdx = mRgbIdx;
    const int depthIdx = mDepthIdx;
    const int maskIdx = mMaskIdx;
#else
    const int rgbIdx = 0;
    const int depthIdx = 1;
    const int maskIdx = 2;
#endif
    const size_t planePixels = static_cast<size_t>(mRgbH) * mRgbW;

    // Ensure RGB matches engine input (mRgbW, mRgbH) and CV_32FC3 so cv::split writes in-place into pinned buffer
    cv::Mat rgb_f32 = rgbImage;
    if (rgb_f32.type() != CV_32FC3) {
        rgb_f32.convertTo(rgb_f32, CV_32FC3);
    }
    if (rgb_f32.cols != mRgbW || rgb_f32.rows != mRgbH) {
        cv::resize(rgb_f32, rgb_f32, cv::Size(mRgbW, mRgbH), 0.0, 0.0, cv::INTER_LINEAR);
    }
    std::vector<cv::Mat> rgbChannels(3);
    for (int c = 0; c < 3; c++) {
        rgbChannels[c] = cv::Mat(mRgbH, mRgbW, CV_32FC1, mHostBuffers[rgbIdx] + c * planePixels);
    }
    cv::split(rgb_f32, rgbChannels);

    // Single-pass depth scaling (1/200) and binary validity mask directly into pinned host buffers
    cv::Mat depth_f32 = (depthImage.type() == CV_32FC1) ? depthImage : cv::Mat();
    if (depth_f32.empty()) {
        depthImage.convertTo(depth_f32, CV_32FC1);
    }
    if (depth_f32.cols != mRgbW || depth_f32.rows != mRgbH) {
        cv::resize(depth_f32, depth_f32, cv::Size(mRgbW, mRgbH), 0.0, 0.0, cv::INTER_NEAREST);
    }
    float* dst_depth = mHostBuffers[depthIdx];
    float* dst_mask = mHostBuffers[maskIdx];
    constexpr float kInv200 = 1.0f / 200.0f;
    for (int y = 0; y < mRgbH; ++y) {
        const float* src = depth_f32.ptr<float>(y);
        float* dd = dst_depth + static_cast<size_t>(y) * mRgbW;
        float* dm = dst_mask + static_cast<size_t>(y) * mRgbW;
        for (int x = 0; x < mRgbW; ++x) {
            const float d = src[x];
            dd[x] = d * kInv200;
            dm[x] = (d > 0.0f) ? 1.0f : 0.0f;
        }
    }

    // Copy to device (true async DMA from pinned host memory)
#if NV_TENSORRT_MAJOR >= 10
    for (int idx : {rgbIdx, depthIdx, maskIdx}) {
        if (cudaMemcpyAsync(mDeviceBuffers[idx], mHostBuffers[idx], mBufferElemCounts[idx] * sizeof(float),
                            cudaMemcpyHostToDevice, mStream) != cudaSuccess) {
            throw std::runtime_error("CUDA memcpy failed");
        }
    }
#else
    for (size_t i = 0; i < mDeviceBuffers.size() - 1; i++) {
        if (cudaMemcpy(mDeviceBuffers[i], mHostBuffers[i], mBufferElemCounts[i] * sizeof(float),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            throw std::runtime_error("CUDA memcpy failed");
        }
    }
#endif
}

void DepthCompleter::prepareInputsPromptDA(const cv::Mat& rgbImage, const cv::Mat& depthImage,
                                           const cv::Mat& skyMask) {
#if NV_TENSORRT_MAJOR >= 10
    cv::Mat rgb_resized = rgbImage;
    if (rgb_resized.type() != CV_32FC3) {
        rgb_resized.convertTo(rgb_resized, CV_32FC3);
    }
    if (rgb_resized.cols != mRgbW || rgb_resized.rows != mRgbH) {
        cv::resize(rgb_resized, rgb_resized, cv::Size(mRgbW, mRgbH), 0.0, 0.0, cv::INTER_LINEAR);
    }

    const size_t rgbPlane = static_cast<size_t>(mRgbH) * mRgbW;
    std::vector<cv::Mat> rgbChannels(3);
    for (int c = 0; c < 3; c++) {
        rgbChannels[c] = cv::Mat(mRgbH, mRgbW, CV_32FC1, mHostBuffers[mRgbIdx] + c * rgbPlane);
    }
    cv::split(rgb_resized, rgbChannels);

    cv::Mat dense_prompt = buildDensePromptDepth(depthImage, mPromptH, mPromptW, skyMask);
    if (!dense_prompt.isContinuous()) {
        dense_prompt = dense_prompt.clone();
    }
    std::memcpy(mHostBuffers[mPromptDepthIdx], dense_prompt.data,
                static_cast<size_t>(mPromptH) * mPromptW * sizeof(float));

    for (int idx : {mRgbIdx, mPromptDepthIdx}) {
        if (cudaMemcpyAsync(mDeviceBuffers[idx], mHostBuffers[idx], mBufferElemCounts[idx] * sizeof(float),
                            cudaMemcpyHostToDevice, mStream) != cudaSuccess) {
            throw std::runtime_error("CUDA memcpy failed (PromptDA)");
        }
    }
#else
    (void)rgbImage;
    (void)depthImage;
    throw std::runtime_error("PromptDA requires TensorRT >= 10");
#endif
}

cv::Mat DepthCompleter::processOutput() {
#if NV_TENSORRT_MAJOR >= 10
    if (cudaMemcpyAsync(mHostBuffers[mOutIdx], mDeviceBuffers[mOutIdx], mBufferElemCounts[mOutIdx] * sizeof(float),
                        cudaMemcpyDeviceToHost, mStream) != cudaSuccess ||
        cudaStreamSynchronize(mStream) != cudaSuccess) {
        throw std::runtime_error("CUDA memcpy failed");
    }

    if (mIsPromptDA) {
        cv::Mat raw(mRgbH, mRgbW, CV_32FC1, mHostBuffers[mOutIdx]);
        if (mRgbW != mInputWidth || mRgbH != mInputHeight) {
            cv::Mat resized;
            cv::resize(raw, resized, cv::Size(mInputWidth, mInputHeight), 0.0, 0.0, cv::INTER_LINEAR);
            return resized;
        }
        return raw.clone();
    }

    cv::Mat result(mRgbH, mRgbW, CV_32F, mHostBuffers[mOutIdx]);
    cv::Mat scaled = result * 200.0f;
    if (mRgbW != mInputWidth || mRgbH != mInputHeight) {
        cv::Mat resized;
        cv::resize(scaled, resized, cv::Size(mInputWidth, mInputHeight), 0.0, 0.0, cv::INTER_LINEAR);
        return resized;
    }
    return scaled;
#else
    if (cudaMemcpy(mHostBuffers.back(), mDeviceBuffers.back(), mBufferElemCounts.back() * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) {
        throw std::runtime_error("CUDA memcpy failed");
    }

    cv::Mat result(mInputHeight, mInputWidth, CV_32F, mHostBuffers.back());
    return result * 200.0f;
#endif
}
