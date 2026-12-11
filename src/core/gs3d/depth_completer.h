/*
 * Gaussian-LIC2 / Lightning-LM: Depth Completion TensorRT Wrapper
 * Supports both SPNet (rgb, depth, mask -> pred) and PromptDA (rgb, prompt_depth -> pred).
 */

#pragma once

#include <memory>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
#include "NvInfer.h"
#include "cuda_runtime_api.h"

class DepthCompleter {
   public:
    DepthCompleter(const std::string& enginePath, int inputWidth, int inputHeight);
    ~DepthCompleter();

    /// rgbImage: CV_32FC3 RGB in [0, 1]; depthImage: CV_32FC1 metric depth in meters (0 = invalid)
    /// Optional skyMask: CV_8UC1 (>0 = sky) prevents near-range LiDAR Voronoi bleed into sky regions.
    cv::Mat complete(const cv::Mat& rgbImage, const cv::Mat& depthImage, const cv::Mat& skyMask = cv::Mat());

    bool isPromptDA() const { return mIsPromptDA; }

    /// Build a hole-free low-resolution metric prompt depth map for PromptDA (min-pooling + bounded Voronoi + sky far-fill)
    static cv::Mat buildDensePromptDepth(const cv::Mat& depthImage, int promptH, int promptW,
                                         const cv::Mat& skyMask = cv::Mat());

    /// Edge-preserving robust metric alignment (IRLS Huber affine + low-freq residual correction)
    static cv::Mat alignMetricDepthRobust(const cv::Mat& predDepth, const cv::Mat& sparseDepth);

    DepthCompleter(const DepthCompleter&) = delete;
    DepthCompleter& operator=(const DepthCompleter&) = delete;

   private:
    struct InferDeleter {
        template <typename T>
        void operator()(T* obj) const;
    };

    class Logger : public nvinfer1::ILogger {
        void log(nvinfer1::ILogger::Severity severity, const char* msg) noexcept override;
    };

    void initEngine(const std::string& enginePath);
    std::vector<char> readFile(const std::string& filename);
    void allocateBuffers();
    size_t volume(const nvinfer1::Dims& dims);
    void prepareInputsSPNet(const cv::Mat& rgbImage, const cv::Mat& depthImage);
    void prepareInputsPromptDA(const cv::Mat& rgbImage, const cv::Mat& depthImage, const cv::Mat& skyMask = cv::Mat());
    cv::Mat processOutput();

    Logger mLogger;
    std::unique_ptr<nvinfer1::IRuntime, InferDeleter> mRuntime;
    std::unique_ptr<nvinfer1::ICudaEngine, InferDeleter> mEngine;
    std::unique_ptr<nvinfer1::IExecutionContext, InferDeleter> mContext;
    std::vector<void*> mDeviceBuffers;
    std::vector<float*> mHostBuffers;
    std::vector<size_t> mBufferElemCounts;
    int mInputWidth, mInputHeight;
    int mRgbW = 0, mRgbH = 0;
    int mPromptW = 0, mPromptH = 0;
    bool mIsPromptDA = false;
#if NV_TENSORRT_MAJOR >= 10
    cudaStream_t mStream{nullptr};
    int mRgbIdx{-1}, mDepthIdx{-1}, mMaskIdx{-1}, mPromptDepthIdx{-1}, mOutIdx{-1};
#endif
};
