//
// Created for Lightning-LM 3DGS integration
//

#ifndef LIGHTNING_GS3D_GS_MAPPING_H
#define LIGHTNING_GS3D_GS_MAPPING_H

#include <memory>
#include <string>
#include <vector>

#include "common/image_frame.h"
#include "common/keyframe.h"

namespace lightning::gs3d {

/**
 * 3D Gaussian Splatting 建图模块对外纯 C++ 接口（PImpl 封装）
 * - 不暴露 LibTorch / CUDA / TensorRT 头文件，保持 lightning-lm 主干编译隔离；
 * - 接口风格与 core/g2p5 保持一致：支持 online 异步队列消费与 offline 同步确定性运行，
 *   并支持响应 LoopClosing 回环回调对锚定高斯球与相机位姿做刚体更新。
 */
class GSMapping {
   public:
    struct Options {
        bool online_mode_ = false;  // true: 独立 GPU 异步线程消费；false: 离线同步执行
    };

    GSMapping();
    explicit GSMapping(Options options);
    ~GSMapping();

    /// 从 YAML 配置文件读取 gs3d 参数并初始化模型与（可选）深度补全引擎
    bool Init(const std::string& yaml_path);

    /// 推入一帧时空同步后的 GSFrame
    void PushFrame(const GSFrame::Ptr& frame);

    /// 响应 LoopClosing 回环更新：对锚定在已更新关键帧上的相机与高斯球施加刚体修正
    void OnLoopClosed(const std::vector<Keyframe::Ptr>& all_keyframes);

    /// 离线模式（建图完成后触发）：基于全局点云构建 0.5m NDT 锚点并紧耦合生成 3DGS
    void BuildOfflineFromNDT(const CloudPtr& global_cloud, const std::vector<Keyframe::Ptr>& all_keyframes,
                             const std::string& save_path);

    /// 是否配置为建图后离线 NDT 紧耦合重建模式
    bool IsOfflineNDTMode() const;

    /// 保存 3DGS 地图（point_cloud.ply）及（可选）渲染质量评测结果
    void SaveMap(const std::string& save_path);

    /// 排空队列并退出
    void Quit();

   private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace lightning::gs3d

#endif  // LIGHTNING_GS3D_GS_MAPPING_H
