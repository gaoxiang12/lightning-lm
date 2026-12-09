//
// Created for Lightning-LM 3DGS integration
//

#include "core/gs3d/gs_mapping.h"

#include <torch/script.h>
#include <glog/logging.h>
#include <yaml-cpp/yaml.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <unordered_map>

#include "core/gs3d/gaussian.h"
#include "core/gs3d/gs_params.h"
#include "core/gs3d/loss_utils.h"
#include "core/gs3d/ndt_anchor.h"
#include "core/gs3d/tensor_utils.h"
#include "core/system/async_message_process.h"

namespace lightning::gs3d {

struct GSMapping::Impl {
    explicit Impl(GSMapping::Options opt) : options_(opt) {}

    bool Init(const std::string& yaml_path) {
        YAML::Node root = YAML::LoadFile(yaml_path);
        if (!params_.LoadFromYaml(root)) {
            LOG(ERROR) << "Failed to load gs3d parameters from " << yaml_path;
            return false;
        }

        torch::jit::setGraphExecutorOptimize(false);
        gaussians_ = std::make_shared<GaussianModel>(params_);
        dataset_ = std::make_shared<Dataset>(params_);

        if (options_.online_mode_) {
            frame_proc_.SetName("gs3d_mapping");
            frame_proc_.SetMaxSize(100);
            frame_proc_.SetProcFunc([this](const GSFrame::Ptr& f) { ProcessFrameSync(f); });
            frame_proc_.Start();
        }

        offline_ndt_active_ = (!options_.online_mode_ && params_.offline_ndt_mode);
        initialized_ = true;
        LOG(INFO) << "GSMapping initialized (online=" << options_.online_mode_
                  << ", offline_ndt_mode=" << offline_ndt_active_
                  << ", stage1_only=" << params_.stage1_only
                  << ", depth_completion=" << dataset_->depth_completion_ << ", res=" << params_.width << "x"
                  << params_.height << ")";
        return true;
    }

    bool IsOfflineNDTMode() const { return offline_ndt_active_; }

    void PushFrame(const GSFrame::Ptr& frame) {
        if (!initialized_ || !frame) return;
        if (offline_ndt_active_) {
            // 建图期间仅轻量缓存去畸变图像、稀疏深度与关键帧相对位姿，等建图结束统一做离线 NDT 紧耦合重建
            std::lock_guard<std::mutex> lock(gs_mutex_);
            auto slim = std::make_shared<GSFrame>();
            slim->timestamp_ = frame->timestamp_;
            slim->anchor_kf_id_ = frame->anchor_kf_id_;
            slim->has_anchor_kf_ = frame->has_anchor_kf_;
            slim->T_w_kf_init_ = frame->T_w_kf_init_;
            slim->T_kf_cam_ = frame->T_kf_cam_;
            slim->T_w_cam_ = frame->T_w_cam_;
            slim->cam_twist_ = frame->cam_twist_;
            slim->image_bgr_ = frame->image_bgr_;
            slim->sparse_depth_ = frame->sparse_depth_;
            cached_frames_.push_back(std::move(slim));
            return;
        }
        if (options_.online_mode_) {
            frame_proc_.AddMessage(frame);
        } else {
            ProcessFrameSync(frame);
        }
    }

    void ProcessFrameSync(const GSFrame::Ptr& frame) {
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (frame->has_anchor_kf_ && kf_applied_poses_.find(frame->anchor_kf_id_) == kf_applied_poses_.end()) {
            kf_applied_poses_[frame->anchor_kf_id_] = frame->T_w_kf_init_;
        }

        auto t0 = std::chrono::steady_clock::now();
        dataset_->addFrame(frame);
        torch::cuda::synchronize();
        auto t1 = std::chrono::steady_clock::now();

        if (!dataset_->is_keyframe_current_) {
            return;
        }
        total_adding_time_ += std::chrono::duration<double>(t1 - t0).count();

        if (!gaussians_->is_init_) {
            if (dataset_->pointcloud_.empty()) {
                LOG(WARNING) << "GSMapping: skipping init frame with 0 points";
                return;
            }
            gaussians_->is_init_ = true;
            gaussians_->initialize(dataset_);
            gaussians_->trainingSetup();
        } else {
            auto te0 = std::chrono::steady_clock::now();
            extend(dataset_, gaussians_);
            torch::cuda::synchronize();
            auto te1 = std::chrono::steady_clock::now();
            total_extending_time_ += std::chrono::duration<double>(te1 - te0).count();
        }

        auto tm0 = std::chrono::steady_clock::now();
        double updated_num = optimize(dataset_, gaussians_);
        torch::cuda::synchronize();
        auto tm1 = std::chrono::steady_clock::now();
        total_mapping_time_ += std::chrono::duration<double>(tm1 - tm0).count();

        LOG(INFO) << "[GS3D] Frame " << (dataset_->all_frame_num_ - 1) << ", total GS="
                  << (static_cast<double>(gaussians_->xyz_.size(0)) / 10000.0) << "w, update="
                  << (updated_num / 10000.0) << "w/iter";
    }

    void OnLoopClosed(const std::vector<Keyframe::Ptr>& all_keyframes) {
        if (!initialized_ || offline_ndt_active_) return;
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (!gaussians_->is_init_) return;

        std::unordered_map<unsigned long, SE3> kf_deltas;
        std::unordered_map<unsigned long, SE3> kf_opt_map;
        for (const auto& kf : all_keyframes) {
            if (!kf) continue;
            unsigned long id = kf->GetID();
            SE3 T_opt = kf->GetOptPose();
            kf_opt_map[id] = T_opt;

            auto it = kf_applied_poses_.find(id);
            if (it == kf_applied_poses_.end()) {
                kf_applied_poses_[id] = T_opt;
                continue;
            }
            SE3 delta = T_opt * it->second.inverse();
            double dt = delta.translation().norm();
            double dr = delta.so3().log().norm();
            if (dt > 0.01 || dr > 0.002) {
                kf_deltas[id] = delta;
                it->second = T_opt;
            }
        }

        if (kf_deltas.empty()) return;

        // 1. 刚体更新所有受影响的关键帧锚定高斯球
        gaussians_->applyLoopClosureRigidTransform(kf_deltas);

        // 2. 同步更新训练与测试相机位姿
        auto update_cams = [&](std::vector<std::shared_ptr<Camera>>& cams) {
            for (auto& cam : cams) {
                if (!cam->has_anchor_kf_) continue;
                auto it = kf_opt_map.find(cam->anchor_kf_id_);
                if (it == kf_opt_map.end()) continue;
                SE3 T_kf_cam(cam->R_kf_cam_, cam->t_kf_cam_);
                SE3 T_w_cam_new = it->second * T_kf_cam;
                cam->setPose(T_w_cam_new.rotationMatrix(), T_w_cam_new.translation());
            }
        };
        update_cams(dataset_->train_cameras_);
        update_cams(dataset_->test_cameras_);

        LOG(INFO) << "[GS3D] Loop closure applied to " << kf_deltas.size() << " anchor keyframes.";
    }

    void BuildOfflineFromNDT(const CloudPtr& global_cloud, const std::vector<Keyframe::Ptr>& all_keyframes,
                             const std::string& save_path) {
        if (!initialized_) return;
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (!global_cloud || global_cloud->empty() || cached_frames_.empty()) {
            LOG(WARNING) << "[GS3D-NDT] Skip offline build: cloud_pts="
                         << (global_cloud ? global_cloud->size() : 0)
                         << ", cached_frames=" << cached_frames_.size();
            return;
        }

        auto t_total0 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] Starting offline NDT-Anchored 3DGS reconstruction: global_pts="
                  << global_cloud->size() << ", cached_frames=" << cached_frames_.size()
                  << ", keyframes=" << all_keyframes.size();

        // 1. 使用回环收敛后的最终关键帧位姿，计算全部相机在激光 SLAM 世界系下的精确位姿
        std::unordered_map<unsigned long, SE3> kf_opt_map;
        kf_opt_map.reserve(all_keyframes.size());
        for (const auto& kf : all_keyframes) {
            if (kf) kf_opt_map[kf->GetID()] = kf->GetOptPose();
        }

        std::vector<OfflineView> views;
        views.reserve(cached_frames_.size());
        std::vector<int> train_view_indices;

        const int k_stride = std::max(1, params_.select_every_k_frame);
        for (size_t i = 0; i < cached_frames_.size(); ++i) {
            const auto& f = cached_frames_[i];
            if (!f || f->image_bgr_.empty()) continue;

            OfflineView v;
            v.frame_idx = static_cast<int>(i);
            v.is_train = ((static_cast<int>(i) + 1) % k_stride == 0);
            v.timestamp = f->timestamp_;
            v.width = f->image_bgr_.cols;
            v.height = f->image_bgr_.rows;
            v.fx = params_.fx;
            v.fy = params_.fy;
            v.cx = params_.cx;
            v.cy = params_.cy;

            SE3 T_w_cam = f->T_w_cam_;
            if (f->has_anchor_kf_) {
                auto it = kf_opt_map.find(f->anchor_kf_id_);
                if (it != kf_opt_map.end()) {
                    T_w_cam = it->second * f->T_kf_cam_;
                }
            }
            v.R_wc = T_w_cam.rotationMatrix();
            v.t_wc = T_w_cam.translation();
            v.cam_twist = f->cam_twist_;
            v.image_bgr = f->image_bgr_;
            v.sparse_depth = f->sparse_depth_;

            std::stringstream ss;
            ss << (v.is_train ? "train_" : "test_") << std::setw(4) << std::setfill('0') << i << ".jpg";
            v.image_name = ss.str();

            if (v.is_train) {
                train_view_indices.push_back(static_cast<int>(views.size()));
            }
            views.push_back(std::move(v));
        }
        // 释放缓存指针（cv::Mat 数据已移交 views）
        cached_frames_.clear();

        if (train_view_indices.empty()) {
            LOG(WARNING) << "[GS3D-NDT] No training views selected.";
            return;
        }

        // 导出全部相机位姿与内参（cameras.json），便于后续离线贴图/混合渲染/可视化复用已有建图结果
        {
            std::filesystem::create_directories(save_path);
            std::ofstream ofs(save_path + "/cameras.json");
            if (ofs.is_open()) {
                ofs << std::setprecision(10) << "[\n";
                for (size_t vi = 0; vi < views.size(); ++vi) {
                    const auto& v = views[vi];
                    ofs << "  {\"frame_idx\":" << v.frame_idx
                        << ",\"image_name\":\"" << v.image_name << "\""
                        << ",\"is_train\":" << (v.is_train ? "true" : "false")
                        << ",\"timestamp\":" << v.timestamp
                        << ",\"width\":" << v.width << ",\"height\":" << v.height
                        << ",\"fx\":" << v.fx << ",\"fy\":" << v.fy
                        << ",\"cx\":" << v.cx << ",\"cy\":" << v.cy
                        << ",\"R_wc\":[";
                    for (int r = 0; r < 3; ++r) {
                        for (int c = 0; c < 3; ++c) {
                            ofs << v.R_wc(r, c) << ((r == 2 && c == 2) ? "" : ",");
                        }
                    }
                    ofs << "],\"t_wc\":[" << v.t_wc(0) << "," << v.t_wc(1) << "," << v.t_wc(2) << "]"
                        << ",\"cam_twist\":[";
                    for (int k = 0; k < 6; ++k) {
                        ofs << v.cam_twist(k) << (k == 5 ? "" : ",");
                    }
                    ofs << "]}" << (vi + 1 < views.size() ? ",\n" : "\n");
                }
                ofs << "]\n";
                LOG(INFO) << "[GS3D-NDT] Exported " << views.size() << " camera poses to " << save_path << "/cameras.json";
            }
        }

        // 均匀抽取阶段一可视化帧索引
        std::vector<int> vis_view_indices;
        if (params_.save_stage1_vis && params_.stage1_vis_num_frames > 0) {
            int num_vis = std::min<int>(params_.stage1_vis_num_frames, static_cast<int>(train_view_indices.size()));
            for (int k = 0; k < num_vis; ++k) {
                size_t idx = (num_vis == 1)
                                 ? 0
                                 : static_cast<size_t>(k * (train_view_indices.size() - 1) / (num_vis - 1));
                vis_view_indices.push_back(train_view_indices[idx]);
            }
        }
        std::unordered_map<int, bool> is_vis_view;
        for (int vi : vis_view_indices) is_vis_view[vi] = true;

        // 2. 构建 0.5m NDT 锚点并渲染 Planar 硬遮挡深度图 + 融合深度图 + 分类可视化
        NDTAnchorOptions ndt_opt;
        ndt_opt.voxel_size = params_.ndt_voxel_size;
        ndt_opt.max_normal_bound = params_.ndt_max_normal_bound;
        ndt_opt.occ_depth_tol = params_.ndt_occ_depth_tol;
        ndt_opt.max_depth = params_.ndt_max_depth;
        ndt_opt.planar_coarse_stride = params_.ndt_planar_coarse_stride;
        ndt_opt.planar_fine_stride = params_.ndt_planar_fine_stride;
        ndt_opt.grad_threshold = params_.ndt_grad_threshold;
        ndt_opt.max_gaussians_per_planar = params_.ndt_max_gs_per_planar;
        ndt_opt.max_pts_per_volumetric = params_.ndt_max_pts_per_volumetric;
        ndt_opt.completion_patch_size = params_.patch_size;
        ndt_opt.completion_max_depth = params_.ndt_completion_max_depth;

        NDTAnchorMap ndt_map(ndt_opt);
        auto t_ndt0 = std::chrono::steady_clock::now();
        ndt_map.BuildFromGlobalCloud(global_cloud);
        ndt_map.RenderViewsOcclusionAndDepth(views, vis_view_indices);
        auto t_ndt1 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] NDT build + occlusion rendering done in "
                  << std::chrono::duration<double>(t_ndt1 - t_ndt0).count() << "s (" << train_view_indices.size()
                  << " train views)";

        // 3. 方案 A 深度补全主流程：
        //    - 若配置了 promptda_engine_path：对全部训练帧运行 PromptDA-Large + 帧级鲁棒米制对齐（12.9ms/帧）
        //      作为稠密锐利深度监督与盲区补全来源；可视化帧额外对比 NDT-Fused Prompt 与 SPNet。
        //    - 否则回退使用原有 SPNet 深度补全。
        const bool has_promptda =
            !params_.promptda_engine_path.empty() && std::filesystem::exists(params_.promptda_engine_path);
        if (has_promptda) {
            try {
                auto t_pda0 = std::chrono::steady_clock::now();
                DepthCompleter promptda_completer(params_.promptda_engine_path, params_.width, params_.height);
                int pda_cnt = 0;
                for (int vi : train_view_indices) {
                    auto& view = views[vi];
                    cv::Mat image_rgb;
                    cv::cvtColor(view.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
                    image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

                    if (params_.ndt_use_map_depth) {
                        const cv::Mat& pda_input = !view.map_depth.empty() ? view.map_depth : view.sparse_depth;
                        if (!pda_input.empty()) {
                            view.promptda_map = promptda_completer.complete(image_rgb, pda_input);
                            pda_cnt++;
                        }
                        if (is_vis_view[vi] && !view.sparse_depth.empty()) {
                            view.promptda_sparse = promptda_completer.complete(image_rgb, view.sparse_depth);
                            pda_cnt++;
                        }
                    } else {
                        if (!view.sparse_depth.empty()) {
                            view.promptda_sparse = promptda_completer.complete(image_rgb, view.sparse_depth);
                            pda_cnt++;
                        }
                    }
                    if (is_vis_view[vi] && !view.fused_depth.empty()) {
                        view.promptda_fused = promptda_completer.complete(image_rgb, view.fused_depth);
                        pda_cnt++;
                    }
                }
                auto t_pda1 = std::chrono::steady_clock::now();
                double dt = std::chrono::duration<double>(t_pda1 - t_pda0).count();
                LOG(INFO) << "[GS3D-NDT] Plan-A PromptDA-Large + Robust Alignment done (" << pda_cnt
                          << " inferences in " << dt << "s, " << (dt * 1000.0 / std::max(1, pda_cnt))
                          << " ms/inference)";
            } catch (const std::exception& e) {
                LOG(WARNING) << "[GS3D-NDT] Failed to run PromptDA-Large: " << e.what();
            }
        }

        if (dataset_->depth_completion_ && dataset_->depth_completer_) {
            auto t_dc0 = std::chrono::steady_clock::now();
            // 若已启用 PromptDA 主流程，SPNet 仅在可视化帧上跑对比；否则对全部训练帧运行
            const auto& spnet_targets = has_promptda ? vis_view_indices : train_view_indices;
            for (int vi : spnet_targets) {
                auto& view = views[vi];
                cv::Mat image_rgb;
                cv::cvtColor(view.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
                image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

                if (!view.sparse_depth.empty()) {
                    view.completed_sparse = dataset_->depth_completer_->complete(image_rgb, view.sparse_depth);
                }
                if (is_vis_view[vi] && !view.fused_depth.empty()) {
                    view.completed_fused = dataset_->depth_completer_->complete(image_rgb, view.fused_depth);
                }
            }
            auto t_dc1 = std::chrono::steady_clock::now();
            LOG(INFO) << "[GS3D-NDT] SPNet depth completion (" << spnet_targets.size() << " views) done in "
                      << std::chrono::duration<double>(t_dc1 - t_dc0).count() << "s";
        }

        // 4. 分级生成初始子高斯（Planar 射线求交 + Linear/Volumetric 点云 + 盲区 Free 补全）
        auto t_sp0 = std::chrono::steady_clock::now();
        auto init_gs = ndt_map.SpawnInitialGaussians(views, params_.ndt_add_completion_free_gs);
        auto t_sp1 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] Hierarchical spawning done in "
                  << std::chrono::duration<double>(t_sp1 - t_sp0).count() << "s";

        if (init_gs.empty()) {
            LOG(WARNING) << "[GS3D-NDT] 0 initial Gaussians spawned, aborting.";
            return;
        }

        // 5. 构建 Dataset 训练/测试相机列表（方案 A：优先用鲁棒对齐后的 PromptDA 锐利深度作为深度监督）
        dataset_->train_cameras_.clear();
        dataset_->test_cameras_.clear();
        std::unordered_map<int, std::shared_ptr<Camera>> view_idx_to_cam;
        for (size_t i = 0; i < views.size(); ++i) {
            const auto& v = views[i];
            if (!v.is_train && params_.stage1_only) continue;

            cv::Mat image_rgb;
            cv::cvtColor(v.image_bgr, image_rgb, cv::COLOR_BGR2RGB);
            image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);

            auto cam = std::make_shared<Camera>();
            cam->original_image_ = tensor_utils::cvMat2TorchTensor_Float32(image_rgb, torch::kCPU, v.is_train);
            cv::Mat sup_depth = !v.promptda_map.empty()
                                    ? v.promptda_map
                                    : (!v.promptda_sparse.empty()
                                           ? v.promptda_sparse
                                           : (!v.planar_depth.empty() ? v.planar_depth : v.sparse_depth));
            cam->original_depth_ = tensor_utils::cvMat2TorchTensor_Float32(sup_depth, torch::kCPU, v.is_train);
            cam->image_name_ = v.image_name;
            cam->timestamp_ = v.timestamp;
            cam->setIntrinsic(v.width, v.height, v.fx, v.fy, v.cx, v.cy);
            cam->setPose(v.R_wc, v.t_wc);
            cam->cam_twist_6d_ = v.cam_twist;

            if (v.is_train) {
                dataset_->train_cameras_.push_back(cam);
                view_idx_to_cam[static_cast<int>(i)] = cam;
            } else {
                dataset_->test_cameras_.push_back(cam);
            }
        }

        // 6. 紧耦合初始化 GaussianModel
        gaussians_->initializeFromNDT(ndt_map, init_gs);
        gaussians_->is_init_ = true;
        gaussians_->trainingSetup();

        // 7. 导出阶段一可视化结果，并保留抽样帧的 Iter-0 渲染供阶段二训练前后对比
        struct VisSnapshot {
            int frame_idx = 0;
            std::string image_name;
            cv::Mat gt_bgr;
            cv::Mat iter0_bgr;
            cv::Mat aligned_depth;
            cv::Mat map_depth_gt;
            std::shared_ptr<Camera> cam;
        };
        std::vector<VisSnapshot> stage2_snapshots;

        std::filesystem::create_directories(save_path);
        if (params_.save_stage1_vis && !vis_view_indices.empty()) {
            std::string vis_dir = save_path + "/stage1_vis";
            std::filesystem::create_directories(vis_dir);
            torch::NoGradGuard no_grad;
            torch::Tensor bg = gaussians_->white_background_ ? torch::ones({3}, torch::kFloat32).cuda()
                                                             : torch::zeros({3}, torch::kFloat32).cuda();

            for (int vi : vis_view_indices) {
                const auto& v = views[vi];
                std::stringstream ss;
                ss << "frame_" << std::setw(4) << std::setfill('0') << v.frame_idx;
                std::string prefix = vis_dir + "/" + ss.str();

                NDTAnchorMap::SaveStage1DepthAndNDTVis(v, prefix + "_depth_ndt.jpg", params_.ndt_completion_max_depth);
                if (!v.promptda_map.empty() || !v.promptda_sparse.empty()) {
                    NDTAnchorMap::SaveStage1MapVsWindowDepthVis(v, prefix + "_map_vs_window_depth.jpg",
                                                                params_.ndt_completion_max_depth);
                }
                if (!v.promptda_sparse.empty() || !v.promptda_fused.empty()) {
                    NDTAnchorMap::SaveStage1SPNetVsPromptDAVis(v, prefix + "_spnet_vs_promptda.jpg",
                                                               params_.ndt_completion_max_depth);
                }

                cv::Mat iter0_bgr, iter0_depth;
                auto cam_it = view_idx_to_cam.find(vi);
                if (cam_it != view_idx_to_cam.end()) {
                    auto render_pkg = render(cam_it->second, gaussians_, bg, false);
                    auto r_img = std::get<0>(render_pkg).clamp(0, 1);
                    auto r_dep = std::get<1>(render_pkg);
                    int H = r_img.size(1), W = r_img.size(2);

                    torch::Tensor rgb_u8 =
                        r_img.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
                    cv::Mat rgb_mat(H, W, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
                    cv::cvtColor(rgb_mat, iter0_bgr, cv::COLOR_RGB2BGR);

                    torch::Tensor dep_cpu = r_dep.to(torch::kCPU).contiguous();
                    iter0_depth = cv::Mat(H, W, CV_32FC1, dep_cpu.data_ptr<float>()).clone();

                    VisSnapshot snap;
                    snap.frame_idx = v.frame_idx;
                    snap.image_name = v.image_name;
                    snap.gt_bgr = v.image_bgr.clone();
                    snap.iter0_bgr = iter0_bgr.clone();
                    snap.aligned_depth = !v.promptda_map.empty()
                                             ? v.promptda_map.clone()
                                             : (!v.promptda_sparse.empty() ? v.promptda_sparse.clone()
                                                                           : v.planar_depth.clone());
                    snap.map_depth_gt = v.map_depth.clone();
                    snap.cam = cam_it->second;
                    stage2_snapshots.push_back(std::move(snap));
                }

                NDTAnchorMap::SaveStage1InitAndRenderVis(v, init_gs, iter0_bgr, iter0_depth,
                                                         prefix + "_init_render.jpg", params_.ndt_completion_max_depth);
            }
            LOG(INFO) << "[GS3D-NDT] Saved " << vis_view_indices.size() << " Stage-1 visualization pairs to "
                      << vis_dir;
        }

        if (params_.stage1_only) {
            gaussians_->saveMap(save_path);
            auto t_total1 = std::chrono::steady_clock::now();
            LOG(INFO) << "[GS3D-NDT] Stage-1 only mode finished in "
                      << std::chrono::duration<double>(t_total1 - t_total0).count()
                      << "s. Check " << save_path << "/stage1_vis/ before enabling full training.";
            return;
        }

        // 释放离线预处理中间帧缓存（cv::Mat 图像与深度图已转存至 Dataset Camera），降低 Stage-2 内存峰值
        views.clear();
        views.shrink_to_fit();
        init_gs.clear();
        init_gs.shrink_to_fit();

        // 8. 离线全局多轮训练（Stage 2）
        auto t_opt0 = std::chrono::steady_clock::now();
        optimizeOfflineNDT(dataset_, gaussians_, params_.offline_total_iters, save_path);
        torch::cuda::synchronize();
        auto t_opt1 = std::chrono::steady_clock::now();
        LOG(INFO) << "[GS3D-NDT] Offline optimization finished in "
                  << std::chrono::duration<double>(t_opt1 - t_opt0).count() << "s";

        torch::NoGradGuard no_grad;

        // 9. 导出阶段二训练前后 6 宫格对比图（GT / Iter-0 / Final RGB / PromptDA Aligned Depth / Final Depth / Error）
        if (!stage2_snapshots.empty()) {
            std::string vis2_dir = save_path + "/stage2_vis";
            std::filesystem::create_directories(vis2_dir);
            torch::Tensor bg = gaussians_->white_background_ ? torch::ones({3}, torch::kFloat32).cuda()
                                                             : torch::zeros({3}, torch::kFloat32).cuda();

            auto draw_title = [](cv::Mat& img, const std::string& t1, const std::string& t2) {
                int bar_h = t2.empty() ? 28 : 48;
                cv::Mat roi = img(cv::Rect(0, 0, img.cols, std::min(bar_h, img.rows)));
                cv::Mat ov(roi.size(), roi.type(), cv::Scalar(20, 20, 20));
                cv::addWeighted(ov, 0.72, roi, 0.28, 0.0, roi);
                cv::putText(img, t1, cv::Point(10, 20), cv::FONT_HERSHEY_SIMPLEX, 0.56, cv::Scalar(255, 255, 255), 1,
                            cv::LINE_AA);
                if (!t2.empty()) {
                    cv::putText(img, t2, cv::Point(10, 40), cv::FONT_HERSHEY_SIMPLEX, 0.45, cv::Scalar(190, 235, 255),
                                1, cv::LINE_AA);
                }
            };

            double total_dep_abs = 0.0, total_dep_sq = 0.0;
            int64_t total_dep_cnt = 0;
            for (const auto& snap : stage2_snapshots) {
                auto render_pkg = render(snap.cam, gaussians_, bg, gaussians_->apply_exposure_, false, 1.0f,
                                         torch::Tensor(), snap.cam->exposure_3x4_);
                auto r_img = std::get<0>(render_pkg).clamp(0, 1);
                auto r_dep = std::get<1>(render_pkg);
                auto gt_gpu = snap.cam->original_image_.cuda().clamp(0, 1);
                double psnr_val = loss_utils::psnr(r_img, gt_gpu).mean().item<double>();
                double ssim_val = loss_utils::ssim(r_img, gt_gpu).item<double>();

                int H = r_img.size(1), W = r_img.size(2);
                torch::Tensor rgb_u8 =
                    r_img.to(torch::kCPU).permute({1, 2, 0}).contiguous().mul(255).clamp(0, 255).to(torch::kU8);
                cv::Mat rgb_mat(H, W, CV_8UC3, rgb_u8.data_ptr<uint8_t>());
                cv::Mat final_bgr;
                cv::cvtColor(rgb_mat, final_bgr, cv::COLOR_RGB2BGR);

                torch::Tensor dep_cpu = r_dep.to(torch::kCPU).contiguous();
                cv::Mat final_depth(H, W, CV_32FC1, dep_cpu.data_ptr<float>());

                // Compute 3D geometric accuracy of final rendered 3DGS depth vs real 5cm LiDAR map_depth
                std::string dep_metric_str = "Tightly-coupled NDT-Anchored geometry";
                float max_d = static_cast<float>(params_.ndt_completion_max_depth);
                if (!snap.map_depth_gt.empty() && snap.map_depth_gt.rows == H && snap.map_depth_gt.cols == W) {
                    double s_abs = 0.0, s_sq = 0.0;
                    int cnt = 0;
                    for (int y = 0; y < H; ++y) {
                        const float* pptr = final_depth.ptr<float>(y);
                        const float* gptr = snap.map_depth_gt.ptr<float>(y);
                        for (int x = 0; x < W; ++x) {
                            float g = gptr[x];
                            float p = pptr[x];
                            if (g > 0.3f && g < max_d && p > 0.1f && std::isfinite(p)) {
                                double e = std::abs(static_cast<double>(p) - static_cast<double>(g));
                                s_abs += e;
                                s_sq += e * e;
                                cnt++;
                            }
                        }
                    }
                    if (cnt > 0) {
                        total_dep_abs += s_abs;
                        total_dep_sq += s_sq;
                        total_dep_cnt += cnt;
                        std::ostringstream doss;
                        doss << std::fixed << std::setprecision(3) << "vs 5cm LiDAR: MAE=" << (s_abs / cnt)
                             << "m | RMSE=" << std::sqrt(s_sq / cnt) << "m";
                        dep_metric_str = doss.str();
                    }
                }

                cv::Mat abs_diff_bgr, abs_gray, err_heat;
                cv::absdiff(final_bgr, snap.gt_bgr, abs_diff_bgr);
                cv::cvtColor(abs_diff_bgr, abs_gray, cv::COLOR_BGR2GRAY);
                abs_gray.convertTo(abs_gray, CV_8UC1, 4.0);
                cv::applyColorMap(abs_gray, err_heat, cv::COLORMAP_INFERNO);

                cv::Mat p1 = snap.gt_bgr.clone();
                draw_title(p1, "1. Ground Truth RGB (" + snap.image_name + ")",
                           std::to_string(W) + "x" + std::to_string(H));
                cv::Mat p2 = snap.iter0_bgr.clone();
                draw_title(p2, "2. Iter-0 NDT-Anchored Init", "Before optimization");

                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2) << "PSNR=" << psnr_val << " dB | SSIM="
                    << std::setprecision(3) << ssim_val;
                cv::Mat p3 = final_bgr.clone();
                draw_title(p3, "3. Final Trained Render (" + std::to_string(params_.offline_total_iters) + " iters)",
                           oss.str());

                cv::Mat p4 = NDTAnchorMap::ColorizeDepth(snap.aligned_depth, max_d);
                draw_title(p4, "4. PromptDA-Large Aligned Depth",
                           std::string(params_.ndt_use_map_depth ? "5cm Map Prompt" : "Old Window Prompt") + " (0-" +
                               std::to_string(int(max_d)) + "m)");
                cv::Mat p5 = NDTAnchorMap::ColorizeDepth(final_depth, max_d);
                draw_title(p5, "5. Final 3DGS Rendered Depth", dep_metric_str);
                cv::Mat p6 = err_heat;
                draw_title(p6, "6. Abs RGB Error (x4 amplified)", "Dark = accurate, bright = residual");

                cv::Mat r1, r2, grid;
                cv::hconcat(std::vector<cv::Mat>{p1, p2, p3}, r1);
                cv::hconcat(std::vector<cv::Mat>{p4, p5, p6}, r2);
                cv::vconcat(r1, r2, grid);

                std::stringstream ss;
                ss << vis2_dir << "/frame_" << std::setw(4) << std::setfill('0') << snap.frame_idx
                   << "_final_compare.jpg";
                cv::imwrite(ss.str(), grid);
            }
            if (total_dep_cnt > 0) {
                LOG(INFO) << "[GS3D-NDT] Final 3DGS Rendered Depth vs 5cm LiDAR (" << stage2_snapshots.size()
                          << " views, " << total_dep_cnt << " pts) | MAE=" << std::fixed << std::setprecision(3)
                          << (total_dep_abs / total_dep_cnt) << " m | RMSE=" << std::sqrt(total_dep_sq / total_dep_cnt)
                          << " m";
            }
            LOG(INFO) << "[GS3D-NDT] Saved " << stage2_snapshots.size() << " Stage-2 comparison sheets to " << vis2_dir;
        }

        if (params_.evaluate_on_save) {
            evaluateVisualQuality(dataset_, gaussians_, save_path, params_.lpips_path, params_.save_render_images);
        }
        gaussians_->saveMap(save_path);
        LOG(INFO) << "[GS3D-NDT] Saved final NDT-Anchored 3DGS map to " << save_path << "/point_cloud.ply";
    }

    void SaveMap(const std::string& save_path) {
        if (!initialized_) return;
        if (options_.online_mode_) {
            frame_proc_.Quit();
        }
        std::lock_guard<std::mutex> lock(gs_mutex_);
        if (!gaussians_ || !gaussians_->is_init_) {
            LOG(WARNING) << "[GS3D] Map not initialized, skip SaveMap.";
            return;
        }

        LOG(INFO) << "[GS3D] Runtime Statistics: TotalMapping=" << total_mapping_time_
                  << "s, Adding=" << total_adding_time_ << "s, Extending=" << total_extending_time_ << "s";

        torch::NoGradGuard no_grad;
        if (params_.evaluate_on_save) {
            evaluateVisualQuality(dataset_, gaussians_, save_path, params_.lpips_path, params_.save_render_images);
        } else {
            std::filesystem::create_directories(save_path);
        }
        gaussians_->saveMap(save_path);
        LOG(INFO) << "[GS3D] Saved 3DGS map to " << save_path << "/point_cloud.ply";
    }

    void Quit() {
        if (options_.online_mode_) {
            frame_proc_.Quit();
        }
    }

    GSMapping::Options options_;
    GSParams params_;
    bool initialized_ = false;
    bool offline_ndt_active_ = false;

    std::mutex gs_mutex_;
    std::shared_ptr<GaussianModel> gaussians_;
    std::shared_ptr<Dataset> dataset_;
    std::unordered_map<unsigned long, SE3> kf_applied_poses_;
    std::vector<GSFrame::Ptr> cached_frames_;

    sys::AsyncMessageProcess<GSFrame::Ptr> frame_proc_;

    double total_mapping_time_ = 0.0;
    double total_adding_time_ = 0.0;
    double total_extending_time_ = 0.0;
};

GSMapping::GSMapping() : impl_(std::make_unique<Impl>(Options{})) {}
GSMapping::GSMapping(Options options) : impl_(std::make_unique<Impl>(options)) {}
GSMapping::~GSMapping() = default;

bool GSMapping::Init(const std::string& yaml_path) { return impl_->Init(yaml_path); }
void GSMapping::PushFrame(const GSFrame::Ptr& frame) { impl_->PushFrame(frame); }
void GSMapping::OnLoopClosed(const std::vector<Keyframe::Ptr>& all_keyframes) { impl_->OnLoopClosed(all_keyframes); }
void GSMapping::BuildOfflineFromNDT(const CloudPtr& global_cloud, const std::vector<Keyframe::Ptr>& all_keyframes,
                                    const std::string& save_path) {
    impl_->BuildOfflineFromNDT(global_cloud, all_keyframes, save_path);
}
bool GSMapping::IsOfflineNDTMode() const { return impl_->IsOfflineNDTMode(); }
void GSMapping::SaveMap(const std::string& save_path) { impl_->SaveMap(save_path); }
void GSMapping::Quit() { impl_->Quit(); }

}  // namespace lightning::gs3d
