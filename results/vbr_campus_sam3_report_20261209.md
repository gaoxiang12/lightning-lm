# SAM 3 语义天空 + 行人剔除集成与实测报告（`VBR campus_train1_04`）

- **日期**：2026-12-09
- **设计文档**：`design/outdoor_campus_3dgs_psnr_depth_research.md`
- **新增 / 改动代码**：
  - SAM 3 离线批量分割 Worker：`scripts/sam3_mask_worker.py`
  - C++ 全链路集成：`src/core/gs3d/{gs_params.h,camera.h,ndt_anchor.h,ndt_anchor.cc,gs_mapping.cc,gaussian.h,gaussian.cpp,planar_atlas.cc}`
  - 室外园区配置：`config/{default_s3e_campus_gs.yaml,default_vbr_gs.yaml,default_uosm_campus_gs.yaml,default_a_plus_gs_v2.yaml}`
- **实测产物目录**：`results/vbr_campus_sam3/`（日志：`results/vbr_campus_sam3_run2.log`）

---

## 1. SAM 3 架构与差异化剔除逻辑

- **离线零冲突调用**：C++ `gs_mapping.cc` 在 Stage-1 自动调用独立进程 `scripts/sam3_mask_worker.py`（使用本机 `/data/gaoxiang/Code/starVLA/.venv-sam3/bin/python` 与离线权重 `/data/gaoxiang/Code/starVLA/playground/Pretrained/sam3`，`HF_HUB_OFFLINE=1`），批量共享 `model.get_vision_features()` 同时生成 `sky`（`"sky"`）和 `dynamic`（`"person"`，5 px 椭圆膨胀）掩码，退出即释放 100% 显存并将结果缓存至 `<save_path>/sam3_cache/`。
- **天空 vs 行人的核心差异化处理**：
  1. **天空（`sky_mask`）**：PromptDA 填远景 `d_far`；清除误投影进天空的漂浮激光深度；跳过 Free 补全与点云着色；Stage-2 屏蔽 RGB/深度梯度并施加 $\mathcal{L}_{\text{sky-empty}}$ 推动 `T_final -> 1`，实现**零天空球壳、天空干净透明**；
  2. **行人（`dynamic_mask`）**：清除行人像素激光深度防污染 PromptDA；跳过 Planar/Linear/Volumetric 着色与 `PlanarAtlas` 热启动（动态点云自动丢弃）；Stage-2 屏蔽行人 RGB/深度梯度但**不施加 `T_final -> 1`**，让行人背后的静态路面与建筑由其他视角无缝补全。

---

## 2. 实测验证结果

### 2.1 SAM 3 分割质量与耗时
- **`S3E_Square_2` 抽样核验**：天空分割置信度 `0.97–0.98`，边缘贴合玻璃幕墙、路灯与树冠；**100% 正确保留 `frame_2014` 中被强日照打白的远景纯白建筑女儿墙**（彻底解决 Phase 0 光度规则误判白墙的问题）。
- **`VBR campus_train1_04` 全量实测（482 帧 Train+Test）**：
  - 总耗时 **45.02 s**（含权重加载 3.99 s，稳态吞吐 **`93.4 ms/img`**，batch=8，BF16）；
  - 平均天空占比 `10.4%`，平均行人占比 `1.97%`（检出 **466 / 482 帧含行人**，近处步行双人与 35 m 外远处双人均准确框出）。

### 2.2 `VBR campus_train1_04` 3DGS 端到端对比（vs `data/vbr_campus_train1_04_gs/` 基线）

| 指标 | 基线（无 SAM 3，有行人拖影与天空浮尘） | **SAM 3 + Phase 0（无天空 + 去行人）** | 说明 |
| :--- | :---: | :---: | :--- |
| 最终高斯数 | 1,271,656 | **1,158,984（-8.9%）** | 更紧凑，Free 补全仅 15,274 个 |
| 训练期深度损失 `ema_depth` ↓ | 0.479（后期反弹） | **0.119（-75.2%）** | 全程稳定收敛不反弹 |
| 静态非天空前景 PSNR（Train / Novel） | —（含天空与行人拖影） | **25.80 dB / 22.14 dB** | 严格剔除天空与行人像素评测 |
| 道路行人鬼影（`frame_0409`） | 路中 2 名行人残影 + 浮空深度块 | **4 名行人 100% 消失，背后路面与车辆清晰补全** | 见 `results/vbr_campus_sam3/gs3d/stage2_vis/frame_0409_final_compare.jpg` |
| 天空区域（`frame_0139` / `0409`） | 天空残存白色浮尘与半空深度伪影 | **天空干净透明，无天空球壳** | 见 `results/vbr_campus_sam3/gs3d/stage2_vis/frame_0139_final_compare.jpg` |
| 全流程总耗时（SLAM + SAM3 + 15k GS） | ~142 s（仅 Stage-2） | **~3m36s**（含 482 帧 SAM 3） | 缓存复用后重跑仅需 ~2.5 min |
