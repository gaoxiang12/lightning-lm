# 室外园区 3DGS 重建 PSNR 提升与激光深度贴合调研及分阶段设计方案

- **日期**：2026-12-09
- **目标场景**：室外大尺度园区 / 校园场景（`S3E-Campus`、`VBR-Campus`、`UoSM-Campus`、`A+小区` 等）
- **设计约束**：**不建模天空几何**（`skybox_points_num = 0`，PLY 资产中不生成天空球壳或半空天空浮尘，保持 3D 建图资产干净紧凑、深度无天空污染）
- **涉及代码**：
  - `src/core/gs3d/depth_completer.{h,cpp}`
  - `src/core/gs3d/ndt_anchor.{h,cc}`
  - `src/core/gs3d/camera.h`、`src/core/gs3d/gs_params.h`、`src/core/gs3d/gs_mapping.cc`
  - `src/core/gs3d/gaussian.{h,cpp}`
  - `src/core/gs3d/planar_atlas.{h,cc}`
  - `src/core/gs3d/rasterizer/cuda_rasterizer/{rasterizer_impl.h,rasterizer_impl.cu,backward.h,backward.cu}`

---

## 1. 现状诊断与根因定位

结合 `data/s3e_campus_gs/`（Val PSNR 20.49 dB、高斯膨胀至 300.5 万、`vs 5cm LiDAR` 深度误差 MAE 2.65–4.79 m / RMSE 4.52–7.97 m）与 `data/vbr_campus_train1_04_gs/`（Val PSNR 24.38 dB）的实测日志、训练曲线及 `stage1_vis` / `stage2_vis` 逐帧对比图，定位出 5 项核心瓶颈：

1. **PromptDA 前处理 Voronoi 无限扩散污染天空（P0）**：
   - `src/core/gs3d/depth_completer.cpp` 的 `buildDensePromptDepth` 对所有无激光回波像素执行无界 `cv::distanceTransform` 最近邻填充，导致近景路灯杆/树冠深度（3–8 m）灌满整片天空区域。
   - `src/core/gs3d/ndt_anchor.cc` 的 Step-3 Free 盲区补全随后在天空区生成大量 3–10 m 半空浮尘（`s3e_campus` 单帧可见 `Free=103,054`，远超 `Planar=67,382`），同时破坏跨视角 PSNR 与深度精度。
2. **Stage-2 丢弃 5 cm 激光真值深度监督，且天空穹顶拉爆期望深度（P0）**：
   - `src/core/gs3d/gs_mapping.cc` 将 `promptda_map` 直接作为 `cam->original_depth_`，丢弃了精确的 5 cm `map_depth`；而 `promptda_map` 自身相对 5 cm 地图已有 2.34 m MAE。
   - `R = 450 m` 天空球壳参与 Alpha-blending 深度积分，树梢/建筑边缘只要存在 5% 残余透射率，期望深度即被拉偏 `+22.5 m`。
   - 深度损失采用线性米制 Huber 且在 `t >= 0.6` 衰减至 0.25×，导致多场景后期 `ema_depth` 反而回升（`s3e`: 0.384 → 0.424，`vbr`: 0.415 → 0.485）。
3. **CUDA 归一化期望深度反向传播前后向不自洽（P0）**：
   - `forward.cu` 输出归一化期望深度 $D_{\text{norm}} = \frac{\sum w_i z_i}{1 - T_{\text{final}}}$，`rasterizer_impl.cu` 将归一化结果存入 `imgState.pixel_depth`。
   - `backward.cu` 却用归一化 `pixel_depth` 直接减去未归一化前缀和 `sampled_ad`，并遗漏 $1/(1-T_{\text{final}})$ 缩放与商法则对 $T_{\text{final}}$ 的偏导项，导致所有半透明像素（边缘、稀疏初始化、PlanarAtlas 前景层）深度梯度有偏。
4. **地面混叠、坡地适配不足与动态目标干扰（P1）**：
   - `planar_atlas.cc` 硬编码 `g_mu.z() < 0.8` 判定地面，无法适配高程起伏 >1 m 的室外园区坡道与广场；大跨度缓坡合并后易超 RMS 阈值被剔除。
   - 掠射角路面缺乏 Mip-Splatting 抗混叠滤波；行人/车辆等动态目标无掩码抑制，产生鬼影和路面浮空深度块。
5. **室外逆光/阴影动态范围超出全局 3×4 曝光上限（P1）**：
   - `gaussian.cpp` 中逐帧仿射曝光 `delta_e` 限幅 `[-0.18, 0.18]` 且空间均匀，无法表达同帧强逆光天空与树荫暗部的局部色调差异。

---

## 2. 元素级治理策略（无天空建模原则）

### 2.1 天空（不建模天空，彻底清理天空浮尘）与动态行人（SAM 3 语义剔除）
- **禁用天空球壳**：室外园区默认 `skybox_points_num: 0`，PLY 地图资产只包含真实三维静态场景。
- **SAM 3 离线批量语义分割（主路径，`use_sam3_masks: true`）**：
  - 独立 Worker 脚本 `scripts/sam3_mask_worker.py`（运行于隔离环境 `/data/gaoxiang/Code/starVLA/.venv-sam3/bin/python` + 本地权重 `/data/gaoxiang/Code/starVLA/playground/Pretrained/sam3`，`HF_HUB_OFFLINE=1`），由 C++ `gs_mapping.cc` 在 Stage-1 自动批量调用并在退出后释放 100% 显存（结果缓存于 `<save_path>/sam3_cache/` 自动复用）；
  - 单批次共享 `model.get_vision_features()` 视觉编码特征，同时输出精准的 `sky_mask`（`"sky"`）与 `dynamic_mask`（`"person"`，经 5 px 椭圆膨胀覆盖边缘与脚底微影）；
  - 若未启用 SAM 3，自动回退至零依赖几何+光度天空估计 `NDTAnchorMap::EstimateSkyMask`。
- **天空 vs 行人的核心差异化处理**：
  1. **PromptDA 防污染**：`sky_mask` 填远景 `d_far = clamp(1.25 * p98_lidar, 35m, 65m)`；`dynamic_mask` 像素清除单帧/地图激光深度，防行人测距干扰背景。
  2. **初始子高斯与 `PlanarAtlas` 隔离**：
     - `Planar` 射线着色、最佳视角投票与 `PlanarAtlas` 热启动均跳过 `dynamic_mask`，杜绝行人衣色/影子烤入路面；
     - `Linear/Volumetric` 跳过落在 `dynamic_mask` 内的观测帧（仅出现在行人区的动点自动丢弃）；
     - Step-3 Free 补全同时跳过 `sky_mask` 与 `dynamic_mask`。
  3. **Stage-2 训练（关键差异）**：
     - `sky_mask` 与 `dynamic_mask` 均屏蔽 RGB/SSIM/Grad 梯度与 Tier-1/Tier-2 深度监督；
     - **仅对 `sky_mask & ~dynamic_mask` 施加空域透射率惩罚** $\mathcal{L}_{\text{sky-empty}} = \lambda_{\text{sky}}\cdot\text{mean}_{\text{sky}}(1 - T_{\text{final}})$（天空保持干净透明）；**绝不对 `dynamic_mask` 施加 `T_final -> 1`**，让行人背后的真实静态路面与建筑由其他无遮挡视角自然补全填实！
  4. **评测汇报**：同步输出 **FG_PSNR(Static, Non-Sky)**（剔除天空与动态行人）与 **Full PSNR / SSIM / LPIPS**。

### 2.2 地面与平坦大表面（升级 `PlanarAtlas` + 抗混叠）
- **轨迹相对高程判定**：根据最近相机/关键帧高程判定地面（`mu.z < cam_z + 0.25 && mu.z > cam_z - 4.5` 且 $|n_z| > 0.85$），替代硬编码 `g_mu.z() < 0.8`。
- **空间跨度限幅（Piecewise Planar Super-Planes）**：BFS 共面生长限制单个大平面最大跨度（如 `max_plane_span_m = 25 m`），使室外园区缓坡路面自动切分为多块低 RMS 分片贴图。
- **Phase 1/2 进阶**：为 `PlanarAtlas` 引入多级 Mipmap，并在 3DGS 光栅化器引入 Mip-Splatting（3D 平滑 + 2D Mip 核）。

### 2.3 动态目标与植被（Phase 1/2）
- 离线引入轻量动态目标掩码（行人/车辆）或训练中期基于跨视角残差的鲁棒 IRLS 降权（SpotLessSplats 思路），抑制动态鬼影；
- 对 `VOLUMETRIC` 与 `FREE` 高斯增加最大物理尺度剪枝与异常长宽比剪枝，防止树冠和盲区膨胀出巨大半透明雾团。

---

## 3. 让 3DGS 深度紧密贴合建图深度测量的技术体系

### 3.1 Phase 0（立即实施）
1. **双层解耦深度监督（Dual-Tier Depth Supervision）**：
   - **Tier-1（5 cm 激光建图真值 `lidar_depth_ = map_depth ∪ planar_depth`）**：排除天空与深度跳变边缘，采用 **Log-Depth + 温和 Huber 复合损失**：
     $$\mathcal{L}_{\text{lidar}} = 0.6 \cdot |\log(\hat{D} + \epsilon) - \log(D_{\text{lidar}} + \epsilon)| + 0.4 \cdot \text{Huber}_{0.25}(\hat{D} - D_{\text{lidar}})$$
     权重 `lambda_lidar_depth`（默认 `0.08`）后期仅缓降至 `0.6×`，杜绝后期深度反弹；
   - **Tier-2（PromptDA 稠密先验，仅限非激光、非天空区域）**：保留弱权重 Log-Depth + 深度梯度一致性监督，不覆盖真实激光测量，也不污染天空。
2. **修复 CUDA 归一化期望深度反向传播**：
   - 在 `ImageState` 中保存 `pixel_final_T`，在 `PerGaussianRenderCUDA` 中严格按商法则反传：
     $$\frac{\partial L}{\partial D_{\text{raw}}} = \frac{1}{1 - T_{\text{final}}}\frac{\partial L}{\partial D_{\text{norm}}}, \qquad \Delta\left(\frac{\partial L}{\partial T_{\text{final}}}\cdot T_{\text{final}}\right) = \frac{D_{\text{norm}}\cdot T_{\text{final}}}{1 - T_{\text{final}}}\frac{\partial L}{\partial D_{\text{norm}}}$$
     并将 `Shared_pixels_depth` 还原为未归一化 $D_{\text{raw}} = D_{\text{norm}}(1 - T_{\text{final}})$。
3. **尺度与长宽比浮尘剪枝**：在 `densifyAndPruneNDT` 清理超大尺度（如 Free `> 0.8 m`、Anchored `> 0.5 m`）和极端细长针状浮尘。

### 3.2 Phase 1–2（进阶规划）
- **Phase 1**：Bilateral Grid 局部色调/曝光补偿（替代全局 3×4 仿射）、动态物体瞬态鲁棒掩码、`PlanarAtlas` 多级 Mipmap。
- **Phase 2**：RaDe-GS / PGSR 射线-高斯平面精确深度 + **Median Depth（$T=0.5$）** + **Depth Distortion Loss** + **LiDAR Free-Space 空域雕空惩罚** + Mip-Splatting / AbsGS 增密。

---

## 4. 分阶段验证指标

| 阶段 | 核心交付 | 验收目标（`S3E-Campus` / `VBR-Campus`） |
| :--- | :--- | :--- |
| **Phase 0** | 天空掩码与有界 Voronoi 修复、Dual-Tier 激光深度监督、CUDA 归一化深度反向修复、浮尘尺度剪枝、`PlanarAtlas` 坡地适配 | 1. 深度梯度有限差分相对误差 `< 1e-3`；<br>2. 天空无浮空高斯、PLY 无天空球；<br>3. `vs 5cm LiDAR` 深度 MAE 大幅下降（目标 `< 0.5–0.8 m`），Non-Sky PSNR 显著提升且高斯数更精简。 |
| **Phase 1** | Bilateral Grid 局部曝光、动态目标鲁棒掩码、PlanarAtlas Mipmap | 逆光/阴影与动态行人区域误差显著下降，Novel PSNR 再升 `+1.0 ~ +2.0 dB`。 |
| **Phase 2** | RaDe-GS 射线交点深度 + Median Depth + Distortion Loss + Free-Space 雕空 + Mip-Splatting / AbsGS | `vs 5cm LiDAR` 深度 MAE 压至 `0.10–0.25 m`，掠射角地面无针状混叠。 |
