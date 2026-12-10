# NDT-Anchored 3DGS 与大平面贴图（PlanarAtlas）下一阶段演进设计及优先级规划

- **日期**：2026-12-10
- **前置实测依据**：`results/full_benchmark_20261210.md`、`results/s3e_vbr_phase1_report_20261210.md`
- **关联设计文档**：
  - `design/large_scale_3dgs_optimization.md`
  - `design/planar_ndt_textured_splatting.md`
  - `design/outdoor_campus_3dgs_psnr_depth_research.md`
- **适用范围**：室外园区（`S3E_Square_2`、`VBR`、`UoSM-Campus`、`A+小区`）与城市街景（`FAST-LIVO2 CBD_Building_01`、`Retail_Street`）全场景统一管线

---

## 1. 当前实证评估与核心问题定位

基于 5 个数据集（6 组配置）的最新端到端复测结果：
1. **NDT 初值与局部锚定（NDT-Anchored 3DGS）**：结论明确成立。在 `CBD_Building_01`（Novel `27.58 / 0.909 / 0.0380`）与 `Retail_Street`（Novel `24.85 / 0.794 / 0.0627`）上均显著超越原版 Gaussian-LIC 与 Gaussian-LIC2，且渲染深度 MAE 收敛至 `0.187–0.390 m`。
2. **大 NDT 平面建模（`Super-Plane + PlanarAtlas`）**：
   - **室外仅地面模式**已证实强有效：在 `S3E` / `VBR` / `UoSM` 上将高斯数砍掉 **16.8%–20.5%**，同时全面提升 `FG_PSNR` / `FG_Inner` 与深度精度；
   - **含墙面模式（`Retail_Street`）**目前存在结构性瓶颈：高斯压缩 ~24% 且深度优异（`0.190 m`），但 Novel PSNR（`24.74–24.78 dB`）略逊纯 3DGS（`24.85 dB`）。

当前限制整体精度、几何贴合度与跨场景鲁棒性的主要瓶颈可归结为 **4 类**：
1. **`PlanarAtlas` 混合渲染与刚性平面假设局限**：后处理软 Z-Buffer 导致前后遮挡误判；二值硬打洞造成玻璃/浮雕边缘接缝；严格共面假设无法贴合缓坡路面与微凹凸墙面。
2. **室外体渲染期望深度误差天花板（~1.2 m）**：缺乏表面集中约束与射线精确交点深度，半透明树冠与空气浮尘拉偏深度均值。
3. **NDT 单尺度体素、远景无激光锚点与城市场景过拟合**：`0.5 m` 固定体素在细结构与大平面之间两头妥协；`>50 m` 远景依赖 PromptDA 盲区补全；`Retail_Street` 纯 3DGS 存在 `5.0 dB` 的 Train–Novel 落差与 216 万高斯膨胀。
4. **SAM 3 边界场景误检**：极暗室内天花板误判为天空（`UoSM`）、广场人物雕像误判为动态行人（`S3E`）。

---

## 2. 优先级总览矩阵

> 优先级划分准则：综合**预期指标收益（PSNR / LPIPS / 深度 MAE / 高斯压缩）**、**改动复杂度与回归风险**、**跨场景通用性**排序。

| 优先级 | 编号 | 改进项 | 核心收益 | 涉及模块 | 预计工作量 | 风险 |
| :---: | :---: | :--- | :--- | :--- | :---: | :---: |
| **P0** | P0-0 | **独立离线点云动态物体剔除（`DynamicPointFilter`）**（多关键帧 3D DDA 射线穿透可见性过滤，与 3DGS 解耦） | 源头清除 `global.pcd` 中行人/车辆拖尾杂点；保护路面 NDT/PlanarAtlas 不被打碎；消除跨帧鬼影 `map_depth`；净化建图资产 | `src/core/maps/dynamic_point_filter.{h,cc}`、`src/core/system/slam.{h,cc}`、`src/CMakeLists.txt` | 0.5–1 天 | 低 |
| **P0** | P0-1 | **CUDA 光栅化器内 Early-Z 深度截断混合**（替代图像空间软 Z-Buffer） | 根治平面前后遮挡误判、边缘黑缝与背景穿透；显著提升 `PlanarAtlas` 墙面与地面画质 | `src/core/gs3d/rasterizer/cuda_rasterizer/{forward,backward,rasterizer_impl}.{h,cu}`、`renderer.cpp`、`planar_atlas.cc` | 1–2 天 | 中 |
| **P0** | P0-2 | **SAM 3 天空/行人几何门控保护**（暗光室内防误挖 + 静态雕像豁免） | 消除 `UoSM` 暗光天花板误挖与 `S3E` 静态雕像变糊；几乎零成本 | `src/core/gs3d/gs_mapping.cc`、`ndt_anchor.cc` | 0.5 天 | 低 |
| **P0** | P0-3 | **城市场景启用 Mip-Splatting 3D 滤波 + Opacity/SH 正则 + 复验修复版 Planar** | 缩小 `Retail_Street` 5 dB 过拟合落差、压降纯 3DGS 高斯数 25–35%，确认含墙面 Planar 真实上限 | `config/default_fastlivo2{_planar,}_gs.yaml`、`gaussian.cpp` | 0.5 天 | 低 |
| **P1** | P1-1 | **`PlanarAtlas` 可微连续透明度图 `alpha_atlas_`**（替代热启动二值硬打洞） | 玻璃/反光/门框浮雕在 Stage-2 自动平滑退让给 3DGS，突破含墙面 Novel PSNR 天花板 | `src/core/gs3d/planar_atlas.{h,cc}`、`planar_atlas_kernel.cu`、`gaussian.cpp` | 1–2 天 | 中 |
| **P1** | P1-2 | **RaDe-GS / Median Depth（$T=0.5$）+ Depth Distortion Loss + LiDAR Free-Space 雕空** | 将 `S3E` / `VBR` 深度 MAE 从 `1.16–1.20 m` 压进 **0.3–0.6 m**，彻底清除树冠/墙角隐形雾团 | `src/core/gs3d/rasterizer/cuda_rasterizer/{forward,backward}.cu`、`gaussian.cpp` | 2–3 天 | 中高 |
| **P1** | P1-3 | **`PlanarAtlas` 多级 Mipmap（3–4 级）+ 掠射角各向异性过滤** | 消除 20–60 m 远距路面混叠闪烁，提升室外大场景 Novel SSIM/LPIPS | `src/core/gs3d/planar_atlas.{h,cc}`、`planar_atlas_kernel.cu` | 1 天 | 低 |
| **P2** | P2-1 | **`PlanarAtlas` 2.5D 高度残差图（Displacement Map，±10 cm）** | 单张平面贴合缓坡路面、路缘石与微凹凸墙面，大幅减少平面切块数量与接缝 | `src/core/gs3d/planar_atlas.{h,cc}`、`planar_atlas_kernel.cu` | 2–3 天 | 中 |
| **P2** | P2-2 | **多尺度自适应 NDT 体素（`0.25 / 0.5 / 1.0 m`）** | 兼顾大平面紧凑合并与杆件/门框/车体锐利边缘，提升初始化质量 | `src/core/gs3d/ndt_anchor.{h,cc}`、`gs_params.h` | 2 天 | 中 |
| **P2** | P2-3 | **超激光射程（50–150 m）多视角视觉三角化远景锚点** | 替代不可靠的 PromptDA 远景盲区外推，削减 `FreeCompletion` 浮尘并改善远景楼宇 PSNR | `src/core/gs3d/ndt_anchor.cc`、`gs_mapping.cc` | 2–3 天 | 中 |
| **P3** | P3-1 | **评测与系统闭环**：Out-of-Sequence 跨轨迹新视角评测 + 轨迹 ATE RMSE 基准 + 学出时空外参回写 | 验证大平面大幅外推优势；补齐与 FAST-LIVO2 的定位对标；打通建图-标定闭环 | `src/core/gs3d/gaussian.cpp`、评测脚本 | 1–2 天 | 低 |

---

## 3. 各优先级详细技术方案

### P0：立即实施（立竿见影、消除已知结构性失真）

#### P0-0：独立离线点云动态物体剔除（`DynamicPointFilter`，与 3DGS 解耦）
- **现状问题**：`LaserMapping::GetGlobalMap` 仅将回环后关键帧点云简单拼接与体素降采样，导致移动行人、汽车、骑行者等在 `global.pcd` 中残留大量悬空拖尾点云。这不仅污染导航/定位点云地图资产，还会导致下游：
  1. 路面 `0.5 m` NDT 体素被动态拖尾点污染，从 `PLANAR` 退化为 `VOLUMETRIC`，把 `PlanarAtlas` 地面抠出破洞；
  2. 行人走过后的其他帧 `map_depth` 在空旷路面上投影出 2–5 m 悬空“鬼影深度”，同时污染 PromptDA 与 Tier-1 激光真值深度监督；
  3. 悬空动态点云遮挡背后真实静态墙面/路面（假遮挡）。
- **设计方案**（纯 C++17 + Eigen + PCL + OpenMP，放在 `src/core/maps/dynamic_point_filter.{h,cc}`，零 Torch/CUDA/3DGS 依赖，兼容旋转式 Velodyne/Ouster 与非重复固态 Livox 雷达）：
  1. **构建 0.15 m 细体素地图索引 + 0.50 m 父体素局部平面法向**：仅对 `global_cloud` 实际占据体素建表（~15–40 万体素），通过 `0.50 m` 父体素 PCA 计算局部表面法向 $\mathbf{n}$ 与平面判据 `is_planar`。
  2. **多关键帧 3D DDA 射线穿透可见性投票（DUFOMap 思想）**：
     - 对每个关键帧 $k$，将 `kf->GetCloud()`（IMU 系）变换至世界系，传感器光心为 $\mathbf{o}_k = (\mathbf{T}_{w,\text{imu}}^{(k)}\mathbf{T}_{\text{imu},\text{lidar}}).\mathbf{t}$；
     - **Pass A（命中与自保护）**：记录命中体素 `occ_votes++`（按不同关键帧去重），并将命中体素及其 26-邻域标记为本帧自保护（禁止本帧邻近射线误雕本帧表面）；
     - **Pass B（3D Amanatides-Woo DDA 穿透）**：按终点体素去重射线后，从 `r_start` 步进至 $r - \max(d_p,\; \alpha_r r)$（默认 $d_p=0.25\text{ m},\; \alpha_r=0.025$）；若命中地图占据体素且非本帧自保护，且对平面体素满足非掠射角条件 $|\mathbf{d}\cdot\mathbf{n}| \ge \sin(10^\circ)$，记一次 `free_votes++`。
  3. **保守动态判定 + 1 步非平面邻域清理**：
     - 核心动态体素需满足 `free_votes >= min_free_votes`（默认 2）且 `free_votes >= free_to_occ_ratio * occ_votes`（默认 1.5；对高频静态观测 `occ_votes > 4` 提高至 `3.0x`，100% 保护细灯杆、树枝与静态雕像）；
     - 可选 1 步向非平面且弱支撑（`occ_votes <= 2 && free_votes >= 1`）的 26-邻域扩展，清理行人脚边/轮廓残渣。
  4. **统一接入 `SlamSystem::SaveMap`**：在落盘 `global.pcd`、切分 `TiledMap` 以及传递给 `BuildOfflineFromNDT` 之前统一执行（仅过滤一次，避免重复计算），支持通过 YAML `system.remove_dynamic_points` 开关与 `dynamic_filter:` 参数微调。
- **验收标准**：
  - 单场景处理耗时 `< 3 s`（OpenMP 多线程）；
  - `VBR campus_train1_04` 与 `S3E_Square_2` 道路移动行人/车辆拖尾点云清除率 `> 90%`，同时静态路面、建筑立面、停放车辆与 `S3E` 广场雕像误删率 `< 0.5%`。

#### P0-1：CUDA 光栅化器内 Early-Z 深度截断混合
- **现状问题**：`PlanarAtlas::CompositeHybrid`（`src/core/gs3d/planar_atlas.cc:499-523`）在 3DGS 全量光栅化完成后，仅凭单像素平均深度 `d_fg` 与 `hit.depth` 做 `sigmoid((hit.depth + 0.08 - d_fg) / 0.025)` 混合。若某像素同时存在“平面前方的栏杆/树叶”与“平面后方的建筑高斯”，均值 `d_fg` 会落在错误深度，导致前景消失或背景透穿。
- **设计方案**：
  1. 在 `renderer.cpp` 中，当 `use_planar` 启用时，先执行 `planar_atlas_->IntersectRays(...)` 得到 `[H, W]` 终止深度缓冲 `plane_depth`（未命中处为 `1e9f`）；
  2. 将 `const float* plane_depth` 作为可选只读指针传入 `CudaRasterizer::Rasterizer::forward` 与 `backward`（`forward.cu` / `backward.cu`）；
  3. 在 `renderCUDA` 的有序高斯遍历循环中，对每个像素按深度 $z_i$ 判断：若 $z_i > d_{\text{plane}}(x, y) + \epsilon_{\text{z}}$（建议 $\epsilon_{\text{z}} = 0.03\text{ m}$），直接 `break` 终止该像素后续背景高斯累加（同时记录 `n_contrib` 供 `backward` 严格对齐）；
  4. 最终颜色与深度合成简化为物理严格的前后透明合成：
     $$C_{\text{hyb}} = C_{\text{fg}} + T_{\text{fg}} \cdot C_{\text{plane}}, \qquad D_{\text{hyb}} = D_{\text{raw,fg}} + T_{\text{fg}} \cdot d_{\text{plane}}$$
     反向传播直接复用已验证精度 `< 5e-4` 的 `dL_dfinal_T` 路径，且跳过大量墙后高斯还能**同步加速前反向光栅化**。
- **验收标准**：
  - 有限差分验证带 `plane_depth` 截断的前反向梯度相对误差 `< 1e-3`；
  - `Retail_Street (Planar-Hybrid)` Novel PSNR 追平并超越纯 3DGS（目标 `>= 24.90 dB`，LPIPS `< 0.064`），渲染速度提升 `>= 10%`。

#### P0-2：SAM 3 天空/行人几何门控保护
- **现状问题**：
  1. `UoSM-Campus` 暗光室内走廊帧（如 `frame_0599`、`frame_0994`）因整图极暗，SAM 3 将天花板误判为天空（`avg_sky=20.8%`）；
  2. `S3E_Square_2` 广场中央人物雕像被 `"person"` 文本提示误标为动态目标，导致多视角屏蔽后边缘偏糊。
- **设计方案**（在 `gs_mapping.cc` 加载 SAM 3 掩码后执行轻量几何门控，无需重跑 SAM 3）：
  1. **天空几何+照度门控**：对 `sky_mask == 1` 的像素，若满足以下任一条件则强置为 `0`（非天空）：
     - 5 cm 全局静态激光地图深度 `map_depth` 存在有效近/中距回波（如 `0.3 m < map_depth < 35.0 m`）且周边 $5\times 5$ 邻域激光覆盖率 `> 40%`（明确是实体天花板或白墙，而非零星误投影噪点）；
     - 整帧图像平均灰度 `< 0.08`（极暗室内/隧道帧默认无室外天空）。
  2. **静态雕塑豁免门控**：对 `dynamic_mask` 的每个连通域，检查其内部在全局静态体素地图中的有效 `map_depth` 占比及跨视角光度一致性（若该连通域内超过 `60%` 像素命中已建成的静态 `NDT` 体素且 3D 点云经多帧静态过滤后依然稠密存在，则判定为雕像/假人等静态物体，从 `dynamic_mask` 剔除）。
- **验收标准**：`UoSM` 走廊帧 `sky_mask` 误检率降至 `< 1%`；`S3E` 广场雕像保持完整锐利、同时移动行人仍 100% 清除。

#### P0-3：城市场景抗过拟合调优 + 修复版全量复验
- **现状问题**：`Retail_Street` 纯 3DGS Train `29.87 dB` vs Novel `24.85 dB`（5.0 dB 落差，216 万高斯）；且 `Retail_Street (Planar)` 与 `UoSM` 仍保留的是 `08:41` 终轮剪枝修复前的产物。
- **设计方案**：
  1. 用当前已修复终轮剪枝的 `bin/run_slam_offline` 复测 `Retail_Street (Planar)` 与 `UoSM-Campus`，更新统一基线表；
  2. 在 `config/default_fastlivo2_gs.yaml` 与 `config/default_fastlivo2_planar_gs.yaml` 上验证已实现的 `use_mip_filter: true`（Mip-Splatting 3D 滤波）并引入轻量 Opacity L1 稀疏正则（如 `lambda_opac_reg = 0.001`）与高阶 SH 衰减正则。
- **验收标准**：`Retail_Street` 高斯数压回 `130–160 万` 以内，Novel PSNR `>= 24.90 dB`、Train–Novel 落差收窄 `>= 0.5 dB`。

---

### P1：核心攻坚（全面突破深度亚米级与复杂立面画质）

#### P1-1：`PlanarAtlas` 可微连续透明度图 `alpha_atlas_`
- **设计方案**：
  1. 在 `PlanarAtlas` 新增低分辨率可微透明度参数 `alpha_logit_`（`[1, 1, H_a/4, W_a/4]`），以热启动残差初始化（高残差玻璃/浮雕初值偏低，干净墙面/地面初值偏高）；
  2. 合成公式扩展为：
     $$C_{\text{hyb}} = C_{\text{fg}} + T_{\text{fg}} \cdot \alpha_{\text{plane}} \cdot C_{\text{plane}} + T_{\text{fg}} (1 - \alpha_{\text{plane}}) \cdot C_{\text{bg}}$$
     （结合 P0-1 的 Early-Z，仅在 $\alpha_{\text{plane}} > 0.9$ 像素硬截断背景，半透明/打洞区允许背景 3DGS 穿透渲染）；
  3. 施加轻量二值化鼓励正则 $\mathcal{L}_{\text{bin}} = \lambda_{\text{bin}} \cdot \text{mean}(\alpha(1-\alpha))$，促使平面最终收敛为清晰的“实面 + 透明洞口”，避免全局半透明模糊。
- **验收标准**：`Retail_Street (Planar)` 玻璃橱窗与门框边缘伪影基本消失，Novel PSNR 稳定超越纯 3DGS。

#### P1-2：RaDe-GS / Median Depth + Depth Distortion + LiDAR Free-Space 雕空（室外深度攻坚）
- **设计方案**：
  1. **Median Depth（$T=0.5$）与射线交点深度**：在 `forward.cu` 记录透射率首次穿过 `0.5` 时的中位深度 $D_{\text{med}}$（或按 RaDe-GS 计算射线与高斯局部椭球最大响应点深度 $z_i(\mathbf{r})$ 替代球心深度 $z_i$），彻底消除长条高斯倾斜导致的深度台阶；
  2. **Depth Distortion Loss**：在 `forward.cu/backward.cu` 按 2DGS / Mip-NeRF 360 形式在线累积双通道前缀和，计算 $\mathcal{L}_{\text{dist}} = \sum_{i,j} w_i w_j |z_i - z_j|$（权重 `0.005–0.01`），迫使每条射线的体渲染权重坍缩到单一薄表面；
  3. **LiDAR Free-Space 空域雕空**：对有 5 cm 激光真值深度 $D_{\text{lidar}}$ 的像素，在光栅化器中惩罚深度严格小于 $D_{\text{lidar}} - 0.15\text{ m}$ 处的累计不透明度 $1 - T(D_{\text{lidar}} - 0.15)$，直接雕空空气浮尘与树冠前缘雾团。
- **验收标准**：`S3E_Square_2` 与 `VBR` 的 8 帧深度 MAE 从 `1.16–1.20 m` 压降至 **`0.35–0.65 m`**，且 Non-Sky Novel PSNR 不降反升。

#### P1-3：`PlanarAtlas` 多级 Mipmap + 掠射角各向异性过滤
- **设计方案**：
  1. 将 `tex_coarse_` / `tex_fine_` 两级结构升级为 4 级 Mip 金字塔（`1×, 1/2×, 1/4×, 1/8×`），在 `planar_atlas_kernel.cu` 中直接由光线对 $(u, v)$ 的屏幕偏导雅可比矩阵 $J = \frac{\partial (u,v)}{\partial (x,y)}$ 计算主/次轴足迹长度 $(\sigma_{\max}, \sigma_{\min})$；
  2. `mip_level` 由次轴 $\log_2(\sigma_{\min})$ 决定，当长宽比 $\sigma_{\max}/\sigma_{\min} > 2$ 时，沿主轴做 2–4 tap 轻量各向异性采样（支持直接反向传播到贴图）。
- **验收标准**：远景低掠射角路面（20–60 m）无摩尔纹与闪烁，漫游视频（`tour.mp4`）时域稳定性明显提升。

---

### P2：架构升级（面向更大尺度与更复杂地形）

#### P2-1：`PlanarAtlas` 2.5D 高度残差图（Displacement Map）
- **设计方案**：为每块 `Super-Plane` 附加 `1/4` 分辨率高度残差图 `disp_atlas_`（范围 `±0.10 m`，由 5 cm LiDAR 全局点云投影直接初始化，并施加平滑 TV 约束）；在 `planar_atlas_kernel.cu` 命中基础平面后执行 2 步视差映射（Parallax Mapping）修正交点 $(u, v, d)$。
- **价值**：室外缓坡道路、路缘石与微凹凸砖墙不再因 `0.06 m` RMS 阈值被切碎或丢失贴合度。

#### P2-2：多尺度自适应 NDT 体素（`0.25 / 0.5 / 1.0 m`）
- **设计方案**：在 `NDTAnchorMap::Build` 中先按 `1.0 m` 聚合，对特征值不满足强平面/强线性判据且点数充足的体素递归细分为 `0.5 m → 0.25 m`。大平面直接以 `1.0 m` 粗体素表达（大幅减少锚点与子高斯开销），灯杆/窗框/车辆边缘自动细化到 `0.25 m`（避免混合体素退化为 `VOLUMETRIC`）。

#### P2-3：超激光射程（50–150 m）多视角视觉三角化远景锚点
- **设计方案**：对训练关键帧中 `~sky_mask & ~dynamic_mask` 且无有效 `map_depth` 的区域，使用相邻关键帧特征匹配 + 已知位姿三角化（过滤重投影误差 `> 1.5 px` 与三角化视差角 `< 1.5°` 的外点），生成可靠的远景 3D 锚点，替代大面积依赖 PromptDA 推断的 `FreeCompletion` 高斯。

---

### P3：评测体系与系统闭环

#### P3-1：跨轨迹泛化评测、定位对标与时空标定闭环
1. **Out-of-Sequence Novel View 评测**：从带回环/多遍经过路段抽取完全独立的测试段（如去程训练、返程测试，或侧移相机视点），专门定量验证 `NDT-Anchored + PlanarAtlas` 相比纯 3DGS 的大视角外推优势；
2. **定位精度（ATE RMSE）对标**：在 `S3E`（`alpha_gt.txt`）与 `VBR`（`campus_train1_gt.txt`）上自动化计算 Faster-LIO + Loop Closing 与 FAST-LIVO2 的轨迹 ATE RMSE，补齐横向对比表；
3. **时空外参回写**：将 Stage-2 稳定收敛的 7-DoF 外参残差（`rot / trans / dt_img`）序列化输出至 `calibrated_extrinsic.yaml`，可直接回填前端或用于二次重跑。

---

## 4. 建议迭代节奏与回归验证集

每次改动按以下统一回归集验证（避免单场景过调）：
- **城市场景**：`FAST-LIVO2 / CBD_Building_01`、`Retail_Street`（纯 3DGS + Planar-Hybrid）
- **室外大园区**：`S3E_Square_2`、`VBR campus_train1_04`、`UoSM-Campus UF-01-D`
- **统一汇报指标**：Full / Static Non-Sky `FG_PSNR` & `FG_Inner`、SSIM、LPIPS、8 帧渲染深度 vs 5 cm LiDAR `MAE / RMSE`、最终高斯数 + 图集显存占用、端到端耗时。

**推荐落地顺序**：
1. **Sprint 1（P0 全套，约 2–3 天）**：`P0-0`（独立离线点云去动态 `DynamicPointFilter`）+ `P0-2`（SAM 3 几何门控）+ `P0-3`（城市场景 Mip/正则与修复版复测）+ `P0-1`（CUDA Early-Z 深度截断混合）；
2. **Sprint 2（P1 核心，约 4–5 天）**：`P1-1`（`alpha_atlas_` 可微透明图）+ `P1-2`（Median/RaDe 深度 + Distortion + Free-Space 雕空）+ `P1-3`（多级 Mip/各向异性过滤）；
3. **Sprint 3（P2/P3 按需推进）**：视园区与城市场景实测瓶颈，优先推进 `P2-1`（2.5D 高度残差）与 `P2-3`（远景视觉三角化），并补齐 `P3-1` 评测闭环。
