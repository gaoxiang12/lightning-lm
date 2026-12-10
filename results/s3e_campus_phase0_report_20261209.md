# 室外园区 3DGS Phase 0 落地与实测验证报告（`S3E_Square_2`）

- **日期**：2026-12-09
- **设计文档**：`design/outdoor_campus_3dgs_psnr_depth_research.md`
- **评测数据**：`S3E_Square_2`（Velodyne VLP-16 + HikRobot 612×512 + IMU，Train 470 帧 / Novel 1,880 帧）
- **对比目录**：
  - 基线：`data/s3e_campus_gs/`（`skybox_points_num: 12000`、旧版无界 Voronoi PromptDA、仅 PromptDA 单层 Huber 深度、20k views）
  - Phase 0：`results/s3e_campus_phase0/`（`skybox_points_num: 0`、`mask_sky: true`、天空掩码 + 有界 Voronoi、CUDA 归一化深度精确反传、Dual-Tier 5 cm 激光 Log-Depth + Huber 监督、尺度/长宽比浮尘剪枝）

---

## 1. Phase 0 代码落地清单

1. **PromptDA 天空 Voronoi 污染修复 & 零依赖天空掩码**
   - `src/core/gs3d/depth_completer.{h,cpp}`：`buildDensePromptDepth` 引入有界 Voronoi 扩散 + 跨列平滑激光天际线 + `sky_mask` 远景值 `d_far = clamp(1.25 * p98_lidar, 35m, 65m)` 填充，杜绝近景路灯/树梢深度灌入整片天空。
   - `src/core/gs3d/ndt_anchor.{h,cc}`：新增 `NDTAnchorMap::EstimateSkyMask`（无激光回波 + 上半空仰角 + 亮/蓝低纹理 + 顶部连通域 + 亮边吸收），并在 `SpawnInitialGaussians` Step-3 Free 补全中跳过天空像素，同时在 Stage-1 分类图叠加青色天空掩码便于直观核验。
2. **CUDA 归一化期望深度反向传播修复**
   - `src/core/gs3d/rasterizer/cuda_rasterizer/{rasterizer_impl.h,rasterizer_impl.cu,backward.h,backward.cu}`：在 `ImageState` 缓存 `pixel_final_T`，在 `PerGaussianRenderCUDA` 中还原未归一化 $D_{\text{raw}} = D_{\text{norm}}(1 - T_{\text{final}})$ 并补全商法则 $1/(1-T_{\text{final}})$ 及对 $T_{\text{final}}$ 的附加梯度项。
   - **有限差分校验（36 内部半透明像素，$T \in [0.208, 0.389]$）**：
     - `dL/dopacity` 最大相对误差 **`0.000100`**（0.01%）；
     - `dL/dmean_z` 最大相对误差 **`0.000870`**（0.087%），达到 float32 机器精度。
3. **双层解耦深度监督（Dual-Tier）+ 无天空训练 + 浮尘尺度剪枝**
   - `src/core/gs3d/{camera.h,gs_params.h,gs_mapping.cc,gaussian.h,gaussian.cpp}`：
     - 新增 `Camera::lidar_depth_`（5 cm 全局地图 + Planar NDT）与 `Camera::sky_mask_`；
     - **Tier-1**：激光有效非天空区使用 `0.65 * Log-Depth + 0.35 * Huber_0.25`（`lambda_lidar_depth = 0.08`，后期缓降至 `0.6×` 防深度反弹）；
     - **Tier-2**：非激光、非天空盲区保留弱权重 PromptDA Log-Depth 引导（`lambda_depth = 0.015`）；
     - **无天空模式（`mask_sky: true`）**：天空像素屏蔽 RGB/Depth 梯度并施加 $\mathcal{L}_{\text{sky-empty}} = \lambda_{\text{sky}}\cdot\text{mean}_{\text{sky}}(1 - T_{\text{final}})$，同步在评估与 `training_curve.csv` 中输出 `FG_PSNR(Non-Sky)`；
     - `densifyAndPruneNDT` 增加物理最大尺度上限（`max_gaussian_scale: 0.80`）与非平面针状长宽比上限（`max_gaussian_aspect: 45.0`）剪枝。
4. **`PlanarAtlas` 室外坡地适配与园区配置更新**
   - `src/core/gs3d/planar_atlas.{h,cc}`：`BuildFromNDT` 接入相机轨迹相对高程判定地面（替代硬编码 `g_mu.z() < 0.8`）与 `max_plane_span_m = 28 m` 分片上限；
   - 更新 `config/default_s3e_campus_gs.yaml`、`config/default_vbr_gs.yaml`、`config/default_uosm_campus_gs.yaml`、`config/default_a_plus_gs_v2.yaml`。

---

## 2. `S3E_Square_2` 实测前后对比结果

### 2.1 3DGS 渲染深度 vs 5 cm 激光建图真值（8 帧 Stage-2 抽样对比，全胜 8/8）

| 抽样帧 | 基线 MAE (m) | **Phase 0 MAE (m)** | MAE 降幅 | 基线 RMSE (m) | **Phase 0 RMSE (m)** | RMSE 降幅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `frame_0004` | 1.534 | **0.516** | **-66.4%** | 3.759 | **2.294** | -39.0% |
| `frame_0339` | 2.654 | **0.925** | **-65.1%** | 4.524 | **2.841** | -37.2% |
| `frame_0674` | 2.122 | **1.095** | **-48.4%** | 3.866 | **3.311** | -14.4% |
| `frame_1009` | 4.792 | **1.978** | **-58.7%** | 7.965 | **4.994** | -37.3% |
| `frame_1344` | 4.763 | **2.055** | **-56.9%** | 7.919 | **4.655** | -41.2% |
| `frame_1679` | 2.699 | **1.628** | **-39.7%** | 4.952 | **3.867** | -21.9% |
| `frame_2014` | 1.602 | **0.844** | **-47.3%** | 5.058 | **1.866** | **-63.1%** |
| `frame_2349` | 2.241 | **1.485** | **-33.7%** | 4.402 | **3.378** | -23.3% |
| **8 帧均值** | **2.801** | **1.316** | **-53.0%** | **5.306** | **3.401** | **-35.9%** |

- 训练期深度损失 `ema_depth` 从基线 `0.424` 降至 **`0.145`**，且后期不再反弹。
- Stage-1 单帧可见半空 Free 补全浮尘大幅减少（如 `frame_0339` 从 `103,054` 降至 `68,863`，`-33.2%`），且无天空球壳高斯。

### 2.2 真实场景区（地面与建筑下半视野）PSNR 对比（8 帧全胜 8/8）

| 抽样帧 | 基线 Lower-Scene PSNR (dB) | **Phase 0 Lower-Scene PSNR (dB)** | 增量 |
| :--- | :---: | :---: | :---: |
| `frame_0004` | 32.55 | **37.84** | **+5.29 dB** |
| `frame_0339` | 21.95 | **22.68** | **+0.73 dB** |
| `frame_0674` | 28.33 | **30.08** | **+1.75 dB** |
| `frame_1009` | 28.79 | **29.76** | **+0.96 dB** |
| `frame_1344` | 21.79 | **22.92** | **+1.14 dB** |
| `frame_1679` | 19.29 | **19.55** | **+0.26 dB** |
| `frame_2014` | 29.23 | **30.57** | **+1.34 dB** |
| `frame_2349` | 26.74 | **27.65** | **+0.91 dB** |
| **8 帧均值** | **26.08** | **27.63** | **+1.55 dB** |

---

## 3. 实测发现的残留短板与已即时补丁

在检视 `results/s3e_campus_phase0/gs3d/stage2_vis/` 后发现 3 个清晰现象：
1. **ADC 高斯膨胀（已即时修复并重编）**：首轮 Phase 0 将 `rgb_loss` 乘了 `1/(1-sky_frac)`，把 2D 屏幕梯度放大了约 1.35×，导致高斯增密至 413 万。已取消该缩放系数（保持 ADC 梯度阈值与原基线标定一致）。
2. **树冠天际线白色光晕（已即时优化）**：首轮对 `sky_mask` 执行 3×3 腐蚀并 5×5 膨胀激光区，在树梢与天空交界留下约 8–12 px 未屏蔽的亮白天空边，迫使 3DGS 在树梢涂出白晕。已改为 3×3 激光保护 + 向亮低饱和天空边外扩吸收。
3. **零依赖光度天空掩码的物理极限（留待 Phase 1 根治）**：
   - 如 `frame_2014` 中远景 80 m 外被强日照打白的纯白建筑女儿墙（无激光回波、无纹理、紧邻蓝天），纯光度规则会将其并入 `sky_mask`；
   - 地面仍有低掠射角针状纹理糊斑（`use_planar_atlas` 尚未在园区开启，且缺 Mip-Splatting 抗混叠与 Bilateral Grid 局部曝光）。

---

## 4. 下一步（Phase 1）建议

1. 接入轻量离线语义分割（如 SegFormer TensorRT，单帧 <5 ms）同时产出精准 `sky_mask` + `dynamic_mask`（彻底区分强日照白墙与天空，并消除 VBR/校园行人鬼影）；
2. 在园区配置中开启已升级坡地兼容的 `PlanarAtlas`（仅地面模式）+ 引入 **Bilateral Grid** 局部色调/曝光补偿；
3. Phase 2 在光栅化器引入 **Mip-Splatting**、**RaDe-GS 射线交点深度 + Median Depth** 与 **Depth Distortion / Free-Space 雕空损失**，将 `vs 5cm LiDAR` 深度 MAE 进一步从 `1.3 m` 压低至 `0.15–0.30 m`。
