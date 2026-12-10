# P0 阶段（P0-0 / P0-1 / P0-2 / P0-3）全量评测报告

- **日期**：2026-12-10
- **对应设计路线图**：[design/ndt_planar_3dgs_v2_roadmap.md](../design/ndt_planar_3dgs_v2_roadmap.md)
- **前序基线报告**：[results/full_benchmark_20261210.md](./full_benchmark_20261210.md)
- **评测产物目录**：[results/p0_eval_20261210/](./p0_eval_20261210/)

---

## 1. 本轮落地改动清单

| 编号 | 模块 | 改动文件 | 核心机制 |
| :--- | :--- | :--- | :--- |
| **P0-0** | 离线动态点云剔除（与 3DGS 解耦） | `src/core/maps/dynamic_point_filter.h`, `src/core/maps/dynamic_point_filter.cc`, `src/CMakeLists.txt`, `src/core/system/slam.h`, `src/core/system/slam.cc` | 在 `SlamSystem::SaveMap` 导出 5cm 地图时运行多关键帧视线穿透（ray-free-space）动态滤除，结合 1.0m 父体素法向/入射角过滤、射线-质心垂直距离约束、1.0m 局部贴地保护与树冠高度上限保护；一次过滤同时惠及 `global.pcd`、`TiledMap` 与离线 3DGS 建图。 |
| **P0-1** | `PlanarAtlas` CUDA Early-Z 深度截断 | `src/core/gs3d/rasterizer/cuda_rasterizer/{forward.h,forward.cu,rasterizer.h,rasterizer_impl.cu}`, `src/core/gs3d/rasterizer/{rasterize_points.h,rasterize_points.cu,rasterizer.h,rasterizer.cpp,renderer.cpp}`, `src/core/gs3d/{planar_atlas.h,planar_atlas.cc,viewer_c_api.cpp}` | 在 `renderCUDA` 前向循环内加入逐像素 `plane_cut_depth` 提前终止（`d_gs > d_plane + 0.03m` 时 `done = true`），`backward.cu` 自动复用 `n_contrib` 实现精确解析梯度；`PlanarAtlas::CompositeHybrid` 在 Early-Z 模式下升级为严格前向 Alpha 混合 `C_hyb = (c_fg - T_fg * bg) + T_fg * c_planar` 与 `D_hyb = (1 - T_fg) * d_fg + T_fg * d_plane`；Web Viewer 同步接入。 |
| **P0-2** | SAM 3 语义几何门控 | `src/core/gs3d/ndt_anchor.cc` | ① **暗场景 + 静态 LiDAR 密集区天空门控**：对平均亮度 `< 20` 的暗室内走廊帧或 `7×7` 静态 LiDAR 有效深度密度 `≥ 0.35`（0.3–35m）区域清除 SAM 3 天空误标，彻底根治暗走廊/强光白墙被扣成天空黑洞的问题；② **静态雕塑豁免门控**：对动态掩码连通域校验静态地图深度一致性（`≥ 8` 扫描点且 `|d_map - d_scan| < 0.35m` 占比 `≥ 65%`），豁免广场雕塑而不漏放真实行人。 |
| **P0-3** | Planar 配置与 Pure 对齐 | `config/default_fastlivo2_planar_gs.yaml` | 补齐与 `default_fastlivo2_gs.yaml` 一致的 Mip-Splatting 2D+3D 滤波、Depth Distortion、LiDAR Free-Space 雕刻、`use_abs_grad`、`prune_single_view_free`、`blur_downweight`、`calib_prepass_views`、`ndt_completion_mv_check` 及连续 3D Bilateral Grid 参数。 |

> 注：同日主分支上同步合入了 Mip-Splatting 2D+3D 抗锯齿、Depth Distortion、LiDAR Free-Space 雕刻、`use_abs_grad` 与多视角 PromptDA 一致性检查，本轮 P0-0 ~ P0-3 改动与上述特性零冲突叠加，以下结果为完整的端到端回归评测指标。

---

## 2. 全量 5 组端到端评测结果对比

> 深度指标统一取各序列 8 帧评测集（`render_depth/frame_*_depth_eval.png`），与 5cm LiDAR 投影真值计算 MAE / RMSE。

| 数据集 / 模式 | 最终高斯数 (前序 → **P0**) | Train PSNR / SSIM / LPIPS | **Novel PSNR / SSIM / LPIPS (前序 → P0)** | 8 帧深度 MAE / RMSE (前序 → **P0**) | 训练耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`CBD_Building_01`** (Pure) | 1,443k → **993k (-31.2%)** | **35.60 / 0.962 / 0.0222**<br>*(前序 29.75 / 0.948 / 0.0319)* | **30.79 / 0.920 / 0.0291**<br>*(前序 27.58 / 0.909 / 0.0380，**+3.21 dB**；vs G-LIC2 **+5.59 dB**)* | 0.390 / 1.173 m →<br>**0.286 (-26.7%) / 1.091 m** *(8/8 帧全胜)* | 224.7 s |
| **`Retail_Street`** (Pure) | 2,163k → **1,542k (-28.7%)** | **31.88 / 0.923 / 0.0478**<br>*(前序 29.87 / 0.920 / 0.0466)* | **25.29 / 0.790 / 0.0672**<br>*(前序 24.85 / 0.794 / 0.0627，**+0.44 dB**；vs G-LIC2 **+0.92 dB**)* | 0.187 / 0.640 m →<br>**0.146 (-21.9%) / 0.558 m** *(8/8 帧全胜)* | 264.6 s |
| **`Retail_Street`** (Planar + Early-Z) | 1,642k → **1,077k (-34.4%)**<br>*(较 Pure 再降 **-30.1%**)* | **29.78 / 0.885 / 0.1093**<br>*(前序 v2 29.57 / 0.911 / 0.0517)* | **24.97 / 0.777 / 0.1281**<br>*(前序 v2 24.74，**+0.23 dB**；SubPSNR val 25.37)* | 0.255 / 0.847 m →<br>**0.146 (-42.7%) / 0.599 m** *(追平 Pure 14.6 cm！)* | 298.1 s |
| **`VBR campus_train1_04`** (Ground Planar + Early-Z + SAM3) | 964k → **661k (-31.4%)**<br>*(+40 地面平面, 1,966 m²)* | Full 11.29 / **FG 24.63**<br>SSIM 0.779 / LPIPS 0.200 | Full 11.17 / **FG 23.45** *(前序 22.14，**+1.31 dB**)*<br>**SSIM 0.728 (+0.023)** / **LPIPS 0.212** | 1.160 / 3.535 m →<br>**0.790 (-31.9%) / 2.230 (-36.9%) m** *(首次进亚米级，8/8 帧全胜)* | 270.2 s |
| **`UoSM-Campus UF-01-D`** (Ground Planar + Early-Z + SAM3) | 556k → **697k**<br>*(+14 地面平面, 565 m²)* | **Full 31.53 / FG 31.72**<br>SSIM 0.705 / LPIPS 0.294 | **Full 29.19 / FG 29.24** *(前序 28.08 / 28.54，**+1.11 dB Full**；较 1208 基线 **+1.96 dB**)*<br>**SSIM 0.659 (+0.041)** / **LPIPS 0.314 (-12.5%)** | 1.029 / 2.519 m →<br>**0.722 (-29.8%) / 2.023 (-19.7%) m** | 415.3 s |

### P0-0 动态点云剔除各数据集实测统计

| 数据集 | 原始 5cm 地图点数 | 剔除动态点数（占比） | 关键帧数 | 耗时 |
| :--- | :---: | :---: | :---: | :---: |
| `CBD_Building_01` (Livox Avia) | 494,231 | 365 (0.07%) | 140 | 298.5 ms |
| `Retail_Street` (Livox Avia) | 2,351,624 | 1,797–1,817 (0.08%) | 246 | 366.7–378.6 ms |
| `UoSM-Campus UF-01-D` (Mid-360) | 4,264,613 | 9,564 (0.22%) | 366 | 646.0 ms |
| `VBR campus_train1_04` (Ouster-64) | 1,183,808 | 16,341 (1.38%) | 116 | 772.7 ms |
| `S3E_Square_2` *(纯 SLAM 预验证, VLP-16)* | 2,382,808 | 84,121 (3.53%) | — | 1,640.2 ms |

---

## 3. 分项效果拆解与深度分析

### 3.1 几何精度全面迈进新台阶（全 5 组深度 MAE 降幅 22%–43%）
- **`Retail_Street (Planar)`**：CUDA Early-Z（P0-1）+ 配置对齐（P0-3）彻底消除了平面背后高斯穿刺导致的深度平均误差，8 帧平均深度 MAE 从 `0.255 m` 骤降至 **`0.146 m`（-42.7%）**，直接追平 `Retail_Street (Pure)`（`0.146 m`），同时高斯总数仅 `1.077M`（比 Pure 少 **30.1%**）。
- **`VBR campus_train1_04`**：P0-0 先在点云侧清除了 16,341 个行人/动态车残影点，再配合 40 块地面 Super-Plane（1,966 m²）与 CUDA Early-Z，深度 MAE 从 `1.160 m` 降至 **`0.790 m`（-31.9%）**、RMSE 从 `3.535 m` 降至 **`2.230 m`（-36.9%）**，8/8 帧全胜，同时 FG-PSNR 提升 **+1.31 dB**（22.14 → 23.45），高斯数量再压缩 **-31.4%**（964k → 661k）。
- **`CBD_Building_01`**：Novel PSNR 从 27.58 dB 跃升至 **30.79 dB（+3.21 dB）**，SSIM 0.920，LPIPS 0.0291，高斯数量反向减少 **-31.2%**（1.44M → 0.99M），8 帧深度 MAE 从 `0.390 m` 降至 **`0.286 m`（-26.7%）**。

### 3.2 P0-2 语义几何门控精准修复 UoSM 暗走廊失效
- 在 `UoSM-Campus UF-01-D` 中，室内暗走廊典型帧 `frame_0599`（前序版本因 SAM 3 把昏暗天花板/墙面误判为天空，被当成空洞扣掉）：
  - **深度 MAE**：`1.889 m` → **`0.470 m`（-75.1%）**
  - **全图 PSNR**：`28.36 dB` → **`32.09 dB`（+3.73 dB）**
- 整段 1,120 帧 Novel View 指标由 Full 28.08 / SSIM 0.618 / LPIPS 0.359 全面提升至 **Full 29.19 (+1.11 dB) / SSIM 0.659 (+0.041) / LPIPS 0.314 (-12.5%)**，8 帧平均深度 MAE 降至 **`0.722 m`（-29.8%）**。

### 3.3 仍待改进的明确问题：`Retail_Street (Planar)` 的 LPIPS 回退（0.128 vs Pure 0.067）
- 尽管 `Retail_Street (Planar)` 的 Novel PSNR 升至 `24.97 dB`（+0.23 dB）、深度 MAE 降至 `0.146 m`（追平 Pure）、高斯仅 `1.077M`，但 **LPIPS 为 `0.1281`**（高于 Pure 的 `0.0672` 和前序 Planar v2 的 `0.060`）。
- **根因定位**：
  1. 本轮 `planar_atlas.cc` 流式 Warm-Start 与较小 `planar_atlas_lr = 0.005` 使得 `auto_glass_punch` 比例从 `28.75%` 降到 `7.99%`（更多反光玻璃/细碎墙面留在 PlanarAtlas 内，共 `573.6 m²` vs 前序 `456 m²`）。
  2. 当前 `PlanarAtlas` 的 `valid_mask` 仍是二值离散门控，无法在联合训练中通过梯度把局部反光/细微凹凸区域平滑交回给 3DGS，叠加较低的 Atlas 学习率导致部分墙面纹理略偏平滑，拉高了感知指标 LPIPS。
- **直接解法（下一阶段 P1-1）**：为 `PlanarAtlas` 引入**可微 `alpha_atlas_` 通道**（连续开洞），配合适度提高 `planar_atlas_lr`（如 `0.010–0.015`）及多尺度 UV/法向一致优化，让反光玻璃和细节立面由梯度自动交回 3DGS、大面积漫反射墙面与地面留在 Atlas，目标在保持 ~1.0M 高斯与 14.6cm 深度精度的同时，将 Planar 的 LPIPS 压回 `< 0.065` 并实现 PSNR 与 LPIPS 双项追平/反超 Pure 3DGS。

---

## 4. 各数据集 8 帧深度评测明细（MAE / RMSE，单位：m）

| 数据集 | 8 帧逐帧 MAE (m) | 平均 MAE | 8 帧逐帧 RMSE (m) | 平均 RMSE |
| :--- | :--- | :---: | :--- | :---: |
| `CBD_Building_01` | 0.325, 0.368, 0.161, 0.128, 0.146, 0.328, 0.524, 0.311 | **0.286** | 1.094, 1.201, 0.743, 0.572, 0.614, 1.307, 2.107, 1.087 | **1.091** |
| `Retail_Street (Pure)` | 0.086, 0.045, 0.267, 0.113, 0.148, 0.097, 0.328, 0.080 | **0.146** | 0.277, 0.107, 1.008, 0.406, 0.802, 0.356, 1.230, 0.276 | **0.558** |
| `Retail_Street (Planar)` | 0.090, 0.038, 0.284, 0.102, 0.141, 0.090, 0.335, 0.084 | **0.146** | 0.412, 0.111, 1.067, 0.397, 0.813, 0.340, 1.242, 0.409 | **0.599** |
| `VBR campus_train1_04` | 0.617, 0.748, 0.615, 0.358, 0.431, 0.810, 1.242, 1.502 | **0.790** | 2.056, 2.398, 1.971, 0.905, 1.023, 2.452, 3.504, 3.533 | **2.230** |
| `UoSM-Campus UF-01-D` | 2.242, 0.166, 0.139, 0.470, 0.845, 0.013, 0.585, 1.317 | **0.722** | 4.206, 0.628, 0.467, 1.725, 2.559, 0.017, 2.305, 4.276 | **2.023** |

---

## 5. 推荐下一步

1. **P1-1（强烈推荐优先）**：为 `PlanarAtlas` 实现**可微 `alpha_atlas_` 连续透明度通道**（替代离散 `auto_glass_punch`），并调优 `planar_atlas_lr`，解决 `Retail_Street (Planar)` 的 LPIPS（0.128 → `< 0.065`）问题。
2. **补跑 `S3E_Square_2` 回归评测**：端到端验证 P0-0（VLP-16 动态剔除 3.53%）+ P0-1 + P0-2（广场静态雕塑豁免门控）在多行人、强雕像广场场景中的提升。
3. **P1-2 / P1-3**：继续推进 NDT 法向一致性正则与 Anchor 分裂/合并自适应预算控制。
