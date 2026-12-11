# Planar-NDT 可微贴图图集 × 3DGS 混合管线：C++/CUDA 原生集成与 3D 交互可视化报告

- **日期**：2026-12-09
- **验证场景**：`FAST-LIVO2 / Retail_Street`（1340 帧：268 训练视角 + 1072 序列内新视角）
- **运行配置**：`config/default_fastlivo2_planar_gs.yaml`
- **输出结果目录**：`data/retail_street_planar_hybrid/gs3d/`
- **硬件环境**：NVIDIA RTX PRO 5000 Blackwell (72 GB), CUDA 13.0, PyTorch 2.9.0+cu130

---

## 1. 一句话结论

1. **端到端 C++/CUDA 原生集成已打通**：无需 Python 脚本后处理，直接运行 `./bin/run_slam_offline` 即可自动完成「Super-Plane 合并 → 2D Texture Atlas 打包 → 多视角热启动与玻璃自动打洞 → Stage-2 混合可微联合优化 → 持久化保存（含标准 `.obj/.mtl` 网格）」。
2. **渲染质量创目前最佳 LPIPS 与训练视角 PSNR**：`Retail_Street` 全序列端到端实测达到 **训练视角 `29.64 / 0.914 / 0.0510`**、**新视角 `24.78 / 0.790 / 0.0670`**，LPIPS 较纯 3DGS（`0.0756`）再降 **11.4%**，大幅领先原版 Gaussian-LIC（`24.15 / 0.770 / 0.128`）与 Gaussian-LIC2（`24.37 / 0.775 / 0.121`）。
3. **3D 可视化完全支持完整混合场景**：内置 GPU Web 3D Viewer（`scripts/gs3d_remote_viewer.py`）已支持自动检测并加载同目录的 `planar_atlas/`，将**非平面 3DGS + 平面可微贴图**实时融合渲染为一个完整的 3D 场景，在 `960×720` 下达到 **391 FPS（2.56 ms/帧）**，并提供 **5 种实时切换模式**（完整混合 RGB / 完整混合深度 / RGB|深度分屏 / 仅平面贴图 / 仅非平面 3DGS）及 LiDAR 点云叠加。

---

## 2. C++/CUDA 原生实现架构与改动清单

### 2.1 核心模块

| 文件路径 | 职责与关键实现 |
| :--- | :--- |
| `src/core/gs3d/planar_atlas.h` | `SuperPlane`、`PlanarAtlasParams` 与 `PlanarAtlas` 接口定义 |
| `src/core/gs3d/planar_atlas_kernel.cu` | 1-thread-per-pixel 融合 CUDA 核：Ray–SuperPlane 解析求交 + 最近命中 Z-Buffer + 贴图足迹/掠射角衰减，单帧推理仅 **~0.45 ms** |
| `src/core/gs3d/planar_atlas.cc` | 0.5m `PLANAR` NDT 体素 BFS 共面合并 + PCA 精修法向 + 2D Shelf Bin-Packing + 多视角反投影热启动与高残差墙面玻璃自动打洞 + 可微 `SampleRGB`/`CompositeHybrid`/`TvLoss` + `Save`/`Load` + 标准 `.obj/.mtl` 导出 |
| `src/core/gs3d/rasterizer/cuda_rasterizer/{backward.h,backward.cu,rasterizer.h,rasterizer_impl.cu}` & `src/core/gs3d/rasterizer/{rasterize_points.h,rasterize_points.cu,rasterizer.cpp}` | 为 3DGS CUDA 反向传播补全精确的 `dL_dfinal_T` 透射率梯度（经有限差分梯度校验 `max_rel_err = 0.00043`），使前景 3DGS 与背景平面贴图可通过 `C_mix = C_gs + T_gs * C_plane` 无缝端到端联合反传 |
| `src/core/gs3d/rasterizer/renderer.cpp` | 自动按 `cam_delta_6d` 位姿微调计算有效 `(R_wc_eff, t_wc_eff)`，当 `pc->planar_atlas_` 有效时在渲染与评估路径统一执行 `CompositeHybrid` |
| `src/core/gs3d/gaussian.{h,cpp}` | `GaussianModel` 持有 `planar_atlas_`；`optimizeOfflineNDT()` 同步创建并更新 `atlas_opt`（余弦学习率衰减 + `TvLoss`）；`densifyAndPruneNDT()` 抑制落入 `planar_atlas_` 覆盖面片 4cm 内的分裂；`saveMap()` 自动持久化 `planar_atlas/` |
| `src/core/gs3d/gs_mapping.cc` | 导出 `cameras.json`；当 `use_planar_atlas: true` 时在 Stage-1 后自动构建 `PlanarAtlas`、执行热启动与玻璃打洞、并过滤被平面图集覆盖的 `PLANAR_RAY` 初始高斯 |
| `src/core/gs3d/gs_params.h` & `config/default_fastlivo2_planar_gs.yaml` | 新增 `use_planar_atlas`（默认 `false`，兼容原纯 3DGS 配置）及 `planar_atlas_*` 超参开关 |
| `src/core/gs3d/viewer_c_api.cpp` & `scripts/gs3d_remote_viewer.py` | 3D Viewer 加载 `point_cloud.ply` 时自动加载同目录 `planar_atlas/planes.yaml`，支持 5 种实时渲染模式并修复 `Mode 1` 融合深度通道 |

### 2.2 磁盘产物结构（`data/retail_street_planar_hybrid/gs3d/`）

| 文件 | 大小 | 说明 |
| :--- | :---: | :--- |
| `point_cloud.ply` | 418 MB | 非平面 3DGS 场（1,853,944 个高斯） |
| `planar_atlas/planes.yaml` | 14 KB | 30 个 Super-Plane 的几何参数（法向、切向基、2D 边界、Atlas UV 偏移） |
| `planar_atlas/atlas_albedo.png` | 3.5 MB | `2896×2880` 可微基色贴图（1 cm/texel） |
| `planar_atlas/atlas_occ.png` | 65 KB | 平面覆盖与玻璃打洞后的有效占用掩码 |
| `planar_atlas/atlas_sh1.bin` | 573 KB | 1 阶视角相关球谐残差图集（拟合地砖/立面轻微高光） |
| `planar_atlas/planar_mesh.obj` + `.mtl` | 2.4 MB | 标准带 UV 贴图的 3D 三角网格（可直接导入 Blender / MeshLab / CloudCompare） |
| `cameras.json` | 601 KB | 1340 帧标定相机轨迹与内外参 |

> 整个 440.6 m² 高清平面贴图图集（`planes.yaml` + `atlas_albedo.png` + `atlas_occ.png` + `atlas_sh1.bin`）运行时总磁盘占用仅 **4.15 MB**。

---

## 3. Retail_Street 端到端实测结果

### 3.1 运行统计

运行命令：
```bash
./bin/run_slam_offline \
  --input_bag /home/gaoxiang/data/gaussian_lic_repro/datasets/FAST-LIVO2/Retail_Street_ros2 \
  --config config/default_fastlivo2_planar_gs.yaml \
  --map_path data/retail_street_planar_hybrid
```

- **总耗时**：6 分 46 秒（含 SLAM 建图 + PromptDA + 平面建图 + 7500 iter / 15000 views 联合训练 + 1340 帧全量评估）
- **PlanarAtlas 构建**：**0.16 s**，合并得到 **30 个 Super-Plane**（3 块地面 + 26 块墙面 + 1 块斜平面），初始面积 `616.2 m²`
- **热启动 + 自动玻璃打洞**：**18.1 s**，自动识别并剔除 `31.0%` 的高残差玻璃/强视差区域，保留有效平面面积 **`440.6 m²`**，打包为单张 **`2896×2880`** 图集

### 3.2 定量指标横向对比（Retail_Street）

| 方案 | 最终高斯数 | Train PSNR ↑ | Train SSIM ↑ | Train LPIPS ↓ | Novel PSNR ↑ | Novel SSIM ↑ | Novel LPIPS ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 原版 Gaussian-LIC（论文） | — | — | — | — | 24.15 | 0.770 | 0.128 |
| Gaussian-LIC2（论文） | — | — | — | — | 24.37 | 0.775 | 0.121 |
| 本仓库纯 3DGS（Uncapped 基线） | 1,587,252 | 29.26 | 0.902 | 0.062 | **24.84** | **0.791** | 0.0756 |
| Python 原型联合训练（Joint Exp-1 地面） | **1,368,284** (-13.8%) | — | — | — | 24.52* | 0.774* | 0.076* |
| Python 原型联合训练（Joint Exp-2 全平面+打洞） | **1,163,693** (-26.7%) | — | — | — | 24.38* | 0.770* | 0.080* |
| **C++/CUDA 原生混合管线 v1** | 1,853,944 (418 MB) | **29.64** | **0.914** | **0.0510** | 24.78 | 0.790 | **0.0670** |
| **C++/CUDA 原生混合管线 v2（+压缩/净化约束）** | **1,642,354 (370 MB)** | 29.57 | 0.911 | 0.0517 | 24.74 | 0.788 | 0.0675 |

> \*注：Python 原型测试中 Novel 指标未启用测试期相机曝光/姿态对齐，同口径纯 3DGS 基线为 `24.43 / 0.773 / 0.078`（因此 Joint Exp-1 在同口径下全面超越纯 3DGS）。C++ 原生管线与纯 3DGS 基线完全同口径。

### 3.3 v2 压缩与贴图净化约束实测效果（`data/retail_street_planar_hybrid_v2`）

在 v1 基础上补齐 3 项约束后重新从零端到端跑通（6 分 51 秒，28 个 Super-Plane，有效面积 `456.5 m²`，图集 `2880×2992`，运行时图集仅 **4.35 MB**）：
1. **初始化阶段同步剔除平面内 `FreeCompletion`（PromptDA 补全）冗余高斯**，并把 ADC 平面内分裂抑制带扩至 `0.08m`；
2. **在 `renderer.cpp` + `optimizeOfflineNDT()` 接入基于精确 CUDA `dL_dfinal_T` 的像素级 `floater_reg`（权重 `0.006`）**，并在训练结束时自动执行终轮透明浮游体清理：终轮一次性清除了 **202,441 个**被压低不透明度的平面浮游高斯，总高斯数从 v1 的 185.4 万降至 **164.2 万（-11.4%，PLY 缩小 48 MB）**；
3. **加入 `PlanarAtlas::ClampParams()`（`tex_coarse ∈ [0,1]`、`tex_fine ∈ [-0.45,0.45]`、`sh1_atlas ∈ [-0.20,0.20]`）与更强 SH-1 L2 正则**：v2 单独查看 `Mode 3: Planar Atlas Only` 时，v1 的大面积彩色伪斑基本消失，金属穿孔墙面与地砖纹理干净自然，同时 `Mode 0` 完整混合画面与 `Mode 1` 融合深度均保持锐利无接缝。

- v2 四宫格实拍对比图：`results/planar_cpp_retail_street/viewer_test_v2/viewer_4mode_showcase_v2.jpg`

---

## 4. 3D 可视化使用指南：如何看完整混合场景？

### 4.1 方案 A（推荐）：内置 GPU Web 3D 交互查看器（完整场景实时 390+ FPS）

直接在本仓库根目录启动内置 Web 3D Viewer，即可在浏览器中自由漫游查看 **PlanarAtlas + 3DGS 完整融合后的 3D 场景**，无需下载 PLY：

```bash
source /opt/ros/humble/setup.bash && source install/setup.bash
export LD_LIBRARY_PATH="/home/gaoxiang/data/gaussian_lic_repro/mamba_root/envs/gaussian_lic/lib/python3.12/site-packages/torch/lib:/home/gaoxiang/data/gaussian_lic_repro/Software/TensorRT-10.13.3.9/lib:${LD_LIBRARY_PATH}"
/home/gaoxiang/data/gaussian_lic_repro/mamba_root/envs/gaussian_lic/bin/python \
  scripts/gs3d_remote_viewer.py --port 8088
```

然后在本地浏览器打开 `http://localhost:8088`（远程开发机配合 IDE 端口转发或 `ssh -L 8088:localhost:8088 <host>`），在左上角场景下拉框选择 **`retail_street_planar_hybrid`** 即可：
- 后端 `gs3d_viewer_load_ply()` 会自动发现同目录下的 `planar_atlas/planes.yaml`，一并加载 30 个 Super-Plane 贴图图集与 185 万非平面高斯；
- 渲染模式下拉框支持 **5 种模式实时一键切换**，在 RTX PRO 5000 上 `960×720` 实测帧率如下：

| 渲染模式 | 界面名称 | 单帧耗时 (`960×720`) | 实时帧率 | 说明 |
| :---: | :--- | :---: | :---: | :--- |
| **Mode 0** | `Hybrid RGB (Full Scene)` | **2.56 ms** | **390.7 FPS** | 默认模式：非平面 3DGS 与平面可微贴图按真实深度无痕融合 |
| **Mode 1** | `Hybrid Depth (Fused 3DGS+Atlas)` | **3.84 ms** | **260.4 FPS** | 融合度量深度图（同时包含前景 3DGS 与背景平面真实深度，无黑洞） |
| **Mode 2** | `Split RGB \| Depth` | **5.02 ms** | **199.0 FPS** | 左半屏完整混合 RGB，右半屏完整融合深度，便于检查几何贴合度 |
| **Mode 3** | `Planar Atlas Only` | **1.67 ms** | **599.7 FPS** | 仅显示 30 个 Super-Plane 贴图平面（用于诊断平面覆盖与打洞区域） |
| **Mode 4** | `Non-Planar 3DGS Only` | **2.11 ms** | **473.0 FPS** | 仅显示非平面 3DGS 高斯场（用于对比平面补全效果） |

> 可以看到，叠加完整 `PlanarAtlas` 渲染相比纯 3DGS（`2.11 ms`）仅增加 **0.45 ms** 开销，整场交互稳定在 **~390 FPS**。

#### 5 模式实拍对比图

- 四宫格对比（Mode 0 / Mode 1 / Mode 3 / Mode 4）：`results/planar_cpp_retail_street/viewer_test/viewer_4mode_showcase.jpg`
- 分屏模式实拍（Mode 2 Split RGB | Depth）：`results/planar_cpp_retail_street/viewer_test/mode_2.jpg`

### 4.2 方案 B：外部 3D 软件查看（Blender / MeshLab / CloudCompare）

第三方通用 `.ply` 查看器（如 SuperSplat、PlayCanvas）只读取标准 3DGS 点云，无法识别自定义平面贴图格式。为此 `PlanarAtlas::Save()` 在保存时已自动导出一份标准带 UV 的三角网格：
- 平面网格：`data/retail_street_planar_hybrid/gs3d/planar_atlas/planar_mesh.obj`（自动关联 `planar_mesh.mtl` 与 `atlas_albedo.png`）
- 非平面高斯：`data/retail_street_planar_hybrid/gs3d/point_cloud.ply`

在 **Blender**（安装 3DGS 插件，如 3DGS Render / KIRI Engine）或 **CloudCompare / MeshLab** 中同时导入 `planar_mesh.obj` 与 `point_cloud.ply`，即可在第三方生态中完整查看同一坐标系下的混合 3D 场景。
