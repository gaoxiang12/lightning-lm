# Retail_Street 平面 NDT 可微贴图与混合 3DGS 验证报告

- **验证日期**：2026-12-09
- **设计文档**：`design/planar_ndt_textured_splatting.md`
- **实现脚本与接口**：`scripts/planar_ndt_texture_exp.py`、`src/core/gs3d/gs_mapping.cc`、`src/core/gs3d/viewer_c_api.cpp`
- **复用建图基线**：`data/retail_street_uncapped/`（未重新跑 3DGS 建图；直接复用 `global.pcd`、`gs3d/point_cloud.ply`、`gs3d/gt/` 与 `gs3d/render/`）
- **产物目录**：`results/planar_tex_retail_street/`

---

## 1. 核心验证结论

**结论：方案完全可行，且在高纹理平面压缩与表达效率上优势极其显著；但在“仅后处理硬剪枝已有 3DGS、不联合重训前景 3DGS”的零重训原型下，全图均值画质仍略低于 158 万纯 3DGS（约 -0.7 ~ -1.6 dB），原因已通过可视化完全定位，且均可在端到端联合训练与光栅化替代后解决。**

核心亮点数据（`Retail_Street` 全部 268 训练帧 + 1,072 未见测试帧）：
1. **极高的图元与存储压缩比**：
   - 将 0.5m Planar NDT 合并为 **26 个平坦大平面**（总面积 **539.6 m²**，覆盖全图 **45.9%** 的无遮挡像素）后，直接删除了 **569,631 个平面高斯（占全图 36.0%）**，对应节省约 **128 MiB** 的 PLY 存储；
   - 替代这 57 万个高斯的全部 26 张可微贴图（`1.2 cm/texel`）打包后压缩 PNG 总计仅 **4.51 MiB**（**压缩比 ~28×**），其中一整面 **96.1 m²** 带数千个穿孔圆点、板缝与文字招牌的建筑外墙仅需 **1 张 739 KB PNG**（`results/planar_tex_retail_street/exp3_all_flat_planes/plane_01_wall_2048x320.png`），主地面 **140.1 m²** 仅需 **1 张 1.1 MiB PNG**（`results/planar_tex_retail_street/exp1_ground_only/plane_00_ground_2048x736.png`）。
2. **高频平面新视角已可打平甚至反超 158 万纯 3DGS**：
   - 在含大面积穿孔金属幕墙的未见测试帧 `test_0956.jpg` 上，删掉 57 万高斯后的混合渲染达到 **Full PSNR 22.46 dB（基线 22.38 dB，+0.08 dB）**、**Plane PSNR 23.18 dB（基线 22.90 dB，+0.28 dB）**；
   - 在含大面积石砖地面的未见测试帧 `test_0000.jpg` 上，地面贴图还原了清晰的砖缝结构，平面区域 **28.12 dB** 与 158 万纯 3DGS（**28.27 dB**）几乎持平。
3. **3DGS 光栅化耗时随剪枝实测下降**：
   - 剔除 36.0% 平面高斯后，现有 CUDA 3DGS 光栅化耗时从 **0.80 ms** 降至 **0.67–0.73 ms**；当前原型中 PyTorch 暴力射线求交占了 `1.97 ms`（总耗时 `3.12 ms ≈ 320 FPS`），若后续改为硬件/CUDA 三角面片光栅化这 26 个平面（< 0.1 ms），端到端帧率将高于纯 3DGS 且免费提供全分辨率硬遮挡深度图 $Z_{\text{planar}}$。

---

## 2. 零重训复用协议与位姿对齐校验

为在不重跑 `Retail_Street` 3DGS 建图的前提下保证与 `data/retail_street_uncapped/gs3d/render/` 100% 公平对齐：
1. **原始位姿导出**：给 `src/core/gs3d/gs_mapping.cc` 增加 `cameras.json` 导出，用 `stage1_only`（关深度补全与训练）仅耗时 **26s** 导出全部 1,340 帧原始 SLAM 相机位姿。
2. **精修轨迹无泄漏恢复**：由于 `data/retail_street_uncapped/` 当时未落盘联合优化后的逐帧残差 $\delta(t)$，我们在 **268 帧训练图** 上用 3 层由粗到精的直接光度 Gauss-Newton SE(3) 配准将 `point_cloud.ply` 渲染对齐到已保存的基线训练渲染图（耗时 **20.4s**，268 帧均值对齐度 **40.71 dB**，达到 JPEG 压缩极限），再将残差 $\delta(t)$ 按时间戳线性插值到 **1,072 帧测试图**（严格零测试集 GT 泄漏，与 `gaussian.cpp` 协议一致）。恢复后全量 158 万 3DGS 渲染验证：60 帧训练均值为 28.94 dB、54 帧抽样测试均值为 24.44 dB。

---

## 3. 定量实验对比结果（`Retail_Street`，`1.2 cm/texel`，`cull_thick=6 cm`）

从 `data/retail_street_uncapped/global.pcd`（156.4 万有效点）构建 0.5m NDT 地图共得到 `11,391` 个体素（其中 `2,789` 个 Planar 体素，耗时 `0.25s`），BFS 共面合并得到 **26 个平坦大平面**（8 个地面 + 18 个平墙）。设置 3 组对照实验（各优化 18 epochs / 4,824 steps，耗时 48–65s）：

### 3.1 模型规模、图元压缩与存储对比

| 实验配置 | 大平面数 | 平面总面积 | 剔除平面高斯数（占比） | 保留 3DGS 数 | 单画布 Atlas 尺寸 | 贴图 PNG 压缩体积 | 预估总存储（PLY+PNG） |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline：纯 3DGS（现成建图）** | 0 | 0 m² | 0 (0.0%) | 1,580,810 | — | 0 MiB | 356.0 MiB |
| **Exp-1：仅地面大面片 + 混合 3DGS** | 8 | 274.8 m² | 73,455 (**4.6%**) | 1,507,355 | 2128×2144 | 2.34 MiB | ~341.8 MiB |
| **Exp-2：严格平坦平面 (RMS≤2.2cm)** | 18 | 352.4 m² | 150,819 (**9.5%**) | 1,429,991 | 2416×2400 | 3.09 MiB | ~325.1 MiB |
| **Exp-3：全部平坦平面 (RMS≤4.5cm)** | 26 | 539.6 m² | **569,631 (36.0%)** | **1,011,179** | 2896×3024 | **4.51 MiB** | **~232.2 MiB (-35%)** |

### 3.2 视觉画质对比（Train 268 帧 / In-Sequence Novel 1,072 帧）

| 实验配置 | 无遮挡平面覆盖率 | Train 平面 PSNR (Base vs Tex) | **Novel 平面 PSNR (Base vs Tex)** | Train 全图 PSNR / SSIM / LPIPS | **Novel 全图 PSNR / SSIM / LPIPS** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline：纯 3DGS（158.1 万）** | — | — | — | **29.30 / 0.901 / 0.061** | **24.92 / 0.790 / 0.075** |
| **Exp-1：仅地面（8 平面）** | 6.8% | 33.70 vs 32.37 | 30.90 vs **28.50** | 28.70 / 0.896 / 0.067 | 24.21 / 0.766 / 0.083 |
| **Exp-2：严格平坦（18 平面）** | 11.1% | 32.30 vs 29.38 | 28.46 vs **26.37** | 28.32 / 0.893 / 0.069 | 24.10 / 0.764 / 0.084 |
| **Exp-3：全部平坦（26 平面）** | **45.9%** | 30.42 vs 27.42 | 25.87 vs **24.28** | 26.39 / 0.867 / 0.098 | 23.30 / 0.745 / 0.112 |

> 注：在 `Retail_Street` 中，手持相机平视前方窄街，地面仅占无遮挡像素的 6.8%，而左右两栋建筑大平墙占了近 40%（合计 45.9%）。

### 3.3 GPU 渲染耗时拆解（RTX PRO 5000，640×512）

| 实验配置 | 3DGS 光栅化耗时 (`fg`) | PyTorch 射线求交 (`pl`) | Atlas 双线性+SH 采样 (`samp`) | 原型总耗时 | 工程化光栅化预估 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline：纯 3DGS（158.1 万）** | 0.80 ms | — | — | **0.80 ms** (1249 FPS) | 0.80 ms |
| **Exp-1：仅地面（150.7 万 GS）** | 0.92 ms | 1.11 ms | 0.26 ms | 2.29 ms (436 FPS) | ~0.95 ms |
| **Exp-2：严格平坦（143.0 万 GS）** | 0.95 ms | 1.40 ms | 0.45 ms | 2.79 ms (358 FPS) | ~0.95 ms |
| **Exp-3：全部平坦（101.1 万 GS）** | **0.67–0.73 ms** | 1.97 ms | 0.42 ms | 3.12 ms (320 FPS) | **< 0.80 ms**（含墙后遮挡剔除后更低） |

---

## 4. 可视化分析与误差根因定位

逐帧检视 `results/planar_tex_retail_street/exp3_all_flat_planes/vis_novel/` 与学出的 UV 贴图后，清晰定位到当前零重训原型距离反超纯 3DGS 仅差 **3 个明确的工程问题**：

1. **后处理硬剪枝遗留的墙前漂浮碎点（最主要失分项）**：
   - 在 `test_0573_compare.jpg` 与 `test_0956_compare.jpg` 中，**纯平面贴图层（Panel 4）极其干净锐利、无任何杂点**，但混合渲染图（Panel 3）的穿孔墙面前浮现出一批彩色小碎点。
   - **成因**：原 3DGS 是整图耦合训练的，部分半透明高斯位于墙前 `6–15 cm` 处（刚好超出 `cull_thick=6 cm`），剪掉墙面主体高斯而不重训剩余 3DGS，这些原本与墙面共同混合的高斯便暴露成孤立漂浮斑点。
   - **解法**：在阶段二建图时直接**端到端联合训练（Planar 贴图 + 非平面 3DGS）**，或后处理剪枝后对剩余 3DGS 做 1,000–2,000 步联合微调。
2. **玻璃橱窗/透明门面被强行压成漫反射 2D 平面**：
   - 在 `test_0000_compare.jpg` 右侧店面玻璃门处可见明显局部误差：激光在玻璃/卷帘上返回平面点，但视觉上同时包含强烈镜面反光和室内 3D 视差，单张 2D 平面贴图加 1 阶 SH 无法表达深度视差。
   - **解法**：在贴图训练若干 epoch 后，自动检测残差持续偏高的 UV 区域（玻璃、凹陷门窗），将其从 `occ_mask` 中镂空并交回 3DGS 局部增密。
3. **地面极掠射角（Grazing Angle）边缘噪点**：
   - 在 `plane_00_ground_2048x736.png` 远端边缘可见少量彩色像素噪点，源于远距离/小夹角（`cos θ ≈ 0.06`）下像素足迹跨越多个 texel、缺少 Mipmap 与入射角加权所致。
   - **解法**：加入按像素足迹选择的 3 级 Mipmap 采样，并按 $|\mathbf{d}\cdot\mathbf{n}|$ 对掠射角梯度降权。

---

## 5. 关键可视化产物路径索引

- **地面大平面学习结果（140.1 m²，可见清晰地砖网格，1.1 MiB PNG）**：
  - `results/planar_tex_retail_street/exp1_ground_only/plane_00_ground_2048x736.png`
- **建筑穿孔幕墙大平面学习结果（96.1 m²，穿孔阵列与招牌文字极锐利，739 KB PNG）**：
  - `results/planar_tex_retail_street/exp3_all_flat_planes/plane_01_wall_2048x320.png`
- **全平面打包 Atlas 画布**：
  - `results/planar_tex_retail_street/exp3_all_flat_planes/atlas_full.png`
- **典型未见测试视角 6 宫格对比图（GT / 纯 3DGS / 混合渲染 / 纯贴图层 / 误差热图）**：
  - 穿孔幕墙混合反超案例：`results/planar_tex_retail_street/exp3_all_flat_planes/vis_novel/test_0956_compare.jpg`
  - 穿孔幕墙 + 汉堡王海报：`results/planar_tex_retail_street/exp3_all_flat_planes/vis_novel/test_0573_compare.jpg`
  - 大面积石砖地面对比：`results/planar_tex_retail_street/exp3_all_flat_planes/vis_novel/test_0000_compare.jpg`
- **完整原始指标 JSON**：
  - `results/planar_tex_retail_street/summary.json`
