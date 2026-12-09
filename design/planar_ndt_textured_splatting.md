# Planar NDT 可微贴图与 3DGS 混合渲染设计文档

- **日期**：2026-12-09
- **目标**：在 `Retail_Street` 现有建图成果（`data/retail_street_uncapped/`）上验证“**共面 Planar NDT 合并 + 可微 2D 纹理贴图（+ 低阶 SH） + 非平面 3DGS 混合渲染**”的可行性、画质、图元压缩率与渲染加速效果。

---

## 1. 动机与问题定义

当前离线 NDT-Anchored 3DGS 方案虽然在 `Retail_Street` 上超过原版 Gaussian-LIC（Novel PSNR 24.85 vs 24.15），但暴露出两个明显瓶颈：
1. **单高斯单颜色导致高频平面图元爆炸**：道路地面、砖石人行道、建筑平墙等大面积平面为了表达纹理，被迫分裂出数十万个小高斯，导致 `Retail_Street` 总高斯数达 **158 万**（PLY 体积 **356 MiB**）。
2. **大场景缺乏前端遮挡剔除**：所有视锥内高斯（包括墙后被遮挡的高斯）均需参与 Preprocess 与全局 Radix Sort，渲染与优化速度随场景规模显著下降。

利用激光 SLAM 产出的 `global.pcd` 与 `0.5m` NDT 锚点体素地图，我们可以直接获得精确的平面几何参数 $(\boldsymbol{\mu}_k, \mathbf{t}_1, \mathbf{t}_2, \mathbf{n}_k)$，将平坦的大表面升级为**可微纹理面片（Textured Super-Planes）**，仅把非平面/精细几何留给 3DGS。

---

## 2. 核心技术方案

### 2.1 0.5m NDT 分类与共面区域合并（Super-Plane Merging）
1. **体素构建与 EVD 分类**：沿用 `src/core/gs3d/ndt_anchor.cc` 的 0.5m 体素网格与协方差特征值分解，筛选平坦度高的 `PLANAR` 体素（$\lambda_1 \ge \lambda_2 \ge \lambda_3$，法向厚度 $\sigma_3 = \sqrt{\lambda_3} < \sigma_{\text{max}}$）。
2. **BFS 共面合并**：在 3D 体素网格的 26 邻域中执行区域生长，合并满足以下条件的相邻 Planar 体素：
   - 法向夹角 $\arccos(|\mathbf{n}_i \cdot \mathbf{n}_j|) < \theta_{\text{merge}}$；
   - 质心到对方平面的法向距离 $< d_{\text{merge}}$。
3. **全局平面重拟合与严格平坦筛选**：对每个合并后的大平面用全部成员点云重新做 PCA，得到全局中心 $\boldsymbol{\mu}_P$、单位正交切平面基 $(\mathbf{t}_1, \mathbf{t}_2)$ 与法向 $\mathbf{n}_P$；仅保留点云法向残差 $\text{RMS} < \tau_{\text{flat}}$ 且面积足够大的大平面（例如主道路地面、人行道、平坦建筑外墙），避免对凹凸立面强行展平造成视差重影。
4. **切平面 UV 空间与有效占据掩码**：
   - 将平面内点云投影到 $(u, v) = ((\mathbf{p}-\boldsymbol{\mu}_P)\cdot\mathbf{t}_1, (\mathbf{p}-\boldsymbol{\mu}_P)\cdot\mathbf{t}_2)$，按固定物理分辨率 $r$（如 `1.5 cm/texel` 或 `1.0 cm/texel`）建立纹理网格 $(H_P, W_P)$。
   - 根据成员点云在 UV 网格上的投影并做形态学闭运算，生成布尔有效掩码 `occ_mask[H_P, W_P]`，保证射线只在真实存在的表面上命中，不向空白区域外溢。

### 2.2 GPU 射线-平面解析求交与可微纹理采样
对像素射线 $(\mathbf{o}, \mathbf{d})$（世界坐标系下，相机光心 $\mathbf{o} = \mathbf{t}_{wc}$，射线方向 $\mathbf{d} = \mathbf{R}_{wc} \mathbf{K}^{-1} [x, y, 1]^\top$）：
1. **解析求交**：
   $$t_P = \frac{(\boldsymbol{\mu}_P - \mathbf{o}) \cdot \mathbf{n}_P}{\mathbf{d} \cdot \mathbf{n}_P}, \quad \mathbf{p} = \mathbf{o} + t_P \mathbf{d}$$
   仅保留 $t_P \in (d_{\min}, d_{\max})$、且 $(u, v)$ 落在 `occ_mask` 内的命中点，在多个大平面间取最小深度 $Z_{\text{planar}} = \min_P t_P$（硬 Z-Buffer 遮挡）。
2. **可微双线性采样 + 低阶视角残差**：
   - 每个大平面维护可学习参数：反照率贴图 $A_P \in \mathbb{R}^{3 \times H_P \times W_P}$、以及面片级（或粗网格级）低阶球谐系数 $\text{SH}_P$ 以吸收地面反光/视角光照变化。
   - 前向通过 `torch.nn.functional.grid_sample(..., mode='bilinear')` 采样基础颜色，并与方向相关低阶 SH 残差相加：
     $$\hat{\mathbf{C}}_{\text{planar}}(x, y) = \text{clamp}\big(\text{Bilinear}(A_P, u, v) + \Delta \mathbf{C}_{\text{SH}}(P, u, v, \mathbf{d}),\, 0,\, 1\big)$$
   - 支持联合微调相机外参/时间偏置（与 `gaussian.cpp` 一致，零 test-GT 泄漏）。

### 2.3 混合渲染（Planar Texture + 剪枝后的非平面 3DGS）
为在 `Retail_Street` 现成 158 万 3DGS 基础上做严格可控的端到端对比，采用如下混合合成管线：
1. **平面高斯剪枝**：将 `data/retail_street_uncapped/gs3d/point_cloud.ply` 中落在已建贴图大平面有效掩码内且法向距离 $|(\mathbf{x} - \boldsymbol{\mu}_P)\cdot\mathbf{n}_P| < \delta_{\text{cull}}$（如 `6 cm`）的高斯全部剔除，仅保留非平面前景/结构高斯（树木、灯柱、车辆、立体门头、远处天空背景）。
2. **深度感知遮挡与 Alpha 合成**：
   - 将剪枝后的非平面 3DGS 送入现有 CUDA 光栅化器渲染前景层 $(\mathbf{C}_{\text{fg}}, T_{\text{fg}}, Z_{\text{fg}})$（并对完全在已遮挡平面后方的高斯做前置剔除测试）。
   - 对于命中平面的像素，若 $Z_{\text{fg}} < Z_{\text{planar}} + \epsilon$ 则将前景 3DGS 叠加在可微贴图之上：
     $$\mathbf{C}_{\text{hybrid}} = \mathbf{C}_{\text{fg}} + T_{\text{fg}} \cdot \mathbf{C}_{\text{planar}}$$
   - 对于未命中大平面的像素，直接保留非平面 3DGS 渲染结果。
3. **贴图训练期的遮挡过滤**：训练可微贴图时，排除被前景 3DGS 明显遮挡的像素（$T_{\text{fg}} < 0.7$ 且 $Z_{\text{fg}} < Z_{\text{planar}} - 0.15\text{m}$），或直接对完整合成图 $\mathbf{C}_{\text{hybrid}}$ 计算 L1 + SSIM + 贴图 TV 正则损失，反向梯度仅更新平面贴图（及低阶 SH），避免把行人、汽车、树干的影子烤进地面贴图！

---

## 3. 实验验证矩阵（`Retail_Street`）

复用 `data/retail_street_uncapped/` 的 `global.pcd`、`gs3d/point_cloud.ply`、`gs3d/gt/`（268 Train / 1072 Novel）及基线渲染结果 `gs3d/render/`，仅做一次轻量的相机位姿导出（不重跑 3DGS 建图），依次验证：

1. **Exp-1：仅地面大面片可微贴图**（直接验证“地面分解为大面片估计贴图”）：
   - 对比地面区域像素上的 **纯 3DGS vs 地面贴图** PSNR/SSIM 清晰度；
   - 统计剔除的地面高斯数量与渲染耗时变化。
2. **Exp-2：全部平坦大面片（地面 + 建筑平墙）可微贴图 + 非平面 3DGS 混合渲染**：
   - 对比全图（268 Train / 1072 Novel）的 **PSNR / SSIM / LPIPS**；
   - 对比 **总高斯数、存储占用（PLY + 贴图）与单帧渲染耗时（ms / FPS）**。
3. **可视化对比**：导出学出的高清地面俯视贴图（UV Atlas）、以及 `GT / 纯 3DGS / 可微贴图 / 混合渲染 / 误差热图` 拼图到 `results/planar_tex_retail_street/`。
