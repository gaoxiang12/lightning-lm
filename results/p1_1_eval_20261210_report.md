# P1-1 阶段（`PlanarAtlas` 可微 `alpha_atlas_` + 锐化 Masked-Adam）评测报告

- **日期**：2026-12-10
- **对应设计路线图**：[design/ndt_planar_3dgs_v2_roadmap.md](../design/ndt_planar_3dgs_v2_roadmap.md)（P1-1）
- **前序报告**：[results/p0_eval_20261210_report.md](./p0_eval_20261210_report.md)
- **评测产物目录**：[results/p1_1_eval_20261210/](./p1_1_eval_20261210/)
- **四列渲染对比图（GT | Pure P0 | Planar P0 | Planar P1-1）**：[results/p1_1_eval_20261210/retail_p1_1_compare.jpg](./p1_1_eval_20261210/retail_p1_1_compare.jpg)
- **学到的可微透明图**：[results/p1_1_eval_20261210/retail_street_planar/gs3d/planar_atlas/atlas_alpha.png](./p1_1_eval_20261210/retail_street_planar/gs3d/planar_atlas/atlas_alpha.png)

---

## 1. 根因诊断与落地改动

通过对 P0 阶段 `Retail_Street (Planar)` 与 `Pure` 逐帧实图及 `atlas_albedo.png` 对比，精准定位了 P0 版 Planar LPIPS 偏高（`0.128`）的 3 个根因并一次性根治：

1. **可微连续透明度通道 `alpha_atlas_`（P1-1 主体）**：
   - 在 [src/core/gs3d/planar_atlas.h](../src/core/gs3d/planar_atlas.h) / [src/core/gs3d/planar_atlas.cc](../src/core/gs3d/planar_atlas.cc) 新增 `1/4` 分辨率可微参数 `alpha_logit_`：地面平面保持恒定不透明（`logit = +4.5`）锁定亚米级路面深度；墙面平面依据热启动多视角残差（`sigma = 5.0`）三段初始化（干净墙面 `α = 0.961` 直入 Early-Z；中残差/玻璃/浮雕 `α ∈ [0.14, 0.83]` 保留初始 3DGS 并参与端到端竞争；极端玻璃仅对 `> 1.30 × thresh` 紧致硬开洞）。
   - [src/core/gs3d/rasterizer/renderer.cpp](../src/core/gs3d/rasterizer/renderer.cpp) 与 [src/core/gs3d/viewer_c_api.cpp](../src/core/gs3d/viewer_c_api.cpp) 升级为**双区间混合 Early-Z 合成**：`α ≥ 0.92` 像素启用 CUDA Early-Z 硬截断背景；`α < 0.92` 像素放通背景 3DGS，按 `w_plane = T_to_plane · α` 连续可微混合，叠加轻度二值化正则 `λ_bin · α(1 - α)`（`0.002`），并在 ADC 前同步 `SyncAlphaMaskToCPU()` 放开透明区域的 3DGS 增密与 `floater_reg` 豁免。
   - 序列化新增 `atlas_alpha.png` 持久化与旧图集向后兼容加载。
2. **修复 `StepMaskedAdam` 全局无条件模糊 Bug**：
   - 原实现每步对全图集 850 万纹素无条件执行 `alpha_lap = 0.02` 拉普拉斯扩散与 `mul_(0.9992)` 衰减，远超单纹素每 20 步才获得一次梯度的更新频次，把路面与立面的 `tex_fine_` 抹平。
   - 改为**严格仅对本步有梯度的活跃纹素（`af_fine` / `af_sh1` / `af_alpha`）**施加轻度平滑与衰减；将 `tex_fine_` 限幅由 `±0.25` 放宽至 `±0.55`（还原穿孔铝板黑洞与招牌白字高对比度）、学习率系数提至 `0.80 × atlas_lr`，并在热启动阶段由全分辨率反投影直接初始化 `tex_fine_`。
3. **修复 `planar_atlas_kernel.cu` 近中景路面 Mip 过度衰减**：
   - 将足迹公式由长轴 `d / (fx · ts · cosθ)` 改为几何平均（EWA 等效面积半径）`d / (fx · ts · √cosθ)`，配合 `wf / wg` 坡度调整，近中景地砖缝隙锐利无糊，远景极掠射角路面仍平滑无摩尔纹。
4. **学习率配置同步**：[config/default_fastlivo2_planar_gs.yaml](../config/default_fastlivo2_planar_gs.yaml) 及 `default_{vbr,uosm_campus,s3e_campus}_gs.yaml` 的 `planar_atlas_lr` 由 `0.005` 提升至 `0.012`。

---

## 2. 端到端回归评测结果

| 数据集 / 版本 | 最终高斯数 | Train PSNR / SSIM / LPIPS | **Novel PSNR / SSIM / LPIPS** | 8 帧深度 MAE / RMSE (m) | 训练耗时 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Retail_Street` (**Pure P0** 参考) | 1,542k | 31.88 / 0.923 / 0.0478 | 25.29 / 0.790 / 0.0672 *(SubPSNR val 25.55)* | 0.146 / 0.558 | 264.6 s |
| `Retail_Street` (Planar P0) | 1,077k | 29.78 / 0.885 / 0.1093 | 24.97 / 0.777 / 0.1281 *(SubPSNR val 25.37)* | 0.146 / 0.599 | 298.1 s |
| **`Retail_Street` (Planar P1-1)** | **1,260k** *(-18.3% vs Pure)* | **31.59 / 0.918 / 0.0536** *(PSNR +1.81 dB, LPIPS -51.0%)* | **25.28 / 0.788 / 0.0728** *(PSNR +0.31 dB 追平 Pure, LPIPS -43.2%, SubPSNR val **25.74** 反超 Pure +0.19 dB)* | **0.147 / 0.578** *(RMSE 再降 2.1 cm)* | 311.5 s |
| `VBR campus_train1_04` (Planar P0) | 661k | FG 24.63 / SSIM 0.779 / LPIPS 0.1999 | FG 23.45 / SSIM 0.728 / LPIPS 0.2120 | 0.790 / 2.230 | 270.2 s |
| **`VBR campus_train1_04` (Planar P1-1)** | **664k** | **FG 24.62 / SSIM 0.783 / LPIPS 0.1945** | **FG 23.44 / SSIM 0.727 / LPIPS 0.2067** *(LPIPS -0.0053)* | **0.788 / 2.232** | **241.6 s** *(-10.6%)* |

### 8 帧深度逐帧明细（P1-1）
- `Retail_Street (Planar P1-1)`：MAE `(0.086, 0.042, 0.283, 0.109, 0.141, 0.093, 0.341, 0.081)` → 均值 **0.147 m**；RMSE `(0.337, 0.110, 1.040, 0.398, 0.802, 0.346, 1.253, 0.336)` → 均值 **0.578 m**。
- `VBR campus_train1_04 (Planar P1-1)`：MAE `(0.614, 0.740, 0.620, 0.357, 0.426, 0.814, 1.239, 1.495)` → 均值 **0.788 m**；RMSE `(2.048, 2.354, 1.996, 0.892, 0.979, 2.486, 3.541, 3.559)` → 均值 **2.232 m**。

---

## 3. 视觉验证亮点
1. **路面地砖与穿孔立面全面回锐**（见 [retail_p1_1_compare.jpg](./p1_1_eval_20261210/retail_p1_1_compare.jpg)）：P0 版糊成灰片的前景石板砖与灰暗的金属穿孔黑点在 P1-1 中完全恢复到与 GT / Pure 3DGS 同等锐度。
2. **`atlas_alpha.png` 精准自动语义级镂空**：端到端梯度自发将 `NAYUKI 奈雪`、`BURGER KING 汉堡王` 的 3D 凸起立体字、霓虹店招与玻璃门洞学成黑色透明（交由 3DGS 精细表达），同时将大面积平整底板与地面保持纯白不透明（硬开洞比例从 `7.99%` 降至 `2.11%`，招牌无锯齿黑洞）。
